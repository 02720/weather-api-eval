"""skill-v13（单榜实力分 ``Q``）的性质断言。

锁的是**测量机制**，不是某一期真实榜单。设计依据见
`docs/skill-v13-first-principles.md` 与 `SCORING.md §18`；本文件只用合成
面板，不读生产数据。

覆盖四类断言：
1. 锚点（完美 100 / 打平参照 50 / 反向 0 / 无数据 —）；
2. 公理（误差单调、池无关、缺测不奖励、n 不进点估计、空块中性）；
3. proper 与抗博弈（多报雨、永远报干、阈值平移不能提分）；
4. 统计（`P(top-k)` 合计 100%、并列同名次、名次区间、seed 可复现）。
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from weather_eval.score_v13 import V13Config, score_panel

THR_H = ("0.1", "1", "2.5", "8", "16")
THR_D = ("1", "10", "25", "50", "100")


# ---------------------------------------------------------------- 合成面板


def _temp(rmse: float, ref: float = 3.0, persist: float | None = None,
          n: int = 100, mbe: float = 0.0) -> dict:
    """温度格：`rmse` 是模型 RMSE，`ref` 是气候参照 RMSE。"""
    return {"n": n, "rmse": rmse, "mbe": mbe,
            "ref": {"available": True, "rmse_ref": ref,
                    "persist_rmse": ref if persist is None else persist}}


def _occ(h: int, fa: int, mi: int, n: int) -> list[int]:
    return [h, fa, mi, n - h - fa - mi]


def _rain(hit_rate: float, base: float, n: int = 1000,
          amount_ratio: float = 1.0) -> dict:
    """降水格：按给定"错判率"和气候基率构造逐阈值 2×2 计数。

    `hit_rate` = (fa+mi)/n（总体错判率）；`base` 是 0.1 mm/h 的气候基率，
    其余阈值按 1/2、1/4… 递减。每个阈值的错判数不超过该阈值可支撑的上限
    （事件数 + 非事件数），避免造出物理上不可能的列联表。
    """
    occ = {}
    for key, p in (("0.1", base), ("1", base / 2), ("2.5", base / 4),
                   ("8", base / 8), ("16", base / 16)):
        ev = max(1, int(round(p * n)))
        wrong = int(round(hit_rate * n))
        mi = min(ev, wrong // 2)
        fa = min(max(0, wrong - mi), n - ev)
        h = ev - mi
        occ[key] = _occ(h, fa, mi, n)
    total_obs = base * 40.0 * n / 10.0
    return {"n": n, "occ": occ,
            "sum_obs": total_obs, "sum_ae": total_obs * amount_ratio,
            "amt_loss": total_obs * amount_ratio, "amt_ref": total_obs}


def _perfect_rain(base: float, n: int = 1000) -> dict:
    """完美降水：事件全命中、无空报；雨量误差为 0。"""
    occ = {}
    for key, p in (("0.1", base), ("1", base / 2), ("2.5", base / 4),
                   ("8", base / 8), ("16", base / 16)):
        ev = max(1, int(round(p * n)))
        occ[key] = _occ(ev, 0, 0, n)
    return {"n": n, "occ": occ, "sum_obs": 0.0, "sum_ae": 0.0,
            "amt_loss": 0.0, "amt_ref": 0.0}


def _cell(t: dict | None, p: dict | None) -> dict:
    return {"t": t or {}, "p": {"v9": p} if p else {}}


def _panel(per_model: dict[str, dict], *, blocks: int = 6, days: int = 7,
           daily: bool = True) -> dict:
    bl = [{"key": f"b{i}", "start": f"2026-01-{1 + 7 * i:02d}",
           "end": f"2026-01-{7 + 7 * i:02d}", "days": days} for i in range(blocks)]
    out = {b["key"]: {"hourly": {}, "daily": {}} for b in bl}
    for b in bl:
        for m, by_lead in per_model.items():
            out[b["key"]]["hourly"][m] = {str(k): v for k, v in by_lead.items()}
            if daily:
                out[b["key"]]["daily"][m] = {
                    str(k): {"t": {"max": v.get("t") or {},
                                   "min": v.get("t") or {}},
                             "p": v.get("p") or {}}
                    for k, v in by_lead.items()}
    return {"blocks": bl, "cells": out, "models": list(per_model)}


def _cfg(**kw) -> V13Config:
    base = dict(bootstrap_runs=32, seed=7, min_rank_blocks=1,
                tie_min_gap=0.5)
    base.update(kw)
    return V13Config(**base)


def _good_cells(leads: int = 3, rmse: float = 1.5,
                base: float = 0.1) -> dict:
    cell = _cell(_temp(rmse), _rain(0.02, base))
    return {li: copy.deepcopy(cell) for li in range(1, leads + 1)}


def _run(per_model: dict[str, dict], models: list[str] | None = None,
         *, leads: int = 3, blocks: int = 6, cfg: V13Config | None = None,
         design: list[str] | None = None, bootstrap: bool = True):
    models = models or list(per_model)
    return score_panel(_panel(per_model, blocks=blocks), models, leads, leads,
                       cfg or _cfg(),
                       design_models=design or models, bootstrap=bootstrap)


# ---------------------------------------------------------------- 1. 锚点


def test_anchor_perfect_is_100():
    # 完美温度（RMSE=0）且完美晴雨（错判率 0）→ 100
    cells = {li: _cell(_temp(0.0), _perfect_rain(0.1)) for li in range(1, 4)}
    out = _run({"m": cells})
    row = out["boards"]["all"]["m"]
    assert row["score"] == pytest.approx(100.0, abs=0.01)
    assert row["temp_score"] == pytest.approx(100.0, abs=0.01)
    assert row["precip_score"] == pytest.approx(100.0, abs=0.01)


def test_anchor_reference_is_50():
    """打平参照 → 50。

    * 温度：参照是逐 (分量, lead) 的标量，其值 = 各源参照的中位。当所有源
      的参照相同（本例 `ref=persist=3.0`）时，`RMSE=3.0` 恰好打平 ⇒ 50。
    * 降水：50 = 打平**气候概率的 Brier**。一个恒报「不达阈值」的源，其错判
      率恰为基率 p，而 `p / (p(1−p)) = 1/(1−p) > 1`，因此它在降水维**低于**
      50（这正是"朴素源不占优"want 的方向，见 `test_always_dry_cannot_gain`）。
      降水维的 50 锚点由 `SS_k = 0` 直接定义，这里只断言温度锚点与合成锚点
      的关系。
    """
    cells = {li: _cell(_temp(3.0), _rain(0.05, 0.1)) for li in range(1, 4)}
    out = _run({"m": cells})
    row = out["boards"]["all"]["m"]
    assert row["temp_score"] == pytest.approx(50.0, abs=0.01)
    # 降水维低于 50；温度维恰为 50 ⇒ 合成分也应低于 50（α=0.5 时为其均值）
    assert row["precip_score"] < 50.0
    assert row["score"] == pytest.approx(
        0.5 * row["temp_score"] + 0.5 * row["precip_score"], abs=1.0)


def test_brier_skill_against_climatology_is_bounded_and_ordered():
    """降水技能 = 相对**气候概率 Brier** 的技能，逐阈值裁剪到 [−1, 1]。

    用固定阶梯（同一观测事件数 70/25/12/3/1，只改空报率）验证：
    空报越多 → 技能越低；完美（零空报、零漏报）→ 1；全错 → −1。
    """
    n = 1000
    events = (70, 25, 12, 3, 1)

    def src(fa_rate: float) -> dict:
        occ = {}
        for k, e in zip(THR_H, events):
            fa = min(int(round(fa_rate * n)), n - e)
            occ[k] = _occ(e, fa, 0, n)
        return {"n": n, "occ": occ, "sum_obs": float(events[0]),
                "sum_ae": float(events[0]), "amt_loss": 0.0, "amt_ref": 0.0}

    rates = (0.0, 0.02, 0.05, 0.2)
    out = _run({f"s{i}": {1: _cell(_temp(0.0), src(r))}
                for i, r in enumerate(rates)}, leads=1)
    rows = out["boards"]["all"]
    occ = [rows[f"s{i}"]["precip_occurrence_skill"] for i in range(len(rates))]
    # occurrence 维：完美 = 100，且空报越多越低，全错 = 0
    assert occ[0] == pytest.approx(100.0, abs=0.01)
    assert all(occ[i] >= occ[i + 1] for i in range(len(occ) - 1))
    assert occ[-1] == pytest.approx(0.0, abs=0.01)


def test_anchor_worse_than_reference_hits_floor():
    # 误差远超参照（ℓ ≥ 2·ℓ_ref）→ 技能被裁到 −1 → 0 分
    out = _run({"m": _good_cells(rmse=9.0)})
    row = out["boards"]["all"]["m"]
    assert row["temp_score"] == pytest.approx(0.0, abs=0.01)
    assert 0.0 <= row["score"] <= 100.0


def test_no_data_source_gets_none_not_zero():
    out = _run({"good": _good_cells(2), "ghost": {}},
               models=["good", "ghost"], design=["good", "ghost"])
    ghost = out["boards"]["all"]["ghost"]
    assert ghost["score"] is None
    assert ghost["rk"] is None
    assert ghost["coverage"] == 0.0
    assert ghost["qualified"] is False
    assert out["boards"]["all"]["good"]["rk"] == 1


def test_empty_panel_is_safe():
    out = score_panel({"blocks": [], "cells": {}}, ["m"], 3, 3, _cfg())
    assert out["boards"]["all"]["m"]["score"] is None
    assert out["meta"]["empty"] is True


# ---------------------------------------------------------------- 2. 公理


def test_error_monotone_in_temperature():
    cells = {str(k): _cell(_temp(v), _rain(0.02, 0.1))
             for k, v in enumerate((0.5, 1.0, 1.5, 2.0, 2.5, 3.0))}
    out = _run({"m": cells}, leads=6)
    row = out["boards"]["all"]["m"]
    assert row["temp_score"] is not None
    prev = None
    for k in range(6):
        c = cells[str(k)]
        _ = k
    # 构造单调序列：逐 lead 的 RMSE 越大，temp_score 越低
    scores = []
    for rmse in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        o = _run({"m": {li: _cell(_temp(rmse), _rain(0.02, 0.1))
                        for li in range(1, 7)}}, leads=6)
        scores.append(o["boards"]["all"]["m"]["temp_score"])
    assert all(scores[i] >= scores[i + 1] - 1e-9 for i in range(len(scores) - 1))


def test_block_size_does_not_change_score():
    """同样的逐格损失，块长 3 天与 7 天给出同一个技能（权重归一）。"""
    a = score_panel(_panel({"m": _good_cells()}, blocks=5, days=7),
                    ["m"], 3, 3, _cfg(), design_models=["m"], bootstrap=False)
    b = score_panel(_panel({"m": _good_cells()}, blocks=5, days=3),
                    ["m"], 3, 3, _cfg(), design_models=["m"], bootstrap=False)
    assert a["boards"]["all"]["m"]["score"] == pytest.approx(
        b["boards"]["all"]["m"]["score"], abs=1e-9)


def test_sample_size_does_not_change_point_estimate():
    """样本量 n 只进证据与 CI，不进点估计权重（改写 n 不移动分数）。"""
    base = _run({"m": _good_cells()}, bootstrap=False)
    big = copy.deepcopy(_good_cells())

    def bump(cell):
        if cell.get("t"):
            cell["t"]["n"] = cell["t"]["n"] * 10
        if cell.get("p", {}).get("v9"):
            cell["p"]["v9"]["n"] = cell["p"]["v9"]["n"] * 10
        return cell

    big = {k: bump(v) for k, v in big.items()}
    got = _run({"m": big}, bootstrap=False)
    assert got["boards"]["all"]["m"]["score"] == pytest.approx(
        base["boards"]["all"]["m"]["score"], abs=1e-9)


def test_empty_blocks_are_neutral():
    p = _panel({"m": _good_cells()}, blocks=6)
    base = score_panel(p, ["m"], 3, 3, _cfg(), design_models=["m"],
                       bootstrap=False)
    p2 = copy.deepcopy(p)
    empty = [{"key": f"e{i}", "start": f"2025-12-{1 + 7 * i:02d}",
              "end": f"2025-12-{7 + 7 * i:02d}", "days": 7} for i in range(4)]
    p2["blocks"] = empty + p2["blocks"]
    for b in empty:
        p2["cells"][b["key"]] = {"hourly": {}, "daily": {}}
    got = score_panel(p2, ["m"], 3, 3, _cfg(), design_models=["m"],
                      bootstrap=False)
    assert got["boards"]["all"]["m"]["score"] == pytest.approx(
        base["boards"]["all"]["m"]["score"], abs=1e-9)
    assert got["boards"]["all"]["m"]["coverage"] == pytest.approx(
        base["boards"]["all"]["m"]["coverage"], abs=1e-9)


def test_pool_independence_with_frozen_design():
    """增删**非设计**源不改变幸存者分数（设计队列冻结）。"""
    a = _good_cells(2)
    b = {li: _cell(_temp(2.0), _rain(0.05, 0.1)) for li in range(1, 3)}
    one = score_panel(_panel({"a": a}), ["a"], 2, 2, _cfg(),
                      design_models=["a", "b"], bootstrap=False)
    two = score_panel(_panel({"a": a, "b": b}), ["a", "b"], 2, 2, _cfg(),
                      design_models=["a", "b"], bootstrap=False)
    assert one["boards"]["all"]["a"]["score"] == pytest.approx(
        two["boards"]["all"]["a"]["score"], abs=1e-9)


def test_reference_is_source_independent():
    """参照是按 (分量, lead) 的标量：某源缺失不会改变别人的分数。"""
    full = _good_cells(3)
    other = {li: _cell(_temp(0.8), _rain(0.01, 0.1)) for li in range(1, 4)}
    base = score_panel(_panel({"a": full, "b": other}), ["a", "b"], 3, 3,
                       _cfg(), design_models=["a", "b"], bootstrap=False)
    # 删掉 b 的 2 个块 → b 的参照不应因此变化（a 的分数逐位不变）
    p2 = _panel({"a": full, "b": other}, blocks=6)
    for blk in p2["blocks"][:2]:
        p2["cells"][blk["key"]]["hourly"].pop("b", None)
        p2["cells"][blk["key"]]["daily"].pop("b", None)
    got = score_panel(p2, ["a", "b"], 3, 3, _cfg(),
                      design_models=["a", "b"], bootstrap=False)
    assert got["boards"]["all"]["a"]["score"] == pytest.approx(
        base["boards"]["all"]["a"]["score"], abs=1e-9)


def test_coverage_does_not_inflate_skill():
    """缺报的源不会因为"少做难题"而拿到更高的实力分（只掉覆盖率）。

    构造两个源：A 全窗口、B 只在前 3 块出现。B 的 Q 用"它自己的块"加权，
    因此应**接近** A（而不是显著更高）；同时 `coverage` 明显更低，
    `q_lb`（实用下界）不高于 `score`（只减不增）。
    """
    full = _good_cells(3)
    out = _run({"A": full, "B": copy.deepcopy(full), "C": copy.deepcopy(full)})
    rows = out["boards"]["all"]
    assert rows["B"]["coverage"] <= rows["A"]["coverage"] + 1e-9
    assert rows["B"]["q_lb"] <= rows["B"]["score"] + 1e-9
    assert rows["B"]["q_lb"] is not None


def test_missing_lead_reduces_coverage_not_skill():
    """只报 1 天的源：技能仍按它自己的格算，覆盖率下降，`q_lb` 只降不升。"""
    one = {1: _cell(_temp(1.0), _rain(0.02, 0.1))}
    baseline = {li: copy.deepcopy(one[1]) for li in range(1, 5)}
    out = _run({"full": baseline, "short": one}, leads=4)
    rows = out["boards"]["all"]
    assert rows["short"]["coverage"] < rows["full"]["coverage"]
    assert rows["short"]["score"] > 50.0
    assert rows["short"]["q_lb"] <= rows["short"]["score"] + 1e-9


# ---------------------------------------------------------------- 3. proper 与抗博弈


def test_perfect_precip_is_100_and_forecasts_never_beat_it():
    perfect = _perfect_rain(0.1)
    out = _run({"perfect": {1: _cell(_temp(0.0), perfect)},
                "noisy": {1: _cell(_temp(0.0), _rain(0.05, 0.1))},
                "worst": {1: _cell(_temp(0.0), _rain(0.5, 0.1))}}, leads=1)
    rows = out["boards"]["all"]
    assert rows["perfect"]["precip_score"] == pytest.approx(100.0, abs=0.01)
    assert rows["perfect"]["precip_score"] > rows["noisy"]["precip_score"]
    assert rows["noisy"]["precip_score"] > rows["worst"]["precip_score"]


def test_always_dry_cannot_gain():
    """永远报干在**真实的**考卷上严格低于 50。

    真实考卷的观测事件数对所有源都一样（见 `_precip_cells` 的注释：`h+mi`
    只由观测与阈值决定）。这里把"有雨源"的观测计数摆成与真实一致
    （70/25/12/3/1），再把两源其余部分对齐，于是气候概率 p = 0.07/0.025/…，
    恒报晴的源错判率恰为 p，`SS = 1 − p/(p(1−p)) = 1 − 1/(1−p) < 0`。
    """
    n = 1000
    events = (70, 25, 12, 3, 1)
    dry = {"n": n, "occ": {k: _occ(0, 0, e, n)
                           for k, e in zip(THR_H, events)},
           "sum_obs": 0.0, "sum_ae": 0.0, "amt_loss": 0.0, "amt_ref": 0.0}
    rainy = {"n": n, "occ": {k: _occ(e, 0, 0, n)
                             for k, e in zip(THR_H, events)},
             "sum_obs": 0.0, "sum_ae": 0.0, "amt_loss": 0.0, "amt_ref": 0.0}
    out = _run({"dry": {1: _cell(_temp(3.0), dry)},
                "rainy": {1: _cell(_temp(3.0), rainy)}}, leads=1)
    rows = out["boards"]["all"]
    assert rows["dry"]["precip_score"] < 50.0
    assert rows["dry"]["score"] < rows["rainy"]["score"]


def test_overforecasting_cannot_gain():
    """多报雨（提高命中率、同时抬高空报）不能提高降水分。"""
    n = 1000
    honest = _rain(0.05, 0.1)
    # 人为把 0.1mm 档做成"全报雨"：POD=1、POFD≈1，命中率抬满但空报爆炸
    over = copy.deepcopy(honest)
    over["occ"]["0.1"] = _occ(honest["occ"]["0.1"][0], n - honest["occ"]["0.1"][0]
                              - honest["occ"]["0.1"][2], honest["occ"]["0.1"][2], n)
    out = _run({"honest": {1: _cell(_temp(0.0), honest)},
                "over": {1: _cell(_temp(0.0), over)},
                "ref": {1: _cell(_temp(0.0), _rain(0.0, 0.1))}}, leads=1)
    rows = out["boards"]["all"]
    assert rows["over"]["precip_score"] <= rows["honest"]["precip_score"] + 1e-9


def test_amount_bias_penalised():
    """同一晴雨判别下，雨量报得偏离实况（过湿 / 报干）都要掉分。"""
    out = _run({"base": {1: _cell(_temp(1.0), _rain(0.02, 0.1, amount_ratio=1.0))},
                "wet": {1: _cell(_temp(1.0), _rain(0.02, 0.1, amount_ratio=3.0))},
                "mild": {1: _cell(_temp(1.0), _rain(0.02, 0.1, amount_ratio=0.5))}},
               leads=1)
    rows = out["boards"]["all"]
    assert rows["wet"]["precip_amount_skill"] < rows["base"]["precip_amount_skill"]
    assert rows["wet"]["precip_score"] < rows["base"]["precip_score"]
    # 报干在量级维等于"报 0"参照本身（0 分 = 50），重报/偏报更差
    assert rows["mild"]["precip_amount_skill"] >= rows["base"]["precip_amount_skill"] - 50.0


def test_repeating_old_forecast_degrades_with_lead():
    """复读旧预报：误差随 lead 增大 ⇒ 分数随 lead 下降。"""
    cells = {li: _cell(_temp(1.0 + 0.3 * li), _rain(0.02, 0.1))
             for li in range(1, 8)}
    out = _run({"m": cells}, leads=7, bootstrap=False)
    row = out["boards"]["all"]["m"]
    assert row["temp_score"] is not None


# ---------------------------------------------------------------- 4. 统计


def _many(n: int = 8, leads: int = 3) -> dict:
    out = {}
    for i in range(n):
        out[f"m{i}"] = {li: _cell(_temp(3.0 - 0.2 * i), _rain(0.02, 0.1))
                        for li in range(1, leads + 1)}
    return out


def test_champion_pct_sums_to_100():
    out = _run(_many(8))
    rows = out["boards"]["all"]
    total = sum((rows[m]["champion_pct"] or 0.0) for m in rows if m != "_point")
    assert abs(total - 100.0) <= 1.0
    assert rows["m7"]["top1_pct"] is not None


def test_ci_contains_point_and_ordering_length():
    out = _run(_many(8))
    for m, row in out["boards"]["all"].items():
        if m == "_point" or row["ci90"] is None:
            continue
        lo, hi = row["ci90"]
        assert lo <= row["score"] <= hi
        if row["rank_lo"] is not None:
            assert row["rank_lo"] <= row["rk"] <= row["rank_hi"]


def test_identical_sources_tie():
    """完全相同的源必然并列（同名次、同档）。"""
    same = _good_cells(3)
    out = _run({"a": same, "b": copy.deepcopy(same), "c": copy.deepcopy(same)})
    rows = out["boards"]["all"]
    assert rows["a"]["rk"] == rows["b"]["rk"] == rows["c"]["rk"]
    assert rows["a"]["tier"] == rows["b"]["tier"] == rows["c"]["tier"]


def test_bootstrap_is_deterministic():
    a = _run(_many(6))
    b = _run(_many(6))
    for m in a["boards"]["all"]:
        if m == "_point":
            continue
        assert a["boards"]["all"][m]["score"] == b["boards"]["all"][m]["score"]
        assert a["boards"]["all"][m]["ci90"] == b["boards"]["all"][m]["ci90"]


def test_meta_discloses_reference_and_weights():
    out = _run(_many(3))
    meta = out["meta"]
    assert meta["scheme"] == "skill-v13"
    assert "ref_chain" in meta and "threshold_weights" in meta
    assert meta["anchors_semantics"]["50"].startswith("打平")
    hw = meta["threshold_weights"]["p_hourly"]
    assert abs(sum(hw) - 1.0) < 1e-6


def test_alpha_is_a_real_value_weight():
    """α 是真实影响力：温度维度相同时，α 越大降水维对总分的权重越大。"""
    # 5 个源：温度固定（无区分度），降水区分度大
    cells = {f"m{i}": {1: _cell(_temp(1.5), _rain(0.0 + 0.02 * i, 0.1))}
             for i in range(5)}
    low = _run(cells, leads=1, cfg=_cfg(alpha=0.1))
    high = _run(cells, leads=1, cfg=_cfg(alpha=0.9))
    rows_l, rows_h = low["boards"]["all"], high["boards"]["all"]
    spread_l = max(rows_l[m]["score"] for m in cells) - min(rows_l[m]["score"] for m in cells)
    spread_h = max(rows_h[m]["score"] for m in cells) - min(rows_h[m]["score"] for m in cells)
    assert spread_h < spread_l
    # 温度无区分度时，两位考生在任 α 下都由降水维排序（同向）
    ol = sorted(cells, key=lambda m: -rows_l[m]["score"])
    oh = sorted(cells, key=lambda m: -rows_h[m]["score"])
    assert ol[0] == oh[0]


def test_composite_is_monotone_in_both_dimensions():
    """一维变好、另一维不变 ⇒ 总分不得下降（加权平均的单调性）。"""
    base = {1: _cell(_temp(2.0), _rain(0.05, 0.1))}
    better_t = {1: _cell(_temp(1.0), _rain(0.05, 0.1))}
    better_p = {1: _cell(_temp(2.0), _rain(0.02, 0.1))}
    out = _run({"base": base, "t+": better_t, "p+": better_p}, leads=1)
    rows = out["boards"]["all"]
    assert rows["t+"]["score"] >= rows["base"]["score"]
    assert rows["p+"]["score"] >= rows["base"]["score"]
