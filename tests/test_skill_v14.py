"""skill-v14（同一份考卷上的综合实力分 ``Q``）的性质断言。

锁的是**测量机制**，不是某一期真实榜单；全部使用合成面板，不读生产数据。
覆盖七类断言：

1. 锚点：打平参照 = 50、完美 = 100、无数据 = None、空面板安全；
2. 抗博弈：永远报干 < 50、多报雨不得分、雨量总量偏差受罚、零事件阈值退出；
3. 同一份考卷：短时效复制体（同卵截断）分数不虚高、覆盖只进 service_score；
4. 池无关：冻结设计队列下增删非设计源，幸存者分数逐位不变；
5. 单调性：温度误差越小分越高；
6. 统计：P(top-k) 合计 100%、CI 含点估计、同源并列、seed 可复现；
7. 披露：meta 给出方案、设计队列、基率、尺度、包络与参照说明。
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from weather_eval.score_v14 import V14Config, score_panel

THR_H = ("0.1", "1", "2.5", "8", "16")
TEMP_COMPS = ("t_hourly", "t_max", "t_min")


# ---------------------------------------------------------------- 合成面板


def _occ(ev_rate: float, mode: str, n: int = 1000) -> dict:
    """逐阈值 2×2 计数（允许小数，便于精确构造参照锚点）。

    mode: ``perfect`` 全对；``dry`` 永远报干；``ref`` 错判率恰为 p(1-p)
    （打平气候概率 Brier）；``good`` 有技巧；``over`` 多报雨。
    """
    out = {}
    for i, key in enumerate(THR_H):
        p = ev_rate / (2 ** i)
        ev = p * n
        if mode == "perfect":
            h, fa, mi = ev, 0.0, 0.0
        elif mode == "dry":
            h, fa, mi = 0.0, 0.0, ev
        elif mode == "ref":
            h, fa, mi = ev * 0.5, p * (1 - p) * n - ev * 0.5, ev * 0.5
        elif mode == "over":
            h, fa, mi = ev, min(n - ev, n * 0.30), 0.0
        else:  # good
            h, fa, mi = ev * 0.8, n * 0.02, ev * 0.2
        out[key] = [h, fa, mi, n - h - fa - mi]
    return out


def _cell_t(y: float, ref: float = 3.0, ref_mae: float = 2.0,
            n: int = 100) -> dict:
    """温度格：``y`` = 对数技能，RMSE = ref·exp(−y)。"""
    return {
        "n": n, "n_eff": n, "rmse": ref * float(np.exp(-y)),
        "mae": ref_mae * float(np.exp(-y)), "mbe": 0.0,
        "ref": {"available": True, "rmse_ref": ref,
                "persist_rmse": ref, "mae_ref": ref_mae,
                "persist_mae": ref_mae},
    }


def _cell_p(mode: str, *, e_dry: float = 1.5, n: int = 1000,
            ev_rate: float = 0.1, le_scale: float = 1.0,
            vol: float = 1.0, ev: float | None = None) -> dict:
    """降水格：构造 occ 计数 + 湿域对数误差 + 总量。"""
    if ev is None:
        occ = _occ(ev_rate, mode, n)
        sum_obs = 100.0
    else:
        # 指定事件数（用于构造干格 / 零事件阈值）
        occ = {}
        for i, key in enumerate(THR_H):
            e = ev / (2 ** i)
            if mode == "perfect":
                h, fa, mi = e, 0.0, 0.0
            elif mode == "dry":
                h, fa, mi = 0.0, 0.0, e
            elif mode == "over":
                h, fa, mi = e, min(n - e, n * 0.30), 0.0
            else:
                h, fa, mi = e * 0.8, n * 0.02, e * 0.2
            occ[key] = [h, fa, mi, n - h - fa - mi]
        sum_obs = 0.0 if ev <= 0 else 100.0
    if mode == "perfect":
        le, sf = 0.0, sum_obs
    elif mode == "dry":
        le, sf = e_dry, 0.0
    elif mode == "ref":
        le, sf = e_dry, sum_obs
    else:
        le, sf = e_dry * le_scale, sum_obs * vol
    return {
        "n": n, "n_eff": n, "occ": occ,
        "sum_obs": sum_obs, "sum_fcst": sf, "sum_ae": 10.0,
        "amt_log_err": le, "amt_log_err_ref": 0.5, "amt_q_ref": 1.0,
        "amt_n_wet": 100.0, "amt_mean_wet": 1.0,
    }


def _panel(per_model: dict[str, dict], *, blocks: int = 6, days: int = 7) -> dict:
    bl = [{"key": f"b{i}", "start": f"2026-01-{1 + 7 * i:02d}",
           "end": f"2026-01-{7 + 7 * i:02d}", "days": days}
          for i in range(blocks)]
    out = {b["key"]: {"hourly": {}, "daily": {}} for b in bl}
    for b in bl:
        for m, by_lead in per_model.items():
            out[b["key"]]["hourly"][m] = {
                str(k): v for k, v in by_lead.items()}
            out[b["key"]]["daily"][m] = {
                str(k): {"t": {"max": v["t"], "min": v["t"]},
                         "p": {"v9": v["p"]}}
                for k, v in by_lead.items()}
    return {"blocks": bl, "cells": out, "models": list(per_model)}


def _cfg(**kw) -> V14Config:
    base = dict(bootstrap_runs=24, seed=7, min_rank_blocks=1,
                tie_min_gap=0.0)
    base.update(kw)
    return V14Config(**base)


def _temp_ref(leads: int = 3) -> dict:
    return {c: [{"rmse": 3.0, "mae": 2.0} for _ in range(leads)]
            for c in TEMP_COMPS}


def _amt_ref(blocks: int = 6) -> dict:
    return {(t, k): 1.5 for t in ("hourly", "daily") for k in range(blocks)}


def _cells(y: float, mode: str, *, e_dry: float = 1.5, vol: float = 1.0,
           ev_rate: float = 0.1, ev: float | None = None) -> dict:
    return {li: {"t": _cell_t(y),
                 "p": _cell_p(mode, e_dry=e_dry, vol=vol,
                              ev_rate=ev_rate, ev=ev)}
            for li in range(1, 4)}


def _run(per_model: dict[str, dict], models: list[str] | None = None, *,
         leads: int = 3, blocks: int = 6, cfg: V14Config | None = None,
         design: list[str] | None = None, bootstrap: bool = False):
    models = models or list(per_model)
    return score_panel(
        _panel(per_model, blocks=blocks), models, leads, leads,
        cfg or _cfg(), design_models=design or models,
        temp_ref=_temp_ref(leads), amt_ref=_amt_ref(blocks),
        bootstrap=bootstrap)


# ---------------------------------------------------------------- 1. 锚点


def test_anchor_reference_is_50():
    per = {"ref": _cells(0.0, "ref"), "good": _cells(0.5, "good"),
           "dry": _cells(0.0, "dry"), "perfect": _cells(12.0, "perfect")}
    out = _run(per)
    rows = out["boards"]["all"]
    assert rows["ref"]["temp_score"] == pytest.approx(50.0, abs=0.01)
    assert rows["ref"]["precip_score"] == pytest.approx(50.0, abs=0.25)
    assert rows["ref"]["score"] == pytest.approx(50.0, abs=0.15)


def test_anchor_perfect_is_100():
    per = {"ref": _cells(0.0, "ref"), "good": _cells(0.5, "good"),
           "dry": _cells(0.0, "dry"), "perfect": _cells(12.0, "perfect")}
    out = _run(per)
    row = out["boards"]["all"]["perfect"]
    assert row["temp_score"] == pytest.approx(100.0, abs=0.01)
    assert row["precip_score"] == pytest.approx(100.0, abs=0.01)
    assert row["score"] == pytest.approx(100.0, abs=0.01)


def test_always_dry_below_50_and_below_good():
    per = {"ref": _cells(0.0, "ref"), "good": _cells(0.5, "good"),
           "dry": _cells(0.0, "dry")}
    out = _run(per)
    rows = out["boards"]["all"]
    assert rows["dry"]["precip_score"] < 50.0
    assert rows["dry"]["score"] < 50.0
    assert rows["dry"]["score"] < rows["good"]["score"]
    assert rows["good"]["score"] > 50.0


def test_no_data_source_gets_none_not_zero():
    per = {"good": _cells(0.5, "good"), "ghost": {}}
    out = _run(per, models=["good", "ghost"], design=["good", "ghost"])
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


# ---------------------------------------------------------------- 2. 抗博弈


def test_overforecasting_cannot_gain():
    per = {"good": _cells(0.5, "good"), "over": _cells(0.5, "over"),
           "ref": _cells(0.0, "ref")}
    out = _run(per)
    rows = out["boards"]["all"]
    assert rows["over"]["precip_score"] <= rows["good"]["precip_score"] + 1e-9
    assert rows["over"]["score"] <= rows["good"]["score"] + 1e-9


def test_amount_volume_bias_penalised():
    per = {"base": _cells(0.5, "good", vol=1.0),
           "wet": _cells(0.5, "good", vol=3.0),
           "ref": _cells(0.0, "ref")}
    out = _run(per)
    rows = out["boards"]["all"]
    assert rows["wet"]["precip_amount_skill"] < rows["base"]["precip_amount_skill"]
    assert rows["wet"]["precip_score"] < rows["base"]["precip_score"]


def test_dry_cell_false_alarm_penalised():
    # 一半块是干格（无观测事件）：空报的源应低于不空报的源
    def make(mode: str) -> dict:
        cells = {}
        for li in range(1, 4):
            cells[li] = {"t": _cell_t(0.5),
                         "p": _cell_p(mode, ev=0.0)}
        return cells

    # 手工构造：dry 块 ev=0，wet 块有事件
    def build(fa_dry: float) -> dict:
        cells = {}
        for li in range(1, 4):
            p = _cell_p("good", ev=0.0)
            if fa_dry > 0:
                for key in THR_H:
                    p["occ"][key] = [0.0, fa_dry * 1000.0, 0.0, 1000.0 - fa_dry * 1000.0]
            cells[li] = {"t": _cell_t(0.5), "p": p}
        return cells

    # 用两套面板分别跑干格空报 0 与 0.05
    def panel_with(fa_dry: float) -> dict:
        per = {}
        for m in ("clean", "alarm", "ref"):
            cells = {}
            for li in range(1, 4):
                if m == "clean":
                    p = _cell_p("good", ev=0.0)
                elif m == "alarm":
                    p = _cell_p("good", ev=0.0)
                    for key in THR_H:
                        p["occ"][key] = [0.0, fa_dry * 1000.0, 0.0,
                                         1000.0 - fa_dry * 1000.0]
                else:
                    p = _cell_p("ref", ev=0.0)
                cells[li] = {"t": _cell_t(0.5), "p": p}
            per[m] = cells
        return per

    # 全干面板没有可评阈值 → 降水维无证据；改为在湿面板里加一个干格块：
    # 用 4 个块，其中 2 个干格（ev=0），2 个湿格（有事件）
    def mixed(fa_dry: float) -> dict:
        per = {"clean": {}, "alarm": {}, "ref": {}}
        for m in per:
            per[m] = {}
            for li in range(1, 4):
                per[m][li] = {"t": _cell_t(0.5), "p": None}
        # 直接用 _panel 手工拼 4 块
        bl = [{"key": f"b{i}", "start": f"2026-01-{1 + 7 * i:02d}",
               "end": f"2026-01-{7 + 7 * i:02d}", "days": 7}
              for i in range(4)]
        out = {b["key"]: {"hourly": {}, "daily": {}} for b in bl}
        for bi, b in enumerate(bl):
            wet = bi >= 2
            for m in per:
                hh = {}
                for li in range(1, 4):
                    if wet:
                        p = _cell_p("good" if m != "ref" else "ref")
                    else:
                        if m == "clean":
                            p = _cell_p("good", ev=0.0)
                        elif m == "alarm":
                            p = _cell_p("good", ev=0.0)
                            for key in THR_H:
                                p["occ"][key] = [0.0, fa_dry * 1000.0, 0.0,
                                                 1000.0 - fa_dry * 1000.0]
                        else:
                            p = _cell_p("ref", ev=0.0)
                    hh[li] = {"t": _cell_t(0.5), "p": p}
                out[b["key"]]["hourly"][m] = {str(k): v for k, v in hh.items()}
                out[b["key"]]["daily"][m] = {
                    str(k): {"t": {"max": v["t"], "min": v["t"]},
                             "p": {"v9": v["p"]}}
                    for k, v in hh.items()}
        return {"blocks": bl, "cells": out, "models": list(per)}

    p = mixed(0.05)
    out = score_panel(p, ["clean", "alarm", "ref"], 3, 3, _cfg(),
                      design_models=["clean", "alarm", "ref"],
                      temp_ref=_temp_ref(3), amt_ref=_amt_ref(4),
                      bootstrap=False)
    rows = out["boards"]["all"]
    assert rows["alarm"]["precip_score"] < rows["clean"]["precip_score"]


def test_zero_event_threshold_does_not_give_free_full_marks():
    # 高阈值（16mm/h）在全部格都没有事件：该阈值必须退出考卷，而不是被
    # 1e-6 分母变成"没报雨 = 满分"。
    per = {"good": _cells(0.5, "good", ev_rate=0.05),
           "dry": _cells(0.0, "dry", ev_rate=0.05),
           "ref": _cells(0.0, "ref", ev_rate=0.05)}
    out = _run(per)
    meta = out["meta"]
    br = meta["base_rates"]["hourly"]
    assert br[-1] == 0.0  # 16 mm/h 无事件
    # 干格/无事件阈值不得把降水维抬到 100
    assert out["boards"]["all"]["dry"]["precip_score"] < 50.0
    assert out["boards"]["all"]["good"]["precip_score"] < 100.0


# ---------------------------------------------------------------- 3. 同一份考卷


def test_twin_truncation_invariance():
    """同一份预报只保留前 2 天，分数不应显著抬高（覆盖只降不升分）。"""
    full = {}
    for li in range(1, 4):
        full[li] = {"t": _cell_t(0.6 - 0.1 * li),
                    "p": _cell_p("good")}
    per = {"a": full, "b": _cells(0.4, "good"), "c": _cells(0.2, "good")}
    twin = {li: copy.deepcopy(v) for li, v in full.items() if li <= 2}
    per2 = dict(per)
    per2["a_twin"] = twin
    out_full = _run(per, models=["a", "b", "c"], design=["a", "b", "c"])
    out_twin = _run(per2, models=["a", "a_twin", "b", "c"],
                    design=["a", "b", "c"])
    qa = out_full["boards"]["all"]["a"]["score"]
    qt = out_twin["boards"]["all"]["a_twin"]["score"]
    assert abs(qt - qa) < 1.0
    assert out_twin["boards"]["all"]["a_twin"]["coverage"] < \
        out_full["boards"]["all"]["a"]["coverage"]
    assert out_twin["boards"]["all"]["a_twin"]["service_score"] < \
        out_twin["boards"]["all"]["a_twin"]["score"]


def test_pool_independence_with_frozen_design():
    per = {"a": _cells(0.5, "good"), "b": _cells(0.2, "good"),
           "c": _cells(0.9, "good")}
    one = _run(per, models=["a", "b"], design=["a", "b"])
    two = _run(per, models=["a", "b", "c"], design=["a", "b"])
    for m in ("a", "b"):
        assert one["boards"]["all"][m]["score"] == pytest.approx(
            two["boards"]["all"][m]["score"], abs=1e-9)
        assert one["boards"]["all"][m]["temp_score"] == pytest.approx(
            two["boards"]["all"][m]["temp_score"], abs=1e-9)


def test_changing_non_design_source_does_not_move_others():
    per = {"a": _cells(0.5, "good"), "b": _cells(0.2, "good"),
           "c": _cells(0.9, "good")}
    base = _run(per, models=["a", "b", "c"], design=["a", "b"])
    per2 = copy.deepcopy(per)
    per2["c"] = _cells(-0.5, "dry")
    got = _run(per2, models=["a", "b", "c"], design=["a", "b"])
    for m in ("a", "b"):
        assert base["boards"]["all"][m]["score"] == pytest.approx(
            got["boards"]["all"][m]["score"], abs=1e-9)


# ---------------------------------------------------------------- 4. 单调性


def test_temperature_monotone():
    per = {f"m{i}": _cells(y, "good") for i, y in enumerate((-1.0, 0.0, 0.5, 1.0))}
    out = _run(per)
    rows = out["boards"]["all"]
    vals = [rows[f"m{i}"]["temp_score"] for i in range(4)]
    assert all(vals[i] < vals[i + 1] for i in range(3))


def test_sample_size_does_not_change_point_estimate():
    per = {"a": _cells(0.5, "good"), "b": _cells(0.2, "good")}
    base = _run(per)
    per2 = copy.deepcopy(per)
    for b in per2.values():
        for cell in b.values():
            cell["t"]["n"] = cell["t"]["n"] * 10
            cell["t"]["n_eff"] = cell["t"]["n_eff"] * 10
            cell["p"]["n"] = cell["p"]["n"] * 10
            cell["p"]["n_eff"] = cell["p"]["n_eff"] * 10
    got = _run(per2)
    for m in ("a", "b"):
        assert base["boards"]["all"][m]["score"] == pytest.approx(
            got["boards"]["all"][m]["score"], abs=1e-9)


# ---------------------------------------------------------------- 5. 统计


def _many(n: int = 8) -> dict:
    return {f"m{i}": _cells(0.8 - 0.12 * i, "good" if i < 6 else "dry")
            for i in range(n)}


def test_champion_pct_sums_to_100_and_ci_contains_point():
    out = _run(_many(8), bootstrap=True)
    rows = out["boards"]["all"]
    total = sum((rows[m]["champion_pct"] or 0.0) for m in rows)
    assert abs(total - 100.0) <= 1.0
    for m, r in rows.items():
        if r["ci90"] is None:
            continue
        lo, hi = r["ci90"]
        assert lo <= r["score"] <= hi
        if r["rank_lo"] is not None:
            assert r["rank_lo"] <= r["rk"] <= r["rank_hi"]


def test_identical_sources_tie():
    same = _cells(0.5, "good")
    per = {"a": same, "b": copy.deepcopy(same), "c": copy.deepcopy(same)}
    out = _run(per, bootstrap=True)
    rows = out["boards"]["all"]
    assert rows["a"]["tier"] == rows["b"]["tier"] == rows["c"]["tier"]
    assert rows["a"]["tied"] and rows["b"]["tied"] and rows["c"]["tied"]


def test_bootstrap_is_deterministic():
    per = _many(6)
    a = _run(per, bootstrap=True)
    b = _run(per, bootstrap=True)
    for m in per:
        assert a["boards"]["all"][m]["score"] == b["boards"]["all"][m]["score"]
        assert a["boards"]["all"][m]["ci90"] == b["boards"]["all"][m]["ci90"]


def test_variance_parity_at_alpha_half():
    # 温度差异小、降水差异大：尺度标定后两维发布分的跨源 SD 应接近
    per = {}
    for i in range(8):
        t = 0.5 + 0.02 * i
        per[f"m{i}"] = _cells(t, "good" if i < 5 else "dry")
        # 让降水差异真正体现在 y 上：用不同 ev_rate / vol
        for li in range(1, 4):
            per[f"m{i}"][li]["p"] = _cell_p(
                "good" if i < 5 else "dry", vol=1.0 + 0.15 * i,
                ev_rate=0.08 + 0.01 * i)
    out = _run(per, cfg=_cfg())
    rows = out["boards"]["all"]
    qt = np.array([rows[m]["temp_score"] for m in per], dtype=float)
    qp = np.array([rows[m]["precip_score"] for m in per], dtype=float)
    sdt, sdp = float(np.std(qt)), float(np.std(qp))
    assert sdt > 0 and sdp > 0
    ratio = sdp / sdt
    assert 0.6 <= ratio <= 1.6


# ---------------------------------------------------------------- 6. 披露


def test_meta_discloses_v14_contract():
    out = _run(_many(4))
    meta = out["meta"]
    assert meta["scheme"] == "skill-v14"
    assert meta["design_models"] == ["m0", "m1", "m2", "m3"]
    assert "ref_chain" in meta and "base_rates" in meta
    assert meta["dimension_scale"]["temp"] > 0
    assert meta["dimension_scale"]["precip"] > 0
    assert meta["anchors_semantics"]["50"].startswith("打平")
    assert meta["envelope_lam"]["temp"] is not None
    assert meta["envelope_lam"]["precip"] is not None
    br = meta["base_rates"]["hourly"]
    assert len(br) == len(THR_H)
    assert all(0.0 <= x <= 1.0 for x in br)
