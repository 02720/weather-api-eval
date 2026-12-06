"""skill-v12（AFS 同台公平实力分）的性质断言。

锁的是**测量机制**，不是某一期真实榜单。设计依据见 `SCORING.md §17`；
本文件只依赖合成面板，不读生产数据。
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from weather_eval.score_v12 import V12Config, score_panel


def _rain(h: int, fa: int, mi: int, n: int) -> dict:
    """构造一档降水 `p.v9`（阈值与生产一致）。"""
    neg = n - h - fa - mi
    return {
        "n": n,
        "occ": {k: [h, fa, mi, neg] for k in ("0.1", "1", "2.5", "8", "16")},
        "amt_loss": 0.0,
        "amt_ref": 1.0,
        "events": h + mi,
    }


def _cell(t: dict | None, p: dict | None,
          amount: tuple[float, float] | None = None) -> dict:
    out = {"t": t or {}, "p": {"v9": p} if p else {}}
    if p is not None and amount is not None:
        out["p"]["amt_loss"], out["p"]["amt_ref"] = amount
        out["p"]["v9"]["amt_loss"], out["p"]["v9"]["amt_ref"] = amount
    return out


def _temp(rmse: float, ref: float, n: int = 100) -> dict:
    return {"n": n, "rmse": rmse, "mbe": 0.0,
            "ref": {"available": True, "rmse_ref": ref}}


def _panel(per_model: dict[str, dict], *, blocks: int = 6, days: int = 7,
           daily: bool = True) -> dict:
    """`per_model[m][lead] = cell`；同一 cell 复制到每个块。"""
    bl = [{"key": f"b{i}", "start": f"2026-01-{1 + 7 * i:02d}",
           "end": f"2026-01-{7 + 7 * i:02d}", "days": days}
          for i in range(blocks)]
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


def _cfg(**kw) -> V12Config:
    base = dict(bootstrap_runs=32, seed=7, min_rank_blocks=1,
                tier_min_diff=2.0)
    base.update(kw)
    return V12Config(**base)


def _default_cells(leads: int = 3) -> dict:
    good = _cell(_temp(0.0, 3.0), _rain(20, 0, 0, 100), amount=(0.0, 1.0))
    return {li: good for li in range(1, leads + 1)}


# ---------------------------------------------------------------- 锚点


def test_perfect_forecast_scores_100():
    out = score_panel(_panel({"m": _default_cells()}), ["m"], 3, 3, _cfg(),
                      design_models=["m"])
    row = out["boards"]["all"]["m"]
    assert row["score"] == pytest.approx(100.0, abs=0.01)
    assert row["skill_score"] == pytest.approx(100.0, abs=0.01)
    assert row["temp_score"] == pytest.approx(100.0, abs=0.01)
    assert row["precip_score"] == pytest.approx(100.0, abs=0.01)


def test_climate_forecast_is_50():
    # 温度 RMSE = 气候参照；降水 POD=POFD=0.5、频率偏差 1、雨量 MAE = 参照。
    cell = _cell(_temp(3.0, 3.0), _rain(10, 10, 10, 40), amount=(1.0, 1.0))
    out = score_panel(_panel({"m": {i: cell for i in range(1, 4)}}),
                      ["m"], 3, 3, _cfg(), design_models=["m"])
    row = out["boards"]["all"]["m"]
    assert row["score"] == pytest.approx(50.0, abs=0.01)
    assert row["skill_score"] == pytest.approx(50.0, abs=0.01)
    assert row["temp_score"] == pytest.approx(50.0, abs=0.01)
    assert row["precip_score"] == pytest.approx(50.0, abs=0.01)


def test_scores_never_negative_and_bounded():
    cells = {}
    for i, rmse in enumerate((0.0, 1.0, 3.0, 50.0)):
        for j, rain in enumerate(((0, 0, 100, 100), (100, 0, 0, 100),
                                  (0, 100, 0, 100), (50, 50, 50, 200))):
            cells[f"m{i}_{j}"] = {
                1: _cell(_temp(rmse, 3.0), _rain(*rain),
                         amount=(float(i), 1.0))}
    out = score_panel(_panel(cells), list(cells), 1, 1, _cfg(),
                      design_models=list(cells))
    for m, row in out["boards"]["all"].items():
        assert 0.0 - 1e-9 <= row["score"] <= 100.0 + 1e-9, (m, row)


def test_no_data_source_gets_none_not_zero():
    good = _default_cells(2)
    out = score_panel(_panel({"good": good}), ["good", "ghost"], 2, 2,
                      _cfg(), design_models=["good", "ghost"])
    ghost = out["boards"]["all"]["ghost"]
    assert ghost["score"] is None
    assert ghost["rk"] is None
    assert ghost["coverage"] == 0.0
    assert ghost["qualified"] is False
    assert out["boards"]["all"]["good"]["rk"] == 1


# ---------------------------------------------------------------- 公平性


def test_empty_blocks_do_not_change_scores():
    base_panel = _panel({"m": _default_cells(3)}, blocks=6)
    base = score_panel(base_panel, ["m"], 3, 3, _cfg(), design_models=["m"])

    p2 = copy.deepcopy(base_panel)
    empty = [{"key": f"e{i}", "start": f"2025-12-{1 + 7 * i:02d}",
              "end": f"2025-12-{7 + 7 * i:02d}", "days": 7}
             for i in range(4)]
    p2["blocks"] = empty + p2["blocks"]
    for b in empty:
        p2["cells"][b["key"]] = {"hourly": {}, "daily": {}}
    got = score_panel(p2, ["m"], 3, 3, _cfg(), design_models=["m"])
    assert got["boards"]["all"]["m"]["score"] == pytest.approx(
        base["boards"]["all"]["m"]["score"], abs=1e-9)
    assert got["boards"]["all"]["m"]["coverage"] == pytest.approx(
        base["boards"]["all"]["m"]["coverage"], abs=1e-9)


def test_late_join_is_bridged_not_penalized():
    # 两个全窗口源做锚点；目标源只保留后 6 个块（模拟晚接入）。
    full = _default_cells(3)
    other = {li: _cell(_temp(1.5, 3.0), _rain(12, 8, 8, 100),
                       amount=(0.8, 1.0))
             for li in range(1, 4)}
    p = _panel({"target": full, "a1": full, "a2": other}, blocks=9)
    base = score_panel(p, ["target", "a1", "a2"], 3, 3, _cfg(),
                       design_models=["target", "a1", "a2"])
    p2 = copy.deepcopy(p)
    for b in p2["blocks"][:3]:
        for tr in ("hourly", "daily"):
            p2["cells"][b["key"]][tr].pop("target", None)
    got = score_panel(p2, ["target", "a1", "a2"], 3, 3, _cfg(),
                      design_models=["target", "a1", "a2"])
    delta = abs(got["boards"]["all"]["target"]["score"]
                - base["boards"]["all"]["target"]["score"])
    assert delta <= 2.0


def test_pool_independence_with_frozen_design():
    a = _default_cells(2)
    b = {li: _cell(_temp(2.0, 3.0), _rain(8, 12, 12, 100),
                   amount=(1.2, 1.0))
         for li in range(1, 3)}
    one = score_panel(_panel({"a": a}), ["a"], 2, 2, _cfg(),
                      design_models=["a", "b"])
    two = score_panel(_panel({"a": a, "b": b}), ["a", "b"], 2, 2, _cfg(),
                      design_models=["a", "b"])
    assert one["boards"]["all"]["a"]["score"] == pytest.approx(
        two["boards"]["all"]["a"]["score"], abs=1e-9)


# ---------------------------------------------------------------- 覆盖/缺报


def test_coverage_identity_holds():
    cells = {
        1: _cell(_temp(1.0, 3.0), _rain(20, 0, 0, 100), amount=(0.0, 1.0)),
        2: _cell(_temp(3.0, 3.0), _rain(10, 10, 10, 100), amount=(1.0, 1.0)),
    }
    out = score_panel(_panel({"m": cells}, blocks=4), ["m"], 4, 4, _cfg(),
                      design_models=["m"])
    row = out["boards"]["all"]["m"]
    rhs = 50.0 + row["coverage"] * (row["skill_score"] - 50.0)
    assert row["score"] == pytest.approx(rhs, abs=0.01)


def test_missing_lead_is_climatology_50():
    # 源只报 1 天；2–4 天按 50（气候态）计入，而不是 0。
    one = {1: _default_cells(1)[1]}
    out = score_panel(_panel({"m": one}, blocks=4), ["m"], 4, 4, _cfg(),
                      design_models=["m"])
    row = out["boards"]["all"]["m"]
    assert row["coverage"] < 1.0
    assert row["score"] > 50.0
    assert row["skill_score"] == pytest.approx(100.0, abs=0.01)


def test_sample_size_does_not_change_score():
    a = {1: _cell(_temp(1.0, 3.0, n=100), _rain(10, 5, 5, 100),
                  amount=(0.5, 1.0))}
    b = {1: _cell(_temp(1.0, 3.0, n=1000), _rain(100, 50, 50, 1000),
                  amount=(0.5, 1.0))}
    out_a = score_panel(_panel({"a": a}, blocks=4), ["a"], 1, 1, _cfg(),
                        design_models=["a"])
    out_b = score_panel(_panel({"b": b}, blocks=4), ["b"], 1, 1, _cfg(),
                        design_models=["b"])
    assert out_a["boards"]["all"]["a"]["score"] == pytest.approx(
        out_b["boards"]["all"]["b"]["score"], abs=1e-9)


# ---------------------------------------------------------------- 温度/降水机制


def test_temperature_monotone_in_error():
    cells = {f"m{e}": {1: _cell(_temp(float(e), 3.0),
                                _rain(10, 5, 5, 100), amount=(0.5, 1.0))}
             for e in (0.5, 1.0, 2.0, 4.0)}
    out = score_panel(_panel(cells, blocks=4), list(cells), 1, 1, _cfg(),
                      design_models=list(cells))
    vals = [out["boards"]["all"][m]["temp_score"]
            for m in ("m0.5", "m1.0", "m2.0", "m4.0")]
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))


def test_precip_overforecast_cannot_gain():
    # 同一 POD/漏报，空报更多（BIAS 2.0 vs 1.0）不得更高。
    calibrated = _cell(_temp(1.0, 3.0), _rain(10, 10, 10, 100),
                       amount=(0.5, 1.0))
    over = _cell(_temp(1.0, 3.0), _rain(10, 30, 10, 100),
                 amount=(0.5, 1.0))
    out = score_panel(_panel({"cal": {1: calibrated}, "over": {1: over}},
                             blocks=4),
                      ["cal", "over"], 1, 1, _cfg(),
                      design_models=["cal", "over"])
    assert out["boards"]["all"]["over"]["precip_score"] <= \
        out["boards"]["all"]["cal"]["precip_score"] + 1e-9


def test_rare_threshold_gets_lower_evidence_weight():
    # 16 mm/h 只有 2 个事件；1 mm/h 有 80 个。权重必须随事件数下降。
    rare = _rain(0, 0, 2, 100)
    common = _rain(20, 10, 20, 100)
    cell = _cell(_temp(1.0, 3.0), common)
    cell["p"]["v9"]["occ"]["16"] = rare["occ"]["16"]
    out = score_panel(_panel({"m": {1: cell}}, blocks=4), ["m"], 1, 1, _cfg(),
                      design_models=["m"])
    w = out["meta"]["hourly_threshold_weights"]
    i1 = out["meta"]["hourly_thresholds"].index(1.0)
    i16 = out["meta"]["hourly_thresholds"].index(16.0)
    assert w[i16] < w[i1]


# ---------------------------------------------------------------- 统计发布


def test_ci_contains_point_and_l_star_bounded():
    out = score_panel(_panel({"m": _default_cells(4)}, blocks=6),
                      ["m"], 4, 4, _cfg(bootstrap_runs=48),
                      design_models=["m"])
    row = out["boards"]["all"]["m"]
    assert row["ci90"] is not None
    lo, hi = row["ci90"]
    assert lo <= row["score"] <= hi
    assert 0 <= row["l_star"] <= 4


def test_full_horizon_includes_long_leads():
    """1–16 天全时效进一个榜；长时效坏预报会拉低全时效分。"""
    good = _cell(_temp(1.0, 3.0), _rain(20, 0, 0, 100), amount=(0.0, 1.0))
    bad = _cell(_temp(4.0, 3.0), _rain(0, 0, 20, 100), amount=(2.0, 1.0))
    long_good = {li: (good if li <= 10 else bad) for li in range(1, 13)}
    short_only = {li: good for li in range(1, 11)}
    p = _panel({"long": long_good, "short": short_only}, blocks=6)
    out = score_panel(p, ["long", "short"], 12, 12, _cfg(),
                      design_models=["long", "short"])
    long_row = out["boards"]["all"]["long"]
    short_row = out["boards"]["all"]["short"]
    # 全时效：长时效坏预报会拉低 long 的全时效分；short 缺 11–12 天只降覆盖
    assert long_row["score"] < short_row["score"]
    assert long_row["coverage"] > short_row["coverage"]


def test_tiers_are_monotone_and_max_four():
    cells = {f"m{i}": {1: _cell(_temp(float(i), 6.0),
                                _rain(20, 0, 0, 100), amount=(0.0, 1.0))}
             for i in range(0, 10)}
    out = score_panel(_panel(cells, blocks=4), list(cells), 1, 1, _cfg(),
                      design_models=list(cells))
    rows = [out["boards"]["all"][m] for m in cells]
    ranked = sorted(rows, key=lambda r: -r["score"])
    tiers = [r["tier"] for r in ranked]
    assert all(t is not None for t in tiers)
    assert len(set(tiers)) <= 4
    # 档位字母必须随分数单调（A ≤ B ≤ C ≤ D）
    assert tiers == sorted(tiers)
