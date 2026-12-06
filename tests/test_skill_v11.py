"""skill-v11（CFU 单榜）的性质断言。

锁的是**测量机制**，不是某一期真实榜单。设计依据
`docs/single-board-cfu-design.md`；本文件只依赖合成面板。
"""
from __future__ import annotations

import numpy as np
import pytest

from weather_eval.score_v11 import (
    CFUConfig,
    balanced_occurrence_utility,
    score_panel,
    temp_utility,
)


def _rain(h: int, fa: int, mi: int, n: int) -> dict:
    """构造一档 `p.v9`，阈值与生产一致（0.1/1/2.5/8/16）。"""
    neg = n - h - fa - mi
    return {
        "n": n,
        "occ": {
            "0.1": [h, fa, mi, neg],
            "1": [h, fa, mi, neg],
            "2.5": [h, fa, mi, neg],
            "8": [h, fa, mi, neg],
            "16": [h, fa, mi, neg],
        },
        "occ_loss": (fa + mi) / n,
        "occ_ref": (h + mi) / n,
        "amt_loss": 0.0,
        "amt_ref": 0.0,
        "events": h + mi,
    }


def _cell(t: dict | None, p: dict | None, track: str = "hourly") -> dict:
    if track == "hourly":
        return {"t": t or {}, "p": {"v9": p} if p else {}}
    return {"t": {"max": t or {}, "min": t or {}}, "p": {"v9": p} if p else {}}


def _panel(per_model: dict[str, dict], *, blocks: int = 4, days: int = 7,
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


def _cfg(**kw) -> CFUConfig:
    base = dict(bootstrap_runs=48, seed=7)
    base.update(kw)
    return CFUConfig(**base)


# ---------------------------------------------------------------- 函数层


def test_temp_utility_anchors():
    assert float(temp_utility(0.0)) == pytest.approx(1.0)
    assert float(temp_utility(2.0)) == pytest.approx(0.5)
    assert float(temp_utility(4.0)) == pytest.approx(0.2)
    # 有界、单调
    vals = [float(temp_utility(x)) for x in (0, 0.5, 1, 2, 3, 5, 10, 100)]
    assert vals[0] == pytest.approx(1.0)
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))
    assert all(0.0 < v <= 1.0 for v in vals)


def test_balanced_occurrence_utility_anchors():
    # 完美
    u = float(balanced_occurrence_utility(10, 0, 10, 90))
    assert u == pytest.approx(1.0)
    # 永远报雨：有雨全中，无雨全空
    u = float(balanced_occurrence_utility(10, 90, 10, 90))
    assert u == pytest.approx(0.5)
    # 永远报晴：有雨全漏，无雨全对
    u = float(balanced_occurrence_utility(0, 0, 10, 90))
    assert u == pytest.approx(0.5)
    # 完全反着报
    u = float(balanced_occurrence_utility(0, 90, 10, 90))
    assert u == pytest.approx(0.0)


# ---------------------------------------------------------------- 端点


def test_perfect_forecast_scores_100():
    cell = _cell({"n": 100, "rmse": 0.0, "mbe": 0.0},
                 _rain(20, 0, 0, 100))
    out = score_panel(_panel({"m": {1: cell}}), ["m"], 1, 1, _cfg(),
                      design_models=["m"])
    row = out["boards"]["all"]["m"]
    assert row["score"] == pytest.approx(100.0, abs=0.01)
    assert row["temp_score"] == pytest.approx(100.0, abs=0.01)
    assert row["precip_score"] == pytest.approx(100.0, abs=0.01)


def test_all_wrong_is_zero_not_negative():
    # 温度误差极大；降水全部空报/漏报（永远报雨且无雨，或永远报晴且有雨）
    bad = _cell({"n": 100, "rmse": 1e4, "mbe": 0.0},
                _rain(0, 100, 0, 100))  # 全部空报，零命中
    out = score_panel(_panel({"bad": {1: bad}}), ["bad"], 1, 1, _cfg(),
                      design_models=["bad"])
    row = out["boards"]["all"]["bad"]
    assert 0.0 <= row["score"] <= 100.0
    assert row["score"] < 1.0
    assert row["gap_to_perfect"] > 99.0


def test_scores_never_negative_for_any_cell():
    cells = {}
    for i, rmse in enumerate((0.0, 1.0, 2.0, 5.0, 50.0)):
        for j, rain in enumerate(((0, 0, 100, 100), (100, 0, 0, 100),
                                  (0, 100, 0, 100), (50, 50, 50, 100))):
            cells[f"m{i}_{j}"] = {1: _cell({"n": 100, "rmse": rmse, "mbe": 0.0},
                                           _rain(*rain))}
    out = score_panel(_panel(cells), list(cells), 1, 1, _cfg(),
                      design_models=list(cells))
    for m, row in out["boards"]["all"].items():
        assert 0.0 - 1e-9 <= row["score"] <= 100.0 + 1e-9, (m, row)


# ---------------------------------------------------------------- 覆盖/缺测


def test_missing_forecast_is_zero_utility_not_dropped():
    full = _cell({"n": 100, "rmse": 0.0, "mbe": 0.0}, _rain(20, 0, 0, 100))
    # 两个块：源只在 b0 有预报，b1 缺报
    bl = [{"key": "b0", "start": "2026-01-01", "end": "2026-01-07", "days": 7},
          {"key": "b1", "start": "2026-01-08", "end": "2026-01-14", "days": 7}]
    daily_full = {"t": {"max": full.get("t") or {}, "min": full.get("t") or {}},
                  "p": full.get("p") or {}}
    # `ref` 是设计队列里全程在线的源：它证明 b1 有目标案例，从而把 m 的
    # 缺报计入覆盖，而不是把 b1 从目标总体里删掉。
    panel = {"blocks": bl, "cells": {
        "b0": {"hourly": {"m": {"1": full}, "ref": {"1": full}},
               "daily": {"m": {"1": daily_full}, "ref": {"1": daily_full}}},
        "b1": {"hourly": {"m": {}, "ref": {"1": full}},
               "daily": {"m": {}, "ref": {"1": daily_full}}},
    }}
    out = score_panel(panel, ["m"], 1, 1, _cfg(), design_models=["m", "ref"])
    row = out["boards"]["all"]["m"]
    # 覆盖约为一半，缺报不按完美补位
    assert row["coverage"] == pytest.approx(0.5, abs=0.05)
    assert row["score"] == pytest.approx(50.0, abs=5.0)
    # 条件效用仍接近 100
    assert row["u_cond"] == pytest.approx(1.0, abs=0.01)


def test_coverage_is_not_multiplied_twice():
    """CFU/100 == coverage × cond 必须逐位成立。"""
    cell = _cell({"n": 100, "rmse": 1.0, "mbe": 0.0}, _rain(10, 2, 3, 100))
    out = score_panel(_panel({"m": {1: cell}}), ["m"], 1, 1, _cfg(),
                      design_models=["m"])
    row = out["boards"]["all"]["m"]
    lhs = row["score"] / 100.0
    rhs = row["coverage"] * row["u_cond"]
    assert lhs == pytest.approx(rhs, abs=1e-9)


def test_truncating_leads_does_not_raise_service_score():
    """只发前 H 天不得让服务分上升。"""
    cells = {1: _cell({"n": 100, "rmse": 1.0, "mbe": 0.0}, _rain(10, 2, 3, 100)),
             2: _cell({"n": 100, "rmse": 4.0, "mbe": 0.0}, _rain(3, 8, 9, 100)),
             3: _cell({"n": 100, "rmse": 8.0, "mbe": 0.0}, _rain(1, 10, 10, 100))}
    panel = _panel({"m": cells}, blocks=2)
    full = score_panel(panel, ["m"], 3, 3, _cfg(), design_models=["m"])
    cut = {1: cells[1]}
    cut_panel = _panel({"m": cut}, blocks=2)
    cut_out = score_panel(cut_panel, ["m"], 3, 3, _cfg(), design_models=["m"])
    assert cut_out["boards"]["all"]["m"]["score"] <= full["boards"]["all"]["m"]["score"] + 1e-9


# ---------------------------------------------------------------- 权重/池


def test_sample_size_does_not_change_score_when_coverage_is_complete():
    """样本量本身不是权重：完全覆盖时，n 放大 10 倍分数不变。"""
    a = {1: _cell({"n": 100, "rmse": 1.0, "mbe": 0.0}, _rain(10, 2, 3, 100))}
    b = {1: _cell({"n": 1000, "rmse": 1.0, "mbe": 0.0}, _rain(100, 20, 30, 1000))}
    out_a = score_panel(_panel({"a": a}), ["a"], 1, 1, _cfg(), design_models=["a"])
    out_b = score_panel(_panel({"b": b}), ["b"], 1, 1, _cfg(), design_models=["b"])
    ra = out_a["boards"]["all"]["a"]
    rb = out_b["boards"]["all"]["b"]
    assert ra["coverage"] == pytest.approx(1.0)
    assert rb["coverage"] == pytest.approx(1.0)
    assert ra["temp_score"] == pytest.approx(rb["temp_score"], abs=1e-9)
    assert ra["precip_score"] == pytest.approx(rb["precip_score"], abs=1e-9)


def test_pool_independence_with_frozen_design():
    a = {1: _cell({"n": 100, "rmse": 1.0, "mbe": 0.0}, _rain(10, 2, 3, 100))}
    b = {1: _cell({"n": 100, "rmse": 3.0, "mbe": 0.0}, _rain(3, 8, 9, 100))}
    one = score_panel(_panel({"a": a}), ["a"], 1, 1, _cfg(), design_models=["a", "b"])
    two = score_panel(_panel({"a": a, "b": b}), ["a", "b"], 1, 1, _cfg(),
                      design_models=["a", "b"])
    assert one["boards"]["all"]["a"]["score"] == pytest.approx(
        two["boards"]["all"]["a"]["score"], abs=1e-9)


def test_precip_dry_and_wet_both_50():
    dry = _cell({"n": 100, "rmse": 2.0, "mbe": 0.0}, _rain(0, 0, 20, 100))
    wet = _cell({"n": 100, "rmse": 2.0, "mbe": 0.0}, _rain(20, 80, 0, 100))
    out = score_panel(_panel({"dry": {1: dry}, "wet": {1: wet}}),
                      ["dry", "wet"], 1, 1, _cfg(),
                      design_models=["dry", "wet"])
    rows = out["boards"]["all"]
    assert rows["dry"]["precip_score"] == pytest.approx(50.0, abs=1e-6)
    assert rows["wet"]["precip_score"] == pytest.approx(50.0, abs=1e-6)


def test_monotone_in_temperature_error():
    cells = {f"m{e}": {1: _cell({"n": 100, "rmse": float(e), "mbe": 0.0},
                                _rain(10, 2, 3, 100))}
             for e in (0.5, 1.0, 2.0, 4.0)}
    out = score_panel(_panel(cells), list(cells), 1, 1, _cfg(),
                      design_models=list(cells))
    vals = [out["boards"]["all"][m]["temp_score"] for m in ("m0.5", "m1.0", "m2.0", "m4.0")]
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))


def test_l_star_and_ci_present_with_bootstrap():
    cells = {1: _cell({"n": 100, "rmse": 1.0, "mbe": 0.0}, _rain(20, 0, 0, 100)),
             2: _cell({"n": 100, "rmse": 1.2, "mbe": 0.0}, _rain(18, 1, 2, 100))}
    out = score_panel(_panel({"m": cells}), ["m"], 2, 2, _cfg(),
                      design_models=["m"])
    row = out["boards"]["all"]["m"]
    assert row["ci90"] is not None
    assert row["l_star"] is not None
    assert 0 <= row["l_star"] <= 2


def test_no_bootstrap_returns_point_estimates():
    cell = {1: _cell({"n": 100, "rmse": 1.0, "mbe": 0.0}, _rain(10, 2, 3, 100))}
    out = score_panel(_panel({"m": cell}), ["m"], 1, 1, _cfg(),
                      design_models=["m"], bootstrap=False)
    row = out["boards"]["all"]["m"]
    assert row["score"] is not None
    assert row["ci90"] is None


def test_no_data_source_does_not_get_rank_or_zero_score():
    """“从未上线”不得被写成 0 分或最后一名。"""
    good = _cell({"n": 100, "rmse": 1.0, "mbe": 0.0}, _rain(20, 0, 0, 100))
    out = score_panel(_panel({"good": {1: good}}), ["good", "ghost"], 1, 1,
                      _cfg(), design_models=["good", "ghost"])
    rows = out["boards"]["all"]
    assert rows["ghost"]["score"] is None
    assert rows["ghost"]["rk"] is None
    assert rows["ghost"]["coverage"] == 0.0
    assert rows["good"]["rk"] == 1


def test_panel_stats_coverage_is_used_when_present():
    """块内日覆盖份额：有 stats 时按“有数据天数 / 最全源”计，不能用记录条数。"""
    full = _cell({"n": 100, "rmse": 1.0, "mbe": 0.0}, _rain(20, 0, 0, 100))
    panel = _panel({"a": {1: full}, "b": {1: full}}, blocks=2)
    panel["stats"] = {
        b["key"]: {"days_h": {"a": 7, "b": 7}, "days_d": {"a": 7, "b": 7}}
        for b in panel["blocks"]
    }
    # b 的 record 数放大 10 倍，但覆盖天数相同 ⇒ 覆盖必须相同
    panel["cells"][panel["blocks"][0]["key"]]["hourly"]["b"]["1"]["p"]["v9"]["n"] *= 10
    out = score_panel(panel, ["a", "b"], 1, 1, _cfg(), design_models=["a", "b"])
    rows = out["boards"]["all"]
    assert rows["a"]["coverage"] == pytest.approx(rows["b"]["coverage"], abs=1e-9)
    assert rows["a"]["coverage"] == pytest.approx(1.0)


def test_hourly_and_daily_views_use_their_own_dimensions():
    """hourly 榜的温度必须来自逐小时，daily 榜必须来自 Tmax/Tmin。"""
    h = _cell({"n": 100, "rmse": 0.5, "mbe": 0.0}, _rain(20, 0, 0, 100))
    d = {"t": {"max": {"n": 50, "rmse": 4.0, "mbe": 0.0},
               "min": {"n": 50, "rmse": 4.0, "mbe": 0.0}},
         "p": h.get("p") or {}}
    panel = _panel({}, daily=False)
    for b in panel["blocks"]:
        panel["cells"][b["key"]]["hourly"]["m"] = {"1": h}
        panel["cells"][b["key"]]["daily"]["m"] = {"1": d}
    out = score_panel(panel, ["m"], 1, 1, _cfg(), design_models=["m"])
    h_t = out["boards"]["hourly"]["m"]["temp_score"]
    d_t = out["boards"]["daily"]["m"]["temp_score"]
    a_t = out["boards"]["all"]["m"]["temp_score"]
    assert h_t > d_t
    # 总榜温度 = (小时 + 日最高 + 日最低)/3；日视图 = (Tmax+Tmin)/2，
    # 所以 all 在两者之间且严格小于小时、严格大于日。
    assert d_t < a_t < h_t
