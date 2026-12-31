"""skill-v15：全谱降水 + 时间连续性 + 单一综合分的性质断言。

全部使用合成面板/合成 PairTable，不读生产数据；锁住第一性原理不变量：
1. 锚点：完美 = 100，打平无技巧参照 = 50，无数据 = None；
2. 废除 1mm 硬门：0.1–0.9mm 的降水事件进入计分（N>0、H 计入）；
3. 时间连续性：10–12 点下雨时，整点 > 偏 1h > 偏 2h > 报干；错位不再等价于漏报；
4. 抗博弈：全天报雨不得分（低于报干），多报不奖；
5. 固定考卷/池无关：增删非设计源不改变幸存者分数；覆盖<60% 只列不排名；
6. 一榜一分：输出只有一个排序键 score，无 service_score/q_lb/收缩分；
7. 配置：阈值保持 0.1mm（不再有 1mm 硬门）；v15 作为历史回放口径完整保留（当前生产默认见 test_skill_v16）。
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta

import pytest

from weather_eval import evaluate as ev
from weather_eval.config import DEFAULT_EVAL, load_config
from weather_eval.pairtable import PairTable
from weather_eval.precip_v15 import (DAILY_THRESHOLDS, HOURLY_THRESHOLDS,
                                     block_precip_v15_stats, thr_key)
from weather_eval.score_v15 import (SCHEME_VERSION, V15Config, _map_ss,
                                    _temp_skill, score_panel)

DAILY_KEYS = tuple(thr_key(t) for t in DAILY_THRESHOLDS)


def _daily_p(p: dict) -> dict:
    """日轨阈值键与小时轨不同：把同一组合成计数搬到日阈值键下。"""
    vals = list((p.get("v15") or {}).get("occ", {}).values())
    occ = {k: vals[i] for i, k in enumerate(DAILY_KEYS) if i < len(vals)}
    return {**p, "v15": {**(p.get("v15") or {}), "occ": occ}}


THR_H = tuple(thr_key(t) for t in HOURLY_THRESHOLDS)
TEMP_COMPS = ("t_hourly", "t_max", "t_min")


def _occ(mode: str, n: float = 1000.0) -> dict:
    out = {}
    for i, key in enumerate(THR_H):
        nn = n / (2 ** i)
        if mode == "perfect":
            vals = [nn, 0.0, nn, nn, 0.0]
        elif mode == "dry":
            vals = [0.0, 0.0, nn, 0.0, 0.0]
        elif mode == "shift1":
            vals = [0.80 * nn, 0.15 * nn, nn, 0.60 * nn, 0.30 * nn]
        elif mode == "shift2":
            vals = [0.50 * nn, 0.30 * nn, nn, 0.30 * nn, 0.60 * nn]
        elif mode == "allrain":
            vals = [nn, 5.0 * nn, nn, nn, 10.0 * nn]
        else:
            vals = [0.85 * nn, 0.10 * nn, nn, 0.75 * nn, 0.20 * nn]
        out[key] = vals
    return out


def _cell_p(mode: str, *, n: float = 1000.0) -> dict:
    ref = 1.0
    if mode == "perfect":
        err = 0.0
    elif mode == "dry":
        err = ref
    elif mode == "shift1":
        err = 0.6 * ref
    elif mode == "shift2":
        err = 0.9 * ref
    elif mode == "allrain":
        err = 8.0 * ref
    else:
        err = 0.4 * ref
    return {
        "n": n, "n_eff": n,
        "v15": {"n": int(n), "occ": _occ(mode, n),
                "amt": [err * 50, ref * 50, 50, 100.0, 100.0]},
    }


def _cell_t(rmse: float, mae: float | None = None, n: int = 100) -> dict:
    mae = rmse if mae is None else mae
    return {"n": n, "n_eff": n, "rmse": rmse, "mae": mae, "mbe": 0.0,
            "ref": {"available": True, "rmse_ref": 2.0, "mae_ref": 2.0}}


def _panel(per_model: dict[str, dict], *, blocks: int = 6,
           leads: int = 3) -> dict:
    bl = [{"key": f"b{i}", "start": f"2026-01-{1 + 7 * i:02d}",
           "end": f"2026-01-{7 + 7 * i:02d}", "days": 7}
          for i in range(blocks)]
    cells = {b["key"]: {"hourly": {}, "daily": {}} for b in bl}
    for b in bl:
        for m, spec in per_model.items():
            if spec is None:
                continue
            cells[b["key"]]["hourly"][m] = {
                str(li): {"t": spec["t"], "p": spec["p"]}
                for li in range(1, leads + 1)}
            cells[b["key"]]["daily"][m] = {
                str(li): {"t": {"max": spec["t"], "min": spec["t"]},
                          "p": _daily_p(spec["p"])}
                for li in range(1, leads + 1)}
    return {"blocks": bl, "cells": cells}


def _ref(leads: int = 3) -> dict:
    return {c: [{"rmse": 2.0, "mae": 2.0} for _ in range(leads)]
            for c in TEMP_COMPS}


def _evidence():
    return {
        "hourly": {0.1: 1000, 0.5: 500, 1.0: 100, 2.5: 50, 8.0: 20, 16.0: 5},
        "daily": {0.1: 100, 1.0: 80, 10.0: 40, 25.0: 20, 50.0: 5, 100.0: 2},
    }


def _cfg(**kw) -> V15Config:
    base = dict(bootstrap_runs=24, seed=7, min_rank_blocks=1,
                min_coverage_rank=0.0, min_rain_blocks=0)
    base.update(kw)
    return V15Config(**base)


def _run(per_model, models=None, *, blocks=6, leads=3, cfg=None,
         design=None, bootstrap=False):
    models = models or [m for m, v in per_model.items() if v is not None]
    return score_panel(
        _panel(per_model, blocks=blocks, leads=leads), models, leads, leads,
        cfg or _cfg(), design_models=design or models,
        temp_ref=_ref(leads), evidence_counts=_evidence(),
        bootstrap=bootstrap)


# ---------------------------------------------------------------- 1. 锚点


def test_anchor_perfect_is_100_and_reference_is_50():
    per = {
        "perfect": {"t": _cell_t(0.0), "p": _cell_p("perfect")},
        "ref": {"t": _cell_t(2.0), "p": _cell_p("dry")},
    }
    res = _run(per)
    rows = res["boards"]["all"]
    assert rows["perfect"]["score"] == 100.0
    assert rows["perfect"]["temp_score"] == 100.0
    assert rows["perfect"]["precip_score"] == 100.0
    assert rows["ref"]["score"] == 50.0
    assert rows["ref"]["temp_score"] == 50.0
    assert rows["ref"]["precip_score"] == 50.0


def test_map_ss_c1_smooth_and_anchors():
    assert _map_ss(0.0) == 50.0
    assert _map_ss(1.0) == 100.0
    left = (_map_ss(1e-6) - _map_ss(0.0)) / 1e-6
    right = (_map_ss(-1e-6) - _map_ss(0.0)) / -1e-6
    assert left == pytest.approx(50.0, rel=1e-4)
    assert right == pytest.approx(50.0, rel=1e-4)
    assert _map_ss(-1.0) > 0.0
    assert _temp_skill(0.0, 0.0, 2.0, 2.0, V15Config()) == 1.0
    assert _temp_skill(2.0, 2.0, 2.0, 2.0, V15Config()) == 0.0


# ---------------------------------------------------------------- 2. 废除 1mm


def test_sub_1mm_precipitation_is_scored():
    """0.1–0.9mm/h 的降水进入软计数；1mm 硬门不再把它折成'干'。"""
    times = [(datetime(2026, 1, 1) + timedelta(hours=h)).strftime(
        "%Y-%m-%dT%H:%M") for h in range(48)]
    hourly = []
    for h, t in enumerate(times):
        o = 0.3 if h in (10, 11) else 0.0
        f = 0.3 if h in (10, 11) else 0.0
        hourly.append({
            "station": "s1", "model": "m", "valid_iso": t,
            "issue_iso": "2025-12-31T12:00", "bucket": 1, "lead": h + 1,
            "temp_obs": 20.0, "temp_fcst": 20.0,
            "rain_obs": o, "rain_fcst": f})
    pt = PairTable(hourly, [], ["m"], ["s1"], ["2026-01-01", "2026-01-02"])
    st = block_precip_v15_stats(pt, "2026-01-01", 2, ("m",))
    cell = st["hourly"][(0, 1)]
    low = cell["occ"][thr_key(0.1)]
    high = cell["occ"].get(thr_key(1.0), [0.0, 0.0, 0.0, 0.0, 0.0])
    assert low[2] == 2.0 and low[0] == 2.0  # 观测≥0.1 的 2 小时都命中
    assert high[2] == 0.0 and high[0] == 0.0  # 不再把 <1mm 算成 0 事件
    assert cell["amt"][2] == 2  # 湿域 n_wet 也按 ≥0.1 计数


def test_config_threshold_is_01_and_v15_kept_for_replay():
    assert DEFAULT_EVAL["score_scheme"] == "skill-v17"
    assert DEFAULT_EVAL["rain_hourly_threshold_mm"] == 0.1
    assert DEFAULT_EVAL["rain_daily_threshold_mm"] == 0.1
    cfg = load_config(None)
    assert cfg.eval["score_scheme"] == "skill-v17"
    assert cfg.eval["rain_hourly_threshold_mm"] == 0.1
    assert cfg.eval["rain_daily_threshold_mm"] == 0.1
    assert ev.is_v15_family("skill-v15")
    assert not ev.is_v15_family("skill-v16")
    assert "skill-v15" in ev.KNOWN_SCHEMES and "skill-v16" in ev.KNOWN_SCHEMES


# ---------------------------------------------------------------- 3. 时间连续性


def test_temporal_tolerance_soft_counts_order_shifted_forecast():
    times = [(datetime(2026, 1, 1) + timedelta(hours=h)).strftime(
        "%Y-%m-%dT%H:%M") for h in range(48)]

    def run(fcst_hours):
        hourly = []
        for h, t in enumerate(times):
            hourly.append({
                "station": "s1", "model": "m", "valid_iso": t,
                "issue_iso": "2025-12-31T12:00", "bucket": 1,
                "lead": h + 1, "temp_obs": 20.0, "temp_fcst": 20.0,
                "rain_obs": 2.0 if h in (10, 11, 12) else 0.0,
                "rain_fcst": 2.0 if h in fcst_hours else 0.0})
        pt = PairTable(hourly, [], ["m"], ["s1"],
                       ["2026-01-01", "2026-01-02"])
        return block_precip_v15_stats(
            pt, "2026-01-01", 2, ("m",))["hourly"][(0, 1)]["occ"]["1"]

    perfect = run({10, 11, 12})
    shift1 = run({9, 10, 11})
    shift2 = run({12, 13, 14})
    dry = run(set())
    allrain = run(set(range(48)))
    # H=命中权重、F=空报权重
    assert perfect[0] == 3.0 and perfect[1] == 0.0
    assert perfect[0] > shift1[0] > shift2[0] > dry[0] == 0.0
    assert 0 < shift1[1] < shift2[1] < allrain[1]
    # 错位 1 小时仍显著好于完全漏报（dry），且全天报雨被严厉惩罚
    assert shift1[0] > 0.5 * perfect[0]
    assert allrain[1] > 40.0


def test_score_panel_shift_monotonic_and_anti_gaming():
    per = {
        "perfect": {"t": _cell_t(0.0), "p": _cell_p("perfect")},
        "shift1": {"t": _cell_t(0.0), "p": _cell_p("shift1")},
        "shift2": {"t": _cell_t(0.0), "p": _cell_p("shift2")},
        "dry": {"t": _cell_t(0.0), "p": _cell_p("dry")},
        "allrain": {"t": _cell_t(0.0), "p": _cell_p("allrain")},
    }
    rows = _run(per)["boards"]["all"]
    assert (rows["perfect"]["precip_score"]
            > rows["shift1"]["precip_score"]
            > rows["shift2"]["precip_score"]
            > rows["dry"]["precip_score"]
            > rows["allrain"]["precip_score"])
    # 时间容差让错位预报严格优于整点硬口径；硬口径仍低于容差口径
    assert rows["shift1"]["precip_timing_gain"] > 0
    assert rows["shift1"]["precip_strict_skill"] < rows["shift1"]["ss_occ"] * 100
    # 全天报雨不能得分：低于报干参照
    assert rows["allrain"]["ss_occ"] < 0
    assert rows["allrain"]["precip_score"] < 50.0


# ---------------------------------------------------------------- 4. 固定考卷 / 池无关


def test_pool_independence_when_adding_non_design_source():
    base = {
        "a": {"t": _cell_t(1.2), "p": _cell_p("good")},
        "b": {"t": _cell_t(1.5), "p": _cell_p("shift1")},
        "ref": {"t": _cell_t(2.0), "p": _cell_p("dry")},
    }
    r1 = _run(base, design=["a", "b", "ref"])["boards"]["all"]
    extra = copy.deepcopy(base)
    extra["rogue"] = {"t": _cell_t(0.1), "p": _cell_p("perfect")}
    r2 = _run(extra, design=["a", "b", "ref"])["boards"]["all"]
    for m in base:
        for k in ("score", "temp_score", "precip_score", "ss_occ", "ss_amt"):
            assert r2[m][k] == pytest.approx(r1[m][k], abs=1e-12)


def test_no_fixed_exam_low_coverage_is_not_penalized():
    """不设固定考卷：缺报格不按 0 扣分；覆盖只披露、不作排名门槛。"""
    per = {
        "full": {"t": _cell_t(1.5), "p": _cell_p("good")},
        "partial": {"t": _cell_t(1.5), "p": _cell_p("good")},
        "ref": {"t": _cell_t(2.0), "p": _cell_p("dry")},
    }
    panel = _panel(per, blocks=6, leads=3)
    # partial 只覆盖首块（1/6 权重）
    for b in panel["blocks"][1:]:
        for trk in ("hourly", "daily"):
            panel["cells"][b["key"]][trk].pop("partial", None)
    cfg = _cfg(min_coverage_rank=0.60, min_rank_blocks=1,
               min_rain_blocks=0, bootstrap_runs=16)
    res = score_panel(panel, ["full", "partial", "ref"], 3, 3, cfg,
                      design_models=["full", "ref"], temp_ref=_ref(),
                      evidence_counts=_evidence(), bootstrap=False)
    rows = res["boards"]["all"]
    assert rows["full"]["qualified"] is True and rows["full"]["rk"] == 1
    assert rows["partial"]["score"] is not None
    # 覆盖外的格子不再把 partial 拉向 50：同质量覆盖格 → 分数与 full 一致
    assert rows["partial"]["score"] == pytest.approx(rows["full"]["score"], abs=0.01)
    assert rows["partial"]["qualified"] is True
    assert rows["partial"]["rk"] == 1
    assert rows["partial"]["coverage"] < 0.60


# ---------------------------------------------------------------- 5. 一榜一分 / 披露


def test_single_score_no_legacy_multi_scores():
    per = {"a": {"t": _cell_t(1.0), "p": _cell_p("good")},
           "ref": {"t": _cell_t(2.0), "p": _cell_p("dry")}}
    res = _run(per)
    assert set(res["boards"].keys()) == {"all", "hourly", "daily"}
    row = res["boards"]["all"]["a"]
    for forbidden in ("service_score", "q_lb", "q_shrunk", "score_shrunk",
                      "q_cond", "skill_score", "score_raw", "afs"):
        assert forbidden not in row
    assert row["precip_timing_skill"] is not None
    assert row["precip_strict_skill"] is not None
    assert row["precip_timing_gain"] is not None
    assert res["meta"]["scheme"] == SCHEME_VERSION
    assert "0.1" in res["meta"]["evidence_counts"]["hourly"]


def test_bootstrap_deterministic_and_ci_contains_point():
    per = {
        "a": {"t": _cell_t(1.0), "p": _cell_p("perfect")},
        "b": {"t": _cell_t(1.4), "p": _cell_p("good")},
        "c": {"t": _cell_t(1.8), "p": _cell_p("shift1")},
        "ref": {"t": _cell_t(2.0), "p": _cell_p("dry")},
    }
    cfg = _cfg(bootstrap_runs=32, min_rank_blocks=1, min_coverage_rank=0.0,
               min_rain_blocks=0)
    r1 = _run(per, cfg=cfg, bootstrap=True)["boards"]["all"]
    r2 = _run(per, cfg=cfg, bootstrap=True)["boards"]["all"]
    for m in per:
        assert r1[m]["score"] == r2[m]["score"]
        assert r1[m]["ci90"] == r2[m]["ci90"]
        ci = r1[m]["ci90"]
        assert ci is not None and ci[0] <= r1[m]["score"] <= ci[1]


# ---------------------------------------------------------------- 6. 缺测不伪造


def test_missing_model_has_no_score():
    per = {"a": {"t": _cell_t(1.0), "p": _cell_p("good")},
           "missing": None}
    res = _run(per, models=["a", "missing"])
    row = res["boards"]["all"]["missing"]
    assert row["score"] is None
    assert row["qualified"] is False
    assert row["coverage"] == 0.0


def test_evidence_weight_downweights_rare_threshold():
    per = {"a": {"t": _cell_t(1.0), "p": _cell_p("good")},
           "ref": {"t": _cell_t(2.0), "p": _cell_p("dry")}}
    res = _run(per)
    w = res["meta"]["threshold_weight"]["hourly"]
    # 16mm/h 仅 5 次观测事件 → 证据权重 min(1,5/60)*impact 后被显著降权
    assert w[0] > w[-1]
    assert w[-1] <= 0.07
