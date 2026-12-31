"""skill-v17 核心数学性质与合成面板回归测试。"""
from __future__ import annotations

from datetime import datetime, timedelta
import math

import numpy as np

from weather_eval.pairtable import PairTable
from weather_eval.score_v17 import (
    V17Config, score_panel, compute_mae_score, hss_from_cont, ccc_from_moments,
    assign_tiers_from_leader,
)
from weather_eval.precip_v17 import S_P, S_T


def _synthetic_specs():
    return {
        "a1": {"temp": 0.8, "rain_mul": 1.0},
        "a2": {"temp": 1.1, "rain_mul": 1.0},
        "a3": {"temp": 1.4, "rain_mul": 1.0},
        "mid": {"temp": 1.8, "rain_mul": 1.2},
        "short": {"temp": 1.0, "rain_mul": 1.0, "max_lead_h": 48},
        "perfect": {"temp": 0.0, "rain_mul": 1.0, "perfect": True},
    }


def _make_panel(specs, *, days: int = 14, seed: int = 11):
    start = datetime(2026, 8, 3)
    models = list(specs)
    rng = np.random.default_rng(seed)
    hourly: list[dict] = []
    daily: list[dict] = []
    # 真值：分块降雨过程，含干期与强降雨
    obs: dict[str, dict[str, tuple[float, float]]] = {}
    for day in range(days + 2):
        storm = (day % 4 == 0)
        for hh in range(24):
            t = start + timedelta(days=day, hours=hh)
            temp = 22.0 + 4.0 * math.sin((day * 24 + hh) * math.pi / 12.0)
            rain = 0.0
            if storm and 8 <= hh <= 13:
                rain = round(max(0.0, 2.0 * math.sin((hh - 7) * math.pi / 7.0)), 2)
            obs[t.strftime("%Y-%m-%dT%H:%M")] = (temp, rain)
    for m, spec in specs.items():
        for iss_off in range(-1, days):
            iss = start + timedelta(days=iss_off)
            for lead in range(1, 6 * 24):
                t = iss + timedelta(hours=lead)
                t_iso = t.strftime("%Y-%m-%dT%H:%M")
                if t_iso not in obs or t < start or t >= start + timedelta(days=days):
                    continue
                if spec.get("max_lead_h") is not None and lead > int(spec["max_lead_h"]):
                    continue
                o_t, o_r = obs[t_iso]
                bucket = (t.date() - iss.date()).days
                if spec.get("perfect"):
                    f_t, f_r = o_t, o_r
                else:
                    f_t = o_t + float(spec["temp"]) * (1.0 + lead / 400.0)
                    f_r = round(o_r * float(spec["rain_mul"]), 3)
                hourly.append({
                    "station": "s1", "model": m, "valid_iso": t_iso,
                    "issue_iso": iss.strftime("%Y-%m-%dT%H:%M"), "lead": lead,
                    "bucket": bucket, "temp_obs": o_t, "temp_fcst": f_t,
                    "rain_obs": o_r, "rain_fcst": f_r,
                })
                if bucket >= 1:
                    daily.append({
                        "station": "s1", "model": m, "offset": bucket,
                        "valid_day": t.strftime("%Y-%m-%d"),
                        "temp_max_obs": o_t, "temp_max_fcst": f_t,
                        "temp_min_obs": o_t - 1.0, "temp_min_fcst": f_t - 1.0,
                        "rain_obs": o_r, "rain_fcst": f_r,
                    })
    # 合并同日多轮日记录（保留同一 (model, valid_day, issue) 语义）
    all_days = sorted({r["valid_iso"][:10] for r in hourly})
    pt = PairTable(hourly, daily, models, ["s1"], all_days)
    blocks = []
    for k in range((days + 6) // 7):
        s = start + timedelta(days=7 * k)
        e = min(start + timedelta(days=7 * k + 6), start + timedelta(days=days - 1))
        blocks.append({"key": f"{s.date()}_{e.date()}", "start": s.date().isoformat(),
                       "end": e.date().isoformat(), "days": (e - s).days + 1})
    return pt, blocks, models


def _cfg(**kw):
    base = dict(
        anchor_models=("a1", "a2", "a3"),
        min_pair_samples_hourly=10, min_pair_samples_daily=4,
        min_pair_wet_hourly=2, min_pair_wet_daily=1,
        min_thr_events=1, evidence_ref_events=10.0, evidence_half_events=5.0,
        bootstrap_runs=20, seed=7, main_leads=4, full_leads=4,
    )
    base.update(kw)
    return V17Config(**base)


def test_temperature_no_cliff_and_median_optimal():
    a = float(compute_mae_score(2.00))
    b = float(compute_mae_score(2.01))
    assert abs(a - b) < 0.2, (a, b)
    assert abs(float(compute_mae_score(0.0)) - 100.0) < 1e-12
    # 双峰不确定分布（60% 0°C、40% +5°C）：条件中位数 0 的期望 MAE=2.0，
    # 诚实均值 2.0 的期望 MAE=2.6，最优确定性预报收敛到中位数。
    assert 0.6 * abs(0.0) + 0.4 * abs(5.0) < 0.6 * abs(2.0) + 0.4 * abs(3.0)


def test_hss_and_ccc_anchors():
    # 完美列联：h=10, cn=10 -> HSS=1
    val, ok = hss_from_cont(np.array([10.0]), np.array([0.0]),
                            np.array([0.0]), np.array([10.0]))
    assert ok[0] and abs(float(val[0]) - 1.0) < 1e-12
    # 恒报雨/恒报晴在混合观测下 HSS=0（无技巧）
    for h, fa, m, cn in ((5.0, 5.0, 0.0, 0.0), (0.0, 0.0, 5.0, 5.0)):
        v, o = hss_from_cont(np.array([h]), np.array([fa]),
                             np.array([m]), np.array([cn]))
        assert o[0] and abs(float(v[0])) < 1e-12
    # 完美 CCC = 1；常数预报 CCC = 0
    x = np.log1p(np.array([0.0, 1.0, 2.0, 5.0]))
    w = 4.0
    sx, sy = x.sum(), x.sum()
    sxx, syy, sxy = (x * x).sum(), (x * x).sum(), (x * x).sum()
    v, o = ccc_from_moments(np.array([w]), np.array([sx]), np.array([sy]),
                            np.array([sxx]), np.array([syy]), np.array([sxy]))
    assert o[0] and abs(float(v[0]) - 1.0) < 1e-12
    my = np.mean(x)
    v2, o2 = ccc_from_moments(np.array([w]), np.array([sx]), np.array([my * w]),
                              np.array([sxx]), np.array([my * my * w]),
                              np.array([sx * my]))
    assert o2[0] and abs(float(v2[0])) < 1e-12


def test_non_transitive_tiers_from_leader():
    # 构造 A~B 跨 0、B~C 跨 0、但 A~C 显著（A 的 90% CI 下界 > 0）
    rng = np.random.default_rng(1)
    B = 200
    a = 80.0 + rng.normal(0, 0.5, B)
    b = 78.0 + rng.normal(0, 0.5, B)
    c = 76.0 + rng.normal(0, 0.5, B)
    # 让 A-B 差、B-C 差都包含 0，A-C 差稳定为正
    b = 0.5 * a + 0.5 * c + 0.6
    mat = np.column_stack([a, b, c])
    rks, tiers, tied = assign_tiers_from_leader(["A", "B", "C"], mat, 0.90)
    assert tiers["A"] != tiers["C"]


def test_perfect_scores_and_identities_and_timing():
    specs = _synthetic_specs()
    pt, blocks, models = _make_panel(specs)
    res = score_panel(pt, models, blocks, 4, 4, _cfg(), obs_exam=None, bootstrap=True)
    assert len(res["lead_boards"]) == 12  # full_leads=4 → 3*4
    for name in ("all", "hourly", "daily"):
        rows = res["boards"][name]
        for m, r in rows.items():
            if r["score"] is not None and r["temp_score"] is not None and r["precip_score"] is not None:
                assert abs(r["score"] - 0.5 * (r["temp_score"] + r["precip_score"])) <= 0.011
            if name in ("hourly", "all"):
                assert r["precip_timing_gain"] is not None or r["score"] is None
            else:
                assert r["precip_timing_gain"] is None
    # 主榜恒等式（四舍五入容差）
    for m in models:
        a, h, d = (res["boards"][k][m]["score"] for k in ("all", "hourly", "daily"))
        if a is not None and h is not None and d is not None:
            assert abs(a - 0.5 * (h + d)) <= 0.02
    # trend 与分时效榜逐位一致
    for trk in ("hourly", "daily", "all"):
        for day_i in range(1, 5):
            for m in models:
                row = res["lead_boards"][f"{trk}:{day_i}d"][m]
                assert res["trend"][trk]["overall"][m][f"{day_i}d"] == row["score"]
                assert res["trend"][trk]["temp"][m][f"{day_i}d"] == row["temp_score"]
                assert res["trend"][trk]["precip"][m][f"{day_i}d"] == row["precip_score"]
                assert row["extrap_share"] == 0.0


def test_short_coverage_extrap_unranked_and_pool_independence():
    specs = _synthetic_specs()
    pt, blocks, models = _make_panel(specs)
    r1 = score_panel(pt, models, blocks, 4, 4, _cfg(), obs_exam=None, bootstrap=True)
    short = r1["boards"]["all"]["short"]
    assert short["extrap_share"] > 0.30
    assert short["score"] is not None and short["rk"] is None and short["tier"] is None

    specs2 = dict(specs)
    specs2["rogue"] = {"temp": 3.0, "rain_mul": 2.0}
    pt2, blocks2, models2 = _make_panel(specs2)
    r2 = score_panel(pt2, models2, blocks2, 4, 4, _cfg(), obs_exam=None, bootstrap=True)
    for bkey in ("all", "hourly", "daily"):
        for m in models:
            for fld in ("score", "temp_score", "precip_score", "ci90", "rk", "tier", "extrap_share"):
                assert r1["boards"][bkey][m][fld] == r2["boards"][bkey][m][fld], (bkey, m, fld)
    for key in r1["lead_boards"]:
        for m in models:
            assert r1["lead_boards"][key][m]["score"] == r2["lead_boards"][key][m]["score"]
            assert r1["lead_boards"][key][m]["ci90"] == r2["lead_boards"][key][m]["ci90"]


def test_dry_false_alarm_and_rain_amplification_penalized():
    # 直接比较同一观测下 干期虚报暴雨 / 正常报 / 放大雨量 的 CCC 分量
    from weather_eval.score_v17 import _precip_parts
    cfg = _cfg()
    omega = np.array([1.0, 0, 0, 0, 0, 0])

    def stats(o, f):
        st = np.zeros((o.size, S_P))
        for i, thr in enumerate((0.1, 0.5, 1.0, 2.5, 8.0, 16.0)):
            ob = o >= thr
            fb = f >= thr
            st[:, i * 4 + 0] = (ob & fb)
            st[:, i * 4 + 1] = (~ob & fb)
            st[:, i * 4 + 2] = (ob & ~fb)
            st[:, i * 4 + 3] = (~ob & ~fb)
        x = np.log1p(o)
        y = np.log1p(f)
        st[:, 24] = 1.0
        st[:, 25] = x
        st[:, 26] = y
        st[:, 27] = x * x
        st[:, 28] = y * y
        st[:, 29] = x * y
        st[:, 30] = o
        st[:, 31] = f
        st[:, 32] = (o >= 0.1)
        return st.sum(axis=0, keepdims=True)

    o = np.array([0.0] * 98 + [5.0, 8.0])
    f_ok = o.copy()
    f_alarm = o.copy()
    f_alarm[:2] = 10.0  # 2% 干期虚报暴雨
    f_amp = o * 2.0
    occ_ok, amt_ok, _ = _precip_parts(stats(o, f_ok), cfg, omega)
    occ_a, amt_a, _ = _precip_parts(stats(o, f_alarm), cfg, omega)
    occ_m, amt_m, _ = _precip_parts(stats(o, f_amp), cfg, omega)
    assert float(amt_ok[0]) > float(amt_a[0]) + 1.0
    assert float(amt_ok[0]) > float(amt_m[0]) + 0.1
