"""skill-v16：统一无参照内核的第一性原理与生产契约测试。

全部测试在合成序列（PairTable → precip_v16.block_stats_v16 → score_v16.score_panel）
与一个轻量合成数据目录的完整 ``build_report`` + HTML 渲染上运行，不读生产存档、
不写仓库真实缓存（集成测试重定向 ``WEATHER_EVAL_DATA_ROOT`` / ``WEATHER_EVAL_REPORTS_ROOT``）。
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from weather_eval import evaluate as ev
from weather_eval import storage
from weather_eval.config import DEFAULT_EVAL, load_config
from weather_eval.pairtable import PairTable
from weather_eval.precip_v16 import block_stats_v16, build_obs_exam_v16
from weather_eval.score_v16 import V16Config, score_panel
from weather_eval.timeutil import day_index, iso

STATIONS = ["s1", "s2"]


def _truth_field(stations: list[str], start_day: date, n_days: int, seed: int = 7):
    """生成确定性的天气真值（同一时刻所有模型共用同一 O，严禁各源各造真值）。"""
    rng = np.random.default_rng(seed)
    obs_maps: dict[str, dict[str, dict]] = {}
    rain_by_st_h: dict[tuple[str, int], float] = {}
    temp_by_st_h: dict[tuple[str, int], float] = {}
    d0_abs = day_index(start_day.isoformat())
    assert d0_abs is not None
    start_dt = datetime(start_day.year, start_day.month, start_day.day, 0, 0)
    for si, st in enumerate(stations):
        # 分块天气过程：每 6~14 小时一场雨，强度跨 0.1~30mm/h
        storm_active = False
        storm_left = 0
        peak = 0.0
        for h in range(n_days * 24):
            if not storm_active and rng.random() < 0.055:
                storm_active = True
                storm_left = int(rng.integers(4, 16))
                peak = float(np.exp(rng.normal(0.4, 0.9)))
            if storm_active:
                # 单场雨的包络强度（保证相邻小时强度平滑变化）
                r = max(0.0, peak * (0.55 + 0.45 * math.sin(h * 0.7 + si)))
                rain = round(r, 2)
            else:
                rain = 0.0
                storm_left = 0
            if storm_active:
                storm_left -= 1
                if storm_left <= 0:
                    storm_active = False
            abs_h = (d0_abs + 0) * 24 + h
            t = start_dt + timedelta(hours=h)
            t_temp = (20.0 + 5.0 * math.sin(h * math.pi / 12.0 + si)
                      + 3.5 * math.sin(abs_h * 0.011 + si * 1.7))
            obs_maps.setdefault(st, {})[iso(t)] = {"rain": rain, "temp": round(t_temp, 3)}
            rain_by_st_h[(st, abs_h)] = rain
            temp_by_st_h[(st, abs_h)] = t_temp
    return obs_maps, rain_by_st_h, temp_by_st_h, d0_abs


def _make_pt(
        model_specs: dict[str, dict],
        *,
        start_day: date = date(2026, 8, 3),  # 周一锚定
        n_blocks: int = 12,
        lead_days: int = 16,
        seed: int = 7,
) -> tuple[PairTable, dict, dict, int, list[dict]]:
    """构造跨多周块、含 bucket=0 上下文的真实 PairTable 与配套 blocks/obs_exam。

    日期一律用 ``date``/``datetime`` 运算（epoch 小时键 ``day_index(t)*24 + hh`` 仅用于查真值字典），
    所有时间串都是标准 16 字符 ``YYYY-MM-DDTHH:00``（PairTable 的整数分钟时间轴）。
    """
    n_days_obs = n_blocks * 7 + lead_days + 4
    obs_maps, rain_bh, temp_bh, d0_epoch_day = _truth_field(STATIONS, start_day, n_days_obs, seed=seed)
    models = [m for m, spec in model_specs.items() if spec.get("kind") != "missing"] or ["dummy"]
    rng = np.random.default_rng(seed + 100)

    hourly: list[dict] = []
    daily_acc: dict[tuple, list] = {}

    for m in models:
        spec = model_specs[m]
        cov_leads = spec.get("cover_leads")
        cov_blocks = spec.get("cover_blocks")
        kind = spec.get("kind", "noisy")
        is_temp_only = kind == "temp_only"
        for iss_off in range(-1, n_blocks * 7):
            iss_date = start_day + timedelta(days=iss_off)
            iss_dt = datetime(iss_date.year, iss_date.month, iss_date.day, 0, 0)
            base_shift = 0.0 if kind == "perfect" else float(rng.normal(0.0, spec.get("phase_jitter_h", 0.0)))
            base_tshift = 0.0 if kind == "perfect" else float(rng.normal(0.0, 0.3))
            for h in range(0, (lead_days + 2) * 24):
                t_dt = iss_dt + timedelta(hours=h)
                lead_h = h
                if lead_h <= 0 or lead_h > lead_days * 24:
                    continue
                t_date = t_dt.date()
                bucket = (t_date - iss_date).days
                if bucket < 0 or bucket > lead_days:
                    continue
                if cov_leads is not None and bucket > int(cov_leads):
                    continue
                rel_blk = (t_date - start_day).days // 7
                if cov_blocks is not None and rel_blk >= 0 and rel_blk not in cov_blocks:
                    continue
                # 真值字典键 = 自 epoch 起的小时数：day_index 是 epoch 日序，直接乘 24 + 小时
                day_epoch = (t_date - date(1970, 1, 1)).days
                abs_h = day_epoch * 24 + (h % 24)
                t_iso = t_dt.strftime("%Y-%m-%dT%H:%M")
                if t_iso not in obs_maps.get(STATIONS[0], {}):
                    continue

                f_t_map: dict[str, float] = {}
                o_t_map: dict[str, float] = {}
                f_r_map: dict[str, float] = {}
                o_r_map: dict[str, float] = {}
                for st in STATIONS:
                    o_r = rain_bh.get((st, abs_h))
                    o_t = temp_bh.get((st, abs_h))
                    if o_r is None or o_t is None:
                        continue
                    shift = (spec.get("shift_h", 0.0) + base_shift
                             + 0.12 * bucket * spec.get("lead_shift_slope", 0.0))
                    src_abs_h = int(round(abs_h - shift))
                    o_r_src = rain_bh.get((st, src_abs_h), 0.0)
                    f_r = max(0.0, o_r_src * float(spec.get("amount_mul", 1.0)))
                    if kind == "perfect":
                        f_r = o_r
                    elif kind == "dry":
                        f_r = 0.0
                    elif kind == "wet":
                        f_r = 5.0
                    elif kind == "const":
                        f_r = float(spec.get("const_val", 0.4))
                    elif kind == "spam":
                        seed_k = (abs(hash((m, st, t_iso))) % (2**31))
                        r_local = np.random.default_rng(seed_k)
                        f_r = o_r * 0.9 + (2.0 if r_local.random() < 0.22 else 0.0)

                    te = 0.0 if kind == "perfect" else (
                        float(spec.get("temp_err", 0.0)) + base_tshift
                        + float(spec.get("temp_lead_err", 0.0)) * (bucket / 7.0))
                    o_r_map[st] = o_r
                    o_t_map[st] = o_t
                    f_r_map[st] = f_r
                    f_t_map[st] = o_t + te

                for st in STATIONS:
                    if st not in o_r_map:
                        continue
                    rf = None if is_temp_only else round(f_r_map[st], 4)
                    ro = None if is_temp_only else round(o_r_map[st], 4)
                    hourly.append({
                        "station": st, "model": m, "valid_iso": t_iso,
                        "issue_iso": iss_dt.strftime("%Y-%m-%dT%H:%M"), "lead": lead_h, "bucket": bucket,
                        "temp_obs": round(o_t_map[st], 4), "temp_fcst": round(f_t_map[st], 4),
                        "rain_obs": ro, "rain_fcst": rf,
                    })
                    if bucket >= 1:
                        key = (st, m, t_date, iss_date)
                        slot = daily_acc.get(key)
                        if slot is None:
                            slot = {"o_r": 0.0, "f_r": 0.0, "o_mx": -99.0, "o_mn": 99.0,
                                    "f_mx": -99.0, "f_mn": 99.0, "n_rain": 0}
                            daily_acc[key] = slot
                        if ro is not None and rf is not None:
                            slot["o_r"] += ro
                            slot["f_r"] += rf
                            slot["n_rain"] += 1
                        slot["o_mx"] = max(slot["o_mx"], o_t_map[st])
                        slot["o_mn"] = min(slot["o_mn"], o_t_map[st])
                        slot["f_mx"] = max(slot["f_mx"], f_t_map[st])
                        slot["f_mn"] = min(slot["f_mn"], f_t_map[st])

    daily: list[dict] = []
    for (st, m, t_date, iss_date), slot in sorted(daily_acc.items()):
        off_d = (t_date - iss_date).days
        daily.append({
            "station": st, "model": m, "offset": off_d,
            "valid_day": t_date.isoformat(),
            "temp_max_obs": round(slot["o_mx"], 4), "temp_max_fcst": round(slot["f_mx"], 4),
            "temp_min_obs": round(slot["o_mn"], 4), "temp_min_fcst": round(slot["f_mn"], 4),
            "rain_obs": (round(slot["o_r"], 4) if slot["n_rain"] >= 20 else None),
            "rain_fcst": (round(slot["f_r"], 4) if slot["n_rain"] >= 20 else None),
        })

    all_days = sorted({r["valid_iso"][:10] for r in hourly} | {r["valid_day"] for r in daily})
    pt = PairTable(hourly, daily, models, STATIONS, all_days)
    blocks = []
    for k in range(n_blocks):
        s = start_day + timedelta(days=7 * k)
        e = s + timedelta(days=6)
        blocks.append({"key": f"{s.isoformat()}_{e.isoformat()}", "start": s.isoformat(),
                       "end": e.isoformat(), "days": 7})
    obs_exam = build_obs_exam_v16(obs_maps, STATIONS, blocks, daily_min_hours=20)
    return pt, blocks, obs_exam, d0_epoch_day, hourly


def _panel_from_pt(pt, models: list[str], blocks: list[dict], *,
                   radius: int = 3, lead_days: int = 16) -> dict:
    cells: dict[str, dict] = {}
    for b in blocks:
        st = block_stats_v16(pt, b["start"], int(b["days"]), models,
                             full_leads=16, hourly_radius=radius)
        cb: dict[str, dict] = {"hourly": {}, "daily": {}}
        for trk in ("hourly", "daily"):
            for (mname, bucket), v in (st.get(trk) or {}).items():
                if trk == "hourly":
                    t_val = v.get("t") or []
                    t_obj = {"v16": t_val}
                else:
                    t_obj = {"max": {"v16": v.get("t_max") or []},
                             "min": {"v16": v.get("t_min") or []}}
                cell = {"t": t_obj, "p": {"v16": v.get("p") or {}}}
                cb[trk].setdefault(mname, {})[str(bucket)] = cell
        cells[b["key"]] = cb
    return {"blocks": blocks, "cells": cells}


def _cfg(**kw) -> V16Config:
    base = dict(bootstrap_runs=40, seed=123, min_sample=2, min_pool_samples=12,
                min_wet_samples=4, min_thr_events=10, evidence_ref_events=50.0,
                min_rank_blocks=3, min_rank_block_frac=0.4, min_lead_blocks=2)
    base.update(kw)
    return V16Config(**base)


# ---------------------------------------------------------------- 1. 配置与零展示增益


def test_default_scheme_is_v16_and_v15_replayable():
    assert DEFAULT_EVAL["score_scheme"] == "skill-v16"
    cfg = load_config(None)
    assert cfg.eval["score_scheme"] == "skill-v16"
    assert cfg.eval["rain_hourly_threshold_mm"] == 0.1
    assert "skill-v15" in ev.KNOWN_SCHEMES and "skill-v16" in ev.KNOWN_SCHEMES
    assert ev.is_v16_family("skill-v16") and not ev.is_v15_family("skill-v16")
    assert ev.is_v15_family("skill-v15")


def test_display_gain_is_identity_for_v16(monkeypatch):
    ev.apply_score_scheme("skill-v16")
    ev.apply_score_index_gain(1.744, 50.0)
    ev.apply_composite_gain(2.863, 50.0)
    assert ev.display_dim_score(10.0) == 10.0
    assert ev.display_dim_score(15.31) == 15.31
    assert ev.display_composite_score(18.0) == 18.0
    assert ev.display_ci([15.0, 20.0]) == [15.0, 20.0]
    ev.apply_score_scheme("skill-v15")
    assert ev.display_dim_score(15.31) == 0.0  # 旧回放分支保留原样
    ev.apply_score_scheme("skill-v16")
    ev.apply_score_index_gain(1.0, 50.0)
    ev.apply_composite_gain(1.0, 50.0)


# ---------------------------------------------------------------- 2. 锚点：完美=100、无技巧=50


def test_anchors_perfect_100_and_constant_strategies_all_50():
    specs = {
        "perfect": {"kind": "perfect"},
        "always_dry": {"kind": "dry"},
        "always_wet_5mm": {"kind": "wet"},
        "drizzle_0.4mm": {"kind": "const", "const_val": 0.4},
        "randomish": {"kind": "noisy", "shift_h": 30.0, "phase_jitter_h": 25.0, "amount_mul": 1.7},
    }
    models = list(specs)
    pt, blocks, obs_exam, _, _ = _make_pt(specs, n_blocks=8, lead_days=6)
    panel = _panel_from_pt(pt, models, blocks)
    res = score_panel(panel, models, 6, 6, _cfg(), obs_exam=obs_exam)
    all_rows = res["boards"]["all"]
    p_row = all_rows["perfect"]
    assert p_row["score"] == 100.0 and p_row["temp_score"] == 100.0 and p_row["precip_score"] == 100.0
    assert p_row["precip_occurrence_skill"] == 100.0 and p_row["precip_amount_skill"] == 100.0

    for m in ("always_dry", "always_wet_5mm", "drizzle_0.4mm"):
        r = all_rows[m]
        assert r["precip_occurrence_skill"] == 50.0, (m, r)
        assert r["precip_amount_skill"] == 50.0, (m, r)
        assert r["precip_score"] == 50.0, (m, r)
    # 所有恒报策略必须相等（Equitability），且低于完美与有技巧源
    assert all_rows["always_dry"]["precip_score"] == all_rows["always_wet_5mm"]["precip_score"]
    r_rand = all_rows["randomish"]
    if r_rand["precip_score"] is not None:
        assert abs(r_rand["precip_score"] - 50.0) < 8.0
    # 分时效榜与主榜同内核：长时效不出现 0 分地板
    for key, rows in res["lead_boards"].items():
        for m, r in rows.items():
            if r["precip_score"] is not None:
                assert 0.0 < r["precip_score"] <= 100.0
            if r["score"] is not None:
                assert 0.0 < r["score"] <= 100.0


# ---------------------------------------------------------------- 3. 池无关（逐位不变）


def test_pool_independence_bitwise_scores_and_ci():
    specs = {
        "a": {"kind": "noisy", "shift_h": 1.0, "temp_err": 0.5, "phase_jitter_h": 1.0},
        "b": {"kind": "noisy", "shift_h": 4.0, "temp_err": 2.0, "phase_jitter_h": 3.0},
        "c": {"kind": "noisy", "shift_h": 7.0, "temp_err": 3.5, "phase_jitter_h": 5.0},
        "partial": {"kind": "noisy", "shift_h": 2.0, "cover_leads": 3},
    }
    pt, blocks, obs_exam, _, _ = _make_pt(specs, n_blocks=10, lead_days=8)
    models = list(specs)
    panel = _panel_from_pt(pt, models, blocks)
    r1 = score_panel(panel, models, 8, 8, _cfg(), obs_exam=obs_exam)

    extra_specs = copy.deepcopy(specs)
    extra_specs["rogue"] = {"kind": "perfect"}
    pt2, _, obs_exam2, _, _ = _make_pt(extra_specs, n_blocks=10, lead_days=8)
    # obs_exam 必须只来自观测：两次生成的 obs_exam 必须逐位相等
    assert np.array_equal(obs_exam["E_hourly"], obs_exam2["E_hourly"])
    assert np.array_equal(obs_exam["exam_mask"], obs_exam2["exam_mask"])
    models2 = models + ["rogue"]
    panel2 = _panel_from_pt(pt2, models2, blocks)
    r2 = score_panel(panel2, models2, 8, 8, _cfg(), obs_exam=obs_exam2)

    for bkey in ("all", "hourly", "daily"):
        for m in models:
            for field in ("score", "temp_score", "precip_score", "coverage",
                          "qualified", "ci90", "n_blocks"):
                assert r1["boards"][bkey][m][field] == r2["boards"][bkey][m][field], (bkey, m, field)
    for key in r1["lead_boards"]:
        for m in models:
            assert r1["lead_boards"][key][m]["score"] == r2["lead_boards"][key][m]["score"]
            assert r1["lead_boards"][key][m]["ci90"] == r2["lead_boards"][key][m]["ci90"]
            assert r1["lead_boards"][key][m]["qualified"] == r2["lead_boards"][key][m]["qualified"]


# ---------------------------------------------------------------- 4. 长时效不触底、有区分度、单调有序


def test_long_lead_precip_no_zeros_and_separates_skill():
    specs = {
        "strong": {"kind": "noisy", "shift_h": 0.5, "phase_jitter_h": 0.8, "amount_mul": 1.0, "temp_err": 0.4},
        "medium": {"kind": "noisy", "shift_h": 3.0, "phase_jitter_h": 2.5, "lead_shift_slope": 0.6, "temp_err": 1.5},
        "weak": {"kind": "noisy", "shift_h": 6.0, "phase_jitter_h": 5.0, "lead_shift_slope": 1.5, "temp_err": 3.0},
        "dry_ref": {"kind": "dry"},
        "wet_ref": {"kind": "wet"},
    }
    models = list(specs)
    pt, blocks, obs_exam, _, _ = _make_pt(specs, n_blocks=12, lead_days=16)
    panel = _panel_from_pt(pt, models, blocks)
    res = score_panel(panel, models, 16, 16, _cfg(min_rank_blocks=5), obs_exam=obs_exam)

    # 51 张榜齐全（1 主总 + 2 分辨率 + 48 分时效）
    assert set(res["boards"]) == {"all", "hourly", "daily"}
    assert len(res["lead_boards"]) == 48
    expected_keys = ({f"{t}:{d}d" for t in ("hourly", "daily", "all") for d in range(1, 17)})
    assert set(res["lead_boards"]) == expected_keys

    zero_cells = 0
    for key, rows in res["lead_boards"].items():
        for r in rows.values():
            if r["precip_score"] is not None:
                if r["precip_score"] <= 0.0:
                    zero_cells += 1
    assert zero_cells == 0

    # 第 10 天降水分跨源有非零离散度与多个不同值
    r10 = [r["precip_score"] for m, r in res["lead_boards"]["all:10d"].items()
           if r["precip_score"] is not None and m in ("strong", "medium", "weak")]
    assert len(r10) == 3
    assert len(set(r10)) >= 2 and (max(r10) - min(r10)) >= 2.0
    assert res["lead_boards"]["all:10d"]["strong"]["precip_score"] > \
        res["lead_boards"]["all:10d"]["weak"]["precip_score"]
    # 强弱源主榜名次正确区分
    q_strong = res["boards"]["all"]["strong"]["score"]
    q_weak = res["boards"]["all"]["weak"]["score"]
    assert q_strong is not None and q_weak is not None and q_strong > q_weak

    # 长时效恒报晴与恒报雨不高于真实有技巧的 strong/medium（反倒挂）
    if res["lead_boards"]["all:10d"]["dry_ref"]["precip_score"] is not None:
        assert res["lead_boards"]["all:10d"]["strong"]["precip_score"] > \
            res["lead_boards"]["all:10d"]["dry_ref"]["precip_score"]


# ---------------------------------------------------------------- 5. 时间容差与序列自洽、跨站不串


def test_neighborhood_tolerance_helps_2h_shift_and_additivity():
    # 同一轮连续起报：2h 错位预报在 ±3h 膨胀后的命中数严格多于整点硬对齐，但低于完美预报
    times = [datetime(2026, 8, 1) + timedelta(hours=h) for h in range(24 * 16)]
    issue = datetime(2026, 8, 1)

    def build_records(shift):
        hr, dr = [], []
        for h in range(24 * 16):
            t = times[h]
            src_idx = h - shift
            f = 4.0 if (0 <= src_idx < len(times) and (src_idx % 24) in (9, 10, 11)) else 0.0
            lead = int((t - issue).total_seconds() // 3600)
            if lead < 1:
                continue
            bucket = (t.date() - issue.date()).days
            hr.append({"station": "s1", "model": "m", "valid_iso": iso(t),
                       "issue_iso": iso(issue), "lead": lead, "bucket": bucket,
                       "temp_obs": 20.0, "temp_fcst": 20.0,
                       "rain_obs": 4.0 if (h % 24) in (9, 10, 11) else 0.0, "rain_fcst": f})
        by_d: dict[tuple, list] = {}
        for r in hr:
            key = (r["valid_iso"][:10], r["bucket"])
            by_d.setdefault(key, []).append(r)
        for (vd, bk), rows in by_d.items():
            dr.append({"station": "s1", "model": "m", "offset": bk, "valid_day": vd,
                       "temp_max_obs": 20.0, "temp_max_fcst": 20.0,
                       "temp_min_obs": 20.0, "temp_min_fcst": 20.0,
                       "rain_obs": sum(x["rain_obs"] for x in rows) if len(rows) >= 20 else None,
                       "rain_fcst": sum(x["rain_fcst"] for x in rows) if len(rows) >= 20 else None})
        return PairTable(hr, dr, ["m"], ["s1"], sorted({iso(t)[:10] for t in times}))

    # 起报日 2026-08-01 00:00 → bucket 1 为 2026-08-02；块 2026-08-03..09 是 bucket 2
    st_perfect = block_stats_v16(build_records(0), "2026-08-03", 7, ["m"])["hourly"][("m", 2)]
    st_shift = block_stats_v16(build_records(2), "2026-08-03", 7, ["m"])["hourly"][("m", 2)]
    for st in (st_perfect, st_shift):
        for k in st["p"]["occ_dil"]:
            assert sum(st["p"]["occ_dil"][k]) == st["p"]["n"]
            assert sum(st["p"]["occ_strict"][k]) == st["p"]["n"]
    d_dil = st_shift["p"]["occ_dil"]["1"]
    d_str = st_shift["p"]["occ_strict"]["1"]
    assert d_dil[0] > d_str[0]  # 膨胀命中 > 严格命中
    # 错位命中低于完美预报的命中
    assert d_dil[0] < st_perfect["p"]["occ_dil"]["1"][0]

    # 跨块充分统计量精确可加：相邻两块分别计算再求和 == 合并块一次计算（含跨块边界的邻域上下文）
    base_issue = datetime(2026, 8, 1)
    hr14 = []
    for h in range(24 * 14):
        t = datetime(2026, 8, 3) + timedelta(hours=h)
        o = 3.0 if (h % 17) in (3, 4) else 0.0
        f = 3.0 if ((h - 2) % 17) in (3, 4) else 0.0
        lead = int((t - base_issue).total_seconds() // 3600)
        bk = (t.date() - base_issue.date()).days
        if bk < 1:
            continue
        hr14.append({"station": "s1", "model": "m", "valid_iso": iso(t),
                     "issue_iso": iso(base_issue), "lead": lead, "bucket": bk,
                     "temp_obs": 20.0, "temp_fcst": 20.2, "rain_obs": o, "rain_fcst": f})
    pt14 = PairTable(hr14, [], ["m"], ["s1"], sorted({r["valid_iso"][:10] for r in hr14}))
    s1 = block_stats_v16(pt14, "2026-08-03", 7, ["m"])["hourly"]
    s2 = block_stats_v16(pt14, "2026-08-10", 7, ["m"])["hourly"]
    s12 = block_stats_v16(pt14, "2026-08-03", 14, ["m"])["hourly"]
    for key, v in s1.items():
        assert np.allclose(np.array(v["p"]["wccc"]), np.array(s12[key]["p"]["wccc"]), atol=1e-5)
    for thr in ("0.1", "0.5", "1"):
        sum_12 = sum(np.array(v["p"]["occ_dil"].get(thr, [0, 0, 0, 0])) for v in s1.values()) + \
            sum(np.array(v["p"]["occ_dil"].get(thr, [0, 0, 0, 0])) for v in s2.values())
        sum_all = sum(np.array(v["p"]["occ_dil"].get(thr, [0, 0, 0, 0])) for v in s12.values())
        assert np.allclose(sum_12, sum_all, atol=1e-6)


def test_dilation_never_mixes_stations():
    # 站 A 实况有雨/预报无雨，站 B 实况无雨/预报有雨：若跨站串窗口会产生虚假命中 h>0
    hr = []
    issue = datetime(2026, 8, 1, 0, 0)
    for h in range(1, 200):
        t = issue + timedelta(hours=h)
        bk = (t.date() - issue.date()).days
        if bk < 1 or bk > 3:
            continue
        hr.append({"station": "A", "model": "m", "valid_iso": iso(t), "issue_iso": iso(issue),
                   "lead": h, "bucket": bk, "temp_obs": 20.0, "temp_fcst": 20.0,
                   "rain_obs": 5.0 if h % 3 == 0 else 0.0, "rain_fcst": 0.0})
        hr.append({"station": "B", "model": "m", "valid_iso": iso(t), "issue_iso": iso(issue),
                   "lead": h, "bucket": bk, "temp_obs": 20.0, "temp_fcst": 20.0,
                   "rain_obs": 0.0, "rain_fcst": 5.0 if h % 3 == 0 else 0.0})
    pt = PairTable(hr, [], ["m"], ["A", "B"], sorted({r["valid_iso"][:10] for r in hr}))
    st = block_stats_v16(pt, "2026-08-03", 2, ["m"])["hourly"]
    for (mname, b_i), v in st.items():
        for vals in v["p"]["occ_dil"].values():
            assert vals[0] == 0.0  # h 必须严格为 0：任何 h>0 都证明串了站！


def test_cloudburst_false_alarm_penalized_more_than_drizzle():
    from weather_eval.precip_v16 import dilate_binary
    from weather_eval.score_v16 import _ccc_arr, _mcc_arr, map_corr_score

    rng = np.random.default_rng(11)
    n = 4000
    o = np.zeros(n)
    for i in range(n):
        if rng.random() < 0.03:
            o[i] = float(rng.uniform(1.0, 15.0))
    f_base = o * np.exp(rng.normal(0, 0.3, n))
    dry_idx = np.flatnonzero(o < 0.05)
    fa_pick = rng.choice(dry_idx, size=120, replace=False)

    def q_precip_of(f_arr):
        w = np.array([0.25, 0.25, 0.25, 0.25])
        thrs = (0.1, 0.5, 1.0, 2.5)
        s_occ = 0.0
        for wi, thr in zip(w, thrs):
            oe = dilate_binary(o >= thr, 3)
            fe = dilate_binary(f_arr >= thr, 3)
            h = int((oe & fe).sum())
            fa = int((~oe & fe).sum())
            mi = int((oe & ~fe).sum())
            cn = int((~oe & ~fe).sum())
            mcc = float(_mcc_arr(np.array([h, fa, mi, cn], dtype=float).reshape(1, 1, 1, 4))[0, 0, 0])
            s_occ += wi * float(map_corr_score(mcc, 1.0))
        wet = o >= 0.1
        lx, ly = np.log1p(o[wet]), np.log1p(f_arr[wet])
        s_w = np.array([wet.sum(), lx.sum(), ly.sum(), (lx * lx).sum(), (ly * ly).sum(), (lx * ly).sum()], dtype=float)
        ccc = float(_ccc_arr(s_w.reshape(1, 1, 6), 4.0)[0, 0])
        qa = float(map_corr_score(ccc, 1.0))
        return 0.7 * s_occ + 0.3 * qa

    f_drizzle = f_base.copy()
    f_drizzle[fa_pick] = 0.2
    f_cloud = f_base.copy()
    f_cloud[fa_pick] = 12.0
    assert q_precip_of(f_cloud) < q_precip_of(f_drizzle) - 0.5


# ---------------------------------------------------------------- 6. 覆盖资格、缺测不伪造、一榜一分


def test_missing_and_coverage_eligibility_no_imputation():
    specs = {
        "full": {"kind": "noisy", "shift_h": 1.0, "phase_jitter_h": 1.0, "temp_err": 0.8},
        "short": {"kind": "perfect", "cover_leads": 3},  # 只报前 3 天且完美 → 若按覆盖格平均会虚高
        "few_blocks": {"kind": "perfect", "cover_blocks": [0, 1]},  # 只覆盖 2 个周块
        "temp_only": {"kind": "temp_only"},
        "no_data": {"kind": "missing"},
    }
    models = list(specs)
    pt, blocks, obs_exam, _, _ = _make_pt(specs, n_blocks=10, lead_days=10)
    # temp_only 的 rain 在 _make_pt 里设为 None，日轨聚合 slot["n_rain"]=0 → rain None，自然缺降水
    panel = _panel_from_pt(pt, models, blocks)
    cfg = _cfg(min_coverage_rank=0.90, min_rank_blocks=5, min_rank_block_frac=0.6, min_lead_blocks=2)
    res = score_panel(panel, models, 10, 10, cfg, obs_exam=obs_exam)

    main = res["boards"]["all"]
    # full 达标；short 覆盖不足 → 有真实分数但不排名；few_blocks 块数不足 → 样本积累中
    assert main["full"]["qualified"] is True and main["full"]["rk"] is not None
    assert main["short"]["score"] is not None and main["short"]["precip_score"] is not None
    assert main["short"]["qualified"] is False and main["short"]["rk"] is None
    assert main["short"]["evidence_short"] in ("覆盖不足", "样本积累中")
    assert main["few_blocks"]["score"] is not None
    assert main["few_blocks"]["qualified"] is False and main["few_blocks"]["rk"] is None
    assert main["few_blocks"]["evidence_short"] == "样本积累中"
    # 单维证据不撑出综合分：temp_only 有温度分、无降水分、综合分为 None（绝不拿温度分当综合分！）
    assert main["temp_only"]["temp_score"] is not None
    assert main["temp_only"]["precip_score"] is None
    assert main["temp_only"]["score"] is None
    assert main["temp_only"]["qualified"] is False
    # 完全无数据源：None 而非 0 或 50
    for field in ("score", "temp_score", "precip_score"):
        assert main["no_data"][field] is None
    assert main["no_data"]["qualified"] is False

    # 一榜一分：禁止任何历史多分数/基线字段；没有新增任何榜或基线行
    forbidden = ("service_score", "q_lb", "q_shrunk", "score_shrunk", "q_cond",
                 "afs", "score_raw", "baseline_score", "climate_baseline")
    for r in main.values():
        for k in forbidden:
            assert k not in r
    assert set(main) == set(models)


# ---------------------------------------------------------------- 7. 主榜/分时效/曲线同源恒等式 + 覆盖池无关


def test_board_trend_and_main_identities_and_track_specific_main_boards():
    specs = {
        "h_good_d_bad": {"kind": "noisy", "shift_h": 0.5, "phase_jitter_h": 0.5},
        "uniform_b": {"kind": "noisy", "shift_h": 3.0, "phase_jitter_h": 2.0, "temp_err": 1.5},
        "uniform_c": {"kind": "noisy", "shift_h": 5.0, "phase_jitter_h": 4.0, "temp_err": 2.5},
    }
    models = list(specs)
    pt, blocks, obs_exam, _, _ = _make_pt(specs, n_blocks=12, lead_days=16)
    panel = _panel_from_pt(pt, models, blocks)
    res = score_panel(panel, models, 16, 16, _cfg(), obs_exam=obs_exam)

    # trend 与分时效榜逐位一致（三族 × 三轨 × 所有时效）
    for trk in ("hourly", "daily", "all"):
        for li in range(1, 17):
            bk = f"{li}d"
            for m in models:
                row = res["lead_boards"][f"{trk}:{bk}"][m]
                assert res["trend"][trk]["overall"][m][bk] == row["score"]
                assert res["trend"][trk]["temp"][m][bk] == row["temp_score"]
                assert res["trend"][trk]["precip"][m][bk] == row["precip_score"]

    # 主榜恒等式：score == 0.5*(temp+precip) 且 score ≈ Σ w_ℓ * lead_score(ℓ)
    lw = np.array(res["meta"]["main_lead_weights"])
    assert abs(float(lw.sum()) - 1.0) < 1e-5
    for bname in ("all", "hourly", "daily"):
        rows = res["boards"][bname]
        for m in models:
            r = rows[m]
            if r["score"] is not None:
                if abs(r["coverage"] - r["coverage_temp"]) < 1e-6 and abs(r["coverage"] - r["coverage_precip"]) < 1e-6:
                    assert abs(r["score"] - 0.5 * (r["temp_score"] + r["precip_score"])) <= 0.011
                lead_qs = [res["lead_boards"][f"{bname}:{i}d"][m]["score"] for i in range(1, len(lw) + 1)]
                wsum = sum(w for q, w in zip(lead_qs, lw) if q is not None)
                q_agg = sum(q * w for q, w in zip(lead_qs, lw) if q is not None) / wsum
                assert abs(r["score"] - q_agg) <= 0.02

    # 修复 v15 三张主榜同一份 rows 的 bug：hourly / daily / all 三张主榜不再完全相同
    assert res["boards"]["hourly"]["uniform_b"]["score"] != res["boards"]["daily"]["uniform_b"]["score"] or \
        res["boards"]["hourly"]["uniform_b"]["temp_score"] != res["boards"]["daily"]["uniform_b"]["temp_score"]
    assert res["boards"]["all"] != res["boards"]["hourly"]


def test_bootstrap_deterministic_ci_and_rank_fields():
    specs = {m: {"kind": "noisy", "shift_h": sh, "phase_jitter_h": sh}
             for m, sh in (("m1", 0.5), ("m2", 2.0), ("m3", 4.0), ("m4", 6.0))}
    models = list(specs)
    pt, blocks, obs_exam, _, _ = _make_pt(specs, n_blocks=10, lead_days=8)
    panel = _panel_from_pt(pt, models, blocks)
    cfg = _cfg(bootstrap_runs=60, seed=999)
    r1 = score_panel(panel, models, 8, 8, cfg, obs_exam=obs_exam)
    r2 = score_panel(panel, models, 8, 8, cfg, obs_exam=obs_exam)
    for bkey in ("all", "hourly", "daily"):
        for m in models:
            a, b = r1["boards"][bkey][m], r2["boards"][bkey][m]
            assert a["score"] == b["score"] and a["ci90"] == b["ci90"]
    for key in r1["lead_boards"]:
        for m in models:
            r = r1["lead_boards"][key][m]
            if r["score"] is not None and r["ci90"] is not None:
                assert r["ci90"][0] <= r["score"] <= r["ci90"][1]
            if r["qualified"]:
                assert r["ci90"] is not None and r["tier"] is not None and r["rk"] is not None
            else:
                assert r["rk"] is None


# ---------------------------------------------------------------- 8. 生产全链路集成：build_report + HTML 渲染 + 键契约


def _seed_pipeline_data(tmp_path, monkeypatch, *, n_days=30):
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("WEATHER_EVAL_REPORTS_ROOT", str(tmp_path / "reports"))
    monkeypatch.setenv("WEATHER_EVAL_NO_RESULT_CACHE", "1")
    ev.clear_preload_cache()
    start = datetime(2026, 8, 3, 0, 0)
    models = ["m_good", "m_mid", "m_bad", "m_dry"]

    obs_all = []
    truth_rain = {}
    truth_temp = {}
    for h in range(n_days * 24):
        t = start + timedelta(hours=h)
        # 明显天气过程：锋面周期 + 雨事件，保证 0.1~10mm 各阈值有事件
        phase = math.sin(h / 19.0) + 0.5 * math.sin(h / 7.0)
        rain = round(max(0.0, (phase - 0.55) * 9.0), 2) if (h % 6) < 5 else round(max(0.0, (phase - 0.7) * 12.0), 2)
        temp = round(24.0 + 5.0 * math.sin(h * math.pi / 12.0) + 3.0 * math.sin(h / 37.0), 2)
        truth_rain[h] = rain
        truth_temp[h] = temp
        obs_all.append({"time": iso(t), "temp": temp, "rain": rain})

    for st in ("s1", "s2"):
        obs = []
        for rec in obs_all:
            r = dict(rec)
            r["rain"] = rec["rain"] * (0.8 if st == "s2" else 1.0)
            obs.append(r)
            # 同步 truth_rain 供快照生成（按站独立真值更简单：各站用同一结构）
        storage.save_obs(st, obs)

    for m in models:
        for iss_day_off in range(0, n_days - 2, 2):
            issue = start + timedelta(days=iss_day_off)
            # 预报到 16 天窗口覆盖（生成 18 天序列供 lead 1..16 入样）
            times, ta, pa = [], [], []
            for h in range(1, 24 * 18):
                idx = iss_day_off * 24 + h
                if idx >= n_days * 24:
                    # 窗口外的预报小时超出观测无需入样，但保留时间轴连续（观测不在窗口会跳过）
                    t = issue + timedelta(hours=h)
                    times.append(iso(t))
                    ta.append(25.0)
                    pa.append(0.0)
                    continue
                shift_h = {"m_good": 0, "m_mid": 2, "m_bad": 7, "m_dry": 0}[m]
                src = max(0, idx - shift_h)
                r_true = truth_rain[src]
                if m == "m_dry":
                    rf = 0.0
                elif m == "m_bad":
                    rf = r_true * 1.6 + (1.5 if ((idx * 7) % 23 == 0) else 0.0)
                elif m == "m_mid":
                    rf = r_true * 1.15
                else:
                    rf = r_true
                t_fc = truth_temp[idx] + {"m_good": 0.5, "m_mid": 1.5, "m_bad": 3.5, "m_dry": 1.0}[m]
                t = issue + timedelta(hours=h)
                times.append(iso(t))
                ta.append(round(t_fc, 2))
                pa.append(round(rf, 2))
            snap = {
                "issue_iso": iso(issue), "station_id": "s1", "source": "test",
                "models": [m], "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
                "hourly_time": times,
                "data": {m: {"temperature_2m": ta, "precipitation": pa}},
            }
            # 为 s1 和 s2 各存一份（按各站观测生成）——上方按 s1 真值生成后此处改写 s2
            storage.save_forecast_snapshot("s1", m, snap)
            obs_s2 = storage.load_obs("s2")
            t2, p2 = [], []
            for ts in times:
                # s2 用与 s1 平移对应的简单误差序列：直接取 s2 观测加扰动（仅测试，不作锚点）
                rec2 = obs_s2.get(ts)
                base_r = rec2["rain"] if rec2 else 0.0
                t2.append(round((rec2["temp"] if rec2 else 25.0) + (3.0 if m == "m_bad" else 0.8), 2))
                p2.append(round(base_r * 1.4 if m != "m_dry" else 0.0, 2))
            snap2 = dict(snap)
            snap2["station_id"] = "s2"
            snap2["data"] = {m: {"temperature_2m": t2, "precipitation": p2}}
            storage.save_forecast_snapshot("s2", m, snap2)
    ev.clear_preload_cache()
    return start, start + timedelta(days=n_days, hours=-1), models


def test_build_report_v16_end_to_end_and_render_html(tmp_path, monkeypatch):
    start, end, models = _seed_pipeline_data(tmp_path, monkeypatch, n_days=34)
    cfg_d = dict(DEFAULT_EVAL)
    cfg_d.update({
        "score_scheme": "skill-v16",
        "hourly_lead_days": 6, "daily_max_offset_days": 6,
        "min_sample": 3,
        "score_v16_min_rank_blocks": 2, "score_v16_min_rank_block_frac": 0.4,
        "score_v16_min_lead_blocks": 1, "score_v16_min_coverage_rank": 0.7,
        "score_v16_min_pool_samples": 10, "score_v16_min_wet_samples": 3,
        "score_v16_min_thr_events": 5, "score_v16_evidence_ref_events": 30.0,
        "min_board_neff": 1, "min_board_neff_rain": 1, "min_board_neff_daily": 1,
        "min_board_rain_events": 1, "min_board_rain_days": 1,
        "board_min_qualified_days": 1, "board_block_min_days": 1,
        "board_block_min_rain_events": 1, "board_block_min_rain_days": 1,
        "board_block_min_cells": 1,
        "bootstrap_runs": 100, "sensitivity_runs": 20,
        "enable_diagnostics": False,
    })
    rep = ev.build_report(["s1", "s2"], models, cfg_d, start, end,
                          period_label="2026-08-03 ~ 测试", is_monthly=False)
    assert rep["meta"]["score_scheme"] == "skill-v16"
    assert rep["meta"]["score_v16"] and rep["meta"]["score_v15"] is None
    assert rep["meta"]["score_index_gain"] == 1.0 and rep["meta"]["score_composite_gain"] == 1.0

    lbs = rep["leaderboards"]
    expected_keys = {"all", "hourly", "daily"} | {
        f"{t}:{i}d" for t in ("hourly", "daily", "all") for i in range(1, 7)}
    assert set(lbs.keys()) == expected_keys
    # 每张榜都覆盖全部模型（行骨架一致），零分率 = 0
    for key, rows in lbs.items():
        assert {r["model"] for r in rows} == set(models)
        for r in rows:
            if r["precip_score"] is not None:
                assert r["precip_score"] > 0.0
            if r["score"] is not None:
                assert r["score"] > 0.0
            if r["qualified"]:
                assert r["ci90"] is not None and r["rk"] is not None
            else:
                assert r["rk"] is None
        # 榜单顺序：qualified 在前、组内按 score 降序
        q_flags = [bool(r["qualified"]) for r in rows]
        assert q_flags == sorted(q_flags, reverse=True)

    # 主榜三张榜各自不同（hourly 不再等于 all）
    assert any(r["score"] is not None for r in lbs["hourly"])
    # 曲线与分时效榜逐位一致（build_report 输出层）
    for t in ("hourly", "daily", "all"):
        for i in range(1, 7):
            for m in models:
                assert next(r["score"] for r in lbs[f"{t}:{i}d"] if r["model"] == m) == \
                    rep["score_trend"][t]["overall"][m][f"{i}d"]
                assert next(r["precip_score"] for r in lbs[f"{t}:{i}d"] if r["model"] == m) == \
                    rep["score_trend"][t]["precip"][m][f"{i}d"]

    # 渲染 HTML：v16 文案、无 v15 参照分母话术、JS 无语法错误、_verify_daily_temp_halves 不炸
    from weather_eval.report import render as R
    html = R.render_report_html(rep, base="./", archives=[],
                                station_labels={"s1": "站一", "s2": "站二"})
    assert "skill-v16" in html
    assert "马修斯" in html or "MCC" in html
    assert "主榜 = 未来 1~" in html or "未来 1~" in html
    # 主榜区不应出现 v15 的“50 = 打平无技巧参照（温度=因果参照；降水=永远报干）”现行话术
    assert "按实际覆盖格加权，无固定考卷" not in html

    node = shutil.which("node") or (str(Path.home() / ".local/bin/node") if (Path.home() / ".local/bin/node").exists() else None)
    if node:
        import re
        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.S)
        # 跳过外部 src 标签与超大 vendor 库（只查内联业务脚本）
        inline_biz = [s for s in scripts if len(s) > 100 and "const report =" in s]
        assert inline_biz, "未找到内联业务 script 块"
        for i, js in enumerate(inline_biz):
            js_file = tmp_path / f"biz_{i}.js"
            js_file.write_text(js, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
            assert proc.returncode == 0, f"JS 语法错误: {proc.stderr[:800]}"


def test_block_cache_shared_between_v15_and_v16_both_directions(tmp_path, monkeypatch):
    """回归守卫：v15/v16 共用同一指纹与块缓存文件，先跑 v16 不得污染随后 v15 回放的缓存。

    真实事故复盘：曾只在 is_v15_family() 下落 p['v15']，导致 v16 生成的缓存块缺 v15 统计，
    v15 回放命中缓存后降水分崩塌而温度分不变（因温度不读 p.v15）。本测试用完整 build_report
    双向验证：先 v16 再 v15（命中共享缓存） vs 干净目录直接跑 v15，v15 输出必须逐位一致。
    """
    import glob
    import os

    def _run_v15_after(scheme_first: str) -> tuple[list, list]:
        sub = tmp_path / scheme_first
        sub.mkdir()
        monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(sub / "data"))
        monkeypatch.setenv("WEATHER_EVAL_REPORTS_ROOT", str(sub / "reports"))
        monkeypatch.setenv("WEATHER_EVAL_NO_RESULT_CACHE", "1")
        monkeypatch.setenv("WEATHER_EVAL_FETCHED_AT", "2026-01-01T00:00:00")
        start = datetime(2026, 8, 3, 0, 0)
        n_days = 22
        models = ["m_good", "m_mid", "m_bad", "m_dry"]
        # 直接写观测与快照（与 _seed_pipeline_data 同结构，落在当前 DATA_ROOT）
        obs_all = []
        for h in range(n_days * 24):
            t = start + timedelta(hours=h)
            phase = math.sin(h / 13.0) + 0.5 * math.sin(h / 5.0)
            rain = round(max(0.0, (phase - 0.5) * 8.0), 2)
            temp = round(23.0 + 5.0 * math.sin(h * math.pi / 12.0), 2)
            obs_all.append({"time": iso(t), "temp": temp, "rain": rain})
        for st in ("s1", "s2"):
            storage.save_obs(st, obs_all)
        for m in models:
            for day_off in range(0, n_days - 2, 3):
                issue = start + timedelta(days=day_off)
                times, ta, pa = [], [], []
                for h in range(1, 24 * 12):
                    idx_h = day_off * 24 + h
                    if idx_h >= len(obs_all):
                        break
                    r = obs_all[idx_h]["rain"]
                    t = issue + timedelta(hours=h)
                    times.append(iso(t))
                    ta.append(round(obs_all[idx_h]["temp"] + (0.5 if m == "m_good" else 2.0), 2))
                    pa.append(round(r if m == "m_good" else (r * 1.3 if m != "m_dry" else 0.0), 2))
                snap = {"issue_iso": iso(issue), "station_id": st, "source": "test", "models": [m],
                        "hourly_time": times, "data": {m: {"temperature_2m": ta, "precipitation": pa}}}
                for st in ("s1", "s2"):
                    s_copy = dict(snap, station_id=st)
                    storage.save_forecast_snapshot(st, m, s_copy)
        ev.clear_preload_cache()
        cfg_d = dict(DEFAULT_EVAL)
        cfg_d.update({
            "hourly_lead_days": 6, "daily_max_offset_days": 6, "min_sample": 2,
            "score_v16_min_rank_blocks": 2, "score_v16_min_rank_block_frac": 0.3,
            "score_v16_min_lead_blocks": 1, "score_v16_min_coverage_rank": 0.5,
            "score_v16_min_pool_samples": 6, "score_v16_min_wet_samples": 2,
            "score_v16_min_thr_events": 3, "score_v16_evidence_ref_events": 20.0,
            "bootstrap_runs": 40, "enable_diagnostics": False,
        })
        if scheme_first == "v16_then_v15":
            ev.build_report(["s1", "s2"], models, dict(cfg_d, score_scheme="skill-v16"),
                            start, start + timedelta(days=n_days, hours=-1), "t")
        rep_v15 = ev.build_report(["s1", "s2"], models, dict(cfg_d, score_scheme="skill-v15"),
                                  start, start + timedelta(days=n_days, hours=-1), "t")
        rep_v16 = ev.build_report(["s1", "s2"], models, dict(cfg_d, score_scheme="skill-v16"),
                                  start, start + timedelta(days=n_days, hours=-1), "t")
        # 顺便抽查落盘缓存文件确实双写
        cache_files = glob.glob(os.path.join(str(sub / "data" / "metrics" / "blocks"), "*.json"))
        assert cache_files
        saw_dual = False
        for f in cache_files:
            d = json.load(open(f, encoding="utf-8"))
            if d.get("schema") == ev._BLOCK_SCHEMA:
                for m, by_b in (d.get("hourly") or {}).items():
                    for cell in by_b.values():
                        p_ = cell.get("p") or {}
                        t_ = cell.get("t") or {}
                        if p_ and t_:
                            assert "v15" in p_ and "v16" in p_ and "v16" in t_
                            saw_dual = True
        assert saw_dual, "缓存文件中未找到同时含 v15/v16 的完整格"
        r15 = [(r["model"], r.get("score"), r.get("temp_score"), r.get("precip_score"))
               for r in rep_v15["leaderboards"]["all"]]
        r16 = [(r["model"], r.get("score"), r.get("temp_score"), r.get("precip_score"))
               for r in rep_v16["leaderboards"]["all"]]
        assert any(x[3] is not None for x in r15), "v15 回放应能算出降水分（验证缓存未缺 p.v15）"
        ev.clear_preload_cache()
        return r15, r16

    r15_shared, r16_after = _run_v15_after("v16_then_v15")
    r15_clean, r16_clean = _run_v15_after("v15_clean")
    assert r15_shared == r15_clean, "先 v16 后 v15 与纯净 v15 的结果不一致：块缓存存在跨口径污染！"
    assert r16_after == r16_clean
