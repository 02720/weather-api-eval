"""skill-v19 核心数学性质、数据契约与发布不变量测试。"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from weather_eval.config import DEFAULT_EVAL, load_config
from weather_eval.evaluate import _seven_day_blocks
from weather_eval.score_v19 import (
    V19Config, build_v19_answers, config_from_mapping, score_panel_v19,
    _precip_window_arrays, _slice_pair_stats, _solve_slice_batch,
)


def _snapshot(model: str, issue: datetime, fetched: datetime | None,
              hours: list[datetime], temps: list[float | None],
              rains: list[float | None], *, daily_time: list[str] | None = None,
              daily: dict | None = None) -> dict:
    snap = {
        "issue_iso": issue.strftime("%Y-%m-%dT%H:%M"),
        "hourly_time": [t.strftime("%Y-%m-%dT%H:%M") for t in hours],
        "data": {model: {
            "temperature_2m": temps,
            "precipitation": rains,
        }},
        "station_id": "s1",
    }
    if fetched is not None:
        snap["fetched_at_bj"] = fetched.strftime("%Y-%m-%dT%H:%M:%S")
    if daily_time is not None:
        snap["daily_time"] = daily_time
    if daily is not None:
        snap["daily"] = {model: daily}
    return snap


def _full_band_dataset(n_days: int = 20):
    """覆盖 1..16 全部提前天带的合成数据：逐日一次起报、17 天时间轴。"""
    start = datetime(2026, 9, 1, 0, 0)
    end = start + timedelta(days=n_days, hours=-1)
    hours = [start + timedelta(hours=h) for h in range(n_days * 24)]
    rng = np.random.default_rng(1)
    truth_rain = {}
    for h in range(n_days * 24):
        wet = (h % 24 in (2, 3, 14, 15)) and ((h // 24) % 2 == 0)
        truth_rain[h] = (round(0.2 + (h % 7) * 0.5 + (2.0 if h % 24 == 14 else 0.0), 2)
                         if wet else 0.0)
    truth_temp = {h: round(20.0 + 5.0 * np.sin(h / 12.0) + float(rng.normal(0, 0.3)), 2)
                  for h in range(n_days * 24)}
    obs = {"s1": {hours[h].strftime("%Y-%m-%dT%H:%M"): {
        "temp": truth_temp[h], "rain": truth_rain[h]}
        for h in range(n_days * 24)}}
    return start, end, hours, truth_temp, truth_rain, obs


def _build_snaps(models_transform, n_days: int, start: datetime,
                 truth_temp, truth_rain) -> dict:
    snaps: dict[tuple[str, str], list[dict]] = {}
    for m, fn in models_transform.items():
        arr = []
        for d in range(0, n_days - 1):
            issue = start + timedelta(days=d)
            fetched = issue + timedelta(minutes=9)
            times = [issue + timedelta(hours=hh) for hh in range(1, 24 * 17)]
            temps, rains = [], []
            for t in times:
                h = int((t - start).total_seconds() // 3600)
                if h >= n_days * 24:
                    temps.append(20.0)
                    rains.append(0.0)
                    continue
                tf, rf = fn(truth_temp[h], truth_rain[h])
                temps.append(tf)
                rains.append(rf)
            arr.append(_snapshot(m, issue, fetched, times, temps, rains))
        snaps[("s1", m)] = arr
    return snaps


def _cfg(**kw) -> V19Config:
    base = dict(bootstrap_runs=20, min_pair_days=1, min_pair_blocks=1)
    base.update(kw)
    return V19Config(**base)


def test_perfect_forecast_100_identities_and_board_contract():
    start, end, hours, tt, tr, obs = _full_band_dataset(20)
    specs = {
        "perfect": lambda t, r: (t, r),
        "ok": lambda t, r: (t + 0.5, r * 1.1),
        "bad": lambda t, r: (t + 2.0, r * 2.0 + 0.5),
    }
    snaps = _build_snaps(specs, 20, start, tt, tr)
    out = score_panel_v19(
        obs, snaps, ["s1"], list(specs), start, end,
        _seven_day_blocks(start, end), _cfg(), bootstrap=True)
    assert len(out["boards"]) == 51
    assert len(out["lead_boards"]) == 48
    for name, rows in out["boards"].items():
        for m, r in rows.items():
            for key in ("score", "temp_score", "precip_score", "rk", "tier",
                        "ci90", "coverage", "cov_lead", "acc_in_cov",
                        "gap_inacc", "gap_missing", "cov_hT", "cov_hP",
                        "cov_dT", "cov_dP", "data_days", "lead_min", "lead_max",
                        "flags", "wet_q_share", "rank_eligible", "comparable"):
                assert key in r, (name, m, key)
        pr = rows["perfect"]
        if pr["score"] is not None:
            assert pr["score"] >= 99.8, (name, pr["score"])
            assert pr["rk"] == 1
    # 恒等式：score = α·temp + (1−α)·precip
    for name, rows in out["boards"].items():
        for m, r in rows.items():
            if r["score"] is not None and r["temp_score"] is not None \
                    and r["precip_score"] is not None:
                assert abs(r["score"] - 0.5 * (r["temp_score"] + r["precip_score"])) <= 0.011
    # 主榜 = 分时效榜按冻结权重加权（未覆盖格 0）
    w = np.asarray(out["meta"]["main_lead_weights"], dtype=float)
    for name in ("hourly", "daily", "all"):
        for m in specs:
            vals = []
            for b in range(1, 17):
                q = out["boards"][f"{name}:{b}d"][m]["score"]
                vals.append(0.0 if q is None else q)
            agg = float(np.dot(w, vals))
            assert abs(out["boards"][name][m]["score"] - agg) <= 0.05, (name, m)
    # 覆盖分解与趋势逐位一致
    for name, rows in out["boards"].items():
        for m, r in rows.items():
            if r["score"] is not None and r["acc_in_cov"] is not None:
                assert abs(r["score"] - r["coverage"] * r["acc_in_cov"]) <= 0.05
                assert abs(100.0 - r["score"]
                           - (r["gap_inacc"] + r["gap_missing"])) <= 0.05
                assert 0.0 <= r["coverage"] <= 1.0
    for trk in ("hourly", "daily", "all"):
        for b in range(1, 17):
            for m in specs:
                assert (out["trend"][trk]["overall"][m][f"{b}d"]
                        == out["boards"][f"{trk}:{b}d"][m]["score"])
                assert (out["trend"][trk]["temp"][m][f"{b}d"]
                        == out["boards"][f"{trk}:{b}d"][m]["temp_score"])


def test_always_dry_and_always_wet_get_zero_precip():
    start, end, hours, tt, tr, obs = _full_band_dataset(20)
    specs = {
        "perfect": lambda t, r: (t, r),
        "dry": lambda t, r: (t, 0.0),
        "wet": lambda t, r: (t, 0.2),
    }
    snaps = _build_snaps(specs, 20, start, tt, tr)
    out = score_panel_v19(
        obs, snaps, ["s1"], list(specs), start, end,
        _seven_day_blocks(start, end), _cfg(bootstrap_runs=0), bootstrap=False)
    assert out["boards"]["all"]["dry"]["precip_score"] <= 1.0
    assert out["boards"]["all"]["wet"]["precip_score"] <= 0.5
    for b in range(1, 17):
        row = out["boards"][f"hourly:{b}d"]["dry"]
        if row["precip_score"] is not None:
            assert row["precip_score"] <= 1.0, b
    pi = out["meta"]["score_v19"]["pi_by_band"]
    assert set(pi) == {"1h", "3h", "6h", "24h"}
    for arr in pi.values():
        assert len(arr) == 16
        assert all(0.0 <= x <= 1.0 for x in arr)
    assert any(abs(a - b) > 1e-6 for a, b in zip(pi["1h"], pi["1h"][1:] + pi["1h"][:1]))


def test_anti_gaming_transformations():
    start, end, hours, tt, tr, obs = _full_band_dataset(20)
    specs = {
        "base": lambda t, r: (t, r),
        "add01": lambda t, r: (t, r + 0.1),
        "zero": lambda t, r: (t, 0.0),
        "double": lambda t, r: (t, r * 2.0),
        "trim": lambda t, r: (t, 0.0 if 0.0 < r < 0.3 else r),
        "half": lambda t, r: (t, r * 0.5),
    }
    snaps = _build_snaps(specs, 20, start, tt, tr)
    out = score_panel_v19(
        obs, snaps, ["s1"], list(specs), start, end,
        _seven_day_blocks(start, end), _cfg(bootstrap_runs=0), bootstrap=False)
    base = out["boards"]["all"]["base"]["precip_score"]
    add = out["boards"]["all"]["add01"]["precip_score"]
    zero = out["boards"]["all"]["zero"]["precip_score"]
    dbl = out["boards"]["all"]["double"]["precip_score"]
    trim = out["boards"]["all"]["trim"]["precip_score"]
    half = out["boards"]["all"]["half"]["precip_score"]
    assert add <= 1.0 and zero <= 1.0
    assert dbl <= base + 0.5
    assert trim <= base + 0.5
    assert half <= base + 3.0


def test_pool_stability_leave_one_out():
    start, end, hours, tt, tr, obs = _full_band_dataset(20)
    specs = {
        "a": lambda t, r: (t + 0.3, r * 0.8),
        "b": lambda t, r: (t + 0.6, r * 1.0),
        "c": lambda t, r: (t + 0.9, r * 1.2),
        "d": lambda t, r: (t + 1.2, r * 0.9),
    }
    snaps = _build_snaps(specs, 20, start, tt, tr)
    full = score_panel_v19(
        obs, snaps, ["s1"], list(specs), start, end,
        _seven_day_blocks(start, end), _cfg(bootstrap_runs=0), bootstrap=False)
    base = {m: full["boards"]["all"][m]["score"] for m in specs}
    for drop in specs:
        rem = [m for m in specs if m != drop]
        out = score_panel_v19(
            obs, snaps, ["s1"], rem, start, end,
            _seven_day_blocks(start, end), _cfg(bootstrap_runs=0), bootstrap=False)
        shift = max(abs(out["boards"]["all"][m]["score"] - base[m]) for m in rem)
        assert shift < 0.6, (drop, shift)


def test_bootstrap_deterministic_and_non_degenerate():
    start, end, hours, tt, tr, obs = _full_band_dataset(14)
    specs = {
        "a": lambda t, r: (t + 0.2, r * 0.9),
        "b": lambda t, r: (t + 0.8, r * 1.1),
        "c": lambda t, r: (t + 1.5, r * 1.3),
    }
    snaps = _build_snaps(specs, 14, start, tt, tr)
    cfg = _cfg(bootstrap_runs=20)
    o1 = score_panel_v19(
        obs, snaps, ["s1"], list(specs), start, end,
        _seven_day_blocks(start, end), cfg, bootstrap=True)
    o2 = score_panel_v19(
        obs, snaps, ["s1"], list(specs), start, end,
        _seven_day_blocks(start, end), cfg, bootstrap=True)
    for m in specs:
        a, b = o1["boards"]["all"][m], o2["boards"]["all"][m]
        assert a["score"] == b["score"]
        assert a["ci90"] == b["ci90"]
        assert a["rk"] == b["rk"]
        assert a["tier"] == b["tier"]
        assert a["ci90"] is not None and a["ci90"][1] > a["ci90"][0]


def test_t_info_seal_dedup_and_fallback_count():
    start = datetime(2026, 9, 1, 0, 0)
    end = start + timedelta(hours=5)
    hours = [start + timedelta(hours=h) for h in range(6)]
    obs = {"s1": {t.strftime("%Y-%m-%dT%H:%M"): {"temp": 20.0, "rain": 0.0}
                  for t in hours}}
    issue = start
    # fetched 01:09 → t_info=02:00；只有 v>=03:00 封存
    fetched = start + timedelta(hours=1, minutes=9)
    snap = _snapshot("m", issue, fetched, hours, [20.0] * 6, [0.0] * 6)
    cases = build_v19_answers(
        obs, {("s1", "m"): [snap]}, ["s1"], ["m"], start, end,
        _seven_day_blocks(start, end), V19Config())
    tbl = cases["answers"][("T", "hourly")]
    assert tbl["m"].size == 3  # 03/04/05
    # 缺 fetched → 回退 issue，并计数
    snap2 = _snapshot("m", issue, None, hours, [20.0] * 6, [0.0] * 6)
    cases2 = build_v19_answers(
        obs, {("s1", "m"): [snap2]}, ["s1"], ["m"], start, end,
        _seven_day_blocks(start, end), V19Config())
    assert cases2["meta"]["t_info_fallback_count"] == 1
    # 同一时段同一题两份快照只留 t_info 最晚的一份
    late_fetched = start + timedelta(hours=2, minutes=1)  # t_info=03:00
    snap_late = _snapshot("m", issue, late_fetched, hours,
                          [25.0] * 6, [0.0] * 6)
    cases3 = build_v19_answers(
        obs, {("s1", "m"): [snap, snap_late]}, ["s1"], ["m"], start, end,
        _seven_day_blocks(start, end), V19Config())
    tbl3 = cases3["answers"][("T", "hourly")]
    # 04/05 同一题被 t_info 更晚的 late 覆盖；03 只有早快照封存
    assert tbl3["m"].size == 3
    order = np.argsort(tbl3["target"])
    assert np.allclose(tbl3["err"][order], [0.0, 5.0, 5.0])


def test_daily_fallback_none_and_zmtq_hourly_precip_disabled():
    start = datetime(2026, 9, 1, 0, 0)
    end = start + timedelta(days=4, hours=23)
    hours = [start + timedelta(hours=h) for h in range(5 * 24)]
    obs = {"s1": {t.strftime("%Y-%m-%dT%H:%M"): {"temp": 20.0, "rain": 0.0}
                  for t in hours}}
    # T9：日块全 None、小时也全 None → 不得产生任何日作答
    issue = start
    fetched = start + timedelta(minutes=5)
    snap_none = _snapshot(
        "m", issue, fetched, [], [], [],
        daily_time=[str((start + timedelta(days=d)).date()) for d in range(5)],
        daily={"temp_max": [None] * 5, "temp_min": [None] * 5,
               "precipitation": [None] * 5})
    cases = build_v19_answers(
        obs, {("s1", "m"): [snap_none]}, ["s1"], ["m"], start, end,
        _seven_day_blocks(start, end), V19Config())
    assert cases["answers"][("T", "daily")]["m"].size == 0
    assert cases["answers"][("P", "daily")]["m"].size == 0
    # 最美天气小时降水已恢复评测（继续观察接口口径），原生日降水照常评
    z_snap = _snapshot(
        "zmtq_v1", issue, fetched, hours,
        [20.0] * len(hours), [1.0 if t.hour in (3, 15) else 0.0 for t in hours],
        daily_time=[str((start + timedelta(days=d)).date()) for d in range(5)],
        daily={"temp_max": [22.0] * 5, "temp_min": [18.0] * 5,
               "precipitation": [0.0, 1.0, 0.0, 0.0, 0.0]})
    cases2 = build_v19_answers(
        obs, {("s1", "zmtq_v1"): [z_snap]}, ["s1"], ["zmtq_v1"], start, end,
        _seven_day_blocks(start, end), V19Config())
    assert cases2["answers"][("P", "hourly")]["m"].size > 0
    assert cases2["answers"][("P", "daily")]["m"].size > 0
    assert cases2["meta"]["disabled_hourly_precip_models"] == []


def test_precip_window_never_bridges_gaps():
    mins = np.array([0, 60, 420, 480], dtype=np.int64)
    f = np.ones(4) * 2.0
    o = np.ones(4) * 1.0
    sealed = np.ones(4, dtype=bool)
    base = np.ones(4, dtype=bool)
    band = np.ones(4, dtype=np.int64)
    _, _, v3, _ = _precip_window_arrays(
        mins, f, o, sealed, base, band, 16, 3, (0.1, 3, 7, 15, 30))
    assert not v3.any()
    mins2 = np.array([0, 60, 120], dtype=np.int64)
    _, _, v3b, _ = _precip_window_arrays(
        mins2, f[:3], o[:3], sealed[:3], base[:3], band[:3], 16, 3,
        (0.1, 3, 7, 15, 30))
    assert v3b[1] == 1 and v3b[0] == 0


def test_pairing_symmetry_and_ls_orthogonality():
    M, K = 3, 2
    # 构造三源两两差已知的切片统计（每题同题集，a 应为 [0.1, 0.3, 0.6] 去均值）
    stats = {
        "own_sum": np.zeros((K, M)), "own_cnt": np.zeros((K, M)),
        "pair_sum_i": np.zeros((K, M, M)),
        "pair_sum_j": np.zeros((K, M, M)),
        "pair_cnt": np.zeros((K, M, M)),
        "pair_days": np.zeros((K, M, M)),
    }
    d = np.array([0.4, 0.2, 0.0])
    for k in range(K):
        for i in range(M):
            stats["own_sum"][k, i] = d[i] * 10
            stats["own_cnt"][k, i] = 10
        for i in range(M):
            for j in range(i + 1, M):
                stats["pair_sum_i"][k, i, j] = d[i] * 10
                stats["pair_sum_j"][k, i, j] = d[j] * 10
                stats["pair_cnt"][k, i, j] = 10
                stats["pair_days"][k, i, j] = 10
    sol = _solve_slice_batch(stats, np.ones((1, K)), M)
    a = sol["a"][0]
    assert np.allclose(a, d - d.mean(), atol=1e-9)
    assert abs(float(a.sum())) < 1e-9
    assert np.allclose(sol["D"][0], d)


def test_sparse_slice_rank_gate_and_config_contract():
    start = datetime(2026, 9, 1, 0, 0)
    end = start + timedelta(days=2, hours=23)
    hours = [start + timedelta(hours=h) for h in range(3 * 24)]
    obs = {"s1": {t.strftime("%Y-%m-%dT%H:%M"): {"temp": 20.0, "rain": 0.0}
                  for t in hours}}
    issue = start
    fetched = start + timedelta(minutes=5)
    snaps = {("s1", m): [_snapshot(m, issue, fetched, hours,
                                   [20.0 + i for _ in range(len(hours))],
                                   [0.0] * len(hours))]
             for i, m in enumerate(("a", "b"))}
    cfg = V19Config(bootstrap_runs=10, min_pair_days=100, min_pair_blocks=2)
    out = score_panel_v19(
        obs, snaps, ["s1"], ["a", "b"], start, end,
        _seven_day_blocks(start, end), cfg, bootstrap=True)
    row = out["boards"]["hourly:1d"]["a"]
    assert row["rank_eligible"] is False and row["rk"] is None
    assert "rank_not_eligible" in row["flags"]
    # 配置单一事实源
    c = V19Config()
    cfg_yaml = load_config(None).eval
    for key, val in (
        ("score_v19_main_leads", c.main_leads),
        ("score_v19_lead_half_life_days", c.lead_half_life_days),
        ("score_v19_alpha_temp", c.alpha_temp),
        ("score_v19_daily_track_weight", c.daily_track_weight),
        ("score_v19_temp_cap_c", c.temp_cap_c),
        ("score_v19_slot_hours", c.slot_hours),
        ("score_v19_lead_max_hours", c.lead_max_hours),
        ("score_v19_daily_min_hours", c.daily_min_hours),
        ("score_v19_daily_api_mode_min_share", c.daily_api_mode_min_share),
        ("score_v19_min_pair_days", c.min_pair_days),
        ("score_v19_min_pair_blocks", c.min_pair_blocks),
        ("score_v19_bootstrap_runs", c.bootstrap_runs),
        ("score_v19_bootstrap_seed", c.bootstrap_seed),
        ("score_v19_ci_level", c.ci_level),
        ("score_v19_ci_wide_threshold", c.ci_wide_threshold),
        ("score_v19_short_sample_days", c.short_sample_days),
    ):
        assert key in DEFAULT_EVAL and key in cfg_yaml, key
        if isinstance(val, float):
            assert float(DEFAULT_EVAL[key]) == pytest.approx(float(val))
            assert float(cfg_yaml[key]) == pytest.approx(float(val))
        else:
            assert DEFAULT_EVAL[key] == val and cfg_yaml[key] == val
    assert config_from_mapping(dict(DEFAULT_EVAL)) == V19Config()