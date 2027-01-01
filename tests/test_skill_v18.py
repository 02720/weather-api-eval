"""skill-v18 核心数学性质、数据契约与发布不变量测试。"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from weather_eval.config import DEFAULT_EVAL, load_config
from weather_eval.score_v18 import (
    V18Config, config_from_mapping, shifted_poisson_deviance,
    hyperbolic_utility, _multiscale_precip_loss, _fit_one_panel,
    build_v18_cases, score_panel_v18,
)
from weather_eval.score_v18 import _band_and_main_losses  # noqa: F401


def _obs_hour(t: datetime, temp: float | None, rain: float | None) -> dict:
    return {"temp": temp, "rain": rain}


def _snapshot(model: str, issue: datetime, fetched: datetime,
              hours: list[datetime], temps: list[float | None],
              rains: list[float | None]) -> dict:
    return {
        "issue_iso": issue.strftime("%Y-%m-%dT%H:%M"),
        "fetched_at_bj": fetched.strftime("%Y-%m-%dT%H:%M:%S"),
        "hourly_time": [t.strftime("%Y-%m-%dT%H:%M") for t in hours],
        "data": {model: {
            "temperature_2m": temps,
            "precipitation": rains,
        }},
        "station_id": "s1",
    }


def _blocks_for(start: datetime, end: datetime) -> list[dict]:
    out = []
    cur = start.date()
    while cur <= end.date():
        e = min(cur + timedelta(days=6), end.date())
        out.append({"start": cur.isoformat(), "end": e.isoformat(),
                    "days": (e - cur).days + 1,
                    "key": f"{cur.isoformat()}_{e.isoformat()}"})
        cur = e + timedelta(days=1)
    return out


def test_spois_strictly_consistent_with_mean():
    """移位泊松偏差对条件均值严格一致；完美预报 0，零值原生合法。"""
    assert abs(shifted_poisson_deviance(0.0, 0.0, 0.5)) < 1e-15
    assert abs(shifted_poisson_deviance(2.3, 2.3, 0.5)) < 1e-15
    rng = np.random.default_rng(7)
    # 零膨胀：80% 干、20% 指数雨量（均值 0.6 mm）
    y = np.where(rng.random(20000) < 0.8, 0.0, rng.exponential(3.0, size=20000))
    mu = float(y.mean())
    cands = [0.0, 0.2, mu * 0.5, mu, mu * 2.0, mu * 3.0]
    losses = [float(shifted_poisson_deviance(c, y, 0.5).mean()) for c in cands]
    best = cands[int(np.argmin(losses))]
    assert abs(best - mu) < 1e-9, (best, mu, losses)
    assert losses[cands.index(mu)] < losses[0]
    assert losses[cands.index(mu)] < losses[-1]


def test_hyperbolic_utility_anchor_and_monotonicity():
    assert abs(hyperbolic_utility(0.0, 5.0) - 100.0) < 1e-12
    assert abs(hyperbolic_utility(5.0, 5.0) - 50.0) < 1e-12
    xs = np.array([0.0, 1.0, 2.5, 5.0, 10.0, 50.0])
    ys = np.array([hyperbolic_utility(x, 5.0) for x in xs])
    assert np.all(np.diff(ys) < 0.0)
    assert np.all((ys > 0.0) & (ys <= 100.0))


def test_multiscale_window_never_bridges_gaps():
    """缺测/时间断缝处的 3h/6h 守恒窗必须断开，绝不跨缝算平均。"""
    # 两段各有 2 小时、中间断缝：没有任何合法的连续 3 小时窗
    mins = np.array([0, 60, 420, 480], dtype=np.int64)
    f = np.ones(4) * 2.0
    o = np.ones(4) * 1.0
    sealed = np.ones(4, dtype=bool)
    target = np.ones(4, dtype=bool)
    loss3 = _multiscale_precip_loss(
        mins, -60, f, o, sealed, target, a_hour=0.5, windows=((3, 1.0),))
    assert np.all(~np.isfinite(loss3))
    # 连续 3 小时后，中心点应有有限 3h 窗损失
    mins2 = np.array([0, 60, 120], dtype=np.int64)
    loss3b = _multiscale_precip_loss(
        mins2, -60, f[:3], o[:3], sealed[:3], target[:3],
        a_hour=0.5, windows=((3, 1.0),))
    assert np.isfinite(loss3b[1]) and not np.isfinite(loss3b[0])


def test_t_info_seal_and_no_lookahead():
    """t_info = ceil_hour(max(issue, fetched))；封存前的有效时刻绝不入样。"""
    start = datetime(2026, 9, 1, 0, 0)
    end = datetime(2026, 9, 1, 23, 0)
    hours = [start + timedelta(hours=h) for h in range(4)]
    obs = {"s1": {t.strftime("%Y-%m-%dT%H:%M"): _obs_hour(t, 20.0, 0.0)
                  for t in hours}}
    issue = datetime(2026, 9, 1, 0, 0)
    fetched = datetime(2026, 9, 1, 1, 9)       # t_info = 02:00
    snaps = {("s1", "m1"): [_snapshot("m1", issue, fetched, hours,
                                      [20.0] * 4, [0.0] * 4)]}
    cases = build_v18_cases(
        obs, snaps, ["s1"], ["m1"], start, end,
        _blocks_for(start, end), V18Config())
    # 统一严格封存：t−1h ≥ t_info 且 lead_h ≥ 1 ⇒ 仅 03:00 入样
    assert int(cases["hourly"]["T"]["cnt"].sum()) == 1
    assert int(cases["hourly"]["P"]["cnt"].sum()) == 1
    lead = cases["hourly"]["T"]["lead_sum"]
    if len(lead):
        assert float(lead[0]) == 1.0


def test_common_difficulty_panel_no_coverage_bonus():
    """同能力源：只覆盖 1 个带的短源不得因“只答简单题”白拿高分。"""
    M, K, H, S = 3, 3, 2, 1
    SC = S * K
    cfg = V18Config()
    # 构造日粒度 panel：A 只覆盖带 1，B/C 覆盖带 1..2；三者真实相对效应相同（a=0）
    recs = {"m": [], "st": [], "blk": [], "band": [], "day": [],
            "sum": [], "cnt": [], "lead_sum": []}
    cell_d = {(1, 0): 1.0, (1, 1): 1.0, (1, 2): 1.0,
              (2, 0): 4.0, (2, 1): 4.0, (2, 2): 4.0}  # (band, block) 的题目难度损失
    day = 0
    for mi, bands in ((0, (1,)), (1, (1, 2)), (2, (1, 2))):
        for blk in range(K):
            for band in bands:
                for _ in range(7):
                    loss = cell_d[(band, blk)]
                    recs["m"].append(mi)
                    recs["st"].append(0)
                    recs["blk"].append(blk)
                    recs["band"].append(band)
                    recs["day"].append(day % 21)
                    recs["sum"].append(loss)
                    recs["cnt"].append(1.0)
                    recs["lead_sum"].append(float(band * 24))
                    day += 1
    panel = {k: np.asarray(v) for k, v in recs.items()}
    fit = _fit_one_panel(panel, "daily", M, K, H, SC, cfg)
    losses = fit["loss"]
    # A/B/C 能力相同：主榜等效损失应一致（允许极小数值噪声），短源不得更高分
    L = losses["L_main"]
    assert np.all(np.isfinite(L))
    assert abs(L[0] - L[1]) < 1e-6 and abs(L[1] - L[2]) < 1e-6
    # 但分时效榜带 2：A 没有观测 ⇒ NaN（不外推、不填值）
    assert not np.isfinite(losses["L_band"][0, 1])
    assert np.isfinite(losses["L_band"][1, 1])


def test_perfect_forecast_100_and_no_extrapolation():
    """完美预报 = 100；缺失带 score=None，主榜覆盖内期望仍可比。"""
    start = datetime(2026, 9, 1, 0, 0)
    end = datetime(2026, 9, 14, 23, 0)
    hours = [start + timedelta(hours=h) for h in range(14 * 24)]
    obs = {"s1": {t.strftime("%Y-%m-%dT%H:%M"): _obs_hour(
        t, 20.0 + (t.hour % 5), 1.0 if t.hour % 12 == 0 else 0.0)
        for t in hours}}
    issue = start
    fetched = start + timedelta(minutes=9)
    models = ["perfect", "ok", "bad"]
    snaps = {}
    for m in models:
        temps, rains = [], []
        for t in hours:
            o_t = 20.0 + (t.hour % 5)
            o_r = 1.0 if t.hour % 12 == 0 else 0.0
            if m == "perfect":
                temps.append(o_t)
                rains.append(o_r)
            elif m == "ok":
                temps.append(o_t + 0.5)
                rains.append(o_r + (0.2 if o_r else 0.0))
            else:
                temps.append(o_t + 2.0)
                rains.append(o_r * 2.0 + 0.5)
        snaps[("s1", m)] = [_snapshot(m, issue, fetched, hours, temps, rains)]
    cases = build_v18_cases(
        obs, snaps, ["s1"], models, start, end,
        _blocks_for(start, end), V18Config())
    # 完美模型在有观测的格上损失严格为 0
    m_perf = cases["hourly"]["T"]["m"] == 0
    assert cases["hourly"]["T"]["sum"][m_perf].sum() == 0.0
    out = score_panel_v18(
        obs, snaps, ["s1"], models, start, end,
        _blocks_for(start, end), V18Config(), bootstrap=True, bootstrap_runs=20)
    rows = out["boards"]["hourly"]
    assert rows["perfect"]["score"] == 100.0
    assert rows["perfect"]["temp_score"] == 100.0
    assert rows["perfect"]["precip_score"] == 100.0
    # 短覆盖测试：ok 只给前 1 个带回填（通过第二个模型缺数据模拟）
    snaps2 = dict(snaps)
    # 移除 ok 在带 2 之后的全部小时（同时保留带 1）
    h_ok = hours[:24]
    snaps2[("s1", "ok")] = [_snapshot(
        "ok", issue, fetched, h_ok,
        [20.0 + (t.hour % 5) + 0.5 for t in h_ok],
        [1.0 if t.hour % 12 == 0 else 0.0 for t in h_ok])]
    out2 = score_panel_v18(
        obs, snaps2, ["s1"], models, start, end,
        _blocks_for(start, end), V18Config(), bootstrap=True, bootstrap_runs=10)
    assert out2["lead_boards"]["hourly:2d"]["ok"]["score"] is None
    assert out2["lead_boards"]["hourly:1d"]["ok"]["score"] is not None
    assert out2["boards"]["hourly"]["ok"]["score"] is not None


def test_zmtq_hourly_precip_disabled_and_board_contract():
    """zmtq 小时降水口径已证伪：不进小时降水；契约保持 51 榜且恒等式成立。"""
    start = datetime(2026, 9, 1, 0, 0)
    end = datetime(2026, 9, 19, 23, 0)
    hours = [start + timedelta(hours=h) for h in range(19 * 24)]
    obs = {"s1": {t.strftime("%Y-%m-%dT%H:%M"): _obs_hour(
        t, 20.0 + (t.hour % 3), 2.0 if t.hour in (3, 15) else 0.0)
        for t in hours}}
    models = ["zmtq_v1", "m1", "m2"]
    snaps = {}
    for mi, m in enumerate(models):
        # zmtq 小时降水故意填 0/1 编码；应被 v18 停用
        rains = [1.0 if t.hour in (3, 15) else 0.0 for t in hours] if m == "zmtq_v1" \
            else [2.0 if t.hour in (3, 15) else (0.2 * mi) for t in hours]
        temps = [20.0 + (t.hour % 3) + 0.2 * mi for t in hours]
        snaps[("s1", m)] = [_snapshot(m, start, start + timedelta(minutes=5),
                                      hours, temps, rains)]
    cases = build_v18_cases(obs, snaps, ["s1"], models, start, end,
                            _blocks_for(start, end), V18Config())
    zrows = cases["hourly"]["P"]["m"] == 0
    assert not zrows.any()
    out = score_panel_v18(
        obs, snaps, ["s1"], models, start, end,
        _blocks_for(start, end), V18Config(), bootstrap=True, bootstrap_runs=20)
    all_keys = set(out["boards"]) | set(out["lead_boards"])
    assert len(all_keys) == 51
    # 主榜与 48 张分时效榜恒等式：score = 0.5·temp + 0.5·precip
    for rows in list(out["boards"].values()) + list(out["lead_boards"].values()):
        for m, r in rows.items():
            assert r["extrap_share"] == 0.0
            if r["score"] is not None and r["temp_score"] is not None \
                    and r["precip_score"] is not None:
                assert abs(r["score"] - 0.5 * (r["temp_score"] + r["precip_score"])) <= 0.011
    # score_trend 与分时效榜逐位相等
    for trk in ("hourly", "daily", "all"):
        for h in range(1, 17):
            for m in models:
                row = out["lead_boards"][f"{trk}:{h}d"][m]
                assert out["trend"][trk]["overall"][m][f"{h}d"] == row["score"]
    # zmtq 小时综合分为 None（小时降水被停用），但日轨可评
    assert out["boards"]["hourly"]["zmtq_v1"]["score"] is None
    # 小时降水停用后，zmtq 日轨仍只有温度维可评（测试快照未带原生日产品）
    assert out["boards"]["daily"]["zmtq_v1"]["temp_score"] is not None
    assert out["boards"]["daily"]["zmtq_v1"]["score"] is None
    assert out["boards"]["all"]["zmtq_v1"]["score"] is None


def test_bootstrap_deterministic_and_uncertainty_non_degenerate():
    start = datetime(2026, 9, 1, 0, 0)
    end = datetime(2026, 9, 14, 23, 0)
    hours = [start + timedelta(hours=h) for h in range(14 * 24)]
    obs = {"s1": {t.strftime("%Y-%m-%dT%H:%M"): _obs_hour(
        t, 20.0 + np.sin(t.hour / 3.0), 1.5 if t.hour % 7 == 0 else 0.0)
        for t in hours}}
    models = ["a", "b", "c"]
    snaps = {}
    rng = np.random.default_rng(3)
    for mi, m in enumerate(models):
        temps = [20.0 + np.sin(t.hour / 3.0) + 0.1 * (mi + 1)
                 + float(rng.normal(0, 0.1)) for t in hours]
        rains = [max(0.0, (1.5 if t.hour % 7 == 0 else 0.0) * (0.6 + 0.2 * mi)
                     + float(rng.normal(0, 0.05))) for t in hours]
        snaps[("s1", m)] = [_snapshot(m, start, start + timedelta(minutes=4),
                                      hours, temps, rains)]
    out1 = score_panel_v18(
        obs, snaps, ["s1"], models, start, end,
        _blocks_for(start, end), V18Config(), bootstrap=True, bootstrap_runs=30)
    out2 = score_panel_v18(
        obs, snaps, ["s1"], models, start, end,
        _blocks_for(start, end), V18Config(), bootstrap=True, bootstrap_runs=30)
    for m in models:
        r1, r2 = out1["boards"]["all"][m], out2["boards"]["all"][m]
        assert r1["score"] == r2["score"]
        assert r1["ci90"] == r2["ci90"] and r1["ci90"] is not None
        assert r1["ci90"][1] > r1["ci90"][0]
        assert r1["rk"] == r2["rk"]
        assert r1["tier"] == r2["tier"]


def test_v18_config_single_source_of_truth():
    """V18Config ↔ DEFAULT_EVAL ↔ stations.yaml 参数逐项一致。"""
    cfg_yaml = load_config(None).eval
    c = V18Config()
    for key, val in (
        ("score_v18_main_leads", c.main_leads),
        ("score_v18_full_leads", c.full_leads),
        ("score_v18_alpha_temp", c.alpha_temp),
        ("score_v18_daily_track_weight", c.daily_track_weight),
        ("score_v18_lead_half_life_days", c.lead_half_life_days),
        ("score_v18_spois_a_hourly", c.spois_a_hourly),
        ("score_v18_spois_a_daily", c.spois_a_daily),
        ("score_v18_tau_temp", c.tau_temp),
        ("score_v18_tau_precip_hourly", c.tau_precip_hourly),
        ("score_v18_tau_precip_daily", c.tau_precip_daily),
        ("score_v18_shrink_prior_days", c.shrink_prior_days),
        ("score_v18_huber_k", c.huber_k),
        ("score_v18_bootstrap_runs", c.bootstrap_runs),
        ("score_v18_bootstrap_seed", c.bootstrap_seed),
        ("score_v18_ci_level", c.ci_level),
    ):
        assert key in DEFAULT_EVAL and key in cfg_yaml, key
        if isinstance(val, float):
            assert float(DEFAULT_EVAL[key]) == pytest.approx(float(val))
            assert float(cfg_yaml[key]) == pytest.approx(float(val))
        else:
            assert DEFAULT_EVAL[key] == val and cfg_yaml[key] == val
    # 写进配置的对象能被 config_from_mapping 完整读回（无静默默认漂移）
    assert config_from_mapping(dict(DEFAULT_EVAL)) == V18Config()
