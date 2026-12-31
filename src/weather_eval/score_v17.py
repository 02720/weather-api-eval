"""skill-v17：物理时效带 + 反重复计票 + 守恒多尺度降水 + 锚定组逐锚换算。

第一性原理：同一张考卷、同一物理时效带、同一份观测块权重；温度用汇总后单调
光滑映射 ``100·exp(-MAE/4)``；降水用守恒滑动窗 + 纯 HSS + 全样本对数 CCC；
固定锚定组做逐锚成对同天气同时刻换算；主榜仅在聚合时用冻结斜率外推缺失时效，
分时效榜绝不外推；51 张榜精确代数合成、统计并列与非传递档位不覆写。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .precip_v15 import thr_key
from .precip_v17 import (
    IMP_1H, IMP_3H, IMP_24H,
    THR_1H, THR_3H, THR_24H,
    SCALES, build_block_stats_v17, prepare_v17_base, thr_weights_v17, _trim_memory,
)
from .score_v14 import _publish_bootstrap

SCHEME_VERSION = "skill-v17"
TRACKS: tuple[str, ...] = ("hourly", "daily", "all")
MAIN_NAMES: tuple[str, ...] = ("all", "hourly", "daily")

DEFAULT_ANCHORS: tuple[str, ...] = (
    "ecmwf_ifs", "ecmwf_aifs025_single", "ncep_gfs_global", "fuxi_c88",
    "caiyun_v2_6", "qweather_v1", "tj_t1", "accuweather_v1",
)

__all__ = ["SCHEME_VERSION", "V17Config", "score_panel", "assign_tiers_from_leader",
           "compute_mae_score", "hss_from_cont", "ccc_from_moments", "thr_weights_v17",
           "anchor_convert_boot", "config_from_mapping"]


@dataclass(frozen=True)
class V17Config:
    """冻结的价值与技术参数（改任一项即口径变更，须升版并记录）。"""

    lead_reference: str = "issue"
    main_leads: int = 16
    lead_half_life_days: float = 2.0
    full_leads: int = 16
    extrap_unranked_threshold: float = 0.30
    extrap_beta_forward_clip: tuple[float, float] = (0.0, 1.0)
    extrap_beta_backward_clip: tuple[float, float] = (0.0, 1.3)

    alpha_temp: float = 0.50
    daily_track_weight: float = 1.00

    temp_tau: float = 4.0
    temp_rmse_weight: float = 0.0

    beta_occ: float = 0.50
    hourly_1h_weight: float = 0.35
    hss_bias_power: float = 0.0
    precip_log_noise_floor: float = 0.0

    thr_1h: tuple[float, ...] = THR_1H
    imp_1h: tuple[float, ...] = IMP_1H
    thr_3h: tuple[float, ...] = THR_3H
    imp_3h: tuple[float, ...] = IMP_3H
    thr_24h: tuple[float, ...] = THR_24H
    imp_24h: tuple[float, ...] = IMP_24H

    evidence_ref_events: float = 150.0
    evidence_half_events: float = 30.0
    min_thr_events: float = 10.0

    min_anchors: int = 3
    min_pair_samples_hourly: int = 120
    min_pair_samples_daily: int = 20
    min_pair_wet_hourly: int = 15
    min_pair_wet_daily: int = 4
    anchor_models: tuple[str, ...] = DEFAULT_ANCHORS

    bootstrap_runs: int = 1000
    seed: int = 20261227
    ci_level: float = 0.90
    tie_min_gap: float = 0.0
    top_k: tuple[int, ...] = (1, 5, 10)
    min_valid_boot_frac: float = 0.80
    low_blocks_threshold: int = 5
    champion_pct_min: float = 0.60
    ci_wide_threshold: float = 20.0

    def lead_weights(self) -> np.ndarray:
        n = max(1, int(self.main_leads))
        idx = np.arange(n, dtype=np.float64)
        hl = max(float(self.lead_half_life_days), 1e-9)
        w = np.power(0.5, idx / hl)
        return w / float(w.sum())

    def track_weights(self) -> tuple[float, float]:
        a = 1.0
        b = max(0.0, float(self.daily_track_weight))
        s = a + b
        return (a / s, b / s) if s > 0 else (0.5, 0.5)


def compute_mae_score(mae: Any, tau: float = 4.0) -> Any:
    arr = np.asarray(mae, dtype=np.float64)
    out = 100.0 * np.exp(-arr / max(float(tau), 1e-9))
    if np.ndim(mae) == 0:
        fv = float(out)
        return fv if math.isfinite(fv) else float("nan")
    return out


def hss_from_cont(h: Any, fa: Any, m: Any, cn: Any) -> tuple[Any, Any]:
    h, fa, m, cn = (np.asarray(x, dtype=np.float64) for x in (h, fa, m, cn))
    denom = (h + m) * (m + cn) + (h + fa) * (fa + cn)
    ok = (denom > 0) & ((h + m) > 0)
    val = np.where(ok, 2.0 * (h * cn - fa * m) / np.where(ok, denom, 1.0), 0.0)
    return val, ok


def ccc_from_moments(w: Any, sx: Any, sy: Any, sxx: Any, syy: Any,
                     sxy: Any) -> tuple[Any, Any]:
    w, sx, sy, sxx, syy, sxy = (np.asarray(x, dtype=np.float64)
                                for x in (w, sx, sy, sxx, syy, sxy))
    ws = np.where(w > 0, w, 1.0)
    mx, my = sx / ws, sy / ws
    vx = np.maximum(0.0, sxx / ws - mx * mx)
    vy = np.maximum(0.0, syy / ws - my * my)
    cov = sxy / ws - mx * my
    denom = vx + vy + (mx - my) ** 2
    ok = (w > 0) & (denom > 1e-12)
    val = np.where(ok, 2.0 * cov / np.where(ok, denom, 1.0), np.nan)
    return val, ok


def _temp_score_stats(st: np.ndarray, cfg: V17Config, min_keys: float) -> np.ndarray:
    key_count = st[..., 0]
    w_units = st[..., 1]
    sum_abs = st[..., 2]
    mae = sum_abs / np.where(w_units > 0, w_units, 1.0)
    out = compute_mae_score(mae, cfg.temp_tau)
    ok = (key_count >= float(min_keys)) & (w_units > 0) & np.isfinite(mae)
    return np.where(ok, out, np.nan)


def _precip_parts(st: np.ndarray, cfg: V17Config,
                  omega: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lead_shape = st.shape[:-1]
    cnt = st[..., :24].reshape(lead_shape + (6, 4))
    h, fa, m, cn = cnt[..., 0], cnt[..., 1], cnt[..., 2], cnt[..., 3]
    denom = (h + m) * (m + cn) + (h + fa) * (fa + cn)
    ok = (denom > 0) & ((h + m) > 0)
    hss = np.where(ok, 2.0 * (h * cn - fa * m) / np.where(ok, denom, 1.0), 0.0)
    w = np.asarray(omega, dtype=(np.float32 if st.dtype == np.float32 else np.float64))
    if float(cfg.hss_bias_power) > 0:
        om = h + m
        fm = h + fa
        B = fm / np.where(om > 0, om, 1.0)
        fac = np.minimum(B, np.where(B > 0, 1.0 / np.where(B > 0, B, 1.0), 0.0))
        fac = np.where((om > 0) & (fm > 0) & (B > 0), fac, 0.0) ** float(cfg.hss_bias_power)
        hss = np.where((hss > 0) & (fac > 0), hss * fac, hss)
    use = ok & (w > 0)
    ws = (use * w).sum(axis=-1)
    occ_s = np.where(ws > 0,
                     (hss * w).sum(axis=-1) / np.where(ws > 0, ws, 1.0),
                     np.nan)
    occ = 50.0 + 50.0 * occ_s
    mom = st[..., 24:30]
    w0 = mom[..., 0]
    ws0 = np.where(w0 > 0, w0, 1.0)
    mx = mom[..., 1] / ws0
    my = mom[..., 2] / ws0
    vx = np.maximum(0.0, mom[..., 3] / ws0 - mx * mx)
    vy = np.maximum(0.0, mom[..., 4] / ws0 - my * my)
    cov = mom[..., 5] / ws0 - mx * my
    d0 = vx + vy + (mx - my) ** 2
    okc = (w0 > 0) & (d0 > 1e-12)
    ccc = np.where(okc, 2.0 * cov / np.where(okc, d0, 1.0), np.nan)
    amt = 50.0 + 50.0 * ccc
    occ = np.where((w0 > 0) & np.isfinite(occ), occ, np.nan)
    amt = np.where((w0 > 0) & np.isfinite(amt), amt, np.nan)
    return occ, amt, st[..., 32]


def _precip_score_stats(st: np.ndarray, cfg: V17Config, omega: np.ndarray,
                        min_wet: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lead = st.shape[:-1]
    dt = st.dtype if st.dtype in (np.float32, np.float64) else np.float64
    wet = st[..., 32]
    key_count = st[..., 24]
    cand = (wet >= float(min_wet)) & (key_count > 0)
    sc = np.full(lead, np.nan, dtype=dt)
    occ = np.full(lead, np.nan, dtype=dt)
    amt = np.full(lead, np.nan, dtype=dt)
    if bool(cand.any()):
        st_sel = st[cand]
        o_sel, a_sel, _w = _precip_parts(st_sel, cfg, omega)
        sc_sel = np.where(np.isfinite(o_sel) & np.isfinite(a_sel),
                          cfg.beta_occ * o_sel + (1.0 - cfg.beta_occ) * a_sel,
                          np.nan)
        occ[cand] = o_sel
        amt[cand] = a_sel
        sc[cand] = sc_sel
    return sc, occ, amt


def _combine(a: np.ndarray, b: np.ndarray, wa: float = 0.35) -> np.ndarray:
    wb = 1.0 - wa
    return np.where(np.isfinite(a) & np.isfinite(b), wa * a + wb * b, np.nan)


def _anchor_convert(
        own_score: np.ndarray, ma_score: np.ndarray, am_score: np.ndarray,
        own_valid: np.ndarray, ma_valid: np.ndarray, am_valid: np.ndarray,
        anchor_idx: Sequence[int], min_anchors: int) -> tuple[np.ndarray, int]:
    """逐锚成对换算：``mean_a [X_a^all + (X_m(inter) - X_a(inter))]``。"""
    if len(anchor_idx) == 0:
        return np.full(own_score.shape, np.nan, dtype=own_score.dtype), 0
    ai = np.asarray(list(anchor_idx), dtype=np.int64)
    own_a = own_score[:, ai, :][:, None, :, :]          # (bc,1,A,L)
    own_va = own_valid[:, ai, :][:, None, :, :]
    ma = ma_score                                       # (bc,M,A,L)
    am = am_score.transpose(0, 2, 1, 3)                 # (bc,M,A,L)
    vma = ma_valid
    vam = am_valid.transpose(0, 2, 1, 3)
    est = own_a + ma - am
    valid = own_va & vma & vam & np.isfinite(est)
    cnt = valid.sum(axis=2)
    ssum = np.where(valid, est, 0.0).sum(axis=2)
    out = np.where(cnt >= int(min_anchors),
                   ssum / np.where(cnt > 0, cnt, 1.0), np.nan)
    finite = np.isfinite(out)
    clip_n = int(np.sum(finite & ((out < 0.0) | (out > 100.0))))
    out = np.where(finite, np.clip(out, 0.0, 100.0), np.nan)
    return out, clip_n


def anchor_convert_boot(vals_all: np.ndarray, vals_m_inter: np.ndarray,
                        vals_a_inter: np.ndarray,
                        min_anchors: int = 3) -> np.ndarray:
    """逐锚成对换算的数组接口（``(A, B+1)``）：``mean_a[X_a^all + X_m(inter) - X_a(inter)]``。"""
    va = np.asarray(vals_all, dtype=np.float64)
    vm = np.asarray(vals_m_inter, dtype=np.float64)
    vaa = np.asarray(vals_a_inter, dtype=np.float64)
    est = va + (vm - vaa)
    cnt = np.sum(np.isfinite(est), axis=0)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(est, axis=0)
    out = np.where(cnt >= int(min_anchors), out, np.nan)
    fin = np.isfinite(out)
    return np.where(fin, np.clip(out, 0.0, 100.0), np.nan)


def _nanmean_anchor(arr: np.ndarray, anchor_idx: Sequence[int]) -> np.ndarray:
    """锚定组在每带的均值（形状 (bc,L)），无可用锚返回 NaN。"""
    if len(anchor_idx) == 0:
        return np.full((arr.shape[0], arr.shape[2]), np.nan, dtype=np.float64)
    ai = np.asarray(list(anchor_idx), dtype=np.int64)
    vals = arr[:, ai, :]                                # (bc,A,L)
    fin = np.isfinite(vals)
    cnt = fin.sum(axis=1)
    ssum = np.where(fin, vals, 0.0).sum(axis=1)
    return np.where(cnt > 0, ssum / np.where(cnt > 0, cnt, 1.0), np.nan)


def _fill_anchor_mean(anchor_mean: np.ndarray) -> np.ndarray:
    """把 (bc,L) 的锚均值沿带维按最近可用带补齐（全缺仍为 NaN）。"""
    out = np.array(anchor_mean, dtype=np.float64, copy=True)
    bc, L = out.shape
    if L == 0:
        return out
    idx = np.arange(L)
    for b in range(bc):
        row = out[b]
        if np.isfinite(row).all():
            continue
        if not np.isfinite(row).any():
            continue
        for l in range(L):
            if np.isfinite(row[l]):
                continue
            cost = np.abs(idx - l) + 0.1 * (idx > l)
            cost = np.where(np.isfinite(row), cost, 1e9)
            src = int(np.argmin(cost))
            if cost[src] < 1e8:
                row[l] = row[src]
    return out


def _fit_beta(anchor_band: np.ndarray, cfg: V17Config) -> np.ndarray:
    """仅用锚定源估计并冻结残差衰减斜率矩阵 ``beta[src, tgt]``。"""
    L = anchor_band.shape[1]
    beta = np.zeros((L, L), dtype=np.float64)
    for s in range(L):
        xs = anchor_band[:, s]
        for t in range(L):
            if s == t:
                beta[s, t] = 1.0
                continue
            xt = anchor_band[:, t]
            ok = np.isfinite(xs) & np.isfinite(xt)
            n = int(ok.sum())
            if n < int(cfg.min_anchors):
                beta[s, t] = 0.0
                continue
            dx = xs[ok] - float(np.mean(xs[ok]))
            dy = xt[ok] - float(np.mean(xt[ok]))
            den = float(np.dot(dx, dx))
            if den <= 1e-6:
                beta[s, t] = 0.0
                continue
            b = float(np.dot(dx, dy) / den)
            lo, hi = (cfg.extrap_beta_forward_clip if s < t
                      else cfg.extrap_beta_backward_clip)
            beta[s, t] = float(np.clip(b, float(lo), float(hi)))
    return beta


def _extrapolate_band(arr: np.ndarray, anchor_mean: np.ndarray,
                      beta: np.ndarray, lw: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """主榜缺失时效外推：返回 (外推后带分 (bc,M,L), 外推占比 (bc,M))。"""
    bc, M, L = arr.shape
    measured = np.isfinite(arr)
    am = _fill_anchor_mean(anchor_mean)
    idx = np.arange(L)
    cost_base = np.abs(idx[:, None] - idx[None, :]) + 0.1 * (idx[None, :] > idx[:, None])
    big = 1e6
    src_idx = np.empty((bc, M, L), dtype=np.int64)
    for l in range(L):
        mc = cost_base[l][None, None, :] + big * (~measured)
        src_idx[:, :, l] = np.argmin(mc, axis=2)
    val_src = np.take_along_axis(arr, src_idx, axis=2)
    am_b = np.broadcast_to(am[:, None, :], (bc, M, L))
    am_src = np.take_along_axis(am_b, src_idx, axis=2)
    am_tgt = np.broadcast_to(am[:, None, :], (bc, M, L))
    am_tgt_eff = np.where(np.isfinite(am_tgt), am_tgt, am_src)
    beta_sel = beta[src_idx, idx[None, None, :]]
    extrap = am_tgt_eff + beta_sel * (val_src - am_src)
    any_m = measured.any(axis=2, keepdims=True)
    out = np.where(measured, arr,
                   np.where(any_m & np.isfinite(extrap), extrap, np.nan))
    flag = (~measured) & np.isfinite(out)
    share = (flag * lw[None, None, :]).sum(axis=2)
    share = np.where(any_m[:, :, 0], share, 1.0)
    return out, share


def _weighted_bands(arr: np.ndarray, lw: np.ndarray) -> np.ndarray:
    """(...,M,L) → (...,M) 按带权平均（跳过 NaN 带并重归一；全 NaN 返回 NaN）。"""
    fin = np.isfinite(arr)
    ws = (fin * lw).sum(axis=-1)
    vals = np.where(fin, arr, 0.0) * lw
    return np.where(ws > 0, vals.sum(axis=-1) / np.where(ws > 0, ws, 1.0), np.nan)


def assign_tiers_from_leader(order_models: Sequence[str],
                             boot_matrix: np.ndarray,
                             ci_level: float = 0.90
                             ) -> tuple[dict[str, int], dict[str, str], dict[str, bool]]:
    """非传递档位：每个源只与**本档首位**比较配对差 90% CI 下界。"""
    lo_q = (1.0 - float(ci_level)) / 2.0 * 100.0
    rks: dict[str, int] = {}
    tiers: dict[str, str] = {}
    tied: dict[str, bool] = {}
    tier_idx = -1
    leader: str | None = None
    members: dict[int, list[str]] = {}
    for m in order_models:
        if leader is None:
            tier_idx = 0
            leader = m
            members[tier_idx] = [m]
        else:
            li = order_models.index(leader)
            mi = order_models.index(m)
            diff = boot_matrix[:, li] - boot_matrix[:, mi]
            diff = diff[np.isfinite(diff)]
            if diff.size == 0 or float(np.percentile(diff, lo_q)) <= 0.0:
                members[tier_idx].append(m)
            else:
                tier_idx += 1
                leader = m
                members[tier_idx] = [m]
    for ti, ms in members.items():
        label = chr(ord("A") + ti) if ti < 26 else f"T{ti + 1}"
        for m in ms:
            rks[m] = ti + 1
            tiers[m] = label
            tied[m] = len(ms) > 1
    return rks, tiers, tied


def _base_row() -> dict[str, Any]:
    return {
        "score": None, "temp_score": None, "precip_score": None,
        "temp_skill": None, "precip_skill": None,
        "ss_occ": None, "ss_amt": None,
        "precip_occurrence_skill": None, "precip_amount_skill": None,
        "precip_timing_skill": None, "precip_strict_skill": None,
        "precip_multi_skill": None, "precip_timing_gain": None,
        "coverage": 0.0, "coverage_temp": 0.0, "coverage_precip": 0.0,
        "extrap_share": 0.0, "d_daily_api_share": None,
        "n_blocks": 0, "tenure_blocks": 0, "first_block": None,
        "horizon_days": 0, "lead_days": 0, "lead_temp_days": 0, "lead_rain_days": 0,
        "n_temp_targets": 0, "n_precip_targets": 0,
        "qualified": False, "rank_eligible": False, "rk": None, "tier": None,
        "ci90": None, "champion_pct": None, "top1_pct": None, "top5_pct": None,
        "top10_pct": None, "rank_lo": None, "rank_hi": None, "tied": False,
        "sig_vs_top": None, "p_vs_top": None, "p_adj_vs_top": None, "pairwise": {},
        "l_star": None, "gap_to_perfect": None,
        "ci_width": None, "ci_degenerate": False, "ci_degenerate_reason": None,
        "ci_wide": False, "ci_wide_threshold": 20.0, "ci_unstable": False,
        "bootstrap_center_delta": 0.0, "low_blocks": False,
        "is_top": False, "risk_flags": [], "evidence_note": "", "evidence_short": "",
        "composite_basis": "none", "temp_basis": "no_evidence",
        "precip_basis": "no_evidence",
    }


def _empty_result(models: list[str], cfg: V17Config, L: int, reason: str) -> dict[str, Any]:
    lead_boards: dict[str, dict[str, dict[str, Any]]] = {}
    for track in TRACKS:
        for day_i in range(1, L + 1):
            lead_boards[f"{track}:{day_i}d"] = {m: _base_row() for m in models}
    trend: dict[str, Any] = {
        t: {d: {m: {f"{day_i}d": None for day_i in range(1, L + 1)} for m in models}
            for d in ("overall", "temp", "precip")}
        for t in TRACKS
    }
    boards = {name: {m: _base_row() for m in models} for name in MAIN_NAMES}
    return {
        "boards": boards, "lead_boards": lead_boards, "trend": trend,
        "meta": {"scheme": SCHEME_VERSION, "alpha": cfg.alpha_temp,
                 "empty": True, "definition": reason},
        "point_scores": {name: np.full(len(models), np.nan) for name in MAIN_NAMES},
        "bootstrap": None,
    }


def score_panel(
        pt: Any, models: Sequence[str], blocks: Sequence[Mapping[str, Any]],
        hourly_leads: int, daily_leads: int,
        cfg: V17Config | None = None, *,
        obs_exam: Mapping[str, Any] | None = None,
        daily_api_share: Mapping[str, float | None] | None = None,
        bootstrap: bool = True) -> dict[str, Any]:
    """计算 skill-v17 全部 51 张榜、走势与配对块 bootstrap 发布量。"""
    cfg = cfg or V17Config()
    model_list = list(models)
    if not model_list:
        raise ValueError("models 不能为空")
    blocks_list = list(blocks)
    K = len(blocks_list)
    H = max(0, int(hourly_leads))
    D = max(0, int(daily_leads))
    L = min(int(cfg.full_leads), max(H, D))
    if K == 0 or L <= 0 or pt is None:
        return _empty_result(model_list, cfg, max(1, L), "没有可用目标案例（块或时效为空）")
    M = len(model_list)

    # ---- 观测考卷块权重与阈值证据权（只读观测、池无关） ----
    exam_mask = np.ones(K, dtype=bool)
    bw = np.array([max(1.0, float(b.get("days") or 7)) / 7.0
                   for b in blocks_list], dtype=np.float64)
    if obs_exam is not None:
        em = np.asarray(obs_exam.get("exam_mask"), dtype=bool).reshape(-1)
        exam_mask = np.zeros(K, dtype=bool)
        n_copy = min(K, em.size)
        exam_mask[:n_copy] = em[:n_copy]
        bwi = np.asarray(obs_exam.get("block_weights"), dtype=np.float64).reshape(-1)
        if bwi.size >= K:
            bw = np.maximum(0.0, bwi[:K].astype(np.float64))
        bw = np.where(exam_mask, bw, 0.0)
    n_exam = int(exam_mask.sum())
    if n_exam <= 0 or float(bw.sum()) <= 0.0:
        return _empty_result(model_list, cfg, L, "考卷内没有有效观测块")

    def _e_total(key: str, n_t: int) -> np.ndarray:
        if obs_exam is None or obs_exam.get(key) is None:
            return np.zeros(n_t, dtype=np.float64)
        arr = np.asarray(obs_exam.get(key), dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0:
            rows_k = min(K, arr.shape[0])
            return (arr[:rows_k] * exam_mask[:rows_k, None]).sum(axis=0)
        return arr.reshape(-1)[:n_t]

    e1 = _e_total("E_1h", len(cfg.thr_1h))
    e3 = _e_total("E_3h", len(cfg.thr_3h))
    e24 = _e_total("E_24h", len(cfg.thr_24h))
    if obs_exam is None:
        # 合成面板缺省（无观测考卷）：退化为纯 impact 权重（仍与参评池无关）
        def _imp_w(imp: Sequence[float]) -> tuple[np.ndarray, list[float]]:
            a = np.asarray(imp, dtype=np.float64)
            s = float(a.sum())
            return (a / s if s > 0 else a), [float(x) for x in a]
        omega1, raw1 = _imp_w(cfg.imp_1h)
        omega3, raw3 = _imp_w(cfg.imp_3h)
        omega24, raw24 = _imp_w(cfg.imp_24h)
    else:
        omega1, raw1 = thr_weights_v17(
            cfg.imp_1h, e1, ref_events=cfg.evidence_ref_events,
            half_events=cfg.evidence_half_events, min_events=cfg.min_thr_events)
        omega3, raw3 = thr_weights_v17(
            cfg.imp_3h, e3, ref_events=cfg.evidence_ref_events,
            half_events=cfg.evidence_half_events, min_events=cfg.min_thr_events)
        omega24, raw24 = thr_weights_v17(
            cfg.imp_24h, e24, ref_events=cfg.evidence_ref_events,
            half_events=cfg.evidence_half_events, min_events=cfg.min_thr_events)
    omega = {"P_1h": omega1, "P_3h": omega3, "P_24h": omega24}

    # ---- 逐尺度构建块级充分统计量 + 逐尺度 bootstrap（峰值只保留一个尺度） ----
    anchor_names = [a for a in cfg.anchor_models if a in model_list]
    if len(anchor_names) < int(cfg.min_anchors):
        # 合成/小样本面板（未包含配置锚定源）：回退到前 min_anchors 个模型，
        # 保证单源/小面板仍能产出自身分数；生产池始终走固定 8 锚。
        if len(anchor_names) == 0:
            anchor_names = model_list[:min(len(model_list), int(cfg.min_anchors))]
        min_anchors_eff = min(int(cfg.min_anchors), len(anchor_names))
    else:
        min_anchors_eff = int(cfg.min_anchors)
    anchor_idx = [model_list.index(a) for a in anchor_names]
    A = len(anchor_idx)
    bw_vec = bw.astype(np.float64)

    lw = cfg.lead_weights()
    if lw.size < L:
        lw = np.pad(lw, (0, L - lw.size), mode="constant")
    lw = lw[:L]
    lw = lw / lw.sum() if lw.sum() > 0 else lw
    wh, wd = cfg.track_weights()
    alpha = float(cfg.alpha_temp)

    # ---- Bootstrap 乘子（全部 51 张榜共用同一组配对块重抽样） ----
    n_runs = max(10, int(cfg.bootstrap_runs)) if bootstrap else 0
    if n_runs > 0:
        rng = np.random.default_rng(int(cfg.seed))
        ex_idx = np.flatnonzero(exam_mask)
        draws = rng.multinomial(n_exam, np.full(n_exam, 1.0 / n_exam), size=n_runs)
        mult = np.zeros((n_runs + 1, K), dtype=np.float64)
        mult[0, exam_mask] = 1.0
        mult[1:, ex_idx] = draws.astype(np.float64)
    else:
        mult = np.zeros((1, K), dtype=np.float64)
        mult[0, exam_mask] = 1.0
    Btot = mult.shape[0]

    point_own: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = {}
    anchor_band_own: dict[str, np.ndarray] = {}
    wmask: dict[str, np.ndarray] = {}
    conv: dict[str, np.ndarray] = {}
    clip_count = 0
    chunk = 10
    v17_base = prepare_v17_base(pt, model_list)
    for sc in SCALES:
        st = build_block_stats_v17(
            pt, blocks_list, model_list, anchor_names,
            full_leads=L, scales=[sc], base=v17_base)
        own_sc = st["own"][sc]
        ma_sc = st["inter_ma"][sc]
        am_sc = st["inter_am"][sc]
        pooled_pt = np.tensordot(own_sc, bw_vec, axes=([1], [0]))  # (M,L,S)
        if sc in ("T_h", "T_d"):
            min_k = (cfg.min_pair_samples_hourly if sc == "T_h"
                     else cfg.min_pair_samples_daily)
            pt_sc = _temp_score_stats(pooled_pt, cfg, min_k)
            point_own[sc] = (pt_sc, None, None)
            anchor_band_own[sc] = (pt_sc[np.asarray(anchor_idx, dtype=np.int64), :]
                                   if A else np.zeros((0, L), dtype=np.float64))
            wmask[sc] = (own_sc[..., 0] > 0) & exam_mask[None, :, None]
        else:
            min_w = (cfg.min_pair_wet_daily if sc == "P_24h"
                     else cfg.min_pair_wet_hourly)
            pt_sc, pt_occ, pt_amt = _precip_score_stats(pooled_pt, cfg, omega[sc], min_w)
            point_own[sc] = (pt_sc, pt_occ, pt_amt)
            anchor_band_own[sc] = (pt_sc[np.asarray(anchor_idx, dtype=np.int64), :]
                                   if A else np.zeros((0, L), dtype=np.float64))
            wmask[sc] = (own_sc[..., 24] > 0) & exam_mask[None, :, None]

        conv_sc = np.full((Btot, M, L), np.nan, dtype=np.float64)

        def _score_chunk(mc: np.ndarray, o_ar: np.ndarray, ma_ar: np.ndarray,
                         am_ar: np.ndarray) -> np.ndarray:
            po = np.tensordot(mc, o_ar, axes=([0], [1]))
            pma = np.tensordot(mc, ma_ar, axes=([0], [2]))
            pam = np.tensordot(mc, am_ar, axes=([0], [2]))
            if sc in ("T_h", "T_d"):
                min_k = (cfg.min_pair_samples_hourly if sc == "T_h"
                         else cfg.min_pair_samples_daily)
                sc_o = _temp_score_stats(po, cfg, min_k)
                sc_ma = _temp_score_stats(pma, cfg, min_k)
                sc_am = _temp_score_stats(pam, cfg, min_k)
                vo = (po[..., 0] >= float(min_k)) & np.isfinite(sc_o)
                vma = (pma[..., 0] >= float(min_k)) & np.isfinite(sc_ma)
                vam = (pam[..., 0] >= float(min_k)) & np.isfinite(sc_am)
            else:
                min_w = (cfg.min_pair_wet_daily if sc == "P_24h"
                         else cfg.min_pair_wet_hourly)
                sc_o, _o0, _a0 = _precip_score_stats(po, cfg, omega[sc], min_w)
                sc_ma, _o1, _a1 = _precip_score_stats(pma, cfg, omega[sc], min_w)
                sc_am, _o2, _a2 = _precip_score_stats(pam, cfg, omega[sc], min_w)
                vo = (po[..., 32] >= float(min_w)) & np.isfinite(sc_o)
                vma = (pma[..., 32] >= float(min_w)) & np.isfinite(sc_ma)
                vam = (pam[..., 32] >= float(min_w)) & np.isfinite(sc_am)
            c_sc, nclip = _anchor_convert(
                sc_o, sc_ma, sc_am, vo, vma, vam, anchor_idx, min_anchors_eff)
            return c_sc, nclip

        # 点估计行（b=0）用 float64 精确计算；bootstrap 行可降 float32 提速
        c0, nclip0 = _score_chunk(mult[0:1].T, own_sc, ma_sc, am_sc)
        clip_count += nclip0
        conv_sc[0] = c0[0]
        if Btot > 1:
            if sc in ("T_h", "T_d"):
                o_ar, ma_ar, am_ar = own_sc, ma_sc, am_sc
                mult_use = mult
                st.clear()
            else:
                o_ar = own_sc.astype(np.float32)
                ma_ar = ma_sc.astype(np.float32)
                am_ar = am_sc.astype(np.float32)
                mult_use = mult.astype(np.float32)
                st.clear()
                own_sc = ma_sc = am_sc = None  # type: ignore[assignment]
            for start in range(1, Btot, chunk):
                stop = min(Btot, start + chunk)
                idx_rows = np.arange(start, stop)
                mc = mult_use[idx_rows].T
                c_sc, nclip = _score_chunk(mc, o_ar, ma_ar, am_ar)
                clip_count += nclip
                conv_sc[idx_rows] = c_sc
            del o_ar, ma_ar, am_ar, mult_use
        conv[sc] = conv_sc
        del st, pooled_pt
        _trim_memory()
    del v17_base
    _trim_memory()

    pt_own_T_h = point_own["T_h"][0]
    pt_own_T_d = point_own["T_d"][0]
    pt_own_P1h, pt_occ1h, pt_amt1h = point_own["P_1h"]
    pt_own_P3h, pt_occ3h, pt_amt3h = point_own["P_3h"]
    pt_own_P24h, pt_occ24, pt_amt24 = point_own["P_24h"]
    anchor_T_h = anchor_band_own["T_h"]
    anchor_P_h = _combine(anchor_band_own["P_1h"], anchor_band_own["P_3h"],
                          cfg.hourly_1h_weight)
    anchor_T_d = anchor_band_own["T_d"]
    anchor_P_d = anchor_band_own["P_24h"]
    beta_T_h = _fit_beta(anchor_T_h, cfg)
    beta_P_h = _fit_beta(anchor_P_h, cfg)
    beta_T_d = _fit_beta(anchor_T_d, cfg)
    beta_P_d = _fit_beta(anchor_P_d, cfg)
    beta_map = {"T_h": beta_T_h, "P_h": beta_P_h, "T_d": beta_T_d, "P_d": beta_P_d}

    # ---- 点估计诊断与覆盖率 ----
    wT_h = wmask["T_h"]
    wT_d = wmask["T_d"]
    wP1 = wmask["P_1h"]
    wP3 = wmask["P_3h"]
    wP24 = wmask["P_24h"]
    wH = wT_h & wP1 & wP3
    wD = wT_d & wP24

    def _band_diag(arr_h: np.ndarray, arr_d: np.ndarray, track: str) -> np.ndarray:
        if track == "hourly":
            return arr_h
        if track == "daily":
            return arr_d
        return np.where(np.isfinite(arr_h) & np.isfinite(arr_d),
                        wh * arr_h + wd * arr_d, np.nan)

    occ_h_b = _combine(pt_occ1h, pt_occ3h, cfg.hourly_1h_weight)
    amt_h_b = _combine(pt_amt1h, pt_amt3h, cfg.hourly_1h_weight)
    occ_d_b = pt_occ24
    amt_d_b = pt_amt24
    occ_all_b = _band_diag(occ_h_b, occ_d_b, "all")
    amt_all_b = _band_diag(amt_h_b, amt_d_b, "all")

    board_names: list[str] = list(MAIN_NAMES)
    for trk in ("all", "hourly", "daily"):
        for day_i in range(1, L + 1):
            board_names.append(f"{trk}:{day_i}d")
    q_boot = {name: np.full((Btot, M), np.nan, dtype=np.float64)
              for name in board_names}
    point_T: dict[str, np.ndarray] = {name: np.full(M, np.nan) for name in board_names}
    point_P: dict[str, np.ndarray] = {name: np.full(M, np.nan) for name in board_names}
    point_Q: dict[str, np.ndarray] = {name: np.full(M, np.nan) for name in board_names}
    point_extrap: dict[str, np.ndarray] = {name: np.zeros(M) for name in MAIN_NAMES}
    point_extrap_T: dict[str, np.ndarray] = {name: np.zeros(M) for name in MAIN_NAMES}
    point_extrap_P: dict[str, np.ndarray] = {name: np.zeros(M) for name in MAIN_NAMES}
    point_strict: dict[str, np.ndarray] = {name: np.full(M, np.nan) for name in board_names}
    point_multi: dict[str, np.ndarray] = {name: np.full(M, np.nan) for name in board_names}
    point_main_T_h: np.ndarray = np.full(M, np.nan)
    point_main_T_d: np.ndarray = np.full(M, np.nan)
    point_main_P_h: np.ndarray = np.full(M, np.nan)
    point_main_P_d: np.ndarray = np.full(M, np.nan)
    point_main_strict_h: np.ndarray = np.full(M, np.nan)
    point_main_multi_h: np.ndarray = np.full(M, np.nan)

    chunk2 = 50
    for start in range(0, Btot, chunk2):
        stop = min(Btot, start + chunk2)
        idx_rows = np.arange(start, stop)
        T_h_b = conv["T_h"][idx_rows]
        T_d_b = conv["T_d"][idx_rows]
        P1_b = conv["P_1h"][idx_rows]
        P3_b = conv["P_3h"][idx_rows]
        P24_b = conv["P_24h"][idx_rows]
        P_h_b = _combine(P1_b, P3_b, cfg.hourly_1h_weight)
        P_d_b = P24_b
        Q_h_b = np.where(np.isfinite(T_h_b) & np.isfinite(P_h_b),
                         alpha * T_h_b + (1.0 - alpha) * P_h_b, np.nan)
        Q_d_b = np.where(np.isfinite(T_d_b) & np.isfinite(P_d_b),
                         alpha * T_d_b + (1.0 - alpha) * P_d_b, np.nan)
        Q_all_b = np.where(np.isfinite(Q_h_b) & np.isfinite(Q_d_b),
                           wh * Q_h_b + wd * Q_d_b, np.nan)

        # 分时效榜（只发布实测换算分，绝不外推）
        for li in range(L):
            q_boot[f"hourly:{li + 1}d"][idx_rows] = Q_h_b[:, :, li]
            q_boot[f"daily:{li + 1}d"][idx_rows] = Q_d_b[:, :, li]
            q_boot[f"all:{li + 1}d"][idx_rows] = Q_all_b[:, :, li]
            if start == 0:
                point_T[f"hourly:{li + 1}d"] = T_h_b[0, :, li]
                point_P[f"hourly:{li + 1}d"] = P_h_b[0, :, li]
                point_Q[f"hourly:{li + 1}d"] = Q_h_b[0, :, li]
                point_T[f"daily:{li + 1}d"] = T_d_b[0, :, li]
                point_P[f"daily:{li + 1}d"] = P_d_b[0, :, li]
                point_Q[f"daily:{li + 1}d"] = Q_d_b[0, :, li]
                T_all_l = np.where(np.isfinite(T_h_b[0, :, li]) & np.isfinite(T_d_b[0, :, li]),
                                   wh * T_h_b[0, :, li] + wd * T_d_b[0, :, li], np.nan)
                P_all_l = np.where(np.isfinite(P_h_b[0, :, li]) & np.isfinite(P_d_b[0, :, li]),
                                   wh * P_h_b[0, :, li] + wd * P_d_b[0, :, li], np.nan)
                point_T[f"all:{li + 1}d"] = T_all_l
                point_P[f"all:{li + 1}d"] = P_all_l
                point_Q[f"all:{li + 1}d"] = Q_all_b[0, :, li]
                point_strict[f"hourly:{li + 1}d"] = P1_b[0, :, li]
                point_multi[f"hourly:{li + 1}d"] = P_h_b[0, :, li]
                point_strict[f"all:{li + 1}d"] = P1_b[0, :, li]
                point_multi[f"all:{li + 1}d"] = P_h_b[0, :, li]

        # 主榜：锚均值（重抽样内重算）+ 冻结 beta 外推 + 半衰期加权
        def _main_dim(band_arr: np.ndarray, anchor_own: np.ndarray,
                      beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            am = _nanmean_anchor(band_arr, anchor_idx)
            ext, share = _extrapolate_band(band_arr, am, beta, lw)
            val = _weighted_bands(ext, lw)
            return val, share

        T_h_main, sh_T_h = _main_dim(T_h_b, anchor_T_h, beta_T_h)
        P_h_main, sh_P_h = _main_dim(P_h_b, anchor_P_h, beta_P_h)
        T_d_main, sh_T_d = _main_dim(T_d_b, anchor_T_d, beta_T_d)
        P_d_main, sh_P_d = _main_dim(P_d_b, anchor_P_d, beta_P_d)
        Q_h_main = np.where(np.isfinite(T_h_main) & np.isfinite(P_h_main),
                            alpha * T_h_main + (1.0 - alpha) * P_h_main, np.nan)
        Q_d_main = np.where(np.isfinite(T_d_main) & np.isfinite(P_d_main),
                            alpha * T_d_main + (1.0 - alpha) * P_d_main, np.nan)
        T_all_main = np.where(np.isfinite(T_h_main) & np.isfinite(T_d_main),
                              wh * T_h_main + wd * T_d_main, np.nan)
        P_all_main = np.where(np.isfinite(P_h_main) & np.isfinite(P_d_main),
                              wh * P_h_main + wd * P_d_main, np.nan)
        Q_all_main = np.where(np.isfinite(Q_h_main) & np.isfinite(Q_d_main),
                              wh * Q_h_main + wd * Q_d_main, np.nan)
        sh_h = 0.5 * (sh_T_h + sh_P_h)
        sh_d = 0.5 * (sh_T_d + sh_P_d)
        sh_all = wh * sh_h + wd * sh_d

        q_boot["hourly"][idx_rows] = Q_h_main
        q_boot["daily"][idx_rows] = Q_d_main
        q_boot["all"][idx_rows] = Q_all_main
        if start == 0:
            point_T["hourly"] = T_h_main[0]
            point_P["hourly"] = P_h_main[0]
            point_Q["hourly"] = Q_h_main[0]
            point_T["daily"] = T_d_main[0]
            point_P["daily"] = P_d_main[0]
            point_Q["daily"] = Q_d_main[0]
            point_T["all"] = T_all_main[0]
            point_P["all"] = P_all_main[0]
            point_Q["all"] = Q_all_main[0]
            point_extrap["hourly"] = sh_h[0]
            point_extrap["daily"] = sh_d[0]
            point_extrap["all"] = sh_all[0]
            point_extrap_T["hourly"] = sh_T_h[0]
            point_extrap_T["daily"] = sh_T_d[0]
            point_extrap_T["all"] = wh * sh_T_h[0] + wd * sh_T_d[0]
            point_extrap_P["hourly"] = sh_P_h[0]
            point_extrap_P["daily"] = sh_P_d[0]
            point_extrap_P["all"] = wh * sh_P_h[0] + wd * sh_P_d[0]
            point_main_T_h = T_h_main[0]
            point_main_T_d = T_d_main[0]
            point_main_P_h = P_h_main[0]
            point_main_P_d = P_d_main[0]
            # 主榜严格 1h 分：在实测带上按带权平均（不外推）
            point_main_strict_h = _weighted_bands(P1_b[0][None, :, :], lw)[0]
            point_main_multi_h = point_main_P_h
            point_strict["hourly"] = point_main_strict_h
            point_multi["hourly"] = point_main_multi_h
            point_strict["all"] = point_main_strict_h
            point_multi["all"] = point_main_multi_h

    # ---- 发布：统计并列 / 非传递档位 / CI / Holm ----
    def _publish_board(name: str, is_main: bool) -> dict[str, dict[str, Any]]:
        qp = point_Q[name]
        tp = point_T[name]
        pp = point_P[name]
        sh = point_extrap[name] if is_main else np.zeros(M)
        elig = np.isfinite(qp) & np.isfinite(tp) & np.isfinite(pp)
        rankable = elig & (sh <= float(cfg.extrap_unranked_threshold)) if is_main else elig
        pub = _publish_bootstrap(q_boot[name], rankable, qp, cfg)  # type: ignore[arg-type]
        order = [int(i) for i in np.argsort(-qp, kind="stable")
                 if rankable[int(i)] and np.isfinite(qp[int(i)])]
        boot_mat = q_boot[name][1:] if Btot > 1 else np.zeros((0, M))
        rks, tiers, tied = assign_tiers_from_leader(
            [model_list[i] for i in order], boot_mat, cfg.ci_level)
        for i in range(M):
            if not rankable[i]:
                pub["rk"][i] = None
                pub["tier"][i] = None
                pub["tied"][i] = False
            else:
                mname = model_list[i]
                pub["rk"][i] = rks.get(mname)
                pub["tier"][i] = tiers.get(mname)
                pub["tied"][i] = bool(tied.get(mname, False))
        # 低有效抽样率：CI 显示 — 并标注 low_blocks
        valid_frac = np.zeros(M)
        if n_runs > 0:
            valid_frac = np.isfinite(q_boot[name][1:]).mean(axis=0)
        rows: dict[str, dict[str, Any]] = {}
        top_model = model_list[order[0]] if order else None
        for i, m in enumerate(model_list):
            r = _base_row()
            qv = _r2(qp[i])
            tv = _r2(tp[i])
            pv = _r2(pp[i])
            rk_ok = bool(rankable[i])
            r.update({
                "score": qv, "temp_score": tv, "precip_score": pv,
                "temp_skill": tv, "precip_skill": pv,
                "qualified": rk_ok, "rank_eligible": rk_ok,
                "extrap_share": round(float(sh[i]), 4) if is_main else 0.0,
                "d_daily_api_share": ((daily_api_share or {}).get(m)
                                      if name != "hourly" else None),
                "rk": pub["rk"][i] if rk_ok else None,
                "tier": pub["tier"][i] if rk_ok else None,
                "tied": bool(pub["tied"][i]) if rk_ok else False,
                "ci90": pub["ci90"][i] if rk_ok else None,
                "champion_pct": pub["champion_pct"][i] if rk_ok else None,
                "top1_pct": pub["top1_pct"][i] if rk_ok else None,
                "top5_pct": pub["top5_pct"][i] if rk_ok else None,
                "top10_pct": pub["top10_pct"][i] if rk_ok else None,
                "rank_lo": pub["rank_lo"][i] if rk_ok else None,
                "rank_hi": pub["rank_hi"][i] if rk_ok else None,
                "sig_vs_top": pub["sig_vs_top"][i] if rk_ok else None,
                "p_vs_top": pub["p_vs_top"][i] if rk_ok else None,
                "p_adj_vs_top": pub["p_adj_vs_top"][i] if rk_ok else None,
                "pairwise": (pub["pairwise"][i] if rk_ok and isinstance(pub.get("pairwise"), list)
                             else {}),
                "l_star": pub["l_star"][i] if rk_ok else None,
                "gap_to_perfect": (round(100.0 - qv, 2) if qv is not None else None),
                "is_top": bool(top_model is not None and m == top_model),
                "composite_basis": ("both" if (tv is not None and pv is not None)
                                    else "temp_only" if tv is not None
                                    else "precip_only" if pv is not None else "none"),
                "temp_basis": "measured" if tv is not None else "no_evidence",
                "precip_basis": "measured" if pv is not None else "no_evidence",
            })
            ci = r["ci90"]
            if ci is not None:
                ci_w = round(max(0.0, float(ci[1]) - float(ci[0])), 2)
                r["ci_width"] = ci_w
                r["ci_wide"] = bool(ci_w > float(cfg.ci_wide_threshold))
                r["ci_wide_threshold"] = float(cfg.ci_wide_threshold)
            r["ci_degenerate"] = bool(ci is None and rk_ok)
            low_blk = bool(n_runs > 0 and valid_frac[i] < float(cfg.min_valid_boot_frac))
            r["low_blocks"] = low_blk
            if low_blk and rk_ok:
                r["ci90"] = None
                r["ci_width"] = None
            if n_runs > 0 and qv is not None:
                vals = q_boot[name][1:, i]
                vals = vals[np.isfinite(vals)]
                if vals.size >= 10:
                    bcd = round(float(np.mean(vals)) - float(qp[i]), 2)
                    r["bootstrap_center_delta"] = bcd
                    r["ci_unstable"] = bool(abs(bcd) > 2.0)
            if not rk_ok:
                if is_main and elig[i] and sh[i] > float(cfg.extrap_unranked_threshold):
                    r["evidence_short"] = "外推占比过高（仅展示分）"
                    r["evidence_note"] = (f"主榜外推占比 {sh[i]:.1%} > "
                                          f"{float(cfg.extrap_unranked_threshold):.0%}，"
                                          "照常展示分数但不赋名次")
                else:
                    r["evidence_short"] = "证据不足"
                    r["evidence_note"] = "综合分需要温度与降水两维同时有效（缺测不填 0 或 50）"
            else:
                r["evidence_short"] = "合格"
                r["evidence_note"] = "合格"
            rows[m] = r
        return rows

    boards: dict[str, dict[str, dict[str, Any]]] = {}
    for name in MAIN_NAMES:
        boards[name] = _publish_board(name, True)

    # 分时效榜发布
    lead_boards: dict[str, dict[str, dict[str, Any]]] = {}
    for bname in board_names:
        if bname in MAIN_NAMES:
            continue
        rows = _publish_board(bname, False)
        trk, day_s = bname.split(":", 1)
        li = int(day_s[:-1]) - 1
        for m in model_list:
            r = rows[m]
            # 覆盖率 / 有效块数 / 最远时效
            if trk == "hourly":
                wb = wH[:, :, li]
                wbt = wT_h[:, :, li]
                wbp = wP1[:, :, li] & wP3[:, :, li]
            elif trk == "daily":
                wb = wD[:, :, li]
                wbt = wT_d[:, :, li]
                wbp = wP24[:, :, li]
            else:
                wb = wH[:, :, li] & wD[:, :, li]
                wbt = wT_h[:, :, li] & wT_d[:, :, li]
                wbp = wP1[:, :, li] & wP3[:, :, li] & wP24[:, :, li]
            mi = model_list.index(m)
            nb = int(wb[mi].sum())
            r["n_blocks"] = nb
            r["tenure_blocks"] = nb
            r["coverage"] = round(nb / max(1, n_exam), 4)
            r["coverage_temp"] = round(int(wbt[mi].sum()) / max(1, n_exam), 4)
            r["coverage_precip"] = round(int(wbp[mi].sum()) / max(1, n_exam), 4)
            r["n_temp_targets"] = L
            r["n_precip_targets"] = L
            # 诊断 occ/amt
            occ_b = _band_diag(occ_h_b, occ_d_b, trk)[mi, li]
            amt_b = _band_diag(amt_h_b, amt_d_b, trk)[mi, li]
            r["precip_occurrence_skill"] = _r2(occ_b) if math.isfinite(occ_b) else None
            r["precip_amount_skill"] = _r2(amt_b) if math.isfinite(amt_b) else None
            if r["precip_occurrence_skill"] is not None:
                r["ss_occ"] = round((r["precip_occurrence_skill"] - 50.0) / 50.0, 4)
            if r["precip_amount_skill"] is not None:
                r["ss_amt"] = round((r["precip_amount_skill"] - 50.0) / 50.0, 4)
            if trk in ("hourly", "all"):
                strict = point_strict[bname][mi]
                multi = point_multi[bname][mi]
                sr = _r2(strict)
                mr = _r2(multi)
                r["precip_strict_skill"] = sr
                r["precip_multi_skill"] = mr
                r["precip_timing_skill"] = mr
                r["precip_timing_gain"] = (round(mr - sr, 2)
                                           if sr is not None and mr is not None else None)
        lead_boards[bname] = rows

    # 主榜补齐覆盖 / 诊断 / 时效列 / timing
    for name in MAIN_NAMES:
        rows = boards[name]
        for m in model_list:
            mi = model_list.index(m)
            r = rows[m]
            nb_all = (wH[mi] if name == "hourly" else
                      wD[mi] if name == "daily" else (wH[mi] & wD[mi]))
            nb_any = nb_all.any(axis=1)
            nb = int((nb_any & exam_mask).sum())
            r["n_blocks"] = nb
            r["tenure_blocks"] = nb
            r["coverage"] = round(1.0 - float(point_extrap[name][mi]), 4)
            r["coverage_temp"] = round(1.0 - float(point_extrap_T[name][mi]), 4)
            r["coverage_precip"] = round(1.0 - float(point_extrap_P[name][mi]), 4)
            r["n_temp_targets"] = L
            r["n_precip_targets"] = L
            occ_b = _band_diag(occ_h_b, occ_d_b, name)[mi]
            amt_b = _band_diag(amt_h_b, amt_d_b, name)[mi]
            occ_m = float(_weighted_bands(occ_b[None, :], lw)[0]) if np.isfinite(occ_b).any() else float("nan")
            amt_m = float(_weighted_bands(amt_b[None, :], lw)[0]) if np.isfinite(amt_b).any() else float("nan")
            r["precip_occurrence_skill"] = _r2(occ_m) if math.isfinite(occ_m) else None
            r["precip_amount_skill"] = _r2(amt_m) if math.isfinite(amt_m) else None
            if r["precip_occurrence_skill"] is not None:
                r["ss_occ"] = round((r["precip_occurrence_skill"] - 50.0) / 50.0, 4)
            if r["precip_amount_skill"] is not None:
                r["ss_amt"] = round((r["precip_amount_skill"] - 50.0) / 50.0, 4)
            if name in ("hourly", "all"):
                sr = _r2(point_strict[name][mi])
                mr = _r2(point_multi[name][mi])
                r["precip_strict_skill"] = sr
                r["precip_multi_skill"] = mr
                r["precip_timing_skill"] = mr
                r["precip_timing_gain"] = (round(mr - sr, 2)
                                           if sr is not None and mr is not None else None)
            # 最远时效（有实测数据的最大带）
            def _max_band(mask_arr: np.ndarray) -> int:
                nz = np.flatnonzero(mask_arr.any(axis=0))
                return int(nz.max() + 1) if nz.size else 0
            if name == "hourly":
                r["horizon_days"] = _max_band(wH[mi])
                r["lead_days"] = r["horizon_days"]
                r["lead_temp_days"] = _max_band(wT_h[mi])
                r["lead_rain_days"] = _max_band(wP1[mi] & wP3[mi])
            elif name == "daily":
                r["horizon_days"] = _max_band(wD[mi])
                r["lead_days"] = r["horizon_days"]
                r["lead_temp_days"] = _max_band(wT_d[mi])
                r["lead_rain_days"] = _max_band(wP24[mi])
            else:
                r["horizon_days"] = _max_band(wH[mi] & wD[mi])
                r["lead_days"] = r["horizon_days"]
                r["lead_temp_days"] = _max_band(wT_h[mi] & wT_d[mi])
                r["lead_rain_days"] = _max_band(wP1[mi] & wP3[mi] & wP24[mi])

    # 首块披露
    first_exam_idx = int(np.flatnonzero(exam_mask)[0])
    has_any = ((wT_h | wT_d | wP1 | wP24).any(axis=2) & exam_mask[None, :])
    first_blk: list[int] = []
    for mi in range(M):
        nz = np.flatnonzero(has_any[mi])
        first_blk.append(int(nz[0]) if nz.size else first_exam_idx)
    for bdict in (boards, lead_boards):
        for rows in bdict.values():
            for mi, m in enumerate(model_list):
                rows[m]["first_block"] = first_blk[mi]

    # 走势：逐位读取分时效榜同一字段
    trend: dict[str, Any] = {}
    for trk in TRACKS:
        dims: dict[str, dict[str, dict[str, float | None]]] = {
            "overall": {}, "temp": {}, "precip": {}}
        for m in model_list:
            d_o: dict[str, float | None] = {}
            d_t: dict[str, float | None] = {}
            d_p: dict[str, float | None] = {}
            for day_i in range(1, L + 1):
                row = lead_boards[f"{trk}:{day_i}d"][m]
                bk = f"{day_i}d"
                d_o[bk] = row["score"]
                d_t[bk] = row["temp_score"]
                d_p[bk] = row["precip_score"]
            dims["overall"][m] = d_o
            dims["temp"][m] = d_t
            dims["precip"][m] = d_p
        trend[trk] = dims

    # α 敏感性（主榜 all）
    alpha_sens: list[dict[str, Any]] = []
    for a_val in (0.3, 0.5, 0.7):
        scores_m: dict[str, float | None] = {}
        for mi, m in enumerate(model_list):
            if boards["all"][m]["score"] is not None:
                t_val = float(wh * point_main_T_h[mi] + wd * point_main_T_d[mi])
                p_val = float(wh * point_main_P_h[mi] + wd * point_main_P_d[mi])
                scores_m[m] = round(float(a_val * t_val + (1.0 - a_val) * p_val), 4)
        alpha_sens.append({"alpha": a_val, "scores": scores_m})

    def _dim_share(qt: np.ndarray, qp: np.ndarray, elig: np.ndarray) -> dict[str, Any]:
        msk = elig & np.isfinite(qt) & np.isfinite(qp)
        if int(msk.sum()) < 2:
            return {"temp_share": None, "precip_share": None}
        st = float(np.std(qt[msk]))
        sp = float(np.std(qp[msk]))
        share_t = st / (st + sp) if st + sp > 1e-12 else 0.5
        return {"temp_share": round(share_t, 4),
                "precip_share": round(1.0 - share_t, 4),
                "temp_sd": round(st, 3), "precip_sd": round(sp, 3)}

    qt_arr = np.array([boards["all"][m]["temp_score"]
                       if boards["all"][m]["temp_score"] is not None else np.nan
                       for m in model_list], dtype=np.float64)
    qp_arr = np.array([boards["all"][m]["precip_score"]
                       if boards["all"][m]["precip_score"] is not None else np.nan
                       for m in model_list], dtype=np.float64)
    elig_all_arr = np.array([boards["all"][m]["qualified"] for m in model_list], dtype=bool)

    excluded = {
        "1h": [float(t) for t, w in zip(cfg.thr_1h, raw1) if w <= 0.0],
        "3h": [float(t) for t, w in zip(cfg.thr_3h, raw3) if w <= 0.0],
        "24h": [float(t) for t, w in zip(cfg.thr_24h, raw24) if w <= 0.0],
    }
    meta: dict[str, Any] = {
        "scheme": SCHEME_VERSION,
        "reference_free": True,
        "no_climate_baseline": True,
        "no_free_baseline": True,
        "alpha": alpha,
        "beta_occ": float(cfg.beta_occ),
        "daily_track_weight": float(cfg.daily_track_weight),
        "track_weights": {"hourly": wh, "daily": wd},
        "hourly_1h_weight": float(cfg.hourly_1h_weight),
        "temp_tau": float(cfg.temp_tau),
        "temp_rmse_weight": float(cfg.temp_rmse_weight),
        "hss_bias_power": float(cfg.hss_bias_power),
        "precip_log_noise_floor": float(cfg.precip_log_noise_floor),
        "main_leads": int(cfg.main_leads),
        "main_leads_effective": int(L),
        "lead_half_life_days": float(cfg.lead_half_life_days),
        "main_lead_weights": [round(float(x), 6) for x in lw],
        "full_leads": int(cfg.full_leads),
        "lead_reference": str(cfg.lead_reference),
        "extrap_unranked_threshold": float(cfg.extrap_unranked_threshold),
        "extrap_beta_forward_clip": list(cfg.extrap_beta_forward_clip),
        "extrap_beta_backward_clip": list(cfg.extrap_beta_backward_clip),
        "thresholds": {"1h": list(cfg.thr_1h), "3h": list(cfg.thr_3h),
                       "24h": list(cfg.thr_24h)},
        "threshold_impact": {"1h": list(cfg.imp_1h), "3h": list(cfg.imp_3h),
                             "24h": list(cfg.imp_24h)},
        "threshold_weight": {
            "1h": [round(float(x), 4) for x in omega1],
            "3h": [round(float(x), 4) for x in omega3],
            "24h": [round(float(x), 4) for x in omega24],
        },
        "evidence_counts": {
            "1h": {thr_key(t): int(round(float(v))) for t, v in zip(cfg.thr_1h, e1)},
            "3h": {thr_key(t): int(round(float(v))) for t, v in zip(cfg.thr_3h, e3)},
            "24h": {thr_key(t): int(round(float(v))) for t, v in zip(cfg.thr_24h, e24)},
        },
        "excluded_thresholds": excluded,
        "evidence_ref_events": float(cfg.evidence_ref_events),
        "evidence_half_events": float(cfg.evidence_half_events),
        "min_thr_events": float(cfg.min_thr_events),
        "min_anchors": int(cfg.min_anchors),
        "min_pair_samples_hourly": int(cfg.min_pair_samples_hourly),
        "min_pair_samples_daily": int(cfg.min_pair_samples_daily),
        "min_pair_wet_hourly": int(cfg.min_pair_wet_hourly),
        "min_pair_wet_daily": int(cfg.min_pair_wet_daily),
        "anchor_models": anchor_names,
        "anchor_models_configured": list(cfg.anchor_models),
        "anchor_models_present": A,
        "anchor_clip_count": int(clip_count),
        "beta_frozen": {k: [[round(float(x), 6) for x in row] for row in v]
                        for k, v in beta_map.items()},
        "n_exam_blocks": n_exam,
        "n_blocks_total": K,
        "exam_block_starts": [str(blocks_list[k].get("start"))[:10]
                              for k in np.flatnonzero(exam_mask)],
        "dimension_share": _dim_share(qt_arr, qp_arr, elig_all_arr),
        "alpha_sensitivity": alpha_sens,
        "ci_level": float(cfg.ci_level),
        "ci_wide_threshold": float(cfg.ci_wide_threshold),
        "bootstrap_runs": n_runs,
        "seed": int(cfg.seed),
        "min_valid_boot_frac": float(cfg.min_valid_boot_frac),
        "low_blocks_threshold": int(cfg.low_blocks_threshold),
        "champion_pct_min": float(cfg.champion_pct_min),
        "ranking_rule": ("主榜缺失时效仅在聚合层用锚定组冻结斜率外推；外推占比 > "
                         f"{float(cfg.extrap_unranked_threshold):.0%} 仅展示分不赋名次；"
                         "48 张分时效榜严禁外推"),
        "anchors_semantics": {
            "100": "完美预报（温度 MAE=0、HSS=1、CCC=1 ⇒ Q_T=Q_P=Q=100）",
            "50": ("降水无技巧平衡点（恒报晴/恒报雨/恒报固定雨量/独立随机均落在 50）；"
                   "温度 MAE=4°C 对应 36.8 分（纯绝对误差刻度，零气候基准）"),
            "0": "理论反向极限（相关指标 −1），真实预报不会触及",
        },
        "definition": (
            "skill-v17：物理 24h 时效带（1..16）+ 同 (model,station,valid,band) 反重复权重 1/C；"
            "温度 X_T=100·exp(-MAE/4.0)（日轨 T_max/T_min 合并 MAE）；"
            "降水晴雨用纯 HSS（小时 1h/3h 守恒窗与日 24h 三尺度，阈值权重 "
            "ω∝impact·min(1,E/150)·E/(E+30)·1[E≥10]）+ 全样本 ln(1+R) 林氏 CCC，"
            "β_occ=0.5 合成；小时轨 0.35·X_P(1h)+0.65·X_P(3h)；"
            "固定锚定组逐锚成对同天气同时刻换算；主榜 1~16 天半衰期 2.0 天，"
            "缺失时效仅主榜用锚定组冻结斜率外推（外推 >30% 不排名），分时效榜绝不外推；"
            "Q=α·T+(1−α)·P，Q_all≡0.5·Q_h+0.5·Q_d（小时:日=1:1）；"
            "全部 51 张榜共享同一组 7 天块配对 bootstrap（1000 次）与 Holm 校正。"
        ),
    }

    point_scores = {name: point_Q[name].copy() for name in MAIN_NAMES}
    return {
        "boards": boards, "lead_boards": lead_boards, "trend": trend, "meta": meta,
        "point_scores": point_scores,
        "bootstrap": {"q": q_boot["all"]} if n_runs > 0 else None,
    }


def _r2(x: Any) -> float | None:
    try:
        fx = float(x)
    except (TypeError, ValueError):
        return None
    return round(fx, 2) if math.isfinite(fx) else None


def config_from_mapping(eval_cfg: Mapping[str, Any]) -> V17Config:
    """从 ``eval`` 配置字典构造 ``V17Config``（配置是唯一入口）。"""

    def _g(key: str, default: Any) -> Any:
        v = eval_cfg.get(key, default)
        return default if v is None else v

    base = V17Config()

    def _tuple_f(key: str, default: Sequence[float]) -> tuple[float, ...]:
        v = _g(key, default)
        if isinstance(v, (list, tuple)):
            return tuple(float(x) for x in v)
        return tuple(default)

    return V17Config(
        lead_reference=str(_g("score_v17_lead_reference", base.lead_reference)),
        main_leads=int(_g("score_v17_main_leads", base.main_leads)),
        lead_half_life_days=float(_g("score_v17_lead_half_life_days", base.lead_half_life_days)),
        full_leads=int(_g("score_v17_full_leads", base.full_leads)),
        extrap_unranked_threshold=float(_g("score_v17_extrap_unranked_threshold",
                                           base.extrap_unranked_threshold)),
        extrap_beta_forward_clip=_tuple_f("score_v17_extrap_beta_forward_clip",
                                          base.extrap_beta_forward_clip),
        extrap_beta_backward_clip=_tuple_f("score_v17_extrap_beta_backward_clip",
                                           base.extrap_beta_backward_clip),
        alpha_temp=float(_g("score_v17_alpha_temp", base.alpha_temp)),
        daily_track_weight=float(_g("score_v17_daily_track_weight", base.daily_track_weight)),
        temp_tau=float(_g("score_v17_temp_tau", base.temp_tau)),
        temp_rmse_weight=float(_g("score_v17_temp_rmse_weight", base.temp_rmse_weight)),
        beta_occ=float(_g("score_v17_beta_occ", base.beta_occ)),
        hourly_1h_weight=float(_g("score_v17_hourly_1h_weight", base.hourly_1h_weight)),
        hss_bias_power=float(_g("score_v17_hss_bias_power", base.hss_bias_power)),
        precip_log_noise_floor=float(_g("score_v17_precip_log_noise_floor",
                                        base.precip_log_noise_floor)),
        thr_1h=_tuple_f("score_v17_thr_1h", base.thr_1h),
        imp_1h=_tuple_f("score_v17_imp_1h", base.imp_1h),
        thr_3h=_tuple_f("score_v17_thr_3h", base.thr_3h),
        imp_3h=_tuple_f("score_v17_imp_3h", base.imp_3h),
        thr_24h=_tuple_f("score_v17_thr_24h", base.thr_24h),
        imp_24h=_tuple_f("score_v17_imp_24h", base.imp_24h),
        evidence_ref_events=float(_g("score_v17_evidence_ref_events", base.evidence_ref_events)),
        evidence_half_events=float(_g("score_v17_evidence_half_events", base.evidence_half_events)),
        min_thr_events=float(_g("score_v17_min_thr_events", base.min_thr_events)),
        min_anchors=int(_g("score_v17_min_anchors", base.min_anchors)),
        min_pair_samples_hourly=int(_g("score_v17_min_pair_samples_hourly",
                                       base.min_pair_samples_hourly)),
        min_pair_samples_daily=int(_g("score_v17_min_pair_samples_daily",
                                      base.min_pair_samples_daily)),
        min_pair_wet_hourly=int(_g("score_v17_min_pair_wet_hourly", base.min_pair_wet_hourly)),
        min_pair_wet_daily=int(_g("score_v17_min_pair_wet_daily", base.min_pair_wet_daily)),
        anchor_models=tuple(_g("score_v17_anchor_models", base.anchor_models)),
        bootstrap_runs=int(_g("score_v17_bootstrap_runs", base.bootstrap_runs)),
        seed=int(_g("score_v17_bootstrap_seed", base.seed)),
        ci_level=float(_g("score_v17_ci_level", base.ci_level)),
        min_valid_boot_frac=float(_g("score_v17_min_valid_boot_frac", base.min_valid_boot_frac)),
        low_blocks_threshold=int(_g("score_v17_low_blocks_threshold", base.low_blocks_threshold)),
        champion_pct_min=float(_g("score_v17_champion_pct_min", base.champion_pct_min)),
    )
