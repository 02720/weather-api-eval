"""skill-v9：第一性原理综合分（proper loss + 固定参照 + 先累加后作比）。

本模块**不继承** `evaluate.py` 的 8 指标加权 / 软压缩 / 双向难度劈分 / EB
收缩链路。它只做四件事：

1. 逐格选一个**严格适当**的损失：
   * 温度：MSE（L2）。单值预报对应条件均值，MSE 是自然适当损失；
   * 降水：多阈值 Brier（确定性 0/1 预报）+ 全样本雨量 MAE。
2. 与**同一个**在起报时刻可构造的朴素参照比较。温度参照 = 起报日前最近
   2×smooth 天的同日历同时刻均值（`issue_trailing`）；降水参照 = 永远报
   “不下雨 / 0mm”。
3. 在所有格子上**先累加损失与参照损失，最后才作比**：
       SS = 1 − Σ w·ℓ_model / Σ w·ℓ_ref
   而不是“每格先算比值再平均”。
4. 综合分：
       T100 = 50 + 50·SS_T      P100 = 50 + 50·SS_P
       C    = 50 + 50·[α·SS_T + (1−α)·SS_P]
   锚点：100 = 完美，50 = 打平朴素参照，<50 = 不如参照。分差 = 损失削减率
   的百分点差；`100−C` = 距完美的误差削减空间。

覆盖处理：主榜使用**固定目标人口**（16 个时效 × 两条轨道 × 全部块）。某个
源没有覆盖的格子按“参照损失”计入分子与分母（等价于该格 SS=0），因此短覆盖
源不会因为只答容易的题而占便宜。另发布 `in_range`（只在其覆盖格上）与该维
覆盖率，供只看短时效的用户参考。覆盖与准确率分开披露，不进入 EB 收缩。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

SCHEME_VERSION = "skill-v9"

#: 小时轨/日轨的多阈值 Brier 档位。小时按“毛毛雨/小雨/中雨/大雨/暴雨”取，
#: 日轨按 24h 累计的国内业务档位取。
HOURLY_THRESHOLDS: tuple[float, ...] = (0.1, 1.0, 2.5, 8.0, 16.0)
DAILY_THRESHOLDS: tuple[float, ...] = (1.0, 10.0, 25.0, 50.0, 100.0)
#: 各档权重：显式价值判断（读者可按画像切换）。晴天是否下雨与中雨以上各占
#: 一定话语权，避免被大量毛毛雨样本淹没，也不让 50/100mm 的稀有档独占。
HOURLY_THRESHOLD_WEIGHTS: tuple[float, ...] = (0.15, 0.30, 0.20, 0.20, 0.15)
DAILY_THRESHOLD_WEIGHTS: tuple[float, ...] = (0.20, 0.20, 0.20, 0.20, 0.20)

#: 降水维内部：晴雨/量级 与 雨量大小 各占一半。
PRECIP_OCC_WEIGHT = 0.50
PRECIP_AMT_WEIGHT = 0.50

#: 证据门槛（冷启动值，可配置）。低于门槛只发布单维/观察区，不给综合分。
MIN_COVERAGE = 0.10
MIN_PRECIP_EVENTS = 30
MIN_SAMPLE = 5

#: 主榜默认值的兜底；实际由 evaluate 按 config 装载后传入。
DEFAULT_LEAD_WEIGHTS: tuple[tuple[int, int, float], ...] = (
    (1, 3, 1.0), (4, 7, 0.7), (8, 14, 0.4), (15, 16, 0.2))


@dataclass(frozen=True)
class V9Config:
    alpha: float = 0.5
    lead_weights: tuple[tuple[int, int, float], ...] = DEFAULT_LEAD_WEIGHTS
    daily_track_weight: float = 0.5
    hourly_thresholds: tuple[float, ...] = HOURLY_THRESHOLDS
    hourly_threshold_weights: tuple[float, ...] = HOURLY_THRESHOLD_WEIGHTS
    daily_thresholds: tuple[float, ...] = DAILY_THRESHOLDS
    daily_threshold_weights: tuple[float, ...] = DAILY_THRESHOLD_WEIGHTS
    occ_weight: float = PRECIP_OCC_WEIGHT
    amt_weight: float = PRECIP_AMT_WEIGHT
    min_coverage: float = MIN_COVERAGE
    min_events: int = MIN_PRECIP_EVENTS
    min_sample: int = MIN_SAMPLE
    bootstrap_runs: int = 500
    seed: int = 20261129

    def lead_weight(self, lead: int) -> float:
        for lo, hi, w in self.lead_weights:
            if lo <= int(lead) <= hi:
                return float(w)
        return float(self.lead_weights[-1][2]) if self.lead_weights else 1.0


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _threshold_key(thr: float) -> str:
    return f"{float(thr):g}"


def _temp_cell_loss(cell: dict, track: str, min_sample: int
                    ) -> tuple[float, float, float] | None:
    """一个温度格的 (model_mse, ref_mse, n)。日轨要求日最高/最低两半齐备。"""
    if track == "hourly":
        t = cell.get("t") or {}
        n = _f(t.get("n"))
        rmse = _f(t.get("rmse"))
        ref = t.get("ref") or {}
        rn = _f(ref.get("n"))
        rrmse = _f(ref.get("rmse_ref"))
        if (n is None or n < min_sample or rmse is None
                or rrmse is None or rn is None or rn < min_sample
                or not bool(ref.get("available", False))):
            return None
        return rmse * rmse, rrmse * rrmse, n
    halves = []
    for half in ("max", "min"):
        t = (cell.get("t") or {}).get(half) or {}
        n = _f(t.get("n"))
        rmse = _f(t.get("rmse"))
        ref = t.get("ref") or {}
        rn = _f(ref.get("n"))
        rrmse = _f(ref.get("rmse_ref"))
        if (n is None or n < min_sample or rmse is None
                or rrmse is None or rn is None or rn < min_sample
                or not bool(ref.get("available", False))):
            return None
        halves.append((rmse * rmse, rrmse * rrmse, n))
    return (0.5 * (halves[0][0] + halves[1][0]),
            0.5 * (halves[0][1] + halves[1][1]),
            min(halves[0][2], halves[1][2]))


def _precip_cell_loss(cell: dict, track: str, cfg: V9Config) -> dict | None:
    """一个降水格的 proper 损失原料。

    返回：
      n, occ_loss, occ_ref, amt_loss, amt_ref, events
    其中
      occ_loss = Σ_k ω_k·(FA_k+MI_k)/n        （多阈值 Brier，确定性 0/1）
      occ_ref  = Σ_k ω_k·(H_k+MI_k)/n         （永远报“不达阈值”）
      amt_loss = Σ|F−O|/n                     （全样本雨量 MAE）
      amt_ref  = ΣO/n                         （永远报 0mm）
    """
    p = cell.get("p") or {}
    v9 = p.get("v9") or {}
    n = _f(v9.get("n"))
    if n is None:
        n = _f(p.get("n"))
    if n is None or n < cfg.min_sample:
        return None
    occ_loss = _f(v9.get("occ_loss"))
    occ_ref = _f(v9.get("occ_ref"))
    if occ_loss is None or occ_ref is None:
        occ = v9.get("occ") or {}
        terms = v9.get("occ_terms") or {}
        if not occ and not terms:
            return None
        thrs = (cfg.hourly_thresholds if track == "hourly"
                else cfg.daily_thresholds)
        tws = (cfg.hourly_threshold_weights if track == "hourly"
               else cfg.daily_threshold_weights)
        occ_loss = occ_ref = 0.0
        used = 0
        for thr, tw in zip(thrs, tws):
            term = terms.get(_threshold_key(thr))
            if term:
                occ_loss += float(tw) * float(term[0])
                occ_ref += float(tw) * float(term[1])
                used += 1
                continue
            cnt = occ.get(_threshold_key(thr))
            if not cnt:
                continue
            h, fa, mi = (int(cnt[0]), int(cnt[1]), int(cnt[2]))
            occ_loss += float(tw) * (fa + mi) / float(n)
            occ_ref += float(tw) * (h + mi) / float(n)
            used += 1
        if used:
            wsum = sum(float(tw) for thr, tw in zip(thrs, tws)
                       if terms.get(_threshold_key(thr))
                       or occ.get(_threshold_key(thr)))
            if wsum > 0:
                occ_loss /= wsum
                occ_ref /= wsum
    amt_loss = _f(v9.get("amt_loss"))
    amt_ref = _f(v9.get("amt_ref"))
    if amt_loss is None:
        amt_loss = _f(v9.get("sum_ae"))
        amt_loss = (amt_loss / float(n)) if amt_loss is not None else 0.0
    if amt_ref is None:
        amt_ref = _f(v9.get("sum_obs"))
        amt_ref = (amt_ref / float(n)) if amt_ref is not None else 0.0
    events = _f(v9.get("events"))
    return {
        "n": float(n),
        "occ_loss": float(occ_loss),
        "occ_ref": float(occ_ref),
        "amt_loss": float(amt_loss) if amt_loss is not None else 0.0,
        "amt_ref": float(amt_ref) if amt_ref is not None else 0.0,
        "events": float(events) if events is not None else 0.0,
    }


def _empty_track(n_models: int, n_blocks: int, n_leads: int) -> dict:
    return {
        "temp_loss": np.full((n_models, n_blocks, n_leads), np.nan),
        "temp_ref": np.full((n_models, n_blocks, n_leads), np.nan),
        "temp_ok": np.zeros((n_models, n_blocks, n_leads), dtype=bool),
        "temp_n": np.zeros((n_models, n_blocks, n_leads), dtype=float),
        "occ_loss": np.full((n_models, n_blocks, n_leads), np.nan),
        "occ_ref": np.full((n_models, n_blocks, n_leads), np.nan),
        "occ_ok": np.zeros((n_models, n_blocks, n_leads), dtype=bool),
        "amt_loss": np.full((n_models, n_blocks, n_leads), np.nan),
        "amt_ref": np.full((n_models, n_blocks, n_leads), np.nan),
        "amt_ok": np.zeros((n_models, n_blocks, n_leads), dtype=bool),
        "precip_n": np.zeros((n_models, n_blocks, n_leads), dtype=float),
        "events": np.zeros((n_models, n_blocks, n_leads), dtype=float),
    }


def extract_track(panel: dict, models: list[str], track: str, leads: int,
                  cfg: V9Config) -> dict:
    """把 panel 的 (块, 源, 天桶) 格压成损失/参照数组。"""
    blocks = panel.get("blocks") or []
    K, M = len(blocks), len(models)
    out = _empty_track(M, K, max(0, int(leads)))
    cells_by_block = panel.get("cells") or {}
    for ki, b in enumerate(blocks):
        cells = ((cells_by_block.get(b["key"]) or {}).get(track) or {})
        for mi, m in enumerate(models):
            by_lead = cells.get(m) or {}
            for lead in range(1, int(leads) + 1):
                cell = by_lead.get(str(lead))
                if not cell:
                    continue
                tl = _temp_cell_loss(cell, track, cfg.min_sample)
                if tl is not None:
                    out["temp_loss"][mi, ki, lead - 1] = tl[0]
                    out["temp_ref"][mi, ki, lead - 1] = tl[1]
                    out["temp_ok"][mi, ki, lead - 1] = True
                    out["temp_n"][mi, ki, lead - 1] = tl[2]
                pl = _precip_cell_loss(cell, track, cfg)
                if pl is not None:
                    out["occ_loss"][mi, ki, lead - 1] = pl["occ_loss"]
                    out["occ_ref"][mi, ki, lead - 1] = pl["occ_ref"]
                    out["occ_ok"][mi, ki, lead - 1] = True
                    out["amt_loss"][mi, ki, lead - 1] = pl["amt_loss"]
                    out["amt_ref"][mi, ki, lead - 1] = pl["amt_ref"]
                    out["amt_ok"][mi, ki, lead - 1] = True
                    out["precip_n"][mi, ki, lead - 1] = pl["n"]
                    out["events"][mi, ki, lead - 1] = pl["events"]
    return out


def _fallback_by_lead(ref: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """每个源的每个天桶：覆盖格的参照中位数；整桶无覆盖则退到该源全局中位数。

    这个值只由该源自己覆盖的格决定，不依赖其他参评源；没有它时用 0
    （等价于“该格没有可评信息”，对 SS 贡献为中性）。
    """
    M, _K, L = ref.shape
    out = np.zeros((M, L), dtype=float)
    for mi in range(M):
        finite_all = np.isfinite(ref[mi]) & ok[mi]
        global_med = (float(np.nanmedian(ref[mi][finite_all]))
                      if finite_all.any() else 0.0)
        for li in range(L):
            vals = ref[mi, :, li][ok[mi, :, li]]
            if vals.size:
                out[mi, li] = float(np.nanmedian(vals))
            else:
                out[mi, li] = global_med
    return out


def aggregate_component(loss: np.ndarray, ref: np.ndarray, ok: np.ndarray,
                        cell_weights: np.ndarray) -> dict:
    """损失/参照在固定目标人口上先累加，再作比。

    `cell_weights` 形状 (K, L)，已含 lead/轨道/块长权重。缺失格用该源该天桶
    的参照中位数填充分子与分母（SS=0），既不惩罚也不奖励“没报”。
    """
    fallback = _fallback_by_lead(ref, ok)
    loss_full = np.where(ok, loss, fallback[:, None, :])
    ref_full = np.where(ok, ref, fallback[:, None, :])
    w = cell_weights[None, :, :]
    num_k = np.nansum(w * loss_full, axis=2)
    den_k = np.nansum(w * ref_full, axis=2)
    num_kl = w * loss_full
    den_kl = w * ref_full
    num_ck = np.nansum(w * np.where(ok, loss, 0.0), axis=2)
    den_ck = np.nansum(w * np.where(ok, ref, 0.0), axis=2)
    total_w = float(np.nansum(cell_weights))
    cov_w = np.nansum(w * ok, axis=(1, 2))
    coverage = np.where(total_w > 0, cov_w / total_w, 0.0)
    num_l = np.nansum(w * loss_full, axis=1)
    den_l = np.nansum(w * ref_full, axis=1)
    num_cl = np.nansum(w * np.where(ok, loss, 0.0), axis=1)
    den_cl = np.nansum(w * np.where(ok, ref, 0.0), axis=1)
    covered_l = np.any(ok, axis=1)
    return {
        "num": num_k.sum(axis=1),
        "den": den_k.sum(axis=1),
        "num_k": num_k,
        "den_k": den_k,
        "num_kl": num_kl,
        "den_kl": den_kl,
        "num_c": num_ck.sum(axis=1),
        "den_c": den_ck.sum(axis=1),
        "num_ck": num_ck,
        "den_ck": den_ck,
        "num_l": num_l,
        "den_l": den_l,
        "num_cl": num_cl,
        "den_cl": den_cl,
        "covered_l": covered_l,
        "coverage": coverage,
        "covered_weight": cov_w,
        "total_weight": np.full_like(cov_w, total_w),
    }


def combine_tracks(a: dict | None, b: dict | None,
                   wa: float, wb: float) -> dict | None:
    if a is None:
        if b is None:
            return None
        # 缺整条轨道不是“用另一条轨道的比例冒充两条”：把它的权重视为
        # 参照损失（SS=0），即只保留 wb/(wa+wb) 的覆盖。
        return _scale_agg(b, wb, wb / (wa + wb))
    if b is None:
        return _scale_agg(a, wa, wa / (wa + wb))
    out = {}
    for key in ("num", "den", "num_k", "den_k", "num_kl", "den_kl",
                "num_c", "den_c",
                "num_ck", "den_ck", "num_l", "den_l", "num_cl", "den_cl",
                "covered_weight", "total_weight"):
        out[key] = wa * np.asarray(a[key]) + wb * np.asarray(b[key])
    denom = wa * np.asarray(a["total_weight"]) + wb * np.asarray(b["total_weight"])
    with np.errstate(invalid="ignore", divide="ignore"):
        out["coverage"] = np.where(
            denom > 0, out["covered_weight"] / denom, 0.0)
    out["covered_l"] = (np.asarray(a["covered_l"], dtype=bool)
                        | np.asarray(b["covered_l"], dtype=bool))
    return out


def _scale_agg(a: dict, w: float, coverage_scale: float = 1.0) -> dict:
    out = {k: w * np.asarray(v) for k, v in a.items()
           if k not in ("coverage", "covered_l")}
    out["coverage"] = np.asarray(a["coverage"], dtype=float) * coverage_scale
    out["covered_l"] = np.asarray(a.get("covered_l"), dtype=bool)
    return out


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _precip_ratio(occ: dict | None, amt: dict | None, cfg: V9Config,
                  *, in_range: bool = False) -> np.ndarray:
    """把晴雨与雨量两个 proper 损失比合成降水分损失比（1−SS_P）。"""
    ro = ra = None
    wo = wa = 0.0
    if occ is not None:
        num = occ["num_c"] if in_range else occ["num"]
        den = occ["den_c"] if in_range else occ["den"]
        if np.any(np.asarray(den) > 0):
            ro = _ratio(np.asarray(num), np.asarray(den))
            wo = float(cfg.occ_weight)
    if amt is not None:
        num = amt["num_c"] if in_range else amt["num"]
        den = amt["den_c"] if in_range else amt["den"]
        if np.any(np.asarray(den) > 0):
            ra = _ratio(np.asarray(num), np.asarray(den))
            wa = float(cfg.amt_weight)
    if ro is None and ra is None:
        base = occ if occ is not None else amt
        if base is None:
            return np.asarray([], dtype=float)
        return np.full_like(np.asarray(base["coverage"]), np.nan)
    if ro is None:
        assert ra is not None
        return ra
    if ra is None:
        return ro
    return (wo * ro + wa * ra) / (wo + wa)


def _dimension_from_ratio(ratio: np.ndarray) -> np.ndarray:
    return 1.0 - np.asarray(ratio, dtype=float)


def _score_from_ss(ss: np.ndarray) -> np.ndarray:
    return 50.0 + 50.0 * np.asarray(ss, dtype=float)


def _composite(ss_t: np.ndarray, ss_p: np.ndarray, alpha: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return 50.0 + 50.0 * (alpha * ss_t + (1.0 - alpha) * ss_p)


def _bootstrap_indices(K: int, runs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, max(1, int(K)), size=(max(1, int(runs)), max(1, int(K))))


def _bootstrap_ratios(num_k: np.ndarray, den_k: np.ndarray,
                      idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(m, K) 的逐块分子/分母 → (B, m) 重采样分子/分母。"""
    num_b = idx @ np.asarray(num_k, dtype=float).T
    den_b = idx @ np.asarray(den_k, dtype=float).T
    return num_b, den_b


def _bootstrap_precip(num_o: np.ndarray, den_o: np.ndarray,
                      num_a: np.ndarray, den_a: np.ndarray,
                      idx: np.ndarray, cfg: V9Config) -> np.ndarray:
    no, do = _bootstrap_ratios(num_o, den_o, idx)
    na, da = _bootstrap_ratios(num_a, den_a, idx)
    ro = _ratio(no, do)
    ra = _ratio(na, da)
    wo = cfg.occ_weight * np.isfinite(ro)
    wa = cfg.amt_weight * np.isfinite(ra)
    wsum = wo + wa
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0,
                        (wo * np.where(np.isfinite(ro), ro, 0.0)
                         + wa * np.where(np.isfinite(ra), ra, 0.0)) / wsum,
                        np.nan)


def _v9_max_t_pvalues(diff: np.ndarray, top_i: int) -> np.ndarray:
    """max-T 单步校正 p 值（允许逐列缺测）。

    与 `stats._max_t_pvalues` 同一思想：把多重性放进“族内极值”统计量，而不是
    把阈值除以 m。区别是这里不要求每一行所有模型都有值——v9 的 bootstrap 中
    某些块可能让某家的 C 为 NaN（该块两维/降水事件不足），若要求整行齐备会
    把大量行丢掉，导致 p 恒为 NaN（本轮实测 31 家全部无法判定）。
    """
    n_models = diff.shape[1]
    out = np.full(n_models, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        centers = np.nanmean(diff, axis=0)
        sds = np.nanstd(diff, axis=0, ddof=1)
        z = (diff - centers[None, :]) / sds[None, :]
        t_max = np.nanmax(np.abs(z), axis=1)
    good = np.isfinite(t_max)
    if good.sum() < 20:
        return out
    t_max = t_max[good]
    for mi in range(n_models):
        if mi == top_i:
            continue
        if not np.isfinite(centers[mi]) or not np.isfinite(sds[mi]) or sds[mi] <= 0:
            continue
        t_obs = abs(centers[mi]) / sds[mi]
        out[mi] = (int((t_max >= t_obs).sum()) + 1) / (int(t_max.size) + 1)
    return out


def _summarize_v9(c_boot: np.ndarray, point: np.ndarray,
                  qualified: np.ndarray, models: list[str],
                  alpha: float = 0.10) -> dict[str, Any]:
    """bootstrap 冠军频率 / CI90 / 与冠军的 max-T 显著性（与旧链路同语义）。"""
    out: dict[str, Any] = {}
    finite = np.isfinite(c_boot)
    for mi, m in enumerate(models):
        vals = c_boot[:, mi][finite[:, mi]]
        ci = None
        if vals.size >= max(5, c_boot.shape[0] // 10):
            lo, hi = np.percentile(vals, [5, 95])
            ci = [round(float(lo), 2), round(float(hi), 2)]
        delta = None
        if np.isfinite(point[mi]) and vals.size:
            delta = round(float(np.mean(vals) - point[mi]), 3)
        out[m] = {"ci90": ci, "champion_pct": 0.0,
                  "sig_vs_top": None, "sig_vs_top_raw": None,
                  "p_vs_top": None, "bootstrap_center_delta": delta}
    elig = np.asarray(qualified, dtype=bool) & np.isfinite(point)
    if not elig.any():
        return out
    top_i = int(np.nanargmax(np.where(elig, point, -np.inf)))
    c_elig = np.where(elig[None, :], c_boot, np.nan)
    best = np.where(np.isfinite(c_elig),
                    np.round(c_elig, 6), -np.inf).argmax(axis=1)
    counted = int(np.isfinite(c_elig).any(axis=1).sum())
    if counted:
        for mi, m in enumerate(models):
            out[m]["champion_pct"] = round(
                100.0 * float((best == mi).sum()) / counted, 1)
    out[models[top_i]]["sig_vs_top"] = True
    out[models[top_i]]["sig_vs_top_raw"] = True
    # max-T：与控制族错误率的单步极值检验。
    diff = c_boot[:, top_i][:, None] - c_boot
    pvals = _v9_max_t_pvalues(diff, top_i)
    for mi, m in enumerate(models):
        if mi == top_i or not elig[mi]:
            continue
        p = pvals[mi] if mi < len(pvals) else np.nan
        if p is not None and np.isfinite(p):
            out[m]["p_vs_top"] = round(float(p), 4)
            out[m]["sig_vs_top"] = bool(float(p) <= alpha)
            out[m]["sig_vs_top_raw"] = bool(float(p) <= alpha)
    out["__family__"] = int(elig.sum() - 1)
    return out


def _track_weights(cfg: V9Config, K: int, leads: int,
                   blocks: list[dict]) -> np.ndarray:
    """(K, L) 的固定目标人口权重：块天数 × lead 权重。"""
    lead_w = np.array([cfg.lead_weight(d) for d in range(1, leads + 1)],
                      dtype=float)
    block_w = np.array([
        max(1.0, float(b.get("days") or 7)) / 7.0 for b in blocks],
        dtype=float)
    return block_w[:, None] * lead_w[None, :]


def _board_scores(temp: dict | None, occ: dict | None, amt: dict | None,
                  cfg: V9Config, models: list[str], events: np.ndarray
                  ) -> dict[str, Any]:
    """一个榜（小时/日/总）的逐源点估计与诊断，不含 bootstrap。"""
    M = len(models)
    ratio_t = _ratio(np.asarray(temp["num"]), np.asarray(temp["den"])) \
        if temp is not None else np.full(M, np.nan)
    ss_t = _dimension_from_ratio(ratio_t)
    ratio_p = _precip_ratio(occ, amt, cfg)
    ratio_occ = (_ratio(np.asarray(occ["num"]), np.asarray(occ["den"]))
                 if occ is not None else np.full(M, np.nan))
    ratio_amt = (_ratio(np.asarray(amt["num"]), np.asarray(amt["den"]))
                 if amt is not None else np.full(M, np.nan))
    ratio_occ_in = (_ratio(np.asarray(occ["num_c"]), np.asarray(occ["den_c"]))
                    if occ is not None else np.full(M, np.nan))
    ratio_amt_in = (_ratio(np.asarray(amt["num_c"]), np.asarray(amt["den_c"]))
                    if amt is not None else np.full(M, np.nan))
    ss_p = _dimension_from_ratio(ratio_p)
    ratio_t_in = _ratio(np.asarray(temp["num_c"]), np.asarray(temp["den_c"])) \
        if temp is not None else np.full(M, np.nan)
    ss_t_in = _dimension_from_ratio(ratio_t_in)
    ratio_p_in = _precip_ratio(occ, amt, cfg, in_range=True)
    ss_p_in = _dimension_from_ratio(ratio_p_in)
    C = _composite(ss_t, ss_p, cfg.alpha)
    C_in = _composite(ss_t_in, ss_p_in, cfg.alpha)
    cov_t = np.asarray(temp["coverage"]) if temp is not None else np.zeros(M)
    cov_p = (np.asarray(occ["coverage"]) if occ is not None
             else np.asarray(amt["coverage"]) if amt is not None
             else np.zeros(M))
    cov = 0.5 * (cov_t + cov_p)
    temp_ok = temp is not None
    precip_ok = (occ is not None) or (amt is not None)
    basis = np.where(
        temp_ok & precip_ok & np.isfinite(ss_t) & np.isfinite(ss_p), "both",
        np.where(temp_ok & np.isfinite(ss_t), "temp_only",
                 np.where(precip_ok & np.isfinite(ss_p), "precip_only", "none")))
    qualified = (
        (basis == "both")
        & (cov_t >= cfg.min_coverage)
        & (cov_p >= cfg.min_coverage)
        & (events >= float(cfg.min_events))
        & np.isfinite(C)
    )
    return {
        "ss_t": ss_t, "ss_p": ss_p,
        "t": _score_from_ss(ss_t), "p": _score_from_ss(ss_p),
        "c": C,
        "ss_t_in": ss_t_in, "ss_p_in": ss_p_in,
        "t_in": _score_from_ss(ss_t_in), "p_in": _score_from_ss(ss_p_in),
        "c_in": C_in,
        "coverage": cov, "coverage_t": cov_t, "coverage_p": cov_p,
        "events": np.asarray(events, dtype=float),
        "basis": basis, "qualified": qualified,
        "ratio_t": ratio_t, "ratio_p": ratio_p,
        "ratio_occ": ratio_occ, "ratio_amt": ratio_amt,
        "ratio_occ_in": ratio_occ_in, "ratio_amt_in": ratio_amt_in,
        "ratio_t_in": ratio_t_in, "ratio_p_in": ratio_p_in,
    }


def _per_lead_arrays(temp: dict | None, occ: dict | None, amt: dict | None,
                     cfg: V9Config) -> dict[str, np.ndarray]:
    """逐天桶的 (m, L) 分子/分母与 SS。"""
    L = None
    if temp is not None:
        L = temp["num_l"].shape[1]
        num_t, den_t = temp["num_l"], temp["den_l"]
    else:
        num_t = den_t = None
    if occ is not None:
        L = occ["num_l"].shape[1]
        num_o, den_o = occ["num_l"], occ["den_l"]
    else:
        num_o = den_o = None
    if amt is not None:
        L = amt["num_l"].shape[1]
        num_a, den_a = amt["num_l"], amt["den_l"]
    else:
        num_a = den_a = None
    if L is None:
        return {}
    shape = (num_t.shape[0], L) if num_t is not None else (num_o.shape[0], L)
    ss_t = np.full(shape, np.nan)
    ss_p = np.full(shape, np.nan)
    if num_t is not None:
        assert temp is not None
        ss_t = _dimension_from_ratio(_ratio(num_t, den_t))
        ss_t = np.where(np.asarray(temp["covered_l"], dtype=bool), ss_t, np.nan)
    if num_o is not None or num_a is not None:
        ro = _ratio(num_o, den_o) if num_o is not None else None
        ra = _ratio(num_a, den_a) if num_a is not None else None
        if ro is not None and ra is not None:
            wo = cfg.occ_weight * np.isfinite(ro)
            wa = cfg.amt_weight * np.isfinite(ra)
            wsum = wo + wa
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = np.where(
                    wsum > 0,
                    (wo * np.where(np.isfinite(ro), ro, 0.0)
                     + wa * np.where(np.isfinite(ra), ra, 0.0)) / wsum,
                    np.nan)
            ss_p = _dimension_from_ratio(ratio)
        elif ro is not None:
            ss_p = _dimension_from_ratio(ro)
        elif ra is not None:
            ss_p = _dimension_from_ratio(ra)
        cov_p = (np.asarray(occ["covered_l"], dtype=bool)
                 if occ is not None else np.zeros_like(ss_p, dtype=bool))
        if amt is not None:
            cov_p = cov_p | np.asarray(amt["covered_l"], dtype=bool)
        ss_p = np.where(cov_p, ss_p, np.nan)
    cov_t = (np.asarray(temp["covered_l"], dtype=bool) if temp is not None
             else np.zeros_like(ss_t, dtype=bool))
    cov_p = np.zeros_like(ss_t, dtype=bool)
    if occ is not None:
        cov_p |= np.asarray(occ["covered_l"], dtype=bool)
    if amt is not None:
        cov_p |= np.asarray(amt["covered_l"], dtype=bool)
    return {
        "ss_t": ss_t, "ss_p": ss_p,
        "t": _score_from_ss(ss_t), "p": _score_from_ss(ss_p),
        "c": _composite(ss_t, ss_p, cfg.alpha),
        "qualified_lead": cov_t & cov_p,
    }


def _bootstrap_board_safe(temp: dict | None, occ: dict | None, amt: dict | None,
                          point: dict, cfg: V9Config, models: list[str],
                          idx: np.ndarray) -> dict[str, dict]:
    """与 `_bootstrap_board` 相同，但把缺失组件的形状对齐到块数。"""
    M = len(models)
    K = idx.shape[1]
    num_t = den_t = None
    if temp is not None:
        num_t, den_t = _bootstrap_ratios(temp["num_k"], temp["den_k"], idx)
        ss_t_b = _dimension_from_ratio(_ratio(num_t, den_t))
    else:
        ss_t_b = np.full((idx.shape[0], M), np.nan)
    if occ is None and amt is None:
        ss_p_b = np.full((idx.shape[0], M), np.nan)
    else:
        num_o = den_o = np.zeros((M, K))
        num_a = den_a = np.zeros((M, K))
        if occ is not None:
            num_o, den_o = occ["num_k"], occ["den_k"]
        if amt is not None:
            num_a, den_a = amt["num_k"], amt["den_k"]
        ss_p_b = _dimension_from_ratio(
            _bootstrap_precip(num_o, den_o, num_a, den_a, idx, cfg))
    c_b = _composite(ss_t_b, ss_p_b, cfg.alpha)
    return _summarize_v9(c_b, np.asarray(point["c"]),
                         np.asarray(point["qualified"]), models)


def _bootstrap_per_lead(temp: dict | None, occ: dict | None, amt: dict | None,
                        point: dict, cfg: V9Config, models: list[str],
                        idx: np.ndarray) -> dict[str, dict]:
    """逐天桶的 bootstrap（每个 lead 单独重采样块）。"""
    M = len(models)
    K = idx.shape[1]
    L = None
    for agg in (temp, occ, amt):
        if agg is not None:
            L = agg["num_l"].shape[1]
            break
    if L is None:
        return {}
    out: dict[str, dict] = {}
    for li in range(L):
        if temp is not None:
            num_t, den_t = _bootstrap_ratios(
                temp["num_kl"][:, :, li], temp["den_kl"][:, :, li], idx)
            ss_t_b = _dimension_from_ratio(_ratio(num_t, den_t))
        else:
            ss_t_b = np.full((idx.shape[0], M), np.nan)
        num_o = den_o = np.zeros((M, K))
        num_a = den_a = np.zeros((M, K))
        if occ is not None:
            num_o = occ["num_kl"][:, :, li]
            den_o = occ["den_kl"][:, :, li]
        if amt is not None:
            num_a = amt["num_kl"][:, :, li]
            den_a = amt["den_kl"][:, :, li]
        ss_p_b = _dimension_from_ratio(
            _bootstrap_precip(num_o, den_o, num_a, den_a, idx, cfg))
        c_b = _composite(ss_t_b, ss_p_b, cfg.alpha)
        out[str(li + 1)] = _summarize_v9(
            c_b, np.asarray(point["c"][:, li]),
            np.asarray(point["qualified_lead"][:, li]) if "qualified_lead" in point
            else np.asarray(point["qualified"]), models)
    return out


def _build_trend(lead_boards: dict[str, dict], models: list[str],
                 hourly_leads: int, daily_leads: int) -> dict:
    """把逐天桶分数整理成报告 §02 的 trend 结构（与旧 `_score_trend` 同形）。"""
    trend: dict = {}
    for track, leads in (("hourly", hourly_leads), ("daily", daily_leads)):
        block: dict = {"overall": {m: {} for m in models},
                       "temp": {m: {} for m in models},
                       "precip": {m: {} for m in models}}
        for d in range(1, leads + 1):
            key = f"{track}:{d}d"
            board = lead_boards.get(key) or {}
            for m in models:
                s = board.get(m) or {}
                block["overall"][m][f"{d}d"] = _clip(s.get("score"))
                block["temp"][m][f"{d}d"] = _clip(s.get("temp_score"))
                block["precip"][m][f"{d}d"] = _clip(s.get("precip_score"))
        trend[track] = block
    block_all: dict = {"overall": {m: {} for m in models},
                       "temp": {m: {} for m in models},
                       "precip": {m: {} for m in models}}
    for d in range(1, min(hourly_leads, daily_leads) + 1):
        board = lead_boards.get(f"all:{d}d") or {}
        for m in models:
            s = board.get(m) or {}
            block_all["overall"][m][f"{d}d"] = _clip(s.get("score"))
            block_all["temp"][m][f"{d}d"] = _clip(s.get("temp_score"))
            block_all["precip"][m][f"{d}d"] = _clip(s.get("precip_score"))
    trend["all"] = block_all
    return trend


def _clip(v: Any) -> float | None:
    x = _f(v)
    if x is None:
        return None
    return round(max(0.0, min(100.0, x)), 2)


def score_panel(panel: dict, models: list[str], hourly_leads: int,
                daily_leads: int, cfg: V9Config | None = None) -> dict:
    """对整张分块面板算 skill-v9 全部榜与诊断。

    返回：
      boards:      {"hourly"/"daily"/"all": {model: {...}}}
      lead_boards: {"hourly:1d" ..., "all:16d": {model: {...}}}
      trend:       §02 同形趋势
      meta:        口径/权重/证据摘要
    """
    cfg = cfg or V9Config()
    blocks = panel.get("blocks") or []
    K = len(blocks)
    H, D = int(hourly_leads), int(daily_leads)
    hourly = extract_track(panel, models, "hourly", H, cfg)
    daily = extract_track(panel, models, "daily", D, cfg)

    def _cell_weights(leads: int) -> np.ndarray:
        return _track_weights(cfg, K, leads, blocks)

    w_h = _cell_weights(H)
    w_d = _cell_weights(D)
    agg_h = {
        "temp": aggregate_component(hourly["temp_loss"], hourly["temp_ref"],
                                    hourly["temp_ok"], w_h),
        "occ": aggregate_component(hourly["occ_loss"], hourly["occ_ref"],
                                   hourly["occ_ok"], w_h),
        "amt": aggregate_component(hourly["amt_loss"], hourly["amt_ref"],
                                   hourly["amt_ok"], w_h),
    }
    agg_d = {
        "temp": aggregate_component(daily["temp_loss"], daily["temp_ref"],
                                    daily["temp_ok"], w_d),
        "occ": aggregate_component(daily["occ_loss"], daily["occ_ref"],
                                   daily["occ_ok"], w_d),
        "amt": aggregate_component(daily["amt_loss"], daily["amt_ref"],
                                   daily["amt_ok"], w_d),
    }
    wh, wd = 1.0, float(cfg.daily_track_weight)
    agg_all = {
        "temp": combine_tracks(agg_h["temp"], agg_d["temp"], wh, wd),
        "occ": combine_tracks(agg_h["occ"], agg_d["occ"], wh, wd),
        "amt": combine_tracks(agg_h["amt"], agg_d["amt"], wh, wd),
    }
    events_h = hourly["events"].sum(axis=(1, 2))
    events_d = daily["events"].sum(axis=(1, 2))
    events_all = events_h + events_d

    def _point(aggs: dict, events: np.ndarray) -> dict:
        return _board_scores(aggs["temp"], aggs["occ"], aggs["amt"], cfg,
                             models, events)

    pts = {
        "hourly": _point(agg_h, events_h),
        "daily": _point(agg_d, events_d),
        "all": _point(agg_all, events_all),
    }
    # 逐天桶
    lead_pts = {
        "hourly": _per_lead_arrays(agg_h["temp"], agg_h["occ"], agg_h["amt"], cfg),
        "daily": _per_lead_arrays(agg_d["temp"], agg_d["occ"], agg_d["amt"], cfg),
        "all": _per_lead_arrays(agg_all["temp"], agg_all["occ"], agg_all["amt"], cfg),
    }
    idx = _bootstrap_indices(K, cfg.bootstrap_runs, cfg.seed)
    boots = {
        "hourly": _bootstrap_board_safe(agg_h["temp"], agg_h["occ"], agg_h["amt"],
                                        pts["hourly"], cfg, models, idx),
        "daily": _bootstrap_board_safe(agg_d["temp"], agg_d["occ"], agg_d["amt"],
                                       pts["daily"], cfg, models, idx),
        "all": _bootstrap_board_safe(agg_all["temp"], agg_all["occ"], agg_all["amt"],
                                     pts["all"], cfg, models, idx),
    }
    lead_boots = {
        "hourly": _bootstrap_per_lead(agg_h["temp"], agg_h["occ"], agg_h["amt"],
                                      {**lead_pts["hourly"],
                                       "qualified": pts["hourly"]["qualified"]},
                                      cfg, models, idx),
        "daily": _bootstrap_per_lead(agg_d["temp"], agg_d["occ"], agg_d["amt"],
                                     {**lead_pts["daily"],
                                      "qualified": pts["daily"]["qualified"]},
                                     cfg, models, idx),
        "all": _bootstrap_per_lead(agg_all["temp"], agg_all["occ"], agg_all["amt"],
                                   {**lead_pts["all"],
                                    "qualified": pts["all"]["qualified"]},
                                   cfg, models, idx),
    }

    def _row_set(track: str, leads: int) -> dict[str, dict]:
        pt = pts[track]
        bt = boots[track]
        rows: dict[str, dict] = {}
        for mi, m in enumerate(models):
            b = bt.get(m) or {}
            c = _f(pt["c"][mi])
            rows[m] = {
                "score": None if c is None or not bool(pt["qualified"][mi]) else c,
                "score_raw": c,
                "temp_score": _f(pt["t"][mi]),
                "precip_score": _f(pt["p"][mi]),
                "temp_score_raw": _f(pt["t"][mi]),
                "precip_score_raw": _f(pt["p"][mi]),
                "ss_t": _f(pt["ss_t"][mi]),
                "ss_p": _f(pt["ss_p"][mi]),
                "loss_ratio_t": _f(pt["ratio_t"][mi]),
                "loss_ratio_p": _f(pt["ratio_p"][mi]),
                "loss_ratio_occ": _f(pt["ratio_occ"][mi]),
                "loss_ratio_amt": _f(pt["ratio_amt"][mi]),
                "loss_ratio_occ_in": _f(pt["ratio_occ_in"][mi]),
                "loss_ratio_amt_in": _f(pt["ratio_amt_in"][mi]),
                "in_range_score": _f(pt["c_in"][mi]),
                "in_range_temp_score": _f(pt["t_in"][mi]),
                "in_range_precip_score": _f(pt["p_in"][mi]),
                "coverage": round(float(pt["coverage"][mi]), 4),
                "coverage_temp": round(float(pt["coverage_t"][mi]), 4),
                "coverage_precip": round(float(pt["coverage_p"][mi]), 4),
                "events": float(pt["events"][mi]),
                "basis": str(pt["basis"][mi]),
                "qualified": bool(pt["qualified"][mi]),
                "ci90": b.get("ci90"),
                "champion_pct": b.get("champion_pct"),
                "sig_vs_top": b.get("sig_vs_top"),
                "sig_vs_top_raw": b.get("sig_vs_top_raw"),
                "p_vs_top": b.get("p_vs_top"),
                "bootstrap_center_delta": b.get("bootstrap_center_delta"),
                "gap_to_perfect": (None if c is None else round(100.0 - c, 3)),
            }
        return rows

    boards = {
        "hourly": _row_set("hourly", H),
        "daily": _row_set("daily", D),
        "all": _row_set("all", max(H, D)),
    }
    lead_boards: dict[str, dict[str, dict]] = {}
    for track, leads in (("hourly", H), ("daily", D), ("all", max(H, D))):
        lp = lead_pts[track]
        lb = lead_boots[track]
        for li in range(leads):
            key = f"{track}:{li + 1}d"
            rows: dict[str, dict] = {}
            for mi, m in enumerate(models):
                c = _f(lp["c"][mi, li])
                temp_v = _f(lp["t"][mi, li])
                precip_v = _f(lp["p"][mi, li])
                # 逐天桶也要求两维有证据；单维只发布单维分。
                basis = ("both" if (temp_v is not None and precip_v is not None)
                         else "temp_only" if temp_v is not None
                         else "precip_only" if precip_v is not None else "none")
                qualified = bool(basis == "both" and c is not None
                                 and bool(lp["qualified_lead"][mi, li]))
                b = (lb.get(str(li + 1)) or {}).get(m) or {}
                rows[m] = {
                    "score": c if qualified else None,
                    "score_raw": c,
                    "temp_score": temp_v,
                    "precip_score": precip_v,
                    "temp_score_raw": temp_v,
                    "precip_score_raw": precip_v,
                    "ss_t": _f(lp["ss_t"][mi, li]),
                    "ss_p": _f(lp["ss_p"][mi, li]),
                    "in_range_score": c,
                    "coverage": round(float(temp_v is not None
                                             and precip_v is not None), 4),
                    "basis": basis,
                    "qualified": qualified,
                    "ci90": b.get("ci90"),
                    "champion_pct": b.get("champion_pct"),
                    "sig_vs_top": b.get("sig_vs_top"),
                    "p_vs_top": b.get("p_vs_top"),
                    "bootstrap_center_delta": b.get("bootstrap_center_delta"),
                    "gap_to_perfect": (None if c is None else round(100.0 - c, 3)),
                }
            lead_boards[key] = rows
    trend = _build_trend(lead_boards, models, H, D)
    # 宏观 α 敏感性：同一批损失、只换价值权重；回答“冠军对口味有多敏感”。
    alpha_rows: list[dict] = []
    for a in (0.3, 0.5, 0.7):
        row: dict[str, float | None] = {}
        for m in models:
            s = boards["all"].get(m) or {}
            st, sp = s.get("ss_t"), s.get("ss_p")
            if st is None or sp is None:
                row[m] = None
            else:
                row[m] = 50.0 + 50.0 * (a * st + (1.0 - a) * sp)
        alpha_rows.append({"alpha": a, "scores": row})
    meta = {
        "scheme": SCHEME_VERSION,
        "alpha": float(cfg.alpha),
        "lead_weights": [[int(lo), int(hi), float(w)]
                         for lo, hi, w in cfg.lead_weights],
        "daily_track_weight": float(cfg.daily_track_weight),
        "hourly_thresholds": list(cfg.hourly_thresholds),
        "hourly_threshold_weights": list(cfg.hourly_threshold_weights),
        "daily_thresholds": list(cfg.daily_thresholds),
        "daily_threshold_weights": list(cfg.daily_threshold_weights),
        "precip_occ_weight": float(cfg.occ_weight),
        "precip_amt_weight": float(cfg.amt_weight),
        "min_coverage": float(cfg.min_coverage),
        "min_events": int(cfg.min_events),
        "min_sample": int(cfg.min_sample),
        "bootstrap_runs": int(cfg.bootstrap_runs),
        "n_blocks": int(K),
        "definition": (
            "SS_T = 1 − Σw·MSE / Σw·MSE_ref；"
            "SS_P = 1 − [w_occ·Σw·Brier/Σw·Brier_ref + "
            "w_amt·Σw·MAE_amt/Σw·MAE_ref]；"
            "C = 50 + 50·(α·SS_T + (1−α)·SS_P)。"
            "100=完美，50=打平朴素参照，<50=不如参照。"),
        "alpha_sensitivity": alpha_rows,
    }
    return {
        "boards": boards,
        "lead_boards": lead_boards,
        "trend": trend,
        "meta": meta,
        "point_scores": {k: np.array([boards[k][m]["score_raw"]
                                      for m in models], dtype=float)
                         for k in boards},
    }
