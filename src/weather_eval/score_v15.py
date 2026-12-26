"""skill-v15：全谱降水 + 时间连续性 + 观测定义固定考卷的单一综合分。

设计原则（三份第一性原理调研的收敛结论）：

* **一个榜、一个分**：``Q = α·Q_T + (1−α)·Q_P``，50 = 打平无技巧参照、100 = 完美；
  没有 service_score / 收缩分 / 下界分 / 多种分数并列。
* **降水全谱**：废除 1 mm 硬门，0.1 mm 以上的所有样本进入评分；晴雨判别采用
  成本-损失价值分 ``V_k = (H' − κ'F') / N_obs``（κ'=1/3），带对称软时间容差；
  雨量采用湿域（O≥0.1mm）对数 L1 技能（相对"永远报干"，与空报/漏报分开计）。
  0 = 永远报干，1 = 完美。
* **时间连续性**：软计数 ``H'/F'`` 由衰减核 ``k(δ)=0.5^|δ|`` 构造（小时 |δ|≤3，
  日 ±1 天）；错位 1 小时得到部分命中，拉长预报时段会按 ``1−j(s)`` 计入空报。
* **同一份考卷、观测定义、池无关**：考卷由观测/冻结设计队列覆盖的
  ``(块, 时效, 分量/阈值)`` 格子定义，权重是冻结的价值参数（分量/阈值/时效/
  块长）；源缺失的格子按"打平参照（SS=0）"计入，短覆盖源不能靠少答题占便宜；
  增删任何非设计源不改变幸存者分数。覆盖不足（<60%）只列分数、不排名。
* **观测侧参照**：温度 = 起报时刻可得的诚实因果参照（逐块 × 时效计算，扣除天气
  难度）；降水 = 永远报干 / 0 值基线。参照只读观测，不拟合任何预报源成绩。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .precip_v15 import (DAILY_IMPACT, DAILY_THRESHOLDS, EVIDENCE_REF_EVENTS,
                         HOURLY_IMPACT, HOURLY_THRESHOLDS, KAPPA_FA, thr_key)
from .score_v14 import _publish_bootstrap

SCHEME_VERSION = "skill-v15"
TEMP_TARGETS: tuple[str, ...] = ("t_hourly", "t_max", "t_min")
PRECIP_TRACKS: tuple[str, ...] = ("p_hourly", "p_daily")

DEFAULT_DESIGN_MODELS: tuple[str, ...] = (
    "ecmwf_ifs", "ecmwf_ifs025", "ecmwf_aifs025_single",
    "ncep_gfs_global", "ncep_aigfs025", "best_match", "jma_gsm",
    "caiyun_v2_6", "qweather_v1", "tj_km_fusion", "tj_t2",
    "tj_t2_early", "tj_t1", "tj_t1h_ai", "fuxi_c88", "accuweather_v1",
)


@dataclass(frozen=True)
class V15Config:
    """冻结的价值参数（改任一项即口径变更，须升版）。"""

    alpha: float = 0.5
    beta_occ: float = 0.7
    track_weight_hourly: float = 0.5
    track_weight_daily: float = 0.5
    temp_target_weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    lead_half_life_days: float = 3.5
    full_leads: int = 16

    hourly_thresholds: tuple[float, ...] = HOURLY_THRESHOLDS
    daily_thresholds: tuple[float, ...] = DAILY_THRESHOLDS
    hourly_impact: tuple[float, ...] = HOURLY_IMPACT
    daily_impact: tuple[float, ...] = DAILY_IMPACT
    kappa_fa: float = KAPPA_FA
    evidence_ref_events: float = EVIDENCE_REF_EVENTS

    temp_w_rmse: float = 0.65
    temp_w_mae: float = 0.35
    loss_ratio_cap: float = 5.0

    min_sample: int = 5
    min_rank_blocks: int = 3
    min_coverage_rank: float = 0.60
    min_rain_blocks: int = 3
    bootstrap_runs: int = 400
    seed: int = 20261226
    ci_level: float = 0.90
    tie_min_gap: float = 0.0
    top_k: tuple[int, ...] = (1, 5, 10)

    def thresholds(self, track: str) -> tuple[float, ...]:
        return self.hourly_thresholds if track == "hourly" else self.daily_thresholds

    def impact(self, track: str) -> np.ndarray:
        v = self.hourly_impact if track == "hourly" else self.daily_impact
        return np.asarray(v, dtype=float)

    def lead_weights(self, leads: int) -> np.ndarray:
        idx = np.arange(1, int(leads) + 1, dtype=float)
        w = np.power(0.5, (idx - 1.0) / max(float(self.lead_half_life_days), 1e-9))
        return w / w.sum() if w.sum() > 0 else w

    def track_weights(self) -> tuple[float, float]:
        a = max(0.0, float(self.track_weight_hourly))
        b = max(0.0, float(self.track_weight_daily))
        s = a + b
        return (a / s, b / s) if s > 0 else (0.5, 0.5)


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _map_ss(ss: float) -> float:
    """技能削减率 SS → 0–100：50=打平参照、100=完美、负半轴 C¹ 光滑压向 0。"""
    if not math.isfinite(ss):
        return float("nan")
    if ss >= 0.0:
        return 50.0 + 50.0 * min(float(ss), 1.0)
    return 50.0 * math.exp(max(float(ss), -20.0))


def _temp_skill(rmse: float | None, mae: float | None,
                ref_rmse: float | None, ref_mae: float | None,
                cfg: V15Config) -> float | None:
    """温度损失削减率：1 − (RMSE/ref_RMSE)^wr · (MAE/ref_MAE)^wm。"""
    if rmse is None or ref_rmse is None or ref_rmse <= 0 or rmse < 0:
        return None
    if rmse <= 1e-12 and (mae is None or mae <= 1e-12):
        return 1.0
    wr = max(0.0, float(cfg.temp_w_rmse))
    wm = max(0.0, float(cfg.temp_w_mae))
    floor = 1e-9
    rr = max(float(rmse), floor) / max(float(ref_rmse), floor)
    if (mae is not None and ref_mae is not None and ref_mae > 0
            and mae >= 0 and wm > 0):
        rm = max(float(mae), floor) / max(float(ref_mae), floor)
        exponent = (wr * math.log(rr) + wm * math.log(rm)) / max(wr + wm, 1e-12)
    else:
        exponent = math.log(rr)
    if exponent < -50:
        return 1.0
    if exponent > 50:
        exponent = 50.0
    return float(np.clip(1.0 - math.exp(exponent), -5.0, 1.0))


def _ref_row(table: Any, lead_idx: int) -> dict[str, float | None]:
    if not table:
        return {}
    if isinstance(table, Mapping):
        item = table.get(lead_idx + 1, table.get(str(lead_idx + 1)))
    elif isinstance(table, (list, tuple)) and 0 <= lead_idx < len(table):
        item = table[lead_idx]
    else:
        item = None
    if isinstance(item, Mapping):
        return {"rmse": _f(item.get("rmse")), "mae": _f(item.get("mae"))}
    return {}


def _block_days(panel: dict) -> np.ndarray:
    return np.array([max(1.0, float(b.get("days") or 7)) / 7.0
                     for b in (panel.get("blocks") or [])], dtype=float)


def _read_temp_cells(panel: dict, models: list[str], track: str,
                     part: str | None, L: int, min_sample: int
                     ) -> dict[str, np.ndarray]:
    blocks = panel.get("blocks") or []
    K, M = len(blocks), len(models)
    rmse = np.full((M, K, L), np.nan)
    mae = np.full((M, K, L), np.nan)
    ok = np.zeros((M, K, L), dtype=bool)
    cells_by_block = panel.get("cells") or {}
    for ki, b in enumerate(blocks):
        per_track = (cells_by_block.get(b.get("key")) or {}).get(track) or {}
        for mi, m in enumerate(models):
            for li in range(1, L + 1):
                cell = (per_track.get(m) or {}).get(str(li))
                if not cell:
                    continue
                t = cell.get("t") or {}
                if track == "daily":
                    t = (t.get(part or "max")) or {}
                n = _f(t.get("n"))
                r = _f(t.get("rmse"))
                if n is None or r is None or n < min_sample:
                    continue
                ma = _f(t.get("mae"))
                rmse[mi, ki, li - 1] = r
                if ma is not None:
                    mae[mi, ki, li - 1] = ma
                ok[mi, ki, li - 1] = True
    return {"rmse": rmse, "mae": mae, "ok": ok}


def _read_precip_cells(panel: dict, models: list[str], track: str,
                       L: int, cfg: V15Config, min_sample: int
                       ) -> dict[str, Any]:
    blocks = panel.get("blocks") or []
    K, M = len(blocks), len(models)
    thrs = cfg.thresholds(track)
    T = len(thrs)
    H = np.zeros((M, K, L, T))
    F = np.zeros((M, K, L, T))
    N = np.zeros((M, K, L, T))
    SH = np.zeros((M, K, L, T))
    SF = np.zeros((M, K, L, T))
    ok = np.zeros((M, K, L), dtype=bool)
    amt_err = np.zeros((M, K, L))
    amt_ref = np.zeros((M, K, L))
    amt_nwet = np.zeros((M, K, L))
    amt_sum_obs = np.zeros((M, K, L))
    amt_sum_fcst = np.zeros((M, K, L))
    amt_ok = np.zeros((M, K, L), dtype=bool)
    cells_by_block = panel.get("cells") or {}
    for ki, b in enumerate(blocks):
        per_track = (cells_by_block.get(b.get("key")) or {}).get(track) or {}
        for mi, m in enumerate(models):
            for li in range(1, L + 1):
                cell = (per_track.get(m) or {}).get(str(li))
                if not cell:
                    continue
                p = cell.get("p") or {}
                v15 = p.get("v15") or {}
                n = _f(v15.get("n"))
                if n is None:
                    n = _f(p.get("n"))
                if n is None or n < min_sample:
                    continue
                ok[mi, ki, li - 1] = True
                occ = v15.get("occ") or {}
                for ti, thr in enumerate(thrs):
                    vals = occ.get(thr_key(thr))
                    if vals and len(vals) >= 5:
                        H[mi, ki, li - 1, ti] = float(vals[0])
                        F[mi, ki, li - 1, ti] = float(vals[1])
                        N[mi, ki, li - 1, ti] = float(vals[2])
                        SH[mi, ki, li - 1, ti] = float(vals[3])
                        SF[mi, ki, li - 1, ti] = float(vals[4])
                # 雨量分支：湿域（O ≥ 0.1mm）对数误差（总量和仅作诊断保留）
                amt = v15.get("amt")
                if amt and len(amt) >= 5:
                    ae, ar = _f(amt[0]), _f(amt[1])
                    an = _f(amt[2])
                    so, sf = _f(amt[3]), _f(amt[4])
                    if (ae is not None and ar is not None and ar > 0
                            and an is not None and an > 0):
                        amt_err[mi, ki, li - 1] = ae
                        amt_ref[mi, ki, li - 1] = ar
                        amt_nwet[mi, ki, li - 1] = an
                        amt_sum_obs[mi, ki, li - 1] = max(so or 0.0, 0.0)
                        amt_sum_fcst[mi, ki, li - 1] = max(sf or 0.0, 0.0)
                        amt_ok[mi, ki, li - 1] = True
                else:
                    # 兼容旧块缓存（amt 仅 [err, ref, n] 全样本口径）：不使用，
                    # 避免用旧定义混进 v15 的湿域雨量分支。
                    pass
    return {"H": H, "F": F, "N": N, "SH": SH, "SF": SF, "ok": ok,
            "amt_err": amt_err, "amt_ref": amt_ref, "amt_nwet": amt_nwet,
            "amt_sum_obs": amt_sum_obs, "amt_sum_fcst": amt_sum_fcst,
            "amt_ok": amt_ok}


def _empty_row(reason: str = "") -> dict[str, Any]:
    return {
        "score": None,
        "temp_score": None, "precip_score": None,
        "temp_skill": None, "precip_skill": None,
        "ss_t": None, "ss_p": None, "ss_occ": None, "ss_amt": None,
        "precip_occurrence_skill": None, "precip_amount_skill": None,
        "precip_strict_skill": None, "precip_timing_gain": None,
        "coverage": 0.0, "coverage_temp": 0.0, "coverage_precip": 0.0,
        "n_blocks": 0, "tenure_blocks": 0, "first_block": None,
        "horizon_days": 0, "n_temp_targets": 0, "n_precip_targets": 0,
        "qualified": False, "rk": None, "tier": None, "ci90": None,
        "champion_pct": None, "top1_pct": None, "top5_pct": None,
        "top10_pct": None, "rank_lo": None, "rank_hi": None, "tied": False,
        "sig_vs_top": None, "p_vs_top": None, "p_adj_vs_top": None,
        "pairwise": {}, "l_star": None, "gap_to_perfect": None,
        "risk_flags": [], "evidence_note": reason, "evidence_short": "",
        "composite_basis": "none", "temp_basis": "no_evidence",
        "precip_basis": "no_evidence",
    }


def _empty_result(models: list[str], cfg: V15Config, reason: str) -> dict[str, Any]:
    rows = {m: _empty_row(reason) for m in models}
    return {
        "boards": {"all": rows, "hourly": rows, "daily": rows},
        "lead_boards": {},
        "trend": {},
        "meta": {"scheme": SCHEME_VERSION, "alpha": cfg.alpha,
                 "definition": "没有可用目标案例；不发布分数（—），不是 0 或 50。",
                 "empty": True, "reason": reason},
        "point_scores": {name: np.full(len(models), np.nan)
                         for name in ("all", "hourly", "daily")},
        "bootstrap": None,
    }


def score_panel(panel: dict, models: list[str], hourly_leads: int,
                daily_leads: int, cfg: V15Config | None = None, *,
                design_models: Sequence[str] | None = None,
                temp_ref: Mapping[str, Any] | None = None,
                temp_ref_block: Mapping[str, Any] | None = None,
                evidence_counts: Mapping[str, Any] | None = None,
                bootstrap: bool = True) -> dict[str, Any]:
    """计算 skill-v15 单一综合分；输出只含一个排序键 ``score``。"""
    cfg = cfg or V15Config()
    models = list(models)
    blocks = panel.get("blocks") or []
    if not models:
        raise ValueError("models 不能为空")
    if not blocks:
        return _empty_result(models, cfg, "panel 没有 blocks")
    H_leads = int(hourly_leads)
    D_leads = int(daily_leads)
    L = min(int(cfg.full_leads), max(H_leads, D_leads))
    if L <= 0:
        return _empty_result(models, cfg, "没有可用目标案例")
    K = len(blocks)

    present: set[str] = set()
    for b in blocks:
        per = (panel.get("cells") or {}).get(b.get("key")) or {}
        for trk in ("hourly", "daily"):
            present.update((per.get(trk) or {}).keys())
    design_ids = ([m for m in design_models] if design_models is not None
                  else [m for m in DEFAULT_DESIGN_MODELS if m in models])
    design_ids = [m for m in design_ids if m in models or m in present]
    if not design_ids:
        design_ids = [m for m in models if m in present]
    if not design_ids:
        return _empty_result(models, cfg, "没有可用目标案例（设计队列无数据）")
    all_ids = list(models)
    for m in design_ids:
        if m not in all_ids:
            all_ids.append(m)
    all_ids = [m for m in all_ids if m in present]
    if not all_ids:
        return _empty_result(models, cfg, "没有可用目标案例")
    M = len(all_ids)
    design_idx = [all_ids.index(m) for m in design_ids if m in all_ids]
    if not design_idx:
        design_idx = list(range(M))

    bd = _block_days(panel)
    lead_w = cfg.lead_weights(L)

    # ------------------------------------------------------------ 温度维
    temp_raw = {
        "t_hourly": _read_temp_cells(panel, all_ids, "hourly", None, L, cfg.min_sample),
        "t_max": _read_temp_cells(panel, all_ids, "daily", "max", L, cfg.min_sample),
        "t_min": _read_temp_cells(panel, all_ids, "daily", "min", L, cfg.min_sample),
    }
    Dtemp = np.zeros(K)
    Ntemp = np.zeros((M, K))
    CovTemp = np.zeros((M, K))
    n_tcells = np.zeros(M, dtype=int)
    has_temp = bool(temp_ref)
    if has_temp:
        comp_w = dict(zip(TEMP_TARGETS, cfg.temp_target_weights))
        for name in TEMP_TARGETS:
            raw = temp_raw[name]
            for ki in range(K):
                for li in range(1, L + 1):
                    if not raw["ok"][design_idx, ki, li - 1].any():
                        continue
                    ref_row = {}
                    if temp_ref_block and name in temp_ref_block:
                        brows = (temp_ref_block.get(name) or {}).get(ki)
                        if brows:
                            ref_row = _ref_row(brows, li - 1)
                    if not ref_row or ref_row.get("rmse") is None:
                        ref_row = _ref_row((temp_ref or {}).get(name), li - 1)
                    rr, rm = ref_row.get("rmse"), ref_row.get("mae")
                    if rr is None or rr <= 0:
                        continue
                    w = float(comp_w[name]) * float(lead_w[li - 1]) * float(bd[ki])
                    if w <= 0:
                        continue
                    Dtemp[ki] += w
                    for mi in range(M):
                        if not raw["ok"][mi, ki, li - 1]:
                            continue
                        s = _temp_skill(raw["rmse"][mi, ki, li - 1],
                                        raw["mae"][mi, ki, li - 1], rr, rm, cfg)
                        if s is None:
                            continue
                        Ntemp[mi, ki] += w * s
                        CovTemp[mi, ki] += w
                        n_tcells[mi] += 1

    # ------------------------------------------------------------ 降水维
    twh, twd = cfg.track_weights()
    track_weights = {"hourly": twh, "daily": twd}
    pdata: dict[str, dict[str, Any]] = {}
    Docc_m = {}
    Docc_cov = {}
    Nocc = {}
    Nstrict = {}
    Damt_m = {}
    Namt_err = {}
    Namt_obs = {}
    Namt_fcst = {}
    Nref_by_block = {}
    # 覆盖率披露权重（不设排名门槛）：每 (块, 天桶) 唯一格权重
    pref_den = 0.0
    pref_cov = np.zeros(M)
    n_pcells = np.zeros(M, dtype=int)
    for track in ("hourly", "daily"):
        raw = _read_precip_cells(panel, all_ids, track, L, cfg, cfg.min_sample)
        pdata[track] = raw
        T = len(cfg.thresholds(track))
        Docc_m[track] = np.zeros((M, K, T))
        Docc_cov[track] = np.zeros((M, K))
        Nocc[track] = np.zeros((M, K, T))
        Nstrict[track] = np.zeros((M, K, T))
        Damt_m[track] = np.zeros((M, K))
        Namt_err[track] = np.zeros((M, K))
        Namt_obs[track] = np.zeros(K)
        Namt_fcst[track] = np.zeros((M, K))
        Nref_by_block[track] = np.zeros((K, T))
        nref_leads: dict[tuple[int, int], list[float]] = {}
        ok = raw["ok"]
        amt_ok = raw["amt_ok"]
        for ki in range(K):
            for li in range(1, L + 1):
                w_cell = float(track_weights[track]) * float(lead_w[li - 1]) * float(bd[ki])
                if ok[:, ki, li - 1].any():
                    pref_den += w_cell
                    for mi in range(M):
                        if ok[mi, ki, li - 1]:
                            pref_cov[mi] += w_cell
                            n_pcells[mi] += 1
                    # 参照侧优先用冻结设计队列；设计队列无样本时用全部有效样本
                    ref_pool = [d for d in design_idx if ok[d, ki, li - 1]]
                    if not ref_pool:
                        ref_pool = [d for d in range(M) if ok[d, ki, li - 1]]
                    W0 = float(lead_w[li - 1]) * float(bd[ki])
                    for ti, thr in enumerate(cfg.thresholds(track)):
                        nvals = [raw["N"][d, ki, li - 1, ti] for d in ref_pool]
                        pos = [v for v in nvals if v > 0]
                        n_ref = float(np.median(pos)) if pos else 0.0
                        nref_leads.setdefault((ki, ti), []).append(n_ref)
                        for mi in range(M):
                            if not ok[mi, ki, li - 1]:
                                continue
                            Docc_cov[track][mi, ki] += W0
                            Docc_m[track][mi, ki, ti] += W0 * n_ref
                            hv = raw["H"][mi, ki, li - 1, ti]
                            fv = raw["F"][mi, ki, li - 1, ti]
                            sv = raw["SH"][mi, ki, li - 1, ti]
                            sfv = raw["SF"][mi, ki, li - 1, ti]
                            Nocc[track][mi, ki, ti] += W0 * (hv - cfg.kappa_fa * fv)
                            Nstrict[track][mi, ki, ti] += W0 * (sv - cfg.kappa_fa * sfv)
                # 雨量分格：湿域（O ≥ 0.1mm）对数误差相对永远报干；
                # 仅在实际覆盖的格子上平均（不再对缺报格按 0 惩罚）。
                if amt_ok[:, ki, li - 1].any():
                    ref_pool_a = [d for d in design_idx if amt_ok[d, ki, li - 1]]
                    if not ref_pool_a:
                        ref_pool_a = [d for d in range(M) if amt_ok[d, ki, li - 1]]
                    nw_refs, ref_refs, so_refs = [], [], []
                    for d in ref_pool_a:
                        if raw["amt_nwet"][d, ki, li - 1] > 0:
                            nw = raw["amt_nwet"][d, ki, li - 1]
                            rm = raw["amt_ref"][d, ki, li - 1] / nw
                            if rm > 0:
                                nw_refs.append(nw)
                                ref_refs.append(rm)
                                if raw["amt_sum_obs"][d, ki, li - 1] > 0:
                                    so_refs.append(raw["amt_sum_obs"][d, ki, li - 1])
                    if nw_refs and ref_refs and so_refs:
                        nw_ref = float(np.median(nw_refs))
                        ref_mean_cell = float(np.median(ref_refs))
                        so_ref = float(np.median(so_refs))
                        W0 = float(lead_w[li - 1]) * float(bd[ki])
                        Namt_obs[track][ki] += W0 * so_ref
                        for mi in range(M):
                            if (amt_ok[mi, ki, li - 1]
                                    and raw["amt_nwet"][mi, ki, li - 1] > 0):
                                err_mean = (raw["amt_err"][mi, ki, li - 1]
                                            / raw["amt_nwet"][mi, ki, li - 1])
                                Damt_m[track][mi, ki] += W0 * nw_ref * ref_mean_cell
                                Namt_err[track][mi, ki] += W0 * nw_ref * err_mean
                                Namt_fcst[track][mi, ki] += (
                                    W0 * raw["amt_sum_fcst"][mi, ki, li - 1])
        for (ki, ti), vals in nref_leads.items():
            if vals:
                Nref_by_block[track][ki, ti] = max(vals)

    # 证据计数（源无关）：窗口内独立观测事件数
    ev_counts = {}
    for track in ("hourly", "daily"):
        thrs = cfg.thresholds(track)
        src = (evidence_counts or {}).get(track) if evidence_counts else None
        arr = np.zeros(len(thrs))
        for ti, thr in enumerate(thrs):
            if src is not None:
                e = _f(src.get(thr, src.get(str(thr), src.get(thr_key(thr)))))
                if e is not None:
                    arr[ti] = max(0.0, e)
                    continue
            # 回退：按块取各时效最大观测事件数再求和
            arr[ti] = float(Nref_by_block[track][:, ti].sum())
        ev_counts[track] = arr
    # 阈值权重 ω_k = impact_k · min(1, E_k/E_ref)
    thr_weights = {}
    for track in ("hourly", "daily"):
        thrs = cfg.thresholds(track)
        imp = cfg.impact(track)
        if len(imp) != len(thrs):
            imp = np.ones(len(thrs), dtype=float)
        if imp.sum() > 0:
            imp = imp / imp.sum()
        ev = ev_counts[track]
        w = imp * np.minimum(1.0, ev / max(float(cfg.evidence_ref_events), 1e-9))
        w = np.where(ev > 0, w, 0.0)
        if w.sum() > 0:
            w = w / w.sum()
        thr_weights[track] = w

    # ------------------------------------------------------------ 块级聚合函数
    def _scores_from_block_weights(cw: np.ndarray) -> dict[str, Any]:
        """给定各块重抽样计数 ``cw``（点估计为全 1），返回各源原始 SS / Q。

        聚合只在**各源实际覆盖的格子**上加权平均（不再用固定考卷把缺报格按 0
        计）。覆盖量作为单独披露列，不再作为排名门槛。
        """
        # 温度：仅在实际覆盖格上平均
        den_tm = CovTemp @ cw
        ss_t = np.where(den_tm > 1e-12,
                        (Ntemp @ cw) / np.where(den_tm > 1e-12, den_tm, 1.0),
                        np.nan)
        # 降水
        occ_tracks: dict[str, np.ndarray] = {}
        strict_tracks: dict[str, np.ndarray] = {}
        amt_tracks: dict[str, np.ndarray] = {}
        for track in ("hourly", "daily"):
            num_t = np.tensordot(Nocc[track], cw, axes=([1], [0]))  # (M,T)
            den_tm = np.tensordot(Docc_m[track], cw, axes=([1], [0]))  # (M,T)
            cov_m = Docc_cov[track] @ cw                              # (M,)
            V = np.zeros((M, num_t.shape[1]))
            good = den_tm > 1e-12
            V[good] = np.clip(num_t[good] / den_tm[good], -1.0, 1.0)
            # 覆盖了干格且空报（分母为 0、分子为负）：按 -1 严惩
            neg_dry = (~good) & (num_t < -1e-9)
            V[neg_dry] = -1.0
            has_cov = cov_m > 1e-12
            V[~has_cov] = np.nan
            w = thr_weights[track]
            mask = np.isfinite(V) & (w > 0)[None, :]
            wsum = np.where(mask, w[None, :], 0.0).sum(axis=1)
            if (wsum > 0).any():
                occ_tracks[track] = np.where(
                    wsum > 0,
                    np.where(mask, V * w[None, :], 0.0).sum(axis=1)
                    / np.where(wsum > 0, wsum, 1.0),
                    np.nan)
            num_s = np.tensordot(Nstrict[track], cw, axes=([1], [0]))
            Vs = np.zeros((M, num_s.shape[1]))
            Vs[good] = np.clip(num_s[good] / den_tm[good], -1.0, 1.0)
            neg_dry_s = (~good) & (num_s < -1e-9)
            Vs[neg_dry_s] = -1.0
            Vs[~has_cov] = np.nan
            mask_s = np.isfinite(Vs) & (w > 0)[None, :]
            wsum_s = np.where(mask_s, w[None, :], 0.0).sum(axis=1)
            if (wsum_s > 0).any():
                strict_tracks[track] = np.where(
                    wsum_s > 0,
                    np.where(mask_s, Vs * w[None, :], 0.0).sum(axis=1)
                    / np.where(wsum_s > 0, wsum_s, 1.0),
                    np.nan)
            den_am = Damt_m[track] @ cw                               # (M,)
            ok_am = den_am > 1e-12
            if ok_am.any():
                err_ratio = np.clip((Namt_err[track] @ cw)
                                    / np.where(ok_am, den_am, 1.0), -2.0, 2.0)
                amt_tracks[track] = np.where(
                    ok_am, np.clip(1.0 - err_ratio, -2.5, 1.5), np.nan)

        def _combine_tracks(parts: dict[str, np.ndarray]) -> np.ndarray:
            if not parts:
                return np.full(M, np.nan)
            keys = list(parts)
            vals = np.vstack([parts[k] for k in keys])          # (nt, M)
            ws = np.array([track_weights[k] for k in keys])[:, None]
            mask = np.isfinite(vals)
            wsum = np.where(mask, ws, 0.0).sum(axis=0)
            num = np.where(mask, vals * ws, 0.0).sum(axis=0)
            return np.where(wsum > 0, num / np.where(wsum > 0, wsum, 1.0), np.nan)

        ss_occ = _combine_tracks(occ_tracks)
        ss_strict = _combine_tracks(strict_tracks)
        ss_amt = _combine_tracks(amt_tracks)
        if np.isfinite(ss_occ).any() and np.isfinite(ss_amt).any():
            ss_p = cfg.beta_occ * ss_occ + (1.0 - cfg.beta_occ) * ss_amt
        elif np.isfinite(ss_occ).any():
            ss_p = ss_occ
        else:
            ss_p = ss_amt
        q_t = np.array([_map_ss(float(x)) for x in ss_t])
        q_p = np.array([_map_ss(float(x)) for x in ss_p])
        a = float(np.clip(cfg.alpha, 0.0, 1.0))
        both = np.isfinite(q_t) & np.isfinite(q_p)
        q = np.where(both, a * q_t + (1 - a) * q_p,
                     np.where(np.isfinite(q_t), q_t,
                              np.where(np.isfinite(q_p), q_p, np.nan)))
        return {"ss_t": ss_t, "ss_p": ss_p, "ss_occ": ss_occ,
                "ss_amt": ss_amt, "ss_strict": ss_strict,
                "q_t": q_t, "q_p": q_p, "q": q}

    ones = np.ones(K, dtype=float)
    point_res = _scores_from_block_weights(ones)
    q_t = point_res["q_t"]
    q_p = point_res["q_p"]
    q = point_res["q"]

    # 覆盖率 / 有效块 / 起报上限
    cov_t = np.zeros(M)
    if has_temp and float(Dtemp.sum()) > 0:
        cov_t = (CovTemp @ ones) / float(Dtemp.sum())
    cov_p = np.zeros(M)
    if pref_den > 0:
        cov_p = pref_cov / pref_den
    a0 = float(np.clip(cfg.alpha, 0.0, 1.0))
    has_t_arr = np.isfinite(q_t)
    has_p_arr = np.isfinite(q_p)
    num_cov = np.where(has_t_arr, a0 * cov_t, 0.0) + np.where(has_p_arr, (1 - a0) * cov_p, 0.0)
    den_cov = np.where(has_t_arr, a0, 0.0) + np.where(has_p_arr, 1 - a0, 0.0)
    cov = np.where(den_cov > 0, num_cov / np.where(den_cov > 0, den_cov, 1.0), 0.0)

    n_blocks = np.zeros(M, dtype=int)
    first_block: list[int | None] = [None] * M
    horizon = np.zeros(M, dtype=int)
    block_any = np.zeros((M, K), dtype=bool)
    for name in TEMP_TARGETS:
        if not has_temp:
            break
        ok = temp_raw[name]["ok"]
        block_any |= ok.any(axis=2)
        li_any = ok.any(axis=1)
        for mi in range(M):
            if li_any[mi].any():
                horizon[mi] = max(horizon[mi], int(np.flatnonzero(li_any[mi])[-1]) + 1)
    for track in ("hourly", "daily"):
        ok = pdata[track]["ok"]
        block_any |= ok.any(axis=2)
        li_any = ok.any(axis=1)
        for mi in range(M):
            if li_any[mi].any():
                horizon[mi] = max(horizon[mi], int(np.flatnonzero(li_any[mi])[-1]) + 1)
    for mi in range(M):
        n_blocks[mi] = int(block_any[mi].sum())
        if block_any[mi].any():
            first_block[mi] = int(np.flatnonzero(block_any[mi])[0])
    # 有降水证据的块数（观测定义，源无关）
    rain_block_any = np.zeros(K, dtype=bool)
    for track in ("hourly", "daily"):
        for ti in range(Nref_by_block[track].shape[1]):
            rain_block_any |= Nref_by_block[track][:, ti] > 0
    n_rain_blocks = int(rain_block_any.sum())

    # ------------------------------------------------------------ Bootstrap
    if bootstrap and K > 0:
        rng = np.random.default_rng(int(cfg.seed))
        draws = rng.multinomial(K, np.full(K, 1.0 / K),
                                size=max(10, int(cfg.bootstrap_runs)))
        counts = np.vstack([np.ones((1, K), dtype=float), draws.astype(float)])
    else:
        counts = np.ones((1, K), dtype=float)
    B = counts.shape[0]
    q_boot = np.full((B, M), np.nan)
    q_boot[0] = q
    for bi in range(1, B):
        q_boot[bi] = _scores_from_block_weights(counts[bi])["q"]

    # ------------------------------------------------------------ 资格与发布
    # 覆盖只作披露列，不再作为排名门槛（按实际覆盖格聚合，不固定考卷）。
    eligible = (np.isfinite(q) & np.isfinite(q_t) & np.isfinite(q_p)
                & (n_blocks >= int(cfg.min_rank_blocks))
                & (n_rain_blocks >= min(int(cfg.min_rain_blocks), max(1, K))))
    point = q.copy()
    pub = _publish_bootstrap(q_boot, eligible, point, cfg)  # type: ignore[arg-type]

    rows: dict[str, dict[str, Any]] = {}
    for m in models:
        row = _empty_row("")
        if m not in all_ids:
            row["evidence_note"] = "无可用目标案例"
            rows[m] = row
            continue
        ai = all_ids.index(m)
        q_i = float(q[ai]) if np.isfinite(q[ai]) else None
        t_i = float(q_t[ai]) if np.isfinite(q_t[ai]) else None
        p_i = float(q_p[ai]) if np.isfinite(q_p[ai]) else None
        cov_i = float(cov[ai])
        flags: list[str] = []
        if t_i is None:
            flags.append("无温度证据")
        if p_i is None:
            flags.append("无降水证据")
        if n_blocks[ai] < int(cfg.min_rank_blocks):
            flags.append("有效块不足")
        ss_occ_i = point_res["ss_occ"][ai]
        ss_amt_i = point_res["ss_amt"][ai]
        ss_strict_i = point_res["ss_strict"][ai]
        timing_gain = (float(ss_occ_i) - float(ss_strict_i)
                       if np.isfinite(ss_occ_i) and np.isfinite(ss_strict_i) else None)
        basis = ("both" if (t_i is not None and p_i is not None) else
                 "temp_only" if t_i is not None else
                 "precip_only" if p_i is not None else "none")
        note = None
        if not eligible[ai]:
            if basis != "both":
                note = "综合分需要温度与降水两维证据"
            elif n_blocks[ai] < int(cfg.min_rank_blocks):
                note = f"有效块不足（{n_blocks[ai]} < {cfg.min_rank_blocks}）"
            else:
                note = "降水证据块不足"
        row.update({
            "score": round(q_i, 2) if q_i is not None else None,
            "temp_score": round(t_i, 2) if t_i is not None else None,
            "precip_score": round(p_i, 2) if p_i is not None else None,
            "temp_skill": round(t_i, 2) if t_i is not None else None,
            "precip_skill": round(p_i, 2) if p_i is not None else None,
            "ss_t": (round(float(point_res["ss_t"][ai]), 4)
                     if np.isfinite(point_res["ss_t"][ai]) else None),
            "ss_p": (round(float(point_res["ss_p"][ai]), 4)
                     if np.isfinite(point_res["ss_p"][ai]) else None),
            "ss_occ": round(float(ss_occ_i), 4) if np.isfinite(ss_occ_i) else None,
            "ss_amt": round(float(ss_amt_i), 4) if np.isfinite(ss_amt_i) else None,
            "precip_occurrence_skill": (round(float(ss_occ_i) * 100.0, 2)
                                        if np.isfinite(ss_occ_i) else None),
            "precip_amount_skill": (round(float(ss_amt_i) * 100.0, 2)
                                    if np.isfinite(ss_amt_i) else None),
            "precip_timing_skill": (round(float(ss_occ_i) * 100.0, 2)
                                    if np.isfinite(ss_occ_i) else None),
            "precip_strict_skill": (round(float(ss_strict_i) * 100.0, 2)
                                    if np.isfinite(ss_strict_i) else None),
            "precip_timing_gain": (round(timing_gain * 100.0, 2)
                                   if timing_gain is not None else None),
            "coverage": round(cov_i, 4),
            "coverage_temp": round(float(cov_t[ai]), 4),
            "coverage_precip": round(float(cov_p[ai]), 4),
            "gap_to_perfect": round(float(100.0 - q_i), 2) if q_i is not None else None,
            "tier": pub["tier"][ai] if eligible[ai] else None,
            "ci90": pub["ci90"][ai] if eligible[ai] else None,
            "champion_pct": pub["champion_pct"][ai] if eligible[ai] else None,
            "top1_pct": pub["top1_pct"][ai] if eligible[ai] else None,
            "top5_pct": pub["top5_pct"][ai] if eligible[ai] else None,
            "top10_pct": pub["top10_pct"][ai] if eligible[ai] else None,
            "rank_lo": pub["rank_lo"][ai] if eligible[ai] else None,
            "rank_hi": pub["rank_hi"][ai] if eligible[ai] else None,
            "tied": bool(pub["tied"][ai]) if eligible[ai] else False,
            "sig_vs_top": pub["sig_vs_top"][ai] if eligible[ai] else None,
            "p_vs_top": pub["p_vs_top"][ai] if eligible[ai] else None,
            "p_adj_vs_top": pub["p_adj_vs_top"][ai] if eligible[ai] else None,
            "pairwise": pub["pairwise"][ai],
            "l_star": pub["l_star"][ai] if eligible[ai] else None,
            "n_blocks": int(n_blocks[ai]),
            "tenure_blocks": int(n_blocks[ai]),
            "first_block": first_block[ai],
            "horizon_days": int(horizon[ai]),
            "n_temp_targets": int(n_tcells[ai]),
            "n_precip_targets": int(n_pcells[ai]),
            "qualified": bool(eligible[ai]),
            "rk": pub["rk"][ai] if eligible[ai] else None,
            "risk_flags": flags,
            "evidence_note": note,
            "evidence_short": "合格" if eligible[ai] else (note or "观察中"),
            "composite_basis": basis,
            "temp_basis": "measured" if t_i is not None else "no_evidence",
            "precip_basis": "measured" if p_i is not None else "no_evidence",
        })
        rows[m] = row

    meta = _meta(cfg, models, design_ids, K, L, has_temp,
                 ev_counts, thr_weights, point_res, cov, n_blocks,
                 n_rain_blocks, bootstrap)
    return {
        "boards": {"all": rows, "hourly": rows, "daily": rows},
        "lead_boards": {},
        "trend": {},
        "meta": meta,
        "point_scores": {name: np.asarray(point, dtype=float)
                         for name in ("all", "hourly", "daily")},
        "bootstrap": ({"q": q_boot} if bootstrap else None),
    }


def _meta(cfg: V15Config, models: list[str], design_ids: list[str], K: int,
          L: int, has_temp: bool, ev_counts: dict, thr_weights: dict,
          point_res: dict, cov: np.ndarray, n_blocks: np.ndarray,
          n_rain_blocks: int, bootstrap: bool) -> dict[str, Any]:
    return {
        "scheme": SCHEME_VERSION,
        "definition": (
            "Q = α·Q_T + (1−α)·Q_P；Q_d = 50 + 50·SS_d（SS≥0，100=完美）、"
            "50·exp(SS_d)（SS<0，C¹ 光滑压向 0）。50 = 打平无技巧参照"
            "（温度=起报时刻可得的诚实因果参照；降水=永远报干），100 = 完美。"
            "降水全谱（≥0.1mm 全部计入）：0.7×成本-损失晴雨价值分"
            "（κ'=1/3，衰减核 0.5^|δ| 的时间容差，已计入综合分）+0.3×湿域"
            "(≥0.1mm)对数误差技能（相对永远报干；量级与空报/漏报分开计）。"
            "聚合只在各源实际覆盖的格子上加权平均（不设固定考卷、不对缺报格"
            "按 0 惩罚）；覆盖只作披露列、不作排名门槛。全榜只有这一个综合分。"),
        "alpha": cfg.alpha,
        "beta_occ": cfg.beta_occ,
        "track_weights": dict(zip(("hourly", "daily"), cfg.track_weights())),
        "temp_target_weights": list(cfg.temp_target_weights),
        "lead_half_life_days": cfg.lead_half_life_days,
        "full_leads": cfg.full_leads,
        "thresholds": {"hourly": list(cfg.hourly_thresholds),
                       "daily": list(cfg.daily_thresholds)},
        "threshold_impact": {"hourly": list(cfg.hourly_impact),
                             "daily": list(cfg.daily_impact)},
        "kappa_fa": cfg.kappa_fa,
        "evidence_ref_events": cfg.evidence_ref_events,
        "time_tolerance": {
            "hourly_kernel": "0.5^|δ| for |δ|≤3 hours",
            "hourly_max_shift_hours": 3,
            "daily_kernel": "k(0)=1, k(±1 day)=0.5",
            "note": "对称软列联表：实况侧 H' 给部分命中、预报侧 F' 按 1−j(s) 计空报",
        },
        "temp_skill": {"w_rmse": cfg.temp_w_rmse, "w_mae": cfg.temp_w_mae},
        "precip_skill": {
            "amount": "湿域(O≥0.1mm) |ln(1+F)−ln(1+O)| 相对永远报干 E[ln(1+O)]；"
                      "缺报格按 SS=0 计入固定考卷"},
        "coverage_min_rank": 0.0,
        "min_rank_blocks": cfg.min_rank_blocks,
        "min_rain_blocks": cfg.min_rain_blocks,
        "evidence_counts": {
            t: {thr_key(float(thr)): int(round(float(v)))
                for thr, v in zip(cfg.thresholds(t), list(ev_counts.get(t, [])))}
            for t in ("hourly", "daily")},
        "threshold_weight": {t: [round(float(x), 4)
                                 for x in list(thr_weights.get(t, []))]
                             for t in ("hourly", "daily")},
        "dimension_share": _dimension_share(point_res),
        "n_blocks": int(K),
        "design_models": list(design_ids),
        "ci_level": cfg.ci_level,
        "bootstrap_runs": cfg.bootstrap_runs if bootstrap else 0,
        "seed": cfg.seed,
        "anchors_semantics": {
            "100": "所有目标案例完美",
            "50": "打平无技巧参照（温度=诚实因果参照；降水=永远报干）",
            "0": "远差于参照（负半轴光滑压缩到 0，无硬地板）",
        },
    }


def _dimension_share(point_res: dict) -> dict[str, float | None]:
    """披露两维对综合分差异的实际方差贡献（不是名义权重）。"""
    qt = np.asarray(point_res.get("q_t"), dtype=float)
    qp = np.asarray(point_res.get("q_p"), dtype=float)
    mask = np.isfinite(qt) & np.isfinite(qp)
    if mask.sum() < 2:
        return {"temp_share": None, "precip_share": None}
    st = float(np.std(qt[mask]))
    sp = float(np.std(qp[mask]))
    if st + sp <= 1e-12:
        return {"temp_share": 0.5, "precip_share": 0.5}
    return {"temp_share": round(st / (st + sp), 4),
            "precip_share": round(sp / (st + sp), 4),
            "temp_sd": round(st, 3), "precip_sd": round(sp, 3)}
