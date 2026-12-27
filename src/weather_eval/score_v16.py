"""skill-v16：统一无参照内核，一套公式贯穿主榜、51 张榜与得分走势。

第一性原理设计（综合 G / GH / H 三份调研并用真实归档逐项验证）：

* **零外部基准、零气候基准、零免费基线**：不使用 v15 的 15 天滑动气候态/持续性温度
  分母，也不使用"永远报干"降水参照，更不填基线行。分数只由预报 ``F`` 与实况 ``O``
  的配对样本决定；"扣除瞎蒙成分"由指标自身的随机结构完成（MCC 的列联表订正、
  CCC 的 ``1 − MSE / E_π[MSE]`` 恒等式），不是外部基准模型。
* **公平性（Equitability）与反博弈**：
  - 完美预报 ``F = O`` ⇒ 各分严格 100；
  - 恒报晴（永远报干）、恒报雨、恒报固定毛毛雨、任意频率的无信息随机预报，
    MCC 与湿域 CCC 都精确/期望为 0 ⇒ **全部落在同一个 50 分无技巧锚点**，
    不再出现 v15 长时效"真模型 < 永远报干（50 分）"的倒挂；
  - 空报（尤其晴天假暴雨，会在多档阈值同时记空报）被多阈值 MCC 重罚，
    不会靠"多报雨刷 POD"或"永远报晴吃基率"获利。
* **有界、严格单调、无硬截断**：
  - 温度逐案例效用 ``u_T = w_u1/(1+(|e|/2)²) + (1−w_u1)·1[|e|≤2] ∈ [0, 1]``，
    先跨块汇总 ``(n, Σu_T)`` 再作比 ⇒ ``T ∈ [0, 100]`` 数学上天然有界、无需任何
    ``clip``、对任一单样本误差严格单调（``u1`` 权重 >0 时严格递增）、离群大误差不主导整格。
  - 晴雨 = 多阈值加权 MCC（小时轨 ±3h 对称邻域膨胀列联、日轨严格列联）∈ [−1, 1]；
    量级 = 观测固定湿域 ``O ≥ 0.1mm`` 上 ``ln(1+R)`` 的林氏 CCC ∈ [−1, 1]。
    二者经 ``50 + 50·tanh(κs)/tanh(κ)``（κ>0；κ=0 退化为严格线性）映射到 [0, 100]，
    全程光滑严格单调、奇对称（无技巧点两侧对称）、**永不截断在 0 或 100**。
  - 降水分 ``Q_P = β·Q_occ + (1−β)·Q_amt``，综合 ``Q = α·Q_T + (1−α)·Q_P``，
    两维/两分支缺一即缺（绝不用单维撑出综合分，也绝不把缺测填 0 或填 50）。
* **一套公式贯穿所有榜（一榜一分）**：
  - 每个 ``(模型, 时效 ℓ, 轨)`` 先由跨块**加权充分统计量**算一次 ``Q(ℓ)/T(ℓ)/P(ℓ)``；
  - ``hourly:Nd / daily:Nd / all:Nd`` 直接发布该时效的 ``Q/T/P``；
  - ``score_trend`` 直接读取分时效榜行的同一字段（逐位一致）；
  - 主榜 ``hourly / daily / all`` 对各自轨道 ``1..main_leads``（默认 7 天）按半衰期
    ``lead_half_life_days``（默认 3.5 天）的指数权重聚合：``score`` 在 ``Q`` 有效时效集
    ``V_Q`` 上平均（恒有 ``score = Σ w_ℓ Q(ℓ)``），``temp_score``/``precip_score`` 在各自
    有效时效集 ``V_T``/``V_P`` 上平均（**单维分各自可见**——某源只有温度证据时仍发布其真实
    ``temp_score``，但 ``score`` 因缺降水判 None）；在 ``V_Q = V_T = V_P``（全覆盖源）上
    同时严格满足 ``score = α·temp_score + (1−α)·precip_score``。``coverage`` 即 ``V_Q``
    的时效权重份额（并披露 ``coverage_temp``/``coverage_precip``）。
* **同考卷、池无关、诚实的覆盖资格**：
  - 考卷块集合与块权重 ``bw_k``、阈值证据权重 ``ω_k`` 全部来自**观测与日历**
    （``obs_exam``，只读 ``obs_maps``），不读任何预报源成绩；
  - 主榜只在 ``coverage ≥ min_coverage_rank``（默认 0.90）且有效周块数
    ``n_blocks ≥ min_rank_blocks_eff`` 时给正式名次；分时效榜要求该时效有效周块数达标；
  - 不满足资格者**照常发布自己的真实分数与维度分**（不填基线分、不按 0 罚），
    标 ``qualified=False``、``rk=None``、``evidence_short`` 写明"覆盖不足 / 样本积累中"，
    由统一排序放在达标源之后；
  - 增删任何源不改变其它源的 ``score/temp_score/precip_score/coverage/qualified/ci90``。
* **统计不确定性**：全部 51 张榜共用同一组 7 天块多项式重抽样（配对 bootstrap，
  固定 seed），通过 ``_publish_bootstrap`` 发布 90% CI、统计并列档位 ``tier`` 与并列
  ``rk``、``P(top-1)``、与榜首配对检验 + Holm 校正；并列名次与档位不被后续代码覆写。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .precip_v15 import (
    DAILY_IMPACT,
    DAILY_THRESHOLDS,
    HOURLY_IMPACT,
    HOURLY_THRESHOLDS,
    thr_key,
)
from .score_v14 import _publish_bootstrap

SCHEME_VERSION = "skill-v16"
TRACKS: tuple[str, ...] = ("hourly", "daily", "all")
MAIN_NAMES: tuple[str, ...] = ("all", "hourly", "daily")

__all__ = ["SCHEME_VERSION", "V16Config", "map_corr_score", "score_panel"]


@dataclass(frozen=True)
class V16Config:
    """冻结的价值与技术参数（改任一项即口径变更，须升版并记录）。"""

    alpha: float = 0.5
    beta_occ: float = 0.7
    daily_track_weight: float = 0.5  # 小时:日 = 1 : 0.5（2:1）
    temp_u1_weight: float = 0.5      # 温度分中连续温差效用权重，其余为 ±2°C 达标率
    tanh_scale: float = 1.0          # MCC/CCC → 0~100 的光滑有界刻度 κ（0 = 纯线性）

    main_leads: int = 7
    lead_half_life_days: float = 3.5
    full_leads: int = 16
    hourly_radius: int = 3          # 小时晴雨邻域膨胀半径（小时；0 = 严格对齐）

    hourly_thresholds: tuple[float, ...] = HOURLY_THRESHOLDS
    daily_thresholds: tuple[float, ...] = DAILY_THRESHOLDS
    hourly_impact: tuple[float, ...] = HOURLY_IMPACT
    daily_impact: tuple[float, ...] = DAILY_IMPACT
    evidence_ref_events: float = 150.0
    min_thr_events: float = 30.0

    min_sample: int = 5             # 单块单格计入有效块所需的最低样本数
    min_pool_samples: int = 20      # 跨块汇总后发布单时效分数的最低样本数
    min_wet_samples: int = 10       # 湿域雨量 CCC 所需的最低汇总湿样本数

    min_coverage_rank: float = 0.90
    min_rank_blocks: int = 12
    min_rank_block_frac: float = 0.65
    min_lead_blocks: int = 4

    bootstrap_runs: int = 400
    seed: int = 20261227
    ci_level: float = 0.90
    ci_wide_threshold: float = 20.0
    tie_min_gap: float = 0.0
    top_k: tuple[int, ...] = (1, 5, 10)

    def thresholds(self, track: str) -> tuple[float, ...]:
        return self.hourly_thresholds if track == "hourly" else self.daily_thresholds

    def impact(self, track: str) -> np.ndarray:
        v = self.hourly_impact if track == "hourly" else self.daily_impact
        return np.asarray(v, dtype=np.float64)

    def track_weights(self) -> tuple[float, float]:
        a = 1.0
        b = max(0.0, float(self.daily_track_weight))
        s = a + b
        return (a / s, b / s) if s > 0 else (0.5, 0.5)

    def lead_weights(self, n: int) -> np.ndarray:
        n_i = int(n)
        if n_i <= 0:
            return np.zeros(0, dtype=np.float64)
        idx = np.arange(n_i, dtype=np.float64)
        hl = max(float(self.lead_half_life_days), 1e-9)
        w = np.power(0.5, idx / hl)
        return w / float(w.sum())


def map_corr_score(s: Any, kappa: float = 1.0) -> Any:
    """把 ``[-1, 1]`` 上的相关型技能指标映射到 ``[0, 100]``，严格单调、无需截断。

    ``κ > 0``：``50 + 50·tanh(κs)/tanh(κ)``，C∞ 光滑、奇对称、``s=0→50, s=1→100, s=−1→0``。
    ``κ = 0``：严格线性 ``50 + 50·s``。``NaN`` 原样传播。
    """
    arr = np.asarray(s, dtype=np.float64)
    k = float(kappa)
    if abs(k) < 1e-12:
        out = 50.0 + 50.0 * arr
    else:
        out = 50.0 + 50.0 * (np.tanh(k * arr) / math.tanh(k))
    if np.ndim(s) == 0:
        fv = float(out)
        return fv if math.isfinite(fv) else float("nan")
    return out


def _mcc_arr(cnt: np.ndarray) -> np.ndarray:
    """由列联计数 ``(..., 4) = [h, fa, m, cn]`` 计算 MCC（向量化）。``n=0`` 返回 NaN。"""
    h, fa, m, cn = (cnt[..., i] for i in range(4))
    n = h + fa + m + cn
    den = np.sqrt(np.maximum(0.0, (h + fa) * (h + m) * (cn + fa) * (cn + m)))
    num = h * cn - fa * m
    val = np.where(den > 1e-9, num / np.where(den > 1e-9, den, 1.0), 0.0)
    return np.where(n > 0, np.clip(val, -1.0, 1.0), np.nan)


def _ccc_arr(wccc: np.ndarray, min_wet: float) -> np.ndarray:
    """由湿域 CCC 矩 ``[..., 6] = [n_wet, sx, sy, sxx, syy, sxy]`` 计算林氏 CCC。

    - ``n_wet < min_wet`` 或观测方差 ``vx ≤ 1e-9``（观测雨量近似常数，无方差可评）→ NaN；
    - 预报为常数（``vy ≈ 0`` 但 ``vx > 1e-9``）→ 0.0（无技巧）；
    - ``vx > 1e-9`` 保证分母恒正，结果数学上恒在 ``[-1, 1]``（clip 仅防浮点舍入）。
    """
    n_wet = wccc[..., 0]
    ns = np.where(n_wet > 0, n_wet, 1.0)
    sx, sy, sxx, syy, sxy = (wccc[..., i] for i in range(1, 6))
    mx = sx / ns
    my = sy / ns
    vx = np.maximum(0.0, sxx / ns - mx * mx)
    vy = np.maximum(0.0, syy / ns - my * my)
    cov = sxy / ns - mx * my
    den = vx + vy + (mx - my) ** 2
    ok = (n_wet >= float(min_wet)) & (vx > 1e-9) & (den > 1e-12)
    val = np.where(ok, 2.0 * cov / np.where(ok, den, 1.0), np.nan)
    const_f = (n_wet >= float(min_wet)) & (vx > 1e-9) & (vy <= 1e-12)
    val = np.where(const_f, 0.0, val)
    return np.where(np.isfinite(val), np.clip(val, -1.0, 1.0), np.nan)


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _r2(x: Any) -> float | None:
    if x is None:
        return None
    fx = float(x)
    return round(fx, 2) if math.isfinite(fx) else None


def _thr_weights(cfg: V16Config, track: str,
                 e_arr: np.ndarray | None) -> np.ndarray:
    """阈值权重 ``ω_k ∝ impact_k·min(1, E_k/E_ref)``（``E_k < E_min`` 不计权）。

    ``E`` 只读观测、对所有源完全相同 ⇒ 权重与参评池无关、跨时效固定。
    ``e_arr=None`` 时退化为纯影响权重（合成面板测试缺省值，同样源无关）。
    """
    imp = cfg.impact(track)
    n_t = len(imp)
    if e_arr is None:
        w = imp.copy()
    else:
        e = np.asarray(e_arr, dtype=np.float64).reshape(-1)[:n_t]
        if e.size < n_t:
            e = np.pad(e, (0, n_t - e.size), mode="constant")
        w = imp * np.minimum(1.0, e / max(float(cfg.evidence_ref_events), 1e-9))
        w = np.where(e >= float(cfg.min_thr_events), w, 0.0)
        if float(w.sum()) <= 0.0:
            w = imp * (e > 0.0)
        if float(w.sum()) <= 0.0:
            w = imp.copy()
    s = float(w.sum())
    return w / s if s > 0 else np.full(n_t, 1.0 / max(1, n_t))


def _read_block_stats(
        panel: Mapping[str, Any], models: list[str], l_eff: int,
        th_h_keys: list[str], th_d_keys: list[str]) -> dict[str, np.ndarray]:
    """从块面板 ``panel["cells"]`` 读出对齐到 ``(M, K, L, ...)`` 的原始充分统计量数组。"""
    blocks = list(panel.get("blocks") or [])
    K = len(blocks)
    M = len(models)
    L = int(l_eff)
    cells_all = panel.get("cells") or {}

    T_h = np.zeros((M, K, L, 3), dtype=np.float64)
    T_max = np.zeros((M, K, L, 3), dtype=np.float64)
    T_min = np.zeros((M, K, L, 3), dtype=np.float64)
    occ_h_dil = np.zeros((M, K, L, len(th_h_keys), 4), dtype=np.float64)
    occ_h_str = np.zeros((M, K, L, len(th_h_keys), 4), dtype=np.float64)
    occ_d_str = np.zeros((M, K, L, len(th_d_keys), 4), dtype=np.float64)
    wc_h = np.zeros((M, K, L, 6), dtype=np.float64)
    wc_d = np.zeros((M, K, L, 6), dtype=np.float64)
    rt_h = np.zeros((M, K, L, 2), dtype=np.float64)  # [n_wet, sum_ratio_wet]
    rt_d = np.zeros((M, K, L, 2), dtype=np.float64)

    for ki, b in enumerate(blocks):
        per_b = cells_all.get(b.get("key")) or {}
        h_by_m = per_b.get("hourly") or {}
        d_by_m = per_b.get("daily") or {}
        for mi, m in enumerate(models):
            mh = h_by_m.get(m) or {}
            md = d_by_m.get(m) or {}
            for li in range(1, L + 1):
                col = li - 1
                ch = mh.get(str(li))
                if ch:
                    t16 = (ch.get("t") or {}).get("v16") or []
                    if len(t16) >= 3:
                        T_h[mi, ki, col, 0] = float(t16[0] or 0.0)
                        T_h[mi, ki, col, 1] = float(t16[1] or 0.0)
                        T_h[mi, ki, col, 2] = float(t16[2] or 0.0)
                    p16 = (ch.get("p") or {}).get("v16") or {}
                    od = p16.get("occ_dil") or {}
                    os_ = p16.get("occ_strict") or {}
                    for ti, k in enumerate(th_h_keys):
                        v = od.get(k)
                        if v and len(v) >= 4:
                            occ_h_dil[mi, ki, col, ti] = [float(x or 0.0) for x in v[:4]]
                        vs = os_.get(k)
                        if vs and len(vs) >= 4:
                            occ_h_str[mi, ki, col, ti] = [float(x or 0.0) for x in vs[:4]]
                    wv = p16.get("wccc")
                    if wv and len(wv) >= 6:
                        wc_h[mi, ki, col] = [float(x or 0.0) for x in wv[:6]]
                    av = p16.get("amt") or []
                    if len(av) >= 4:
                        rt_h[mi, ki, col, 0] = float(av[2] or 0.0)
                        rt_h[mi, ki, col, 1] = float(av[3] or 0.0)
                cd = md.get(str(li))
                if cd:
                    tdd = cd.get("t") or {}
                    tmx = (tdd.get("max") or {}).get("v16") or []
                    tmn = (tdd.get("min") or {}).get("v16") or []
                    if len(tmx) >= 3:
                        T_max[mi, ki, col, 0] = float(tmx[0] or 0.0)
                        T_max[mi, ki, col, 1] = float(tmx[1] or 0.0)
                        T_max[mi, ki, col, 2] = float(tmx[2] or 0.0)
                    if len(tmn) >= 3:
                        T_min[mi, ki, col, 0] = float(tmn[0] or 0.0)
                        T_min[mi, ki, col, 1] = float(tmn[1] or 0.0)
                        T_min[mi, ki, col, 2] = float(tmn[2] or 0.0)
                    p16d = (cd.get("p") or {}).get("v16") or {}
                    osd = p16d.get("occ_strict") or {}
                    for ti, k in enumerate(th_d_keys):
                        vs = osd.get(k)
                        if vs and len(vs) >= 4:
                            occ_d_str[mi, ki, col, ti] = [float(x or 0.0) for x in vs[:4]]
                    wvd = p16d.get("wccc")
                    if wvd and len(wvd) >= 6:
                        wc_d[mi, ki, col] = [float(x or 0.0) for x in wvd[:6]]
                    avd = p16d.get("amt") or []
                    if len(avd) >= 4:
                        rt_d[mi, ki, col, 0] = float(avd[2] or 0.0)
                        rt_d[mi, ki, col, 1] = float(avd[3] or 0.0)

    # 由列联表恢复每格配对样本数（h+fa+m+cn 恒等于该格雨配对行数）
    np_h = occ_h_str.sum(axis=-1)[..., 0]
    np_d = occ_d_str.sum(axis=-1)[..., 0]
    return {
        "T_h": T_h, "T_max": T_max, "T_min": T_min,
        "occ_h_dil": occ_h_dil, "occ_h_str": occ_h_str, "occ_d_str": occ_d_str,
        "wc_h": wc_h, "wc_d": wc_d, "np_h": np_h, "np_d": np_d,
        "rt_h": rt_h, "rt_d": rt_d,
    }


def _base_row() -> dict[str, Any]:
    return {
        "score": None, "temp_score": None, "precip_score": None,
        "temp_skill": None, "precip_skill": None,
        "ss_occ": None, "ss_amt": None,
        "precip_occurrence_skill": None, "precip_amount_skill": None,
        "precip_timing_skill": None, "precip_strict_skill": None,
        "precip_timing_gain": None,
        "coverage": 0.0, "coverage_temp": 0.0, "coverage_precip": 0.0,
        "n_blocks": 0, "tenure_blocks": 0, "first_block": None,
        "horizon_days": 0, "lead_days": 0, "lead_temp_days": 0, "lead_rain_days": 0,
        "n_temp_targets": 0, "n_precip_targets": 0,
        "qualified": False, "rk": None, "tier": None, "ci90": None,
        "champion_pct": None, "top1_pct": None, "top5_pct": None, "top10_pct": None,
        "rank_lo": None, "rank_hi": None, "tied": False,
        "sig_vs_top": None, "p_vs_top": None, "p_adj_vs_top": None, "pairwise": {},
        "l_star": None, "gap_to_perfect": None,
        "ci_width": None, "ci_degenerate": False, "ci_degenerate_reason": None,
        "ci_wide": False, "ci_wide_threshold": 20.0, "ci_unstable": False,
        "bootstrap_center_delta": 0.0,
        "is_top": False, "risk_flags": [], "evidence_note": "", "evidence_short": "",
        "composite_basis": "none", "temp_basis": "no_evidence",
        "precip_basis": "no_evidence",
    }


def _dimension_share(qt: np.ndarray, qp: np.ndarray, elig: np.ndarray) -> dict[str, Any]:
    m = elig & np.isfinite(qt) & np.isfinite(qp)
    if int(m.sum()) < 2:
        return {"temp_share": None, "precip_share": None}
    st = float(np.std(qt[m]))
    sp = float(np.std(qp[m]))
    share_t = st / (st + sp) if st + sp > 1e-12 else 0.5
    return {
        "temp_share": round(share_t, 4),
        "precip_share": round(1.0 - share_t, 4),
        "temp_sd": round(st, 3),
        "precip_sd": round(sp, 3),
    }


def _assign_top_flag(rows: Mapping[str, dict[str, Any]]) -> None:
    best_m: str | None = None
    best_s: float | None = None
    for m, r in rows.items():
        if r.get("qualified") and r.get("score") is not None:
            s = float(r["score"])
            if best_s is None or s > best_s:
                best_s = s
                best_m = m
    for m, r in rows.items():
        r["is_top"] = bool(best_m is not None and m == best_m)


def _empty_result(models: list[str], cfg: V16Config, L: int, reason: str) -> dict[str, Any]:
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
        "meta": {"scheme": SCHEME_VERSION, "alpha": cfg.alpha, "empty": True,
                 "definition": reason},
        "point_scores": {name: np.full(len(models), np.nan) for name in MAIN_NAMES},
        "bootstrap": None,
    }


def score_panel(
        panel: Mapping[str, Any], models: Sequence[str], hourly_leads: int,
        daily_leads: int, cfg: V16Config | None = None, *,
        obs_exam: Mapping[str, Any] | None = None,
        bootstrap: bool = True) -> dict[str, Any]:
    """计算 skill-v16 全部榜单、衰减曲线与配对块 bootstrap 发布量。

    输出 ``boards`` 与 ``lead_boards`` 以模型名为键（每个 ``model in models`` 都有一行，
    无数据的行 ``score=None``、``qualified=False``），便于 ``evaluate.py`` 原位覆盖
    行骨架并保留全部诊断指标列。
    """
    cfg = cfg or V16Config()
    model_list = list(models)
    if not model_list:
        raise ValueError("models 不能为空")
    blocks = list(panel.get("blocks") or [])
    h_max = max(0, int(hourly_leads))
    d_max = max(0, int(daily_leads))
    L = min(int(cfg.full_leads), max(h_max, d_max))
    if not blocks or L <= 0:
        return _empty_result(model_list, cfg, max(1, L), "没有可用目标案例（块或时效为空）")

    M = len(model_list)
    K = len(blocks)
    raw = _read_block_stats(panel, model_list, L,
                            [thr_key(t) for t in cfg.hourly_thresholds],
                            [thr_key(t) for t in cfg.daily_thresholds])

    # ---------------- 观测定义固定考卷与阈值权重（源无关） ----------------
    exam_mask = np.ones(K, dtype=bool)
    bw = np.array([max(1.0, float(b.get("days") or 7)) / 7.0 for b in blocks], dtype=np.float64)
    e_h_win: np.ndarray | None = None
    e_d_win: np.ndarray | None = None
    ev_counts_meta: dict[str, dict[str, int]] = {"hourly": {}, "daily": {}}

    def _align_e(arr_any: Any, thrs_meta: Any, thrs_cfg: tuple[float, ...]) -> np.ndarray:
        a = np.asarray(arr_any, dtype=np.float64)
        n_t = len(thrs_cfg)
        out_e = np.zeros(n_t, dtype=np.float64)
        if a.ndim == 2 and a.shape[0] > 0:
            rows_k = min(K, a.shape[0])
            e_tot = (a[:rows_k] * exam_mask[:rows_k, None]).sum(axis=0)
        else:
            e_tot = a.reshape(-1)
        if isinstance(thrs_meta, (list, tuple)) and len(thrs_meta) == e_tot.size:
            for ti, tc in enumerate(thrs_cfg):
                for mj, tm in enumerate(thrs_meta):
                    if abs(float(tc) - float(tm)) < 1e-9:
                        out_e[ti] = float(e_tot[mj])
                        break
        elif e_tot.size >= n_t:
            out_e = e_tot[:n_t].astype(np.float64)
        return out_e

    if obs_exam is not None:
        em_in = np.asarray(obs_exam.get("exam_mask"), dtype=bool).reshape(-1)
        exam_mask = np.zeros(K, dtype=bool)
        n_copy = min(K, em_in.size)
        exam_mask[:n_copy] = em_in[:n_copy]
        bw_in = np.asarray(obs_exam.get("block_weights"), dtype=np.float64).reshape(-1)
        if bw_in.size >= K:
            bw = np.maximum(0.0, bw_in[:K].astype(np.float64))
        bw = np.where(exam_mask, bw, 0.0)
        e_h_win = _align_e(obs_exam.get("E_hourly"), obs_exam.get("hourly_thresholds"),
                           cfg.hourly_thresholds)
        e_d_win = _align_e(obs_exam.get("E_daily"), obs_exam.get("daily_thresholds"),
                           cfg.daily_thresholds)
        ev_counts_meta = {
            "hourly": {thr_key(t): int(round(float(v)))
                       for t, v in zip(cfg.hourly_thresholds, e_h_win)},
            "daily": {thr_key(t): int(round(float(v)))
                      for t, v in zip(cfg.daily_thresholds, e_d_win)},
        }

    n_exam = int(exam_mask.sum())
    if n_exam <= 0 or float(bw.sum()) <= 0.0:
        return _empty_result(model_list, cfg, L, "考卷内没有有效观测块")

    min_blocks_eff = int(min(int(cfg.min_rank_blocks),
                             max(1, int(math.ceil(float(cfg.min_rank_block_frac) * n_exam)))))
    min_lead_blocks_eff = int(min(int(cfg.min_lead_blocks), max(1, n_exam // 2)))
    thr_w = {
        "hourly": _thr_weights(cfg, "hourly", e_h_win),
        "daily": _thr_weights(cfg, "daily", e_d_win),
    }
    wh, wd = cfg.track_weights()
    alpha = float(cfg.alpha)
    beta = float(cfg.beta_occ)
    kappa = float(cfg.tanh_scale)

    cell_ok_h = (raw["np_h"] >= cfg.min_sample) & (raw["T_h"][..., 0] >= cfg.min_sample)
    cell_ok_d = ((raw["np_d"] >= cfg.min_sample)
                 & (raw["T_max"][..., 0] >= cfg.min_sample)
                 & (raw["T_min"][..., 0] >= cfg.min_sample))
    cell_ok_all = cell_ok_h & cell_ok_d

    h_lead_max = min(h_max, L)
    d_lead_max = min(d_max, L)
    a_lead_max = min(h_lead_max, d_lead_max)
    board_lmax = {"hourly": h_lead_max, "daily": d_lead_max, "all": a_lead_max}
    main_lmax = {
        "hourly": min(int(cfg.main_leads), h_lead_max),
        "daily": min(int(cfg.main_leads), d_lead_max),
        "all": min(int(cfg.main_leads), a_lead_max),
    }
    main_lw = {k: cfg.lead_weights(v) for k, v in main_lmax.items()}

    # Bootstrap 块重抽样乘子（同一组抽抽样作用于所有源、所有时效、所有榜 ⇒ 严格配对）
    n_runs = max(10, int(cfg.bootstrap_runs)) if bootstrap else 0
    if n_runs > 0:
        rng = np.random.default_rng(int(cfg.seed))
        ex_idx = np.flatnonzero(exam_mask)
        draws = rng.multinomial(n_exam, np.full(n_exam, 1.0 / n_exam), size=n_runs)
        mult = np.zeros((n_runs + 1, K), dtype=np.float64)
        mult[0, exam_mask] = 1.0
        mult[1:, ex_idx] = draws.astype(np.float64)
    else:
        mult = np.ones((1, K), dtype=np.float64)
        mult[:, ~exam_mask] = 0.0

    def _pool(arr: np.ndarray, wk: np.ndarray) -> np.ndarray:
        return np.tensordot(arr, wk, axes=([1], [0]))

    def _t_score(arr3: np.ndarray) -> np.ndarray:
        n = arr3[..., 0]
        u1m = arr3[..., 1] / np.where(n > 0, n, 1.0)
        a2m = arr3[..., 2] / np.where(n > 0, n, 1.0)
        w_u1 = float(min(1.0, max(0.0, cfg.temp_u1_weight)))
        u = w_u1 * u1m + (1.0 - w_u1) * a2m
        out = 100.0 * u
        return np.where(n >= cfg.min_pool_samples, out, np.nan)

    def _p_track(cnt_dil: np.ndarray, wc: np.ndarray, rt: np.ndarray,
                 np_tot: np.ndarray,
                 track: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mcc = _mcc_arr(cnt_dil)
        w = thr_w[track]
        use = np.isfinite(mcc) & (w > 0)[None, None, :]
        ws = (use * w[None, None, :]).sum(axis=2)
        so = np.where(ws > 0,
                      (np.where(use, mcc, 0.0) * w[None, None, :]).sum(axis=2)
                      / np.where(ws > 0, ws, 1.0), np.nan)
        qo = np.asarray(map_corr_score(so, kappa), dtype=np.float64)
        qo = np.where((np_tot >= cfg.min_pool_samples) & (ws > 0), qo, np.nan)
        ccc = _ccc_arr(wc, cfg.min_wet_samples)
        qa = np.asarray(map_corr_score(ccc, kappa), dtype=np.float64)
        # 退化情形兜底（观测湿域雨量几乎无方差 vx ≤ 1e-9，相关系数无定义）：
        # 用同一观测湿域上的比值吻合度均值（Σmin/max / n_wet，同样严格可加）映射到 0~100，
        # 仍要求 n_wet ≥ min_wet_samples，绝不伪造数据或回退外部基线。
        nw_rt = rt[..., 0]
        ratio_mean = rt[..., 1] / np.where(nw_rt > 0, nw_rt, 1.0)
        qa_fb = np.where(nw_rt >= cfg.min_wet_samples, 100.0 * ratio_mean, np.nan)
        qa = np.where(np.isfinite(qa), qa, qa_fb)
        qp = np.where(np.isfinite(qo) & np.isfinite(qa), beta * qo + (1.0 - beta) * qa, np.nan)
        return qp, qo, qa, so

    def _compute_all(wk: np.ndarray) -> dict[str, Any]:
        th = _t_score(_pool(raw["T_h"], wk))
        tmax = _t_score(_pool(raw["T_max"], wk))
        tmin = _t_score(_pool(raw["T_min"], wk))
        td = np.where(np.isfinite(tmax) & np.isfinite(tmin), 0.5 * (tmax + tmin), np.nan)
        tall = np.where(np.isfinite(th) & np.isfinite(td), wh * th + wd * td, np.nan)

        nph = _pool(raw["np_h"], wk)
        npd = _pool(raw["np_d"], wk)
        ph, qo_h, qa_h, so_h = _p_track(_pool(raw["occ_h_dil"], wk), _pool(raw["wc_h"], wk),
                                        _pool(raw["rt_h"], wk), nph, "hourly")
        pd, qo_d, qa_d, so_d = _p_track(_pool(raw["occ_d_str"], wk), _pool(raw["wc_d"], wk),
                                        _pool(raw["rt_d"], wk), npd, "daily")
        # 严格（无邻域容差）晴雨诊断分
        mcc_s = _mcc_arr(_pool(raw["occ_h_str"], wk))
        w_h = thr_w["hourly"]
        use_s = np.isfinite(mcc_s) & (w_h > 0)[None, None, :]
        ws_s = (use_s * w_h[None, None, :]).sum(axis=2)
        so_s = np.where(ws_s > 0,
                        (np.where(use_s, mcc_s, 0.0) * w_h[None, None, :]).sum(axis=2)
                        / np.where(ws_s > 0, ws_s, 1.0), np.nan)
        qo_h_str = np.asarray(map_corr_score(so_s, kappa), dtype=np.float64)
        qo_h_str = np.where((nph >= cfg.min_pool_samples) & (ws_s > 0), qo_h_str, np.nan)

        occ_all_l = np.where(np.isfinite(qo_h) & np.isfinite(qo_d),
                             wh * qo_h + wd * qo_d, np.nan)
        amt_all_l = np.where(np.isfinite(qa_h) & np.isfinite(qa_d),
                             wh * qa_h + wd * qa_d, np.nan)

        pall = np.where(np.isfinite(ph) & np.isfinite(pd), wh * ph + wd * pd, np.nan)
        qh = np.where(np.isfinite(th) & np.isfinite(ph), alpha * th + (1 - alpha) * ph, np.nan)
        qd = np.where(np.isfinite(td) & np.isfinite(pd), alpha * td + (1 - alpha) * pd, np.nan)
        qall = np.where(np.isfinite(qh) & np.isfinite(qd), wh * qh + wd * qd, np.nan)

        lead = {
            "hourly": (qh, th, ph), "daily": (qd, td, pd), "all": (qall, tall, pall),
        }
        occ_lead = {
            "hourly": (qo_h, qa_h), "daily": (qo_d, qa_d), "all": (occ_all_l, amt_all_l),
        }
        main: dict[str, dict[str, Any]] = {}
        for name in MAIN_NAMES:
            q_arr, t_arr, p_arr = lead[name]
            lmx = main_lmax[name]
            if lmx <= 0:
                z = np.full(M, np.nan)
                main[name] = {"q": z, "t": z, "p": z, "cov": np.zeros(M),
                              "cov_t": np.zeros(M), "cov_p": np.zeros(M),
                              "nb": np.zeros(M, dtype=np.int64),
                              "elig": np.zeros(M, dtype=bool),
                              "occ": z, "amt": z, "tim": z, "str": z}
                continue
            lw = main_lw[name]
            vq = np.isfinite(q_arr[:, :lmx])
            vt = np.isfinite(t_arr[:, :lmx])
            vp = np.isfinite(p_arr[:, :lmx])
            ws_q = (vq * lw[None, :]).sum(axis=1)
            ws_t = (vt * lw[None, :]).sum(axis=1)
            ws_p = (vp * lw[None, :]).sum(axis=1)
            safe_q = np.where(ws_q > 0, ws_q, 1.0)
            safe_t = np.where(ws_t > 0, ws_t, 1.0)
            safe_p = np.where(ws_p > 0, ws_p, 1.0)
            qm = np.where(ws_q > 0,
                          (np.where(vq, q_arr[:, :lmx], 0.0) * lw[None, :]).sum(1) / safe_q, np.nan)
            tm = np.where(ws_t > 0,
                          (np.where(vt, t_arr[:, :lmx], 0.0) * lw[None, :]).sum(1) / safe_t, np.nan)
            pm = np.where(ws_p > 0,
                          (np.where(vp, p_arr[:, :lmx], 0.0) * lw[None, :]).sum(1) / safe_p, np.nan)
            cov = ws_q
            cov_t = ws_t
            cov_p = ws_p
            cb_mask = (cell_ok_h if name == "hourly" else
                       cell_ok_d if name == "daily" else cell_ok_all)[:, :, :lmx]
            nb_cnt = (cb_mask.any(axis=2) & exam_mask[None, :]).sum(axis=1).astype(np.int64)
            elig = (np.isfinite(qm) & np.isfinite(tm) & np.isfinite(pm)
                    & (cov >= float(cfg.min_coverage_rank))
                    & (nb_cnt >= min_blocks_eff))

            occ_l, amt_l = occ_lead[name]
            ocs = np.where(vp, occ_l[:, :lmx], 0.0) * lw[None, :]
            ams = np.where(vp, amt_l[:, :lmx], 0.0) * lw[None, :]
            occ_m = np.where(ws_p > 0, ocs.sum(1) / safe_p, np.nan)
            amt_m = np.where(ws_p > 0, ams.sum(1) / safe_p, np.nan)
            # 小时雨时容差（±3h 膨胀 vs 严格）按降水有效时效集 V_P 对小时轨晴雨分求均值
            tim_m = np.where(ws_p > 0,
                             (np.where(vp, qo_h[:, :lmx], 0.0) * lw[None, :]).sum(1) / safe_p, np.nan)
            str_m = np.where(ws_p > 0,
                             (np.where(vp, qo_h_str[:, :lmx], 0.0) * lw[None, :]).sum(1) / safe_p, np.nan)
            main[name] = {"q": qm, "t": tm, "p": pm, "cov": cov, "cov_t": cov_t,
                          "cov_p": cov_p, "nb": nb_cnt, "elig": elig,
                          "occ": occ_m, "amt": amt_m, "tim": tim_m, "str": str_m}
        return {"lead": lead, "occ_lead": occ_lead, "main": main, "qo_h_str": qo_h_str}

    res0 = _compute_all(bw)

    # 构造所有榜的点估计序列与主/分时效 bootstrap 矩阵
    board_names: list[str] = list(MAIN_NAMES)
    for trk in ("all", "hourly", "daily"):
        bmax = board_lmax[trk]
        for day_i in range(1, bmax + 1):
            board_names.append(f"{trk}:{day_i}d")

    qo_h_str0 = res0["qo_h_str"]
    board_info: dict[str, dict[str, Any]] = {}
    for bname in board_names:
        qb = np.zeros((n_runs + 1, M), dtype=np.float64)
        if bname in MAIN_NAMES:
            info = dict(res0["main"][bname])
            qb[0] = info["q"]
            info["tim_out"] = info["tim"] if bname in ("hourly", "all") else None
            info["str_out"] = info["str"] if bname in ("hourly", "all") else None
            info["n_targets"] = int(main_lmax[bname])
            info["q_boot"] = qb
            board_info[bname] = info
        else:
            trk, day_s = bname.split(":", 1)
            li = int(day_s[:-1]) - 1
            q_arr, t_arr, p_arr = res0["lead"][trk]
            occ_arr, amt_arr = res0["occ_lead"][trk]
            q0 = q_arr[:, li]
            nb_l = ((cell_ok_h if trk == "hourly" else
                     cell_ok_d if trk == "daily" else cell_ok_all)[:, :, li]
                    & exam_mask[None, :]).sum(axis=1).astype(np.int64)
            elig_l = np.isfinite(q0) & (nb_l >= min_lead_blocks_eff)
            cov_l = np.where(n_exam > 0, nb_l.astype(np.float64) / max(1, n_exam), 0.0)
            # 小时容差晴雨分（occ_h）与严格晴雨分
            # occ_lead["hourly"][0] 即 qo_h
            qo_h_val = res0["occ_lead"]["hourly"][0][:, li]
            info = {
                "q": q0, "t": t_arr[:, li], "p": p_arr[:, li],
                "cov": cov_l, "cov_t": cov_l, "cov_p": cov_l,
                "nb": nb_l, "elig": elig_l,
                "occ": occ_arr[:, li], "amt": amt_arr[:, li],
                "tim_out": qo_h_val if trk == "hourly" else None,
                "str_out": qo_h_str0[:, li] if trk == "hourly" else None,
                "n_targets": int(board_lmax[trk]),
                "q_boot": qb,
            }
            if trk == "all":
                # all:Nd 行的容差列展示小时轨容差晴雨分与严格晴雨分（与主榜一致取均值口径的单时点对等值）
                info["tim_out"] = qo_h_val
                info["str_out"] = qo_h_str0[:, li]
                info["q_boot"][0] = q0
            board_info[bname] = info

    for bi in range(1, n_runs + 1):
        rb = _compute_all(bw * mult[bi])
        for bname in board_names:
            arr = (rb["main"][bname]["q"] if bname in MAIN_NAMES
                   else rb["lead"][bname.split(":", 1)[0]][0][:, int(bname.split(":", 1)[1][:-1]) - 1])
            board_info[bname]["q_boot"][bi] = arr

    lo_q = 100.0 * (1.0 - cfg.ci_level) / 2.0
    hi_q = 100.0 * (1.0 + cfg.ci_level) / 2.0

    for bname in board_names:
        info = board_info[bname]
        pub = _publish_bootstrap(info["q_boot"], info["elig"], info["q"], cfg)  # type: ignore[arg-type]
        info["pub"] = pub

    # 首块/最大时效等窗口级点估计披露量
    first_block_start_idx = int(np.flatnonzero(exam_mask)[0])
    has_any_blk = ((raw["np_h"] >= cfg.min_sample) | (raw["np_d"] >= cfg.min_sample)).any(axis=2) & exam_mask[None, :]
    first_blk_per_model: list[int] = []
    for mi in range(M):
        nz_k = np.flatnonzero(has_any_blk[mi])
        first_blk_per_model.append(int(nz_k[0]) if nz_k.size else first_block_start_idx)
    has_h_blk = (raw["np_h"] >= cfg.min_sample)[:, exam_mask, :].any(axis=1)
    has_d_blk = (raw["np_d"] >= cfg.min_sample)[:, exam_mask, :].any(axis=1)
    has_th_blk = (raw["T_h"][..., 0] >= cfg.min_sample)[:, exam_mask, :].any(axis=1)
    has_td_blk = ((raw["T_max"][..., 0] >= cfg.min_sample)
                  & (raw["T_min"][..., 0] >= cfg.min_sample))[:, exam_mask, :].any(axis=1)
    max_h_l = np.zeros(M, dtype=int)
    max_d_l = np.zeros(M, dtype=int)
    max_t_l = np.zeros(M, dtype=int)
    max_r_l = np.zeros(M, dtype=int)
    for mi in range(M):
        h_idx = np.flatnonzero(has_h_blk[mi])
        d_idx = np.flatnonzero(has_d_blk[mi])
        th_idx = np.flatnonzero(has_th_blk[mi])
        td_idx = np.flatnonzero(has_td_blk[mi])
        max_h_l[mi] = int(h_idx.max() + 1) if h_idx.size else 0
        max_d_l[mi] = int(d_idx.max() + 1) if d_idx.size else 0
        t1 = int(th_idx.max() + 1) if th_idx.size else 0
        t2 = int(td_idx.max() + 1) if td_idx.size else 0
        max_t_l[mi] = max(t1, t2)
        max_r_l[mi] = max(max_h_l[mi], max_d_l[mi])

    def _make_row(mi: int, bname: str) -> dict[str, Any]:
        info = board_info[bname]
        pub = info["pub"]
        r = _base_row()
        q_raw, t_raw, p_raw = float(info["q"][mi]), float(info["t"][mi]), float(info["p"][mi])
        qv = _r2(q_raw)
        tv = _r2(t_raw)
        pv = _r2(p_raw)
        elig = bool(info["elig"][mi]) and qv is not None
        nb_v = int(info["nb"][mi])
        cov_v = float(info["cov"][mi])
        cov_tv = float(info["cov_t"][mi])
        cov_pv = float(info["cov_p"][mi])
        occ_v, amt_v = float(info["occ"][mi]), float(info["amt"][mi])

        ci = pub["ci90"][mi]
        if ci is None and qv is not None and nb_v >= 2 and n_runs > 0:
            v = info["q_boot"][1:, mi]
            v = v[np.isfinite(v)]
            if v.size >= 10:
                a, b = np.percentile(v, [lo_q, hi_q])
                a = min(float(a), float(q_raw))
                b = max(float(b), float(q_raw))
                ci = [round(float(a), 2), round(float(b), 2)]
        ci_w = round(max(0.0, float(ci[1]) - float(ci[0])), 2) if ci else None

        tim_out = float(info["tim_out"][mi]) if info.get("show_timing") else None
        str_out = float(info["str_out"][mi]) if info.get("show_timing") else None
        tim_r = _r2(tim_out)
        str_r = _r2(str_out)
        gain_r = (round(tim_r - str_r, 2)
                  if tim_r is not None and str_r is not None else None)

        r.update({
            "score": qv, "temp_score": tv, "precip_score": pv,
            "temp_skill": tv, "precip_skill": pv,
            "ss_occ": (round((occ_v - 50.0) / 50.0, 4) if math.isfinite(occ_v) else None),
            "ss_amt": (round((amt_v - 50.0) / 50.0, 4) if math.isfinite(amt_v) else None),
            "precip_occurrence_skill": _r2(occ_v),
            "precip_amount_skill": _r2(amt_v),
            "precip_timing_skill": tim_r if info.get("show_timing") else None,
            "precip_strict_skill": str_r if info.get("show_timing") else None,
            "precip_timing_gain": gain_r,
            "coverage": round(cov_v, 4),
            "coverage_temp": round(cov_tv, 4),
            "coverage_precip": round(cov_pv, 4),
            "n_blocks": nb_v, "tenure_blocks": nb_v,
            "first_block": first_blk_per_model[mi],
            "horizon_days": int(max_h_l[mi] if bname != "daily" else max_d_l[mi]),
            "lead_days": int(max_h_l[mi] if bname != "daily" else max_d_l[mi]),
            "lead_temp_days": int(max_t_l[mi]),
            "lead_rain_days": int(max_r_l[mi]),
            "n_temp_targets": int(info["n_targets"]),
            "n_precip_targets": int(info["n_targets"]),
            "qualified": elig,
            "rk": pub["rk"][mi] if elig else None,
            "tier": pub["tier"][mi] if elig else None,
            "ci90": ci,
            "champion_pct": pub["champion_pct"][mi] if elig else None,
            "top1_pct": pub["top1_pct"][mi] if elig else None,
            "top5_pct": pub["top5_pct"][mi] if elig else None,
            "top10_pct": pub["top10_pct"][mi] if elig else None,
            "rank_lo": pub["rank_lo"][mi] if elig else None,
            "rank_hi": pub["rank_hi"][mi] if elig else None,
            "tied": bool(pub["tied"][mi]) if elig else False,
            "sig_vs_top": pub["sig_vs_top"][mi] if elig else None,
            "p_vs_top": pub["p_vs_top"][mi] if elig else None,
            "p_adj_vs_top": pub["p_adj_vs_top"][mi] if elig else None,
            "pairwise": pub["pairwise"][mi] if elig and isinstance(pub.get("pairwise"), list) else {},
            "l_star": pub["l_star"][mi] if elig else None,
            "gap_to_perfect": round(100.0 - qv, 2) if qv is not None else None,
            "ci_width": ci_w,
            "ci_degenerate": bool(ci is None and elig),
            "ci_wide": bool(ci_w is not None and ci_w > float(cfg.ci_wide_threshold)),
            "ci_wide_threshold": float(cfg.ci_wide_threshold),
            "ci_unstable": False,
            "composite_basis": ("both" if (tv is not None and pv is not None)
                                 else "temp_only" if tv is not None else
                                 "precip_only" if pv is not None else "none"),
            "temp_basis": "measured" if tv is not None else "no_evidence",
            "precip_basis": "measured" if pv is not None else "no_evidence",
        })

        if n_runs > 0 and qv is not None:
            vals = info["q_boot"][1:, mi]
            vals = vals[np.isfinite(vals)]
            if vals.size >= 10:
                bcd = round(float(np.mean(vals)) - float(info["q"][mi]), 2)
                r["bootstrap_center_delta"] = bcd
                r["ci_unstable"] = bool(abs(bcd) > 2.0)

        if not elig:
            if qv is None:
                short, note = "证据不足", "综合分需要温度与降水两维有效证据（缺测不作 0 或 50 填充）"
            elif bname in MAIN_NAMES and nb_v < min_blocks_eff:
                short = "样本积累中"
                note = f"有效周块不足（{nb_v} < {min_blocks_eff} 个考卷周块），列出参考分、暂不排名"
            elif bname in MAIN_NAMES and cov_v < float(cfg.min_coverage_rank):
                short = "覆盖不足"
                note = (f"主榜窗口（1~{main_lmax[bname]} 天）时效覆盖 {cov_v:.1%} "
                        f"< {float(cfg.min_coverage_rank):.0%}，列出参考分、暂不排名")
            elif bname not in MAIN_NAMES and nb_v < min_lead_blocks_eff:
                short = "样本积累中"
                note = f"该时效有效周块不足（{nb_v} < {min_lead_blocks_eff} 块），列出参考分、暂不排名"
            else:
                short, note = "证据不足", "证据未达到排名门槛"
            r["evidence_short"] = short
            r["evidence_note"] = note
        else:
            r["evidence_short"] = "合格"
            r["evidence_note"] = "合格"
        return r

    boards: dict[str, dict[str, dict[str, Any]]] = {}
    for name in MAIN_NAMES:
        rows = {m: _make_row(mi, name) for mi, m in enumerate(model_list)}
        _assign_top_flag(rows)
        boards[name] = rows

    lead_boards: dict[str, dict[str, dict[str, Any]]] = {}
    for bname in board_names:
        if bname in MAIN_NAMES:
            continue
        rows = {m: _make_row(mi, bname) for mi, m in enumerate(model_list)}
        _assign_top_flag(rows)
        lead_boards[bname] = rows

    # trend 直接读 lead_boards 行的已发布字段 ⇒ 与分时效榜逐位一致
    trend: dict[str, Any] = {}
    for trk in TRACKS:
        days_n = board_lmax[trk]
        dims: dict[str, dict[str, dict[str, float | None]]] = {
            "overall": {}, "temp": {}, "precip": {}}
        for m in model_list:
            d_o: dict[str, float | None] = {}
            d_t: dict[str, float | None] = {}
            d_p: dict[str, float | None] = {}
            for day_i in range(1, days_n + 1):
                bk = f"{day_i}d"
                row = lead_boards[f"{trk}:{day_i}d"][m]
                d_o[bk] = row["score"]
                d_t[bk] = row["temp_score"]
                d_p[bk] = row["precip_score"]
            dims["overall"][m] = d_o
            dims["temp"][m] = d_t
            dims["precip"][m] = d_p
        trend[trk] = dims

    alpha_sens: list[dict[str, Any]] = []
    tm_all = res0["main"]["all"]["t"]
    pm_all = res0["main"]["all"]["p"]
    for a_val in (0.3, 0.5, 0.7):
        scores_m: dict[str, float | None] = {}
        for mi, m in enumerate(model_list):
            if boards["all"][m]["qualified"]:
                scores_m[m] = round(float(a_val * tm_all[mi] + (1.0 - a_val) * pm_all[mi]), 4)
        alpha_sens.append({"alpha": a_val, "scores": scores_m})

    qt_arr = np.array([boards["all"][m]["temp_score"] if boards["all"][m]["temp_score"] is not None else np.nan
                       for m in model_list], dtype=np.float64)
    qp_arr = np.array([boards["all"][m]["precip_score"] if boards["all"][m]["precip_score"] is not None else np.nan
                       for m in model_list], dtype=np.float64)
    elig_all_arr = np.array([boards["all"][m]["qualified"] for m in model_list], dtype=bool)

    meta: dict[str, Any] = {
        "scheme": SCHEME_VERSION,
        "reference_free": True,
        "no_climate_baseline": True,
        "no_free_baseline": True,
        "alpha": alpha, "beta_occ": beta,
        "daily_track_weight": float(cfg.daily_track_weight),
        "track_weights": {"hourly": wh, "daily": wd},
        "temp_u1_weight": float(cfg.temp_u1_weight),
        "temp_utility_tau_c": 2.0,
        "tanh_scale": kappa,
        "main_leads": int(cfg.main_leads),
        "main_leads_effective": {k: int(v) for k, v in main_lmax.items()},
        "lead_half_life_days": float(cfg.lead_half_life_days),
        "main_lead_weights": [round(float(x), 6) for x in main_lw["all"]],
        "full_leads": int(cfg.full_leads),
        "hourly_radius": int(cfg.hourly_radius),
        "daily_alignment": "strict（自然日严格对齐，不做 ±1 天容差以免饱和）",
        "thresholds": {"hourly": list(cfg.hourly_thresholds), "daily": list(cfg.daily_thresholds)},
        "threshold_impact": {"hourly": list(cfg.hourly_impact), "daily": list(cfg.daily_impact)},
        "evidence_ref_events": float(cfg.evidence_ref_events),
        "min_thr_events": float(cfg.min_thr_events),
        "threshold_weight": {t: [round(float(x), 4) for x in thr_w[t]] for t in ("hourly", "daily")},
        "evidence_counts": ev_counts_meta,
        "min_sample": int(cfg.min_sample),
        "min_pool_samples": int(cfg.min_pool_samples),
        "min_wet_samples": int(cfg.min_wet_samples),
        "min_coverage_rank": float(cfg.min_coverage_rank),
        "min_rank_blocks": min_blocks_eff,
        "min_rank_blocks_configured": int(cfg.min_rank_blocks),
        "min_rank_block_frac": float(cfg.min_rank_block_frac),
        "min_lead_blocks": min_lead_blocks_eff,
        "min_lead_blocks_configured": int(cfg.min_lead_blocks),
        "n_exam_blocks": n_exam,
        "n_blocks_total": K,
        "exam_block_starts": [str(blocks[k]["start"])[:10] for k in np.flatnonzero(exam_mask)],
        "dimension_share": _dimension_share(qt_arr, qp_arr, elig_all_arr),
        "alpha_sensitivity": alpha_sens,
        "ci_level": cfg.ci_level,
        "ci_wide_threshold": float(cfg.ci_wide_threshold),
        "bootstrap_runs": n_runs,
        "seed": int(cfg.seed),
        "anchors_semantics": {
            "100": "完美预报（温度 |误差|=0、MCC=1、CCC=1 ⇒ Q_T=Q_P=Q=100）",
            "50": {
                "precip_score": "无技巧平衡点（MCC=0 且 CCC=0：恒报晴、恒报雨、恒报固定雨量、独立随机都落在 50）",
                "temp_score": "温度绝对效用刻度中点（无外部参照；典型 MAE≈2~2.5°C 对应约 50，不锚定气候态或持续预报）",
                "score": "Q_P 无技巧与 Q_T 效用中点的合成中点；跨源比较完全同尺",
            },
            "0": "相关指标理论反向极限（MCC=CCC=−1 时 Q_P=0）；刻度无硬截断，真实预报不会触及",
        },
        "definition": (
            "综合分 Q = α·Q_T + (1−α)·Q_P（默认 α=0.5，温度与降水各半）。"
            "温度分 Q_T = 50%·±2°C 达标率 + 50%·平滑温差效用均值（100/(1+(|ΔT|/2°C)²)），"
            "日轨取日最高/日最低各自分数的均值。降水分 Q_P = β·Q_occ + (1−β)·Q_amt"
            f"（默认 β=0.7）：Q_occ 为多阈值 MCC（小时轨阈值 0.1/0.5/1/2.5/8/16 mm/h 经 ±{int(cfg.hourly_radius)}h "
            "对称邻域膨胀、日轨 0.1/1/10/25/50/100 mm 严格对齐，阈值权重 ω=impact·min(1,E/150) 且 E≥30，"
            "E 为观测侧独立事件数），Q_amt 为观测湿域（O≥0.1mm）ln(1+R) 的林氏一致性 CCC。"
            "Q_occ 与 Q_amt 均按 50+50·tanh(κs)/tanh(κ)（κ=1）映射：100=完美、"
            "50=无技巧（恒报晴/恒报雨/随机同为 50）；温度分是纯绝对效用分（50 为效用中点而非参照分，误差 0 为 100）。"
            "全链路无硬截断、零气候/免费基线。"
            "所有分时效榜与得分走势直接发布该时效内核分；主榜为 1~7 天各时效分按半衰期 3.5 天"
            "的加权平均（temp/precip 维分在各自有效时效集上平均、单维分各自可见，score 须两维齐备）。"
            "主榜参与排名需覆盖≥90% 且有效周块数达标；其余源列出真实分数标"
            "覆盖不足/样本积累中，不排名、不填基线。全部 51 张榜共享 7 天块配对 bootstrap "
            "90% CI、并列档位与 Holm 校正。"
        ),
    }

    point_scores = {name: res0["main"][name]["q"].copy() for name in MAIN_NAMES}
    return {
        "boards": boards, "lead_boards": lead_boards, "trend": trend, "meta": meta,
        "point_scores": point_scores,
        "bootstrap": {"q": board_info["all"]["q_boot"]} if n_runs > 0 else None,
    }


def config_from_mapping(
        eval_cfg: Mapping[str, Any], *, alpha: float | None = None,
        daily_track_weight: float | None = None,
        min_sample: int | None = None,
        bootstrap_runs: int | None = None) -> V16Config:
    """从 ``eval`` 配置字典构造 ``V16Config``（配置是唯一入口，全部参数可审计）。"""

    def _g(key: str, default: Any) -> Any:
        v = eval_cfg.get(key, default)
        return default if v is None else v

    base = V16Config()
    return V16Config(
        alpha=float(alpha if alpha is not None else _g("score_composite_alpha", base.alpha)),
        beta_occ=float(_g("score_v16_beta_occ", base.beta_occ)),
        daily_track_weight=float(
            daily_track_weight if daily_track_weight is not None
            else _g("daily_track_weight", base.daily_track_weight)),
        temp_u1_weight=float(_g("score_v16_temp_u1_weight", base.temp_u1_weight)),
        tanh_scale=float(_g("score_v16_tanh_scale", base.tanh_scale)),
        main_leads=int(_g("score_v16_main_leads", base.main_leads)),
        lead_half_life_days=float(_g("score_v16_lead_half_life_days", base.lead_half_life_days)),
        full_leads=int(_g("score_v16_full_leads", base.full_leads)),
        hourly_radius=int(_g("score_v16_hourly_radius", base.hourly_radius)),
        evidence_ref_events=float(_g("score_v16_evidence_ref_events", base.evidence_ref_events)),
        min_thr_events=float(_g("score_v16_min_thr_events", base.min_thr_events)),
        min_sample=int(min_sample if min_sample is not None else _g("min_sample", base.min_sample)),
        min_pool_samples=int(_g("score_v16_min_pool_samples", base.min_pool_samples)),
        min_wet_samples=int(_g("score_v16_min_wet_samples", base.min_wet_samples)),
        min_coverage_rank=float(_g("score_v16_min_coverage_rank", base.min_coverage_rank)),
        min_rank_blocks=int(_g("score_v16_min_rank_blocks", base.min_rank_blocks)),
        min_rank_block_frac=float(_g("score_v16_min_rank_block_frac", base.min_rank_block_frac)),
        min_lead_blocks=int(_g("score_v16_min_lead_blocks", base.min_lead_blocks)),
        bootstrap_runs=int(bootstrap_runs if bootstrap_runs is not None
                           else _g("bootstrap_runs", base.bootstrap_runs)),
        seed=int(_g("score_v16_seed", base.seed)),
    )
