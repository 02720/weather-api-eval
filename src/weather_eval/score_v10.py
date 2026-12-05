"""skill-v10：相对冻结基线的绝对技能综合分（PQS）。

设计依据见 `docs/skill-v10-design.md`。本模块**只做测量**，权重与阈值是显式的
冻结常量（`V10Config`），可通过配置覆盖，但每次覆盖都写进 `meta` 供审计。

三个构念
========

温度（`PQS_T`，0–100）
    相对 **CLIPER 基线**（持久性 + 年循环）的误差削减率，先归一、再压缩：

        E_T(s) = Σ_c ω_c·n_c·(ℓ_T(s,c) / τ²_T(c))  /  Σ_c ω_c·n_c
        S_T    = σ(E_T) ≡ max(0, 1 − E_T)          ← "至少不比免费基线差"的技能占比
        PQS_T  = 100·S_T

    0 = 打平或差于免费基线，100 = 完美。`τ²_T` 由 `reference_v10`
    冻结给出（与源、与参评池、与难度全部无关）⇒ 增删源不改变幸存者分数。
    `σ` 只压掉 E_T>1 的"比免费基线还差"那一段（见"为什么是 σ∘线性"）。

降水（`PQS_P`，0–100）
    严格有界的列联表效用，同样先归一、再压缩。**不需要参照**，
    0 分精确锚在"与永远报晴等价"：

        u_k = (h_k − fa_k) / (h_k + mi_k + fa_k)    ∈ [−1, +1]
        U   = Σ_k ω_k·u_k / Σ_k ω_k                 ∈ [−1, +1]
        s_P = (1 + U) / 2                           ∈ [0, 1]
        PQS_P = 100·s_P

    其中 `h+mi` 是该档观测事件数、`fa` 是空报数：分母是"该档任务总量"。
    **不能**写成 `h+fa+E_k` 且把缓存里的 `E_k ≡ h+mi` 再算一遍——那会把
    事件数算两遍，让完美预报只拿 0.5（SCORING.md §15.3 的实测反例）。
    为什么不是 `(h−fa)/E_k`：那个没有下界（恒报 20mm 可拿到 −414），会把
    "极差"与"一般差"压成同一个深渊、并让单源绑架尺度。现在 `F≡0 ⇒ u=0`
    逐位精确、完美 ⇒ `u=+1`。
    另见 `docs/skill-v10-design.md` §2.2 的实测对照（对数尺度 MSE 会让
    "永远报晴"拿 +48、"过度报雨一倍"拿 +82，故被否决）。

综合
    `PQS = 100·(α·S_T + (1−α)·s_P)`，α = 0.5。

为什么是 σ∘线性（第一性原理，最小改动）
    两维的自然量都被 100 挡住：`S_T = 1 − E_T ≤ 1`、`U ≤ 1`，**没有任何一格
    能超过 100 分**；而"比免费基线还差"的下限完全取决于池子里最差的源，
    没有物理含义。把负半段压到 0 后：

    * 值域恰好 `[0, 100]`，0/100 都在真实数据上可达 —— 普通用户读得懂；
    * 映射单调不降、且在 `0` 处右连续 ⇒ 只把**序**里的"更差"并列，不反转；
    * 线性段斜率 = 1 ⇒ 温度维除截断外与旧口径同尺；降水维乘 0.5，
      因为 `U∈[−1,1]` 的两端都由"全部报对/全部报错"定义，必须归一才对称；
    * 凸混合（`α·S_T+(1−α)·s_P`）保凹 ⇒ Jensen 只偏向更稳的源（可接受）；
    * 同一变换下 `skill = 1 − 离完美距离/基线距离` 逐位成立（见
      `perfect_gap`），账本与 A9 语义不变。
    选 σ∘线性而不是别的曲线，是因为它**不引入任何新参数**：唯一要决定的是
    "负半段折成 0"，而那是"0 = 打平免费基线"这个既有锚点的直接推论。

覆盖：**不进分数**
    未覆盖的命题不进分子分母（`PQS` = "在它能报的范围内有多准"）；
    另给 `PQS_full = PQS·(1 − G)`（"只用这一家覆盖全部需求"的责任分）与 `G`。

离完美：三项精确对账（先把每维还原到 0–100 尺度）
    `100 − PQS = α·(D_T,bias + D_T,spread) + (1−α)·D_P`，
    其中 `D_T,bias`、`D_T,spread` 已含 σ 压缩（`E_T<1` 时与旧口径逐位相同）、
    `D_P = 100·(1 − s_P) = 50·(1 − U)`。
    观测噪声与可预报性只做**披露**，不做减法（`docs/.../§2.7` 解释了为什么
    "可达上限 = 100 − P0"这种写法在数学上闭不住）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

import numpy as np

from .reference_v10 import (
    CliperSpec,
    OBS_NOISE_TEMP_C,
    default_spec,
    tau2_by_lead,
    validate_flatness,
)

SCHEME_VERSION = "skill-v10"

#: 降水阈值（小时 / 日）。与 v9 保持同一组档位，便于同屏对照；但**语义不同**：
#: v9 用它做加权 Brier 损失比，v10 用它做有界列联表效用。
HOURLY_THRESHOLDS: tuple[float, ...] = (0.1, 1.0, 2.5, 8.0, 16.0)
DAILY_THRESHOLDS: tuple[float, ...] = (1.0, 10.0, 25.0, 50.0, 100.0)
#: 各档价值权重。毛毛雨档压到 0.10，让"谁更少下毛毛雨"不再主导（CS F3）。
#: **这是显式价值判断**，不是从数据估计；改它不破坏任何性质。
HOURLY_THRESHOLD_WEIGHTS: tuple[float, ...] = (0.10, 0.25, 0.25, 0.25, 0.15)
DAILY_THRESHOLD_WEIGHTS: tuple[float, ...] = (0.10, 0.25, 0.25, 0.25, 0.15)

DEFAULT_LEAD_WEIGHTS: tuple[tuple[int, int, float], ...] = (
    (1, 3, 1.0), (4, 7, 0.7), (8, 14, 0.4), (15, 16, 0.2))

#: 截断判定：0.5 是离散概率预报的贝叶斯最优判定，也是"相对永远报晴等价"的
#: 唯一选择（见设计文档 §2.2）。
DETECT_THRESHOLD = 0.5

#: L*（可信提前量）的判定门槛：`PQS` 的 90% CI 下界仍大于该值的最远天数。
DEFAULT_L_STAR_FLOOR = 25.0


@dataclass(frozen=True)
class V10Config:
    """冻结的度量常量。每一项都写进 `meta`，改任何一项都会改变口径版本。"""

    alpha: float = 0.5
    lead_weights: tuple[tuple[int, int, float], ...] = DEFAULT_LEAD_WEIGHTS
    track_weight_hourly: float = 1.0
    track_weight_daily: float = 1.0
    hourly_thresholds: tuple[float, ...] = HOURLY_THRESHOLDS
    daily_thresholds: tuple[float, ...] = DAILY_THRESHOLDS
    hourly_threshold_weights: tuple[float, ...] = HOURLY_THRESHOLD_WEIGHTS
    daily_threshold_weights: tuple[float, ...] = DAILY_THRESHOLD_WEIGHTS
    min_sample: int = 5
    board_min_evidence_n: int = 200
    min_independent_events: int = 30
    min_event_stations: int = 2
    bootstrap_runs: int = 2000
    seed: int = 20261129
    l_star_floor: float = DEFAULT_L_STAR_FLOOR
    obs_noise_temp_c: float = OBS_NOISE_TEMP_C

    def lead_weight(self, lead: int) -> float:
        for lo, hi, w in self.lead_weights:
            if lo <= int(lead) <= hi:
                return float(w)
        return float(self.lead_weights[-1][2]) if self.lead_weights else 1.0

    def thresholds(self, track: str) -> tuple[float, ...]:
        return (self.hourly_thresholds if track == "hourly"
                else self.daily_thresholds)

    def threshold_weights(self, track: str) -> tuple[float, ...]:
        return (self.hourly_threshold_weights if track == "hourly"
                else self.daily_threshold_weights)

    def track_weight(self, track: str) -> float:
        return (self.track_weight_hourly if track == "hourly"
                else self.track_weight_daily)


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _thr_key(thr: float) -> str:
    return f"{float(thr):g}"


# ------------------------------------------------------------------ 温度格


def _temp_cell(cell: dict, track: str, min_sample: int
               ) -> tuple[float, float, int] | None:
    """一个温度格的 `(sse, n, ok)`，sse = Σ(F−O)²（由 rmse²·n 复原）。

    日轨取日最高/日最低两半平均；**缺一半只作废那一半**（v9 是整个格作废，
    对只报最高温的源不公平）。
    """
    if track == "hourly":
        t = cell.get("t") or {}
        n = _f(t.get("n"))
        rmse = _f(t.get("rmse"))
        if n is None or rmse is None or n < min_sample:
            return None
        return (rmse * rmse * n, n, 1)
    sse = 0.0
    n_tot = 0
    halves = 0
    for half in ("max", "min"):
        t = (cell.get("t") or {}).get(half) or {}
        n = _f(t.get("n"))
        rmse = _f(t.get("rmse"))
        if n is None or rmse is None or n < min_sample:
            continue
        sse += rmse * rmse * n
        n_tot += n
        halves += 1
    if halves == 0:
        return None
    return (sse / halves, n_tot / halves, halves)


def _temp_bias(cell: dict, track: str) -> tuple[float, float] | None:
    """`(bias² , spread²)` 的可加来源：由 `mbe` 与 `rmse` 复原。

    `mse = bias² + spread²` 严格成立（逐格用 mbe 与 rmse 复原），
    因此账本可以精确对账。
    """
    if track == "hourly":
        t = cell.get("t") or {}
        rmse, mbe, n = _f(t.get("rmse")), _f(t.get("mbe")) or 0.0, _f(t.get("n"))
        if rmse is None or not n:
            return None
        mse = rmse * rmse
        return (mbe * mbe, max(0.0, mse - mbe * mbe))
    b2 = s2 = 0.0
    got = 0
    for half in ("max", "min"):
        t = (cell.get("t") or {}).get(half) or {}
        rmse, mbe = _f(t.get("rmse")), _f(t.get("mbe")) or 0.0
        if rmse is None:
            continue
        mse = rmse * rmse
        b2 += mbe * mbe
        s2 += max(0.0, mse - mbe * mbe)
        got += 1
    return (b2 / got, s2 / got) if got else None


# ------------------------------------------------------------------ 降水格


def _precip_counts(cell: dict, track: str, cfg: V10Config
                   ) -> tuple[dict[str, tuple[int, int, int, int]], int] | None:
    """逐阈值 2×2 计数 `(h, fa, mi, E)` 与样本量 n。

    优先用块缓存里的 `p.v9.occ`（`[h, fa, mi, cn]` 四元组）。**注意**：缓存里
    的 `occ_ref` 是「永远报晴」的误分类率，把它当 `E` 是错的（那是
    `(h+mi)/n` 而非事件数），所以这里**只用 `h/fa/mi/cn`**，`E` 单独算。

    缓存缺 `occ` 时退回 `occ_terms`（每档 `[loss, ref]`），此时无法拆出 `E`，
    用 `h + mi` 近似（对同一批样本两者等价，因为 `mi/ref` 关系只在同一 n 上成立）。
    """
    p = cell.get("p") or {}
    v9 = p.get("v9") or {}
    n = _f(v9.get("n"))
    if n is None:
        n = _f(p.get("n"))
    if n is None or n < cfg.min_sample:
        return None
    thrs = cfg.thresholds(track)
    occ = v9.get("occ") or {}
    terms = v9.get("occ_terms") or {}
    out: dict[str, tuple[int, int, int, int]] = {}
    for thr in thrs:
        key = _thr_key(thr)
        cnt = occ.get(key)
        if cnt and len(cnt) >= 3:
            h, fa, mi = int(cnt[0]), int(cnt[1]), int(cnt[2])
            # E（观测事件数）= h + mi，二者都只来自同一批配对样本
            out[key] = (h, fa, mi, h + mi)
            continue
        term = terms.get(key)
        if term and len(term) >= 2:
            loss, ref = float(term[0]), float(term[1])
            # loss=(fa+mi)/n, ref=(h+mi)/n ⇒ 无法拆 h/fa，但可给出 E=(h+mi)
            E = int(round(ref * n))
            out[key] = (0, int(round(max(0.0, loss * n - E))), E, E)
    return (out, int(n)) if out else None


def precip_utility(counts: dict[str, tuple[int, int, int, int]],
                   thrs: Iterable[float],
                   weights: Iterable[float]) -> dict[str, Any]:
    """有界列联表效用 `U = Σω_k·(h−fa)/(h+mi+fa) / Σω`。

    返回明细，便于审计"哪一档拖了后腿"。
    """
    num = den = 0.0
    detail: dict[str, dict[str, float]] = {}
    for thr, w in zip(thrs, weights):
        key = _thr_key(thr)
        tup = counts.get(key)
        if not tup:
            continue
        h, fa, mi, E = tup
        n_hit = h + mi                       # 该档的观测事件数
        if n_hit <= 0 and fa <= 0:
            continue
        # 分母 = 该档"任务总量" = 观测事件（h+mi）+ 报出的空报（fa）。
        # 注意**不能**再用缓存里的 E（=h+mi）加到分子分母上，那会把事件数算两遍，
        # 令完美预报只到 0.5 —— 设计文档里的 `h+fa+E` 写法在 E ≡ h+mi 时即此式。
        tot = n_hit + fa
        u = (h - fa) / tot if tot > 0 else 0.0
        num += float(w) * u
        den += float(w)
        detail[key] = {"h": float(h), "fa": float(fa), "mi": float(mi),
                       "E": float(n_hit), "u": round(float(u), 6),
                       "omega": float(w)}
    if den <= 0:
        return {"U": None, "detail": {}}
    return {"U": num / den, "detail": detail}


# ------------------------------------------------------------------ 面板抽取


def _lead_range(panel: dict, track: str) -> int:
    """该轨道在面板里实际出现过的最大天桶（避免按 16 天硬编码）。"""
    mx = 0
    for per_track in (panel.get("cells") or {}).values():
        for model_cells in ((per_track or {}).get(track) or {}).values():
            for lead in model_cells:
                try:
                    mx = max(mx, int(lead))
                except (TypeError, ValueError):
                    continue
    return mx


@dataclass
class _TrackCells:
    """一个轨道的逐格原料，形状统一为 `(M, K, L)`。"""

    sse: np.ndarray          # 温度 Σ(F−O)²
    n: np.ndarray            # 温度样本量
    ok_t: np.ndarray         # 温度可用
    bias2: np.ndarray        # 温度偏差²（累加用 n 加权）
    spread2: np.ndarray      # 温度残差方差
    util: np.ndarray         # 降水 U
    ok_p: np.ndarray         # 降水可用
    n_p: np.ndarray          # 降水样本量
    events: np.ndarray       # 独立事件数（≥1mm 观测次数）
    detail_p: dict[tuple[int, int, int], dict[str, Any]]


def extract_cells(panel: dict, models: list[str], track: str, leads: int,
                  cfg: V10Config) -> _TrackCells:
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    cells_by_block = panel.get("cells") or {}
    out = _TrackCells(
        sse=np.full((M, K, L), np.nan), n=np.zeros((M, K, L)),
        ok_t=np.zeros((M, K, L), dtype=bool),
        bias2=np.full((M, K, L), np.nan), spread2=np.full((M, K, L), np.nan),
        util=np.full((M, K, L), np.nan), ok_p=np.zeros((M, K, L), dtype=bool),
        n_p=np.zeros((M, K, L)), events=np.zeros((M, K, L)),
        detail_p={},
    )
    for ki, b in enumerate(blocks):
        per_track = (cells_by_block.get(b["key"]) or {}).get(track) or {}
        for mi, m in enumerate(models):
            by_lead = per_track.get(m) or {}
            for lead in range(1, L + 1):
                cell = by_lead.get(str(lead))
                if not cell:
                    continue
                idx = (mi, ki, lead - 1)
                tl = _temp_cell(cell, track, cfg.min_sample)
                if tl is not None:
                    sse, nn, _halves = tl
                    out.sse[idx] = sse
                    out.n[idx] = nn
                    out.ok_t[idx] = True
                    bs = _temp_bias(cell, track)
                    if bs is not None:
                        out.bias2[idx], out.spread2[idx] = bs
                pl = _precip_counts(cell, track, cfg)
                if pl is not None:
                    counts, pn = pl
                    pu = precip_utility(counts, cfg.thresholds(track),
                                        cfg.threshold_weights(track))
                    if pu["U"] is not None:
                        out.util[idx] = pu["U"]
                        out.ok_p[idx] = True
                        out.n_p[idx] = pn
                        key_ev = _thr_key(1.0)
                        ev = counts.get(key_ev)
                        out.events[idx] = float((ev[0] + ev[2]) if ev else 0)
                        out.detail_p[idx] = pu
    return out


# ------------------------------------------------------------------ 聚合


def _track_weights(blocks: list[dict], cfg: V10Config, leads: int) -> np.ndarray:
    """`(K, L)` 的预注册名义权重（块天数/7 × lead 权重）。"""
    lw = np.array([cfg.lead_weight(d) for d in range(1, leads + 1)], dtype=float)
    bw = np.array([max(1.0, float(b.get("days") or 7)) / 7.0 for b in blocks],
                  dtype=float)
    return bw[:, None] * lw[None, :]


def _tau_cell(panel: dict, track: str, blocks: list[dict], leads: int,
              spec: CliperSpec, spec_daily: CliperSpec | None) -> np.ndarray:
    """温度 `τ²` 的 `(K, L)` 数组。目前按 lead 冻结（CLIPER 的方差只依赖 lead），
    但接口保留 station/date 维度，便于后续换成多年标准值而不改调用方。"""
    sp = spec if track == "hourly" else (spec_daily or spec)
    t2 = np.asarray(tau2_by_lead(sp), dtype=float)
    if t2.size < leads:
        last = float(t2[-1]) if t2.size else 1.0
        t2 = np.concatenate([t2, np.full(leads - t2.size, last)])
    return np.repeat(t2[:leads][None, :], len(blocks), axis=0)


def aggregate(temp_cells: _TrackCells, precip_cells: _TrackCells | None,
              w: np.ndarray, tau2: np.ndarray) -> dict[str, Any]:
    """**n-加权先累加、最后作比**。缺测不进分子分母。

    温度：`E_T = Σ w·sse/τ² / Σ w·n`
           —— 分子分母都只由"预注册 ω × **共用**样本量 n"构成。
           **实际聚合权重 = ω·n**（n 在格间不等，所以它 ≠ ω 本身）；
           但 n 与源无关 ⇒ 权重不会被"参照损失"改写，也不会随参评池变化。
           这正是 D3（有效权重 ∝ 名义 × 参照损失）的破法。
    降水：`E_P = Σ w·n_p·U / Σ w·n_p`（`U` 已按事件数自归一）。
    """
    M = temp_cells.sse.shape[0]
    out: dict[str, np.ndarray] = {}
    ww = w[None, :, :]

    ok_t = temp_cells.ok_t & np.isfinite(temp_cells.sse) & (tau2[None, :, :] > 0)
    num_t = np.nansum(np.where(ok_t, ww * temp_cells.sse / tau2[None, :, :], 0.0),
                      axis=(1, 2))
    den_t = np.nansum(np.where(ok_t, ww * temp_cells.n, 0.0), axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["E_T"] = np.where(den_t > 0, num_t / den_t, np.nan)
    out["n_T"] = den_t

    if precip_cells is None:
        out["U_P"] = np.full(M, np.nan)
        out["n_P"] = np.zeros(M)
        cov_p = np.zeros(M)
        ok_p = np.zeros_like(ok_t)
        num_p = np.zeros(M)
        den_p = np.zeros(M)
    else:
        ok_p = precip_cells.ok_p & np.isfinite(precip_cells.util)
        num_p = np.nansum(np.where(ok_p, ww * precip_cells.n_p * precip_cells.util,
                                   0.0), axis=(1, 2))
        den_p = np.nansum(np.where(ok_p, ww * precip_cells.n_p, 0.0), axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            out["U_P"] = np.where(den_p > 0, num_p / den_p, np.nan)
        out["n_P"] = den_p

    # 覆盖：已覆盖格的权重占全部命题权的比例（单列，不进分数）
    total_w = float(np.sum(w))
    cov_t = np.nansum(np.where(ok_t, ww, 0.0), axis=(1, 2)) / total_w if total_w else np.zeros(M)
    if precip_cells is not None:
        cov_p = (np.nansum(np.where(ok_p, ww, 0.0), axis=(1, 2)) / total_w
                 if total_w else np.zeros(M))
    else:
        cov_p = np.zeros(M)
    out["coverage_t"] = cov_t
    out["coverage_p"] = cov_p

    # 温度账本：bias² / spread² 的加权未削减率（可精确加回 E_T）
    ok_b = ok_t & np.isfinite(temp_cells.bias2) & np.isfinite(temp_cells.spread2)
    nb = np.nansum(np.where(ok_b, ww * temp_cells.n, 0.0), axis=(1, 2))
    n_bias = np.nansum(np.where(ok_b, ww * temp_cells.n * temp_cells.bias2
                                / tau2[None, :, :], 0.0), axis=(1, 2))
    n_spread = np.nansum(np.where(ok_b, ww * temp_cells.n * temp_cells.spread2
                                  / tau2[None, :, :], 0.0), axis=(1, 2))
    # 账本必须与发布分同一泛函：σ 压缩后 E_T>1 的"超出部分"不再计账，
    # 因此 D_T_bias = 100·(1−S_T) − D_T_spread 且下限 0（见 `_score`）。
    with np.errstate(invalid="ignore", divide="ignore"):
        d_spread = np.where(nb > 0, 100.0 * n_spread / nb, np.nan)
        d_total = np.where(den_t > 0, 100.0 * (1.0 - temp_skill(num_t / den_t)), np.nan)
        out["D_T_spread"] = d_spread
        out["D_T_bias"] = np.where(np.isfinite(d_spread),
                                   np.clip(d_total - d_spread, 0.0, None), np.nan)
        out["D_T"] = d_total

    out["D_P"] = 100.0 * (1.0 - precip_skill(out["U_P"]))
    out["events"] = (np.nansum(np.where(ok_p, precip_cells.events, 0.0), axis=(1, 2))
                     if precip_cells is not None else np.zeros(M))
    return out


def temp_skill(e_t: Any) -> np.ndarray:
    """温度维的归一技能 `S_T = σ(E_T) = max(0, 1 − E_T)` ∈ [0, 1]。

    `E_T ≤ 1` ⇔ 不比 CLIPER 差，这一段与旧口径的 `(1 − E_T)` 逐位相同；
    `E_T > 1`（比免费基线还差）折到 0 —— 见模块 docstring "为什么是 σ∘线性"。
    """
    return np.clip(1.0 - np.asarray(e_t, dtype=float), 0.0, None)


def precip_skill(u_p: Any) -> np.ndarray:
    """降水维的归一技能 `s_P = (1 + U)/2` ∈ [0, 1]。

    `U = −1`（全部空报、零命中）⇒ 0；`U = 0`（与永远报晴等价）⇒ 50；
    `U = +1`（完美）⇒ 100。归一是必须的：`U` 的两端都由"全部报错/全部报对"
    定义，不归一就无法与温度维同尺相加。
    """
    return np.clip((1.0 + np.asarray(u_p, dtype=float)) / 2.0, 0.0, 1.0)


def perfect_gap(e_t: Any, u_p: Any, alpha: float) -> np.ndarray:
    """离完美的 0–100 距离 `100 − PQS`（与 `_score` 同一泛函，供账本使用）。"""
    a = np.clip(np.asarray(alpha, dtype=float), 0.0, 1.0)
    return 100.0 * (a * (1.0 - temp_skill(e_t)) + (1.0 - a) * (1.0 - precip_skill(u_p)))


def _score(agg: dict[str, np.ndarray], alpha: float) -> dict[str, np.ndarray]:
    """把聚合量变成发布分。两维各自先归一（`temp_skill` / `precip_skill`）、
    再凸混合，因此结果恒在 `[0, 100]`，负半段被折到 0（见模块 docstring）。"""
    with np.errstate(invalid="ignore"):
        s_t = temp_skill(agg["E_T"])
        s_p = precip_skill(agg["U_P"])
        pqs = 100.0 * (alpha * s_t + (1.0 - alpha) * s_p)
    return {"pqs_t": 100.0 * s_t, "pqs_p": 100.0 * s_p, "pqs": pqs}


def combine_tracks(a: dict[str, Any] | None, b: dict[str, Any] | None,
                   wa: float, wb: float) -> dict[str, Any] | None:
    """两条轨道按轨道权重合成。**缺一条轨道不折算成 0**：只按另一条报分，
    并把覆盖标记出来（缺测 ≠ 0 技能，A8）。"""
    if a is None and b is None:
        return None
    if a is None:
        return dict(b)  # type: ignore[return-value]
    if b is None:
        return dict(a)
    out: dict[str, Any] = {}
    num_keys = ("num_t", "den_t", "num_p", "den_p", "n_T", "n_P",
                "num_bias", "num_spread", "cov_w", "tot_w")
    for k in num_keys:
        out[k] = wa * np.asarray(a.get(k, 0.0)) + wb * np.asarray(b.get(k, 0.0))
    return out


def compose_from_aggregates(agg_h: dict[str, np.ndarray],
                            agg_d: dict[str, np.ndarray] | None,
                            cfg: V10Config) -> dict[str, np.ndarray]:
    """小时/日两轨按轨道权重合成**损失**（不是合成分数），再统一作比。

    这是"先累加后作比"的正确落地：合成必须在分子分母层面做，不能对 SS 取平均。
    """
    wh, wd = cfg.track_weight_hourly, cfg.track_weight_daily
    if agg_d is None:
        return agg_h
    out: dict[str, np.ndarray] = {}
    nh, nd = agg_h["n_T"], agg_d["n_T"]
    num_h = agg_h["E_T"] * nh
    num_d = agg_d["E_T"] * nd
    tot_n = np.where(np.isfinite(nh) & np.isfinite(nd), wh * nh + wd * nd,
                     np.where(np.isfinite(nh), wh * nh, np.where(np.isfinite(nd), wd * nd, np.nan)))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["E_T"] = np.where(tot_n > 0,
                              (wh * np.nan_to_num(num_h) + wd * np.nan_to_num(num_d)) / tot_n,
                              np.nan)
    ph, pd = agg_h["n_P"], agg_d["n_P"]
    up_h = agg_h["U_P"] * ph
    up_d = agg_d["U_P"] * pd
    tot_p = np.where(np.isfinite(ph) & np.isfinite(pd), wh * ph + wd * pd,
                     np.where(np.isfinite(ph), wh * ph, np.where(np.isfinite(pd), wd * pd, np.nan)))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["U_P"] = np.where(tot_p > 0,
                              (wh * np.nan_to_num(up_h) + wd * np.nan_to_num(up_d)) / tot_p,
                              np.nan)
    out["n_T"] = tot_n
    out["n_P"] = tot_p
    out["coverage_t"] = np.nanmax(np.vstack([wh * agg_h["coverage_t"],
                                             wd * agg_d["coverage_t"]]), axis=0) / (wh + wd)
    out["coverage_p"] = np.nanmax(np.vstack([wh * agg_h["coverage_p"],
                                             wd * agg_d["coverage_p"]]), axis=0) / (wh + wd)
    # 账本三项同样按 n 合成
    for key in ("D_T_bias", "D_T_spread"):
        bh, bd = agg_h.get(key), agg_d.get(key)
        if bh is None or bd is None:
            out[key] = np.full_like(out["E_T"], np.nan)
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            out[key] = np.where(
                tot_n > 0,
                (wh * np.nan_to_num(bh * nh) + wd * np.nan_to_num(bd * nd)) / tot_n,
                np.nan)
    with np.errstate(invalid="ignore"):
        out["D_T"] = 100.0 * (1.0 - temp_skill(out["E_T"]))
        out["D_T_bias"] = np.where(
            np.isfinite(out["D_T_bias"]),
            np.clip(out["D_T"] - np.nan_to_num(out["D_T_spread"]), 0.0, None),
            np.nan)
    out["D_P"] = 100.0 * (1.0 - precip_skill(out["U_P"]))
    out["events"] = np.asarray(agg_h["events"]) + np.asarray(
        agg_d["events"] if "events" in agg_d else 0.0)
    return out


# ------------------------------------------------------- 逐时效 / bootstrap / 发布


def _per_lead_scores(cells: _TrackCells, w: np.ndarray, tau2: np.ndarray,
                     cfg: V10Config) -> dict[str, np.ndarray]:
    """逐天桶的 `PQS_T / PQS_P`，`(M, L)`。用于 `L*`（可信提前量）与逐时效曲线。"""
    M, _K, L = cells.sse.shape
    ok_t = cells.ok_t & np.isfinite(cells.sse) & (tau2[None, :, :] > 0)
    num_t = np.nansum(np.where(ok_t, w[None, :, :] * cells.sse / tau2[None, :, :],
                               0.0), axis=1)
    den_t = np.nansum(np.where(ok_t, w[None, :, :] * cells.n, 0.0), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        e_t = np.where(den_t > 0, num_t / den_t, np.nan)
    ok_p = cells.ok_p & np.isfinite(cells.util)
    num_p = np.nansum(np.where(ok_p, w[None, :, :] * cells.n_p * cells.util, 0.0),
                      axis=1)
    den_p = np.nansum(np.where(ok_p, w[None, :, :] * cells.n_p, 0.0), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u_p = np.where(den_p > 0, num_p / den_p, np.nan)
    s_t, s_p = temp_skill(e_t), precip_skill(u_p)
    return {"pqs_t": 100.0 * s_t, "pqs_p": 100.0 * s_p,
            "pqs": 100.0 * (cfg.alpha * s_t + (1.0 - cfg.alpha) * s_p)}


def _bootstrap_blocks(agg_h: dict[str, np.ndarray],
                      agg_d: dict[str, np.ndarray] | None,
                      cfg: V10Config) -> np.ndarray | None:
    """按 7 天块重采样，返回 `(B, M)` 的 `PQS` 分布。

    这里做的是**块级**重采样：把每块的加权分子/分母当作可加统计量，
    重采样块后重新作比（**点估计与 bootstrap 用同一泛函**）。
    """
    blocks = agg_h.get("block_num") if isinstance(agg_h, dict) else None
    den = agg_h.get("block_den") if isinstance(agg_h, dict) else None
    if blocks is None or den is None:
        return None
    # block_num/block_den: (M, K, 2) 最后一位 0=温度、1=降水
    bn = np.asarray(blocks, dtype=float)
    bd = np.asarray(den, dtype=float)
    K = bn.shape[1]
    rng = np.random.default_rng(int(cfg.seed))
    B = max(1, int(cfg.bootstrap_runs))
    idx = rng.integers(0, K, size=(B, K))
    # (B, M, 2)
    oh = _onehot(idx, K)
    num_b = np.einsum("bk,mkc->bmc", oh, bn)
    den_b = np.einsum("bk,mkc->bmc", oh, bd)
    with np.errstate(invalid="ignore", divide="ignore"):
        e_t = np.where(den_b[:, :, 0] > 0, num_b[:, :, 0] / den_b[:, :, 0], np.nan)
        u_p = np.where(den_b[:, :, 1] > 0, num_b[:, :, 1] / den_b[:, :, 1], np.nan)
    return 100.0 * (cfg.alpha * temp_skill(e_t) + (1.0 - cfg.alpha) * precip_skill(u_p))


def _onehot(idx: np.ndarray, k: int) -> np.ndarray:
    """`(B, K)` 的块索引 → `(B, K)` 的计数矩阵（每行 = 该次重采样各块被抽中的次数）。"""
    out = np.zeros((idx.shape[0], int(k)), dtype=float)
    for b in range(idx.shape[0]):
        np.add.at(out[b], idx[b], 1.0)
    return out


def _summarize(pqs_boot: np.ndarray | None, point: np.ndarray,
               models: list[str], alpha: float = 0.10) -> dict[str, dict]:
    """`ci90` / 冠军频率 / 配对 max-T 显著性（与 v9 同语义，便于对照）。"""
    out: dict[str, dict] = {}
    M = len(models)
    if pqs_boot is None:
        for m in models:
            out[m] = {"ci90": None, "champion_pct": None, "p_vs_top": None,
                      "sig_vs_top": None}
        return out
    finite = np.isfinite(pqs_boot)
    for mi, m in enumerate(models):
        vals = pqs_boot[:, mi][finite[:, mi]]
        ci = None
        if vals.size >= max(5, pqs_boot.shape[0] // 10):
            lo, hi = np.percentile(vals, [5, 95])
            ci = [round(float(lo), 2), round(float(hi), 2)]
        out[m] = {"ci90": ci, "champion_pct": None, "p_vs_top": None,
                  "sig_vs_top": None}
    elig = np.isfinite(point)
    if not elig.any():
        return out
    top_i = int(np.nanargmax(np.where(elig, point, -np.inf)))
    c = np.where(elig[None, :], pqs_boot, np.nan)
    best = np.where(np.isfinite(c), np.round(c, 6), -np.inf).argmax(axis=1)
    counted = int(np.isfinite(c).any(axis=1).sum())
    if counted:
        for mi, m in enumerate(models):
            out[m]["champion_pct"] = round(
                100.0 * float((best == mi).sum()) / counted, 1)
    out[models[top_i]]["sig_vs_top"] = True
    diff = pqs_boot[:, top_i][:, None] - pqs_boot
    with np.errstate(invalid="ignore", divide="ignore"):
        centers = np.nanmean(diff, axis=0)
        sds = np.nanstd(diff, axis=0, ddof=1)
        z = (diff - centers[None, :]) / sds[None, :]
        t_max = np.nanmax(np.abs(z), axis=1)
    good = np.isfinite(t_max)
    if good.sum() >= 20:
        tm = t_max[good]
        for mi, m in enumerate(models):
            if mi == top_i or not elig[mi]:
                continue
            if not np.isfinite(sds[mi]) or sds[mi] <= 0:
                continue
            t_obs = abs(centers[mi]) / sds[mi]
            p = (int((tm >= t_obs).sum()) + 1) / (int(tm.size) + 1)
            out[m]["p_vs_top"] = round(float(p), 4)
            out[m]["sig_vs_top"] = bool(p <= alpha)
    return out


def tiers(point: np.ndarray, ci: list[list[float] | None],
          models: list[str], min_index: int | None = None) -> list[str]:
    """**梯队**：从高到低扫描，与当前梯队首位"配对差 CI 含 0"的并入同梯队。

    只发梯队不发 1..N 全序，是三家报告都同意的做法：v9 的相邻名次大多不可分，
    全序会被过度解读。
    """
    order = [i for i in np.argsort(-np.where(np.isfinite(point), point, -np.inf))
             if np.isfinite(point[i])]
    labels = ["?"] * len(models)
    if not order:
        return ["未公布"] * len(models)
    level = 0
    anchor = order[0]
    for pos, i in enumerate(order):
        a_ci, b_ci = ci[anchor] if anchor < len(ci) else None, \
            ci[i] if i < len(ci) else None
        overlapped = True
        if a_ci and b_ci:
            overlapped = not (b_ci[1] < a_ci[0])
        if pos > 0 and not overlapped:
            level += 1
            anchor = i
        labels[i] = chr(ord("A") + min(level, 25))
    for i in range(len(models)):
        if not np.isfinite(point[i]):
            labels[i] = "—"
    return labels


def lead_star(per_lead: dict[str, np.ndarray], ci_by_lead: dict[str, list] | None,
              mi: int, cfg: V10Config) -> int | None:
    """可信提前量 `L*`：`PQS` 的（近似）下界仍高于门槛的最远天数。

    没有逐时效 CI 时退化为"逐时效 `PQS` 仍 > 门槛"的最远天数（保守）。
    """
    pqs_l = per_lead.get("pqs")
    if pqs_l is None:
        return None
    row = pqs_l[mi]
    floor = float(cfg.l_star_floor)
    best = None
    for li in range(row.size):
        v = row[li]
        if not np.isfinite(v) or v <= floor:
            break
        lo = v
        if ci_by_lead:
            ci = (ci_by_lead.get(str(li + 1)) or [None] * 1)
            cand = ci[mi] if mi < len(ci) else None
            if cand:
                lo = float(cand[0])
        if lo > floor:
            best = li + 1
        else:
            break
    return best


def score_panel(panel: dict, models: list[str], hourly_leads: int,
                daily_leads: int, cfg: V10Config | None = None,
                *, spec: CliperSpec | None = None,
                spec_daily: CliperSpec | None = None,
                hourly_only: bool = False) -> dict:
    """对整张分块面板算 skill-v10 全部榜与诊断（与 `score_v9.score_panel` 同形）。

    返回：
      boards:      {"hourly"/"daily"/"all": {model: {...}}}
      lead_boards: {"hourly:1d" ..., "all:16d": {model: {...}}}
      meta:        口径/权重/阈值/参照摘要 + A7 自检结果
      point_scores:{track: np.array}
      trend:       {"hourly"/"daily"/"all": {"overall"/"temp"/"precip":
                   {model: {"1d": PQS, ...}}}}，与 lead_boards 同源、不做展示缩放
    """
    cfg = cfg or V10Config()
    if spec is None:
        spec = default_spec(max(int(hourly_leads), int(daily_leads)))
    if spec_daily is None:
        spec_daily = spec
    blocks = panel.get("blocks") or []
    K = len(blocks)
    H, D = int(hourly_leads), int(daily_leads)

    hc = extract_cells(panel, models, "hourly", H, cfg)
    dc = extract_cells(panel, models, "daily", D, cfg) if D else hc
    w_h = _track_weights(blocks, cfg, H)
    w_d = _track_weights(blocks, cfg, D) if D else w_h
    tau_h = _tau_cell(panel, "hourly", blocks, H, spec, spec_daily)
    tau_d = _tau_cell(panel, "daily", blocks, D, spec, spec_daily) if D else tau_h

    agg_h = aggregate(hc, hc, w_h, tau_h)  # 小时轨：温度与降水同源同批样本
    agg_d = aggregate(dc, dc, w_d, tau_d) if D else None
    agg_all = compose_from_aggregates(agg_h, agg_d, cfg)

    def _block_arrays(cells: _TrackCells, w: np.ndarray, tau2: np.ndarray):
        """把加权分子/分母摊到块上，供 bootstrap 使用。返回 (M,K,2) 两对。"""
        ok_t = cells.ok_t & np.isfinite(cells.sse) & (tau2[None] > 0)
        num_t = np.nansum(np.where(ok_t, w[None] * cells.sse / tau2[None], 0.0), axis=2)
        den_t = np.nansum(np.where(ok_t, w[None] * cells.n, 0.0), axis=2)
        ok_p = cells.ok_p & np.isfinite(cells.util)
        num_p = np.nansum(np.where(ok_p, w[None] * cells.n_p * cells.util, 0.0), axis=2)
        den_p = np.nansum(np.where(ok_p, w[None] * cells.n_p, 0.0), axis=2)
        return (np.stack([num_t, num_p], axis=2),
                np.stack([den_t, den_p], axis=2))

    bn_h, bd_h = _block_arrays(hc, w_h, tau_h)
    if D:
        bn_d, bd_d = _block_arrays(dc, w_d, tau_d)
        wh, wd = cfg.track_weight_hourly, cfg.track_weight_daily
        bn_all = wh * bn_h + wd * bn_d
        bd_all = wh * bd_h + wd * bd_d
    else:
        bn_all, bd_all = bn_h, bd_h

    boots = {}
    for name, bn, bd in (("hourly", bn_h, bd_h), ("all", bn_all, bd_all)):
        boots[name] = _bootstrap_blocks({"block_num": bn, "block_den": bd}, None, cfg)
    if D:
        boots["daily"] = _bootstrap_blocks({"block_num": bn_d, "block_den": bd_d},
                                          None, cfg)
    else:
        boots["daily"] = boots["hourly"]

    per_lead = {
        "hourly": _per_lead_scores(hc, w_h, tau_h, cfg),
        "all": _per_lead_scores(hc, w_h, tau_h, cfg),
    }
    if D:
        per_lead["daily"] = _per_lead_scores(dc, w_d, tau_d, cfg)
    else:
        per_lead["daily"] = per_lead["hourly"]

    aggs = {"hourly": agg_h, "daily": agg_d if D else agg_h, "all": agg_all}
    boards: dict[str, dict[str, dict]] = {}
    for track in ("hourly", "daily", "all"):
        agg = aggs[track]
        if agg is None:
            boards[track] = {}
            continue
        sc = _score(agg, cfg.alpha)
        boot = boots.get(track)
        boot_point = (np.nanmean(boot, axis=0) if boot is not None else sc["pqs"])
        summ = _summarize(boot, boot_point, models)
        cis = [summ[m]["ci90"] for m in models]
        lab = tiers(sc["pqs"], cis, models)
        # 覆盖与责任分（覆盖不进 PQS）
        cov_t = np.asarray(agg["coverage_t"], dtype=float)
        cov_p = np.asarray(agg["coverage_p"], dtype=float)
        cov = 0.5 * (np.nan_to_num(cov_t) + np.nan_to_num(cov_p))
        pqs_full = sc["pqs"] * cov
        rows: dict[str, dict] = {}
        for mi, m in enumerate(models):
            v = sc["pqs"][mi]
            qualified = bool(np.isfinite(v) and cov[mi] >= 0.0)
            rows[m] = {
                "score": round(float(v), 2) if qualified else None,
                "score_raw": round(float(v), 2) if np.isfinite(v) else None,
                "temp_score": round(float(sc["pqs_t"][mi]), 2),
                "precip_score": round(float(sc["pqs_p"][mi]), 2),
                "temp_score_raw": round(float(sc["pqs_t"][mi]), 2),
                "precip_score_raw": round(float(sc["pqs_p"][mi]), 2),
                "in_range_score": (round(float(v), 2) if np.isfinite(v) else None),
                "in_range_temp_score": (round(float(sc["pqs_t"][mi]), 2)
                                        if np.isfinite(sc["pqs_t"][mi]) else None),
                "in_range_precip_score": (round(float(sc["pqs_p"][mi]), 2)
                                          if np.isfinite(sc["pqs_p"][mi]) else None),
                "score_full": (round(float(pqs_full[mi]), 2)
                               if np.isfinite(pqs_full[mi]) else None),
                "coverage": round(float(cov[mi]), 4),
                "coverage_temp": round(float(np.nan_to_num(cov_t[mi])), 4),
                "coverage_precip": round(float(np.nan_to_num(cov_p[mi])), 4),
                "n_effective": float(agg.get("n_T")[mi] if "n_T" in agg else 0.0),
                "events": float(agg.get("events", np.zeros(len(models)))[mi]),
                # 账本（精确对账）
                "d_temp": round(float(agg["D_T"][mi]), 2),
                "d_temp_bias": round(float(agg["D_T_bias"][mi]), 2),
                "d_temp_spread": round(float(agg["D_T_spread"][mi]), 2),
                "d_precip": round(float(agg["D_P"][mi]), 2),
                # 账本口径的"离完美"（与 D_* 同一泛函，不受发布取整影响）
                "gap_to_perfect": (round(float(perfect_gap(agg["E_T"][mi],
                                                          agg["U_P"][mi], cfg.alpha)), 2)
                                   if np.isfinite(v) else None),
                "tier": lab[mi],
                "ci90": summ[m]["ci90"],
                "champion_pct": summ[m]["champion_pct"],
                "sig_vs_top": summ[m]["sig_vs_top"],
                "p_vs_top": summ[m]["p_vs_top"],
                "l_star": lead_star(per_lead[track], None, mi, cfg),
            }
        boards[track] = rows

    lead_boards: dict[str, dict[str, dict]] = {}
    for track in ("hourly", "daily", "all"):
        pl = per_lead[track]
        for li in range(D if (track == "daily" and D) else H):
            key = f"{track}:{li + 1}d"
            lead_boards[key] = {
                m: {
                    "score": (round(float(pl["pqs"][mi, li]), 2)
                              if np.isfinite(pl["pqs"][mi, li]) else None),
                    "temp_score": (round(float(pl["pqs_t"][mi, li]), 2)
                                   if np.isfinite(pl["pqs_t"][mi, li]) else None),
                    "precip_score": (round(float(pl["pqs_p"][mi, li]), 2)
                                     if np.isfinite(pl["pqs_p"][mi, li]) else None),
                }
                for mi, m in enumerate(models)
            }

    # 报告页的走势线/迷你线与分时效榜必须同源：直接由 lead_boards 转置而来。
    # v10 的 PQS 已经是 [0, 100]（负半段在 `_score` 里折掉），因此不需要
    # skill_display，也不该再叠一层裁剪（那会与榜面分不同源）。
    trend: dict[str, dict[str, dict[str, dict[str, float | None]]]] = {}
    for track in ("hourly", "daily", "all"):
        block: dict[str, dict[str, dict[str, float | None]]] = {
            "overall": {}, "temp": {}, "precip": {}}
        n_lead = D if (track == "daily" and D) else H
        for m in models:
            vals: dict[str, dict[str, float | None]] = {
                "overall": {}, "temp": {}, "precip": {}}
            for li in range(n_lead):
                s = (lead_boards.get(f"{track}:{li + 1}d") or {}).get(m) or {}
                vals["overall"][f"{li + 1}d"] = s.get("score")
                vals["temp"][f"{li + 1}d"] = s.get("temp_score")
                vals["precip"][f"{li + 1}d"] = s.get("precip_score")
            for dim in block:
                block[dim][m] = vals[dim]
        trend[track] = block

    flat = validate_flatness(spec)
    meta = {
        "scheme": SCHEME_VERSION,
        "alpha": float(cfg.alpha),
        "lead_weights": [[int(lo), int(hi), float(w)] for lo, hi, w in cfg.lead_weights],
        "track_weights": {"hourly": cfg.track_weight_hourly,
                          "daily": cfg.track_weight_daily},
        "hourly_thresholds": list(cfg.hourly_thresholds),
        "hourly_threshold_weights": list(cfg.hourly_threshold_weights),
        "daily_thresholds": list(cfg.daily_thresholds),
        "daily_threshold_weights": list(cfg.daily_threshold_weights),
        "min_sample": int(cfg.min_sample),
        "bootstrap_runs": int(cfg.bootstrap_runs),
        "n_blocks": int(K),
        "reference": spec.as_dict(),
        "reference_flatness": flat,
        "obs_noise_temp_c": float(cfg.obs_noise_temp_c),
        "l_star_floor": float(cfg.l_star_floor),
        "definition": (
            "PQS = 100·(α·S_T + (1−α)·s_P)；S_T = max(0, 1−E_T)，"
            "E_T = Σω·n·(MSE/τ²)/Σω·n；s_P = (1+U)/2，"
            "U = Σω_k·(h−fa)/(h+mi+fa)/Σω_k。"
            "两维各自归一后凸混合 ⇒ 值域 [0, 100]。"
            "0=打平或差于免费基线，100=完美；两维的 50 分别对应"
            "\"温度削减一半误差\"与\"降水空报命中相抵\"。"),
        "range": [0.0, 100.0],
        "anchor_notes": {
            "temp": "0=打平 CLIPER；50=误差减半；100=零误差（E_T>1 折到 0）",
            "precip": "0=全部空报零命中；50=与永远报晴等价（U=0）；100=完美",
            "composite": "0=两维都打到下限；100=两维完美",
        },
    }
    return {
        "boards": boards,
        "lead_boards": lead_boards,
        "trend": trend,
        "meta": meta,
        "point_scores": {
            k: np.array([(boards[k].get(m) or {}).get("score_raw") for m in models],
                        dtype=float)
            for k in boards if boards[k]},
    }
