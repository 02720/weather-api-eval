"""skill-v11：单榜综合预报效用分（CFU）。

设计依据：`docs/single-board-cfu-design.md`。本模块是**纯测量内核**，不读写
报告、不依赖任何免费基线，也不产生负分。

一句话定义
==========

对固定目标案例总体 `i=(站, 起报, 有效时, lead, 轨道, 变量)` 和预注册权重
`w_i`：

    u_i ∈ [0, 1]            单案例效用；完美=1，全错/缺报=0
    CFU = 100 · Σ w_i u_i / Σ w_i

* `100`：所有目标案例都完美；
* `50`：平均交付了完美效用的一半（降水二分类的“无信息”也落在 50）；
* `0`：没有交付任何效用（全错或全缺报）；
* 值域恒为 `[0,100]`，不存在负分。

温度
====

    u_T = 1 / (1 + (|F−O| / σ_T)²)

`σ_T=2°C` 是显式的公共价值选择：2°C 误差正好拿 50% 效用。函数单调、有界、
无硬截断——误差 5.1°C 与 50°C 不会都被压成 0。

小时气温、日最高、日最低分别算，再按固定权重合成；缺一个目标类型按 0 效用
进入其自身目标权重，不会被当成“完美”。

降水
====

对每个阈值 θ_k：

    y = 1[O ≥ θ_k]
    p = 1[F ≥ θ_k]       （缺报时该案例效用 0）

单案例 `u_k = 1 − (p−y)²`。若直接平均，干燥气候下“永远报晴”会靠多数类
刷分；因此每个阈值内**先平衡有雨/无雨的总权重**再平均：

    U_k = ½·POD + ½·(1−FAR)

这等价于平衡准确率。完美=1，无信息/恒晴/恒雨=0.5，完全反着报=0。

缺测与覆盖
==========

缺报不是“按基线补位”，而是该案例效用 0，分母保留。于是对任意维度：

    CFU_dim/100 = C_dim × U_cond,dim

其中 `C_dim` 是覆盖份额，`U_cond,dim` 是覆盖内平均效用。`100−CFU` 可精确
分解为“没覆盖到”与“覆盖了但没做到完美”两项。

聚合纪律
========

* 层内先按固定案例权重汇总效用，再按预注册层权重合成；
* 样本量 `n` 只用于覆盖/证据，不进入点估计权重；
* 设计目标数 `n*` 由冻结设计源队列决定，不随本次参评源集合变化；
* 所有源共用同一组活跃阈值、同一组 lead 权重、同一组目标类型权重。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

SCHEME_VERSION = "skill-v11"

HOURLY_THRESHOLDS: tuple[float, ...] = (0.1, 1.0, 2.5, 8.0, 16.0)
DAILY_THRESHOLDS: tuple[float, ...] = (1.0, 10.0, 25.0, 50.0, 100.0)
#: 活跃阈值默认等权。实际影响还取决于该阈值的事件率（平衡后各阈值总权重
#: 相同，但不同阈值覆盖的天气不同）；改 Ω 即口径变更。
HOURLY_THRESHOLD_WEIGHTS: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)
DAILY_THRESHOLD_WEIGHTS: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)


@dataclass(frozen=True)
class CFUConfig:
    """冻结的公共价值参数；改任一项即口径变更。"""

    # 温度 : 降水 的价值权重。
    alpha: float = 0.5
    # 温度效用半衰尺度（°C）：误差等于它时效用 50%。
    sigma_temp_c: float = 2.0
    # lead 需求半衰期（天），用于 1..16 的指数需求权重。
    lead_half_life_days: float = 3.5
    # 小时/日两个任务的价值权重（不是独立证据权重）。
    track_weight_hourly: float = 0.5
    track_weight_daily: float = 0.5
    # 温度三个目标类型的价值权重。
    temp_target_weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    hourly_thresholds: tuple[float, ...] = HOURLY_THRESHOLDS
    daily_thresholds: tuple[float, ...] = DAILY_THRESHOLDS
    hourly_threshold_weights: tuple[float, ...] = HOURLY_THRESHOLD_WEIGHTS
    daily_threshold_weights: tuple[float, ...] = DAILY_THRESHOLD_WEIGHTS
    # 格级最小样本量；小于它按缺测处理。
    min_sample: int = 5
    # 一个阈值进入主分所需的独立观测事件数（设计队列合计）。
    min_events: int = 30
    # bootstrap 次数与随机种子（CI/梯队/L*）。
    bootstrap_runs: int = 500
    seed: int = 20261206
    # L* 的效用门槛：逐 lead 90% 下界仍高于它才算“可信”。
    l_star_floor: float = 50.0

    def thresholds(self, track: str) -> tuple[float, ...]:
        return self.hourly_thresholds if track == "hourly" else self.daily_thresholds

    def threshold_weights(self, track: str) -> np.ndarray:
        w = np.asarray(self.hourly_threshold_weights if track == "hourly"
                       else self.daily_threshold_weights, dtype=float)
        return w if w.size == len(self.thresholds(track)) else np.ones(len(self.thresholds(track)))

    def lead_weights(self, leads: int) -> np.ndarray:
        l = np.arange(1, int(leads) + 1, dtype=float)
        w = np.power(0.5, (l - 1.0) / max(float(self.lead_half_life_days), 1e-9))
        return w / w.sum() if w.sum() > 0 else w

    def track_weights(self) -> tuple[float, float]:
        a, b = max(0.0, float(self.track_weight_hourly)), max(0.0, float(self.track_weight_daily))
        s = a + b
        return (a / s, b / s) if s > 0 else (0.5, 0.5)


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _thr_key(thr: float) -> str:
    return f"{float(thr):g}"


def temp_utility(rmse: Any, sigma: float = 2.0) -> np.ndarray:
    """温度效用 `1/(1+(RMSE/σ)²)`，值域 `(0,1]`。"""
    s = max(float(sigma), 1e-9)
    return 1.0 / (1.0 + np.square(np.asarray(rmse, dtype=float) / s))


def balanced_occurrence_utility(h: Any, fa: Any, e: Any, n_neg: Any) -> np.ndarray:
    """平衡有雨/无雨的二分类效用：`½·H/E + ½·(N−FA)/N`。

    与逐案例 `1−(p−y)²` 在“有雨总权重=无雨总权重”的归一化下完全等价。
    """
    h = np.asarray(h, dtype=float)
    fa = np.asarray(fa, dtype=float)
    e = np.asarray(e, dtype=float)
    n_neg = np.asarray(n_neg, dtype=float)
    pos = np.divide(h, e, out=np.zeros_like(h), where=e > 0)
    neg = np.divide(n_neg - fa, n_neg, out=np.zeros_like(h), where=n_neg > 0)
    both = (e > 0) & (n_neg > 0)
    only_pos = (e > 0) & ~(n_neg > 0)
    only_neg = ~(e > 0) & (n_neg > 0)
    out = np.where(both, 0.5 * pos + 0.5 * neg,
                   np.where(only_pos, pos, np.where(only_neg, neg, 0.0)))
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------- 原料抽取


@dataclass
class _TempRaw:
    """一个温度目标类型的逐格原料。"""

    nt: np.ndarray      # (M,K,L) 独立样本数（只用于证据/诊断）
    rmse: np.ndarray    # (M,K,L)
    has: np.ndarray     # (M,K,L) bool


@dataclass
class _TempContrib:
    util: np.ndarray    # (M,K,L) 单格效用
    cov: np.ndarray     # (M,K,L) 单格覆盖份额
    has: np.ndarray     # (M,K,L) bool


@dataclass
class _PrecipRaw:
    """一个轨道的降水逐阈值原料（只保留 2×2 的充分统计量）。"""

    n: np.ndarray       # (M,K,L) 配对样本量（证据/诊断）
    nt: np.ndarray      # (M,K,L) 独立样本数（证据/诊断）
    H: np.ndarray       # (M,K,L,T) 命中
    FA: np.ndarray      # 空报
    E: np.ndarray       # H+MI（观测事件数）
    NEG: np.ndarray     # n−E（观测非事件数）
    has: np.ndarray     # (M,K,L,T)


@dataclass
class _PrecipContrib:
    H: np.ndarray       # (M,K,L,T) 有预报格的原始命中
    FA: np.ndarray
    E: np.ndarray
    NEG: np.ndarray
    cov: np.ndarray     # (M,K,L,T) 覆盖份额
    has: np.ndarray


def _block_days(panel: dict) -> np.ndarray:
    return np.array([max(1.0, float(b.get("days") or 7)) / 7.0
                     for b in (panel.get("blocks") or [])], dtype=float)


def _extract_temp(panel: dict, models: list[str], track: str, part: str | None,
                  leads: int, min_sample: int) -> _TempRaw:
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    nt = np.zeros((M, K, L))
    rmse = np.full((M, K, L), np.nan)
    has = np.zeros((M, K, L), dtype=bool)
    cells_by_block = panel.get("cells") or {}
    for ki, b in enumerate(blocks):
        per_track = (cells_by_block.get(b["key"]) or {}).get(track) or {}
        for mi, m in enumerate(models):
            by_lead = per_track.get(m) or {}
            for li in range(1, L + 1):
                cell = by_lead.get(str(li))
                if not cell:
                    continue
                t = cell.get("t") or {}
                if track == "daily":
                    t = (t.get(part or "max")) or {}
                n = _f(t.get("n"))
                r = _f(t.get("rmse"))
                if n is None or r is None or n < min_sample:
                    continue
                ne = _f(t.get("n_eff"))
                nt[mi, ki, li - 1] = min(n, ne) if ne is not None and ne > 0 else n
                rmse[mi, ki, li - 1] = r
                has[mi, ki, li - 1] = True
    return _TempRaw(nt=nt, rmse=rmse, has=has)


def _block_day_ratio(panel: dict, models: list[str], track: str) -> np.ndarray:
    """`(M,K)` 的块内日覆盖份额：该源在该块有数据的天数 / 设计队列最全源。

    为什么不按 `n`：块缓存里的 `n` 是**配对记录数**，会被更新频率放大（同一
    目标时次被多个起报轮次重复计数）。更新更勤的源不该因此显得覆盖更全；
    覆盖要回答的是"这个块里的目标日，它有没有给出预报"。

    `panel["stats"][block]["days_h"|"days_d"]` 是分块面板已有的逐源覆盖天数，
    所以直接用；测试夹具没有 stats 时退化为 1（表示"有格子即算覆盖"），
    精确的 lead 级缺席仍由 `has` 承担。
    """
    blocks = panel.get("blocks") or []
    stats = panel.get("stats") or {}
    key = "days_h" if track == "hourly" else "days_d"
    out = np.ones((len(models), len(blocks)))
    if not stats:
        return out
    for ki, b in enumerate(blocks):
        per = (stats.get(b.get("key")) or {}).get(key) or {}
        vals = [float(per.get(m) or 0.0) for m in models]
        best = max(vals) if vals else 0.0
        if best <= 0:
            out[:, ki] = 0.0
            continue
        out[:, ki] = [min(1.0, v / best) if v > 0 else 0.0 for v in vals]
    return out


def _lead_present_any(has: np.ndarray) -> np.ndarray:
    """逐 lead 是否有任何设计源/块提供过数据；`has` 形如 `(M,K,L,...)`。"""
    axis = tuple(i for i in range(has.ndim) if i not in (2,))
    return np.asarray(has, dtype=bool).any(axis=axis)


def _temp_contrib(raw: _TempRaw, cfg: CFUConfig,
                  day_ratio: np.ndarray) -> _TempContrib:
    """温度格的效用与覆盖份额（逐块）。"""
    util = np.where(raw.has, temp_utility(
        np.where(np.isfinite(raw.rmse), raw.rmse, 0.0), cfg.sigma_temp_c), np.nan)
    cov = np.where(raw.has,
                   np.clip(day_ratio[:, :, None], 0.0, 1.0), 0.0)
    return _TempContrib(util=util, cov=cov, has=raw.has)


def _extract_precip(panel: dict, models: list[str], track: str, leads: int,
                    cfg: CFUConfig) -> _PrecipRaw:
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    thrs = cfg.thresholds(track)
    T = len(thrs)
    n = np.zeros((M, K, L))
    nt = np.zeros((M, K, L))
    H = np.zeros((M, K, L, T))
    FA = np.zeros((M, K, L, T))
    E = np.zeros((M, K, L, T))
    NEG = np.zeros((M, K, L, T))
    has = np.zeros((M, K, L, T), dtype=bool)
    cells_by_block = panel.get("cells") or {}
    for ki, b in enumerate(blocks):
        per_track = (cells_by_block.get(b["key"]) or {}).get(track) or {}
        for mi, m in enumerate(models):
            by_lead = per_track.get(m) or {}
            for li in range(1, L + 1):
                cell = by_lead.get(str(li))
                if not cell:
                    continue
                p = cell.get("p") or {}
                v9 = p.get("v9") or {}
                nn = _f(v9.get("n"))
                if nn is None:
                    nn = _f(p.get("n"))
                if nn is None or nn < cfg.min_sample:
                    continue
                ne = _f(p.get("n_eff"))
                n[mi, ki, li - 1] = nn
                nt[mi, ki, li - 1] = min(nn, ne) if ne is not None and ne > 0 else nn
                occ = v9.get("occ") or {}
                for ti, thr in enumerate(thrs):
                    cnt = occ.get(_thr_key(thr))
                    if not cnt or len(cnt) < 3:
                        continue
                    h, fa, mi_ = int(cnt[0]), int(cnt[1]), int(cnt[2])
                    e = h + mi_
                    H[mi, ki, li - 1, ti] = h
                    FA[mi, ki, li - 1, ti] = fa
                    E[mi, ki, li - 1, ti] = e
                    NEG[mi, ki, li - 1, ti] = max(0.0, nn - e)
                    has[mi, ki, li - 1, ti] = True
    return _PrecipRaw(n=n, nt=nt, H=H, FA=FA, E=E, NEG=NEG, has=has)


def _precip_contrib(raw: _PrecipRaw, cfg: CFUConfig,
                    day_ratio: np.ndarray) -> _PrecipContrib:
    cov = np.where(raw.has, day_ratio[:, :, None, None], 0.0)
    return _PrecipContrib(
        H=np.where(raw.has, raw.H, 0.0),
        FA=np.where(raw.has, raw.FA, 0.0),
        E=np.where(raw.has, raw.E, 0.0),
        NEG=np.where(raw.has, raw.NEG, 0.0),
        cov=np.clip(cov, 0.0, 1.0),
        has=raw.has)


# ---------------------------------------------------------------- 分叶点估计


def _temp_contrib_arrays(raw: _TempRaw, contrib: _TempContrib,
                         block_w: np.ndarray, counts: np.ndarray,
                         lead_w: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """温度逐 lead 的服务效用/覆盖/条件效用。

    counts: `(B,K)`，第 0 行是“每块一次”的全样本点估计，其余行是分块
    bootstrap。返回 `(B,M,L)`。缺测块：服务效用 0、覆盖 0、条件效用 0，
    分母仍包含设计块。
    """
    B, K = counts.shape
    M = raw.has.shape[0]
    L = raw.has.shape[2]
    service = np.zeros((B, M, L))
    coverage = np.zeros((B, M, L))
    cond = np.zeros((B, M, L))
    for li in range(L):
        if not (counts.sum(axis=0) > 0).any():
            continue
        w = block_w[None, :] * counts  # (B,K)
        total = w.sum(axis=1)
        good = total > 0
        c = contrib.cov[:, :, li]                         # (M,K)
        u = np.where(contrib.has[:, :, li], contrib.util[:, :, li], 0.0)
        cu = c * u
        num = np.einsum("bk,mk->bm", w, cu)
        cov_num = np.einsum("bk,mk->bm", w, c)
        service[:, :, li] = np.where(good[:, None],
                                     num / np.where(good, total, 1.0)[:, None],
                                     0.0)
        coverage[:, :, li] = np.where(good[:, None],
                                      cov_num / np.where(good, total, 1.0)[:, None],
                                      0.0)
        cond[:, :, li] = np.where(cov_num > 0,
                                  num / np.where(cov_num > 0, cov_num, 1.0), 0.0)
    return (np.clip(service, 0.0, 1.0),
            np.clip(coverage, 0.0, 1.0),
            np.clip(cond, 0.0, 1.0))


def _precip_leaf_arrays(raw: _PrecipRaw, contrib: _PrecipContrib,
                        active: np.ndarray, block_w: np.ndarray,
                        counts: np.ndarray
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """降水逐 lead×阈值 的服务效用/覆盖/条件效用，返回 `(B,M,L,T)`。

    条件效用 = `½·POD + ½·(1−FAR)`（有雨/无雨等权）；覆盖 = 块内日覆盖份额。
    服务效用 = 覆盖 × 条件效用，因此缺报自然为 0、且服务效用 ≤ 覆盖。
    """
    B, K = counts.shape
    M = raw.has.shape[0]
    L = raw.has.shape[2]
    T = raw.has.shape[3]
    service = np.zeros((B, M, L, T))
    coverage = np.zeros((B, M, L, T))
    cond = np.zeros((B, M, L, T))
    w = block_w[None, :] * counts  # (B,K)
    total = w.sum(axis=1)
    good = total > 0
    for li in range(L):
        for ti in range(T):
            if not active[ti]:
                continue
            c = contrib.cov[:, :, li, ti]                 # (M,K)
            h = contrib.H[:, :, li, ti]
            fa = contrib.FA[:, :, li, ti]
            e = contrib.E[:, :, li, ti]
            neg = contrib.NEG[:, :, li, ti]
            u = balanced_occurrence_utility(h, fa, e, neg)
            u = np.where(contrib.has[:, :, li, ti], u, 0.0)
            cu = c * u
            num = np.einsum("bk,mk->bm", w, cu)
            cov_num = np.einsum("bk,mk->bm", w, c)
            service[:, :, li, ti] = np.where(
                good[:, None], num / np.where(good, total, 1.0)[:, None], 0.0)
            coverage[:, :, li, ti] = np.where(
                good[:, None], cov_num / np.where(good, total, 1.0)[:, None], 0.0)
            cond[:, :, li, ti] = np.where(
                cov_num > 0, num / np.where(cov_num > 0, cov_num, 1.0), 0.0)
    return (np.clip(service, 0.0, 1.0),
            np.clip(coverage, 0.0, 1.0),
            np.clip(cond, 0.0, 1.0))


def _active_thresholds(raw: _PrecipRaw, cfg: CFUConfig) -> np.ndarray:
    """阈值活跃规则（对所有源相同，只由设计队列的观测侧决定）。"""
    T = raw.has.shape[3]
    out = np.zeros(T, dtype=bool)
    for ti in range(T):
        e = float(np.nansum(raw.E[:, :, :, ti]))
        n = float(np.nansum(raw.n[:, :, :]))
        if n <= 0:
            continue
        rate = e / n
        if e >= cfg.min_events and 0.001 <= rate <= 0.999:
            out[ti] = True
    return out


def _temp_lead_weights(raw: _TempRaw, cfg: CFUConfig) -> np.ndarray:
    L = raw.has.shape[2]
    w = cfg.lead_weights(L)
    present = _lead_present_any(raw.has)
    w = np.where(present, w, 0.0)
    return w / w.sum() if w.sum() > 0 else w


def _precip_lead_weights(raw: _PrecipRaw, active: np.ndarray,
                         cfg: CFUConfig) -> np.ndarray:
    L = raw.has.shape[2]
    present = _lead_present_any(raw.has[:, :, :, active]) if active.any() else \
        np.zeros(L, dtype=bool)
    w = cfg.lead_weights(L)
    w = np.where(present, w, 0.0)
    return w / w.sum() if w.sum() > 0 else w


def _temp_dim(service: np.ndarray, coverage: np.ndarray,
              lead_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """跨 lead 合成温度维度；返回 `(service, coverage, cond)`，形状 `(B,M)`。"""
    lw = lead_w[None, None, :]
    total = lw.sum(axis=2)
    s = (service * lw).sum(axis=2) / np.where(total > 0, total, 1.0)
    c = (coverage * lw).sum(axis=2) / np.where(total > 0, total, 1.0)
    cond = np.where(c > 0, s / np.where(c > 0, c, 1.0), 0.0)
    return np.clip(s, 0.0, 1.0), np.clip(c, 0.0, 1.0), np.clip(cond, 0.0, 1.0)


def _precip_dim(service: np.ndarray, coverage: np.ndarray,
                active: np.ndarray, cfg: CFUConfig, track: str,
                lead_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """跨 lead×阈值 合成降水轨道；返回 `(service, coverage, cond)`。"""
    omega = np.asarray(cfg.threshold_weights(track), dtype=float)
    omega = np.where(active, omega, 0.0)
    if omega.sum() <= 0:
        z = np.zeros(service.shape[0:2])
        return z, z.copy(), z.copy()
    omega = omega / omega.sum()
    # (B,M,L,T) -> (B,M,L)
    s_leaf = (service * omega[None, None, None, :]).sum(axis=3)
    c_leaf = (coverage * omega[None, None, None, :]).sum(axis=3)
    lw = lead_w[None, None, :]
    total = lw.sum(axis=2)
    s = (s_leaf * lw).sum(axis=2) / np.where(total > 0, total, 1.0)
    c = (c_leaf * lw).sum(axis=2) / np.where(total > 0, total, 1.0)
    cond = np.where(c > 0, s / np.where(c > 0, c, 1.0), 0.0)
    return np.clip(s, 0.0, 1.0), np.clip(c, 0.0, 1.0), np.clip(cond, 0.0, 1.0)


def _weighted_mean_dim(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                       weights: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对可用维度做固定权重平均；服务/覆盖/条件都按同一组权重。"""
    if not parts:
        raise ValueError("没有可用维度")
    s = np.zeros_like(parts[0][0])
    c = np.zeros_like(parts[0][1])
    sd = np.zeros_like(parts[0][2])
    wsum = 0.0
    for (ss, cc, dd), w in zip(parts, weights):
        s += w * ss
        c += w * cc
        sd += w * cc * dd
        wsum += w
    s = s / wsum if wsum > 0 else s
    c = c / wsum if wsum > 0 else c
    cond = np.where(c > 0, s / np.where(c > 0, c, 1.0), 0.0)
    return np.clip(s, 0.0, 1.0), np.clip(c, 0.0, 1.0), np.clip(cond, 0.0, 1.0)


# ---------------------------------------------------------------- bootstrap 摘要


def _percentile_ci(boot: np.ndarray, alpha: float = 0.10) -> list[list[float] | None]:
    out: list[list[float] | None] = []
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for mi in range(boot.shape[1]):
        vals = boot[:, mi]
        vals = vals[np.isfinite(vals)]
        if vals.size < max(10, boot.shape[0] // 10):
            out.append(None)
        else:
            lo, hi = np.percentile(vals, [lo_q, hi_q])
            out.append([round(float(lo), 2), round(float(hi), 2)])
    return out


def _tiers(point: np.ndarray, boot: np.ndarray) -> list[str]:
    """配对差 CI 梯队：与当前梯队锚点的配对差 CI 含 0 即同梯队。

    不用两个边缘 CI 是否重叠——那会把共享天气波动算两遍，既可能过度合并，
    也可能在共享波动大时过度分开。
    """
    n = point.size
    labels = ["—"] * n
    order = [int(i) for i in np.argsort(-point) if np.isfinite(point[i])]
    if not order:
        return labels
    level = 0
    anchor = order[0]
    labels[anchor] = chr(ord("A"))
    for i in order[1:]:
        diff = boot[:, anchor] - boot[:, i]
        lo, hi = np.percentile(diff, [5, 95])
        if lo <= 0.0 <= hi:
            labels[i] = chr(ord("A") + min(level, 25))
        else:
            level += 1
            anchor = i
            labels[i] = chr(ord("A") + min(level, 25))
    return labels


def _summarize(boot_cfu: np.ndarray, point_cfu: np.ndarray) -> dict[str, Any]:
    cis = _percentile_ci(boot_cfu)
    tiers = _tiers(point_cfu, boot_cfu)
    n_b = boot_cfu.shape[0]
    top = int(np.nanargmax(point_cfu)) if np.isfinite(point_cfu).any() else 0
    champion_pct = []
    for i in range(point_cfu.size):
        share = float(np.mean(np.argmax(boot_cfu, axis=1) == i)) * 100.0
        champion_pct.append(round(share, 1))
    sig = [None] * point_cfu.size
    p_vs_top = [None] * point_cfu.size
    if point_cfu.size > 1:
        diff = boot_cfu[:, top][:, None] - boot_cfu
        for i in range(point_cfu.size):
            if i == top:
                sig[i] = True
                p_vs_top[i] = 0.0
                continue
            d = diff[:, i]
            d = d[np.isfinite(d)]
            if d.size < 10:
                continue
            lo, hi = np.percentile(d, [5, 95])
            sig[i] = bool(lo > 0 or hi < 0)
            p_vs_top[i] = round(float(np.mean(d <= 0)), 4) if np.mean(d) >= 0 else \
                round(float(np.mean(d >= 0)), 4)
    return {"ci90": cis, "tier": tiers, "champion_pct": champion_pct,
            "sig_vs_top": sig, "p_vs_top": p_vs_top}


def _l_star(cfu_lead: np.ndarray, lead_present: np.ndarray,
            floor: float) -> list[int | None]:
    """`L* = max{ℓ: LCB(CFU(1..ℓ)) > floor}`，且 1..ℓ 连续。

    `CFU(1..ℓ)` 是前 ℓ 天逐 lead 效用的等权累计均值（bootstrap 内先累计再取
    分位），不是“逐 lead 下界都过线”。后者会把单天噪声放大成 L* 抖动。
    """
    B, M, L = cfu_lead.shape
    out: list[int | None] = []
    cum = np.zeros((B, M, L))
    for li in range(L):
        if li == 0:
            cum[:, :, li] = cfu_lead[:, :, li]
        else:
            cum[:, :, li] = (cum[:, :, li - 1] * li + cfu_lead[:, :, li]) / (li + 1)
    lo = np.percentile(cum, 5, axis=0)  # (M,L)
    for mi in range(M):
        best = 0
        for li in range(L):
            if not lead_present[li]:
                break
            if lo[mi, li] > floor:
                best = li + 1
            else:
                break
        out.append(best)
    return out


# ---------------------------------------------------------------- 主入口


def score_panel(panel: dict, models: list[str], hourly_leads: int,
                daily_leads: int, cfg: CFUConfig | None = None,
                *, design_models: Sequence[str] | None = None,
                bootstrap: bool = True) -> dict[str, Any]:
    """计算 CFU 单榜。

    参数
    ----
    panel : `{"blocks":[{"key","days",...}], "cells":{key:{track:{model:{lead:cell}}}}}`
        与 `score_v10.score_panel` 的分块面板同构。
    models : 本次要发布的源。
    design_models : 冻结设计队列（决定目标数/活跃阈值/覆盖分母）。
        默认 = models；生产应传全部模型，这样只给子集打分时口径不随子集变化。
    bootstrap : False 时只算点估计（测试用；CI 给 None）。
    """
    cfg = cfg or CFUConfig()
    H, D = int(hourly_leads), int(daily_leads)
    if not models:
        raise ValueError("models 不能为空")
    blocks = panel.get("blocks") or []
    if not blocks:
        raise ValueError("panel 没有 blocks")
    design_models = list(design_models or models)
    same_design = design_models == list(models)
    block_w = _block_days(panel)
    K = len(blocks)

    # ---- 设计侧：目标数、事件率、活跃阈值 ----
    dh = _extract_temp(panel, design_models, "hourly", None, H, cfg.min_sample)
    dmax = _extract_temp(panel, design_models, "daily", "max", D, cfg.min_sample)
    dmin = _extract_temp(panel, design_models, "daily", "min", D, cfg.min_sample)
    dph = _extract_precip(panel, design_models, "hourly", H, cfg)
    dpd = _extract_precip(panel, design_models, "daily", D, cfg)
    active_h = _active_thresholds(dph, cfg)
    active_d = _active_thresholds(dpd, cfg)

    # ---- 评分侧 ----
    if same_design:
        rh, rmax, rmin, rph, rpd = dh, dmax, dmin, dph, dpd
    else:
        rh = _extract_temp(panel, models, "hourly", None, H, cfg.min_sample)
        rmax = _extract_temp(panel, models, "daily", "max", D, cfg.min_sample)
        rmin = _extract_temp(panel, models, "daily", "min", D, cfg.min_sample)
        rph = _extract_precip(panel, models, "hourly", H, cfg)
        rpd = _extract_precip(panel, models, "daily", D, cfg)

    # 覆盖：块内日覆盖份额（逐源）。由设计队列的最全源定义分母，所以只给
    # 子集打分时覆盖口径不随参评池漂移。
    day_ratio_h = _block_day_ratio(panel, models, "hourly")
    day_ratio_d = _block_day_ratio(panel, models, "daily")

    ch = _temp_contrib(rh, cfg, day_ratio_h)
    cmax = _temp_contrib(rmax, cfg, day_ratio_d)
    cmin = _temp_contrib(rmin, cfg, day_ratio_d)
    cph = _precip_contrib(rph, cfg, day_ratio_h)
    cpd = _precip_contrib(rpd, cfg, day_ratio_d)

    # ---- 块重采样：第 0 行固定是“每块一次”的全样本点估计；bootstrap
    # 行从第 1 行起。绝不能拿某一次重采样当点估计。
    identity = np.ones((1, K), dtype=int)
    if bootstrap:
        rng = np.random.default_rng(int(cfg.seed))
        draws = rng.multinomial(K, np.full(K, 1.0 / K),
                                size=max(10, int(cfg.bootstrap_runs)))
        counts = np.vstack([identity, draws])
    else:
        counts = identity
    B = counts.shape[0]

    lead_wh = _temp_lead_weights(dh, cfg)
    lead_wd = _temp_lead_weights(dmax, cfg)
    lead_ph = _precip_lead_weights(dph, active_h, cfg)
    lead_pd = _precip_lead_weights(dpd, active_d, cfg)
    present_h = _lead_present_any(dh.has)
    present_tmax = _lead_present_any(dmax.has)
    present_tmin = _lead_present_any(dmin.has)

    # 温度各目标类型：(B,M,L) 服务/覆盖/条件
    th_s, th_c, th_d = _temp_contrib_arrays(rh, ch, block_w, counts, lead_wh)
    tx_s, tx_c, tx_d = _temp_contrib_arrays(rmax, cmax, block_w, counts, lead_wd)
    tn_s, tn_c, tn_d = _temp_contrib_arrays(rmin, cmin, block_w, counts, lead_wd)

    # 降水各轨道：(B,M,L,T)
    ph_s, ph_c, ph_d = _precip_leaf_arrays(rph, cph, active_h, block_w, counts)
    pd_s, pd_c, pd_d = _precip_leaf_arrays(rpd, cpd, active_d, block_w, counts)

    # 温度目标类型维度
    th = _temp_dim(th_s, th_c, lead_wh)
    tx = _temp_dim(tx_s, tx_c, lead_wd)
    tn = _temp_dim(tn_s, tn_c, lead_wd)
    temp_parts = [th, tx, tn]
    temp_w = list(cfg.temp_target_weights)
    # 日最高/最低任意一侧结构性缺席：只用可用目标，避免全榜被同一个 0 拉低。
    temp = _weighted_mean_dim(temp_parts, temp_w)

    # 降水轨道维度
    ph = _precip_dim(ph_s, ph_c, active_h, cfg, "hourly", lead_ph)
    pd = _precip_dim(pd_s, pd_c, active_d, cfg, "daily", lead_pd)
    precip = _weighted_mean_dim([ph, pd], list(cfg.track_weights()))

    # 总合成
    a = float(cfg.alpha)
    u_t, c_t, cond_t = temp
    u_p, c_p, cond_p = precip
    u_all = np.clip(a * u_t + (1 - a) * u_p, 0.0, 1.0)
    cov_all = np.clip(a * c_t + (1 - a) * c_p, 0.0, 1.0)

    omh = cfg.threshold_weights("hourly")
    omd = cfg.threshold_weights("daily")
    omh = np.where(active_h, omh, 0.0)
    omd = np.where(active_d, omd, 0.0)
    omh = omh / omh.sum() if omh.sum() > 0 else omh
    omd = omd / omd.sum() if omd.sum() > 0 else omd
    ph_lead = (ph_s * omh[None, None, None, :]).sum(axis=3)
    pd_lead = (pd_s * omd[None, None, None, :]).sum(axis=3)
    # 三个发布视图共用同一把 0–100 效用尺：
    #   all    = α·(小时/Tmax/Tmin 等权) + (1−α)·(小时/日 等权)
    #   hourly = α·(小时温度) + (1−α)·(小时降水)
    #   daily  = α·(Tmax/Tmin 等权) + (1−α)·(日降水)
    # 只有 all 是官方排序键；后两个是诊断视图，不构成第二张官方榜。
    # 小时视图：温度=逐小时、降水=小时轨；日视图：温度=Tmax/Tmin 等权、
    # 降水=日轨。两个视图都必须先跨 lead 合成，再与综合视图同尺。
    t_h_s, t_h_c, _ = _temp_dim(th_s, th_c, lead_wh)
    p_h_s, p_h_c, _ = _precip_dim(ph_s, ph_c, active_h, cfg, "hourly", lead_ph)
    t_d_s, t_d_c, _ = _weighted_mean_dim(
        [_temp_dim(tx_s, tx_c, lead_wd), _temp_dim(tn_s, tn_c, lead_wd)],
        [0.5, 0.5])
    p_d_s, p_d_c, _ = _precip_dim(pd_s, pd_c, active_d, cfg, "daily", lead_pd)
    u_hourly = np.clip(a * t_h_s + (1 - a) * p_h_s, 0.0, 1.0)
    cov_hourly = np.clip(a * t_h_c + (1 - a) * p_h_c, 0.0, 1.0)
    u_daily = np.clip(a * t_d_s + (1 - a) * p_d_s, 0.0, 1.0)
    cov_daily = np.clip(a * t_d_c + (1 - a) * p_d_c, 0.0, 1.0)

    # 逐 lead 综合效用：用于 L*。小时轨/日轨各自只在自己的 lead 上有定义。
    Lmax = max(H, D)
    temp_lead_parts = [th_s, tx_s, tn_s]
    temp_lead_w = [float(x) for x in cfg.temp_target_weights]
    temp_lead = np.zeros((B, len(models), Lmax))
    temp_lead_w_sum = np.zeros((B, 1, Lmax))
    for arr, w in zip(temp_lead_parts, temp_lead_w):
        Lp = arr.shape[2]
        temp_lead[:, :, :Lp] += w * arr
        temp_lead_w_sum[:, :, :Lp] += w
    temp_lead = np.where(temp_lead_w_sum > 0,
                         temp_lead / np.where(temp_lead_w_sum > 0,
                                              temp_lead_w_sum, 1.0), 0.0)
    twh, twd = cfg.track_weights()
    precip_lead = np.zeros((B, len(models), Lmax))
    precip_lead[:, :, :H] += twh * ph_lead
    precip_lead[:, :, :D] += twd * pd_lead
    lead_all = np.clip(a * temp_lead + (1 - a) * precip_lead, 0.0, 1.0)
    lead_hourly = np.zeros((B, len(models), Lmax))
    lead_hourly[:, :, :H] = np.clip(
        a * th_s[:, :, :H] + (1 - a) * ph_lead[:, :, :H], 0.0, 1.0)
    lead_daily = np.zeros((B, len(models), Lmax))
    lead_daily[:, :, :D] = np.clip(
        a * (0.5 * (tx_s[:, :, :D] + tn_s[:, :, :D]))
        + (1 - a) * pd_lead[:, :, :D], 0.0, 1.0)

    lead_present = np.zeros(Lmax, dtype=bool)
    lead_present[:H] |= present_h[:H]
    lead_present[:D] |= present_tmax[:D] | present_tmin[:D]
    lead_present_h = np.zeros(Lmax, dtype=bool)
    lead_present_h[:H] = lead_present[:H]
    lead_present_d = np.zeros(Lmax, dtype=bool)
    lead_present_d[:D] = lead_present[:D]

    # 每个榜的“温度分/降水分”必须来自该榜自己的轨道，而不是拿综合榜的
    # 温度/降水冒充：hourly 榜的温度是逐小时、daily 榜的温度是 Tmax/Tmin。
    board_inputs = {
        "all": (u_all, cov_all, lead_all, lead_present, u_t, u_p, c_t, c_p),
        "hourly": (u_hourly, cov_hourly, lead_hourly, lead_present_h,
                   t_h_s, p_h_s, t_h_c, p_h_c),
        "daily": (u_daily, cov_daily, lead_daily, lead_present_d,
                  t_d_s, p_d_s, t_d_c, p_d_c),
    }

    def _make_rows(util: np.ndarray, coverage: np.ndarray,
                   lead_util: np.ndarray, present: np.ndarray,
                   temp_u: np.ndarray, precip_u: np.ndarray,
                   temp_c: np.ndarray, precip_c: np.ndarray) -> dict[str, dict]:
        cfu_b = 100.0 * util
        point_b = cfu_b[0]
        lstar_b = (_l_star(100.0 * lead_util[1:], present, cfg.l_star_floor)
                   if bootstrap else [None] * len(models))
        summ_b = _summarize(cfu_b[1:], point_b) if bootstrap else {
            "ci90": [None] * len(models), "tier": ["?"] * len(models),
            "champion_pct": [None] * len(models),
            "sig_vs_top": [None] * len(models), "p_vs_top": [None] * len(models)}
        cond_b = np.where(coverage > 0,
                          util / np.where(coverage > 0, coverage, 1.0), 0.0)
        out: dict[str, dict] = {}
        for mi, m in enumerate(models):
            q = float(point_b[mi])
            t_val = (round(float(100 * temp_u[0, mi]), 2)
                     if temp_c[0, mi] > 0 else None)
            p_val = (round(float(100 * precip_u[0, mi]), 2)
                     if precip_c[0, mi] > 0 else None)
            has_any = coverage[0, mi] > 0
            out[m] = {
                "score": round(q, 2) if has_any else None,
                "score_raw": round(q, 2) if has_any else None,
                "temp_score": t_val,
                "precip_score": p_val,
                "temp_score_raw": t_val,
                "precip_score_raw": p_val,
                "coverage": round(float(coverage[0, mi]), 4),
                "coverage_temp": round(float(temp_c[0, mi]), 4),
                "coverage_precip": round(float(precip_c[0, mi]), 4),
                "u_cond": (round(float(cond_b[0, mi]), 4)
                           if coverage[0, mi] > 0 else None),
                "u_cond_temp": (round(float(temp_u[0, mi] / temp_c[0, mi]), 4)
                                if temp_c[0, mi] > 0 else None),
                "u_cond_precip": (round(float(precip_u[0, mi] / precip_c[0, mi]), 4)
                                  if precip_c[0, mi] > 0 else None),
                "gap_to_perfect": (round(100.0 - q, 2) if has_any else None),
                "tier": (summ_b["tier"][mi] if has_any else None),
                "ci90": (summ_b["ci90"][mi] if has_any else None),
                "champion_pct": (summ_b["champion_pct"][mi] if has_any else None),
                "sig_vs_top": (summ_b["sig_vs_top"][mi] if has_any else None),
                "p_vs_top": (summ_b["p_vs_top"][mi] if has_any else None),
                "l_star": lstar_b[mi],
                "n_temp_targets": int(rh.has[mi].sum() + rmax.has[mi].sum()
                                      + rmin.has[mi].sum()),
                "n_precip_targets": int(rph.has[mi].sum() + rpd.has[mi].sum()),
            }
        # 无有效预报的源不占名次（“从未上线”不是最后一名）。
        ranked = [i for i in np.argsort(-point_b)
                  if out[models[int(i)]]["score"] is not None]
        for rank, mi in enumerate(ranked, start=1):
            out[models[int(mi)]]["rk"] = rank
        for mi, m in enumerate(models):
            out[m].setdefault("rk", None)
        return out

    boards = {name: _make_rows(*inp) for name, inp in board_inputs.items()}

    # ---- lead_boards / trend ----
    # 逐 lead 的视图与榜面同源：小时轨只用小时，日轨只用日，综合轨两轨按
    # 轨道权重；某 lead 只有一轨时按现有轨的权重归一。
    lead_boards: dict[str, dict[str, dict[str, Any]]] = {}
    for li in range(1, H + 1):
        t = th_s[:, :, li - 1]
        p = ph_lead[:, :, li - 1]
        tc = th_c[:, :, li - 1]
        pc = (ph_c[:, :, li - 1, :] * omh[None, None, :]).sum(axis=2)
        u_lead = np.clip(a * t + (1 - a) * p, 0.0, 1.0)
        lead_boards[f"hourly:{li}d"] = {
            m: {"score": round(float(100 * u_lead[0, mi]), 2),
                "temp_score": round(float(100 * t[0, mi]), 2),
                "precip_score": round(float(100 * p[0, mi]), 2),
                "coverage": round(float(a * tc[0, mi] + (1 - a) * pc[0, mi]), 4),
                "coverage_temp": round(float(tc[0, mi]), 4),
                "coverage_precip": round(float(pc[0, mi]), 4)}
            for mi, m in enumerate(models)}
    for li in range(1, D + 1):
        t = 0.5 * (tx_s[:, :, li - 1] + tn_s[:, :, li - 1])
        p = pd_lead[:, :, li - 1]
        tc = 0.5 * (tx_c[:, :, li - 1] + tn_c[:, :, li - 1])
        pc = (pd_c[:, :, li - 1, :] * omd[None, None, :]).sum(axis=2)
        u_lead = np.clip(a * t + (1 - a) * p, 0.0, 1.0)
        lead_boards[f"daily:{li}d"] = {
            m: {"score": round(float(100 * u_lead[0, mi]), 2),
                "temp_score": round(float(100 * t[0, mi]), 2),
                "precip_score": round(float(100 * p[0, mi]), 2),
                "coverage": round(float(a * tc[0, mi] + (1 - a) * pc[0, mi]), 4),
                "coverage_temp": round(float(tc[0, mi]), 4),
                "coverage_precip": round(float(pc[0, mi]), 4)}
            for mi, m in enumerate(models)}
    for li in range(1, Lmax + 1):
        t_parts, t_weights, p_parts, p_weights = [], [], [], []
        if li <= H:
            t_parts.append(th_s[:, :, li - 1]); t_weights.append(twh)
            p_parts.append(ph_lead[:, :, li - 1]); p_weights.append(twh)
        if li <= D:
            t_parts.append(0.5 * (tx_s[:, :, li - 1] + tn_s[:, :, li - 1]))
            t_weights.append(twd)
            p_parts.append(pd_lead[:, :, li - 1]); p_weights.append(twd)
        if not t_parts or not p_parts:
            continue
        t = sum(w * x for w, x in zip(t_weights, t_parts)) / sum(t_weights)
        p = sum(w * x for w, x in zip(p_weights, p_parts)) / sum(p_weights)
        u_lead = np.clip(a * t + (1 - a) * p, 0.0, 1.0)
        # 逐 lead 覆盖：与温度/降水同权重复合
        cov_parts_t, cov_parts_p = [], []
        if li <= H:
            cov_parts_t.append((twh, th_c[:, :, li - 1]))
            cov_parts_p.append((twh, (ph_c[:, :, li - 1, :]
                                      * omh[None, None, :]).sum(axis=2)))
        if li <= D:
            cov_parts_t.append((twd, 0.5 * (tx_c[:, :, li - 1]
                                            + tn_c[:, :, li - 1])))
            cov_parts_p.append((twd, (pd_c[:, :, li - 1, :]
                                      * omd[None, None, :]).sum(axis=2)))
        t_cov_lead = (sum(w * x for w, x in cov_parts_t)
                      / sum(w for w, _ in cov_parts_t))
        p_cov_lead = (sum(w * x for w, x in cov_parts_p)
                      / sum(w for w, _ in cov_parts_p))
        lead_boards[f"all:{li}d"] = {
            m: {"score": round(float(100 * u_lead[0, mi]), 2),
                "temp_score": round(float(100 * t[0, mi]), 2),
                "precip_score": round(float(100 * p[0, mi]), 2),
                "coverage": round(float(a * t_cov_lead[0, mi]
                                       + (1 - a) * p_cov_lead[0, mi]), 4),
                "coverage_temp": round(float(t_cov_lead[0, mi]), 4),
                "coverage_precip": round(float(p_cov_lead[0, mi]), 4)}
            for mi, m in enumerate(models)}

    # 无覆盖的 lead 不发布 0 分：0 分是“交付了零效用”，不是“没有目标”。
    # 单维覆盖为 0 时该维发布 None（没有证据），综合分仍按“缺报=0 效用”合成。
    for _key, _rows in lead_boards.items():
        for _m, _r in _rows.items():
            if not (_r.get("coverage") or 0) > 0:
                _r["score"] = None
                _r["temp_score"] = None
                _r["precip_score"] = None
                continue
            if not (_r.get("coverage_temp") or 0) > 0:
                _r["temp_score"] = None
            if not (_r.get("coverage_precip") or 0) > 0:
                _r["precip_score"] = None

    # 趋势：与 lead_boards 同源
    trend: dict[str, dict[str, dict[str, dict[str, float | None]]]] = {}
    for track in ("hourly", "daily", "all"):
        block = {"overall": {}, "temp": {}, "precip": {}}
        for m in models:
            vals = {"overall": {}, "temp": {}, "precip": {}}
            for li in range(1, Lmax + 1):
                s = (lead_boards.get(f"{track}:{li}d") or {}).get(m)
                if s is None:
                    for dim in vals:
                        vals[dim][f"{li}d"] = None
                else:
                    vals["overall"][f"{li}d"] = s.get("score")
                    vals["temp"][f"{li}d"] = s.get("temp_score")
                    vals["precip"][f"{li}d"] = s.get("precip_score")
            for dim in block:
                block[dim][m] = vals[dim]
        trend[track] = block

    meta = {
        "scheme": SCHEME_VERSION,
        "alpha": cfg.alpha,
        "sigma_temp_c": cfg.sigma_temp_c,
        "lead_half_life_days": cfg.lead_half_life_days,
        "track_weights": {"hourly": cfg.track_weights()[0],
                          "daily": cfg.track_weights()[1]},
        "temp_target_weights": list(cfg.temp_target_weights),
        "hourly_thresholds": list(cfg.hourly_thresholds),
        "daily_thresholds": list(cfg.daily_thresholds),
        "hourly_threshold_weights": list(cfg.hourly_threshold_weights),
        "daily_threshold_weights": list(cfg.daily_threshold_weights),
        "hourly_active_thresholds": [bool(x) for x in active_h],
        "daily_active_thresholds": [bool(x) for x in active_d],
        "min_sample": cfg.min_sample,
        "min_events": cfg.min_events,
        "bootstrap_runs": cfg.bootstrap_runs if bootstrap else 0,
        "design_models": design_models,
        "definition": (
            "CFU = 100·Σw·u/Σw；温度 u=1/(1+(|F−O|/σ_T)²)，"
            "降水逐阈值 u=1−(p−y)²，按有雨/无雨等权平衡后合成；"
            "缺报 u=0 且分母保留；U=α·U_T+(1−α)·U_P。值域 [0,100]，无基线、无负分。"),
        "anchors": {
            "100": "所有目标案例完美",
            "50": "平均交付一半完美效用；降水二分类的无信息水平也落在 50",
            "0": "没有交付任何效用（全错或全缺报）",
            "negative": "不允许；效用 u∈[0,1]",
        },
    }
    return {
        "boards": boards,
        "lead_boards": lead_boards,
        "trend": trend,
        "meta": meta,
        "point_scores": {name: 100.0 * val[0]
                         for name, val in board_inputs.items()},
        "bootstrap": ({"cfu": {name: 100.0 * val[0]
                              for name, val in board_inputs.items()},
                       "lead_present": lead_present} if bootstrap else None),
    }
