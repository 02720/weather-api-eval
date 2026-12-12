"""skill-v12：同台公平实力分（AFS）。

设计依据：三份第一性原理审计报告的共同结论——
`docs/` 下的 v11 审计、`skill-v11-final-design.md` 与
`docs/综合分评分体系_第一性原理调研与v11修改方案.md`。

一句话定义
==========

对固定目标案例总体和预注册权重：

    AFS = 50 + C · (A_covered − 50)

* `A_covered`：**覆盖内实力分**——在源实际给出的预报上，相对免费气候态
  消除了多少可消除的损失；`50` = 打平气候态，`100` = 完美，`0` = 最差；
* `C`：综合窗口（默认 1–16 天，按源实际提供的 lead）内，源实际交付的目标权重份额；
* 缺报、短时效、数据缺口按 **50（气候态）** 计入，不按 0 效用；
* 晚接入 / 窗口前段没有抓取：用**同台桥接**校正难度，不扣“工龄”分；
* 空块（没有任何设计源有数据）不进入分母。

因此 50 有唯一、可复算的含义：**和“不花钱、按常年同期猜”打平**。
高于 50 才说明这家预报真的比气候经验有用；低于 50 说明不如直接看气候态。

温度
====
逐目标（小时气温 / 日最高 / 日最低）、逐 lead 汇总 MSE 与气候参照 MSE：

    SS_T = 1 − Σ w·MSE_model / Σ w·MSE_climatology
    s_T  = 50 + 50·clip(SS_T, −1, 1)

这是平方损失的技能分（proper），不是把格子 RMSE 再代入一个凹效用函数，
因此没有 Jensen 序反转，也不会让“偶尔一次大错”被非线性放大两次。

降水
====
逐阈值汇总 2×2 计数（H、FA、MI、N），用**类平衡的决策正确率**：

    BA_k = ½·POD + ½·(1−POFD)       POD=H/(H+MI)，POFD=FA/(FA+NEG)
    SS_k = 2·(BA_k − 0.5)

`BA_k=0.5` 是“无信息/恒晴/恒雨/随机”的期望水平，`1` 是全对，`0` 是全反着报。
这里不直接用 Brier：本项目被评的是**确定性点预报**，把它阈值化成 0/1 后
再与“气候概率”比 Brier，比的是两个不同的预报对象（概率 vs 决策），会
系统性压低所有确定性源；等未来接入概率/集合预报时再改用 Brier/CRPS。
为了让这个决策分不被“多报雨”套利，再乘两个护栏：

* **偏差护栏**：`B=(H+FA)/(H+MI)`，`d(B)=exp(−γ·max(0,|lnB|−lnB_tol)²)`，
  只压正支、不抬负支；多报雨不能靠抬高 POD 套利。
* **证据权重**：`ω_k = impact_k · min(1, E_k/E_ref)`，`E_k` 是**独立观测
  事件数**（按块取“任一设计源在该块内见过的最大事件数”，不再把同一场雨
  按 33 个源 × 16 个 lead 重复计数）。稀有阈值自动降权，随数据积累恢复。

降水维 = `β·SS_occ + (1−β)·SS_amt`；`SS_amt` 是雨量 MAE 相对
“永远报 0 mm”的技能，回答“报雨时量级对不对”，也是 `zmtq` 这类
“报 11 倍雨”的源被拉回榜尾的主要原因。

同台桥接
========
对每个分量、每个 lead：

    Δ = 锚点面板在“全部非空块”上的技能 − 锚点面板在“该源覆盖的块”上的技能
    SS_adj = clip(SS_own + Δ, −1, 1)

锚点面板 = 在该分量/lead 上覆盖至少 `anchor_frac` 非空块的源（至少 3 个）。
晚接入源只在自己覆盖的块上算 SS_own，加上 Δ 后等价于“如果它全程在线”的
同台难度；全窗口源的 Δ≈0。

聚合顺序
========
案例/阈值 → 轨道 → 温度目标 → 温度/降水 → lead → AFS。
样本量 n 只进入证据披露与 CI，不进入点估计权重。

统计
====
7 天块、仅非空块的配对 bootstrap；梯队最多 4 档；`L*` 重新定义为
“累计 AFS 的 90% 下界仍 > 50（仍显著优于气候态）的最远连续 lead”。

兼容
====
复用 v11/v9 的 `data/metrics/blocks` 缓存字段（温度 `rmse/ref.rmse_ref`，
降水 `v9.occ/v9.occ_loss/amt_loss/amt_ref`）。不改 v9/v10/v11 内核；
`score_scheme=skill-v12` 时由本模块接管发布分。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

SCHEME_VERSION = "skill-v12"

HOURLY_THRESHOLDS: tuple[float, ...] = (0.1, 1.0, 2.5, 8.0, 16.0)
DAILY_THRESHOLDS: tuple[float, ...] = (1.0, 10.0, 25.0, 50.0, 100.0)
#: 业务影响权重：核心阈值 1.0，8 mm 0.5，16 mm 0.3；日 100 mm 0.2。
#: 与证据权重相乘后再归一，保证稀有阈值既不被静默删除，也不会靠两三次
#: 事件决定降水分。
HOURLY_THRESHOLD_IMPACT: tuple[float, ...] = (1.0, 1.0, 1.0, 0.5, 0.3)
DAILY_THRESHOLD_IMPACT: tuple[float, ...] = (1.0, 1.0, 1.0, 0.5, 0.2)


@dataclass(frozen=True)
class V12Config:
    """冻结的公共价值参数；改任一项即口径变更。"""

    # 温度 : 降水 的价值权重。
    alpha: float = 0.5
    # 降水维内部：晴雨判别 vs 雨量量级 的价值权重。
    beta_occ: float = 0.7
    # lead 需求半衰期（天）。
    lead_half_life_days: float = 3.5
    # 全时效综合分：1..full_leads 进 AFS（受数据最大 lead 限制）。
    # 一个榜：不再另发短窗口分；长时效是否可用交由 lead 权重与覆盖 C 决定。
    full_leads: int = 16
    # 小时/日两个任务的价值权重。
    track_weight_hourly: float = 0.5
    track_weight_daily: float = 0.5
    # 温度三个目标类型的价值权重。
    temp_target_weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    hourly_thresholds: tuple[float, ...] = HOURLY_THRESHOLDS
    daily_thresholds: tuple[float, ...] = DAILY_THRESHOLDS
    hourly_threshold_impact: tuple[float, ...] = HOURLY_THRESHOLD_IMPACT
    daily_threshold_impact: tuple[float, ...] = DAILY_THRESHOLD_IMPACT
    # 格级最小样本量；小于它按缺测处理。
    min_sample: int = 5
    # 阈值证据参考量：E_k 达到它时权重为 1。
    evidence_ref_events: float = 60.0
    # 降水频率偏差护栏：容忍带内不罚，带外二次折扣。
    bias_tol: float = 1.5
    bias_gamma: float = 1.2
    # 雨量偏差护栏（更宽，因为雨量本身重尾）。
    amount_bias_tol: float = 2.0
    amount_bias_gamma: float = 1.0
    # 同台桥接：源在某分量/lead 上至少覆盖这么多块才做桥接。
    bridge_min_blocks: int = 3
    # 锚点面板：覆盖至少该比例非空块的源。
    anchor_frac: float = 0.8
    # 进入正式名次所需的最少有效块数（约 3 周）。
    min_rank_blocks: int = 3
    # bootstrap 次数与随机种子。
    bootstrap_runs: int = 400
    seed: int = 20261206
    # L* 的技能门槛：累计 AFS 下界仍高于它才算“可信”。
    l_star_floor: float = 50.0
    # 梯队上限与最小可分差：分差小于它一律同档（效应量优先于名义显著）。
    tier_max: int = 4
    tier_min_diff: float = 2.0

    def thresholds(self, track: str) -> tuple[float, ...]:
        return self.hourly_thresholds if track == "hourly" else self.daily_thresholds

    def threshold_impact(self, track: str) -> np.ndarray:
        v = (self.hourly_threshold_impact if track == "hourly"
             else self.daily_threshold_impact)
        return np.asarray(v, dtype=float)

    def lead_weights(self, leads: int) -> np.ndarray:
        l = np.arange(1, int(leads) + 1, dtype=float)
        w = np.power(0.5, (l - 1.0) / max(float(self.lead_half_life_days), 1e-9))
        return w / w.sum() if w.sum() > 0 else w

    def track_weights(self) -> tuple[float, float]:
        a, b = max(0.0, float(self.track_weight_hourly)), max(0.0, float(self.track_weight_daily))
        s = a + b
        return (a / s, b / s) if s > 0 else (0.5, 0.5)


# ---------------------------------------------------------------- 小工具


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _thr_key(thr: float) -> str:
    return f"{float(thr):g}"


def _guard(bias: np.ndarray, tol: float, gamma: float) -> np.ndarray:
    """偏差护栏：容忍带内 1，带外按 |ln B| 的超出量二次折扣；只压不抬。"""
    b = np.clip(np.asarray(bias, dtype=float), 1e-3, 1e3)
    over = np.maximum(0.0, np.abs(np.log(b)) - math.log(max(float(tol), 1e-9)))
    return np.exp(-max(float(gamma), 0.0) * over * over)


def _score_from_skill(ss: np.ndarray) -> np.ndarray:
    """技能 → 0–100：50=气候态，100=完美，0=最差；恒在 [0,100]。"""
    return 50.0 + 50.0 * np.clip(np.asarray(ss, dtype=float), -1.0, 1.0)


def _block_days(panel: dict) -> np.ndarray:
    return np.array([max(1.0, float(b.get("days") or 7)) / 7.0
                     for b in (panel.get("blocks") or [])], dtype=float)


# ---------------------------------------------------------------- 原料抽取


@dataclass
class _TempRaw:
    loss: np.ndarray      # (M,K,L) MSE
    ref: np.ndarray       # (M,K,L) 气候参照 MSE
    has: np.ndarray       # (M,K,L) bool
    n: np.ndarray         # (M,K,L) 样本数（证据）
    mbe: np.ndarray       # (M,K,L) 偏差（诊断）


@dataclass
class _PrecipRaw:
    H: np.ndarray         # (M,K,L,T)
    FA: np.ndarray
    MI: np.ndarray
    N: np.ndarray
    has: np.ndarray       # (M,K,L) bool：该格有可用降水计数
    amt_loss: np.ndarray  # (M,K,L) 湿域/全样本 MAE
    amt_ref: np.ndarray   # (M,K,L) “永远报 0”的 MAE
    amt_bias: np.ndarray  # (M,K,L) 频率偏差
    n: np.ndarray


def _extract_temp(panel: dict, models: list[str], track: str, part: str | None,
                  leads: int, min_sample: int) -> _TempRaw:
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    loss = np.full((M, K, L), np.nan)
    ref = np.full((M, K, L), np.nan)
    has = np.zeros((M, K, L), dtype=bool)
    n_arr = np.zeros((M, K, L))
    mbe = np.zeros((M, K, L))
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
                rmse = _f(t.get("rmse"))
                r = t.get("ref") or {}
                rmse_ref = _f(r.get("rmse_ref"))
                if rmse_ref is None or rmse_ref <= 0:
                    # 气候参照不可用时退回持续性参照；仍不可用则该格不评技能。
                    rmse_ref = _f(r.get("persist_rmse"))
                if (n is None or n < min_sample or rmse is None
                        or rmse_ref is None or rmse_ref <= 0):
                    continue
                loss[mi, ki, li - 1] = rmse * rmse
                ref[mi, ki, li - 1] = rmse_ref * rmse_ref
                has[mi, ki, li - 1] = True
                n_arr[mi, ki, li - 1] = n
                mbe[mi, ki, li - 1] = _f(t.get("mbe")) or 0.0
    return _TempRaw(loss=loss, ref=ref, has=has, n=n_arr, mbe=mbe)


def _extract_precip(panel: dict, models: list[str], track: str, leads: int,
                    cfg: V12Config) -> _PrecipRaw:
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    thrs = cfg.thresholds(track)
    T = len(thrs)
    H = np.zeros((M, K, L, T))
    FA = np.zeros((M, K, L, T))
    MI = np.zeros((M, K, L, T))
    N = np.zeros((M, K, L, T))
    has = np.zeros((M, K, L), dtype=bool)
    amt_loss = np.full((M, K, L), np.nan)
    amt_ref = np.full((M, K, L), np.nan)
    amt_bias = np.full((M, K, L), np.nan)
    n_arr = np.zeros((M, K, L))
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
                n = _f(v9.get("n"))
                if n is None:
                    n = _f(p.get("n"))
                if n is None or n < cfg.min_sample:
                    continue
                has[mi, ki, li - 1] = True
                n_arr[mi, ki, li - 1] = n
                a = _f(v9.get("amt_loss"))
                b_ref = _f(v9.get("amt_ref"))
                if a is None:
                    a = _f(p.get("amt_loss"))
                if b_ref is None:
                    b_ref = _f(p.get("amt_ref"))
                if a is not None and b_ref is not None:
                    amt_loss[mi, ki, li - 1] = a
                    amt_ref[mi, ki, li - 1] = b_ref
                ab = None
                sf, so = _f(v9.get("sum_fcst")), _f(v9.get("sum_obs"))
                if sf is not None and so and so > 0:
                    # 雨量维优先用“预报总量/观测总量”的频率偏差；
                    # p.amt_bias 是主阈值上的晴雨频率偏差，只在缺总量时兜底。
                    ab = sf / so
                if ab is None:
                    ab = _f(p.get("amt_bias"))
                if ab is not None:
                    amt_bias[mi, ki, li - 1] = ab
                occ = v9.get("occ") or {}
                for ti, thr in enumerate(thrs):
                    cnt = occ.get(_thr_key(thr))
                    if not cnt or len(cnt) < 4:
                        continue
                    h, fa, mi_, neg = (int(cnt[0]), int(cnt[1]),
                                       int(cnt[2]), int(cnt[3]))
                    H[mi, ki, li - 1, ti] = h
                    FA[mi, ki, li - 1, ti] = fa
                    MI[mi, ki, li - 1, ti] = mi_
                    N[mi, ki, li - 1, ti] = h + fa + mi_ + neg
    return _PrecipRaw(H=H, FA=FA, MI=MI, N=N, has=has,
                      amt_loss=amt_loss, amt_ref=amt_ref,
                      amt_bias=amt_bias, n=n_arr)


# ---------------------------------------------------------------- 证据权重


def _threshold_evidence(panel: dict, design_models: list[str], track: str,
                        leads: int, cfg: V12Config
                        ) -> tuple[np.ndarray, np.ndarray]:
    """独立观测事件数的保守估计与阈值权重。

    同一场雨会在“模型 × 起报轮次 × lead”里重复出现。这里对每个
    (块, 阈值) 取**任一设计源在该块内见过的最大事件数**（再对 lead 取最大），
    作为该块独立事件数的上界，再跨块相加。它不依赖被评源，也不会把同一场
    雨按 33 个源重复计数。真正的去重计数可由 `panel["obs_events"]` 覆盖。
    """
    thrs = cfg.thresholds(track)
    T = len(thrs)
    K = len(panel.get("blocks") or [])
    raw = _extract_precip(panel, design_models, track, leads, cfg)
    e = raw.H + raw.MI                     # (M,K,L,T) 观测事件数
    # 每块每阈值：max over 模型与 lead
    e_block = np.zeros((K, T))
    for ki in range(K):
        if e[:, ki, :, :].size:
            e_block[ki, :] = np.nanmax(e[:, ki, :, :], axis=(0, 1))
    events = e_block.sum(axis=0)
    impact = cfg.threshold_impact(track)
    if impact.size != T:
        impact = np.ones(T)
    w = impact * np.minimum(1.0, np.divide(
        events, max(float(cfg.evidence_ref_events), 1e-9),
        out=np.zeros_like(events), where=np.ones_like(events) > 0))
    w = np.where(events > 0, w, 0.0)
    if w.sum() <= 0:
        w = np.ones(T) if T else np.zeros(0)
    return events, w


# ---------------------------------------------------------------- 聚合小工具


def _cum_right(w: np.ndarray) -> np.ndarray:
    """`(B,K)` → 从右往左的累计和：`out[b,k] = Σ_{j≥k} w[b,j]`。"""
    if w.size == 0:
        return w
    return np.cumsum(w[:, ::-1], axis=1)[:, ::-1]


def _first_index(has: np.ndarray) -> np.ndarray:
    """`(M,K)` → 每个源第一个有数据的块下标；没有数据为 K。"""
    M, K = has.shape
    out = np.full(M, K, dtype=int)
    for mi in range(M):
        idx = np.flatnonzero(has[mi])
        if idx.size:
            out[mi] = int(idx[0])
    return out


def _lead_weighted(score: np.ndarray, coverage: np.ndarray,
                   skill: np.ndarray, lead_w: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(B,M,L)` → 跨 lead 的 `(score, coverage, skill_num, skill_den)`。

    score 已把缺报记 50；coverage 是覆盖份额；skill 只在覆盖处有值。
    """
    lw = np.asarray(lead_w, dtype=float)[None, None, :]
    total = lw.sum()
    if total <= 0:
        z = np.zeros(score.shape[:2])
        return z, z.copy(), z.copy(), z.copy()
    # lead_w 可能短于完整数组；按它的长度截取前 L 个 lead。
    n = lw.shape[2]
    score = score[:, :, :n]
    coverage = coverage[:, :, :n]
    skill = skill[:, :, :n]
    s = (score * lw).sum(axis=2) / total
    c = (coverage * lw).sum(axis=2) / total
    num = np.where(np.isfinite(skill), skill * coverage * lw, 0.0).sum(axis=2) / total
    den = (coverage * lw).sum(axis=2) / total
    return np.clip(s, 0.0, 100.0), np.clip(c, 0.0, 1.0), num, den


def _combine(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
             weights: Sequence[float]
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按固定权重合成多个分量；返回 `(score, coverage, skill_num, skill_den)`。

    城市/目标/轨道缺项时，score 按 50 进入合成（缺报=气候态），coverage 记 0。
    """
    if not parts:
        raise ValueError("没有可用分量")
    ws = np.asarray(weights, dtype=float)
    if ws.size != len(parts):
        ws = np.ones(len(parts))
    ws = ws / ws.sum() if ws.sum() > 0 else ws
    s = np.zeros_like(parts[0][0])
    c = np.zeros_like(parts[0][1])
    num = np.zeros_like(parts[0][2])
    den = np.zeros_like(parts[0][3])
    for (ss, cc, nn, dd), w in zip(parts, ws):
        s += w * ss
        c += w * cc
        num += w * nn
        den += w * dd
    return s, c, num, den


# ---------------------------------------------------------------- 分量评分


def _temp_lead_scores(raw: _TempRaw, bw: np.ndarray, lead_w: np.ndarray,
                      first_idx: np.ndarray, anchor_mask: np.ndarray,
                      cfg: V12Config, counts: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """温度目标：逐 lead 的 AFS 式分数、覆盖、覆盖内技能。

    返回 `(score, coverage, skill)`，形状 `(B,M,L)`；skill 在无覆盖处为 NaN。
    """
    M, K, L = raw.has.shape
    B = counts.shape[0]
    w = bw[None, :] * counts                    # (B,K)
    w_cum = _cum_right(w)                       # (B,K)
    score = np.full((B, M, L), 50.0)
    coverage = np.zeros((B, M, L))
    skill = np.full((B, M, L), np.nan)
    loss = np.where(raw.has, raw.loss, 0.0)
    ref = np.where(raw.has, raw.ref, 0.0)
    for li in range(L):
        has = raw.has[:, :, li]                 # (M,K)
        num = (loss[:, :, li] * has) @ w.T      # (M,B)
        den = (ref[:, :, li] * has) @ w.T
        cov = has @ w.T                         # (M,B)
        ss = np.full((M, B), np.nan)
        ok = den > 0
        ss[ok] = 1.0 - num[ok] / den[ok]
        # 同台桥接：锚点面板在全部块 vs 该源覆盖块上的技能差
        delta = np.zeros((M, B))
        am = anchor_mask[:, li]
        if am.sum() >= 3:
            a_loss = loss[am, :, li].sum(axis=0)   # (K,)
            a_ref = ref[am, :, li].sum(axis=0)
            all_num = a_loss @ w.T                 # (B,)
            all_den = a_ref @ w.T
            ss_all = np.full(B, np.nan)
            ok_all = all_den > 0
            ss_all[ok_all] = 1.0 - all_num[ok_all] / all_den[ok_all]
            cov_num = (has * a_loss[None, :]) @ w.T  # (M,B)
            cov_den = (has * a_ref[None, :]) @ w.T
            ss_cov = np.full((M, B), np.nan)
            ok_cov = cov_den > 0
            ss_cov[ok_cov] = 1.0 - cov_num[ok_cov] / cov_den[ok_cov]
            delta = np.where(np.isfinite(ss_all)[None, :] & np.isfinite(ss_cov),
                             ss_all[None, :] - ss_cov, 0.0)
            # 覆盖块太少不做桥接（否则锚点在该源身上的难度估计不可靠）
            enough = cov >= float(cfg.bridge_min_blocks)
            delta = np.where(enough, delta, 0.0)
        ss_adj = np.clip(ss + delta, -1.0, 1.0)
        s_adj = _score_from_skill(ss_adj)
        fi = first_idx[:, li]                    # (M,)
        valid_fi = fi < K
        elig = np.zeros((M, B))
        if valid_fi.any():
            idx = np.where(valid_fi[:, None], fi[:, None], 0)
            elig[valid_fi] = w_cum[:, idx[valid_fi]].T
        score[:, :, li] = np.where(
            elig.T > 0,
            (cov.T * s_adj.T + (elig.T - cov.T) * 50.0) / np.where(elig.T > 0, elig.T, 1.0),
            50.0)
        coverage[:, :, li] = np.where(elig.T > 0, cov.T / np.where(elig.T > 0, elig.T, 1.0), 0.0)
        skill[:, :, li] = np.where(cov.T > 0, s_adj.T, np.nan)
    return (np.clip(score, 0.0, 100.0),
            np.clip(coverage, 0.0, 1.0), skill)


def _precip_skill_from_sums(h: np.ndarray, fa: np.ndarray, mi: np.ndarray,
                            n: np.ndarray, amt_loss: np.ndarray,
                            amt_ref: np.ndarray, amt_bias: np.ndarray,
                            omega: np.ndarray, cfg: V12Config
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从加权计数和计算 `(SS, SS_occ, SS_amt)`。

    所有输入形状 `(..., T)`；`amt_*` 形状 `(...)`。
    """
    e = h + mi
    neg = np.maximum(n - e, 0.0)
    pod = np.divide(h, e, out=np.zeros_like(e), where=e > 0)
    spec = np.divide(neg - fa, neg, out=np.zeros_like(e), where=neg > 0)
    ba = np.where((e > 0) & (neg > 0), 0.5 * pod + 0.5 * spec, 0.5)
    # 平衡准确率的“技巧部分”：0.5=无信息；正支再乘频率护栏，只压不抬。
    ss_k = ba - 0.5
    bias = np.divide(h + fa, e, out=np.ones_like(e), where=e > 0)
    d = _guard(bias, cfg.bias_tol, cfg.bias_gamma)
    ss_k = np.where(ss_k > 0, ss_k * d, ss_k) * 2.0
    om = np.asarray(omega, dtype=float)
    if om.size != ss_k.shape[-1]:
        om = np.ones(ss_k.shape[-1])
    om_sum = om.sum()
    if om_sum > 0:
        ss_occ = (ss_k * om).sum(axis=-1) / om_sum
        occ_valid = ((e > 0) & (neg > 0)).any(axis=-1)
    else:
        ss_occ = np.zeros(ss_k.shape[:-1])
        occ_valid = np.zeros(ss_k.shape[:-1], dtype=bool)
    ss_amt = np.where(amt_ref > 1e-9,
                      1.0 - amt_loss / np.where(amt_ref > 1e-9, amt_ref, 1.0),
                      0.0)
    ss_amt = np.where(ss_amt > 0,
                      ss_amt * _guard(amt_bias, cfg.amount_bias_tol,
                                      cfg.amount_bias_gamma),
                      ss_amt)
    amt_valid = amt_ref > 1e-9
    # 缺哪一支就用另一支，不把“没有雨量证据”当成 0 技能。
    w_occ = cfg.beta_occ * occ_valid.astype(float)
    w_amt = (1.0 - cfg.beta_occ) * amt_valid.astype(float)
    w_sum = w_occ + w_amt
    ss = np.divide(w_occ * ss_occ + w_amt * ss_amt,
                   np.where(w_sum > 0, w_sum, 1.0),
                   out=np.zeros_like(w_sum), where=w_sum > 0)
    return ss, ss_occ, ss_amt


def _precip_lead_scores(raw: _PrecipRaw, bw: np.ndarray,
                        first_idx: np.ndarray, anchor_mask: np.ndarray,
                        omega: np.ndarray, cfg: V12Config, counts: np.ndarray
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """降水轨道：逐 lead 的 AFS 式分数、覆盖、覆盖内技能。"""
    M, K, L = raw.has.shape
    T = raw.H.shape[3]
    B = counts.shape[0]
    w = bw[None, :] * counts                    # (B,K)
    w_cum = _cum_right(w)
    score = np.full((B, M, L), 50.0)
    coverage = np.zeros((B, M, L))
    skill = np.full((B, M, L), np.nan)
    for li in range(L):
        has = raw.has[:, :, li]                 # (M,K)
        cov = has @ w.T                         # (M,B)
        # 源自身：按块加权的计数和
        hh = np.einsum("mk,bk,mkt->mbt", has.astype(float), w,
                       raw.H[:, :, li, :])
        ff = np.einsum("mk,bk,mkt->mbt", has.astype(float), w,
                       raw.FA[:, :, li, :])
        mm = np.einsum("mk,bk,mkt->mbt", has.astype(float), w,
                       raw.MI[:, :, li, :])
        nn = np.einsum("mk,bk,mkt->mbt", has.astype(float), w,
                       raw.N[:, :, li, :])
        al_v = np.where(np.isfinite(raw.amt_loss[:, :, li]),
                        raw.amt_loss[:, :, li], 0.0)
        ar_v = np.where(np.isfinite(raw.amt_ref[:, :, li]),
                        raw.amt_ref[:, :, li], 0.0)
        ab_v = np.where(np.isfinite(raw.amt_bias[:, :, li]),
                        raw.amt_bias[:, :, li], 1.0)
        al = (np.where(has, al_v, 0.0)) @ w.T
        ar = (np.where(has, ar_v, 0.0)) @ w.T
        ab = ((np.where(has, ab_v, 1.0)) @ w.T) / np.maximum(cov, 1e-9)
        # 用 1 作缺省：没有雨量记录时护栏不误罚
        ss, _, _ = _precip_skill_from_sums(hh, ff, mm, nn, al, ar, ab,
                                           omega, cfg)   # (M,B,T)
        ss_own = np.where(cov > 0, ss, np.nan)
        # 锚点桥接
        delta = np.zeros((M, B))
        am = anchor_mask[:, li]
        if am.sum() >= 3:
            a_h = raw.H[am, :, li, :].sum(axis=0)   # (K,T)
            a_f = raw.FA[am, :, li, :].sum(axis=0)
            a_m = raw.MI[am, :, li, :].sum(axis=0)
            a_n = raw.N[am, :, li, :].sum(axis=0)
            a_al = np.where(np.isfinite(raw.amt_loss[am, :, li]),
                            raw.amt_loss[am, :, li], 0.0).sum(axis=0)
            a_ar = np.where(np.isfinite(raw.amt_ref[am, :, li]),
                            raw.amt_ref[am, :, li], 0.0).sum(axis=0)
            a_ab = np.where(np.isfinite(raw.amt_bias[am, :, li]),
                            raw.amt_bias[am, :, li], 1.0).mean(axis=0)
            # 锚点全部块
            h_all = np.einsum("bk,kt->bt", w, a_h)
            f_all = np.einsum("bk,kt->bt", w, a_f)
            m_all = np.einsum("bk,kt->bt", w, a_m)
            n_all = np.einsum("bk,kt->bt", w, a_n)
            al_all = w @ a_al
            ar_all = w @ a_ar
            ab_all = (w @ a_ab) / np.maximum(w.sum(axis=1), 1e-9)
            ss_all, _, _ = _precip_skill_from_sums(
                h_all, f_all, m_all, n_all, al_all, ar_all, ab_all, omega, cfg)
            # 锚点在该源覆盖块
            h_cov = np.einsum("mk,bk,kt->mbt", has.astype(float), w, a_h)
            f_cov = np.einsum("mk,bk,kt->mbt", has.astype(float), w, a_f)
            m_cov = np.einsum("mk,bk,kt->mbt", has.astype(float), w, a_m)
            n_cov = np.einsum("mk,bk,kt->mbt", has.astype(float), w, a_n)
            al_cov = (has.astype(float) * a_al[None, :]) @ w.T
            ar_cov = (has.astype(float) * a_ar[None, :]) @ w.T
            ab_cov = (has.astype(float) * a_ab[None, :]) @ w.T / np.maximum(cov, 1e-9)
            ss_cov, _, _ = _precip_skill_from_sums(
                h_cov, f_cov, m_cov, n_cov, al_cov, ar_cov, ab_cov, omega, cfg)
            delta = np.where(np.isfinite(ss_all)[None, :] & np.isfinite(ss_cov),
                             ss_all[None, :] - ss_cov, 0.0)
            enough = cov >= float(cfg.bridge_min_blocks)
            delta = np.where(enough, delta, 0.0)
        ss_adj = np.clip(ss_own + delta, -1.0, 1.0)
        s_adj = _score_from_skill(ss_adj)
        fi = first_idx[:, li]
        valid_fi = fi < K
        elig = np.zeros((M, B))
        if valid_fi.any():
            idx = np.where(valid_fi[:, None], fi[:, None], 0)
            elig[valid_fi] = w_cum[:, idx[valid_fi]].T
        score[:, :, li] = np.where(
            elig.T > 0,
            (cov.T * s_adj.T + (elig.T - cov.T) * 50.0) / np.where(elig.T > 0, elig.T, 1.0),
            50.0)
        coverage[:, :, li] = np.where(elig.T > 0, cov.T / np.where(elig.T > 0, elig.T, 1.0), 0.0)
        skill[:, :, li] = np.where(cov.T > 0, s_adj.T, np.nan)
    return (np.clip(score, 0.0, 100.0),
            np.clip(coverage, 0.0, 1.0), skill)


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


def _tiers(point: np.ndarray, boot: np.ndarray, eligible: np.ndarray,
           max_tiers: int = 4, min_diff: float = 2.0) -> list[str | None]:
    """阅读档位：按分数每 `min_diff` 分一档，保证档位随分数单调。

    统计显著性不靠档位表达——`sig_vs_top` / 配对差 CI 另行发布。这样既
    避免旧榜“12 个梯队切 3 分差距”的假精度，也避免梯队字母与分数倒挂。
    """
    n = point.size
    labels: list[str | None] = [None] * n
    finite = [i for i in range(n) if eligible[i] and np.isfinite(point[i])]
    if not finite:
        return labels
    top = max(float(point[i]) for i in finite)
    step = max(float(min_diff), 1e-9)
    for i in finite:
        level = int(math.floor((top - float(point[i])) / step + 1e-9))
        labels[i] = chr(ord("A") + min(level, max_tiers - 1))
    return labels


def _summarize(boot: np.ndarray, point: np.ndarray,
               eligible: np.ndarray, max_tiers: int,
               tier_min_diff: float = 2.0) -> dict[str, Any]:
    cis = _percentile_ci(boot)
    tiers = _tiers(point, boot, eligible, max_tiers, tier_min_diff)
    rankable = np.flatnonzero(eligible & np.isfinite(point))
    top = int(rankable[np.argmax(point[rankable])]) if rankable.size else None
    champion_pct = [None] * point.size
    if rankable.size:
        hits = np.zeros(point.size)
        for b in range(boot.shape[0]):
            row = np.where(eligible, boot[b], -np.inf)
            j = int(np.argmax(row))
            if np.isfinite(row[j]):
                hits[j] += 1
        champion_pct = [round(float(hits[i] / boot.shape[0] * 100.0), 1)
                        if eligible[i] else None for i in range(point.size)]
    sig = [None] * point.size
    p_vs_top = [None] * point.size
    if top is not None:
        diff = boot[:, top][:, None] - boot
        for i in range(point.size):
            if i == top:
                sig[i] = True
                p_vs_top[i] = 0.0
                continue
            d = diff[:, i]
            d = d[np.isfinite(d)]
            if d.size < 10 or not eligible[i]:
                continue
            lo, hi = np.percentile(d, [5, 95])
            sig[i] = bool(lo > 0 or hi < 0)
            p_vs_top[i] = (round(float(np.mean(d <= 0)), 4)
                           if np.mean(d) >= 0 else round(float(np.mean(d >= 0)), 4))
    return {"ci90": cis, "tier": tiers, "champion_pct": champion_pct,
            "sig_vs_top": sig, "p_vs_top": p_vs_top, "top": top}


def _l_star(lead_score: np.ndarray, lead_cov: np.ndarray,
            floor: float) -> list[int | None]:
    """`L* = max{ℓ: 累计 AFS 的 90% 下界 > floor，且 1..ℓ 都有覆盖}`。"""
    B, M, L = lead_score.shape
    if B <= 1:
        return [None] * M
    cum = np.zeros((B, M, L))
    for li in range(L):
        if li == 0:
            cum[:, :, li] = lead_score[:, :, li]
        else:
            cum[:, :, li] = (cum[:, :, li - 1] * li + lead_score[:, :, li]) / (li + 1)
    lo = np.percentile(cum[1:], 5, axis=0)  # (M,L)
    out: list[int | None] = []
    for mi in range(M):
        best = 0
        for li in range(L):
            # 该 lead 在所有块都没有数据 → 后面的“累计可信”不再成立
            if not (lead_cov[0, mi, li] > 0):
                break
            if lo[mi, li] > floor:
                best = li + 1
            else:
                break
        out.append(best)
    return out


# ---------------------------------------------------------------- 主入口


def _empty_result(models: list[str], cfg: V12Config,
                  reason: str = "没有可用目标案例") -> dict[str, Any]:
    """没有任何非空块时的安全返回：分数全部 None，不伪造 0/50。"""
    empty_row = {
        "score": None, "score_raw": None, "skill_score": None,
        "service_score": None, "temp_score": None, "precip_score": None,
        "temp_skill": None, "precip_skill": None,
        "temp_score_raw": None, "precip_score_raw": None,
        "coverage": 0.0, "coverage_temp": 0.0, "coverage_precip": 0.0,
        "u_cond": None, "u_cond_temp": None, "u_cond_precip": None,
        "gap_to_perfect": None, "tier": None, "ci90": None,
        "champion_pct": None, "sig_vs_top": None, "p_vs_top": None,
        "l_star": None, "n_temp_targets": 0, "n_precip_targets": 0,
        "n_blocks": 0, "tenure_blocks": 0, "first_block": None,
        "horizon_days": 0, "qualified": False, "rk": None,
        "evidence_note": reason,
    }
    boards = {name: {m: dict(empty_row) for m in models}
              for name in ("all", "hourly", "daily")}
    return {
        "boards": boards,
        "lead_boards": {},
        "trend": {track: {"overall": {}, "temp": {}, "precip": {}}
                  for track in ("hourly", "daily", "all")},
        "meta": {
            "scheme": SCHEME_VERSION,
            "alpha": cfg.alpha,
            "beta_occ": cfg.beta_occ,
            "full_leads": int(cfg.full_leads),
            "definition": "没有可用目标案例；不发布分数（—），不是 0 或 50。",
            "empty": True,
            "reason": reason,
        },
        "point_scores": {name: np.full(len(models), np.nan)
                         for name in ("all", "hourly", "daily")},
        "bootstrap": None,
    }


def score_panel(panel: dict, models: list[str], hourly_leads: int,
                daily_leads: int, cfg: V12Config | None = None,
                *, design_models: Sequence[str] | None = None,
                bootstrap: bool = True) -> dict[str, Any]:
    """计算 skill-v12 的 AFS 单榜。

    参数
    ----
    panel : 分块面板（与 `score_v11.score_panel` 同构）。
    models : 本次要发布的源。
    design_models : 冻结设计队列（决定目标总体、阈值证据、锚点面板）。
    bootstrap : False 时只算点估计（测试用；CI 给 None）。
    """
    cfg = cfg or V12Config()
    H, D = int(hourly_leads), int(daily_leads)
    Lfull = min(int(cfg.full_leads), max(H, D))
    if not models:
        raise ValueError("models 不能为空")
    blocks = panel.get("blocks") or []
    if not blocks:
        return _empty_result(models, cfg, "panel 没有 blocks")
    design_models = list(design_models or models)
    same_design = design_models == list(models)
    bw = _block_days(panel)
    K = len(blocks)

    # ---- 设计侧原料 ----
    dh = _extract_temp(panel, design_models, "hourly", None, min(H, Lfull), cfg.min_sample)
    dx = _extract_temp(panel, design_models, "daily", "max", min(D, Lfull), cfg.min_sample)
    dn = _extract_temp(panel, design_models, "daily", "min", min(D, Lfull), cfg.min_sample)
    dph = _extract_precip(panel, design_models, "hourly", min(H, Lfull), cfg)
    dpd = _extract_precip(panel, design_models, "daily", min(D, Lfull), cfg)

    # ---- 非空块：某分量至少有一个设计源有数据 ----
    def _block_present(raw) -> np.ndarray:
        # raw.has 形状 (M,K,L) 或 (M,K,L,[T])
        if hasattr(raw, "has"):
            return np.asarray(raw.has).any(axis=(0, 2))
        return np.zeros(K, dtype=bool)

    # 温度三个目标与降水两轨的块集合分别取并集，避免“某轨某块全缺”
    # 把所有源都误记成缺报。
    present_th = _block_present(dh) | _block_present(dx) | _block_present(dn)
    present_ph = _block_present(dph)
    present_pd = _block_present(dpd)
    present_all = present_th | present_ph | present_pd
    if not present_all.any():
        return _empty_result(models, cfg, "没有非空块（所有设计源都无数据）")
    # 只保留非空块，并从 0 重排（空块不进入任何分母）。
    keep_idx = np.flatnonzero(present_all)
    if keep_idx.size < K:
        blocks = [blocks[i] for i in keep_idx]
        bw = bw[keep_idx]
        K = len(blocks)
        panel = _slice_panel(panel, keep_idx)
        # 重新抽取（块数变了）
        dh = _extract_temp(panel, design_models, "hourly", None, min(H, Lfull), cfg.min_sample)
        dx = _extract_temp(panel, design_models, "daily", "max", min(D, Lfull), cfg.min_sample)
        dn = _extract_temp(panel, design_models, "daily", "min", min(D, Lfull), cfg.min_sample)
        dph = _extract_precip(panel, design_models, "hourly", min(H, Lfull), cfg)
        dpd = _extract_precip(panel, design_models, "daily", min(D, Lfull), cfg)
        present_th = _block_present(dh) | _block_present(dx) | _block_present(dn)
        present_ph = _block_present(dph)
        present_pd = _block_present(dpd)

    # ---- 评分侧原料 ----
    if same_design:
        rh, rx, rn, rph, rpd = dh, dx, dn, dph, dpd
    else:
        rh = _extract_temp(panel, models, "hourly", None, min(H, Lfull), cfg.min_sample)
        rx = _extract_temp(panel, models, "daily", "max", min(D, Lfull), cfg.min_sample)
        rn = _extract_temp(panel, models, "daily", "min", min(D, Lfull), cfg.min_sample)
        rph = _extract_precip(panel, models, "hourly", min(H, Lfull), cfg)
        rpd = _extract_precip(panel, models, "daily", min(D, Lfull), cfg)

    # ---- 阈值证据权重（只由设计侧观测决定） ----
    ev_h, om_h = _threshold_evidence(panel, design_models, "hourly", min(H, Lfull), cfg)
    ev_d, om_d = _threshold_evidence(panel, design_models, "daily", min(D, Lfull), cfg)

    # ---- 分量定义 ----
    comps: list[dict[str, Any]] = []
    # 温度：三个目标
    for name, raw, track, part, L in (
            ("t_hourly", rh, "hourly", None, min(H, Lfull)),
            ("t_max", rx, "daily", "max", min(D, Lfull)),
            ("t_min", rn, "daily", "min", min(D, Lfull))):
        present = _block_present(raw)
        comps.append({"name": name, "kind": "temp", "track": track,
                      "part": part, "leads": L, "raw": raw,
                      "bw": np.where(present, bw, 0.0),
                      "lead_w": cfg.lead_weights(L),
                      "first": np.stack([_first_index(raw.has[:, :, li])
                                         for li in range(L)], axis=1)
                      if L else np.zeros((len(models), 0), dtype=int),
                      "anchor": _anchor_mask(raw.has, present, cfg)})
    # 降水：两条轨道
    for name, raw, track, L, om in (
            ("p_hourly", rph, "hourly", min(H, Lfull), om_h),
            ("p_daily", rpd, "daily", min(D, Lfull), om_d)):
        present = _block_present(raw)
        comps.append({"name": name, "kind": "precip", "track": track,
                      "leads": L, "raw": raw,
                      "bw": np.where(present, bw, 0.0),
                      "lead_w": cfg.lead_weights(L),
                      "first": np.stack([_first_index(raw.has[:, :, li])
                                         for li in range(L)], axis=1)
                      if L else np.zeros((len(models), 0), dtype=int),
                      "anchor": _anchor_mask(raw.has, present, cfg),
                      "omega": om})

    # ---- bootstrap 计数：第 0 行是“每块一次”的全样本点估计 ----
    identity = np.ones((1, K), dtype=int)
    if bootstrap:
        rng = np.random.default_rng(int(cfg.seed))
        draws = rng.multinomial(K, np.full(K, 1.0 / K),
                                size=max(10, int(cfg.bootstrap_runs)))
        counts = np.vstack([identity, draws])
    else:
        counts = identity

    # ---- 逐分量评分 ----
    for comp in comps:
        if comp["kind"] == "temp":
            comp["score"], comp["coverage"], comp["skill"] = _temp_lead_scores(
                comp["raw"], comp["bw"], comp["lead_w"], comp["first"],
                comp["anchor"], cfg, counts)
        else:
            comp["score"], comp["coverage"], comp["skill"] = _precip_lead_scores(
                comp["raw"], comp["bw"], comp["first"], comp["anchor"],
                comp["omega"], cfg, counts)

    # ---- 维度合成 ----
    by_name = {c["name"]: c for c in comps}

    def _dim(names: list[str], weights: Sequence[float],
             lead_key: str = "lead_w"):
        parts = []
        for name in names:
            c = by_name[name]
            s, cov, num, den = _lead_weighted(
                c["score"], c["coverage"], c["skill"], c[lead_key])
            parts.append((s, cov.copy(), num, den))
        return _combine(parts, weights)

    twh, twd = cfg.track_weights()
    tgw = list(cfg.temp_target_weights)
    # 全时效总榜：温度三目标、降水两轨（1..full_leads）
    T_all = _dim(["t_hourly", "t_max", "t_min"], tgw)
    P_all = _dim(["p_hourly", "p_daily"], [twh, twd])
    # 小时榜：逐小时温度 + 小时降水
    T_h = _dim(["t_hourly"], [1.0])
    P_h = _dim(["p_hourly"], [1.0])
    # 日榜：Tmax/Tmin + 日降水
    T_d = _dim(["t_max", "t_min"], [0.5, 0.5])
    P_d = _dim(["p_daily"], [1.0])

    def _final(t, p):
        a = float(cfg.alpha)
        s = a * t[0] + (1 - a) * p[0]
        c = a * t[1] + (1 - a) * p[1]
        # 覆盖内技能：50 + [α(T−50)+(1−α)(P−50)] / C
        with np.errstate(invalid="ignore", divide="ignore"):
            sk = np.where(c > 0,
                          50.0 + (a * (t[0] - 50.0) + (1 - a) * (p[0] - 50.0))
                          / np.where(c > 0, c, 1.0),
                          np.nan)
        return (np.clip(s, 0.0, 100.0), np.clip(c, 0.0, 1.0),
                np.clip(sk, 0.0, 100.0))

    boards_arr = {
        "all": _final(T_all, P_all),
        "hourly": _final(T_h, P_h),
        "daily": _final(T_d, P_d),
    }

    # 逐 lead 综合：用于 L* 与 lead_boards
    Lmax = max([c["leads"] for c in comps] or [0])
    lead_all = np.full((counts.shape[0], len(models), Lmax), 50.0)
    lead_cov = np.zeros((counts.shape[0], len(models), Lmax))
    for li in range(Lmax):
        t_parts, t_ws, p_parts, p_ws = [], [], [], []
        for name, w in (("t_hourly", tgw[0]), ("t_max", tgw[1]), ("t_min", tgw[2])):
            c = by_name[name]
            if li < c["leads"]:
                t_parts.append(c["score"][:, :, li])
                t_ws.append(w)
        for name, w in (("p_hourly", twh), ("p_daily", twd)):
            c = by_name[name]
            if li < c["leads"]:
                p_parts.append(c["score"][:, :, li])
                p_ws.append(w)
        if t_parts and p_parts:
            t = sum(w * x for w, x in zip(t_ws, t_parts)) / sum(t_ws)
            p = sum(w * x for w, x in zip(p_ws, p_parts)) / sum(p_ws)
            lead_all[:, :, li] = np.clip(
                float(cfg.alpha) * t + (1 - float(cfg.alpha)) * p, 0.0, 100.0)
            # 覆盖：与分数同权重
            t_cov, p_cov = [], []
            for name, w in (("t_hourly", tgw[0]), ("t_max", tgw[1]), ("t_min", tgw[2])):
                c = by_name[name]
                if li < c["leads"]:
                    t_cov.append(w * c["coverage"][:, :, li])
            for name, w in (("p_hourly", twh), ("p_daily", twd)):
                c = by_name[name]
                if li < c["leads"]:
                    p_cov.append(w * c["coverage"][:, :, li])
            tc = sum(t_cov) / sum(t_ws) if t_cov else np.zeros_like(lead_cov[:, :, 0])
            pc = sum(p_cov) / sum(p_ws) if p_cov else np.zeros_like(lead_cov[:, :, 0])
            lead_cov[:, :, li] = np.clip(
                float(cfg.alpha) * tc + (1 - float(cfg.alpha)) * pc, 0.0, 1.0)

    # ---- 发布行 ----
    ev_h_map = {f"{thr:g}": int(ev_h[i]) for i, thr in enumerate(cfg.hourly_thresholds)}
    ev_d_map = {f"{thr:g}": int(ev_d[i]) for i, thr in enumerate(cfg.daily_thresholds)}

    def _rows(name: str, arr: tuple[np.ndarray, np.ndarray, np.ndarray],
              t_dim: tuple, p_dim: tuple) -> dict[str, dict]:
        s, c, sk = arr
        point = s[0]
        # 源级有效块数：任一轨道/目标有数据的块数（同一块只计一次）
        block_count = np.zeros(len(models), dtype=int)
        for mi in range(len(models)):
            ks = set()
            for nm in ("t_hourly", "t_max", "t_min", "p_hourly", "p_daily"):
                comp = by_name[nm]
                for li in range(comp["leads"]):
                    ks |= set(np.flatnonzero(comp["raw"].has[mi, :, li]).tolist())
            block_count[mi] = len(ks)
        # 资格：至少 min_rank_blocks 个有效块，且温度/降水都有覆盖
        eligible = ((block_count >= cfg.min_rank_blocks)
                    & (c[0] > 0)
                    & (t_dim[1][0] > 0)
                    & (p_dim[1][0] > 0))
        if bootstrap:
            summ = _summarize(s[1:], point, eligible, int(cfg.tier_max),
                              float(cfg.tier_min_diff))
            lstar = _l_star(lead_all, lead_cov, float(cfg.l_star_floor))
        else:
            summ = {"ci90": [None] * len(models), "tier": [None] * len(models),
                    "champion_pct": [None] * len(models),
                    "sig_vs_top": [None] * len(models),
                    "p_vs_top": [None] * len(models), "top": None}
            lstar = [None] * len(models)
        out: dict[str, dict] = {}
        has_any = np.array([np.isfinite(point[mi]) and c[0, mi] > 0
                            for mi in range(len(models))])

        # 首块与 horizon
        first_block = []
        horizon = []
        for mi in range(len(models)):
            idxs = []
            hz = 0
            for nm in ("t_hourly", "t_max", "t_min", "p_hourly", "p_daily"):
                comp = by_name[nm]
                for li in range(comp["leads"]):
                    if comp["raw"].has[mi, :, li].any():
                        idxs.extend(np.flatnonzero(comp["raw"].has[mi, :, li]).tolist())
                        hz = max(hz, li + 1)
            first_block.append(int(min(idxs)) if idxs else None)
            horizon.append(int(hz))
        for mi, m in enumerate(models):
            q = float(point[mi]) if has_any[mi] else None
            t_val = float(t_dim[0][0, mi]) if t_dim[1][0, mi] > 0 else None
            p_val = float(p_dim[0][0, mi]) if p_dim[1][0, mi] > 0 else None
            t_sk = float(t_dim[2][0, mi]) if t_dim[3][0, mi] > 0 else None
            p_sk = float(p_dim[2][0, mi]) if p_dim[3][0, mi] > 0 else None
            cov = float(c[0, mi])
            out[m] = {
                "score": round(q, 2) if q is not None else None,
                "score_raw": round(q, 2) if q is not None else None,
                "skill_score": (round(float(sk[0, mi]), 2)
                                if has_any[mi] and np.isfinite(sk[0, mi]) else None),
                "service_score": round(q, 2) if q is not None else None,
                "temp_score": round(t_val, 2) if t_val is not None else None,
                "precip_score": round(p_val, 2) if p_val is not None else None,
                "temp_skill": round(t_sk, 2) if t_sk is not None else None,
                "precip_skill": round(p_sk, 2) if p_sk is not None else None,
                "temp_score_raw": round(t_val, 2) if t_val is not None else None,
                "precip_score_raw": round(p_val, 2) if p_val is not None else None,
                "coverage": round(cov, 4),
                "coverage_temp": round(float(t_dim[1][0, mi]), 4),
                "coverage_precip": round(float(p_dim[1][0, mi]), 4),
                # 兼容旧页面字段：u_cond 现在是“覆盖内技能/100”，不是绝对效用。
                "u_cond": (round(float(sk[0, mi]) / 100.0, 4)
                           if has_any[mi] and np.isfinite(sk[0, mi]) else None),
                "u_cond_temp": (round(t_sk / 100.0, 4) if t_sk is not None else None),
                "u_cond_precip": (round(p_sk / 100.0, 4) if p_sk is not None else None),
                "gap_to_perfect": (round(100.0 - q, 2) if q is not None else None),
                "tier": (summ["tier"][mi] if eligible[mi] else None),
                "ci90": (summ["ci90"][mi] if has_any[mi] else None),
                "champion_pct": (summ["champion_pct"][mi] if eligible[mi] else None),
                "sig_vs_top": (summ["sig_vs_top"][mi] if eligible[mi] else None),
                "p_vs_top": (summ["p_vs_top"][mi] if eligible[mi] else None),
                "l_star": (lstar[mi] if block_count[mi] > 0 else None),
                "n_temp_targets": int(sum(
                    int(by_name[nm]["raw"].has[mi].sum())
                    for nm in ("t_hourly", "t_max", "t_min"))),
                "n_precip_targets": int(sum(
                    int(by_name[nm]["raw"].has[mi].sum())
                    for nm in ("p_hourly", "p_daily"))),
                "n_blocks": int(block_count[mi]),
                "tenure_blocks": int(block_count[mi]),
                "first_block": first_block[mi],
                "horizon_days": horizon[mi],
                "qualified": bool(eligible[mi]),
                "evidence_note": (
                    None if eligible[mi] else
                    "无有效预报：不参与排名" if block_count[mi] == 0 else
                    "观察中：有效块 < %d 或温度/降水证据不足" % cfg.min_rank_blocks),
            }
        # 名次：只对合格行排序
        ranked = [i for i in np.argsort(-point)
                  if eligible[int(i)] and np.isfinite(point[int(i)])]
        for rank, mi in enumerate(ranked, start=1):
            out[models[int(mi)]]["rk"] = rank
        for m in models:
            out[m].setdefault("rk", None)
        return out

    boards = {
        "all": _rows("all", boards_arr["all"], T_all, P_all),
        "hourly": _rows("hourly", boards_arr["hourly"], T_h, P_h),
        "daily": _rows("daily", boards_arr["daily"], T_d, P_d),
    }

    # ---- lead_boards / trend（与榜面同源） ----
    lead_boards: dict[str, dict[str, dict[str, Any]]] = {}
    for li in range(1, Lmax + 1):
        t_parts, t_ws, p_parts, p_ws = [], [], [], []
        for name, w in (("t_hourly", tgw[0]), ("t_max", tgw[1]), ("t_min", tgw[2])):
            c = by_name[name]
            if li <= c["leads"]:
                t_parts.append(c["score"][0, :, li - 1])
                t_ws.append(w)
        for name, w in (("p_hourly", twh), ("p_daily", twd)):
            c = by_name[name]
            if li <= c["leads"]:
                p_parts.append(c["score"][0, :, li - 1])
                p_ws.append(w)
        if not t_parts or not p_parts:
            continue
        t = sum(w * x for w, x in zip(t_ws, t_parts)) / sum(t_ws)
        p = sum(w * x for w, x in zip(p_ws, p_parts)) / sum(p_ws)
        t_cov = sum(w * by_name[nm]["coverage"][0, :, li - 1]
                    for nm, w in (("t_hourly", tgw[0]), ("t_max", tgw[1]),
                                  ("t_min", tgw[2]))
                    if li <= by_name[nm]["leads"]) / sum(t_ws)
        p_cov = sum(w * by_name[nm]["coverage"][0, :, li - 1]
                    for nm, w in (("p_hourly", twh), ("p_daily", twd))
                    if li <= by_name[nm]["leads"]) / sum(p_ws)
        s = np.clip(float(cfg.alpha) * t + (1 - float(cfg.alpha)) * p, 0.0, 100.0)
        lead_boards[f"all:{li}d"] = {
            m: {"score": (round(float(s[mi]), 2)
                          if (t_cov[mi] > 0 or p_cov[mi] > 0) else None),
                "temp_score": round(float(t[mi]), 2) if t_cov[mi] > 0 else None,
                "precip_score": round(float(p[mi]), 2) if p_cov[mi] > 0 else None,
                "coverage": round(float(float(cfg.alpha) * t_cov[mi]
                                       + (1 - float(cfg.alpha)) * p_cov[mi]), 4)}
            for mi, m in enumerate(models)}
        # 小时/日轨各自视图
        if li <= H:
            ch = by_name["t_hourly"]
            cph = by_name["p_hourly"]
            if li <= ch["leads"] and li <= cph["leads"]:
                sh = np.clip(float(cfg.alpha) * ch["score"][0, :, li - 1]
                             + (1 - float(cfg.alpha)) * cph["score"][0, :, li - 1], 0, 100)
                tc = ch["coverage"][0, :, li - 1]
                pc = cph["coverage"][0, :, li - 1]
                lead_boards[f"hourly:{li}d"] = {
                    m: {"score": (round(float(sh[mi]), 2)
                                  if (tc[mi] > 0 or pc[mi] > 0) else None),
                        "temp_score": (round(float(ch["score"][0, mi, li - 1]), 2)
                                       if tc[mi] > 0 else None),
                        "precip_score": (round(float(cph["score"][0, mi, li - 1]), 2)
                                         if pc[mi] > 0 else None),
                        "coverage": round(float(float(cfg.alpha) * tc[mi]
                                               + (1 - float(cfg.alpha)) * pc[mi]), 4)}
                    for mi, m in enumerate(models)}
        if li <= D:
            cx = by_name["t_max"]
            cn = by_name["t_min"]
            cpd = by_name["p_daily"]
            if li <= cx["leads"] and li <= cn["leads"] and li <= cpd["leads"]:
                td = 0.5 * (cx["score"][0, :, li - 1] + cn["score"][0, :, li - 1])
                sd = np.clip(float(cfg.alpha) * td
                             + (1 - float(cfg.alpha)) * cpd["score"][0, :, li - 1], 0, 100)
                tc = 0.5 * (cx["coverage"][0, :, li - 1]
                            + cn["coverage"][0, :, li - 1])
                pc = cpd["coverage"][0, :, li - 1]
                lead_boards[f"daily:{li}d"] = {
                    m: {"score": (round(float(sd[mi]), 2)
                                  if (tc[mi] > 0 or pc[mi] > 0) else None),
                        "temp_score": (round(float(td[mi]), 2)
                                       if tc[mi] > 0 else None),
                        "precip_score": (round(float(cpd["score"][0, mi, li - 1]), 2)
                                         if pc[mi] > 0 else None),
                        "coverage": round(float(float(cfg.alpha) * tc[mi]
                                               + (1 - float(cfg.alpha)) * pc[mi]), 4)}
                    for mi, m in enumerate(models)}

    trend: dict[str, dict[str, dict[str, dict[str, float | None]]]] = {}
    for track in ("hourly", "daily", "all"):
        block = {"overall": {}, "temp": {}, "precip": {}}
        for m in models:
            vals = {"overall": {}, "temp": {}, "precip": {}}
            for li in range(1, Lmax + 1):
                s = (lead_boards.get(f"{track}:{li}d") or {}).get(m)
                for dim in vals:
                    vals[dim][f"{li}d"] = None if s is None else s.get(
                        {"overall": "score", "temp": "temp_score",
                         "precip": "precip_score"}[dim])
            for dim in block:
                block[dim][m] = vals[dim]
        trend[track] = block

    meta = {
        "scheme": SCHEME_VERSION,
        "alpha": cfg.alpha,
        "beta_occ": cfg.beta_occ,
        "full_leads": int(Lfull),
        "lead_half_life_days": cfg.lead_half_life_days,
        "track_weights": {"hourly": twh, "daily": twd},
        "temp_target_weights": list(cfg.temp_target_weights),
        "hourly_thresholds": list(cfg.hourly_thresholds),
        "daily_thresholds": list(cfg.daily_thresholds),
        "hourly_threshold_events": ev_h_map,
        "daily_threshold_events": ev_d_map,
        "hourly_threshold_weights": [round(float(x), 4) for x in om_h],
        "daily_threshold_weights": [round(float(x), 4) for x in om_d],
        "bias_tolerance": cfg.bias_tol,
        "bias_gamma": cfg.bias_gamma,
        "amount_bias_tolerance": cfg.amount_bias_tol,
        "amount_bias_gamma": cfg.amount_bias_gamma,
        "min_sample": cfg.min_sample,
        "evidence_ref_events": cfg.evidence_ref_events,
        "bridge_min_blocks": cfg.bridge_min_blocks,
        "anchor_frac": cfg.anchor_frac,
        "min_rank_blocks": cfg.min_rank_blocks,
        "tier_max": cfg.tier_max,
        "tier_min_diff": cfg.tier_min_diff,
        "l_star_floor": cfg.l_star_floor,
        "seed": cfg.seed,
        "bootstrap_runs": cfg.bootstrap_runs if bootstrap else 0,
        "design_models": design_models,
        "anchors": {c["name"]: int(c["anchor"].sum(axis=0).max())
                    for c in comps},
        "definition": (
            "AFS = 50 + C·(A_covered−50)。A_covered 是覆盖内相对气候态的技能分："
            "温度用 MSE 技能；降水用类平衡晴雨决策分（含频率偏差护栏与独立事件"
            "阈值权重）加雨量 MAE 技能；50=打平气候态/朴素基线，100=完美，0=最差；"
            "缺报、短时效、数据缺口按 50 计入；晚接入用同台桥接校正难度；"
            "空块不进入分母。综合分覆盖 1–full_leads 天（按源实际提供的 lead）；"
            "长时效的坏预报会拉低 A_covered，不提供长时效只降低覆盖 C。"),
        "anchors_semantics": {
            "100": "所有目标案例完美",
            "50": "打平免费气候态/朴素基线（温度=气候态 MSE，降水=无信息决策/恒晴/恒雨）",
            "0": "相对气候态的损失达到或超过 2 倍（技能 ≤ −1）",
            "negative": "不允许；技能先裁剪到 [−1,1] 再映射",
        },
    }
    return {
        "boards": boards,
        "lead_boards": lead_boards,
        "trend": trend,
        "meta": meta,
        "point_scores": {name: np.asarray(arr[0][0], dtype=float)
                         for name, arr in boards_arr.items()},
        "bootstrap": ({"afs": {name: np.asarray(arr[0], dtype=float)
                               for name, arr in boards_arr.items()},
                       "lead_score": lead_all,
                       "lead_coverage": lead_cov} if bootstrap else None),
    }


def _slice_panel(panel: dict, idx: np.ndarray) -> dict:
    """按块下标切片面板（只保留非空块）。"""
    blocks = panel.get("blocks") or []
    keep = [blocks[i] for i in idx]
    keys = {b["key"] for b in keep}
    out = dict(panel)
    out["blocks"] = keep
    out["cells"] = {k: v for k, v in (panel.get("cells") or {}).items() if k in keys}
    if panel.get("stats"):
        out["stats"] = {k: v for k, v in panel["stats"].items() if k in keys}
    if panel.get("absent_families"):
        out["absent_families"] = panel["absent_families"]
    return out


def _anchor_mask(has: np.ndarray, present: np.ndarray,
                 cfg: V12Config) -> np.ndarray:
    """每个 lead 的锚点面板掩码 `(M,L)`。

    锚点 = 在该 lead 上覆盖至少 `anchor_frac` 非空块的源；不足 3 个时
    退回“该 lead 有任意数据的源”；仍不足 3 个则没有锚点（不做桥接）。
    """
    M, K, L = has.shape
    out = np.zeros((M, L), dtype=bool)
    n_present = max(int(present.sum()), 1)
    for li in range(L):
        cov = has[:, :, li].sum(axis=1)
        m = cov >= max(2, int(math.ceil(cfg.anchor_frac * n_present)))
        if m.sum() < 3:
            m = cov > 0
        if m.sum() < 3:
            m[:] = False
        out[:, li] = m
    return out
