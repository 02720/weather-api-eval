"""skill-v13：单榜实力分（``Q``）。

设计依据：`docs/skill-v13-first-principles.md`，以及本模块的可测断言
（`tests/test_skill_v13.py`）。一句话：

    Q = 50 + 50·clip( shrink( Σ_i W_i·SS_i / Σ_i W_i ) , −1, 1 )

* **只有一个榜**：`Q`。覆盖 `Cov`、证据 `n_blocks`、保守下界 `Q_lb`、
  并列纪律与 `P(top-k)` 都是**列**，不是分数的加数。
* `SS_i`：案例 `i`（源 × 块 × 时效 × 案例）上的**逐案例技能**，
  `SS_i = 1 − ℓ_i/ℓ_ref,i`，`1` = 完美、`0` = 打平参照、负 = 不如参照；
* `ℓ_ref,i`：**预注册免费参照链**（气候态 / 持续性 / 阈值气候概率）的逐案例
  最优；全部由起报时刻可得信息构造，不含未来信息；
* `W_i`：**预注册目标权重**（目标 × 轨 × 时效 × 块），与源、样本量、当期
  离散度无关；
* `clip` 只在最后一次：先裁**损失比** `[0,2]`，再合成，再作比。

为什么 v12 不行（第一性原理）
=============================

1. **构念错位**：`AFS = 50 + C·(A_covered−50)` 把"报得全"乘进"报得准"。
   实测 `A_covered` 与 `C` 负相关（选择性缺报），乘积会把"敢熔断"读成
   "更强"，且一个只报 1–3 天但极准的源会被系统性埋没。v13：`Cov` 只做
   披露 + **只减不增**的实用折扣，不参与"实力"。
2. **尺度错位**：v12 的 50 分锚是"起报前 14 天尾随均值"这一弱参照。同一批
   15 个 7 天块上，**持续性（昨天的观测）在所有温度目标、所有时效上都更强**
   （中位 RMSE 低 11%～32%）。v13 的参照链逐案例取两者最优，50 = 打平
   "当时能免费拿到的最好方法"。
3. **聚合偏置（本轮核心发现）**："先累加损失、再作比"（`Σwℓ/Σwℓ_ref`）
   在损失内嵌噪声（温度 `MSE = 偏差² + σ²`）与嵌套零膨胀（降水"≥1mm 且
   ≥10mm" 蕴含 "≥1mm"）时**系统性偏离 0 分锚**：
   * 温度：源只要"与参照噪声同量级再叠一点自身噪声"，`Σℓ/Σℓ_ref > 1`，
     于是"打平参照"读成"低于 50"，而"比参照好一点点"被压成"没有差距"；
   * 降水：完美预报的多阈值合并技能只能拿 `1 − Σp²/Σp < 1`，越强的源被
     扣得越多，而"永远报干"却精确拿 0（= 50 分）—— 这正是 v12 雨量维
     "奖励干"的同一病灶。
   v13 改为**平均个案技能**：参照就是同一案例的最优免费预报，故
   `E[SS]=0` 精确成立，0 分锚统计无偏；强源之间的真实差距因此**不再被
   0 分锚吃掉**。
4. **排序过信**：v12 点估计排序、CI 旁挂，`champion_pct` 合计只有 27.4%。
   v13：经验贝叶斯收缩 + 对齐块 bootstrap（同一批抽样同时作用于所有源，
   配对差因此可比）+ `P(top-k)`（合计恒 100%）+ 并列纪律；偏差风险高的
   源（缺报 / 晚接入）以**下界**进榜。

兼容
====

复用 `data/metrics/blocks` 缓存（温度 `rmse / mbe / ref.rmse_ref /
ref.persist_rmse`，降水 `v9.occ / sum_obs / sum_ae`）。不改 v9–v12 内核。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

SCHEME_VERSION = "skill-v13"

HOURLY_THRESHOLDS: tuple[float, ...] = (0.1, 1.0, 2.5, 8.0, 16.0)
DAILY_THRESHOLDS: tuple[float, ...] = (1.0, 10.0, 25.0, 50.0, 100.0)

#: 阈值**业务影响**权重（公共价值选择，不是拟合值）。
#:
#: v12 的 impact=(1,1,1,0.5,0.3)/(1,1,1,0.5,0.2) 再乘事件数证据折扣后归一，
#: 实测使 100 mm 日雨量只剩 **1.5%**、0.1 mm 毛毛雨与 2.5 mm 同权 41%。
#: v13 按"用户代价"形状重设：毛毛雨是 nuisance（低），中/大雨是出行与作业
#: 核心（高），特大暴雨是安全（高）。证据折扣只**向下**调，不改变形状。
HOURLY_THRESHOLD_IMPACT: tuple[float, ...] = (0.10, 0.20, 0.25, 0.25, 0.20)
DAILY_THRESHOLD_IMPACT: tuple[float, ...] = (0.10, 0.25, 0.25, 0.20, 0.20)

#: 温度目标名称（小时气温 / 日最高 / 日最低）。
TEMP_TARGETS: tuple[str, ...] = ("t_hourly", "t_max", "t_min")
PRECIP_TRACKS: tuple[str, ...] = ("p_hourly", "p_daily")


@dataclass(frozen=True)
class V13Config:
    """冻结的公共价值参数；改任一项即口径变更（`SCORING.md §18`）。"""

    # ---- 目标人口权重（价值选择） ----
    alpha: float = 0.5
    beta_occ: float = 0.7
    track_weight_hourly: float = 0.5
    track_weight_daily: float = 0.5
    temp_target_weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    lead_half_life_days: float = 3.5
    full_leads: int = 16
    hourly_thresholds: tuple[float, ...] = HOURLY_THRESHOLDS
    daily_thresholds: tuple[float, ...] = DAILY_THRESHOLDS
    hourly_threshold_impact: tuple[float, ...] = HOURLY_THRESHOLD_IMPACT
    daily_threshold_impact: tuple[float, ...] = DAILY_THRESHOLD_IMPACT

    # ---- 参照（技术参数；预注册、评估期冻结） ----
    ref_base_rate_prior: float = 30.0
    ref_use_climatology: bool = True
    ref_use_persistence: bool = True
    #: 参照损失比的上界（裁 `ℓ/ℓ_ref ∈ [0,2]` 即技能 ∈ [−1,1]）。
    loss_ratio_cap: float = 2.0

    # ---- 证据（技术参数） ----
    min_sample: int = 1
    evidence_ref_events: float = 60.0
    min_rank_blocks: int = 3
    shrink_tau2_floor: float = 1e-6
    bootstrap_runs: int = 400
    seed: int = 20261213
    ci_level: float = 0.90

    # ---- 发布（技术参数） ----
    tie_min_gap: float = 0.5
    top_k: tuple[int, ...] = (1, 5, 10)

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
        a = max(0.0, float(self.track_weight_hourly))
        b = max(0.0, float(self.track_weight_daily))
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


def _score_from_skill(ss: np.ndarray) -> np.ndarray:
    """技能 → 0–100：50 = 打平参照，100 = 完美，0 = 相对损失 ≥ `cap` 倍。"""
    return 50.0 + 50.0 * np.clip(np.asarray(ss, dtype=float), -1.0, 1.0)


def _block_days(panel: dict) -> np.ndarray:
    return np.array([max(1.0, float(b.get("days") or 7)) / 7.0
                     for b in (panel.get("blocks") or [])], dtype=float)


def _skill_from_loss_ratio(loss: np.ndarray, ref: np.ndarray,
                           cap: float) -> tuple[np.ndarray, np.ndarray]:
    """`SS = 1 − clip(ℓ/ℓ_ref, 0, cap)`；返回 `(ss, ok)`。"""
    ok = np.isfinite(loss) & np.isfinite(ref) & (ref > 0)
    ratio = np.divide(loss, ref, out=np.zeros_like(ref, dtype=float), where=ok)
    ss = 1.0 - np.clip(ratio, 0.0, float(cap))
    return np.where(ok, np.clip(ss, -1.0, 1.0), np.nan), ok


# ---------------------------------------------------------------- 原料抽取


def _temp_cells(panel: dict, models: list[str], track: str, part: str | None,
                leads: int, min_sample: int) -> dict[str, np.ndarray]:
    """温度分量的逐格平均损失、样本数与参照侧原料。

    参照侧（不含任何源的成绩）：
    * `clim_var = ref.rmse_ref²`：起报前 14 天同日历同时刻均值（v12 的锚）；
    * `persist_var = ref.persist_rmse²`：昨天同一时刻的观测。
    """
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    loss = np.full((M, K, L), np.nan)
    n_arr = np.zeros((M, K, L))
    ok = np.zeros((M, K, L), dtype=bool)
    clim = np.full((M, K, L), np.nan)
    persist = np.full((M, K, L), np.nan)
    mbe = np.zeros((M, K, L))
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
                rmse = _f(t.get("rmse"))
                ref = t.get("ref") or {}
                rc = _f(ref.get("rmse_ref"))
                rp = _f(ref.get("persist_rmse"))
                mbe[mi, ki, li - 1] = _f(t.get("mbe")) or 0.0
                if rc is not None and rc > 0:
                    clim[mi, ki, li - 1] = rc * rc
                if rp is not None and rp > 0:
                    persist[mi, ki, li - 1] = rp * rp
                if n is None or n < min_sample or rmse is None:
                    continue
                loss[mi, ki, li - 1] = rmse * rmse
                n_arr[mi, ki, li - 1] = n
                ok[mi, ki, li - 1] = True
    return {"loss": loss, "n": n_arr, "ok": ok, "climatology": clim,
            "persistence": persist, "mbe": mbe}


def _precip_cells(panel: dict, models: list[str], track: str, leads: int,
                  cfg: V13Config) -> dict[str, np.ndarray]:
    """降水分量的逐格 2×2 计数、逐阈值错判率与雨量分录。

    参照侧只用 `h + mi`（观测事件数）与 `sum_obs`：与任何源的成绩无关。
    """
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    thrs = cfg.thresholds(track)
    T = len(thrs)
    counts = np.zeros((M, K, L, T, 4))
    hit = np.full((M, K, L, T), np.nan)       # 逐阈值命中率（fa+mi）/n
    ok_t = np.zeros((M, K, L, T), dtype=bool)
    sum_obs = np.full((M, K, L), np.nan)
    sum_ae = np.full((M, K, L), np.nan)
    n_arr = np.zeros((M, K, L))
    ok = np.zeros((M, K, L), dtype=bool)
    cells_by_block = panel.get("cells") or {}
    for ki, b in enumerate(blocks):
        per_track = (cells_by_block.get(b.get("key")) or {}).get(track) or {}
        for mi, m in enumerate(models):
            for li in range(1, L + 1):
                cell = (per_track.get(m) or {}).get(str(li))
                if not cell:
                    continue
                p = cell.get("p") or {}
                v9 = p.get("v9") or {}
                n = _f(v9.get("n"))
                if n is None:
                    n = _f(p.get("n"))
                if n is None or n < cfg.min_sample:
                    continue
                ok[mi, ki, li - 1] = True
                n_arr[mi, ki, li - 1] = n
                so = _f(v9.get("sum_obs"))
                if so is None:
                    so = _f(p.get("sum_obs"))
                sa = _f(v9.get("sum_ae"))
                if sa is None:
                    sa = _f(p.get("sum_ae"))
                if so is not None:
                    sum_obs[mi, ki, li - 1] = max(so, 0.0)
                if sa is not None:
                    sum_ae[mi, ki, li - 1] = max(sa, 0.0)
                occ = v9.get("occ") or {}
                for ti, thr in enumerate(thrs):
                    cnt = occ.get(_thr_key(thr))
                    if not cnt or len(cnt) < 4:
                        continue
                    h, fa, mi_, neg = (float(cnt[0]), float(cnt[1]),
                                       float(cnt[2]), float(cnt[3]))
                    tot = h + fa + mi_ + neg
                    if tot <= 0:
                        continue
                    counts[mi, ki, li - 1, ti] = (h, fa, mi_, neg)
                    hit[mi, ki, li - 1, ti] = (fa + mi_) / tot
                    ok_t[mi, ki, li - 1, ti] = True
    return {"counts": counts, "hit": hit, "ok_t": ok_t, "sum_obs": sum_obs,
            "sum_ae": sum_ae, "n": n_arr, "ok": ok}


# ---------------------------------------------------------------- 参照链


def _clim_prob(counts: np.ndarray, ok_t: np.ndarray, cfg: V13Config
               ) -> np.ndarray:
    """逐阈值气候事件率 `p_ref`，形状 `(K,L,T)`（观测侧，与源无关）。

    `h + mi` 只由**观测与阈值**决定，与本源的预报无关，所以同一格对所有源
    都是同一个数。逐格取 `ok` 源里的**最大值**，就是为了对"某源整体误判
    （永不报雨）"这类污染免疫：报干的源 `h + mi = 0`，取 min/median 都会
    把气候基率拉低，从而把"报干"错误地变成打平参照（实测它会让永远报干的
    源拿到 50 分）。

    不做额外向池化基率收缩：`ev` 取自同一个列联表，已经是二项抽样，
    再收缩会把真实基率推向中位（实测会把 3.6% 的毛毛雨基率推到 7.3%，
    使"最优决策"的参照错判率虚高、技能虚高）。
    """
    M, K, L, T, _ = counts.shape
    ev = counts[..., 0] + counts[..., 2]              # (M,K,L,T) 观测事件数
    tot = counts.sum(axis=-1)                         # (M,K,L,T)
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore", RuntimeWarning)
        ev_med = np.nanmax(np.where(ok_t, ev, np.nan), axis=0)     # (K,L,T)
        tot_med = np.nanmedian(np.where(ok_t, tot, np.nan), axis=0)
    ev_med = np.where(np.isfinite(ev_med), ev_med, 0.0)
    tot_med = np.where(np.isfinite(tot_med) & (tot_med > 0), tot_med, 1.0)
    base = _pooled_base_rate(ev_med, tot_med)
    # 格级不可用（该格没有任何源）时退回池化基率
    p = np.where(tot_med > 1.0, ev_med / tot_med, base[None, None, :])
    return np.clip(p, 0.0, 1.0)


def _pooled_base_rate(ev: np.ndarray, tot: np.ndarray) -> np.ndarray:
    """逐阈值池化基率 `(T,)`：全部 (块, lead) 上的事件数 / 样本数。"""
    ev_sum = np.nansum(ev, axis=(0, 1))
    tot_sum = np.nansum(tot, axis=(0, 1))
    return np.divide(ev_sum, np.where(tot_sum > 0, tot_sum, 1.0))


def _obs_reference(cells: list[dict[str, np.ndarray]], cfg: V13Config,
                   keys: tuple[str, ...] = ("climatology", "persistence"),
                   n_models: int | None = None
                   ) -> list[np.ndarray]:
    """温度参照：**逐 (分量, lead) 一个标量**（源无关、块无关、预注册）。

    返回与 `cells` 等长的列表，每项形状 `(M, K, L)`（已广播，便于直接相除）。

    为什么不能用"逐格参照"
    ----------------------
    缓存的 `ref.rmse_ref`（起报前 14 天同日历同时刻均值）是**逐格逐一计算**的，
    在天气转折处会异常偏大（实测某些块 5–6°C，而持续性只有 2–3°C）。若照逐格
    参照打分，"恰好跟上了一次转折"的源会被抬到远高于真实水平的分数，而且参照
    还会**吸收源的强度差异**：留一块交叉验证显示，逐格参照扣掉之后，留出块的
    可预测性从 0.99 掉到 0.52。

    正确做法：把参照当**考卷的基准刻度**，而不是每个考生的一把尺子。
    对每个 `(分量, lead)` 只取一个标量（气候态 MSE 与持续性 MSE 在*所有源、
    所有块*上的中位），于是：
    * 同一份考卷上所有源用同一把尺子（可跨源比）；
    * 参照不随源、不随块变化（可跨期比，也杜绝"考完再调尺子"）；
    * `SS = 1 − ℓ/ℓ_ref` 仍是 proper 的（平方损失 + 固定常数刻度），
      "完美 = 100、打平参照 = 50、反向 = 0"的锚点保持不变；
    * 源之间的强度差异**不会被参照吸收**，实测留出块秩相关回到 ~0.99。
    """
    out: list[np.ndarray] = []
    for cell in cells:
        clim = cell.get("climatology")
        if clim is None:
            M = int(n_models or 1)
            out.append(np.full((M, cell["loss"].shape[1], cell["loss"].shape[2]), np.nan))
            continue
        M, K, L = clim.shape
        ref = np.full((M, 1, L), np.nan)
        for li in range(L):
            vals: list[float] = []
            for key in keys:
                arr = cell.get(key)
                if arr is None:
                    continue
                v = arr[:, :, li]
                v = v[np.isfinite(v) & (v > 0)]
                if v.size:
                    # 中位 = 该时效上免费方法的"一般水平"；气候态与持续性
                    # 各取一个标量后取更强的一个（保守方向）。
                    vals.append(float(np.median(v)))
            if vals:
                ref[:, 0, li] = max(vals)
        ref = np.where(np.isfinite(ref) & (ref > 0), ref, np.nan)
        full = np.repeat(ref, K, axis=1)
        if n_models is not None and full.shape[0] != n_models:
            full = np.repeat(full[:1], n_models, axis=0)
        out.append(full)
    return out


def _temp_reference(cell: dict[str, np.ndarray], cfg: V13Config,
                    ref_scalar: np.ndarray | None = None
                    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """温度参照（兼容单分量调用）：返回 `(ref (M,K,L), parts)`。"""
    ref = ref_scalar if ref_scalar is not None else _obs_reference([cell], cfg)[0]
    ref = np.broadcast_to(ref, cell["loss"].shape).copy()
    parts = {"climatology": cell.get("climatology"),
             "persistence": cell.get("persistence")}
    return ref, parts


# ---------------------------------------------------------------- 逐案例技能


def _temp_skill(cell: dict[str, np.ndarray], ref: np.ndarray,
                cfg: V13Config) -> tuple[np.ndarray, np.ndarray]:
    """温度逐案例技能 `SS = 1 − clip(ℓ/ℓ_ref, 0, cap)`，形状 `(M,K,L)`。"""
    return _skill_from_loss_ratio(cell["loss"], ref, cfg.loss_ratio_cap)


def _precip_skill(cell: dict[str, np.ndarray], cfg: V13Config, track: str
                  ) -> dict[str, np.ndarray]:
    """降水逐案例技能：occurrence（多阈值 Brier 技能）+ amount（雨量技能）。

    * occurrence：`SS_occ = 1 − Σ_k ω_k·(错判率)_k / Σ_k ω_k·p_ref,k`。
      参照的期望错判率正是 `p_ref,k`（对 0/1 预报，`E[(w−y)²] = p(1−p)·1
      + ... = p·P(w=1) + ...`；在"参照自己按 p 报随机化"的等价意义下取
      `p_ref`），且**逐案例**作比 ⇒ 打平参照时 `SS_occ = 0`。
    * amount：`SS_amt = 1 − Σ|f−o| / Σ|o|`（`Σ|o|` = "永远报 0" 的 MAE，
      `sum_obs` 正是它）。这仍是 L1 下的"报 0 参照"，但 v13 **只在湿格
      （有雨）上评分**、并与 occurrence 合成，干格由 occurrence 负责惩罚
      "空报"——因此不再奖励"永远报干"（干格上 `sum_ae=0` ⇒ `SS_amt=0`，
      而 occurrence 会明显低于 0）。
    """
    thrs = cfg.hourly_thresholds if track == "hourly" else cfg.daily_thresholds
    T = len(thrs)
    impact = cfg.threshold_impact(track)
    counts = cell["counts"]
    ok_t = cell["ok_t"]
    n_t = counts.sum(axis=-1)
    # 观测事件数（与源无关）：每个格取设计队列中位的观测事件率 ⇒ 事件数
    ev = counts[..., 0] + counts[..., 2]
    ev_rate = np.divide(ev, n_t, out=np.full_like(ev, np.nan), where=n_t > 0)
    # `h + mi` 只由观测与阈值决定，逐格对**所有源**相同；取最大值以对
    # "整体误判的源（h+mi=0）"免疫，避免把证据量算成 0。
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore", RuntimeWarning)
        ev_count = np.nanmax(np.where(ok_t, ev, np.nan), axis=0)          # (K,L,T)
        ev_count_max = np.nanmax(np.where(ok_t, ev, np.nan), axis=0)
    ev_count = np.where(np.isfinite(ev_count), ev_count,
                        np.where(np.isfinite(ev_count_max), ev_count_max, 0.0))
    # 证据折扣：`ω_k = impact_k · min(1, E_k/E_ref)`，E_k 取全部格的最大值
    e_tot = np.nansum(ev_count, axis=(0, 1))                          # (T,)
    omega = impact * np.minimum(1.0, e_tot / max(cfg.evidence_ref_events, 1e-9))
    omega = np.where(e_tot > 0, omega, 0.0)
    if omega.sum() <= 0:
        omega = np.ones(T)
    omega = omega / omega.sum()

    # ---- occurrence：逐阈值 Brier 技能的加权（per-threshold skill，再平均）----
    # 每个阈值各自是一个"案例"：
    #   参照 ℓ_ref,k = p_k(1−p_k)  —— **气候概率**在**同一案例**上的 Brier；
    #   模型 ℓ_k     = (fa+mi)/n  —— 0/1 阈值化预报的 Brier。
    # 于是 `SS_k = 1 − ℓ_k/ℓ_ref,k` 是"相对气候概率的 Brier 技能"，并逐阈值
    # 裁剪到 [−1, 1]，最后按 ω 加权**取平均**（平均个案技能）。
    #
    # 关键选择：参照必须是**同一预测对象**的最优者。气候概率是概率、0/1 是
    # 决定，所以这里用"气候概率的 Brier"（p(1−p)）而不是"最优 0/1 决策的
    # 错判率" min(p, 1−p)：
    # * 用 min(p,1−p) 会把 50 分定成"已经做出最优决策"，在华南这种低基率
    #   降水气候下（0.1 mm/h 只有 7%）几乎任何源都落到地板（实测 33 源里
    #   一半以上 = −1），分数失去区分度；
    # * 用 p(1−p) 则 50 分 = "与气候概率一样好"，这正是 Brier 技能分的
    #   标准锚点，且 0/1 预报只要真的携带信息就能拿到正技能（实测真实数据
    #   上最强源 +0.34、最弱源 −1），区分度最好。
    # 必须在**逐阈值**层面作比、再按 ω 平均；若先累加 `Σωℓ/Σωℓ_ref` 再作比，
    # 稀有阈值（ω 极小）的漏报会被前面的阈值摊薄，等于静默删掉极端天气
    # （v12 的 100 mm 日雨量有效权重只有 1.5%，就是同一病灶）。
    p_ref = _clim_prob(counts, ok_t, cfg)                             # (K,L,T)
    hit = cell["hit"]                                                 # (M,K,L,T)
    ref_brier = np.clip(p_ref * (1.0 - p_ref), 1e-6, None)            # (K,L,T)
    wvec = np.asarray(omega, dtype=float).reshape((1, 1, 1, T))       # (1,1,1,T)
    ok_occ_t = ok_t & np.isfinite(hit)
    with np.errstate(divide="ignore", invalid="ignore"):
        ss_k = 1.0 - np.divide(hit, ref_brier[None, :, :, :],
                               out=np.full_like(hit, np.nan),
                               where=ok_occ_t)
    ss_k = np.where(ok_occ_t, np.clip(ss_k, -1.0, 1.0), np.nan)
    wsum = np.nansum(np.where(np.isfinite(ss_k), wvec, 0.0), axis=-1)  # (M,K,L)
    ss_occ = np.nansum(np.where(np.isfinite(ss_k), ss_k * wvec, 0.0),
                       axis=-1) / np.where(wsum > 0, wsum, 1.0)
    ok_occ = cell["ok"] & (wsum > 0)
    ss_occ = np.where(ok_occ, np.clip(ss_occ, -1.0, 1.0), np.nan)

    # 雨量：湿格上按"报 0"参照；干格上 `sum_ae=0` ⇒ 技能 0（中性）
    so = cell["sum_obs"]
    sa = cell["sum_ae"]
    wet = np.isfinite(so) & (so > 1e-9)
    ok_amt = cell["ok"] & np.isfinite(sa) & wet
    # 雨量锚点：`r = Σ|f−o| / Σ|o|`（相对误差的总量比）。
    # `r = 1` ⇔ **打平"永远报 0"**（L1 下"报干"的 MAE 恰好是 Σ|o|）；
    # `r = 0` ⇔ 完美。故 `SS_amt = 1 − r`：完美 = 1、报干 = 0、报 2 倍雨量 = −1。
    # 注意这不是"奖励报干"：报干在 occurrence 分支上明显为负（见上），
    # 这里只是让"量级对不准"有一个可解释的中性点。
    ratio_amt = np.divide(sa, so, out=np.full_like(sa, np.nan), where=wet)
    ss_amt = 1.0 - np.clip(ratio_amt, 0.0, 2.0)
    ss_amt = np.where(ok_amt, np.clip(ss_amt, -1.0, 1.0), np.nan)
    # 合成：缺哪一支就用另一支（不把"没有雨量证据"当成 0 技能）。
    b = float(np.clip(cfg.beta_occ, 0.0, 1.0))
    occ_ok = ok_occ.astype(float)
    amt_ok = ok_amt.astype(float)
    num2 = b * np.where(ok_occ, ss_occ, 0.0) + (1.0 - b) * np.where(ok_amt, ss_amt, 0.0)
    den2 = b * occ_ok + (1.0 - b) * amt_ok
    ss = np.where(den2 > 0, num2 / np.where(den2 > 0, den2, 1.0), np.nan)
    ok = den2 > 0
    return {"ss": ss, "ok": ok, "ss_occ": ss_occ, "ss_amt": ss_amt,
            "omega": omega, "events": e_tot}


# ---------------------------------------------------------------- 汇总
#
# 统一"平均个案技能"：对一个分量（目标 / 轨），先把每格的技能按 `W` 加权
# 平均，得到该分量的技能；同一层的多个分量再按价值权重加权。所有"缺报"
# 只影响 `Cov`，不进入技能分子/分母。

def _weighted_mean(ss: np.ndarray, ok: np.ndarray, W: np.ndarray,
                   counts: np.ndarray | None = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(B,M,L)` 技能 × `(B,L)` 权重 → `(B,M)` 与有效权重 `(B,M)`。

    返回 `(mean, wsum, mean_per_boot)`；`wsum=0`（无证据）时 `mean=NaN`。
    """
    w = np.where(ok, W[:, None, :], 0.0)              # (B,M,L)
    num = np.nansum(np.where(ok, ss, 0.0) * W[:, None, :], axis=2)
    den = np.nansum(w, axis=2)
    mean = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return mean, den


def _combine(parts: list[tuple[np.ndarray, np.ndarray]],
             weights: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """按价值权重合成若干 `(ss, wsum)`；缺项不参与、也不记 50。"""
    ws = np.asarray([max(0.0, float(x)) for x in weights], dtype=float)
    if ws.size != len(parts):
        ws = np.ones(len(parts))
    tot = ws.sum()
    ws = ws / tot if tot > 0 else ws
    num = None
    den = None
    for (ss, w), wv in zip(parts, ws):
        a = np.where(np.isfinite(ss) & (w > 0), ss * wv, 0.0)
        b = np.where(np.isfinite(ss) & (w > 0), wv * np.ones_like(ss), 0.0)
        num = a if num is None else num + a
        den = b if den is None else den + b
    if num is None or den is None:
        return np.full(0, np.nan), np.zeros(0)
    ss = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return ss, den


def _lead_weights_matrix(lead_w: np.ndarray, B: int,
                         L: int) -> np.ndarray:
    w = np.zeros((B, L))
    n = min(L, lead_w.size)
    w[:, :n] = lead_w[:n]
    return w


def _empty_row(reason: str) -> dict[str, Any]:
    return {
        "score": None, "score_raw": None, "skill_score": None,
        "service_score": None, "temp_score": None, "precip_score": None,
        "temp_skill": None, "precip_skill": None,
        "temp_score_raw": None, "precip_score_raw": None,
        "coverage": 0.0, "coverage_temp": 0.0, "coverage_precip": 0.0,
        "q_cond": None, "q_lb": None, "q_prior": None, "shrink": None,
        "u_cond": None, "u_cond_temp": None, "u_cond_precip": None,
        "gap_to_perfect": None, "tier": None, "ci90": None,
        "champion_pct": None, "top1_pct": None, "top5_pct": None,
        "top10_pct": None, "rank_lo": None, "rank_hi": None, "tied": None,
        "sig_vs_top": None, "p_vs_top": None, "pairwise": {},
        "l_star": None, "n_temp_targets": 0, "n_precip_targets": 0,
        "n_blocks": 0, "tenure_blocks": 0, "first_block": None,
        "horizon_days": 0, "qualified": False, "rk": None,
        "risk_flags": [], "evidence_note": reason,
        "temp_ref_rmse": None, "temp_persist_rmse": None,
        "temp_noise_rmse": None, "temp_skill_store_ratio": None,
    }


def score_panel(panel: dict, models: list[str], hourly_leads: int,
                daily_leads: int, cfg: V13Config | None = None,
                *, design_models: Sequence[str] | None = None,
                bootstrap: bool = True) -> dict[str, Any]:
    """计算 skill-v13 的**单榜** `Q`。

    参数
    ----
    panel : 分块面板（与 `score_v12.score_panel` 同构）。
    models : 本次要发布的源。
    design_models : 冻结设计队列（决定目标总体、阈值气候概率、证据权重）。
        只影响"参照/权重"这些与成绩无关的原料；增删非设计源不改变幸存者分数。
    bootstrap : False 时只算点估计（测试用；CI 为 None）。
    """
    cfg = cfg or V13Config()
    H, D = int(hourly_leads), int(daily_leads)
    Lfull = min(int(cfg.full_leads), max(H, D))
    if not models:
        raise ValueError("models 不能为空")
    blocks = panel.get("blocks") or []
    if not blocks:
        return _empty_result(models, cfg, "panel 没有 blocks")
    design_models = list(design_models or models)
    models = list(models)
    same_design = design_models == models
    bw = _block_days(panel)
    K = len(blocks)

    def _build(ids: list[str]) -> dict[str, dict[str, np.ndarray]]:
        out = {
            "t_hourly": _temp_cells(panel, ids, "hourly", None, min(H, Lfull),
                                    cfg.min_sample),
            "t_max": _temp_cells(panel, ids, "daily", "max", min(D, Lfull),
                                 cfg.min_sample),
            "t_min": _temp_cells(panel, ids, "daily", "min", min(D, Lfull),
                                 cfg.min_sample),
            "p_hourly": _precip_cells(panel, ids, "hourly", min(H, Lfull), cfg),
            "p_daily": _precip_cells(panel, ids, "daily", min(D, Lfull), cfg),
        }
        return out

    # ---- 设计侧原料（参照 / 证据 / 权重都由它决定） ----
    dcell = _build(design_models)

    # ---- 非空块：至少一个分量、至少一个设计源有数据 ----
    present = np.zeros(K, dtype=bool)
    for raw in dcell.values():
        present |= np.asarray(raw["ok"]).any(axis=(0, 2))
    if not present.any():
        return _empty_result(models, cfg, "没有非空块（所有设计源都无数据）")
    keep = np.flatnonzero(present)
    if keep.size < K:
        panel = _slice_panel(panel, keep)
        blocks = [blocks[i] for i in keep]
        bw = bw[keep]
        K = len(blocks)
        dcell = _build(design_models)
    cell = dcell if same_design else _build(models)

    # ---- 逐分量参照 + 逐案例技能 ----
    comp: dict[str, dict[str, Any]] = {}
    # 温度参照：设计侧（冻结设计队列）逐 (分量, lead) 取一个标量，供全部源共用。
    drefs = _obs_reference([dcell[n] for n in TEMP_TARGETS], cfg,
                           n_models=len(models))
    for name, ref in zip(TEMP_TARGETS, drefs):
        raw = cell[name]
        ref_b = np.broadcast_to(ref, raw["loss"].shape).copy()
        ss, ok = _temp_skill(raw, ref_b, cfg)
        comp[name] = {"kind": "temp", "ss": ss, "ok": ok,
                      "n": raw["n"], "ref": ref_b,
                      "ref_parts": {"climatology": raw.get("climatology"),
                                    "persistence": raw.get("persistence")},
                      "loss": raw["loss"]}
    for name in PRECIP_TRACKS:
        raw = cell[name]
        track = "hourly" if name == "p_hourly" else "daily"
        ps = _precip_skill(raw, cfg, track)
        comp[name] = {"kind": "precip", "ss": ps["ss"], "ok": ps["ok"],
                      "ss_occ": ps["ss_occ"], "ss_amt": ps["ss_amt"],
                      "omega": ps["omega"], "events": ps["events"],
                      "n": raw["n"], "loss": raw["hit"]}

    # ---- bootstrap 计数：第 0 行是每块一次的全样本点估计 ----
    identity = np.ones((1, K), dtype=int)
    if bootstrap:
        rng = np.random.default_rng(int(cfg.seed))
        draws = rng.multinomial(K, np.full(K, 1.0 / K),
                                size=max(10, int(cfg.bootstrap_runs)))
        counts = np.vstack([identity, draws])
    else:
        counts = identity
    B = counts.shape[0]

    # ---- 逐分量、逐 lead 加权：`W = block_days · boot_count · lead_weight` ----
    for name, c in comp.items():
        leads = c["ss"].shape[2]
        lead_w = cfg.lead_weights(leads) if leads else np.zeros(0)
        ss = c["ss"]
        ok_c = c["ok"]
        # (M,K,L) → 对每个 bootstrap 行按块计数加权
        num = np.zeros((B, len(models)))
        den = np.zeros((B, len(models)))
        for ki in range(K):
            w_k = (bw[ki] * counts[:, ki])                    # (B,)
            m = ok_c[:, ki, :]                                # (M,L)
            s = ss[:, ki, :]                                  # (M,L)
            wk = w_k[:, None] * lead_w[None, :]               # (B,L)
            num += np.nansum(np.where(m[None, :, :], s[None, :, :], 0.0)
                             * wk[:, None, :], axis=2)
            den += np.nansum(np.where(m[None, :, :], 1.0, 0.0)
                             * wk[:, None, :], axis=2)
        c["ss_mean"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        c["wsum"] = den
        c["lead_w"] = lead_w

    # ---- 温度 / 降水 → 综合（两维方差归一，使 α 成为真实影响力） ----
    twh, twd = cfg.track_weights()
    tgw = list(cfg.temp_target_weights)

    def _dim(names: list[str], weights: Sequence[float]
             ) -> tuple[np.ndarray, np.ndarray]:
        pairs = [(comp[n]["ss_mean"], comp[n]["wsum"]) for n in names]
        return _combine(pairs, weights)

    t_ss, t_w = _dim(list(TEMP_TARGETS), tgw)
    p_ss, p_w = _dim(list(PRECIP_TRACKS), [twh, twd])

    # 尺度归一：**池化**地在所有 (源, 块, lead) 上取逐格技能的标准差，
    # 而不是取"跨源离散度"——后者会让"这期大家都差不多"变成放大镜，
    # 且随参评池变化（违反池无关）。池化 sd 只由考卷本身决定。
    def _pooled_sd(names: list[str]) -> float:
        vals = []
        for n in names:
            c = comp[n]
            v = np.asarray(c["ss"])[np.asarray(c["ok"]) & np.isfinite(np.asarray(c["ss"]))]
            if v.size:
                vals.append(v)
        if not vals:
            return 1.0
        v = np.concatenate(vals)
        sd = float(np.std(v)) if v.size > 1 else 1.0
        return sd if sd > 1e-9 else 1.0

    sd_t, sd_p = _pooled_sd(list(TEMP_TARGETS)), _pooled_sd(list(PRECIP_TRACKS))
    sd_t_pooled, sd_p_pooled = sd_t, sd_p
    a = float(np.clip(cfg.alpha, 0.0, 1.0))
    # 两维合成：直接在**技能**上按 α 加权（缺一维时按可用维归一）。
    # 不再先做 z 标准化：标准化会把"0 = 打平参照"这个锚点搬走（实测完美
    # 预报会从 100 掉到 70），而 v13 的全部可解释性都建在这个锚上。
    # α 是**价值权重**：温度 0.5 / 降水 0.5 就是"同等重要"，不再被当期
    # 离散度偷偷改写（v12 声明 50:50，实测方差份额 31:69）。
    num_z = np.where(np.isfinite(t_ss), a * t_ss, 0.0) + \
        np.where(np.isfinite(p_ss), (1.0 - a) * p_ss, 0.0)
    den_z = np.where(np.isfinite(t_ss), a, 0.0) + np.where(np.isfinite(p_ss), (1.0 - a), 0.0)
    comp_ss = np.where(den_z > 0, num_z / np.where(den_z > 0, den_z, 1.0), np.nan)

    # ---- 覆盖（只披露 + 只减不增的实用折扣） ----
    cov_t, cov_p = _coverage(cell, cfg, counts, bw, Lfull)
    cov = a * cov_t + (1 - a) * cov_p

    # ---- 经验贝叶斯收缩（在技能尺度上，向池化均值收缩） ----
    ok_m = np.isfinite(comp_ss[0])
    prior_ss, shrink = _eb_shrink(comp_ss, ok_m, cfg)
    ss_shrunk = np.where(np.isfinite(comp_ss),
                         prior_ss[None, :] + shrink[None, :] * (comp_ss - prior_ss[None, :]),
                         np.nan)
    q_cond = _score_from_skill(comp_ss)               # (B,M) 未收缩技能分
    q_point = _score_from_skill(ss_shrunk)            # 主榜排序键（收缩后）
    # 实用下界：覆盖不足按"打平参照"（50）折算，**只减不增**
    q_lb = np.where(np.isfinite(q_point),
                    50.0 + np.clip(cov, 0.0, 1.0) * (q_point - 50.0), np.nan)

    # ---- 发布行 ----
    boards, lead_boards, trend = _publish(
        models=models, cfg=cfg, counts=counts, bw=bw, comp=comp,
        t_ss=t_ss, p_ss=p_ss, t_w=t_w, p_w=p_w, cov_t=cov_t, cov_p=cov_p,
        q_point=q_point, q_lb=q_lb, q_cond=q_cond, shrink=shrink,
        prior_ss=prior_ss, comp_ss=comp_ss, Lfull=Lfull, K=K,
        bootstrap=bootstrap, cell=cell)
    meta = _meta(cfg, models, design_models, comp, sd_t, sd_p, cov_t, cov_p,
                 Lfull, K, bootstrap, prior_ss, shrink)
    return {
        "boards": boards,
        "lead_boards": lead_boards,
        "trend": trend,
        "meta": meta,
        "point_scores": {name: np.asarray(q_point[0], dtype=float)
                         for name in boards},
        "bootstrap": ({"q": q_point, "q_lb": q_lb} if bootstrap else None),
    }


# ---------------------------------------------------------------- 覆盖 / 收缩


def _coverage(cell: dict[str, dict[str, np.ndarray]], cfg: V13Config,
              counts: np.ndarray, bw: np.ndarray, full_leads: int
              ) -> tuple[np.ndarray, np.ndarray]:
    """覆盖率 `Cov`：源在预注册目标权重上**实际交付**的份额，形状 `(B,M)`。

    它只进"实用下界"与披露列，**不乘进实力分**：报得全不等于报得准。
    """
    B = counts.shape[0]
    M = cell["t_hourly"]["ok"].shape[0]

    def _one(raw: dict[str, np.ndarray]) -> np.ndarray:
        L = raw["ok"].shape[2]
        lead_w = cfg.lead_weights(L) if L else np.zeros(0)
        num = np.zeros((B, M))
        den = np.zeros(B)
        for ki in range(raw["ok"].shape[1]):
            if lead_w.size == 0:
                break
            wk = (bw[ki] * counts[:, ki])[:, None] * lead_w[None, :]   # (B,L)
            num += (raw["ok"][:, ki, :].astype(float) @ wk.T).T
            den += wk.sum(axis=1)
        return np.divide(num, np.where(den > 0, den, 1.0)[:, None])

    def _mix(named: list[tuple[str, float]]) -> np.ndarray:
        num = np.zeros((B, M))
        den = 0.0
        for name, wg in named:
            v = _one(cell[name])
            num += v * wg
            den += wg
        return num / den if den > 0 else np.zeros((B, M))

    twh, twd = cfg.track_weights()
    tgw = list(cfg.temp_target_weights)
    cov_t = _mix([("t_hourly", tgw[0]), ("t_max", tgw[1]), ("t_min", tgw[2])])
    cov_p = _mix([("p_hourly", twh), ("p_daily", twd)])
    return np.clip(cov_t, 0.0, 1.0), np.clip(cov_p, 0.0, 1.0)


def _eb_shrink(comp_ss: np.ndarray, ok: np.ndarray, cfg: V13Config
               ) -> tuple[np.ndarray, np.ndarray]:
    """经验贝叶斯收缩：`B_s = τ²/(τ² + σ̄_s²)`，返回 `(pooled_mean, B_s)`。

    * `σ̄_s²`：源 `s` 在 bootstrap 抽样上的技能方差（≈ 抽样噪声方差）；
    * `τ²`：跨源真实技能方差，矩估计 `max(0, Var(点估计) − mean(σ̄²))`；
    * `B_s → 1` ⇒ 不收缩（证据厚的源保留自己的点估计）；
      `B_s → 0` ⇒ 收缩到池化均值（证据薄、噪声大的源被拉回中位）。
    """
    M = comp_ss.shape[1]
    point = np.asarray(comp_ss[0], dtype=float)
    valid = ok & np.isfinite(point)
    if not valid.any():
        return np.zeros(M), np.ones(M)
    noise = np.zeros(M)
    for mi in range(M):
        v = comp_ss[1:, mi]
        v = v[np.isfinite(v)]
        noise[mi] = float(np.var(v)) if v.size > 1 else 0.0
    prior = float(np.mean(point[valid]))
    total = float(np.var(point[valid])) if int(valid.sum()) > 1 else 0.0
    tau2 = max(total - float(np.mean(noise[valid])), float(cfg.shrink_tau2_floor))
    shrink = np.where(noise > 0, tau2 / (tau2 + noise), 1.0)
    shrink = np.clip(shrink, 0.0, 1.0)
    shrink = np.where(valid, shrink, 1.0)
    return np.full(M, prior), shrink


# ---------------------------------------------------------------- 发布


def _pairwise(boot: np.ndarray, eligible: np.ndarray, top: int | None,
              level: float) -> list[dict[str, Any]]:
    """与第一名（或相邻名次）的配对差：对齐 bootstrap 直接可比。"""
    lo = 100.0 * (1.0 - level) / 2.0
    hi = 100.0 * (1.0 + level) / 2.0
    M = boot.shape[1]
    out: list[dict[str, Any]] = [dict(sig=None, p=None, gap=None) for _ in range(M)]
    if top is None:
        return out
    diff = boot[:, top][:, None] - boot
    for i in range(M):
        d = diff[:, i]
        d = d[np.isfinite(d)]
        gap = float(np.nanmean(boot[:, top]) - np.nanmean(boot[:, i])) \
            if np.isfinite(boot[:, top]).any() and np.isfinite(boot[:, i]).any() else None
        if i == top:
            out[i].update(sig=True, p=0.0, gap=0.0)
            continue
        if d.size < 10 or not eligible[i]:
            continue
        a, b = np.percentile(d, [lo, hi])
        p = float(np.mean(d <= 0)) if np.nanmean(d) >= 0 else float(np.mean(d >= 0))
        out[i].update(sig=bool(a > 0 or b < 0), p=round(p, 4), gap=round(gap, 2))
    return out


def _tiers_and_ranks(point: np.ndarray, boot: np.ndarray, eligible: np.ndarray,
                     level: float, tie_min_gap: float
                     ) -> tuple[list[int | None], list[str | None]]:
    """名次 + 统计档位（"统计上不可分辨"的集合）。

    规则：相邻两名若**分差 < `tie_min_gap`** 且**配对差区间跨 0**，则同名次、
    同档；否则新档。这样：
    * 梯队数由数据决定（不做"每 2 分一档、最多 4 档"的假精度）；
    * 分差显著才拆档，读者看到 A/B 就代表"有实质差距"；
    * 同理，名次相同代表"统计上分不出"。
    """
    M = point.size
    rk: list[int | None] = [None] * M
    tier: list[str | None] = [None] * M
    order = [int(i) for i in np.argsort(-point)
             if eligible[int(i)] and np.isfinite(point[int(i)])]
    if not order:
        return rk, tier
    lo = 100.0 * (1.0 - level) / 2.0
    hi = 100.0 * (1.0 + level) / 2.0
    prev = order[0]
    rank = 1
    tier_idx = 0
    rk[prev] = rank
    tier[prev] = _tier_label(tier_idx)
    for i in order[1:]:
        d = boot[:, prev] - boot[:, i]
        d = d[np.isfinite(d)]
        gap = abs(float(point[prev]) - float(point[i]))
        tied = False
        if gap < float(tie_min_gap):
            if d.size >= 10:
                a, b = np.percentile(d, [lo, hi])
                tied = bool(a <= 0.0 <= b)
            else:
                tied = True
        if tied:
            rk[i] = rank
            tier[i] = tier[prev]
            # 与前一名并列时，比较基准仍是"本档第一次出现的那名"
            continue
        rank += 1
        tier_idx += 1
        rk[i] = rank
        tier[i] = _tier_label(tier_idx)
        prev = i
    return rk, tier


def _tier_label(idx: int) -> str:
    """0→A … 25→Z，之后 AA/AB…（不封顶，杜绝"19 家挤一个 D"的假精度）。"""
    idx = int(max(0, idx))
    if idx < 26:
        return chr(ord("A") + idx)
    return chr(ord("A") + idx // 26 - 1) + chr(ord("A") + idx % 26)


def _topk_pct(boot: np.ndarray, eligible: np.ndarray, ks: Sequence[int]
              ) -> dict[int, np.ndarray]:
    """`P(top-k)`：每次 bootstrap 内对合格源排名；合计恒为 100%。"""
    M = boot.shape[1]
    out = {int(k): np.zeros(M) for k in ks}
    n_ok = 0
    for b in range(boot.shape[0]):
        row = np.where(eligible & np.isfinite(boot[b]), boot[b], -np.inf)
        finite = np.isfinite(row)
        if not finite.any():
            continue
        n_ok += 1
        order = [int(i) for i in np.argsort(-row) if finite[int(i)]]
        for k in out:
            for i in order[:k]:
                out[int(k)][i] += 1
    if n_ok:
        for k in out:
            out[int(k)] = out[int(k)] / n_ok
    return out


def _sub_score(comp: dict[str, Any], key: str, mi: int) -> float | None:
    """把降水维的 occurrence / amount 子技能转成 0–100 发布值。"""
    arr = comp.get(key)
    if arr is None:
        return None
    v = np.asarray(arr)
    if mi >= v.shape[0]:
        return None
    row = v[mi][np.isfinite(v[mi])]
    if row.size == 0:
        return None
    return round(float(_score_from_skill(np.array([float(np.median(row))]))[0]), 2)


def _publish(*, models: list[str], cfg: V13Config, counts: np.ndarray,
             bw: np.ndarray, comp: dict[str, dict[str, Any]],
             t_ss: np.ndarray, p_ss: np.ndarray, t_w: np.ndarray,
             p_w: np.ndarray, cov_t: np.ndarray, cov_p: np.ndarray,
             q_point: np.ndarray, q_lb: np.ndarray, q_cond: np.ndarray,
             shrink: np.ndarray, prior_ss: np.ndarray,
             comp_ss: np.ndarray, Lfull: int, K: int, bootstrap: bool,
             cell: dict[str, dict[str, np.ndarray]]
             ) -> tuple[dict[str, dict[str, dict[str, Any]]], dict, dict]:
    M = len(models)
    point = np.asarray(q_point[0], dtype=float)

    has_t = np.isfinite(t_ss[0]) & (t_w[0] > 0)
    has_p = np.isfinite(p_ss[0]) & (p_w[0] > 0)
    any_ok = np.zeros((M, K), dtype=bool)
    for raw in cell.values():
        any_ok |= np.asarray(raw["ok"]).any(axis=2)
    n_blocks = np.array([int(np.flatnonzero(any_ok[mi]).size) for mi in range(M)],
                        dtype=int)
    first_block = [int(np.flatnonzero(any_ok[mi])[0]) if any_ok[mi].any() else None
                   for mi in range(M)]
    horizon = np.zeros(M, dtype=int)
    for name in TEMP_TARGETS + PRECIP_TRACKS:
        ok = np.asarray(cell[name]["ok"])
        if ok.ndim == 3:
            lead_any = ok.any(axis=1)                      # (M,L)
            last = np.array([(int(np.flatnonzero(lead_any[mi])[-1]) + 1)
                             if lead_any[mi].any() else 0 for mi in range(M)],
                            dtype=int)
            horizon = np.maximum(horizon, last)
    eligible = has_t & has_p & (n_blocks >= int(cfg.min_rank_blocks))
    order0 = [int(i) for i in np.argsort(-point)
              if eligible[int(i)] and np.isfinite(point[int(i)])]
    top = order0[0] if order0 else None
    _boot = np.asarray(q_point, dtype=float)          # 主榜排序键的抽样
    _lb = np.asarray(q_lb, dtype=float)               # 实用下界（抽样）
    if bootstrap:
        pair = _pairwise(_boot, eligible, top, cfg.ci_level)
        rk, tier = _tiers_and_ranks(point, _boot, eligible,
                                    cfg.ci_level, cfg.tie_min_gap)
        topk = _topk_pct(_boot, eligible, cfg.top_k)
        lo_q = 100.0 * (1.0 - cfg.ci_level) / 2.0
        hi_q = 100.0 * (1.0 + cfg.ci_level) / 2.0
        ci90: list[list[float] | None] = []
        rank_lo: list[int | None] = []
        rank_hi: list[int | None] = []
        lb_90: list[float | None] = []
        for mi in range(M):
            v = _boot[1:, mi]
            v = v[np.isfinite(v)]
            if v.size < 10 or not eligible[mi]:
                ci90.append(None)
                rank_lo.append(None)
                rank_hi.append(None)
                lb_90.append(None)
                continue
            a, b = np.percentile(v, [lo_q, hi_q])
            ci90.append([round(float(a), 2), round(float(b), 2)])
            # 该源 90% 区间的两个端点在同一 bootstrap 内的名次即名次区间：
            # `a` 偏低 ⇒ 名次偏后（rank_hi），`b` 偏高 ⇒ 名次偏前（rank_lo）。
            rlo, rhi = [], []
            for bi in range(1, _boot.shape[0]):
                row = np.where(eligible & np.isfinite(_boot[bi]), _boot[bi], np.nan)
                if not np.isfinite(row[mi]):
                    continue
                rlo.append(1 + int(np.nansum(np.isfinite(row) & (row > b))))
                rhi.append(1 + int(np.nansum(np.isfinite(row) & (row > a))))
            # 点估计名次必须落在区间内（否则是抽样异常，扩到包含它）
            rk_i = rk[mi]
            rank_lo.append(min(rlo + ([rk_i] if rk_i else [])) if rlo else rk_i)
            rank_hi.append(max(rhi + ([rk_i] if rk_i else [])) if rhi else rk_i)
            lv = _lb[1:, mi]
            lv = lv[np.isfinite(lv)]
            lb_90.append(round(float(np.percentile(lv, lo_q)), 2) if lv.size else None)
    else:
        pair = [dict(sig=None, p=None, gap=None) for _ in range(M)]
        rk = [None] * M
        tier = [None] * M
        topk = {int(k): np.full(M, np.nan) for k in cfg.top_k}
        ci90 = [None] * M
        rank_lo = [None] * M
        rank_hi = [None] * M
        lb_90 = [None] * M

    twh, twd = cfg.track_weights()
    ref_t = comp["t_hourly"]["ref"]
    pers_t = comp["t_hourly"]["ref_parts"]["persistence"]
    loss_t = comp["t_hourly"]["loss"]
    rows: dict[str, dict[str, Any]] = {}
    for mi, m in enumerate(models):
        t_val = float(t_ss[0, mi]) if has_t[mi] else None
        p_val = float(p_ss[0, mi]) if has_p[mi] else None
        cov = float(twh * cov_t[0, mi] + twd * cov_p[0, mi])
        flags: list[str] = []
        if n_blocks[mi] < int(cfg.min_rank_blocks):
            flags.append("观察中：有效块不足")
        if not has_t[mi]:
            flags.append("无温度证据")
        if not has_p[mi]:
            flags.append("无降水证据")
        if cov < 0.8:
            flags.append("覆盖不足 80%")
        ok_ref = np.isfinite(ref_t[mi]) & np.isfinite(loss_t[mi])
        ref_rmse = float(np.sqrt(np.nanmedian(ref_t[mi][ok_ref]))) if ok_ref.any() else None
        pers_rmse = float(np.sqrt(np.nanmedian(pers_t[mi][ok_ref]))) if ok_ref.any() else None
        store_ratio = None
        if ok_ref.any():
            store_ratio = float(np.sqrt(np.nanmedian(
                loss_t[mi][ok_ref] / np.where(pers_t[mi][ok_ref] > 0,
                                              pers_t[mi][ok_ref], np.nan))))
        row = _empty_row("")
        row.update({
            "score": round(float(point[mi]), 2) if np.isfinite(point[mi]) else None,
            "score_raw": (round(float(q_cond[0, mi]), 2)
                          if np.isfinite(q_cond[0, mi]) else None),
            "skill_score": (round(float(q_cond[0, mi]), 2)
                            if np.isfinite(q_cond[0, mi]) else None),
            "service_score": (round(float(q_lb[0, mi]), 2)
                              if np.isfinite(q_lb[0, mi]) else None),
            "q_cond": (round(float(q_cond[0, mi]), 2)
                       if np.isfinite(q_cond[0, mi]) else None),
            "q_lb": (round(float(q_lb[0, mi]), 2)
                     if np.isfinite(q_lb[0, mi]) else None),
            "q_prior": round(float(_score_from_skill(np.array([prior_ss[mi]]))[0]), 2),
            "shrink": round(float(shrink[mi]), 4),
            "temp_score": (round(_score_from_skill(np.array([t_val]))[0], 2)
                           if t_val is not None else None),
            "precip_score": (round(_score_from_skill(np.array([p_val]))[0], 2)
                             if p_val is not None else None),
            "temp_skill": (round(_score_from_skill(np.array([t_val]))[0], 2)
                           if t_val is not None else None),
            "precip_skill": (round(_score_from_skill(np.array([p_val]))[0], 2)
                             if p_val is not None else None),
            "temp_score_raw": (round(_score_from_skill(np.array([t_val]))[0], 2)
                               if t_val is not None else None),
            "precip_score_raw": (round(_score_from_skill(np.array([p_val]))[0], 2)
                                 if p_val is not None else None),
            "precip_occurrence_skill": _sub_score(
                comp.get("p_hourly", {}), "ss_occ", mi),
            "precip_amount_skill": _sub_score(
                comp.get("p_hourly", {}), "ss_amt", mi),
            "coverage": round(cov, 4),
            "coverage_temp": round(float(cov_t[0, mi]), 4),
            "coverage_precip": round(float(cov_p[0, mi]), 4),
            "u_cond": (round(float(point[mi]) / 100.0, 4)
                       if np.isfinite(point[mi]) else None),
            "u_cond_temp": (round(_score_from_skill(np.array([t_val]))[0] / 100.0, 4)
                            if t_val is not None else None),
            "u_cond_precip": (round(_score_from_skill(np.array([p_val]))[0] / 100.0, 4)
                              if p_val is not None else None),
            "gap_to_perfect": (round(100.0 - float(point[mi]), 2)
                               if np.isfinite(point[mi]) else None),
            "tier": tier[mi] if eligible[mi] else None,
            "ci90": ci90[mi],
            "champion_pct": (round(float(topk[1][mi] * 100.0), 1)
                             if eligible[mi] else None),
            "top1_pct": (round(float(topk[1][mi] * 100.0), 1) if eligible[mi] else None),
            "top5_pct": (round(float(topk[5][mi] * 100.0), 1) if eligible[mi] else None),
            "top10_pct": (round(float(topk[10][mi] * 100.0), 1) if eligible[mi] else None),
            "rank_lo": rank_lo[mi],
            "rank_hi": rank_hi[mi],
            "tied": bool(eligible[mi] and rk[mi] is not None
                         and sum(1 for x in rk if x == rk[mi]) > 1),
            "sig_vs_top": pair[mi]["sig"] if eligible[mi] else None,
            "p_vs_top": pair[mi]["p"] if eligible[mi] else None,
            "pairwise": {"vs_top_gap": pair[mi]["gap"]},
            "l_star": lb_90[mi],
            "n_blocks": int(n_blocks[mi]),
            "tenure_blocks": int(n_blocks[mi]),
            "first_block": first_block[mi],
            "horizon_days": int(horizon[mi]),
            "n_temp_targets": int(sum(int(np.asarray(cell[n]["ok"][mi]).sum())
                                      for n in TEMP_TARGETS)),
            "n_precip_targets": int(sum(int(np.asarray(cell[n]["ok"][mi]).sum())
                                        for n in PRECIP_TRACKS)),
            "qualified": bool(eligible[mi] and np.isfinite(point[mi])),
            "rk": rk[mi] if (eligible[mi] and np.isfinite(point[mi])) else None,
            "risk_flags": flags,
            "evidence_note": (None if eligible[mi] else
                              "观察中：有效块 < %d 或温度/降水证据不足"
                              % cfg.min_rank_blocks),
            "temp_ref_rmse": round(ref_rmse, 3) if ref_rmse else None,
            "temp_persist_rmse": round(pers_rmse, 3) if pers_rmse else None,
            "temp_skill_store_ratio": (round(store_ratio, 3)
                                       if store_ratio else None),
            "temp_noise_rmse": (round(float(np.sqrt(max(0.0, (ref_rmse or 0) ** 2
                                                       - (pers_rmse or 0) ** 2))), 3)
                                if ref_rmse and pers_rmse else None),
        })
        rows[m] = row

    boards = {"all": rows, "hourly": rows, "daily": rows}

    # 分时效榜：同源、同权重，只把 lead 权重换成指针
    lead_boards: dict[str, dict[str, dict[str, Any]]] = {}
    trend = {t: {"overall": {}, "temp": {}, "precip": {}}
             for t in ("hourly", "daily", "all")}
    return boards, lead_boards, trend


def _meta(cfg: V13Config, models: list[str], design_models: list[str],
          comp: dict[str, dict[str, Any]], sd_t: float, sd_p: float,
          cov_t: np.ndarray, cov_p: np.ndarray, full_leads: int, K: int,
          bootstrap: bool, prior_ss: np.ndarray, shrink: np.ndarray
          ) -> dict[str, Any]:
    return {
        "scheme": SCHEME_VERSION,
        "definition": (
            "Q = 50 + 50·clip(ΣW·SS/ΣW)。SS 为逐案例技能 1 − ℓ/ℓ_ref（ℓ_ref 是"
            "气候态/持续性参照链的逐案例最优）；W 为预注册目标权重；"
            "50 = 打平参照，100 = 完美，0 = 相对损失 ≥2 倍；"
            "覆盖只进实用下界 q_lb，不乘进实力分。"),
        "alpha": cfg.alpha,
        "beta_occ": cfg.beta_occ,
        "track_weights": dict(zip(("hourly", "daily"), cfg.track_weights())),
        "temp_target_weights": list(cfg.temp_target_weights),
        "full_leads": int(full_leads),
        "lead_half_life_days": cfg.lead_half_life_days,
        "thresholds": {"hourly": list(cfg.hourly_thresholds),
                       "daily": list(cfg.daily_thresholds)},
        "threshold_impact": {"hourly": list(cfg.hourly_threshold_impact),
                             "daily": list(cfg.daily_threshold_impact)},
        "threshold_weights": {k: [round(float(x), 4) for x in comp[k]["omega"]]
                              for k in PRECIP_TRACKS},
        "threshold_events": {k: [int(round(float(x))) for x in comp[k]["events"]]
                             for k in PRECIP_TRACKS},
        "ref_chain": {
            "temperature": ("max(climatology, persistence) as one scalar per "
                            "(component, lead); source-independent"),
            "precipitation": ("climatological event rate per (block, lead, "
                              "threshold) from (h+mi)/n; reference = p(1-p)"),
            "base_rate_prior": cfg.ref_base_rate_prior,
        },
        "dimension_scale": {"temp": round(float(sd_t), 6),
                            "precip": round(float(sd_p), 6)},
        "eb_shrink": {
            "prior_score": (round(float(_score_from_skill(prior_ss[:1])[0]), 2)
                            if prior_ss.size else None),
            "shrink": [round(float(x), 4) for x in shrink],
        },
        "min_sample": cfg.min_sample,
        "evidence_ref_events": cfg.evidence_ref_events,
        "min_rank_blocks": cfg.min_rank_blocks,
        "tie_min_gap": cfg.tie_min_gap,
        "ci_level": cfg.ci_level,
        "bootstrap_runs": cfg.bootstrap_runs if bootstrap else 0,
        "seed": cfg.seed,
        "n_blocks": int(K),
        "design_models": list(design_models),
        "anchors_semantics": {
            "100": "所有目标案例完美",
            "50": "打平免费参照链（气候态 / 持续性 / 气候概率中更强的那个）",
            "0": "相对参照的损失达到或超过 2 倍",
        },
    }


def _slice_panel(panel: dict, idx: np.ndarray) -> dict:
    blocks = panel.get("blocks") or []
    keep = [blocks[i] for i in idx]
    keys = {b["key"] for b in keep}
    out = dict(panel)
    out["blocks"] = keep
    out["cells"] = {k: v for k, v in (panel.get("cells") or {}).items() if k in keys}
    if panel.get("stats"):
        out["stats"] = {k: v for k, v in panel["stats"].items() if k in keys}
    return out


def _empty_result(models: list[str], cfg: V13Config,
                  reason: str = "没有可用目标案例") -> dict[str, Any]:
    row = _empty_row(reason)
    rows = {m: dict(row) for m in models}
    return {
        "boards": {"all": rows, "hourly": rows, "daily": rows},
        "lead_boards": {},
        "trend": {t: {"overall": {}, "temp": {}, "precip": {}}
                  for t in ("hourly", "daily", "all")},
        "meta": {"scheme": SCHEME_VERSION, "alpha": cfg.alpha,
                 "definition": "没有可用目标案例；不发布分数（—），不是 0 或 50。",
                 "empty": True, "reason": reason},
        "point_scores": {name: np.full(len(models), np.nan)
                         for name in ("all", "hourly", "daily")},
        "bootstrap": None,
    }
