"""skill-v14：同一份考卷上的综合实力分（``Q``）。

设计依据（四份第一性原理审计的共同结论）：

    Q = 50 + 50·g(Y)，Y = 双线性可预报性包络对齐后的目标考卷期望对数技能

与 skill-v13 的关键差别
=======================

1. **诚实参照（无未来信息）**：温度参照逐 ``(分量, 时效)`` 一个标量，由观测侧
   "起报时刻可得"的免费预报构造——最新观测 + 日变化订正 与 起报前 15 天
   气候态按逐时效最优比例混合；不再取 ``max(clim, persist)``（那选的是更弱
   参照），也不再用 ``valid_t - 24h``（长时效会偷看未来）。
2. **同一份考卷**：所有源在同一个预注册目标总体上取分。逐格损失先取对数技能
   （温度）/ 比率技能（降水），再用"源效应 + 格效应 + 时效可预报性包络"的
   双线性模型扣除天气块与时效难度：

       y_{m,c} = β_c + λ_{ℓ(c)}·θ_m + ε

   只报短时效的源不再因"只考简单题"而虚高；缺报格由格效应与源效应外推，
   覆盖只进 ``coverage`` / ``service_score``，不乘进实力分。
3. **池无关**：参照、基率、格效应、包络、尺度与先验全部只由**冻结设计队列**
   估计；增删任意非设计源，幸存者分数逐位不变。
4. **无地板、锚点精确**：``Y = 0``（打平参照）严格映射到 50，完美 → 100；
   负半轴用 ``50·exp(1 - exp(-z))`` 光滑压缩到 0，不设硬截断，不抹平差距。
5. **抗博弈**：降水晴雨用冻结设计队列的**池化基率**（不再 max 分子 / median
   分母）；零事件干格不再白送满分（干格正确拒绝只抵消湿格漏报）；雨量用
   湿域对数误差（相对"永远报干"）+ 对称总量偏差惩罚，既罚报干也罚空报。
6. **不确定性不压缩**：Bootstrap 在每次抽样内**重新拟合**双线性模型，主榜
   使用未收缩实测分；EB 收缩只作为附加列（向 0 技能 / 50 分收缩，与参评池
   无关）；并列档位用配对差区间判定，另做 Holm-Bonferroni 多重比较校正。
7. **α 是真实影响力**：两维各自用冻结尺度标定到设计队列上相同的跨源离散度，
   α=0.5 时温度与降水对总榜差异的边际方差贡献相等；原始对数技能与相对降损
   同时披露。

兼容
====
复用 ``data/metrics/blocks`` 缓存的充分统计量（温度 ``rmse/mae/n/n_eff/ref``，
降水 ``v9.occ / sum_obs / sum_fcst / amt_log_err / amt_n_wet / ...``），不改变
任何缓存格值。诚实温度参照表与降水干参照由 ``reference_v14`` 从观测计算后
传入；未传入时退回缓存参照（仅用于合成面板与旧数据回放）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

SCHEME_VERSION = "skill-v14"

HOURLY_THRESHOLDS: tuple[float, ...] = (0.1, 1.0, 2.5, 8.0, 16.0)
DAILY_THRESHOLDS: tuple[float, ...] = (1.0, 10.0, 25.0, 50.0, 100.0)
HOURLY_THRESHOLD_IMPACT: tuple[float, ...] = (0.10, 0.20, 0.25, 0.25, 0.20)
DAILY_THRESHOLD_IMPACT: tuple[float, ...] = (0.10, 0.25, 0.25, 0.20, 0.20)

TEMP_TARGETS: tuple[str, ...] = ("t_hourly", "t_max", "t_min")
PRECIP_TRACKS: tuple[str, ...] = ("p_hourly", "p_daily")

#: 冻结设计队列（2026-08～12 标定窗选出的全覆盖源；生产应写入 config 冻结）。
#: 它是"考卷"的一部分：换设计队列 = 换尺子，必须升版。
DEFAULT_DESIGN_MODELS: tuple[str, ...] = (
    "ecmwf_ifs", "ecmwf_ifs025", "ecmwf_aifs025_single",
    "ncep_gfs_global", "ncep_aigfs025", "best_match", "jma_gsm",
    "caiyun_v2_6", "qweather_v1", "tj_km_fusion", "tj_t2",
    "tj_t2_early", "tj_t1", "tj_t1h_ai", "fuxi_c88", "accuweather_v1",
)


@dataclass(frozen=True)
class V14Config:
    """冻结的公共价值参数 + v14 技术参数；改任一项即口径变更。"""

    # ---- 价值权重（与 v13 相同，便于对拍） ----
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

    # ---- 温度技能（对数损失比；RMSE 与 MAE 两个正交侧面） ----
    temp_w_rmse: float = 0.65
    temp_w_mae: float = 0.35
    temp_loss_floor: float = 1e-6
    temp_skill_clip: tuple[float, float] = (-6.0, 12.0)

    # ---- 降水技能 ----
    #: 晴雨 Brier 技能的理论上界为 1；下界只裁"损失比 > 30"的灾难格（与
    #: 报告 G 的 ratio cap=30 对齐），真实数据上仅约 0.009% 的格触底。
    occ_skill_clip: tuple[float, float] = (-29.0, 1.0)
    amt_skill_clip: tuple[float, float] = (-2.5, 1.5)
    #: 雨量总量偏差惩罚系数：``SS_amt = s_int − λ·p_vol``；λ=0.5 时"永远报干"
    #: 的雨量分 = −0.5（低于 50），而总量无偏的物理模式不被干偏置奖励。
    amt_vol_lambda: float = 0.5
    amt_vol_floor_frac: float = 0.05
    amt_wet_shrink_k: float = 8.0

    # ---- 双线性难度对齐 ----
    ridge_lam: float = 0.1
    lam_min: float = 0.1
    lam_max: float = 2.0
    als_iters: int = 24
    boot_als_iters: int = 8

    # ---- 发布刻度（50 = 打平参照；100 = 完美；无硬地板） ----
    #: ``z = display_gain · Y / scale``；0.2 使 1 个设计队列标准差约合 10 分。
    display_gain: float = 0.2
    #: 冻结的维度尺度（标定窗设计队列上标定）；None = 运行时由设计队列标定。
    scale_temp: float | None = None
    scale_precip: float | None = None

    # ---- 证据 / 发布 ----
    min_sample: int = 5
    min_rank_blocks: int = 3
    bootstrap_runs: int = 400
    seed: int = 20261213
    ci_level: float = 0.90
    tie_min_gap: float = 0.0
    top_k: tuple[int, ...] = (1, 5, 10)

    def thresholds(self, track: str) -> tuple[float, ...]:
        return self.hourly_thresholds if track == "hourly" else self.daily_thresholds

    def threshold_impact(self, track: str) -> np.ndarray:
        v = (self.hourly_threshold_impact if track == "hourly"
             else self.daily_threshold_impact)
        return np.asarray(v, dtype=float)

    def lead_weights(self, leads: int) -> np.ndarray:
        lead_idx = np.arange(1, int(leads) + 1, dtype=float)
        w = np.power(0.5, (lead_idx - 1.0) / max(float(self.lead_half_life_days), 1e-9))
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


def _block_days(panel: dict) -> np.ndarray:
    return np.array([max(1.0, float(b.get("days") or 7)) / 7.0
                     for b in (panel.get("blocks") or [])], dtype=float)


def _robust_sd(v: np.ndarray) -> float:
    """稳健跨源离散度：1.4826·MAD；退化时回退普通标准差。

    设计队列里若混入一个"完美预报"合成源，普通 std 会被极端值放大数倍，
    使其余真实源被压到 50 分附近；MAD 对离群点不敏感。
    """
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return 0.0
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    if mad > 1e-12:
        return 1.4826 * mad
    s = float(np.std(v))
    return s if s > 1e-12 else 0.0


def _map_dim(Y: np.ndarray, scale: float, gain: float,
             y_perfect: float | None) -> np.ndarray:
    """维度对数技能 → 0–100；完美源严格 100，0 严格 50。

    正半轴做线性标定使 ``Y = y_perfect``（理论最大技能）精确落在 100：
    ``SS = (1 − exp(−z)) / (1 − exp(−z_max))``；负半轴同比例指数压缩到 0，
    在 0 处保持 C¹ 连续。这样既保留"打平参照 = 50、完美 = 100"的锚点，
    又允许按方差平权标定 `scale` 而不牺牲上限。
    """
    Y = np.asarray(Y, dtype=float)
    z = gain * Y / scale
    out = np.empty_like(z)
    pos = z >= 0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ss = 1.0 - np.exp(-z[pos])
        if y_perfect is not None and float(y_perfect) > 0:
            # 顶部锚定项：仅在 Y 接近理论最大技能 y_perfect 时起作用，
            # 保证 Y=y_perfect → 100，而不改变真实区间的尺度敏感性。
            ratio = np.clip(Y[pos] / float(y_perfect), 0.0, 1.0)
            ss = 1.0 - np.exp(-z[pos]) * (1.0 - ratio ** 8)
        out[pos] = 50.0 + 50.0 * np.clip(ss, 0.0, 1.0)
        out[~pos] = 50.0 * np.exp(1.0 - np.exp(-z[~pos]))
    return out


def _temp_y(rmse: float | None, mae: float | None,
            ref_rmse: float | None, ref_mae: float | None,
            cfg: V14Config) -> float | None:
    """温度对数技能：``w_r·ln(ref_RMSE/RMSE) + w_m·ln(ref_MAE/MAE)``。"""
    if rmse is None or ref_rmse is None or rmse < 0 or ref_rmse <= 0:
        return None
    floor = max(float(cfg.temp_loss_floor), 1e-12)
    r = max(float(rmse), floor)
    rr = max(float(ref_rmse), floor)
    wr = max(0.0, float(cfg.temp_w_rmse))
    wm = max(0.0, float(cfg.temp_w_mae))
    if (mae is not None and ref_mae is not None
            and mae >= 0 and ref_mae > 0 and wm > 0):
        m = max(float(mae), floor)
        rm = max(float(ref_mae), floor)
        y = (wr * math.log(rr / r) + wm * math.log(rm / m)) / max(wr + wm, 1e-12)
    else:
        y = math.log(rr / r)
    lo, hi = cfg.temp_skill_clip
    return float(min(max(y, float(lo)), float(hi)))


def _reference_from_row(row: Any, lead: int) -> tuple[float | None, float | None]:
    """从传入的诚实参照表取 ``(rmse, mae)``；支持 dict/list 两种形状。"""
    if row is None:
        return None, None
    if isinstance(row, Mapping):
        item = row.get(lead, row.get(str(lead)))
    elif isinstance(row, (list, tuple)) and 1 <= lead <= len(row):
        item = row[lead - 1]
    else:
        return None, None
    if item is None:
        return None, None
    if isinstance(item, Mapping):
        return _f(item.get("rmse")), _f(item.get("mae"))
    return _f(item), None


# ---------------------------------------------------------------- 原料抽取


def _temp_cells(panel: dict, models: list[str], track: str, part: str | None,
                leads: int, min_sample: int) -> dict[str, np.ndarray]:
    """温度分量的逐格原料（含参照侧 RMSE/MAE，不含任何源成绩）。"""
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    rmse = np.full((M, K, L), np.nan)
    mae = np.full((M, K, L), np.nan)
    n_arr = np.zeros((M, K, L))
    neff = np.full((M, K, L), np.nan)
    ok = np.zeros((M, K, L), dtype=bool)
    clim_mse = np.full((M, K, L), np.nan)
    persist_mse = np.full((M, K, L), np.nan)
    clim_mae = np.full((M, K, L), np.nan)
    persist_mae = np.full((M, K, L), np.nan)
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
                ma = _f(t.get("mae"))
                ref = t.get("ref") or {}
                rc = _f(ref.get("rmse_ref"))
                rp = _f(ref.get("persist_rmse"))
                mc = _f(ref.get("mae_ref"))
                mp = _f(ref.get("persist_mae"))
                if rc is not None and rc > 0:
                    clim_mse[mi, ki, li - 1] = rc * rc
                if rp is not None and rp > 0:
                    persist_mse[mi, ki, li - 1] = rp * rp
                if mc is not None and mc > 0:
                    clim_mae[mi, ki, li - 1] = mc
                if mp is not None and mp > 0:
                    persist_mae[mi, ki, li - 1] = mp
                if n is None or r is None or n < min_sample:
                    continue
                ne = _f(t.get("n_eff"))
                if ne is None:
                    ne = n
                if ne < min_sample:
                    continue
                rmse[mi, ki, li - 1] = r
                if ma is not None:
                    mae[mi, ki, li - 1] = ma
                n_arr[mi, ki, li - 1] = n
                neff[mi, ki, li - 1] = ne
                ok[mi, ki, li - 1] = True
    return {"rmse": rmse, "mae": mae, "n": n_arr, "n_eff": neff, "ok": ok,
            "clim_mse": clim_mse, "persist_mse": persist_mse,
            "clim_mae": clim_mae, "persist_mae": persist_mae}


def _precip_cells(panel: dict, models: list[str], track: str, leads: int,
                  cfg: V14Config) -> dict[str, np.ndarray]:
    """降水逐格的 2×2 计数、总量与湿域对数误差原料。"""
    blocks = panel.get("blocks") or []
    K, M, L = len(blocks), len(models), max(0, int(leads))
    thrs = cfg.thresholds(track)
    T = len(thrs)
    counts = np.zeros((M, K, L, T, 4))
    n_arr = np.zeros((M, K, L))
    neff = np.full((M, K, L), np.nan)
    ok = np.zeros((M, K, L), dtype=bool)
    tot_arr = np.zeros((M, K, L, T))
    sum_obs = np.full((M, K, L), np.nan)
    sum_fcst = np.full((M, K, L), np.nan)
    amt_log_err = np.full((M, K, L), np.nan)
    amt_log_err_ref = np.full((M, K, L), np.nan)
    amt_q_ref = np.full((M, K, L), np.nan)
    amt_n_wet = np.zeros((M, K, L))
    amt_mean_wet = np.full((M, K, L), np.nan)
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
                ne = _f(p.get("n_eff"))
                if ne is None:
                    ne = n
                if ne < cfg.min_sample:
                    continue
                ok[mi, ki, li - 1] = True
                n_arr[mi, ki, li - 1] = n
                neff[mi, ki, li - 1] = ne
                for key, arr in (("sum_obs", sum_obs), ("sum_fcst", sum_fcst)):
                    val = _f(v9.get(key))
                    if val is None:
                        val = _f(p.get(key))
                    if val is not None:
                        arr[mi, ki, li - 1] = val
                for key, arr in (("amt_log_err", amt_log_err),
                                 ("amt_log_err_ref", amt_log_err_ref),
                                 ("amt_q_ref", amt_q_ref),
                                 ("amt_mean_wet", amt_mean_wet)):
                    val = _f(p.get(key))
                    if val is not None:
                        arr[mi, ki, li - 1] = val
                nw = _f(p.get("amt_n_wet"))
                if nw is not None:
                    amt_n_wet[mi, ki, li - 1] = nw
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
                    tot_arr[mi, ki, li - 1, ti] = tot
    return {"counts": counts, "tot": tot_arr, "n": n_arr, "n_eff": neff,
            "ok": ok, "sum_obs": sum_obs, "sum_fcst": sum_fcst,
            "amt_log_err": amt_log_err, "amt_log_err_ref": amt_log_err_ref,
            "amt_q_ref": amt_q_ref, "amt_n_wet": amt_n_wet,
            "amt_mean_wet": amt_mean_wet}


# ---------------------------------------------------------------- 参照回退


def _fallback_temp_ref(cells: dict[str, dict[str, np.ndarray]],
                       design_idx: Sequence[int], cfg: V14Config
                       ) -> dict[str, list[dict[str, float | None]]]:
    """未传入诚实参照表时的回退：设计队列逐 (分量, 时效) 取更强的缓存参照。"""
    out: dict[str, list[dict[str, float | None]]] = {}
    for name in TEMP_TARGETS:
        raw = cells[name]
        M, K, L = raw["ok"].shape
        rows: list[dict[str, float | None]] = []
        di = list(design_idx) or list(range(M))
        for li in range(L):
            vc = raw["clim_mse"][di, :, li]
            vp = raw["persist_mse"][di, :, li]
            vc = vc[np.isfinite(vc) & (vc > 0)]
            vp = vp[np.isfinite(vp) & (vp > 0)]
            mc = float(np.median(vc)) if vc.size else None
            mp = float(np.median(vp)) if vp.size else None
            cands = [(x, k) for x, k in ((mc, "c"), (mp, "p")) if x is not None]
            if not cands:
                rows.append({"rmse": None, "mae": None})
                continue
            mse, which = min(cands, key=lambda t: t[0])
            ma = raw["clim_mae"] if which == "c" else raw["persist_mae"]
            ma_v = ma[di, :, li]
            ma_v = ma_v[np.isfinite(ma_v) & (ma_v > 0)]
            rows.append({"rmse": math.sqrt(float(mse)),
                         "mae": float(np.median(ma_v)) if ma_v.size else None})
        out[name] = rows
    return out


def _fallback_amt_ref(cells: dict[str, dict[str, np.ndarray]],
                      design_idx: Sequence[int]
                      ) -> dict[tuple[str, int], float]:
    """未传入观测侧干参照时，用设计队列缓存近似 ``E[ln(1+O)]``。

    湿域中位常数参照误差 ``e_ref = E|ln(1+q)-ln(1+O)|``、中位
    ``m = ln(1+q)``；``E[ln(1+O)] ≈ m + 0.5·e_ref``（右偏分布的经验近似）。
    生产路径传入精确观测值（``reference_v14``），此处只服务合成测试与旧缓存。
    """
    out: dict[tuple[str, int], float] = {}
    for name in PRECIP_TRACKS:
        track = "hourly" if name == "p_hourly" else "daily"
        raw = cells[name]
        M, K, L = raw["ok"].shape
        di = list(design_idx) or list(range(M))
        for ki in range(K):
            vals = []
            for mi in di:
                for li in range(L):
                    if not raw["ok"][mi, ki, li]:
                        continue
                    q = raw["amt_q_ref"][mi, ki, li]
                    e = raw["amt_log_err_ref"][mi, ki, li]
                    nw = raw["amt_n_wet"][mi, ki, li]
                    if (np.isfinite(q) and np.isfinite(e) and q >= 0
                            and e >= 0 and nw > 0):
                        vals.append(math.log1p(float(q)) + 0.5 * float(e))
            if vals:
                out[(track, ki)] = float(np.median(vals))
    return out


def _temp_reference_table(
        cells: dict[str, dict[str, np.ndarray]],
        design_idx: Sequence[int], cfg: V14Config,
        temp_ref: Mapping[str, Any] | None
) -> dict[str, list[dict[str, float | None]]]:
    if temp_ref:
        out: dict[str, list[dict[str, float | None]]] = {}
        for name in TEMP_TARGETS:
            row = temp_ref.get(name)
            L = cells[name]["ok"].shape[2]
            rows: list[dict[str, float | None]] = []
            for li in range(1, L + 1):
                r, m = _reference_from_row(row, li)
                rows.append({"rmse": r, "mae": m})
            out[name] = rows
        return out
    return _fallback_temp_ref(cells, design_idx, cfg)


# ---------------------------------------------------------------- 构建考卷


def _build_temp_dimension(
        panel: dict, all_ids: list[str], design_ids: list[str],
        cfg: V14Config, temp_ref: Mapping[str, Any] | None
) -> dict[str, Any]:
    blocks = panel.get("blocks") or []
    K = len(blocks)
    L = int(cfg.full_leads)
    cells: dict[str, dict[str, np.ndarray]] = {
        "t_hourly": _temp_cells(panel, all_ids, "hourly", None, L, cfg.min_sample),
        "t_max": _temp_cells(panel, all_ids, "daily", "max", L, cfg.min_sample),
        "t_min": _temp_cells(panel, all_ids, "daily", "min", L, cfg.min_sample),
    }
    design_idx = [all_ids.index(m) for m in design_ids if m in all_ids]
    if not design_idx:
        design_idx = list(range(len(all_ids)))
    ref_table = _temp_reference_table(cells, design_idx, cfg, temp_ref)

    comp_w = {"t_hourly": cfg.temp_target_weights[0],
              "t_max": cfg.temp_target_weights[1],
              "t_min": cfg.temp_target_weights[2]}
    lead_w = cfg.lead_weights(L)
    bd = _block_days(panel)
    keys: list[tuple[str, int, int]] = []
    raw_w: list[float] = []
    for name in TEMP_TARGETS:
        raw = cells[name]
        ok = raw["ok"]
        for ki in range(K):
            for li in range(1, L + 1):
                if not ok[design_idx, ki, li - 1].any():
                    continue
                ref_row = ref_table[name][li - 1]
                if ref_row.get("rmse") is None:
                    continue
                w = float(comp_w[name]) * float(lead_w[li - 1]) * float(bd[ki])
                if w > 0:
                    keys.append((name, ki, li))
                    raw_w.append(w)
    if not keys:
        return {"ok": False}
    wsum = float(sum(raw_w))
    C = len(keys)
    M = len(all_ids)
    Wv = np.array([w / wsum for w in raw_w], dtype=float)
    lead_idx = np.array([key[2] - 1 for key in keys], dtype=int)
    block_idx = np.array([key[1] for key in keys], dtype=int)
    Prec = np.ones(C, dtype=float)
    Y = np.full((M, C), np.nan)
    ref_rmse_cell = np.full(C, np.nan)
    ref_mae_cell = np.full(C, np.nan)

    for ci, (name, ki, li) in enumerate(keys):
        raw = cells[name]
        ne = raw["n_eff"][design_idx, ki, li - 1]
        ne = ne[np.isfinite(ne) & (ne > 0)]
        med_ne = float(np.median(ne)) if ne.size else 1.0
        Prec[ci] = math.sqrt(min(max(med_ne, 1.0), 60.0))
        ref_row = ref_table[name][li - 1]
        rr, rm = ref_row.get("rmse"), ref_row.get("mae")
        ref_rmse_cell[ci] = rr if rr is not None else np.nan
        ref_mae_cell[ci] = rm if rm is not None else np.nan
        for mi in range(M):
            if not raw["ok"][mi, ki, li - 1]:
                continue
            y = _temp_y(raw["rmse"][mi, ki, li - 1],
                        raw["mae"][mi, ki, li - 1], rr, rm, cfg)
            if y is not None:
                Y[mi, ci] = y

    perfect = np.zeros(M, dtype=bool)
    for mi in range(M):
        all_ok = True
        for name, ki, li in keys:
            raw = cells[name]
            if not raw["ok"][mi, ki, li - 1]:
                all_ok = False
                break
            rm = raw["rmse"][mi, ki, li - 1]
            ma = raw["mae"][mi, ki, li - 1]
            if not np.isfinite(rm) or rm > 1e-12:
                all_ok = False
                break
            if np.isfinite(ma) and ma > 1e-12:
                all_ok = False
                break
        perfect[mi] = all_ok
    return {"ok": True, "Y": Y, "Wv": Wv, "Prec": Prec,
            "lead_idx": lead_idx, "block_idx": block_idx, "L": L,
            "keys": keys, "cells": cells, "ref_table": ref_table,
            "ref_rmse_cell": ref_rmse_cell, "ref_mae_cell": ref_mae_cell,
            "perfect": perfect, "design_idx": design_idx, "K": K}


def _build_precip_dimension(
        panel: dict, all_ids: list[str], design_ids: list[str],
        cfg: V14Config, amt_ref: Mapping[tuple[str, int], float] | None
) -> dict[str, Any]:
    blocks = panel.get("blocks") or []
    K = len(blocks)
    L = int(cfg.full_leads)
    cells: dict[str, dict[str, np.ndarray]] = {
        "p_hourly": _precip_cells(panel, all_ids, "hourly", L, cfg),
        "p_daily": _precip_cells(panel, all_ids, "daily", L, cfg),
    }
    design_idx = [all_ids.index(m) for m in design_ids if m in all_ids]
    if not design_idx:
        design_idx = list(range(len(all_ids)))
    amt_ref_table = dict(amt_ref) if amt_ref else _fallback_amt_ref(cells, design_idx)

    # ---- 池化气候基率（只由设计队列；同源分子分母，不跨源混配） ----
    p_pool: dict[str, np.ndarray] = {}
    events: dict[str, np.ndarray] = {}
    for name in PRECIP_TRACKS:
        track = "hourly" if name == "p_hourly" else "daily"
        raw = cells[name]
        T = len(cfg.thresholds(track))
        ev_sum = np.zeros(T, dtype=float)
        tot_sum = np.zeros(T, dtype=float)
        for mi in design_idx:
            for ki in range(K):
                for li in range(L):
                    if not raw["ok"][mi, ki, li]:
                        continue
                    for ti in range(T):
                        tot = raw["tot"][mi, ki, li, ti]
                        if tot > 0:
                            ev_sum[ti] += (raw["counts"][mi, ki, li, ti, 0]
                                           + raw["counts"][mi, ki, li, ti, 2])
                            tot_sum[ti] += tot
        p = np.divide(ev_sum, np.where(tot_sum > 0, tot_sum, 1.0))
        # 不把 0/1 基率裁到 1e-9：零事件或全事件阈值没有可评的 Brier 参照，
        # 该阈值应整体退出考卷（权重按剩余阈值归一），绝不白送满分。
        p_pool[track] = p
        events[track] = ev_sum

    twh, twd = cfg.track_weights()
    track_w = {"hourly": twh, "daily": twd}
    bd = _block_days(panel)
    lead_w = cfg.lead_weights(L)

    # 格键：(track_idx, branch, ki, li, ti)；branch 0=occ, 1=amt
    keys: list[tuple[int, int, int, int, int]] = []
    raw_w: list[float] = []
    for t_i, name in enumerate(PRECIP_TRACKS):
        track = "hourly" if name == "p_hourly" else "daily"
        raw = cells[name]
        T = len(cfg.thresholds(track))
        impact = cfg.threshold_impact(track)
        imp_sum = float(impact.sum())
        imp = impact / imp_sum if imp_sum > 0 else np.ones(T) / T
        # occurrence 格
        for ki in range(K):
            for li in range(1, L + 1):
                for ti in range(T):
                    p = float(p_pool[track][ti])
                    if not (0.0 < p < 1.0):
                        continue
                    has = any(raw["ok"][mi, ki, li - 1]
                              and raw["tot"][mi, ki, li - 1, ti] > 0
                              for mi in design_idx)
                    if not has:
                        continue
                    w = (float(track_w[track]) * float(cfg.beta_occ)
                         * float(imp[ti]) * float(lead_w[li - 1]) * float(bd[ki]))
                    if w > 0:
                        keys.append((t_i, 0, ki, li, ti))
                        raw_w.append(w)
        # amount 格
        for ki in range(K):
            ed = amt_ref_table.get((track, ki))
            if ed is None or not np.isfinite(ed) or ed <= 0:
                continue
            for li in range(1, L + 1):
                has = any(
                    raw["ok"][mi, ki, li - 1]
                    and np.isfinite(raw["amt_log_err"][mi, ki, li - 1])
                    and raw["amt_n_wet"][mi, ki, li - 1] > 0
                    and (raw["sum_obs"][mi, ki, li - 1] or 0) > 0
                    for mi in design_idx)
                if not has:
                    continue
                w = (float(track_w[track]) * (1.0 - float(cfg.beta_occ))
                     * float(lead_w[li - 1]) * float(bd[ki]))
                if w > 0:
                    keys.append((t_i, 1, ki, li, -1))
                    raw_w.append(w)
    if not keys:
        return {"ok": False}
    wsum = float(sum(raw_w))
    C = len(keys)
    M = len(all_ids)
    Wv = np.array([w / wsum for w in raw_w], dtype=float)
    lead_idx = np.array([key[3] - 1 for key in keys], dtype=int)
    block_idx = np.array([key[2] for key in keys], dtype=int)
    branch = np.array([key[1] for key in keys], dtype=int)
    track_idx = np.array([key[0] for key in keys], dtype=int)
    Prec = np.ones(C, dtype=float)
    Y = np.full((M, C), np.nan)

    for ci, key in enumerate(keys):
        t_i, br, ki, li, ti = key
        name = PRECIP_TRACKS[t_i]
        track = "hourly" if name == "p_hourly" else "daily"
        raw = cells[name]
        ne = raw["n_eff"][design_idx, ki, li - 1]
        ne = ne[np.isfinite(ne) & (ne > 0)]
        med_ne = float(np.median(ne)) if ne.size else 1.0
        prec = math.sqrt(min(max(med_ne, 1.0), 60.0))
        if br == 1:
            nws = raw["amt_n_wet"][design_idx, ki, li - 1]
            nws = nws[np.isfinite(nws) & (nws > 0)]
            med_nw = float(np.median(nws)) if nws.size else 0.0
            if med_nw <= 0:
                Prec[ci] = 0.0
                continue
            prec *= med_nw / (med_nw + max(float(cfg.amt_wet_shrink_k), 1e-9))
        Prec[ci] = prec
        for mi in range(M):
            if not raw["ok"][mi, ki, li - 1]:
                continue
            if br == 0:
                cnt = raw["counts"][mi, ki, li - 1, ti]
                tot = float(cnt.sum())
                if tot <= 0:
                    continue
                hit = (cnt[1] + cnt[2]) / tot
                p = float(p_pool[track][ti])
                ref = p * (1.0 - p)
                if ref <= 1e-12:
                    continue
                ss = 1.0 - hit / ref
                lo, hi = cfg.occ_skill_clip
                Y[mi, ci] = float(min(max(ss, float(lo)), float(hi)))
            else:
                ed = amt_ref_table.get((track, ki))
                if ed is None or not np.isfinite(ed) or ed <= 0:
                    continue
                le = raw["amt_log_err"][mi, ki, li - 1]
                nw = raw["amt_n_wet"][mi, ki, li - 1]
                so = raw["sum_obs"][mi, ki, li - 1]
                sf = raw["sum_fcst"][mi, ki, li - 1]
                if (not np.isfinite(le) or nw <= 0 or not np.isfinite(so)
                        or so <= 0 or not np.isfinite(sf)):
                    continue
                s_int = float(np.clip(1.0 - float(le) / float(ed), -2.0, 2.0))
                eps = max(float(cfg.amt_vol_floor_frac), 1e-6) * float(so)
                vol = (max(float(sf), 0.0) + eps) / (float(so) + eps)
                p_vol = min(abs(math.log(max(vol, 1e-12))) / math.log(4.0), 1.0)
                ss = s_int - float(cfg.amt_vol_lambda) * p_vol
                lo, hi = cfg.amt_skill_clip
                Y[mi, ci] = float(min(max(ss, float(lo)), float(hi)))

    perfect = np.zeros(M, dtype=bool)
    for mi in range(M):
        all_ok = True
        for t_i, br, ki, li, ti in keys:
            name = PRECIP_TRACKS[t_i]
            raw = cells[name]
            if not raw["ok"][mi, ki, li - 1]:
                all_ok = False
                break
            if br == 0:
                cnt = raw["counts"][mi, ki, li - 1, ti]
                if cnt[1] + cnt[2] > 1e-12:
                    all_ok = False
                    break
            else:
                le = raw["amt_log_err"][mi, ki, li - 1]
                so = raw["sum_obs"][mi, ki, li - 1]
                sf = raw["sum_fcst"][mi, ki, li - 1]
                if (not np.isfinite(le) or le > 1e-12
                        or not np.isfinite(so) or not np.isfinite(sf)
                        or abs(sf - so) > 1e-9 * max(so, 1.0)):
                    all_ok = False
                    break
        perfect[mi] = all_ok
    return {"ok": True, "Y": Y, "Wv": Wv, "Prec": Prec,
            "lead_idx": lead_idx, "block_idx": block_idx, "L": L,
            "keys": keys, "cells": cells, "p_pool": p_pool, "events": events,
            "amt_ref": amt_ref_table, "branch": branch,
            "track_idx": track_idx, "perfect": perfect,
            "design_idx": design_idx, "K": K}


# ---------------------------------------------------------------- 双线性拟合


def _fit_bilinear(Y: np.ndarray, Wv: np.ndarray, Prec: np.ndarray,
                  lead_idx: np.ndarray, L: int, cfg: V14Config,
                  lam_init: np.ndarray | None = None,
                  iters: int | None = None
                  ) -> dict[str, Any]:
    """加权双线性 ALS：``y_{m,c} = β_c + λ_{ℓ(c)}·θ_m + ε``。

    只在**设计队列**上调用。返回 ``β``、``λ``、``θ``、``β_bar`` 与
    ``Y_ref``（虚拟参照源 y≡0 的模型隐含期望，用于把 50 分锚定到参照）。
    """
    M, C = Y.shape
    if C == 0 or M == 0:
        return {"ok": False}
    valid = np.isfinite(Y)
    Y0 = np.where(valid, Y, 0.0)
    wf = Wv[None, :] * Prec[None, :] * valid
    has = valid.any(axis=1)
    if not has.any():
        return {"ok": False}
    lam = (np.ones(L, dtype=float) if lam_init is None
           else np.asarray(lam_init, dtype=float).copy())
    if lam.size != L:
        lam = np.ones(L, dtype=float)
    lam = np.clip(lam, cfg.lam_min, cfg.lam_max)
    s0 = float(np.sum(Wv * lam[lead_idx]) / max(Wv.sum(), 1e-12))
    if s0 > 1e-12:
        lam = lam / s0
    theta = np.zeros(M, dtype=float)
    Lmat = np.zeros((C, L), dtype=float)
    Lmat[np.arange(C), lead_idx] = 1.0
    ridge_b = 1e-9 * max(float(wf.sum()) / max(C, 1), 1.0)
    n_iter = max(1, int(cfg.als_iters if iters is None else iters))
    beta = np.zeros(C, dtype=float)
    for _ in range(n_iter):
        lam_c = lam[lead_idx]
        th_safe = np.where(np.isfinite(theta), theta, 0.0)
        res = Y0 - lam_c[None, :] * th_safe[:, None]
        den_b = wf.sum(axis=0)
        beta = np.where(den_b > 0,
                        (wf * res).sum(axis=0) / np.maximum(den_b + ridge_b, 1e-12),
                        0.0)
        num_t = ((wf * lam_c[None, :]) * (Y0 - beta[None, :])).sum(axis=1)
        den_t = (wf * lam_c[None, :] ** 2).sum(axis=1)
        theta = np.where(has & (den_t > 0),
                         num_t / np.maximum(den_t, 1e-12), np.nan)
        S = wf.sum(axis=1)
        fin = np.isfinite(theta)
        if fin.any() and S[fin].sum() > 0:
            shift = float((S[fin] * theta[fin]).sum() / S[fin].sum())
            theta = np.where(fin, theta - shift, theta)
            beta = beta + lam_c * shift
        # λ 更新（向量化：按 lead 汇总残差与权重）
        th0 = np.where(fin, theta, 0.0)
        res2 = Y0 - beta[None, :]
        A = wf * res2
        num_l = th0 @ (A @ Lmat)
        Wsum = wf @ Lmat
        den_l = (th0 ** 2) @ Wsum
        den_l = np.where(np.isfinite(den_l), den_l, 0.0)
        pos_den = den_l[den_l > 0]
        ridge = max(1e-12, float(cfg.ridge_lam)
                    * (float(np.median(pos_den)) if pos_den.size else 1.0))
        lam_new = np.where(den_l > 0,
                           (np.nan_to_num(num_l) + ridge) / (den_l + ridge),
                           lam)
        lam_new = np.clip(lam_new, cfg.lam_min, cfg.lam_max)
        s = float(np.sum(Wv * lam_new[lead_idx]) / max(Wv.sum(), 1e-12))
        if s > 1e-12:
            lam_new = lam_new / s
            theta = theta * s
        fin = np.isfinite(theta)
        if fin.any() and S[fin].sum() > 0:
            shift = float((S[fin] * theta[fin]).sum() / S[fin].sum())
            theta = np.where(fin, theta - shift, theta)
            beta = beta + lam_new[lead_idx] * shift
        delta = float(np.max(np.abs(lam_new - lam))) if L else 0.0
        lam = lam_new
        if delta < 1e-7:
            break
    lam_c = lam[lead_idx]
    th_safe = np.where(np.isfinite(theta), theta, 0.0)
    res = Y0 - lam_c[None, :] * th_safe[:, None]
    den_b = wf.sum(axis=0)
    beta = np.where(den_b > 0,
                    (wf * res).sum(axis=0) / np.maximum(den_b + ridge_b, 1e-12),
                    0.0)
    num_t = ((wf * lam_c[None, :]) * (Y0 - beta[None, :])).sum(axis=1)
    den_t = (wf * lam_c[None, :] ** 2).sum(axis=1)
    theta = np.where(has & (den_t > 0),
                     num_t / np.maximum(den_t, 1e-12), np.nan)
    S = wf.sum(axis=1)
    fin = np.isfinite(theta)
    if fin.any() and S[fin].sum() > 0:
        shift = float((S[fin] * theta[fin]).sum() / S[fin].sum())
        theta = np.where(fin, theta - shift, theta)
        beta = beta + lam_c * shift
    beta_bar = float(np.sum(Wv * beta) / max(Wv.sum(), 1e-12))
    # 虚拟参照源（y≡0，全覆盖）的 θ 必须用与 `_estimate_theta` 相同的精度
    # 权重 `Wv·Prec` 求解，否则一个打平参照的源不会精确得到 Y=0（50 分）。
    w_ref = Wv * Prec
    den_ref = float(np.sum(w_ref * lam_c * lam_c))
    theta_ref = -float(np.sum(w_ref * beta * lam_c) / max(den_ref, 1e-12))
    Y_ref = beta_bar + theta_ref
    return {"ok": True, "beta": beta, "lam": lam, "theta": theta,
            "beta_bar": beta_bar, "theta_ref": theta_ref, "Y_ref": Y_ref,
            "has": has}


def _estimate_theta(Y: np.ndarray, Wv: np.ndarray, Prec: np.ndarray,
                    beta: np.ndarray, lam: np.ndarray, lead_idx: np.ndarray,
                    beta_bar: float, Y_ref: float) -> np.ndarray:
    """给定冻结的 β/λ，估计任意源的 θ 并返回其在目标考卷上的 Y。"""
    valid = np.isfinite(Y)
    Y0 = np.where(valid, Y, 0.0)
    wf = Wv[None, :] * Prec[None, :] * valid
    lam_c = lam[lead_idx]
    num = ((wf * lam_c[None, :]) * (Y0 - beta[None, :])).sum(axis=1)
    den = (wf * lam_c[None, :] ** 2).sum(axis=1)
    theta = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    return beta_bar + theta - Y_ref


def _calibrate_scales(Yt: np.ndarray | None, Yp: np.ndarray | None,
                      design_idx: Sequence[int], gain: float,
                      y_perfect_t: float | None = None,
                      y_perfect_p: float | None = None
                      ) -> tuple[float | None, float | None]:
    """标定两维尺度，使设计队列上两维发布分的跨源 SD 相等。

    完美合成源（Y 达到上限）不参与尺度标定：它会把普通 std 放大数倍，
    使真实源被压回 50 分附近。其余源按普通 std 标定——α=0.5 的"真实影响力"
    是按方差（而不是稳健尺度）定义的。
    """
    di = list(design_idx)

    def _idx(y: np.ndarray | None, yp: float | None) -> list[int]:
        out = []
        if y is None:
            return out
        for i in di:
            v = float(y[i]) if i < y.shape[0] else float("nan")
            if not np.isfinite(v):
                continue
            if yp is not None and v >= float(yp) - 1e-6:
                continue
            out.append(i)
        return out

    it = _idx(Yt, y_perfect_t)
    ip = _idx(Yp, y_perfect_p)

    def _sd(y: np.ndarray | None, idx: list[int]) -> float | None:
        if y is None or not idx:
            return None
        v = y[idx]
        v = v[np.isfinite(v)]
        if v.size < 2:
            return None
        s = float(np.std(v))
        if s <= 1e-12:
            s = _robust_sd(v)
        return s if s > 1e-12 else None

    st, sp = _sd(Yt, it), _sd(Yp, ip)
    if st is None and sp is None:
        return 1.0, 1.0
    if st is None:
        return 1.0, sp
    if sp is None:
        return st, 1.0
    for _ in range(30):
        qt = _map_dim(Yt, st, gain, y_perfect_t)
        qp = _map_dim(Yp, sp, gain, y_perfect_p)
        vdt = qt[it]
        vdp = qp[ip]
        vdt = vdt[np.isfinite(vdt)]
        vdp = vdp[np.isfinite(vdp)]
        if vdt.size < 2 or vdp.size < 2:
            break
        sdt, sdp = float(np.std(vdt)), float(np.std(vdp))
        if sdt <= 1e-12 or sdp <= 1e-12:
            break
        if abs(sdp / sdt - 1.0) < 1e-5:
            break
        sp = sp * (sdp / sdt)
    return st, sp


def _combine_dims(Yt: np.ndarray | None, Yp: np.ndarray | None,
                  st: float, sp: float, cfg: V14Config
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    M = Yt.shape[0] if Yt is not None else (Yp.shape[0] if Yp is not None else 0)
    qt = (_map_dim(Yt, st, cfg.display_gain, cfg.temp_skill_clip[1])
          if Yt is not None else np.full(M, np.nan))
    qp = (_map_dim(Yp, sp, cfg.display_gain, 1.0)
          if Yp is not None else np.full(M, np.nan))
    a = float(np.clip(cfg.alpha, 0.0, 1.0))
    has_t = np.isfinite(qt)
    has_p = np.isfinite(qp)
    num = np.where(has_t, a * qt, 0.0) + np.where(has_p, (1.0 - a) * qp, 0.0)
    den = np.where(has_t, a, 0.0) + np.where(has_p, 1.0 - a, 0.0)
    q = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return q, qt, qp


def _sub_branch_scores(pdim: dict[str, Any], cfg: V14Config, branch: int,
                       design_idx: Sequence[int]) -> np.ndarray:
    """单独拟合 occurrence / amount 分支并映射成 0–100 诊断分。"""
    branch_arr = pdim.get("branch")
    if branch_arr is None:
        return np.full(pdim["Y"].shape[0], np.nan)
    mask = branch_arr == int(branch)
    if not mask.any():
        return np.full(pdim["Y"].shape[0], np.nan)
    Y = pdim["Y"][:, mask]
    Wv = pdim["Wv"][mask]
    Prec = pdim["Prec"][mask]
    lead_idx = pdim["lead_idx"][mask]
    if Wv.sum() <= 0:
        return np.full(Y.shape[0], np.nan)
    Wv = Wv / Wv.sum()
    di = [int(i) for i in design_idx]
    fit = _fit_bilinear(Y[di], Wv, Prec, lead_idx, pdim["L"], cfg)
    if not fit.get("ok"):
        return np.full(Y.shape[0], np.nan)
    Yall = _estimate_theta(Y, Wv, Prec, fit["beta"], fit["lam"],
                           lead_idx, fit["beta_bar"], fit["Y_ref"])
    sd = _robust_sd(Yall[di])
    sd = sd if sd > 1e-12 else 1.0
    y_perfect = cfg.temp_skill_clip[1] if branch < 0 else 1.0
    return _map_dim(Yall, sd, cfg.display_gain, y_perfect)


# ---------------------------------------------------------------- 发布统计


def _holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni 校正（单调化并截到 1）。"""
    n = len(pvals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [0.0] * n
    running = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, float(pvals[i]) * (n - rank))
        running = max(running, v)
        adj[i] = running
    return adj


def _tier_label(idx: int) -> str:
    idx = int(max(0, idx))
    if idx < 26:
        return chr(ord("A") + idx)
    return chr(ord("A") + idx // 26 - 1) + chr(ord("A") + idx % 26)


def _publish_bootstrap(q_boot: np.ndarray, eligible: np.ndarray,
                       point: np.ndarray, cfg: V14Config
                       ) -> dict[str, Any]:
    """配对块 bootstrap → CI / 名次 / P(top-k) / 配对检验 / 档位。"""
    M = point.size
    B = q_boot.shape[0]
    has_boot = B > 1
    out: dict[str, Any] = {
        "ci90": [None] * M, "rank_lo": [None] * M, "rank_hi": [None] * M,
        "champion_pct": [None] * M, "top1_pct": [None] * M,
        "top5_pct": [None] * M, "top10_pct": [None] * M,
        "sig_vs_top": [None] * M, "p_vs_top": [None] * M,
        "p_adj_vs_top": [None] * M, "pairwise": [{} for _ in range(M)],
        "tier": [None] * M, "rk": [None] * M, "tied": [False] * M,
        "noise": np.zeros(M), "l_star": [None] * M,
    }
    if not eligible.any():
        return out
    lo_q = 100.0 * (1.0 - cfg.ci_level) / 2.0
    hi_q = 100.0 * (1.0 + cfg.ci_level) / 2.0
    order = [int(i) for i in np.argsort(-point) if eligible[int(i)]
             and np.isfinite(point[int(i)])]
    if not order:
        return out
    top = order[0]
    # ---- 名次与档位：相邻配对差区间跨 0 ⇒ 同名次同档 ----
    rank = 1
    tier_idx = 0
    prev = top
    out["rk"][top] = rank
    out["tier"][top] = _tier_label(tier_idx)
    for i in order[1:]:
        gap = abs(float(point[prev]) - float(point[i]))
        tied = False
        if has_boot:
            d = q_boot[1:, prev] - q_boot[1:, i]
            d = d[np.isfinite(d)]
            if d.size >= 10:
                a, b = np.percentile(d, [lo_q, hi_q])
                tied = bool(a <= 0.0 <= b)
            else:
                tied = gap <= 0.0
        else:
            tied = gap <= 0.0
        if tied and (cfg.tie_min_gap <= 0 or gap < float(cfg.tie_min_gap)):
            out["rk"][i] = rank
            out["tier"][i] = _tier_label(tier_idx)
            continue
        rank += 1
        tier_idx += 1
        out["rk"][i] = rank
        out["tier"][i] = _tier_label(tier_idx)
        prev = i
    for i in order:
        if out["rk"][i] is not None:
            out["tied"][i] = sum(1 for j in order
                                 if out["rk"][j] == out["rk"][i]) > 1
    if not has_boot:
        return out
    # ---- 每次抽样的名次 / P(top-k) ----
    ks = [int(k) for k in cfg.top_k]
    topk = {k: np.zeros(M, dtype=float) for k in ks}
    ranks_by_boot = np.full((B - 1, M), np.nan)
    n_ok = 0
    for bi in range(1, B):
        row = np.where(eligible & np.isfinite(q_boot[bi]), q_boot[bi], -np.inf)
        fin = np.isfinite(q_boot[bi])
        if not fin.any():
            continue
        n_ok += 1
        r = 1 + (row[None, :] > row[:, None]).sum(axis=1)
        r = np.where(fin, r, np.nan)
        ranks_by_boot[bi - 1] = r
        for k in ks:
            topk[k] += (r <= k).astype(float)
    if n_ok:
        for k in ks:
            topk[k] /= n_ok
    for i in order:
        v = q_boot[1:, i]
        v = v[np.isfinite(v)]
        if v.size >= 10:
            a, b = np.percentile(v, [lo_q, hi_q])
            a = min(float(a), float(point[i]))
            b = max(float(b), float(point[i]))
            out["ci90"][i] = [round(a, 2), round(b, 2)]
            out["l_star"][i] = round(a, 2)
        rv = ranks_by_boot[:, i]
        rv = rv[np.isfinite(rv)]
        if rv.size >= 10:
            rlo = int(np.percentile(rv, lo_q))
            rhi = int(np.percentile(rv, hi_q))
            rk_i = out["rk"][i]
            if rk_i is not None:
                rlo = min(rlo, int(rk_i))
                rhi = max(rhi, int(rk_i))
            out["rank_lo"][i] = rlo
            out["rank_hi"][i] = rhi
        out["champion_pct"][i] = round(float(topk[1][i] * 100.0), 1) if 1 in topk else None
        out["top1_pct"][i] = round(float(topk[1][i] * 100.0), 1) if 1 in topk else None
        out["top5_pct"][i] = round(float(topk[5][i] * 100.0), 1) if 5 in topk else None
        out["top10_pct"][i] = round(float(topk[10][i] * 100.0), 1) if 10 in topk else None
    # ---- 与第一名的配对差检验 + Holm 校正 ----
    pvals: list[tuple[int, float]] = []
    for i in order:
        if i == top:
            out["sig_vs_top"][i] = True
            out["p_vs_top"][i] = 0.0
            out["p_adj_vs_top"][i] = 0.0
            out["pairwise"][i] = {"vs_top_gap": 0.0}
            continue
        d = q_boot[1:, top] - q_boot[1:, i]
        d = d[np.isfinite(d)]
        gap = float(point[top] - point[i])
        if d.size < 10:
            continue
        a, b = np.percentile(d, [lo_q, hi_q])
        p_two = 2.0 * min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0)))
        p_two = min(1.0, max(0.0, p_two))
        out["p_vs_top"][i] = round(p_two, 4)
        out["pairwise"][i] = {
            "vs_top_gap": round(gap, 2),
            "diff_ci90": [round(float(a), 2), round(float(b), 2)],
        }
        pvals.append((i, p_two))
    adj = _holm_adjust([p for _, p in pvals])
    for (i, _p), pa in zip(pvals, adj):
        out["p_adj_vs_top"][i] = round(float(pa), 4)
        out["sig_vs_top"][i] = bool(pa < (1.0 - cfg.ci_level))
    # ---- 噪声方差（供 EB 收缩） ----
    for i in range(M):
        v = q_boot[1:, i]
        v = v[np.isfinite(v)]
        out["noise"][i] = float(np.var(v)) if v.size > 1 else 0.0
    return out


def _eb_shrink(point: np.ndarray, noise: np.ndarray, design_idx: Sequence[int]
               ) -> tuple[np.ndarray, float]:
    """设计队列冻结 τ² 的经验贝叶斯收缩（先验 = 0 技能，即 50 分）。"""
    M = point.size
    shrink = np.ones(M, dtype=float)
    di = [i for i in design_idx if 0 <= i < M and np.isfinite(point[i])]
    if len(di) >= 2:
        pv = point[di]
        nv = noise[di]
        tau2 = max(float(np.var(pv)) - float(np.mean(nv)), 1e-6)
    else:
        tau2 = 1e-6
    for i in range(M):
        if np.isfinite(point[i]) and noise[i] > 0:
            shrink[i] = float(np.clip(tau2 / (tau2 + noise[i]), 0.0, 1.0))
    return shrink, tau2


# ---------------------------------------------------------------- 主入口


def _empty_row(reason: str) -> dict[str, Any]:
    return {
        "score": None, "score_raw": None, "skill_score": None,
        "service_score": None, "temp_score": None, "precip_score": None,
        "temp_skill": None, "precip_skill": None,
        "temp_score_raw": None, "precip_score_raw": None,
        "coverage": 0.0, "coverage_temp": 0.0, "coverage_precip": 0.0,
        "q_cond": None, "q_lb": None, "q_prior": None, "shrink": None,
        "q_shrunk": None, "score_shrunk": None,
        "u_cond": None, "u_cond_temp": None, "u_cond_precip": None,
        "gap_to_perfect": None, "tier": None, "ci90": None,
        "champion_pct": None, "top1_pct": None, "top5_pct": None,
        "top10_pct": None, "rank_lo": None, "rank_hi": None, "tied": None,
        "sig_vs_top": None, "p_vs_top": None, "p_adj_vs_top": None,
        "pairwise": {},
        "l_star": None, "n_temp_targets": 0, "n_precip_targets": 0,
        "n_blocks": 0, "tenure_blocks": 0, "first_block": None,
        "horizon_days": 0, "qualified": False, "rk": None,
        "risk_flags": [], "evidence_note": reason,
        "temp_ref_rmse": None, "temp_persist_rmse": None,
        "temp_noise_rmse": None, "temp_skill_store_ratio": None,
        "dimension_y_temp": None, "dimension_y_precip": None,
    }


def _empty_result(models: list[str], cfg: V14Config,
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


def score_panel(panel: dict, models: list[str], hourly_leads: int,
                daily_leads: int, cfg: V14Config | None = None,
                *, design_models: Sequence[str] | None = None,
                temp_ref: Mapping[str, Any] | None = None,
                amt_ref: Mapping[tuple[str, int], float] | None = None,
                bootstrap: bool = True) -> dict[str, Any]:
    """计算 skill-v14 的综合实力分 ``Q``。

    参数
    ----
    panel : 分块面板（与 ``score_v13.score_panel`` 同构）。
    models : 本次要发布的源。
    design_models : 冻结设计队列（默认 ``DEFAULT_DESIGN_MODELS`` 与 models 的交集；
        若显式传入则原样使用）。它决定考卷、参照、基率、格效应与尺度。
    temp_ref : 观测侧诚实温度参照表（``reference_v14.build_honest_reference``
        的返回）。None 时回退到缓存参照（合成面板/旧数据）。
    amt_ref : 观测侧逐 ``(track, block_index)`` 的干参照 ``E[ln(1+O)]``；
        None 时回退到缓存近似。
    bootstrap : False 时只算点估计（测试用；CI 为 None）。
    """
    cfg = cfg or V14Config()
    H, D = int(hourly_leads), int(daily_leads)
    if not models:
        raise ValueError("models 不能为空")
    models = list(models)
    blocks = panel.get("blocks") or []
    if not blocks:
        return _empty_result(models, cfg, "panel 没有 blocks")
    if cfg.full_leads:
        H = min(H, int(cfg.full_leads))
        D = min(D, int(cfg.full_leads))
    if H <= 0 or D <= 0:
        return _empty_result(models, cfg, "没有可用目标案例")

    present_models: set[str] = set()
    for b in blocks:
        per = (panel.get("cells") or {}).get(b.get("key")) or {}
        for trk in ("hourly", "daily"):
            present_models.update((per.get(trk) or {}).keys())

    if design_models is not None:
        design_ids = [m for m in design_models]
    else:
        design_ids = [m for m in DEFAULT_DESIGN_MODELS if m in models]
        if not design_ids:
            design_ids = list(models)
    design_ids = [m for m in design_ids if m in present_models]
    if not design_ids:
        design_ids = [m for m in models if m in present_models]
    if not design_ids:
        return _empty_result(models, cfg, "没有可用目标案例（设计队列无数据）")
    all_ids = list(models)
    for m in design_ids:
        if m not in all_ids:
            all_ids.append(m)
    all_ids = [m for m in all_ids if m in present_models]
    if not all_ids:
        return _empty_result(models, cfg, "没有可用目标案例")

    tdim = _build_temp_dimension(panel, all_ids, design_ids, cfg, temp_ref)
    pdim = _build_precip_dimension(panel, all_ids, design_ids, cfg, amt_ref)
    if not tdim.get("ok") and not pdim.get("ok"):
        return _empty_result(models, cfg, "没有可用目标案例")

    M_all = len(all_ids)
    design_idx = [all_ids.index(m) for m in design_ids if m in all_ids]

    # ---- 点估计：只在设计队列上拟合双线性模型 ----
    fit_t = fit_p = None
    if tdim.get("ok"):
        di = tdim["design_idx"]
        fit_t = _fit_bilinear(tdim["Y"][di], tdim["Wv"], tdim["Prec"],
                              tdim["lead_idx"], tdim["L"], cfg)
        if fit_t.get("ok"):
            tdim["Y_all"] = _estimate_theta(
                tdim["Y"], tdim["Wv"], tdim["Prec"], fit_t["beta"],
                fit_t["lam"], tdim["lead_idx"], fit_t["beta_bar"],
                fit_t["Y_ref"])
        else:
            tdim["ok"] = False
    if pdim.get("ok"):
        di = pdim["design_idx"]
        fit_p = _fit_bilinear(pdim["Y"][di], pdim["Wv"], pdim["Prec"],
                              pdim["lead_idx"], pdim["L"], cfg)
        if fit_p.get("ok"):
            pdim["Y_all"] = _estimate_theta(
                pdim["Y"], pdim["Wv"], pdim["Prec"], fit_p["beta"],
                fit_p["lam"], pdim["lead_idx"], fit_p["beta_bar"],
                fit_p["Y_ref"])
        else:
            pdim["ok"] = False
    if not tdim.get("ok") and not pdim.get("ok"):
        return _empty_result(models, cfg, "没有可用目标案例")

    Yt = tdim.get("Y_all") if tdim.get("ok") else None
    Yp = pdim.get("Y_all") if pdim.get("ok") else None
    # ---- 尺度：显式冻结优先；否则由设计队列标定 ----
    st_cfg = _f(cfg.scale_temp)
    sp_cfg = _f(cfg.scale_precip)
    if st_cfg is None or sp_cfg is None:
        st_auto, sp_auto = _calibrate_scales(
            Yt, Yp, design_idx, cfg.display_gain,
            y_perfect_t=cfg.temp_skill_clip[1], y_perfect_p=1.0)
        st = st_cfg if st_cfg is not None else (st_auto or 1.0)
        sp = sp_cfg if sp_cfg is not None else (sp_auto or 1.0)
    else:
        st, sp = st_cfg, sp_cfg
    q, qt, qp = _combine_dims(Yt, Yp, st, sp, cfg)
    perfect_t = (tdim.get("perfect") if tdim.get("ok")
                 else np.zeros(M_all, dtype=bool))
    perfect_p = (pdim.get("perfect") if pdim.get("ok")
                 else np.zeros(M_all, dtype=bool))
    if perfect_t is not None and perfect_t.any():
        qt = np.where(perfect_t, 100.0, qt)
    if perfect_p is not None and perfect_p.any():
        qp = np.where(perfect_p, 100.0, qp)
    a0 = float(np.clip(cfg.alpha, 0.0, 1.0))
    _ht, _hp = np.isfinite(qt), np.isfinite(qp)
    _num = np.where(_ht, a0 * qt, 0.0) + np.where(_hp, (1 - a0) * qp, 0.0)
    _den = np.where(_ht, a0, 0.0) + np.where(_hp, 1 - a0, 0.0)
    q = np.where(_den > 0, _num / np.where(_den > 0, _den, 1.0), np.nan)

    # ---- 覆盖 / 目标格数（用构建时的 keys 顺序，零重建） ----
    cov_t = np.zeros(M_all)
    cov_p = np.zeros(M_all)
    n_temp_cells = np.zeros(M_all, dtype=int)
    n_precip_cells = np.zeros(M_all, dtype=int)
    if tdim.get("ok"):
        Wv_t = tdim["Wv"]
        for ci, (name, ki, li) in enumerate(tdim["keys"]):
            ok = tdim["cells"][name]["ok"][:, ki, li - 1]
            cov_t += ok.astype(float) * Wv_t[ci]
            n_temp_cells += ok.astype(int)
        cov_t = np.clip(cov_t / max(float(Wv_t.sum()), 1e-12), 0.0, 1.0)
    if pdim.get("ok"):
        Wv_p = pdim["Wv"]
        for ci, key in enumerate(pdim["keys"]):
            t_i, br, ki, li, _ti = key
            name = PRECIP_TRACKS[t_i]
            ok = pdim["cells"][name]["ok"][:, ki, li - 1]
            cov_p += ok.astype(float) * Wv_p[ci]
            n_precip_cells += ok.astype(int)
        cov_p = np.clip(cov_p / max(float(Wv_p.sum()), 1e-12), 0.0, 1.0)
    a = float(np.clip(cfg.alpha, 0.0, 1.0))
    cov = np.where(np.isfinite(qt) & np.isfinite(qp),
                   a * cov_t + (1 - a) * cov_p,
                   np.where(np.isfinite(qt), cov_t,
                            np.where(np.isfinite(qp), cov_p, 0.0)))

    # ---- 块计数 / 首次块 / 时效上限 ----
    K = len(blocks)
    n_blocks = np.zeros(M_all, dtype=int)
    first_block: list[int | None] = [None] * M_all
    horizon = np.zeros(M_all, dtype=int)
    block_any = np.zeros((M_all, K), dtype=bool)
    for name in TEMP_TARGETS:
        if not tdim.get("ok"):
            break
        ok = tdim["cells"][name]["ok"]
        block_any |= ok.any(axis=2)
        li_any = ok.any(axis=1)
        for mi in range(M_all):
            if li_any[mi].any():
                horizon[mi] = max(horizon[mi],
                                  int(np.flatnonzero(li_any[mi])[-1]) + 1)
    for name in PRECIP_TRACKS:
        if not pdim.get("ok"):
            break
        ok = pdim["cells"][name]["ok"]
        block_any |= ok.any(axis=2)
        li_any = ok.any(axis=1)
        for mi in range(M_all):
            if li_any[mi].any():
                horizon[mi] = max(horizon[mi],
                                  int(np.flatnonzero(li_any[mi])[-1]) + 1)
    for mi in range(M_all):
        n_blocks[mi] = int(block_any[mi].sum())
        if block_any[mi].any():
            first_block[mi] = int(np.flatnonzero(block_any[mi])[0])

    # ---- 子分支分（诊断列）：晴雨 / 雨量各自单独拟合 ----
    sub_occ = np.full(M_all, np.nan)
    sub_amt = np.full(M_all, np.nan)
    if pdim.get("ok"):
        try:
            sub_occ = _sub_branch_scores(pdim, cfg, 0, design_idx)
            sub_amt = _sub_branch_scores(pdim, cfg, 1, design_idx)
        except Exception:
            pass

    # ---- Bootstrap：每次抽样内重估 β/θ/λ（固定点估计尺度） ----
    identity = np.ones((1, K), dtype=int)
    if bootstrap:
        rng = np.random.default_rng(int(cfg.seed))
        draws = rng.multinomial(K, np.full(K, 1.0 / K),
                                size=max(10, int(cfg.bootstrap_runs)))
        counts = np.vstack([identity, draws])
    else:
        counts = identity
    B = counts.shape[0]
    q_boot = np.full((B, M_all), np.nan)
    q_boot[0] = q
    if B > 1:
        for bi in range(1, B):
            qt_b = np.full(M_all, np.nan)
            qp_b = np.full(M_all, np.nan)
            if tdim.get("ok"):
                di = tdim["design_idx"]
                wv = tdim["Wv"] * counts[bi, tdim["block_idx"]]
                if wv.sum() > 0:
                    fb = _fit_bilinear(
                        tdim["Y"][di], wv, tdim["Prec"], tdim["lead_idx"],
                        tdim["L"], cfg, lam_init=fit_t["lam"],
                        iters=cfg.boot_als_iters)
                    if fb.get("ok"):
                        Yb = _estimate_theta(
                            tdim["Y"], wv, tdim["Prec"], fb["beta"],
                            fb["lam"], tdim["lead_idx"], fb["beta_bar"],
                            fb["Y_ref"])
                        qt_b = _map_dim(Yb, st, cfg.display_gain,
                                        cfg.temp_skill_clip[1])
            if pdim.get("ok"):
                di = pdim["design_idx"]
                wv = pdim["Wv"] * counts[bi, pdim["block_idx"]]
                if wv.sum() > 0:
                    fb = _fit_bilinear(
                        pdim["Y"][di], wv, pdim["Prec"], pdim["lead_idx"],
                        pdim["L"], cfg, lam_init=fit_p["lam"],
                        iters=cfg.boot_als_iters)
                    if fb.get("ok"):
                        Yb = _estimate_theta(
                            pdim["Y"], wv, pdim["Prec"], fb["beta"],
                            fb["lam"], pdim["lead_idx"], fb["beta_bar"],
                            fb["Y_ref"])
                        qp_b = _map_dim(Yb, sp, cfg.display_gain, 1.0)
            if perfect_t is not None and perfect_t.any():
                qt_b = np.where(perfect_t, 100.0, qt_b)
            if perfect_p is not None and perfect_p.any():
                qp_b = np.where(perfect_p, 100.0, qp_b)
            ht = np.isfinite(qt_b)
            hp = np.isfinite(qp_b)
            num = np.where(ht, a * qt_b, 0.0) + np.where(hp, (1 - a) * qp_b, 0.0)
            den = np.where(ht, a, 0.0) + np.where(hp, 1 - a, 0.0)
            q_boot[bi] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    # ---- 资格：两维有证据 + 有效块数 ----
    eligible = (np.isfinite(q) & np.isfinite(qt) & np.isfinite(qp)
                & (n_blocks >= int(cfg.min_rank_blocks)))
    point = q.copy()
    pub = _publish_bootstrap(q_boot, eligible, point, cfg)
    shrink, tau2 = _eb_shrink(point, pub.get("noise", np.zeros(M_all)),
                              design_idx)
    q_shrunk = 50.0 + shrink * (point - 50.0)

    # ---- 发布行 ----
    rows: dict[str, dict[str, Any]] = {}
    for m in models:
        row = _empty_row("")
        if m not in all_ids:
            row["evidence_note"] = "无可用目标案例"
            rows[m] = row
            continue
        ai = all_ids.index(m)
        q_i = float(point[ai]) if np.isfinite(point[ai]) else None
        t_i = float(qt[ai]) if np.isfinite(qt[ai]) else None
        p_i = float(qp[ai]) if np.isfinite(qp[ai]) else None
        cov_i = float(cov[ai])
        flags: list[str] = []
        if n_blocks[ai] < int(cfg.min_rank_blocks):
            flags.append("观察中：有效块不足")
        if t_i is None:
            flags.append("无温度证据")
        if p_i is None:
            flags.append("无降水证据")
        if cov_i < 0.8:
            flags.append("覆盖不足 80%")
        ref_rmse_med = None
        store_ratio = None
        if tdim.get("ok"):
            rr = []
            ratio = []
            for ci, (name, ki, li) in enumerate(tdim["keys"]):
                if tdim["cells"][name]["ok"][ai, ki, li - 1]:
                    r0 = tdim["ref_rmse_cell"][ci]
                    if np.isfinite(r0) and r0 > 0:
                        rr.append(r0)
                        rm = tdim["cells"][name]["rmse"][ai, ki, li - 1]
                        if np.isfinite(rm):
                            ratio.append(rm / r0)
            if rr:
                ref_rmse_med = float(np.median(rr))
            if ratio:
                store_ratio = float(np.median(ratio))
        q_lb = pub["l_star"][ai]
        if q_lb is None:
            q_lb = (float(min(q_i, q_shrunk[ai]))
                    if q_i is not None else None)
        row.update({
            "score": round(q_i, 2) if q_i is not None else None,
            "score_raw": round(q_i, 2) if q_i is not None else None,
            "skill_score": round(q_i, 2) if q_i is not None else None,
            "q_cond": round(q_i, 2) if q_i is not None else None,
            "service_score": (round(50.0 + cov_i * (q_i - 50.0), 2)
                              if q_i is not None else None),
            "q_lb": (round(float(q_lb), 2) if q_lb is not None else None),
            "q_prior": 50.0,
            "shrink": round(float(shrink[ai]), 4),
            "q_shrunk": (round(float(q_shrunk[ai]), 2)
                         if np.isfinite(q_shrunk[ai]) else None),
            "score_shrunk": (round(float(q_shrunk[ai]), 2)
                             if np.isfinite(q_shrunk[ai]) else None),
            "temp_score": round(t_i, 2) if t_i is not None else None,
            "precip_score": round(p_i, 2) if p_i is not None else None,
            "temp_skill": round(t_i, 2) if t_i is not None else None,
            "precip_skill": round(p_i, 2) if p_i is not None else None,
            "temp_score_raw": round(t_i, 2) if t_i is not None else None,
            "precip_score_raw": round(p_i, 2) if p_i is not None else None,
            "precip_occurrence_skill": (round(float(sub_occ[ai]), 2)
                                        if np.isfinite(sub_occ[ai]) else None),
            "precip_amount_skill": (round(float(sub_amt[ai]), 2)
                                    if np.isfinite(sub_amt[ai]) else None),
            "coverage": round(cov_i, 4),
            "coverage_temp": round(float(cov_t[ai]), 4),
            "coverage_precip": round(float(cov_p[ai]), 4),
            "u_cond": round(q_i / 100.0, 4) if q_i is not None else None,
            "u_cond_temp": (round(t_i / 100.0, 4) if t_i is not None else None),
            "u_cond_precip": (round(p_i / 100.0, 4) if p_i is not None else None),
            "gap_to_perfect": (round(100.0 - q_i, 2) if q_i is not None else None),
            "tier": pub["tier"][ai] if eligible[ai] else None,
            "ci90": pub["ci90"][ai] if eligible[ai] else None,
            "champion_pct": (pub["champion_pct"][ai] if eligible[ai] else None),
            "top1_pct": (pub["top1_pct"][ai] if eligible[ai] else None),
            "top5_pct": (pub["top5_pct"][ai] if eligible[ai] else None),
            "top10_pct": (pub["top10_pct"][ai] if eligible[ai] else None),
            "rank_lo": pub["rank_lo"][ai] if eligible[ai] else None,
            "rank_hi": pub["rank_hi"][ai] if eligible[ai] else None,
            "tied": bool(pub["tied"][ai]) if eligible[ai] else False,
            "sig_vs_top": (pub["sig_vs_top"][ai] if eligible[ai] else None),
            "p_vs_top": (pub["p_vs_top"][ai] if eligible[ai] else None),
            "p_adj_vs_top": (pub["p_adj_vs_top"][ai] if eligible[ai] else None),
            "pairwise": pub["pairwise"][ai],
            "l_star": pub["l_star"][ai] if eligible[ai] else None,
            "n_blocks": int(n_blocks[ai]),
            "tenure_blocks": int(n_blocks[ai]),
            "first_block": first_block[ai],
            "horizon_days": int(horizon[ai]),
            "n_temp_targets": int(n_temp_cells[ai]),
            "n_precip_targets": int(n_precip_cells[ai]),
            "qualified": bool(eligible[ai]),
            "rk": pub["rk"][ai] if eligible[ai] else None,
            "risk_flags": flags,
            "evidence_note": (None if eligible[ai] else
                              "观察中：有效块 < %d 或温度/降水证据不足"
                              % cfg.min_rank_blocks),
            "temp_ref_rmse": (round(ref_rmse_med, 3)
                              if ref_rmse_med is not None else None),
            "temp_persist_rmse": (round(ref_rmse_med, 3)
                                  if ref_rmse_med is not None else None),
            "temp_skill_store_ratio": (round(store_ratio, 3)
                                       if store_ratio is not None else None),
            "temp_noise_rmse": None,
            "dimension_y_temp": (round(float(Yt[ai]), 4)
                                 if Yt is not None and np.isfinite(Yt[ai])
                                 else None),
            "dimension_y_precip": (round(float(Yp[ai]), 4)
                                   if Yp is not None and np.isfinite(Yp[ai])
                                   else None),
        })
        rows[m] = row

    boards = {"all": rows, "hourly": rows, "daily": rows}
    meta = _meta(cfg, models, design_ids, tdim, pdim, fit_t, fit_p,
                 st, sp, K, bootstrap, tau2, shrink, all_ids)
    return {
        "boards": boards,
        "lead_boards": {},
        "trend": {t: {"overall": {}, "temp": {}, "precip": {}}
                  for t in ("hourly", "daily", "all")},
        "meta": meta,
        "point_scores": {name: np.asarray(point, dtype=float)
                         for name in boards},
        "bootstrap": ({"q": q_boot, "q_lb": q_boot} if bootstrap else None),
    }


def _meta(cfg: V14Config, models: list[str], design_ids: list[str],
          tdim: dict[str, Any], pdim: dict[str, Any],
          fit_t: dict[str, Any] | None, fit_p: dict[str, Any] | None,
          st: float, sp: float, K: int, bootstrap: bool,
          tau2: float, shrink: np.ndarray, all_ids: list[str]) -> dict[str, Any]:
    return {
        "scheme": SCHEME_VERSION,
        "definition": (
            "Q = 50 + 50·g(Y)：Y 为双线性可预报性包络 y=β_c+λ_ℓ·θ_m 对齐后的"
            "目标考卷期望对数技能；温度=0.65·ln(参照RMSE/RMSE)+0.35·ln(参照MAE/MAE)"
            "（诚实因果参照），降水=0.7·晴雨Brier技能（设计队列池化基率）+"
            "0.3·雨量技能（湿域对数误差相对永远报干 − 0.5·总量偏差惩罚）。"
            "50 = 打平参照，100 = 完美；负半轴光滑压缩到 0，无硬地板；"
            "覆盖只进 service_score，不乘进实力分；主榜为未收缩实测分。"),
        "alpha": cfg.alpha,
        "beta_occ": cfg.beta_occ,
        "track_weights": dict(zip(("hourly", "daily"), cfg.track_weights())),
        "temp_target_weights": list(cfg.temp_target_weights),
        "full_leads": int(cfg.full_leads),
        "lead_half_life_days": cfg.lead_half_life_days,
        "thresholds": {"hourly": list(cfg.hourly_thresholds),
                       "daily": list(cfg.daily_thresholds)},
        "threshold_impact": {"hourly": list(cfg.hourly_threshold_impact),
                             "daily": list(cfg.daily_threshold_impact)},
        "temp_skill": {
            "w_rmse": cfg.temp_w_rmse, "w_mae": cfg.temp_w_mae,
            "loss_floor": cfg.temp_loss_floor,
            "clip": list(cfg.temp_skill_clip),
        },
        "precip_skill": {
            "occ_clip": list(cfg.occ_skill_clip),
            "amt_clip": list(cfg.amt_skill_clip),
            "amt_vol_lambda": cfg.amt_vol_lambda,
            "amt_vol_floor_frac": cfg.amt_vol_floor_frac,
            "amt_wet_shrink_k": cfg.amt_wet_shrink_k,
        },
        "ref_chain": {
            "temperature": (
                "honest causal per (component, lead): blend of "
                "latest-observation+diurnal persistence and prior-15-day "
                "climatology; source-independent, no future information"),
            "precipitation": (
                "design-pooled event rate per (track, threshold): "
                "sum(ev)/sum(tot); reference Brier = p(1-p); zero-event "
                "cells handled by pooled p (no 1e-6 clip)"),
            "amount": (
                "wet-domain log error relative to always-dry reference "
                "E[ln(1+O)] plus symmetric volume-deviation penalty"),
        },
        "base_rates": (
            {k: [round(float(x), 6) for x in v]
             for k, v in (pdim.get("p_pool") or {}).items()}
            if pdim.get("ok") else {}),
        "temp_ref_table": (
            {name: [
                {"lead": i + 1,
                 "rmse": (round(float(row["rmse"]), 3)
                          if row.get("rmse") is not None else None),
                 "mae": (round(float(row["mae"]), 3)
                         if row.get("mae") is not None else None),
                 "alpha": (round(float(row["alpha"]), 3)
                           if row.get("alpha") is not None else None)}
                for i, row in enumerate(tdim.get("ref_table", {}).get(name, []))
            ] for name in TEMP_TARGETS}
            if tdim.get("ok") else {}),
        "amt_ref_median": (
            {track: (round(float(np.median([
                v for (t, _k), v in (pdim.get("amt_ref") or {}).items()
                if t == track])), 3)
                if any(t == track for (t, _k) in (pdim.get("amt_ref") or {}))
                else None)
             for track in ("hourly", "daily")}
            if pdim.get("ok") else {}),
        "threshold_events": (
            {k: [int(round(float(x))) for x in v]
             for k, v in (pdim.get("events") or {}).items()}
            if pdim.get("ok") else {}),
        "dimension_scale": {"temp": round(float(st), 6),
                            "precip": round(float(sp), 6)},
        "display_gain": cfg.display_gain,
        "envelope_lam": {
            "temp": ([round(float(x), 4) for x in fit_t["lam"]]
                     if fit_t and fit_t.get("ok") else None),
            "precip": ([round(float(x), 4) for x in fit_p["lam"]]
                       if fit_p and fit_p.get("ok") else None),
        },
        "anchor_y_ref": {
            "temp": (round(float(fit_t["Y_ref"]), 6)
                     if fit_t and fit_t.get("ok") else None),
            "precip": (round(float(fit_p["Y_ref"]), 6)
                       if fit_p and fit_p.get("ok") else None),
        },
        "eb_shrink": {
            "prior_score": 50.0,
            "tau2": round(float(tau2), 8),
            "shrink": {m: round(float(shrink[i]), 4)
                       for i, m in enumerate(all_ids)},
        },
        "min_sample": cfg.min_sample,
        "min_rank_blocks": cfg.min_rank_blocks,
        "tie_min_gap": cfg.tie_min_gap,
        "ci_level": cfg.ci_level,
        "bootstrap_runs": cfg.bootstrap_runs if bootstrap else 0,
        "seed": cfg.seed,
        "n_blocks": int(K),
        "design_models": list(design_ids),
        "anchors_semantics": {
            "100": "所有目标案例完美",
            "50": "打平诚实因果参照（温度）/ 气候概率与干参照（降水）",
            "0": "远差于参照（负半轴光滑压缩，无硬地板）",
        },
    }
