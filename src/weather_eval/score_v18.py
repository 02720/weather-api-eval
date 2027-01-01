"""skill-v18：统一信息时刻 + 可加适当损失 + 多向固定效应面板 + 线性/双曲效用发布。

设计目标（第一性原理）：
  * 先定义目标上的逐样本损失，再累加，再作一次效用映射；
  * 温度用绝对误差 MAE（对条件中位数一致；日轨为日最高/最低的平均绝对误差）；
  * 降水用多尺度守恒移位泊松偏差 MS-SPois（对条件均值严格一致，原生支持 0 mm）；
  * 温度、降水分别在“站 × 7 天块 × 时效带”的非平衡面板上估计源效应与格难度，
    源效应与难度分离后，缺失时效不外推、不填值、不设共同窗口门槛；
  * 主榜用覆盖内期望效用（源实际报到的时效带，按冻结的时效价值权重重归一）；
    分时效榜只用实测带；两者都来自同一组 1h/3h/6h 与日尺度损失。
  * 不确定性用按 7 天块/日重加权的完整重拟合 bootstrap 给出（同组乘子跨源、
    跨维、跨榜共享，保留同涨同落结构）。

本模块不读取任何气候态、持续性、集合参照或锚定组；难度常数只由同台源在同一道
题上的损失联合估计，不产生任何预报值，也不参与排名。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .storage import canonical_model
from .timeutil import day_index, iso, minute_index, parse_iso

SCHEME_VERSION = "skill-v18"
TRACKS: tuple[str, ...] = ("hourly", "daily")
MAIN_NAMES: tuple[str, ...] = ("all", "hourly", "daily")

#: 已核实字段级口径问题、在 v18 中不得进入评分的源—要素对。
#: zmtq_v1 /actual 逐小时 precipitation 在归档中 99.69% 为 0/1 编码（非 mm）；
#: 日降水与温度正常，因此只停用其“小时降水”，保留日降水与温度。
DISABLED_HOURLY_PRECIP_MODELS: frozenset[str] = frozenset({"zmtq_v1"})

_HOUR_KEY_SHIFT = 24          # 分钟相对窗口起点的位宽（31 年内安全）
_M_BITS = 64                  # 模型/站位编码容量（当前 34/4，留足余量）
_BAND_BITS = 32               # 时效带 1..32；v18 为 1..16


@dataclass(frozen=True)
class V18Config:
    """冻结参数：价值参数外生固定；技术参数只影响估计与数值稳定。"""

    # ---- 价值 / 目标定义 ----
    main_leads: int = 16
    full_leads: int = 16
    alpha_temp: float = 0.50
    daily_track_weight: float = 1.00
    lead_half_life_days: float = 5.0
    ms_windows: tuple[tuple[int, float], ...] = ((1, 0.50), (3, 0.30), (6, 0.20))
    spois_a_hourly: float = 0.5
    spois_a_daily: float = 5.0
    # 一次性标定后冻结的双曲效用尺度：50 分 = 等效损失等于对应尺度 τ。
    # τ_T 对应 MAE(°C)；τ_P 对应 MS-SPois 偏差单位。取值见 SCORING.md §23。
    tau_temp: float = 5.0
    tau_precip_hourly: float = 0.50
    tau_precip_daily: float = 10.0

    # ---- 面板估计 ----
    shrink_prior_days: float = 14.0  # 稀疏带的证据先验（等效天数），只作稳健正则
    huber_k: float = 4.0             # 仅用于格难度更新，源效应更新严格无 Huber
    fit_max_iter: int = 120
    fit_tol: float = 1e-4
    fit_warmup: int = 6

    # ---- 数据契约 ----
    daily_min_hours: int = 20
    daily_api_mode_min_share: float = 0.80
    lead_max_hours: int = 384

    # ---- 不确定性与发布 ----
    bootstrap_runs: int = 120
    bootstrap_iters: int = 8
    bootstrap_batch: int = 10
    bootstrap_seed: int = 20270101
    ci_level: float = 0.90
    ci_wide_threshold: float = 20.0

    def lead_weights(self) -> np.ndarray:
        n = max(1, int(self.main_leads))
        idx = np.arange(n, dtype=np.float64)
        hl = max(float(self.lead_half_life_days), 1e-9)
        w = np.power(0.5, idx / hl)
        s = float(w.sum())
        return w / s if s > 0 else w

    def track_weights(self) -> tuple[float, float]:
        a = 1.0
        b = max(0.0, float(self.daily_track_weight))
        s = a + b
        return (a / s, b / s) if s > 0 else (0.5, 0.5)


# --------------------------------------------------------------------------- #
# 纯函数：损失核
# --------------------------------------------------------------------------- #
def shifted_poisson_deviance(f: Any, o: Any, a: float) -> Any:
    """位移泊松偏差 ``(o+a)ln((o+a)/(f+a)) - (o-f)``。

    对条件均值严格一致（Bregman 散度），``f=o`` 时严格为 0；原生支持 f=o=0。
    输入负值先截到 0（非物理负降水应在入库清洗，这里只作数值防线）。
    """
    fa = np.maximum(np.asarray(f, dtype=np.float64), 0.0)
    oa = np.maximum(np.asarray(o, dtype=np.float64), 0.0)
    shift = max(float(a), 1e-9)
    out = (oa + shift) * np.log((oa + shift) / (fa + shift)) - (oa - fa)
    # 浮点舍入可让 f==o 出现极小负数；不改变严格适当性，只保证 0 点非负。
    out = np.where(np.abs(fa - oa) <= 1e-15, 0.0, out)
    if np.ndim(out) == 0:
        return float(out)
    return out


def hyperbolic_utility(loss_eq: Any, tau: float) -> Any:
    """双曲效用 ``100/(1 + L_eq/tau)``：100=零误差，50=L_eq=tau，无硬截断。"""
    arr = np.asarray(loss_eq, dtype=np.float64)
    tau = max(float(tau), 1e-12)
    out = 100.0 / (1.0 + np.maximum(arr, 0.0) / tau)
    if np.ndim(out) == 0:
        return float(out)
    return out


# --------------------------------------------------------------------------- #
# 数据抽取：从封存快照与观测直接构造日粒度充分统计量
# --------------------------------------------------------------------------- #
def _to_float_array(vals: Any, n: int) -> np.ndarray:
    """把快照值列转成 float64 数组；None/非数值一律 NaN，绝不折算 0。"""
    out = np.full(n, np.nan, dtype=np.float64)
    if not vals:
        return out
    k = min(n, len(vals))
    try:
        arr = np.asarray(vals[:k], dtype=np.float64)
        out[:k] = arr
    except (TypeError, ValueError):
        for i, v in enumerate(vals[:k]):
            if v is None or isinstance(v, bool):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            out[i] = fv
    out[~np.isfinite(out)] = np.nan
    return out


def _pick_model_block(mapping: Any, model: str) -> Any:
    """在快照 data/daily 映射里按规范系列名取物理键对应块（兼容沿袭旧 id）。"""
    if not isinstance(mapping, dict):
        return None
    if model in mapping:
        return mapping[model]
    for k, v in mapping.items():
        if canonical_model(str(k)) == model:
            return v
    return None


def _ceil_hour_info(fetched_s: Any, issue_s: Any) -> tuple[int | None, bool]:
    """返回 ``(t_info 分钟序号, 是否回退 issue)``。

    物理信息时刻 = 预报已发布（issue）且已被抓取（fetched）之后的第一个整点：
    ``t_info = ceil_hour(max(issue_iso, fetched_at_bj))``。
      * 正常抓取（fetched ≥ issue）：退化为 ceil_hour(fetched_at_bj)；
      * 抓取字段缺失：回退 issue，并打标 fallback；
      * 历史/合成存档中 fetched_at 早于 issue：预报在 issue 之前尚不存在，
        取 issue（总不能把尚不存在的预报当成已可获取）。
    """
    raw_fetched = fetched_s if isinstance(fetched_s, str) and fetched_s.strip() else None
    raw_issue = issue_s if isinstance(issue_s, str) and issue_s.strip() else None
    fallback = raw_fetched is None
    cands = []
    for src in (raw_fetched, raw_issue):
        if src is None:
            continue
        try:
            cands.append(parse_iso(src))
        except (TypeError, ValueError):
            continue
    if not cands:
        return None, fallback
    dt = max(cands)
    hour = dt.replace(minute=0, second=0, microsecond=0)
    if dt.minute or dt.second or dt.microsecond:
        hour += timedelta(hours=1)
    mi = minute_index(iso(hour))
    return (int(mi) if mi is not None else None), fallback


def _day_abs_from_str(day_s: str) -> int | None:
    v = day_index(day_s[:10])
    return int(v) if v is not None else None


def _window_blocks(blocks: Sequence[Mapping[str, Any]], n_days: int,
                   start_day_abs: int) -> tuple[np.ndarray, np.ndarray]:
    block_of_day = np.full(n_days, -1, dtype=np.int16)
    block_days = np.zeros(len(blocks), dtype=np.float64)
    for ki, b in enumerate(blocks):
        s = _day_abs_from_str(str(b.get("start") or ""))
        e = _day_abs_from_str(str(b.get("end") or ""))
        if s is None or e is None or e < s:
            continue
        block_days[ki] = float(e - s + 1)
        for d in range(s, e + 1):
            rel = d - start_day_abs
            if 0 <= rel < n_days:
                block_of_day[rel] = ki
    return block_of_day, block_days


def _build_observation_arrays(
        obs_maps: Mapping[str, Mapping[str, Any]], station_ids: Sequence[str],
        start_min: int, end_min: int, start_day_abs: int, n_days: int,
        daily_min_hours: int) -> dict[str, Any]:
    """按站预计算逐小时/逐日观测数组（观测侧独立聚合，不依赖预报可用性）。"""
    S = len(station_ids)
    # 小时数组覆盖评估窗口并各外扩 6h，供 3h/6h 守恒窗在窗口边缘仍可计算。
    obs_lo_min = start_min - 6 * 60
    obs_hi_min = end_min + 6 * 60
    n_h = max(1, int((obs_hi_min - obs_lo_min) // 60) + 1)
    obs_h_temp = np.full((S, n_h), np.nan, dtype=np.float64)
    obs_h_rain = np.full((S, n_h), np.nan, dtype=np.float64)
    obs_day_nT = np.zeros((S, n_days), dtype=np.int16)
    obs_day_nP = np.zeros((S, n_days), dtype=np.int16)
    obs_day_maxT = np.full((S, n_days), -np.inf, dtype=np.float64)
    obs_day_minT = np.full((S, n_days), np.inf, dtype=np.float64)
    obs_day_sumP = np.zeros((S, n_days), dtype=np.float64)

    for si, sid in enumerate(station_ids):
        raw = obs_maps.get(sid) or {}
        for ts, rec in raw.items():
            if not isinstance(rec, dict):
                continue
            t_s = str(ts)
            mi = minute_index(t_s[:16])
            if mi is None or mi % 60 != 0:
                continue
            tv = rec.get("temp")
            rv = rec.get("rain")
            tv_f = float(tv) if isinstance(tv, (int, float)) and not isinstance(tv, bool) \
                and math.isfinite(float(tv)) else np.nan
            rv_f = float(rv) if isinstance(rv, (int, float)) and not isinstance(rv, bool) \
                and math.isfinite(float(rv)) and float(rv) >= 0 else np.nan
            if obs_lo_min <= mi <= obs_hi_min:
                hi = int((mi - obs_lo_min) // 60)
                if 0 <= hi < n_h:
                    if math.isfinite(tv_f):
                        obs_h_temp[si, hi] = tv_f
                    if math.isfinite(rv_f):
                        obs_h_rain[si, hi] = rv_f
            d_abs = mi // 1440
            rel = int(d_abs) - start_day_abs
            if 0 <= rel < n_days:
                if math.isfinite(tv_f):
                    obs_day_nT[si, rel] += 1
                    if tv_f > obs_day_maxT[si, rel]:
                        obs_day_maxT[si, rel] = tv_f
                    if tv_f < obs_day_minT[si, rel]:
                        obs_day_minT[si, rel] = tv_f
                if math.isfinite(rv_f):
                    obs_day_nP[si, rel] += 1
                    obs_day_sumP[si, rel] += rv_f
    # 观测日有效性：温度与降水各自要求至少 daily_min_hours 个有效小时。
    obs_day_T_ok = obs_day_nT >= int(daily_min_hours)
    obs_day_P_ok = obs_day_nP >= int(daily_min_hours)
    return {
        "h_temp": obs_h_temp, "h_rain": obs_h_rain,
        "day_T_ok": obs_day_T_ok, "day_maxT": obs_day_maxT,
        "day_minT": obs_day_minT,
        "day_P_ok": obs_day_P_ok, "day_sumP": obs_day_sumP,
        "obs_lo_min": obs_lo_min, "obs_hi_min": obs_hi_min,
    }


def _native_daily_mode(
        snapshots: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
        station_ids: Sequence[str], models: Sequence[str],
        min_share: float) -> dict[str, bool]:
    """按源固定日轨口径：原生日块可用快照占比 ≥ 阈值则统一优先用原生日块。"""
    counts = {m: [0, 0] for m in models}
    for sid in station_ids:
        for m in models:
            for snap in snapshots.get((sid, m), ()):
                counts[m][1] += 1
                if _pick_model_block(snap.get("daily"), m):
                    counts[m][0] += 1
    out: dict[str, bool] = {}
    for m in models:
        n_nat, n_all = counts[m]
        out[m] = bool(n_all > 0 and (float(n_nat) / float(n_all)) >= float(min_share))
    return out


def _multiscale_precip_loss(
        mins: np.ndarray, t_info_min: int, fp: np.ndarray, op: np.ndarray,
        sealed_ok: np.ndarray, target_ok: np.ndarray, *,
        a_hour: float, windows: Sequence[tuple[int, float]]) -> np.ndarray:
    """单份快照的 MS-SPois 小时降水损失（1h/3h/6h 守恒平均雨强）。

    只在同一快照、时间严格连续（相邻整点差 60 分钟）且各点均已封存、两侧有限的
    窗口上计算；窗口中心点落在目标评估窗口内时入样。缺测/跨缝绝不填 0。
    """
    n = mins.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    okp = sealed_ok & np.isfinite(fp) & np.isfinite(op) & (fp >= 0.0) & (op >= 0.0)
    if not okp.any():
        return out
    scale_loss: dict[int, np.ndarray] = {}
    for win, _wt in windows:
        w_arr = np.full(n, np.nan, dtype=np.float64)
        if win == 1:
            idx = np.flatnonzero(okp)
            if idx.size:
                w_arr[idx] = shifted_poisson_deviance(fp[idx], op[idx], a_hour)
        elif n >= win:
            step_ok = np.diff(mins) == 60
            starts = okp[:n - win + 1].copy()
            for k in range(1, win):
                starts &= okp[k:n - win + 1 + k]
            for k in range(win - 1):
                starts &= step_ok[k:n - win + 1 + k]
            i0 = np.flatnonzero(starts)
            if i0.size:
                f_avg = np.zeros(i0.size, dtype=np.float64)
                o_avg = np.zeros(i0.size, dtype=np.float64)
                for k in range(win):
                    f_avg += fp[i0 + k]
                    o_avg += op[i0 + k]
                f_avg /= float(win)
                o_avg /= float(win)
                # 与 doc2 一致：窗口起点 i，中心 idx=i+(win-1)//2。
                w_arr[i0 + (win - 1) // 2] = shifted_poisson_deviance(
                    f_avg, o_avg, a_hour)
        scale_loss[int(win)] = w_arr

    wsum = np.zeros(n, dtype=np.float64)
    lsum = np.zeros(n, dtype=np.float64)
    for win, wt in windows:
        s_arr = scale_loss.get(int(win))
        if s_arr is None:
            continue
        good = np.isfinite(s_arr) & okp
        wsum[good] += float(wt)
        lsum[good] += float(wt) * s_arr[good]
    use = okp & target_ok & (wsum > 0.0)
    out[use] = lsum[use] / wsum[use]
    return out


def build_v18_cases(
        obs_maps: Mapping[str, Mapping[str, Any]],
        snapshots: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
        station_ids: Sequence[str], models: Sequence[str],
        start_dt: Any, end_dt: Any,
        blocks: Sequence[Mapping[str, Any]],
        cfg: V18Config | None = None) -> dict[str, Any]:
    """从原始封存快照与观测构造 v18 日粒度充分统计量。

    返回结构（每个 panel 都是等长的日粒度列数组）：
      m, st, blk, band, day, sum_loss, cnt, lead_sum
    其中 ``sum_loss/cnt`` 是同一 (源, 站, 块, 带, 日) 内的目标损失和与有效目标数。
    bootstrap 只需按日乘子对这些行重加权再重聚合，不重扫原始快照。
    """
    cfg = cfg or V18Config()
    station_list = list(station_ids)
    model_list = list(models)
    M = len(model_list)
    K = len(blocks)
    H = max(1, int(cfg.main_leads))
    D = max(1, int(cfg.main_leads))
    max_lead_h = min(int(cfg.lead_max_hours), H * 24)

    start_d = start_dt.date()
    end_d = end_dt.date()
    start_day_abs = int(day_index(start_d.isoformat()) or 0)
    end_day_abs = int(day_index(end_d.isoformat()) or 0)
    n_days = max(1, end_day_abs - start_day_abs + 1)
    block_of_day, block_days = _window_blocks(blocks, n_days, start_day_abs)

    start_min = minute_index(start_dt.strftime("%Y-%m-%dT%H:%M"))
    end_min = minute_index(end_dt.strftime("%Y-%m-%dT%H:%M"))
    if start_min is None or end_min is None:
        raise ValueError("v18 需要分钟分辨率的评估窗口起止时刻")
    start_min = int(start_min)
    end_min = int(end_min)

    obs_arr = _build_observation_arrays(
        obs_maps, station_list, start_min, end_min,
        start_day_abs, n_days, int(cfg.daily_min_hours))
    obs_h_temp = np.asarray(obs_arr["h_temp"], dtype=np.float64)
    obs_h_rain = np.asarray(obs_arr["h_rain"], dtype=np.float64)
    obs_lo_min = int(obs_arr["obs_lo_min"])
    obs_hi_min = int(obs_arr["obs_hi_min"])
    n_obs_h = obs_h_temp.shape[1]
    obs_day_T_ok = np.asarray(obs_arr["day_T_ok"], dtype=bool)
    obs_day_P_ok = np.asarray(obs_arr["day_P_ok"], dtype=bool)
    obs_day_maxT = np.asarray(obs_arr["day_maxT"], dtype=np.float64)
    obs_day_minT = np.asarray(obs_arr["day_minT"], dtype=np.float64)
    obs_day_sumP = np.asarray(obs_arr["day_sumP"], dtype=np.float64)

    native_mode = _native_daily_mode(
        snapshots, station_list, model_list, float(cfg.daily_api_mode_min_share))
    disabled_hourly_p = {model_list.index(m) for m in DISABLED_HOURLY_PRECIP_MODELS
                         if m in model_list}

    # 逐小时目标（先按 (源, 站, 有效分钟, 带) 聚合多份快照的 1/C 平均）。
    h_keys: list[np.ndarray] = []
    h_tl: list[np.ndarray] = []
    h_pl: list[np.ndarray] = []
    h_ld: list[np.ndarray] = []
    # 逐日目标（按 (源, 站, 有效日, 自然日偏移) 聚合多份快照）。
    d_keys: list[int] = []
    d_tl: list[float] = []
    d_pl: list[float] = []

    t_info_fallback_count = 0
    n_snapshots_used = 0
    native_used_count = [0] * M
    daily_target_count = [0] * M

    for si, sid in enumerate(station_list):
        for mi, m in enumerate(model_list):
            snaps = snapshots.get((sid, m), ())
            if not snaps:
                continue
            hourly_disabled_p = mi in disabled_hourly_p
            for snap in snaps:
                times = snap.get("hourly_time") or []
                entry = _pick_model_block(snap.get("data"), m)
                if not times or not isinstance(entry, dict):
                    continue
                n = len(times)
                # 快照时间轴按契约升序：先看首尾再决定是否解析整列，窄窗口
                # （月报/对照窗口）下跳过完全不重叠的历史快照。
                t_first = minute_index(str(times[0])[:16])
                t_last = minute_index(str(times[-1])[:16])
                if (t_first is not None and t_last is not None
                        and (t_last < obs_lo_min or t_first > obs_hi_min)):
                    continue
                raw_mins = [minute_index(str(t)[:16]) for t in times]
                if any(v is None for v in raw_mins):
                    # 非法时间戳不猜测：整份快照的时间轴不可靠时跳过该快照并留元数据。
                    continue
                mins = np.asarray(raw_mins, dtype=np.int64)
                ft = _to_float_array(entry.get("temperature_2m"), n)
                fp = _to_float_array(entry.get("precipitation"), n)

                tinfo_min, is_fallback = _ceil_hour_info(
                    snap.get("fetched_at_bj"), snap.get("issue_iso"))
                if tinfo_min is None:
                    continue
                if is_fallback:
                    t_info_fallback_count += 1
                n_snapshots_used += 1

                lead_h = (mins - tinfo_min) // 60
                sealed_ok = (mins - 60 >= tinfo_min) & (lead_h >= 1) & (lead_h <= max_lead_h)
                target_in_win = (mins >= start_min) & (mins <= end_min)
                target_ok = sealed_ok & target_in_win

                # ---- 逐小时观测查表（向量化） ----
                in_obs = ((mins >= obs_lo_min) & (mins <= obs_hi_min) & (mins % 60 == 0))
                ot = np.full(n, np.nan, dtype=np.float64)
                op = np.full(n, np.nan, dtype=np.float64)
                if in_obs.any():
                    ii = np.flatnonzero(in_obs)
                    hi = np.clip((mins[ii] - obs_lo_min) // 60, 0, n_obs_h - 1)
                    ot[ii] = obs_h_temp[si, hi]
                    op[ii] = obs_h_rain[si, hi]

                # 温度：逐小时 MAE；封存且两侧有限。
                temp_loss = np.abs(ft - ot)
                ok_t = target_ok & np.isfinite(temp_loss)

                # 降水：MS-SPois；zmtq 小时降水口径已证伪，整列置缺测。
                if hourly_disabled_p:
                    rain_loss = np.full(n, np.nan, dtype=np.float64)
                else:
                    rain_loss = _multiscale_precip_loss(
                        mins, tinfo_min, fp, op, sealed_ok, target_ok,
                        a_hour=float(cfg.spois_a_hourly),
                        windows=cfg.ms_windows)

                # 只落一份目标键；同一 (源, 站, 有效分钟, 带) 的多份快照稍后 1/C 平均。
                valid = ok_t | np.isfinite(rain_loss)
                if valid.any():
                    vi = np.flatnonzero(valid)
                    band = ((lead_h[vi] - 1) // 24 + 1).astype(np.int64)
                    rel_min = (mins[vi] - start_min).astype(np.int64)
                    if (rel_min < 0).any() or (rel_min >= (1 << _HOUR_KEY_SHIFT)).any():
                        raise ValueError("评估窗口超出 v18 小时键位宽（>31 年）")
                    model_station = mi * _M_BITS + si
                    keys = (((model_station * _BAND_BITS + (band - 1)) << _HOUR_KEY_SHIFT)
                            | rel_min)
                    h_keys.append(keys)
                    h_tl.append(np.where(ok_t[vi], temp_loss[vi], np.nan).astype(np.float32))
                    h_pl.append(rain_loss[vi].astype(np.float32))
                    h_ld.append(lead_h[vi].astype(np.float32))

                # ---- 逐日目标：原生日块 / 本快照小时独立聚合 ----
                # 温度用 D 00..23（瞬时）；降水沿用项目归档的日键 D 00..23，
                # 与 Open-Meteo 等源自带日产品的日累计口径已实测逐日一致。
                tmask = sealed_ok & np.isfinite(ft)
                pmask = (sealed_ok & np.isfinite(fp) & (fp >= 0.0)) \
                    if not hourly_disabled_p else np.zeros(n, dtype=bool)
                day_abs_all = mins // 1440
                map_t: dict[int, tuple[int, float, float]] = {}
                if tmask.any():
                    dt_days, inv_t = np.unique(day_abs_all[tmask], return_inverse=True)
                    nt = np.bincount(inv_t).astype(np.int64)
                    mx = np.full(dt_days.size, -np.inf, dtype=np.float64)
                    mn = np.full(dt_days.size, np.inf, dtype=np.float64)
                    np.maximum.at(mx, inv_t, ft[tmask])
                    np.minimum.at(mn, inv_t, ft[tmask])
                    map_t = {int(d): (int(nt[i]), float(mx[i]), float(mn[i]))
                             for i, d in enumerate(dt_days)}
                map_p: dict[int, tuple[int, float]] = {}
                if pmask.any():
                    dp_days, inv_p = np.unique(day_abs_all[pmask], return_inverse=True)
                    np_ = np.bincount(inv_p).astype(np.int64)
                    sp_ = np.bincount(inv_p, weights=fp[pmask])
                    map_p = {int(d): (int(np_[i]), float(sp_[i]))
                             for i, d in enumerate(dp_days)}

                native_map: dict[int, tuple[float | None, float | None, float | None]] = {}
                if native_mode[m]:
                    db = _pick_model_block(snap.get("daily"), m)
                    if isinstance(db, dict):
                        dtimes = snap.get("daily_time") or []
                        arr_max = db.get("temp_max") or []
                        arr_min = db.get("temp_min") or []
                        arr_rain = db.get("precipitation") or []
                        for j, ds in enumerate(dtimes):
                            d_abs = _day_abs_from_str(str(ds))
                            if d_abs is None:
                                continue

                            def _nv(arr: Any, idx: int) -> float | None:
                                if idx >= len(arr):
                                    return None
                                v = arr[idx]
                                if v is None or isinstance(v, bool):
                                    return None
                                try:
                                    fv = float(v)
                                except (TypeError, ValueError):
                                    return None
                                return fv if math.isfinite(fv) else None

                            native_map[d_abs] = (
                                _nv(arr_max, j), _nv(arr_min, j), _nv(arr_rain, j))

                if not map_t and not map_p and not native_map:
                    continue
                cand_days = set(map_t) | set(map_p) | set(native_map)
                tinfo_day = int(tinfo_min // 1440)
                for d_abs in sorted(cand_days):
                    lead_day = int(d_abs) - tinfo_day
                    if lead_day < 1 or lead_day > D:
                        continue
                    rel = int(d_abs) - start_day_abs
                    if rel < 0 or rel >= n_days:
                        continue
                    blk = int(block_of_day[rel])
                    if blk < 0:
                        continue

                    # 观测日值独立聚合（与预报缺测解耦）。
                    omax = (float(obs_day_maxT[si, rel])
                            if obs_day_T_ok[si, rel] else np.nan)
                    omin = (float(obs_day_minT[si, rel])
                            if obs_day_T_ok[si, rel] else np.nan)
                    orain = (float(obs_day_sumP[si, rel])
                             if obs_day_P_ok[si, rel] else np.nan)

                    # 预报日值：严格口径固定时优先原生日块，缺字段按小时聚合补位。
                    nat = native_map.get(int(d_abs))
                    nmax = nat[0] if nat is not None else None
                    nmin = nat[1] if nat is not None else None
                    nrain = nat[2] if nat is not None else None
                    used_native = False
                    if nmax is not None and nmin is not None:
                        fmax, fmin = float(nmax), float(nmin)
                        used_native = True
                    elif int(d_abs) in map_t and map_t[int(d_abs)][0] >= int(cfg.daily_min_hours):
                        nt_d, fmax, fmin = map_t[int(d_abs)]
                        fmax, fmin = float(fmax), float(fmin)
                    else:
                        fmax, fmin = np.nan, np.nan
                    if nrain is not None:
                        frain = float(nrain)
                        used_native = True
                    elif int(d_abs) in map_p and map_p[int(d_abs)][0] >= int(cfg.daily_min_hours):
                        frain = float(map_p[int(d_abs)][1])
                    else:
                        frain = np.nan

                    t_loss = (0.5 * (abs(fmax - omax) + abs(fmin - omin))
                              if (math.isfinite(fmax) and math.isfinite(fmin)
                                  and math.isfinite(omax) and math.isfinite(omin))
                              else np.nan)
                    p_loss = (float(shifted_poisson_deviance(
                        frain, orain, float(cfg.spois_a_daily)))
                        if (math.isfinite(frain) and math.isfinite(orain)) else np.nan)
                    if not (math.isfinite(t_loss) or math.isfinite(p_loss)):
                        continue
                    # 目标键：(m, st, lead_day, day_rel)；多份快照同键稍后 1/C 平均。
                    dkey = ((((mi * _M_BITS + si) * _BAND_BITS + (lead_day - 1))
                             * n_days) + rel)
                    d_keys.append(int(dkey))
                    d_tl.append(float(t_loss) if math.isfinite(t_loss) else float("nan"))
                    d_pl.append(float(p_loss) if math.isfinite(p_loss) else float("nan"))
                    daily_target_count[mi] += 1
                    if used_native:
                        native_used_count[mi] += 1

    # ---- 逐小时：1/C 目标平均 -> 日粒度格子 ----
    if h_keys:
        hk = np.concatenate(h_keys)
        ht = np.concatenate(h_tl)
        hp = np.concatenate(h_pl)
        hld = np.concatenate(h_ld)
        del h_keys, h_tl, h_pl, h_ld
        uq, inv, cnt = np.unique(hk, return_inverse=True, return_counts=True)
        del hk
        fin_t = np.isfinite(ht)
        fin_p = np.isfinite(hp)
        sum_t = np.bincount(inv, weights=np.where(fin_t, ht, 0.0), minlength=uq.size)
        num_t = np.bincount(inv, weights=fin_t.astype(np.float64), minlength=uq.size)
        sum_p = np.bincount(inv, weights=np.where(fin_p, hp, 0.0), minlength=uq.size)
        num_p = np.bincount(inv, weights=fin_p.astype(np.float64), minlength=uq.size)
        lead_mean = np.bincount(inv, weights=hld, minlength=uq.size) / np.maximum(cnt, 1)
        del ht, hp, hld, fin_t, fin_p
        mean_t = np.where(num_t > 0, sum_t / np.maximum(num_t, 1.0), np.nan)
        mean_p = np.where(num_p > 0, sum_p / np.maximum(num_p, 1.0), np.nan)

        rel_min = (uq & ((1 << _HOUR_KEY_SHIFT) - 1)).astype(np.int64)
        tmp = uq >> _HOUR_KEY_SHIFT
        band = (tmp % _BAND_BITS) + 1
        tmp //= _BAND_BITS
        st_idx = tmp % _M_BITS
        m_idx = tmp // _M_BITS
        day_rel = (rel_min + start_min) // 1440 - start_day_abs
        ok_day = (day_rel >= 0) & (day_rel < n_days)
        h_blk = np.full(uq.size, -1, dtype=np.int64)
        h_blk[ok_day] = block_of_day[day_rel[ok_day]]
        keep = ok_day & (h_blk >= 0)
        del uq, inv, rel_min, tmp

        def _collapse_day(
                vals: np.ndarray, lead_vals: np.ndarray) -> dict[str, Any]:
            fin = keep & np.isfinite(vals)
            if not fin.any():
                e = np.zeros(0, dtype=np.int64)
                return {"m": e, "st": e, "blk": e, "band": e, "day": e,
                        "sum": np.zeros(0, dtype=np.float64),
                        "cnt": np.zeros(0, dtype=np.float64),
                        "lead_sum": np.zeros(0, dtype=np.float64)}
            mm = m_idx[fin]
            ss = st_idx[fin]
            bb = h_blk[fin]
            bd = band[fin]
            dd = day_rel[fin]
            vv = vals[fin].astype(np.float64)
            ll = lead_vals[fin].astype(np.float64)
            daykey = ((((mm * _M_BITS + ss) * K + bb) * _BAND_BITS
                       + (bd - 1)) * n_days + dd)
            uq2, inv2 = np.unique(daykey, return_inverse=True)
            sum_loss = np.bincount(inv2, weights=vv, minlength=uq2.size)
            cnt2 = np.bincount(inv2, weights=np.ones(vv.size), minlength=uq2.size)
            lead_sum = np.bincount(inv2, weights=ll, minlength=uq2.size)
            # decode uq2
            dr = uq2 % n_days
            t2 = uq2 // n_days
            b2 = (t2 % _BAND_BITS) + 1
            t2 //= _BAND_BITS
            bl2 = t2 % K
            t2 //= K
            s2 = t2 % _M_BITS
            m2 = t2 // _M_BITS
            return {"m": m2.astype(np.int16), "st": s2.astype(np.int8),
                    "blk": bl2.astype(np.int8), "band": b2.astype(np.int8),
                    "day": dr.astype(np.int16),
                    "sum": sum_loss.astype(np.float64),
                    "cnt": cnt2.astype(np.float64),
                    "lead_sum": lead_sum.astype(np.float64)}

        hourly_T = _collapse_day(mean_t, lead_mean)
        hourly_P = _collapse_day(mean_p, lead_mean)
        del mean_t, mean_p, lead_mean, m_idx, st_idx, h_blk, band, day_rel
    else:
        empty: dict[str, Any] = {
            "m": np.zeros(0, np.int16), "st": np.zeros(0, np.int8),
            "blk": np.zeros(0, np.int8), "band": np.zeros(0, np.int8),
            "day": np.zeros(0, np.int16), "sum": np.zeros(0),
            "cnt": np.zeros(0), "lead_sum": np.zeros(0)}
        hourly_T, hourly_P = dict(empty), dict(empty)

    # ---- 逐日：1/C 目标平均 -> 日粒度（目标本身就是日粒度） ----
    if d_keys:
        dk = np.asarray(d_keys, dtype=np.int64)
        dtl = np.asarray(d_tl, dtype=np.float64)
        dpl = np.asarray(d_pl, dtype=np.float64)
        uqd, invd = np.unique(dk, return_inverse=True)
        ft_f = np.isfinite(dtl)
        fp_f = np.isfinite(dpl)
        t_sum = np.bincount(invd, weights=np.where(ft_f, dtl, 0.0), minlength=uqd.size)
        t_cnt = np.bincount(invd, weights=ft_f.astype(np.float64), minlength=uqd.size)
        p_sum = np.bincount(invd, weights=np.where(fp_f, dpl, 0.0), minlength=uqd.size)
        p_cnt = np.bincount(invd, weights=fp_f.astype(np.float64), minlength=uqd.size)
        rel_d = (uqd % n_days).astype(np.int64)
        tmp = uqd // n_days
        band_d = (tmp % _BAND_BITS) + 1
        tmp //= _BAND_BITS
        st_d = tmp % _M_BITS
        m_d = tmp // _M_BITS
        blk_d = np.full(uqd.size, -1, dtype=np.int64)
        ok_r = (rel_d >= 0) & (rel_d < n_days)
        blk_d[ok_r] = block_of_day[rel_d[ok_r]]
        keep_d = (blk_d >= 0)

        def _daily_panel(sum_arr: np.ndarray, cnt_arr: np.ndarray) -> dict[str, np.ndarray]:
            fin = keep_d & (cnt_arr > 0)
            if not fin.any():
                e = np.zeros(0, dtype=np.int64)
                return {"m": e, "st": e, "blk": e, "band": e, "day": e,
                        "sum": np.zeros(0), "cnt": np.zeros(0),
                        "lead_sum": np.zeros(0)}
            loss_mean = sum_arr[fin] / np.maximum(cnt_arr[fin], 1.0)
            return {
                "m": m_d[fin].astype(np.int16), "st": st_d[fin].astype(np.int8),
                "blk": blk_d[fin].astype(np.int8),
                "band": band_d[fin].astype(np.int8),
                "day": rel_d[fin].astype(np.int16),
                "sum": loss_mean.astype(np.float64),
                "cnt": np.ones(int(fin.sum()), dtype=np.float64),
                "lead_sum": np.zeros(int(fin.sum()), dtype=np.float64),
            }

        daily_T = _daily_panel(t_sum, t_cnt)
        daily_P = _daily_panel(p_sum, p_cnt)
    else:
        e = np.zeros(0, dtype=np.int64)
        daily_T = {"m": e, "st": e, "blk": e, "band": e, "day": e,
                   "sum": np.zeros(0), "cnt": np.zeros(0), "lead_sum": np.zeros(0)}
        daily_P = dict(daily_T)

    daily_api_share: dict[str, float | None] = {}
    for i, m in enumerate(model_list):
        tot = daily_target_count[i]
        daily_api_share[m] = (round(float(native_used_count[i]) / float(tot), 4)
                              if tot > 0 else None)

    cases = {
        "models": model_list,
        "stations": station_list,
        "blocks": list(blocks),
        "K": K,
        "H": H,
        "D": D,
        "n_days": n_days,
        "start_min": start_min,
        "start_day_abs": start_day_abs,
        "block_of_day": block_of_day,
        "block_days": block_days,
        "hourly": {"T": hourly_T, "P": hourly_P},
        "daily": {"T": daily_T, "P": daily_P},
        "meta": {
            "scheme": SCHEME_VERSION,
            "t_info": "ceil_hour(max(issue_iso, fetched_at_bj))",
            "t_info_fallback_count": int(t_info_fallback_count),
            "n_snapshots_used": int(n_snapshots_used),
            "daily_source_mode": {m: ("native" if native_mode[m] else "hourly")
                                  for m in model_list},
            "daily_api_share": daily_api_share,
            "disabled_hourly_precip_models": sorted(
                m for m in DISABLED_HOURLY_PRECIP_MODELS if m in model_list),
            "effective_start": start_d.isoformat(),
            "effective_end": end_d.isoformat(),
            "n_days": int(n_days),
        },
    }
    return cases


# --------------------------------------------------------------------------- #
# 面板估计：源效应 a_{m,b} + 格难度 d_{站,块,带}（按带分别拟合）
# --------------------------------------------------------------------------- #
def _empty_effect_result(M: int, H: int, SC: int) -> dict[str, np.ndarray]:
    return {
        "a": np.full((M, H), np.nan, dtype=np.float64),
        "d": np.full((H, SC), np.nan, dtype=np.float64),
        "cell_ok": np.zeros((H, SC), dtype=bool),
        "model_ok": np.zeros((M, H), dtype=bool),
        "Wsum": np.zeros((M, H), dtype=np.float64),
        "WYsum": np.zeros((M, H), dtype=np.float64),
        "beta": np.zeros(1, dtype=np.float64),
    }


def _union_find_component(obs: np.ndarray) -> np.ndarray:
    """返回该带最大连通分量内的模型掩码。obs 形如 (M, SC)。"""
    M, _SC = obs.shape
    parent = list(range(M))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    used = np.zeros(M, dtype=bool)
    cell_models = [np.flatnonzero(obs[:, c]) for c in range(obs.shape[1])]
    for ms in cell_models:
        if ms.size >= 2:
            used[ms] = True
            first = int(ms[0])
            for j in ms[1:]:
                union(first, int(j))
    out = np.zeros(M, dtype=bool)
    if not used.any():
        return out
    groups: dict[int, list[int]] = {}
    for m in np.flatnonzero(used):
        groups.setdefault(find(int(m)), []).append(int(m))
    best = max(groups.values(), key=lambda g: (len(g), sum(int(obs[m].sum()) for m in g)))
    if len(best) >= 2:
        out[best] = True
    return out


def _connectivity_mask(Y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """构造 (M,H,SC) 的活动掩膜：只保留最大源连通分量与有信息的格。

    格有信息的定义不是样本量门槛，而是代数必要条件：格内至少两个源有观测
    （否则源效应与该格难度不可分），且该格至少有一个源产生正损失（全零格
    对相对排序无信息）。
    """
    M, H, SC = W.shape
    mask = np.zeros((M, H, SC), dtype=bool)
    for h in range(H):
        obs = W[:, h, :] > 0.0
        cell_pos = np.zeros(SC, dtype=bool)
        for c in range(SC):
            ms = obs[:, c]
            if int(ms.sum()) >= 2:
                cell_pos[c] = bool((W[ms, h, c] * np.nan_to_num(Y[ms, h, c], nan=0.0)).sum() > 0.0)
        keep_cells = cell_pos & (obs.sum(axis=0) >= 2)
        if not keep_cells.any():
            continue
        comp = _union_find_component(obs & keep_cells[None, :])
        if not comp.any():
            continue
        msk_cells = keep_cells & (obs[comp].sum(axis=0) >= 2)
        if not msk_cells.any():
            continue
        for m in np.flatnonzero(comp):
            mask[m, h, msk_cells] = obs[m, msk_cells]
    return mask


def _cell_matrices_from_panel(
        panel: Mapping[str, np.ndarray], M: int, K: int, H: int, SC: int,
        day_w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """日粒度 panel -> (Y, W, 加权平均 lead_h)，形状均为 (M,H,SC)。"""
    C = H * SC
    Y = np.zeros((M, H, SC), dtype=np.float64)
    W = np.zeros((M, H, SC), dtype=np.float64)
    Lead = np.zeros((M, H, SC), dtype=np.float64)
    if panel["m"].size == 0:
        return Y, W, Lead
    m = panel["m"].astype(np.int64)
    st = panel["st"].astype(np.int64)
    blk = panel["blk"].astype(np.int64)
    band = panel["band"].astype(np.int64)
    day = panel["day"].astype(np.int64)
    if day_w is None:
        w_row = panel["cnt"].astype(np.float64)
        s_row = panel["sum"].astype(np.float64)
        l_row = panel["lead_sum"].astype(np.float64)
    else:
        ww = np.asarray(day_w, dtype=np.float64)[day]
        w_row = panel["cnt"].astype(np.float64) * ww
        s_row = panel["sum"].astype(np.float64) * ww
        l_row = panel["lead_sum"].astype(np.float64) * ww
    c_idx = (band - 1) * SC + st * K + blk
    flat = m * C + c_idx
    Wf = np.bincount(flat, weights=w_row, minlength=M * C).reshape(M, H, SC)
    Lf = np.bincount(flat, weights=s_row, minlength=M * C).reshape(M, H, SC)
    Ld = np.bincount(flat, weights=l_row, minlength=M * C).reshape(M, H, SC)
    pos = Wf > 0.0
    Y[pos] = Lf[pos] / Wf[pos]
    Lead[pos] = Ld[pos] / Wf[pos]
    W[:] = Wf
    return Y, W, Lead


def _center_lead(lead_mean: np.ndarray, W: np.ndarray) -> np.ndarray:
    """把格内平均提前小时中心化并换算为“天”，作为带内连续协变量 x。

    同一格内不同源的抓取节奏可能不同（06/13/20 时次），带内剩余提前量差异是
    可观测混杂。减去格内跨源均值后，常数部分由格难度吸收；x 仅依赖 (源,格)。
    """
    obs = W > 0.0
    if not obs.any():
        return np.zeros_like(lead_mean)
    cnt = np.maximum(obs.sum(axis=0), 1)
    mu = np.where(obs, lead_mean, 0.0).sum(axis=0) / cnt
    return np.where(obs, (lead_mean - mu[None, :, :]) / 24.0, 0.0)


def _fit_group_poisson_point(
        Y: np.ndarray, W: np.ndarray, X: np.ndarray, mask: np.ndarray,
        *, huber_k: float = 4.0, warmup: int = 6, max_iter: int = 120,
        tol: float = 1e-4, estimate_beta: bool = True
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """拟合 E[Y_{m,b,c}] = exp(a_{m,b} + d_{b,c} + beta*x_{m,b,c})。

    采用 Poisson 对数连接拟似然（对非负连续损失也可用，零观测安全）的
    块坐标下降：源效应 `a` 更新严格使用原始权重（不加 Huber，避免不规则
    截断带来的赌徒偏置）；格难度 `d` 更新在热身后用 Huber 残差隔离单格
    故障源。返回 ``(a, d, beta, model_ok, cell_ok, WYsum)``。
    """
    M, H, SC = W.shape
    msk = mask & (W > 0.0) & np.isfinite(Y)
    Wm = np.where(msk, W, 0.0)
    Ym = np.where(msk, np.nan_to_num(Y, nan=0.0), 0.0)
    WYm = Wm * Ym
    model_ok = msk.any(axis=2)
    cell_ok = msk.any(axis=0)
    Wsum_m = Wm.sum(axis=2)
    WYsum_m = WYm.sum(axis=2)
    Wsum_c = Wm.sum(axis=0)
    WYsum_c = WYm.sum(axis=0)

    a = np.zeros((M, H), dtype=np.float64)
    d = np.full((H, SC), -30.0, dtype=np.float64)
    pos_c = cell_ok & (WYsum_c > 0.0) & (Wsum_c > 0.0)
    d[pos_c] = np.log(np.maximum(WYsum_c[pos_c] / Wsum_c[pos_c], 1e-30))
    # 初值：按模型在各带的加权平均损失给出 a 的粗略起点，显著加快收敛。
    with np.errstate(divide="ignore", invalid="ignore"):
        ybar = np.where(Wsum_m > 0, WYsum_m / np.maximum(Wsum_m, 1e-30), np.nan)
    med_y = np.nanmedian(ybar, axis=0)
    med_y = np.where(np.isfinite(med_y) & (med_y > 0), med_y, 1.0)
    a = np.where(model_ok & (ybar > 0),
                 np.log(np.maximum(ybar / np.maximum(med_y[None, :], 1e-30), 1e-30)), 0.0)
    beta = 0.0

    for it in range(max_iter):
        a_old = a.copy()
        d_old = d.copy()
        # 1) 源效应（严格原始权重）
        eta0 = d[None, :, :] + beta * X
        den_a = (Wm * np.exp(np.clip(eta0, -20.0, 20.0))).sum(axis=2)
        a_new = np.zeros((M, H), dtype=np.float64)
        pos_a = model_ok & (WYsum_m > 0.0)
        a_new[pos_a] = np.log(np.maximum(
            WYsum_m[pos_a] / np.maximum(den_a[pos_a], 1e-300), 1e-30))
        # 观测到但损失全为 0 的源：相对损失比下界 -12（数值记号；最终按证据收缩）
        a_new[model_ok & (WYsum_m <= 0.0)] = -12.0
        # 规范：每个带内活跃源的中位数 = 0；d 同步平移保持 μ 不变。
        for h in range(H):
            act = model_ok[:, h] & (WYsum_m[:, h] > 0.0)
            if act.any():
                med = float(np.median(a_new[act, h]))
                a_new[:, h] -= med
                d[h, cell_ok[h]] += med
        a = a_new

        # 2) 格难度（热身后 Huber 隔离异常格）
        if it < int(warmup):
            We = Wm
            WYe = WYm
        else:
            eta = np.clip(a[:, :, None] + d[None, :, :] + beta * X, -20.0, 20.0)
            mu = np.exp(eta)
            r = np.where(msk, Ym / np.maximum(mu, 1e-30) - 1.0, 0.0)
            hw = np.where(np.abs(r) <= float(huber_k), 1.0,
                          float(huber_k) / np.maximum(np.abs(r), 1e-30))
            We = Wm * hw
            WYe = We * Ym
        num_d = WYe.sum(axis=0)
        den_d = (We * np.exp(np.clip(
            a[:, :, None] + beta * X, -20.0, 20.0))).sum(axis=0)
        d_new = np.full((H, SC), -30.0, dtype=np.float64)
        pos_d = cell_ok & (num_d > 0.0) & (den_d > 0.0)
        d_new[pos_d] = np.log(np.maximum(num_d[pos_d] / den_d[pos_d], 1e-30))
        d = d_new

        # 3) 带内提前量协变量（全局一个 β；符号：提前量越大损失越大，β>0）
        if estimate_beta and np.any(X != 0.0) and it >= int(warmup):
            mu = np.exp(np.clip(a[:, :, None] + d[None, :, :] + beta * X, -20.0, 20.0))
            grad = float((Wm * (Ym - mu) * X).sum())
            hess = float((Wm * mu * X * X).sum())
            if hess > 1e-12:
                beta = float(np.clip(beta + np.clip(grad / hess, -0.5, 0.5), -2.0, 2.0))

        if it >= int(warmup) + 4:
            da = float(np.nanmax(np.abs(a - a_old))) if np.any(model_ok) else 0.0
            dd = float(np.nanmax(np.abs((d - d_old)[cell_ok]))) if cell_ok.any() else 0.0
            if da < float(tol) and dd < float(tol) * 10.0:
                break

    # 最终规范：a 的中位数为 0，d 吸收平移。
    for h in range(H):
        act = model_ok[:, h] & (WYsum_m[:, h] > 0.0)
        if act.any():
            med = float(np.median(a[act, h]))
            a[:, h] -= med
            d[h, cell_ok[h]] += med
    a = np.where(model_ok, a, np.nan)
    d = np.where(cell_ok, d, np.nan)
    return a, d, float(beta), model_ok, cell_ok, WYsum_m


def _fit_group_poisson_batch(
        Yb: np.ndarray, Wb: np.ndarray, X: np.ndarray, mask: np.ndarray,
        a0: np.ndarray, d0: np.ndarray, beta0: float,
        *, huber_k: float = 4.0, warmup: int = 2, n_iter: int = 12,
        estimate_beta: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """在 B 个重加权样本上并行拟合同一模型（形状 B×M×H×SC）。"""
    B, M, H, SC = Wb.shape
    msk = mask[None, :, :, :] & (Wb > 0.0) & np.isfinite(Yb)
    Wm = np.where(msk, Wb, 0.0)
    Ym = np.where(msk, np.nan_to_num(Yb, nan=0.0), 0.0)
    WYm = Wm * Ym
    model_ok = msk.any(axis=3)                      # B,M,H
    cell_ok = mask.any(axis=0)                      # H,SC
    WYsum_m = WYm.sum(axis=3)
    a = np.broadcast_to(a0[None, :, :], (B, M, H)).astype(np.float64).copy()
    a = np.where(model_ok & np.isfinite(a), a, 0.0)
    d = np.broadcast_to(d0[None, :, :], (B, H, SC)).astype(np.float64).copy()
    d = np.where(cell_ok[None, :, :], d, -30.0)
    beta = np.full(B, float(beta0), dtype=np.float64)
    has_x = bool(np.any(X != 0.0))

    for it in range(max(int(n_iter), 1)):
        # 源效应更新（原始权重）
        eta0 = d[:, None, :, :] + beta[:, None, None, None] * X[None, :, :, :]
        den_a = (Wm * np.exp(np.clip(eta0, -20.0, 20.0))).sum(axis=3)
        a_new = np.zeros((B, M, H), dtype=np.float64)
        pos_a = model_ok & (WYsum_m > 0.0)
        a_new[pos_a] = np.log(np.maximum(
            WYsum_m[pos_a] / np.maximum(den_a[pos_a], 1e-300), 1e-30))
        a_new[model_ok & (WYsum_m <= 0.0)] = -12.0
        # 每个 (样本, 带) 的中位数规范
        act = model_ok & (WYsum_m > 0.0)
        vals = np.where(act, a_new, np.nan)
        med = np.nanmedian(vals, axis=1)            # B,H
        med = np.nan_to_num(med, nan=0.0)
        a = a_new - med[:, None, :]
        d = d + med[:, :, None]

        # 格难度更新（Huber 残差）
        if it < int(warmup):
            We = Wm
            WYe = WYm
        else:
            eta = np.clip(a[:, :, :, None] + d[:, None, :, :]
                          + beta[:, None, None, None] * X[None, :, :, :],
                          -20.0, 20.0)
            mu = np.exp(eta)
            r = np.where(msk, Ym / np.maximum(mu, 1e-30) - 1.0, 0.0)
            hw = np.where(np.abs(r) <= float(huber_k), 1.0,
                          float(huber_k) / np.maximum(np.abs(r), 1e-30))
            We = Wm * hw
            WYe = We * Ym
        num_d = WYe.sum(axis=1)                     # B,H,SC
        den_d = (We * np.exp(np.clip(
            a[:, :, :, None] + beta[:, None, None, None] * X[None, :, :, :],
            -20.0, 20.0))).sum(axis=1)
        d_new = np.full((B, H, SC), -30.0, dtype=np.float64)
        pos_d = cell_ok[None, :, :] & (num_d > 0.0) & (den_d > 0.0)
        d_new[pos_d] = np.log(np.maximum(num_d[pos_d] / den_d[pos_d], 1e-30))
        d = d_new
        if estimate_beta and has_x and it >= int(warmup) and (it % 2 == 0):
            mu_b = np.exp(np.clip(
                a[:, :, :, None] + d[:, None, :, :]
                + beta[:, None, None, None] * X[None, :, :, :], -20.0, 20.0))
            grad_b = (Wm * (Ym - mu_b) * X[None, :, :, :]).sum(axis=(1, 2, 3))
            hess_b = (Wm * mu_b * (X[None, :, :, :] ** 2)).sum(axis=(1, 2, 3))
            step = np.where(hess_b > 1e-12, grad_b / np.maximum(hess_b, 1e-12), 0.0)
            beta = np.clip(beta + np.clip(step, -0.5, 0.5), -2.0, 2.0)

    # 最终规范
    act = model_ok & (WYsum_m > 0.0)
    vals = np.where(act, a, np.nan)
    med = np.nan_to_num(np.nanmedian(vals, axis=1), nan=0.0)
    a = a - med[:, None, :]
    d = d + med[:, :, None]
    a = np.where(model_ok, a, np.nan)
    d = np.where(cell_ok[None, :, :], d, np.nan)
    Wsum = Wm.sum(axis=3)
    WYsum = WYm.sum(axis=3)
    return a, d, Wsum, WYsum


def _reference_losses(d: np.ndarray, cell_ok: np.ndarray) -> np.ndarray:
    """每个时效带的典型参考损失 L_ref[b] = mean_c exp(d_{b,c})（中位源在标准格）。"""
    H = d.shape[0]
    out = np.full(H, np.nan, dtype=np.float64)
    for h in range(H):
        cs = np.flatnonzero(cell_ok[h])
        if cs.size:
            vals = np.exp(np.clip(d[h, cs], -30.0, 20.0))
            vals = vals[np.isfinite(vals)]
            if vals.size:
                out[h] = float(vals.mean())
    return out


def _relative_effects(
        a: np.ndarray, Wsum: np.ndarray, WYsum: np.ndarray, model_ok: np.ndarray,
        track: str, cfg: V18Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """源效应 -> 相对损失比 r（中位源=1）+ 收缩因子 + 原始相对损失比。

    先按证据量（等效天数）把稀疏带向 ``r=1`` 温和收缩，再把比值的极端值限制在
    ``[e^-4, e^4]``。观测损失全为 0 且证据 ≥1 周时，直接记 r=0（零误差）。
    """
    units_per_day = 24.0 if track == "hourly" else 1.0
    days = np.asarray(Wsum, dtype=np.float64) / units_per_day
    prior = max(float(cfg.shrink_prior_days), 0.0)
    shrink = (days / (days + prior)) if prior > 0.0 else np.ones_like(days)
    a_clip = np.clip(np.asarray(a, dtype=np.float64), -3.0, 3.0)
    a_eff = np.clip(a_clip * shrink, -3.0, 3.0)
    ay = np.exp(a_eff)
    perfect = model_ok & (np.asarray(WYsum, dtype=np.float64) <= 0.0)
    ay = np.where(perfect, 0.0, ay)
    # raw 用于透明度披露：不收缩、但同样限制极端比值并标记零损失。
    a_raw_clip = np.clip(np.asarray(a, dtype=np.float64), -12.0, 8.0)
    r_raw = np.exp(a_raw_clip)
    r_raw = np.where(perfect, 0.0, r_raw)
    ok = model_ok & np.isfinite(ay)
    return np.where(ok, ay, np.nan), np.where(ok, shrink, np.nan), \
        np.where(ok, r_raw, np.nan)


def _band_and_main_losses(
        a: np.ndarray, d: np.ndarray, Wsum: np.ndarray, WYsum: np.ndarray,
        model_ok: np.ndarray, cell_ok: np.ndarray, track: str, cfg: V18Config
) -> dict[str, np.ndarray]:
    """由一组拟合结果生成带级与主榜的等效损失（物理单位）。"""
    r, shrink, r_raw = _relative_effects(a, Wsum, WYsum, model_ok, track, cfg)
    lref = _reference_losses(d, cell_ok)                     # H
    lw = cfg.lead_weights()[:lref.size]
    if lw.size < lref.size:
        lw = np.pad(lw, (0, lref.size - lw.size), mode="constant")
    ok_ref = np.isfinite(lref) & (lref > 0.0)
    lref_std = (float(np.sum(lw[ok_ref] * lref[ok_ref]) / np.sum(lw[ok_ref]))
                if ok_ref.any() else np.nan)
    # 覆盖内期望：源只在它实际报到的带上取加权平均；权重为冻结的时效价值权重。
    w_cover = np.where(model_ok, lw[None, :], 0.0)
    cov = w_cover.sum(axis=1) / max(float(lw.sum()), 1e-12)
    w_norm = np.where(w_cover.sum(axis=1, keepdims=True) > 0,
                      w_cover / np.maximum(w_cover.sum(axis=1, keepdims=True), 1e-12),
                      0.0)
    r_main = np.nansum(np.where(np.isfinite(r), w_norm * r, 0.0), axis=1)
    has_main = np.isfinite(r).any(axis=1)
    r_main = np.where(has_main, r_main, np.nan)
    r_raw_main = np.nansum(np.where(np.isfinite(r_raw), w_norm * r_raw, 0.0), axis=1)
    r_raw_main = np.where(has_main, r_raw_main, np.nan)
    with np.errstate(all="ignore"):
        shrink_med = np.array([
            float(np.median(shrink[i][np.isfinite(shrink[i])]))
            if np.isfinite(shrink[i]).any() else np.nan
            for i in range(shrink.shape[0])], dtype=np.float64)
    return {
        "r": r, "r_raw": r_raw, "r_main": r_main, "r_raw_main": r_raw_main,
        "shrink": shrink, "shrink_med": shrink_med,
        "lref": lref, "lref_std": np.asarray(lref_std, dtype=np.float64),
        "L_band": np.where(np.isfinite(r), r * lref[None, :], np.nan),
        "L_main": r_main * lref_std,
        "coverage": cov,
        "lead_mask": model_ok,
    }


def _scores_from_dimensions(
        dim: Mapping[str, Mapping[str, np.ndarray]], cfg: V18Config,
        *, alpha: float | None = None,
        daily_track_weight: float | None = None
) -> dict[str, Any]:
    """把四组（轨 × 维）等效损失投影成 51 张榜的综合/维度分。

    输入每个条目是 dict：``L_main`` 形如 (...,M) 或 ``L_band`` 形如 (...,M,H)；
    输出 board -> {"score","temp_score","precip_score","temp_band",...}。
    """
    a = float(cfg.alpha_temp if alpha is None else alpha)
    if daily_track_weight is None:
        wh, wd = cfg.track_weights()
    else:
        b = max(0.0, float(daily_track_weight))
        wh, wd = 1.0 / (1.0 + b), b / (1.0 + b)

    def _u(x: np.ndarray, tau: float) -> np.ndarray:
        return 100.0 / (1.0 + np.maximum(x, 0.0) / max(float(tau), 1e-12))

    def _both(x: np.ndarray, y: np.ndarray, fn) -> np.ndarray:
        return np.where(np.isfinite(x) & np.isfinite(y), fn(x, y), np.nan)

    # 维度分（0..100）
    t_h_main = _u(dim["hourly_T"]["L_main"], cfg.tau_temp)
    t_d_main = _u(dim["daily_T"]["L_main"], cfg.tau_temp)
    p_h_main = _u(dim["hourly_P"]["L_main"], cfg.tau_precip_hourly)
    p_d_main = _u(dim["daily_P"]["L_main"], cfg.tau_precip_daily)

    t_h_band = _u(dim["hourly_T"]["L_band"], cfg.tau_temp)
    t_d_band = _u(dim["daily_T"]["L_band"], cfg.tau_temp)
    p_h_band = _u(dim["hourly_P"]["L_band"], cfg.tau_precip_hourly)
    p_d_band = _u(dim["daily_P"]["L_band"], cfg.tau_precip_daily)

    # 维度综合：缺任一维 → None（单维分不冒充综合分）
    q_h_main = _both(t_h_main, p_h_main, lambda x, y: a * x + (1.0 - a) * y)
    q_d_main = _both(t_d_main, p_d_main, lambda x, y: a * x + (1.0 - a) * y)
    t_all_main = _both(t_h_main, t_d_main, lambda x, y: wh * x + wd * y)
    p_all_main = _both(p_h_main, p_d_main, lambda x, y: wh * x + wd * y)
    q_all_main = _both(q_h_main, q_d_main, lambda x, y: wh * x + wd * y)

    # 48 张分时效榜：每个带只取实测，不外推、不填值。
    q_h_band = _both(t_h_band, p_h_band, lambda x, y: a * x + (1.0 - a) * y)
    q_d_band = _both(t_d_band, p_d_band, lambda x, y: a * x + (1.0 - a) * y)
    t_all_band = _both(t_h_band, t_d_band, lambda x, y: wh * x + wd * y)
    p_all_band = _both(p_h_band, p_d_band, lambda x, y: wh * x + wd * y)
    q_all_band = _both(q_h_band, q_d_band, lambda x, y: wh * x + wd * y)

    return {
        "all": {"score": q_all_main, "temp_score": t_all_main,
                "precip_score": p_all_main,
                "temp_band": t_all_band, "precip_band": p_all_band},
        "hourly": {"score": q_h_main, "temp_score": t_h_main,
                   "precip_score": p_h_main,
                   "temp_band": t_all_band, "precip_band": p_all_band},
        "daily": {"score": q_d_main, "temp_score": t_d_main,
                  "precip_score": p_d_main,
                  "temp_band": t_d_band, "precip_band": p_d_band},
        "lead": {
            "hourly": {"score": q_h_band, "temp": t_h_band, "precip": p_h_band},
            "daily": {"score": q_d_band, "temp": t_d_band, "precip": p_d_band},
            "all": {"score": q_all_band, "temp": t_all_band, "precip": p_all_band},
        },
        "track_weights": (wh, wd),
    }


# --------------------------------------------------------------------------- #
# 不确定性与发布
# --------------------------------------------------------------------------- #
def _reference_losses_batch(d: np.ndarray, cell_ok: np.ndarray) -> np.ndarray:
    """批量版：d 形如 (B,H,SC) -> L_ref 形如 (B,H)。"""
    B, H, SC = d.shape
    out = np.full((B, H), np.nan, dtype=np.float64)
    for h in range(H):
        cs = np.flatnonzero(cell_ok[h])
        if not cs.size:
            continue
        vals = np.exp(np.clip(d[:, h, cs], -30.0, 20.0))
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out[:, h] = vals.reshape(B, cs.size).mean(axis=1)
    return out


def _relative_effects_batch(
        a: np.ndarray, Wsum: np.ndarray, WYsum: np.ndarray,
        model_ok: np.ndarray, track: str, cfg: V18Config) -> np.ndarray:
    """批量版 `_relative_effects`：返回相对损失比 r，形如 (B,M,H)。"""
    units_per_day = 24.0 if track == "hourly" else 1.0
    days = np.asarray(Wsum, dtype=np.float64) / units_per_day
    prior = max(float(cfg.shrink_prior_days), 0.0)
    shrink = (days / (days + prior)) if prior > 0.0 else np.ones_like(days)
    a_clip = np.clip(np.asarray(a, dtype=np.float64), -3.0, 3.0)
    a_eff = np.clip(a_clip * shrink, -3.0, 3.0)
    r = np.exp(a_eff)
    mok_b = model_ok if model_ok.ndim == 3 else model_ok[None, :, :]
    perfect = mok_b & (np.asarray(WYsum, dtype=np.float64) <= 0.0)
    r = np.where(perfect, 0.0, r)
    ok = mok_b & np.isfinite(r)
    return np.where(ok, r, np.nan)


def _panel_flat(panel: Mapping[str, np.ndarray], M: int, K: int, H: int,
                SC: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """预计算日粒度 panel 的扁平格下标/日下标/权重/损失和（bootstrap 复用）。"""
    if panel["m"].size == 0:
        z1 = np.zeros(0, dtype=np.int64)
        z2 = np.zeros(0, dtype=np.float64)
        return z1, z1, z2, z2
    C = H * SC
    m = panel["m"].astype(np.int64)
    st = panel["st"].astype(np.int64)
    blk = panel["blk"].astype(np.int64)
    band = panel["band"].astype(np.int64)
    day = panel["day"].astype(np.int64)
    c_idx = (band - 1) * SC + st * K + blk
    flat = m * C + c_idx
    cnt = panel["cnt"].astype(np.float64)
    sloss = panel["sum"].astype(np.float64)
    return flat, day, cnt, sloss


def _bootstrap_cell_matrices(
        panel: Mapping[str, np.ndarray], day_mult: np.ndarray,
        M: int, K: int, H: int, SC: int,
        cached: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """把一批日乘子作用到日粒度 panel，返回 (Yb, Wb) 形如 (B,M,H,SC)。"""
    Bb = day_mult.shape[0]
    C = H * SC
    Yb = np.zeros((Bb, M, H, SC), dtype=np.float64)
    Wb = np.zeros((Bb, M, H, SC), dtype=np.float64)
    if panel["m"].size == 0 or Bb == 0:
        return Yb, Wb
    if cached is None:
        flat, day, cnt, sloss = _panel_flat(panel, M, K, H, SC)
    else:
        flat, day, cnt, sloss = cached
    for bi in range(Bb):
        ww = day_mult[bi, day]
        wrow = cnt * ww
        lrow = sloss * ww
        w = np.bincount(flat, weights=wrow, minlength=M * C).reshape(M, H, SC)
        loss_sum = np.bincount(flat, weights=lrow, minlength=M * C).reshape(M, H, SC)
        pos = w > 0.0
        yy = np.zeros_like(w)
        yy[pos] = loss_sum[pos] / w[pos]
        Wb[bi] = w
        Yb[bi] = yy
    return Yb, Wb


def _holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni 调整（保持原顺序）。"""
    n = int(pvals.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(pvals)
    adj = np.empty(n, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (n - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def _tier_label(k: int) -> str:
    k = max(0, int(k))
    if k < 26:
        return chr(ord("A") + k)
    return chr(ord("A") + (k // 26) - 1) + chr(ord("A") + (k % 26))


def _empty_row_v18() -> dict[str, Any]:
    return {
        "score": None, "temp_score": None, "precip_score": None,
        "temp_skill": None, "precip_skill": None,
        "qualified": False, "rank_eligible": False, "comparable": False,
        "extrap_share": 0.0, "d_daily_api_share": None,
        "rk": None, "tier": None, "tied": False,
        "ci90": None, "rank_lo": None, "rank_hi": None,
        "champion_pct": None, "top1_pct": None, "top5_pct": None, "top10_pct": None,
        "sig_vs_top": None, "p_vs_top": None, "p_adj_vs_top": None,
        "pairwise": {}, "l_star": None, "gap_to_perfect": None,
        "is_top": False, "composite_basis": "none",
        "temp_basis": "no_evidence", "precip_basis": "no_evidence",
        "coverage": 0.0, "coverage_temp": 0.0, "coverage_precip": 0.0,
        "w_miss": 1.0,
        "n_blocks": 0, "tenure_blocks": 0, "first_block": None,
        "horizon_days": 0, "lead_days": 0,
        "lead_temp_days": 0, "lead_rain_days": 0,
        "n_temp_targets": 0, "n_precip_targets": 0,
        "ci_width": None, "ci_degenerate": True,
        "ci_degenerate_reason": None, "ci_wide": False,
        "ci_wide_threshold": 20.0, "ci_unstable": False,
        "bootstrap_center_delta": None, "low_blocks": False,
        "risk_flags": [], "evidence_note": "", "evidence_short": "",
        "raw_score": None, "shrink_factor": None,
        "ss_occ": None, "ss_amt": None,
        "precip_occurrence_skill": None, "precip_amount_skill": None,
        "precip_timing_skill": None, "precip_strict_skill": None,
        "precip_multi_skill": None, "precip_timing_gain": None,
        "temp_halves": None,
        "temp_equiv_mae": None, "precip_equiv_loss": None,
        "temp_equiv_mae_hourly": None, "temp_equiv_mae_daily": None,
        "precip_equiv_loss_hourly": None, "precip_equiv_loss_daily": None,
        "n_better_sig": None, "n_worse_sig": None, "mdd_vs_top": None,
    }


def _paired_one_sided_p(gap: float, diff_boot: np.ndarray) -> tuple[float, float, float]:
    """配对差单侧 p 值（H1: 前者优于后者）。

    以 bootstrap 配对差的样本标准差作为 SE、正态尾概率给出 p 值。为什么不用
    经验分位 p=(1+#{d≤0})/(B+1)：当 B=120、Holm 校正族 m≥32 时，经验 p 的
    离散下界 1/161≈0.0062 乘 32 后恒 >0.05，任何真实差异都会被判“不显著”。
    正态尾近似保留 bootstrap 对相关结构的估计，又不受离散下界锁死。
    """
    d = np.asarray(diff_boot, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size < 2:
        return 0.5, float("nan"), float("nan")
    se = float(np.std(d, ddof=1))
    p_emp = (1.0 + float(np.sum(d <= 0.0))) / (d.size + 1.0)
    if se <= 1e-12:
        p_norm = 0.0 if gap > 1e-12 else 0.5
    else:
        p_norm = 0.5 * math.erfc((float(gap) / se) / math.sqrt(2.0))
    return max(0.0, min(1.0, p_norm)), se, p_emp


def _publish_board_v18(
        point: np.ndarray, boot: np.ndarray | None, models: Sequence[str],
        cfg: V18Config, *, rankable: np.ndarray | None = None
) -> dict[str, dict[str, Any]]:
    """单张榜的发布：严格竞赛名次、配对 90% 区间、Holm 检验、传递闭包档位。

    ``rankable`` 为 False 的源（例如与主连通分量无共同题目的孤立源）：
    仍发布其绝对分与 bootstrap 区间，但 ``rk/tier`` 为 None、``qualified=False``，
    并在 ``evidence_note`` 写明“证据不可比”。绝不悄悄丢弃数据，也不给它虚假名次。
    """
    M = len(models)
    rows: dict[str, dict[str, Any]] = {m: _empty_row_v18() for m in models}
    p = np.asarray(point, dtype=np.float64).reshape(M)
    valid = np.isfinite(p)
    if not valid.any():
        return rows
    if rankable is None:
        elig = valid.copy()
    else:
        elig = valid & np.asarray(rankable, dtype=bool).reshape(M)
    p_r = np.round(p, 2)

    # 每个有效源先有绝对分与区间（即使不可比，也如实给绝对分）
    has_boot = (boot is not None and boot.ndim == 2 and boot.shape[1] == M
                and boot.shape[0] >= 10)
    B = int(boot.shape[0]) if (has_boot and boot is not None) else 0
    boot_mat = (np.asarray(boot, dtype=np.float64)
                if (has_boot and boot is not None) else np.zeros((0, M)))
    lo_q = 100.0 * (1.0 - float(cfg.ci_level)) / 2.0
    hi_q = 100.0 * (1.0 + float(cfg.ci_level)) / 2.0
    alpha_one = (1.0 - float(cfg.ci_level)) / 2.0

    for i in np.flatnonzero(valid):
        r = rows[models[i]]
        qv = float(p_r[i])
        r["score"] = qv
        r["gap_to_perfect"] = round(100.0 - qv, 2)
        r["qualified"] = bool(elig[i])
        r["rank_eligible"] = bool(elig[i])
        r["comparable"] = bool(elig[i])
        if not elig[i]:
            r["evidence_short"] = "证据不可比"
            r["evidence_note"] = "与主要参评源缺少共同题目（不在同一连通分量）；发布绝对分，但不赋名次"
        else:
            r["evidence_short"] = "合格"
            r["evidence_note"] = "合格"
        if not has_boot:
            r["ci_degenerate"] = True
            r["ci_degenerate_reason"] = "bootstrap 未运行"
            continue
        vals = boot_mat[:, i]
        vals = vals[np.isfinite(vals)]
        if vals.size >= 10:
            lo, hi = np.percentile(vals, [lo_q, hi_q])
            lo = min(float(lo), qv)
            hi = max(float(hi), qv)
            r["ci90"] = [round(lo, 2), round(hi, 2)]
            r["l_star"] = round(lo, 2)
            r["ci_width"] = round(hi - lo, 2)
            r["ci_wide"] = bool((hi - lo) > float(cfg.ci_wide_threshold))
            r["ci_degenerate"] = bool((hi - lo) <= 1e-9)
            if r["ci_degenerate"]:
                r["ci_degenerate_reason"] = "重抽样区间退化"
            bmean = float(vals.mean())
            r["bootstrap_center_delta"] = round(bmean - float(p[i]), 2)
            r["ci_unstable"] = bool(abs(bmean - float(p[i])) > 2.0)
        else:
            r["ci_degenerate"] = True
            r["ci_degenerate_reason"] = "有效重抽样不足"

    if not elig.any():
        return rows

    rk = np.full(M, np.nan, dtype=np.float64)
    for i in np.flatnonzero(elig):
        rk[i] = 1.0 + float(np.sum(elig & (p_r > p_r[i] + 1e-9)))
    order = [int(i) for i in np.argsort(-np.where(elig, p_r, -np.inf), kind="stable")
             if elig[int(i)]]
    n = len(order)

    # bootstrap 名次分布（只在可比集合内排名）
    rank_mat = np.full((B, M), np.nan, dtype=np.float64)
    if has_boot:
        for b in range(B):
            finite = elig & np.isfinite(boot_mat[b])
            if not finite.any():
                continue
            vals_b = boot_mat[b]
            pos = np.full(M, np.nan, dtype=np.float64)
            for i in np.flatnonzero(finite):
                pos[i] = 1.0 + float(np.sum(vals_b[finite] > vals_b[i] + 1e-12))
            rank_mat[b] = pos
    for i in order:
        r = rows[models[i]]
        r["rk"] = int(rk[i])
        if has_boot:
            rv = rank_mat[:, i]
            rv = rv[np.isfinite(rv)]
            if rv.size >= 10:
                rlo = int(math.floor(float(np.percentile(rv, lo_q))))
                rhi = int(math.ceil(float(np.percentile(rv, hi_q))))
                rlo = min(rlo, int(rk[i]))
                rhi = max(rhi, int(rk[i]))
                r["rank_lo"] = rlo
                r["rank_hi"] = rhi
            r["champion_pct"] = round(100.0 * float(np.mean(rank_mat[:, i] == 1.0)), 1)
            r["top1_pct"] = r["champion_pct"]
            r["top5_pct"] = round(100.0 * float(np.mean(rank_mat[:, i] <= 5.0)), 1)
            r["top10_pct"] = round(100.0 * float(np.mean(rank_mat[:, i] <= 10.0)), 1)

    # 与榜首的配对差 + Holm
    leader = order[0]
    pvals: list[tuple[int, float]] = []
    for i in order[1:]:
        if not has_boot:
            break
        d = boot_mat[:, leader] - boot_mat[:, i]
        d = d[np.isfinite(d)]
        if d.size < 10:
            continue
        gap = float(p[leader] - p[i])
        lo, hi = np.percentile(d, [lo_q, hi_q])
        p1, se_d, p_emp = _paired_one_sided_p(gap, d)
        rows[models[i]]["p_vs_top"] = round(float(p1), 4)
        rows[models[i]]["pairwise"] = {
            "vs_top_gap": round(gap, 2),
            "diff_ci90": [round(float(lo), 2), round(float(hi), 2)],
            "p_one_sided_normal": round(float(p1), 4),
            "p_one_sided_empirical": round(float(p_emp), 4),
        }
        rows[models[i]]["mdd_vs_top"] = round(
            1.6448536269514722 * se_d if np.isfinite(se_d) else 0.0, 2)
        pvals.append((i, p1))
    if pvals:
        adj = _holm_adjust(np.asarray([x[1] for x in pvals], dtype=np.float64))
        for (i, _), pa in zip(pvals, adj):
            rows[models[i]]["p_adj_vs_top"] = round(float(pa), 4)
            rows[models[i]]["sig_vs_top"] = bool(float(pa) < alpha_one)
    rows[models[leader]]["sig_vs_top"] = False
    rows[models[leader]]["p_vs_top"] = None
    rows[models[leader]]["p_adj_vs_top"] = None
    rows[models[leader]]["mdd_vs_top"] = 0.0
    rows[models[leader]]["pairwise"] = {"vs_top_gap": 0.0}

    # 显著优于 / 劣于该源的源数（每个源对内 Holm 控制）
    for i in order:
        if not has_boot:
            break
        ps: list[float] = []
        signs: list[int] = []
        for j in order:
            if j == i:
                continue
            d = boot_mat[:, j] - boot_mat[:, i]
            d = d[np.isfinite(d)]
            if d.size < 10:
                ps.append(1.0)
            else:
                gap_ji = float(p[j] - p[i])
                p_ji, _se, _pemp = _paired_one_sided_p(gap_ji, d)
                ps.append(p_ji)
            signs.append(1 if p[j] > p[i] else (-1 if p[j] < p[i] else 0))
        if ps:
            adj = _holm_adjust(np.asarray(ps, dtype=np.float64))
            rows[models[i]]["n_better_sig"] = int(sum(
                1 for pa, sg in zip(adj, signs) if float(pa) < alpha_one and sg > 0))
            rows[models[i]]["n_worse_sig"] = int(sum(
                1 for pa, sg in zip(adj, signs) if float(pa) < alpha_one and sg < 0))

    # 传递闭包档位：同档内任意两源配对 90% 区间都跨 0。
    if has_boot:
        tier_of: list[str | None] = [None] * M
        cur = 0
        ti = 0
        while cur < n:
            end = cur + 1
            while end < n:
                ok = True
                cand = order[end]
                for k in range(cur, end):
                    other = order[k]
                    d = boot_mat[:, other] - boot_mat[:, cand]
                    d = d[np.isfinite(d)]
                    if d.size < 10:
                        ok = False
                        break
                    lo, hi = np.percentile(d, [lo_q, hi_q])
                    if lo > 0.0 or hi < 0.0:
                        ok = False
                        break
                if not ok:
                    break
                end += 1
            lab = _tier_label(ti)
            for p_i in range(cur, end):
                tier_of[order[p_i]] = lab
            cur = end
            ti += 1
        for i in order:
            rows[models[i]]["tier"] = tier_of[i]
            rows[models[i]]["tied"] = bool(
                sum(1 for j in order if tier_of[j] == tier_of[i]) > 1)
    else:
        for idx, i in enumerate(order):
            rows[models[i]]["tier"] = _tier_label(idx)
    rows[models[leader]]["is_top"] = True
    return rows


# --------------------------------------------------------------------------- #
# 主入口：点估计 + 两阶段块/日贝叶斯 bootstrap + 51 榜发布
# --------------------------------------------------------------------------- #
def _panel_meta(
        panel: Mapping[str, np.ndarray], M: int, K: int, H: int,
        n_days: int) -> dict[str, np.ndarray]:
    """从日粒度 panel 提取逐源的覆盖/块数/首块/最大带（用于发布行披露）。"""
    out: dict[str, np.ndarray] = {
        "blocks": np.zeros((M, H), dtype=np.int16),   # 每 (源,带) 的块数
        "max_band": np.zeros(M, dtype=np.int16),
        "first_block": np.full(M, K, dtype=np.int16),
        "n_targets": np.zeros((M, H), dtype=np.int64),
        "n_days_seen": np.zeros((M, H), dtype=np.int32),
        "n_distinct_blocks": np.zeros(M, dtype=np.int16),
    }
    if panel["m"].size == 0:
        return out
    m = panel["m"].astype(np.int64)
    blk = panel["blk"].astype(np.int64)
    band = panel["band"].astype(np.int64)
    day = panel["day"].astype(np.int64)
    for mi in np.unique(m):
        sel = m == mi
        b = blk[sel]
        bd = band[sel]
        dy = day[sel]
        for h in np.unique(bd):
            hi = int(h) - 1
            if hi < 0 or hi >= H:
                continue
            s2 = bd == h
            bl = np.unique(b[s2])
            out["blocks"][mi, hi] = int(bl.size)
            out["n_days_seen"][mi, hi] = int(np.unique(dy[s2]).size)
            out["n_targets"][mi, hi] = int(s2.sum())
            if bl.size:
                out["first_block"][mi] = min(out["first_block"][mi], int(bl.min()))
        if b.size:
            out["n_distinct_blocks"][mi] = int(np.unique(b).size)
        if bd.size:
            out["max_band"][mi] = int(bd.max())
    out["first_block"][out["first_block"] >= K] = -1
    return out


def _row_metadata(
        meta_t: Mapping[str, np.ndarray] | None,
        meta_p: Mapping[str, np.ndarray] | None,
        i: int, K: int) -> dict[str, Any]:
    """合成某一行（单维或综合）的覆盖/块披露。"""
    def _merge_bool(key: str, require_both: bool) -> np.ndarray:
        a = meta_t[key][i] if meta_t is not None else None
        b = meta_p[key][i] if meta_p is not None else None
        if a is None:
            return np.asarray(b)
        if b is None:
            return np.asarray(a)
        if require_both:
            return np.minimum(a, b)
        return np.maximum(a, b)
    fb = _merge_bool("first_block", True) if meta_t is not None and meta_p is not None \
        else (meta_t["first_block"][i] if meta_t is not None
              else (meta_p["first_block"][i] if meta_p is not None else -1))
    if meta_t is not None and meta_p is not None:
        nb = int(min(meta_t["n_distinct_blocks"][i],
                     meta_p["n_distinct_blocks"][i]))
    elif meta_t is not None:
        nb = int(meta_t["n_distinct_blocks"][i])
    elif meta_p is not None:
        nb = int(meta_p["n_distinct_blocks"][i])
    else:
        nb = 0
    # 首块取两者中更晚者（两者共同开始处），以“已覆盖”而非“曾出现”为准。
    if meta_t is not None and meta_p is not None:
        fbt, fbp = int(meta_t["first_block"][i]), int(meta_p["first_block"][i])
        if fbt < 0 or fbp < 0:
            fb = -1
        else:
            fb = max(fbt, fbp)
    lt = int(meta_t["max_band"][i]) if meta_t is not None else 0
    lp = int(meta_p["max_band"][i]) if meta_p is not None else 0
    return {
        "horizon_days": min(lt, lp) if (lt > 0 and lp > 0) else 0,
        "lead_temp_days": lt,
        "lead_rain_days": lp,
        "first_block": int(fb) if int(fb) >= 0 else None,
        "n_blocks": nb,
        "tenure_blocks": nb,
    }


def _band_row_meta(
        meta_t: Mapping[str, np.ndarray] | None,
        meta_p: Mapping[str, np.ndarray] | None,
        i: int, band_idx: int, K: int) -> dict[str, Any]:
    """分时效榜行的覆盖披露：该带上有数据的块数 / 总块数。"""
    nb = 0
    if meta_t is not None:
        nb = int(meta_t["blocks"][i, band_idx])
    if meta_p is not None:
        bp = int(meta_p["blocks"][i, band_idx])
        nb = min(nb, bp) if meta_t is not None else bp
    first_b = min(
        [int(m["first_block"][i]) for m in (meta_t, meta_p)
         if m is not None and int(m["first_block"][i]) >= 0] or [-1])
    return {
        "horizon_days": int(band_idx) + 1 if nb > 0 else 0,
        "lead_days": int(band_idx) + 1,
        "lead_temp_days": int(band_idx) + 1 if (meta_t is not None
                                                and int(meta_t["blocks"][i, band_idx]) > 0) else 0,
        "lead_rain_days": int(band_idx) + 1 if (meta_p is not None
                                                and int(meta_p["blocks"][i, band_idx]) > 0) else 0,
        "n_blocks": nb,
        "tenure_blocks": nb,
        "coverage": round(float(nb) / float(max(1, K)), 4),
        "first_block": first_b if first_b >= 0 else None,
        "n_temp_targets": int(meta_t["n_targets"][i, band_idx]) if meta_t is not None else 0,
        "n_precip_targets": int(meta_p["n_targets"][i, band_idx]) if meta_p is not None else 0,
    }


def _fit_one_panel(
        panel: Mapping[str, np.ndarray], track: str, M: int, K: int, H: int,
        SC: int, cfg: V18Config
) -> dict[str, Any]:
    Y, W, Lead = _cell_matrices_from_panel(panel, M, K, H, SC)
    mask = _connectivity_mask(Y, W)
    if track == "hourly":
        X = _center_lead(Lead, W)
    else:
        X = np.zeros_like(Lead)
    a, d, beta, mok, cok, WYsum = _fit_group_poisson_point(
        Y, W, X, mask, huber_k=cfg.huber_k, warmup=cfg.fit_warmup,
        max_iter=cfg.fit_max_iter, tol=cfg.fit_tol,
        estimate_beta=(track == "hourly"))
    Wsum = np.where(mask, W, 0.0).sum(axis=2)
    losses = _band_and_main_losses(
        a, d, Wsum, WYsum, mok, cok, track, cfg)

    # 既观测到、但不属于最大连通分量的源（含“全池只有 1 家”这种退化情况）：
    # 面板相对效应不可识别，但它的绝对物理损失仍可直接计算。仍发布 0–100
    # 绝对分，只是标记 comparable=False、不赋名次，绝不悄悄把数据丢掉。
    present_band = (W > 0.0).any(axis=2)                 # (M,H)
    connected = mask.any(axis=(1, 2))
    present_model = present_band.any(axis=1)
    isolated = present_model & ~connected
    if isolated.any():
        wsum_direct = W.sum(axis=2)
        lsum_direct = (W * np.nan_to_num(Y, nan=0.0)).sum(axis=2)
        direct_band = np.where(wsum_direct > 0.0,
                               lsum_direct / np.maximum(wsum_direct, 1e-30), np.nan)
        lw = cfg.lead_weights()[:H]
        if lw.size < H:
            lw = np.pad(lw, (0, H - lw.size), mode="constant")
        if lw.sum() > 0:
            lw = lw / lw.sum()
        cover_mask = present_band & np.isfinite(direct_band)
        wcover = np.where(cover_mask, lw[None, :], 0.0)
        wnorm = wcover / np.maximum(wcover.sum(axis=1, keepdims=True), 1e-12)
        direct_main = np.nansum(np.where(np.isfinite(direct_band), wnorm * direct_band, 0.0),
                                axis=1)
        cov_direct = wcover.sum(axis=1)
        for i in np.flatnonzero(isolated):
            losses["L_band"][i] = np.where(present_band[i], direct_band[i], np.nan)
            losses["L_main"][i] = (direct_main[i] if cover_mask[i].any() else np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                rr = direct_band[i] / np.where(np.isfinite(losses["lref"]),
                                               losses["lref"], np.nan)
            losses["r"][i] = np.where(np.isfinite(rr), rr, np.nan)
            losses["r_raw"][i] = losses["r"][i]
            losses["r_main"][i] = (losses["L_main"][i] / losses["lref_std"]
                                   if np.isfinite(losses["lref_std"])
                                   and losses["lref_std"] > 0 else np.nan)
            losses["r_raw_main"][i] = losses["r_main"][i]
            losses["coverage"][i] = float(cov_direct[i])
            losses["shrink"][i] = np.where(present_band[i], 1.0, np.nan)
            losses["shrink_med"][i] = 1.0 if present_model[i] else np.nan
    return {
        "Y": Y, "W": W, "X": X, "mask": mask,
        "a": a, "d": d, "beta": beta, "model_ok": mok, "cell_ok": cok,
        "WYsum": WYsum, "Wsum": Wsum, "loss": losses,
        "present_band": present_band, "isolated": isolated,
        "connected": connected,
        "panel_flat": _panel_flat(panel, M, K, H, SC),
    }


def _bootstrap_dimension_losses(
        fit: Mapping[str, Any], panel: Mapping[str, np.ndarray],
        day_mult: np.ndarray, M: int, K: int, H: int, SC: int,
        track: str, cfg: V18Config
) -> tuple[np.ndarray, np.ndarray]:
    """给定一批日乘子，返回 (L_main_b, L_band_b) 形如 (B,M) 与 (B,M,H)。"""
    B = int(day_mult.shape[0])
    mask = np.asarray(fit["mask"], dtype=bool)
    X = np.asarray(fit["X"], dtype=np.float64)
    a0 = np.nan_to_num(np.asarray(fit["a"], dtype=np.float64), nan=0.0)
    d0 = np.nan_to_num(np.asarray(fit["d"], dtype=np.float64), nan=-30.0)
    cok = np.asarray(fit["cell_ok"], dtype=bool)
    mok = np.asarray(fit["model_ok"], dtype=bool)
    # 只用点估计下已连通的格子构造格中心参考；掩膜外权重置 0。
    Yb_full, Wb_full = _bootstrap_cell_matrices(
        panel, day_mult, M, K, H, SC, cached=fit.get("panel_flat"))
    Wbf = Wb_full.sum(axis=3)
    Lbf = (Wb_full * Yb_full).sum(axis=3)
    direct_band_b = np.where(Wbf > 0.0, Lbf / np.maximum(Wbf, 1e-30), np.nan)
    Wb = np.where(mask[None, :, :, :], Wb_full, 0.0)
    Yb = np.where(mask[None, :, :, :], np.nan_to_num(Yb_full, nan=0.0), 0.0)
    del Yb_full, Wb_full
    a_b, d_b, Wsum_b, WYsum_b = _fit_group_poisson_batch(
        Yb, Wb, X, mask, a0, d0, float(fit["beta"]),
        huber_k=cfg.huber_k, warmup=2, n_iter=cfg.bootstrap_iters,
        estimate_beta=(track == "hourly"))
    del Yb, Wb
    lref_b = _reference_losses_batch(d_b, cok)          # (B,H)
    # 源覆盖掩膜（正乘子下与点估计相同）
    mok_b = np.broadcast_to(mok[None, :, :], (B, M, H))
    r_b = _relative_effects_batch(a_b, Wsum_b, WYsum_b, mok_b, track, cfg)
    lw = cfg.lead_weights()[:H]
    if lw.size < H:
        lw = np.pad(lw, (0, H - lw.size), mode="constant")
    if lw.sum() > 0:
        lw = lw / lw.sum()
    fin_ref = np.isfinite(lref_b) & (lref_b > 0.0)
    wref = fin_ref * lw[None, :]
    lref_std_b = np.where(wref.sum(axis=1) > 0,
                          np.nansum(lref_b * wref, axis=1)
                          / np.maximum(wref.sum(axis=1), 1e-12), 0.0)
    w_cover = np.where(mok_b & np.isfinite(r_b), lw[None, None, :], 0.0)
    w_norm = w_cover / np.maximum(w_cover.sum(axis=2, keepdims=True), 1e-12)
    r_main_b = np.nansum(np.where(np.isfinite(r_b), w_norm * r_b, 0.0), axis=2)
    has_main = np.isfinite(r_b).any(axis=2)
    L_main_b = np.where(has_main, r_main_b * lref_std_b[:, None], np.nan)
    L_band_b = np.where(np.isfinite(r_b), r_b * lref_b[:, None, :], np.nan)

    # 非连通/孤立源：用其自身逐日粒度的绝对损失直接 bootstrap。
    isolated = np.asarray(fit.get("isolated", np.zeros(M, dtype=bool)), dtype=bool)
    if isolated.any():
        cov_mask = np.asarray(fit["present_band"], dtype=bool) & np.isfinite(direct_band_b[0])
        wcover = np.where(cov_mask, lw[None, :], 0.0)
        wnorm = wcover / np.maximum(wcover.sum(axis=1, keepdims=True), 1e-12)
        dm = np.nansum(np.where(np.isfinite(direct_band_b), wnorm[None, :, :] * direct_band_b, 0.0),
                       axis=2)
        has_d = (cov_mask[None, :, :] & np.isfinite(direct_band_b)).any(axis=2)
        L_main_b = np.array(L_main_b, copy=True)
        L_band_b = np.array(L_band_b, copy=True)
        L_main_b[:, isolated] = np.where(has_d, dm, np.nan)[:, isolated]
        L_band_b[:, isolated, :] = direct_band_b[:, isolated, :]
    return L_main_b, L_band_b


def _publish_board_dict(
        point: np.ndarray, boot: np.ndarray | None, models: Sequence[str],
        cfg: V18Config, *, meta_t: Mapping[str, np.ndarray] | None = None,
        meta_p: Mapping[str, np.ndarray] | None = None,
        board_kind: str = "main", band_idx: int = 0, K: int = 1,
        daily_api_share: Mapping[str, float | None] | None = None,
        coverage_t: np.ndarray | None = None,
        coverage_p: np.ndarray | None = None,
        track: str = "all",
        rankable: np.ndarray | None = None) -> dict[str, dict[str, Any]]:
    """发布单张榜：基础统计量 + 覆盖/时间范围 + 诊断披露。"""
    rows = _publish_board_v18(point, boot, models, cfg, rankable=rankable)
    for i, m in enumerate(models):
        r = rows[m]
        if board_kind == "main":
            md = _row_metadata(meta_t, meta_p, i, K)
            r.update(md)
            cov = float(coverage_t[i]) if coverage_t is not None else 0.0
            covp = float(coverage_p[i]) if coverage_p is not None else 0.0
            if not (math.isfinite(cov) and cov > 0):
                cov = 0.0
            if not (math.isfinite(covp) and covp > 0):
                covp = 0.0
            r["coverage"] = round(min(cov, covp), 4)
            r["coverage_temp"] = round(cov, 4)
            r["coverage_precip"] = round(covp, 4)
            r["w_miss"] = round(1.0 - min(cov, covp), 4)
            r["n_temp_targets"] = int(meta_t["max_band"][i]) if meta_t is not None else 0
            r["n_precip_targets"] = int(meta_p["max_band"][i]) if meta_p is not None else 0
        else:
            md = _band_row_meta(meta_t, meta_p, i, band_idx, K)
            r.update(md)
            r["w_miss"] = round(1.0 - float(r.get("coverage") or 0.0), 4)
        if daily_api_share is not None and track != "hourly":
            r["d_daily_api_share"] = daily_api_share.get(m)
        else:
            r["d_daily_api_share"] = None
    return rows


def score_panel_v18(
        obs_maps: Mapping[str, Mapping[str, Any]],
        snapshots: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
        station_ids: Sequence[str], models: Sequence[str],
        start_dt: Any, end_dt: Any,
        blocks: Sequence[Mapping[str, Any]],
        cfg: V18Config | None = None,
        *, bootstrap: bool = True,
        bootstrap_runs: int | None = None) -> dict[str, Any]:
    """skill-v18 全部 51 张榜 + score_trend + 配对块/日 bootstrap。

    返回结构与 `score_v17.score_panel` 对齐（boards/lead_boards/trend/meta/
    point_scores/bootstrap），供 evaluate 的统一覆盖层使用。
    """
    cfg = cfg or V18Config()
    model_list = list(models)
    station_list = list(station_ids)
    if not model_list:
        raise ValueError("models 不能为空")
    M = len(model_list)
    K = len(list(blocks))
    H = max(1, min(int(cfg.main_leads), int(cfg.full_leads)))
    S = len(station_list)
    SC = S * K
    blocks_list = list(blocks)

    if K == 0:
        raise ValueError("v18 需要至少一个 7 天块")

    cases = build_v18_cases(
        obs_maps, snapshots, station_list, model_list,
        start_dt, end_dt, blocks_list, cfg)
    n_days = int(cases["n_days"])
    block_of_day = np.asarray(cases["block_of_day"], dtype=np.int64)

    fit_map: dict[str, dict[str, Any]] = {}
    for track in TRACKS:
        for dim in ("T", "P"):
            key = f"{track}_{dim}"
            fit_map[key] = _fit_one_panel(
                cases[track][dim], track, M, K, H, SC, cfg)

    conn = {k: np.asarray(v["connected"], dtype=bool) for k, v in fit_map.items()}
    conn_band = {k: np.asarray(v["mask"], dtype=bool).any(axis=2)
                 for k, v in fit_map.items()}  # (M,H)

    def _rankable_main(track: str) -> np.ndarray:
        if track == "hourly":
            return conn["hourly_T"] & conn["hourly_P"]
        if track == "daily":
            return conn["daily_T"] & conn["daily_P"]
        return (conn["hourly_T"] & conn["hourly_P"]
                & conn["daily_T"] & conn["daily_P"])

    def _rankable_band(track: str, h: int) -> np.ndarray:
        if track == "hourly":
            return conn_band["hourly_T"][:, h] & conn_band["hourly_P"][:, h]
        if track == "daily":
            return conn_band["daily_T"][:, h] & conn_band["daily_P"][:, h]
        return (conn_band["hourly_T"][:, h] & conn_band["hourly_P"][:, h]
                & conn_band["daily_T"][:, h] & conn_band["daily_P"][:, h])

    # 点估计：四个维度 -> 51 张榜的分数
    point_dim = {
        k: {"L_main": v["loss"]["L_main"], "L_band": v["loss"]["L_band"]}
        for k, v in fit_map.items()
    }
    point_scores_all = _scores_from_dimensions(point_dim, cfg)

    # 原始（未收缩）分数：用于透明度披露 raw_score
    raw_dim = {}
    for k, v in fit_map.items():
        loss = v["loss"]
        lw = cfg.lead_weights()[:H]
        if lw.size < H:
            lw = np.pad(lw, (0, H - lw.size), mode="constant")
        lw = lw / max(float(lw.sum()), 1e-12)
        # 主榜：原始相对损失比 × 参考损失
        # lref_std 在 loss 中，需要按带覆盖加权；L_main 已是使用收缩 r 的值。
        # 取原始 r_raw 与同尺度 lref 组合；未收缩时只用已覆盖带。
        lref = loss["lref"]
        r_raw_main = loss["r_raw_main"]
        # 参考损失标准：与主榜相同（有限带按 lw 归一）
        okr = np.isfinite(lref) & (lref > 0)
        lref_std = (float(np.sum(lw[okr] * lref[okr]) / np.sum(lw[okr]))
                    if okr.any() else np.nan)
        raw_dim[k] = {
            "L_main": np.where(np.isfinite(r_raw_main), r_raw_main * lref_std, np.nan),
            "L_band": loss["r_raw"] * lref[None, :],
        }
    raw_scores_all = _scores_from_dimensions(raw_dim, cfg)

    # ---- Bootstrap：块/日两级贝叶斯权重（所有源、所有维度、所有榜共享） ----
    B = 0
    if bootstrap:
        B = int(cfg.bootstrap_runs if bootstrap_runs is None else bootstrap_runs)
        B = max(0, B)
    boot_scores: dict[str, np.ndarray] = {}
    if B > 0:
        rng = np.random.default_rng(int(cfg.bootstrap_seed))
        block_w = rng.exponential(1.0, size=(B, K))
        day_u = rng.exponential(1.0, size=(B, n_days))
        day_mult = np.zeros((B, n_days), dtype=np.float64)
        good = block_of_day >= 0
        day_mult[:, good] = block_w[:, block_of_day[good]] * day_u[:, good]
        # 掉到极小的日权重保护（Exp(1) 抽样可能接近 0；不置零以保连通）
        day_mult = np.maximum(day_mult, 1e-12)

        # 按批计算，避免同时在内存中持有 B×(M,H,SC) 大数组。
        batch = max(1, int(cfg.bootstrap_batch))
        boot_L_main = {k: np.full((B, M), np.nan, dtype=np.float64) for k in fit_map}
        boot_L_band = {k: np.full((B, M, H), np.nan, dtype=np.float64) for k in fit_map}
        for start in range(0, B, batch):
            stop = min(B, start + batch)
            dm = day_mult[start:stop]
            for track in TRACKS:
                for dim in ("T", "P"):
                    key = f"{track}_{dim}"
                    lm, lb = _bootstrap_dimension_losses(
                        fit_map[key], cases[track][dim], dm,
                        M, K, H, SC, track, cfg)
                    boot_L_main[key][start:stop] = lm
                    boot_L_band[key][start:stop] = lb
        boot_dim = {}
        for key in fit_map:
            boot_dim[key] = {
                "L_main": boot_L_main[key],
                "L_band": boot_L_band[key],
            }
        del boot_L_main, boot_L_band, day_mult
        b_scores = _scores_from_dimensions(boot_dim, cfg)
        # 展平每个榜的 bootstrap 分数矩阵
        for name in MAIN_NAMES:
            boot_scores[name] = np.asarray(b_scores[name]["score"], dtype=np.float64)
        for trk in ("hourly", "daily", "all"):
            for h in range(H):
                boot_scores[f"{trk}:{h + 1}d"] = np.asarray(
                    b_scores["lead"][trk]["score"][:, :, h], dtype=np.float64)

    # ---- 覆盖/块元数据 ----
    meta_track = {
        "hourly_T": _panel_meta(cases["hourly"]["T"], M, K, H, n_days),
        "hourly_P": _panel_meta(cases["hourly"]["P"], M, K, H, n_days),
        "daily_T": _panel_meta(cases["daily"]["T"], M, K, H, n_days),
        "daily_P": _panel_meta(cases["daily"]["P"], M, K, H, n_days),
    }
    cov_t_h = fit_map["hourly_T"]["loss"]["coverage"]
    cov_p_h = fit_map["hourly_P"]["loss"]["coverage"]
    cov_t_d = fit_map["daily_T"]["loss"]["coverage"]
    cov_p_d = fit_map["daily_P"]["loss"]["coverage"]
    wh, wd = cfg.track_weights()
    cov_t_all = wh * cov_t_h + wd * cov_t_d
    cov_p_all = wh * cov_p_h + wd * cov_p_d

    daily_api_share = cases["meta"].get("daily_api_share") or {}
    boards: dict[str, dict[str, dict[str, Any]]] = {}
    lead_boards: dict[str, dict[str, dict[str, Any]]] = {}

    for name in MAIN_NAMES:
        rows = _publish_board_dict(
            point_scores_all[name]["score"],
            boot_scores.get(name) if B > 0 else None,
            model_list, cfg, board_kind="main",
            meta_t=meta_track["hourly_T" if name != "daily" else "daily_T"],
            meta_p=meta_track["hourly_P" if name == "hourly"
                               else ("daily_P" if name == "daily" else "daily_P")],
            K=K, daily_api_share=daily_api_share,
            coverage_t=(cov_t_h if name == "hourly" else
                        cov_t_d if name == "daily" else cov_t_all),
            coverage_p=(cov_p_h if name == "hourly" else
                        cov_p_d if name == "daily" else cov_p_all),
            track=name, rankable=_rankable_main(name))
        # 主榜 n_blocks 用两轨并集统计较复杂；至少把 all 的覆盖与首块讲清。
        if name == "all":
            for i, m in enumerate(model_list):
                fbs = [x for x in (meta_track["hourly_T"]["first_block"][i],
                                   meta_track["daily_T"]["first_block"][i])
                       if int(x) >= 0]
                rows[m]["first_block"] = int(min(fbs)) if fbs else None
                rows[m]["n_blocks"] = int(max(
                    meta_track["hourly_T"]["n_distinct_blocks"][i],
                    meta_track["daily_T"]["n_distinct_blocks"][i]))
                rows[m]["tenure_blocks"] = rows[m]["n_blocks"]
        boards[name] = rows

    # 分时效榜：同一内核的逐带实测分，不外推
    for trk in ("hourly", "daily", "all"):
        for h in range(H):
            key = f"{trk}:{h + 1}d"
            pt_score = point_scores_all["lead"][trk]["score"][:, h]
            bt = boot_scores.get(key) if B > 0 else None
            if trk == "hourly":
                mt, mp = meta_track["hourly_T"], meta_track["hourly_P"]
            elif trk == "daily":
                mt, mp = meta_track["daily_T"], meta_track["daily_P"]
            else:
                mt, mp = meta_track["hourly_T"], meta_track["daily_P"]
            rows = _publish_board_dict(
                pt_score, bt, model_list, cfg, board_kind="band",
                meta_t=mt, meta_p=mp, band_idx=h, K=K,
                daily_api_share=daily_api_share, track=trk,
                rankable=_rankable_band(trk, h))
            # 维度分/诊断字段
            for i, m in enumerate(model_list):
                r = rows[m]
                t_val = (point_scores_all["lead"][trk]["temp"][i, h]
                         if trk != "all" else point_scores_all["lead"]["all"]["temp"][i, h])
                p_val = (point_scores_all["lead"][trk]["precip"][i, h]
                         if trk != "all" else point_scores_all["lead"]["all"]["precip"][i, h])
                r["temp_score"] = (round(float(t_val), 2)
                                   if np.isfinite(t_val) else None)
                r["precip_score"] = (round(float(p_val), 2)
                                     if np.isfinite(p_val) else None)
                r["temp_skill"] = r["temp_score"]
                r["precip_skill"] = r["precip_score"]
                if r["score"] is not None and r["temp_score"] is not None \
                        and r["precip_score"] is not None:
                    r["composite_basis"] = "both"
                    r["temp_basis"] = "measured"
                    r["precip_basis"] = "measured"
                elif r["temp_score"] is not None:
                    r["composite_basis"] = "temp_only"
                    r["temp_basis"] = "measured"
                    r["precip_basis"] = "no_evidence"
                elif r["precip_score"] is not None:
                    r["composite_basis"] = "precip_only"
                    r["temp_basis"] = "no_evidence"
                    r["precip_basis"] = "measured"
                if r["score"] is None:
                    if r["composite_basis"] == "temp_only":
                        r["evidence_short"] = "缺降水维"
                        r["evidence_note"] = "该带温度维可评但降水维缺测；综合分缺一维即缺"
                    elif r["composite_basis"] == "precip_only":
                        r["evidence_short"] = "缺温度维"
                        r["evidence_note"] = "该带降水维可评但温度维缺测；综合分缺一维即缺"
                    elif r["composite_basis"] == "none":
                        r["evidence_short"] = "无可用数据"
                        r["evidence_note"] = "该源在该时效带没有可评目标"
            lead_boards[key] = rows

    # 主榜的行内维度分（点估计，未四舍五入）
    for name in MAIN_NAMES:
        for i, m in enumerate(model_list):
            r = boards[name][m]
            tv = point_scores_all[name]["temp_score"][i]
            pv = point_scores_all[name]["precip_score"][i]
            r["temp_score"] = round(float(tv), 2) if np.isfinite(tv) else None
            r["precip_score"] = round(float(pv), 2) if np.isfinite(pv) else None
            r["temp_skill"] = r["temp_score"]
            r["precip_skill"] = r["precip_score"]
            if np.isfinite(tv) and np.isfinite(pv):
                r["composite_basis"] = "both"
                r["temp_basis"] = "measured"
                r["precip_basis"] = "measured"
            elif np.isfinite(tv):
                r["composite_basis"] = "temp_only"
                r["temp_basis"] = "measured"
                r["precip_basis"] = "no_evidence"
            elif np.isfinite(pv):
                r["composite_basis"] = "precip_only"
                r["temp_basis"] = "no_evidence"
                r["precip_basis"] = "measured"
            if r["score"] is None:
                if r["composite_basis"] == "temp_only":
                    r["evidence_short"] = "缺降水维"
                    r["evidence_note"] = "温度维可评但降水维缺测（或该源小时降水口径被停用）；综合分缺一维即缺"
                elif r["composite_basis"] == "precip_only":
                    r["evidence_short"] = "缺温度维"
                    r["evidence_note"] = "降水维可评但温度维缺测；综合分缺一维即缺"
                elif r["composite_basis"] == "none":
                    r["evidence_short"] = "无可用数据"
                    r["evidence_note"] = "该源在评估窗口内没有可评目标"
            # 原始（未收缩）综合分与收缩因子、等效损失
            rv_raw = raw_scores_all[name]["score"][i]
            r["raw_score"] = round(float(rv_raw), 2) if np.isfinite(rv_raw) else None
            # 等效物理损失：温度单位 °C（小时/日同量纲，all 可按轨道权重合成）；
            # 降水小时 SPois 与日 SPois 量纲不同（a=0.5 mm/h vs 5 mm/d），
            # all 榜不合成单一“等效损失”，而是分轨披露。
            l_t_h = float(fit_map["hourly_T"]["loss"]["L_main"][i])
            l_t_d = float(fit_map["daily_T"]["loss"]["L_main"][i])
            l_p_h = float(fit_map["hourly_P"]["loss"]["L_main"][i])
            l_p_d = float(fit_map["daily_P"]["loss"]["L_main"][i])
            r["temp_equiv_mae_hourly"] = round(l_t_h, 4) if np.isfinite(l_t_h) else None
            r["temp_equiv_mae_daily"] = round(l_t_d, 4) if np.isfinite(l_t_d) else None
            r["precip_equiv_loss_hourly"] = round(l_p_h, 4) if np.isfinite(l_p_h) else None
            r["precip_equiv_loss_daily"] = round(l_p_d, 4) if np.isfinite(l_p_d) else None
            if name == "hourly":
                l_t, l_p = l_t_h, l_p_h
            elif name == "daily":
                l_t, l_p = l_t_d, l_p_d
            else:
                l_t = (wh * l_t_h + wd * l_t_d) if (np.isfinite(l_t_h) and np.isfinite(l_t_d)) else np.nan
                l_p = np.nan
            r["temp_equiv_mae"] = round(float(l_t), 4) if np.isfinite(l_t) else None
            r["precip_equiv_loss"] = round(float(l_p), 4) if np.isfinite(l_p) else None
    for name in MAIN_NAMES:
        for i, m in enumerate(model_list):
            r = boards[name][m]
            sh = fit_map["hourly_T" if name != "daily" else "daily_T"]["loss"]["shrink_med"][i]
            r["shrink_factor"] = round(float(sh), 4) if np.isfinite(sh) else None

    # score_trend 直接读取分时效榜同一字段（逐位一致）
    trend: dict[str, Any] = {}
    for trk in ("all", "hourly", "daily"):
        dims: dict[str, dict[str, dict[str, float | None]]] = {
            "overall": {}, "temp": {}, "precip": {}}
        for m in model_list:
            d_o: dict[str, float | None] = {}
            d_t: dict[str, float | None] = {}
            d_p: dict[str, float | None] = {}
            for h in range(H):
                row = lead_boards[f"{trk}:{h + 1}d"][m]
                bk = f"{h + 1}d"
                d_o[bk] = row["score"]
                d_t[bk] = row["temp_score"]
                d_p[bk] = row["precip_score"]
            dims["overall"][m] = d_o
            dims["temp"][m] = d_t
            dims["precip"][m] = d_p
        trend[trk] = dims

    # 维度方差份额审计：实际公布分的跨源离散度
    fin = np.isfinite(point_scores_all["all"]["temp_score"]) \
        & np.isfinite(point_scores_all["all"]["precip_score"])
    dim_share: dict[str, Any]
    if fin.sum() >= 2:
        st = float(np.std(point_scores_all["all"]["temp_score"][fin]))
        sp = float(np.std(point_scores_all["all"]["precip_score"][fin]))
        share_t = st / (st + sp) if st + sp > 1e-12 else 0.5
        dim_share = {"temp_share": round(share_t, 4),
                     "precip_share": round(1.0 - share_t, 4),
                     "temp_sd": round(st, 3), "precip_sd": round(sp, 3)}
    else:
        dim_share = {"temp_share": None, "precip_share": None}

    alpha_sens: list[dict[str, Any]] = []
    for a_val in (0.3, 0.5, 0.7):
        sm: dict[str, float | None] = {}
        t_main = point_scores_all["all"]["temp_score"]
        p_main = point_scores_all["all"]["precip_score"]
        for i, m in enumerate(model_list):
            if np.isfinite(t_main[i]) and np.isfinite(p_main[i]):
                sm[m] = round(float(a_val * t_main[i] + (1.0 - a_val) * p_main[i]), 4)
            else:
                sm[m] = None
        alpha_sens.append({"alpha": a_val, "scores": sm})

    meta: dict[str, Any] = {
        "scheme": SCHEME_VERSION,
        "reference_free": True,
        "no_climate_baseline": True,
        "no_free_baseline": True,
        "alpha": float(cfg.alpha_temp),
        "daily_track_weight": float(cfg.daily_track_weight),
        "track_weights": {"hourly": wh, "daily": wd},
        "main_leads": H,
        "lead_half_life_days": float(cfg.lead_half_life_days),
        "main_lead_weights": [round(float(x), 6) for x in cfg.lead_weights()],
        "ms_windows": [[int(w), float(wt)] for w, wt in cfg.ms_windows],
        "spois_a_hourly": float(cfg.spois_a_hourly),
        "spois_a_daily": float(cfg.spois_a_daily),
        "tau_temp": float(cfg.tau_temp),
        "tau_precip_hourly": float(cfg.tau_precip_hourly),
        "tau_precip_daily": float(cfg.tau_precip_daily),
        "shrink_prior_days": float(cfg.shrink_prior_days),
        "huber_k": float(cfg.huber_k),
        "bootstrap_runs": int(B),
        "bootstrap_seed": int(cfg.bootstrap_seed),
        "bootstrap_unit": "7d block Exp(1) × day Exp(1), shared across models",
        "ci_level": float(cfg.ci_level),
        "dimension_share": dim_share,
        "alpha_sensitivity": alpha_sens,
        "n_blocks_total": K,
        "n_exam_blocks": K,
        "exam_block_starts": [str(b.get("start"))[:10] for b in blocks_list],
        "extrap_share": 0.0,
        "no_extrapolation": True,
        "no_common_window": True,
        "no_anchor": True,
        "cases_meta": dict(cases["meta"]),
        "ranking_rule": (
            "标准竞赛名次（1 + 严格高于它的源数）；分时效榜为纯实测带；"
            "主榜为覆盖内期望效用（按冻结时效权重在源实际覆盖带上重归一），"
            "不外推、不填值；tier 为传递闭包（同档内任意两源配对 90% 区间跨 0）"),
        "anchors_semantics": {
            "100": "理论零误差完美预报",
            "50": "等效损失等于对应尺度 τ 的效用中点（不是无技巧/气候基准）",
            "0": "极限差的单调下界（无硬截断，真实预报不会达 0）",
        },
        "definition": (
            "skill-v18：统一信息时刻 t_info=ceil_hour(max(issue_iso, fetched_at_bj))；"
            "小时/日 1..16 带与自然日偏移对齐；温度逐样本 |误差|（日轨为 日最高/最低"
            "绝对误差均值）；降水为 1h/3h/6h 守恒窗 MS-SPois 平均雨强（a=0.5 mm/h）"
            "与日 SPois（a=5 mm/d）；非平衡面板 y=exp(a_{m,b}+d_{b,站,块}+β_b·带内提前量) 估计源效应，"
            "bootstrap 每次重新拟合；覆盖内期望效用 L_m = L_ref × 覆盖带加权相对损失比，"
            "再以 100/(1+L/τ) 映射到 0–100；score=α·temp+(1−α)·precip，"
            "all 轨权重由 daily_track_weight 决定；不设锚定组/外推/共同窗口门槛。"
        ),
    }
    point_scores = {
        name: np.asarray(point_scores_all[name]["score"], dtype=np.float64)
        for name in MAIN_NAMES
    }
    return {
        "boards": boards,
        "lead_boards": lead_boards,
        "trend": trend,
        "meta": meta,
        "point_scores": point_scores,
        "bootstrap": ({"q": boot_scores.get("all")} if B > 0 else None),
    }


def config_from_mapping(eval_cfg: Mapping[str, Any]) -> V18Config:
    """从 eval 配置字典构造 V18Config（配置是唯一入口）。"""
    def _g(key: str, default: Any) -> Any:
        v = eval_cfg.get(key, default)
        return default if v is None else v

    base = V18Config()

    def _ms_windows(key: str, default: tuple[tuple[int, float], ...]):
        v = _g(key, default)
        try:
            out = tuple((int(x[0]), float(x[1])) for x in v)
            return out if out else default
        except (TypeError, ValueError, IndexError):
            return default

    return V18Config(
        main_leads=int(_g("score_v18_main_leads", base.main_leads)),
        full_leads=int(_g("score_v18_full_leads", base.full_leads)),
        alpha_temp=float(_g("score_v18_alpha_temp", base.alpha_temp)),
        daily_track_weight=float(_g("score_v18_daily_track_weight",
                                    base.daily_track_weight)),
        lead_half_life_days=float(_g("score_v18_lead_half_life_days",
                                     base.lead_half_life_days)),
        ms_windows=_ms_windows("score_v18_ms_windows", base.ms_windows),
        spois_a_hourly=float(_g("score_v18_spois_a_hourly", base.spois_a_hourly)),
        spois_a_daily=float(_g("score_v18_spois_a_daily", base.spois_a_daily)),
        tau_temp=float(_g("score_v18_tau_temp", base.tau_temp)),
        tau_precip_hourly=float(_g("score_v18_tau_precip_hourly",
                                   base.tau_precip_hourly)),
        tau_precip_daily=float(_g("score_v18_tau_precip_daily",
                                  base.tau_precip_daily)),
        shrink_prior_days=float(_g("score_v18_shrink_prior_days",
                                   base.shrink_prior_days)),
        huber_k=float(_g("score_v18_huber_k", base.huber_k)),
        fit_max_iter=int(_g("score_v18_fit_max_iter", base.fit_max_iter)),
        fit_tol=float(_g("score_v18_fit_tol", base.fit_tol)),
        fit_warmup=int(_g("score_v18_fit_warmup", base.fit_warmup)),
        daily_min_hours=int(_g("score_v18_daily_min_hours", base.daily_min_hours)),
        daily_api_mode_min_share=float(_g("score_v18_daily_api_mode_min_share",
                                          base.daily_api_mode_min_share)),
        lead_max_hours=int(_g("score_v18_lead_max_hours", base.lead_max_hours)),
        bootstrap_runs=int(_g("score_v18_bootstrap_runs", base.bootstrap_runs)),
        bootstrap_iters=int(_g("score_v18_bootstrap_iters", base.bootstrap_iters)),
        bootstrap_batch=int(_g("score_v18_bootstrap_batch", base.bootstrap_batch)),
        bootstrap_seed=int(_g("score_v18_bootstrap_seed", base.bootstrap_seed)),
        ci_level=float(_g("score_v18_ci_level", base.ci_level)),
        ci_wide_threshold=float(_g("score_v18_ci_wide_threshold",
                                   base.ci_wide_threshold)),
    )
