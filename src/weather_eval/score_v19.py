"""skill-v19：逐题有界损失 + 精确同题配对 + 标准考卷锚 + 等权降水计分。

设计要点（第一性原理，完整定义见 SCORING.md §24）：
  * 每道题先算 0–1 的有界损失：温度 = min(|F-O|/5°C, 1)（日轨取最高/最低均值）；
    降水 = 等权（equitable）的漏报率 + 空报率 + 等级错位，按观测侧提前天带常数
    归一，恒定预报（永远无雨/永远有雨）得 0 分，完美预报得 100 分。
  * 全部合法封存作答都进入统计，不设共同窗口；同题精确配对（题目键含 6 小时
    决策时段）消除题目难度；在每个切片上用加权最小二乘求相对损失 a_m，再用与
    配对同权重的“标准考卷锚”钉回绝对刻度：
        S_m = 100 × clip(1 − (L_std + a_m), 0, 100)
  * 主榜是 16 个提前天带分数的固定权重平均，没报的格记 0 分，并给出
        all = C × A,  100 − all = C(100−A) + (1−C)100
    的精确分解；不新增榜单、不设免费基线/气候参照/锚定组。
  * 不确定性用 7 天自然块 Exp(1) 共享权重重算全链路，B=400 固定种子；名次用
    严格竞赛名次，梯队用与当前参考源的配对差 90% 区间按序消除（无传递闭包）。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .storage import canonical_model
from .timeutil import day_index, iso, minute_index, parse_iso

SCHEME_VERSION = "skill-v19"
TRACKS: tuple[str, ...] = ("hourly", "daily")
ELEMENTS: tuple[str, ...] = ("T", "P")
MAIN_NAMES: tuple[str, ...] = ("all", "hourly", "daily")

#: 暂不停用任何源的小时降水；最美天气（zmtq_v1）小时降水已恢复评测，继续观察接口口径。
DISABLED_HOURLY_PRECIP_MODELS: frozenset[str] = frozenset()


@dataclass(frozen=True)
class V19Config:
    """冻结参数（价值选择 6 项 + 技术/统计/展示参数）。"""

    main_leads: int = 16
    lead_half_life_days: float = 5.0
    alpha_temp: float = 0.50
    daily_track_weight: float = 1.00
    temp_cap_c: float = 5.0
    precip_window_weights: tuple[tuple[int, float], ...] = (
        (1, 0.50), (3, 0.30), (6, 0.20))
    precip_thresholds: tuple[tuple[float, ...], ...] = (
        (0.1, 1.0, 2.5, 8.0, 16.0),
        (0.1, 3.0, 7.0, 15.0, 30.0),
        (0.1, 4.0, 13.0, 25.0, 50.0),
        (0.1, 10.0, 25.0, 50.0, 100.0),
    )
    slot_hours: int = 6
    lead_max_hours: int = 384
    daily_min_hours: int = 20
    daily_api_mode_min_share: float = 0.80
    min_pair_days: int = 100
    min_pair_blocks: int = 2
    bootstrap_runs: int = 400
    bootstrap_seed: int = 20270101
    ci_level: float = 0.90
    ci_wide_threshold: float = 20.0
    short_sample_days: int = 30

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
# 通用解析/数据抽取辅助
# --------------------------------------------------------------------------- #
def _to_float_array(vals: Any, n: int) -> np.ndarray:
    """把快照值列转成 float64 数组；None/非数值/非有限一律 NaN。"""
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
                out[i] = float(v)
            except (TypeError, ValueError):
                continue
    out[~np.isfinite(out)] = np.nan
    return out


def _pick_model_block(mapping: Any, model: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    if model in mapping:
        return mapping[model]
    for k, v in mapping.items():
        if canonical_model(str(k)) == model:
            return v
    return None


def _ceil_hour_info(fetched_s: Any, issue_s: Any) -> tuple[int | None, bool]:
    """t_info = ceil_hour(max(issue_iso, fetched_at_bj))；缺 fetched 回退 issue。"""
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
    """按站预计算逐小时/逐日观测数组（观测侧独立聚合，与预报缺测解耦）。"""
    S = len(station_ids)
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
            mi = minute_index(str(ts)[:16])
            if mi is None or mi % 60 != 0:
                continue
            tv = rec.get("temp")
            rv = rec.get("rain")
            tv_f = (float(tv) if isinstance(tv, (int, float)) and not isinstance(tv, bool)
                    and math.isfinite(float(tv)) else np.nan)
            rv_f = (float(rv) if isinstance(rv, (int, float)) and not isinstance(rv, bool)
                    and math.isfinite(float(rv)) and float(rv) >= 0 else np.nan)
            if obs_lo_min <= mi <= obs_hi_min:
                hi = int((mi - obs_lo_min) // 60)
                if 0 <= hi < n_h:
                    if math.isfinite(tv_f):
                        obs_h_temp[si, hi] = tv_f
                    if math.isfinite(rv_f):
                        obs_h_rain[si, hi] = rv_f
            d_abs = int(mi // 1440)
            rel = d_abs - start_day_abs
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
    return {
        "h_temp": obs_h_temp, "h_rain": obs_h_rain,
        "day_T_ok": obs_day_nT >= int(daily_min_hours),
        "day_maxT": obs_day_maxT, "day_minT": obs_day_minT,
        "day_P_ok": obs_day_nP >= int(daily_min_hours),
        "day_sumP": obs_day_sumP,
        "obs_lo_min": obs_lo_min, "obs_hi_min": obs_hi_min,
    }


def _native_daily_mode(
        snapshots: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
        station_ids: Sequence[str], models: Sequence[str],
        min_share: float, require_complete: bool = True) -> dict[str, bool]:
    counts = {m: [0, 0] for m in models}
    for sid in station_ids:
        for m in models:
            for snap in snapshots.get((sid, m), ()):
                if require_complete and snap.get("complete") is False:
                    continue
                counts[m][1] += 1
                if _pick_model_block(snap.get("daily"), m):
                    counts[m][0] += 1
    out: dict[str, bool] = {}
    for m in models:
        n_nat, n_all = counts[m]
        out[m] = bool(n_all > 0 and (float(n_nat) / float(n_all)) >= float(min_share))
    return out


def _grade_pair(f: Any, o: Any, thresholds: Sequence[float]
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """降水等级与单窗原始损失：返回 (raw, ow, gF, gO)。"""
    fa = np.asarray(f, dtype=np.float64)
    oa = np.asarray(o, dtype=np.float64)
    thr = np.asarray(thresholds, dtype=np.float64)
    gF = np.searchsorted(thr, fa, side="right").astype(np.int16)
    gO = np.searchsorted(thr, oa, side="right").astype(np.int16)
    ow = gO > 0
    raw = np.where(
        (gF > 0) != ow, 1.0,
        np.where(ow, np.abs(gF - gO) / np.maximum(gF + gO, 1), 0.0))
    return raw.astype(np.float32), ow.astype(np.uint8), gF, gO


def _precip_window_arrays(
        mins: np.ndarray, fp: np.ndarray, op: np.ndarray,
        sealed: np.ndarray, base_ok: np.ndarray, band: np.ndarray,
        H: int, K: int, thresholds: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """单份快照的 K 小时累计窗原始损失/观测有雨/预报有效/观测有效。"""
    n = mins.size
    raw = np.zeros(n, dtype=np.float32)
    ow = np.zeros(n, dtype=np.uint8)
    v = np.zeros(n, dtype=np.uint8)
    vobs = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return raw, ow, v, vobs
    okp = sealed & np.isfinite(fp) & (fp >= 0) & np.isfinite(op) & (op >= 0)
    okobs = sealed & np.isfinite(op) & (op >= 0)
    thr = np.asarray(thresholds, dtype=np.float64)
    if K == 1:
        vobs_b = okobs & base_ok
        v_b = okp & base_ok
        if vobs_b.any():
            gO = np.searchsorted(thr, op[vobs_b], side="right")
            ow[vobs_b] = (gO > 0).astype(np.uint8)
        if v_b.any():
            gF = np.searchsorted(thr, fp[v_b], side="right")
            gO = np.searchsorted(thr, op[v_b], side="right")
            ow_b = gO > 0
            raw_vals = np.where(
                (gF > 0) != ow_b, 1.0,
                np.where(ow_b, np.abs(gF - gO) / np.maximum(gF + gO, 1), 0.0))
            raw[v_b] = raw_vals.astype(np.float32)
        v[:] = v_b.astype(np.uint8)
        vobs[:] = vobs_b.astype(np.uint8)
        return raw, ow, v, vobs

    m = n - K + 1
    if m <= 0:
        return raw, ow, v, vobs
    step_ok = np.diff(mins) == 60

    def _roll_all(mask: np.ndarray, length: int) -> np.ndarray:
        c = np.concatenate(([0], np.cumsum(mask.astype(np.int32))))
        return (c[length:] - c[:-length]) == length

    okp_win = _roll_all(okp, K) & _roll_all(step_ok, K - 1)
    okobs_win = _roll_all(okobs, K) & _roll_all(step_ok, K - 1)
    centers = np.arange(m, dtype=np.int64) + ((K - 1) // 2)
    tgt = base_ok[centers]
    v_starts = okp_win & tgt
    vobs_starts = okobs_win & tgt
    cf = np.concatenate(([0.0], np.cumsum(np.where(okp, fp, 0.0))))
    cop = np.concatenate(([0.0], np.cumsum(np.where(okp, op, 0.0))))
    coo = np.concatenate(([0.0], np.cumsum(np.where(okobs, op, 0.0))))
    F = cf[K:] - cf[:-K]
    O_p = cop[K:] - cop[:-K]
    O_o = coo[K:] - coo[:-K]
    raw_starts = np.zeros(m, dtype=np.float32)
    if v_starts.any():
        gF = np.searchsorted(thr, F[v_starts], side="right")
        gO = np.searchsorted(thr, O_p[v_starts], side="right")
        ow_b = gO > 0
        raw_vals = np.where(
            (gF > 0) != ow_b, 1.0,
            np.where(ow_b, np.abs(gF - gO) / np.maximum(gF + gO, 1), 0.0))
        raw_starts[v_starts] = raw_vals.astype(np.float32)
    ow_starts = np.zeros(m, dtype=np.uint8)
    if vobs_starts.any():
        gO = np.searchsorted(thr, O_o[vobs_starts], side="right")
        ow_starts[vobs_starts] = (gO > 0).astype(np.uint8)
    raw[centers] = raw_starts
    ow[centers] = ow_starts
    v[centers] = v_starts.astype(np.uint8)
    vobs[centers] = vobs_starts.astype(np.uint8)
    return raw, ow, v, vobs


def _dedup_answer_table(tbl: Mapping[str, np.ndarray], M: int, S: int,
                        slots_per_day: int, target_span: int) -> dict[str, np.ndarray]:
    """每 (源, 站, 时段, 目标) 只留 t_info 最大的一份作答。"""
    n = int(tbl["m"].size) if "m" in tbl else 0
    if n == 0:
        return {k: np.zeros(0, dtype=v.dtype) for k, v in tbl.items()}
    m = tbl["m"].astype(np.int64)
    st = tbl["st"].astype(np.int64)
    slot = tbl["slot"].astype(np.int64)
    band = tbl["band"].astype(np.int64)
    target = tbl["target"].astype(np.int64)
    band_span = int(band.max()) + 1 if band.size else 2
    key = ((((m * S + st) * slots_per_day + slot) * band_span + band)
           * int(target_span) + target)
    tinfo = tbl["tinfo"].astype(np.int64)
    seq = np.arange(n, dtype=np.int64)
    order = np.lexsort((seq, tinfo, key))
    ks = key[order]
    keep_sorted = np.empty(n, dtype=bool)
    keep_sorted[-1] = True
    keep_sorted[:-1] = ks[:-1] != ks[1:]
    keep = np.zeros(n, dtype=bool)
    keep[order[keep_sorted]] = True
    out = {k: v[keep] for k, v in tbl.items() if k != "tinfo"}
    return out


def _concat_chunks(chunks: Mapping[str, list[np.ndarray]],
                   specs: Mapping[str, str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for col, dtype in specs.items():
        arrs = chunks.get(col) or []
        if arrs:
            out[col] = np.concatenate(arrs).astype(dtype, copy=False)
        else:
            out[col] = np.zeros(0, dtype=dtype)
    return out


def _compute_pi(tbl_h: Mapping[str, np.ndarray],
                tbl_d: Mapping[str, np.ndarray],
                H: int, slots_per_day: int,
                target_span_hour: int, n_days: int) -> dict[str, np.ndarray]:
    """按提前天带在被作答的题目键（每键只计一次）上统计观测侧晴雨比例。"""
    pi = {
        "1h": np.zeros(H, dtype=np.float64),
        "3h": np.zeros(H, dtype=np.float64),
        "6h": np.zeros(H, dtype=np.float64),
        "24h": np.zeros(H, dtype=np.float64),
    }
    if tbl_h.get("m") is not None and tbl_h["m"].size:
        band_all = tbl_h["band"].astype(np.int64)
        st_all = tbl_h["st"].astype(np.int64)
        slot_all = tbl_h["slot"].astype(np.int64)
        tgt_all = tbl_h["target"].astype(np.int64)
        for b in range(1, H + 1):
            sel = band_all == b
            if not sel.any():
                continue
            q = (((st_all[sel] * slots_per_day + slot_all[sel])
                  * int(target_span_hour)) + tgt_all[sel])
            uq, inv = np.unique(q, return_inverse=True)
            for K in (1, 3, 6):
                vcol = f"vobs{K}"
                if vcol not in tbl_h:
                    continue
                vobs = tbl_h[vcol][sel].astype(bool)
                ow = tbl_h[f"ow{K}"][sel].astype(bool) & vobs
                if vobs.any():
                    v_u = np.zeros(uq.size, dtype=bool)
                    ow_u = np.zeros(uq.size, dtype=bool)
                    np.logical_or.at(v_u, inv, vobs)
                    np.logical_or.at(ow_u, inv, ow)
                    den = int(v_u.sum())
                    pi[f"{K}h"][b - 1] = (float((v_u & ow_u).sum()) / float(den)
                                          if den > 0 else 0.0)
    if tbl_d.get("m") is not None and tbl_d["m"].size:
        band_all = tbl_d["band"].astype(np.int64)
        st_all = tbl_d["st"].astype(np.int64)
        slot_all = tbl_d["slot"].astype(np.int64)
        tgt_all = tbl_d["target"].astype(np.int64)
        for b in range(1, H + 1):
            sel = band_all == b
            if not sel.any():
                continue
            q = (((st_all[sel] * slots_per_day + slot_all[sel])
                  * int(n_days)) + tgt_all[sel])
            uq, inv = np.unique(q, return_inverse=True)
            ow = tbl_d["ow"][sel].astype(bool)
            ow_u = np.zeros(uq.size, dtype=bool)
            np.logical_or.at(ow_u, inv, ow)
            den = int(uq.size)
            pi["24h"][b - 1] = (float(ow_u.sum()) / float(den) if den > 0 else 0.0)
    return pi


def _finalize_precip_tables(
        tbl_h: dict[str, np.ndarray], tbl_d: dict[str, np.ndarray],
        pi: Mapping[str, np.ndarray], cfg: V19Config, H: int) -> None:
    """用按带常数把原始窗损失加权成逐题损失 d 与永远无雨损失 ddry。"""
    windows = [(int(k), float(w)) for k, w in cfg.precip_window_weights]
    lam_map = {k: w for k, w in windows}
    if tbl_h.get("m") is not None and tbl_h["m"].size:
        n = tbl_h["m"].size
        b_idx = np.clip(tbl_h["band"].astype(np.int64) - 1, 0, H - 1)
        den = np.zeros(n, dtype=np.float64)
        num = np.zeros(n, dtype=np.float64)
        dry = np.zeros(n, dtype=np.float64)
        for K, lam in windows:
            v = tbl_h[f"v{K}"].astype(np.float64)
            ow = tbl_h[f"ow{K}"].astype(bool)
            raw = tbl_h[f"raw{K}"].astype(np.float64)
            p = pi[f"{K}h"][b_idx]
            w_wet = np.where(p > 0.0, 1.0 / np.maximum(p, 1e-12), 0.0)
            w_dry = np.where(p < 1.0, 1.0 / np.maximum(1.0 - p, 1e-12), 0.0)
            wgt = np.where(ow, w_wet, w_dry)
            den += lam * v
            num += lam * v * raw * wgt
            dry += lam * v * np.where(ow, w_wet, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(den > 0.0, num / np.maximum(den, 1e-12), np.nan)
            ddry = np.where(den > 0.0, dry / np.maximum(den, 1e-12), np.nan)
        tbl_h["d"] = d.astype(np.float32)
        tbl_h["ddry"] = ddry.astype(np.float32)
        # 主诊断窗（1h）实况有雨；若 1h 不可用则退化到任一有效窗。
        wet = np.zeros(n, dtype=np.uint8)
        have = np.zeros(n, dtype=bool)
        if "v1" in tbl_h:
            v1b = tbl_h["v1"].astype(bool)
            wet = np.where(v1b, tbl_h["ow1"], wet)
            have |= v1b
        if "v3" in tbl_h:
            v3b = tbl_h["v3"].astype(bool) & ~have
            wet = np.where(v3b, tbl_h["ow3"], wet)
            have |= v3b
        if "v6" in tbl_h:
            v6b = tbl_h["v6"].astype(bool) & ~have
            wet = np.where(v6b, tbl_h["ow6"], wet)
        tbl_h["ow"] = wet.astype(np.uint8)
        # 释放中间窗列，保留评分/诊断需要的列。
        for K, _ in windows:
            for c in (f"raw{K}", f"ow{K}", f"v{K}", f"vobs{K}"):
                tbl_h.pop(c, None)
    if tbl_d.get("m") is not None and tbl_d["m"].size:
        n = tbl_d["m"].size
        b_idx = np.clip(tbl_d["band"].astype(np.int64) - 1, 0, H - 1)
        p = pi["24h"][b_idx]
        ow = tbl_d["ow"].astype(bool)
        raw = tbl_d["raw"].astype(np.float64)
        w_wet = np.where(p > 0.0, 1.0 / np.maximum(p, 1e-12), 0.0)
        w_dry = np.where(p < 1.0, 1.0 / np.maximum(1.0 - p, 1e-12), 0.0)
        d = raw * np.where(ow, w_wet, w_dry)
        ddry = np.where(ow, w_wet, 0.0)
        tbl_d["d"] = d.astype(np.float32)
        tbl_d["ddry"] = ddry.astype(np.float32)
        tbl_d.pop("raw", None)
        tbl_d.pop("v", None)
        tbl_d.pop("vobs", None)


# --------------------------------------------------------------------------- #
# 阶段 1：构造作答表
# --------------------------------------------------------------------------- #
_T_SPECS = {
    "m": "int16", "st": "int16", "band": "int8", "slot": "int8",
    "day": "int32", "target": "int32", "tinfo": "int64",
    "d": "float32", "err": "float32",
}
_P_H_SPECS = {
    "m": "int16", "st": "int16", "band": "int8", "slot": "int8",
    "day": "int32", "target": "int32", "tinfo": "int64",
    "raw1": "float32", "raw3": "float32", "raw6": "float32",
    "ow1": "uint8", "ow3": "uint8", "ow6": "uint8",
    "v1": "uint8", "v3": "uint8", "v6": "uint8",
    "vobs1": "uint8", "vobs3": "uint8", "vobs6": "uint8",
    "gf1": "int16", "go1": "int16",
}
_P_D_SPECS = {
    "m": "int16", "st": "int16", "band": "int8", "slot": "int8",
    "day": "int32", "target": "int32", "tinfo": "int64",
    "raw": "float32", "ow": "uint8", "v": "uint8", "vobs": "uint8",
    "gf": "int16", "go": "int16",
}


def build_v19_answers(
        obs_maps: Mapping[str, Mapping[str, Any]],
        snapshots: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
        station_ids: Sequence[str], models: Sequence[str],
        start_dt: Any, end_dt: Any,
        blocks: Sequence[Mapping[str, Any]],
        cfg: V19Config | None = None,
        *, require_complete: bool = True) -> dict[str, Any]:
    """从原始封存快照与观测构造 v19 列式作答表（含按带等权常数）。"""
    cfg = cfg or V19Config()
    station_list = list(station_ids)
    model_list = list(models)
    M = len(model_list)
    S = len(station_list)
    K = len(list(blocks))
    H = max(1, int(cfg.main_leads))
    max_lead_h = min(int(cfg.lead_max_hours), H * 24)
    slots_per_day = max(1, int(24 // max(1, int(cfg.slot_hours))))

    start_d = start_dt.date()
    end_d = end_dt.date()
    start_day_abs = int(day_index(start_d.isoformat()) or 0)
    end_day_abs = int(day_index(end_d.isoformat()) or 0)
    n_days = max(1, end_day_abs - start_day_abs + 1)
    block_of_day, block_days = _window_blocks(blocks, n_days, start_day_abs)
    start_min = minute_index(start_dt.strftime("%Y-%m-%dT%H:%M"))
    end_min = minute_index(end_dt.strftime("%Y-%m-%dT%H:%M"))
    if start_min is None or end_min is None:
        raise ValueError("v19 需要分钟分辨率的评估窗口起止时刻")
    start_min = int(start_min)
    end_min = int(end_min)
    target_span_hour = max(1, int(end_min - start_min + 1))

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
        snapshots, station_list, model_list, float(cfg.daily_api_mode_min_share),
        require_complete=require_complete)
    disabled_p = {mi for mi, m in enumerate(model_list)
                  if m in DISABLED_HOURLY_PRECIP_MODELS}

    thr_map = {1: cfg.precip_thresholds[0], 3: cfg.precip_thresholds[1],
               6: cfg.precip_thresholds[2], 24: cfg.precip_thresholds[3]}

    chunks: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {
        ("T", "hourly"): {c: [] for c in _T_SPECS},
        ("P", "hourly"): {c: [] for c in _P_H_SPECS},
        ("T", "daily"): {c: [] for c in _T_SPECS},
        ("P", "daily"): {c: [] for c in _P_D_SPECS},
    }

    t_info_fallback_count = 0
    n_snapshots_used = 0
    invalid_time_axis = 0
    excluded_incomplete = 0
    native_used_count = [0] * M
    daily_target_count = [0] * M

    def _emit(key: tuple[str, str], cols: dict[str, np.ndarray]) -> None:
        if not cols or cols["m"].size == 0:
            return
        ch = chunks[key]
        for c, arr in cols.items():
            ch[c].append(arr)

    for si, sid in enumerate(station_list):
        for mi, m in enumerate(model_list):
            snaps = list(snapshots.get((sid, m), ()))
            if not snaps:
                continue
            snaps = sorted(
                snaps,
                key=lambda s: (str(s.get("fetched_at_bj") or s.get("issue_iso") or ""),
                               str(s.get("issue_iso") or "")))
            hourly_disabled_p = mi in disabled_p
            for snap in snaps:
                if require_complete and snap.get("complete") is False:
                    excluded_incomplete += 1
                    continue
                tinfo_min, is_fallback = _ceil_hour_info(
                    snap.get("fetched_at_bj"), snap.get("issue_iso"))
                if tinfo_min is None:
                    continue
                # 窗口外快照不可能对窗口内目标产生合法提前量（t_info 太晚或太早）。
                min_tinfo = min(start_min - max_lead_h * 60,
                                (start_day_abs - H) * 1440)
                if tinfo_min > end_min or tinfo_min < min_tinfo:
                    continue
                if is_fallback:
                    t_info_fallback_count += 1
                slot = int((tinfo_min // (int(cfg.slot_hours) * 60)) % slots_per_day)
                times = snap.get("hourly_time") or []
                entry = _pick_model_block(snap.get("data"), m)
                has_hourly = bool(times) and isinstance(entry, dict)
                has_daily_block = bool(native_mode.get(m)) and isinstance(
                    _pick_model_block(snap.get("daily"), m), dict)
                if not has_hourly and not has_daily_block:
                    continue
                n_snapshots_used += 1

                mins = None
                ft = fp = None
                sealed = None
                sealed_daily = None
                if has_hourly:
                    t_first = minute_index(str(times[0])[:16])
                    t_last = minute_index(str(times[-1])[:16])
                    axis_outside = (t_first is not None and t_last is not None
                                    and (t_last < start_min - 6 * 60
                                         or t_first > end_min + 6 * 60))
                    if not axis_outside:
                        raw_mins = [minute_index(str(t)[:16]) for t in times]
                        if any(v is None for v in raw_mins):
                            invalid_time_axis += 1
                        else:
                            mins = np.asarray(raw_mins, dtype=np.int64)
                            n = mins.size
                            ft = _to_float_array(entry.get("temperature_2m"), n)
                            fp = _to_float_array(entry.get("precipitation"), n)
                            fp = np.where(np.isfinite(fp) & (fp >= 0), fp, np.nan)
                            lead_h = (mins - tinfo_min) // 60
                            sealed_daily = (mins - 60 >= tinfo_min)
                            sealed = (sealed_daily
                                      & (lead_h >= 1) & (lead_h <= max_lead_h))
                            band = ((lead_h - 1) // 24 + 1).astype(np.int64)
                            target_in_win = (mins >= start_min) & (mins <= end_min)
                            day_rel = (mins // 1440).astype(np.int64) - start_day_abs
                            day_ok = (day_rel >= 0) & (day_rel < n_days)
                            blk_ok = np.zeros(n, dtype=bool)
                            if day_ok.any():
                                blk_ok[day_ok] = block_of_day[day_rel[day_ok]] >= 0
                            base_ok = (target_in_win & (band >= 1) & (band <= H)
                                       & blk_ok)
                            in_obs = ((mins >= obs_lo_min) & (mins <= obs_hi_min)
                                      & (mins % 60 == 0))
                            ot = np.full(n, np.nan, dtype=np.float64)
                            op = np.full(n, np.nan, dtype=np.float64)
                            if in_obs.any():
                                ii = np.flatnonzero(in_obs)
                                hi = np.clip((mins[ii] - obs_lo_min) // 60,
                                             0, n_obs_h - 1)
                                ot[ii] = obs_h_temp[si, hi]
                                op[ii] = obs_h_rain[si, hi]

                            # ---- 小时温度 ----
                            ok_t = sealed & base_ok & np.isfinite(ft) & np.isfinite(ot)
                            if ok_t.any():
                                vi = np.flatnonzero(ok_t)
                                diff = np.abs(ft[vi] - ot[vi])
                                d = np.minimum(diff / max(float(cfg.temp_cap_c), 1e-9),
                                               1.0).astype(np.float32)
                                cnt = vi.size
                                _emit(("T", "hourly"), {
                                    "m": np.full(cnt, mi, dtype=np.int16),
                                    "st": np.full(cnt, si, dtype=np.int16),
                                    "band": band[vi].astype(np.int8),
                                    "slot": np.full(cnt, slot, dtype=np.int8),
                                    "day": day_rel[vi].astype(np.int32),
                                    "target": (mins[vi] - start_min).astype(np.int32),
                                    "tinfo": np.full(cnt, tinfo_min, dtype=np.int64),
                                    "d": d,
                                    "err": diff.astype(np.float32),
                                })

                            # ---- 小时降水（多累计窗原始数据，PI 稍后按带统计）----
                            if not hourly_disabled_p:
                                win_arrays = {}
                                for Kwin, _lam in cfg.precip_window_weights:
                                    Kw = int(Kwin)
                                    win_arrays[Kw] = _precip_window_arrays(
                                        mins, fp, op, sealed_daily, base_ok, band, H,
                                        Kw, thr_map.get(Kw, cfg.precip_thresholds[0]))
                                v_any = np.zeros(n, dtype=bool)
                                for Kw in (1, 3, 6):
                                    if Kw in win_arrays:
                                        v_any |= win_arrays[Kw][2].astype(bool)
                                if v_any.any():
                                    vi = np.flatnonzero(v_any)
                                    cnt = vi.size
                                    r1 = win_arrays.get(1, (np.zeros(n, np.float32),))[0][vi]
                                    r3 = win_arrays.get(3, (np.zeros(n, np.float32),))[0][vi]
                                    r6 = win_arrays.get(6, (np.zeros(n, np.float32),))[0][vi]
                                    o1 = win_arrays.get(1, (None, np.zeros(n, np.uint8)))[1][vi]
                                    o3 = win_arrays.get(3, (None, np.zeros(n, np.uint8)))[1][vi]
                                    o6 = win_arrays.get(6, (None, np.zeros(n, np.uint8)))[1][vi]
                                    v1 = win_arrays.get(1, (None, None, np.zeros(n, np.uint8)))[2][vi]
                                    v3 = win_arrays.get(3, (None, None, np.zeros(n, np.uint8)))[2][vi]
                                    v6 = win_arrays.get(6, (None, None, np.zeros(n, np.uint8)))[2][vi]
                                    vb1 = win_arrays.get(1, (None, None, None, np.zeros(n, np.uint8)))[3][vi]
                                    vb3 = win_arrays.get(3, (None, None, None, np.zeros(n, np.uint8)))[3][vi]
                                    vb6 = win_arrays.get(6, (None, None, None, np.zeros(n, np.uint8)))[3][vi]
                                    thr1 = np.asarray(cfg.precip_thresholds[0], dtype=np.float64)
                                    v1b = v1.astype(bool)
                                    gf1 = np.zeros(cnt, dtype=np.int16)
                                    go1 = np.zeros(cnt, dtype=np.int16)
                                    if v1b.any():
                                        gf1[v1b] = np.searchsorted(
                                            thr1, fp[vi][v1b], side="right").astype(np.int16)
                                        go1[v1b] = np.searchsorted(
                                            thr1, op[vi][v1b], side="right").astype(np.int16)
                                    _emit(("P", "hourly"), {
                                        "m": np.full(cnt, mi, dtype=np.int16),
                                        "st": np.full(cnt, si, dtype=np.int16),
                                        "band": band[vi].astype(np.int8),
                                        "slot": np.full(cnt, slot, dtype=np.int8),
                                        "day": day_rel[vi].astype(np.int32),
                                        "target": (mins[vi] - start_min).astype(np.int32),
                                        "tinfo": np.full(cnt, tinfo_min, dtype=np.int64),
                                        "raw1": r1, "raw3": r3, "raw6": r6,
                                        "ow1": o1, "ow3": o3, "ow6": o6,
                                        "v1": v1, "v3": v3, "v6": v6,
                                        "vobs1": vb1, "vobs3": vb3, "vobs6": vb6,
                                        "gf1": gf1, "go1": go1,
                                    })

                # ---- 日目标：原生日块优先；字段级回退到封存小时聚合 ----
                tinfo_day = int(tinfo_min // 1440)
                native_map: dict[int, tuple[float | None, float | None, float | None]] = {}
                if native_mode.get(m):
                    db = _pick_model_block(snap.get("daily"), m)
                    if isinstance(db, dict):
                        dtimes = snap.get("daily_time") or []
                        arr_max = db.get("temp_max") or []
                        arr_min = db.get("temp_min") or []
                        arr_rain = db.get("precipitation") or []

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

                        for j, ds in enumerate(dtimes):
                            d_abs = _day_abs_from_str(str(ds))
                            if d_abs is None:
                                continue
                            nmax = _nv(arr_max, j)
                            nmin = _nv(arr_min, j)
                            nrain = _nv(arr_rain, j)
                            if nrain is not None and nrain < 0:
                                nrain = None
                            native_map[d_abs] = (nmax, nmin, nrain)

                map_t: dict[int, tuple[int, float, float]] = {}
                map_p: dict[int, tuple[int, float]] = {}
                if mins is not None:
                    tmask = sealed_daily & np.isfinite(ft)
                    if tmask.any():
                        days, inv = np.unique((mins[tmask] // 1440), return_inverse=True)
                        nt = np.bincount(inv).astype(np.int64)
                        mx = np.full(days.size, -np.inf, dtype=np.float64)
                        mn = np.full(days.size, np.inf, dtype=np.float64)
                        np.maximum.at(mx, inv, ft[tmask])
                        np.minimum.at(mn, inv, ft[tmask])
                        map_t = {int(d): (int(nt[i]), float(mx[i]), float(mn[i]))
                                 for i, d in enumerate(days)}
                    if not hourly_disabled_p:
                        pmask = sealed_daily & np.isfinite(fp) & (fp >= 0)
                        if pmask.any():
                            days, inv = np.unique((mins[pmask] // 1440),
                                                  return_inverse=True)
                            np_ = np.bincount(inv).astype(np.int64)
                            sp_ = np.bincount(inv, weights=fp[pmask])
                            map_p = {int(d): (int(np_[i]), float(sp_[i]))
                                     for i, d in enumerate(days)}
                if not native_map and not map_t and not map_p:
                    continue
                cand_days = set(native_map) | set(map_t) | set(map_p)
                rows_T: dict[str, list[Any]] = {
                    "band": [], "day": [], "d": [], "err": []}
                rows_P: dict[str, list[Any]] = {
                    "band": [], "day": [], "raw": [], "ow": [], "gf": [], "go": []}
                for d_abs in sorted(cand_days):
                    lead_day = int(d_abs) - tinfo_day
                    if lead_day < 1 or lead_day > H:
                        continue
                    rel = int(d_abs) - start_day_abs
                    if rel < 0 or rel >= n_days:
                        continue
                    if int(block_of_day[rel]) < 0:
                        continue
                    omax = (float(obs_day_maxT[si, rel])
                            if obs_day_T_ok[si, rel] else np.nan)
                    omin = (float(obs_day_minT[si, rel])
                            if obs_day_T_ok[si, rel] else np.nan)
                    orain = (float(obs_day_sumP[si, rel])
                             if obs_day_P_ok[si, rel] else np.nan)
                    nat = native_map.get(int(d_abs)) if native_mode.get(m) else None
                    nmax = nat[0] if nat is not None else None
                    nmin = nat[1] if nat is not None else None
                    nrain = nat[2] if nat is not None else None
                    mt = map_t.get(int(d_abs))
                    mp = map_p.get(int(d_abs))
                    if nmax is not None:
                        fmax = float(nmax)
                    elif mt is not None and mt[0] >= int(cfg.daily_min_hours):
                        fmax = float(mt[1])
                    else:
                        fmax = np.nan
                    if nmin is not None:
                        fmin = float(nmin)
                    elif mt is not None and mt[0] >= int(cfg.daily_min_hours):
                        fmin = float(mt[2])
                    else:
                        fmin = np.nan
                    if (math.isfinite(fmax) and math.isfinite(fmin)
                            and math.isfinite(omax) and math.isfinite(omin)):
                        dmax = abs(fmax - omax)
                        dmin = abs(fmin - omin)
                        cap = max(float(cfg.temp_cap_c), 1e-9)
                        rows_T["band"].append(lead_day)
                        rows_T["day"].append(rel)
                        rows_T["d"].append(0.5 * (min(dmax / cap, 1.0)
                                                  + min(dmin / cap, 1.0)))
                        rows_T["err"].append(0.5 * (dmax + dmin))
                    if nrain is not None:
                        frain = float(nrain)
                    elif (not hourly_disabled_p) and mp is not None \
                            and mp[0] >= int(cfg.daily_min_hours):
                        frain = float(mp[1])
                    else:
                        frain = np.nan
                    if math.isfinite(frain) and math.isfinite(orain):
                        raw_v, ow_v, gF_v, gO_v = _grade_pair(
                            frain, orain, cfg.precip_thresholds[3])
                        rows_P["band"].append(lead_day)
                        rows_P["day"].append(rel)
                        rows_P["raw"].append(float(raw_v))
                        rows_P["ow"].append(int(ow_v))
                        rows_P["gf"].append(int(gF_v))
                        rows_P["go"].append(int(gO_v))
                        daily_target_count[mi] += 1
                        if nmax is not None or nmin is not None or nrain is not None:
                            native_used_count[mi] += 1
                if rows_T["band"]:
                    cnt = len(rows_T["band"])
                    _emit(("T", "daily"), {
                        "m": np.full(cnt, mi, dtype=np.int16),
                        "st": np.full(cnt, si, dtype=np.int16),
                        "band": np.asarray(rows_T["band"], dtype=np.int8),
                        "slot": np.full(cnt, slot, dtype=np.int8),
                        "day": np.asarray(rows_T["day"], dtype=np.int32),
                        "target": np.asarray(rows_T["day"], dtype=np.int32),
                        "tinfo": np.full(cnt, tinfo_min, dtype=np.int64),
                        "d": np.asarray(rows_T["d"], dtype=np.float32),
                        "err": np.asarray(rows_T["err"], dtype=np.float32),
                    })
                if rows_P["band"]:
                    cnt = len(rows_P["band"])
                    _emit(("P", "daily"), {
                        "m": np.full(cnt, mi, dtype=np.int16),
                        "st": np.full(cnt, si, dtype=np.int16),
                        "band": np.asarray(rows_P["band"], dtype=np.int8),
                        "slot": np.full(cnt, slot, dtype=np.int8),
                        "day": np.asarray(rows_P["day"], dtype=np.int32),
                        "target": np.asarray(rows_P["day"], dtype=np.int32),
                        "tinfo": np.full(cnt, tinfo_min, dtype=np.int64),
                        "raw": np.asarray(rows_P["raw"], dtype=np.float32),
                        "ow": np.asarray(rows_P["ow"], dtype=np.uint8),
                        "v": np.ones(cnt, dtype=np.uint8),
                        "vobs": np.ones(cnt, dtype=np.uint8),
                        "gf": np.asarray(rows_P["gf"], dtype=np.int16),
                        "go": np.asarray(rows_P["go"], dtype=np.int16),
                    })

    # 拼接 + 去重（同一源同一时段同一目标同一带只留 t_info 最晚的一份）。
    # 逐表释放 chunks，避免四张原始表与去重结果同时驻留造成内存峰值翻倍。
    specs_map = {
        ("T", "hourly"): _T_SPECS,
        ("P", "hourly"): _P_H_SPECS,
        ("T", "daily"): _T_SPECS,
        ("P", "daily"): _P_D_SPECS,
    }
    answers: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for key, spec in specs_map.items():
        ch = chunks.pop(key)
        tbl = _concat_chunks(ch, spec)
        del ch
        span = target_span_hour if key[1] == "hourly" else n_days
        answers[key] = _dedup_answer_table(
            tbl, M, S, slots_per_day, span)
        del tbl
    del chunks

    pi = _compute_pi(answers[("P", "hourly")], answers[("P", "daily")],
                     H, slots_per_day, target_span_hour, n_days)
    _finalize_precip_tables(answers[("P", "hourly")], answers[("P", "daily")],
                            pi, cfg, H)
    for (e, tr), tbl in answers.items():
        if tbl.get("m") is not None and tbl["m"].size:
            base = start_min if tr == "hourly" else start_day_abs
            tbl["key"] = (tbl["target"].astype(np.int64) + base).astype(np.int32)
        else:
            tbl["key"] = np.zeros(0, dtype=np.int32)

    daily_api_share: dict[str, float | None] = {}
    for i, m in enumerate(model_list):
        tot = daily_target_count[i]
        daily_api_share[m] = (round(float(native_used_count[i]) / float(tot), 4)
                              if tot > 0 else None)

    meta = {
        "scheme": SCHEME_VERSION,
        "t_info": "ceil_hour(max(issue_iso, fetched_at_bj))",
        "t_info_fallback_count": int(t_info_fallback_count),
        "n_snapshots_used": int(n_snapshots_used),
        "invalid_time_axis_count": int(invalid_time_axis),
        "excluded_incomplete_count": int(excluded_incomplete),
        "daily_source_mode": {m: ("native" if native_mode.get(m) else "hourly")
                              for m in model_list},
        "daily_api_share": daily_api_share,
        "disabled_hourly_precip_models": sorted(
            m for m in DISABLED_HOURLY_PRECIP_MODELS if m in model_list),
        "effective_start": start_d.isoformat(),
        "effective_end": end_d.isoformat(),
        "n_days": int(n_days),
        "n_blocks": int(K),
        "slots_per_day": int(slots_per_day),
        "pi_by_band": {k: [float(x) for x in v] for k, v in pi.items()},
    }
    return {
        "models": model_list,
        "stations": station_list,
        "blocks": list(blocks),
        "K": K,
        "H": H,
        "n_days": n_days,
        "start_min": start_min,
        "start_day_abs": start_day_abs,
        "block_of_day": block_of_day,
        "block_days": block_days,
        "slots_per_day": slots_per_day,
        "target_span_hour": target_span_hour,
        "answers": answers,
        "meta": meta,
        "pi_by_band": pi,
    }


# --------------------------------------------------------------------------- #
# 阶段 2：切片统计（自身损失 + 同题配对）
# --------------------------------------------------------------------------- #
def _slice_pair_stats(
        sub: Mapping[str, np.ndarray], M: int, K: int,
        block_of_day: np.ndarray, slots_per_day: int,
        target_span: int) -> dict[str, Any]:
    """某 (要素, 轨道, 带) 切片的自身损失与同题配对块级充分统计量。"""
    empty_own = np.zeros((K, M), dtype=np.float64)
    empty_pair = np.zeros((K, M, M), dtype=np.float64)
    n = int(sub["m"].size) if "m" in sub else 0
    if n == 0:
        return {
            "own_sum": empty_own, "own_cnt": empty_own.copy(),
            "pair_sum_i": empty_pair, "pair_sum_j": empty_pair.copy(),
            "pair_cnt": empty_pair.copy(), "pair_days": empty_pair.copy(),
            "paired_days_m": np.zeros(M, dtype=np.int32),
            "paired_blocks_m": np.zeros(M, dtype=np.int32),
            "own_err_sum": np.zeros(M, dtype=np.float64),
            "own_d_sum": np.zeros(M, dtype=np.float64),
            "own_n": np.zeros(M, dtype=np.float64),
            "qday": np.zeros(0, dtype=np.int32),
            "mask": np.zeros((0, M), dtype=bool),
        }
    day = sub["day"].astype(np.int64)
    blk = block_of_day[day] if day.size else np.zeros(0, dtype=np.int16)
    keep = blk >= 0
    if not keep.all():
        sub = {k: v[keep] for k, v in sub.items()}
        day = sub["day"].astype(np.int64)
        blk = block_of_day[day]
        n = int(sub["m"].size)
    m = sub["m"].astype(np.int64)
    st = sub["st"].astype(np.int64)
    slot = sub["slot"].astype(np.int64)
    target = sub["target"].astype(np.int64)
    d = sub["d"].astype(np.float64)
    blk = blk.astype(np.int64)
    own_sum = np.bincount(blk * M + m, weights=d, minlength=K * M
                          ).reshape(K, M).astype(np.float64)
    own_cnt = np.bincount(blk * M + m, minlength=K * M
                          ).reshape(K, M).astype(np.float64)
    own_err_sum = np.zeros(M, dtype=np.float64)
    own_d_sum = np.zeros(M, dtype=np.float64)
    own_n = np.zeros(M, dtype=np.float64)
    if "err" in sub:
        own_err_sum = np.bincount(m, weights=sub["err"].astype(np.float64),
                                  minlength=M).astype(np.float64)
    own_d_sum = np.bincount(m, weights=d, minlength=M).astype(np.float64)
    own_n = np.bincount(m, minlength=M).astype(np.float64)

    qcode = (((st * int(slots_per_day) + slot).astype(np.int64)
              * int(target_span)) + target)
    uq, qinv = np.unique(qcode, return_inverse=True)
    Q = int(uq.size)
    X = np.full((Q, M), np.nan, dtype=np.float32)
    X[qinv, m] = d.astype(np.float32)
    mask = np.isfinite(X)
    qday = np.zeros(Q, dtype=np.int32)
    qday[qinv] = day.astype(np.int32)
    qblk = block_of_day[qday.astype(np.int64)]

    pair_sum_i = np.zeros((K, M, M), dtype=np.float64)
    pair_sum_j = np.zeros((K, M, M), dtype=np.float64)
    pair_cnt = np.zeros((K, M, M), dtype=np.float64)
    pair_days = np.zeros((K, M, M), dtype=np.float64)
    X0 = np.where(mask, X, 0.0).astype(np.float64)
    mf = mask.astype(np.float64)
    for b in range(K):
        rows = np.flatnonzero(qblk == b)
        if rows.size == 0:
            continue
        Xb = X0[rows]
        mb = mf[rows]
        S = Xb.T @ mb
        C = mb.T @ mb
        pair_sum_i[b] = S
        pair_sum_j[b] = S.T
        pair_cnt[b] = C

    paired_days_m = np.zeros(M, dtype=np.int32)
    block_seen = np.zeros((K, M), dtype=bool)
    for dval in np.unique(qday):
        rows = np.flatnonzero(qday == dval)
        if rows.size == 0:
            continue
        md = mf[rows]
        Cd = md.T @ md
        b = int(block_of_day[int(dval)])
        if b >= 0:
            pair_days[b] += (Cd > 0).astype(np.float64)
        cntq = md.sum(axis=1)
        paired = md.astype(bool) & (cntq > 1)[:, None]
        any_paired = paired.any(axis=0)
        paired_days_m += any_paired.astype(np.int32)
        if b >= 0:
            block_seen[b, any_paired] = True
    paired_blocks_m = block_seen.sum(axis=0).astype(np.int32)
    return {
        "own_sum": own_sum, "own_cnt": own_cnt,
        "pair_sum_i": pair_sum_i, "pair_sum_j": pair_sum_j,
        "pair_cnt": pair_cnt, "pair_days": pair_days,
        "paired_days_m": paired_days_m,
        "paired_blocks_m": paired_blocks_m,
        "own_err_sum": own_err_sum,
        "own_d_sum": own_d_sum,
        "own_n": own_n,
        "qday": qday, "mask": mask,
    }


def _solve_slice_batch(
        stats: Mapping[str, Any], w_mat: np.ndarray, M: int
) -> dict[str, Any]:
    """给定块权重矩阵 (R,K)，重算切片 D_m、配对差、a_m、标准考卷锚与切片分。"""
    w_mat = np.asarray(w_mat, dtype=np.float64)
    if w_mat.ndim == 1:
        w_mat = w_mat[None, :]
    R = int(w_mat.shape[0])
    own_sum_w = w_mat @ stats["own_sum"]
    own_cnt_w = w_mat @ stats["own_cnt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.where(own_cnt_w > 0.0,
                     own_sum_w / np.maximum(own_cnt_w, 1e-30), np.nan)
    total_cnt = stats["pair_cnt"].sum(axis=0)
    iu, ju = np.triu_indices(M, 1)
    edge_mask = total_cnt[iu, ju] > 0.0
    edge_i = iu[edge_mask]
    edge_j = ju[edge_mask]
    E = int(edge_i.size)
    comparable = np.zeros(M, dtype=bool)
    a = np.full((R, M), np.nan, dtype=np.float64)
    L_std = np.full(R, np.nan, dtype=np.float64)
    if E == 0:
        scores = 100.0 * np.clip(1.0 - D, 0.0, 100.0)
        return {"scores": scores, "D": D, "a": a, "L_std": L_std,
                "comparable": comparable, "n_edges": 0, "components": []}

    comparable[edge_i] = True
    comparable[edge_j] = True
    psi = stats["pair_sum_i"][:, edge_i, edge_j]
    psj = stats["pair_sum_j"][:, edge_i, edge_j]
    pcnt = stats["pair_cnt"][:, edge_i, edge_j]
    pdays = stats["pair_days"][:, edge_i, edge_j]
    si = w_mat @ psi
    sj = w_mat @ psj
    cnt = w_mat @ pcnt
    n_edge = w_mat @ pdays
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(cnt > 0.0,
                     si / np.maximum(cnt, 1e-30) - sj / np.maximum(cnt, 1e-30),
                     0.0)

    # 连通分量（并查集）
    parent = list(range(M))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(edge_i.tolist(), edge_j.tolist()):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[rj] = ri
    comp_map: dict[int, list[int]] = {}
    for i in range(M):
        if comparable[i]:
            comp_map.setdefault(find(i), []).append(i)
    components: list[list[int]] = []
    edge_root = np.array([find(int(x)) for x in edge_i], dtype=np.int64)
    for root, nodes in comp_map.items():
        if len(nodes) < 2:
            continue
        components.append(nodes)
        nodes_arr = np.asarray(nodes, dtype=np.int64)
        local = {int(n): k for k, n in enumerate(nodes)}
        e_sel = np.flatnonzero(edge_root == root)
        c = len(nodes)
        L = np.zeros((R, c, c), dtype=np.float64)
        rhs = np.zeros((R, c), dtype=np.float64)
        for e in e_sel:
            li = local[int(edge_i[e])]
            lj = local[int(edge_j[e])]
            w_e = n_edge[:, e]
            wy = w_e * y[:, e]
            L[:, li, li] += w_e
            L[:, lj, lj] += w_e
            L[:, li, lj] -= w_e
            L[:, lj, li] -= w_e
            rhs[:, li] += wy
            rhs[:, lj] -= wy
        M_aug = np.zeros((R, c + 1, c + 1), dtype=np.float64)
        M_aug[:, :c, :c] = L
        M_aug[:, :c, c] = 1.0
        M_aug[:, c, :c] = 1.0
        rhs_aug = np.zeros((R, c + 1), dtype=np.float64)
        rhs_aug[:, :c] = rhs
        try:
            sol = np.linalg.solve(M_aug, rhs_aug[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            sol = np.zeros((R, c + 1), dtype=np.float64)
            for r in range(R):
                try:
                    sol[r] = np.linalg.lstsq(M_aug[r], rhs_aug[r], rcond=None)[0]
                except np.linalg.LinAlgError:
                    sol[r, :c] = 0.0
        a[:, nodes_arr] = sol[:, :c]

    inc = np.zeros((E, M), dtype=np.float64)
    inc[np.arange(E), edge_i] = 1.0
    inc[np.arange(E), edge_j] = 1.0
    pw = n_edge @ inc
    valid = comparable[None, :] & np.isfinite(D) & np.isfinite(a)
    pwv = np.where(valid, pw, 0.0)
    a_safe = np.where(np.isfinite(a), a, 0.0)
    num = np.sum(pwv * (np.where(np.isfinite(D), D, 0.0) - a_safe), axis=1)
    den = np.sum(pwv, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        L_std = np.where(den > 0.0, num / np.maximum(den, 1e-30), np.nan)
    scores = np.full((R, M), np.nan, dtype=np.float64)
    comp_valid = comparable[None, :] & np.isfinite(D) & np.isfinite(a) \
        & np.isfinite(L_std)[:, None]
    if comp_valid.any():
        scores = np.where(
            comp_valid,
            100.0 * np.clip(1.0 - (L_std[:, None] + a), 0.0, 100.0),
            scores)
    iso_valid = (~comparable)[None, :] & np.isfinite(D)
    if iso_valid.any():
        scores = np.where(
            iso_valid,
            100.0 * np.clip(1.0 - D, 0.0, 100.0),
            scores)
    return {"scores": scores, "D": D, "a": a, "L_std": L_std,
            "comparable": comparable, "n_edges": E,
            "components": components}


# --------------------------------------------------------------------------- #
# 阶段 3：切片诊断与发布
# --------------------------------------------------------------------------- #
def _holm_adjust(pvals: np.ndarray) -> np.ndarray:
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


def _paired_one_sided_p(gap: float, diff_boot: np.ndarray) -> tuple[float, float, float]:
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


def _empty_row_v19() -> dict[str, Any]:
    return {
        "model": None,
        "score": None, "temp_score": None, "precip_score": None,
        "temp_skill": None, "precip_skill": None,
        "qualified": False, "rank_eligible": False, "comparable": False,
        "extrap_share": 0.0, "d_daily_api_share": None,
        "rk": None, "tier": None, "tier_seq": None, "tied": False,
        "ci90": None, "rank_lo": None, "rank_hi": None,
        "champion_pct": None, "top1_pct": None, "top5_pct": None,
        "top10_pct": None, "p_top": None,
        "sig_vs_top": None, "p_vs_top": None, "p_adj_vs_top": None,
        "pairwise": {}, "l_star": None, "gap_to_perfect": None,
        "is_top": False, "composite_basis": "none",
        "temp_basis": "no_evidence", "precip_basis": "no_evidence",
        "coverage": 0.0, "cov_lead": 0.0, "acc_in_cov": None,
        "gap_inacc": None, "gap_missing": None,
        "cov_hT": 0.0, "cov_hP": 0.0, "cov_dT": 0.0, "cov_dP": 0.0,
        "coverage_temp": 0.0, "coverage_precip": 0.0,
        "w_miss": 1.0,
        "n_blocks": 0, "tenure_blocks": 0, "first_block": None,
        "horizon_days": 0, "lead_days": 0,
        "lead_min": None, "lead_max": None,
        "lead_temp_days": 0, "lead_rain_days": 0,
        "n_temp_targets": 0, "n_precip_targets": 0,
        "data_days": 0, "n_days": 0,
        "ci_width": None, "ci_degenerate": True,
        "ci_degenerate_reason": None, "ci_wide": False,
        "ci_wide_threshold": 20.0, "ci_unstable": False,
        "bootstrap_center_delta": None, "low_blocks": False,
        "risk_flags": [], "flags": [], "evidence_note": "", "evidence_short": "",
        "raw_score": None, "shrink_factor": 1.0,
        "ss_occ": None, "ss_amt": None,
        "precip_occurrence_skill": None, "precip_amount_skill": None,
        "precip_timing_skill": None, "precip_strict_skill": None,
        "precip_multi_skill": None, "precip_timing_gain": None,
        "temp_halves": None,
        "temp_equiv_mae": None, "precip_equiv_loss": None,
        "temp_equiv_mae_hourly": None, "temp_equiv_mae_daily": None,
        "precip_equiv_loss_hourly": None, "precip_equiv_loss_daily": None,
        "wet_q_share": None, "pofd": None, "pss": None,
        "grade_confusion": None,
        "n_better_sig": None, "n_worse_sig": None, "mdd_vs_top": None,
    }


def _publish_board_v19(
        point: np.ndarray, boot: np.ndarray | None, models: Sequence[str],
        cfg: V19Config, *, rankable: np.ndarray | None = None,
        comparable: np.ndarray | None = None
) -> dict[str, dict[str, Any]]:
    """单张榜发布：严格竞赛名次、90% 配对区间、与参考源配对差梯队。"""
    M = len(models)
    rows: dict[str, dict[str, Any]] = {m: _empty_row_v19() for m in models}
    for i, m in enumerate(models):
        rows[m]["model"] = m
    p = np.asarray(point, dtype=np.float64).reshape(M)
    valid = np.isfinite(p)
    if not valid.any():
        return rows
    elig = valid.copy() if rankable is None else (valid & np.asarray(rankable, bool))
    p_r = np.round(p, 2)
    has_boot = (boot is not None and boot.ndim == 2 and boot.shape[1] == M
                and boot.shape[0] >= 10)
    B = int(boot.shape[0]) if (has_boot and boot is not None) else 0
    boot_mat = (np.asarray(boot, dtype=np.float64) if has_boot
                else np.zeros((0, M)))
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
        r["comparable"] = bool(elig[i] if comparable is None else comparable[i])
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
    rank_mat = np.full((B, M), np.nan, dtype=np.float64)
    if has_boot:
        for b in range(B):
            finite = elig & np.isfinite(boot_mat[b])
            if not finite.any():
                continue
            vals_b = boot_mat[b]
            for i in np.flatnonzero(finite):
                rank_mat[b, i] = 1.0 + float(np.sum(vals_b[finite] > vals_b[i] + 1e-12))
    for i in order:
        r = rows[models[i]]
        r["rk"] = int(rk[i])
        if has_boot:
            rv = rank_mat[:, i]
            rv = rv[np.isfinite(rv)]
            if rv.size >= 10:
                rlo = int(math.floor(float(np.percentile(rv, lo_q))))
                rhi = int(math.ceil(float(np.percentile(rv, hi_q))))
                r["rank_lo"] = min(rlo, int(rk[i]))
                r["rank_hi"] = max(rhi, int(rk[i]))
            r["champion_pct"] = round(100.0 * float(np.mean(rank_mat[:, i] == 1.0)), 1)
            r["top1_pct"] = r["champion_pct"]
            r["p_top"] = r["champion_pct"]
            r["top5_pct"] = round(100.0 * float(np.mean(rank_mat[:, i] <= 5.0)), 1)
            r["top10_pct"] = round(100.0 * float(np.mean(rank_mat[:, i] <= 10.0)), 1)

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
            "vs_top_ci90": [round(float(lo), 2), round(float(hi), 2)],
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

    # 按序消除的梯队：与当前剩余最优者的配对差 90% 区间含 0 即同梯队。
    remaining = list(order)
    tier_idx = 0
    while remaining:
        ref = remaining[0]
        members = [ref]
        for cand in remaining[1:]:
            if not has_boot:
                break
            d = boot_mat[:, ref] - boot_mat[:, cand]
            d = d[np.isfinite(d)]
            if d.size < 10:
                continue
            lo, hi = np.percentile(d, [lo_q, hi_q])
            if lo <= 0.0 <= hi:
                members.append(cand)
        lab = _tier_label(tier_idx)
        for i in members:
            rows[models[i]]["tier"] = lab
            rows[models[i]]["tier_seq"] = tier_idx + 1
            rows[models[i]]["tied"] = bool(len(members) > 1)
        member_set = set(members)
        remaining = [x for x in remaining if x not in member_set]
        tier_idx += 1
    rows[models[leader]]["is_top"] = True
    return rows


def config_from_mapping(eval_cfg: Mapping[str, Any]) -> V19Config:
    """从 eval 配置字典构造 V19Config（配置是唯一入口）。"""
    def _g(key: str, default: Any) -> Any:
        v = eval_cfg.get(key, default)
        return default if v is None else v

    base = V19Config()

    def _windows(key: str, default):
        v = _g(key, default)
        try:
            out = tuple((int(x[0]), float(x[1])) for x in v)
            return out if out else default
        except (TypeError, ValueError, IndexError):
            return default

    def _thresholds(key: str, default):
        v = _g(key, default)
        try:
            out = tuple(tuple(float(y) for y in x) for x in v)
            return out if out else default
        except (TypeError, ValueError, IndexError):
            return default

    return V19Config(
        main_leads=int(_g("score_v19_main_leads", base.main_leads)),
        lead_half_life_days=float(_g("score_v19_lead_half_life_days",
                                     base.lead_half_life_days)),
        alpha_temp=float(_g("score_v19_alpha_temp", base.alpha_temp)),
        daily_track_weight=float(_g("score_v19_daily_track_weight",
                                    base.daily_track_weight)),
        temp_cap_c=float(_g("score_v19_temp_cap_c", base.temp_cap_c)),
        precip_window_weights=_windows("score_v19_precip_window_weights",
                                       base.precip_window_weights),
        precip_thresholds=_thresholds("score_v19_precip_thresholds",
                                      base.precip_thresholds),
        slot_hours=int(_g("score_v19_slot_hours", base.slot_hours)),
        lead_max_hours=int(_g("score_v19_lead_max_hours", base.lead_max_hours)),
        daily_min_hours=int(_g("score_v19_daily_min_hours", base.daily_min_hours)),
        daily_api_mode_min_share=float(_g("score_v19_daily_api_mode_min_share",
                                          base.daily_api_mode_min_share)),
        min_pair_days=int(_g("score_v19_min_pair_days", base.min_pair_days)),
        min_pair_blocks=int(_g("score_v19_min_pair_blocks", base.min_pair_blocks)),
        bootstrap_runs=int(_g("score_v19_bootstrap_runs", base.bootstrap_runs)),
        bootstrap_seed=int(_g("score_v19_bootstrap_seed", base.bootstrap_seed)),
        ci_level=float(_g("score_v19_ci_level", base.ci_level)),
        ci_wide_threshold=float(_g("score_v19_ci_wide_threshold",
                                   base.ci_wide_threshold)),
        short_sample_days=int(_g("score_v19_short_sample_days",
                                 base.short_sample_days)),
    )


def _wavg(vals: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """按权重对最后一维求均值（只对 mask 为真的带，权重归一）。"""
    vals = np.asarray(vals, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    w = np.asarray(weights, dtype=np.float64)
    wm = np.where(mask, w[None, :], 0.0)
    den = wm.sum(axis=1)
    num = np.sum(np.where(mask, vals, 0.0) * w[None, :], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.0, num / np.maximum(den, 1e-30), np.nan)


def _first_true(mask: np.ndarray) -> list[int | None]:
    out: list[int | None] = []
    for row in np.asarray(mask, dtype=bool):
        idx = np.flatnonzero(row)
        out.append(int(idx[0]) if idx.size else None)
    return out


def _last_true(mask: np.ndarray) -> np.ndarray:
    """每行最后一个 True 的下标 +1（无则 0）。"""
    m = np.asarray(mask, dtype=bool)
    out = np.zeros(m.shape[0], dtype=np.int32)
    for i in range(m.shape[0]):
        idx = np.flatnonzero(m[i])
        if idx.size:
            out[i] = int(idx[-1]) + 1
    return out


def _precip_metrics_from_counts(hits: np.ndarray, misses: np.ndarray,
                                fa: np.ndarray, cn: np.ndarray) -> dict[str, np.ndarray]:
    hits = np.asarray(hits, dtype=np.float64)
    misses = np.asarray(misses, dtype=np.float64)
    fa = np.asarray(fa, dtype=np.float64)
    cn = np.asarray(cn, dtype=np.float64)
    obs_wet = hits + misses
    fc_wet = hits + fa
    dry = fa + cn
    with np.errstate(invalid="ignore", divide="ignore"):
        pod = np.where(obs_wet > 0, hits / np.maximum(obs_wet, 1e-30), np.nan)
        far = np.where(fc_wet > 0, fa / np.maximum(fc_wet, 1e-30), np.nan)
        bias = np.where(obs_wet > 0, fc_wet / np.maximum(obs_wet, 1e-30), np.nan)
        pofd = np.where(dry > 0, fa / np.maximum(dry, 1e-30), np.nan)
        pss = np.where(np.isfinite(pod) & np.isfinite(pofd), pod - pofd, np.nan)
    return {"pod": pod, "far": far, "bias": bias, "pofd": pofd, "pss": pss}


def _rnd(v: Any, nd: int = 2) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def score_panel_v19(
        obs_maps: Mapping[str, Mapping[str, Any]],
        snapshots: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
        station_ids: Sequence[str], models: Sequence[str],
        start_dt: Any, end_dt: Any,
        blocks: Sequence[Mapping[str, Any]],
        cfg: V19Config | None = None,
        *, bootstrap: bool = True,
        bootstrap_runs: int | None = None,
        require_complete: bool = True) -> dict[str, Any]:
    """skill-v19 全部 51 张榜 + score_trend + 共享块权重 bootstrap。"""
    cfg = cfg or V19Config()
    model_list = list(models)
    station_list = list(station_ids)
    if not model_list:
        raise ValueError("models 不能为空")
    M = len(model_list)
    blocks_list = list(blocks)
    K = len(blocks_list)
    if K == 0:
        raise ValueError("v19 需要至少一个 7 天块")
    H = max(1, int(cfg.main_leads))
    cases = build_v19_answers(
        obs_maps, snapshots, station_list, model_list,
        start_dt, end_dt, blocks_list, cfg,
        require_complete=require_complete)
    n_days = int(cases["n_days"])
    block_of_day = np.asarray(cases["block_of_day"], dtype=np.int64)
    slots_per_day = int(cases["slots_per_day"])
    target_span_hour = int(cases["target_span_hour"])
    pi = cases["pi_by_band"]

    w_lead = cfg.lead_weights()[:H].astype(np.float64)
    if w_lead.size < H:
        w_lead = np.pad(w_lead, (0, H - w_lead.size), mode="constant")
    if float(w_lead.sum()) > 0:
        w_lead = w_lead / float(w_lead.sum())
    alpha = float(cfg.alpha_temp)
    wh, wd = cfg.track_weights()

    B = 0
    if bootstrap:
        B = max(0, int(cfg.bootstrap_runs if bootstrap_runs is None else bootstrap_runs))
    rng = np.random.default_rng(int(cfg.bootstrap_seed))
    block_w = rng.exponential(1.0, size=(B, K)) if B > 0 else np.zeros((0, K))
    w_mat = (np.vstack([np.ones((1, K), dtype=np.float64), block_w])
             if B > 0 else np.ones((1, K), dtype=np.float64))
    R = int(w_mat.shape[0])

    keys = [("T", "hourly"), ("P", "hourly"), ("T", "daily"), ("P", "daily")]
    presence: dict[tuple[str, str], dict[str, Any]] = {}
    for key in keys:
        tbl = cases["answers"][key]
        has_band = np.zeros((M, H), dtype=bool)
        days = np.zeros((M, n_days), dtype=bool)
        blocks_m = np.zeros((M, K), dtype=bool)
        n_ans = np.zeros(M, dtype=np.int64)
        if tbl["m"].size:
            m_arr = tbl["m"].astype(np.int64)
            band_arr = tbl["band"].astype(np.int64) - 1
            day_arr = tbl["day"].astype(np.int64)
            ok = (band_arr >= 0) & (band_arr < H) & (day_arr >= 0) & (day_arr < n_days)
            m_arr = m_arr[ok]
            band_arr = band_arr[ok]
            day_arr = day_arr[ok]
            if m_arr.size:
                has_band[m_arr, band_arr] = True
                days[m_arr, day_arr] = True
                blk_arr = block_of_day[day_arr]
                okb = blk_arr >= 0
                if okb.any():
                    blocks_m[m_arr[okb], blk_arr[okb]] = True
                n_ans = np.bincount(m_arr, minlength=M).astype(np.int64)
        presence[key] = {"has_band": has_band, "days": days,
                         "blocks": blocks_m, "n_answers": n_ans}

    # 答案表按 band 排序，切片时直接二分取子区间。
    for key in keys:
        tbl = cases["answers"][key]
        if tbl["m"].size:
            order = np.argsort(tbl["band"].astype(np.int16), kind="stable")
            for c in list(tbl.keys()):
                tbl[c] = tbl[c][order]

    S_point = {key: np.full((M, H), np.nan, dtype=np.float64) for key in keys}
    B_boot = ({key: np.full((B, M, H), np.nan, dtype=np.float64) for key in keys}
              if B > 0 else {key: np.zeros((0, M, H), dtype=np.float64) for key in keys})
    comp_slice = {key: np.zeros((M, H), dtype=bool) for key in keys}
    rank_slice = {key: np.zeros((M, H), dtype=bool) for key in keys}
    diag_slice: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for key in keys:
        diag_slice[key] = {
            "n": np.zeros((M, H), dtype=np.float64),
            "d_mean": np.full((M, H), np.nan, dtype=np.float64),
            "err_mean": np.full((M, H), np.nan, dtype=np.float64),
            "wet_share": np.full((M, H), np.nan, dtype=np.float64),
            "hits": np.zeros((M, H), dtype=np.int64),
            "misses": np.zeros((M, H), dtype=np.int64),
            "fa": np.zeros((M, H), dtype=np.int64),
            "cn": np.zeros((M, H), dtype=np.int64),
            "grade_conf": np.zeros((M, H, 36), dtype=np.int64),
            "days": np.zeros((M, H), dtype=np.int32),
            "blocks": np.zeros((M, H, K), dtype=bool),
        }

    for key in keys:
        e, tr = key
        tbl = cases["answers"][key]
        if tbl["m"].size == 0:
            continue
        bands = tbl["band"].astype(np.int64)
        span = target_span_hour if tr == "hourly" else n_days
        for b in range(1, H + 1):
            lo = int(np.searchsorted(bands, b, side="left"))
            hi = int(np.searchsorted(bands, b + 1, side="left"))
            if hi <= lo:
                continue
            bi = b - 1
            sub = {c: tbl[c][lo:hi] for c in tbl}
            stats = _slice_pair_stats(
                sub, M, K, block_of_day, slots_per_day, span)
            # 诊断统计（自有样本，不入分）
            m_arr = sub["m"].astype(np.int64)
            n_src = np.bincount(m_arr, minlength=M).astype(np.float64)
            diag_slice[key]["n"][:, bi] = n_src
            d_sum = np.bincount(m_arr, weights=sub["d"].astype(np.float64),
                                minlength=M)
            with np.errstate(invalid="ignore", divide="ignore"):
                diag_slice[key]["d_mean"][:, bi] = np.where(
                    n_src > 0, d_sum / np.maximum(n_src, 1e-30), np.nan)
            if e == "T":
                err_sum = np.bincount(m_arr, weights=sub["err"].astype(np.float64),
                                      minlength=M)
                with np.errstate(invalid="ignore", divide="ignore"):
                    diag_slice[key]["err_mean"][:, bi] = np.where(
                        n_src > 0, err_sum / np.maximum(n_src, 1e-30), np.nan)
            else:
                ow = sub["ow"].astype(bool)
                gf_col = "gf1" if tr == "hourly" else "gf"
                go_col = "go1" if tr == "hourly" else "go"
                gf = sub[gf_col].astype(np.int64)
                go = sub[go_col].astype(np.int64)
                wet_sum = np.bincount(m_arr, weights=ow.astype(np.float64),
                                      minlength=M)
                with np.errstate(invalid="ignore", divide="ignore"):
                    diag_slice[key]["wet_share"][:, bi] = np.where(
                        n_src > 0, wet_sum / np.maximum(n_src, 1e-30), np.nan)
                hits = ((go > 0) & (gf > 0)).astype(np.float64)
                misses = ((go > 0) & (gf == 0)).astype(np.float64)
                fa = ((go == 0) & (gf > 0)).astype(np.float64)
                cn = ((go == 0) & (gf == 0)).astype(np.float64)
                diag_slice[key]["hits"][:, bi] = np.bincount(
                    m_arr, weights=hits, minlength=M).astype(np.int64)
                diag_slice[key]["misses"][:, bi] = np.bincount(
                    m_arr, weights=misses, minlength=M).astype(np.int64)
                diag_slice[key]["fa"][:, bi] = np.bincount(
                    m_arr, weights=fa, minlength=M).astype(np.int64)
                diag_slice[key]["cn"][:, bi] = np.bincount(
                    m_arr, weights=cn, minlength=M).astype(np.int64)
                idx = m_arr * 36 + go * 6 + gf
                diag_slice[key]["grade_conf"][:, bi, :] = np.bincount(
                    idx, minlength=M * 36).reshape(M, 36)
            day_arr = sub["day"].astype(np.int64)
            md = np.unique(m_arr * max(1, n_days) + day_arr)
            diag_slice[key]["days"][:, bi] = np.bincount(
                md // max(1, n_days), minlength=M).astype(np.int32)
            blk_arr = block_of_day[day_arr]
            okb = blk_arr >= 0
            bmat = np.zeros((M, K), dtype=bool)
            if okb.any():
                bmat[m_arr[okb], blk_arr[okb]] = True
            diag_slice[key]["blocks"][:, bi, :] = bmat

            sol = _solve_slice_batch(stats, w_mat, M)
            scores = sol["scores"]
            S_point[key][:, bi] = scores[0]
            if B > 0:
                B_boot[key][:, :, bi] = scores[1:]
            comp = np.asarray(sol["comparable"], dtype=bool)
            comp_slice[key][:, bi] = comp
            elig = (comp
                    & (stats["paired_days_m"] >= int(cfg.min_pair_days))
                    & (stats["paired_blocks_m"] >= int(cfg.min_pair_blocks)))
            rank_slice[key][:, bi] = elig

    # ---- 合成各榜的点估计与 bootstrap 分数 ----
    has_T_h = presence[("T", "hourly")]["has_band"]
    has_P_h = presence[("P", "hourly")]["has_band"]
    has_T_d = presence[("T", "daily")]["has_band"]
    has_P_d = presence[("P", "daily")]["has_band"]
    zero = {}
    zero_b = {}
    for key in keys:
        zero[key] = np.where(presence[key]["has_band"], S_point[key], 0.0)
        if B > 0:
            zero_b[key] = np.where(presence[key]["has_band"][None, :, :],
                                   B_boot[key], 0.0)
        else:
            zero_b[key] = np.zeros((0, M, H), dtype=np.float64)

    def _avg_point(key: str) -> np.ndarray:
        return (zero[key] * w_lead[None, :]).sum(axis=1)

    def _avg_boot(key: str) -> np.ndarray:
        if B <= 0:
            return np.zeros((0, M), dtype=np.float64)
        return (zero_b[key] * w_lead[None, None, :]).sum(axis=2)

    avg_T_h = _avg_point(("T", "hourly"))
    avg_P_h = _avg_point(("P", "hourly"))
    avg_T_d = _avg_point(("T", "daily"))
    avg_P_d = _avg_point(("P", "daily"))
    avg_T_h_b = _avg_boot(("T", "hourly"))
    avg_P_h_b = _avg_boot(("P", "hourly"))
    avg_T_d_b = _avg_boot(("T", "daily"))
    avg_P_d_b = _avg_boot(("P", "daily"))

    hourly_present = (has_T_h | has_P_h).any(axis=1)
    daily_present = (has_T_d | has_P_d).any(axis=1)
    all_present = hourly_present | daily_present

    board_point: dict[str, np.ndarray] = {}
    board_boot: dict[str, np.ndarray | None] = {}
    board_temp: dict[str, np.ndarray] = {}
    board_precip: dict[str, np.ndarray] = {}
    board_rankable: dict[str, np.ndarray] = {}
    board_comparable: dict[str, np.ndarray] = {}
    board_extra: dict[str, dict[str, Any]] = {}

    def _set_main(name: str, point: np.ndarray, temp: np.ndarray,
                  precip: np.ndarray, boot: np.ndarray | None,
                  present: np.ndarray) -> None:
        p = np.where(present, point, np.nan)
        t = np.where(present, temp, np.nan)
        pr = np.where(present, precip, np.nan)
        board_point[name] = p
        board_temp[name] = t
        board_precip[name] = pr
        if B > 0 and boot is not None:
            board_boot[name] = np.where(present[None, :], boot, np.nan)
        else:
            board_boot[name] = None

    # hourly main
    _set_main("hourly", alpha * avg_T_h + (1.0 - alpha) * avg_P_h,
              avg_T_h, avg_P_h,
              (alpha * avg_T_h_b + (1.0 - alpha) * avg_P_h_b) if B > 0 else None,
              hourly_present)
    # daily main
    _set_main("daily", alpha * avg_T_d + (1.0 - alpha) * avg_P_d,
              avg_T_d, avg_P_d,
              (alpha * avg_T_d_b + (1.0 - alpha) * avg_P_d_b) if B > 0 else None,
              daily_present)
    # all main
    temp_all = wh * avg_T_h + wd * avg_T_d
    precip_all = wh * avg_P_h + wd * avg_P_d
    _set_main("all", alpha * temp_all + (1.0 - alpha) * precip_all,
              temp_all, precip_all,
              (alpha * (wh * avg_T_h_b + wd * avg_T_d_b)
               + (1.0 - alpha) * (wh * avg_P_h_b + wd * avg_P_d_b))
              if B > 0 else None,
              all_present)

    comp_any = {
        "hourly": ((comp_slice[("T", "hourly")] & has_T_h).any(axis=1)
                   | (comp_slice[("P", "hourly")] & has_P_h).any(axis=1)),
        "daily": ((comp_slice[("T", "daily")] & has_T_d).any(axis=1)
                  | (comp_slice[("P", "daily")] & has_P_d).any(axis=1)),
        "all": ((comp_slice[("T", "hourly")] & has_T_h).any(axis=1)
                | (comp_slice[("P", "hourly")] & has_P_h).any(axis=1)
                | (comp_slice[("T", "daily")] & has_T_d).any(axis=1)
                | (comp_slice[("P", "daily")] & has_P_d).any(axis=1)),
    }
    for name in MAIN_NAMES:
        board_comparable[name] = comp_any[name]
        board_rankable[name] = comp_any[name] & np.isfinite(board_point[name])

    # 分时效榜
    for bi in range(H):
        b = bi + 1
        # hourly:Nd
        hp = has_T_h[:, bi] | has_P_h[:, bi]
        hb_score = alpha * zero[("T", "hourly")][:, bi] \
            + (1.0 - alpha) * zero[("P", "hourly")][:, bi]
        hb_temp = zero[("T", "hourly")][:, bi]
        hb_precip = zero[("P", "hourly")][:, bi]
        name = f"hourly:{b}d"
        board_point[name] = np.where(hp, hb_score, np.nan)
        board_temp[name] = np.where(hp, hb_temp, np.nan)
        board_precip[name] = np.where(hp, hb_precip, np.nan)
        if B > 0:
            hb_b = (alpha * zero_b[("T", "hourly")][:, :, bi]
                    + (1.0 - alpha) * zero_b[("P", "hourly")][:, :, bi])
            board_boot[name] = np.where(hp[None, :], hb_b, np.nan)
        else:
            board_boot[name] = None
        # 资格：所有有作答的要素切片都必须满足样本门；至少一个要素有作答。
        elig = hp.copy()
        for e_key, has_arr in ((("T", "hourly"), has_T_h),
                               (("P", "hourly"), has_P_h)):
            has_e = has_arr[:, bi]
            elig &= (~has_e) | rank_slice[e_key][:, bi]
        comp = hp.copy()
        for e_key, has_arr in ((("T", "hourly"), has_T_h),
                               (("P", "hourly"), has_P_h)):
            has_e = has_arr[:, bi]
            comp &= (~has_e) | comp_slice[e_key][:, bi]
        board_rankable[name] = elig & np.isfinite(board_point[name])
        board_comparable[name] = comp

        # daily:Nd
        dp = has_T_d[:, bi] | has_P_d[:, bi]
        db_score = alpha * zero[("T", "daily")][:, bi] \
            + (1.0 - alpha) * zero[("P", "daily")][:, bi]
        db_temp = zero[("T", "daily")][:, bi]
        db_precip = zero[("P", "daily")][:, bi]
        name = f"daily:{b}d"
        board_point[name] = np.where(dp, db_score, np.nan)
        board_temp[name] = np.where(dp, db_temp, np.nan)
        board_precip[name] = np.where(dp, db_precip, np.nan)
        if B > 0:
            db_b = (alpha * zero_b[("T", "daily")][:, :, bi]
                    + (1.0 - alpha) * zero_b[("P", "daily")][:, :, bi])
            board_boot[name] = np.where(dp[None, :], db_b, np.nan)
        else:
            board_boot[name] = None
        elig = dp.copy()
        for e_key, has_arr in ((("T", "daily"), has_T_d),
                               (("P", "daily"), has_P_d)):
            has_e = has_arr[:, bi]
            elig &= (~has_e) | rank_slice[e_key][:, bi]
        comp = dp.copy()
        for e_key, has_arr in ((("T", "daily"), has_T_d),
                               (("P", "daily"), has_P_d)):
            has_e = has_arr[:, bi]
            comp &= (~has_e) | comp_slice[e_key][:, bi]
        board_rankable[name] = elig & np.isfinite(board_point[name])
        board_comparable[name] = comp

        # all:Nd（两轨缺一即缺）
        both = hp & dp
        hb_full = alpha * zero[("T", "hourly")][:, bi] \
            + (1.0 - alpha) * zero[("P", "hourly")][:, bi]
        db_full = alpha * zero[("T", "daily")][:, bi] \
            + (1.0 - alpha) * zero[("P", "daily")][:, bi]
        ab_score = wh * hb_full + wd * db_full
        ab_temp = wh * zero[("T", "hourly")][:, bi] + wd * zero[("T", "daily")][:, bi]
        ab_precip = wh * zero[("P", "hourly")][:, bi] + wd * zero[("P", "daily")][:, bi]
        name = f"all:{b}d"
        board_point[name] = np.where(both, ab_score, np.nan)
        board_temp[name] = np.where(both, ab_temp, np.nan)
        board_precip[name] = np.where(both, ab_precip, np.nan)
        if B > 0:
            hb_b = (alpha * zero_b[("T", "hourly")][:, :, bi]
                    + (1.0 - alpha) * zero_b[("P", "hourly")][:, :, bi])
            db_b = (alpha * zero_b[("T", "daily")][:, :, bi]
                    + (1.0 - alpha) * zero_b[("P", "daily")][:, :, bi])
            board_boot[name] = np.where(both[None, :],
                                        wh * hb_b + wd * db_b, np.nan)
        else:
            board_boot[name] = None
        elig = both.copy()
        comp = both.copy()
        for e_key, has_arr in ((("T", "hourly"), has_T_h),
                               (("P", "hourly"), has_P_h),
                               (("T", "daily"), has_T_d),
                               (("P", "daily"), has_P_d)):
            has_e = has_arr[:, bi]
            elig &= (~has_e) | rank_slice[e_key][:, bi]
            comp &= (~has_e) | comp_slice[e_key][:, bi]
        board_rankable[name] = elig & np.isfinite(board_point[name])
        board_comparable[name] = comp

    # ---- 覆盖/诊断/行内附加字段 ----
    cov_hT = has_T_h @ w_lead
    cov_hP = has_P_h @ w_lead
    cov_dT = has_T_d @ w_lead
    cov_dP = has_P_d @ w_lead
    C_h = (has_T_h | has_P_h) @ w_lead
    C_d = (has_T_d | has_P_d) @ w_lead
    C_all = (has_T_h | has_P_h | has_T_d | has_P_d) @ w_lead

    days_T_h = presence[("T", "hourly")]["days"]
    days_P_h = presence[("P", "hourly")]["days"]
    days_T_d = presence[("T", "daily")]["days"]
    days_P_d = presence[("P", "daily")]["days"]
    blocks_T_h = presence[("T", "hourly")]["blocks"]
    blocks_P_h = presence[("P", "hourly")]["blocks"]
    blocks_T_d = presence[("T", "daily")]["blocks"]
    blocks_P_d = presence[("P", "daily")]["blocks"]

    # 各切片自身物理等效与降水诊断
    err_T_h = diag_slice[("T", "hourly")]["err_mean"]
    err_T_d = diag_slice[("T", "daily")]["err_mean"]
    d_P_h = diag_slice[("P", "hourly")]["d_mean"]
    d_P_d = diag_slice[("P", "daily")]["d_mean"]
    n_T_h = diag_slice[("T", "hourly")]["n"]
    n_T_d = diag_slice[("T", "daily")]["n"]
    n_P_h = diag_slice[("P", "hourly")]["n"]
    n_P_d = diag_slice[("P", "daily")]["n"]

    def _equiv_track(err: np.ndarray, n_arr: np.ndarray) -> np.ndarray:
        return _wavg(err, n_arr > 0, w_lead)

    temp_equiv_h = _equiv_track(err_T_h, n_T_h)
    temp_equiv_d = _equiv_track(err_T_d, n_T_d)
    precip_equiv_h = _equiv_track(d_P_h, n_P_h)
    precip_equiv_d = _equiv_track(d_P_d, n_P_d)

    def _combine_tracks(hv: np.ndarray, dv: np.ndarray) -> np.ndarray:
        out = np.full(M, np.nan, dtype=np.float64)
        both = np.isfinite(hv) & np.isfinite(dv)
        only_h = np.isfinite(hv) & ~np.isfinite(dv)
        only_d = ~np.isfinite(hv) & np.isfinite(dv)
        out[both] = wh * hv[both] + wd * dv[both]
        out[only_h] = hv[only_h]
        out[only_d] = dv[only_d]
        return out

    def _precip_counts_main(which: str) -> dict[str, np.ndarray]:
        keys_use = ([("P", "hourly")] if which == "hourly"
                    else [("P", "daily")] if which == "daily"
                    else [("P", "hourly"), ("P", "daily")])
        hits = np.zeros(M, dtype=np.float64)
        misses = np.zeros(M, dtype=np.float64)
        fa = np.zeros(M, dtype=np.float64)
        cn = np.zeros(M, dtype=np.float64)
        n_tot = np.zeros(M, dtype=np.float64)
        wet_sum = np.zeros(M, dtype=np.float64)
        gc = np.zeros((M, 36), dtype=np.float64)
        pi_num = np.zeros(M, dtype=np.float64)
        pi_den = np.zeros(M, dtype=np.float64)
        for key in keys_use:
            dg = diag_slice[key]
            hits += dg["hits"].sum(axis=1)
            misses += dg["misses"].sum(axis=1)
            fa += dg["fa"].sum(axis=1)
            cn += dg["cn"].sum(axis=1)
            n_tot += dg["n"].sum(axis=1)
            wet_sum += np.nansum(dg["wet_share"] * dg["n"], axis=1)
            gc += dg["grade_conf"].sum(axis=1)
            pi_arr = pi["1h"] if key[1] == "hourly" else pi["24h"]
            for bi in range(H):
                pi_num += dg["n"][:, bi] * pi_arr[bi]
                pi_den += dg["n"][:, bi]
        met = _precip_metrics_from_counts(hits, misses, fa, cn)
        with np.errstate(invalid="ignore", divide="ignore"):
            wet_share = np.where(n_tot > 0, wet_sum / np.maximum(n_tot, 1e-30), np.nan)
            pi_ref = np.where(pi_den > 0, pi_num / np.maximum(pi_den, 1e-30), np.nan)
        return {**met, "hits": hits, "misses": misses, "fa": fa, "cn": cn,
                "n": n_tot, "wet_q_share": wet_share, "pi_ref": pi_ref,
                "grade_conf": gc}

    def _precip_counts_slice(which: str, bi: int) -> dict[str, np.ndarray]:
        keys_use = ([("P", "hourly")] if which == "hourly"
                    else [("P", "daily")] if which == "daily"
                    else [("P", "hourly"), ("P", "daily")])
        hits = np.zeros(M, dtype=np.float64)
        misses = np.zeros(M, dtype=np.float64)
        fa = np.zeros(M, dtype=np.float64)
        cn = np.zeros(M, dtype=np.float64)
        n_tot = np.zeros(M, dtype=np.float64)
        wet_sum = np.zeros(M, dtype=np.float64)
        gc = np.zeros((M, 36), dtype=np.float64)
        pi_num = np.zeros(M, dtype=np.float64)
        pi_den = np.zeros(M, dtype=np.float64)
        for key in keys_use:
            dg = diag_slice[key]
            hits += dg["hits"][:, bi]
            misses += dg["misses"][:, bi]
            fa += dg["fa"][:, bi]
            cn += dg["cn"][:, bi]
            n_tot += dg["n"][:, bi]
            wet_sum += np.where(dg["n"][:, bi] > 0,
                                dg["wet_share"][:, bi] * dg["n"][:, bi], 0.0)
            gc += dg["grade_conf"][:, bi, :]
            pi_arr = pi["1h"] if key[1] == "hourly" else pi["24h"]
            pi_num += dg["n"][:, bi] * pi_arr[bi]
            pi_den += dg["n"][:, bi]
        met = _precip_metrics_from_counts(hits, misses, fa, cn)
        with np.errstate(invalid="ignore", divide="ignore"):
            wet_share = np.where(n_tot > 0, wet_sum / np.maximum(n_tot, 1e-30), np.nan)
            pi_ref = np.where(pi_den > 0, pi_num / np.maximum(pi_den, 1e-30), np.nan)
        return {**met, "hits": hits, "misses": misses, "fa": fa, "cn": cn,
                "n": n_tot, "wet_q_share": wet_share, "pi_ref": pi_ref,
                "grade_conf": gc}

    def _main_extra(name: str) -> dict[str, Any]:
        if name == "hourly":
            cov = C_h
            days_any = days_T_h | days_P_h
            blocks_any = blocks_T_h | blocks_P_h
            has_any = has_T_h | has_P_h
            has_T_any = has_T_h
            has_P_any = has_P_h
            cov_temp = cov_hT
            cov_precip = cov_hP
            temph, tempd = temp_equiv_h, temp_equiv_d
            prh, prd = precip_equiv_h, precip_equiv_d
            pcount = _precip_counts_main("hourly")
            temp_eq = temp_equiv_h
            precip_eq = precip_equiv_h
            n_t_tgt = has_T_h.sum(axis=1).astype(np.int64)
            n_p_tgt = has_P_h.sum(axis=1).astype(np.int64)
        elif name == "daily":
            cov = C_d
            days_any = days_T_d | days_P_d
            blocks_any = blocks_T_d | blocks_P_d
            has_any = has_T_d | has_P_d
            has_T_any = has_T_d
            has_P_any = has_P_d
            cov_temp = cov_dT
            cov_precip = cov_dP
            temph, tempd = temp_equiv_h, temp_equiv_d
            prh, prd = precip_equiv_h, precip_equiv_d
            pcount = _precip_counts_main("daily")
            temp_eq = temp_equiv_d
            precip_eq = precip_equiv_d
            n_t_tgt = has_T_d.sum(axis=1).astype(np.int64)
            n_p_tgt = has_P_d.sum(axis=1).astype(np.int64)
        else:
            cov = C_all
            days_any = days_T_h | days_P_h | days_T_d | days_P_d
            blocks_any = blocks_T_h | blocks_P_h | blocks_T_d | blocks_P_d
            has_any = has_T_h | has_P_h | has_T_d | has_P_d
            has_T_any = has_T_h | has_T_d
            has_P_any = has_P_h | has_P_d
            cov_temp = wh * cov_hT + wd * cov_dT
            cov_precip = wh * cov_hP + wd * cov_dP
            temph, tempd = temp_equiv_h, temp_equiv_d
            prh, prd = precip_equiv_h, precip_equiv_d
            pcount = _precip_counts_main("all")
            temp_eq = _combine_tracks(temp_equiv_h, temp_equiv_d)
            precip_eq = _combine_tracks(precip_equiv_h, precip_equiv_d)
            n_t_tgt = (has_T_h | has_T_d).sum(axis=1).astype(np.int64)
            n_p_tgt = (has_P_h | has_P_d).sum(axis=1).astype(np.int64)
        fm = _first_true(has_any)
        lead_min = [x + 1 if x is not None else None for x in fm]
        return {
            "coverage": cov,
            "cov_hT": cov_hT, "cov_hP": cov_hP,
            "cov_dT": cov_dT, "cov_dP": cov_dP,
            "coverage_temp": cov_temp, "coverage_precip": cov_precip,
            "data_days": days_any.sum(axis=1).astype(np.int64),
            "n_blocks": blocks_any.sum(axis=1).astype(np.int64),
            "first_block": _first_true(blocks_any),
            "horizon_days": _last_true(has_any),
            "lead_min": lead_min,
            "lead_max": _last_true(has_any),
            "lead_temp_days": _last_true(has_T_any),
            "lead_rain_days": _last_true(has_P_any),
            "n_temp_targets": n_t_tgt,
            "n_precip_targets": n_p_tgt,
            "temp_equiv_mae": temp_eq,
            "temp_equiv_mae_hourly": temph,
            "temp_equiv_mae_daily": tempd,
            "precip_equiv_loss": precip_eq,
            "precip_equiv_loss_hourly": prh,
            "precip_equiv_loss_daily": prd,
            "wet_q_share": pcount["wet_q_share"],
            "pi_ref": pcount["pi_ref"],
            "pod": pcount["pod"], "far": pcount["far"],
            "bias": pcount["bias"], "pofd": pcount["pofd"],
            "pss": pcount["pss"],
            "grade_conf": pcount["grade_conf"],
            "has_T": has_T_any.any(axis=1),
            "has_P": has_P_any.any(axis=1),
            "is_main": True,
        }

    def _slice_extra(name: str, trk: str, bi: int) -> dict[str, Any]:
        b = bi + 1
        if trk == "hourly":
            has_any = has_T_h[:, bi] | has_P_h[:, bi]
            has_T_any = has_T_h[:, bi]
            has_P_any = has_P_h[:, bi]
            blocks_any = (diag_slice[("T", "hourly")]["blocks"][:, bi, :]
                          | diag_slice[("P", "hourly")]["blocks"][:, bi, :])
            cov_temp = has_T_h[:, bi].astype(np.float64)
            cov_precip = has_P_h[:, bi].astype(np.float64)
            days_any = np.maximum(diag_slice[("T", "hourly")]["days"][:, bi],
                                  diag_slice[("P", "hourly")]["days"][:, bi])
            temph = diag_slice[("T", "hourly")]["err_mean"][:, bi]
            tempd = np.full(M, np.nan)
            prh = diag_slice[("P", "hourly")]["d_mean"][:, bi]
            prd = np.full(M, np.nan)
            temp_eq = temph
            precip_eq = prh
            pcount = _precip_counts_slice("hourly", bi)
            n_t_tgt = has_T_h[:, bi].astype(np.int64)
            n_p_tgt = has_P_h[:, bi].astype(np.int64)
        elif trk == "daily":
            has_any = has_T_d[:, bi] | has_P_d[:, bi]
            has_T_any = has_T_d[:, bi]
            has_P_any = has_P_d[:, bi]
            blocks_any = (diag_slice[("T", "daily")]["blocks"][:, bi, :]
                          | diag_slice[("P", "daily")]["blocks"][:, bi, :])
            cov_temp = has_T_d[:, bi].astype(np.float64)
            cov_precip = has_P_d[:, bi].astype(np.float64)
            days_any = np.maximum(diag_slice[("T", "daily")]["days"][:, bi],
                                  diag_slice[("P", "daily")]["days"][:, bi])
            temph = np.full(M, np.nan)
            tempd = diag_slice[("T", "daily")]["err_mean"][:, bi]
            prh = np.full(M, np.nan)
            prd = diag_slice[("P", "daily")]["d_mean"][:, bi]
            temp_eq = tempd
            precip_eq = prd
            pcount = _precip_counts_slice("daily", bi)
            n_t_tgt = has_T_d[:, bi].astype(np.int64)
            n_p_tgt = has_P_d[:, bi].astype(np.int64)
        else:
            has_any = ((has_T_h[:, bi] | has_P_h[:, bi])
                       & (has_T_d[:, bi] | has_P_d[:, bi]))
            has_T_any = has_T_h[:, bi] | has_T_d[:, bi]
            has_P_any = has_P_h[:, bi] | has_P_d[:, bi]
            blocks_any = (diag_slice[("T", "hourly")]["blocks"][:, bi, :]
                          | diag_slice[("P", "hourly")]["blocks"][:, bi, :]
                          | diag_slice[("T", "daily")]["blocks"][:, bi, :]
                          | diag_slice[("P", "daily")]["blocks"][:, bi, :])
            cov_temp = wh * has_T_h[:, bi] + wd * has_T_d[:, bi]
            cov_precip = wh * has_P_h[:, bi] + wd * has_P_d[:, bi]
            days_any = np.maximum.reduce([
                diag_slice[("T", "hourly")]["days"][:, bi],
                diag_slice[("P", "hourly")]["days"][:, bi],
                diag_slice[("T", "daily")]["days"][:, bi],
                diag_slice[("P", "daily")]["days"][:, bi]])
            temph = diag_slice[("T", "hourly")]["err_mean"][:, bi]
            tempd = diag_slice[("T", "daily")]["err_mean"][:, bi]
            prh = diag_slice[("P", "hourly")]["d_mean"][:, bi]
            prd = diag_slice[("P", "daily")]["d_mean"][:, bi]
            temp_eq = _combine_tracks(temph, tempd)
            precip_eq = _combine_tracks(prh, prd)
            pcount = _precip_counts_slice("all", bi)
            n_t_tgt = has_T_any.astype(np.int64)
            n_p_tgt = has_P_any.astype(np.int64)
        present = np.isfinite(board_point[name])
        cov = np.where(present, 1.0, 0.0)
        # 对 all:Nd 覆盖指标用实际要素存在性（保持四列语义）
        if trk == "all":
            cov_hT = has_T_h[:, bi].astype(np.float64)
            cov_hP = has_P_h[:, bi].astype(np.float64)
            cov_dT = has_T_d[:, bi].astype(np.float64)
            cov_dP = has_P_d[:, bi].astype(np.float64)
        elif trk == "hourly":
            cov_hT = has_T_h[:, bi].astype(np.float64)
            cov_hP = has_P_h[:, bi].astype(np.float64)
            cov_dT = has_T_d[:, bi].astype(np.float64)
            cov_dP = has_P_d[:, bi].astype(np.float64)
        else:
            cov_hT = has_T_h[:, bi].astype(np.float64)
            cov_hP = has_P_h[:, bi].astype(np.float64)
            cov_dT = has_T_d[:, bi].astype(np.float64)
            cov_dP = has_P_d[:, bi].astype(np.float64)
        return {
            "coverage": cov,
            "cov_hT": cov_hT, "cov_hP": cov_hP,
            "cov_dT": cov_dT, "cov_dP": cov_dP,
            "coverage_temp": cov_temp, "coverage_precip": cov_precip,
            "data_days": days_any.astype(np.int64),
            "n_blocks": blocks_any.sum(axis=1).astype(np.int64),
            "first_block": _first_true(blocks_any),
            "horizon_days": np.where(present, b, 0).astype(np.int64),
            "lead_min": np.where(present, b, 0).astype(np.int64),
            "lead_max": np.where(present, b, 0).astype(np.int64),
            "lead_temp_days": np.where(present & has_T_any, b, 0).astype(np.int64),
            "lead_rain_days": np.where(present & has_P_any, b, 0).astype(np.int64),
            "n_temp_targets": n_t_tgt,
            "n_precip_targets": n_p_tgt,
            "temp_equiv_mae": temp_eq,
            "temp_equiv_mae_hourly": temph,
            "temp_equiv_mae_daily": tempd,
            "precip_equiv_loss": precip_eq,
            "precip_equiv_loss_hourly": prh,
            "precip_equiv_loss_daily": prd,
            "wet_q_share": pcount["wet_q_share"],
            "pi_ref": pcount["pi_ref"],
            "pod": pcount["pod"], "far": pcount["far"],
            "bias": pcount["bias"], "pofd": pcount["pofd"],
            "pss": pcount["pss"],
            "grade_conf": pcount["grade_conf"],
            "has_T": has_T_any.astype(bool),
            "has_P": has_P_any.astype(bool),
            "is_main": False,
        }

    for name in MAIN_NAMES:
        board_extra[name] = _main_extra(name)
    for trk in ("hourly", "daily", "all"):
        for bi in range(H):
            name = f"{trk}:{bi + 1}d"
            board_extra[name] = _slice_extra(name, trk, bi)

    daily_api_share = cases["meta"].get("daily_api_share") or {}
    boards: dict[str, dict[str, dict[str, Any]]] = {}
    for name in ["all", "hourly", "daily"] + [
            f"{trk}:{bi}d" for trk in ("hourly", "daily", "all")
            for bi in range(1, H + 1)]:
        rows = _publish_board_v19(
            board_point[name],
            board_boot.get(name),
            model_list, cfg,
            rankable=board_rankable.get(name),
            comparable=board_comparable.get(name))
        ex = board_extra[name]
        for i, m in enumerate(model_list):
            r = rows[m]
            r["temp_score"] = _rnd(board_temp[name][i], 2)
            r["precip_score"] = _rnd(board_precip[name][i], 2)
            r["temp_skill"] = r["temp_score"]
            r["precip_skill"] = r["precip_score"]
            r["raw_score"] = r["score"]
            r["shrink_factor"] = 1.0
            r["extrap_share"] = 0.0
            r["l_star"] = None
            r["ci_wide_threshold"] = float(cfg.ci_wide_threshold)
            cov = float(ex["coverage"][i])
            r["coverage"] = round(cov, 4)
            r["cov_lead"] = round(cov, 4)
            r["cov_hT"] = round(float(ex["cov_hT"][i]), 4)
            r["cov_hP"] = round(float(ex["cov_hP"][i]), 4)
            r["cov_dT"] = round(float(ex["cov_dT"][i]), 4)
            r["cov_dP"] = round(float(ex["cov_dP"][i]), 4)
            r["coverage_temp"] = round(float(ex["coverage_temp"][i]), 4)
            r["coverage_precip"] = round(float(ex["coverage_precip"][i]), 4)
            r["w_miss"] = round(1.0 - cov, 4)
            sc = r["score"]
            if sc is not None and cov > 0:
                a_val = float(sc) / cov
                r["acc_in_cov"] = round(a_val, 2)
                r["gap_inacc"] = round(max(0.0, 100.0 * cov - float(sc)), 2)
                r["gap_missing"] = round((1.0 - cov) * 100.0, 2)
            elif ex["is_main"]:
                r["acc_in_cov"] = None
                r["gap_inacc"] = None
                r["gap_missing"] = round((1.0 - cov) * 100.0, 2)
            else:
                r["acc_in_cov"] = None
                r["gap_inacc"] = None
                r["gap_missing"] = 100.0 if sc is None else 0.0
            r["data_days"] = int(ex["data_days"][i])
            r["n_days"] = int(ex["data_days"][i])
            r["n_blocks"] = int(ex["n_blocks"][i])
            r["tenure_blocks"] = int(ex["n_blocks"][i])
            r["first_block"] = ex["first_block"][i]
            r["horizon_days"] = int(ex["horizon_days"][i])
            r["lead_days"] = int(ex["horizon_days"][i])
            lm = ex["lead_min"][i]
            lx = ex["lead_max"][i]
            r["lead_min"] = int(lm) if lm not in (None, 0) else None
            r["lead_max"] = int(lx) if lx not in (None, 0) else None
            r["lead_temp_days"] = int(ex["lead_temp_days"][i])
            r["lead_rain_days"] = int(ex["lead_rain_days"][i])
            r["n_temp_targets"] = int(ex["n_temp_targets"][i])
            r["n_precip_targets"] = int(ex["n_precip_targets"][i])
            r["temp_equiv_mae"] = _rnd(ex["temp_equiv_mae"][i], 4)
            r["temp_equiv_mae_hourly"] = _rnd(ex["temp_equiv_mae_hourly"][i], 4)
            r["temp_equiv_mae_daily"] = _rnd(ex["temp_equiv_mae_daily"][i], 4)
            r["precip_equiv_loss"] = _rnd(ex["precip_equiv_loss"][i], 4)
            r["precip_equiv_loss_hourly"] = _rnd(
                ex["precip_equiv_loss_hourly"][i], 4)
            r["precip_equiv_loss_daily"] = _rnd(
                ex["precip_equiv_loss_daily"][i], 4)
            wet = ex["wet_q_share"][i]
            r["wet_q_share"] = _rnd(wet, 4)
            r["pod"] = _rnd(ex["pod"][i], 3)
            r["far"] = _rnd(ex["far"][i], 3)
            r["bias"] = _rnd(ex["bias"][i], 3)
            r["pofd"] = _rnd(ex["pofd"][i], 3)
            r["pss"] = _rnd(ex["pss"][i], 3)
            gc = ex["grade_conf"][i]
            if np.isfinite(gc).all() and float(gc.sum()) > 0:
                r["grade_confusion"] = [[int(round(float(gc[k * 6 + j])))
                                         for j in range(6)] for k in range(6)]
            else:
                r["grade_confusion"] = None
            has_T = bool(ex["has_T"][i])
            has_P = bool(ex["has_P"][i])
            if sc is not None:
                r["composite_basis"] = "measured"
            r["temp_basis"] = "measured" if has_T else "no_evidence"
            r["precip_basis"] = "measured" if has_P else "no_evidence"
            if name == "all":
                r["d_daily_api_share"] = daily_api_share.get(m)
            elif name in ("daily",) or name.startswith("daily:") \
                    or name.startswith("all:"):
                r["d_daily_api_share"] = daily_api_share.get(m)
            else:
                r["d_daily_api_share"] = None

            flags: list[str] = []
            data_days = int(ex["data_days"][i])
            if data_days < int(cfg.short_sample_days):
                flags.append("short_sample")
            if ex["is_main"]:
                if (cov < 0.5 or (0 < int(ex["horizon_days"][i]) < 4)):
                    flags.append("short_horizon")
            if not (has_T and has_P):
                flags.append("element_missing")
            if int(ex["n_blocks"][i]) < int(cfg.min_pair_blocks):
                flags.append("low_blocks")
            if not bool(r.get("rank_eligible")):
                flags.append("rank_not_eligible")
            wet_v = ex["wet_q_share"][i]
            pi_v = ex["pi_ref"][i]
            if (np.isfinite(wet_v) and np.isfinite(pi_v) and pi_v > 0
                    and (wet_v < 0.5 * pi_v or wet_v > 2.0 * pi_v)):
                flags.append("selective_rain")
            r["flags"] = flags
            r["risk_flags"] = flags
            r["low_blocks"] = "low_blocks" in flags
            if not r.get("comparable"):
                r["evidence_short"] = "证据不可比"
                r["evidence_note"] = "与主要参评源缺少共同题目；发布自身损失分但不赋名次"
            elif not r.get("rank_eligible"):
                r["evidence_short"] = "样本少（该时效）"
                r["evidence_note"] = "共同题日期数或块数未达排序资格门；分数照常发布"
            elif flags:
                r["evidence_short"] = ",".join(flags)
                r["evidence_note"] = "；".join(flags)
            else:
                r["evidence_short"] = "合格"
                r["evidence_note"] = "合格"
        # 只发布在该榜有作答的源（分时效榜：该带有作答的源；主榜：有数据的源）
        present = np.isfinite(board_point[name])
        boards[name] = {m: rows[m] for i, m in enumerate(model_list) if present[i]}

    for m, r in boards["all"].items():
        hs = (boards["hourly"].get(m) or {}).get("score")
        ds = (boards["daily"].get(m) or {}).get("score")
        r["hourly_score"] = hs
        r["daily_score"] = ds
        r["track_gap"] = (round(hs - ds, 2)
                          if hs is not None and ds is not None else None)

    # score_trend 直接读取分时效榜同一字段（逐位一致）
    trend: dict[str, Any] = {}
    for trk in ("all", "hourly", "daily"):
        dims: dict[str, dict[str, dict[str, float | None]]] = {
            "overall": {}, "temp": {}, "precip": {}}
        for m in model_list:
            d_o: dict[str, float | None] = {}
            d_t: dict[str, float | None] = {}
            d_p: dict[str, float | None] = {}
            for b in range(1, H + 1):
                row = boards[f"{trk}:{b}d"].get(m)
                bk = f"{b}d"
                d_o[bk] = row["score"] if row is not None else None
                d_t[bk] = row["temp_score"] if row is not None else None
                d_p[bk] = row["precip_score"] if row is not None else None
            dims["overall"][m] = d_o
            dims["temp"][m] = d_t
            dims["precip"][m] = d_p
        trend[trk] = dims

    # 维度方差份额与 alpha 敏感性
    fin = np.isfinite(board_point["all"]) & np.isfinite(board_temp["all"]) \
        & np.isfinite(board_precip["all"])
    if fin.sum() >= 2:
        st = float(np.std(board_temp["all"][fin]))
        sp = float(np.std(board_precip["all"][fin]))
        share_t = st / (st + sp) if st + sp > 1e-12 else 0.5
        dim_share = {"temp_share": round(share_t, 4),
                     "precip_share": round(1.0 - share_t, 4),
                     "temp_sd": round(st, 3), "precip_sd": round(sp, 3)}
    else:
        dim_share = {"temp_share": None, "precip_share": None}
    alpha_sens: list[dict[str, Any]] = []
    for a_val in (0.3, 0.5, 0.7):
        sm: dict[str, float | None] = {}
        for i, m in enumerate(model_list):
            if np.isfinite(board_point["all"][i]) \
                    and np.isfinite(board_temp["all"][i]) \
                    and np.isfinite(board_precip["all"][i]):
                sm[m] = round(float(a_val * board_temp["all"][i]
                                    + (1.0 - a_val) * board_precip["all"][i]), 4)
            else:
                sm[m] = None
        alpha_sens.append({"alpha": a_val, "scores": sm})

    # 连通分量披露
    pairwise_connected: dict[str, Any] = {
        "slices": {},
        "n_models": M,
    }
    isolated_any: set[str] = set()
    for key in keys:
        for bi in range(H):
            comp = comp_slice[key][:, bi]
            iso = [model_list[i] for i in range(M)
                   if presence[key]["has_band"][i, bi] and not comp[i]]
            if iso:
                isolated_any.update(iso)
                pairwise_connected["slices"].setdefault(
                    f"{key[0]}:{key[1]}:{bi + 1}d", iso)
    pairwise_connected["isolated"] = sorted(isolated_any)

    meta_score_v19 = {
        "scheme": SCHEME_VERSION,
        "definition": (
            "skill-v19：逐题有界损失（温度 min(|Δ|/5°C,1)；降水等权漏报率+空报率"
            "并按观测侧提前天带常数归一）+ 精确同题配对最小二乘相对损失 + 与配对同权重"
            "的标准考卷锚；分数=100×(1−期望归一化损失)；主榜为 16 个提前天带固定权重平均，"
            "未覆盖格记 0 分并给出 C×A 分解；7 天块共享权重 bootstrap B=400。"),
        "lead_weights": [round(float(x), 8) for x in w_lead],
        "alpha": float(alpha),
        "track_weights": {"hourly": wh, "daily": wd},
        "slot_hours": int(cfg.slot_hours),
        "temp_cap_c": float(cfg.temp_cap_c),
        "precip_window_weights": [[int(k), float(w)]
                                  for k, w in cfg.precip_window_weights],
        "precip_thresholds": [[float(x) for x in row]
                              for row in cfg.precip_thresholds],
        "pi_by_band": {k: [float(x) for x in v] for k, v in pi.items()},
        "cases_meta": dict(cases["meta"]),
        "n_blocks_total": K,
        "bootstrap_runs": B,
        "bootstrap_seed": int(cfg.bootstrap_seed),
        "ci_level": float(cfg.ci_level),
        "pairwise_connected": pairwise_connected,
        "loo_audit": None,
        "sensitivity": None,
    }

    point_scores = {name: np.asarray(board_point[name], dtype=np.float64)
                    for name in MAIN_NAMES}
    meta: dict[str, Any] = {
        "scheme": SCHEME_VERSION,
        "reference_free": True,
        "no_climate_baseline": True,
        "no_free_baseline": True,
        "alpha": float(alpha),
        "daily_track_weight": float(cfg.daily_track_weight),
        "track_weights": {"hourly": wh, "daily": wd},
        "main_leads": H,
        "lead_half_life_days": float(cfg.lead_half_life_days),
        "main_lead_weights": [round(float(x), 6) for x in w_lead],
        "temp_cap_c": float(cfg.temp_cap_c),
        "precip_window_weights": [[int(k), float(w)]
                                  for k, w in cfg.precip_window_weights],
        "precip_thresholds": [[float(x) for x in row]
                              for row in cfg.precip_thresholds],
        "slot_hours": int(cfg.slot_hours),
        "bootstrap_runs": int(B),
        "bootstrap_seed": int(cfg.bootstrap_seed),
        "bootstrap_unit": "7d block Exp(1), shared across models/slices/boards",
        "ci_level": float(cfg.ci_level),
        "dimension_share": dim_share,
        "alpha_sensitivity": alpha_sens,
        "n_blocks_total": K,
        "extrap_share": 0.0,
        "no_extrapolation": True,
        "no_common_window": True,
        "no_anchor": True,
        "cases_meta": dict(cases["meta"]),
        "pi_by_band": {k: [float(x) for x in v] for k, v in pi.items()},
        "pairwise_connected": pairwise_connected,
        "ranking_rule": (
            "严格竞赛名次（1 + 严格高于它的源数）；梯队为按序消除：第 1 梯队是与"
            "当前最优者配对差 90% 区间含 0 的源，剩余源重复；不做传递闭包"),
        "anchors_semantics": {
            "100": "每道题零损失（完美预报）",
            "0": "对下不下雨/温度毫无识别能力；恒定降水预报得 0 分",
            "1_point": "1 分 = 0.01 的归一化期望损失；温度 1 分 ≈ 0.05°C",
        },
        "definition": (
            "skill-v19：t_info=ceil_hour(max(issue_iso,fetched_at_bj))；6 小时决策"
            "时段题目键；同题精确配对最小二乘相对损失 a_m + 配对同权重标准考卷锚 "
            "L_std；切片分 S=100×clip(1−(L_std+a),0,100)；主榜为 16 带半衰期 5 天"
            "加权平均（未覆盖格记 0），all=α·temp+(1−α)·precip 且 "
            "100−all=C(100−A)+(1−C)100；降水为等权漏报率+空报率（按带观测常数）；"
            "7 天块共享权重 bootstrap。"),
        "score_v19": meta_score_v19,
    }
    return {
        "boards": boards,
        "lead_boards": {k: v for k, v in boards.items() if ":" in k},
        "trend": trend,
        "meta": meta,
        "point_scores": point_scores,
        "point": point_scores,
        "bootstrap": ({"q": np.asarray(board_boot.get("all"))
                       if board_boot.get("all") is not None else None}
                      if B > 0 else None),
        "pairwise": {"connected": pairwise_connected},
    }
