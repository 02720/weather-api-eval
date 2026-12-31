"""skill-v17 块级可加充分统计量（物理时效带、反重复计票、守恒 3h 窗、全样本 CCC）。

所有统计量都从同一份 ``PairTable`` 与同一套观测侧块权重构造；锚定组逐锚交集
统计量按 ``(model, anchor, block, band)`` 预聚合，bootstrap 内只对块维做线性
加权，不再重扫原始行。
"""
from __future__ import annotations

from datetime import date
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .timeutil import day_index, minute_index

#: 阈值与影响权重（skill-v17 §2.3）
THR_1H: tuple[float, ...] = (0.1, 0.5, 1.0, 2.5, 8.0, 16.0)
IMP_1H: tuple[float, ...] = (0.6, 0.8, 1.0, 1.2, 1.5, 1.8)
THR_3H: tuple[float, ...] = (0.3, 1.5, 3.0, 7.5, 20.0, 40.0)
IMP_3H: tuple[float, ...] = (0.6, 0.8, 1.0, 1.2, 1.5, 1.8)
THR_24H: tuple[float, ...] = (0.1, 1.0, 10.0, 25.0, 50.0, 100.0)
IMP_24H: tuple[float, ...] = (0.6, 0.9, 1.2, 1.5, 1.8, 2.2)

WET_THRESHOLD_MM: float = 0.1
#: 温度充分统计量分量数：[key_count, w_units, sum_abs, sum_e2, sum_bias, sum_acc2]
S_T = 6
#: 降水充分统计量分量数：[6×4 列联计数(24), CCC 6 矩, sum_o, sum_f, wet_count]
S_P = 33
#: 逐锚交集统计量需要覆盖的时间尺度
SCALES: tuple[str, ...] = ("T_h", "P_1h", "P_3h", "T_d", "P_24h")

_BAND_SHIFT = 40
_BIG = 1 << 52

try:
    import ctypes as _ctypes
    _LIBC = _ctypes.CDLL("libc.so.6")
    _MALLOC_TRIM = getattr(_LIBC, "malloc_trim", None)
except Exception:  # pragma: no cover - 非 glibc 平台
    _MALLOC_TRIM = None


def _trim_memory() -> None:
    """归还已释放的堆页（glibc）；不改变任何数值，仅压低峰值 RSS。"""
    if _MALLOC_TRIM is not None:
        try:
            _MALLOC_TRIM(0)
        except Exception:
            pass


def _temp_row_stats(o: np.ndarray, f: np.ndarray) -> np.ndarray:
    e = np.abs(f - o)
    n = e.size
    out = np.empty((n, S_T), dtype=np.float64)
    out[:, 0] = 1.0
    out[:, 1] = 1.0
    out[:, 2] = e
    out[:, 3] = e * e
    out[:, 4] = f - o
    out[:, 5] = (e <= 2.0).astype(np.float64)
    return out


def _precip_row_stats(o: np.ndarray, f: np.ndarray,
                      thresholds: Sequence[float]) -> np.ndarray:
    n = o.size
    out = np.empty((n, S_P), dtype=np.float64)
    col = 0
    for thr in thresholds:
        ob = o >= float(thr)
        fb = f >= float(thr)
        out[:, col + 0] = (ob & fb).astype(np.float64)
        out[:, col + 1] = (~ob & fb).astype(np.float64)
        out[:, col + 2] = (ob & ~fb).astype(np.float64)
        out[:, col + 3] = (~ob & ~fb).astype(np.float64)
        col += 4
    x = np.log1p(np.maximum(o, 0.0))
    y = np.log1p(np.maximum(f, 0.0))
    out[:, 24] = 1.0
    out[:, 25] = x
    out[:, 26] = y
    out[:, 27] = x * x
    out[:, 28] = y * y
    out[:, 29] = x * y
    out[:, 30] = o
    out[:, 31] = f
    out[:, 32] = (o >= WET_THRESHOLD_MM).astype(np.float64)
    return out


def _empty_by_model(M: int, S: int) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    e = np.zeros(0, dtype=np.int64)
    s = np.zeros((0, S), dtype=np.float64)
    return {m: (e, s, e) for m in range(M)}


def _iter_model_stats(mi: np.ndarray, st: np.ndarray, vk: np.ndarray,
                      bd: np.ndarray, payload: np.ndarray, S: int,
                      *, o: np.ndarray | None = None, f: np.ndarray | None = None,
                      stat_fn=None):
    """逐个模型产出 ``(m, keys, per_key_stats, bands)``：每条键总权精确 1.0。"""
    if mi.size == 0:
        return
    order_m = np.argsort(mi, kind="stable")
    mi_s = mi[order_m]
    new_m = np.empty(mi_s.size, dtype=bool)
    new_m[0] = True
    if mi_s.size > 1:
        new_m[1:] = mi_s[1:] != mi_s[:-1]
    m_starts = np.flatnonzero(new_m)
    m_ends = np.append(m_starts[1:], mi_s.size)
    for a, b in zip(m_starts, m_ends):
        idx = order_m[a:b]
        m = int(mi_s[a])
        bd_m = bd[idx].astype(np.int64)
        st_m = st[idx].astype(np.int64)
        vk_m = vk[idx].astype(np.int64)
        rs_m = (stat_fn(o[idx], f[idx]) if stat_fn is not None
                else payload[idx])
        # band 为最高位 → 键序天然按 band 非降
        common = ((bd_m * 128 + st_m) << _BAND_SHIFT) + vk_m
        order_k = np.argsort(common, kind="stable")
        ck = common[order_k]
        new_k = np.empty(ck.size, dtype=bool)
        new_k[0] = True
        if ck.size > 1:
            new_k[1:] = ck[1:] != ck[:-1]
        k_starts = np.flatnonzero(new_k)
        sums = np.add.reduceat(rs_m[order_k], k_starts, axis=0)
        counts = np.diff(np.append(k_starts, ck.size)).astype(np.float64)
        per_key = sums / counts[:, None]
        keys_u = (ck[k_starts] & (_BIG - 1)).astype(np.int64)
        band_u = bd_m[order_k][k_starts].astype(np.int64)
        yield m, keys_u, per_key, band_u


def _collect_groups(mi: np.ndarray, st: np.ndarray, vk: np.ndarray,
                    bd: np.ndarray, payload: np.ndarray, S: int,
                    keep: set[int], *, o: np.ndarray | None = None,
                    f: np.ndarray | None = None, stat_fn=None
                    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if mi.size == 0 or not keep:
        return out
    mask = np.isin(mi, list(keep))
    if not bool(mask.any()):
        return out
    for m, keys, stats, bands in _iter_model_stats(
            mi[mask], st[mask], vk[mask], bd[mask],
            (payload[mask] if (stat_fn is None and payload is not None
                               and payload.size) else np.zeros(0)),
            S,
            o=o[mask] if o is not None else None,
            f=f[mask] if f is not None else None,
            stat_fn=stat_fn):
        out[m] = (keys, stats, bands)
    return out


def _sum_by_band(stats: np.ndarray, bands: np.ndarray, L: int, S: int) -> np.ndarray:
    out = np.zeros((L, S), dtype=np.float64)
    if stats.size and bands.size:
        b = bands.astype(np.int64)
        if b.size > 1 and np.any(b[1:] < b[:-1]):
            order = np.argsort(b, kind="stable")
            b = b[order]
            stats = stats[order]
        new = np.empty(b.size, dtype=bool)
        new[0] = True
        if b.size > 1:
            new[1:] = b[1:] != b[:-1]
        starts = np.flatnonzero(new)
        out[b[starts] - 1] = np.add.reduceat(stats, starts, axis=0)
    return out


def _sum_pair_by_band(stats_u: np.ndarray, stats_v: np.ndarray,
                      bands: np.ndarray, L: int, S: int
                      ) -> tuple[np.ndarray, np.ndarray]:
    out_u = np.zeros((L, S), dtype=np.float64)
    out_v = np.zeros((L, S), dtype=np.float64)
    if bands.size:
        b = bands.astype(np.int64)
        if b.size > 1 and np.any(b[1:] < b[:-1]):
            order = np.argsort(b, kind="stable")
            b = b[order]
            stats_u = stats_u[order]
            stats_v = stats_v[order]
        new = np.empty(b.size, dtype=bool)
        new[0] = True
        if b.size > 1:
            new[1:] = b[1:] != b[:-1]
        starts = np.flatnonzero(new)
        out_u[b[starts] - 1] = np.add.reduceat(stats_u, starts, axis=0)
        out_v[b[starts] - 1] = np.add.reduceat(stats_v, starts, axis=0)
    return out_u, out_v


def build_obs_exam_v17(
        obs_maps: Mapping[str, Mapping[str, Any]],
        station_ids: Sequence[str],
        blocks: Sequence[Mapping[str, Any]],
        *,
        daily_min_hours: int = 20,
        thresholds_1h: Sequence[float] = THR_1H,
        thresholds_3h: Sequence[float] = THR_3H,
        thresholds_24h: Sequence[float] = THR_24H,
) -> dict[str, Any]:
    """纯观测侧固定考卷、块权重与三尺度独立观测事件数 E（零预报源参与）。"""
    station_list = list(station_ids)
    n_st = max(1, len(station_list))
    K = len(list(blocks))
    T1, T3, T24 = len(thresholds_1h), len(thresholds_3h), len(thresholds_24h)
    obs_days = np.zeros(K, dtype=np.float64)
    e1 = np.zeros((K, T1), dtype=np.float64)
    e3 = np.zeros((K, T3), dtype=np.float64)
    e24 = np.zeros((K, T24), dtype=np.float64)

    block_days_list: list[list[str]] = []
    for b in blocks:
        s, e = b.get("start"), b.get("end")
        if not s or not e:
            block_days_list.append([])
            continue
        d0 = date.fromisoformat(str(s)[:10])
        d1 = date.fromisoformat(str(e)[:10])
        if d1 < d0:
            block_days_list.append([])
            continue
        block_days_list.append([
            date.fromordinal(d0.toordinal() + off).isoformat()
            for off in range((d1 - d0).days + 1)])

    per_st_hourly: dict[str, dict[int, float]] = {}
    per_st_daily: dict[str, list[tuple[str, str, float]]] = {}
    for sid in station_list:
        raw = obs_maps.get(sid) or {}
        hours: dict[int, float] = {}
        items: list[tuple[str, str, float]] = []
        for ts, rec in raw.items():
            if not isinstance(rec, dict):
                continue
            rv = rec.get("rain")
            if rv is None:
                continue
            try:
                r = float(rv)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(r) or r < 0:
                continue
            tstr = str(ts)
            if len(tstr) < 10:
                continue
            items.append((tstr[:10], tstr, r))
            mi = minute_index(tstr[:16])
            if mi is not None:
                hours[int(mi)] = r
        per_st_hourly[sid] = hours
        per_st_daily[sid] = items

    for ki, day_list in enumerate(block_days_list):
        if not day_list:
            continue
        day_set = set(day_list)
        total_obs_h = 0
        for sid in station_list:
            by_day: dict[str, list[float]] = {}
            for dy, _ts, r in per_st_daily.get(sid, ()):
                if dy in day_set:
                    total_obs_h += 1
                    by_day.setdefault(dy, []).append(r)
            for dy, vals in by_day.items():
                arr = np.asarray(vals, dtype=np.float64)
                for ti, thr in enumerate(thresholds_1h):
                    e1[ki, ti] += float(np.sum(arr >= float(thr)))
                if len(arr) >= int(daily_min_hours):
                    dsum = float(np.sum(arr))
                    for ti, thr in enumerate(thresholds_24h):
                        if dsum >= float(thr):
                            e24[ki, ti] += 1.0
            # 3h 守恒窗：中心时刻 t 需要 t-1,t,t+1 三个整点观测全部存在
            hmap = per_st_hourly.get(sid, {})
            if hmap:
                for dy in day_list:
                    d_abs = day_index(dy)
                    if d_abs is None:
                        continue
                    base_m = int(d_abs) * 1440
                    for hh in range(24):
                        c = base_m + hh * 60
                        if (c not in hmap or (c - 60) not in hmap or (c + 60) not in hmap):
                            continue
                        r3 = hmap[c - 60] + hmap[c] + hmap[c + 60]
                        for ti, thr in enumerate(thresholds_3h):
                            if r3 >= float(thr):
                                e3[ki, ti] += 1.0
        obs_days[ki] = float(total_obs_h) / float(n_st * 24)

    exam_mask = obs_days >= 1.0
    if not np.any(exam_mask) and K > 0:
        exam_mask = obs_days > 0
    block_weights = obs_days / 7.0
    return {
        "block_obs_days": obs_days,
        "exam_mask": exam_mask,
        "block_weights": block_weights,
        "E_1h": e1,
        "E_3h": e3,
        "E_24h": e24,
        "E_hourly": e1,
        "E_daily": e24,
        "thresholds_1h": [float(t) for t in thresholds_1h],
        "thresholds_3h": [float(t) for t in thresholds_3h],
        "thresholds_24h": [float(t) for t in thresholds_24h],
    }


def build_3h_conserving_run(h_idx: Sequence[int], obs: Sequence[float],
                            fcst: Sequence[float]
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """单轮连续 3 整点守恒窗（中心对称）：缺测/不连续位置严格记 NaN。"""
    hi = np.asarray(h_idx, dtype=np.int64)
    o = np.asarray(obs, dtype=np.float64)
    f = np.asarray(fcst, dtype=np.float64)
    n = hi.size
    valid = np.zeros(n, dtype=bool)
    obs3 = np.full(n, np.nan, dtype=np.float64)
    fcst3 = np.full(n, np.nan, dtype=np.float64)
    if n >= 3:
        ok = (hi[1:-1] - hi[:-2] == 1) & (hi[2:] - hi[1:-1] == 1)
        ok &= np.isfinite(o[:-2]) & np.isfinite(o[1:-1]) & np.isfinite(o[2:])
        ok &= np.isfinite(f[:-2]) & np.isfinite(f[1:-1]) & np.isfinite(f[2:])
        valid[1:-1] = ok
        obs3[1:-1] = np.where(ok, o[:-2] + o[1:-1] + o[2:], np.nan)
        fcst3[1:-1] = np.where(ok, f[:-2] + f[1:-1] + f[2:], np.nan)
    return valid, obs3, fcst3


def cadence_weights(model: Sequence[Any], station: Sequence[Any],
                    valid_key: Sequence[Any], band: Sequence[Any]) -> np.ndarray:
    """按 ``(model, station, valid_key, band)`` 计数 C，返回每条记录权重 ``1/C``。"""
    n = len(model)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    key = np.empty(n, dtype=object)
    for i in range(n):
        key[i] = (model[i], station[i], valid_key[i], band[i])
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    return 1.0 / counts[inv].astype(np.float64)


def thr_weights_v17(
        impacts: Sequence[float], e_arr: np.ndarray,
        *, ref_events: float = 150.0, half_events: float = 30.0,
        min_events: float = 10.0) -> tuple[np.ndarray, list[float]]:
    """平滑观测证据权 ``ω ∝ impact·min(1,E/150)·E/(E+30)·1[E>=10]``，返回 (ω, 原始权重)。"""
    imp = np.asarray(impacts, dtype=np.float64)
    e = np.asarray(e_arr, dtype=np.float64).reshape(-1)[:imp.size]
    if e.size < imp.size:
        e = np.pad(e, (0, imp.size - e.size), mode="constant")
    raw = imp * np.minimum(1.0, e / max(float(ref_events), 1e-9)) * (
        e / (e + max(float(half_events), 1e-9)))
    raw = np.where(e >= float(min_events), raw, 0.0)
    s = float(raw.sum())
    if s <= 0:
        return np.zeros_like(imp), [float(x) for x in raw]
    return raw / s, [float(x) for x in raw]


def prepare_v17_base(pt: Any, models: Sequence[str]) -> dict[str, Any]:
    """一次性提取 v17 所需基础列（5 个尺度共用，避免逐尺度重复拷贝）。"""
    model_list = list(models)
    map_pt = np.full(len(pt.models), -1, dtype=np.int16)
    for i, name in enumerate(pt.models):
        if name in model_list:
            map_pt[i] = model_list.index(name)
    base: dict[str, Any] = {"models": model_list}
    has_h = (isinstance(getattr(pt, "h_time", None), np.ndarray)
             and pt.h_time.size and pt.h_time.dtype.kind == "i")
    base["has_h"] = has_h
    if has_h:
        ht = pt.h_time if pt.h_time.dtype == np.int32 else pt.h_time.astype(np.int32)
        h_model = map_pt[pt.h_model]
        h_station = pt.h_station_all.astype(np.int16)
        h_lead = pt.h_lead
        h_tb_raw = getattr(pt, "h_tbase", None)
        if h_tb_raw is not None and bool((h_tb_raw >= 0).all()):
            h_tbase = h_tb_raw.astype(np.int32, copy=False)
        else:
            issue_min32 = (ht.astype(np.int64) - h_lead.astype(np.int64) * 60).astype(np.int32)
            h_tbase = (np.where(h_tb_raw >= 0, h_tb_raw, issue_min32).astype(np.int32)
                       if h_tb_raw is not None else issue_min32)
        h_lead_h = (ht - h_tbase) // 60
        h_band = np.where((h_lead_h >= 1) & (h_lead_h <= 384),
                          (h_lead_h - 1) // 24 + 1, 0).astype(np.int16)
        h_day_abs = (ht // 1440).astype(np.int32)
        base.update({
            "ht": ht, "h_model": h_model, "h_station": h_station, "h_lead": h_lead,
            "h_tbase": h_tbase, "h_band": h_band, "h_day_abs": h_day_abs,
            "h_temp_o": pt.h_temp_o, "h_temp_f": pt.h_temp_f,
            "h_rain_o": pt.h_rain_o, "h_rain_f": pt.h_rain_f,
            "h_temp_ok": pt.h_temp_ok, "h_rain_ok": pt.h_rain_ok,
        })
    else:
        base["ht"] = np.zeros(0, dtype=np.int32)
    has_d = (getattr(pt, "d_rain_o", None) is not None
             and getattr(pt, "d_day_abs", None) is not None and pt.d_rain_o.size)
    base["has_d"] = has_d
    if has_d:
        d_day_abs = pt.d_day_abs.astype(np.int32, copy=False)
        d_model = map_pt[pt.d_model]
        d_station = pt.d_station_all.astype(np.int16)
        d_offset = pt.d_offset.astype(np.int32, copy=False)
        d_issue_mid = ((d_day_abs.astype(np.int64) - d_offset.astype(np.int64)) * 1440)
        d_tb_raw = getattr(pt, "d_tbase", None)
        if d_tb_raw is not None and bool((d_tb_raw >= 0).all()):
            d_tbase = d_tb_raw.astype(np.int32, copy=False)
        else:
            d_tbase = (np.where(d_tb_raw >= 0, d_tb_raw, d_issue_mid).astype(np.int32)
                       if d_tb_raw is not None else d_issue_mid.astype(np.int32))
        d_lead_h_mid = ((d_day_abs.astype(np.int64) * 1440 + 720
                         - d_tbase.astype(np.int64)) // 60).astype(np.int32)
        d_band = np.where((d_lead_h_mid >= 1) & (d_lead_h_mid <= 384),
                          (d_lead_h_mid - 1) // 24 + 1, 0).astype(np.int16)
        base.update({
            "d_day_abs": d_day_abs, "d_model": d_model, "d_station": d_station,
            "d_offset": d_offset, "d_tbase": d_tbase, "d_band": d_band,
            "d_sealed": getattr(pt, "d_sealed", np.ones(d_day_abs.size, dtype=bool)),
            "d_max_o": pt.d_max_o, "d_max_f": pt.d_max_f,
            "d_min_o": pt.d_min_o, "d_min_f": pt.d_min_f,
            "d_rain_o": pt.d_rain_o, "d_rain_f": pt.d_rain_f,
            "d_tmax_ok": pt.d_tmax_ok, "d_tmin_ok": pt.d_tmin_ok,
            "d_rain_ok": pt.d_rain_ok,
        })
    else:
        base["d_day_abs"] = np.zeros(0, dtype=np.int32)
    return base


def build_block_stats_v17(
        pt: Any,
        blocks: Sequence[Mapping[str, Any]],
        models: Sequence[str],
        anchors: Sequence[str],
        *,
        full_leads: int = 16,
        scales: Sequence[str] | None = None,
        base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """从 PairTable 构造 v17 块级充分统计量（含逐锚交集）。"""
    model_list = list(models)
    M = len(model_list)
    L = int(full_leads)
    K = len(list(blocks))
    anchor_names = [a for a in anchors if a in model_list]
    A = len(anchor_names)
    anchor_idx = [model_list.index(a) for a in anchor_names]
    S_by = {"T_h": S_T, "P_1h": S_P, "P_3h": S_P, "T_d": S_T, "P_24h": S_P}
    sc_list = [sc for sc in (scales if scales is not None else SCALES) if sc in S_by]
    own = {sc: np.zeros((M, K, L, S_by[sc]), dtype=np.float64) for sc in sc_list}
    inter_ma = {sc: np.zeros((M, A, K, L, S_by[sc]), dtype=np.float64) for sc in sc_list}
    inter_am = {sc: np.zeros((A, M, K, L, S_by[sc]), dtype=np.float64) for sc in sc_list}
    if pt is None or M == 0 or K == 0:
        return {"own": own, "inter_ma": inter_ma, "inter_am": inter_am,
                "anchor_names": anchor_names, "anchor_idx": anchor_idx,
                "models": model_list}

    if base is None:
        base = prepare_v17_base(pt, model_list)
    has_h = bool(base.get("has_h"))
    if has_h:
        ht = base["ht"]
        h_model = base["h_model"]
        h_station = base["h_station"]
        h_lead = base["h_lead"]
        h_tbase = base["h_tbase"]
        h_band = base["h_band"]
        h_day_abs = base["h_day_abs"]
        h_temp_o = base["h_temp_o"]
        h_temp_f = base["h_temp_f"]
        h_rain_o = base["h_rain_o"]
        h_rain_f = base["h_rain_f"]
        h_temp_ok = base["h_temp_ok"]
        h_rain_ok = base["h_rain_ok"]
    else:
        ht = np.zeros(0, dtype=np.int32)
    has_d = bool(base.get("has_d"))
    if has_d:
        d_day_abs = base["d_day_abs"]
        d_model = base["d_model"]
        d_station = base["d_station"]
        d_offset = base["d_offset"]
        d_tbase = base["d_tbase"]
        d_band = base["d_band"]
        d_sealed = base["d_sealed"]
        d_max_o = base["d_max_o"]
        d_max_f = base["d_max_f"]
        d_min_o = base["d_min_o"]
        d_min_f = base["d_min_f"]
        d_rain_o = base["d_rain_o"]
        d_rain_f = base["d_rain_f"]
        d_tmax_ok = base["d_tmax_ok"]
        d_tmin_ok = base["d_tmin_ok"]
        d_rain_ok = base["d_rain_ok"]
    else:
        d_day_abs = np.zeros(0, dtype=np.int32)

    for ki, b in enumerate(blocks):
        start_abs = day_index(str(b.get("start"))[:10])
        if start_abs is None:
            continue
        days_b = int(max(1, int(b.get("days") or 7)))
        nb_h = days_b * 24

        if has_h:
            start_min = int(start_abs) * 1440
            rel_day = h_day_abs - int(start_abs)
            in_block = (rel_day >= 0) & (rel_day < days_b)
            band_ok = (h_band >= 1) & (h_band <= L)
            base_ok = (h_model >= 0) & in_block & band_ok
        if has_d:
            rel_d = d_day_abs - int(start_abs)
            in_block_d = (rel_d >= 0) & (rel_d < days_b)
            band_ok_d = (d_band >= 1) & (d_band <= L)
            sealed_ok = np.asarray(d_sealed, dtype=bool)
            base_ok_d = (d_model >= 0) & in_block_d & band_ok_d & sealed_ok

        for sc in sc_list:
            S = S_by[sc]
            s_mi = np.zeros(0, dtype=np.int64)
            s_st = s_mi
            s_vk = s_mi
            s_bd = s_mi
            s_rs: np.ndarray | None = None
            s_o: np.ndarray | None = None
            s_f: np.ndarray | None = None
            stat_fn = None
            if sc == "T_h":
                if has_h:
                    sel = base_ok & h_temp_ok
                    if bool(sel.any()):
                        s_mi = h_model[sel].astype(np.int64)
                        s_st = h_station[sel]
                        s_vk = ht[sel]
                        s_bd = h_band[sel]
                        s_o = h_temp_o[sel]
                        s_f = h_temp_f[sel]
                        stat_fn = _temp_row_stats
            elif sc == "P_1h":
                if has_h:
                    sel = base_ok & h_rain_ok
                    if bool(sel.any()):
                        s_mi = h_model[sel].astype(np.int64)
                        s_st = h_station[sel]
                        s_vk = ht[sel]
                        s_bd = h_band[sel]
                        s_o = h_rain_o[sel]
                        s_f = h_rain_f[sel]
                        stat_fn = lambda oo, ff: _precip_row_stats(oo, ff, THR_1H)
            elif sc == "P_3h":
                if has_h:
                    # 守恒 3h 窗：单轮内连续 3 整点，含块边界 halo，不跨轮/站/填 0
                    halo = 2
                    rel_h = (ht.astype(np.int64) - start_min) // 60
                    hr_idx = rel_h + halo
                    width = nb_h + 2 * halo
                    ctx = h_rain_ok & (h_model >= 0) & (rel_h >= -halo) & (rel_h < nb_h + halo)
                    rows_ctx = np.flatnonzero(ctx)
                    if rows_ctx.size:
                        mi_c = h_model[rows_ctx]
                        st_c = h_station[rows_ctx]
                        issue_c = (ht[rows_ctx].astype(np.int64)
                                   - h_lead[rows_ctx].astype(np.int64) * 60)
                        seq_key = (mi_c.astype(np.int64) * 128 + st_c.astype(np.int64)) * _BIG + issue_c
                        ukeys, seq_c = np.unique(seq_key, return_inverse=True)
                        n_seq = int(ukeys.size)
                        ro_g = np.full((n_seq, width), np.nan, dtype=np.float64)
                        rf_g = np.full((n_seq, width), np.nan, dtype=np.float64)
                        ro_g[seq_c, hr_idx[rows_ctx]] = h_rain_o[rows_ctx]
                        rf_g[seq_c, hr_idx[rows_ctx]] = h_rain_f[rows_ctx]
                        sel_t = base_ok & h_rain_ok
                        trows = np.flatnonzero(sel_t)
                        if trows.size:
                            tmi = h_model[trows]
                            tst = h_station[trows]
                            tis = (ht[trows].astype(np.int64)
                                   - h_lead[trows].astype(np.int64) * 60)
                            tkey = (tmi.astype(np.int64) * 128 + tst.astype(np.int64)) * _BIG + tis
                            t_seq = np.clip(np.searchsorted(ukeys, tkey), 0, max(0, n_seq - 1))
                            t_pos = hr_idx[trows]
                            good_pos = (t_pos >= 1) & (t_pos < width - 1)
                            p0 = np.clip(t_pos - 1, 0, width - 1)
                            p1 = np.clip(t_pos, 0, width - 1)
                            p2 = np.clip(t_pos + 1, 0, width - 1)
                            ro0 = np.where(good_pos, ro_g[t_seq, p0], np.nan)
                            ro1 = np.where(good_pos, ro_g[t_seq, p1], np.nan)
                            ro2 = np.where(good_pos, ro_g[t_seq, p2], np.nan)
                            rf0 = np.where(good_pos, rf_g[t_seq, p0], np.nan)
                            rf1 = np.where(good_pos, rf_g[t_seq, p1], np.nan)
                            rf2 = np.where(good_pos, rf_g[t_seq, p2], np.nan)
                            ok3 = (np.isfinite(ro0) & np.isfinite(ro1) & np.isfinite(ro2)
                                   & np.isfinite(rf0) & np.isfinite(rf1) & np.isfinite(rf2))
                            sel3 = np.flatnonzero(ok3)
                            if sel3.size:
                                o3 = ro0[sel3] + ro1[sel3] + ro2[sel3]
                                f3 = rf0[sel3] + rf1[sel3] + rf2[sel3]
                                tr3 = trows[sel3]
                                s_mi = h_model[tr3].astype(np.int64)
                                s_st = h_station[tr3]
                                s_vk = ht[tr3]
                                s_bd = h_band[tr3]
                                s_o = o3
                                s_f = f3
                                stat_fn = lambda oo, ff: _precip_row_stats(oo, ff, THR_3H)
            elif sc == "T_d":
                if has_d:
                    sel = base_ok_d & (d_tmax_ok | d_tmin_ok)
                    if bool(sel.any()):
                        mx_ok = d_tmax_ok[sel]
                        mn_ok = d_tmin_ok[sel]
                        e_max = np.where(mx_ok, np.abs(d_max_f[sel] - d_max_o[sel]), 0.0)
                        e_min = np.where(mn_ok, np.abs(d_min_f[sel] - d_min_o[sel]), 0.0)
                        b_max = np.where(mx_ok, d_max_f[sel] - d_max_o[sel], 0.0)
                        b_min = np.where(mn_ok, d_min_f[sel] - d_min_o[sel], 0.0)
                        rs = np.zeros((int(sel.sum()), S_T), dtype=np.float64)
                        rs[:, 0] = 1.0
                        rs[:, 1] = mx_ok.astype(np.float64) + mn_ok.astype(np.float64)
                        rs[:, 2] = e_max + e_min
                        rs[:, 3] = e_max * e_max + e_min * e_min
                        rs[:, 4] = b_max + b_min
                        rs[:, 5] = ((e_max <= 2.0) & mx_ok).astype(np.float64) + (
                            (e_min <= 2.0) & mn_ok).astype(np.float64)
                        s_mi = d_model[sel].astype(np.int64)
                        s_st = d_station[sel]
                        s_vk = d_day_abs[sel]
                        s_bd = d_band[sel]
                        s_rs = rs
            elif sc == "P_24h":
                if has_d:
                    sel = base_ok_d & d_rain_ok
                    if bool(sel.any()):
                        s_mi = d_model[sel].astype(np.int64)
                        s_st = d_station[sel]
                        s_vk = d_day_abs[sel]
                        s_bd = d_band[sel]
                        s_rs = _precip_row_stats(d_rain_o[sel], d_rain_f[sel], THR_24H)

            anchor_set = set(anchor_idx)
            payload = s_rs if s_rs is not None else np.zeros(0)
            anchor_groups = (_collect_groups(
                s_mi, s_st, s_vk, s_bd, payload, S, anchor_set,
                o=s_o, f=s_f, stat_fn=stat_fn) if A > 0 else {})

            def _apply_group(m: int, keys_m: np.ndarray, stats_m: np.ndarray,
                             bands_m: np.ndarray) -> None:
                own_sum = _sum_by_band(stats_m, bands_m, L, S)
                own[sc][m, ki] = own_sum
                for ai, a_idx in enumerate(anchor_idx):
                    if m == a_idx:
                        inter_ma[sc][m, ai, ki] = own_sum
                        inter_am[sc][ai, m, ki] = own_sum
                        continue
                    g = anchor_groups.get(a_idx)
                    if g is None:
                        continue
                    keys_a, stats_a, _bands_a = g
                    if keys_a.size == 0:
                        continue
                    pos = np.searchsorted(keys_a, keys_m)
                    valid = pos < keys_a.size
                    if not bool(valid.any()):
                        continue
                    pos_c = np.minimum(pos, keys_a.size - 1)
                    valid &= (keys_a[pos_c] == keys_m)
                    if not bool(valid.any()):
                        continue
                    if bool(valid.all()):
                        # 模型键集合被锚完整覆盖：交集 = 模型自身考卷
                        inter_ma[sc][m, ai, ki] = own_sum
                        inter_am[sc][ai, m, ki] = _sum_by_band(
                            stats_a[pos_c], bands_m, L, S)
                        continue
                    idx_m = np.flatnonzero(valid)
                    idx_a = pos_c[valid]
                    sum_m, sum_a = _sum_pair_by_band(
                        stats_m[idx_m], stats_a[idx_a], bands_m[idx_m], L, S)
                    inter_ma[sc][m, ai, ki] = sum_m
                    inter_am[sc][ai, m, ki] = sum_a

            if s_mi.size:
                if A > 0:
                    mask_na = ~np.isin(s_mi, anchor_idx)
                    if bool(mask_na.any()):
                        payload_na = (payload[mask_na] if (stat_fn is None and s_rs is not None)
                                      else np.zeros(0))
                        for m, keys_m, stats_m, bands_m in _iter_model_stats(
                                s_mi[mask_na], s_st[mask_na], s_vk[mask_na],
                                s_bd[mask_na], payload_na, S,
                                o=s_o[mask_na] if s_o is not None else None,
                                f=s_f[mask_na] if s_f is not None else None,
                                stat_fn=stat_fn):
                            _apply_group(m, keys_m, stats_m, bands_m)
                    for a_idx in anchor_idx:
                        g = anchor_groups.get(a_idx)
                        if g is not None:
                            _apply_group(a_idx, g[0], g[1], g[2])
                else:
                    for m, keys_m, stats_m, bands_m in _iter_model_stats(
                            s_mi, s_st, s_vk, s_bd, payload, S,
                            o=s_o, f=s_f, stat_fn=stat_fn):
                        _apply_group(m, keys_m, stats_m, bands_m)
            del s_rs, s_o, s_f, s_mi, s_st, s_vk, s_bd, anchor_groups, payload
        _trim_memory()

    _trim_memory()
    return {"own": own, "inter_ma": inter_ma, "inter_am": inter_am,
            "anchor_names": anchor_names, "anchor_idx": anchor_idx,
            "models": model_list}


block_stats_v17 = build_block_stats_v17
