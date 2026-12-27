"""skill-v16 块级可加充分统计量（降水 + 温度，纯原始量、零参照、零拟合）。

与 v15 原料的关键区别（全部来自第一性原理与真实归档诊断）：

1. **样本集合与榜面诊断列严格同源**：每个 ``(块, 模型, 天桶)`` 格子的入样行与
   ``_block_panel`` 的分组完全一致（``bucket/offset ∈ 1..full_leads``、有效日落在块内、
   对应要素两侧同时非缺测）。因此 ``p.v16.n`` 与 ``p.n`` 逐位相同、``t.v16.n`` 与 ``t.n``
   逐位相同——榜面上的 ``acc2 / rmse / ETS / n`` 与分数来自同一批样本。
2. **邻域容差用对称二元膨胀，保留完整 2×2 列联表**：
   小时轨在同一 ``(模型, 站, 起报分钟)`` 序列上把 ``1[雨 ≥ θ]`` 做半径 ``radius``（默认 3h）
   的对称二元膨胀 ``max_{|δ|≤r} event(t+δ)``，再对目标行统计 ``(h, fa, m, cn)``。
   膨胀后的观测与预报仍是 0/1 指示量 ⇒ ``h+fa+m+cn = n`` 恒等成立，**随机命中订正**
   （MCC / ETS 等）严格成立。这与 v15 的软权重 ``H'/F'``（非列联表、无随机订正、
   只能靠无下界价值分并硬截断在 −1）根本不同。
   同时落盘整点严格列联 ``occ_strict``（δ=0），既作诊断对照，也让
   "容差带来的提升"可以直接从发布统计量复算。
3. **邻域上下文完整、无桶界/块界空洞**：构造膨胀序列网格时使用块前后各
   ``halo`` 小时的**全部**配对行（**不过滤 ``bucket ≥ 1``**，含 ``bucket=0`` 与邻块行），
   只有目标计数行才限定 ``bucket ∈ 1..full_leads`` 与块内日期。这样第 1 天 00:00 的
   邻域能找到同一轮起报在起报日 21:00–23:00 的真实预报，不会在桶边界把邻域截断。
4. **雨量量级充分统计量在观测固定湿域 ``W = {O ≥ 0.1mm}`` 上求和**：
   落盘 ``W`` 上的 ``n_wet``、``x=ln(1+O), y=ln(1+F)`` 的一二阶矩与交叉矩
   ``(sx, sy, sxx, syy, sxy)``（林氏 CCC 的严格可加充分统计量），以及
   雨量总和与比值吻合和（诊断用）。湿域 ``W`` 只由观测决定、与被评预报无关，
   跨块合并与块重抽样 bootstrap 都是先线性加权求和、再算一次指标（无小格比率爆炸）。
5. **温度落盘原始可加和**：``n``、``Σ 1/(1+(|F−O|/2°C)²)``、``n_acc2``（``|F−O|≤2°C`` 数）、
   ``Σ|F−O|``、``Σ(F−O)²``。具体混合比例属于聚合层 ``V16Config``，改权重不必重算块缓存。

所有量都只读 ``PairTable`` 的配对事实，不读任何参照模型、不读气候态、不拟合任何源间关系。
"""
from __future__ import annotations

from datetime import date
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
from .timeutil import day_index

#: 连续温度效用的半误差尺度（°C）：|F−O|=0 时 u=1，|F−O|=2°C 时 u=0.5。
TEMP_UTILITY_TAU_C: float = 2.0
#: 湿域下限（mm）：与仪器分辨率一致，只由观测决定。
WET_THRESHOLD_MM: float = 0.1
#: 小时邻域膨胀的默认半径（小时）。
HOURLY_RADIUS_DEFAULT: int = 3

__all__ = [
    "DAILY_IMPACT",
    "DAILY_THRESHOLDS",
    "HOURLY_IMPACT",
    "HOURLY_THRESHOLDS",
    "HOURLY_RADIUS_DEFAULT",
    "TEMP_UTILITY_TAU_C",
    "WET_THRESHOLD_MM",
    "block_stats_v16",
    "build_obs_exam_v16",
    "dilate_binary",
    "thr_key",
]


def dilate_binary(event: np.ndarray, radius: int) -> np.ndarray:
    """沿最后一维做对称二元膨胀 ``out[t] = OR_{|δ|≤radius} event[t+δ]``（越界按 0）。

    输入为 bool 数组；返回 bool 数组。``radius <= 0`` 时原样返回输入（严格口径）。
    只做布尔/位移最大值运算，保持 0/1 结构，因而列联表与随机订正仍然成立。
    """
    ev = np.asarray(event, dtype=bool)
    r = int(radius)
    if r <= 0 or ev.size == 0:
        return ev.copy() if r <= 0 else ev
    out = ev.astype(np.uint8).copy()
    width = int(ev.shape[-1])
    src_u8 = ev.astype(np.uint8)
    for d in range(1, r + 1):
        if d >= width:
            break
        np.maximum(out[..., : width - d], src_u8[..., d:], out=out[..., : width - d])
        np.maximum(out[..., d:], src_u8[..., : width - d], out=out[..., d:])
    return out.astype(bool)


def _temp_sums(o: np.ndarray, f: np.ndarray) -> list[Any]:
    """一组非缺测温度对 (o, f) 的可加充分统计量列表。"""
    e = np.abs(f - o)
    n = int(e.size)
    tau = float(TEMP_UTILITY_TAU_C)
    sum_u1 = float(np.sum(1.0 / (1.0 + (e / tau) ** 2))) if n else 0.0
    n_acc2 = int(np.sum(e <= tau)) if n else 0
    return [
        n,
        round(sum_u1, 8),
        n_acc2,
        round(float(np.sum(e)), 6) if n else 0.0,
        round(float(np.dot(e, e)), 6) if n else 0.0,
    ]


def _wet_amount_sums(
        ci: np.ndarray, o: np.ndarray, f: np.ndarray,
        wet_threshold: float, n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """按 ``ci`` 汇总湿域 CCC 6 元组 ``[n_wet, sx, sy, sxx, syy, sxy]`` 与 ``[sum_o, sum_f, n_wet, sum_ratio]``。"""
    wccc = np.zeros((n_cells, 6), dtype=np.float64)
    amt = np.zeros((n_cells, 4), dtype=np.float64)
    so = np.bincount(ci, weights=o, minlength=n_cells)
    sf = np.bincount(ci, weights=f, minlength=n_cells)
    amt[:, 0] = so
    amt[:, 1] = sf
    wet = o >= float(wet_threshold)
    if not np.any(wet):
        return wccc, amt
    cw = ci[wet]
    ow = o[wet]
    fw = f[wet]
    x = np.log1p(ow)
    y = np.log1p(fw)
    nw = np.bincount(cw, minlength=n_cells).astype(np.float64)
    sx = np.bincount(cw, weights=x, minlength=n_cells)
    sy = np.bincount(cw, weights=y, minlength=n_cells)
    sxx = np.bincount(cw, weights=x * x, minlength=n_cells)
    syy = np.bincount(cw, weights=y * y, minlength=n_cells)
    sxy = np.bincount(cw, weights=x * y, minlength=n_cells)
    wccc[:, 0] = nw
    wccc[:, 1] = sx
    wccc[:, 2] = sy
    wccc[:, 3] = sxx
    wccc[:, 4] = syy
    wccc[:, 5] = sxy
    mx = np.maximum(ow, fw)
    ratio = np.minimum(ow, fw) / mx  # ow ≥ wet_threshold ≥ 0.1 > 0 ⇒ mx > 0，无 0/0
    sr = np.bincount(cw, weights=ratio, minlength=n_cells)
    amt[:, 2] = nw
    amt[:, 3] = sr
    return wccc, amt


def _counts2x2(ci: np.ndarray, o_row: np.ndarray, f_row: np.ndarray,
               n_cells: int) -> np.ndarray:
    """按 ``ci`` 汇总 ``(h, fa, m, cn)``，保持 ``h+fa+m+cn = 样本数`` 精确恒等。"""
    out = np.zeros((n_cells, 4), dtype=np.float64)
    out[:, 0] = np.bincount(ci[o_row & f_row], minlength=n_cells)
    out[:, 1] = np.bincount(ci[~o_row & f_row], minlength=n_cells)
    out[:, 2] = np.bincount(ci[o_row & ~f_row], minlength=n_cells)
    out[:, 3] = np.bincount(ci[~o_row & ~f_row], minlength=n_cells)
    return out


def block_stats_v16(
        pt: Any,
        block_start: str,
        block_days: int,
        models: Sequence[str] | None = None,
        *,
        full_leads: int = 16,
        hourly_radius: int = HOURLY_RADIUS_DEFAULT,
        wet_threshold: float = WET_THRESHOLD_MM,
) -> dict[str, dict[tuple[str, int], dict[str, Any]]]:
    """计算一个块内 v16 全部原始充分统计量。

    返回 ``{"hourly": {(mname, bucket): {"p": ..., "t": ...}},
             "daily": {(mname, offset): {"p": ..., "t_max": ..., "t_min": ...}}}``。
    键中的模型名为 ``pt.models[mi]``（与 ``_block_panel`` 的 ``models`` 字符串一致）。
    """
    out: dict[str, dict[tuple[str, int], dict[str, Any]]] = {
        "hourly": {}, "daily": {}}
    if pt is None:
        return out
    start_abs = day_index(block_start)
    if start_abs is None:
        return out
    days_b = int(max(1, block_days))
    L = int(max(1, full_leads))
    M = len(pt.models)
    n_cells = M * (L + 1)
    nb = L + 1
    model_names = list(pt.models)
    if models is not None:
        mset = set(models)
        allowed_m = np.array([m in mset for m in model_names], dtype=bool)
    else:
        allowed_m = np.ones(M, dtype=bool)

    # ------------------------------------------------------------ 逐小时轨
    if (isinstance(getattr(pt, "h_time", None), np.ndarray)
            and pt.h_time.dtype.kind == "i" and pt.h_time.size):
        tmin = pt.h_time.astype(np.int64)
        start_min = int(start_abs) * 1440
        rel_min = tmin - start_min
        nb_h = days_b * 24
        halo = max(6, int(hourly_radius) + 3)
        rel_h = rel_min // 60
        hr_idx = rel_h + halo
        width = nb_h + 2 * halo

        ok_rain = (np.isfinite(pt.h_rain_o) & np.isfinite(pt.h_rain_f)
                   & allowed_m[np.clip(pt.h_model, 0, M - 1)])
        ctx = ok_rain & (rel_h >= -halo) & (rel_h < nb_h + halo)
        rows = np.flatnonzero(ctx)
        if rows.size:
            mi_c = pt.h_model[rows].astype(np.int64)
            st_c = pt.h_station_all[rows].astype(np.int64)
            issue_min = tmin[rows] - pt.h_lead[rows].astype(np.int64) * 60
            key_c = (mi_c * 128 + st_c) * (1 << 40) + issue_min
            ukeys, seq_c = np.unique(key_c, return_inverse=True)
            n_seq = int(ukeys.size)
            ro_g = np.full((n_seq, width), np.nan, dtype=np.float32)
            rf_g = np.full((n_seq, width), np.nan, dtype=np.float32)
            ro_g[seq_c, hr_idx[rows]] = pt.h_rain_o[rows].astype(np.float32)
            rf_g[seq_c, hr_idx[rows]] = pt.h_rain_f[rows].astype(np.float32)

            # 目标计数行：严格限定在块内日期与 1..L 天桶（与 _block_panel 分组一致）
            tgt_mask = ((rel_h >= 0) & (rel_h < nb_h)
                        & (pt.h_bucket >= 1) & (pt.h_bucket <= L) & ok_rain)
            trows = np.flatnonzero(tgt_mask)
            if trows.size:
                tmi = pt.h_model[trows].astype(np.int64)
                tst = pt.h_station_all[trows].astype(np.int64)
                tis = tmin[trows] - pt.h_lead[trows].astype(np.int64) * 60
                tkey = (tmi * 128 + tst) * (1 << 40) + tis
                t_seq = np.searchsorted(ukeys, tkey)
                # 目标行必在 ctx 中；防御性裁剪避免异常序列越界
                t_seq = np.clip(t_seq, 0, max(0, n_seq - 1))
                t_hr = hr_idx[trows]
                tb = pt.h_bucket[trows].astype(np.int64)
                ci = tmi * nb + tb
                ro = pt.h_rain_o[trows].astype(np.float64)
                rf = pt.h_rain_f[trows].astype(np.float64)

                n_b = np.bincount(ci, minlength=n_cells).astype(np.int64)
                wccc, amt = _wet_amount_sums(ci, ro, rf, wet_threshold, n_cells)
                # 阈值列联（严格 + 邻域膨胀）：先在整张序列网格上膨胀，再取目标行
                occ_dil: dict[str, np.ndarray] = {}
                occ_strict: dict[str, np.ndarray] = {}
                for thr in HOURLY_THRESHOLDS:
                    oe0 = ro_g >= np.float32(thr)
                    fe0 = rf_g >= np.float32(thr)
                    c_str = _counts2x2(ci, oe0[t_seq, t_hr], fe0[t_seq, t_hr], n_cells)
                    key = thr_key(thr)
                    occ_strict[key] = c_str
                    if int(hourly_radius) > 0:
                        oe_d = dilate_binary(oe0, int(hourly_radius))
                        fe_d = dilate_binary(fe0, int(hourly_radius))
                        occ_dil[key] = _counts2x2(
                            ci, oe_d[t_seq, t_hr], fe_d[t_seq, t_hr], n_cells)
                    else:
                        occ_dil[key] = c_str

                nz = np.flatnonzero(n_b > 0)
                for ci_idx in nz:
                    m_i = int(ci_idx // nb)
                    b_i = int(ci_idx % nb)
                    if m_i < 0 or m_i >= len(model_names) or not (1 <= b_i <= L):
                        continue
                    mname = model_names[m_i]
                    occ_d = {}
                    occ_s = {}
                    for thr in HOURLY_THRESHOLDS:
                        k = thr_key(thr)
                        occ_d[k] = [float(v) for v in occ_dil[k][ci_idx]]
                        occ_s[k] = [float(v) for v in occ_strict[k][ci_idx]]
                    p_dict = {
                        "n": int(n_b[ci_idx]),
                        "occ_dil": occ_d,
                        "occ_strict": occ_s,
                        "wccc": [int(round(float(wccc[ci_idx, 0])))] + [
                            round(float(wccc[ci_idx, j]), 8) for j in range(1, 6)],
                        "amt": [round(float(x), 6) for x in amt[ci_idx]],
                    }
                    out["hourly"].setdefault((mname, b_i), {})["p"] = p_dict

        # 小时温度（独立掩膜：与 temp_metrics 同批非缺测温度对）
        ok_t = (np.isfinite(pt.h_temp_o) & np.isfinite(pt.h_temp_f)
                & allowed_m[np.clip(pt.h_model, 0, M - 1)]
                & (rel_h >= 0) & (rel_h < nb_h)
                & (pt.h_bucket >= 1) & (pt.h_bucket <= L))
        trows_t = np.flatnonzero(ok_t)
        if trows_t.size:
            tmi = pt.h_model[trows_t].astype(np.int64)
            tb = pt.h_bucket[trows_t].astype(np.int64)
            to = pt.h_temp_o[trows_t]
            tf = pt.h_temp_f[trows_t]
            ci_t = tmi * nb + tb
            uniq_ci = np.unique(ci_t)
            for ci_idx in uniq_ci:
                sel = ci_t == ci_idx
                m_i = int(ci_idx // nb)
                b_i = int(ci_idx % nb)
                if m_i < 0 or m_i >= len(model_names) or not (1 <= b_i <= L):
                    continue
                mname = model_names[m_i]
                out["hourly"].setdefault((mname, b_i), {})["t"] = _temp_sums(to[sel], tf[sel])

    # ------------------------------------------------------------ 日轨
    if (getattr(pt, "d_rain_o", None) is not None
            and getattr(pt, "d_day_abs", None) is not None and pt.d_rain_o.size):
        day_abs = pt.d_day_abs.astype(np.int64)
        drel = day_abs - int(start_abs)
        allowed_d = allowed_m[np.clip(pt.d_model, 0, M - 1)]
        ok_drain = (np.isfinite(pt.d_rain_o) & np.isfinite(pt.d_rain_f)
                    & allowed_d & (drel >= 0) & (drel < days_b)
                    & (pt.d_offset >= 1) & (pt.d_offset <= L))
        drows = np.flatnonzero(ok_drain)
        if drows.size:
            dmi = pt.d_model[drows].astype(np.int64)
            db = pt.d_offset[drows].astype(np.int64)
            dci = dmi * nb + db
            dro = pt.d_rain_o[drows].astype(np.float64)
            drf = pt.d_rain_f[drows].astype(np.float64)
            dn = np.bincount(dci, minlength=n_cells).astype(np.int64)
            wccc_d, amt_d = _wet_amount_sums(dci, dro, drf, wet_threshold, n_cells)

            # 日轨严格列联（无容差；日差一天即为错报/漏报）
            occ_d_strict: dict[str, np.ndarray] = {}
            for thr in DAILY_THRESHOLDS:
                orow = dro >= thr
                frow = drf >= thr
                occ_d_strict[thr_key(thr)] = _counts2x2(dci, orow, frow, n_cells)

            nz = np.flatnonzero(dn > 0)
            for ci_idx in nz:
                m_i = int(ci_idx // nb)
                b_i = int(ci_idx % nb)
                if m_i < 0 or m_i >= len(model_names) or not (1 <= b_i <= L):
                    continue
                mname = model_names[m_i]
                occ_s = {thr_key(thr): [float(v) for v in occ_d_strict[thr_key(thr)][ci_idx]]
                         for thr in DAILY_THRESHOLDS}
                p_dict = {
                    "n": int(dn[ci_idx]),
                    "occ_strict": occ_s,
                    "wccc": [int(round(float(wccc_d[ci_idx, 0])))] + [
                        round(float(wccc_d[ci_idx, j]), 8) for j in range(1, 6)],
                    "amt": [round(float(x), 6) for x in amt_d[ci_idx]],
                }
                out["daily"].setdefault((mname, b_i), {})["p"] = p_dict

        for half, ok_arr, o_arr, f_arr in (
                ("t_max", pt.d_tmax_ok, pt.d_max_o, pt.d_max_f),
                ("t_min", pt.d_tmin_ok, pt.d_min_o, pt.d_min_f)):
            dtr = np.flatnonzero(_daily_in_block(drel, days_b, pt.d_offset, L, allowed_d) & ok_arr)
            if not dtr.size:
                continue
            tmi = pt.d_model[dtr].astype(np.int64)
            tb = pt.d_offset[dtr].astype(np.int64)
            to, tf = o_arr[dtr], f_arr[dtr]
            ci_t = tmi * nb + tb
            for ci_idx in np.unique(ci_t):
                sel = ci_t == ci_idx
                m_i = int(ci_idx // nb)
                b_i = int(ci_idx % nb)
                if m_i < 0 or m_i >= len(model_names) or not (1 <= b_i <= L):
                    continue
                mname = model_names[m_i]
                out["daily"].setdefault((mname, b_i), {})[half] = _temp_sums(to[sel], tf[sel])

    return out


def _daily_in_block(drel: np.ndarray, days_b: int, offset: np.ndarray,
                  L: int, allowed: np.ndarray) -> np.ndarray:
    return (drel >= 0) & (drel < days_b) & (offset >= 1) & (offset <= L) & allowed


def build_obs_exam_v16(
        obs_maps: Mapping[str, Mapping[str, Any]],
        station_ids: Sequence[str],
        blocks: Sequence[Mapping[str, Any]],
        *,
        daily_min_hours: int = 20,
        hourly_thresholds: Sequence[float] = HOURLY_THRESHOLDS,
        daily_thresholds: Sequence[float] = DAILY_THRESHOLDS,
) -> dict[str, Any]:
    """构造**纯观测侧**的固定考卷与阈值证据计数（零预报源参与、天然池无关）。

    - ``block_obs_days[k]``：第 k 块内观测站时的满当量自然日数
      ``(观测到 rain/temp 有效记录的站·小时数) / (站数 × 24)``——只读 ``obs_maps``。
    - ``exam_mask[k]``：``block_obs_days[k] ≥ 1.0``（至少一个满当量观测日才进入考卷），
      由观测覆盖与日历唯一决定，增删任何预报源都不变。
    - ``block_weights[k]``：``block_obs_days[k] / 7``（块内观测越完整权重越大；
      首末裁剪块按实际观测日数自然折算）。在聚合与 bootstrap 中只作块权重线性求和。
    - ``E_hourly[k, ti]`` / ``E_daily[k, ti]``：每块内独立观测事件数
      （站×小时 / 站×日去重，日累计要求该日观测小时数 ≥ ``daily_min_hours``），
      同样只读观测、与参评源完全无关。
    """
    station_list = list(station_ids)
    n_st = max(1, len(station_list))
    K = len(list(blocks))
    T_h = len(hourly_thresholds)
    T_d = len(daily_thresholds)
    obs_days = np.zeros(K, dtype=np.float64)
    e_h = np.zeros((K, T_h), dtype=np.float64)
    e_d = np.zeros((K, T_d), dtype=np.float64)

    block_days_list: list[set[str]] = []
    for b in blocks:
        s, e = b.get("start"), b.get("end")
        if not s or not e:
            block_days_list.append(set())
            continue
        d0 = date.fromisoformat(str(s)[:10])
        d1 = date.fromisoformat(str(e)[:10])
        if d1 < d0:
            block_days_list.append(set())
            continue
        block_days_list.append({
            date.fromordinal(d0.toordinal() + off).isoformat()
            for off in range((d1 - d0).days + 1)
        })

    # 预收集每站 (day, ts, rain) 有效项（观测缓存只读一次，避免按块重复扫全字典）
    per_st_records: dict[str, list[tuple[str, str, float]]] = {}
    for sid in station_list:
        raw = obs_maps.get(sid) or {}
        items: list[tuple[str, str, float]] = []
        for ts, rec in raw.items():
            if not isinstance(rec, dict) or len(str(ts)) < 10:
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
            items.append((tstr[:10], tstr, r))
        per_st_records[sid] = items

    for ki, day_set in enumerate(block_days_list):
        if not day_set:
            continue
        total_obs_h = 0
        for sid in station_list:
            by_day: dict[str, list[float]] = {}
            for dy, ts, r in per_st_records.get(sid, ()):
                if dy not in day_set:
                    continue
                total_obs_h += 1
                by_day.setdefault(dy, []).append(r)
            for dy, vals in by_day.items():
                arr = np.asarray(vals, dtype=np.float64)
                for ti, thr in enumerate(hourly_thresholds):
                    e_h[ki, ti] += float(np.sum(arr >= float(thr)))
                if len(arr) >= int(daily_min_hours):
                    dsum = float(np.sum(arr))
                    for ti, thr in enumerate(daily_thresholds):
                        if dsum >= float(thr):
                            e_d[ki, ti] += 1.0
        obs_days[ki] = float(total_obs_h) / float(n_st * 24)

    exam_mask = obs_days >= 1.0
    if not np.any(exam_mask) and K > 0:
        # 极端退化（观测尚未积累满 1 天）：回退到有任何观测的块，仍只由观测决定
        exam_mask = obs_days > 0
    block_weights = obs_days / 7.0
    return {
        "block_obs_days": obs_days,
        "exam_mask": exam_mask,
        "block_weights": block_weights,
        "E_hourly": e_h,
        "E_daily": e_d,
        "hourly_thresholds": [float(t) for t in hourly_thresholds],
        "daily_thresholds": [float(t) for t in daily_thresholds],
    }
