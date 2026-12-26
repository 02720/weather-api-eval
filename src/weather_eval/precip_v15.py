"""skill-v15 降水评分原料：全谱阈值 + 软时间容差（block 级可加充分统计量）。

第一性原理（整合三份调研报告的共同结论）：

1. **废除 1 mm 硬门**。观测仪器分辨率为 0.1 mm，所有 ``O ≥ 0.1`` 的降水事件
   都进入评分；0.1–1 mm 不再被折叠成"干"。小雨话语权靠显式阈值权重和证据量
   权重表达，而不是把样本删掉。
2. **时间连续性**。逐点对齐会把"提前/推后 1–3 小时"的预报打成空报+漏报双重
   惩罚。这里用衰减核 ``k(δ) = 0.5^|δ|``（小时轨 ``|δ|≤3``；日轨 ``±1 天=0.5``）
   构造**对称软列联表**：

       h(t) = max_δ k(|δ|)·1[F(t+δ) ≥ θ]       （实况有雨小时的部分命中）
       j(s) = max_δ k(|δ|)·1[O(s+δ) ≥ θ]       （预报有雨小时的有据程度）
       H' = Σ_{O(t)≥θ} h(t),  M' = N_obs − H',  F' = Σ_{F(s)≥θ} (1 − j(s))

   完美预报 H'=N_obs、F'=0；永远报干的 H'=F'=0；把预报时段向两侧拉长时多出来
   的小时 j(s) 很低，按 1−j(s) 计入空报 —— 因此不能靠"全天报雨"刷分。两侧
   对称处理，错位 1 小时仍得到部分命中而不是等同于漏报。
3. **严格可加**：每个 (块, 模型, 天桶) 格子只落盘汇总后的 ``[H', F', N, H_strict,
   F_strict]``（逐阈值）与全样本对数雨量误差和，块缓存可逐位复算、bootstrap 可
   直接重抽样，不需要在聚合层重建时序。

同时保留 ``H_strict/F_strict``（δ=0 硬口径）用于披露"容差带来的增益"；主评分
只用容差口径。单位测试锁：k(δ≠0)=0 时软计数退化为硬计数。
"""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from .timeutil import day_index

# ---- 全谱阈值阶梯（0.1 为仪器分辨率下限；不再有 1 mm 排他门） ----
HOURLY_THRESHOLDS: tuple[float, ...] = (0.1, 0.5, 1.0, 2.5, 8.0, 16.0)
DAILY_THRESHOLDS: tuple[float, ...] = (0.1, 1.0, 10.0, 25.0, 50.0, 100.0)
#: 阈值价值权重（晴雨/小雨/中雨/大雨/暴雨的公众影响，显式价值参数）。
HOURLY_IMPACT: tuple[float, ...] = (0.12, 0.16, 0.22, 0.22, 0.16, 0.12)
DAILY_IMPACT: tuple[float, ...] = (0.10, 0.20, 0.25, 0.20, 0.15, 0.10)

#: 一次空报相当于几次漏报（成本-损失比 κ' = κ/(1−κ)，κ=0.25）。
KAPPA_FA: float = 1.0 / 3.0
#: 阈值证据参考事件数：E_k/E_ref 封顶 1，稀有阈值自动降权而不是整块删样本。
EVIDENCE_REF_EVENTS: float = 60.0

#: 小时时间核：半衰期 1 小时、最大错位 3 小时；hk[|δ|] = 0.5^|δ|。
HOURLY_MAX_SHIFT: int = 3
HOURLY_KERNEL: tuple[tuple[int, float], ...] = tuple(
    (d, 0.5 ** abs(d)) for d in range(-HOURLY_MAX_SHIFT, HOURLY_MAX_SHIFT + 1))
#: 日轨：±1 天给一半命中，±2 天以外只靠 0 时刻。
DAILY_MAX_SHIFT: int = 1
DAILY_KERNEL: tuple[tuple[int, float], ...] = (
    (-1, 0.5), (0, 1.0), (1, 0.5))


def thr_key(thr: float) -> str:
    return f"{float(thr):g}"


def _kernel_max(event: np.ndarray, kernel: tuple[tuple[int, float], ...]) -> np.ndarray:
    """沿最后一维做 ``out[:, t] = max_δ k(δ)·event[:, t+δ]``（越界按 0）。"""
    out = np.zeros(event.shape, dtype=np.float32)
    width = event.shape[1]
    for delta, weight in kernel:
        if abs(delta) >= width:
            continue
        k = np.float32(weight)
        if delta == 0:
            np.maximum(out, k * event, out=out)
        elif delta > 0:
            # 目标时刻 t 的邻域在 t+delta → 源切片从 delta 开始
            np.maximum(out[:, :width - delta],
                       k * event[:, delta:], out=out[:, :width - delta])
        else:
            d = -delta
            np.maximum(out[:, d:], k * event[:, :width - d],
                       out=out[:, d:])
    return out


def block_precip_v15_stats(
        pt: Any, block_start: str, block_days: int,
        models: tuple[str, ...] | list[str] | None = None
) -> dict[str, dict[tuple[int, int], dict[str, Any]]]:
    """计算一个 7 天（或裁剪）块内的 v15 降水充分统计量。

    返回 ``{"hourly": {(model_idx, bucket): cell}, "daily": {(model_idx, offset): cell}}``，
    每个 ``cell`` 形如::

        {"occ": {thr_key: [H_soft, F_soft, N_obs, H_strict, F_strict]},
         "amt": [err_sum, ref_sum, n], "n": n}

    ``model_idx`` 为 PairTable 的模型编码；调用方用 ``pt.models[mi]`` 映射回名字。
    """
    out: dict[str, dict[tuple[int, int], dict[str, Any]]] = {
        "hourly": {}, "daily": {}}
    if pt is None:
        return out
    start_abs = day_index(block_start)
    if start_abs is None:
        return out
    block_days = int(max(1, block_days))
    n_steps = block_days * 24
    max_lead = 16

    # ------------------------------------------------------------ 逐小时轨
    if (isinstance(getattr(pt, "h_time", None), np.ndarray)
            and pt.h_time.dtype.kind == "i" and pt.h_time.size):
        tmin = pt.h_time.astype(np.int64)
        start_min = int(start_abs) * 1440
        rel = tmin - start_min
        mask = ((rel >= 0) & (rel < n_steps * 60)
                & (pt.h_bucket >= 1)
                & np.isfinite(pt.h_rain_o) & np.isfinite(pt.h_rain_f))
        rows = np.flatnonzero(mask)
        if rows.size:
            mi = pt.h_model[rows].astype(np.int64)
            if models is not None:
                allowed = np.array([m in set(models) for m in pt.models], dtype=bool)
                keep_m = allowed[np.clip(mi, 0, len(pt.models) - 1)]
                rows = rows[keep_m]
                mi = mi[keep_m]
            if rows.size:
                st = pt.h_station_all[rows].astype(np.int64)
                hour_idx = (rel[rows] // 60).astype(np.int64)
                bucket = pt.h_bucket[rows].astype(np.int64)
                lead = pt.h_lead[rows].astype(np.int64)
                t_abs = tmin[rows]
                ro64 = pt.h_rain_o[rows].astype(np.float64)
                rf64 = pt.h_rain_f[rows].astype(np.float64)
                ro = ro64.astype(np.float32)
                rf = rf64.astype(np.float32)
                issue_min = t_abs - lead * 60

                # 序列 = (模型, 站, 起报时刻)。np.unique 压缩编码。
                pair = mi * 10000 + st
                _, pair_inv = np.unique(pair, return_inverse=True)
                _, issue_inv = np.unique(issue_min, return_inverse=True)
                raw_seq = pair_inv.astype(np.int64) * (int(issue_inv.max()) + 1) + issue_inv
                _, seq = np.unique(raw_seq, return_inverse=True)
                n_seq = int(seq.max()) + 1

                obs = np.full((n_seq, n_steps), np.nan, dtype=np.float32)
                fcst = np.full((n_seq, n_steps), np.nan, dtype=np.float32)
                # 同一序列同一时刻理论唯一；若重复（沿袭合并旧快照）后者覆盖前者
                obs[seq, hour_idx] = ro
                fcst[seq, hour_idx] = rf
                valid = np.isfinite(obs) & np.isfinite(fcst)

                nb = max_lead + 1
                cell_idx = mi.astype(np.int64) * nb + bucket.astype(np.int64)
                n_cells = len(pt.models) * nb
                seq_rows = seq

                # 量级分支：湿域（O ≥ 0.1mm）对数误差相对永远报干 E[ln(1+O)]
                # + 全样本总量（供对称总量偏差惩罚，空报也计入）。
                o0 = np.maximum(ro64, 0.0)
                f0 = np.maximum(rf64, 0.0)
                wet = ro64 >= 0.1
                err_row = np.abs(np.log1p(f0) - np.log1p(o0))
                ref_row = np.log1p(o0)
                err_sum = np.bincount(cell_idx[wet], weights=err_row[wet],
                                      minlength=n_cells)
                ref_sum = np.bincount(cell_idx[wet], weights=ref_row[wet],
                                      minlength=n_cells)
                wet_n = np.bincount(cell_idx[wet], minlength=n_cells)
                sum_o = np.bincount(cell_idx, weights=o0, minlength=n_cells)
                sum_f = np.bincount(cell_idx, weights=f0, minlength=n_cells)
                n_sum = np.bincount(cell_idx, minlength=n_cells)

                # 逐阈值软计数
                occ_acc: dict[str, list[np.ndarray]] = {}
                for thr in HOURLY_THRESHOLDS:
                    obs_ev = valid & (obs >= np.float32(thr))
                    fcst_ev = valid & (fcst >= np.float32(thr))
                    # 行位置的申报事件（只对实际在格子里的记录计）
                    o_row = obs_ev[seq_rows, hour_idx]
                    f_row = fcst_ev[seq_rows, hour_idx]
                    h_grid = _kernel_max(fcst_ev, HOURLY_KERNEL)
                    j_grid = _kernel_max(obs_ev, HOURLY_KERNEL)
                    h_row = h_grid[seq_rows, hour_idx]
                    j_row = j_grid[seq_rows, hour_idx]
                    Hsum = np.bincount(cell_idx[o_row], weights=h_row[o_row],
                                       minlength=n_cells)
                    Nobs = np.bincount(cell_idx[o_row], minlength=n_cells)
                    Fsum = np.bincount(cell_idx[f_row],
                                       weights=(1.0 - j_row[f_row]),
                                       minlength=n_cells)
                    SH = np.bincount(cell_idx[o_row & f_row], minlength=n_cells)
                    SF = np.bincount(cell_idx[f_row & ~o_row], minlength=n_cells)
                    occ_acc[thr_key(thr)] = [Hsum, Fsum, Nobs, SH, SF]
                    del obs_ev, fcst_ev, h_grid, j_grid, h_row, j_row

                # 写回字典：只在有样本的格子上建条目
                nonzero = np.flatnonzero(n_sum > 0)
                for ci in nonzero:
                    m_i = int(ci // nb)
                    b_i = int(ci % nb)
                    if m_i < 0 or m_i >= len(pt.models):
                        continue
                    occ = {}
                    for key, arrs in occ_acc.items():
                        vals = [float(a[ci]) for a in arrs]
                        if vals[2] > 0 or vals[1] > 0 or vals[0] > 0:
                            occ[key] = [round(v, 6) for v in vals]
                    out["hourly"][(m_i, b_i)] = {
                        "occ": occ,
                        "amt": [round(float(err_sum[ci]), 6),
                                round(float(ref_sum[ci]), 6),
                                int(wet_n[ci]),
                                round(float(sum_o[ci]), 6),
                                round(float(sum_f[ci]), 6)],
                        "n": int(n_sum[ci]),
                    }

    # ------------------------------------------------------------ 日轨
    if (isinstance(getattr(pt, "d_rain_o", None), np.ndarray)
            and pt.d_rain_o.size and pt.d_day_abs is not None):
        day_abs = pt.d_day_abs.astype(np.int64)
        rel = day_abs - int(start_abs)
        mask = ((rel >= 0) & (rel < block_days)
                & (pt.d_offset >= 1)
                & np.isfinite(pt.d_rain_o) & np.isfinite(pt.d_rain_f))
        rows = np.flatnonzero(mask)
        if rows.size:
            mi = pt.d_model[rows].astype(np.int64)
            if models is not None:
                allowed = np.array([m in set(models) for m in pt.models], dtype=bool)
                keep_m = allowed[np.clip(mi, 0, len(pt.models) - 1)]
                rows = rows[keep_m]
                mi = mi[keep_m]
            if rows.size:
                st = pt.d_station_all[rows].astype(np.int64)
                day_idx = rel[rows].astype(np.int64)
                offset = pt.d_offset[rows].astype(np.int64)
                issue_day = day_abs[rows] - offset
                ro64 = pt.d_rain_o[rows].astype(np.float64)
                rf64 = pt.d_rain_f[rows].astype(np.float64)
                ro = ro64.astype(np.float32)
                rf = rf64.astype(np.float32)

                pair = mi * 10000 + st
                _, pair_inv = np.unique(pair, return_inverse=True)
                _, issue_inv = np.unique(issue_day, return_inverse=True)
                raw_seq = pair_inv.astype(np.int64) * (int(issue_inv.max()) + 1) + issue_inv
                _, seq = np.unique(raw_seq, return_inverse=True)
                n_seq = int(seq.max()) + 1

                obs = np.full((n_seq, block_days), np.nan, dtype=np.float32)
                fcst = np.full((n_seq, block_days), np.nan, dtype=np.float32)
                obs[seq, day_idx] = ro
                fcst[seq, day_idx] = rf
                valid = np.isfinite(obs) & np.isfinite(fcst)

                nb = max_lead + 1
                cell_idx = mi.astype(np.int64) * nb + offset.astype(np.int64)
                n_cells = len(pt.models) * nb

                o0 = np.maximum(ro64, 0.0)
                f0 = np.maximum(rf64, 0.0)
                wet = ro64 >= 0.1
                err_row = np.abs(np.log1p(f0) - np.log1p(o0))
                ref_row = np.log1p(o0)
                err_sum = np.bincount(cell_idx[wet], weights=err_row[wet],
                                      minlength=n_cells)
                ref_sum = np.bincount(cell_idx[wet], weights=ref_row[wet],
                                      minlength=n_cells)
                wet_n = np.bincount(cell_idx[wet], minlength=n_cells)
                sum_o = np.bincount(cell_idx, weights=o0, minlength=n_cells)
                sum_f = np.bincount(cell_idx, weights=f0, minlength=n_cells)
                n_sum = np.bincount(cell_idx, minlength=n_cells)

                occ_acc = {}
                for thr in DAILY_THRESHOLDS:
                    obs_ev = valid & (obs >= np.float32(thr))
                    fcst_ev = valid & (fcst >= np.float32(thr))
                    o_row = obs_ev[seq, day_idx]
                    f_row = fcst_ev[seq, day_idx]
                    h_grid = _kernel_max(fcst_ev, DAILY_KERNEL)
                    j_grid = _kernel_max(obs_ev, DAILY_KERNEL)
                    h_row = h_grid[seq, day_idx]
                    j_row = j_grid[seq, day_idx]
                    Hsum = np.bincount(cell_idx[o_row], weights=h_row[o_row],
                                       minlength=n_cells)
                    Nobs = np.bincount(cell_idx[o_row], minlength=n_cells)
                    Fsum = np.bincount(cell_idx[f_row],
                                       weights=(1.0 - j_row[f_row]),
                                       minlength=n_cells)
                    SH = np.bincount(cell_idx[o_row & f_row], minlength=n_cells)
                    SF = np.bincount(cell_idx[f_row & ~o_row], minlength=n_cells)
                    occ_acc[thr_key(thr)] = [Hsum, Fsum, Nobs, SH, SF]
                    del obs_ev, fcst_ev, h_grid, j_grid, h_row, j_row

                nonzero = np.flatnonzero(n_sum > 0)
                for ci in nonzero:
                    m_i = int(ci // nb)
                    o_i = int(ci % nb)
                    if m_i < 0 or m_i >= len(pt.models):
                        continue
                    occ = {}
                    for key, arrs in occ_acc.items():
                        vals = [float(a[ci]) for a in arrs]
                        if vals[2] > 0 or vals[1] > 0 or vals[0] > 0:
                            occ[key] = [round(v, 6) for v in vals]
                    out["daily"][(m_i, o_i)] = {
                        "occ": occ,
                        "amt": [round(float(err_sum[ci]), 6),
                                round(float(ref_sum[ci]), 6),
                                int(wet_n[ci]),
                                round(float(sum_o[ci]), 6),
                                round(float(sum_f[ci]), 6)],
                        "n": int(n_sum[ci]),
                    }
    return out


def evidence_counts_from_obs(
        obs_maps: dict[str, dict], station_ids: list[str],
        block_list: list[dict], daily_min_hours: int = 20
) -> dict[str, dict[float, int]]:
    """窗口内**独立观测事件数** E_k（站×时刻 / 站×日去重，与预报源无关）。

    供阈值证据权重 ``ω_k = impact_k·min(1, E_k/E_ref)`` 使用：稀有档自动降权，
    干燥窗口的阈值不会因 1/p 放大噪声。只读观测，不读任何预报源成绩。
    """
    days: set[str] = set()
    for b in block_list:
        s, e = b.get("start"), b.get("end")
        if not s or not e:
            continue
        d0 = date.fromisoformat(str(s)[:10])
        d1 = date.fromisoformat(str(e)[:10])
        for off in range(max(0, (d1 - d0).days) + 1):
            days.add(date.fromordinal(d0.toordinal() + off).isoformat())
    h_counts = {thr: 0 for thr in HOURLY_THRESHOLDS}
    d_counts = {thr: 0 for thr in DAILY_THRESHOLDS}
    for sid in station_ids:
        raw = obs_maps.get(sid) or {}
        by_day: dict[str, dict[str, Any]] = {}
        for ts, rec in raw.items():
            day = str(ts)[:10]
            if day not in days or not isinstance(rec, dict):
                continue
            rv = rec.get("rain")
            if rv is None:
                continue
            try:
                r = float(rv)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(r):
                continue
            for thr in HOURLY_THRESHOLDS:
                if r >= thr:
                    h_counts[thr] += 1
            slot = by_day.setdefault(day, {"sum": 0.0, "n": 0})
            slot["sum"] += r
            slot["n"] += 1
        for slot in by_day.values():
            if slot["n"] < daily_min_hours:
                continue
            for thr in DAILY_THRESHOLDS:
                if slot["sum"] >= thr:
                    d_counts[thr] += 1
    return {"hourly": h_counts, "daily": d_counts}
