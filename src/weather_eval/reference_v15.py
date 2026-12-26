"""skill-v15 观测侧参照：诚实因果温度参照（全局 + 逐块）+ 降水证据计数。

与 v14 的差别（吸取 H 报告 P2/P5 的第一性原理修法）：

* 温度参照仍只用观测侧、起报时刻可得的信息（最新观测 + 日变化订正 与 前 15 天
  同时刻气候态的最优混合），**不读任何预报源成绩**；
* 额外给出**逐 7 天块 × 时效**的参照误差 ``temp_ref_block``：同一个月里不同天气
  过程的难度不同，只有用同一批观测上的参照误差作分母，``ln(ref/RMSE)`` 才是
  观测定义的"这道题的真实难度"，而不是由参评源成绩拟合出来的相对格效应；
* 降水证据计数 ``evidence_counts``：窗口内独立观测事件数（站×时 / 站×日去重），
  用于阈值证据权重，与任何预报源无关。

本模块只读观测，增删预报源不会改变任何输出。
"""
from __future__ import annotations

from collections import defaultdict
import datetime as dt
import math
from typing import Any, Iterable, Mapping

import numpy as np

from .precip_v15 import evidence_counts_from_obs
from .reference_v14 import (_ClimCache, _daily_clim, _daily_persist,
                            _latest_before, _obs_tables)

TEMP_COMPONENTS: tuple[str, ...] = ("t_hourly", "t_max", "t_min")
MAX_LEADS = 16


def _block_day_map(blocks: Iterable[Mapping[str, Any]]) -> tuple[dict[str, int], int]:
    out: dict[str, int] = {}
    for ki, b in enumerate(blocks):
        s, e = b.get("start"), b.get("end")
        if not s or not e:
            continue
        d0 = dt.date.fromisoformat(str(s)[:10])
        d1 = dt.date.fromisoformat(str(e)[:10])
        if d1 < d0:
            continue
        for off in range((d1 - d0).days + 1):
            out[(d0 + dt.timedelta(days=off)).isoformat()] = ki
    return out, len(list(blocks))


def _fit_alpha(recs: list[tuple[float, float | None, float | None]]) -> float:
    both = [(y, p, c) for y, p, c in recs if p is not None and c is not None]
    alpha = 1.0
    if both:
        y = np.array([x[0] for x in both], dtype=float)
        p = np.array([x[1] for x in both], dtype=float)
        c = np.array([x[2] for x in both], dtype=float)
        d = p - c
        den = float(np.mean(d * d))
        if den > 1e-12:
            alpha = float(np.mean((y - c) * d) / den)
        alpha = min(1.0, max(0.0, alpha))
    return alpha


def _eval_blend(recs: list[tuple[float, float | None, float | None]],
                alpha: float) -> dict[str, float | None]:
    se = ae = w = 0.0
    for y, p, c in recs:
        if p is not None and c is not None:
            r = alpha * p + (1.0 - alpha) * c
        elif p is not None:
            r = p
        elif c is not None:
            r = c
        else:
            continue
        se += (y - r) ** 2
        ae += abs(y - r)
        w += 1.0
    if w <= 0:
        return {"rmse": None, "mae": None, "n": 0}
    return {"rmse": float(math.sqrt(se / w)), "mae": float(ae / w),
            "n": int(w)}


def build_reference_v15(
        station_ids: list[str],
        obs_maps: Mapping[str, Mapping[str, Any]],
        blocks: Iterable[Mapping[str, Any]],
        *,
        max_leads: int = MAX_LEADS,
        daily_min_hours: int = 20,
) -> dict[str, Any]:
    """返回 ``{"temp_ref", "temp_ref_block", "evidence_counts"}``。

    - ``temp_ref[comp][lead-1]``：全窗口逐 (分量, 时效) 的参照 ``{rmse, mae, alpha, n}``；
    - ``temp_ref_block[comp][ki][lead-1]``：逐块的参照误差（同一 alpha）——
      用于观测定义的难度对齐；
    - ``evidence_counts``：``{"hourly": {thr: E}, "daily": {thr: E}}``。
    """
    station_ids = list(station_ids)
    block_list = [dict(b) for b in blocks]
    obs_h, obs_d = _obs_tables(obs_maps, station_ids)
    day_to_block, _ = _block_day_map(block_list)
    days = sorted(day_to_block)
    clim = _ClimCache(obs_h)

    recs: dict[tuple[str, int], list] = {
        (comp, lead): []
        for comp in TEMP_COMPONENTS for lead in range(1, max_leads + 1)
    }
    recs_b: dict[tuple[str, int, int], list] = defaultdict(list)

    for sid in station_ids:
        hm = obs_h.get(sid) or {}
        dm = obs_d.get(sid) or {}
        for d in days:
            dd = dt.date.fromisoformat(d)
            ki = day_to_block.get(d)
            for lead in range(1, max_leads + 1):
                issue_day = (dd - dt.timedelta(days=lead)).isoformat()
                means = clim.hourly(sid, issue_day)
                for h in range(24):
                    y = hm.get(f"{d}T{h:02d}:00")
                    if y is None:
                        continue
                    issue_dt = (dt.datetime.fromisoformat(f"{d}T{h:02d}:00")
                                - dt.timedelta(days=lead))
                    c = means[h]
                    p: float | None = None
                    lo = _latest_before(hm, issue_dt)
                    if lo is not None:
                        y_last, h_last = lo
                        mu_h, mu_last = means[h], means[h_last]
                        if mu_h is not None and mu_last is not None:
                            p = y_last + (mu_h - mu_last)
                    if p is None:
                        p = hm.get(f"{issue_day}T{h:02d}:00")
                    rec = (float(y), p, c)
                    recs[("t_hourly", lead)].append(rec)
                    if ki is not None:
                        recs_b[("t_hourly", lead, ki)].append(rec)
                y_ext = dm.get(d)
                if y_ext is not None:
                    for comp, idx in (("t_max", 0), ("t_min", 1)):
                        p_d = _daily_persist(dm, issue_day, idx)
                        c_d = _daily_clim(dm, issue_day, idx)
                        rec = (float(y_ext[idx]), p_d, c_d)
                        recs[(comp, lead)].append(rec)
                        if ki is not None:
                            recs_b[(comp, lead, ki)].append(rec)

    temp_ref: dict[str, list[dict[str, float | None]]] = {}
    temp_ref_block: dict[str, dict[int, list[dict[str, float | None]]]] = {
        comp: {} for comp in TEMP_COMPONENTS}
    for comp in TEMP_COMPONENTS:
        rows: list[dict[str, float | None]] = []
        alphas: list[float] = []
        for lead in range(1, max_leads + 1):
            alpha = _fit_alpha(recs[(comp, lead)])
            alphas.append(alpha)
            st = _eval_blend(recs[(comp, lead)], alpha)
            st["alpha"] = alpha
            rows.append(st)
        temp_ref[comp] = rows
        for ki in range(len(block_list)):
            brows: list[dict[str, float | None]] = []
            for lead in range(1, max_leads + 1):
                alpha = alphas[lead - 1]
                st = _eval_blend(recs_b.get((comp, lead, ki), []), alpha)
                st["alpha"] = alpha
                brows.append(st)
            temp_ref_block[comp][ki] = brows

    evidence = evidence_counts_from_obs(
        dict(obs_maps), station_ids, block_list,
        daily_min_hours=daily_min_hours)
    return {"temp_ref": temp_ref,
            "temp_ref_block": temp_ref_block,
            "evidence_counts": evidence}
