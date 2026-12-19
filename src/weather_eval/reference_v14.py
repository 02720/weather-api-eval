"""skill-v14 的观测侧参照构造（严格因果、源无关、池无关）。

两个产物：

* ``temp_ref``：逐 ``(分量, 时效)`` 的诚实温度参照误差 ``{rmse, mae}``。
  对每个有效日 ``d`` 与提前 ``ℓ`` 天（``issue_day = d − ℓ``）：

  - **持续性 + 日变化订正**：取起报时刻之前 24h 内最新一条观测
    ``y(t_last)``，加上气候日变化 ``μ(h) − μ(h_last)`` 作为目标时刻 ``h``
    的免费预报；
  - **气候态**：起报日之前 15 天、同一时刻的观测均值；
  - 两者按逐时效最优比例 ``α ∈ [0, 1]`` 混合（只用观测侧样本，1 个系数/时效）。

  与旧 ``target`` 口径（``valid_t − 24h``）不同：对 ``ℓ ≥ 2`` 不再使用目标日
  之前的观测，长时效尺子不再偷看未来；与 ``max(clim, persist)`` 不同：取更强
  的免费方法（混合后误差更小），50 分 = 打平"当时能免费拿到的最好方法"。

* ``amt_ref``：逐 ``(track, block)`` 的"永远报干"湿域对数误差
  ``E[ln(1+O) | O ≥ wet_threshold]``。它只由观测与块日历决定，是雨量技能
  ``1 − amt_log_err / e_dry`` 的因果参照（0 = 打平永远报干，1 = 完美）。

本模块只读观测，不读任何预报源成绩；因此增删预报源不会改变参照。
"""

from __future__ import annotations

from collections import defaultdict
import datetime as dt
import math
from typing import Any, Iterable, Mapping

import numpy as np

TEMP_COMPONENTS: tuple[str, ...] = ("t_hourly", "t_max", "t_min")
REF_WINDOW_DAYS = 15
REF_MIN_DAYS = 5
DAILY_MIN_HOURS = 20
MAX_LEADS = 16


def _block_days(blocks: Iterable[Mapping[str, Any]]) -> list[str]:
    days: set[str] = set()
    for b in blocks:
        s, e = b.get("start"), b.get("end")
        if not s or not e:
            continue
        d0 = dt.date.fromisoformat(str(s)[:10])
        d1 = dt.date.fromisoformat(str(e)[:10])
        if d1 < d0:
            continue
        for off in range((d1 - d0).days + 1):
            days.add((d0 + dt.timedelta(days=off)).isoformat())
    return sorted(days)


def _obs_tables(obs_maps: Mapping[str, Mapping[str, Any]], station_ids: list[str]
                ) -> tuple[dict[str, dict[str, float]],
                           dict[str, dict[str, tuple[float, float]]]]:
    """从观测表抽出逐小时气温与逐日最高/最低（与 evaluate 同口径）。"""
    obs_h: dict[str, dict[str, float]] = {}
    obs_d: dict[str, dict[str, tuple[float, float]]] = {}
    for sid in station_ids:
        raw = obs_maps.get(sid) or {}
        hm: dict[str, float] = {}
        by_day: dict[str, list[float]] = defaultdict(list)
        for ts, rec in raw.items():
            if not isinstance(rec, Mapping):
                continue
            v = rec.get("temp")
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fv):
                continue
            key = str(ts)[:16]
            hm[key] = fv
            by_day[key[:10]].append(fv)
        obs_h[sid] = hm
        obs_d[sid] = {
            d: (max(v), min(v)) for d, v in by_day.items()
            if len(v) >= DAILY_MIN_HOURS
        }
    return obs_h, obs_d


class _ClimCache:
    """起报日之前 15 天同时刻均值（逐站、逐日缓存）。"""

    def __init__(self, obs_h: dict[str, dict[str, float]]):
        self.obs_h = obs_h
        self._cache: dict[tuple[str, str], list[float | None]] = {}

    def hourly(self, sid: str, issue_day: str) -> list[float | None]:
        key = (sid, issue_day)
        got = self._cache.get(key)
        if got is not None:
            return got
        d0 = dt.date.fromisoformat(issue_day)
        vals: list[list[float]] = [[] for _ in range(24)]
        hm = self.obs_h.get(sid) or {}
        for back in range(1, REF_WINDOW_DAYS + 1):
            day = (d0 - dt.timedelta(days=back)).isoformat()
            for h in range(24):
                v = hm.get(f"{day}T{h:02d}:00")
                if v is not None:
                    vals[h].append(v)
        means: list[float | None] = [
            float(np.mean(v)) if len(v) >= REF_MIN_DAYS else None
            for v in vals
        ]
        self._cache[key] = means
        return means


def _latest_before(obs_h: dict[str, float], issue_dt: dt.datetime
                   ) -> tuple[float, int] | None:
    """起报时刻之前 24h 内最新一条观测 ``(value, hour)``。"""
    for back_h in range(1, 25):
        t = issue_dt - dt.timedelta(hours=back_h)
        v = obs_h.get(t.strftime("%Y-%m-%dT%H:%M"))
        if v is not None:
            return float(v), int(t.hour)
    return None


def _daily_persist(obs_d: dict[str, tuple[float, float]], issue_day: str,
                   idx: int) -> float | None:
    d0 = dt.date.fromisoformat(issue_day)
    for back in range(1, 10):
        day = (d0 - dt.timedelta(days=back)).isoformat()
        v = obs_d.get(day)
        if v is not None:
            return float(v[idx])
    return None


def _daily_clim(obs_d: dict[str, tuple[float, float]], issue_day: str,
                idx: int) -> float | None:
    d0 = dt.date.fromisoformat(issue_day)
    vals: list[float] = []
    for back in range(1, REF_WINDOW_DAYS + 1):
        day = (d0 - dt.timedelta(days=back)).isoformat()
        v = obs_d.get(day)
        if v is not None:
            vals.append(float(v[idx]))
    return float(np.mean(vals)) if len(vals) >= REF_MIN_DAYS else None


def _blend_stats(recs: list[tuple[float, float | None, float | None]]
                 ) -> dict[str, float | None]:
    """对 (y, p, c) 记录拟合最优混合比例并返回参照 RMSE / MAE。"""
    both = [(y, p, c) for y, p, c in recs
            if p is not None and c is not None]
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
        return {"rmse": None, "mae": None, "alpha": alpha, "n": 0}
    return {"rmse": float(math.sqrt(se / w)), "mae": float(ae / w),
            "alpha": alpha, "n": int(w)}


def build_honest_reference(
        station_ids: list[str],
        obs_maps: Mapping[str, Mapping[str, Any]],
        blocks: Iterable[Mapping[str, Any]],
        *,
        max_leads: int = MAX_LEADS,
        wet_hourly_mm: float = 1.0,
        wet_daily_mm: float = 1.0,
) -> tuple[dict[str, list[dict[str, float | None]]],
           dict[tuple[str, int], float]]:
    """从观测构造 ``(temp_ref, amt_ref)``。

    返回的 ``temp_ref`` 形状：``{component: [ {rmse, mae, alpha, n}, ... ]}``，
    列表下标 ``lead-1``；``amt_ref`` 形状：``{(track, block_index): e_dry}``。
    """
    station_ids = list(station_ids)
    obs_h, obs_d = _obs_tables(obs_maps, station_ids)
    days = _block_days(blocks)
    clim = _ClimCache(obs_h)

    # 逐 (分量, 时效) 收集 (y, p, c)
    recs: dict[tuple[str, int], list[tuple[float, float | None, float | None]]] = {
        (comp, lead): [] for comp in TEMP_COMPONENTS
        for lead in range(1, max_leads + 1)
    }
    for sid in station_ids:
        hm = obs_h.get(sid) or {}
        dm = obs_d.get(sid) or {}
        for d in days:
            dd = dt.date.fromisoformat(d)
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
                    recs[("t_hourly", lead)].append((float(y), p, c))
                y_ext = dm.get(d)
                if y_ext is not None:
                    for comp, idx in (("t_max", 0), ("t_min", 1)):
                        p_d = _daily_persist(dm, issue_day, idx)
                        c_d = _daily_clim(dm, issue_day, idx)
                        recs[(comp, lead)].append((float(y_ext[idx]), p_d, c_d))

    temp_ref: dict[str, list[dict[str, float | None]]] = {}
    for comp in TEMP_COMPONENTS:
        rows: list[dict[str, float | None]] = []
        for lead in range(1, max_leads + 1):
            rows.append(_blend_stats(recs[(comp, lead)]))
        temp_ref[comp] = rows

    # ---- 降水干参照：逐 (track, block) 的 E[ln(1+O)]（O ≥ wet threshold） ----
    amt_ref: dict[tuple[str, int], float] = {}
    block_list = list(blocks)
    for ki, b in enumerate(block_list):
        s, e = b.get("start"), b.get("end")
        if not s or not e:
            continue
        s, e = str(s)[:10], str(e)[:10]
        h_vals: list[float] = []
        d_vals: list[float] = []
        for sid in station_ids:
            raw = obs_maps.get(sid) or {}
            by_day: dict[str, float] = defaultdict(float)
            for ts, rec in raw.items():
                day = str(ts)[:10]
                if day < s or day > e or not isinstance(rec, Mapping):
                    continue
                rv = rec.get("rain")
                if rv is None:
                    continue
                try:
                    r = float(rv)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(r):
                    continue
                by_day[day] += r
                if r >= float(wet_hourly_mm):
                    h_vals.append(r)
            for r in by_day.values():
                if r >= float(wet_daily_mm):
                    d_vals.append(r)
        if h_vals:
            amt_ref[("hourly", ki)] = float(np.mean(np.log1p(h_vals)))
        if d_vals:
            amt_ref[("daily", ki)] = float(np.mean(np.log1p(d_vals)))
    return temp_ref, amt_ref
