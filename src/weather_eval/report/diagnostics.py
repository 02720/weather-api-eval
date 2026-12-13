"""报告页的"统计诊断层"：把对抗式审查里"该披露但还没算"的几项落成真数字。

这一层的定位（第一性原理）：评估层回答"谁第几名"，诊断层回答"这个第几名值多少
信任"。两者必须分开——诊断层只读冻结快照与已算好的榜单，**不改任何指标口径**，
因此它算出来的东西永远不会改变总榜逐位结果（回归测试锁定）。

当前提供的诊断：

1. ``cross_source_correlation``（审查 P0-1）
   从冻结快照重建各家在同一批"站点 × 有效时刻 × 提前天数"上的温度误差序列，估计
   两两相关。26 家同榜里 11 家共享 Open-Meteo 的同一条时间轴与同一个起报锚点，
   5 个天机变体出自同一家产品——它们不是 26 份独立证据。输出 ρ̄、相关族、以及
   k_eff = m/(1+(m−1)ρ̄)（多重比较的有效检验数）。
2. ``station_rho``（审查 P1-4）
   按**站对**披露 ρ̄（不再是"全部站对的平均"这一个标量），并给出有效独立站数。
3. ``fingerprint_drift``（审查 P1-5）
   本项目最危险的失效形态是"HTTP 200 + 语义已变"：降水从累计变瞬时、时间从 UTC
   变北京时、返回点数被静默截断。这些都写在快照契约里，逐轮比对即可发现。
4. ``bridge_and_jackknife``（审查 P1-1）
   长时效段只有少数源覆盖，短时效段人人都在——两段之间的相对位置靠少数"桥梁源"
   串起来。逐个剔除入设计的源重算行分，直接回答"这张榜是不是被一两家撑着"。
5. ``corridor_sensitivity``（审查 P0-2）
   敏感性分析此前只扰动了**权重**，但决定名次的还有**口径**：n_eff 入围门槛、
   ridge 收缩、格子权重门槛、长尾桶门槛。这些改变的不是"各项占多少"，而是
   "哪些样本算数"。逐个重算总榜，报告 Spearman 与前十换了几家。

全部为**纯函数式**的离线计算：输入是 data/ 与已算好的榜单，输出是一份可序列化
的 dict。接入方式是把它并进 ``meta.diagnostics`` 由报告页展示——**本轮尚未接入**：
报告页仍沿用远端的单文件内联设计，诊断结果目前只能由调用方自行读取。
"""
from __future__ import annotations

import glob
import gzip
import json
import logging
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from ..timeutil import parse_iso as _timeutil_parse_iso, lower_split, upper_split, minute_index
from ..storage import canonical_model
from .. import stats as st

logger = logging.getLogger(__name__)

# 参与跨源相关的提前天数区间：与总榜的入榜时效范围一致（1~10 天），
# 超出这个区间的格子只有极少数源覆盖，相关估计会被个别源的缺测模式主导。
CROSS_SOURCE_LEAD_DAYS = (1, 10)
# 样本键的位布局：站编码在 bit 56+，低 56 位是"时刻键 << 8 | 提前天数"。
# 站对相关必须只用低 56 位对齐（见 station_rho），跨源相关用整键。
_KEY_STATION_SHIFT = 56
_KEY_LOW_MASK = (1 << _KEY_STATION_SHIFT) - 1


def _sample_key(station_idx: int, time_code: int, lead_days: int) -> int:
    """(站, 时刻编码, 提前天数) → 单个整数样本键（纯标识，不含排序语义）。

    时刻编码是分钟序号（< 2^25）或非标准时刻的合成编码（≥ 2^40），两者
    在 56 位内互不碰撞；提前天数落在 1..10，偏移 128 后恰好占低 8 位。
    """
    return ((station_idx << _KEY_STATION_SHIFT) | (time_code << 8)
            | (lead_days + 128))


# 指纹漂移比对的时间分界：把周期切成前后两半，比较两半的契约字段众数
FINGERPRINT_SPLIT_FRACTION = 0.5


# ------------------------------------------------------------------ 数据读取
def _read_json(path: str) -> dict | None:
    try:
        if path.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:            # 单份损坏快照不该让整份诊断失败
        logger.warning("快照读取失败 %s：%s", path, exc)
        return None


def _snapshot_files(station_dir: Path) -> list[str]:
    return sorted(glob.glob(str(station_dir / "*.json"))) + sorted(
        glob.glob(str(station_dir / "*.json.gz")))


def _parse_iso(s: str) -> datetime | None:
    """时间戳解析（走 timeutil 的共享 lru_cache）。

    为什么不在这里自己写一份 `datetime.fromisoformat`：诊断层要遍历窗口内的
    **全部**快照的每一个有效时刻，实测 210 万次调用、3.7 s，而这些时间字符串
    的唯一值只有几千个——各家模型共享同一条时间轴。缓存把解析从热点里消掉，
    且与 `evaluate.collect` 走的是**同一个**缓存对象，收益不重复计算。

    返回 None 而不是抛异常：单份损坏快照不该让整份诊断失败，与 `_read_json`
    的兜底哲学一致。
    """
    try:
        return _timeutil_parse_iso(s)
    except (ValueError, TypeError):
        return None


def load_observations(obs_dir: Path, months: Iterable[str]) -> dict[str, dict]:
    """读实况：{time_iso: {"temp": float|None, "rain": float|None}}。"""
    out: dict[str, dict] = {}
    for month in months:
        p = obs_dir / f"{month}.json"
        if not p.exists():
            continue
        raw = _read_json(str(p))
        if not isinstance(raw, dict):
            continue
        for t, rec in raw.items():
            if not isinstance(rec, dict):
                continue
            out[t] = {"temp": rec.get("temp"), "rain": rec.get("rain")}
    return out


def iter_error_samples(forecasts_root: Path, obs_by_station: dict[str, dict],
                       months: list[str], start: str | None = None,
                       end: str | None = None,
                       snapshots: dict[tuple[str, str], list[dict]] | None = None,
                       with_rain: bool = False,
                       ) -> tuple[dict[str, dict[int, float]],
                                   dict[str, dict[int, float]]]:
    """遍历全部冻结快照，重建"逐样本误差"。

    返回 ``(temp_err, rain_err)``，结构均为 ``{model: {sample_key: error}}``。
    ``sample_key`` 是站点编码、分钟序号（非标准时刻用合成编码）与提前天数压成的
    单个整数；键只用于"同一物理样本"的配对，结构见 `station_rho` 的解码。
    ``with_rain=False``（默认）时 rain_err 恒为空 dict：当前的三个消费者
    （cross_source_correlation / station_rho / Holm k_eff）全部只吃温度误差，
    降水分支算完即弃（实测白占诊断层内层循环约一半工作量）。需要降水分列的
    未来诊断显式传 ``with_rain=True``。

    键为什么是三元组：跨源相关必须在**同一个物理样本**上比。同一有效时刻、同一
    提前天数、同一站点的两家预报，面对的是同一批天气与同一个锚点误差——这才是
    "同源冗余"的物理来源。缺测小时自然跳过，不做任何插补（插补会凭空制造相关）。

    error 的符号统一为「预报 − 实况」：相关的符号不依赖方向，但一致的定义便于复核。

    snapshots：调用方已在内存里的快照（``{(station, model): [snap, ...]}``）。
    给了它就**不再读盘**（TASK-04：诊断层此前把 build_report 已经读过的全量快照
    又读了一遍）。
    ⚠️ 语义纪律：诊断层读的是窗口内的**全部**快照，含被评估排除的（残缺、未封存）。
    传入的必须同样是"未过滤"的全量快照——顺手把被评估排除的剔掉，会让
    `cross_source_correlation` / `fingerprint_drift` 的口径静默改变。
    """
    temp_err: dict[str, dict[int, float]] = {}
    rain_err: dict[str, dict[int, float]] = {}
    lo, hi = CROSS_SOURCE_LEAD_DAYS
    t_start = _parse_iso(start) if start else None
    t_end = _parse_iso(end) if end else None
    # 样本键压成单个整数（见 _sample_key）：诊断层要为每个 (模型, 站点, 时刻,
    # 提前天数) 存一个误差，三元组字符串键在百万级下既占内存又拖慢哈希/排序。
    # 站点编码在一次调用内固定，时刻用分钟序号（非标准格式退回互不冲突的
    # 合成编码），提前天数只用低 8 位。整键仍是纯标识，不改变任何配对。
    station_code = {sid: i for i, sid in enumerate(obs_by_station)}
    synthetic_time: dict[str, int] = {}

    if snapshots is not None:
        pairs = [(station, model, snap)
                 for (station, model), snaps in sorted(snapshots.items())
                 for snap in snaps]
    else:
        pairs = None

    def _iter_pairs():
        """产出 (station, model, snap)；有内存快照时用它，否则走目录。"""
        if pairs is not None:
            yield from pairs
            return
        for station_dir in sorted(Path(forecasts_root).iterdir()):
            if not station_dir.is_dir():
                continue
            for model_dir in sorted(station_dir.iterdir()):
                if not model_dir.is_dir():
                    continue
                for path in _snapshot_files(model_dir):
                    snap = _read_json(path)
                    if isinstance(snap, dict):
                        yield station_dir.name, model_dir.name, snap

    for station, model, snap in _iter_pairs():
        # 沿袭归并（storage.FORECAST_MODEL_LINEAGE）：目录流路径下旧 id 目录的
        # 存档并入接替系列；内存快照路径的键已是规范 id，此处为幂等映射。
        # 诊断层的"同源冗余/独立信源"结论必须按系列而非服务 id 计——把同一
        # 产品的两代服务 id 当成两家信源，会凭空稀释跨源相关。
        model = canonical_model(model)
        obs = obs_by_station.get(station) or {}
        if not obs:
            continue
        station_idx = station_code[station]
        t_map = temp_err.setdefault(model, {})
        r_map = rain_err.setdefault(model, {}) if with_rain else None
        issue_iso = snap.get("issue_iso") or ""
        issue = _parse_iso(issue_iso)
        if issue is None:
            continue
        # 分钟序号快路径（与 collect 同源，timeutil 已论证逐位等价）：issue 与
        # 有效时刻都是分钟分辨率时，(im差) // 1440 即逐点 timedelta 整除的
        # lead_days；任一侧不符合该格式（None）必须回退 datetime 路径——
        # 绝不把"解析不了"当成 0
        issue_im = minute_index(issue_iso)
        # ---- 三段剪枝（2026-10 性能轮）：把逐点判定换成"下标区间" ----
        # 本函数原本对窗口内**每一个**有效时刻都做一次 datetime 解析 + 两次
        # datetime 比较 + 一次 timedelta 整除（实测 210 万次调用、独占 6.2 s），而
        # 三段过滤的判据全是"时间先后"：
        #   · 评估窗口 [start, end]；
        #   · 提前天数窗口 [lo, hi] ⇒ 有效时刻落在 [issue+lo 天, issue+(hi+1) 天)；
        #   · 该时刻必须有观测（obs 查表，无法剪枝）。
        # 存档时间轴是分钟分辨率的定长 ISO 且升序（212 万点实测），故字典序 ==
        # 时间序，两个区间都能一次二分定界（定界函数与 collect 共用 timeutil，
        # 含"边界带秒"的等价处理）。lead_days 走 minute_index 的整数快路径
        # （与 collect 同源、逐位等价），issue/时刻不符合分钟格式时回退 datetime。
        # 剪枝要求时间轴是**升序 list**（bisect 的前提）。类型不符就整份跳过：
        # 原实现用 enumerate 容忍任何可迭代对象，但那只会产出无意义的键。处置
        # 纪律与 collect 的 _snapshot_struct_valid 一致——畸形存档降级为不入样，
        # 绝不拖垮整段诊断。
        times = snap.get("hourly_time")
        if not isinstance(times, list) or not times:
            continue
        data = snap.get("data") or {}
        if not isinstance(data, dict) or not times:
            continue
        lo_i = lower_split(times, t_start) if t_start is not None else 0
        hi_i = upper_split(times, t_end) if t_end is not None else len(times)
        # 提前天数窗口：lead_days = (vt − issue) // 1天，故 [lo, hi] 对应
        # 半开区间 [issue + lo 天, issue + (hi+1) 天)
        lo_i = max(lo_i, lower_split(times, issue + timedelta(days=lo)))
        hi_i = min(hi_i, lower_split(times, issue + timedelta(days=hi + 1)))
        if lo_i >= hi_i:
            continue
        # 一份快照可能同时封装多个模型（Open-Meteo 批量接口）；数据键同样按
        # 沿袭映射——归并存的旧 id 键计入接替系列
        for mid, series in data.items():
            if not isinstance(series, dict):
                continue
            key_model = (canonical_model(mid)
                         if mid in (snap.get("models") or []) else model)
            temps = series.get("temperature_2m") or []
            rains = series.get("precipitation") or []
            tg = t_map if key_model == model else temp_err.setdefault(key_model, {})
            rg = (r_map if key_model == model else rain_err.setdefault(key_model, {})) \
                if with_rain else None
            for idx in range(lo_i, hi_i):
                t_iso = times[idx]
                rec = obs.get(t_iso)
                if not rec:
                    continue
                t_im = minute_index(t_iso)
                if t_im is not None and issue_im is not None:
                    lead_days = (t_im - issue_im) // 1440
                else:
                    vt = _parse_iso(t_iso)
                    if vt is None:
                        continue
                    lead_days = int((vt - issue) // timedelta(days=1))
                t_code = minute_index(t_iso)
                if t_code is None:
                    # 非标准时间格式：给一个只在本次调用内有效的合成编码。
                    # 起点远高于分钟序号可能达到的量级，两类编码永不碰撞；
                    # 键只用于配对，不参与按时间排序的语义判断。
                    t_code = synthetic_time.get(t_iso)
                    if t_code is None:
                        t_code = (1 << 40) + len(synthetic_time)
                        synthetic_time[t_iso] = t_code
                key = _sample_key(station_idx, t_code, lead_days)
                if idx < len(temps) and rec.get("temp") is not None:
                    fv = temps[idx]
                    if isinstance(fv, (int, float)) and abs(float(fv)) < 900:
                        tg[key] = float(fv) - float(rec["temp"])
                if r_map is not None and idx < len(rains) and rec.get("rain") is not None:
                    fv = rains[idx]
                    if isinstance(fv, (int, float)) and float(fv) >= 0:
                        # 降水用"有无"的偏离（观测 −0.5/预报 +0.5 会互相抵消）
                        rg[key] = float(fv) - float(rec["rain"])
    return temp_err, rain_err


# ------------------------------------------------------------------ P0-1 跨源相关
def cross_source_correlation(temp_err: dict[str, dict[tuple, float]],
                             families: dict[str, str] | None = None,
                             min_overlap: int = st.SOURCE_CORR_MIN_OVERLAP,
                             ) -> dict[str, Any]:
    """跨源冗余的完整诊断（审查 P0-1 的主产出）。"""
    usable = {m: s for m, s in temp_err.items() if len(s) >= min_overlap}
    if len(usable) < 3:
        return {"available": False,
                "reason": f"可用于估计跨源相关的源不足 3 家（实得 {len(usable)} 家）",
                "n_models": len(usable)}
    out = st.source_corr_cluster(usable, families=families, min_overlap=min_overlap)
    out["samples_per_model"] = {m: len(s) for m, s in sorted(usable.items())}
    out["excluded_small"] = sorted(set(temp_err) - set(usable))
    return out


# ------------------------------------------------------------------ P1-4 站对相关
def station_rho(temp_err: dict[str, dict[Any, float]],
                min_overlap: int = st.CROSS_STATION_MIN_OVERLAP,
                station_names: list[str] | None = None) -> dict[str, Any]:
    """按站对披露 ρ̄：逐源算再按 Fisher-z 合并，而不是把所有源混成一个序列。

    混成一个序列会让"某源在某站缺测"变成噪声；逐源算、再合并，才是"站间冗余"
    这个量的正确口径（与 cross_station_rho 的既有口径一致）。

    station_names：`iter_error_samples` 把样本键压成整数后（bit 56 以上为站编码），
    站名由这张编码表还原；键仍是旧三元组的调用方无需传它。
    """
    int_keys = False
    for series in temp_err.values():
        sample = next(iter(series), None)
        if sample is not None:
            int_keys = isinstance(sample, int)
            break
    if int_keys and station_names is None:
        raise ValueError("整数样本键需要 station_names 才能还原站点名")
    if int_keys:
        stations = sorted({station_names[k >> _KEY_STATION_SHIFT]  # type: ignore[index]
                           for s in temp_err.values() for k in s})
    else:
        stations = sorted({k[0] for s in temp_err.values() for k in s})
    if len(stations) < 2:
        return {"available": False, "reason": "站点数不足 2", "stations": stations}

    acc: dict[tuple[str, str], list[tuple[float, int]]] = {}
    for model, series in temp_err.items():
        by_station: dict[str, dict[Any, float]] = {}
        if int_keys:
            for k, v in series.items():
                # 站对相关必须在**去掉站编码**后对齐：同一时刻/时效的键在
                # 不同站之间必须相等，否则交集恒为空（这正是首次改造后
                # station_rho 全空的根因）。低 56 位 = 时刻键 + 提前天数。
                by_station.setdefault(
                    station_names[k >> _KEY_STATION_SHIFT], {})[k & _KEY_LOW_MASK] = v  # type: ignore[index]
        else:
            for (sta, t, lead), v in series.items():                      # type: ignore[misc]
                by_station.setdefault(sta, {})[(t, lead)] = v
        res = st.station_rho_matrix(by_station, min_overlap=min_overlap)
        for pair in res["pairs"]:
            if pair["rho"] is None:
                continue
            key = (pair["a"], pair["b"])
            # n 用公共样本数近似（Fisher-z 的权重），这里用该源在该站对上的最小长度
            n_approx = min(len(by_station.get(pair["a"], {})),
                           len(by_station.get(pair["b"], {})))
            acc.setdefault(key, []).append((pair["rho"], max(n_approx, 4)))

    pairs = []
    flat = []
    for (a, b), items in sorted(acc.items()):
        rs = [r for r, _ in items]
        ns = [n for _, n in items]
        combined = st.fisher_z_combine(rs, ns)
        pairs.append({"a": a, "b": b, "rho": None if combined is None else round(combined, 3),
                      "mean_rho": round(float(np.mean(rs)), 3), "n_sources": len(rs)})
        if combined is not None:
            flat.append(combined)
    mean_rho = float(np.mean(flat)) if flat else None
    return {
        "available": bool(flat),
        "stations": stations,
        "pairs": pairs,
        "mean_rho": None if mean_rho is None else round(mean_rho, 4),
        "k_eff": round(st.effective_independent_count(len(stations), mean_rho), 2),
        "n_stations": len(stations),
    }


# ------------------------------------------------------------------ P1-5 数据指纹漂移
_FINGERPRINT_FIELDS = (
    "resolution_hours", "precip_unit", "precip_accum_window_hours",
    "issue_source", "source",
)


def fingerprint_drift(forecasts_root: Path, months: list[str],
                      split_fraction: float = FINGERPRINT_SPLIT_FRACTION,
                      snapshots: dict[tuple[str, str], list[dict]] | None = None,
                      ) -> dict[str, Any]:
    """逐源比对快照契约字段的前后半周期众数，漂移即告警（审查 P1-5）。

    为什么这比 health 的"最新快照超过 N 小时未更新"更关键：本项目源的典型失效
    形态是 HTTP 200 + 结构还在、语义已变（降水从累计变瞬时、时间从 UTC 变北京时、
    UA 被改后静默截断到 48 小时）。这类失效 health 完全看不见，但契约字段会变。
    """
    per_model: dict[str, list[tuple[datetime, dict]]] = {}

    def _iter():
        if snapshots is not None:
            for (_station, model), snaps in sorted(snapshots.items()):
                for snap in snaps:
                    yield model, snap
            return
        for station_dir in sorted(Path(forecasts_root).iterdir()):
            if not station_dir.is_dir():
                continue
            for model_dir in sorted(station_dir.iterdir()):
                if not model_dir.is_dir():
                    continue
                for path in _snapshot_files(model_dir):
                    snap = _read_json(path)
                    if isinstance(snap, dict):
                        # 沿袭归并：旧 id 目录的存档并入接替系列的漂移组——
                        # 契约漂移判定按系列进行，否则同一系列被拆成两组、
                        # 前后半周期的众数各只看到半截历史
                        yield canonical_model(model_dir.name), snap

    for model, snap in _iter():
        issue = _parse_iso(snap.get("issue_iso") or "")
        if issue is None:
            continue
        fp = {k: snap.get(k) for k in _FINGERPRINT_FIELDS}
        fp["actual_hours"] = snap.get("actual_hours")
        fp["complete"] = snap.get("complete")
        fp["missing_shards"] = bool(snap.get("missing_shards"))
        per_model.setdefault(model, []).append((issue, fp))

    out_models: dict[str, Any] = {}
    drifted: list[str] = []
    for model, rows in sorted(per_model.items()):
        rows.sort(key=lambda x: x[0])
        if len(rows) < 4:
            out_models[model] = {"snapshots": len(rows), "drift": False,
                                 "note": "快照数不足 4，不做漂移判定"}
            continue
        cut = max(1, int(len(rows) * split_fraction))
        early, late = rows[:cut], rows[cut:]

        def mode(field: str, chunk: list[tuple[datetime, dict]]) -> Any:
            vals = [fp.get(field) for _, fp in chunk if fp.get(field) is not None]
            if not vals:
                return None
            # 众数必须**确定性**：max(set(vals), key=vals.count) 有两个问题——
            # (1) set 迭代序受 PYTHONHASHSEED 随机化影响，平票时两次进程会选出
            #     不同的"众数"，changes/drift 标志随之翻转 → 健康告警间歇性
            #     误报/漏报，同一份数据两次运行结论不同（违背项目可复现原则）；
            # (2) vals.count 在循环里逐值重扫，O(n²)。
            # Counter 一次计数 O(n)；平票按 repr(value) 字典序取最小，与运行
            # 环境（哈希种子、插入序）完全无关。
            counts: dict[Any, int] = {}
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
            best = max(counts.values())
            return min((v for v, c in counts.items() if c == best), key=repr)

        changes = []
        for field in (*_FINGERPRINT_FIELDS, "actual_hours"):
            a, b = mode(field, early), mode(field, late)
            if a is not None and b is not None and a != b:
                changes.append({"field": field, "early": a, "late": b})
        incomplete_rate_late = sum(1 for _, fp in late
                                   if fp.get("complete") is False or fp.get("missing_shards"))
        incomplete_pct = round(100.0 * incomplete_rate_late / len(late), 1)
        entry = {
            "snapshots": len(rows),
            "drift": bool(changes),
            "changes": changes,
            "incomplete_pct_recent": incomplete_pct,
            "actual_hours_early": mode("actual_hours", early),
            "actual_hours_late": mode("actual_hours", late),
        }
        if changes:
            drifted.append(model)
        out_models[model] = entry

    return {
        "fields": list(_FINGERPRINT_FIELDS) + ["actual_hours"],
        "models": out_models,
        "drifted": drifted,
        "n_models": len(out_models),
        "checked_snapshots": sum(len(v) for v in per_model.values()),
    }


# ------------------------------------------------------------------ P1-1 桥梁源 + 留一源
def _board_matrix(report: dict, board_key: str = "all") -> tuple[np.ndarray, list[str], list[str]] | None:
    """从已算好的分桶榜单重建 (m, b) 分数矩阵与其模型序、桶序。"""
    meta = report.get("meta") or {}
    dw = (meta.get("difficulty_window") or {}).get(board_key) or {}
    buckets = dw.get("buckets") or []
    lbs = report.get("leaderboards") or {}
    if not buckets:
        return None
    models: list[str] = []
    for b in buckets:
        for row in lbs.get(b) or []:
            if row.get("model") and row["model"] not in models:
                models.append(row["model"])
    if not models:
        return None
    idx = {m: i for i, m in enumerate(models)}
    # 只重建分数矩阵：诊断用的是**等权**重建设计（见 board_matrices），逐格 n_eff
    # 并未随报告导出，这里曾顺带构造一份权重矩阵却从未被返回或消费——纯死代码。
    S = np.full((len(models), len(buckets)), np.nan)
    for j, b in enumerate(buckets):
        for row in lbs.get(b) or []:
            m = row.get("model")
            if m not in idx:
                continue
            s = row.get("score")
            if isinstance(s, (int, float)):
                S[idx[m], j] = float(s)
    return S, models, buckets


def board_matrices(report: dict, board_key: str = "all"
                   ) -> tuple[np.ndarray, list[str], list[str]] | None:
    """从已算好的分桶榜单重建总榜的 (分数矩阵 S, 模型序, 桶序)。

    **为什么等权**：正式总榜的格子权重是 √(两维有效样本量的较小者)，但逐格
    n_eff 并未随报告导出——拿不到就无法忠实复现。而实测表明等权重建与正式总榜
    的 Spearman 达 0.99（``reconstruction_fidelity`` 会把这个数一并披露），
    说明正式总榜本身就落在等权路径上（``_board_cell_weights`` 在逐格 n_eff
    整体缺失时的安全网会退回等权）。用等权而非"拿 n 当 n_eff 凑一个权重矩阵"
    ——后者是伪造精度，会造出一条与正式榜不同却自称同源的基线。
    **赛段宏观权重（小时:日=2:1）不在"等权"之列**：它是口径，不是格子信息量，
    由 ``meta.daily_track_weight`` 恢复；两侧都不带它才是真的换了个估计量。

    保真度由调用方显式披露：诊断是"在重建设计上做相对比较"，不是"重算正式榜"。
    """
    return _board_matrix(report, board_key)


def reconstruction_fidelity(report: dict, board_key: str = "all") -> dict[str, Any]:
    """重建设计与正式总榜的一致性（Spearman / 冠军是否同一家）。

    这个数字本身就是一项披露：如果它掉到 0.9 以下，说明诊断用的重建设计与
    正式榜已经不是同一张设计，走廊结论不该被引用。
    """
    built = board_matrices(report, board_key)
    official = {row.get("model"): row.get("score")
                for row in (report.get("leaderboards") or {}).get(board_key) or []}
    if built is None or not official:
        return {"available": False}
    S, models, buckets = built
    built_scores = _adjust(S, report, buckets)
    order = [(models[i], float(built_scores[i])) for i in range(len(models))
             if np.isfinite(built_scores[i])]
    order.sort(key=lambda x: -x[1])
    rank_b = {m: i for i, (m, _) in enumerate(order)}
    rank_o = {m: i for i, m in enumerate(sorted(
        [m for m in official if official[m] is not None],
        key=lambda m: -official[m]))}
    common = [m for m in rank_b if m in rank_o]
    rho = None
    if len(common) >= 3:
        rho = st._spearman(np.array([rank_o[m] for m in common], dtype=float),
                           np.array([rank_b[m] for m in common], dtype=float))
    return {
        "available": True,
        "spearman": None if rho is None else round(float(rho), 4),
        "n_compared": len(common),
        "champion_official": next(iter(rank_o), None),
        "champion_rebuilt": order[0][0] if order else None,
        "champion_same": bool(order) and order[0][0] == next(iter(rank_o), None),
    }


def _adjust(S: np.ndarray, report: dict, buckets: list[str],
            ridge: float | None = None, **over) -> np.ndarray:
    """在当前 meta 口径下跑一次双向劈分（等权），返回行分。"""
    meta = report.get("meta") or {}
    seg = _segment_sizes(buckets)
    opts = dict(min_col=st.MIN_MODELS_PER_BUCKET,
                min_row=st.MIN_BUCKETS_PER_MODEL,
                min_col_frac=float(meta.get("board_min_col_frac") or 0.0),
                min_cell_weight=0.0,
                segment_sizes=seg)
    if seg:
        # 与正式总榜同尺（2026-10-25，复核 P1）：重建可以等权（逐格 n_eff 未导出），
        # 但**赛段宏观权重**必须保留，否则保真度比较的是另一个估计量。
        opts["segment_weights"] = (1.0, float(meta.get("daily_track_weight", 0.5)))
    opts.update(over)
    lam = float(meta.get("board_ridge") or 0.0) if ridge is None else float(ridge)
    return st.two_way_adjust(S, ridge=lam, **opts)["scores"]


def bridge_and_jackknife(report: dict, board_key: str = "all",
                         ridge_values: tuple[float, ...] = (0.0, 1.0)) -> dict[str, Any]:
    """桥梁源披露 + 留一源 jackknife + ridge 并列名次（审查 P1-1 / P1-2）。

    留一源的成本是 O(m) 次 ALS，m≈27、每次毫秒级——这是"完全跑得起"的诊断，
    此前不做只是因为没人做。它直接回答：这张榜是不是被一两家撑着。
    """
    built = board_matrices(report, board_key)
    if built is None:
        return {"available": False, "reason": "无法重建分数矩阵"}
    S, models, buckets = built
    meta = report.get("meta") or {}
    _seg = _segment_sizes(buckets)
    base_res = st.two_way_adjust(S, ridge=float(meta.get("board_ridge") or 0.0),
                                 min_col=st.MIN_MODELS_PER_BUCKET,
                                 min_row=st.MIN_BUCKETS_PER_MODEL,
                                 min_col_frac=float(meta.get("board_min_col_frac") or 0.0),
                                 min_cell_weight=0.0,
                                 segment_sizes=_seg,
                                 segment_weights=((1.0, float(meta.get(
                                     "daily_track_weight", 0.5))) if _seg else None))
    base_scores = base_res["scores"]
    row_keep = base_res["row_keep"]

    # ---- 桥梁源：在两个赛段（小时 / 日）都有格子的源
    seg = _segment_sizes(buckets)
    bridge: list[str] = []
    segment_coverage: dict[str, Any] = {}
    if seg and len(seg) == 2:
        a, b = seg
        V = np.isfinite(S)
        bridge = [models[i] for i in range(len(models))
                  if V[i, :a].any() and V[i, a:a + b].any()]
        start_col = 0
        for si, size in enumerate(seg):
            chunk = np.isfinite(S[:, start_col:start_col + size])
            segment_coverage[f"seg{si}"] = {
                "label": "小时轨" if si == 0 else "日轨",
                "buckets": buckets[start_col:start_col + size],
                "n_models": int(chunk.any(axis=1).sum()),
            }
            start_col += size

    # ---- 留一源 jackknife
    order_base = _rank_order(base_scores, models)
    jack: list[dict[str, Any]] = []
    for i, m in enumerate(models):
        if not row_keep[i]:
            continue
        keep = np.ones(len(models), dtype=bool)
        keep[i] = False
        alt = _adjust(S[keep], report, buckets)
        alt_scores = np.full(len(models), np.nan)
        alt_scores[keep] = alt
        common = np.isfinite(base_scores) & np.isfinite(alt_scores)
        if int(common.sum()) < 3:
            continue
        rho = st._spearman(base_scores[common], alt_scores[common])
        if rho is None:
            continue
        shift = alt_scores[common] - base_scores[common]
        jack.append({"model": m, "spearman": round(float(rho), 4),
                     # C4：留一源时幸存者的分数位移（正=剔除后整体上移）
                     "shift_median": round(float(np.median(shift)), 3),
                     "shift_max_abs": round(float(np.max(np.abs(shift))), 3),
                     "top10_changed": _top_moved(order_base,
                                                 _rank_order(alt_scores, models))})
    jack.sort(key=lambda x: x["spearman"])

    # C4：剔除 5 家最差源后的整体分数位移（参赛集合敏感性）
    drop5 = None
    finite_rows = [i for i in range(len(models)) if np.isfinite(base_scores[i])]
    if len(finite_rows) > 5:
        worst = sorted(finite_rows, key=lambda i: base_scores[i])[:5]
        keep = np.ones(len(models), dtype=bool)
        keep[worst] = False
        alt = _adjust(S[keep], report, buckets)
        alt_scores = np.full(len(models), np.nan)
        alt_scores[keep] = alt
        common = np.isfinite(base_scores) & np.isfinite(alt_scores)
        if int(common.sum()) >= 3:
            shift = alt_scores[common] - base_scores[common]
            drop5 = {
                "dropped": [models[i] for i in worst],
                "shift_median": round(float(np.median(shift)), 3),
                "shift_max_abs": round(float(np.max(np.abs(shift))), 3),
                "note": ("R 是相对本档同台的构念；剔除最差 5 家会让幸存者"
                         "整体上移。跨期/跨集合比较应改用 S。"),
            }

    # ---- ridge 并列名次（P1-2：把"已论证过的风险"从默认值里拿出来，变成可核对的数字）
    ridge_runs = []
    for lam in ridge_values:
        alt = _adjust(S, report, buckets, ridge=lam)
        common = np.isfinite(base_scores) & np.isfinite(alt)
        rho = st._spearman(base_scores[common], alt[common]) if int(common.sum()) >= 3 else None
        ridge_runs.append({
            "ridge": float(lam),
            "spearman_vs_default": None if rho is None else round(float(rho), 4),
            "top10_changed": 0 if rho is None else _top_moved(
                order_base, _rank_order(alt, models)),
            "champion": _champion(alt, models),
        })

    return {
        "available": True,
        "board": board_key,
        "n_models": int(row_keep.sum()),
        "n_buckets": len(buckets),
        "bridge_sources": bridge,
        "n_bridge": len(bridge),
        "segment_coverage": segment_coverage,
        "jackknife": {
            "worst": jack[0] if jack else None,
            "best": jack[-1] if jack else None,
            "mean": round(float(np.mean([j["spearman"] for j in jack])), 4) if jack else None,
            "n": len(jack),
            "all": jack,
        },
        "participant_sensitivity": {
            "leave_one_out": jack,
            "drop_5_worst": drop5,
            "note": ("R 的零点随参赛集合移动；留一源/剔五源揭示"
                     "分数位移的量级，不改变 μ_b 的构造。"),
        },
        "ridge_runs": ridge_runs,
        "default_ridge": float(meta.get("board_ridge") or 0.0),
        "fidelity": reconstruction_fidelity(report, board_key),
    }


def _segment_sizes(buckets: list[str]) -> tuple[int, ...] | None:
    hourly = sum(1 for b in buckets if b.startswith("hourly:"))
    daily = sum(1 for b in buckets if b.startswith("daily:"))
    if hourly and daily:
        return (hourly, daily)
    return None


def _rank_order(scores: np.ndarray, models: list[str] | None = None,
                top: int = 10) -> list[str]:
    order = [i for i in range(scores.size) if np.isfinite(scores[i])]
    order.sort(key=lambda i: -scores[i])
    if models is None:
        return [str(i) for i in order[:top]]
    return [models[i] for i in order[:top]]


def _top_moved(a: list[str], b: list[str]) -> int:
    return len(set(a[:10]) - set(b[:10]))


def _champion(scores: np.ndarray, models: list[str]) -> str | None:
    finite = [i for i in range(scores.size) if np.isfinite(scores[i])]
    if not finite:
        return None
    return models[max(finite, key=lambda i: scores[i])]


# ================================================================== P0-2 口径走廊
def corridor_sensitivity(report: dict, board_key: str = "all",
                         neff_gates: tuple[float, ...] = (20.0, 60.0, 100.0, 150.0),
                         ridges: tuple[float, ...] = (0.0, 1.0),
                         col_fracs: tuple[float, ...] = (0.0, 0.5, 0.7)) -> dict[str, Any]:
    """名次对**口径参数**的敏感度（审查 P0-2）。

    权重敏感性已经做了（``meta.weight_sensitivity``），但权重只改变"各项占多少"；
    门槛类参数改变的是"**哪些样本算数**"——README 自己实测过降水阈值能把 ETS
    从 0.054 抬到 0.25，量级远大于 ±40% 的权重扰动，而这一类从未进过敏感性分析。

    这里对能低成本重算的三项逐个重跑总榜：n_eff 入围门槛、ridge 收缩、长尾桶
    门槛。降水阈值 / ``daily_min_hours`` / 逐格权重门槛需要重跑全量评估或导出
    逐格 n_eff，由 ``scripts/sensitivity_corridors.py`` 离线产出——本函数不假装能算。
    """
    built = board_matrices(report, board_key)
    if built is None:
        return {"available": False, "reason": "无法重建分数矩阵"}
    S, models, buckets = built
    meta = report.get("meta") or {}
    lbs = report.get("leaderboards") or {}
    default_gate = float(meta.get("min_board_neff") or 30.0)
    default_frac = float(meta.get("board_min_col_frac") or 0.0)
    default_ridge = float(meta.get("board_ridge") or 0.0)

    # 基线取**重建设计上**的行分，而不是正式总榜的分。
    # 为什么：走廊要回答的是"改这一个旋钮，名次动不动"——同一条设计上前后对比
    # 才有意义。拿正式榜当基线会把"重建与正式之间那 0.7% 的系统性偏差"混进每个
    # 走廊，于是每个走廊都报告"冠军换了"——那是尺子的偏差，不是旋钮的效应。
    # 重建与正式的一致性另由 fidelity 单独披露（当前 0.993）。
    base_scores = _adjust(S, report, buckets)
    base_order = _rank_order(base_scores, models)
    base_champion = _champion(base_scores, models)
    corridors: list[dict[str, Any]] = []

    # ① n_eff 入围门槛：n_eff 不足的源整行剔出设计后重算
    # （"模型 → 逐格 n_eff"映射与门槛无关，循环外构建一次——旧实现每个门槛
    #   重建同一个 dict）
    board_rows = {row.get("model"): row.get("n_eff")
                  for row in (report.get("leaderboards") or {}).get(board_key) or []}
    for gate in neff_gates:
        if abs(gate - default_gate) < 1e-9:
            continue
        S2 = S.copy()
        for i, m in enumerate(models):
            row = _row_neff(lbs, m, buckets, board_rows)
            if row is None or row < gate:
                S2[i, :] = np.nan
        alt = _adjust(S2, report, buckets)
        corridors.append(_compare("min_board_neff", f"{gate:g}", default_gate,
                                  base_scores, base_order, base_champion, alt, models))
    # ② ridge 收缩（P1-2）
    for lam in ridges:
        if abs(lam - default_ridge) < 1e-9:
            continue
        alt = _adjust(S, report, buckets, ridge=lam)
        corridors.append(_compare("board_ridge", f"{lam:g}", default_ridge,
                                  base_scores, base_order, base_champion, alt, models))
    # ③ 长尾桶门槛
    for frac in col_fracs:
        if abs(frac - default_frac) < 1e-9:
            continue
        alt = _adjust(S, report, buckets, min_col_frac=frac)
        corridors.append(_compare("board_min_col_frac", f"{frac:g}", default_frac,
                                  base_scores, base_order, base_champion, alt, models))

    rhos = [c["spearman"] for c in corridors if c["spearman"] is not None]
    return {
        "available": True,
        "board": board_key,
        "corridors": corridors,
        "min_spearman": min(rhos) if rhos else None,
        "max_top10_changed": max((c["top10_changed"] for c in corridors), default=0),
        "champion_rotations": sum(1 for c in corridors if c["champion_changed"]),
        "n_corridors": len(corridors),
        "fidelity": reconstruction_fidelity(report, board_key),
        "note": ("降水阈值 / daily_min_hours / 逐格权重门槛走廊需重跑全量评估"
                 "或导出逐格 n_eff，由 scripts/sensitivity_corridors.py 离线产出"),
    }


def score_slope_influence(report: dict) -> dict[str, Any]:
    """评分斜率的**实测影响力**（审查 P2-7 的持续审计）。

    名义权重是写在 `TEMP_SCORE_PARTS` / `PRECIP_SCORE_PARTS` 里的那 31.25%/…
    但真正决定名次的是"**斜率 × 数据分布**"：acc2 的真实分布跨 32 个百分点，
    RMSE 只跨 1.1°C，同为 25% 名义权重，前者对综合分的实际推动力是后者的数倍。
    这个旋钮此前从未进过任何敏感性分析（权重敏感性只扰动权重，扰不到斜率）。

    2026-10-05 起斜率不再是自由度而是标定值（scripts/calibrate_score_slopes.py
    按"子分桶内跨源 sd = 8 分"反解，λ 冻结进 config eval.score_slopes），
    本诊断因此从"揭示缺陷"变成"持续核验"：**实际占比/名义 ≈ 1 是标定的契约**，
    系统性偏离说明该重标定了，或本期数据分布与标定期显著不同。

    逐轨分别报（hourly / daily）：单一 λ 无法同时把两条轨的离散度都校到 8 分
    （日轨的日极值比小时预报天然更分散），分轨残差由这份表逐项暴露；
    残差的绝对水位已由 macro_weight_range 敏感性与 composite_dimension_share
    （温度:降水的宏观话语权）覆盖披露。
    """
    from ..evaluate import (TEMP_SCORE_PARTS, PRECIP_SCORE_PARTS, score_map_text,
                            SCORE_SCHEME, SKILL_SCHEMES, TEMP_SKILL_PARTS,
                            PRECIP_SKILL_PARTS, _skill_value)
    if SCORE_SCHEME in SKILL_SCHEMES:
        # skill 口径没有 λ，但"名义 vs 兑现"的审计同样必须做（发现 14）：
        # realized_share_i = w_i·sd_bucket(s_i) / Σ_j w_j·sd_bucket(s_j)。
        # 桶内中心化后再取 sd，去掉"这一档整体难/易"的共同信号。
        parts_by_dim = {"temp": TEMP_SKILL_PARTS, "precip": PRECIP_SKILL_PARTS}

        def _dim_rows(src: dict, parts, daily: bool) -> list[dict]:
            keys = [k for k, *_ in parts]
            by_bucket: dict[str, list[list[float]]] = defaultdict(list)
            for per in (src or {}).values():
                for b, met in (per or {}).items():
                    met = met or {}
                    halves = ([met.get("max") or {}, met.get("min") or {}]
                              if daily and "max" in met else [met])
                    vals = []
                    for k in keys:
                        sv = [_skill_value(k, h) for h in halves]
                        sv = [s for s in sv if s is not None]
                        if not sv:
                            vals = []
                            break
                        vals.append(float(np.mean(sv)))
                    if vals:
                        by_bucket[b].append(vals)
            devs: list[list[float]] = []
            for bucket in by_bucket.values():
                if len(bucket) < 3:
                    continue
                arr = np.asarray(bucket, dtype=float)
                devs.extend((arr - arr.mean(axis=0)).tolist())
            if len(devs) < 8:
                return []
            X = np.asarray(devs, dtype=float)
            w = np.asarray([wt for _k, wt, *_ in parts], dtype=float)
            sd = np.asarray([X[:, i].std(ddof=1) for i in range(len(keys))])
            total = float((w * sd).sum())
            if total <= 0:
                return []
            out = []
            wv = np.asarray([wt for _k, wt, *_ in parts], dtype=float)
            var_total = float(((wv * sd) ** 2).sum())
            for i, (key, _wt, *_r) in enumerate(parts):
                share = float(w[i] * sd[i] / total)
                out.append({
                    "key": key, "nominal_weight": round(float(w[i]), 4),
                    "swing": round(float(sd[i]), 3),
                    "effective_share": round(share, 3),
                    "effective_variance_share": (round(float((w[i] * sd[i]) ** 2)
                                                       / var_total, 3)
                                                 if var_total > 0 else None),
                })
            return sorted(out, key=lambda r: -r["effective_share"])

        cell_sources = {
            "hourly": {"temp": report.get("temp_hourly") or {},
                       "precip": (report.get("precip_hourly_score")
                                  or report.get("precip_hourly") or {})},
            "daily": {"temp": report.get("temp_daily") or {},
                      "precip": report.get("precip_score_daily")
                      or report.get("precip_daily") or {}},
        }
        tracks: dict[str, Any] = {}
        gaps = []
        for track, dims in cell_sources.items():
            for dim, src in dims.items():
                rows = _dim_rows(src, parts_by_dim[dim], track == "daily")
                if not rows:
                    continue
                tracks.setdefault(track, {})[dim] = rows
                for r in rows:
                    gaps.append({"key": r["key"], "dim": dim, "track": track,
                                 "nominal": r["nominal_weight"],
                                 "effective": r["effective_share"],
                                 "ratio": (round(r["effective_share"]
                                                 / r["nominal_weight"], 2)
                                           if r["nominal_weight"] else None)})
        if not tracks:
            return {"available": False,
                    "reason": "报告里没有逐桶技能变量，无法估算"}
        worst = max(gaps, key=lambda g: (abs((g["ratio"] or 1.0) - 1.0))) \
            if gaps else None
        return {"available": True, "scheme": SCORE_SCHEME, "tracks": tracks,
                "temp": (tracks.get("hourly", {}) or {}).get("temp", []),
                "precip": (tracks.get("hourly", {}) or {}).get("precip", []),
                "nominal_vs_effective": gaps,
                "most_influential": worst,
                "note": ("effective_share = 名义权重 × 子项桶内 sd ÷ Σ(同维全部项)"
                         "（技能 s 尺度）；effective_variance_share = 方差份额。"
                         "它是**维度内**口径，回答'这一维内部谁在说话'。")}

    def _side_swing(parts: tuple, view: dict) -> dict[str, float]:
        """一侧（{model: {bucket: 平铺指标 dict}}）逐项的桶内中心化 sd（键 → swing）。

        与小时轨原逻辑逐位相同：桶 ≥3 家才可横向比，全部桶内中心化偏差池化后
        <8 个偏差者该键弃掉；换算落在边界上可能溢出，逐格 try/except 兜底。
        """
        swing: dict[str, float] = {}
        for key, _w, _label, _formula, fn in parts:
            by_bucket: dict[str, list[float]] = defaultdict(list)
            for per in view.values():
                for b, met in per.items():
                    v = (met or {}).get(key)
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        try:
                            c = float(fn(v))
                        except Exception:                   # 斜率函数在边界上可能溢出
                            continue
                        if np.isfinite(c):
                            by_bucket[b].append(max(0.0, min(100.0, c)))
            devs: list[float] = []
            for vals in by_bucket.values():
                if len(vals) < 3:                            # 桶内 ≥3 家才可横向比
                    continue
                arr = np.asarray(vals)
                devs.extend((arr - arr.mean()).tolist())
            if len(devs) < 8:
                continue
            swing[key] = float(np.std(devs, ddof=1))
        return swing

    def _parts(parts: tuple, cells: dict, split_daily: bool = False) -> list[dict]:
        """cells: {model: {bucket: 指标 dict}} → 逐项估算桶内中心化 sd 的话语权占比。

        日轨温度（split_daily=True）的指标 dict 是 {"max": {...}, "min": {...}}
        两套并列（日最高/日最低各自成组，见 evaluate.temp_daily 的装配）。日温度
        分 = 两侧子分**各自**换算后取均值（daily_temp_score），所以影响力同样
        两侧**各自**收数、各自算 shares，再按分数的合成方式并表——两侧等权取均值：
        swing 并表 = (swing_max + swing_min)/2，share 由此归一。**max/min 的原始
        指标不得先池化后换算**——mbe 等绝对值换算会借异号相抵，重演
        docs/score_review_proposal.md §2 P2 记录的显示层缺陷。某键只有一侧数据
        时取余下单侧（该侧自足，同样不池化）。
        """
        if split_daily:
            hi = _side_swing(parts, {m: {b: (((per or {}).get(b) or {}).get("max") or {})
                                     for b in (per or {})}
                                     for m, per in cells.items()})
            lo = _side_swing(parts, {m: {b: (((per or {}).get(b) or {}).get("min") or {})
                                     for b in (per or {})}
                                     for m, per in cells.items()})
            keys = [k for k, *_ in parts if k in hi or k in lo]
            # 注意用 `k in hi` 而不是 `hi.get(k) or ...`：swing 合法地等于 0.0
            # （桶内多家子分逐位相同），`or` 会把 0.0 当成"缺失"而回退到另一侧，
            # 把一个真实的 0 悄悄换成一个非 0 的数。
            swings = {k: ((hi[k] + lo[k]) / 2 if k in hi and k in lo else
                          (hi[k] if k in hi else lo.get(k))) for k in keys}
        else:
            swings = _side_swing(parts, cells)
        out = []
        for key, w, label, formula, fn in parts:
            swing = swings.get(key)
            if swing is None:
                continue
            out.append({"key": key, "nominal_weight": round(float(w), 3),
                        "swing": round(swing, 2),
                        "label": label, "formula": score_map_text(key, formula)})
        total = sum(r["nominal_weight"] * r["swing"] for r in out) or 1.0
        for r in out:
            r["effective_share"] = round(r["nominal_weight"] * r["swing"] / total, 3)
        return sorted(out, key=lambda r: -r["effective_share"])

    cell_sources = {
        "hourly": {"temp": report.get("temp_hourly") or {},
                   "precip": (report.get("precip_hourly_score")
                              or report.get("precip_hourly") or {})},
        "daily": {"temp": report.get("temp_daily") or {},
                  "precip": report.get("precip_score_daily")
                  or report.get("precip_daily") or {}},
    }
    tracks: dict[str, Any] = {}
    gaps = []
    for track, dims in cell_sources.items():
        t = _parts(TEMP_SCORE_PARTS, dims["temp"], split_daily=(track == "daily"))
        p = _parts(PRECIP_SCORE_PARTS, dims["precip"])   # 降水两轨都是平铺指标 dict
        if not t and not p:
            continue
        tracks[track] = {"temp": t, "precip": p}
        for dim, rows in (("temp", t), ("precip", p)):
            for r in rows:
                gaps.append({"key": r["key"], "dim": dim, "track": track,
                             "nominal": r["nominal_weight"],
                             "effective": r["effective_share"],
                             "ratio": (round(r["effective_share"] / r["nominal_weight"], 2)
                                       if r["nominal_weight"] else None)})
    if not tracks:
        return {"available": False, "reason": "报告里没有逐桶指标，无法估算"}
    # 名义 vs 有效的最大偏离（审查真正关心的那一个数字）
    worst = max(gaps, key=lambda g: (abs((g["ratio"] or 1.0) - 1.0))) if gaps else None
    return {"available": True, "tracks": tracks,
            "temp": tracks.get("hourly", {}).get("temp", []),
            "precip": tracks.get("hourly", {}).get("precip", []),
            "nominal_vs_effective": gaps,
            "most_influential": worst,
            "note": "effective_share = 名义权重 × 子分桶内 sd ÷ Σ(同维度全部项)；"
                    "标定契约：各轨占比 ≈ 名义权重。**这是维度内口径**——它回答"
                    "“温度维内部 8 项 / 降水维内部 6 项谁说话”，不是对综合分的"
                    "方差贡献；后者见 composite_share（两维之间）"}


def exact_variance_contribution(report: dict) -> dict[str, Any]:
    """逐项对**维度分方差**的精确贡献（含指标间协方差）。

    为什么必须单独做：`score_slope_influence` 的 effective_share 是
    `w_i·sd_i / Σ_j w_j·sd_j`，它是"局部敏感度份额"——在指标互相独立时才有
    方差含义。而真实子分高度相关（桶内 ρ 常达 0.8~0.98），交叉项会显著改变
    实际贡献；2026-10 实测名义权重与方差份额的偏离最高 1.68 倍（日轨
    grade_ets）与 0.24 倍（日轨 POD）。把 `effective_share` 当方差份额读，
    等于假装相关不存在。

    精确分解（对固定权重 w、维度和 S=Σ w_i x_i）：
        Var(S) = Σ_i w_i·Cov(x_i, S)
    因为 Cov(Σ w_j x_j, S)=Var(S)。因此每项的贡献 `w_i·Cov(x_i,S)` 之和
    恰等于 Var(S)，协方差不需要单列"交互项"——它已经按项分配完毕。份额可为
    负（某指标在大权重指标上起对冲作用），负份额是真实信息，不截断。
    """
    from ..evaluate import (TEMP_SCORE_PARTS, PRECIP_SCORE_PARTS,
                            TEMP_SKILL_PARTS, PRECIP_SKILL_PARTS,
                            SCORE_SCHEME, SKILL_SCHEMES, _skill_value)

    skill = SCORE_SCHEME in SKILL_SCHEMES

    def _collect(track: str, dim: str, parts: tuple, cells: dict) -> dict:
        """返回 {(bucket, model): {key: subscore}}，只保留所有键齐备的格子。

        skill-v3/v4：subscore 是技能变量 s（不是 0~100 子分）；方差份额不受
        仿射映射影响，但“份额=名义”的审计必须在同一把 s 尺上做。
        """
        keys = [k for k, *_ in parts]
        rows: dict[tuple[str, str], dict[str, float]] = {}
        for m, per in (cells or {}).items():
            for b, met in (per or {}).items():
                met = met or {}
                vals: dict[str, float] = {}
                if track == "daily" and dim == "temp":
                    halves = [met.get("max") or {}, met.get("min") or {}]
                    if not all(all(isinstance(h.get(k), (int, float))
                                   and np.isfinite(h.get(k)) for k in keys)
                               for h in halves):
                        continue
                    if skill:
                        for k in keys:
                            sv = [_skill_value(k, h) for h in halves]
                            if any(s is None for s in sv):
                                vals = {}
                                break
                            vals[k] = float(np.mean(sv))
                    else:
                        for k, _w, _l, _mp, fn in parts:
                            vals[k] = float(np.mean([
                                np.clip(float(fn(h[k])), 0.0, 100.0) for h in halves]))
                else:
                    if not all(isinstance(met.get(k), (int, float))
                               and np.isfinite(met.get(k)) for k in keys):
                        continue
                    if skill:
                        for k in keys:
                            s = _skill_value(k, met)
                            if s is None:
                                vals = {}
                                break
                            vals[k] = float(s)
                    else:
                        for k, _w, _l, _mp, fn in parts:
                            vals[k] = float(np.clip(float(fn(met[k])), 0.0, 100.0))
                if vals:
                    rows[(str(b), m)] = vals
        return rows

    out: dict[str, Any] = {"available": True, "tracks": {}}
    for track, dims in (("hourly", {"temp": report.get("temp_hourly") or {},
                                    "precip": report.get("precip_hourly_score")
                                    or report.get("precip_hourly") or {}}),
                        ("daily", {"temp": report.get("temp_daily") or {},
                                   "precip": report.get("precip_score_daily")
                                   or report.get("precip_daily") or {}})):
        _t_parts = TEMP_SKILL_PARTS if skill else TEMP_SCORE_PARTS
        _p_parts = PRECIP_SKILL_PARTS if skill else PRECIP_SCORE_PARTS
        for dim, parts in (("temp", _t_parts), ("precip", _p_parts)):
            rows = _collect(track, dim, parts, dims[dim])
            if len(rows) < 8:
                continue
            # 桶内中心化：先去掉"这一档整体难/易"，再算跨源方差；否则桶间难度
            # 差异会被当成指标间共同信号，虚高协方差（与 composite_share 同口径）。
            by_bucket: dict[str, list[dict[str, float]]] = defaultdict(list)
            for (b, _m), vals in rows.items():
                by_bucket[b].append(vals)
            centered: list[list[float]] = []
            keys = [k for k, *_ in parts]
            for bucket in by_bucket.values():
                if len(bucket) < 3:
                    continue
                arr = np.asarray([[r[k] for k in keys] for r in bucket], dtype=float)
                centered.extend((arr - arr.mean(axis=0)).tolist())
            if len(centered) < 8:
                continue
            X = np.asarray(centered, dtype=float)
            w = np.asarray([wt for _k, wt, *_ in parts], dtype=float)
            S = X @ w
            var_s = float(S.var())
            if var_s <= 0:
                continue
            contrib = np.asarray([w[i] * float(np.cov(X[:, i], S, ddof=0)[0, 1])
                                  for i in range(len(w))])
            shares = contrib / var_s
            out["tracks"].setdefault(track, {})[dim] = {
                "cells": len(X),
                "scale": "skill_s" if skill else "subscore_0_100",
                "dim_score_var": round(var_s, 4),
                "sum_share": round(float(shares.sum()), 6),
                "items": [{
                    "key": k,
                    "nominal_weight": round(float(w[i]), 4),
                    "variance_share": round(float(shares[i]), 4),
                    "ratio_to_nominal": (round(float(shares[i] / w[i]), 3)
                                         if w[i] else None),
                    "sd": round(float(X[:, i].std(ddof=1)), 3),
                    "corr_with_dim": round(float(np.corrcoef(X[:, i], S)[0, 1]), 3),
                } for i, k in enumerate(keys)],
            }
    if not out["tracks"]:
        return {"available": False, "reason": "没有足够的逐桶子分格子"}
    out["note"] = ("variance_share = w_i·Cov(x_i, 维度分) / Var(维度分)，"
                   "各项之和严格等于 1（含协方差，允许负份额）。它回答"
                   "“这一项真正决定了多少跨源差异”，不同于局部敏感度份额；"
                   "名义权重是价值判断，方差份额是当期数据的实现。")
    return out


def score_item_survival(report: dict) -> dict[str, Any]:
    """每个入分子项的**存活率**与重归一后的**有效权重**（发现 3 的披露）。

    缺项按剩余权重归一是对的，但读者必须能看见"这一维实际由哪几项说话"。
    skill-v5 下还要额外披露降水证据门的通过率——ETS 存活但证据族不完整的
    格子会被整维判缺测，这些格子不应被读成"降水表现中等"。

    存活率 = 该键可换算成 s（非 None）的格子占比；
    有效权重 = 存活键的名义权重 ÷ 存活键权重之和（只对该维可评的格子）。
    """
    from ..evaluate import (TEMP_SKILL_PARTS, PRECIP_SKILL_PARTS,
                            SCORE_SCHEME, SKILL_SCHEMES, _skill_value,
                            precip_score)
    from .. import stats as _st_gate

    if SCORE_SCHEME not in SKILL_SCHEMES:
        return {"available": False,
                "reason": "survival 仅对技能口径有意义；slope-v2 见 exact_variance_contribution"}

    def _collect(src: dict, parts, daily: bool) -> tuple[list[dict], int, int]:
        keys = [k for k, *_ in parts]
        counts = {k: 0 for k in keys}
        evaluated = 0
        for per in (src or {}).values():
            for _b, md in (per or {}).items():
                if daily and isinstance(md, dict) and "max" in md:
                    halves = [md.get("max") or {}, md.get("min") or {}]
                else:
                    halves = [md or {}]
                if not any(h for h in halves):
                    continue
                evaluated += 1
                for k in keys:
                    if any(_skill_value(k, h) is not None for h in halves):
                        counts[k] += 1
        return ([{"key": k, "alive_cells": counts[k]} for k in keys], evaluated,
                len(keys))

    out: dict[str, Any] = {"available": True, "scheme": SCORE_SCHEME, "tracks": {}}
    for track, (t_src, p_src) in (
            ("hourly", (report.get("temp_hourly") or {},
                        report.get("precip_hourly_score")
                        or report.get("precip_hourly") or {})),
            ("daily", (report.get("temp_daily") or {},
                       report.get("precip_score_daily")
                       or report.get("precip_daily") or {}))):
        for dim, parts, src, daily in (
                ("temp", TEMP_SKILL_PARTS, t_src, track == "daily"),
                ("precip", PRECIP_SKILL_PARTS, p_src, False)):
            items, evaluated, _n = _collect(src, parts, daily)
            if not evaluated:
                continue
            alive_rows = []
            for it, (key, w, *_r) in zip(items, parts):
                rate = it["alive_cells"] / evaluated
                alive_rows.append({
                    "key": key, "nominal_weight": round(float(w), 4),
                    "survival_rate": round(rate, 3),
                    "effective_weight": None,
                })
            # 有效权重：按"该维可评格子"的存活键归一（与评分函数的归一一致）
            alive_w = sum(w for (_k, w, *_r), it in zip(parts, items)
                          if it["alive_cells"] > 0)
            for it, (_k, w, *_r) in zip(alive_rows, parts):
                it["effective_weight"] = (round(float(w) / alive_w, 4)
                                          if alive_w > 0 and it["survival_rate"] > 0
                                          else None)
            dim_out: dict[str, Any] = {
                "cells": evaluated,
                "items": alive_rows,
            }
            if dim == "precip":
                # 证据门通过率：降水维"不是缺测"的格子占比
                ok = bad = 0
                for per in (src or {}).values():
                    for _b, md in (per or {}).items():
                        if not md:
                            continue
                        if precip_score(md) is not None:
                            ok += 1
                        else:
                            bad += 1
                dim_out["evidence_gate"] = {
                    "passed": ok, "rejected": bad,
                    "pass_rate": round(ok / (ok + bad), 3) if (ok + bad) else None,
                    "min_weight_frac": float(_st_gate.PRECIP_MIN_WEIGHT_FRAC),
                }
            out["tracks"].setdefault(track, {})[dim] = dim_out
    out["note"] = ("survival_rate = 该子项可换算成 s 的格子占比；"
                   "effective_weight = 存活项名义权重 ÷ 存活权重之和"
                   "（与评分函数的缺项归一逐格同式）。")
    return out


def composite_dimension_share(report: dict) -> dict[str, Any]:
    """综合分"温度各半"的**实际兑现度**：方差里温度与降水各占多少（审查 P1-3）。

    skill-v5 下综合分是**名次分 R**（桶内 z 加权），两维贡献列是 R 的分解量；
    这里直接对榜面的 `score / temp_score / precip_score` 做方差分解，回答
    "名义 α 在当期数据里兑现成了多少话语权"。斜率/展示增益都是仿射，不改变份额。
    """
    from ..evaluate import (SCORE_SCHEME, SCORE_COMPOSITE_ALPHA,
                            temp_score, daily_temp_score, precip_score,
                            SKILL_SCHEMES)
    if SCORE_SCHEME in SKILL_SCHEMES:
        rows = [r for r in ((report.get("leaderboards") or {}).get("all") or [])
                if isinstance(r.get("score"), (int, float))
                and isinstance(r.get("temp_score"), (int, float))
                and isinstance(r.get("precip_score"), (int, float))]
        if len(rows) < 8:
            return {"available": False,
                    "reason": "总榜两维贡献齐备的行不足 8 个"}
        t = np.asarray([float(r["temp_score"]) - 50.0 for r in rows])
        p = np.asarray([float(r["precip_score"]) - 50.0 for r in rows])
        var_t, var_p = float(t.var()), float(p.var())
        # 协方差必须中心化：旧实现 `(t*p).mean()` 把 \bar t \bar p 当成协方差，
        # 在综合分均值远离 50 时会把协方差放大 20~30 倍，伪造“温雨均衡”的
        # Shapley 披露。这里用标准协方差。
        cov = float(((t - t.mean()) * (p - p.mean())).mean())
        var_r = var_t + var_p + 2.0 * cov
        if var_r <= 0:
            return {"available": False, "reason": "名次分方差为 0"}
        # 原始信息量比与触底率：从逐格原始 T/P 分数（未对齐）估计
        t_raw: list[float] = []
        p_raw: list[float] = []
        bottom = total_p = 0
        for m, per in (report.get("temp_hourly") or {}).items():
            for b, md in (per or {}).items():
                pm = ((report.get("precip_hourly_score")
                       or report.get("precip_hourly") or {}).get(m) or {}).get(b)
                ts = temp_score(md or {})
                ps = precip_score(pm or {})
                if ts is not None:
                    t_raw.append(float(ts))
                if ps is not None:
                    p_raw.append(float(ps))
                    total_p += 1
                    if float(ps) <= 0.5:
                        bottom += 1
        alpha = float(SCORE_COMPOSITE_ALPHA)
        t_share = var_t / var_r
        p_share = var_p / var_r
        cov_share = 2.0 * cov / var_r
        return {
            "available": True,
            "scheme": SCORE_SCHEME,
            "alpha": alpha,
            # v8 的 α 是**技能分**权重，不存在"理想方差份额 α²/(...)"这个量；
            # 实际份额由两维真实离散度决定，见 tracks.all 的 temp/precip share。
            "effective_variance_share": (
                None if SCORE_SCHEME in SKILL_SCHEMES else
                round(alpha ** 2 / (alpha ** 2 + (1 - alpha) ** 2), 3)),
            "tracks": {"all": {
                "temp_share": round(t_share, 3),
                "precip_share": round(p_share, 3),
                "cov_share": round(cov_share, 3),
                # A3：三个数逐项披露 + 协方差按 Shapley（均分）折算
                "temp_own": round(t_share, 3),
                "precip_own": round(p_share, 3),
                "covariance": round(cov_share, 3),
                "shapley_temp": round(t_share + cov_share / 2.0, 3),
                "shapley_precip": round(p_share + cov_share / 2.0, 3),
                "temp_sd": round(float(t.std(ddof=1)), 2),
                "precip_sd": round(float(p.std(ddof=1)), 2),
                "cells": len(rows),
                "raw_temp_sd": (round(float(np.std(t_raw, ddof=1)), 2)
                                if len(t_raw) >= 2 else None),
                "raw_precip_sd": (round(float(np.std(p_raw, ddof=1)), 2)
                                  if len(p_raw) >= 2 else None),
                "raw_info_ratio": (round(float(np.std(t_raw, ddof=1)
                                               / np.std(p_raw, ddof=1)), 2)
                                   if len(t_raw) >= 2 and len(p_raw) >= 2
                                   and float(np.std(p_raw, ddof=1)) > 0 else None),
                "precip_bottom_rate": (round(bottom / total_p, 3)
                                       if total_p else None),
            }},
            "note": (
                ("skill-v8：份额 = 两维**绝对技能贡献**的方差 ÷ 综合分方差"
                 "（含协方差），直接对榜面 score/temp_score/precip_score 复算。"
                 "α=0.5 是价值权重；实际话语权由两维的真实跨源离散度决定，"
                 "所以份额本来就不该钉在 50:50——降水差距小的窗口里，"
                 "综合分主要由温度拉开，这正是『真实实力』而不是把噪声放大。"
                 "temp_own/precip_own/covariance 是原始三个数；"
                 "shapley_* 把协方差均分后的话语权。")
                if str(SCORE_SCHEME) == "skill-v8" else
                ("skill-v7：份额 = 两维**已发布**贡献列的方差 ÷ 名次分方差"
                 "（含协方差），直接对榜面 score/temp_score/precip_score 复算；"
                 "贡献列已是 α×√ρ_K×z，ρ_K 为聚合信度。"
                 "temp_own/precip_own/covariance 是原始三个数；"
                 "shapley_* 把协方差均分后的话语权。"
                 "名义 α 是价值权重，实际份额还受证据权重 ρ_K 影响，两者并列披露。")
                if str(SCORE_SCHEME) == "skill-v7" else
                ("skill-v9：份额 = 两维分（T/P）的方差 ÷ 综合分方差（含协方差），"
                 "直接对榜面 score/temp_score/precip_score 复算；"
                 "temp_own/precip_own/covariance 是原始三个数；"
                 "shapley_* 把协方差均分后的话语权。α 是价值权重，"
                 "实际份额由两维真实损失削减差距决定，没有 α²/(...) 的“理想份额”。")
                if str(SCORE_SCHEME) == "skill-v9" else
                ("skill-v5：份额 = 两维贡献的方差 ÷ 名次分方差（含协方差），"
                 "直接对榜面 score/temp_score/precip_score 复算；"
                 "temp_own/precip_own/covariance 是原始三个数；"
                 "shapley_* 把协方差均分后的话语权（A3 披露口径）。"
                 "名义 α 的**理想**方差份额是 α²/(α²+(1−α)²)。")),
        }
    cell_sources = {
        "hourly": (report.get("temp_hourly") or {},
                   report.get("precip_hourly_score") or report.get("precip_hourly") or {}),
        "daily": (report.get("temp_daily") or {},
                  report.get("precip_score_daily") or report.get("precip_daily") or {}),
    }

    def _temp_score(md: dict, daily: bool) -> float | None:
        return daily_temp_score(md or {}) if daily else temp_score(md or {})

    def _precip_score(md: dict) -> float | None:
        return precip_score(md or {})

    out: dict[str, Any] = {"available": True, "tracks": {}}
    for track, (temp_src, precip_src) in cell_sources.items():
        t_vals: list[float] = []
        p_vals: list[float] = []
        buckets: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for m, per in temp_src.items():
            for b, md in (per or {}).items():
                pm = (precip_src.get(m) or {}).get(b)
                ts = _temp_score(md, daily=(track == "daily"))
                ps = _precip_score(pm)                      # 平铺 dict，两轨同构
                if ts is not None and ps is not None:       # 两维齐备才算综合分
                    buckets[b].append((ts, ps))
        for vals in buckets.values():
            if len(vals) < 3:
                continue
            ta = np.asarray([x for x, _ in vals])
            pa = np.asarray([y for _, y in vals])
            t_vals.extend((ta - ta.mean()).tolist())
            p_vals.extend((pa - pa.mean()).tolist())
        if len(t_vals) < 8:
            continue
        t_arr, p_arr = np.asarray(t_vals), np.asarray(p_vals)
        var_t, var_p = float(t_arr.var()), float(p_arr.var())
        cov = float((t_arr * p_arr).mean())      # 均值已中心化 → 乘积均值即协方差
        var_c = (var_t + var_p + 2 * cov) / 4    # C = (T+P)/2
        if var_c <= 0:
            continue
        out["tracks"][track] = {
            "temp_share": round(var_t / 4 / var_c, 3),
            "precip_share": round(var_p / 4 / var_c, 3),
            "cov_share": round(2 * cov / 4 / var_c, 3),
            "temp_sd": round(float(t_arr.std(ddof=1)), 2),
            "precip_sd": round(float(p_arr.std(ddof=1)), 2),
            "cells": len(t_arr),
        }
    if not out["tracks"]:
        return {"available": False, "reason": "没有两维齐备的逐桶格子"}
    out["note"] = ("份额 = 各维方差贡献 ÷ 综合分方差（桶内中心化、两维齐备格）；"
                   "两维份额 + 协方差份额 = 100%。综合分的第二层技能指数缩放在"
                   "这里不改变份额：仿射变换同时缩放协方差与方差，比值不变。"
                   "50:50 是名义权重；实际份额随窗口变化，跨期不可直接对比。")
    return out


def _row_neff(lbs: dict, model: str, buckets: list[str],
              board_rows: dict | None = None) -> float | None:
    """某源在总榜上的 n_eff——**必须取总榜行自己的 n_eff**，不能拿逐桶的 n。

    门槛 ``min_board_neff`` 判的是"这个源在整个总榜上攒够样本了没有"，口径就是
    总榜行的 n_eff。用逐桶的名义样本量 n（动辄 2368）会让任何门槛都剔不掉人，
    走廊于是永远给出 ρ=1.0 的"名次纹丝不动"——一个看起来很稳、其实是口径错了的
    假结论。
    """
    if board_rows and model in board_rows:
        w = board_rows[model]
        if isinstance(w, (int, float)) and w > 0:
            return float(w)
    vals = []
    for b in buckets:
        for row in lbs.get(b) or []:
            if row.get("model") == model:
                w = row.get("n_eff")
                if isinstance(w, (int, float)) and w > 0:
                    vals.append(float(w))
    return max(vals) if vals else None


def _compare(name: str, value: str, default: float, base_scores: np.ndarray,
             base_order: list[str], base_champion: str | None,
             alt: np.ndarray, models: list[str]) -> dict[str, Any]:
    common = np.isfinite(base_scores) & np.isfinite(alt)
    rho = st._spearman(base_scores[common], alt[common]) if int(common.sum()) >= 3 else None
    alt_order = _rank_order(alt, models)
    champ = _champion(alt, models)
    return {
        "param": name,
        "value": value,
        "default": default,
        "spearman": None if rho is None else round(float(rho), 3),
        "top10_changed": _top_moved(base_order, alt_order),
        "champion": champ,
        "champion_changed": champ != base_champion,
        "n_ranked": int(np.isfinite(alt).sum()),
    }


# ------------------------------------------------------------------ 汇总入口
def _months_from_meta(meta: dict) -> list[str]:
    """从报告 meta 推导要读的月份：优先按 start/end 枚举（支持跨月窗口），
    解析不了时回退 period_label（旧档案兼容）。

    诊断层读的观测/快照数据按自然月组织，月份集合必须覆盖整个评估窗口——
    不能拿 period_label 当月份（总榜跨月累计后它是区间标签，不是任何一个月）。
    """
    from datetime import datetime as _dt
    try:
        start = _dt.fromisoformat(str(meta.get("start")))
        end = _dt.fromisoformat(str(meta.get("end")))
    except (TypeError, ValueError):
        return [meta.get("period_label") or ""]
    months: list[str] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return [mo for mo in months if mo]


def compute_all(report: dict, data_root: Path, months: list[str] | None = None,
                families: dict[str, str] | None = None,
                with_fingerprint: bool = True,
                *, obs_maps: dict[str, dict] | None = None,
                snapshots: dict[tuple[str, str], list[dict]] | None = None,
                ) -> dict[str, Any]:
    """一次性算出全部诊断项，返回可直接并进 ``meta`` 的 dict。

    months：窗口覆盖的自然月列表。缺省时按 meta.start/end 枚举（evaluate 的
    主调用路径会显式传入，这里的行为只为独立调用/旧档案兜底）。

    obs_maps / snapshots：`build_report` 已在内存里的观测与快照。给了就**不再二次
    读盘**（TASK-04）。两者必须同时给或同时不给——只给一个会让"读盘口径"与
    "内存口径"混在同一个诊断结果里，那是比慢更糟的问题。
    ⚠️ 传入的快照必须是**未过滤的全量快照**（含被评估排除的残缺/未封存快照）：
    诊断层的口径就是"窗口内全部快照"，顺手缩小范围会让跨源相关与指纹漂移静默改变。
    """
    meta = report.get("meta") or {}
    months = months or _months_from_meta(meta)
    months = [m for m in months if m]
    # 输入契约显式校验（docstring 承诺"必须同时给或同时不给"）：只给其一时，
    # "读盘口径"与"内存口径"会混在同一个诊断结果里——那是比慢更糟的问题，
    # 必须当场炸出来而不是静默混算。
    if (obs_maps is None) != (snapshots is None):
        raise ValueError(
            "obs_maps 与 snapshots 必须同时给或同时不给"
            f"（收到 obs_maps={'有' if obs_maps is not None else '无'}、"
            f"snapshots={'有' if snapshots is not None else '无'}）")
    obs_root = Path(data_root) / "obs"
    fc_root = Path(data_root) / "forecasts"
    out: dict[str, Any] = {"generated_from": "data/ 冻结快照 + 已算好的分桶榜单"}

    if obs_maps is not None:
        # 诊断层只消费 temp/rain 两个字段，其余（source/revisions）不影响任何诊断项
        obs_by_station = {
            sid: {t: {"temp": (rec or {}).get("temp"), "rain": (rec or {}).get("rain")}
                  for t, rec in (m or {}).items()}
            for sid, m in obs_maps.items()}
    else:
        obs_by_station = {}
        if obs_root.exists():
            for st_dir in sorted(obs_root.iterdir()):
                if st_dir.is_dir():
                    obs_by_station[st_dir.name] = load_observations(st_dir, months)

    if (snapshots is not None or fc_root.exists()) and obs_by_station:
        start = (meta.get("start") or "").replace(" ", "T")
        end = (meta.get("end") or "").replace(" ", "T")
        temp_err, rain_err = iter_error_samples(
            fc_root, obs_by_station, months, start=start or None, end=end or None,
            snapshots=snapshots)
        out["source_correlation"] = cross_source_correlation(temp_err, families=families)
        out["station_rho"] = station_rho(temp_err, station_names=list(obs_by_station))
        out["_debug"] = {"models_with_series": len(temp_err),
                         "samples": sum(len(s) for s in temp_err.values())}
        if with_fingerprint:
            out["fingerprint"] = fingerprint_drift(fc_root, months, snapshots=snapshots)
    else:
        # reason 必须指向**真实**缺失的那一半：观测为空与快照缺失是两种不同的
        # 故障，笼统写"未找到 data/forecasts"会把排障方向引偏（观测目录存在
        # 但空的场景下，快照其实好好的）。
        reason = ("窗口内无观测数据" if not obs_by_station
                  else "未找到 data/forecasts")
        out["source_correlation"] = {"available": False, "reason": reason}
        out["station_rho"] = {"available": False, "reason": reason}

    # 每一项独立隔离：诊断是**可选项**，任何一项抛异常只能让它自己变成
    # "不可用 + 原因"，绝不能让整块诊断作废。旧实现用一个 try 包住全部，
    # 于是一行漏 import（composite_dimension_share 的 SKILL_SCHEMES）就把
    # 已经算完的跨源相关、站间相关、指纹漂移一起丢掉——报告少一整块披露，
    # 而耗时照付。
    def _item(name: str, fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except Exception as exc:                  # pragma: no cover - 兜底路径
            return {"available": False,
                    "reason": f"{name}: {type(exc).__name__}: {exc}"}

    out["bridge"] = _item("bridge", bridge_and_jackknife, report)
    out["corridor"] = _item("corridor", corridor_sensitivity, report)
    out["slope_influence"] = _item("slope_influence", score_slope_influence, report)
    out["composite_share"] = _item("composite_share", composite_dimension_share,
                                   report)
    out["exact_variance_contribution"] = _item(
        "exact_variance_contribution", exact_variance_contribution, report)
    out["item_survival"] = _item("item_survival", score_item_survival, report)
    return out
