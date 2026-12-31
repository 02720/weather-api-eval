"""配对事实的列式表（TASK-07 的列式化，但**不动 collect 的输出契约**）。

`collect()` 返回 1,500,000 个 dict，而下游有 2,044 次调用要把它们重新扫一遍
（n_eff 用到 9.7 s）、还有一次要压成充分统计量表（10.7 s）。dict 在这里是最贵
的表示：每个字段一次哈希查找，每次扫描一遍全部记录。列式表把同一份配对事实
存成 numpy 数组，于是：
  * 一次扫描变成一次向量化掩膜；
  * 每个 (模型, 天桶) 格子是一段**下标**而不是一份新的 list，零拷贝；
  * 充分统计量表可以直接用 `np.add.at` 从列算出来，不再逐条 append。

**I4 是这里的第一约束，也是最容易踩坏的一条**：列式化天然会把缺测变成 NaN，
而 NaN 会被 `>=` 之类的比较静默当成数值。所以本模块显式保存 `*_ok` 布尔列——
**判定只看 `_ok`，NaN 只是"没有值的格子填了个占位"**。任何下游读取都必须先查
`_ok` 列再取值，绝不依赖 NaN 语义（守卫见 `tests/test_missing_stays_missing`）。

本模块**不替换** `collect()` 的返回值：`hourly` / `daily` 的 dict 列表仍然是
报告其余部分的输入（覆盖面统计、热力图、榜单行计数都在用它）。列式表是为热点
路径服务的**并列的、可重建的**视图——删掉它，一切照旧。
"""
from __future__ import annotations

from operator import itemgetter

import numpy as np

from .timeutil import day_index, minute_index

# 单趟列提取的块大小：zip(*) 转置按块进行，瞬态行元组内存 ≈ 块大小 × 行元组
# 开销（131,072 × ~130 B ≈ 17 MB），不推高峰值 RSS。
_CHUNK = 1 << 17


def _columns(records: list[dict], keys: tuple[str, ...]) -> list[list]:
    """把 dict 记录列表按列拆开：每条记录一次 ``itemgetter``（C 层）取出全部键，
    按块 ``zip(*)`` 转置成列。与"每列一趟列表推导"取出**同一批键的同一批值**
    （同一批 dict、同一批下标），列内容逐位相同，只是把 14 趟 Python 循环
    压成 1 趟。"""
    get_row = itemgetter(*keys)
    cols: list[list] = [[] for _ in keys]
    for off in range(0, len(records), _CHUNK):
        rows = list(map(get_row, records[off:off + _CHUNK]))
        if not rows:
            continue
        for col, vals in zip(cols, zip(*rows)):
            col.extend(vals)
    return cols


def _names_in_code_order(code: dict[str, int]) -> list[str]:
    """编码 → 站名列表（按编码升序，即首次出现顺序）。"""
    return [s for s, _ in sorted(code.items(), key=lambda kv: kv[1])]


class PairTable:
    """逐小时与按天配对事实的列式视图。

    下标约定：所有 *_code 列都是**首次出现顺序**编码的整数（不是字典），
    这是为了能用 `np.lexsort` 复现原实现里 `defaultdict` 的插入顺序——
    顺序一旦不同，n_eff 的求和顺序就会变（I8 的浮点容差保护不了取整边界）。
    """

    def __init__(self, hourly: list[dict], daily: list[dict],
                 models: list[str], stations: list[str], days: list[str]):
        self.models = list(models)
        self.stations = list(stations)
        self.days = list(days)
        self.model_code = {m: i for i, m in enumerate(models)}
        # 站编码**逐轨道单独编号**，且都按该轨道内的首次出现顺序。
        # 为什么不能共用一套编码：旧实现里 `by` 是 defaultdict，站序 = 该轨道内
        # 首次出现的顺序。逐小时轨道与按天轨道的首次出现顺序可能不同（某站只有
        # 按天样本时尤其明显），而 `n_eff_from_station_series` 按 dict 顺序做浮点
        # 求和——站序变了，n_eff 的取整边界就可能翻。共用编码会在这里埋雷。
        self.station_code_h: dict[str, int] = {}
        for r in hourly:
            self.station_code_h.setdefault(r["station"], len(self.station_code_h))
        self.station_code_d: dict[str, int] = {}
        for r in daily:
            self.station_code_d.setdefault(r["station"], len(self.station_code_d))
        self.station_names_h = _names_in_code_order(self.station_code_h)
        self.station_names_d = _names_in_code_order(self.station_code_d)
        # 与 stats.build_day_stat_tables **完全同一套**站索引（先 hourly 后 daily）：
        # 充分统计量表的站维宽度与列号由它决定，两套编码一旦错位，整张表就是错的
        station_code_all: dict[str, int] = {}
        for r in hourly:
            station_code_all.setdefault(r["station"], len(station_code_all))
        for r in daily:
            station_code_all.setdefault(r["station"], len(station_code_all))
        self.station_code_all = station_code_all
        self.station_names_all = _names_in_code_order(station_code_all)
        self._h2all = np.array([station_code_all.get(s, 0)
                                for s in self.station_names_h], dtype=np.int64)
        self._d2all = np.array([station_code_all.get(s, 0)
                                for s in self.station_names_d], dtype=np.int64)
        day_code = {d: i for i, d in enumerate(days)}

        self._build_hourly(hourly, day_code)
        self._build_daily(daily, day_code)

    # ------------------------------------------------------------------ 逐小时
    def _build_hourly(self, hourly, day_code):
        sc = self.station_code_h
        mc = self.model_code
        # 列式化（2026-11 性能轮）：此前 14 列各跑一趟列表推导（每趟 = Python
        # 循环 + 一次 dict 取值），改走 `_columns` 的单趟 itemgetter 提取，再在
        # 提取结果上做各列自己的轻量变换（模型/日编码、分钟序号、None→NaN）。
        # 取出的值与逐列推导逐位相同，dtype 校验仍由 numpy 完成，语义不变。
        c_model, c_bucket, c_station, c_lead, c_vis, c_to, c_tf, c_ro, c_rf = \
            _columns(hourly, ("model", "bucket", "station", "lead", "valid_iso",
                              "temp_obs", "temp_fcst", "rain_obs", "rain_fcst"))
        self.h_model = np.array([mc.get(x, -1) for x in c_model], dtype=np.int32)
        self.h_bucket = np.array(c_bucket, dtype=np.int16)
        self.h_station = np.array([sc[x] for x in c_station], dtype=np.int16)
        self.h_day = np.array([day_code.get(x[:10], -1) for x in c_vis],
                              dtype=np.int32)
        self.h_lead = np.array(c_lead, dtype=np.int32)
        # 时间键：分钟序号（int32）代替定长 U19 字符串列。旧列 2.75M × 76 B
        # ≈ 209 MB，而所有消费者只需要"同一时刻相等 + 按时间排序"这两个性质；
        # 定长 ISO 的字典序与分钟序完全一致（timeutil.minute_index 的等价性已
        # 单独论证），故整数键逐位等价。时间轴若非定长 ISO（minute_index 返回
        # None），整列退回字符串——绝不用一个猜测的整数键替代真实时刻。
        minutes = [minute_index(x) for x in c_vis]
        if None in minutes:
            self.h_time = np.array(c_vis, dtype="U19")
        else:
            self.h_time = np.array(minutes, dtype=np.int32)
        # skill-v17 可选列：t_base（分钟序号，缺省 = issue 时刻）与日记录封存标记。
        # 旧存档/合成测试没有这些键时，t_base 回退为 issue 时刻（与 v17 口径一致），
        # 日封存标记缺省为 True（无从判定时按已封存处理，与 collect 同一哲学）。
        tbase_vals = [r.get("t_base_iso") for r in hourly] if hourly else []
        if any(x is not None for x in tbase_vals):
            tb_min = [minute_index(x) if isinstance(x, str) else None for x in tbase_vals]
        else:
            tb_min = [None] * len(hourly)
        self.h_tbase_raw = np.array([-1 if x is None else int(x) for x in tb_min], dtype=np.int64)
        self.h_temp_o = np.array([np.nan if x is None else x for x in c_to],
                                 dtype=np.float64)
        self.h_temp_f = np.array([np.nan if x is None else x for x in c_tf],
                                 dtype=np.float64)
        self.h_rain_o = np.array([np.nan if x is None else x for x in c_ro],
                                 dtype=np.float64)
        self.h_rain_f = np.array([np.nan if x is None else x for x in c_rf],
                                 dtype=np.float64)
        # ---- 参照网格的整数坐标（2026-12 性能轮）----
        # 参照统计此前对每条记录调两次 `hourly_ref` / `hourly_persist`（Python
        # 函数 + 字符串切片 + 字典查找），实测 16,177 次格子调用、累计 30 s 以上。
        # 全部信息其实已经在这张表里：
        #   * 有效日 = 分钟序号 // 1440（与 `minute_index` 同一个自然日数轴）；
        #   * 小时   = 分钟序号 % 1440 // 60；
        #   * 起报日 = 有效日 − bucket。这不是近似：collect 里 bucket 的定义就是
        #     `有效日序 − 起报日序`，所以反向相减**恒等**还原起报日，既不必再切
        #     `issue_iso[:10]`，也不引入任何关于"起报整点"的假设。
        # 有了这三个整数列，参照值就是一次数组索引（见 evaluate 的参照网格）。
        # 时间轴退化（非定长 ISO）时整列是字符串，整数坐标无从谈起——此时置
        # None，调用方必须回退逐记录路径，绝不用一个猜测的下标替代真实日期。
        if self.h_time.dtype.kind == "i":
            self.h_day_abs = (self.h_time // 1440).astype(np.int32)
            self.h_hour = ((self.h_time % 1440) // 60).astype(np.int8)
            self.h_issue_day = self.h_day_abs - self.h_bucket.astype(np.int32)
        else:
            self.h_day_abs = None
            self.h_hour = None
            self.h_issue_day = None
        # 入样判定**向量化**且不依赖 NaN 语义：两侧都必须是**有限**值。
        # 未写过的格子是 NaN，写了 NaN/inf 的也算缺测——于是 NaN 在这里只有一个
        # 含义（"没有值"），永远不会被下游当成 0.0 参与比较（I4）。
        if self.h_time.dtype.kind == "i":
            issue_min = self.h_time.astype(np.int64) - self.h_lead.astype(np.int64) * 60
            self.h_tbase = np.where(self.h_tbase_raw >= 0, self.h_tbase_raw, issue_min)
        else:
            self.h_tbase = self.h_tbase_raw
        self.h_temp_ok = np.isfinite(self.h_temp_o) & np.isfinite(self.h_temp_f)
        self.h_rain_ok = np.isfinite(self.h_rain_o) & np.isfinite(self.h_rain_f)
        # 站维统一编码（供充分统计量表使用）：与 stats 的 station_idx 同一套
        self.h_station_all = self._h2all[self.h_station]
        # (模型, 天桶) 格子的下标段：一次排序，之后每个格子零拷贝取用
        key = self.h_model.astype(np.int64) * 1000 + self.h_bucket
        self._h_order = np.argsort(key, kind="stable")
        sorted_key = key[self._h_order]
        self._h_key_sorted = sorted_key

    def _h_cell_bounds(self, model_idx: int, bucket: int):
        target = model_idx * 1000 + bucket
        lo = int(np.searchsorted(self._h_key_sorted, target, side="left"))
        hi = int(np.searchsorted(self._h_key_sorted, target, side="right"))
        return lo, hi

    def hourly_cell(self, model_idx: int, bucket: int) -> np.ndarray:
        """该 (模型, 天桶) 格子在列式表里的下标（已按原序稳定排好）。"""
        lo, hi = self._h_cell_bounds(model_idx, bucket)
        return self._h_order[lo:hi]

    def hourly_model(self, model_idx: int) -> np.ndarray:
        """该模型的全部逐小时下标。"""
        lo = int(np.searchsorted(self._h_key_sorted, model_idx * 1000, side="left"))
        hi = int(np.searchsorted(self._h_key_sorted, (model_idx + 1) * 1000, side="left"))
        return self._h_order[lo:hi]

    def hourly_scored(self, model_idx: int) -> np.ndarray:
        """该模型**进天桶榜**的下标（bucket ≥ 1；bucket=0 是起报当日哨兵，不入榜）。"""
        idx = self.hourly_model(model_idx)
        return idx[self.h_bucket[idx] >= 1]

    def hourly_lead_window(self, model_idx: int, lo_h: int, hi_h: int) -> np.ndarray:
        """该模型在 lead ∈ [lo_h, hi_h] 内的下标（评分卡的 24h/72h 池）。"""
        idx = self.hourly_model(model_idx)
        lead = self.h_lead[idx]
        return idx[(lead >= lo_h) & (lead <= hi_h)]

    # ------------------------------------------------------------------ 按天
    def _build_daily(self, daily, day_code):
        sc = self.station_code_d
        mc = self.model_code
        # 与逐小时同款：`_columns` 单趟提取 + 各列轻量变换。日轨的时间键直接用
        # 天编码（`days` 由 eval_days 按字符串升序给出，编码升序 == 自然日升序），
        # 旧的 U10 字符串列因此完全不需要存在。
        c_model, c_offset, c_station, c_vday, c_maxo, c_maxf, c_mino, c_minf, \
            c_ro, c_rf = _columns(
                daily, ("model", "offset", "station", "valid_day",
                        "temp_max_obs", "temp_max_fcst", "temp_min_obs",
                        "temp_min_fcst", "rain_obs", "rain_fcst"))
        self.d_model = np.array([mc.get(x, -1) for x in c_model], dtype=np.int32)
        self.d_offset = np.array(c_offset, dtype=np.int16)
        self.d_station = np.array([sc[x] for x in c_station], dtype=np.int16)
        self.d_day = np.array([day_code.get(x, -1) for x in c_vday], dtype=np.int32)
        self.d_time = self.d_day
        self.d_max_o = np.array([np.nan if x is None else x for x in c_maxo],
                                dtype=np.float64)
        self.d_max_f = np.array([np.nan if x is None else x for x in c_maxf],
                                dtype=np.float64)
        self.d_min_o = np.array([np.nan if x is None else x for x in c_mino],
                                dtype=np.float64)
        self.d_min_f = np.array([np.nan if x is None else x for x in c_minf],
                                dtype=np.float64)
        self.d_rain_o = np.array([np.nan if x is None else x for x in c_ro],
                                 dtype=np.float64)
        self.d_rain_f = np.array([np.nan if x is None else x for x in c_rf],
                                 dtype=np.float64)
        # 日温度维的两个量**各自**记录是否成对：旧实现是"两个量里至少一个成对
        # 就取这一条，值取成对的那些量的平均"。混合成一个 bool 会把"只有最高成对"
        # 的样本丢掉，n_eff 立刻对不上。
        self.d_tmax_ok = np.isfinite(self.d_max_o) & np.isfinite(self.d_max_f)
        self.d_tmin_ok = np.isfinite(self.d_min_o) & np.isfinite(self.d_min_f)
        self.d_rain_ok = np.isfinite(self.d_rain_o) & np.isfinite(self.d_rain_f)
        self.d_station_all = self._d2all[self.d_station]
        # 参照网格的整数日序（与逐小时同款，见 `_build_hourly` 的说明）：
        # 有效日序由 `days`（eval_days 的升序日列表）映射而来，起报日序
        # = 有效日序 − offset（collect 里 offset 的**定义**就是这一差值）。
        if self.days:
            d_abs_lut = np.array(
                [(-1 if (v := day_index(d)) is None else v) for d in self.days],
                dtype=np.int32)
            valid = self.d_day >= 0
            self.d_day_abs = np.where(valid, d_abs_lut[np.maximum(self.d_day, 0)], -1)
            self.d_issue_day = self.d_day_abs - self.d_offset.astype(np.int32)
        else:
            self.d_day_abs = None
            self.d_issue_day = None
        # skill-v17：日记录 t_base 与“整日封存”标记（D 00:00 >= fetched_at_bj）。
        dtbase_vals = [r.get("t_base_iso") for r in daily] if daily else []
        if any(x is not None for x in dtbase_vals):
            dtb_min = [minute_index(x) if isinstance(x, str) else None for x in dtbase_vals]
        else:
            dtb_min = [None] * len(daily)
        d_tb_raw = np.array([-1 if x is None else int(x) for x in dtb_min], dtype=np.int64)
        if self.d_day_abs is not None:
            d_issue_mid = (self.d_day_abs.astype(np.int64)
                           - self.d_offset.astype(np.int64)) * 1440
            self.d_tbase = np.where(d_tb_raw >= 0, d_tb_raw, d_issue_mid)
        else:
            self.d_tbase = d_tb_raw
        sealed_vals = [r.get("daily_sealed", True) for r in daily] if daily else []
        self.d_sealed = np.array([bool(x) for x in sealed_vals], dtype=bool)
        key = self.d_model.astype(np.int64) * 1000 + self.d_offset
        self._d_order = np.argsort(key, kind="stable")
        self._d_key_sorted = key[self._d_order]

    def daily_cell(self, model_idx: int, offset: int) -> np.ndarray:
        target = model_idx * 1000 + offset
        lo = int(np.searchsorted(self._d_key_sorted, target, side="left"))
        hi = int(np.searchsorted(self._d_key_sorted, target, side="right"))
        return self._d_order[lo:hi]

    def daily_model(self, model_idx: int) -> np.ndarray:
        lo = int(np.searchsorted(self._d_key_sorted, model_idx * 1000, side="left"))
        hi = int(np.searchsorted(self._d_key_sorted, (model_idx + 1) * 1000, side="left"))
        return self._d_order[lo:hi]


def min_lead_select(station: np.ndarray, time_key: np.ndarray, lead: np.ndarray,
                    valid: np.ndarray):
    """按 (站, 时刻) 取 lead 最小的那条记录，返回 `(sel, sel_st, keep)`。

    sel：选中记录在**过滤后数组**里的下标（已按"站序 → 时刻升序"排好）；
    sel_st：选中记录的站编码；keep：`valid` 的下标（调用方据此取自己的值列）。

    time_key 可以是整数分钟序号（PairTable 的常规路径）或定长 ISO 字符串
    （非标准时间轴的退化路径）。两种键的排序次序一致——定长 ISO 的字典序
    == 时刻序，分钟序 == 时刻序——所以下面的去重与排序逻辑对两者完全相同。

    与旧 dict 实现逐位对齐的四条语义（差一条 n_eff 就会漂）：
      * 只保留 `valid` 为真的记录（旧代码 `if o is None or f is None: continue`）；
      * 同一 (站, 时刻) 留 lead 最小者，**并列时取最先出现的那条**——旧代码用的是
        `if cur is None or lead < cur[0]`（严格小于），故用**稳定排序**保留原序；
      * 每个站内部的时刻按时间升序（旧代码 `sorted(d.items())`）；
      * 站序按首次出现（旧代码 `defaultdict` 的插入顺序）——由编码顺序保证。

    无任何有效记录时返回 `(None, None, None)`（旧代码 `if not by: return None`）。
    """
    if valid.size == 0 or not valid.any():
        return None, None, None
    keep = np.flatnonzero(valid)
    st = station[keep]
    ld = lead[keep]
    ts = time_key[keep]
    # 时刻编码：np.unique 按 time_key 升序给出编码，于是 code 顺序 == sorted() 顺序
    _u, tcode = np.unique(ts, return_inverse=True)
    # lexsort：末位是主键，稳定排序保留上一轮顺序
    #   → (站, 时刻) 组内按 lead 升序；lead 并列时保留原始出现顺序
    order = np.lexsort((ld, tcode.astype(np.int64), st.astype(np.int64)))
    s_sorted = st[order]
    t_sorted = tcode[order]
    new = np.ones(order.size, dtype=bool)
    if order.size > 1:
        new[1:] = (s_sorted[1:] != s_sorted[:-1]) | (t_sorted[1:] != t_sorted[:-1])
    sel = order[np.flatnonzero(new)]
    return sel, st[sel], keep


def grouped_by_station(sel_st: np.ndarray, values, station_names: list[str]) -> dict:
    """按站切段成 {站名: 值列表}（站序 = 编码升序 = 首次出现顺序）。"""
    out: dict[str, list] = {}
    for code in np.unique(sel_st):
        rows = sel_st == code
        name = station_names[int(code)]
        if isinstance(values, np.ndarray) and values.dtype.kind in ("U", "S"):
            out[name] = [str(v) for v in values[rows]]
        else:
            out[name] = values[rows].tolist() if isinstance(values, np.ndarray) \
                else [values[i] for i in np.flatnonzero(rows)]
    return out
