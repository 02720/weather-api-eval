"""评估引擎：配对观测与预报，调用 cyeva 计算指标，组装报告数据。

评估口径（详见 README，并在报告中注明）：
- 逐小时：按起报后时效（小时）分 1..16 天桶。
  温度（cyeva TemperatureComparison 全量）：RMSE / MAE / MBE / RSS / χ² /
    ±1°C·±2°C 准确率 / 相关系数 r / 回归斜率 / 回归截距 / 回归 P 值。
  降水（cyeva PrecipitationComparison 全量）：晴雨二分类（阈值默认 0.1mm）
    准确率 / 命中率 POD / 空报率 FAR / 空报频率 / 漏报率 / TS / ETS / 频率偏差 BIAS，
    连续量 RMSE / MAE / MBE / 降水量误差准确率（|Δ雨量|≤0.1/1/2mm），
    及 1h 雨强分级（小雨..大暴雨）每级 7 项指标。
  **逐小时降水自 2026-09 起为诊断轨道，不再进综合分**（见下"评分轨道"）。
- 按天：北京时自然日聚合日最高/最低气温、日降水量；按"有效日 − 起报日"的日偏移
  1..16 天分组。温度最高/最低全套指标；降水晴雨 + 连续量 + 24h 累计分级
  （≥0.1/≥10/≥25/≥50/≥100/≥250mm，即小雨..特大暴雨以上）每级 7 项指标。
  覆盖门槛（第一性原理：缺测绝不伪装成数值）：逐小时聚合路径在**观测与预报共同
  有值的小时集合**上做日聚合（两侧同集合，缺测小时对两侧同时消失），共同小时数
  不足 daily_min_hours（默认 20/24）时该天该要素不参与按天评估——降水全缺测日若
  折算成 0.0 会伪装成"预报无雨"，各自独立聚合则让"预报缺的恰好是最热/最雨的小时"
  伪装成技巧或失误，两者都是把缺测当数值。源自带日产品的补位路径无小时集可对齐
  （日产品覆盖 00–24），观测侧用全天聚合并沿用原门槛，~1h 窗口边界差异属既有披露。

评分轨道（2026-09-06 重构，对抗式审查 P0-1/P0-3 的落地）：
- **降水入分轨道 = 24h 累计 ≥ rain_daily_threshold_mm（默认 1mm）**。
  逐小时 ≥0.1mm 口径下数值模式普遍每小时产生微量降水（drizzle bias），实测
  超报 2.7~15.3 倍、全模式 ETS≤0.054、降水分被压在无区分度的窄带里；24h 累计
  让毛毛雨在求和中自然抵消，1mm/日（业务"有效降水日"）阈值下 ETS 上限恢复到
  0.25（标定扫描见 scripts/calibrate_daily_threshold.py，结论在 README 留档）。

按时间分辨率分轨（2026-09 重构，小时榜 / 日榜 / 总榜三张榜）：
  预报有两个互不等价的可预报对象，此前的实现把它们混在同一个数字里：
- **小时榜（hourly）**：回答"某日某时刻报得准不准"。
  温度 = 逐小时；降水 = **该小时是否够得上"在下雨"**，阈值
  rain_hourly_threshold_mm（默认 1mm/h）。逐小时不能用 0.1mm：此时分数给
  "谁更少毛毛雨"排序（BIAS 中位数 2.69）而非技巧；提到 1mm/h 后预报/实况基率
  趋于一致（BIAS 1.26）、ETS 中位数最高（扫描见
  scripts/calibrate_hourly_threshold.py）。逐小时 ≥0.1mm 的全套指标保留为诊断
  视图（precip_hourly 明细表），不进任何分数。
- **日榜（daily）**：回答"这一天的最高/最低/总量报得准不准"（用户明确关注的量）。
  温度 = 日最高与日最低两个量各自的 temp_score 再取平均（**两者缺一则该维无结论**：
  只凭容易的那一半给分等于把半个证据当整个用）；降水 = 24h 累计 ≥1mm。
- **总榜（all）**：把上面两条轨道合成一个"最综合"的分数——见下"三张榜怎么合"。

三张榜怎么合（加法模型的跨分辨率推广）：
  小时榜与日榜各给一个 0~100 的分数，把它们直接平均是最诱人也最站不住的做法——
  那等于假设两个不同口径的分数可以相减。小时尺度天然更难（要报准雨落在哪一小时），
  日极值天然更平滑（取一天的最值），两榜同样"少 1 分"不是同一件事。
  这里的做法是把既有的双向加法劈分推广一层：把"列"从"天桶"换成
  **(天桶 × 分辨率)** 的笛卡尔积——合成矩阵的前 B 列是小时榜第 1..B 天桶、后 B
  列是日榜第 1..B 天桶，每个格子仍是 S(m, 列) = 技巧_m + 难度_(桶,分辨率) + 噪声。
  于是"第 5 天的小时预报有多难"与"第 5 天的日预报有多难"是两个各自估计的列效应，
  两榜的尺度差被各自的列截距吃掉（不必假设两榜分数可比），而"这家跨两种分辨率的
  综合技巧"是同一个行效应——这就是总榜那个唯一的数字。
  **两段不是等权**（2026-10-25 复核 P1）：日轨对多数源是同一份逐小时预报重新分箱，
  独立性有限，拟合权重降为小时段的 0.5（`daily_track_weight`）；日轨真正独立的
  交付量（日最高/最低）仍在，但不再把同一类信息计两遍。
  **总榜要求行在两条轨道上都有格子**（segment_sizes=(B, B)）：一家只在小时分辨率
  上被验证过、日分辨率一个桶都没有，它的"综合分"就是它的小时分；让它与两条轨道
  都被验证过的源同榜竞争，等于让没被考的科目自动满分。
  代价要说清楚：单一数字表达不了源 × 分辨率的交互（某家极擅长小时精细预报、
  日常量预报却平庸）——这类分歧用 track_gap（小时榜对齐分 − 日榜对齐分）逐行披露。
- **总榜 = 难度对齐后的期望分**（2026-09-18 重构，取代"共同窗口/全窗口"双轨）：
  总榜要回答的问题只有一个——"谁家预报最准"。但各家能预报的天数长短不一，而
  预报难度随时效单调上升：把自己覆盖到的天桶直接平均，短覆盖的源白拿简单桶的
  分；只取所有源共同覆盖的交集，又要把九成样本扔掉（实测 26 源同榜时窗口只剩
  4 天）。正解是**双向加法劈分**（核心实现见 stats.two_way_adjust）：把每个
  （源, 天桶）格子看成 S(m,b) = 技巧_m + 难度_b + 噪声，用全部格子联合估计
  行效应与列效应，再回答"若各家都被验证在同一批难度上谁排前面"。不扔数据、
  不要求覆盖一致，也从根上消掉了"每多覆盖 1 个天桶平均扣 0.74 分"的偏置。
  **矩阵只收温度与降水两维齐备的桶**——单维分不是综合分（此前 MSN 的 8 个桶
  里有 2 个缺降水维，却按纯温度分 88 分进了平均）；同时要求每个格子至少
  MIN_MODELS_PER_BUCKET 家同台（同台家数不足时该档被剔除；全体只有 2 家时阈值
  自动降到 2；只剩 1 家则无从比较，退回各源可用桶的等权平均），因为"这一档有
  多难"与"这一家有多强"在少于 2 家的档上根本分不开。
  代价要说清楚：这是**加法假设**，源的相对强弱若随天桶系统性变化（源×时效交互），
  总榜的单一数字表达不了——这类差异见分时效榜。
- **不确定性入榜**：按 **7 天日历块** bootstrap 给出名次依据分数的 90% 置信区间、
  冠军频率、与第一名的显著性（经 max-T 族内极值校正）；每次重采样都重新拟合
  加法模型并重新做经验贝叶斯收缩（`stats.block_bootstrap_scores`）。权重 ±40%
  扰动的冠军分布同样走同一张分块设计。实现见 stats.py。
- **时间块是模型的第二个列轴**（2026-10-31）：列 = (7 天块 × 天桶)；块效应吸收
  "这段日历时间的天气整体更难/更易"的差异，让只覆盖最近几天的源与跨整个季节的
  源可比。只覆盖少数块的新源向面板均值收缩（`stats.eb_shrink`），收缩强度由
  有效块数决定。已结束块缓存在 `data/metrics/blocks/`。

逐日预报补位（2026-09 新增，daily_source_fallback 开关控制，默认开）：
  多数 API 的逐日预报比逐小时预报覆盖得更远（逐小时常止于 5~10 天，逐日可到
  15 天），逐小时一断供，按天评估就跟着断在第一段时效上。快照可另带一个可选的
  "逐日预报"块（契约见 forecast/base.py），此时按天评估走**双轨**：
  - 该日逐小时覆盖达标 → 用逐小时聚合（与历史存档同一口径，旧数字不变）；
  - 该日逐小时覆盖不足或根本没有逐小时数据 → 回退源自带的日产品值，该条样本
    记 temp_src/rain_src="daily"，与 "hourly" 分开计数并在报告中披露。
  边界（第一性原理，不可越界）：
  * **绝不由日产品反推逐小时序列**——插值/均摊是凭空造出日内变化，会让逐小时
    指标与排行榜出现根本不存在的样本。补位只发生在按天轨道。
  * 观测侧的覆盖门槛不因补位放松：实况当天不足 daily_min_hours 照样不入样。
  * 日产品的日界窗口与"逐小时求和"并非严格同一窗口（相差约 1 小时边界），
    且日最高/最低是源自己的估计量。这是补位口径的固有差异，只能披露不能消除。

统计推断层（2026-09-06 新增，P1-1/P1-2/P1-3 的落地，实现见 stats.py）：
- n 列同时披露 n_eff（有效样本量）：逐小时气温误差强自相关（lag-1 ρ 实测
  0.64~0.91），名义 n 把同一信息重复计数（最大高估 20.5×）。min_sample 判定
  与总榜入围门槛均以 n_eff 为准。
- 相关系数 r 与回归斜率按**站内计算后合并**（r 用 Fisher-z 加权、斜率按样本量
  加权）：跨站池化的 r 混入"复现站间气候差异"这一容易得多的任务，实测与站内
  口径差最多 0.084（约合 1.3 个综合分）。池化值保留在 r_pooled/slope_pooled
  并列披露。
- 「覆盖时效」按各指标**实际参与计算的样本**（两侧值同时非缺测）分别计算
  （temp/rain 分列）：collect 只要该时刻有观测就生成 record，序列尾部的 null
  值曾让该列按"序列长度"虚报（P1-1）。

所有指标附样本数 n；n 或 n_eff < min_sample 视为"样本不足"不出结论（置 None）。

得分体系（排行榜、分时效榜单与时效趋势共用）：
- 把预报质量拆成互不重复的维度，每维度取代表性指标换算成 0~100 的子分后加权平均：
  温度 6 族 / 8 项入分（命中轮廓 {±2°C, ±1°C}、误差幅度 {RMSE, MAE}、相关系数 r、
  |MBE| 偏差分、回归斜率分、站间一致性），降水 6 项入分（ETS（首位）、POD、
  100−FAR、|log₂BIAS|、雨量精度 amt_mae、雨强分辨力）。
  **2026-10-06 全指标审计**：每一个已评测的指标都有归属——真信息自己开权重槽位；
  同族冗余（桶内跨源 ρ≈0.9）并入该族、**族权重在成员间平分**（不新开槽位=不重复
  计权）；数学上是入分项的函数、或样本量的函数者**拒收**并写明恒等式
  （χ²=RMSE²、RSS=n×χ²、BIAS=POD/(1−FAR)、漏报率=100−POD，且 {ETS,POD,FAR} 撑满
  列联表的 3 个自由度 → acc/ts/POFD 全是它们的函数）。
  方法论与逐项结论见 docs/metric_coverage.md 与 TEMP/PRECIP_SCORE_PARTS 注释。
  POD 权重低于 FAR+BIAS 之和，评分不奖励"多报占便宜"。
- 换算斜率 λ 是标定值，不是拍脑袋（第一性原理审查 P1-1/P1-2 的落地）：
  实际话语权 = 权重 × 换算斜率 × 数据离散度，三者耦合——只声明前两个，第三个
  （数据的偶然分布）就会替你决定名次。故每项 λ 按"子分桶内跨源 sd = 8 分"在
  真实存档上反解（scripts/calibrate_score_slopes.py），值冻结进 config 的
  eval.score_slopes，使实际话语权 ≈ 名义权重；季度重标定，λ 变更视为评分口径
  变更并在月报注明。BIAS/斜率的偏差项用 |log₂| 度量：超报 k 倍与欠报 1/k 是
  信息论上同一量级的错误，惩罚必须对称。
  各子分截断到 [0,100]，缺项按剩余权重归一（不让单一缺项把整行踢出局）。
  不入分的指标及理由见 TEMP/PRECIP_SCORE_PARTS 注释与 README。
- 综合得分 = mean(温度得分, 降水分) 再过**第二层技能指数缩放**（2026-10-25 复核
  P4，只作用于综合分、不碰维度分），缺一即缺——单维分不冒充综合分（MSN 教训）。
  跨轨合成按 1:0.5（小时:日 = 2:1），见 `_track_mean` 与 config.daily_track_weight。
- 排行榜（leaderboards）分**两个维度**：分辨率层 × 时效层，共 3+3·N 张榜。
  * 分辨率层三张（"all" / "hourly" / "daily"）：**难度对齐分**——用(天桶×分辨率)做
    列的双向加法模型把难度与技巧劈开后给出的期望分。三张答三个问题：
      "总榜" = 综合起来谁最准（跨分辨率）；
      "hourly" = 谁把"某日几点"报得最准（逐小时温度 + 该小时是否下雨）；
      "daily"  = 谁把"这一天的极值/总量"报得最准（日最高/最低 + 日累计降水）。
    行附 90% 置信区间、冠军频率、与第一名显著性、分块门槛达标标记（总验证日 /
    有效块内天数 / 降水事件 / 综合格；未达标 = 样本积累中，不发布分数、不参与
    冠军竞争）、覆盖时效（按各指标实际有效样本），以及
    track_gap = 小时榜分 − 日榜分（两榜分歧）。
  * 时效层（"hourly:1d".."hourly:16d" / "daily:1d".."daily:16d"）：同一分辨率、
    同一提前天数内的直接对照。不经过任何难度对齐，是最保守的视角。两族必须分开
    命名：此前的 "1d".."16d" 把两个不同口径的分数（温度走逐小时、降水走日累计）
    混成一个数，却挂在一个连自己的出身都没交代的名字下。
  * 综合天榜（"all:1d".."all:Nd"，N = min(小时榜天数, 日榜天数)）：同一天桶内
    小时榜与日榜按 1:0.5 合成、两轨缺一即缺——总榜在单天粒度的对应物，回答
    "提前第 N 天这天综合谁最准"。同天桶内无覆盖偏差，故无需重跑劈分（名次与
    "先扣列效应再平均"严格等价，见 _combined_day_boards）。
  所有榜共用同一行结构与打分公式，主报告表格排行榜与冠军横幅共用这份数据。
"""
from __future__ import annotations

import logging
import math
import threading
import warnings
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from cyeva import PrecipitationComparison, TemperatureComparison
# cyeva 未导出 threshold 版 ETS/空报频率：用其内部二分类统计函数在同一口径下补齐
from cyeva.core.statistic import (
    calc_ets as _stat_ets,
    calc_false_alarm_rate as _stat_farate,
)

from . import stats as _stats
from .config import DEFAULT_EVAL
from .graded import precip_graded_metrics
from .pairtable import PairTable, min_lead_select
from .provenance import provenance
from .score_v9 import (DAILY_THRESHOLD_WEIGHTS as V9_DAILY_THRESHOLD_WEIGHTS,
                       DAILY_THRESHOLDS as V9_DAILY_THRESHOLDS,
                       HOURLY_THRESHOLD_WEIGHTS as V9_HOURLY_THRESHOLD_WEIGHTS,
                       HOURLY_THRESHOLDS as V9_HOURLY_THRESHOLDS)
from .stats import (
    GROUP_MIN_N,
    binary_counts,
    binary_metrics_from_counts,
    r_slope_numpy,
    temp_core_numpy,
    two_way_adjust,
    weight_champion_distribution,
)
from .timeutil import (parse_iso, floor_to_hour, lower_split, upper_split,
                       unfrozen_split, minute_index, clear_minute_index,
                       clear_axis_cache, compute_t_base, iso as _iso_t)
from .snapshot_meta import (FCST_PLAUSIBLE, ISSUE_SOURCE_LABELS,
                            SUSPECT_ISSUE_SOURCES, integrity_summary,
                            plausible_fcst_value, sanitize_hourly_arrays,
                            snapshot_complete)
from .storage import (FORECAST_MODEL_LINEAGE, canonical_model, canonical_models,
                      load_obs, list_forecast_snapshots)

# 逐小时降水分级：cyeva 1h 雨强区间级别（小雨 0.1~1.9 … 大暴雨 ≥20 mm/h）
HOURLY_GRADED_LEVS = ("1", "2", "3", "4", "5")
# 按天降水分级：cyeva 24h 累计级别（+1=≥0.1 … +6=≥250mm）
DAILY_GRADED_LEVS = ("+1", "+2", "+3", "+4", "+5", "+6")
# 每级计算的分级指标（cyeva 分级全套）
GRADED_KEYS = ("acc", "pod", "far", "miss", "ts", "ets", "bias")

# bootstrap 固定种子：同一天数据必须得到同一份置信区间（可复现性）
BOOTSTRAP_SEED = 20260906
# 每次重采样里某源至少要有这么多有效格才计入其抽样分布（发现 7）。
BOOTSTRAP_MIN_VALID_CELLS = 2

logger = logging.getLogger(__name__)


def _days_between(day_a: str, day_b: str) -> int:
    """两个 'YYYY-MM-DD' 之间相差的自然日数（b − a）。

    collect 的天桶对齐要算"有效日 − 起报日"。原本走 `(vt.date() - issue.date()).days`：
    对每一个有效时刻都构造两个 date 对象再相减，在百万级循环里是一笔纯粹的
    对象开销。日期是定长的，用 date.fromisoformat 算出的序数差与之逐点等价
    （有测试锁定），但省掉了 datetime.date() 的两层属性访问。
    """
    return date.fromisoformat(day_b).toordinal() - date.fromisoformat(day_a).toordinal()


def _r(v: float) -> float | None:
    """cyeva 可能返回 nan（除零）；统一转为 None 并保留 3 位小数。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, 3)


def _round4(v: float) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, 4)


def _valid_n(obs: np.ndarray, fcst: np.ndarray) -> int:
    return int((np.isfinite(obs) & np.isfinite(fcst)).sum())


def _finite_or_none(v: Any) -> float | None:
    """把快照里的值规整为有限浮点数；None/NaN/inf/非数值一律归 None。

    日产品块来自外部 JSON（可能混入 null、字符串、NaN），入库前统一在这里过一遍，
    绝不把缺测伪装成 0.0、也绝不让 inf 流进指标。
    """
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


# ----------------------------------------------------------------- 配对收集
def daily_block_of(snap: dict, model: str) -> dict[str, dict]:
    """抽取快照自带的逐日预报块 → {自然日: {"temp_max","temp_min","precipitation"}}。

    块缺省/结构异常一律返回空 dict——历史存档无此块，行为完全回退到逐小时聚合
    （新字段是纯增量，绝不改变已有结论）。数组越界按缺测处理，与逐小时路径同款
    防护：畸形存档只降级为"该日无日产品"，不拖垮整份报告。
    """
    times = snap.get("daily_time")
    block = snap.get("daily")
    if not isinstance(times, list) or not isinstance(block, dict):
        return {}
    entry = block.get(model)
    if not isinstance(entry, dict):
        return {}
    out: dict[str, dict] = {}
    for i, day in enumerate(times):
        # 日界必须是北京时自然日（README §5 边界 3）——此前任何 ≥10 字符的串
        # 都被 [:10] 静默当成自然日，某源若照抄"白天/夜间"或带时刻的日键，
        # 指标会被无声污染且日志无痕（第四轮 P2-9）。非 ISO 日期一律丢弃。
        if not isinstance(day, str) or len(day) < 10:
            continue
        try:
            day_key = date.fromisoformat(day[:10]).isoformat()
        except ValueError:
            continue
        if day_key != day[:10]:
            continue
        out[day_key] = {
            k: _at(entry, k, i)
            for k in ("temp_max", "temp_min", "precipitation")
        }
    return out


def _at(entry: dict, key: str, i: int) -> float | None:
    arr = entry.get(key)
    return _finite_or_none(arr[i]) if isinstance(arr, list) and i < len(arr) else None


def _note_unfrozen(stats: dict | None, model: str, lag_hours: float,
                   *, frozen_excluded: bool) -> None:
    """把一个"未封存"样本记入 stats（封存滞后披露，审查 P1-4）。

    只做记录不做决策——是否排除由调用方（require_frozen）决定，这样同一套统计
    在"严格模式"与"口径对照模式"下都可用，两份报告的差异就是这一个开关的效果。
    """
    if stats is None:
        return
    lags = stats.setdefault("seal_lag_hours_by_model", {}).setdefault(model, [])
    lags.append(round(lag_hours, 2))
    stats["n_unfrozen"] = stats.get("n_unfrozen", 0) + 1
    if frozen_excluded:
        stats["n_unfrozen_excluded"] = stats.get("n_unfrozen_excluded", 0) + 1


def _summarize_seal_lag(stats: dict | None) -> dict:
    """把逐条滞后记录压成可进 meta 的摘要：每源滞后中位数 / 最大值 / 违反条数。"""
    if not stats or not stats.get("seal_lag_hours_by_model"):
        return {"available": False}
    by_model = {}
    for m, lags in sorted(stats["seal_lag_hours_by_model"].items()):
        s = sorted(lags)
        mid = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
        by_model[m] = {"n_unfrozen": len(s),
                       "lag_median_h": round(mid, 2),
                       "lag_max_h": round(max(s), 2)}
    return {"available": True,
            "n_unfrozen": stats.get("n_unfrozen", 0),
            "n_excluded": stats.get("n_unfrozen_excluded", 0),
            "by_model": by_model}


def _snapshot_struct_valid(snap: dict) -> bool:
    """快照结构的最小校验（第四轮 P2-10）：collect 的循环对其直接下标，
    一份"JSON 合法但结构不符"的存档（缺键 / 数组里混字符串）会掀掉整份报告。
    数值类型本身交给下游的缺测口径——这里只挡结构性畸形。"""
    if not isinstance(snap, dict):
        return False
    issue = snap.get("issue_iso")
    if not isinstance(issue, str) or not issue:
        return False
    try:
        parse_iso(issue)
    except (ValueError, TypeError):
        return False
    times = snap.get("hourly_time")
    if not isinstance(times, list):
        return False
    data = snap.get("data")
    if not isinstance(data, dict) or not data:
        return False
    for series in data.values():
        if not isinstance(series, dict):
            return False
        for key in ("temperature_2m", "precipitation"):
            arr = series.get(key)
            if arr is not None and not isinstance(arr, list):
                return False
    return True


# 预报要素的物理合理域：唯一出处已移至 snapshot_meta（写入口与读侧共用），
# 此处保留旧名引用以兼容既有调用点/测试。
_FCST_PLAUSIBLE: dict[str, tuple[float, float]] = FCST_PLAUSIBLE


def _plausible_fcst(v: Any, lo: float, hi: float) -> float | None:
    """有限且落在物理合理域内才返回值；否则 None（缺测，绝不折算 0）。"""
    return plausible_fcst_value(v, lo, hi)


# 数据质量类告警的进程内去重（见 _warn_data_quality）：同一份存档在一轮
# `all` 里会被 2~3 次 build_report 反复读到（总榜、健康度、月度重建），历史
# 脏数据每遍都刷同样的告警只会淹没真信号。
_DATA_QUALITY_WARNED: set[str] = set()
_DATA_QUALITY_SUPPRESSED = 0
_DATA_QUALITY_WARN_CAP = 20


def _warn_data_quality(key: str, msg: str, *args) -> None:
    """数据质量告警的"每键每进程至多一次"出口，超过上限后聚合计数。"""
    global _DATA_QUALITY_SUPPRESSED
    if key in _DATA_QUALITY_WARNED:
        return
    _DATA_QUALITY_WARNED.add(key)
    if len(_DATA_QUALITY_WARNED) <= _DATA_QUALITY_WARN_CAP:
        logging.getLogger(__name__).warning(msg, *args)
        return
    _DATA_QUALITY_SUPPRESSED += 1
    if _DATA_QUALITY_SUPPRESSED == 1:
        logging.getLogger(__name__).warning(
            "历史存档的数据质量告警超过 %d 条，同类告警此后不再逐条打印"
            "（详见各存档的 payload 与快照质量表）", _DATA_QUALITY_WARN_CAP)


def reset_data_quality_warnings() -> None:
    """清空告警去重状态（测试隔离用；生产进程一次生命周期正好去重一轮）。"""
    global _DATA_QUALITY_SUPPRESSED
    _DATA_QUALITY_WARNED.clear()
    _DATA_QUALITY_SUPPRESSED = 0


def _sanitize_hourly_arrays(snap: dict) -> dict:
    """把逐小时数组统一规整为 有限浮点 | None（第四轮 P1-6 纵深防御）。

    逐小时数组此前**没有任何归一口径**（_finite_or_none 只用于日产品块）：
    一个商业 API 快照里的一条脏值（字符串/哨兵/NaN）会在 temp_metrics 的
    np.asarray(..., dtype=float) 处炸掉整份报告——所有源、所有站、所有指标。
    每份快照只在加载时清洗一次（值合法时零拷贝原样返回，热路径无损）。
    实现与"落盘即干净"的写入口同源（snapshot_meta.sanitize_hourly_arrays），
    读侧只在历史存档（闸门上线前）上还会实际干活。
    """
    out, n_dirty = sanitize_hourly_arrays(snap)
    if n_dirty:
        models = sorted(snap.get("data") or {})
        _warn_data_quality(
            f"sanitize|{snap.get('station_id')}|{','.join(models)}|{snap.get('issue_iso')}",
            "快照逐小时数组含非法值（非数值/inf/NaN/非物理哨兵），已按缺测清洗:"
            " station=%s models=%s issue=%s（%d 个值）",
            snap.get("station_id"), models, snap.get("issue_iso"), n_dirty)
    return out


# 值 = (原始快照对象, 缓存结论)。只按 id() 记忆时，上一轮 collect 结束后对象
# 释放、本轮新建的 dict 可能落在同一地址上，读到一份**已失效**的清洗结论。缓存
# 持有原对象，地址就不会被复用；再核对一次身份，连"手动预置缓存"的误命中也挡住。
_SNAP_SANITIZE_CACHE: dict[int, tuple[dict, dict | bool]] = {}
_SNAP_MISSING = object()


def _snaps_for(sid: str, model: str, snapshots: dict | None,
               require_complete: bool = True,
               stats: dict | None = None) -> list[dict]:
    """取该 (站, 源) 的快照列表，并按完整性、结构与数值口径门槛过滤。

    清洗结果按快照对象的身份记忆：`collect` 的两条轨道（逐小时、按天）各调
    一次本函数，同一份快照因此被结构校验与数值清洗**两遍**——实测 14,486 次
    调用、5.3 s，其中一半是纯重复劳动。两条轨道读的是同一批存档，过滤结论
    必然相同，重复计算不产生任何信息。

    为什么用 ``id()`` 而不是内容哈希：给快照做内容键（序列化）比清洗它本身
    还贵；而 ``collect`` 全程持有这批对象的强引用，``id()`` 在此期间不会被
    复用——CPython 只在对象释放后才复用地址，释放必然在本缓存失效之后。缓存
    的生命周期与单次 ``collect`` 严格对齐（入口清空），绝不跨调用残留。
    """
    snaps = (snapshots[(sid, model)] if snapshots is not None
             and (sid, model) in snapshots
             else list_forecast_snapshots(sid, model))
    ok: list[dict] = []
    cache = _SNAP_SANITIZE_CACHE
    for s in snaps:
        # 用 dict.get 的一次哨兵对象判"未缓存"，而不是两次 get：后者在 12,285 次
        # 调用上多一次哈希查找；语义相同（缓存值可能是 False）。
        hit = cache.get(id(s), _SNAP_MISSING)
        cached = (hit[1] if hit is not _SNAP_MISSING and hit[0] is s
                  else _SNAP_MISSING)
        if cached is _SNAP_MISSING:
            if not _snapshot_struct_valid(s):
                cached = False
            elif s.get("meta_schema") == 2:
                # 2026-09 契约后的快照由 storage.save_forecast_snapshot 的落盘
                # 闸门统一清洗并盖 meta_schema=2；读侧再扫一遍全部数组是纯重复
                # 劳动（12k 份/窗口实测 5 s，占 collect 六成）。结构校验仍做；
                # 数值口径由写入口保证。历史存档（无 schema 或旧 schema）继续
                # 走全量清洗，绝不假设"没盖过章的数据是干净的"。
                cached = s
            else:
                cached = _sanitize_hourly_arrays(s)
            cache[id(s)] = (s, cached)
        if cached is False:
            if stats is not None:
                stats["n_malformed_snaps"] = stats.get("n_malformed_snaps", 0) + 1
                _warn_data_quality(
                    f"malformed|{sid}|{model}|{s.get('issue_iso')}",
                    "快照结构畸形，已跳过（不入任何指标）: station=%s model=%s issue=%s",
                    sid, model, s.get("issue_iso"))
            continue
        ok.append(cached if isinstance(cached, dict) else s)
    if not require_complete:
        return ok
    return [s for s in ok if snapshot_complete(s)]


def _integrity_summary_cached(snapshots: list[dict]) -> dict:
    """`integrity_summary` 的进程内缓存：同一批快照对象只重算一次哈希。

    读侧 `collect` 已经对每份快照做过结构校验与数值清洗；`integrity_summary` 又
    对同一批对象做 `canonical_bytes → sha256`（12k 份 / 12 天窗口实测 2.7 s）。
    两者都只依赖快照内容，且对象在本次报告构建期间不被改写。缓存键用 `id()`
    与对象身份绑定，并同时保存对象引用，避免 `id()` 被回收复用后误命中：只要
    缓存里还持有原对象，它的地址就不会被下一次分配复用。
    """
    global _INTEGRITY_CACHE
    key = tuple(id(s) for s in snapshots)
    refs = tuple(snapshots)
    hit = _INTEGRITY_CACHE.get(key)
    # 逐位核对对象身份：id() 元组相同只说明"地址序列相同"，不说明是同一批快照。
    # 缓存持有 refs 让原对象存活（地址不会被回收复用），身份核对再兜住人为预置的
    # 陈旧条目。Merkle 根是存档完整性的唯一凭据，绝不允许命中另一批数据的摘要。
    if (hit is not None and len(hit[0]) == len(refs)
            and all(a is b for a, b in zip(hit[0], refs))):
        return hit[1]
    out = integrity_summary(snapshots)
    # 只保留最近若干批，避免一次长跑进程里缓存无界增长；每批报告通常只调用一次。
    if len(_INTEGRITY_CACHE) >= 4:
        _INTEGRITY_CACHE.clear()
    _INTEGRITY_CACHE[key] = (refs, out)
    return out


# 持久化完整性摘要的 schema 号：哈希口径一变就加一，旧缓存自然失效。
_INTEGRITY_CACHE_SCHEMA = "integrity-v1"


def _integrity_summary_persistent(snapshots: list[dict]) -> dict:
    """报告路径的完整性摘要：**按文件清单指纹落盘缓存**，一次哈希算一遍就够。

    第一性原理：Merkle 根是"这批不可变快照"的函数，而快照是写入即冻结的证据。
    同一批文件在每天三次的报告里被反复做 `canonical_bytes + SHA-256`（19,720 份
    实测 4~6 s），得到的是**同一个字符串**——信息量为零，纯属把"可核验"误实现
    成"每轮重验"。

    正确做法与 `verify` 分工：
      * `report` 用文件清单指纹（路径 + 大小 + mtime_ns）查落盘摘要，命中即用；
      * `verify` 仍然逐份重算内容哈希并与清单对拍（那条路径一行未改）——
        审计强度不降，只是不再让每次都跑的报告替审计付钱。

    命中前再核对一次条数：指纹相同但模型集合被裁剪时（极端情形）宁可重算。
    """
    from .storage import (forecast_catalog_digest, load_json_cache,
                          save_json_cache)
    digest = forecast_catalog_digest()
    if digest is not None:
        key = f"{_INTEGRITY_CACHE_SCHEMA}-{digest}"
        cached = load_json_cache("integrity", key)
        if isinstance(cached, dict) and cached.get("n_snapshots") == len(snapshots):
            return cached
    out = _integrity_summary_cached(snapshots)
    if digest is not None:
        save_json_cache("integrity", f"{_INTEGRITY_CACHE_SCHEMA}-{digest}", out)
    return out


_INTEGRITY_CACHE: dict[tuple[int, ...], tuple[tuple[dict, ...], dict]] = {}


def _day_bucket(store: dict, day_key: str) -> dict:
    """按自然日取/建预报侧聚合桶（双侧非缺测小时集合的累计器）。

    定义为模块级而不是 collect 内层闭包：原实现把它写在 `for m in snap["data"]`
    循环体内，于是**每份快照的每个模型**都要重新创建一个函数对象。两者逐位等价
    （本函数不捕获任何循环变量），提出去只是不再重复构造。
    """
    return store.setdefault(day_key, {"max_temp": -math.inf, "min_temp": math.inf,
                                      "sum_rain": 0.0, "n_temp": 0, "n_rain": 0})


def _common_bucket(store: dict, day_key: str) -> dict:
    """按自然日取/建**共同样本**桶：n_temp/n_rain 为两侧共同有值的小时数；
    obs_* 是同一批小时上的观测聚合（与预报侧逐位同集合）。"""
    return store.setdefault(day_key, {
        "max_temp": -math.inf, "min_temp": math.inf,
        "sum_rain": 0.0, "n_temp": 0, "n_rain": 0,
        "obs_max_temp": -math.inf, "obs_min_temp": math.inf,
        "obs_sum_rain": 0.0})


def collect(station_ids: list[str], models: list[str], start_dt, end_dt,
            hourly_lead_days: int, daily_max_offset_days: int,
            daily_min_hours: int = 20,
            daily_source_fallback: bool = True, *,
            obs_maps: dict[str, dict] | None = None,
            snapshots: dict[tuple[str, str], list[dict]] | None = None,
            require_complete: bool = True,
            require_frozen: bool = True,
            stats: dict | None = None,
            lead_reference: str = "issue"
            ) -> tuple[list[dict], list[dict]]:
    """返回 (hourly_records, daily_records)。

    require_frozen：把"预报必须在实况之前封存"从自我声明升级为**机器强制**（审查
    P1-4）。有效时刻早于抓取时刻的样本，其"预报值"是在该时刻已经过去之后才取回
    来的——对纯数值模式产品风险低（输出不改），但对网页接口源（天机/伏羲/风乌
    恰是这类）API 完全可能回吐修订值或实况值，那正是本项目反复声明要防的"事后
    取数污染评估"。项目早已记录 ``fetched_at`` 却从不拿它做门槛，于是出现了
    "记录了证据但不使用证据"的缺口。

    判定与处置纪律（与 complete 门槛同哲学，绝不静默）：
      * 快照无 ``fetched_at_bj``（2026-09 契约上线前的历史存档）→ 无从判定，
        按"已封存"处理，绝不因为老存档缺字段就凭空抹掉历史样本；
      * 有效时刻 < 抓取时刻 → 判**未封存**；require_frozen 为真时排除入样，
        并计入 stats 供报告披露；为假时全部入样（口径对照/回归用）；
      * stats 为 dict 时填入每源的封存滞后中位数（小时）与被排除条数——"这家
        的预报平均滞后多久才封存"从此是一个可见的列，而不是藏在日志里。

    daily_source_fallback：允许用快照自带的逐日预报块为按天评估补位（默认开）。
    关掉后按天轨道与补位前完全一致，用于口径对照/回归。

    require_complete：排除契约标了 complete=false 的残缺快照（P0-6/6.4）。残缺快照
    的"实际时效/完整性"藏在日志里、外壳看起来却是正常的，让它们进榜等于把"这家
    少抓了一半分片"混进"这家预报得准不准"。旧存档无该字段 → 按完整处理。

    obs_maps / snapshots：调用方预加载的观测与快照缓存（build_report 做一次
    IO 全量预载后传入，避免同一批文件被下游各节重复读 4 遍）；缺省时自行加载
    （保持独立调用 collect 的兼容性）。
    """
    # 观测月聚合
    obs_daily: dict[str, dict[str, dict]] = defaultdict(dict)
    hourly_records: list[dict] = []
    # 清洗缓存的生命周期 = 本次 collect：入口清空，退出后不留任何跨调用状态。
    # 不清空会让上一轮残留的 id() 撞上本轮复用到的地址，读到一份**已失效**的快照。
    _SNAP_SANITIZE_CACHE.clear()
    clear_minute_index()
    # 时间轴判定缓存同理：按 id(times) 记忆，必须与本次 collect 同生命周期，
    # 否则上一轮释放后的地址被复用，会读到一条**已失效**的"这条轴是排好序的"。
    clear_axis_cache()
    # 沿袭规范化（防直接调用方）：build_report 已规范化，这里再折叠一次保证
    # 旧 id + 接替 id 并存时同一系列绝不被两条 id 重复入样
    models = canonical_models(models)
    max_lead = hourly_lead_days * 24
    for sid in station_ids:
        obs_map = obs_maps[sid] if obs_maps is not None and sid in obs_maps \
            else load_obs(sid)
        obs_get = obs_map.get
        append_hr = hourly_records.append
        # 逐小时配对
        # 时间轴剪枝（2026-10 性能轮）：窗口过滤与封存门槛都只依赖"时间先后"，而
        # 存档时间轴是分钟分辨率的定长 ISO 且升序（实测 212 万点全部 16 字符），
        # 于是这两段逐点比较可以各用一次二分定界，把 datetime 解析与减法从内层
        # 循环里整体拿掉。定界规则见 timeutil.lower_split / upper_split /
        # unfrozen_split：与逐点 datetime 比较**逐位等价**（含"抓取时刻带秒、
        # 正好落在某个有效时刻那一分钟"的边界情形，实测 134 例）。
        for model in models:
            for snap in _snaps_for(sid, model, snapshots, require_complete, stats):
                issue = parse_iso(snap["issue_iso"])
                issue_iso_s = snap["issue_iso"]
                # 起报时刻的分钟序号；None = 起报串不是分钟分辨率 → 本快照整体
                # 回退 datetime 路径（口径不变，只是不再走整数快路径）
                issue_im = minute_index(issue_iso_s)
                issue_day_s = issue_iso_s[:10]
                # 起报日的分钟序号（天桶的整数快路径）：每快照一次，绝不进内层循环
                issue_day_im = (issue_im // 1440) if issue_im is not None else None
                times = snap["hourly_time"]
                n_lo = lower_split(times, start_dt)
                n_hi = upper_split(times, end_dt)
                # 封存判定的基准时刻：一次定界 + 一次解析，绝不进内层循环
                frozen_lo, fetched_dt = unfrozen_split(times, snap.get("fetched_at_bj"))
                # skill-v17：统一信息基准时刻 t_base（阶段 1 口径，逐快照一次）
                fetched_s = snap.get("fetched_at_bj")
                if fetched_s and fetched_dt is not None:
                    t_base_s = _iso_t(compute_t_base(
                        issue, fetched_dt, snap.get("issue_source"), lead_reference))
                else:
                    t_base_s = issue_iso_s
                    if stats is not None and not fetched_s:
                        stats["missing_fetched_at_count"] = (
                            stats.get("missing_fetched_at_count", 0) + 1)
                if issue_im is not None:
                    # ---- 逐小时常数表（2026-11 性能轮）：每快照一次，全部模型键复用 ----
                    # obs 查找 / minute_index / lead / 天桶 / 封存滞后只依赖
                    # (快照, 小时下标)，与模型无关；此前它们在 `for m in snap["data"]`
                    # 的内层逐模型重算——open-meteo 一份快照挂 14 个模型键，同一
                    # 小时的这些常数被重复算 14 遍。表项 (i, tstr, rec, lead,
                    # days_off, unfrozen_lag) 按**原判定顺序**预求值：rec → lead
                    # → 封存 → 天桶；unfrozen_lag 非 None 表示该小时未封存，
                    # `_note_unfrozen` 的逐 series 副作用仍在模型循环里发生
                    # （预计算阶段没有 series，绝不能在那里吞掉任何计数）。
                    hourly_pre: list[tuple] = []
                    pre_append = hourly_pre.append
                    for i in range(n_lo, n_hi):
                        tstr = times[i]
                        rec = obs_get(tstr)
                        if rec is None:
                            continue
                        im = minute_index(tstr)
                        if im is not None:
                            lead = (im - issue_im) // 60
                            if lead <= 0 or lead > max_lead:
                                continue
                            # ---- 封存时点门槛（审查 P1-4）----
                            # 有效时刻已经过去之后才抓回来的"预报值"不进任何榜：它可能
                            # 是修订值甚至实况值。无 fetched_at 的历史存档无从判定，
                            # 按已封存处理（新契约是纯增量，绝不凭空抹掉历史样本）。
                            if fetched_dt is not None and i < frozen_lo:
                                lag = (fetched_dt - parse_iso(tstr)).total_seconds() / 3600.0
                            else:
                                lag = None
                            # ---- 天桶按**日历时窗**对齐（对抗式审查 P0-3）----
                            # 旧口径用 (lead−1)//24+1 分桶：这是"起报后的第几个滚动 24h"，
                            # 与降水侧（有效日 − 起报日）不是同一个时间窗。现在温度也用
                            # "有效时刻所属自然日 − 起报自然日"：天桶 N 对温度与降水都指
                            # "起报日之后第 N 个自然日"，两维真正同窗。
                            #
                            # bucket=0（起报当日）是一条**哨兵**：它不进任何天桶榜，
                            # 但记录仍然保留，供"固定时效窗"诊断口径（scorecard 的
                            # 24h/72h 池、逐时效曲线）使用。
                            days_off = im // 1440 - issue_day_im
                        else:
                            # 该小时时刻串非分钟分辨率 → 本小时回退 datetime 路径
                            #（与原内层逐点路径同款；畸形串绝不当成 0 处理）
                            lead = int((parse_iso(tstr) - issue).total_seconds() // 3600)
                            if lead <= 0 or lead > max_lead:
                                continue
                            if fetched_dt is not None and i < frozen_lo:
                                lag = (fetched_dt - parse_iso(tstr)).total_seconds() / 3600.0
                            else:
                                lag = None
                            days_off = _days_between(issue_day_s, tstr[:10])
                        pre_append((i, tstr, rec, lead, days_off, lag))
                    for m in snap["data"]:
                        # 记录归属按沿袭表映射到接替 id：物理数据键不改（payload_sha256
                        # 锚定封存那一刻的字典），但系列身份以接替 id 计——旧 id 目录
                        # 归并进来的存档计入接替系列的样本（见 storage.FORECAST_MODEL_LINEAGE）
                        series = canonical_model(m)
                        entry = snap["data"][m]
                        arr_t = entry["temperature_2m"]
                        arr_p = entry["precipitation"]
                        lt = len(arr_t)
                        lp = len(arr_p)
                        for i, tstr, rec, lead, days_off, lag in hourly_pre:
                            if lag is not None:
                                _note_unfrozen(stats, series, lag,
                                               frozen_excluded=require_frozen)
                                if require_frozen:
                                    continue
                            if days_off < 0 or days_off > hourly_lead_days:
                                continue
                            # 数组越界按缺测处理（与按天聚合同防护）：畸形存档降级为
                            # 该点缺测，不拖垮整份报告
                            append_hr({
                                "station": sid, "model": series, "valid_iso": tstr,
                                "issue_iso": issue_iso_s,
                                "lead": lead, "bucket": days_off,
                                "t_base_iso": t_base_s,
                                "temp_obs": rec.get("temp"),
                                "temp_fcst": (arr_t[i] if i < lt else None),
                                "rain_obs": rec.get("rain"),
                                "rain_fcst": (arr_p[i] if i < lp else None),
                            })
                else:
                    # 起报串不是分钟分辨率 → 本快照整体回退 datetime 路径
                    # （口径不变，只是不再走整数快路径；实测时间轴全部 16 字符，
                    # 此分支按留存防护处理）
                    for m in snap["data"]:
                        series = canonical_model(m)
                        entry = snap["data"][m]
                        arr_t = entry["temperature_2m"]
                        arr_p = entry["precipitation"]
                        lt = len(arr_t)
                        lp = len(arr_p)
                        for i in range(n_lo, n_hi):
                            tstr = times[i]
                            rec = obs_get(tstr)
                            if rec is None:
                                continue
                            lead = int((parse_iso(tstr) - issue).total_seconds() // 3600)
                            if lead <= 0 or lead > max_lead:
                                continue
                            if fetched_dt is not None and i < frozen_lo:
                                _note_unfrozen(stats, series,
                                               (fetched_dt - parse_iso(tstr)).total_seconds() / 3600.0,
                                               frozen_excluded=require_frozen)
                                if require_frozen:
                                    continue
                            days_off = _days_between(issue_day_s, tstr[:10])
                            if days_off < 0 or days_off > hourly_lead_days:
                                continue
                            append_hr({
                                "station": sid, "model": series, "valid_iso": tstr,
                                "issue_iso": issue_iso_s,
                                "lead": lead, "bucket": days_off,
                                "t_base_iso": t_base_s,
                                "temp_obs": rec.get("temp"),
                                "temp_fcst": (arr_t[i] if i < lt else None),
                                "rain_obs": rec.get("rain"),
                                "rain_fcst": (arr_p[i] if i < lp else None),
                            })

    # 按天聚合
    daily_records: list[dict] = []
    start_day, end_day = start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")
    for sid in station_ids:
        obs_map = obs_maps[sid] if obs_maps is not None and sid in obs_maps \
            else load_obs(sid)
        # 逐小时段的同名绑定属于**那一轮** sid：按天段必须按本站重新绑定，
        # 否则会一路沿用最后一个站点的观测表（站序一变，样本就串站）
        obs_get = obs_map.get
        # 观测日聚合（n_temp/n_rain = 非缺测小时数，供覆盖门槛判定）
        od: dict[str, dict] = {}
        for tstr, rec in obs_map.items():
            day = tstr[:10]
            d = od.setdefault(day, {"max_temp": -math.inf, "min_temp": math.inf,
                                    "sum_rain": 0.0, "n_temp": 0, "n_rain": 0})
            if rec.get("temp") is not None:
                d["max_temp"] = max(d["max_temp"], rec["temp"])
                d["min_temp"] = min(d["min_temp"], rec["temp"])
                d["n_temp"] += 1
            if rec.get("rain") is not None:
                d["sum_rain"] += rec["rain"]
                d["n_rain"] += 1
        obs_daily[sid] = od

        for model in models:
            for snap in _snaps_for(sid, model, snapshots, require_complete, stats):
                issue = parse_iso(snap["issue_iso"])
                issue_day = issue.strftime("%Y-%m-%d")
                times = snap["hourly_time"]
                # 与逐小时循环对称：对 snap["data"] 逐模型展开、按模型重置聚合桶，
                # 不依赖"每份存档只含一个模型"的上游不变量（新源直存/合并存档不混算）
                # 封存门槛（第四轮 P1-1）：逐小时轨道剔掉的"实况已过去才抓回来"
                # 的小时，此前的按天轨道一条不少地折进了日最高/最低/累计——两条
                # 轨道于是不是同一批样本，且 seal_lag 披露对按天侧完全失明。现在
                # 与逐小时循环同门槛：统计双桶（fd=全部小时，fd_frozen=仅封存小时），
                # require_frozen 时用 fd_frozen 判覆盖与取值。
                # 窗口与未封存段各一次二分定界（与逐点 datetime 比较逐位等价，
                # 见 timeutil.lower_split / unfrozen_split）。定界只依赖时间轴，
                # 与模型无关，故放在 `for m` 之外，一份快照只算一次。
                d_lo = lower_split(times, start_dt)
                d_hi = upper_split(times, end_dt)
                d_frozen_lo, fetched_dt = unfrozen_split(times, snap.get("fetched_at_bj"))
                fetched_s_d = snap.get("fetched_at_bj")
                if fetched_s_d and fetched_dt is not None:
                    t_base_d_s = _iso_t(compute_t_base(
                        issue, fetched_dt, snap.get("issue_source"), lead_reference))
                else:
                    t_base_d_s = snap["issue_iso"]
                # 逐小时常数表（2026-11 性能轮）：day 切片 / 封存标记 / 观测值只依赖
                # (快照, 小时下标)，与模型无关，每快照求值一次供全部模型键复用
                #（表项 (day, unfrozen, ot, op, i)；一条小时都不许丢——预报-only
                # 小时也要更新 fd 桶，空日桶是覆盖披露的一部分）。
                daily_pre: list[tuple] = []
                for i in range(d_lo, d_hi):
                    tstr = times[i]
                    rec_o = obs_get(tstr)
                    daily_pre.append((tstr[:10],
                                      fetched_dt is not None and i < d_frozen_lo,
                                      rec_o.get("temp") if rec_o else None,
                                      rec_o.get("rain") if rec_o else None,
                                      i))
                for m in snap["data"]:
                    series = canonical_model(m)
                    arr_t = snap["data"][m]["temperature_2m"]
                    arr_p = snap["data"][m]["precipitation"]
                    lt = len(arr_t)
                    lp = len(arr_p)
                    fd: dict[str, dict] = {}
                    fd_frozen: dict[str, dict] = {}
                    # 共同小时集合上的双测聚合（预报侧与观测侧同一批小时）：按天
                    # 轨道此前的两侧聚合基于**各自**的非缺测小时集合——观测 24h
                    # 全在、预报缺的恰好是最热/最雨的 4 小时时，日累计与日极值
                    # 的"误差"里混进了纯缺测分量（预报侧缺测越多日累计越低、
                    # 日极值越极端），缺测被伪装成技巧/失误。逐小时轨道天然在
                    # "两侧同时非缺测"的配对样本上算，两条轨道的缺测哲学必须
                    # 一致：只有两侧同一小时都有值，该小时才进入按天聚合。
                    fc: dict[str, dict] = {}

                    # 按日缓存三只聚合桶（fd / fd_frozen / 共同桶）：时间轴升序，
                    # 同一天内 setdefault 是纯重复劳动；"仅在需要时建桶"的时机
                    # 与逐点版本逐位一致（fd_frozen 桶只在首个放行小时创建，
                    # 共同桶只在首个双测命中创建），下游的键集合不变。
                    cur_day = None
                    cur_allowed = None
                    d_cur: dict | None = None
                    df_cur: dict | None = None
                    c_cur: dict | None = None
                    for day, unfrozen, ot, op, i in daily_pre:
                        allowed = not (unfrozen and require_frozen)
                        if day != cur_day:
                            cur_day = day
                            d_cur = _day_bucket(fd, day)
                            df_cur = _day_bucket(fd_frozen, day) if allowed else None
                            cur_allowed = allowed
                            c_cur = None
                        elif allowed != cur_allowed:
                            # 封存门槛在日内翻转（未封存→封存，单调至多一次）
                            df_cur = _day_bucket(fd_frozen, day) if allowed else None
                            cur_allowed = allowed
                        if unfrozen and stats is not None:
                            # 按天侧单独计数（第四轮 P1-1）：与逐小时轨道的
                            # seal_lag 样本单位不同（天-小时 vs 小时记录），
                            # 混进同一个计数器会两头虚增
                            by_m = stats.setdefault("daily_unfrozen_hours_by_model", {})
                            by_m[series] = by_m.get(series, 0) + 1
                            stats["n_daily_unfrozen_hours"] = stats.get("n_daily_unfrozen_hours", 0) + 1
                        d = d_cur
                        df = df_cur
                        # 只取一次值、只做一次越界判定：旧写法 `has_t` 与聚合体
                        # 各取一次 arr_t[i]，并把 8 次内置 max/min 调用留在这条
                        # 270 万次 × 每模型的内层循环里。直接比较与 max/min 在
                        # NaN 上的行为一致（比较恒 False，保留原值），语义不变。
                        v = arr_t[i] if i < lt else None
                        p = arr_p[i] if i < lp else None
                        # 该小时是否进入共同集合：两侧都有值，且在封存门槛内
                        # （df is None ⟺ require_frozen 且该小时未封存）
                        common = df is not None
                        if common and v is not None and ot is not None:
                            if c_cur is None:
                                c_cur = _common_bucket(fc, day)
                            c = c_cur
                            if v > c["max_temp"]:
                                c["max_temp"] = v
                            if v < c["min_temp"]:
                                c["min_temp"] = v
                            if ot > c["obs_max_temp"]:
                                c["obs_max_temp"] = ot
                            if ot < c["obs_min_temp"]:
                                c["obs_min_temp"] = ot
                            c["n_temp"] += 1
                        if common and p is not None and op is not None:
                            if c_cur is None:
                                c_cur = _common_bucket(fc, day)
                            c = c_cur
                            c["sum_rain"] += p
                            c["obs_sum_rain"] += op
                            c["n_rain"] += 1
                        if v is not None:
                            if v > d["max_temp"]:
                                d["max_temp"] = v
                            if v < d["min_temp"]:
                                d["min_temp"] = v
                            d["n_temp"] += 1
                            if df is not None:
                                if v > df["max_temp"]:
                                    df["max_temp"] = v
                                if v < df["min_temp"]:
                                    df["min_temp"] = v
                                df["n_temp"] += 1
                        if p is not None:
                            d["sum_rain"] += p
                            d["n_rain"] += 1
                            if df is not None:
                                df["sum_rain"] += p
                                df["n_rain"] += 1
                    # 源自带的逐日预报块（可缺省）：与逐小时聚合按自然日合并成双轨
                    dblock = daily_block_of(snap, m) if daily_source_fallback else {}
                    fd_use = fd_frozen if require_frozen else fd
                    for day in sorted(set(fd_use) | set(dblock)):
                        if day not in obs_daily[sid]:
                            continue
                        # 日块按自然日判窗口（逐小时侧已按整点过滤过，两者语义一致）
                        if day < start_day or day > end_day:
                            continue
                        offset = (parse_iso(day + "T00:00") - parse_iso(issue_day + "T00:00")).days
                        if offset <= 0 or offset > daily_max_offset_days:
                            continue
                        oday = obs_daily[sid][day]
                        # ---- 预报侧双轨：逐小时聚合优先，覆盖不足才用源自带日产品 ----
                        # 逐小时聚合路径在**两侧共同有值的小时集合**上取值（含观测
                        # 侧），门槛是共同小时数——两侧口径逐位一致，缺测小时对两侧
                        # 同时消失；日产品路径无小时集可对齐（日产品覆盖 00–24），
                        # 观测侧退回全天聚合（≥daily_min_hours 门槛），其固有的
                        # ~1h 窗口边界差异沿用既有披露，不修正、不隐藏。
                        cday = fc.get(day)
                        # 日产品补位也必须遵守**封存时点门槛**，但不能用"日窗口
                        # 起点早于抓取时刻"一刀切：当天 20 个已封存小时聚合出的
                        # 日预报是合法的（覆盖门槛已按封存小时计），把它整日丢掉
                        # 会凭空抹掉真实样本。
                        #
                        # 正确规则：日产品块本身没有"封存"概念（它覆盖 00–24，
                        # 抓取在日内时天然含已发生小时），因此**只在逐小时路径
                        # 没有任何已封存小时可评时**（cday 为空）才使用日产品；
                        # 且日产品必须用它所属起报的抓取时刻判断——若整日窗口
                        # 都早于抓取（前一天的产品），该日产品是事后回填，不能
                        # 用来补位。当天已开始但仍有已封存小时的日子由逐小时
                        # 聚合优先，日产品不参与。
                        h_temp_ok = bool(cday and cday["n_temp"] >= daily_min_hours
                                         and cday["max_temp"] > -math.inf
                                         and cday["min_temp"] < math.inf)
                        h_rain_ok = bool(cday and cday["n_rain"] >= max(daily_min_hours, 1))
                        db = dblock.get(day) or {}
                        o_temp_fd = (oday["max_temp"] if oday["n_temp"] >= daily_min_hours
                                     and oday["max_temp"] > -math.inf else None)
                        o_min_fd = (oday["min_temp"] if oday["n_temp"] >= daily_min_hours
                                    and oday["min_temp"] < math.inf else None)
                        o_rain_fd = (oday["sum_rain"]
                                     if oday["n_rain"] >= max(daily_min_hours, 1) else None)
                        # 日产品只有在"该日 00:00 不早于抓取时刻"时才算封存后
                        # 可见的预报；抓取在日内时，当天日产品含抓取前已发生
                        # 的小时，不能补位（此时若 cday 无有效覆盖，就让该日缺测）。
                        daily_product_frozen = True
                        if require_frozen and fetched_dt is not None:
                            day_start = parse_iso(f"{day}T00:00")
                            daily_product_frozen = bool(
                                day_start is not None and day_start >= fetched_dt)
                        if h_temp_ok:
                            f_temp, f_min, temp_src = cday["max_temp"], cday["min_temp"], "hourly"
                            o_temp, o_min = cday["obs_max_temp"], cday["obs_min_temp"]
                        elif daily_product_frozen:
                            f_temp, f_min = db.get("temp_max"), db.get("temp_min")
                            temp_src = "daily" if (f_temp is not None or f_min is not None) else None
                            o_temp, o_min = o_temp_fd, o_min_fd
                        else:
                            f_temp = f_min = None
                            temp_src = None
                            o_temp, o_min = o_temp_fd, o_min_fd
                        if h_rain_ok:
                            f_rain, rain_src = cday["sum_rain"], "hourly"
                            o_rain = cday["obs_sum_rain"]
                        elif daily_product_frozen:
                            f_rain = db.get("precipitation")
                            rain_src = "daily" if f_rain is not None else None
                            o_rain = o_rain_fd
                        else:
                            f_rain = None
                            rain_src = None
                            o_rain = o_rain_fd
                        if o_temp is None and o_min is None and o_rain is None \
                                and f_temp is None and f_min is None and f_rain is None:
                            continue  # 该天无任何可用日聚合，不入样
                        # 观测侧有值、但预报侧因封存/缺测全空的记录**保留**：
                        # 它们参与覆盖与缺测披露，但不能进入任何指标（下游按
                        # 两侧成对判定，f_* 全空自然被跳过）。
                        day_start_dt = parse_iso(f"{day}T00:00")
                        daily_sealed = bool(
                            fetched_dt is None or day_start_dt >= fetched_dt)
                        daily_records.append({
                            "station": sid, "model": series, "valid_day": day, "offset": offset,
                            "issue_iso": snap["issue_iso"],
                            "t_base_iso": t_base_d_s,
                            "daily_sealed": daily_sealed,
                            "temp_max_obs": o_temp, "temp_max_fcst": f_temp,
                            "temp_min_obs": o_min, "temp_min_fcst": f_min,
                            "rain_obs": o_rain, "rain_fcst": f_rain,
                            # 来源留档（"hourly"=逐小时聚合 / "daily"=源自带日产品 /
                            # None=该要素无值）—— 补位绝不静默，报告按此披露构成
                            "temp_src": temp_src, "rain_src": rain_src,
                        })
    return hourly_records, daily_records


def daily_source_mix(models: list[str], daily: list[dict]) -> dict[str, dict[str, dict]]:
    """统计按天样本的来源构成：逐小时聚合 vs 源自带日产品（分温度/降水、分日偏移）。

    跨源横向比较按天指标时，"这条样本是逐小时聚合出来的，还是源自己的日产品"
    是口径差异——同一日偏移桶内可能两种来源混在一家或多家身上。这份统计让差异
    可见（报告披露），而不是让读者把口径不同的数字当成同难度对比。

    计数与指标同源：只统计**真正配成对**的样本（观测侧与预报侧同时有值）。
    否则"观测缺测被门槛剔除"的记录也会被算成一条日产品样本，披露出来的构成
    与桶里实际的 n 对不上——披露必须与被披露的东西一一对齐。
    """
    counts: dict[str, dict[str, dict[str, int]]] = {m: {} for m in models}
    for r in daily:
        m = r.get("model")
        if m not in counts:
            continue
        paired = {
            "temp": ((r.get("temp_max_obs") is not None and r.get("temp_max_fcst") is not None)
                     or (r.get("temp_min_obs") is not None and r.get("temp_min_fcst") is not None)),
            "rain": (r.get("rain_obs") is not None and r.get("rain_fcst") is not None),
        }
        for key, field in (("temp", "temp_src"), ("rain", "rain_src")):
            src = r.get(field)
            if not paired[key] or src not in ("hourly", "daily"):
                continue
            slot = counts[m].setdefault(f"{r['offset']}d", {})
            cell = slot.setdefault(key, {"hourly": 0, "daily": 0})
            cell[src] += 1
    # 空桶不输出：报告里"没有样本"就是没有，不必给一个全 0 的结构让人费解
    return {m: slots for m, slots in counts.items() if slots}


def _daily_api_share_v17(models: list[str], daily: list[dict]) -> dict[str, float | None]:
    """skill-v17 诊断：日轨配对样本中源自带日产品补位的比例（按要素计数）。"""
    num = {m: 0 for m in models}
    den = {m: 0 for m in models}
    for r in daily:
        m = r.get("model")
        if m not in den:
            continue
        for ok_keys, src_key in (
                (("temp_max_obs", "temp_max_fcst"), "temp_src"),
                (("temp_min_obs", "temp_min_fcst"), "temp_src"),
                (("rain_obs", "rain_fcst"), "rain_src")):
            if r.get(ok_keys[0]) is not None and r.get(ok_keys[1]) is not None:
                den[m] += 1
                if r.get(src_key) == "daily":
                    num[m] += 1
    return {m: (round(num[m] / den[m], 4) if den[m] > 0 else None) for m in models}


def daily_source_mix_summary(mix: dict) -> dict:
    """daily_source_mix 的窗口级汇总：报告页"日轨的样本从哪来"披露直接引用。

    逐格明细（分模型分日偏移）在 daily_source_mix；跨源叙述与逐源表格要的是一个
    窗口级口径：**逐小时聚合是默认路径，原生日产品是当日逐小时覆盖不足时的
    罕见回退**——不是"某源有没有原生日产品"这个按快照存在性清点的口径
    （score_review_proposal P5：实际 ~92% 的格走逐小时聚合）。措辞纪律：按
    "补位是回退"叙述，绝不写成"各家有/没有原生日产品"的能力分组。

    计数与逐格明细同源：只统计真正配成对的样本（观测与预报同时有值），所以
    这里的总数与被分数算过的样本一一对应，披露不会多报一格。
    """
    n_hourly = n_daily = 0
    by_model: dict[str, dict] = {}
    for m, slots in mix.items():
        h = d = 0
        for slot in slots.values():
            for cell in (slot.get("temp") or {}, slot.get("rain") or {}):
                h += cell.get("hourly", 0)
                d += cell.get("daily", 0)
        if h or d:
            n_hourly += h
            n_daily += d
            total = h + d
            by_model[m] = {"hourly": h, "daily": d, "total": total,
                           "daily_pct": round(100.0 * d / total, 1)}
    n_total = n_hourly + n_daily
    return {
        "n_total": n_total, "n_hourly": n_hourly, "n_daily": n_daily,
        "daily_share_pct": round(100.0 * n_daily / n_total, 1) if n_total else None,
        "by_model": by_model,
    }


# ----------------------------------------------------------------- 指标计算
# 温度标量六项与降水连续三项的计算后端。numpy = 快速路径（与 cyeva 逐位同值，
# 由 scripts/parity_temp.py 与 tests/test_evaluate.py 的对拍用例锁定）；
# cyeva = 权威原路（保留为对拍参照与兜底）。
DEFAULT_METRIC_BACKEND = "numpy"


def _cyv_round4(v: float) -> float:
    """cyeva ``result_round_digit(4)`` 的位级等价：结果先 ``round(v, 4)``。

    装饰器里的 ``if result:`` 分支无需复刻——``round(0.0, 4) == 0.0``（等价），
    ``round(nan, 4)`` 仍是 nan、``round(inf, 4)`` 仍是 inf（nan/inf 均为 truthy，
    同样被 round）。终端的 ``_r``（round3、nan/inf → None）由调用方施加，
    与 cyeva 路径完全一致。
    """
    return round(v, 4)


def _temp_core_cyeva_equiv(obs_vals, fcst_vals, limits):
    """温度标量六项 + ±N°C 准确率的 numpy 实现，与 cyeva 调用**逐位同值**。

    对齐的不是数学公式，而是 cyeva 包在公式外面的四层壳（对照
    cyeva/core/base.py 的装饰器栈与 cyeva/core/statistic.py 的实现）：

      * 无参调用（``tc.calc_rmse()``）时 ``@source_round_digit()`` 对 self 对象
        ``np.round`` 抛 TypeError 走 passthrough——**输入不做任何舍入**；
      * ``@drop_nan``：掩膜 = ``x != x`` 语义——**只剔 NaN、保留 inf**（改用
        isfinite 会在含 inf 的样本上落到不同的样本集合）；
      * 公式本体：rmse/chi2/rss 同源——``d = o−f``、``ss = Σd²``，
        rss = round4(ss)、chi2 = round4(ss/n)、rmse = round4(√(ss/n))；
        mbe = round4(Σ(f−o)/n)（注意减法方向与 cyeva 一致）、
        mae = round4(Σ|d|/n)、acc_lim = round4(count(|d|≤lim)/n×100)；
        ``d**2`` 与 ``d*d`` 逐位相同（numpy 对整数 2 次幂走同一乘法）；
      * ``@result_round_digit(4)``：见 `_cyv_round4`。

    返回 (rmse, mae, mbe, rss, chi2, {lim: acc})，均为"round4 后、_r 前"的值；
    样本剔空（全 NaN）时 cyeva 走 ZeroDivisionError → NaN → _r → None，
    这里直接返回 None。
    """
    o = np.asarray(obs_vals, dtype=float)
    f = np.asarray(fcst_vals, dtype=float)
    if o.size != f.size:
        # 与 cyeva @assert_length 同语义：长度不等是调用方契约错误，绝不静默
        raise ValueError(
            f"observation/forecast length mismatch: {o.size} vs {f.size}")
    m = ~(np.isnan(o) | np.isnan(f))
    om = o[m]
    fm = f[m]
    nv = int(om.size)
    if nv == 0:
        return None, None, None, None, None, {lim: None for lim in limits}
    d = om - fm
    d2 = d * d
    ss = float(np.sum(d2))
    rss = _cyv_round4(ss)
    chi2 = _cyv_round4(ss / nv)
    rmse = _cyv_round4(math.sqrt(ss / nv))
    mae = _cyv_round4(float(np.sum(np.abs(d))) / nv)
    mbe = _cyv_round4(float(np.sum(fm - om)) / nv)
    ad = np.abs(d)
    accs = {lim: _cyv_round4(int((ad <= lim).sum()) / nv * 100.0)
            for lim in limits}
    return rmse, mae, mbe, rss, chi2, accs


def temp_metrics(obs_vals, fcst_vals, limits, min_sample, *,
                 n_eff: int | None = None,
                 groups: list | None = None,
                 backend: str | None = None) -> dict:
    """温度全套指标（cyeva TemperatureComparison 全量）。

    n_eff：有效样本量（考虑误差自相关，见 stats.effective_n）。n 或 n_eff 低于
    min_sample 视为样本不足——名义 n 达标但 n_eff 不达标同样不出结论（P1-2）。
    groups：按站分组的 [(obs, fcst), ...]（P1-3）。相关系数 r 与回归斜率在
    各站内部计算（站内样本 ≥ `min_group_n` 才参与；缺省 30，**日轨须传 5**——
    7 天块内每站最多 7 个日样本，沿用 30 会让站内合并恒不触发），r 按 Fisher-z
    加权合并、斜率按样本量加权合并——跨站池化的 r 混入"复现站间气候差异"这一
    容易得多的任务，不是对"站内起伏同步程度"的度量。池化口径保留在
    r_pooled/slope_pooled/intercept_pooled/pvalue_pooled 并列披露；
    截距与 P 值沿用 cyeva ``calc_linregress_args`` 的池化样本口径。

    backend：标量六项与 ±N°C 准确率走哪条实现（默认 numpy 快速路径，见
    `DEFAULT_METRIC_BACKEND`）。两条路径逐位同值，由 scripts/parity_temp.py
    在冻结窗口全部真实格子上按 float.hex() 对拍锁定；切换它不改变任何对外数字。
    """
    obs = np.asarray(obs_vals, dtype=float)
    fcst = np.asarray(fcst_vals, dtype=float)
    n = _valid_n(obs, fcst)
    out = {"n": n, "n_eff": n_eff,
           "rmse": None, "mae": None, "mbe": None, "rss": None,
           "chi2": None, "r": None, "slope": None,
           "intercept": None, "pvalue": None,
           "r_pooled": None, "slope_pooled": None,
           "intercept_pooled": None, "pvalue_pooled": None,
           "mbe_bdisp": None,
           **{f"acc{lim}": None for lim in limits}}
    if n < min_sample or n == 0 or (n_eff is not None and n_eff < min_sample):
        return out
    if str(backend or DEFAULT_METRIC_BACKEND).lower() != "cyeva":
        rmse, mae, mbe, rss, chi2, accs = _temp_core_cyeva_equiv(obs, fcst, limits)
    else:
        tc = TemperatureComparison(obs, fcst, unit="degC")
        rmse, mae, mbe, rss, chi2 = (tc.calc_rmse(), tc.calc_mae(),
                                     tc.calc_mbe(), tc.calc_rss(),
                                     tc.calc_chi_square())
        accs = {lim: tc.calc_diff_accuracy_ratio(limit=lim) for lim in limits}
    out["rmse"] = _r(rmse)
    out["mae"] = _r(mae)
    out["mbe"] = _r(mbe)
    out["rss"] = _r(rss)
    out["chi2"] = _r(chi2)
    for lim in limits:
        out[f"acc{lim}"] = _r(accs[lim])
    # 回归四参数：cyeva calc_linregress_args 返回 slope/intercept/r/pvalue。
    # 用与权威包同一个 scipy 内核，backed 两路同值；池化口径原样披露，站内
    # 合并只覆盖 r/slope（Fisher-z / 样本量加权），截距和 P 值仍取池化样本。
    slope_p, intercept_p, r_p, pvalue_p = _stats.linregress_args_numpy(fcst, obs)
    out["r_pooled"] = r_p
    out["slope_pooled"] = slope_p
    out["intercept_pooled"] = intercept_p
    out["pvalue_pooled"] = pvalue_p
    out["intercept"] = intercept_p
    out["pvalue"] = pvalue_p
    r, slope = r_p, slope_p
    if groups and len(groups) >= 1:
        rs, ns, ss = [], [], []
        gn_all, ge_all = [], []
        for go, gf in groups:
            goa = np.asarray(go, dtype=float)
            gfa = np.asarray(gf, dtype=float)
            gn = _valid_n(goa, gfa)
            if gn < GROUP_MIN_N:
                continue
            rg, sg = r_slope_numpy(gfa, goa)
            rs.append(rg)
            ns.append(gn)
            ss.append(sg)
            # 站间一致性：逐站的 (样本量, 误差和) 是可加充分统计量，交给
            # between_station_mbe_sd 与 bootstrap 的聚合表走**同一个函数**
            gm = ~np.isnan(goa) & ~np.isnan(gfa)
            gn_all.append(float(gm.sum()))
            ge_all.append(float((gfa[gm] - goa[gm]).sum()))
        r_c = _stats.fisher_z_combine(rs, ns)
        s_c = _stats.weighted_mean_combine(ss, ns)
        r = r_c if r_c is not None else r_p
        slope = s_c if s_c is not None else slope_p
        if len(gn_all) >= _stats.MIN_STATIONS_BDISP:
            v = _stats.between_station_mbe_sd(np.asarray(gn_all), np.asarray(ge_all))
            v = float(np.asarray(v).reshape(()))
            if math.isfinite(v):
                out["mbe_bdisp"] = _r(v)
    out["r"] = r
    out["slope"] = slope
    return out


def temp_curve_metrics(obs_vals, fcst_vals, min_sample) -> dict:
    """1..72h 逐时效曲线专用轻量路径：只算页面消费的 rmse 与 ±2°C 准确率。

    曲线此前对每个 (模型, 时效) 跑一遍全量 cyeva（含 linregress/RSS/χ²），
    4,200 次调用里约 1,800 次只用到 2 个字段（P3-3）。numpy 快速路径与 cyeva
    全量路径同口径：剔 NaN 对、结果 round4（cyeva result_round_digit）、再过
    与全量路径相同的 _r（round3）终端舍入——报告里的数字不允许
    "曲线一套、表格一套"（一致性由测试锁定）。"""
    o = np.asarray(obs_vals, dtype=float)
    f = np.asarray(fcst_vals, dtype=float)
    n = _valid_n(o, f)
    if n < min_sample:
        return {"n": n, "rmse": None, "acc2": None}
    mm = temp_core_numpy(o, f)
    return {"n": n, "rmse": _r(mm.get("rmse")), "acc2": _r(mm.get("acc2"))}


# 分级指标的计算后端：numpy = 快速路径（与 cyeva 逐位同值，由
# scripts/parity_graded.py 与 tests/test_graded_parity.py 锁定）；cyeva = 权威
# 原路（保留为对拍参照与兜底）。可由 eval.graded_backend 覆盖。
DEFAULT_GRADED_BACKEND = "numpy"


def _threshold_counts(obs: np.ndarray, fcst: np.ndarray,
                      threshold: float) -> tuple[int, int, int, int]:
    """cyeva ``threshold_binarize`` + ``calc_binary_quadrant_values`` 的等价计数。
    口径逐条对齐 cyeva **实测行为**（不是读源码的推测——推测在这里错过两次，
    对拍才是对的拍板者；对拍脚本逐格锁定）：

      * 比较前先把两侧**舍入到 2 位小数**。这是本项目最反直觉的一处口径：
        ``PrecipitationComparison.calc_threshold_*`` 上的装饰器写作
        ``@source_round_digit()``（签名 ``source_round_digit(series_num=2,
        digit_num=1)``，那个 2 是"要舍入的前几个位置参数"），但真正生效的位数
        实测是 **2 位**（``Comparison.__init__`` 把数组过了一遍
        ``pd.DataFrame``，float 显示/比较落在 2 位上）。后果很实在：预报
        0.097、阈值 0.1 时原值判"无雨"、round2 判"有雨"——落在阈值下沿
        ±0.005 的样本会在两条路径上分裂，而这正是毛毛雨阈值（0.1mm）附近
        最常见的量级。
      * 掩膜用 ``drop_nan`` 的 ``x != x`` 语义——**只剔 NaN、保留 inf**。改用
        ``isfinite`` 会在含 inf 的样本上与 cyeva 落到不同的样本集合；
      * 舍入发生在剔 NaN 之前还是之后不影响结果（NaN 舍入后仍是 NaN），这里
        先舍入再掩膜；
      * ``calc_binary_quadrant_values`` 的四个计数是布尔数组的逐元素计数，
        与这里的 ``&``/``^&`` 形式恒等。

    返回 (hits, misses, false_alarms, correct_rejects)，与 cyeva 同序同义。
    """
    o = np.round(np.asarray(obs, dtype=float), 2)
    f = np.round(np.asarray(fcst, dtype=float), 2)
    m = ~(np.isnan(o) | np.isnan(f))
    ob = o[m] >= threshold
    fb = f[m] >= threshold
    hits = int((ob & fb).sum())
    misses = int((ob & ~fb).sum())
    false_alarms = int((~ob & fb).sum())
    correct_rejects = int((~ob & ~fb).sum())
    return hits, misses, false_alarms, correct_rejects


def _v9_precip_stats(obs_vals, fcst_vals, thresholds,
                     weights=None, ref_p=None, ref_mean=None) -> dict:
    """skill-v9 降水格的**可加充分统计量**：加权多阈值 proper 损失 + 雨量误差。

    - 有气候参照（`ref_p`/`ref_mean`，逐样本）时，模型损失与参照损失在
      **同一批参照可用样本**上计算：多阈值 Brier 用 `(p_ref−y)²`，雨量用
      `|mean_ref−O|`。这是 50 分锚点“打平起报时刻可用的降水气候态”的实现。
    - 没有参照时退回“永远报不下雨/0mm”的弱参照，并保留事件计数，供证据门。
    """
    o = np.round(np.asarray(obs_vals, dtype=float), 2)
    f = np.round(np.asarray(fcst_vals, dtype=float), 2)
    m = ~(np.isnan(o) | np.isnan(f))
    if ref_p is not None:
        for arr in ref_p:
            m &= np.isfinite(np.asarray(arr, dtype=float))
    if ref_mean is not None:
        m &= np.isfinite(np.asarray(ref_mean, dtype=float))
    ob, fb = o[m], f[m]
    n = int(ob.size)
    tws = (np.asarray(weights, dtype=float) if weights is not None
           else np.ones(len(thresholds), dtype=float))
    wsum = float(tws.sum()) if tws.size else 0.0
    occ_loss = occ_ref = 0.0
    # skill-v10：逐阈值的 2×2 计数必须**随块缓存落盘**。v9 只存聚合后的
    # occ_loss/occ_ref，而 occ_ref=(H+MI)/n 是"永远报晴"的误分类率、不是
    # 事件数 ⇒ 从它无法还原 (h, fa, mi)，v10 的有界效用 U=(h−fa)/(h+mi+fa)
    # 就无从计算（实测 11785 个格全部缺该字段，双跑直接跑出 0 个合格源）。
    # 这里只**新增**一个字段，不改 v9 的任何数值。
    occ_counts: dict[str, list[int]] = {}
    if n and wsum > 0:
        for k, thr in enumerate(thresholds):
            obb = ob >= float(thr)
            fbb = fb >= float(thr)
            h = int((obb & fbb).sum())
            fa = int((~obb & fbb).sum())
            mi = int((obb & ~fbb).sum())
            occ_counts[f"{float(thr):g}"] = [h, fa, mi, n - h - fa - mi]
            if ref_p is not None:
                p = np.asarray(ref_p[k], dtype=float)[m]
                mb = float(np.mean((fbb.astype(float) - obb.astype(float)) ** 2))
                rb = float(np.mean((p - obb.astype(float)) ** 2))
            else:
                mb = (fa + mi) / float(n)
                rb = (h + mi) / float(n)
            occ_loss += tws[k] * mb
            occ_ref += tws[k] * rb
        occ_loss /= wsum
        occ_ref /= wsum
    raw_o = np.asarray(obs_vals, dtype=float)
    raw_f = np.asarray(fcst_vals, dtype=float)
    valid = np.isfinite(raw_o) & np.isfinite(raw_f)
    if ref_mean is not None:
        valid &= np.isfinite(np.asarray(ref_mean, dtype=float))
    if valid.any():
        amt_loss = float(np.mean(np.abs(raw_f[valid] - raw_o[valid])))
        amt_ref = (float(np.mean(np.abs(
            np.asarray(ref_mean, dtype=float)[valid] - raw_o[valid])))
            if ref_mean is not None else float(np.mean(raw_o[valid])))
    else:
        amt_loss = amt_ref = 0.0
    return {
        "n": n,
        "occ_loss": round(float(occ_loss), 8),
        "occ_ref": round(float(occ_ref), 8),
        # 雨量分录（原值；只在双方都有效时求和，与列联表同一批样本）
        "sum_obs": round(float(raw_o[valid].sum()), 6),
        "sum_fcst": round(float(raw_f[valid].sum()), 6),
        "sum_ae": round(float(np.abs(raw_f[valid] - raw_o[valid]).sum()), 6),
        "amt_loss": round(float(amt_loss), 8),
        "amt_ref": round(float(amt_ref), 8),
        # 降水事件证据量：按观测分辨率下限（最低阈值，通常 0.1mm）计数，
        # 废除 1mm 硬门后不再把 0.1–1mm 的降水时次排除在证据之外。
        "events": int((raw_o[valid] >= float(thresholds[0])).sum()),
        # skill-v10：逐档 2×2 计数（h, fa, mi, cn）。**新增字段**，不影响 v9。
        "occ": occ_counts,
        "ref_kind": ("climatology" if ref_p is not None else "always_dry"),
    }


def _cyv_div(num: float, den: float, pct: bool = False) -> float:
    """一个二分类指标值，口径逐位对齐 cyeva 的三层语义。

    对齐的不是数学公式（那是显然的），而是 cyeva 包在公式外面的三层壳——
    少对齐任何一层都会在某个样本上分裂出不同的末位：

      * ``fix_zero_division``：分母为 0 → **NaN**，不是 numpy 的 inf。下游
        ``_r`` 把 NaN 折成 None；而 numpy 的 0/0 给出 inf 并伴随 RuntimeWarning，
        那是另一条数值语义，绝不能混进来。
      * ``result_round_digit(4)``：结果先 ``round(v, 4)``，且 ``if result:``
        让 0.0 原样返回（``round(0.0, 4) == 0.0``，等价）；NaN 是 truthy，同样
        被 round（``round(nan, 4)`` 仍是 nan）。
      * 百分号：acc/pod/far/miss/farate 乘 100，ts/ets/bias 不乘。

    末端的 ``_r``（round3）由调用方施加，与 cyeva 路径完全一致。
    """
    if not den:
        return float("nan")
    v = float(num) / float(den)
    if pct:
        v *= 100.0
    return round(v, 4)


def precip_metrics(obs_vals, fcst_vals, threshold, min_sample,
                   kind: str | None = None, graded_levs: tuple = (),
                   n_eff: int | None = None,
                   graded_backend: str | None = None,
                   backend: str | None = None,
                   error_limits: tuple | None = None) -> dict:
    """降水全套指标：晴雨二分类 8 项 + 连续量 3 项（+ 可选分级每级 7 项）。

    二分类 8 项 = cyeva ``gather_all_indicators`` 的晴雨 6 项（准确率、命中、
    漏报、空报、TS、BIAS）＋同族的空报频率与 ETS。

    kind/graded_levs：传 "1h"+("1".."5") 算逐小时雨强区间分级，
    传 "24h"+("+1".."+6") 算按天累计分级；不传则只算晴雨与连续量。

    graded_backend：分级指标走哪条实现（默认 numpy 快速路径，见
    `weather_eval.graded` 的模块 docstring）。两条路径的输出由对拍脚本逐格锁死，
    切换它**不改变任何对外数字**。

    backend：连续量 rmse/mae/mbe 走哪条实现（默认 numpy 快速路径，见
    `DEFAULT_METRIC_BACKEND`；晴雨二分类与分级不受它控制——它们各有自己
    的后端开关与对拍锁定）。

    error_limits：降水量误差准确率容差（mm）；每档输出 `accerr_<上限>` =
    |预报−实况| ≤ 上限 的样本占比（cyeva calc_diff_accuracy_ratio 同口径）。
    只披露不进评分；None 时沿用配置 `rain_error_accuracy_limits_mm` 缺省。
    """
    obs = np.asarray(obs_vals, dtype=float)
    fcst = np.asarray(fcst_vals, dtype=float)
    n = _valid_n(obs, fcst)
    err_limits = (tuple(error_limits) if error_limits is not None
                  else tuple(DEFAULT_EVAL["rain_error_accuracy_limits_mm"]))
    err_keys = {lim: f"accerr_{str(lim).replace('.', 'p')}" for lim in err_limits}
    out = {"n": n, "n_eff": n_eff,
           "acc": None, "pod": None, "far": None, "farate": None,
           "miss": None, "ts": None, "ets": None, "bias": None,
           "rmse": None, "mae": None, "mbe": None,
           **{key: None for key in err_keys.values()}}
    if graded_levs:
        out["graded"] = {lev: None for lev in graded_levs}
    if n < min_sample or n == 0 or (n_eff is not None and n_eff < min_sample):
        return out
    # ---- 晴雨二分类 8 项：一次列联计数，8 个指标全部由它导出 ----
    # 为什么不再逐项调 cyeva：每个 calc_threshold_* 都会把整条序列重新二值化
    # 一遍，再用 `collections.Counter` 逐元素数一遍列联表——6 项指标 = 6 次全
    # 序列扫描 + 24 个 Counter（实测 27,500 次 _count_elements、7.8 s）。而它们
    # 的数学全部是**同一张 2×2 表**的四个计数的有理函数：数一次表，8 个指标
    # 就是 8 次标量除法。
    # 口径由 `_threshold_counts` / `_cyv_div` 逐条锁死（round2 二值化、NaN
    # 掩膜、除零→NaN、结果先 round4 再 round3），同值性由
    # `test_precip_fast_path_matches_cyeva` 逐格对拍锁定。
    # 连续量 3 项（rmse/mae/mbe）走 `_temp_core_cyeva_equiv` 的 numpy 等价
    # 实现（与温度标量同一套 cyeva 壳，逐位同值；cyeva 原路经 backend 开关
    # 保留为对拍参照）。
    hits, misses, false_alarms, correct_rejects = _threshold_counts(
        obs, fcst, threshold)
    total = hits + misses + false_alarms + correct_rejects
    out["acc"] = _r(_cyv_div(hits + correct_rejects, total, pct=True))
    out["pod"] = _r(_cyv_div(hits, hits + misses, pct=True))
    out["far"] = _r(_cyv_div(false_alarms, hits + false_alarms, pct=True))
    out["miss"] = _r(_cyv_div(misses, hits + misses, pct=True))
    out["ts"] = _r(_cyv_div(hits, hits + false_alarms + misses))
    out["bias"] = _r(_cyv_div(hits + false_alarms, hits + misses))
    # ETS / 空报频率走**另一套**二值化：原值比较，不做 round2。
    # 这不是笔误——cyeva 的 `calc_ets`/`calc_false_alarm_rate` 是被本项目直接
    # 导入调用的裸函数，头上没有 `@source_round_digit()`，而 `calc_threshold_*`
    # 有。于是同一个样本上 ETS 与上面 6 项看到的"有雨"判定可以差一个边界值
    # （实测：0.097 vs 阈值 0.1）。旧代码就是这么写的（手工二值化 + 裸函数），
    # 对拍脚本逐格确认，这里必须原样保留——改齐反而会改掉榜上的数字。
    m = ~np.isnan(obs) & ~np.isnan(fcst)
    ob = obs[m] >= threshold
    fb = fcst[m] >= threshold
    out["ets"] = _r(_stat_ets(ob, fb))
    out["farate"] = _r(_stat_farate(ob, fb))
    # 连续量 3 项与温度标量同一套 cyeva 壳（Comparison 基类的同一组装饰器：
    # 无参调用输入不舍入、drop_nan 只剔 NaN、round4），故共用同一条 numpy
    # 等价实现——语义只有一份，两条路不会各自漂移。cyeva 原路保留为对拍参照。
    pc: PrecipitationComparison | None = None
    if str(backend or DEFAULT_METRIC_BACKEND).lower() != "cyeva":
        rmse, mae, mbe, _rss, _chi2, _accs = _temp_core_cyeva_equiv(obs, fcst, ())
    else:
        pc = PrecipitationComparison(obs, fcst, unit="mm")
        rmse, mae, mbe = pc.calc_rmse(), pc.calc_mae(), pc.calc_mbe()
    out["rmse"] = _r(rmse)
    out["mae"] = _r(mae)
    out["mbe"] = _r(mbe)
    # 降水量误差准确率：同一份有效样本，直接复刻 cyeva calc_diff_accuracy_ratio
    # （NaN 对剔除、原值比较、结果先 round4，与温度误差准确率同一装饰器栈）。
    valid = ~np.isnan(obs) & ~np.isnan(fcst)
    abs_err = np.abs(obs[valid] - fcst[valid])
    for lim, key in err_keys.items():
        out[key] = _r(_cyv_div(float((abs_err <= lim).sum()), float(abs_err.size),
                              pct=True))
    if graded_levs and kind:
        if str(graded_backend or DEFAULT_GRADED_BACKEND).lower() != "cyeva":
            # 分级指标占全部 cyeva 调用的 70%（实测 26.65s / 38.06s）。它的数学
            # 只有"一次区间比较 + 4 个计数"，可加，故一次向量化扫描即可给出全部
            # 级别的全部指标，无需每个 (级别, 指标) 各扫一遍全序列。
            out["graded"] = precip_graded_metrics(obs, fcst, kind, graded_levs)
            return out
        for lev in graded_levs:
            try:
                # backend=numpy 但 graded_backend=cyeva 的组合：连续量没构造过
                # pc，这里就地补造（同一对象，两条口径互不依赖）
                if pc is None:
                    pc = PrecipitationComparison(obs, fcst, unit="mm")
                out["graded"][lev] = {
                    "acc": _r(pc.calc_accuracy_ratio(kind=kind, lev=lev)),
                    "pod": _r(pc.calc_hit_ratio(kind=kind, lev=lev)),
                    "far": _r(pc.calc_false_alarm_ratio(kind=kind, lev=lev)),
                    "miss": _r(pc.calc_miss_ratio(kind=kind, lev=lev)),
                    "ts": _r(pc.calc_ts(kind=kind, lev=lev)),
                    "ets": _r(pc.calc_ets(kind=kind, lev=lev)),
                    "bias": _r(pc.calc_bias_score(kind=kind, lev=lev)),
                }
            # 收窄到具体异常类型（P2-11）：宽泛 except 会把真正的编程错误
            # （NameError/TypeError）当成"该级别不存在"静默吞掉，只剩一个 None
            except (ValueError, KeyError, IndexError, ZeroDivisionError) as exc:
                logger.debug("分级指标 %s/%s 计算失败：%s", kind, lev, exc)
                out["graded"][lev] = None
    return out


def precip_binary_metrics(obs_vals, fcst_vals, threshold, min_sample,
                          n_eff: int | None = None,
                          gbounds: tuple[tuple[float, float], ...] = ()) -> dict:
    """评分轨道专用的按天晴雨二分类指标（阈值 rain_daily_threshold_mm）。

    纯 numpy 列联计数（stats.binary_counts / binary_metrics_from_counts），与
    cyeva calc_threshold_* 同口径（剔 NaN 对、原值比阈值、结果 round4，一致性
    由测试锁定）。相对 cyeva 全量构造省掉 pint 单位换算开销——评分轨道需要对
    每个天桶 × 每个模型各算一遍，cyeva 全量在该量级下构成构建热点。
    ts/ets 为 0~1 比值，acc/pod/far 为百分数，bias 为比值（与评分换算函数约定一致）。

    gbounds：传入雨强档位区间则额外产出 `grade_ets`（雨强分辨力，2026-10 入分）。
    分档计数用**同一份样本**的同一个 NaN 掩膜，与晴雨/雨量维绝不分家。
    """
    obs = np.asarray(obs_vals, dtype=float)
    fcst = np.asarray(fcst_vals, dtype=float)
    m = ~np.isnan(obs) & ~np.isnan(fcst)
    n = int(m.sum())
    out = {"n": n, "n_eff": n_eff, "acc": None, "pod": None, "far": None,
           "miss": None, "ts": None, "ets": None, "bias": None,
           "farate": None, "grade_ets": None}
    if n < min_sample or n == 0 or (n_eff is not None and n_eff < min_sample):
        return out
    h, fa, mi, c = binary_counts(obs[m], fcst[m], threshold)
    ob = obs[m] >= threshold
    fb = fcst[m] >= threshold
    bm = binary_metrics_from_counts(h, fa, mi, c)
    for k in ("acc", "pod", "far", "miss", "ts", "ets", "bias"):
        out[k] = _r(bm[k])
    out["farate"] = _r(_stat_farate(ob, fb))
    if gbounds:
        g = _stats.grade_ets_point(_stats.grade_counts(obs[m], fcst[m], gbounds),
                                   n, min_sample)
        out["grade_ets"] = _r(g) if g is not None else None
    return out


#: skill-v6 P3：强降水专项披露的档位（**只披露，不进任何分数**）。
#: 阈值取自 cyeva 累积表，与 `stats.grade_bounds` 同一来源、同一二值化。
#: 1h 没有独立的第 6 级（cyeva 把 "+6" 映射到第 5 级），故 1h 只列到 +5，
#: 避免把同一档重复汇报成两档。
HEAVY_RAIN_LEVS: dict[str, tuple[int, ...]] = {"1h": (4, 5), "24h": (4, 5, 6)}

#: 强降水专项的样本门槛（冷启动值，可校准）：观测事件数决定证据强度标签。
HEAVY_RAIN_N_FORMAL = 30      # ≥30：可发布正式专项结果
HEAVY_RAIN_N_LOWCONF = 10     # 10–29：低置信；<10：未充分检验


def heavy_rain_card(obs_vals, fcst_vals, kind: str,
                    min_sample: int = 5) -> dict:
    """强降水专项卡（skill-v6 P3）：+4/+5/+6 的事件数、ETS、POD、FAR、BIAS。

    **为什么不并入综合分**（第一性原理）：
      * 高影响事件稀有，`≥30` 才勉强够稳定；把 <10 次事件的 ETS 加进日常
        主分，等于让抽样噪声直接投票；
      * 不同雨级的损失含义不同（暴雨 vs 特大暴雨），简单平均会制造新的
        不可解释性；
      * 但**也不能静默删除**——"没检验"与"能力为 0"是两件事，藏起来会让
        日常降水分掩盖安全短板。

    所以它是一张**纯披露卡**：与 P 同屏，逐档给出计数与指标，并用样本量
    给出证据强度标签；**不进入** T/P/C/R 的任何加权。

    标签（冷启动值）：
      * `formal`     观测事件 ≥ 30
      * `low_conf`   10 ≤ 观测事件 < 30
      * `untested`   观测事件 < 10（"未充分检验"，不参与任何平均）
    """
    obs = np.asarray(obs_vals, dtype=float)
    fcst = np.asarray(fcst_vals, dtype=float)
    m = ~np.isnan(obs) & ~np.isnan(fcst)
    n = int(m.sum())
    lv = HEAVY_RAIN_LEVS.get(str(kind).lower(), (4, 5))
    table = _stats.ACC_PRECIP_LEVELS
    kind_key = "24h" if str(kind).lower() == "24h" else "1h"
    levels: list[dict] = []
    for lev in lv:
        spec = table[kind_key].get(lev)
        if spec is None:
            continue
        thr = float(spec["min"])
        row = {"lev": f"+{lev}", "threshold_mm": thr,
               "label": str(spec.get("text") or ""), "obs_events": None,
               "ets": None, "pod": None, "far": None, "bias": None,
               "evidence": "untested"}
        if n < min_sample:
            levels.append(row)
            continue
        ob = obs[m] >= thr
        fb = fcst[m] >= thr
        n_obs = int(ob.sum())
        row["obs_events"] = n_obs
        if n_obs >= HEAVY_RAIN_N_FORMAL:
            row["evidence"] = "formal"
        elif n_obs >= HEAVY_RAIN_N_LOWCONF:
            row["evidence"] = "low_conf"
        h = int((ob & fb).sum())
        fa = int((~ob & fb).sum())
        mi = int((ob & ~fb).sum())
        hr = (h + mi) * (h + fa) / n if n > 0 else 0.0
        den = (h + fa + mi) - hr
        row["ets"] = _r((h - hr) / den) if den > 0 else None
        row["pod"] = _r(100.0 * h / (h + mi)) if (h + mi) > 0 else None
        row["far"] = _r(100.0 * fa / (h + fa)) if (h + fa) > 0 else None
        row["bias"] = _r((h + fa) / (h + mi)) if (h + mi) > 0 else None
        levels.append(row)
    return {
        "kind": kind_key,
        "n_samples": n,
        "levels": levels,
        "enters_composite": False,
        "note": ("强降水专项只披露、不并入综合分：未检验 ≠ 能力为 0，"
                 "也 ≠ 能力良好。事件数 <10 的档位不参与任何平均。"),
    }


def _precip_score_cell(obs_vals, fcst_vals, threshold, min_sample,
                       n_eff: int | None = None,
                       gbounds: tuple[tuple[float, float], ...] = (),
                       amt_floor: float | None = None,
                       grade_kind: str | None = None,
                       precip_ref: tuple | None = None) -> dict:
    """评分轨道一个 (模型, 天桶) 格子的全部入分指标 = 晴雨二分类 + 雨量精度
    + 雨强分辨力 + 有序多阈值技巧。

    三者必须走**同一份样本**（同一 NaN 掩膜、同一个 n_eff 门槛）；分三次算只是
    因为口径不同（阈值二值化 vs 连续量求和 vs 雨强分档），不是三批数据。
    `amt_floor`：skill-v4 的雨量技能分母下限 κ；None = 旧 log 口径（回放）。
    `grade_kind`：`1h`/`24h`；给了才计算用满 5/6 档的 `ord_skill`。
    """
    out = precip_binary_metrics(obs_vals, fcst_vals, threshold, min_sample,
                                n_eff=n_eff, gbounds=gbounds)
    out.update(precip_amount_metrics(obs_vals, fcst_vals, min_sample,
                                     n_eff=n_eff, amt_floor=amt_floor,
                                     wet_threshold=threshold))
    # skill-v9：proper 损失的可加原料（多阈值列联 + 雨量误差和）。只随 v9
    # 口径落盘，避免给 v5-v8 的历史块平白增加体积。
    # skill-v10 复用同一份充分统计量（它需要逐档 2×2 计数），所以一并纳入。
    if is_v9_family() or is_v13_family():
        thrs = (V9_HOURLY_THRESHOLDS if str(grade_kind).lower() == "1h"
                else V9_DAILY_THRESHOLDS)
        tws = (V9_HOURLY_THRESHOLD_WEIGHTS if str(grade_kind).lower() == "1h"
               else V9_DAILY_THRESHOLD_WEIGHTS)
        ref_p, ref_mean = (precip_ref if precip_ref is not None else (None, None))
        out["v9"] = _v9_precip_stats(obs_vals, fcst_vals, thrs, weights=tws,
                                     ref_p=ref_p, ref_mean=ref_mean)
    if grade_kind is not None:
        if n_eff is not None and n_eff < min_sample:
            out["ord_skill"] = None
        else:
            v = _stats.ordinal_precip_skill(obs_vals, fcst_vals, grade_kind,
                                            min_sample)
            out["ord_skill"] = _r(v) if v is not None else None
    return out


# skill-v6 D1 的**湿域信度收缩**系数 k（0 = 关闭）。
# 湿域对数比的抽样方差 ∝ 1/n_wet；不收缩时块间噪声会把 ICC 压到证据门以下，
# 使降水维对所有源退化成 50。取值见 config `eval.score_amt_wet_shrink_k`。
SCORE_AMT_WET_SHRINK_K = 10.0


def precip_amount_metrics(obs_vals, fcst_vals, min_sample,
                          n_eff: int | None = None,
                          amt_floor: float | None = None,
                          wet_threshold: float | None = None) -> dict:
    """评分轨道专用的**雨量精度**指标（2026-10 新增；与二分类**同一份样本**）。

    为什么要有这一维：晴雨二分类只回答"下没下"，累计雨量到底报得准不准是完全
    另一件事。冗余审计（scripts/audit_metric_redundancy.py）实测雨量误差对
    ETS/POD/FAR/BIAS 四项的 1−R² = 0.93~0.99、跨源相关 ≤0.2——它是评分轨上
    **唯一一块真正的新信息**；而 acc/ts/漏报率/空报频率与它们同源同一张 2×2
    列联表，反而是零新信息（见 PRECIP_SCORE_PARTS 的拒收注释）。

    口径（skill-v5，2026-11 第一性原理复核 P0-1）：`amt_skill` 在**事件并集**
    `U = {O ≥ τ} ∪ {F ≥ τ}` 上求值，而不是在观测有雨子集上求值。旧口径让干样本
    上的任意量级空报免费（实测 BIAS=2.22、FAR=67% 的源拿下降水第一），是与
    「恰当评分规则」直接冲突的漏洞；并集口径同时保住 `s=0`（参照恒零雨）、
    `s=1`（完美预报）两条锚点，且仍只依赖可加充分统计量。

    为什么必须是**相对口径**而不是 mm：雨量误差的量纲随桶与轨剧烈变化（实测
    桶内跨源 sd：逐小时 0.07mm、按天 1.35mm，相差约 20 倍）。一个全局换算斜率
    λ 无法同时标定两轨——裸 mm 入分等于让"按天桶"独占该维度的话语权（λ 反解后
    小时轨子分 sd 只剩 0.5，日轨 10.2）。故取两个无量纲量：

      amt_mae  = Σ|预报−实况| / Σ实况    相对雨量量级误差（用 MAE；dev 族）
      amt_bias = Σ预报 / Σ实况           雨量总量比（用 MBE；log 族，超/欠对称）

    **两者高度冗余（2026-10-25 复核 P3 更正）**：旧 docstring 称"桶内相关 ≈0.00、
    互补而非重复"，与实测相反——原始值桶内跨源相关 **+0.995（小时）/ +1.000（日）**，
    log₂ amt_bias 与 amt_mae 也有 +0.56/+0.61。原因是降水序列以非降水时段为主，
    Σ|f−o| 被"预报有雨而实况无雨"的空报量主导，于是 amt_mae ≈ |Σf−Σo|/Σo，
    与 |amt_bias−1| 退化为同一个量。故 **amt_bias 只保留在明细列、不进评分表**
    （见 PRECIP_SCORE_PARTS 的"雨量精度族"注释）。换算族与 BIAS/斜率同纪律
    （log₂ 对称）——这条口径本身不变，只是不再重复计权。

    可加性（硬约束）：两者都只由可加充分统计量 Σo / Σf / Σ|f−o| 构成，因此按天
    分块 bootstrap 能**逐位重算同一把尺子**（stats._rain_scores_from_aggregate）。
    任何不可加的口径（例如"相对气候平均的技巧分" 1−MAE/mean|o−mean o|）都不能
    入分——它的参考量在重采样日集合上无法分解，bootstrap 只会静默地用另一把尺子。

    退化处置（第一性原理，绝不静默）：
      * Σ实况 = 0（该桶根本没有降水）→ 相对口径无定义 → None（缺项，按剩余权重
        归一）。这不是 0 分（那会冤枉"实况没雨、预报也没雨"的完美格），也不是满分。
      * Σ预报 = 0 而 Σ实况 > 0（整桶的雨一滴没报）→ 总量比 = 0 → log 族换算记
        **0 分**：这是该维度的最大错误，绝不借"非有限 → 缺项"通道洗白（与 BIAS、
        回归斜率同纪律）。比值本身有限，故不会出现 −inf 污染 JSON/JS。
    """
    obs = np.asarray(obs_vals, dtype=float)
    fcst = np.asarray(fcst_vals, dtype=float)
    m = ~np.isnan(obs) & ~np.isnan(fcst)
    n = int(m.sum())
    out = {"n": n, "n_eff": n_eff, "amt_mae": None, "amt_bias": None,
           "amt_skill": None, "amt_mae_wet": None, "amt_mean_wet": None,
           "amt_n_wet": 0, "amt_n_event": 0, "amt_mae_event": None,
           "amt_mean_event": None}
    if n < min_sample or n == 0 or (n_eff is not None and n_eff < min_sample):
        return out
    o, f = obs[m], fcst[m]
    so = float(o.sum())
    if so <= 0:                       # 实况无降水：相对口径无定义
        return out
    mae = float(np.abs(f - o).sum()) / n
    mae_ref = so / n                  # “永远报零雨”的 MAE
    out["amt_mae"] = _r(float(np.abs(f - o).sum()) / so)
    out["amt_bias"] = _r(float(f.sum()) / so)
    if wet_threshold is not None:
        wet = o >= float(wet_threshold)
        n_wet = int(wet.sum())
        out["amt_n_wet"] = n_wet
        if n_wet:
            ow, fw = o[wet], f[wet]
            l_ref = float(ow.mean())            # 同类朴素参照：永远报零雨
            l_model = float(np.abs(fw - ow).mean())
            out["amt_mean_wet"] = round(l_ref, 4)
            out["amt_mae_wet"] = round(l_model, 4)
        # 诊断口径（只披露）：有雨子集与事件子集的 MAE。
        ev = wet | (f >= float(wet_threshold))
        out["amt_n_event"] = int(ev.sum())
        if out["amt_n_event"]:
            oe, fe = o[ev], f[ev]
            out["amt_mean_event"] = round(float(oe.mean()), 4)
            out["amt_mae_event"] = round(float(np.abs(fe - oe).mean()), 4)
    # skill-v5：**全样本相对 MAE**（2026-11 综合分优化 B1）。
    #   s = 1 − Σ_all|F−O| / max(Σ_all O, κ·n)
    # 不含阈值、不含事件并集 U（U 依赖被评预报，会随 F 改变评分域，且阈值
    # 1.01→0.99 有 +0.202 的跳变）。该式严格满足：
    #   * 参照独立于 F：分母只由实况与 κ 决定；
    #   * 单调/连续：每增大一个误差 s 单调下降，新增更差预报不会加分；
    #   * 三条锚点：F≡0 → 0；F≡O → 1；ΣO=0 → None（相对口径无定义）；
    #   * 空报必罚：干样本 O=0 而 F>0 直接进分子；
    #   * 可加充分统计量（Σo / n / Σ|f−o|），bootstrap 可逐位重算。
    # 不做硬截断，交给 `_soft_skill` 渐近压缩（恢复"不硬触底"的声明）。
    if wet_threshold is not None:
        # skill-v6（2026-11 第一性原理复核 D1）：**湿域对数比**。
        # 判决性理由：L1（Σ|F−O|）的最优常数预报是中位数，而小时降水 95.4%
        # 为 0 ⇒ 中位数 = 0 ⇒ "永远报零雨"是全样本 L1 的理论最优解。于是
        # skill-v5 的 `s=0` 锚点不是"打平朴素参照"，而是"打平最优"，任何真正
        # 报雨的源都落在负半轴（实测 27/32 家"永不报雨"反而提分）。
        # 域的缺陷不是权重能修的，只能换域：
        #   W = {O ≥ wet_threshold}（**只由实况决定**，与被评预报无关）
        #   ℓ = |ln(1+F) − ln(1+O)|（量级对称：报大一倍 = 报小一半，都是 ln2）
        #   s = 1 − mean_W ℓ(F,O) / mean_W ℓ(q_ref,O)
        # 三条锚点：q_ref≡F ⇒ s=0；F≡O ⇒ s=1；W 为空 ⇒ None（不伪造满分）。
        # 与 v5 的关键差别在**符号**：F≡0 现在是 s<0（漏掉全部雨），不是 0。
        wt = float(wet_threshold)
        wet = o >= wt
        n_wet = int(wet.sum())
        out["amt_n_wet"] = n_wet
        if n_wet <= 0:
            return out                      # 整个桶没有湿样本 → 无定义
        ow, fw = o[wet], f[wet]
        lg = np.log1p
        e_model = float(np.abs(lg(fw) - lg(ow)).mean())
        # 参照：恒定雨量 q_ref —— 必须是**对数域** L1 损失的极小点，即
        #   q_ref = exp(median(ln(1+O))) − 1
        # 而不是原始值的中位数：损失建在 ln(1+·) 上时，极小点按 log 尺度取中位；
        # 直接取 raw median 在右偏分布上会留一个系统性偏移（实测同一批样本两者
        # 相等，但只在分布恰巧对称时成立，不能依赖）。
        # 只用本格实况，与被评预报无关，因而仍是"同卷同题"的固定参照。
        q_ref = float(np.expm1(np.median(np.log1p(ow))))
        e_ref = float(np.abs(lg(np.full_like(ow, q_ref)) - lg(ow)).mean())
        out["amt_log_err"] = round(e_model, 4)
        out["amt_log_err_ref"] = round(e_ref, 4)
        out["amt_q_ref"] = round(q_ref, 4)
        if e_ref > 0:
            raw = 1.0 - e_model / e_ref
            # **湿域信度收缩**（D1 的方差修正，不是换口径而是控方差）：
            # 湿域对数比的抽样方差 ∝ 1/n_wet（实测 n_wet=5 时 sd≈0.58、
            # n_wet=19 时 0.15、n_wet=100 时 0.06）。这样的异方差会让块间
            # 噪声（"这一周只有 3 场雨"）盖过块内模型差异，ICC 随之把整个
            # 降水维判为不可靠（实测 rho_precip 0.39→0.21，越过 exit 门），
            # 于是降水分对所有源都退化成 50——那不是"降水不重要"，是**噪声
            # 冒充了信号**。
            # 收缩方向选 **0**（= 打平 q_ref 参照）而不是向维度均值：样本薄时
            # 我们并不知道这家比参照好还是差，诚实的先验就是"无技巧"。
            #   s = raw · n_wet/(n_wet + k)
            # k=0 关闭（逐位回到未收缩）。k 是**标定常量**、冻结在 config。
            k = float(SCORE_AMT_WET_SHRINK_K)
            if k > 0:
                shrink = n_wet / (n_wet + k)
                out["amt_wet_shrink"] = round(shrink, 4)
                # 满分锚点不能随样本量移动：e_model == 0 是精确零误差边界，
                # 把它收缩到 q_ref 会凭空制造一个"小样本所以不完美"的扣分。
                # 收缩只压缩非完美的噪声偏离（含负技巧），不惩罚完美预报。
                if e_model > 0:
                    raw *= shrink
            out["amt_skill"] = round(raw, 4)
        return out
    if (SCORE_SCHEME in SKILL_SCHEMES) and amt_floor is not None:
        den = max(so, float(amt_floor) * n)
        if den > 0:
            s = 1.0 - float(np.abs(f - o).sum()) / den
            out["amt_skill"] = round(s, 4)
        return out
    # skill-v3：对数雨量技能。MAE=参照 → 0；完美 → 1；更差 → 负但被压缩。
    # skill-v4（amt_floor 非 None）：**对数差 + 分母下限**。分子也做差，
    # 因此“永远报零雨”参照恒为 0；干格（MAE_ref<κ）的完美上限 <1，但没有
    # “任何小误差都 −1”的断崖。
    if mae_ref > 0:
        if amt_floor is None:
            out["amt_skill"] = round(
                1.0 - math.log1p(mae) / math.log1p(mae_ref), 4)
        else:
            den = math.log1p(max(mae_ref, float(amt_floor)))
            if den > 0:
                s = (math.log1p(mae_ref) - math.log1p(mae)) / den
                out["amt_skill"] = round(max(-1.0, min(1.0, s)), 4)
    return out


# ----------------------------------------------------------------- 得分体系
# 设计（第一性原理）：先拆维度、再选代表指标、后加权——不把互相冗余的指标重复计账。
# 每项以 (指标键, 权重, 白话标签, 换算说明, 换算函数) 描述：换算函数把指标映射到
# 0~100 的子分（统一截断到 [0,100]），权重决定该维度对总分的话语权。
#
# 换算斜率 λ：标定值，不是设计者的直觉（2026-10-05，第一性原理审查 P1-1 落地）。
#   一项指标对名次的实际影响力 = 权重 × 换算斜率 × 该指标在同期数据里的跨源离散度，
#   三者耦合、缺一不可。旧表（RMSE×5、MBE×10、BIAS−1 线性……）只声明了前两个，
#   于是第三个——数据的偶然分布——实际决定了名次：2026-09 实测 mae 名义 10% 的
#   话语权只有 2.5%，bias 名义 10% 却拿到 27%。修法是把斜率从自由度变成标定量：
#   每项 λ 按"该子分桶内跨源 sd = sd*（8 分）"在真实存档上反解（影响力 = w×8，
#   占比自动 = 名义权重），标定脚本 scripts/calibrate_score_slopes.py，值冻结进
#   config 的 eval.score_slopes（与降水阈值同模式），季度重标定。
#   三个偏差族，锚定方向沿用各自旧口径（避免无谓的量表跳动）：
#     · 百分比乘法式（acc2/r/ets/pod：v×λ）——数据离满分远的项（ets 中位 0.11）
#       只能乘法入分：偏差式会把中位带整个压进 0 分饱和区，重蹈旧 BIAS 的覆辙；
#     · 幅度式（rmse/mbe/far：100 − 偏差×λ）——0 误差 = 满分，灾难值截断 0 分；
#     · 倍率式（bias/slope：100 − |log₂v|×λ）——超报 k 倍与欠报 1/k 在信息论上
#       是同一量级的错误（|log₂k| 相等），惩罚必须对称；旧 BIAS 线性式超报 2 倍
#       即 0 分、欠报一半却得 50 分，既不对称又把日轨 57% 的格子压进饱和区。
#
# **"全部指标都入分"是怎么落的（2026-10-06 全指标审计，见
#   scripts/audit_metric_redundancy.py 与 docs/metric_coverage.md）**
#   "把评测的每个指标都塞进加权和"是最诱人也最站不住的做法：加权和的每一项都
#   被当作一份独立证据，而多数指标并不是。审计把每个指标判成三类：
#     A 真信息 —— 带"已有入分项"之外的信息 → 自己开一个权重槽位；
#     B 同族冗余 —— 与已有项高度相关但并非同一量（桶内跨源 ρ≈0.9）→ **并入该
#       族、族权重在成员间平分**。族内等权与"族内先平均再按族权重入分"严格等价，
#       且天然继承了"缺项按剩余权重归一"的纪律——不新开槽位，就不重复计权；
#     C 拒收 —— 数学上是已有入分项的确定性函数，或是样本量的函数 → 入分即
#       重复计权 / 把覆盖度当技巧，只能留在明细表并写明恒等式。
#
# 温度（6 族、8 项入分；2026-10-06 第二轮 +mbe_bdisp，r 让权）：
#   A/B 命中轮廓 {acc2, acc1} · 误差幅度 {rmse, mae} · 起伏节奏 {r} ·
#      系统偏差 {mbe} · 幅度校准 {slope} · **空间一致性 {mbe_bdisp}**
#   * mbe_bdisp（新，A）：各站系统偏差的样本量加权离散度。池化口径的 |mbe| 会让
#     方向相反的站间偏差**互相抵消**——实测它与 |池化 MBE| 的跨源相关仅 0.115、
#     跨源区分度 7 倍："各站都稳定偏 2°C"与"两站分别偏 +2/−2"是两种错误，后者
#     无法用单一订正量修好。可加统计量（Σ E_s²/n_s、ΣE_s、Σn_s）全部可加，
#     bootstrap 逐位重算；达标站 <3 判缺项。r 0.1875→0.125 让出槽位（r 与 slope
#     本就测同一件事的两个侧面）——**新的价值判断，记录于 docs/metric_inclusion_v2.md**。
#   * acc1（B）：±1°C 与 ±2°C 命中率是误差分布 |e| 的 CDF 上两个点，
#     桶内跨源 ρ=0.92、对已入分项的 1−R²=0.12——acc2 只取一个点，acc1 补的是
#     "误差是挤在 1°C 以内还是摊在 1~2°C"这一份真信息，两者同为"命中轮廓"族。
#   * mae（B）：与 rmse 桶内 ρ=0.88、1−R²=0.036。MAE 对少数大误差不敏感，
#     与 RMSE 合起来才把"误差幅度"这一族量全（幅度 + 尾部），族内各半。
#   C 拒收：χ² 与 RSS。**χ² = RMSE²（cyeva 定义：Σ(f−o)²/n），RSS = n×χ²**——
#     两者都是 RMSE 的确定性函数（χ² 更是严格单调等价，桶内斯皮尔曼 ρ=1.00），
#     入分等于把同一份证据按平方刻度再算一遍；RSS 还额外乘了样本量 n，而 n 是
#     覆盖度不是技巧（覆盖另有 n_eff 门槛与格子权重管）。实测恒等式残差 ≤2e−3
#     （全部来自指标的 3~4 位小数舍入）。第二轮把"强行写进公式"的两条路实测堵死：
#     残差当子分（dev 族）会把总分抬高 4.39 分（"残差=0"被读成满分）；残差当零
#     中心修正则逐格偏移 ≤0.157 分（等于恒等 0，写进公式只是记账）。
# 降水（6 项入分：晴雨判别 4 + 雨量精度 1 + 雨强分辨力 1；2026-10-25 复核 P3）：
#   晴雨综合技巧 ETS（首位）· 命中 POD · 空报 FAR · 频率无偏 BIAS ·
#   雨量量级 amt_mae（雨量精度族，族权重 22.5%）· **雨强分辨力 grade_ets**
#   * grade_ets（新，A）：中雨/大雨两档（1h：2~4.9、5~9.9 mm/h；24h：≥10、≥25 mm，
#     阈值经 stats.grade_bounds 从 cyeva 配置单点读取）各自的 ETS 按事件数加权。
#     实测与晴雨 ETS 的桶内相关仅 0.03~0.21、对晴雨四项的 1−R² = 0.79~0.82——
#     "下不下雨"和"下多大"是两种独立能力，此前完全没测。λ 反解后子分 sd=8.00、
#     P90/P10 = 5.0/2.9（优于最差的 r 5.7 与 BIAS 5.3）。原 6 项 ×0.9 等比缩放
#     让出槽位，原配比不做二次改动。1 级/小雨档不入分（与晴雨判定 ρ 0.93/0.98，
#     同一件事换个说法）；4 级以上该窗口 ETS 中位归零（样本太稀，Q3 不达标）。
#   * 雨量精度（A，真新信息）：对晴雨四项的 1−R² = 0.93~0.99、跨源 |ρ| ≤0.27。
#     **2026-10-25 更正**：旧注释称 amt_mae 与 amt_bias"桶内相关 ≈0.00、互补"，
#     与事实相反——实测原始值桶内相关 **+0.995（小时）/ +1.000（日）**：
#     降水序列以非降水时段为主，Σ|f−o| 被"预报有雨、实况无雨"的空报量主导，
#     于是 amt_mae ≈ |Σf−Σo|/Σo ≈ |amt_bias−1|，两者是同一个量的两种写法。
#     amt_bias 的子分与降水分桶内相关仅 −0.106 / +0.132（日轨是反的），
#     故**只保留 amt_mae 入分**（族权重 22.5% 不缩水），amt_bias 留在明细列。
#   C 拒收：TS、晴雨准确率 acc、漏报率、空报频率 POFD、**频率偏差 BIAS**。
#     这五个与 ETS/POD/FAR 同源于同一张 2×2 列联表（h, fa, mi, c）：给定 n，
#     列联表只有 3 个自由度，而 {ETS, POD, FAR} 恰好撑满它——审计用
#     (ETS,POD,FAR,n) 反解列联表重建 acc/ts/BIAS，中位相对误差 8e−4 / 1.3e−3 /
#     ≤3e−3（全是舍入）。BIAS 曾是唯一"知道是函数却仍占 9% 权重"的项，还制造了
#     "多一个空报反而加分"的单调性反例（见族结构注释），故 2026-10-31 退出评分。
#     再往里加 acc/ts/POFD/BIAS 不增加任何信息，只会把基率污染请回来（acc 在
#     无雨日占 70%+ 的气候下"全答无雨"即得高分；ts 是未做基率校正的 ETS）。
#   * 雨量 RMSE（C 拒收）：与 mae 桶内 ρ=0.97~0.98（同族），且平方刻度让跨桶
#     尺度离散度比 mae 翻一倍（实测 sd 的 P90/P10：8.2 vs 3.8），由 mae 代表更稳。
#   POD 与 FAR 等权（各 12.5%）：不预设"宁可多报/宁可漏报"的方向偏好；任何新增
#   空报都会降低 FAR 子分，任何新增漏报都会降低 POD 子分。

# 换算说明模板：{lam}=当期斜率、{per}=每扣 1 分的偏差量、{sat}=记 0 分的饱和线。
# 数字在渲染期由 score_map_text() 按 SCORE_SLOPES 填入——同一份表驱动评分、
# 页面"评分构成"与 README 三处，斜率重标定后白话自动跟着走。
SCORE_MAP_TEMPLATES: dict[str, str] = {
    "acc2": "百分比×{lam}（±2°C 命中率每差 {per} 个百分点扣 1 分）",
    "rmse": "100 − RMSE×{lam}（每差 {per}°C 扣 1 分，≥{sat}°C 记 0 分）",
    # 负值截断的取舍写明（复核 P6）：r<0 表示预报与实况**反相**，比 r=0（无关）
    # 更糟，但换算在 0 分处截断，两者同分。受影响格子很少（基线窗口日轨 1.26%，
    # 子分 0~16 分区间），改成为负值再扣分需要重标 λ 并重冻基线——当前选择是
    # "记录取舍、不改分数"，读者可据此自行判断。
    "r": "r×{lam}（同步程度 −1~1 线性入分；负值一律记 0 分——反相与无关同分）",
    "mbe": "100 − |MBE|×{lam}（每差 {per}°C 扣 1 分，≥{sat}°C 记 0 分）",
    "slope": "100 − |log₂斜率|×{lam}（幅度每偏 2 倍（log₂ 刻度）扣 {lam} 分，超/欠对称；偏差 ≥{satx} 倍才记 0 分）",
    "acc1": "百分比×{lam}（±1°C 命中率每差 {per} 个百分点扣 1 分）",
    "mae": "100 − MAE×{lam}（每差 {per}°C 扣 1 分，≥{sat}°C 记 0 分）",
    "ets": "ETS×{lam}（晴雨技巧 0~1 线性入分，负值记 0 分）",
    "pod": "POD×{lam}（命中率每差 {per} 个百分点扣 1 分）",
    "far": "100 − FAR×{lam}（空报率每高 {per} 个百分点扣 1 分）",
    "bias": "100 − |log₂BIAS|×{lam}（报雨频率每偏 2 倍（log₂ 刻度）扣 {lam} 分，"
                   "超/欠报对称；偏差 ≥{satx} 倍才记 0 分）",
    "amt_mae": "100 − 相对雨量误差×{lam}（雨量 MAE 每达实况平均雨量的 {per} 倍"
               "扣 1 分，≥{sat} 倍记 0 分）",
    "amt_bias": "100 − |log₂(预报总雨量/实况总雨量)|×{lam}（总量每偏 2 倍（log₂ 刻度）"
                "扣 {lam} 分，超/欠报对称；偏差 ≥{satx} 倍才记 0 分）",
    "grade_ets": "中雨/大雨档 ETS×{lam}（雨强分辨力 0~1 线性入分，负值记 0 分）",
    "mbe_bdisp": "100 − 站间偏差离散度×{lam}（各站系统偏差每差 {per}°C 扣 1 分，"
                 "≥{sat}°C 记 0 分）",
}

# 斜率的**代码内缺省值** = 2026-09 全月分桶数据标定的冻结值（28 源、两轨、
# 桶内 ≥3 家、目标 sd*=8 分）；运行时以 config eval.score_slopes 的同名字段
# 覆盖（apply_score_slopes，build_report 入口调用）。标定方法与扫描结果见
# docs/score_slopes.md；季度重标定时只改 config，不动这里的代码缺省。
DEFAULT_SCORE_SLOPES: dict[str, float] = dict(DEFAULT_EVAL["score_slopes"])
SCORE_SLOPES: dict[str, float] = dict(DEFAULT_SCORE_SLOPES)

# 综合分"技能指数"缩放的代码内缺省 **= config 冻结值**（与评分斜率同一纪律：
# 标定量只此一处声明）。装载入口在 build_report，实现落在 stats.index_gain。
DEFAULT_SCORE_INDEX_GAIN: float = float(DEFAULT_EVAL["score_index_gain"])
DEFAULT_SCORE_INDEX_CENTER: float = float(DEFAULT_EVAL["score_index_center"])
# 综合分第二层缩放（2026-10-25，复核 P4）：与维度分 gain 同一纪律——标定量只此
# 一处声明，运行时由 config eval.score_composite_gain 覆盖，点估计与 bootstrap
# 共用 stats 的同一个全局。
DEFAULT_SCORE_COMPOSITE_GAIN: float = float(DEFAULT_EVAL["score_composite_gain"])

# 降水分"最小存活权重"门槛的代码内缺省 **= config 冻结值**（同一纪律）。这是
# score_review_proposal §2 P8 的修法：降水维 6 项里 5 项事件指标需要真实降水
# 事件才存在，"整桶没有可评事件"的格只剩雨量精度一项被重归一成 100% 话语权、
# 拿满分——半个证据当整个用（与 temp_score 的 _mean2 同一条 MSN 教训）。
# 存活权重（换算后有效子分的权重和）占比低于该门槛的格，降水分判缺测（None），
# 绝不重归一。装载入口在 build_report（apply_precip_min_weight）。
DEFAULT_PRECIP_MIN_WEIGHT: float = float(DEFAULT_EVAL["precip_min_surviving_weight"])


def apply_score_index_gain(gain: float | None = None,
                           center: float | None = None) -> None:
    """装载**展示层**维度分增益（config → stats 层，与 apply_score_slopes 同模式）。

    None = 回到代码内缺省（config 冻结值）。必须在装配榜面/趋势图之前调用；
    评分、CI、名次与显著性都不读这个全局。meta 留痕供渲染回放。
    """
    _stats.apply_score_index_gain(
        DEFAULT_SCORE_INDEX_GAIN if gain is None else gain,
        DEFAULT_SCORE_INDEX_CENTER if center is None else center)


def apply_composite_gain(gain: float | None = None,
                         center: float | None = None) -> None:
    """装载**展示层**综合分总增益（config eval.score_composite_gain → stats 全局）。

    None = 回到代码内缺省（config 冻结值）。必须在装配榜面/趋势图之前调用；
    评分、CI、名次与显著性都不读这个全局。meta 留痕供渲染回放。
    """
    _stats.apply_composite_gain(
        DEFAULT_SCORE_COMPOSITE_GAIN if gain is None else gain,
        DEFAULT_SCORE_INDEX_CENTER if center is None else center)


# 评分/展示参数是模块级全局（换算函数在调用时读取）。当前 CLI 单线程构建，
# 但 `build_report`、`render_report_html` 与测试可在同一进程交替执行——两次
# "装载参数 + 重算"交错会让一份报告用上另一份的 λ/gain，且无任何报错。
# 用一把可重入锁把"装载 + 构建/渲染"串成临界区；单线程下只多一次无竞争锁，
# 并发下把静默口径混合变成可预期的串行。迁移到显式 ScoreConfig 上下文之前，
# 这是最小且可验证的正确性护栏。
_SCORE_PARAMS_LOCK = threading.RLock()


def score_params_lock() -> threading.RLock:
    """返回评分参数的进程级锁（调用方用 ``with`` 包住装载+构建/渲染）。"""
    return _SCORE_PARAMS_LOCK


def apply_score_slopes(slopes: dict | None) -> None:
    """装载当期换算斜率（config eval.score_slopes → 模块级换算函数）。

    换算函数在**调用时**读 SCORE_SLOPES（模块级名字，而不是闭包捕获的旧对象），
    故这里整体重绑后，TEMP/PRECIP_SCORE_PARTS 里的同一批函数即刻按新斜率工作——
    PARTS 表对象本身永不重绑（多处 `parts is TEMP_SCORE_PARTS` 身份判断依赖它）。
    传 None = 回到代码内缺省（标定冻结值）。评分与渲染必须同斜率：build_report
    入口装载一次，meta.score_slopes 留痕，渲染层从 meta 回放。
    """
    global SCORE_SLOPES
    SCORE_SLOPES = {**DEFAULT_SCORE_SLOPES, **(slopes or {})}


def apply_precip_min_weight(frac: float | None = None) -> None:
    """装载降水分"最小存活权重"门槛（config eval.precip_min_surviving_weight →
    evaluate + stats 两侧同一把尺，与 apply_score_slopes / apply_score_index_gain
    同模式）。

    None = 回到代码内缺省（config 冻结值）。必须在任何降水评分计算之前调用：
    点估计经 evaluate.precip_score 读取 stats 的同一个全局，bootstrap 经
    stats._rain_scores_from_aggregate 读取同一全局——两侧的门控判定逐格一致，
    CI 中心才不会与榜面分叉。
    """
    _stats.apply_precip_weight_floor(
        DEFAULT_PRECIP_MIN_WEIGHT if frac is None else frac)


def _sig(x: float, n: int = 2) -> str:
    """有效数字展示（换算白话用）：0.0563 → '0.056'（n=2）、17.76 → '17.8'（n=3）。"""
    if x == 0 or not math.isfinite(x):
        return "0"
    exp = math.floor(math.log10(abs(x)))
    decimals = max(0, n - 1 - exp)
    v = round(x, decimals)
    if decimals == 0:
        return str(int(round(v)))
    return f"{v:.{decimals}f}"


def score_map_text(key: str, template: str | None = None) -> str:
    """把换算说明模板按当期斜率填成白话（"评分构成"表与斜率影响力诊断共用）。"""
    lam = SCORE_SLOPES.get(key)
    tpl = template if template is not None else SCORE_MAP_TEMPLATES.get(key, key)
    if lam is None:
        return tpl
    ctx = {"lam": _sig(lam, 3)}
    if key in ("acc1", "acc2", "rmse", "mae", "r", "mbe", "ets", "pod", "far",
               "amt_mae", "mbe_bdisp"):
        ctx["per"] = _sig(1.0 / lam)          # 每扣 1 分的偏差量
    if key in ("rmse", "mae", "mbe", "far", "amt_mae", "mbe_bdisp"):
        ctx["sat"] = _sig(100.0 / lam)        # 幅度式记 0 分的饱和线
    if key in ("slope", "bias", "amt_bias"):
        ctx["satx"] = _sig(2.0 ** (100.0 / lam))   # 倍率式记 0 分的偏差倍数
    try:
        return tpl.format(**ctx)
    except (KeyError, IndexError):
        return tpl


def _conv_pct(key: str):
    """百分比乘法式换算：v×λ（acc2/r/ets/pod）。"""
    return lambda v: v * SCORE_SLOPES[key]


def _conv_dev(key: str):
    """幅度式换算：100 − 偏差×λ（rmse/mbe/far；mbe 对正负偏差对称）。"""
    if key == "mbe":
        return lambda v: 100 - abs(v) * SCORE_SLOPES[key]
    return lambda v: 100 - v * SCORE_SLOPES[key]


def _conv_log(key: str):
    """倍率式换算：100 − |log₂v|×λ（bias/slope）。

    两条纪律同时守：
    * v ≤ 0（从未报雨 / 幅度关系反向）不是"缺数据"而是该维度的最大错误，记 0 分
      ——绝不借非有限拒收通道把它洗成"缺项按剩余权重归一"；
    * NaN 仍传播为 NaN（缺项按剩余权重归一），与 stats._score_from_parts 的
      "有效性必须在 clip 之前按原始值判定"（第四轮 P2-10）同守。
    标量与 numpy 数组同函数：分桶聚合按数组批量调用（bootstrap 每天重算一遍），
    榜单与展示按标量调用。
    """
    def conv(v):
        arr = np.asarray(v, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = 100.0 - np.abs(np.log2(arr)) * SCORE_SLOPES[key]
        out = np.where(np.isnan(arr), np.nan, out)
        out = np.where(arr <= 0, 0.0, out)
        return float(out) if np.ndim(out) == 0 else out
    return conv


# 评分表按**族**组织（2026-10-31 第一性原理复核）。族权重是价值判断，成员是族内
# 的独立证据；下面两张 PARTS 表是族结构的**扁平化落地**（有效权重 = 族权重 ×
# 族内份额），算术与"族内先平均、再按族权重入分"严格等价，所以 bootstrap、敏感性、
# 诊断与页面这些下游消费者不需要认识"族"这个对象。
#
# 温度从"8 项并列权重"改为 4 族：总体误差 40%（RMSE/MAE）＞阈值命中 25%
# （acc2/acc1）＞系统偏差 20%（|MBE|/站间离散度）＞形态 15%（r/slope）。
# 理由：MSE 的三分解（偏差²、幅度差、相关差）说明 r/slope/rmse/mbe 是同一组误差
# 的不同侧面，不是四份独立证据；温度首先得"报得可用"（误差与阈值），其次才是
# "形态像不像"。旧表把阈值与误差各给 31.25%、偏差只给 12.5%，是"命中率优先"
# 的默认画像；新表把偏差抬到 20%，因为系统偏差可被单一订正量修正、业务价值不同。
#
# 降水从"6 项并列"改为 3 族：晴雨判别 55%（ETS 30 / POD 12.5 / FAR 12.5）＞
# 雨量精度 25%（amt_mae）＞雨强分辨力 20%（grade_ets）。
# **BIAS 退出评分表（2026-10-31）**：它是 POD/(1−FAR) 的确定性函数——2×2 列联表
# 只有 3 个自由度，{ETS, POD, FAR} 已撑满，给 BIAS 独立权重就是同一份证据计两遍。
# 它此前还制造了一个方向性反例：h=0、fa 从 1 增到 2（多一个空报）时，FAR 恒为
# 100%、POD/ETS 恒为 0，但 BIAS 从 0.05→0.10 的"靠近 1"奖励让降水分反而升高
# 1.68 分（实测）。FAR 明细列照旧发布，频率偏差不再占权重。
# 2026-11 权重再复核（按**精确方差贡献**与桶内相关，不再只看局部 sd）：
# 旧表的同族成员被当成"独立证据"平分权重，但实测桶内相关显示它们高度同源：
#   temp: mae↔rmse 0.76/0.79、acc1↔acc2 0.92、r↔slope 0.59/0.72；
#   precip: far↔ets 0.85/0.91、pod↔ets 0.25（日轨 −0.19）。
# 高度相关的两项各拿一份权重，等于把同一份证据放大两次；精确方差分解
# （meta.diagnostics.exact_variance_contribution）显示 r/slope 只兑现 0.27~0.31、
# 日轨 POD 只兑现 0.24 名义权重。因此把同族第二成员降为**小份额复核项**，
# 主指标承担该族的大部分权重；族总权重保持不变（价值判断不缩水）：
#   温度：总体误差 45%（RMSE 35 / MAE 10）·阈值 20%（acc2 16 / acc1 4）·
#         系统偏差 20%（MBE 15 / 站间 5）·形态 15%（r 10 / slope 5）
#   降水：晴雨 60%（ETS 50 / POD 5 / FAR 5）·雨量 25%·雨强 15%
# 对拍（冻结 baseline_window、30 张 ≥4 家分桶榜）：Spearman 中位 0.980、
# 最小 0.927，冠军换人 1/30，平均名次位移 0.72 位。属口径变更，前后不可直接比。
TEMP_SCORE_FAMILIES = (
    ("总体误差", 0.45, ("rmse", "mae")),
    ("阈值命中", 0.20, ("acc2", "acc1")),
    ("系统偏差", 0.20, ("mbe", "mbe_bdisp")),
    ("形态/幅度", 0.15, ("r", "slope")),
)
PRECIP_SCORE_FAMILIES = (
    ("晴雨判别", 0.60, ("ets", "pod", "far")),
    ("雨量精度", 0.25, ("amt_mae",)),
    ("雨强分辨力", 0.15, ("grade_ets",)),
)
# 族内成员份额：同族内的"哪个侧面更重要"仍是价值判断，这里取可解释的整数比。
# 阈值命中：±2°C 命中是"可用温度"的主定义，给 60%；±1°C 是靠近中心的补充，40%。
# 系统偏差：池化 |MBE| 75%，站间离散度 25%（后者是前者的补充而非替代，实测跨源
# 相关仅 0.115）。形态：r 与 slope 各半。
_TEMP_FAMILY_MEMBER_SHARES = {
    # 主指标承担 70~80%，第二成员只作"同族复核"（防止单一指标被异常值主导，
    # 但不把同一份证据按两份独立权重计）。份额和仍严格=1。
    "总体误差": {"rmse": 35 / 45, "mae": 10 / 45},
    "阈值命中": {"acc2": 16 / 20, "acc1": 4 / 20},
    "系统偏差": {"mbe": 0.75, "mbe_bdisp": 0.25},
    "形态/幅度": {"r": 10 / 15, "slope": 5 / 15},
}
# 晴雨判别：ETS 是基率校正后的综合技巧（主项 30/55）；POD 与 FAR 等权各 12.5%，
# 不预设"宁可多报"或"宁可漏报"的方向偏好——任何新增空报都会降低 FAR 子分，
# 任何新增漏报都会降低 POD 子分，评分对两类错误对称。
_PRECIP_FAMILY_MEMBER_SHARES = {
    # ETS 是基率校正后的综合技巧（主指标 50/60）；POD/FAR 只各留 5% 作方向
    # 诊断——它们与 ETS 桶内相关 0.25~0.91，独立信息有限，不应再各占 12.5%。
    "晴雨判别": {"ets": 50 / 60, "pod": 5 / 60, "far": 5 / 60},
    "雨量精度": {"amt_mae": 1.0},
    "雨强分辨力": {"grade_ets": 1.0},
}


_TEMP_METRIC_SPECS = {
    "rmse": ("RMSE 误差换算分", SCORE_MAP_TEMPLATES["rmse"], _conv_dev("rmse")),
    "mae": ("MAE 误差换算分", SCORE_MAP_TEMPLATES["mae"], _conv_dev("mae")),
    "acc2": ("±2°C 准确率", SCORE_MAP_TEMPLATES["acc2"], _conv_pct("acc2")),
    "acc1": ("±1°C 准确率", SCORE_MAP_TEMPLATES["acc1"], _conv_pct("acc1")),
    "mbe": ("偏差换算分", SCORE_MAP_TEMPLATES["mbe"], _conv_dev("mbe")),
    "mbe_bdisp": ("站间一致性换算分", SCORE_MAP_TEMPLATES["mbe_bdisp"],
                  _conv_dev("mbe_bdisp")),
    "r": ("相关系数 r", SCORE_MAP_TEMPLATES["r"], _conv_pct("r")),
    "slope": ("回归斜率换算分", SCORE_MAP_TEMPLATES["slope"], _conv_log("slope")),
}
_PRECIP_METRIC_SPECS = {
    "ets": ("晴雨 ETS 评分", SCORE_MAP_TEMPLATES["ets"], _conv_pct("ets")),
    "pod": ("命中率 POD", SCORE_MAP_TEMPLATES["pod"], _conv_pct("pod")),
    "far": ("空报率换算分", SCORE_MAP_TEMPLATES["far"], _conv_dev("far")),
    "amt_mae": ("雨量量级误差换算分", SCORE_MAP_TEMPLATES["amt_mae"],
                _conv_dev("amt_mae")),
    "grade_ets": ("雨强分辨力换算分（中雨/大雨档 ETS）",
                  SCORE_MAP_TEMPLATES["grade_ets"], _conv_pct("grade_ets")),
}


def _build_score_parts(families, shares, specs):
    """族结构 → 评分表（扁平 5 元组，键/有效权重/标签/说明/换算函数）。

    有效权重 = 族权重 × 族内份额。族内份额之和必须为 1，族权重之和也必须为 1；
    两条都由 `test_score_parts_contract` 锁定——新增族或成员时，权重不会因为
    "新开一个槽位"而悄悄稀释既有族。
    """
    parts = []
    for family, family_w, members in families:
        for key in members:
            label, mp, fn = specs[key]
            parts.append((key, family_w * shares[family][key],
                          f"{label}（{family}族）", mp, fn))
    return tuple(parts)


TEMP_SCORE_PARTS = _build_score_parts(
    TEMP_SCORE_FAMILIES, _TEMP_FAMILY_MEMBER_SHARES, _TEMP_METRIC_SPECS)
PRECIP_SCORE_PARTS = _build_score_parts(
    PRECIP_SCORE_FAMILIES, _PRECIP_FAMILY_MEMBER_SHARES, _PRECIP_METRIC_SPECS)

# ============================================================================
# skill-v3（2026-11）：先算技能变量 s，再在维度/综合层映射一次。
#
# 与 slope-v2 的根本区别：
#   * 每个指标不再用“离完美多远 × λ”的绝对扣分，而是相对**过去-only 气候参照**
#     的技能：s=0 表示和参照一样，s=1 表示完美，s<0 表示比参照差；
#   * 子分不在 0~100 上加权平均，而是先在 s 上加权，再在维度/综合层做一次映射；
#   * 50=无技巧、100=完美；下半段用指数压缩，不硬触底，0 只留给极端尾部；
#   * MBE / slope / bias / POD / FAR 等属性量退出主综合分，单列披露。
# 旧 slope-v2 的表与函数原样保留，供归档月报回放（meta.score_scheme 分流）。
# ============================================================================
# 温度维：**按误差自由度分族**，不是按"哪个指标看起来兑现得多"分配权重
#（2026-11 复核 P1-3）。旧表的 rmse+mae+acc2+acc1 = 93% 全部测量同一个尺度
# 参数 σ（与维度分的相关 0.91~0.98）：RMSE 是随 |μ| 平移的 L₂、MAE 是同一
# 分布的 L₁、acc_c 是同一分布的 Φ 变换。把 93% 权重堆在一个自由度的四种函数
# 范数上，再用"实测方差贡献低"为由把唯一正交的 r_anom 从 0.20 砍到 0.07，
# 是自我强化的死循环（共线簇的方差贡献 ∝ (Σw)²，正交项 ∝ w²，所以正交项
# 的兑现份额**必然**远低于名义权重）。
#
# 现在的三族（族内已按尺度归一，族间权重即真实话语权）：
#   · 幅度族 0.55（RMSE 0.40 + MAE 0.15）—— L₂ 主导、L₁ 稳健复核；
#   · 阈值族 0.25（acc2 0.25）—— 业务意义上的"报准 2°C 内"；
#     acc1 已移除：与 acc2 相关 0.903，且整数化温度源在 ±1°C 处产生
#     阶跃跳变偏置，信息增量接近 0；
#   · 形态族 0.20（r_anom 0.20）—— 唯一与幅度族正交的自由度（相位/异常形态）。
TEMP_SKILL_PARTS = (
    ("rmse", 0.40, "RMSE 技能分",
     "1 − RMSE/气候参照RMSE（0=与气候平均一样，1=完美）", None),
    ("mae", 0.15, "MAE 技能分",
     "1 − MAE/气候参照MAE（稳健复核）", None),
    ("acc2", 0.25, "±2°C 命中技能",
     "命中率相对气候参照：参照→0，全对→1，全错→−1", None),
    ("r_anom", 0.20, "异常相关",
     "预报异常与观测异常的相关：0=无技巧，1=完美", None),
)
# 温度维的证据族：幅度族与形态族必须都有证据，避免"只有幅度"或"只有相位"
# 冒充整维（与降水维的证据族门同纪律）。acc2 属幅度族的阈值表达，随幅度族。
TEMP_SKILL_FAMILIES: dict[str, tuple[str, ...]] = {
    "误差幅度/命中": ("rmse", "mae", "acc2"),
    "形态与相位": ("r_anom",),
}
PRECIP_SKILL_PARTS = (
    ("ets", 0.40, "晴雨 ETS 技能",
     "ETS：0=无技巧，1=完美", None),
    ("amt_skill", 0.40, "湿域雨量技能",
     "1 − mean_W|ln(1+F)−ln(1+O)| / mean_W|ln(1+q_ref)−ln(1+O)|，"
     "W={实况≥阈值}；0=q_ref（恒报常数雨）参照，1=完美，<0=比参照差", None),
    ("ord_skill", 0.12, "有序雨强技能",
     "5/6 档有序列联表的距离加权技巧：0=同边际随机，1=完美", None),
    ("grade_ets", 0.08, "雨强分辨力技能",
     "中雨/大雨档 ETS：0=无技巧，1=完美", None),
)
# skill-v5 的降水"证据族"：判别/分档（ets/ord_skill/grade_ets）与雨量
# （amt_skill）是两类独立证据。只有 ETS 存活、其余三项缺失时，50% 权重会被
# 重归一成 100%——这正是 v5 分支提前 return 时漏掉的 P8 门。
PRECIP_SKILL_FAMILIES: dict[str, tuple[str, ...]] = {
    "晴雨判别/雨强分档": ("ets", "ord_skill", "grade_ets"),
    "雨量精度": ("amt_skill",),
}
TEMP_SKILL_ATTRIBUTES = ("mbe", "mbe_bdisp", "slope", "r")
PRECIP_SKILL_ATTRIBUTES = ("pod", "far", "bias", "amt_bias", "amt_mae")

# ============================================================================
# skill-v6 D3：降水族内的**尺度归一**（冻结常量，不是当期自适应）。
#
# 名义权重不等于话语权：子项对维度分的方差贡献 ∝ (w_i·sd_i)²，名义相同的两项
# 若跨源 sd 差 4 倍，实测方差份额就差 2 倍以上。实测（2026-11，29 块 12,635 格）：
#     名义 40:40 的 ets:amt_skill → 小时轨实际 86:10、日轨 70:21，
#     amt_skill 的比例达 2.14× / 1.75×，越过 SCORING.md B3 自定的 1.5× 上限。
#
# 修法：令 `w_i ∝ **√nom_i / sd_i**`。推导（子项近似独立）：
#     Var(S) = Σ (w_i·sd_i)²      份额_i = (w_i·sd_i)² / Σ_j (w_j·sd_j)²
#   要 份额_i = nom_i，只需 w_i·sd_i ∝ √nom_i  ⇒  w_i ∝ √nom_i / sd_i。
# **不是 1/sd**：那个只让 w_i·sd_i 相等，份额退化成按个数均分，ord/grade
#   掉到名义的 0.35/0.23 倍（比不归一更越界）。
# 这个单一指数**同时**给出正确的逐项份额与正确的族间总计（判别 .60 / 雨量
# .40），无需再分两步——分两步（先族内 √sub/sd 再按族配权）反而会把族内
# 的 `w·sd` 尺度拉开，实测 amt 的份额冲到 0.95、族间掉到 0.05/0.95。
# 表里存的是**相对名义权重**的倍数，故 `Σ w_i` 仍为 1。
#
# 为什么按轨道分开冻结：`ets` 与 `grade_ets` 的跨源 sd 在日轨是小时轨的
# 1.74×/2.81×，用一个池化因子会让日轨 grade_ets 越过 1.5×。因此每轨一组。
#
# 为什么存"相对名义的倍数"而不是直接换权重：权重表是声明（SCORING.md 与页面
# "评分构成"表逐项对拍），倍数表是**标定证据**——两者分开，读者能看见"业务
# 声明是多少"与"为兑现它乘了什么"，而不是把标定结果伪装成价值判断。
#
# 变更这张表 = 口径变更，必须升版并回算历史（`tests/test_scoring_contract.py`
# 对拍 meta 里的冻结值）。
PRECIP_SCALE_NORM: dict[str, dict[str, float]] = {
    # 小时轨：sd = (ets .0656, amt .2403, ord .0802, grade .0421)，n=5,518
    #   族间 0.60/0.40 → 最终权重 (.280, .125, .195 | .400)，乘以名义 .40/.12/.08
    "hourly": {"ets": 1.0339759621, "amt_skill": 0.2822674006,
               "ord_skill": 1.5441140074, "grade_ets": 3.6026106206},
    # 日轨：sd = (ets .1139, amt .2479, ord .1048, grade .1182)，n=3,245
    "daily": {"ets": 1.0057577019, "amt_skill": 0.4621052690,
              "ord_skill": 1.9957007889, "grade_ets": 2.1671299494},
}

SCORE_SCHEME = "skill-v15"
SCORE_SKILL_K = 1.535
SCORE_SKILL_CENTER = 50.0
#: 可以**选择**的评分口径（`apply_score_scheme` 的白名单，含历史回放名）。
KNOWN_SCHEMES = ("skill-v9", "skill-v13", "skill-v14", "skill-v15", "skill-v16",
                 "skill-v17", "skill-v18", "skill-v19")
#: **"指标加权"血统**的判定：凡"软压缩 / 13 项换算 / 降水族内归一 / α 合成 /
#: 展示增益 / 桶内名次分 R"这些单格机制，都只属于 v5…v12 这条血统。
#: skill-v13 不在其中——它的 Q 由 `score_v13` 直接从 proper 损失聚合，
#: 单格那一层是"原始指标 → 损失"，不经过这 13 项换算。
#:
#: 这条边界**必须保留**（2026-12-13 事故）：把这集合写成
#: `("skill-v9", "skill-v13")` 会让 v13 误入 v5 分支，一次改动同时翻转
#: 40 余处机制判定——分级时效榜的合成从 13 项加权变成 8 项、
#: `temp_score` 换掉软压缩、展示映射换掉 index_gain。总榜 Q 不受影响，
#: 所以它是最难被数值对拍发现的那类漂移：**只有页面与分榜会变**。
SKILL_SCHEMES = ("skill-v9",)


def is_v13_family(scheme: str | None = None) -> bool:
    """当前口径是否是 **skill-v13 / skill-v14**（单榜实力分 ``Q`` 血统）。

    v14 与 v13 共用同一套缓存格充分统计量（温度 rmse/mae/ref、降水 v9 计数
    与湿域对数误差）和同一套单榜发布结构；区别只在聚合层。因此凡"单榜 Q"
    的机制判定（格子是否落 v9 原料、页面是否按 Q 列展示、冠军卡是否用配对
    差分）都对两者成立。
    """
    s = SCORE_SCHEME if scheme is None else scheme
    return s in ("skill-v13", "skill-v14", "skill-v15")


def is_v14_family(scheme: str | None = None) -> bool:
    """当前口径是否是 **skill-v14**（同一份考卷上的综合实力分）。"""
    return (SCORE_SCHEME if scheme is None else scheme) == "skill-v14"


def is_v15_family(scheme: str | None = None) -> bool:
    """当前口径是否是 **skill-v15**（全谱降水 + 时间容差 + 单榜单一分）。"""
    return (SCORE_SCHEME if scheme is None else scheme) == "skill-v15"


def is_v16_family(scheme: str | None = None) -> bool:
    """当前口径是否是 **skill-v16**（统一无参照内核，一套公式贯穿全部 51 张榜与走势）。"""
    return (SCORE_SCHEME if scheme is None else scheme) == "skill-v16"


def is_v17_family(scheme: str | None = None) -> bool:
    """当前口径是否是 **skill-v17**（物理时效带 + 反重复计票 + 守恒多尺度降水 + 锚定换算）。"""
    return (SCORE_SCHEME if scheme is None else scheme) == "skill-v17"


def is_v18_family(scheme: str | None = None) -> bool:
    """当前口径是否是 **skill-v18**（t_info 对齐 + 可加适当损失 + 非平衡面板）。"""
    return (SCORE_SCHEME if scheme is None else scheme) == "skill-v18"


def is_v19_family(scheme: str | None = None) -> bool:
    """当前口径是否是 **skill-v19**（逐题有界损失 + 同题配对 + 标准考卷锚）。"""
    return (SCORE_SCHEME if scheme is None else scheme) == "skill-v19"


def is_unified_family(scheme: str | None = None) -> bool:
    """v16 / v17 / v18 / v19 统一内核家族（身份展示刻度、全量纳入、不设参照）。"""
    return (is_v16_family(scheme) or is_v17_family(scheme)
            or is_v18_family(scheme) or is_v19_family(scheme))


def is_v9_family(scheme: str | None = None) -> bool:
    """当前口径是否是 **skill-v9**（第一性原理 proper-loss 轮）。"""
    return (SCORE_SCHEME if scheme is None else scheme) == "skill-v9"

# skill-v4：雨量技能分母下限（mm；按轨分别配置）与校准扣分项的下行预算。
SCORE_AMT_FLOOR_HOURLY = 0.05
SCORE_AMT_FLOOR_DAILY = 0.5
SCORE_PENALTY_LAMBDA_TEMP = 0.15
SCORE_PENALTY_LAMBDA_PRECIP = 0.10

# skill-v5：综合分口径。α 是**声明的业务价值**（温度占比），σ/τ 是桶内名次分
# R 的冻结尺度，scale 是 R 的展示倍率，τ 是子项软压缩温度，γ 是展示仿射增益。
SCORE_COMPOSITE_ALPHA = 0.5
SCORE_COMPOSITE_SD_TEMP = 8.77
SCORE_COMPOSITE_SD_PRECIP = 3.73
SCORE_RANK_SCALE = 10.0
SCORE_SKILL_TAU = 1.0
# 降水频率校准阻尼（2026-11 复核 P0-1）：ETS 在低基率下天然偏好过度报雨
# （B* ∈ [1.5, 2.5]）。d(B) = exp(−γ·max(0, |ln B| − ln B_tol)²) 只压不抬，
# B ∈ [1/B_tol, B_tol] 时不惩罚（不改变正常校准源的分数）。
SCORE_FREQ_DAMP_GAMMA = 0.8
SCORE_FREQ_DAMP_TOL = 1.25
SCORE_V5_DISPLAY_GAIN = 1.0
SCORE_LEAD_WEIGHTS: tuple[tuple[int, int, float], ...] = (
    (1, 3, 1.0), (4, 7, 0.7), (8, 14, 0.4), (15, 16, 0.2))
# 参照模式（`score_ref_mode`，由 `apply_score_ref_params` 从 config 装载）：
#   `target`         目标日之前 W(=score_ref_window_days, 15) 天、同日历同时刻
#                    均值；持续性 = **有效时刻前一天的同一时刻观测**。
#                    ⇒ 参照与 lead 无关、与源无关、与起报日无关，是"一把尺子"。
#   `fixed`          对称日历气候态 ±smooth 天（归档月报回放）。
#   `fixed_trailing` 目标日之前 2×smooth 天的固定气候态（实时榜旧口径）。
#   `issue_trailing` 起报时刻因果参照（只用 issue 之前 2×smooth 天）。
#   `run_anchored`   起报日之前 15 天线性外推（2026-11 旧 v5 口径）。
#
# **默认必须是 `target`**（2026-12-13 口径修复）：
# skill-v13 上线时 `is_v5_family()` 不含 v13，参照索引实际走的就是 `target`，
# `docs/skill-v13-first-principles.md` §7 的全部验证（分半可复现性 0.919、
# 与原始 MSE 秩相关 0.874）都在这把尺子下取得。默认值一旦改成 `fixed` /
# `fixed_trailing`，温度参照的"持续性"支会从「有效时刻前一天」变成「起报日
# 前最近一次观测」——长时效上后者随 lead 劣化（实测 median persist_rmse 由
# 1.30 涨到 2.19），参照变弱、长时效分数被系统性抬高，属于**口径漂移**而非
# 优化。改这个默认值 = 口径变更，必须升版并重录 golden。
SCORE_REF_MODE = "target"
SCORE_REF_SMOOTH_DAYS = 7       # 固定气候态的日历平滑半窗（±7 天，剔除目标日）
# 桶内名次分的构造加固（发现 12/18）：
#   * 同台家数 < 3 的桶不产生相对名次（2 家时 z≡±1，R 只可能取 {40,50,60}）；
#   * 桶内 sd 用 (n·sd_b² + n0·σ_prior²)/(n+n0) 向长期尺度收缩，切断
#     "删掉一家就改变全榜名次"的参赛集合依赖；
#   * sd 下限 = 长期尺度的 25%，防止一个偶然极窄的桶把 z 放大成伪极值。
SCORE_BUCKET_MIN_MODELS = 3
SCORE_BUCKET_SD_PRIOR_N = 5.0
SCORE_BUCKET_SD_FLOOR_FRAC = 0.25
# 桶内尺度的稳健化（2026-11 复核 P0-2）：先按 中位数 ± k·1.4826·MAD 双侧
# Winsorize 再算 sd，防止单家故障源把整列尺度撑大、压缩其余家数的相对分差。
# k=3.5 ≈ 正态下 ±3.5σ（超出即视为离群）；k<=0 关闭（旧口径逐位回放）。
SCORE_WINSOR_K = 3.5
# 可靠性加权（2026-11 复核 P0-2 修正）：z̃ = √ρ·(X−μ)/σ。
# ρ 是该（维, 桶）的跨期信度，由 7 天块的重复测量估计（组内噪声 ÷ 组间方差）。
# **乘以 √ρ 是收缩、不是放大**：ρ=1 时与裸 z 相同；ρ↓ ⟹ 该维对 R 的影响力单调
# 衰减（旧口径除以 √ρ 把纯噪声方差放大到 (1−ρ)/ρ，ρ=0.2 时 ×4，方向相反）。
SCORE_RELIABILITY_WEIGHTING = True
SCORE_RELIABILITY_MIN = 0.20
# 证据门：ρ 低于该值（原始估计、未截断）的维在**该天桶**退出 R，只发布 S。
# 与已发布的 rain_no_skill_buckets 用同一桶级判据做外部校验；0 = 关闭退出。
# skill-v7 起：v7 把该阈值作用在**聚合信度 ICC(K)** 上，且不再二值清零，
# 而是用 √ρ_K 连续加权；v5/v6 仍按 ICC(1) 二值门逐位回放。
SCORE_RELIABILITY_EXIT = 0.20
# skill-v7：发布层"该维是否有足够证据"的门槛。逐源按设计内格子的
# 加权证据份额（覆盖 × 原始可评性 × 聚合信度）计算；低于该值的维发布 null
# （页面显示 —），而不是把中性占位 50 当成"表现中等"发布。
SCORE_PUBLISH_MIN_EVIDENCE = 0.10
# skill-v9：proper-loss 口径的显式参数（全部冻结、可版本化）。
V9_MIN_COVERAGE = 0.10
V9_MIN_EVENTS = 30
V9_OCC_WEIGHT = 0.50
V9_AMT_WEIGHT = 0.50
# skill-v5 的降水判别项"可达上界"：同类朴素参照的最佳 ETS（当前实测为 0，
# 即"永不报雨"就是最优）；显式写出来，读者不再把 ETS 0.05 读成满分制 5%。
SCORE_REACH_PRECIP_BEST = 0.0
SCORE_REACH_FLOOR = 0.05
# 名次分 R 的**冻结尺度**（skill-v6 D4）。None = 用当期参评池（旧行为）。
# 形状约定与 `stats.rank_from_scores` 的 (m, c) 输入一致：给出 (c,) 的一维数组
# （每列一个值），广播到该列所有家数。由 `apply_frozen_rank_scale` 装载，
# config 可通过 `eval.score_rank_frozen_scale` 提供，或由 build_report 在
# 标定期的首次构建后录制并随 meta 发布。
SCORE_RANK_FROZEN_SCALE: dict | None = None

def _frozen_scale_for(T: np.ndarray, track: str | None = None) -> dict | None:
    """把冻结尺度取成与 `rank_from_scores` 输入同形的 (1, c) 数组。

    存储格式是**按榜分轨**的逐列数组：

        {"hourly": {mu_t: [...], sd_t: [...], mu_p, sd_p, phi},
         "daily":  {...}}

    为什么必须按榜存（而不是一份通用的"每列尺度"）：三张榜的列轴长度不同——
    小时榜 `K×H`、日榜 `K×D`、**总榜 `K×(H+D)` 是两条单轨的横向拼接**。若只
    存一份，总榜就只能靠"列数恰好相等"来误配，而那在 H≠D 时根本不成立。

    `all` 榜由 hourly+daily 拼接而成，因此这里同样按段拼接（与
    `_panel_matrices` 里 `np.hstack` 的列序严格一致：先全部小时列、再全部日列）。

    列数对不上时返回 None（宁可退回当期尺度，也不静默错配到别的列上）。
    """
    fz = SCORE_RANK_FROZEN_SCALE or {}
    T = np.asarray(T, dtype=float)
    c = int(T.shape[-1])
    keys = ("mu_t", "sd_t", "mu_p", "sd_p", "phi")
    if track in ("hourly", "daily"):
        src = fz.get(track)
        if not isinstance(src, dict):
            return None
        per_key = {k: src.get(k) for k in keys}
    elif track == "all":
        hz, dl = fz.get("hourly"), fz.get("daily")
        if not isinstance(hz, dict) or not isinstance(dl, dict):
            return None
        per_key = {}
        for k in keys:
            h, d = hz.get(k), dl.get(k)
            if h is None or d is None:
                per_key[k] = None
            else:
                per_key[k] = list(np.asarray(h, dtype=float).reshape(-1)) + \
                    list(np.asarray(d, dtype=float).reshape(-1))
    else:
        return None
    out: dict[str, np.ndarray] = {}
    for key in keys:
        v = per_key.get(key)
        if v is None:
            continue
        arr = np.asarray(v, dtype=float).reshape(-1)
        if arr.shape[0] != c:
            return None
        out[key] = arr.reshape((1, c))
    return out if "mu_t" in out and "sd_t" in out else None


def apply_frozen_rank_scale(scale: dict | None) -> None:
    """装载名次分的冻结尺度（μ/σ/φ 的逐列数组）；None = 回到当期池标准化。

    为什么需要它（D4）：`R = 50 + scale·√ρ_c·(α z_T+(1−α) z_P)/σ_d` 里的
    z 分分母就是**当期参评池**的离散度。只要分母来自当期数据，增删一个源
    就必然移动所有幸存者的分数（实测加入一个源可让幸存者 R 变 7 分）。
    冻结到标定期后，"加入/删除任意源 ⇒ 幸存者 R 逐位不变"成为恒等式。
    """
    global SCORE_RANK_FROZEN_SCALE
    SCORE_RANK_FROZEN_SCALE = None if scale is None else dict(scale)



def apply_score_scheme(scheme: str | None) -> None:
    """装载评分方案：`slope-v2`（归档旧报）、`skill-v3`…`skill-v14`。"""
    global SCORE_SCHEME
    s = str(scheme or "skill-v15").strip().lower()
    if s not in KNOWN_SCHEMES:   # 白名单 ≠ 机制血统，见 `SKILL_SCHEMES`
        raise ValueError(f"未知 score_scheme: {scheme!r}")
    SCORE_SCHEME = s


def apply_score_ref_params(mode: str | None = None,
                           smooth_days: int | None = None) -> None:
    """装载参照模式（config eval.score_ref_mode / score_ref_smooth_days）。

    为什么必须是一个**显式装载**的函数而不是一个硬编码常量：参照是分数的
    刻度（`SS = 1 − ℓ/ℓ_ref`），换尺子会让所有分数平移而代码不报错——这正是
    2026-12-13 那次"性能重构"里发生的事（常量被写死成 `fixed` 之后，配置里的
    口径键被静默忽略）。把它做成"配置 → 模块状态"的唯一入口，并在块缓存的
    指纹里带上 `score_ref_mode`，任何改动都会同时体现在数值与缓存失效上。

    `mode=None` 表示"配置未声明"，此时保留模块默认值（`target`，即 skill-v13
    被验证时的那把尺子），不会静默切换到别的口径。
    """
    global SCORE_REF_MODE, SCORE_REF_SMOOTH_DAYS
    if mode is not None:
        m = str(mode).strip().lower()
        if m not in ("fixed", "fixed_trailing", "issue_trailing",
                     "run_anchored", "target"):
            raise ValueError(f"未知 score_ref_mode: {mode!r}")
        SCORE_REF_MODE = m
    if smooth_days is not None:
        SCORE_REF_SMOOTH_DAYS = max(1, int(smooth_days))


def apply_score_v9_params(min_coverage: float | None = None,
                          min_events: int | None = None,
                          occ_weight: float | None = None,
                          amt_weight: float | None = None) -> None:
    """装载 skill-v9 的证据门槛与降水内部权重（config eval.score_v9_*）。"""
    global V9_MIN_COVERAGE, V9_MIN_EVENTS, V9_OCC_WEIGHT, V9_AMT_WEIGHT
    if min_coverage is not None:
        V9_MIN_COVERAGE = max(0.0, min(1.0, float(min_coverage)))
    if min_events is not None:
        V9_MIN_EVENTS = max(0, int(min_events))
    if occ_weight is not None:
        V9_OCC_WEIGHT = max(0.0, float(occ_weight))
    if amt_weight is not None:
        V9_AMT_WEIGHT = max(0.0, float(amt_weight))


def _frequency_damping(bias) -> float:
    """降水频率偏差的**软校准阻尼** d(B) ∈ (0, 1]（2026-11 复核 P0-1）。

        d(B) = exp(−γ · max(0, |ln B| − ln B_tol)²)
    为什么需要它：2×2 列联表去掉样本量 n 与气候基率 p_o 后有两个自由度，
    而标量 ETS 只有一个。低基率（本项目小时雨 p_o ≈ 4.6%）下，对固定判别力
    d′ 令 ∂ETS/∂B = 0 解出的最优频率偏差 B* 严格大于 1（通常 1.5~2.5），
    即 **ETS 天然奖励过度报雨**。skill-v5 删除了 BIAS 扣分之后，这条通道
    完全没有约束（实测 BIAS=2.22 / FAR=67% 的源拿下降水第一）。

    设计约束（为什么不是恢复 BIAS 扣分）：
      * **只压不抬**：d ≤ 1 且 B ∈ [1/B_tol, B_tol] 时 d ≡ 1。故意漏报
        （B < 1）同样受阻尼，不存在"报得越少越好"的反向投机；
      * **不引入新锚点**：d(1) = 1，ETS=0 时 s 仍为 0，完美格仍为 1；
      * **标量化**：d 只是该（模型, 格）的乘性标量，ETS 的列联表可加性不变。

    BIAS 缺失（无法校准）时返回 1.0——不拿"未知"当惩罚，与"缺测不折算 0"
    同一条纪律。γ 为 0 时完全关闭（归档回放用）。
    """
    gamma = float(SCORE_FREQ_DAMP_GAMMA)
    if gamma <= 0:
        return 1.0
    try:
        b = float(bias)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(b) or b <= 0:
        return 1.0
    tol = max(1.0, float(SCORE_FREQ_DAMP_TOL))
    excess = max(0.0, abs(math.log(b)) - math.log(tol))
    if excess <= 0:
        return 1.0
    return float(math.exp(-gamma * excess * excess))


def _soft_skill(x: float) -> float:
    """skill-v5 子项软压缩：上半段线性、下半段指数趋近 −1。

    为什么不能对整条轴用归一化 tanh：`tanh(x/τ)/tanh(1/τ)` 在 x=−1.2 附近
    就超过 −1 并被再次夹住，尾部还是硬触底；要保留 `s(1)=1`（100=完美）与
    `s(0)=0`（50=无技巧）两个锚点，下半段只能做成**渐近**：
        s(x) = x                       (0 ≤ x ≤ 1；>1 记 1)
        s(x) = −(1 − exp(x/τ))         (x < 0)
    于是 s(−1) = −0.63（τ=1）而不是直接 −1，"差 1.2 倍"与"差 10 倍"仍在
    同一单调轴上可分；只有误差趋于无穷才逼近 −1。触底率因此从 27%~40%
    降到 <15%，且不伪造满分。τ=0 时退回硬 clip（旧口径回放/对照）。

    **τ 的取值是数学约束，不是口味**（2026-11 复核 P1-3）：x=0 处左右导数
    分别为 1 与 1/τ，只有在 **τ=1** 时 s₊′(0)=s₋′(0)=1，函数才 C¹ 光滑；
    旧值 τ=0.9 在锚点处有一个 1.111 倍的斜率跳变（每个子项都在 s_raw=0 附近
    产生一个未声明的 kink）。故默认 τ=1.0。
    """
    x = float(x)
    tau = float(SCORE_SKILL_TAU)
    if tau <= 0:
        return max(-1.0, min(1.0, x))
    if x >= 0:
        return min(1.0, x) if x <= 1.0 else 1.0
    # 指数下半段：x=0 → 0，x→−∞ → −1，且处处单调
    return max(-1.0, -(1.0 - math.exp(x / tau)))


def _skill_value(key: str, metrics: dict) -> float | None:
    """指标字典 + 参照 → 技能变量 s；缺项/参照不可用 → None。

    **skill-v4 起所有技能变量在评分层有界 [−1,1]**：rmse/mae/amt_skill 此前的
    下侧无界，单个灾难格可以支配最小二乘与 bootstrap；有界化不是展示层裁剪，
    而是评分口径本身。

    **skill-v5**（2026-11）三处修正：
      · 命中项用对称分段线性分母（上侧 1−a_ref、下侧 a_ref）；
      · 判别项按**可达上界**归一（`ETS_best` 显式化）并乘频率校准阻尼；
      · 末端硬 clip 换成软压缩（见 `_soft_skill`，τ=1 保证 C¹ 光滑）。
    """
    ref = metrics.get("ref") or {}
    if key in ("rmse", "mae"):
        m = metrics.get(key)
        r = ref.get(f"{key}_ref")
        if m is None or r is None or r <= 0:
            return None
        raw = float(1.0 - float(m) / float(r))
        return _soft_skill(raw) if (SCORE_SCHEME in SKILL_SCHEMES) else \
            max(-1.0, min(1.0, raw))
    if key in ("acc1", "acc2"):
        a = metrics.get(key)
        ar = ref.get(f"{key}_ref")
        if a is None or ar is None:
            return None
        a = float(a) / 100.0
        ar = float(ar) / 100.0
        if ar >= 1.0:
            # D5（skill-v6）：参照本身 100% 命中 ⇒ 上侧分母 (1−a_ref)=0 退化。
            # v5 走 `return 1.0 if a>=1 else None` 的捷径，把"与参照相同"记成
            # "完美"，实测让四项全打平参照的源拿到 T=62.5（应为 50）。
            # 该格无可比信息 ⇒ None（缺项），绝不返回 0 或 1（§10.2 纪律）。
            if True:
                return None
            return 1.0 if a >= 1.0 else None
        if (SCORE_SCHEME in SKILL_SCHEMES):
            # 对称命中：分段线性（上侧 /(1−a_ref)、下侧 /a_ref）。
            # 旧实现用 Möbius 归一，局部斜率随 a_ref 漂移（同一 +5pp 改进在
            # a_ref=0.95 时直接满分、在 0.70 时只值 1/3），是一个未声明的
            # 价值判断。分段线性保住 s(a_ref)=0、s(1)=1、s(0)=−1 三个锚点，
            # 去掉随 a_ref 漂移的凸性；显式写明这是价值判断（SCORING.md）。
            x = a - ar
            raw = x / (1.0 - ar) if x >= 0 else (x / ar if ar > 0 else 0.0)
            return _soft_skill(raw)
        if a >= ar:
            return float((a - ar) / (1.0 - ar))
        return float((a - ar) / ar) if ar > 0 else None
    if key == "r_anom":
        v = metrics.get("r_anom")
        # 缺 r_anom 就是缺项：**不得**用参照的 r_anom 兜底。参照的异常相关
        # 是"参照自己与观测的相关"，把它填进模型技能是语义错误（发现 23）。
        if v is None:
            return None
        return _soft_skill(float(v)) if (SCORE_SCHEME in SKILL_SCHEMES) else \
            max(-1.0, min(1.0, float(v)))
    if key in ("ets", "grade_ets", "ord_skill"):
        v = metrics.get(key)
        if v is None:
            return None
        if (SCORE_SCHEME in SKILL_SCHEMES):
            # 同类朴素参照的最佳值是 ETS 的**可达上界**：0.05 的 ETS 在
            # "上界=1"的旧读法里像 5% 的技巧，在这里显式声明它不是满分制 5%。
            den = max(1.0 - float(SCORE_REACH_PRECIP_BEST),
                      float(SCORE_REACH_FLOOR))
            # 频率校准阻尼（2026-11 复核 P0-1 / 综合分优化 B2）：低基率下 ETS
            # 对固定判别力的**过度报雨**（B ≈ 1.5~2.5）给出更高期望值。阻尼
            # 乘到**整个判别/分档族**（ets/ord_skill/grade_ets），用同一 B；
            # amt_skill 不乘（它已是 proper 的相对雨量技能，超报必罚）。
            #   d(B) = exp(−γ·max(0, |ln B| − ln B_tol)²)
            # B ∈ [1/B_tol, B_tol] 时 d ≡ 1（不惩罚正常校准）；只压不抬。
            #
            # D2（skill-v6）：阻尼**只作用于正支**。d≤1 乘到负的 ETS 上会让它
            # 更接近 0（分数**上升**），直接违反"只压不抬"。实测 ETS<0 的格中
            # 87.9% 被抬分，并可构造 A(ETS=−0.30) > B(ETS=−0.28) 的序反转。
            # 注意"乘到 |ETS| 再恢复符号"是**无效**修法：`_soft_skill` 对负输入
            # 只依赖幅值，`_soft_skill(e·d)` 与 `_soft_skill(−|e|·d)` 逐位相同。
            # 语义上也更干净：阻尼表达"超报换来的那部分技巧是虚的"，而负 ETS
            # 本来就没有技巧可打折。
            v = float(v)
            if True:
                # D2 只在 v6 生效：v5 分支保留"乘到带符号 ETS"的原行为，
                # 供归档月报逐位回放（历史分数不可因新版上线而漂移）。
                if v >= 0.0:
                    v *= _frequency_damping(metrics.get("bias"))
            else:
                v *= _frequency_damping(metrics.get("bias"))
            return _soft_skill(v / den)
        return max(-1.0, min(1.0, float(v)))
    if key == "amt_skill":
        v = metrics.get("amt_skill")
        if v is None:
            return None
        return _soft_skill(float(v)) if (SCORE_SCHEME in SKILL_SCHEMES) else \
            max(-1.0, min(1.0, float(v)))
    return None


def _skill_mean(parts, metrics: dict, require_key: str | None = None,
                require_any: tuple[str, ...] | None = None,
                min_weight_frac: float | None = None,
                families: dict[str, tuple[str, ...]] | None = None,
                absent_families: set[str] | frozenset[str] | None = None,
                track: str = "hourly"
                ) -> float | None:
    """技能变量加权平均（缺项按剩余权重归一）→ s；缺锚点/无证据 → None。

    `require_key`：降水维必须 ETS 存活；`require_any`：温度维至少一个误差/
    命中项存活（只 r_anom 存活不能撑起整维，与降水 ETS 锚点同纪律）。
    `min_weight_frac`：存活权重低于名义总权重的该比例 → 整维缺测（不重归一）。
    与 `_weighted_score` 的 P8 门同一条纪律，但作用在技能变量权重表上。

    `families`（2026-11 复核 P1-3）：证据族字典。**每个族都必须有存活证据**；
    `absent_families`（2026-11 综合分优化 B4）：该源在**整个面板**结构性缺席
    的族（从不提供该族任一指标）。只有一族存活时，若另一族在源级可用 → 半截
    证据，判缺测；若另一族结构性缺席 → 该族必须全员存活才可评。
    """
    if require_key is not None and _skill_value(require_key, metrics) is None:
        return None
    if require_any and not any(_skill_value(k, metrics) is not None
                               for k in require_any):
        return None
    absent = set(absent_families or ())
    if families:
        key_set = {k for k, *_ in parts}
        alive_fams = {}
        for fam, keys in families.items():
            keys = [k for k in keys if k in key_set]
            if not keys:
                continue
            live = [k for k in keys if _skill_value(k, metrics) is not None]
            if live:
                alive_fams[fam] = (live, keys)
        if len(alive_fams) >= 2:
            pass
        elif len(alive_fams) == 1:
            fam, (live_one, keys_one) = next(iter(alive_fams.items()))
            others = [f for f, keys in families.items()
                      if f != fam and any(k in key_set for k in keys)]
            if any(f not in absent for f in others):
                # 另一族在源级可用却在本格全缺 → 半截证据
                return None
            if len(live_one) < len(keys_one):
                return None
        else:
            return None

    num = den = 0.0
    w_map = (PRECIP_SCALE_NORM.get(str(track).lower(), {})
             if (families is not None and (SCORE_SCHEME in SKILL_SCHEMES)) else {})
    for key, w, *_rest in parts:
        s = _skill_value(key, metrics)
        if s is None:
            continue
        # D3（skill-v6）：族内按标定期跨源离散度归一，使**方差份额 ≈ 名义权重**。
        # 为什么必须归一：子项对维度分的方差贡献 ∝ (w_i·sd_i)²，名义权重相同
        # 但 sd 差 4.3 倍时，实测份额会偏离名义 2 倍以上（实测 amt_skill 小时轨
        # 2.14×、日轨 1.75×，均越过 SCORING.md B3 自定的 1.5× 上限）。
        # `PRECIP_SCALE_NORM` 存 (标定 sd / 名义份额)，全榜冻结、不进当期数据。
        w = w * w_map.get(key, 1.0)
        num += w * s
        den += w
    if den <= 0:
        return None
    if min_weight_frac is not None and min_weight_frac > 0:
        # 门槛比较的是**名义份额**：归一因子只改族内话语权，不该改"证据够不够"
        # 的判定（否则一个 sd 大的子项会顺手把门槛放松）。
        total = math.fsum(w for _k, w, *_r in parts)
        if den < min_weight_frac * total:
            return None
    return float(num / den)


def _weighted_skill(parts, metrics: dict, require_key: str | None = None) -> float | None:
    """技能变量加权平均 → 原始线性技能指数 `50 + 50·s`（可为负，不裁剪）。

    skill-v3 兼容路径；skill-v4 的锚点门与扣分项在 `temp_score`/`precip_score`
    里显式组合，避免把“有界化”和“扣分预算”混进同一个旧函数。
    """
    s = _skill_mean(parts, metrics, require_key=require_key)
    return None if s is None else float(50.0 + 50.0 * s)


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _q_mbe(t: dict) -> float | None:
    """MBE 扣分：只罚“比气候参照更偏”的系统偏差；参照处恒为 0。"""
    ref = t.get("ref") or {}
    mbe = t.get("mbe")
    mbe_ref = ref.get("mbe_ref")
    rmse_ref = ref.get("rmse_ref")
    if mbe is None or mbe_ref is None or rmse_ref is None:
        return None
    return _clip01((abs(float(mbe)) - abs(float(mbe_ref)))
                   / max(float(rmse_ref), 0.1))


def _q_slope(t: dict) -> float | None:
    """幅度扣分：只罚“比参照幅度更失准”；斜率 ≤0 记最差。"""
    ref = t.get("ref") or {}
    slope = t.get("slope")
    if slope is None:
        return None
    slope = float(slope)
    if slope <= 0:
        return 1.0
    slope_ref = ref.get("slope_ref")
    if slope_ref is None:
        return None
    slope_ref = float(slope_ref)
    if slope_ref <= 0:
        return _clip01(abs(math.log2(slope)) / 3.0)
    return _clip01(max(0.0, abs(math.log2(slope))
                       - abs(math.log2(slope_ref))) / 3.0)


def _q_fbias(p: dict) -> float | None:
    """降水频率校准扣分：BIAS=1 → 0；2 倍 → 1/3；8 倍或 0 → 1。"""
    v = p.get("bias")
    if v is None:
        return None
    v = float(v)
    if v <= 0:
        return 1.0
    return _clip01(abs(math.log2(v)) / 3.0)


def _weighted_penalty(items) -> float:
    """扣分项按可用性加权；全部缺失 → 0（不凭空制造惩罚）。"""
    num = den = 0.0
    for q, w in items:
        if q is None:
            continue
        num += float(w) * float(q)
        den += float(w)
    return float(num / den) if den else 0.0


def skill_display(x):
    """展示映射，NaN 传播。

    skill-v3/v4：下半段指数压缩（50→0 的衰减，纯展示）。
    skill-v5：**冻结仿射** `g(x)=clip(50+γ(x−50),0,100)`——只有一次线性变换和
    端点截断，因此 `g(αT+(1−α)P)=αg(T)+(1−α)g(P)` 严格成立（截断区除外）。
    这正是"综合分与两维列可逐位复算"的前提；指数映射会破坏该恒等式。
    """
    arr = np.asarray(x, dtype=float)
    if (SCORE_SCHEME in SKILL_SCHEMES):
        with np.errstate(invalid="ignore"):
            out = 50.0 + float(SCORE_V5_DISPLAY_GAIN) * (arr - 50.0)
        out = np.clip(out, 0.0, 100.0)
        return np.where(np.isnan(arr), np.nan, out).item() \
            if out.ndim == 0 else out
    with np.errstate(invalid="ignore"):
        lower = 50.0 * np.exp(-SCORE_SKILL_K * (50.0 - arr) / 50.0)
        out = np.where(arr >= 50.0, arr, lower)
    out = np.clip(out, 0.0, 100.0)
    out = np.where(np.isnan(arr), np.nan, out)
    return float(out) if out.ndim == 0 else out


def _clamp100(v: float) -> float | None:
    # 非有限值显式拒收（第四轮 P2-5）：Python 的 min/max 遇 NaN 会返回边界值
    # （min(100.0, nan)==100.0），NaN/inf 曾被映射成满分并照常计入权重分母
    if v is None or not math.isfinite(v):
        return None
    return max(0.0, min(100.0, v))


def _weighted_score(parts, metrics: dict,
                    min_weight_frac: float | None = None) -> float | None:
    """按 (键, 权重, …, 换算函数) 表加权平均；缺项不计并按剩余权重归一。

    min_weight_frac：降水分专用的"最小存活权重"证据门槛（None = 不设门槛；
    温度维 8 项在样本存在时恒可算，永远轮不到这个通道）。设了它时，**换算后
    仍有效**的子分权重之和（den，与 stats._score_from_parts 同口径累加）低于
    名义总权重 × 该比例 ⇒ 整个维度判缺测（None），不重归一。

    这不是对"缺项按剩余权重归一"的否定，而是把它收窄到它本来正确的场景：
    归一对"这项指标对该源不存在"是对的；但对"这一整批指标都因为**该桶没有
    可评的降水事件**而算不出来"是灾难——剩下的 2/7 项被抬成 100% 话语权、
    产出满分降水分，等于把半个证据当整个用（score_review_proposal §2 P8；
    与 _mean2"缺一即缺"的 MSN 教训同一条原理，只是发生在指标层面）。
    """
    num = den = 0.0
    total = math.fsum(w for _k, w, *_r in parts) if min_weight_frac is not None else 0.0
    for key, w, _label, _map, fn in parts:
        v = metrics.get(key)
        if v is None:
            continue
        c = _clamp100(fn(v))
        if c is None:          # 换算后非有限 = 缺项，按剩余权重归一
            continue
        num += w * c
        den += w
    if not den:
        return None
    if (min_weight_frac is not None and min_weight_frac > 0
            and den < min_weight_frac * total):
        return None            # 存活证据不足门槛：整维缺测，绝不重归一（P8）
    # **未缩放的原始维度分**：名次、显著性、bootstrap 全在这把尺上算。
    # 0~100 的"看起来拉开"由展示层统一施加（display_dim_score），不再混进评分
    # 管道——缩放若在缺项归一/截断/维度合成之前施加，一旦截断就不再是"纯展示"，
    # 可能改变名次（2026-10-31 第一性原理复核 P0-3）。
    return round(float(num / den), 2)


def _mean_or_none(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def _mean2(a: float | None, b: float | None) -> float | None:
    """两值各半的均值：任一为 None 即 None（缺一即缺，不做"半截均值"）。

    与 _mean_or_none 的区别：后者对"缺项"取剩余均值——那适合"同一维度的
    缺项按剩余权重归一"，不适合"两个互不等价的口径各占一半"的合成——
    只剩一个口径时还叫"各半均值"就是把半个证据当整个用（MSN 教训）。
    """
    return round((a + b) / 2, 2) if a is not None and b is not None else None


def display_dim_score(raw: float | None) -> float | None:
    """原始维度分 → 展示分值（**只用于展示**，不参与名次/显著性/CI 计算）。

    slope-v2：gain 由 config `eval.score_index_gain` 标定（P99.5 → 软上限 98）。
    skill-v3/v4：上半段原样、下半段指数压缩；50=无技巧，100=完美。
    """
    if raw is None:
        return None
    if is_unified_family():
        return round(float(raw), 2)
    if SCORE_SCHEME in SKILL_SCHEMES:
        return round(float(skill_display(raw)), 2)
    return round(float(_stats.index_gain(raw)), 2)


def display_composite_score(raw: float | None) -> float | None:
    """原始综合分 → 展示分值（**只用于展示**）；排名与 CI 走未缩放原始分。

    slope-v2：`score_composite_gain` 总展示增益（P99.5 → 98）。
    skill-v3/v4：同 `skill_display`，50=两维平均无技巧。
    """
    if raw is None:
        return None
    if is_unified_family():
        return round(float(raw), 2)
    if SCORE_SCHEME in SKILL_SCHEMES:
        return round(float(skill_display(raw)), 2)
    return round(float(_stats.composite_gain(raw)), 2)


def display_ci(ci: list[float] | tuple[float, ...] | None) -> list[float] | None:
    """bootstrap 的原始 CI 端点 → 展示刻度（与 display_composite_score 同一映射）。"""
    if not ci:
        return None
    if is_unified_family():
        return [None if v is None else round(float(v), 2) for v in ci]
    if SCORE_SCHEME in SKILL_SCHEMES:
        return [None if v is None else round(float(skill_display(v)), 2)
                for v in ci]
    return [None if v is None else round(float(_stats.composite_gain(v)), 2)
            for v in ci]


def _track_mean(a: float | None, b: float | None,
                daily_track_weight: float) -> float | None:
    """两轨合成：小时轨权重 1、日轨权重 `daily_track_weight`，缺一即缺。

    `daily_track_weight=0.5` 即 2:1；=1.0 退化为旧口径"两轨各半"。只用于
    **跨轨**合成（总榜 / 综合天榜 / 趋势 all），单轨榜与单维内合成不受影响。
    两轨缺一即缺——与 `_mean2` 同一条纪律，不给"半截证据"留位置。
    """
    if a is None or b is None:
        return None
    return round((a + daily_track_weight * b) / (1.0 + daily_track_weight), 2)


def _composite_score(ts: float | None, ps: float | None) -> float | None:
    """原始**技能综合分 S**：α 加权平均，**未缩放**。缺一即缺。

    S 是绝对尺度：50=两维都打平同类朴素参照，100=两维都完美。它回答
    "这家整体有多准"，喂给 §02 走势图，不做任何桶内标准化。

    名次另用 `_rank_contributions` 的 R（桶内 z 分）：线性平均的方差份额
    由两维离散度决定（实测 0.75~0.85 : 0.12~0.16），α 只在**刻度**上成立、
    不在名次方差上成立；把两套语义塞进一个数正是文档 AX3 禁止的"一号两义"。
    """
    if ts is None or ps is None:
        return None
    if (SCORE_SCHEME in SKILL_SCHEMES):
        a = float(SCORE_COMPOSITE_ALPHA)
        return round(a * float(ts) + (1.0 - a) * float(ps), 2)
    return _mean2(ts, ps)


def _shrunk_bucket_sd(sd_b: float, n_models: float, prior_sd: float) -> float:
    """桶内 sd 的收缩与下限：切断参赛集合依赖 + 防偶然窄桶放大 z。

    σ²_shrunk = (n·σ_b² + n0·σ_prior²)/(n+n0)，再取
    max(σ_shrunk, σ_prior·SCORE_BUCKET_SD_FLOOR_FRAC)。
    n_models 是同台家数；n0 是冻结先验样本量（默认 5）。
    """
    sd_b = float(sd_b)
    prior = max(float(prior_sd), 1e-9)
    n = max(float(n_models), 0.0)
    n0 = max(float(SCORE_BUCKET_SD_PRIOR_N), 0.0)
    var = ((n * sd_b * sd_b + n0 * prior * prior) / (n + n0)
           if (n + n0) > 0 else prior * prior)
    return max(math.sqrt(max(var, 0.0)),
               prior * float(SCORE_BUCKET_SD_FLOOR_FRAC))


def _reference_profile(panel: dict, blocks: list[dict],
                       hourly_days: int, daily_days: int) -> dict:
    """参照自身的难度曲线：逐天桶发布 rmse_ref / acc2_ref 中位数与参照类型。

    为什么必须发布：参照不是"真值"，它自己也有一份误差。旧口径下这份误差随
    lead 从 2.13°C 升到 4.60°C（技能分被参照退化机械抬高），页面却只显示
    "技能分"。把参照误差曲线与技能曲线并列，读者才能回答"长时效的高分是
    模型变准了，还是参照变差了"。
    """
    out: dict[str, list[dict]] = {"hourly": [], "daily": []}
    for track, days in (("hourly", hourly_days), ("daily", daily_days)):
        per_day: dict[int, list[dict]] = defaultdict(list)
        for b in blocks:
            cells = (panel["cells"].get(b["key"]) or {}).get(track) or {}
            for by_b in cells.values():
                for day_s, cell in by_b.items():
                    try:
                        day = int(day_s)
                    except (TypeError, ValueError):
                        continue
                    t = cell.get("t") or {}
                    halves = [t] if track == "hourly" else [
                        t.get("max") or {}, t.get("min") or {}]
                    for half in halves:
                        ref = half.get("ref") or {}
                        if ref.get("rmse_ref") is not None:
                            per_day[day].append(ref)
        rows = []
        for day in range(1, days + 1):
            vals = per_day.get(day) or []
            if not vals:
                continue
            rmse = [float(r["rmse_ref"]) for r in vals
                    if r.get("rmse_ref") is not None]
            acc = [float(r["acc2_ref"]) for r in vals
                   if r.get("acc2_ref") is not None]
            types: dict[str, int] = defaultdict(int)
            for r in vals:
                types[str(r.get("ref_type") or "unavailable")] += 1
            acc_med = (round(float(np.median(acc)), 2) if acc else None)
            a_ref = (float(np.median(acc)) / 100.0 if acc else None)
            slope_ratio = (round(a_ref / (1.0 - a_ref), 3)
                           if a_ref is not None and 0.0 < a_ref < 1.0 else None)
            rows.append({
                "day": day,
                "cells": len(vals),
                "rmse_ref_median": (round(float(np.median(rmse)), 3)
                                    if rmse else None),
                "acc2_ref_median": acc_med,
                # B7：命中项软压缩的斜率比 a_ref/(1−a_ref)（上/下侧斜率之比）
                "hit_slope_ratio": slope_ratio,
                "ref_type_counts": dict(sorted(types.items())),
            })
        out[track] = rows
    return out


def _pooled_reliability(values: np.ndarray) -> float:
    """无块轴时（全窗口分时效榜）的池化 ρ：把各天桶当作重复测量。"""
    return _stats.icc1_reliability(np.asarray(values, dtype=float))


def _bucket_absolute_rows(items: list[tuple]) -> dict:
    """skill-v8 的分榜合成：{key: (C, t_c, p_c, basis)}，**不依赖同台家数**。

    每个源都在绝对技能尺上得到自己的分；单维源照常给出该维贡献，但
    综合分 C 仅在两维齐备时非空（`basis != "both"` 的行走不到综合名次）。
    """
    n = len(items)
    if n == 0:
        return {}
    T = np.array([[np.nan if t is None else float(t)] for _k, t, _p in items])
    P = np.array([[np.nan if p is None else float(p)] for _k, _t, p in items])
    # 单维不产生综合分：贡献列照常可见，C 为 None（页面 —），
    # 由 `basis` 说明是哪一维。
    got = _stats.composite_from_skill(
        T, P, alpha=float(SCORE_COMPOSITE_ALPHA), require_both=True)
    out: dict = {}
    for i, (k, *_rest) in enumerate(items):
        vals = (got["rank_score"][i, 0], got["temp_contrib"][i, 0],
                got["precip_contrib"][i, 0])
        nums = tuple(None if not np.isfinite(float(v)) else round(float(v), 2)
                     for v in vals)
        out[k] = nums + (str(got["basis"][i, 0]),)
    return out


def temp_score(t: dict, absent_families: set[str] | None = None) -> float | None:
    """温度原始分。

    slope-v2：4 族 8 项按 `TEMP_SCORE_PARTS` 加权，缺项按剩余权重归一。
    skill-v3：5 项技能变量先在 s 上加权，返回 `50+50s`（可为负，不裁剪）。
    skill-v4/v5：5 项正向技能 + 温度锚点门（至少一个误差/命中项存活），再扣
    MBE/slope 校准项（最多 λ_temp×50 分）；skill-v5 的 s 走软压缩与对称命中。

    `absent_families`（B4）：该源在整面板结构性缺席的族。若幅度族缺席，
    `require_any` 不再强制幅度项（只 r_anom 撑整维）；若形态族缺席，幅度族
    可单族全员存活出分。源级可用但本格缺 → 仍判半截证据。
    """
    absent = set(absent_families or ())
    if SCORE_SCHEME == "skill-v3":
        return _weighted_skill(TEMP_SKILL_PARTS, t)
    if SCORE_SCHEME == "skill-v4":
        s = _skill_mean(TEMP_SKILL_PARTS, t,
                        require_any=("rmse", "mae", "acc1", "acc2"))
        if s is None:
            return None
        q = _weighted_penalty(((_q_mbe(t), 0.60), (_q_slope(t), 0.40)))
        return float(50.0 + 50.0 * (s - SCORE_PENALTY_LAMBDA_TEMP * q))
    if (SCORE_SCHEME in SKILL_SCHEMES):
        # 对称化（发现 15）：温度维不再有 MBE/slope 扣分预算，与降水维
        # （BIAS 只披露）对称。MBE/slope 仍作为属性列随行披露。
        # 证据族门（2026-11 B4）：族在源级可用、本格缺 → 半截证据判缺测；
        # 族在源级不可用（结构性缺席）→ 允许剩余族全员存活出分。
        amp_absent = "误差幅度/命中" in absent
        s = _skill_mean(
            TEMP_SKILL_PARTS, t,
            require_any=(None if amp_absent
                         else ("rmse", "mae", "acc1", "acc2")),
            families=TEMP_SKILL_FAMILIES, absent_families=absent)
        return None if s is None else float(50.0 + 50.0 * s)
    return _weighted_score(TEMP_SCORE_PARTS, t)


def daily_temp_score(md: dict, absent_families: set[str] | None = None) -> float | None:
    """日榜的温度维得分：日最高与日最低**两个量**各自的 temp_score 再取平均。

    为什么是两个量的平均而不是合并成一个序列：日最高与日最低是日预报的两个独立
    交付量——一家可能把午后峰值估得很好、却系统性低估夜间辐射降温的最低值。
    混成一个序列会让两者相互遮盖；分别给分再平均，则任一端失准都要赔分。

    为什么两者缺一就判该维无结论（而不是按剩余一半给分）：只凭容易那一半给分，
    等于把半个证据当整个证据用——这正是本项目反复堵住的洞（对照 MSN 凭纯温度
    分坐上"综合冠军"那次教训）。日预报承诺的就是这两个数。
    """
    mx = (md or {}).get("max") or {}
    mn = (md or {}).get("min") or {}
    hi, lo = (temp_score(mx, absent_families=absent_families),
              temp_score(mn, absent_families=absent_families))
    if hi is None or lo is None:
        return None
    return round((hi + lo) / 2, 2)


# 日温度维的**复算**指标集：slope-v2（归档口径）的日温度分恰好是这 8 项的
# 纯函数——render 的 lbtemp 分半块以此发布，"发布分可由分半指标逐位复算"
# 的复算不变量（_verify_daily_temp_halves）也以此对账。
_DAILY_TEMP_RECON_KEYS = ("acc2", "acc1", "rmse", "mae", "mbe", "r",
                          "slope", "mbe_bdisp")
# 日温度维的**显示**指标集：日最高/最低是两个独立交付量，各算一份全量指标，
# 显示时逐项取均值（纪律见 daily_temp_view）。总榜的单项指标列与 acc2/rmse
# 走同一条路，新增指标时这里与 _track_matrices 同步扩。
# 2026-11 全指标披露补齐：r_anom（异常相关）是 skill-v5 温度维 20% 权重的
# 入分项，此前只在评分路径里使用、榜面与分半视图都看不到——入分指标必须
# 逐源可见（与 rmse/mae 同一纪律），故进显示集。它**不进**上面的复算集：
# 分半复算块的内容由"复算需要什么"定义（skill 口径还缺 ref，本来就不可
# 复算），r_anom 的分半值改经 §03 的日最高/最低指标矩阵披露。
_DAILY_TEMP_VIEW_KEYS = _DAILY_TEMP_RECON_KEYS + ("r_anom",)


def daily_temp_view(md: dict) -> dict:
    """日温度维的显示视图（各指标取日最高/最低两量的均值，样本数取同源的一侧）。

    指标列与 daily_temp_score 同纪律（第四轮 P2-7）：max/min **缺一即缺**——
    旧实现用"缺项取剩余"，一行可以 temp_score=None（判死）而同一行 acc2 有值，
    给"半截证据"留了展示位。2026-10 起视图扩到温度全部已评测指标（总榜的
    单项指标列与 acc2/rmse 同一张设计），均值纪律逐项不变。
    """
    mx = (md or {}).get("max") or {}
    mn = (md or {}).get("min") or {}
    out = {k: _mean2(mx.get(k), mn.get(k)) for k in _DAILY_TEMP_VIEW_KEYS}
    out["n"] = mx.get("n") or mn.get("n") or 0
    return out


def daily_temp_halves_view(md: dict) -> dict:
    """日温度维的**分半**视图：日最高/日最低各留一份全量指标，不做均值合成。

    daily_temp_view（上方）逐项取两量均值，服务于"这一行指标列"；但它回答不了
    "温度分这行怎么算出来的"——daily_temp_score 是**两个各自过换算、各自过技能
    缩放的分数**再取均值，不是"合并序列的分数"。mbe 的子分换算走 |v|（
    _conv_dev 的 mbe 分支），最高/最低偏差异号时两半的 100−|mbe|λ 各自独立，
    显示列的"均值 mbe"却让两半的偏差相互抵消——只照均值列复算的读者永远
    对不上温度分（score_review_proposal P2 实测：全窗口 mean|Δ|=1.36、
    max|Δ|=8.28，异号格 3.26 vs 同号格 0.66）。这是当初为了堵"站间 MBE
    抵消"而加 mbe_bdisp 的同一个坑，在 max/min 维度的**显示层**复现。

    所以分半视图把两半的复算指标**原样**发布（键集即 _DAILY_TEMP_RECON_KEYS，
    精度同 temp_metrics 的计算精度、不做二次取整——任何"发布时再取整"都会给
    复算引入舍入差，把核对从"逐位相等"放松成"近似成立"，披露就不再可判准）。
    消费端：report/render.py 的 lbtemp 内联块 + 复算不变量（_verify_daily_
    temp_halves）以本字段为唯一数据源；日榜行（_track_lead_boards 的 daily 轨）
    随行发布。小时轨没有分半语义，不发布。r_anom 属显示集不入此块（skill 口径
    复算还缺 ref，发了也复算不了；其分半值走 §03 的日最高/最低矩阵）。
    """
    mx = (md or {}).get("max") or {}
    mn = (md or {}).get("min") or {}
    return {
        "max": {k: mx.get(k) for k in _DAILY_TEMP_RECON_KEYS},
        "min": {k: mn.get(k) for k in _DAILY_TEMP_RECON_KEYS},
        "n": mx.get("n") or mn.get("n") or 0,
    }


def _precip_evidence_family_ok(parts, metrics: dict,
                               families: dict[str, tuple[str, ...]] | None = None,
                               absent_families: set[str] | None = None) -> bool:
    """降水维是否拥有**足够独立的证据族**（P8 与结构缺失的分界）。

    规则（先看族、再看权重）：
      * 两族及以上有存活证据 → 可评；
      * 只有一族：若另一族在**源级可用** → 半截证据，判缺测；
        若另一族**结构性缺席**（该源从不提供该族任一指标）→ 该族必须全员
        存活才可评（B4：结构性缺席应在源级判定，而不是从单格缺项反推）。
    """
    absent = set(absent_families or ())
    structural = absent_families is not None
    if families is None:
        families = {}
        for key, _w, _label, _map, _fn in parts:
            fam = ("晴雨判别" if key in ("ets", "pod", "far")
                   else "雨量精度" if key == "amt_mae" else "雨强分辨力")
            families.setdefault(fam, []).append(key)
    key_set = {k for k, *_ in parts}
    fam_map = {fam: [k for k in keys if k in key_set]
               for fam, keys in families.items()}
    alive = {fam: [k for k in keys if metrics.get(k) is not None]
             for fam, keys in fam_map.items()}
    alive_fams = {fam: ks for fam, ks in alive.items() if ks}
    if len(alive_fams) >= 2:
        return True
    if len(alive_fams) == 1:
        fam, keys = next(iter(alive_fams.items()))
        if structural:
            others = [f for f in fam_map if f != fam and fam_map[f]]
            if any(f not in absent for f in others):
                return False
            return len(keys) == len(fam_map[fam])
        # 旧口径（slope-v2 / 无源级上下文）：单族必须成员完整且 ≥2 项
        return len(keys) >= 2 and len(keys) == len(fam_map[fam])
    return False


def precip_score(p: dict, absent_families: set[str] | None = None,
                 track: str = "hourly") -> float | None:
    """降水分（原始 0~100）：3 族 5 项按 PRECIP_SCORE_PARTS 权重加权，缺项按剩余
    权重归一——但整维存活权重低于 **precip_min_surviving_weight**（缺省 0.5，
    config 可调）的格判缺测（None），不重归一。

    **两种缺失必须分开处理（score_review_proposal §2 P8，2026-10-18 修）**：

    1. "这项指标对该源不存在"——例如某个源没跑雨强分档。重归一是对的：该指标
       对谁都没提供证据，剩下指标各归其位。
    2. "这一整批指标都因为**该桶没有可评降水事件**而算不出来"——5 项里的
       ets/pod/far/grade_ets（共 0.75 权重）需要真实降水事件（命中/漏报/
       空报、各雨强档），amt_mae 只需要 Σ实况雨量 > 0。一个"整桶只有
       一两场不达标小雨"的格，4 个事件指标集体缺席、只剩 0.25 权重的雨量精度
       被重归一成 100% 话语权——这不是"指标不存在"，是**证据**不存在；重归一
       等于把半个证据当整个用（_mean2 对温度两侧"缺一即缺"的同一原理，MSN
       教训在指标层面的复现）。实测它把没有降水可评能力格送上了分时效榜
       第 1/2 名（P8）。修法就是本门槛：存活权重占比 < 0.5 ⇒ None。

    在评分轨道上 gbounds/kind 恒传入、5 项恒以同一份样本计算，故**任何缺项
    都是证据性缺项**——不存在"结构性不存在"的指标；缺项几乎总是聚集在事件
    四项上，权重占比门槛恰好把这两类情形分开（缺 grade_ets 一项 → 0.80 存活，
    照旧归一；缺事件四项 → 0.25 存活，判缺测）。门槛实现在 _weighted_score，
    并与 bootstrap 的 stats._score_from_parts 共用同一全局门槛值（同一把尺）。
    """
    if SCORE_SCHEME == "skill-v3":
        # ETS 是降水维的锚点：缺失（无雨事件）→ 整维 None，绝不允许
        # “只剩 amount/grade”凑一个降水分。
        return _weighted_skill(PRECIP_SKILL_PARTS, p, require_key="ets")
    if SCORE_SCHEME == "skill-v4":
        # ETS 仍是锚点；频率校准 BIAS 只做扣分项（最多 λ_precip×50 分），
        # 不与 ETS 重复计权。
        s = _skill_mean(PRECIP_SKILL_PARTS, p, require_key="ets")
        if s is None:
            return None
        q = _q_fbias(p)
        return float(50.0 + 50.0 * (
            s - SCORE_PENALTY_LAMBDA_PRECIP * (0.0 if q is None else q)))
    if (SCORE_SCHEME in SKILL_SCHEMES):
        # P1-4：BIAS 是 POD/(1−FAR) 的恒等式函数，与 ETS 同源；再扣一次
        # 是重复计罚，且 |log₂BIAS|/3 在实际区间几乎全员同罚、无区分度。
        # BIAS 与 CI 保留为披露列，不再占降水分预算。
        #
        # P8 证据门（2026-11 接回）：v5 分支此前在 return 前没有调用族门槛，
        # 于是"ETS 存活、其余三项缺失"的格把 50% 权重重归一成 100%。
        # B4：族门按**源级结构性缺席**判定；判别族在源级缺席时，雨量族可
        # 单独撑起整维（不再被 require_key="ets" 一刀切）。
        absent = set(absent_families or ())
        if not _precip_evidence_family_ok(
                PRECIP_SKILL_PARTS, p, families=PRECIP_SKILL_FAMILIES,
                absent_families=absent):
            return None
        require_ets = ("晴雨判别/雨强分档" not in absent)
        # 判别族在源级结构性缺席时，P8 的"存活权重 ≥50% 名义总权重"没有意义：
        # 名义总权重里 60% 的指标该源从不提供；剩余雨量族本身是 proper 的相对
        # MAE，不会出现"事件指标集体消失"的半截证据。
        mfw = (None if "晴雨判别/雨强分档" in absent
               else _stats.PRECIP_MIN_WEIGHT_FRAC)
        s = _skill_mean(PRECIP_SKILL_PARTS, p,
                        require_key=("ets" if require_ets else None),
                        min_weight_frac=mfw,
                        families=PRECIP_SKILL_FAMILIES,
                        absent_families=absent,
                        track=track)
        return None if s is None else float(50.0 + 50.0 * s)
    gate = _stats.PRECIP_MIN_WEIGHT_FRAC
    if gate and gate > 0:
        # 独立证据族门槛（2026-11）：只看权重总和会把"ets+far 缺 pod"这种
        # **半截族**当成有效证据。这里显式检查：若只有一个族有存活证据，
        # 该族必须成员完整且 ≥2 项，否则整维缺测。
        fam_ok = _precip_evidence_family_ok(PRECIP_SCORE_PARTS, p)
        if not fam_ok:
            return None
        # 族规则已通过时**不再叠加权重门槛**：结构性缺失（某个族整族没有
        # 产品）会让存活权重天然偏低，但它不是"证据不足"。权重门槛只在
        # 族规则无法判定时作为兜底——本函数已在上面用族规则给出结论，
        # 因此这里传 0（关闭）避免两条判据互相打架。
        return _weighted_score(PRECIP_SCORE_PARTS, p, min_weight_frac=0)
    return _weighted_score(PRECIP_SCORE_PARTS, p, min_weight_frac=gate)


def overall_score(t: dict, p: dict) -> float | None:
    """原始综合分：温度分与降水分的均分，**缺一即缺**（未缩放）。

    2026-10-05 起改用 _mean2 语义（第一性原理审查 P3-6）：旧实现 _mean_or_none
    会在缺一维时把另一维**原样**当综合分返回——那正是 MSN"纯温度分当综合分"
    的老洞。当前三处榜单调用点都显式传 score= 覆盖，洞未实际触发，但本函数是
    _board_row 的默认值，未来任何新调用点忘了覆盖就会复活。堵在源头。
    2026-10-31：展示层增益移出评分管道（display_composite_score 单独施加）。
    """
    return _composite_score(temp_score(t), precip_score(p))



TRACKS = ("hourly", "daily")
TRACK_LABELS = {"hourly": "小时榜", "daily": "日榜", "all": "总榜"}
# 分辨率层三张榜的固定顺序：总榜打头（默认视图），其后是两条分轨
_BOARD_ORDER = ("all", "hourly", "daily")


def track_cells(track: str, t: dict, p: dict) -> tuple[float | None, ...]:
    """该（模型, 天桶）在指定分辨率轨道上的 (综合分, 温度分, 降水分)。

    缺任一维则全 None——单维分不是综合分，不进任何 align 后的榜
    （MSN 曾凭纯温度分坐上综合冠军的教训）。
    """
    if track == "daily":
        ts = daily_temp_score(t)
    else:
        ts = temp_score(t)
    ps = precip_score(p)
    if ts is None or ps is None:
        return (None, None, None)
    # 此处 ts/ps 均非 None；综合分 = 两维各半，未缩放（展示层再施加增益）。
    return (_composite_score(ts, ps), ts, ps)


# ----------------------------------------------------------------- 有效样本量
def _n_eff_temp(recs: list[dict]) -> int | None:
    """温度误差序列的有效样本量（按站独立估计后求和，再扣掉跨站相关）。

    同一有效时刻会被多个起报覆盖（评估把每个 (起报, 有效时刻) 记为一条样本，
    这是指标口径）；自相关必须沿"时刻"单序列估计，故同一有效时刻只保留
    最新一版起报（最小 lead）的误差——同一预报值重复出现会人为抬高 ρ₁。

    同时把各站的**时刻键**一并传入：`n_eff_from_station_series` 要靠公共时刻
    估计跨站相关 ρ̄，再按 1+(k−1)ρ̄ 折算。只做时间维自相关校正（旧口径）会把
    4 个由同一批天气系统驱动的站当成 4 份独立信息，n_eff 高估约 1.7 倍（P0-4）。
    （累积逻辑内联自 `_min_lead_bucket`，顺序语义逐位一致；热路径免两次闭包
    调用。）
    """
    by: dict[tuple[str, str], tuple[int, float]] = {}
    for r in recs:
        o = r["temp_obs"]
        if o is None:
            continue
        f = r["temp_fcst"]
        if f is None:
            continue
        key = (r["station"], r["valid_iso"])
        ld = r["lead"]
        cur = by.get(key)
        if cur is None or ld < cur[0]:
            by[key] = (ld, f - o)
    if not by:
        return None
    per: dict[str, dict[str, tuple[int, float]]] = {}
    for (st, t), v in by.items():
        d = per.get(st)
        if d is None:
            d = per[st] = {}
        d[t] = v
    series: dict[str, list] = {}
    times: dict[str, list] = {}
    for sid, d in per.items():
        items = sorted(d.items())
        times[sid] = [t for t, _x in items]
        series[sid] = [err for _t, (_lead, err) in items]
    return _stats.n_eff_from_station_series(series, times)


def _rain_evidence_by_model(models: list[str], by_model: dict[str, list[dict]],
                            daily_by_model: dict[str, list[dict]],
                            thr_hourly: float, thr_daily: float,
                            *, pt: "PairTable | None" = None) -> dict[str, dict]:
    """每个源的降水事件证据量（P8 第 3 条的落地，2026-10-23）。

    为什么不能拿 n_eff 当证据量：`_n_eff_rain` 数的是"雨/无雨判定"的**自相关
    折减后样本数**，干燥小时占绝对多数。一个只覆盖 11 天、只有 14 个 ≥1mm/h
    观测事件的源，仍能凭 1,068 个"判定"通过 `min_board_neff=30`——门槛量的是
    样本量，不是**降水事件证据量**。这里直接按（站, 时刻）/（站, 日）去重数
    真实事件：同一场雨被多轮起报覆盖时只算一次，绝不让抓取频率冒充证据。

    返回 {model: {"rain_events_h": 观测 ≥thr_hourly 的独立站-小时数,
                  "rain_events_fcst_h": 预报 ≥thr_hourly 的独立站-小时数,
                  "rain_days_d": 观测日雨量 ≥thr_daily 的独立站-日数,
                  "rain_days_fcst_d": 预报日雨量 ≥thr_daily 的独立站-日数}}
    """
    out: dict[str, dict] = {}
    # 列式快路径：事件计数只依赖 (站, 时刻) 的唯一性，正好是 PairTable 的列能
    # 直接给出的事实。旧实现对 270 万条记录做了 4 次全量集合推导（3.1 s），
    # 换成年份无关的 np.unique 后逐模型一次排序即可。
    use_pt = pt is not None and pt.h_time.dtype.kind in ("i", "u")

    def _n_uniq(st, tk, mask) -> int:
        """站编码 << 32 | 时刻键 → 唯一（站, 时刻）对数；时刻键恒小于 2^32。"""
        return int(np.unique((st[mask] << 32) | tk[mask]).size)

    for mi, m in enumerate(models):
        # 只数**两侧都有值**的配对事件：观测有雨但该源没有预报值的时刻，不构成
        # "这个源被验证到的一场雨"的证据（与评分入样的配对口径一致）。
        if use_pt:
            h_idx = pt.hourly_scored(mi)
            h_ok = pt.h_rain_ok[h_idx]
            h_idx = h_idx[h_ok]
            st_h = pt.h_station[h_idx].astype(np.int64)
            t_h = pt.h_time[h_idx].astype(np.int64)
            o_h = pt.h_rain_o[h_idx]
            f_h = pt.h_rain_f[h_idx]
            d_all = pt.daily_model(mi)
            d_idx = d_all[pt.d_rain_ok[d_all]]
            st_d = pt.d_station[d_idx].astype(np.int64)
            t_d = pt.d_day[d_idx].astype(np.int64)
            o_d = pt.d_rain_o[d_idx]
            f_d = pt.d_rain_f[d_idx]
            obs_h = _n_uniq(st_h, t_h, o_h >= thr_hourly)
            fc_h = _n_uniq(st_h, t_h, f_h >= thr_hourly)
            obs_d = _n_uniq(st_d, t_d, o_d >= thr_daily)
            fc_d = _n_uniq(st_d, t_d, f_d >= thr_daily)
        else:
            paired_h = [r for r in by_model.get(m, [])
                        if r.get("bucket", 0) >= 1
                        and r.get("rain_obs") is not None
                        and r.get("rain_fcst") is not None]
            obs_h = len({(r["station"], r["valid_iso"]) for r in paired_h
                         if r["rain_obs"] >= thr_hourly})
            fc_h = len({(r["station"], r["valid_iso"]) for r in paired_h
                        if r["rain_fcst"] >= thr_hourly})
            paired_d = [r for r in daily_by_model.get(m, [])
                        if r.get("rain_obs") is not None
                        and r.get("rain_fcst") is not None]
            obs_d = len({(r["station"], r["valid_day"]) for r in paired_d
                         if r["rain_obs"] >= thr_daily})
            fc_d = len({(r["station"], r["valid_day"]) for r in paired_d
                        if r["rain_fcst"] >= thr_daily})
        out[m] = {"rain_events_h": obs_h, "rain_events_fcst_h": fc_h,
                  "rain_days_d": obs_d, "rain_days_fcst_d": fc_d}
    return out


def _rain_evidence_note(name: str, ev: dict, min_events: int, min_days: int,
                        thr_hourly: float, thr_daily: float,
                        tracks: tuple[str, ...] | None = None) -> tuple[bool, str]:
    """该榜的降水证据是否不足，以及给读者看的具体原因。

    `all` 榜默认同时受小时事件与日雨日两道门约束；`hourly` / `daily` 各受一道。
    **tracks 显式给出本榜实际存在的轨道**（总榜在数据太薄时会退化成单轨，
    此时缺失的那条轨道是"结构性没有"，不是"证据不足"——再要求它的雨日
    会把一条仅小时轨可评的行误判成降水证据缺口）。
    没有证据缺口时返回 (False, "样本积累中")——后者只在行因**别的**门槛
    （温度 n_eff 等）未达标时才会被模板用到。
    """
    tracks = tracks or (("hourly", "daily") if name == "all" else (name,))
    reasons: list[str] = []
    if "hourly" in tracks and ev.get("rain_events_h", 0) < min_events:
        reasons.append(f"{ev.get('rain_events_h', 0)} 个 ≥{thr_hourly:g}mm/h 雨事件")
    if "daily" in tracks and ev.get("rain_days_d", 0) < min_days:
        reasons.append(f"{ev.get('rain_days_d', 0)} 个 ≥{thr_daily:g}mm 雨日")
    if reasons:
        return True, "降水证据不足（" + " / ".join(reasons) + "）"
    return False, "样本积累中"


def _min_lead_bucket(recs: list[dict], okf, errf, time_key: str,
                     lead_key: str) -> tuple[dict[str, list], dict[str, list]] | None:
    """dict 路径 n_eff 共用的"min-lead 去重 → 按站有序序列"累积器。

    与旧 `defaultdict(dict)` 实现的**顺序语义逐位一致**（差一条 n_eff 就会漂）：
      * 站序 = 首次出现顺序（defaultdict 的插入顺序）；
      * 站内时刻按升序（旧代码 `sorted(d.items())`；时刻键在站内唯一，无并列）；
      * 同一 (站, 时刻) 并列 lead 时取**最先出现**的那条（旧代码严格小于才替换，
        由"先到先得 + 仅严格更小才覆盖"复现）；
      * 时刻键插入顺序 = 首次出现顺序（flat dict 的键序），随后 sorted 排序——
        两种顺序下 sorted 结果相同（键唯一无并列）。

    okf/errf：每条记录的 (是否入样, 误差值)；errf 只对入样记录调用一次。
    返回 (series, times)；无任何入样记录时返回 None（旧代码 `if not by`）。
    """
    by: dict[tuple[str, str], tuple[int, float]] = {}
    for r in recs:
        if not okf(r):
            continue
        key = (r["station"], r[time_key])
        ld = r[lead_key]
        cur = by.get(key)
        if cur is None or ld < cur[0]:
            by[key] = (ld, errf(r))
    if not by:
        return None
    per: dict[str, dict[str, tuple[int, float]]] = {}
    for (st, t), v in by.items():
        d = per.get(st)
        if d is None:
            d = per[st] = {}
        d[t] = v
    series: dict[str, list] = {}
    times: dict[str, list] = {}
    for sid, d in per.items():
        items = sorted(d.items())
        times[sid] = [t for t, _x in items]
        series[sid] = [err for _t, (_lead, err) in items]
    return series, times


def _n_eff_temp_min_lead(recs: list[dict]) -> int | None:
    """分块格子的逐小时温度 n_eff：同一（站, 时刻）取**最小 lead** 那一版。

    与全窗口列式路径的 `min_lead_select` 同一语义（同一时刻被多轮起报覆盖时，
    只留最新一版）。`_n_eff_temp` 的 dict 路径保留"遍历到的第一条"，而分块格子
    的记录顺序取决于快照抓取顺序——不显式取 min lead 会让 n_eff 随抓取时序漂移。
    （累积逻辑内联自 `_min_lead_bucket`，顺序语义逐位一致；热路径免两次闭包
    调用。）
    """
    by: dict[tuple[str, str], tuple[int, float]] = {}
    for r in recs:
        o = r["temp_obs"]
        if o is None:
            continue
        f = r["temp_fcst"]
        if f is None:
            continue
        key = (r["station"], r["valid_iso"])
        ld = r["lead"]
        cur = by.get(key)
        if cur is None or ld < cur[0]:
            by[key] = (ld, f - o)
    if not by:
        return None
    per: dict[str, dict[str, tuple[int, float]]] = {}
    for (st, t), v in by.items():
        d = per.get(st)
        if d is None:
            d = per[st] = {}
        d[t] = v
    series: dict[str, list] = {}
    times: dict[str, list] = {}
    for sid, d in per.items():
        items = sorted(d.items())
        times[sid] = [t for t, _x in items]
        series[sid] = [err for _t, (_lead, err) in items]
    return _stats.n_eff_from_station_series(series, times)


def _n_eff_rain(recs: list[dict], thr: float, time_key: str,
                lead_key: str) -> int | None:
    """降水"报错"序列的有效样本量：晴雨判定不一致的 0/1 指示序列（按站）。

    与温度侧同样做跨站相关校正（P0-4）——相邻站"今天下没下雨"的判定高度同步，
    各站 n_eff 直接相加同样会高估。
    （累积逻辑内联自 `_min_lead_bucket`，顺序语义逐位一致；热路径免两次闭包
    调用。）
    """
    by: dict[tuple[str, str], tuple[int, float]] = {}
    for r in recs:
        o = r["rain_obs"]
        if o is None:
            continue
        f = r["rain_fcst"]
        if f is None:
            continue
        key = (r["station"], r[time_key])
        ld = r[lead_key]
        cur = by.get(key)
        if cur is None or ld < cur[0]:
            by[key] = (ld, 1.0 if ((o >= thr) != (f >= thr)) else 0.0)
    if not by:
        return None
    per: dict[str, dict[str, tuple[int, float]]] = {}
    for (st, t), v in by.items():
        d = per.get(st)
        if d is None:
            d = per[st] = {}
        d[t] = v
    series: dict[str, list] = {}
    times: dict[str, list] = {}
    for sid, d in per.items():
        items = sorted(d.items())
        times[sid] = [t for t, _x in items]
        series[sid] = [err for _t, (_lead, err) in items]
    return _stats.n_eff_from_station_series(series, times)


def _n_eff_temp_columnar(pt: "PairTable", idx: np.ndarray) -> int | None:
    """`_n_eff_temp` 的列式等价实现（同输入、同输出，见 TASK-08）。

    只换"怎么扫"，不换"算什么"：min-lead 去重后仍交给**未修改的**
    `n_eff_from_station_series`。等价性由 `min_lead_select` 的四条语义保证
    （稳定排序 → lead 并列取最先出现；时刻按字符串升序；站序按首次出现），
    并由 `test_neff_columnar_matches_dict` 在真实数据上按整数零容差锁定。
    """
    sel, sel_st, keep = min_lead_select(
        pt.h_station[idx], pt.h_time[idx], pt.h_lead[idx], pt.h_temp_ok[idx])
    if sel is None:
        return None
    err = (pt.h_temp_f[idx][keep] - pt.h_temp_o[idx][keep])[sel]
    times = pt.h_time[idx][keep][sel]
    return _stats.n_eff_from_station_arrays(
        _station_arrays(sel_st, err, pt.station_names_h),
        _station_arrays(sel_st, times, pt.station_names_h))


def _n_eff_rain_columnar(pt: "PairTable", idx: np.ndarray, thr: float,
                         daily: bool = False) -> int | None:
    """`_n_eff_rain` 的列式等价实现（逐小时用 lead、按天用 offset 当"新近度"）。

    阈值在**去重之后**才施加：min-lead 的选择只取决于"两侧是否都有值"，与阈值
    无关（旧实现也是先按 o/f 非 None 入桶、再算指示值），故两条路径对同一份
    样本选出的是同一条记录。
    """
    if daily:
        station, valid_t, lead, ok = (pt.d_station[idx], pt.d_time[idx],
                                      pt.d_offset[idx], pt.d_rain_ok[idx])
        names = pt.station_names_d
        o_arr, f_arr = pt.d_rain_o[idx], pt.d_rain_f[idx]
    else:
        station, valid_t, lead, ok = (pt.h_station[idx], pt.h_time[idx],
                                      pt.h_lead[idx], pt.h_rain_ok[idx])
        names = pt.station_names_h
        o_arr, f_arr = pt.h_rain_o[idx], pt.h_rain_f[idx]
    sel, sel_st, keep = min_lead_select(station, valid_t, lead, ok)
    if sel is None:
        return None
    o = o_arr[keep][sel]
    f = f_arr[keep][sel]
    ind = np.where((o >= thr) != (f >= thr), 1.0, 0.0)
    times = valid_t[keep][sel]
    return _stats.n_eff_from_station_arrays(
        _station_arrays(sel_st, ind, names),
        _station_arrays(sel_st, times, names))


def _n_eff_daily_temp_columnar(pt: "PairTable", idx: np.ndarray) -> int | None:
    """`_n_eff_daily_temp` 的列式等价实现。

    值口径：日最高/最低里**成对的那几个量**的误差取平均（旧实现
    `sum(vals)/len(vals)`，vals 只含成对的量）。这里用
    `(emax·pmax + emin·pmin)/(pmax+pmin)` 表达，与逐分支算式逐位相同。
    """
    pmax = pt.d_tmax_ok[idx]
    pmin = pt.d_tmin_ok[idx]
    any_ok = pmax | pmin
    sel, sel_st, keep = min_lead_select(
        pt.d_station[idx], pt.d_time[idx], pt.d_offset[idx], any_ok)
    if sel is None:
        return None
    pmax_k, pmin_k = pmax[keep][sel], pmin[keep][sel]
    emax = (pt.d_max_f[idx][keep] - pt.d_max_o[idx][keep])[sel]
    emin = (pt.d_min_f[idx][keep] - pt.d_min_o[idx][keep])[sel]
    # ⚠️ 未成对的那个量在列里是 NaN（缺测不是 0），直接 `emax*pmax + emin*pmin`
    # 会被 NaN 乘 0 污染成 NaN——`nan * 0.0 == nan`，不是 0.0。必须先按成对标记
    # 把未成对的一侧**换成 0 再加**，绝不能让它进乘法。（这条是列式化对拍抓出来的
    # 第一个真 bug：日温度 n_eff 从 3 掉到 2。）
    emax = np.where(pmax_k, emax, 0.0)
    emin = np.where(pmin_k, emin, 0.0)
    den = pmax_k.astype(float) + pmin_k.astype(float)
    with np.errstate(invalid="ignore"):
        vals = np.where(den > 0, (emax + emin) / np.where(den > 0, den, 1.0), np.nan)
    return _stats.n_eff_from_station_arrays(
        _station_arrays(sel_st, vals, pt.station_names_d),
        _station_arrays(sel_st, pt.d_time[idx][keep][sel], pt.station_names_d))


def _station_arrays(sel_st: np.ndarray, values: np.ndarray,
                    station_names: list[str]) -> dict[str, np.ndarray]:
    """按站切段成 {站名: 数组}（站序 = 编码升序 = 首次出现顺序）。

    与 `pairtable.grouped_by_station` 逐位同序，但不做 `.tolist()` 往返：
    列式调用方接下来要交给 `stats.n_eff_from_station_arrays`，转成 Python list
    再转回 np.ndarray 只是白付一次分配与拷贝。
    """
    out: dict[str, np.ndarray] = {}
    for code in np.unique(sel_st):
        out[station_names[int(code)]] = values[sel_st == code]
    return out


def _station_groups(recs: list[dict], ka: str, kb: str) -> list[tuple[list, list]]:
    """按站分组取 (obs, fcst) 值对列表（站序稳定），供 temp_metrics 的站内合并。"""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by[r["station"]].append(r)
    return [([r[ka] for r in rs], [r[kb] for r in rs]) for _sid, rs in sorted(by.items())]


class _ReferenceIndex:
    """逐站气候参照 + 持续性对照。

    **两套语义，按 score_scheme 分流**：
      · v3/v4（run_anchored=False，历史回放）：参照窗口锚在**目标日**之前
        （target−1…target−W）。它的问题是对长时效而言，窗口已经包含起报之后
        才发生的观测——参照"看到了未来"，长时效参照因此偏易 9~14%。
      · v5（run_anchored=True）：窗口一律锚在**起报日**之前（run−1…run−W），
        按 (station, 时刻, lead) 取参照；窗口内同小时序列先做线性去趋势，
        再外推到目标时刻。这样参照与模型在看到起报信息的那一刻是同一信息集，
        50 分才真正等于"打平同类朴素预报"（AX1）。

    严格不回退到目标桶的样本均值——那会让"模型误差≈参照误差"恒等于 50，
    是自我实现而不是测量。persistence 仍是**对照**，不是主锚点。
    """

    def __init__(self, station_ids, obs_maps, window_days: int = 15,
                 min_days: int = 5, run_anchored: bool = False,
                 mode: str | None = None, daily_min_hours: int = 20):
        self.window_days = max(1, int(window_days))
        self.min_days = max(1, int(min_days))
        if mode is None:
            mode = "run_anchored" if run_anchored else "target"
        mode = str(mode).strip().lower()
        if mode not in ("fixed", "fixed_trailing", "issue_trailing",
                        "run_anchored", "target"):
            raise ValueError(f"未知参照模式: {mode!r}")
        self.mode = mode
        # 兼容旧调用点：v3/v4 的 run_anchored 回放保持原语义。
        self.run_anchored = mode == "run_anchored"
        self.has_daily_coverage = max(1, int(daily_min_hours))
        self.hourly: dict[tuple[str, str], tuple[float | None, float | None]] = {}
        self.daily: dict[tuple[str, str, str], tuple[float | None, float | None]] = {}
        # run-anchored 的原料：站 → 日 → 小时 → 温度；站 → 日 → 日极值
        self._day_map: dict[str, dict[str, dict[str, float]]] = {}
        self._day_keys: dict[str, list[str]] = {}
        self._extremes: dict[str, dict[str, tuple[float, float]]] = {}
        # skill-v9 降水气候参照：站 → 日 → 小时 → 雨量；站 → 日 → 日累计
        self._rain_hourly: dict[str, dict[str, dict[str, float]]] = {}
        self._rain_daily: dict[str, dict[str, float]] = {}
        self._hourly_fit_cache: dict[tuple[str, str, str], tuple | None] = {}
        self._daily_fit_cache: dict[tuple[str, str, str], tuple | None] = {}
        self._persist_cache: dict[tuple[str, str, str, str], float | None] = {}
        # skill-v9：起报时刻因果参照（只用 issue 之前 2×smooth 天）的缓存。
        self._issue_cache: dict[tuple, float | None] = {}
        # 固定气候态：同一（站, 有效时刻）对所有起报日/所有源共用一个 M_ref。
        self._fixed_hourly: dict[tuple[str, str], float] = {}
        self._fixed_daily: dict[tuple[str, str, str], float] = {}
        self._station_ids = list(station_ids)
        for sid in station_ids:
            self._build_station(sid, (obs_maps or {}).get(sid) or {})
        if mode in ("fixed", "fixed_trailing"):
            self._build_fixed_climatology()

    @property
    def ref_type(self) -> str:
        return {"fixed": "fixed_climatology",
                "fixed_trailing": "fixed_climatology_trailing",
                "issue_trailing": "issue_trailing_climatology",
                "run_anchored": "run_anchored_climatology",
                "target": "climatology"}[self.mode]

    @staticmethod
    def _day_of(iso: str) -> str:
        return iso[:10]

    @staticmethod
    def _hour_of(iso: str) -> str:
        return iso[11:13]

    def _build_station(self, sid: str, obs_map: dict) -> None:
        days: dict[str, list[tuple[str, float | None, float | None]]] = defaultdict(list)
        for iso, rec in obs_map.items():
            if not isinstance(iso, str) or len(iso) < 13:
                continue
            days[self._day_of(iso)].append(
                (self._hour_of(iso), rec.get("temp"), rec.get("rain")))
        day_keys = sorted(days)
        daily_extremes: dict[str, tuple[float, float]] = {}
        for day, rows in days.items():
            temp_rows = [t for _h, t, _r in rows if t is not None]
            if len(temp_rows) >= self.has_daily_coverage:
                daily_extremes[day] = (max(temp_rows), min(temp_rows))
        self._day_map[sid] = {
            day: {h: float(t) for h, t, _r in rows if t is not None}
            for day, rows in days.items()}
        self._rain_hourly[sid] = {
            day: {h: float(r) for h, _t, r in rows if r is not None}
            for day, rows in days.items()}
        rain_daily: dict[str, float] = {}
        for day, rows in days.items():
            vals = [float(r) for _h, _t, r in rows if r is not None]
            if len(vals) >= self.has_daily_coverage:
                rain_daily[day] = float(sum(vals))
        self._rain_daily[sid] = rain_daily
        self._day_keys[sid] = day_keys
        self._extremes[sid] = daily_extremes

        for i, day in enumerate(day_keys):
            prev_days = day_keys[max(0, i - self.window_days):i]
            prev_hourly: dict[str, list[float]] = defaultdict(list)
            for pd in prev_days:
                for hour, temp, _rain in days.get(pd, ()):
                    if temp is not None:
                        prev_hourly[hour].append(float(temp))
            prev_extremes = [daily_extremes[pd] for pd in prev_days
                             if pd in daily_extremes]
            has_clim = len(prev_days) >= self.min_days
            norm_max = norm_min = None
            if has_clim and len(prev_extremes) >= self.min_days:
                norm_max = sum(x[0] for x in prev_extremes) / len(prev_extremes)
                norm_min = sum(x[1] for x in prev_extremes) / len(prev_extremes)
            # 前一天（持续性）——只取紧邻的日历日，不跨过缺测日
            prev_day = None
            if i > 0 and (date.fromisoformat(day)
                          - date.fromisoformat(day_keys[i - 1])).days == 1:
                prev_day = day_keys[i - 1]
            persist_max = persist_min = None
            if prev_day is not None and prev_day in daily_extremes:
                persist_max, persist_min = daily_extremes[prev_day]
            if norm_max is not None:
                self.daily[(sid, day, "max")] = (norm_max, persist_max)
                self.daily[(sid, day, "min")] = (norm_min, persist_min)
            else:
                self.daily[(sid, day, "max")] = (None, persist_max)
                self.daily[(sid, day, "min")] = (None, persist_min)

            for hour, _temp, _rain in days.get(day, ()):
                vals = prev_hourly.get(hour, ())
                norm = (sum(vals) / len(vals)) if has_clim and len(vals) >= self.min_days else None
                persist = None
                if prev_day is not None:
                    for h2, t2, _r2 in days.get(prev_day, ()):
                        if h2 == hour and t2 is not None:
                            persist = float(t2)
                            break
                self.hourly[(sid, f"{day}T{hour}:00")] = (norm, persist)

    def _build_fixed_climatology(self) -> None:
        """构造**与 lead 无关**的日历气候态（skill-v5 首选参照）。

        第一性原理：参照必须是所有源、所有起报时刻共用的同一把尺。旧 v5 把
        参照锚在起报日并线性外推，起报越早、外推越远、参照自身误差越大
        （实测 rmse_ref 2.13→4.60°C），于是同一家源的长时效分数被参照退化
        "抬"高，温度技能曲线出现"越报越准"的方向性失真。

        这里改为固定日历气候态：
          * 对每个（站, 有效日）取 ±smooth 天的**同日历史**（剔除有效日本身，
            避免参照偷看被预测的那一天）；
          * 先做站内平滑，再用**跨站异常场**收缩（n0 先验）：某站样本薄时
            借用同一天其他站的异常，而不是把该站自己的少量样本当全部证据；
          * 结果只取决于（站, 有效时刻），与起报日、与源无关。

        数据厚度：当前仓库只有 4 站 × 约 1 季观测，采用方案 (b)——窗口内
        同日历 ±7 天 + 跨站收缩；`meta.reference_profile` 逐日桶发布参照
        自身误差，读者能看见"这把尺有多准"，而不是假设它完美。
        """
        smooth = max(1, int(SCORE_REF_SMOOTH_DAYS))
        all_days = sorted({d for sid in self._station_ids
                           for d in (self._day_keys.get(sid) or ())})
        if not all_days:
            return
        # 跨站收缩的**信息集纪律**（2026-11 复核 P0-4）：
        # 旧实现把"先验"设成 `station_mean + pooled_anom`，而 pooled_anom 是
        # **同一天**各站异常的平均——那正是目标日天气系统本身的实况。把它喂进
        # 参照，等于让 50 分基准提前看到答案。这里改成两层**因果**先验：
        #   1) 邻近日（目标日前后各 smooth 天，剔除目标日）的站内均值 mean_s：
        #      安全，因为它是与目标日无关的同期天气样本；
        #   2) 站点的**全窗口气候平均** station_mean：安全，它与目标日无关。
        # 明确**不再**使用 pooled_anom（同日跨站异常场）。代价：样本薄站点的
        # 参照更粗糙（rmse_ref 上升），这是"只准用当期不偷看的信息"的必然代价，
        # 也正是 SCORING.md §4 所说"禁止偷看当期天气过程"的落地。
        station_mean_h: dict[str, float | None] = {}
        station_mean_d: dict[str, dict[str, float | None]] = {
            "max": {}, "min": {}}
        for sid in self._station_ids:
            vals = [v for day in (self._day_map.get(sid) or {}).values()
                    for v in day.values()]
            # 用**中位数**而不是均值：全窗均值的崩溃点为 0，目标日被污染
            # （例如一条 −100 的脏值）就会把整个站的气候基线拖走，间接改变
            # 该日参照。中位数对单点污染不敏感。
            station_mean_h[sid] = float(np.median(vals)) if vals else None
            ex = self._extremes.get(sid) or {}
            for half, idx in (("max", 0), ("min", 1)):
                ev = [x[idx] for x in ex.values()]
                station_mean_d[half][sid] = float(np.median(ev)) if ev else None

        def _window(sid: str, day: str) -> list[str]:
            keys = self._day_keys.get(sid) or []
            try:
                i = keys.index(day)
            except ValueError:
                return []
            if self.mode == "fixed_trailing":
                # 目标日之前 2×smooth 天：只用**过去**信息，实时榜的因果封闭口径
                lo = max(0, i - 2 * smooth)
                return list(keys[lo:i])
            lo = max(0, i - smooth)
            hi = min(len(keys), i + smooth + 1)
            return [d for d in keys[lo:hi] if d != day]

        def _estimate(n_s: float, mean_s: float | None,
                      station_mean: float | None,
                      pooled_anom: float | None = None) -> float | None:
            """邻近日站内均值；仅在**没有邻日样本**时回落到本站气候中位数。

            绝不把邻日样本向气候均值收缩：收缩会引入"全窗口平均"这一与目标日
            无关的量，一旦窗口内任何一天被污染，目标日参照就跟着动，破坏
            leave-one-day-out 因果性。宁可用纯邻日均值（噪声大但因果干净）。
            `n0`/`pooled_anom` 仅为兼容旧签名，不参与计算。
            """
            if mean_s is not None:
                return mean_s
            return station_mean

        # ---- 逐小时 ----
        by_day_hour: dict[tuple[str, str], dict[str, tuple[int, float]]] = {}
        for sid in self._station_ids:
            day_map = self._day_map.get(sid) or {}
            for day in all_days:
                if day not in day_map:
                    continue
                win_days = _window(sid, day)
                for hour in day_map.get(day) or {}:
                    vals = [day_map[d][hour] for d in win_days
                            if hour in (day_map.get(d) or {})]
                    if vals:
                        by_day_hour.setdefault((day, hour), {})[sid] = (
                            len(vals), sum(vals) / len(vals))
        for (day, hour), per in by_day_hour.items():
            for sid in self._station_ids:
                n_s, mean_s = per.get(sid, (0, None))
                est = _estimate(n_s, mean_s, station_mean_h.get(sid))
                if est is not None:
                    self._fixed_hourly[(sid, f"{day}T{hour}")] = float(est)

        # ---- 日最高 / 日最低 ----
        by_day_half: dict[tuple[str, str], dict[str, tuple[int, float]]] = {}
        for sid in self._station_ids:
            ex = self._extremes.get(sid) or {}
            for half, idx in (("max", 0), ("min", 1)):
                for day in all_days:
                    if day not in ex:
                        continue
                    win_days = _window(sid, day)
                    vals = [ex[d][idx] for d in win_days if d in ex]
                    if vals:
                        by_day_half.setdefault((day, half), {})[sid] = (
                            len(vals), sum(vals) / len(vals))
        for (day, half), per in by_day_half.items():
            for sid in self._station_ids:
                n_s, mean_s = per.get(sid, (0, None))
                est = _estimate(n_s, mean_s, station_mean_d[half].get(sid))
                if est is not None:
                    self._fixed_daily[(sid, day, half)] = float(est)

    def _fit(self, pairs: list[tuple[str, float]], issue_day: str) -> tuple | None:
        """(日, 值) 序列 → (截距@起报日, 斜率, 下界, 上界)。

        只用 `day < issue_day` 的样本（调用方保证）；不足 min_days 或退化 →
        None。外推值夹在观测窗口 [min−pad, max+pad] 内，pad=max(1, 0.5×span)，
        防止 15 天窗口外推到 16 天后时给出物理上离谱的气候值。
        """
        vals = [(d, float(v)) for d, v in pairs if d < issue_day]
        if len(vals) < self.min_days:
            return None
        issue_ord = date.fromisoformat(issue_day).toordinal()
        xs = [date.fromisoformat(d).toordinal() - issue_ord for d, _v in vals]
        ys = [v for _d, v in vals]
        n = len(vals)
        sx = sum(xs)
        sy = sum(ys)
        sxx = sum(x * x for x in xs)
        sxy = sum(x * y for x, y in zip(xs, ys))
        den = n * sxx - sx * sx
        if den > 0:
            slope = (n * sxy - sx * sy) / den
        else:
            slope = 0.0
        intercept = (sy - slope * sx) / n
        lo, hi = min(ys), max(ys)
        pad = max(1.0, 0.5 * (hi - lo))
        return (intercept, slope, lo - pad, hi + pad)

    def _hourly_fit(self, sid: str, issue_day: str, hour: str) -> tuple | None:
        key = (sid, issue_day, hour)
        if key in self._hourly_fit_cache:
            return self._hourly_fit_cache[key]
        day_map = self._day_map.get(sid) or {}
        days = [d for d in (self._day_keys.get(sid) or ()) if d < issue_day]
        days = days[-self.window_days:]
        pairs = [(d, day_map[d][hour]) for d in days if hour in day_map.get(d, {})]
        fit = self._fit(pairs, issue_day)
        self._hourly_fit_cache[key] = fit
        return fit

    def _daily_fit(self, sid: str, issue_day: str, half: str) -> tuple | None:
        key = (sid, issue_day, half)
        if key in self._daily_fit_cache:
            return self._daily_fit_cache[key]
        ex = self._extremes.get(sid) or {}
        days = [d for d in (self._day_keys.get(sid) or ()) if d < issue_day]
        days = days[-self.window_days:]
        idx = 0 if half == "max" else 1
        pairs = [(d, ex[d][idx]) for d in days if d in ex]
        fit = self._fit(pairs, issue_day)
        self._daily_fit_cache[key] = fit
        return fit

    @staticmethod
    def _eval_fit(fit: tuple | None, issue_day: str, target_day: str) -> float | None:
        if fit is None:
            return None
        intercept, slope, lo, hi = fit
        x = (date.fromisoformat(target_day)
             - date.fromisoformat(issue_day)).days
        return max(lo, min(hi, intercept + slope * x))

    def _persist_hourly(self, sid: str, issue_day: str, hour: str) -> float | None:
        key = (sid, issue_day, hour, "h")
        if key in self._persist_cache:
            return self._persist_cache[key]
        day_map = self._day_map.get(sid) or {}
        got = None
        for d in reversed([x for x in (self._day_keys.get(sid) or ()) if x < issue_day]):
            if hour in day_map.get(d, {}):
                got = float(day_map[d][hour])
                break
        self._persist_cache[key] = got
        return got

    def _persist_daily(self, sid: str, issue_day: str, half: str) -> float | None:
        key = (sid, issue_day, half, "d")
        if key in self._persist_cache:
            return self._persist_cache[key]
        ex = self._extremes.get(sid) or {}
        got = None
        for d in reversed([x for x in (self._day_keys.get(sid) or ()) if x < issue_day]):
            if d in ex:
                got = float(ex[d][0] if half == "max" else ex[d][1])
                break
        self._persist_cache[key] = got
        return got

    def _issue_trailing_hourly(self, sid: str, issue_day: str,
                               hour: str) -> float | None:
        key = (sid, issue_day, hour, "it_h")
        if key in self._issue_cache:
            return self._issue_cache[key]
        days = [d for d in (self._day_keys.get(sid) or ()) if d < issue_day]
        days = days[-2 * max(1, int(SCORE_REF_SMOOTH_DAYS)):]
        day_map = self._day_map.get(sid) or {}
        vals = [day_map[d][hour] for d in days
                if hour in (day_map.get(d) or {})]
        got = (sum(vals) / len(vals)) if len(vals) >= self.min_days else None
        self._issue_cache[key] = got
        return got

    def _issue_trailing_daily(self, sid: str, issue_day: str,
                              half: str) -> float | None:
        key = (sid, issue_day, half, "it_d")
        if key in self._issue_cache:
            return self._issue_cache[key]
        days = [d for d in (self._day_keys.get(sid) or ()) if d < issue_day]
        days = days[-2 * max(1, int(SCORE_REF_SMOOTH_DAYS)):]
        ex = self._extremes.get(sid) or {}
        idx = 0 if half == "max" else 1
        vals = [ex[d][idx] for d in days if d in ex]
        got = (sum(vals) / len(vals)) if len(vals) >= self.min_days else None
        self._issue_cache[key] = got
        return got

    def precip_ref_hourly(self, sid: str, iso: str,
                          issue_iso: str | None,
                          thresholds: tuple[float, ...]) -> dict | None:
        """起报时刻可用的降水气候参照（同小时，前 2×smooth 天）。

        返回 `{"p": [P(O≥τ_k)], "mean": E[O]}`；`p` 与 `mean` 都只用 issue 之前
        的观测，任何 lead 都能在起报时构造。样本不足返回 None（不伪造参照）。
        """
        if not issue_iso:
            return None
        key = (sid, self._day_of(issue_iso), self._hour_of(iso), "pr_h",
               tuple(float(t) for t in thresholds))
        if key in self._issue_cache:
            return self._issue_cache[key]
        issue_day = self._day_of(issue_iso)
        hour = self._hour_of(iso)
        day_keys = [d for d in (self._day_keys.get(sid) or ()) if d < issue_day]
        window = day_keys[-2 * max(1, int(SCORE_REF_SMOOTH_DAYS)):]
        rain = self._rain_hourly.get(sid) or {}
        vals = [rain[d][hour] for d in window if hour in (rain.get(d) or {})]
        if len(vals) < self.min_days:
            vals = [rain[d][hour] for d in day_keys
                    if hour in (rain.get(d) or {})]
        if len(vals) < self.min_days:
            self._issue_cache[key] = None
            return None
        arr = np.asarray(vals, dtype=float)
        got = {"p": [float(np.mean(arr >= float(t))) for t in thresholds],
               "mean": float(np.mean(arr))}
        self._issue_cache[key] = got
        return got

    def precip_ref_daily(self, sid: str, day: str,
                         issue_iso: str | None,
                         thresholds: tuple[float, ...]) -> dict | None:
        """日累计降水的气候参照（前 2×smooth 天的日总量）。"""
        if not issue_iso:
            return None
        key = (sid, self._day_of(issue_iso), "pr_d",
               tuple(float(t) for t in thresholds))
        if key in self._issue_cache:
            return self._issue_cache[key]
        issue_day = self._day_of(issue_iso)
        day_keys = [d for d in (self._day_keys.get(sid) or ()) if d < issue_day]
        window = day_keys[-2 * max(1, int(SCORE_REF_SMOOTH_DAYS)):]
        rain = self._rain_daily.get(sid) or {}
        vals = [rain[d] for d in window if d in rain]
        if len(vals) < self.min_days:
            vals = [rain[d] for d in day_keys if d in rain]
        if len(vals) < self.min_days:
            self._issue_cache[key] = None
            return None
        arr = np.asarray(vals, dtype=float)
        got = {"p": [float(np.mean(arr >= float(t))) for t in thresholds],
               "mean": float(np.mean(arr))}
        self._issue_cache[key] = got
        return got

    def hourly_ref(self, sid: str, iso: str, issue_iso: str | None = None) -> float | None:
        if self.mode == "issue_trailing":
            if not issue_iso:
                return None
            return self._issue_trailing_hourly(
                sid, self._day_of(issue_iso), self._hour_of(iso))
        if self.mode in ("fixed", "fixed_trailing"):
            # key = "YYYY-MM-DDTHH"（忽略分钟；逐小时观测与预报都对齐整点）
            return self._fixed_hourly.get((sid, iso[:13]))
        if self.run_anchored and issue_iso:
            issue_day = self._day_of(issue_iso)
            fit = self._hourly_fit(sid, issue_day, self._hour_of(iso))
            return self._eval_fit(fit, issue_day, self._day_of(iso))
        return (self.hourly.get((sid, iso)) or (None, None))[0]

    def hourly_persist(self, sid: str, iso: str,
                       issue_iso: str | None = None) -> float | None:
        if self.mode in ("run_anchored", "fixed", "fixed_trailing") and issue_iso:
            return self._persist_hourly(sid, self._day_of(issue_iso),
                                        self._hour_of(iso))
        return (self.hourly.get((sid, iso)) or (None, None))[1]

    def daily_ref(self, sid: str, day: str, half: str,
                  issue_iso: str | None = None) -> float | None:
        if self.mode == "issue_trailing":
            if not issue_iso:
                return None
            return self._issue_trailing_daily(
                sid, self._day_of(issue_iso), half)
        if self.mode in ("fixed", "fixed_trailing"):
            return self._fixed_daily.get((sid, day, half))
        if self.run_anchored and issue_iso:
            issue_day = self._day_of(issue_iso)
            fit = self._daily_fit(sid, issue_day, half)
            return self._eval_fit(fit, issue_day, day)
        return (self.daily.get((sid, day, half)) or (None, None))[0]

    def daily_persist(self, sid: str, day: str, half: str,
                      issue_iso: str | None = None) -> float | None:
        if self.mode in ("run_anchored", "fixed", "fixed_trailing") and issue_iso:
            return self._persist_daily(sid, self._day_of(issue_iso), half)
        return (self.daily.get((sid, day, half)) or (None, None))[1]


def _build_reference_index(station_ids, obs_maps, window_days=15,
                           min_days=5, run_anchored: bool = False,
                           mode: str | None = None,
                           daily_min_hours: int = 20) -> _ReferenceIndex:
    return _ReferenceIndex(station_ids, obs_maps, window_days=window_days,
                           min_days=min_days, run_anchored=run_anchored,
                           mode=mode, daily_min_hours=daily_min_hours)


class _RefGrids:
    """把（站, 自然日序, 小时）的参照/持续性预物化成 numpy 数组。

    第一性原理：`_temp_reference_stats` 是整份构建里最大的单项热点（全窗口
    16,177 次格子调用、累计 30 s 以上），但它做的事情**没有任何跨记录的信息**：
    每条记录把 `(station, valid_iso)` / `(station, issue_iso)` 交给 `hourly_ref`
    与 `hourly_persist`，后者是两个纯查表函数。也就是说，45 秒里有 44 秒是
    "把同几百个格子反复查了四百万遍"的解释器开销，不是数学。

    所以这里把同一批查表结果一次性摊成 `[站, 日, 小时]` 数组：格子计算退化成
    三次整数下标 + 一次 `np.take`。**值逐位相同**——数组里存的就是原函数会返回
    的那个 float，缺测位置是 NaN（原函数返回 None，调用方 `np.asarray(...,
    dtype=float)` 之后同样是 NaN，`_ref_stats` 只认 `np.isfinite`，两者等价）。

    只支持 `fixed` / `fixed_trailing` 两种**固定气候态**模式：它们的参照与持续
    性都写在 `_fixed_hourly` / `_fixed_daily` 里。**生产口径 `target` 目前不走
    这条快路径**（参照存在 `self.hourly[...]`，见 `_build_ref_grids` 的守卫），
    调用方会回退到逐记录路径——正确性不受影响，只是每次全量重建多花几十秒。
    `run_anchored` / `issue_trailing` 的参照依赖 issue 日的线性外推，同样回退。
    """

    __slots__ = ("day_lo", "day_hi", "ref_h", "persist_h", "ref_d", "persist_d",
                 "station_names", "station_pos", "ref_type")

    def __init__(self, day_lo: int, day_hi: int, ref_h, persist_h, ref_d,
                 persist_d, station_names, ref_type: str):
        self.day_lo = day_lo
        self.day_hi = day_hi
        self.ref_h = ref_h
        self.persist_h = persist_h
        self.ref_d = ref_d
        self.persist_d = persist_d
        self.station_names = station_names
        self.station_pos = {s: i for i, s in enumerate(station_names)}
        self.ref_type = ref_type

    @property
    def n_days(self) -> int:
        return self.day_hi - self.day_lo + 1


def _build_ref_grids(ref_index: _ReferenceIndex, station_names: list[str],
                     day_lo: int, day_hi: int) -> _RefGrids | None:
    """按 `_ReferenceIndex` 的现有查表函数预物化参照网格（逐位等价）。

    `station_names` 必须与 PairTable 的 `station_names_all` 同序——下游用
    `h_station_all` / `d_station_all` 直接做行下标。

    守卫：只物化**固定气候态**（`fixed` / `fixed_trailing`）。生产口径
    `target` 的参照原料在 `ref_index.hourly` / `daily`（键是完整 iso），
    与这里的 `_fixed_hourly` 不是同一张表；硬套会静默给出另一把尺子，
    所以宁可返回 None 走逐记录路径。要接 `target` 必须先补一条逐位对拍。
    """
    if ref_index.mode not in ("fixed", "fixed_trailing"):
        return None
    if day_hi < day_lo or not station_names:
        return None
    from .timeutil import day_iso
    n_s = len(station_names)
    n_d = day_hi - day_lo + 1
    ref_h = np.full((n_s, n_d, 24), np.nan, dtype=np.float64)
    persist_h = np.full((n_s, n_d, 24), np.nan, dtype=np.float64)
    ref_d = np.full((n_s, n_d, 2), np.nan, dtype=np.float64)
    persist_d = np.full((n_s, n_d, 2), np.nan, dtype=np.float64)

    for s, sid in enumerate(station_names):
        day_map = ref_index._day_map.get(sid) or {}
        keys = ref_index._day_keys.get(sid) or []
        extremes = ref_index._extremes.get(sid) or {}
        # ---- 固定气候态：纯查表（与 hourly_ref / daily_ref 同一批键） ----
        for off in range(n_d):
            day = day_iso(day_lo + off)
            base = day + "T"
            for hour in range(24):
                v = ref_index._fixed_hourly.get((sid, f"{base}{hour:02d}"))
                if v is not None:
                    ref_h[s, off, hour] = v
            for half_i, half in enumerate(("max", "min")):
                v = ref_index._fixed_daily.get((sid, day, half))
                if v is not None:
                    ref_d[s, off, half_i] = v
        # ---- 持续性：`_persist_hourly` 的等价增量形式 ----
        # 原实现是"在起报日之前倒着找最近一个含该小时观测的日子"。把日序列
        # 正着扫一遍、用 last[hour] 记住"最近一次见到的值"，就得到同一个数：
        # 对每一天 d，`last` 在扫描到 d 之前的时刻恰好等于"d 之前最近的值"。
        last_h = [np.nan] * 24
        last_d = [np.nan, np.nan]
        ki = 0
        n_keys = len(keys)
        for off in range(n_d):
            day = day_iso(day_lo + off)
            while ki < n_keys and keys[ki] < day:
                row = day_map.get(keys[ki]) or {}
                for hour_s, val in row.items():
                    last_h[int(hour_s)] = val
                ex = extremes.get(keys[ki])
                if ex is not None:
                    last_d[0] = ex[0]
                    last_d[1] = ex[1]
                ki += 1
            persist_h[s, off, :] = last_h
            persist_d[s, off, 0] = last_d[0]
            persist_d[s, off, 1] = last_d[1]
    return _RefGrids(day_lo, day_hi, ref_h, persist_h, ref_d, persist_d,
                     list(station_names), ref_index.ref_type)


def _anomaly_corr_arr(obs: np.ndarray, fcst: np.ndarray, ref: np.ndarray,
                      st: np.ndarray, mask: np.ndarray,
                      station_names: list[str], min_group_n: int) -> float | None:
    """`_anomaly_corr` 的列式等价实现：同一批样本、同一个合并顺序、同一条公式。

    与逐记录版本的唯一差别是"不再构造 list"，判定条件逐条对齐：
      * `mask[i]`（模型预报有限）——原实现的第一道门；
      * `ref` 有限（原实现 `rv is None or not np.isfinite(rv)`）；
      * obs / fcst 不是缺测（原实现 `o is None or f is None`，缺测在数组里是 NaN，
        所以用 `~isnan`；**不用 isfinite**——原实现允许 ±inf 进相关系数，
        用了 isfinite 会改变样本集合）。
    站内顺序 = 原记录顺序（掩膜只过滤不重排）；站与站之间的合并顺序按**站名
    排序**——原实现是 `sorted(by.items())`，而 Fisher-z 的求和顺序会影响最后
    几位，不能图省事改成编码顺序。
    """
    sel = mask & np.isfinite(ref) & ~np.isnan(obs) & ~np.isnan(fcst)
    if not sel.any():
        return None
    o_all = obs[sel] - ref[sel]
    f_all = fcst[sel] - ref[sel]
    codes = st[sel]
    rs: list[float] = []
    ns: list[int] = []
    present = np.unique(codes)
    order = sorted((int(c) for c in present),
                   key=lambda c: station_names[c])
    for c in order:
        m = codes == c
        n = int(m.sum())
        if n < min_group_n:
            continue
        o = o_all[m]
        f = f_all[m]
        if np.std(o) <= 0 or np.std(f) <= 0:
            continue
        rho = float(np.corrcoef(f, o)[0, 1])
        if not np.isfinite(rho):
            continue
        rs.append(max(-0.999, min(0.999, rho)))
        ns.append(n)
    if not rs:
        # 站内样本不足 → 池化（与逐记录版本同一个兜底）；池化顺序 = 各站按
        # 首次出现次序拼接，那正是"站编码升序 + 站内保持原序"的稳定排序。
        if int(sel.sum()) < min_group_n:
            return None
        idx = np.argsort(codes, kind="stable")
        o = o_all[idx]
        f = f_all[idx]
        if np.std(o) <= 0 or np.std(f) <= 0:
            return None
        rho = float(np.corrcoef(f, o)[0, 1])
        return max(-0.999, min(0.999, rho)) if np.isfinite(rho) else None
    return _stats.fisher_z_combine(rs, ns)


def _temp_reference_stats_grid(pt, idx: np.ndarray, grids: _RefGrids, *,
                               kind: str, half: str | None, limits,
                               min_sample: int) -> dict:
    """`_temp_reference_stats` 的列式快路径：格子内一次数组索引，零 Python 循环。

    `idx` 是该格子在 PairTable 里的行下标（`hourly_cell` / `daily_cell` 的输出，
    已按原记录序稳定排好）。越界的日期（不在网格覆盖范围）→ NaN，等价于原实现
    字典查不到时返回 None。
    """
    n_days = grids.n_days
    if kind == "hourly":
        st = pt.h_station_all[idx]
        off = pt.h_day_abs[idx] - grids.day_lo
        oi = pt.h_issue_day[idx] - grids.day_lo
        bad = (off < 0) | (off >= n_days) | (oi < 0) | (oi >= n_days)
        off_c = np.clip(off, 0, n_days - 1)
        oi_c = np.clip(oi, 0, n_days - 1)
        hour = pt.h_hour[idx].astype(np.int64)
        ref = grids.ref_h[st, off_c, hour]
        persist = grids.persist_h[st, oi_c, hour]
        obs = pt.h_temp_o[idx]
        fcst = pt.h_temp_f[idx]
    else:
        half_i = 0 if half == "max" else 1
        st = pt.d_station_all[idx]
        off = pt.d_day_abs[idx] - grids.day_lo
        oi = pt.d_issue_day[idx] - grids.day_lo
        bad = (off < 0) | (off >= n_days) | (oi < 0) | (oi >= n_days)
        off_c = np.clip(off, 0, n_days - 1)
        oi_c = np.clip(oi, 0, n_days - 1)
        ref = grids.ref_d[st, off_c, half_i]
        persist = grids.persist_d[st, oi_c, half_i]
        if half == "max":
            obs, fcst = pt.d_max_o[idx], pt.d_max_f[idx]
        else:
            obs, fcst = pt.d_min_o[idx], pt.d_min_f[idx]
    if bad.any():
        ref = ref.copy()
        persist = persist.copy()
        ref[bad] = np.nan
        persist[bad] = np.nan
    # 与原实现同一个掩膜定义：只要求**预报侧**有限（观测侧的缺测由
    # `_ref_stats` 内部的 isfinite 掩膜负责，两处合起来与旧实现逐位一致）
    fcst_mask = np.isfinite(fcst)
    stats = _ref_stats(obs, ref, persist, limits, min_sample,
                       mask=fcst_mask, ref_type=grids.ref_type)
    stats["r_anom"] = _anomaly_corr_arr(
        obs, fcst, ref, st, fcst_mask, grids.station_names,
        _stats.group_min_n(kind))
    return stats


def _temp_reference_stats(recs: list[dict], ref_index: _ReferenceIndex,
                          kind: str, half: str | None,
                          limits, min_sample: int) -> dict:
    """一个温度格子的参照统计 + 异常相关（**逐记录回退路径**）。

    生产主路径已改走 `_temp_reference_stats_grid`（列式 + 参照网格，逐位等价，
    见 `_RefGrids` 的说明）。本函数保留给非 fixed 口径、时间轴退化与非
    PairTable 调用方，同时是两条路径对拍时的基准实现。
    """
    if kind == "hourly":
        ref_vals = [ref_index.hourly_ref(r["station"], r["valid_iso"],
                                         r.get("issue_iso")) for r in recs]
        persist_vals = [ref_index.hourly_persist(r["station"], r["valid_iso"],
                                                 r.get("issue_iso")) for r in recs]
        obs_key, fcst_key = "temp_obs", "temp_fcst"
    else:
        ref_vals = [ref_index.daily_ref(r["station"], r["valid_day"], half,
                                        r.get("issue_iso")) for r in recs]
        persist_vals = [ref_index.daily_persist(r["station"], r["valid_day"], half,
                                                r.get("issue_iso")) for r in recs]
        obs_key = "temp_max_obs" if half == "max" else "temp_min_obs"
        fcst_key = "temp_max_fcst" if half == "max" else "temp_min_fcst"
    obs = np.asarray([r.get(obs_key) for r in recs], dtype=float)
    # skill-v4（P1）：参照与模型误差必须同批样本。旧实现用全部观测算
    # rmse_ref/mae_ref/acc_ref，模型误差却只在 fcst 有值的行上算；部分覆盖
    # 的源于是拿“易样本误差”对“全样本参照”。这里用预报有效掩膜锁死同一批行。
    fcst_mask = np.asarray([
        isinstance(r.get(fcst_key), (int, float)) and np.isfinite(r.get(fcst_key))
        for r in recs], dtype=bool)
    stats = _ref_stats(obs, ref_vals, persist_vals, limits, min_sample,
                       mask=fcst_mask, ref_type=ref_index.ref_type)
    stats["r_anom"] = _anomaly_corr(
        recs, ref_vals, obs_key, fcst_key,
        min_group_n=_stats.group_min_n(kind),
        mask=fcst_mask)
    return stats


def _ref_stats(obs, ref, persist, limits, min_sample: int,
               mask: np.ndarray | None = None,
               ref_type: str = "climatology") -> dict:
    """观测 vs 参照/持续性的误差统计；不足样本 → available=False（不出分）。

    `mask`：只保留“模型预报有效”的行，保证 **分子（模型误差）与分母（参照误差）
    是同一批样本**。旧实现用全部观测算参照、只用预报有效行算模型误差，部分覆盖
    的源会拿两批样本比 skill。
    """
    o = np.asarray(obs, dtype=float)
    r = np.asarray(ref, dtype=float)
    p = np.asarray(persist, dtype=float)
    valid = np.isfinite(o) & np.isfinite(r)
    pv = np.isfinite(o) & np.isfinite(p)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != o.shape:
            raise ValueError(f"mask 形状 {m.shape} 与观测 {o.shape} 不一致")
        valid &= m
        pv &= m
    n = int(valid.sum())
    out = {"available": False, "ref_type": None, "n": n, "rmse_ref": None,
           "mae_ref": None, "acc1_ref": None, "acc2_ref": None,
           "mbe_ref": None, "slope_ref": None,
           "persist_n": int(pv.sum()), "persist_rmse": None, "persist_mae": None,
           "persist_acc1": None, "persist_acc2": None}

    def _bias_slope(x_ref: np.ndarray, x_obs: np.ndarray) -> tuple[float, float | None]:
        e = x_obs - x_ref
        mbe = float(np.mean(e))
        slope = None
        if x_ref.size >= 2:
            var = float(np.var(x_ref))
            if var > 0 and np.isfinite(var):
                cov = float(np.mean((x_ref - x_ref.mean()) * (x_obs - x_obs.mean())))
                if np.isfinite(cov):
                    slope = cov / var
        return mbe, (float(slope) if slope is not None and np.isfinite(slope)
                     else None)

    pn = int(pv.sum())
    if pn >= min_sample:
        pe = o[pv] - p[pv]
        out["persist_rmse"] = float(np.sqrt(np.mean(pe * pe)))
        out["persist_mae"] = float(np.mean(np.abs(pe)))
        for lim in limits:
            out[f"persist_acc{lim}"] = float(100.0 * np.mean(np.abs(pe) <= lim))
    if n >= min_sample:
        e = o[valid] - r[valid]
        out["rmse_ref"] = float(np.sqrt(np.mean(e * e)))
        out["mae_ref"] = float(np.mean(np.abs(e)))
        for lim in limits:
            out[f"acc{lim}_ref"] = float(100.0 * np.mean(np.abs(e) <= lim))
        out["mbe_ref"], out["slope_ref"] = _bias_slope(r[valid], o[valid])
        out["available"] = True
        out["ref_type"] = ref_type
        return out
    # 气候参照尚未攒够（窗口头几天）→ 用持续性兜底，明确标 ref_type；
    # 绝不回退到“该桶样本均值”（那会让分数恒等于 50）。
    if pn >= min_sample:
        out["rmse_ref"] = out["persist_rmse"]
        out["mae_ref"] = out["persist_mae"]
        for lim in limits:
            out[f"acc{lim}_ref"] = out[f"persist_acc{lim}"]
        out["mbe_ref"], out["slope_ref"] = _bias_slope(p[pv], o[pv])
        out["available"] = True
        out["ref_type"] = "persistence"
    return out


def _anomaly_corr(recs: list[dict], ref_vals, ka: str, kb: str,
                  min_group_n: int = GROUP_MIN_N,
                  mask: np.ndarray | None = None) -> float | None:
    """预报异常与观测异常的站内相关，Fisher-z 合并。

    异常 = 原始值 − 同一时刻的过去-only 气候参照。原始 r 混入季节均值与站点
    气候差异，中长期会虚高；异常相关才是"起伏同步不同步"。
    `mask`：只保留模型预报有效的行，与 `_ref_stats` 同一批样本。
    """
    by: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for i, (r, rv) in enumerate(zip(recs, ref_vals)):
        if mask is not None and not bool(mask[i]):
            continue
        if rv is None or not np.isfinite(rv):
            continue
        o, f = r.get(ka), r.get(kb)
        if o is None or f is None:
            continue
        by[r["station"]].append((float(o), float(f), float(rv)))
    rs, ns = [], []
    for _sid, rows in sorted(by.items()):
        if len(rows) < min_group_n:
            continue
        o = np.asarray([x[0] - x[2] for x in rows], dtype=float)
        f = np.asarray([x[1] - x[2] for x in rows], dtype=float)
        if np.std(o) <= 0 or np.std(f) <= 0:
            continue
        rho = float(np.corrcoef(f, o)[0, 1])
        if not np.isfinite(rho):
            continue
        rs.append(max(-0.999, min(0.999, rho)))
        ns.append(len(rows))
    if not rs:
        # 站内样本不足时回退池化（日轨每站每格常只有 7 天，站内 30 条门槛
        # 永远过不了；池化至少保留“异常起伏同步”的方向信息）。
        all_rows = [row for rows in by.values() for row in rows]
        if len(all_rows) < min_group_n:
            return None
        o = np.asarray([x[0] - x[2] for x in all_rows], dtype=float)
        f = np.asarray([x[1] - x[2] for x in all_rows], dtype=float)
        if np.std(o) <= 0 or np.std(f) <= 0:
            return None
        rho = float(np.corrcoef(f, o)[0, 1])
        return max(-0.999, min(0.999, rho)) if np.isfinite(rho) else None
    return _stats.fisher_z_combine(rs, ns)


def _precip_ref_arrays(ref_index: _ReferenceIndex, recs: list[dict],
                       kind: str, thresholds: tuple[float, ...]) -> tuple | None:
    """逐样本的降水气候参照（p_ref[k], mean_ref）；不可用处为 NaN。

    参照只由 issue 之前的观测构造（`_ReferenceIndex.precip_ref_*`），与模型
    预报、与参评池都无关。这里把“每个样本的参照”铺成与 obs/fcst 同长的数组，
    以便模型损失与参照损失落在**同一批样本**上。
    """
    ps: list[list[float]] = []
    means: list[float] = []
    for r in recs:
        got = None
        if kind == "hourly":
            got = ref_index.precip_ref_hourly(
                r["station"], r["valid_iso"], r.get("issue_iso"), thresholds)
        else:
            got = ref_index.precip_ref_daily(
                r["station"], r["valid_day"], r.get("issue_iso"), thresholds)
        if got is None:
            ps.append([float("nan")] * len(thresholds))
            means.append(float("nan"))
        else:
            ps.append([float(x) for x in got["p"]])
            means.append(float(got["mean"]))
    if not ps:
        return None
    p_cols = [np.asarray([row[k] for row in ps], dtype=float)
              for k in range(len(thresholds))]
    return p_cols, np.asarray(means, dtype=float)




# ----------------------------------------------------------------- 报告组装
def _pool(records, keys, filt=None):
    o, f = [], []
    for r in records:
        if filt and not filt(r):
            continue
        o.append(r[keys[0]])
        f.append(r[keys[1]])
    return o, f


def _farrays(records, keys) -> tuple[np.ndarray, np.ndarray]:
    """两条值列 → float64 数组（None → NaN），供指标函数直接消费。

    I4 守卫（最容易在这里踩坑，故显式写明）：**NaN 只是"缺测在数组里的表示"，
    不是判定依据**。判定仍由 `temp_metrics` / `precip_metrics` 内部的
    `isfinite` / `isnan` 掩膜完成——它们本来就会对含 None 的 list 做
    `np.asarray(..., dtype=float)`（None → NaN），这里提前转换的结果与之逐位
    相同。转成数组而不是 list 的唯一目的是让并行分发（pickle）便宜一个数量级。
    """
    ka, kb = keys
    return (np.asarray([r[ka] for r in records], dtype=float),
            np.asarray([r[kb] for r in records], dtype=float))


# 进程内 _preload 缓存：key = (数据根, 站点, 模型, 数据版本)。同一次 `all`/`report`
# 进程里，总榜 → 健康度 → 月度归档重建会先后发起 2~N 次全量读盘（每次数千个
# 文件 + JSON 解析），读的却是同一批数据——直到有写路径落盘（storage 的
# data_version 递增）为止。缓存只在版本一致时命中，正确性不依赖任何时序假设。
_PRELOAD_CACHE: tuple[tuple, dict, dict] | None = None


def clear_preload_cache() -> None:
    """丢弃进程内预加载缓存（测试隔离 / 强制重读用）。"""
    global _PRELOAD_CACHE
    _PRELOAD_CACHE = None


def _preload(station_ids: list[str], models: list[str]) -> tuple[dict, dict]:
    """一次 IO 读全所有观测与快照，下游各节共用（P3-2：同批文件此前被读 4 遍）。"""
    global _PRELOAD_CACHE
    from .storage import _root, data_version
    # 沿袭规范化：请求旧 id 与请求接替 id 得到同一批快照，且绝不重复加载——
    # 否则 verify 的 Merkle 重算会双重计入，根必然对不上清单
    models = canonical_models(models)
    key = (str(_root()), tuple(station_ids), tuple(models), data_version())
    if _PRELOAD_CACHE is not None and _PRELOAD_CACHE[0] == key:
        return _PRELOAD_CACHE[1], _PRELOAD_CACHE[2]
    obs_maps = {sid: load_obs(sid) for sid in station_ids}
    snapshots = {(sid, m): list_forecast_snapshots(sid, m)
                 for sid in station_ids for m in models}
    _PRELOAD_CACHE = (key, obs_maps, snapshots)
    return obs_maps, snapshots


def _build_report_unlocked(station_ids, models, eval_cfg, start_dt, end_dt,
                          period_label: str, is_monthly: bool = False) -> dict:
    # 模型列表先按沿袭表规范化：旧 id 折叠到接替 id 并去重（保序）。评估集合、
    # 分桶、榜单全部只认规范 id——归并进来的历史存档（物理键仍是旧 id）经
    # collect 的记录归属映射落到接替系列名下，绝不重复入样。
    models = canonical_models(models)
    # 评分换算斜率：config eval.score_slopes（季度标定冻结值）覆盖代码缺省。
    # 必须在任何子分计算之前装载——榜单、走势、敏感性、诊断要跑在**同一把尺子**上；
    # meta.score_slopes 留痕当期值，渲染层回放同一份，保证"评分构成"表与实际换算一致。
    apply_score_slopes(eval_cfg.get("score_slopes") if eval_cfg else None)
    # 综合分技能指数缩放（见 config eval.score_index_gain）：同样必须在任何评分
    # 计算之前装载——榜单、走势、敏感性、bootstrap 要跑在**同一把尺子**上。
    apply_score_index_gain(
        (eval_cfg.get("score_index_gain") if eval_cfg else None),
        (eval_cfg.get("score_index_center") if eval_cfg else None))
    # 综合分第二层缩放（2026-10-25，复核 P4）：同样在所有评分之前装载——
    # 榜单、走势、bootstrap 必须跑在同一把尺子上。
    apply_composite_gain(
        (eval_cfg.get("score_composite_gain") if eval_cfg else None),
        (eval_cfg.get("score_index_center") if eval_cfg else None))
    # 降水分"最小存活权重"门槛（P8 修法）：装载点在所有降水评分之前——门槛
    # 同时约束点估计（precip_score → _weighted_score）与 bootstrap（stats
    # 的同一个全局），config eval.precip_min_surviving_weight 可覆盖冻结缺省。
    apply_precip_min_weight(
        eval_cfg.get("precip_min_surviving_weight") if eval_cfg else None)
    limits = eval_cfg["temp_accuracy_limits"]
    thr = eval_cfg["rain_threshold_mm"]
    thr_daily = eval_cfg.get("rain_daily_threshold_mm", 1.0)
    # 小时榜的降水阈值：0.1mm/h 口径被毛毛雨偏差主导（详见脚本里的标定说明），
    # 缺省 1mm/h 是 2026-09-24 在真实存档上扫描出来的结果。
    thr_hourly = float(eval_cfg.get("rain_hourly_threshold_mm", 1.0))
    min_sample = eval_cfg["min_sample"]
    min_board_neff = eval_cfg.get("min_board_neff", 30)
    # 降水维的入围门槛单独设：n_eff_rain 数的是"独立雨日判定"（≈ 站×天），
    # 与温度侧的"独立误差样本"不是一个量级，套用同一个 30 会把只差一点的源
    # 一刀切掉（实测 MSN 28 个雨日判定 vs 全员 48 个）。默认 20 ≈ 5 天×4 站。
    min_board_neff_rain = int(eval_cfg.get("min_board_neff_rain", 20))
    # 日榜温度维的入围门槛（2026-09 双轨道新增）：日最高/最低的 n_eff 数的是
    # "独立自然日"，与逐小时温度 n_eff 的"独立小时误差"不是一个单位，必须单独设。
    min_board_neff_daily = int(eval_cfg.get("min_board_neff_daily", 20))
    # 降水事件证据门（2026-10-23）：n_eff 的"雨/无雨判定"被干燥小时主导，
    # 直接数独立雨事件 / 雨日，防止"样本量够但没下过几场雨"的源参与排名。
    min_board_rain_events = int(eval_cfg.get(
        "min_board_rain_events", DEFAULT_EVAL["min_board_rain_events"]))
    min_board_rain_days = int(eval_cfg.get(
        "min_board_rain_days", DEFAULT_EVAL["min_board_rain_days"]))
    bootstrap_runs = int(eval_cfg.get("bootstrap_runs", 500))
    sensitivity_runs = int(eval_cfg.get("sensitivity_runs", 500))
    hourly_lead_days = eval_cfg["hourly_lead_days"]
    daily_max_offset = eval_cfg["daily_max_offset_days"]
    daily_min_hours = eval_cfg.get("daily_min_hours", 20)
    daily_source_fallback = bool(eval_cfg.get("daily_source_fallback", True))
    # ---- 对抗式审查 P0-1 / P0-2 / P1-2 / P1-4 / P1-5 的口径开关 ----
    cell_weighting = str(eval_cfg.get("board_cell_weighting", "neff"))
    min_cell_neff = float(eval_cfg.get("min_cell_neff", 15))
    min_col_frac = float(eval_cfg.get("board_min_col_frac", 0.5))
    ridge = float(eval_cfg.get("board_ridge", 0.0))
    long_tail = bool(eval_cfg.get("board_long_tail_board", True))
    macro_w = tuple(eval_cfg.get("macro_weight_range", (0.30, 0.70)))
    # 入设计格子数门槛（2026-10-25，复核 P0-1）：按**每条轨道**数入设计的天桶数。
    min_board_cells = int(eval_cfg.get("min_board_cells",
                                      DEFAULT_EVAL["min_board_cells"]))
    # 7 天日历分块的块长（方案 A，2026-10-31）：周一锚定，块作为加法模型第二个列轴。
    block_days_cfg = int(eval_cfg.get("board_block_days",
                                      DEFAULT_EVAL["board_block_days"]))
    # 小时:日 的宏观权重（2026-10-25，复核 P1）：日轨 0.5 = 2:1。
    daily_track_weight = float(eval_cfg.get("daily_track_weight", 0.5))
    score_scheme_cfg = str(eval_cfg.get(
        "score_scheme", DEFAULT_EVAL.get("score_scheme", "skill-v3")))
    apply_score_scheme(score_scheme_cfg)
    apply_score_v9_params(
        eval_cfg.get("score_v9_min_coverage",
                     DEFAULT_EVAL.get("score_v9_min_coverage")),
        eval_cfg.get("score_v9_min_events",
                     DEFAULT_EVAL.get("score_v9_min_events")),
        eval_cfg.get("score_v9_occ_weight",
                     DEFAULT_EVAL.get("score_v9_occ_weight")),
        eval_cfg.get("score_v9_amt_weight",
                     DEFAULT_EVAL.get("score_v9_amt_weight")))
    # 参照模式：配置是唯一入口（见 `apply_score_ref_params` 的说明）。
    apply_score_ref_params(
        eval_cfg.get("score_ref_mode", DEFAULT_EVAL.get("score_ref_mode")),
        eval_cfg.get("score_ref_smooth_days",
                     DEFAULT_EVAL.get("score_ref_smooth_days")))
    require_complete = bool(eval_cfg.get("require_complete_snapshots", True))
    # 封存时点门槛（审查 P1-4）：默认开——"预报必须在实况之前封存"不该只是口号。
    # 关掉它可退回旧口径做对照，两份报告的差就是这一个开关的代价。
    require_frozen = bool(eval_cfg.get("require_frozen_samples", True))

    obs_maps, snapshots = _preload(station_ids, models)
    # skill-v18 的原始快照抽取与 bootstrap 在 collect/块面板之前完成：此刻内存里
    # 只有观测与快照，避免与 630 万条配对记录、PairTable、分块缓存叠加造成峰值。
    seven_blocks = _seven_day_blocks(start_dt, end_dt, block_days_cfg)
    v18_early: dict | None = None
    v19_early: dict | None = None
    if is_v18_family():
        from .score_v18 import config_from_mapping as _cfg18, score_panel_v18
        import time as _time_mod
        _t_v18 = _time_mod.perf_counter()
        v18_early = score_panel_v18(
            obs_maps, snapshots, station_ids, models, start_dt, end_dt,
            seven_blocks, _cfg18(eval_cfg or {}), bootstrap=True)
        logger.info("skill-v18 内核（含 bootstrap）用时 %.1fs",
                    _time_mod.perf_counter() - _t_v18)
        import gc as _gc
        _gc.collect()
    elif is_v19_family():
        from .score_v19 import config_from_mapping as _cfg19, score_panel_v19
        import time as _time_mod
        _t_v19 = _time_mod.perf_counter()
        v19_early = score_panel_v19(
            obs_maps, snapshots, station_ids, models, start_dt, end_dt,
            seven_blocks, _cfg19(eval_cfg or {}), bootstrap=True,
            require_complete=require_complete)
        logger.info("skill-v19 内核（含 bootstrap）用时 %.1fs",
                    _time_mod.perf_counter() - _t_v19)
        import gc as _gc
        _gc.collect()
    ref_window = int(eval_cfg.get("score_ref_window_days",
                                  DEFAULT_EVAL.get("score_ref_window_days", 15)))
    ref_min = int(eval_cfg.get("score_ref_min_days",
                               DEFAULT_EVAL.get("score_ref_min_days", 5)))
    # 参照索引的尺子 = 装载进来的 `SCORE_REF_MODE`（**不是**写死的常量）：
    # 2026-12-13 这里曾硬编码 "fixed_trailing"，让配置里的口径键彻底失效。
    ref_index = _build_reference_index(
        station_ids, obs_maps, window_days=ref_window, min_days=ref_min,
        mode=(SCORE_REF_MODE if (SCORE_SCHEME in SKILL_SCHEMES) else "target"),
        daily_min_hours=int(daily_min_hours))
    excluded_incomplete = _count_incomplete(snapshots)
    collect_stats: dict = {}
    hourly, daily = collect(station_ids, models, start_dt, end_dt,
                            hourly_lead_days, daily_max_offset, daily_min_hours,
                            daily_source_fallback,
                            obs_maps=obs_maps, snapshots=snapshots,
                            require_complete=require_complete,
                            require_frozen=require_frozen,
                            stats=collect_stats,
                            lead_reference=str(eval_cfg.get(
                                "score_v17_lead_reference", "issue")))

    # 按模型分组一次，后续所有 per-model 统计只遍历各自的记录（不做全量重扫）
    by_model: dict[str, list] = {m: [] for m in models}
    for r in hourly:
        if r["model"] in by_model:
            by_model[r["model"]].append(r)
    daily_by_model: dict[str, list] = {m: [] for m in models}
    for r in daily:
        if r["model"] in daily_by_model:
            daily_by_model[r["model"]].append(r)

    # ---- 列式配对表（Phase 2）：一次构建，供 n_eff 与充分统计量表复用 ----
    # 为什么在这里建：n_eff 有 2,044 次调用、每次都要把同一批记录重新扫一遍
    # （合计 9.7 s），充分统计量表还要再扫一遍（10.7 s）。列式表让"扫记录"从
    # 每格一次变成全程一次。表是**可重建的视图**，删掉它一切照旧。
    eval_days_list = _stats.eval_days(hourly, daily)
    pt = PairTable(hourly, daily, models, station_ids, eval_days_list) \
        if (hourly or daily) else None

    # ---- 参照网格（2026-12 性能轮）----
    # 参照/持续性只取决于（站, 自然日, 小时），与模型、与格子无关；格子化之后
    # 每个格子的参照统计从"逐记录两次函数调用"变成"三次整数下标 + 一次取值"。
    # 网格覆盖范围取有效日与起报日的并集——起报日可能早于窗口起点，漏掉它
    # 会让窗口头几天的持续性对照静默变成缺测。
    ref_grids = None
    if pt is not None and pt.h_day_abs is not None:
        day_abs_all = [pt.h_day_abs, pt.h_issue_day]
        if pt.d_day_abs is not None:
            day_abs_all += [pt.d_day_abs, pt.d_issue_day]
        day_abs_all = [a for a in day_abs_all if a is not None and a.size]
        if day_abs_all:
            lo = min(int(a.min()) for a in day_abs_all)
            hi = max(int(a.max()) for a in day_abs_all)
            ref_grids = _build_ref_grids(ref_index, pt.station_names_all, lo, hi)

    # ---- 指标计算：先收集全部格子，再一次分派（可并行，见 parallel.py）----
    # 每次 temp_metrics / precip_metrics 调用对应一个 (模型, 天桶, 轨道) 格子，
    # 彼此独立、无共享状态。攒成一批再分派，才能在 runner 的多核上真正并行；
    # 逐格内联调用只能串行。收集阶段只做"取数 + 算 n_eff"，不做 cyeva 计算。
    rain_error_limits = tuple(eval_cfg.get("rain_error_accuracy_limits_mm", ()))
    graded_backend = str(eval_cfg.get("graded_backend", DEFAULT_GRADED_BACKEND))
    jobs_temp: list[tuple[tuple, dict]] = []
    slots_temp: list[tuple[dict, str]] = []
    refs_temp: list[dict | None] = []
    jobs_precip: list[tuple[tuple, dict]] = []
    slots_precip: list[tuple[dict, str]] = []

    def add_temp(target: dict, key: str, args: tuple, kw: dict,
                 ref: dict | None = None) -> None:
        jobs_temp.append((args, kw))
        slots_temp.append((target, key))
        refs_temp.append(ref)

    def add_precip(target: dict, key: str, args: tuple, kw: dict) -> None:
        jobs_precip.append((args, kw))
        slots_precip.append((target, key))

    # ---- 评分卡（模型级）----
    # 24h/72h 池 = 固定时效窗的 pooled 指标；all 池 = 评估窗口内全部逐小时样本。
    # 评分卡是明细表数据源（诊断），综合分不再从这里出（见总榜 macro 化）。
    scorecard = {}
    for mi, m in enumerate(models):
        recs = by_model[m]
        h24 = [r for r in recs if 1 <= r["lead"] <= 24]
        h72 = [r for r in recs if 1 <= r["lead"] <= 72]
        g24 = _station_groups(h24, "temp_obs", "temp_fcst")
        g72 = _station_groups(h72, "temp_obs", "temp_fcst")
        gall = _station_groups(recs, "temp_obs", "temp_fcst")
        if pt is not None:
            i24 = pt.hourly_lead_window(mi, 1, 24)
            i72 = pt.hourly_lead_window(mi, 1, 72)
            iall = pt.hourly_model(mi)
            ne_all = _n_eff_temp_columnar(pt, iall)
            ne24 = _n_eff_temp_columnar(pt, i24)
            ne72 = _n_eff_temp_columnar(pt, i72)
            re24 = _n_eff_rain_columnar(pt, i24, thr)
            re72 = _n_eff_rain_columnar(pt, i72, thr)
            re_all = _n_eff_rain_columnar(pt, iall, thr)
        else:
            ne_all, ne24, ne72 = (_n_eff_temp(recs), _n_eff_temp(h24),
                                  _n_eff_temp(h72))
            re24 = _n_eff_rain(h24, thr, "valid_iso", "lead")
            re72 = _n_eff_rain(h72, thr, "valid_iso", "lead")
            re_all = _n_eff_rain(recs, thr, "valid_iso", "lead")
        cell = scorecard.setdefault(m, {})
        add_temp(cell, "temp_24h",
                 (*_farrays(h24, ("temp_obs", "temp_fcst")), limits, min_sample),
                 {"n_eff": ne24, "groups": g24})
        add_temp(cell, "temp_72h",
                 (*_farrays(h72, ("temp_obs", "temp_fcst")), limits, min_sample),
                 {"n_eff": ne72, "groups": g72})
        add_temp(cell, "temp_all",
                 (*_farrays(recs, ("temp_obs", "temp_fcst")), limits, min_sample),
                 {"n_eff": ne_all, "groups": gall})
        add_precip(cell, "precip_24h",
                   (*_farrays(h24, ("rain_obs", "rain_fcst")), thr, min_sample),
                   {"n_eff": re24, "error_limits": rain_error_limits})
        add_precip(cell, "precip_72h",
                   (*_farrays(h72, ("rain_obs", "rain_fcst")), thr, min_sample),
                   {"n_eff": re72, "error_limits": rain_error_limits})
        add_precip(cell, "precip_all",
                   (*_farrays(recs, ("rain_obs", "rain_fcst")), thr, min_sample),
                   {"n_eff": re_all, "error_limits": rain_error_limits})

    # ---- 逐小时按天桶：温度（入分）/ 逐小时降水（诊断，含 1h 雨强分级） ----
    # 按天桶分组只做**一次**：下面的温度/诊断降水循环与"小时榜入分降水"循环此前
    # 各自对 by_model[m] 全量重扫一遍，做的是同一件事。分组结果与逐模型分别分组
    # 的记录顺序逐位一致（同一遍历顺序），下游 _farrays/_pool/指标值完全不变。
    hourly_by_bucket: dict[str, dict[int, list]] = {}
    for m in models:
        buckets: dict[int, list] = defaultdict(list)
        for r in by_model[m]:
            buckets[r["bucket"]].append(r)
        hourly_by_bucket[m] = buckets
    temp_hourly: dict[str, dict] = {}
    precip_hourly: dict[str, dict] = {}
    for mi, m in enumerate(models):
        by_bucket = hourly_by_bucket[m]
        temp_hourly[m] = {}
        precip_hourly[m] = {}
        for b in range(1, hourly_lead_days + 1):
            recs = by_bucket.get(b, [])
            to, tf = _farrays(recs, ("temp_obs", "temp_fcst"))
            ro, rf = _farrays(recs, ("rain_obs", "rain_fcst"))
            icell = pt.hourly_cell(mi, b) if pt is not None else None
            ne_t = (_n_eff_temp_columnar(pt, icell) if icell is not None
                    else _n_eff_temp(recs))
            ne_r = (_n_eff_rain_columnar(pt, icell, thr) if icell is not None
                    else _n_eff_rain(recs, thr, "valid_iso", "lead"))
            add_temp(temp_hourly[m], f"{b}d", (to, tf, limits, min_sample),
                     {"n_eff": ne_t,
                      "groups": _station_groups(recs, "temp_obs", "temp_fcst")},
                     ref=(_temp_reference_stats_grid(
                         pt, icell, ref_grids, kind="hourly", half=None,
                         limits=limits, min_sample=min_sample)
                         if (ref_grids is not None and icell is not None
                             and icell.size)
                         else _temp_reference_stats(recs, ref_index, "hourly",
                                                    None, limits, min_sample)))
            add_precip(precip_hourly[m], f"{b}d", (ro, rf, thr, min_sample),
                       {"kind": "1h", "graded_levs": HOURLY_GRADED_LEVS,
                        "n_eff": ne_r, "graded_backend": graded_backend,
                        "error_limits": rain_error_limits})

    # ---- 小时榜的降水维：逐小时晴雨 @ rain_hourly_threshold_mm ----
    # 同一份逐小时样本，两个用途不能混：precip_hourly（上）用 0.1mm 口径算全套
    # 指标给明细表做诊断；这里用 1mm/h 口径给出**入分**的那一组二分类指标。
    # 分开的理由不是"两套都想要"，而是在 0.1mm 下这个分数测的是谁更少毛毛雨：
    # 预报基率 24.5% 对实况 8.94%（BIAS 中位数 2.69），ETS 挤在 0.02~0.34。
    # 阈值提到 1mm/h 后基率回到同一水平（5.66% vs 4.64%，BIAS 1.26），ETS 中位数
    # 也最高——分数这才开始测技巧（标定见 scripts/calibrate_hourly_threshold.py）。
    precip_hourly_score: dict[str, dict] = {}
    # 雨强档位区间：小时轨走 1h 口径（中雨 2~4.9 mm/h、大雨 5~9.9 mm/h），
    # 日轨走 24h 累计口径（中雨 ≥10 mm、大雨 ≥25 mm）。阈值只此一处且取自
    # cyeva 的配置模块（stats.grade_bounds），不手工同步第二份表。
    gb_hourly, gb_daily = _stats.grade_bounds("1h"), _stats.grade_bounds("24h")
    for mi, m in enumerate(models):
        by_bucket = hourly_by_bucket[m]
        precip_hourly_score[m] = {}
        for b in range(1, hourly_lead_days + 1):
            recs = by_bucket.get(b, [])
            ro, rf = _pool(recs, ("rain_obs", "rain_fcst"))
            icell = pt.hourly_cell(mi, b) if pt is not None else None
            ne_r = (_n_eff_rain_columnar(pt, icell, thr_hourly) if icell is not None
                    else _n_eff_rain(recs, thr_hourly, "valid_iso", "lead"))
            cell_h = _precip_score_cell(
                ro, rf, thr_hourly, min_sample, ne_r, gb_hourly,
                amt_floor=SCORE_AMT_FLOOR_HOURLY, grade_kind="1h")
            # P3（skill-v6）：强降水专项卡**随行披露**，不进任何分数。
            # 只在 v6 发布：v5 归档回放不新增字段（历史快照保持原样）。
            if True:
                cell_h["heavy_rain"] = heavy_rain_card(ro, rf, "1h", min_sample)
            precip_hourly_score[m][f"{b}d"] = cell_h

    # ---- 降水的评分轨道：按天累计（24h）+ rain_daily_threshold_mm 阈值 ----
    # 每模型每日偏移一份二分类指标（P0-3），入分的同时披露 acc 供明细。
    precip_score_daily: dict[str, dict] = {}
    for mi, m in enumerate(models):
        by_off: dict[int, list] = defaultdict(list)
        for r in daily_by_model[m]:
            by_off[r["offset"]].append(r)
        precip_score_daily[m] = {}
        # 按天轨道的桶上限是 daily_max_offset_days，不是逐小时的 hourly_lead_days——
        # 两者当前同为 16，但语义不同（逐小时时效上限 vs 按天日偏移上限），
        # 混用会让"按天能评到哪一天"被逐小时配置悄悄截断（P2-10）
        for off in range(1, daily_max_offset + 1):
            recs = by_off.get(off, [])
            ro, rf = _pool(recs, ("rain_obs", "rain_fcst"))
            dcell = pt.daily_cell(mi, off) if pt is not None else None
            ne_r = (_n_eff_rain_columnar(pt, dcell, thr_daily, daily=True)
                    if dcell is not None
                    else _n_eff_rain(recs, thr_daily, "valid_day", "offset"))
            cell_d = _precip_score_cell(
                ro, rf, thr_daily, min_sample, ne_r, gb_daily,
                amt_floor=SCORE_AMT_FLOOR_DAILY, grade_kind="24h")
            if True:
                cell_d["heavy_rain"] = heavy_rain_card(ro, rf, "24h",
                                                       min_sample)
            precip_score_daily[m][f"{off}d"] = cell_d

    # ---- 逐小时逐时效曲线（1..72h）温度 RMSE / ±2°C 准确率（轻量路径）----
    temp_lead_curve: dict[str, dict] = {m: {} for m in models}
    for m in models:
        by_lead = defaultdict(lambda: ([], []))
        for r in by_model[m]:
            if 1 <= r["lead"] <= 72:
                by_lead[r["lead"]][0].append(r["temp_obs"])
                by_lead[r["lead"]][1].append(r["temp_fcst"])
        for h, (o, f) in by_lead.items():
            mm = temp_curve_metrics(o, f, min_sample)
            # 稀疏存储：无样本的时效不输出（P3-4；页面把缺键当断点）
            if mm.get("rmse") is not None or mm.get("acc2") is not None:
                temp_lead_curve[m][f"{h}h"] = {"rmse": mm.get("rmse"),
                                               "acc2": mm.get("acc2")}

    # ---- 按天按偏移：温度（最高/最低） / 降水（诊断口径 0.1mm，含 24h 累计分级） ----
    temp_daily: dict[str, dict] = {}
    precip_daily: dict[str, dict] = {}
    for mi, m in enumerate(models):
        by_off = defaultdict(lambda: {"max": ([], []), "min": ([], []),
                                       "rain": ([], []), "recs": []})
        for r in daily_by_model[m]:
            slot = by_off[r["offset"]]
            slot["max"][0].append(r["temp_max_obs"])
            slot["max"][1].append(r["temp_max_fcst"])
            slot["min"][0].append(r["temp_min_obs"])
            slot["min"][1].append(r["temp_min_fcst"])
            slot["rain"][0].append(r["rain_obs"])
            slot["rain"][1].append(r["rain_fcst"])
            # 同一遍顺带留一份该偏移的记录（供 _station_groups 与日温度 n_eff）：
            # 原实现对每个偏移量各重扫一遍 daily_by_model[m]，16 次 O(记录数) 的
            # 全量过滤只为了再算一遍同样的事。逐偏移的记录序与"全量过滤"逐位一致，
            # 下游 _station_groups 按站分组、站内顺序不变。
            slot["recs"].append(r)
        temp_daily[m] = {}
        precip_daily[m] = {}
        for off in range(1, daily_max_offset + 1):
            sub = by_off[off]["recs"]
            # 按天温度样本量小（多数站 n<30 不参与站内合并，回退池化），仍按站分组
            gmax = _station_groups(sub, "temp_max_obs", "temp_max_fcst")
            gmin = _station_groups(sub, "temp_min_obs", "temp_min_fcst")
            # n_eff（按天轨道）：数的是"独立自然日"，与逐小时侧的"独立小时误差"
            # 不同单位。日最高/最低各自的误差序列都过一遍去重（同日多起报取最小
            # 日偏移），有效样本量进格子权重与门槛——**这一项不能缺**：缺失会让
            # 日轨的格子权重全 0，劈分设计塌缩成"所有源一个分"（2026-09-25 审查）。
            dcell = pt.daily_cell(mi, off) if pt is not None else None
            neff_b = (_n_eff_daily_temp_columnar(pt, dcell) if dcell is not None
                      else _n_eff_daily_temp(sub))
            cell = temp_daily[m].setdefault(f"{off}d", {})
            _dgrid_ok = (ref_grids is not None and dcell is not None
                         and dcell.size and pt.d_day_abs is not None)
            add_temp(cell, "max",
                     (np.asarray(by_off[off]["max"][0], dtype=float),
                      np.asarray(by_off[off]["max"][1], dtype=float),
                      limits, min_sample),
                     {"n_eff": neff_b, "groups": gmax},
                     ref=(_temp_reference_stats_grid(
                         pt, dcell, ref_grids, kind="daily", half="max",
                         limits=limits, min_sample=min_sample)
                         if _dgrid_ok
                         else _temp_reference_stats(sub, ref_index, "daily",
                                                    "max", limits, min_sample)))
            add_temp(cell, "min",
                     (np.asarray(by_off[off]["min"][0], dtype=float),
                      np.asarray(by_off[off]["min"][1], dtype=float),
                      limits, min_sample),
                     {"n_eff": neff_b, "groups": gmin},
                     ref=(_temp_reference_stats_grid(
                         pt, dcell, ref_grids, kind="daily", half="min",
                         limits=limits, min_sample=min_sample)
                         if _dgrid_ok
                         else _temp_reference_stats(sub, ref_index, "daily",
                                                    "min", limits, min_sample)))
            add_precip(precip_daily[m], f"{off}d",
                       (np.asarray(by_off[off]["rain"][0], dtype=float),
                        np.asarray(by_off[off]["rain"][1], dtype=float),
                        thr, min_sample),
                       {"kind": "24h", "graded_levs": DAILY_GRADED_LEVS,
                        "graded_backend": graded_backend,
                        "error_limits": rain_error_limits})

    # ---- 分站概览（24h 桶）：按（站, 模型）分一次组，避免 O(站×模型×全量) 重扫 ----
    by_station_model: dict[tuple, list] = {(sid, m): [] for sid in station_ids for m in models}
    for r in hourly:
        key = (r["station"], r["model"])
        if key in by_station_model:
            by_station_model[key].append(r)
    per_station = {}
    for sid in station_ids:
        per_station[sid] = {}
        for m in models:
            h = [r for r in by_station_model[(sid, m)] if 1 <= r["lead"] <= 24]
            to, tf = _farrays(h, ("temp_obs", "temp_fcst"))
            ro, rf = _farrays(h, ("rain_obs", "rain_fcst"))
            cell = per_station[sid].setdefault(m, {})
            add_temp(cell, "temp", (to, tf, limits, min_sample), {})
            add_precip(cell, "precip", (ro, rf, thr, min_sample),
                       {"error_limits": rain_error_limits})

    # ---- 一次性分派：全部分时效格子走同一批调用（并行或串行由 parallel 决定）----
    from .parallel import map_metric_calls

    for (target, key), res, ref in zip(
            slots_temp, map_metric_calls("temp_metrics", jobs_temp), refs_temp):
        target[key] = res
        if ref is not None:
            target[key]["ref"] = ref
            target[key]["r_anom"] = ref.get("r_anom")
    for (target, key), res in zip(slots_precip,
                                  map_metric_calls("precip_metrics", jobs_precip)):
        target[key] = res

    # ---- 时间序列（最近 72h，用于预报 vs 观测叠图） ----
    ts_start = end_dt - timedelta(hours=72)
    timeseries = _build_timeseries(station_ids, models, ts_start, end_dt,
                                   obs_maps=obs_maps, snapshots=snapshots)

    # ---- 热力图：各日 × 各模型 温度（±2°C/RMSE）与逐小时晴雨（≥1mm TS/ETS） ----
    heatmap = _build_heatmap(models, hourly, limits, min_sample, thr_hourly, pt=pt)

    # ---- 覆盖率 ----
    coverage = _coverage(station_ids, start_dt, end_dt, obs_maps=obs_maps)

    # ---- 口径注记（如 AccuWeather 最近城市吸附），随报告元数据输出 ----
    model_caveats = _model_caveats(station_ids, models, snapshots=snapshots)
    # 起报锚点语义与争议口径（P0-6）：每源的 issue_source + 争议项
    model_issue = _issue_anchor_meta(models, snapshots, require_complete=require_complete)
    # ---- 数据充分性披露（P2-1/P2-2/P2-3）----
    model_status = _model_status(models, snapshots, station_ids)
    snapshot_quality = _snapshot_quality(models, snapshots)

    # ---- 分辨率层三张榜：总榜 / 小时榜 / 日榜（各带分时效子榜） ----
    # 表格排行榜、冠军横幅与趋势图共用同一套桶得分。
    # bootstrap 的单位是 **7 天日历块**（与主模型同一个块轴），不再按自相关
    # 推"块长"——见 stats.block_bootstrap_scores。

    # Holm 校正的有效检验数（审查 P1-3）：此处必须先于 bootstrap 算，因为
    # 显著性标记是在重采样归总时就地判定的。默认保守口径 m，配置为 k_eff 时
    # 才去扫 data/ 估跨源相关（那次要扫描约 20s，故仅在需要时才做）。
    holm_m_eff, holm_disclosure = (None, {"mode": "m", "k_eff": None,
                                          "m": len(models), "reason": "未启用",
                                          "note": "显著性检定用 max-T 单步（族内极值）"
                                                  "校正；mode/k_eff 仅为并列披露，"
                                                  "不改变判定"})
    if str(eval_cfg.get("holm_effective_tests", "m")).lower() == "k_eff":
        holm_m_eff, holm_disclosure = _resolve_holm_m_eff(
            eval_cfg, models, start_dt, end_dt)

    # 每条轨道的（模型, 天桶）指标源；两榜的天桶都是"起报后第 N 个自然日"，
    # 因此横轴是同一条刻度，总榜才能把它们当成同一批难度来处理。
    track_sources = {
        "hourly": {"temp": temp_hourly, "precip": precip_hourly_score},
        "daily": {"temp": temp_daily, "precip": precip_score_daily},
    }
    leaderboards: dict[str, list[dict]] = {}
    for track in TRACKS:
        src = track_sources[track]
        b_lead = hourly_lead_days if track == "hourly" else daily_max_offset
        leaderboards.update(_track_lead_boards(models, track, src, b_lead))

    # 综合天榜（"all:Nd"）：同一天桶内小时榜与日榜的合成，两轨缺一即缺。
    # 天数取两轨的较小者——综合分要求两条轨道同天都有格子，单轨延伸出去的
    # 天数（如日产品到 90 天而逐小时只到 16 天）挤不进综合，多出纯粹是空榜。
    leaderboards.update(_combined_day_boards(
        models, track_sources, min(hourly_lead_days, daily_max_offset),
        daily_track_weight=daily_track_weight))

    # ---- 7 天日历分块面板（方案 A）：块=加法模型第二个列轴 ----
    # skill-v18 不使用旧双向劈分/锚定/EB 面板：提前落好的 v18_out 已覆盖全部
    # 维度与 bootstrap，行骨架直接复用 collect 的逐格诊断，省去整张块缓存与
    # 旧设计矩阵（约 30~40 s 与数百 MB）。历史口径仍走下方原路径。
    import time as _time
    _t_blk = _time.perf_counter()
    block_fp = _block_scoring_fingerprint(eval_cfg, models, station_ids)
    gate_limits = _block_gate_limits(
        eval_cfg, len(eval_days_list),
        max((b["days"] for b in seven_blocks), default=1),
        hourly_lead_days, daily_max_offset)
    if is_v18_family() or is_v19_family():
        block_panel = {"blocks": seven_blocks, "cells": {}, "stats": {},
                       "fingerprint": block_fp}
        reference_profile = {}
        v14_refs = None
        v15_refs = None
        v16_obs_exam = None
        v17_obs_exam = None
        v17_daily_api_share = None
        difficulty_window: dict[str, dict] = {}
        if is_v19_family():
            resolution_out = _resolution_boards_v19(
                models, v19_early or {}, leaderboards,
                len(seven_blocks), hourly_lead_days)
            logger.info("skill-v19 发布层（51 榜覆盖）用时 %.1fs",
                        _time.perf_counter() - _t_blk)
        else:
            resolution_out = _resolution_boards_v18(
                models, v18_early or {}, leaderboards,
                len(seven_blocks), hourly_lead_days)
            logger.info("skill-v18 发布层（51 榜覆盖）用时 %.1fs",
                        _time.perf_counter() - _t_blk)
        _t_res = _time.perf_counter()
    else:
        block_panel = _block_panel(
            models, seven_blocks, hourly, daily,
            obs_maps=obs_maps, station_ids=station_ids,
            limits=limits, min_sample=min_sample,
            thr_hourly=thr_hourly, thr_daily=thr_daily,
            gb_hourly=gb_hourly, gb_daily=gb_daily,
            graded_backend=graded_backend, fingerprint=block_fp,
            ref_index=ref_index, pt=pt, ref_grids=ref_grids,
            v16_hourly_radius=int(eval_cfg.get("score_v16_hourly_radius", 3)))
        logger.info("分块面板就绪：%d 块（缓存 %d / 重算 %d），用时 %.1fs",
                    len(block_panel["blocks"]),
                    sum(1 for b in block_panel["blocks"] if b.get("cached")),
                    sum(1 for b in block_panel["blocks"] if not b.get("cached")),
                    _time.perf_counter() - _t_blk)
        reference_profile = _reference_profile(
            block_panel, block_panel["blocks"], hourly_lead_days, daily_max_offset)

        # skill-v14 / v15：诚实因果参照表（只读观测、源无关、池无关）。
        v14_refs = None
        v15_refs = None
        if is_v15_family():
            from .reference_v15 import build_reference_v15
            _t_ref = _time.perf_counter()
            v15_refs = build_reference_v15(
                station_ids, obs_maps, block_panel["blocks"],
                max_leads=max(int(hourly_lead_days), int(daily_max_offset)),
                daily_min_hours=daily_min_hours)
            logger.info("v15 诚实参照 + 逐块难度 + 降水证据计数就绪，用时 %.1fs",
                        _time.perf_counter() - _t_ref)
        elif is_v14_family():
            from .reference_v14 import build_honest_reference
            _t_ref = _time.perf_counter()
            _temp_ref, _amt_ref = build_honest_reference(
                station_ids, obs_maps, block_panel["blocks"],
                max_leads=max(int(hourly_lead_days), int(daily_max_offset)),
                wet_hourly_mm=float(thr_hourly),
                wet_daily_mm=float(thr_daily))
            v14_refs = (_temp_ref, _amt_ref)
            logger.info("v14 诚实参照表就绪：%d 时效，用时 %.1fs",
                        max(int(hourly_lead_days), int(daily_max_offset)),
                        _time.perf_counter() - _t_ref)

        # skill-v16 / v17 的观测侧固定考卷与阈值证据计数（只读观测，零预报源参与）
        v16_obs_exam = None
        v17_obs_exam = None
        v17_daily_api_share: dict[str, float | None] | None = None
        if is_v16_family():
            from .precip_v16 import build_obs_exam_v16
            v16_obs_exam = build_obs_exam_v16(
                obs_maps, station_ids, block_panel["blocks"],
                daily_min_hours=daily_min_hours)
        if is_v17_family():
            from .precip_v17 import build_obs_exam_v17
            v17_obs_exam = build_obs_exam_v17(
                obs_maps, station_ids, block_panel["blocks"],
                daily_min_hours=daily_min_hours)
            v17_daily_api_share = _daily_api_share_v17(models, daily)

        # 三张分辨率榜：分块加法模型 + 经验贝叶斯收缩 + 分块 bootstrap。
        _t_res = _time.perf_counter()
        difficulty_window: dict[str, dict] = {}
        v18_out: dict | None = v18_early
        resolution_out = _resolution_boards_blocks(
            models, block_panel, hourly_lead_days, daily_max_offset,
            by_model=by_model, daily_by_model=daily_by_model,
            thr_daily=thr_daily, thr_hourly=thr_hourly, min_sample=min_sample,
            gate_limits=gate_limits,
            bootstrap_runs=bootstrap_runs,
            cell_weighting=cell_weighting, min_cell_neff=min_cell_neff,
            min_col_frac=min_col_frac, ridge=ridge, long_tail_board=long_tail,
            daily_track_weight=daily_track_weight,
            model_issue=model_issue, m_eff=holm_m_eff, pt=pt,
            eval_cfg=eval_cfg, v14_refs=v14_refs, v15_refs=v15_refs,
            v16_obs_exam=v16_obs_exam, v17_obs_exam=v17_obs_exam,
            daily_api_share=v17_daily_api_share, v18_out=v18_out)
        logger.info("分块三榜（含 bootstrap）用时 %.1fs",
                    _time.perf_counter() - _t_res)
    for name, rows in resolution_out["boards"].items():
        leaderboards[name] = rows
    for name, win in resolution_out["windows"].items():
        difficulty_window[name] = win
    # skill-v9：分时效榜也由 proper-loss 重新发布。主榜已在
    # `_resolution_boards_blocks` 内覆盖；这里覆盖 "hourly:Nd/daily:Nd/all:Nd"。
    v13_out = resolution_out.get("v13")
    v9_out = resolution_out.get("v9")
    v16_out = resolution_out.get("v16")
    v17_out = resolution_out.get("v17")
    v18_out = resolution_out.get("v18")
    v19_out = resolution_out.get("v19")
    unified_out = (v19_out if v19_out is not None
                   else (v18_out if v18_out is not None
                         else (v17_out if v17_out is not None else v16_out)))
    if unified_out:
        # skill-v16/v17：全部 48 张分时效榜直接投影同一内核的逐时效分
        for key in list(leaderboards):
            if key in _BOARD_ORDER:
                continue
            board = unified_out.get("lead_boards", {}).get(key)
            if not board:
                continue
            if is_v19_family():
                # v19 分时效榜只列出在该带有作答的源；不在 v19 结果里的行不保留旧口径分。
                leaderboards[key] = [r for r in leaderboards[key]
                                     if r.get("model") in board]
            _overlay_v16_rows(leaderboards[key], board)
            leaderboards[key] = _rank_rows(leaderboards[key], keys=("score",))
    # 起报锚点/争议口径等逐源元数据合并到所有榜行（v18 主榜骨架不经过
    # _build_board_rows，需在此统一补齐；历史口径重复写入值相同，幂等）。
    if model_issue:
        for _rows in leaderboards.values():
            for _r in _rows:
                _mi_meta = model_issue.get(_r.get("model"))
                if isinstance(_mi_meta, dict):
                    _r.update(_mi_meta)
    if v9_out:
        _v9_meta = v9_out.get("meta") or {}
        _v9_min_cov = float(_v9_meta.get("min_coverage") or 0.10)
        _v9_min_ev = int(_v9_meta.get("min_events") or 30)
        for key in list(leaderboards):
            if key in _BOARD_ORDER:
                continue
            board = v9_out["lead_boards"].get(key)
            if not board:
                continue
            _overlay_v9_rows(leaderboards[key], board,
                             min_coverage=_v9_min_cov, min_events=_v9_min_ev)
            leaderboards[key] = _rank_rows(leaderboards[key], keys=("score",))
    if unified_out is None:
        for key, rows in leaderboards.items():
            rank = 0
            for r in rows:
                if r.get("qualified") and r.get("score") is not None:
                    rank += 1
                    r["rk"] = rank
                else:
                    r["rk"] = None
    else:
        # v16/v17：保留统计并列 rk / tier / Holm（绝不重编为连续整数）
        for _rows in leaderboards.values():
            for _r in _rows:
                _r["is_top"] = bool(_r.get("rk") == 1)
        # 主榜行补 hourly/daily 交叉引用列
        h_by_m = {r["model"]: r.get("score") for r in leaderboards.get("hourly") or []}
        d_by_m = {r["model"]: r.get("score") for r in leaderboards.get("daily") or []}
        for r in leaderboards.get("all") or []:
            r["hourly_score"] = h_by_m.get(r["model"])
            r["daily_score"] = d_by_m.get(r["model"])
            r["track_gap"] = (round(r["hourly_score"] - r["daily_score"], 2)
                              if r.get("hourly_score") is not None and r.get("daily_score") is not None else None)

    rain_no_skill = _rain_no_skill_buckets(leaderboards)
    if is_v18_family() or is_v19_family():
        # v18 的 50 分是效用中点；v19 的 0 分是恒定预报/无技巧。两者都不沿用旧标记。
        rain_no_skill = {}
    elif is_unified_family():
        # v16/v17 的 50 分本身就是无技巧平衡点：把中位降水分贴近 50（±2 分内）的分时效榜如实标出
        rain_no_skill = {}
        for _key, _rows in leaderboards.items():
            if ":" not in _key:
                continue
            _trk, _day = _key.split(":", 1)
            if _trk not in ("hourly", "daily"):
                continue
            _vals = [float(r["precip_score"]) for r in _rows
                     if r.get("precip_score") is not None]
            if len(_vals) >= 3:
                _med = float(np.median(_vals))
                if abs(_med - 50.0) <= 2.0:
                    rain_no_skill.setdefault(_trk, []).append(_day)
    if is_v9_family():
        # v9 不做“当前参评池多数无技巧”的门控；降水弱就如实打低分。
        rain_no_skill = {}
    # v7：页面披露必须与**实际零权重**的桶一致。v6 的页面列表来自分时效榜的
    # 聚合 ETS，面板门用的是逐格 ETS 占比——两处口径不同会让读者看到
    # "5d~8d 也有降水贡献、为什么权重是 0"的矛盾。v7 统一取面板门的逐桶结果。
    # skill-v7：发布口径的逐行证据构成（both / temp_only / precip_only / none）。
    # 页面用它回答"这张综合分到底由哪些维撑起来"，而不是让读者从两列小数猜。
    basis_counts: dict[str, int] = {}
    for _r in (leaderboards.get("all") or []):
        _b = _r.get("composite_basis")
        if _b:
            basis_counts[str(_b)] = basis_counts.get(str(_b), 0) + 1

    # 日历跨度（日历维度）：入围源各自的验证日数差异有多大
    qdays = [r["n_days"] for r in leaderboards["all"]
             if r.get("qualified") and r.get("n_days")]
    calendar_span = {
        "min_days": min(qdays) if qdays else 0,
        "max_days": max(qdays) if qdays else 0,
    }

    qualified_models = {r["model"] for r in leaderboards["all"] if r.get("qualified")}
    # 权重敏感性：与总榜同走一张劈分设计——回答的必须是"同一个估计量"的稳定性。
    # 宏观权重（温度:降水）也纳入扰动（P1-2）。
    all_win = difficulty_window.get("all", {})
    _t_ws = _time.perf_counter()
    if is_unified_family():
        # v16/v17 不做依赖旧 13 项子分的随机扰动；宏观权重 α 敏感性由内核解析给出
        ws_champions, ws_macro = [], []
    else:
        ws_champions, ws_macro = _weight_sensitivity_champions_panel(
            models, block_panel, block_panel["blocks"],
            hourly_lead_days, daily_max_offset,
            sensitivity_runs, qualified_models,
            adj_row=np.array(all_win.get("row_keep") or [], dtype=bool),
            adj_col=np.array(all_win.get("col_keep") or [], dtype=bool),
            adj_w=resolution_out["weights"].get("all"),
            adj_ridge=ridge, macro_weight_range=macro_w,
            n_blocks=len(block_panel["blocks"]))
    logger.info("权重敏感性（分块面板）用时 %.1fs",
                _time.perf_counter() - _t_ws)
    _ws_parts = ((TEMP_SKILL_PARTS, PRECIP_SKILL_PARTS)
                 if SCORE_SCHEME in SKILL_SCHEMES or (SCORE_SCHEME in SKILL_SCHEMES)
                 else (TEMP_SCORE_PARTS, PRECIP_SCORE_PARTS))
    # lead 权重方案敏感性（发现 10）：当前 / 等权 / 只到 7d。与点估计同一张
    # 设计、同一批列、同一个 rank_score 矩阵，只改格子权重。
    lead_schemes: list[dict] = []
    if (SCORE_SCHEME in SKILL_SCHEMES) and all_win:
        lead_schemes = _lead_weight_sensitivity(
            models, resolution_out["scores"]["all"],
            resolution_out["weights"].get("all"),
            row_keep=all_win.get("row_keep") or [],
            col_keep=all_win.get("col_keep") or [],
            ridge=ridge, K=len(block_panel["blocks"]),
            H=hourly_lead_days, D=daily_max_offset)
    weight_sensitivity = {
        "runs": sensitivity_runs,
        "n_parts": len(_ws_parts[0]) + len(_ws_parts[1]),
        "macro_weight_range": [float(macro_w[0]), float(macro_w[1])],
        "champions": ws_champions,
        # 宏观权重端点冠军（P0-2 前置披露）：温度占 α_lo / α_hi 时谁第一
        "macro_champions": ws_macro,
        # 名义 lead 权重 vs 实际合成权重（√n_eff × w_lead）：长时效被二次降权
        "lead_weight_shares": (all_win.get("lead_weight_shares") or {}),
        "lead_schemes": lead_schemes,
    }
    if v9_out:
        # v9 的敏感性直接重算 α 作用在 SS 上的综合分；不再披露 v8 的
        # “子分权重 ±40%”扰动（那是另一套指标体系的敏感性，不能混用）。
        _qualified = {r["model"] for r in (leaderboards.get("all") or [])
                      if r.get("qualified")}
        _macro = []
        for row in (v9_out["meta"].get("alpha_sensitivity") or []):
            cand = [(m, s) for m, s in (row.get("scores") or {}).items()
                    if m in _qualified and s is not None]
            if cand:
                m, s = max(cand, key=lambda t: t[1])
                _macro.append({"alpha": row["alpha"], "model": m,
                               "score": round(float(s), 2)})
        weight_sensitivity = {
            "runs": 0, "n_parts": 2,
            "macro_weight_range": [0.3, 0.7],
            "champions": [], "macro_champions": _macro,
            "lead_weight_shares": {}, "lead_schemes": [],
            "alpha_sensitivity": v9_out["meta"].get("alpha_sensitivity"),
            "scheme": "skill-v9",
        }
    if unified_out is not None:
        # v16/v17 的权重敏感性只扰动声明的宏观价值权重 α（温度:降水），在合格源集合上取各端点冠军
        _qualified_u = {r["model"] for r in (leaderboards.get("all") or [])
                        if r.get("qualified")}
        _macro_u: list[dict] = []
        for row in (unified_out["meta"].get("alpha_sensitivity") or []):
            cand = [(m, s) for m, s in (row.get("scores") or {}).items()
                    if m in _qualified_u and s is not None]
            if cand:
                m, s = max(cand, key=lambda t: t[1])
                _macro_u.append({"alpha": row["alpha"], "model": m,
                                 "score": round(float(s), 2)})
        weight_sensitivity = {
            "runs": 0, "n_parts": 2,
            "macro_weight_range": [0.3, 0.7],
            "champions": [], "macro_champions": _macro_u,
            "lead_weight_shares": {}, "lead_schemes": [],
            "alpha_sensitivity": unified_out["meta"].get("alpha_sensitivity"),
            "scheme": ("skill-v19" if v19_out is not None else
                       ("skill-v18" if v18_out is not None else
                        ("skill-v17" if v17_out is not None else "skill-v16"))),
        }

    # ---- 得分随时效衰减：小时/日两轨各一份 + 两轨 2:1 合成的综合口径 ----
    # （"all" 与综合天榜同式，页面 §02 三选一；榜单与趋势图永不分叉）
    score_trend = _score_trend(models, track_sources,
                               hourly_lead_days, daily_max_offset,
                               daily_track_weight=daily_track_weight)
    # `score_v13` 目前只发布**一个**榜，`trend` 是结构完整的空壳
    # （`{hourly/daily/all: {overall:{}, temp:{}, precip:{}}}`）。判"有没有内容"
    # 必须看**内层**：只看外层会不会空，会让 §02 得分衰减图整块变成空白画布，
    # 而 `all` 名字看起来还在。没有内容就保留 `_score_trend` 的分时效合成曲线
    # （与「综合 · 提前 N 天」分榜同源），不让一个占位符顶掉真数据。
    _v13_trend = (v13_out or {}).get("trend") or {}
    if any((_v13_trend.get(_t) or {}).get("overall") for _t in _v13_trend):
        score_trend = _v13_trend
    elif v9_out:
        score_trend = v9_out["trend"]
    if unified_out is not None and unified_out.get("trend"):
        # v16/v17 衰减曲线直接读取与分时效榜完全同一份已发布数值（逐位一致）
        score_trend = unified_out["trend"]

    # 按天样本来源构成（P5/P6）：逐格明细（分模型分日偏移）进
    # report["daily_source_mix"]；meta 只存窗口级汇总——报告页"日轨的样本
    # 从哪来"披露直接引用它，这也是披露被删（模板重构 54bebdc7）后恢复的
    # "补位数/总数"承诺的数据锚点。提前算好，meta 与 report 两处同源。
    daily_mix = daily_source_mix(models, daily) if daily_source_fallback else {}

    # 诊断层需要读已算好的榜单，故报告先落成一个变量，注入诊断后再返回
    report = {
        "meta": {
            "period_label": period_label,
            "is_monthly": is_monthly,
            "start": start_dt.strftime("%Y-%m-%d %H:%M"),
            "end": end_dt.strftime("%Y-%m-%d %H:%M"),
            "generated_at": floor_to_hour(end_dt).strftime("%Y-%m-%d %H:%M"),
            "models": models,
            "stations": station_ids,
            # 有效观测窗口：报告标签可能从 8/1 起，但原始观测只有 68 天；
            # 参照/评分只能按实际有观测的天算，页面必须能看见这件事。
            "effective_start": (min(eval_days_list) if eval_days_list else None),
            "effective_end": (max(eval_days_list) if eval_days_list else None),
            "effective_days": (len(eval_days_list) if eval_days_list else 0),
            "limits": limits,
            "hourly_lead_days": hourly_lead_days,
            "daily_max_offset_days": daily_max_offset,
            "rain_threshold_mm": thr,
            "rain_daily_threshold_mm": thr_daily,
            # 小时榜的降水阈值（0.1mm 口径被毛毛雨偏差主导，见配置注释）
            "rain_hourly_threshold_mm": thr_hourly,
            # 评分换算斜率（当期实际生效值）：局部敏感度 = 权重×斜率×离散度；
            # 斜率是季度标定的冻结值——披露当期值，读者才能把"评分构成"表对回配置
            "score_slopes": dict(SCORE_SLOPES),
            # skill-v3：评分方案 + 参照窗口 + 下半段压缩参数 + 主榜权重/属性清单。
            # 归档渲染按 score_scheme 分流；旧月报继续用 slope-v2。
            "score_scheme": SCORE_SCHEME,
            # skill-v9：proper-loss 口径的完整定义（权重/阈值/参照/证据门）
            "score_v9": (v9_out.get("meta") if v9_out else None),
            # skill-v13：单榜实力分 Q（参照链/阈值权重/收缩/并列纪律全部披露）。
            "score_v13": ((resolution_out.get("v13") or {}).get("meta")
                          if isinstance(resolution_out, dict) else None),
            # skill-v14：同一份考卷上的综合实力分（历史回放口径）。
            "score_v14": ((resolution_out.get("v14") or {}).get("meta")
                          if isinstance(resolution_out, dict) else None),
            # skill-v15：全谱降水 + 时间容差 + 观测定义固定考卷的单一综合分。
            "score_v15": ((resolution_out.get("v15") or {}).get("meta")
                          if isinstance(resolution_out, dict) else None),
            # skill-v16：统一无参照内核（一套公式贯穿 51 张榜与走势）的完整参数与定义披露。
            "score_v16": ((resolution_out.get("v16") or {}).get("meta")
                          if isinstance(resolution_out, dict) else None),
            # skill-v17：物理时效带 + 反重复计票 + 守恒多尺度降水 + 锚定换算。
            "score_v17": ((resolution_out.get("v17") or {}).get("meta")
                          if isinstance(resolution_out, dict) else None),
            # skill-v18：t_info 统一对齐 + 可加适当损失 + 非平衡面板 + 覆盖内期望效用。
            "score_v18": ((resolution_out.get("v18") or {}).get("meta")
                          if isinstance(resolution_out, dict) else None),
            # skill-v19：逐题有界损失 + 精确同题配对 + 标准考卷锚 + 等权降水计分。
            "score_v19": ((resolution_out.get("v19") or {}).get("meta")
                          if isinstance(resolution_out, dict) else None),
            # 单一事实源：评分口径文字定义在 SCORING.md；退役参数只列清单。
            "scoring_doc": "SCORING.md",
            "deprecated_in_skill_v5": list(
                eval_cfg.get("deprecated_in_skill_v5") or []),
            "score_skill_k": float(SCORE_SKILL_K),
            "score_ref_window_days": int(ref_window),
            "score_ref_min_days": int(ref_min),
            # 参照是共同标尺：模式与平滑窗必须可复核；固定气候态不再有
            # "跨站收缩先验"这个参与缓存却不参与计算的死参数（2026-11）。
            # 参照是共同标尺：模式与平滑窗必须可复核。这里**必须**回读
            # `SCORE_REF_MODE`——曾经写死成 "fixed_trailing"，于是 meta 与
            # 实际计算用的尺子不一致，报告在纸面上"自证"了一个假口径。
            "score_ref_mode": str(SCORE_REF_MODE),
            "score_ref_smooth_days": int(SCORE_REF_SMOOTH_DAYS),
            "score_reliability_exit": float(SCORE_RELIABILITY_EXIT),
            # 日历天分桶的**真实 lead 小时**分布（P10/P50/P90）：同一天桶内部的
            # 实际提前量并不相同，"提前 N 天"不是精确的时效刻度。
            "lead_hours_profile": _lead_hours_profile(hourly, hourly_lead_days,
                                                      pt=pt),
            # 参照自身误差随 lead 的曲线（逐天桶）：长时效高分必须能与
            # "参照变差"区分开。
            "reference_profile": reference_profile,
            "score_skill_parts": {
                "temp": [{"key": k, "weight": w, "label": lb}
                         for k, w, lb, *_ in TEMP_SKILL_PARTS],
                "precip": [{"key": k, "weight": w, "label": lb}
                           for k, w, lb, *_ in PRECIP_SKILL_PARTS],
            },
            # skill-v4：校准扣分项不是正向权重，只占“下行预算”；这里把定义、
            # λ 与最大扣分发布出来，读者才能复算“为什么这家比 50 低”。
            "score_skill_penalties": {
                "temp": {"mbe_share": 0.60, "slope_share": 0.40,
                         # skill-v5：MBE/slope 退出扣分预算（只披露），与降水对称
                         "lambda": (0.0 if (SCORE_SCHEME in SKILL_SCHEMES)
                                    else float(SCORE_PENALTY_LAMBDA_TEMP)),
                         "max_points": (0.0 if (SCORE_SCHEME in SKILL_SCHEMES)
                                        else round(50.0 * SCORE_PENALTY_LAMBDA_TEMP, 2))},
                # skill-v5：BIAS 是列联表恒等式，退出扣分预算（只披露）。
                "precip": {"bias_share": 1.0,
                           "lambda": (0.0 if (SCORE_SCHEME in SKILL_SCHEMES)
                                      else float(SCORE_PENALTY_LAMBDA_PRECIP)),
                           "max_points": (0.0 if (SCORE_SCHEME in SKILL_SCHEMES)
                                          else round(50.0 * SCORE_PENALTY_LAMBDA_PRECIP, 2))},
            },
            "score_amt_floors": {
                "hourly_mm": float(SCORE_AMT_FLOOR_HOURLY),
                "daily_mm": float(SCORE_AMT_FLOOR_DAILY),
            },
            # 锚点语义：50 是“打平参照链/参照”，不是及格线或同台平均。
            "score_skill_anchors": {
                "temp": ("50=误差打平气候态/持续性参照链；100=零误差；"
                         "低于 50=不如参照"),
                "precip": ("50=晴雨 Brier 打平气候概率参照；100=逐阈值全对；"
                           "低于 50=不如参照"),
                "composite": ("50=两维都打平各自参照；100=两维完美；"
                              "v9 以损失削减率计，v13 以逐案例技能计"),
                "rank": ("名次按发布分降序；v13 的覆盖只进辅助列不进实力；"
                         "v9 的两维必须齐备才发布综合名次"),
            },
            # skill-v5 双综合分定义与冻结参数：S 用于 §02 绝对曲线，R 用于
            # 总榜/分时效榜名次；两者不可互相替代（AX3 一号一义）。
            "score_composite": {
                "alpha": float(SCORE_COMPOSITE_ALPHA),
                "skill": {
                    "definition": "alpha*T+(1-alpha)*P",
                    "scale": "50=两维均打平同类参照；100=两维完美",
                },
                "rank": {
                    "definition": (
                        "C = 50 + α(T−50) + (1−α)(P−50)；T/P 为 0~100 绝对技能分"
                        if (SCORE_SCHEME in SKILL_SCHEMES) else
                        ("50 + scale·(α·√ρ_K,T·z_T + (1−α)·√ρ_K,P·z_P)；"
                         "z_i=(X_i−μ_i)/σ_i（原始 X，Winsor 只进 μ/σ）"
                         if False else
                         "50 + scale·√ρ_c·(α·z_T + (1−α)·z_P)/σ_d；"
                         "z_i=(X_i−μ_i)/σ_i（原始 X，Winsor 只进 μ/σ）")),
                    "scale_definition": (
                        "T/P 的量表：50=各自打平固定日历气候参照，100=完美；"
                        "C 的 1 分 = 该技能量表的 1 个百分点。聚合层用分块"
                        "双向加法模型扣掉（块 × 天桶）难度，再用经验贝叶斯按"
                        "块数 × 目标覆盖份额 q 向面板均值收缩。"
                        if (SCORE_SCHEME in SKILL_SCHEMES) else
                        ("μ_i/σ_i = 该列两维齐备同台家数的稳健中心/"
                         "尺度（中位数±k·1.4826·MAD 截断后求均值与 sd，"
                         "再向长期尺度收缩并设下限）；"
                         + ("ρ_K = K·ρ(1)/(1+(K−1)·ρ(1))，"
                            "K 为该桶实际可用的 7 天块数"
                            if False else
                            "σ_d = sqrt(α²+(1−α)²+2α(1−α)φ)；"
                            "ρ_c = 加权合成的信度（由逐维 ρ 与 φ 合成）"))),
                    "sd_temp": (None if (SCORE_SCHEME in SKILL_SCHEMES)
                                else float(SCORE_COMPOSITE_SD_TEMP)),
                    "sd_precip": (None if (SCORE_SCHEME in SKILL_SCHEMES)
                                  else float(SCORE_COMPOSITE_SD_PRECIP)),
                    "sd_prior_n": (None if (SCORE_SCHEME in SKILL_SCHEMES)
                                   else float(SCORE_BUCKET_SD_PRIOR_N)),
                    "sd_floor_frac": (None if (SCORE_SCHEME in SKILL_SCHEMES)
                                      else float(SCORE_BUCKET_SD_FLOOR_FRAC)),
                    "min_models_per_bucket": (1 if (SCORE_SCHEME in SKILL_SCHEMES)
                                              else int(SCORE_BUCKET_MIN_MODELS)),
                    "winsor_k": (None if (SCORE_SCHEME in SKILL_SCHEMES)
                                 else float(SCORE_WINSOR_K)),
                    "alpha_weighting": (
                        "Var(t_c):Var(p_c) = α²σ_T² : (1−α)²σ_P²，"
                        "σ 是绝对技能分的跨源真实离散度。α 是价值权重，"
                        "实际话语权由两维的真实差距决定——差距小的维不该被"
                        "标准化放大成同等话语权"
                        if (SCORE_SCHEME in SKILL_SCHEMES) else
                        ("Var(t_c):Var(p_c) = α²·ρ_K,T : (1−α)²·ρ_K,P"
                         "（价值权重与证据权重分开披露）"
                         if False else
                         "Var(t_c):Var(p_c) = α²:(1−α)²，"
                         "与 ρ 无关（α 是价值权重，不是最优预测权重）")),
                    "composite_mode": ("absolute_skill" if (SCORE_SCHEME in SKILL_SCHEMES) else
                                       ("evidence_weighted" if False
                                        else "common_shrink")),
                    "reliability": {
                        "estimator": (
                            "ICC(1)/ICC(K) 仍发布，但**只作描述**，不进入点估计；"
                            "聚合可靠性由分块经验贝叶斯收缩承担"
                            if (SCORE_SCHEME in SKILL_SCHEMES) else
                            ("ICC(1)：X=μ+a_m+β_k+e，剥掉块效应后 "
                             "σ²_a/(σ²_a+σ²_e)" if not False
                             else "ICC(1) → ICC(K)（Spearman-Brown）；"
                                  "打分权重用 √ICC(K)")),
                        "min_rho": float(SCORE_RELIABILITY_MIN),
                        "exit_rho": float(SCORE_RELIABILITY_EXIT),
                        "impute": "不可估 → 该维可估桶 ρ 中位数 → ρ_exit（不是 1.0）",
                        "gate_basis": ("data_availability_absolute"
                                       if (SCORE_SCHEME in SKILL_SCHEMES) else
                                       ("aggregate_icc_k" if False
                                        else "icc1")),
                    },
                    "evidence_gate": (
                        "数据可得性：该格该维有分且不是 no-skill 桶即有证据；"
                        "no-skill 桶（|ETS|≤0.05 占比>60%）的降水贡献中性为 50。"
                        "聚合层按块数 × 目标覆盖份额 q 做 EB 收缩；发布层"
                        "某维证据份额 < publish_min_evidence 输出 null（—）。"
                        "综合分只在两维都发布时参与排名"
                        if (SCORE_SCHEME in SKILL_SCHEMES) else
                        ("按（轨道 × 天桶）判定：聚合信度 ICC(K) 连续加权 "
                         "w=√ρ_K；no-skill 桶（|ETS|≤0.05 占比>60%）w=0；"
                         "发布层证据份额 < publish_min_evidence 的维输出 null（—）"
                         if False else
                         "按（轨道 × 天桶）判定：ρ_i,d < exit_rho 或该桶 "
                         "|ETS|≤0.05 的格子占比 >60% ⇒ 该维在该天桶退出 R；"
                         "单维存活格按 R=50+scale·√ρ_i·z_i 发布，另一维贡献=50")),
                    "coverage_shrink": bool((SCORE_SCHEME in SKILL_SCHEMES)),
                    "publish_min_evidence": float(SCORE_PUBLISH_MIN_EVIDENCE),
                    "scale": (1.0 if (SCORE_SCHEME in SKILL_SCHEMES)
                              else float(SCORE_RANK_SCALE)),
                    # D4（skill-v6）：R 的尺度是否**冻结**到标定期。
                    # 只有冻结时，"加入/删除一个源不改幸存者名次"才成立；
                    # 未冻结时页面必须标注"名次随参评池变化"。
                    "scale_frozen": (False if (SCORE_SCHEME in SKILL_SCHEMES)
                                     else bool(SCORE_RANK_FROZEN_SCALE)),
                    "scale_frozen_note": (
                        "skill-v8 不使用 z 分归一化，因此没有可冻结的 μ/σ/φ；"
                        "综合分直接是绝对技能分。难度基线 β 与 EB 的 τ²/σ² 仍"
                        "按当期面板估计，这是分层模型本身的池依赖，不是名次尺"
                        "随参评集合漂移。"
                        if (SCORE_SCHEME in SKILL_SCHEMES) else
                        ("μ/σ/φ 取自标定期，z 分归一化这一层与当期参评池无关："
                         "增删源不改变任何幸存者的 z 分。注意难度基线 β 与 "
                         "EB 的 τ²/σ² 仍按当期面板估计，因此分数可能有小幅位移，"
                         "但名次顺序不受影响"
                         if SCORE_RANK_FROZEN_SCALE else
                         "μ/σ/φ 取自当期参评池（旧口径）：增删一个源会移动"
                         "幸存者的名次分，跨期名次不可直接比较")),
                    "lead_weights": [
                        {"from_day": lo, "to_day": hi, "weight": float(w)}
                        for lo, hi, w in SCORE_LEAD_WEIGHTS],
                    # 名义权重不是实际话语权：这里披露实际份额
                    "lead_weight_shares": (
                        ((difficulty_window.get("all") or {})
                         .get("lead_weight_shares") or {})),
                },
                "display": ("g(x)=clip(50+gamma*(x-50),0,100)，"
                            "g(C)=alpha*g(T)+(1-alpha)*g(P)"),
                "skill_tau": float(SCORE_SKILL_TAU),
                "display_gain": float(SCORE_V5_DISPLAY_GAIN),
                "reach_precip_best": float(SCORE_REACH_PRECIP_BEST),
            },
            "score_skill_attributes": {
                "temp": list(TEMP_SKILL_ATTRIBUTES),
                "precip": list(PRECIP_SKILL_ATTRIBUTES),
            },
            # 本窗口“未检出降水技巧”的天桶（>60% 格 |ETS|≤0.05）：
            # 50 分附近是“没有证据”，不是“表现中等”。
            "rain_no_skill_buckets": rain_no_skill,
            # A7：R 的可审计披露（逐桶 ρ、imputed、证据门触发计数、桶内 sd）。
            "rank_reliability": {
                track: (resolution_out.get("rank_diagnostics") or {}).get(track)
                for track in TRACKS},
            "gate_counts": {
                track: ((resolution_out.get("rank_diagnostics") or {})
                        .get(track, {}).get("gate_counts") or {})
                for track in TRACKS},
            "single_dim_summary": {
                track: {"cols": int(((resolution_out.get("rank_diagnostics") or {})
                                     .get(track, {}).get("gate_counts") or {})
                                    .get("single_dim_cols") or 0)}
                for track in TRACKS},
            # v7：逐行发布构成（both/temp_only/precip_only/none 的源数）。
            "composite_basis_summary": basis_counts,
            "publish_min_evidence": float(SCORE_PUBLISH_MIN_EVIDENCE),
            "bucket_sd_R": {
                track: ((resolution_out.get("rank_diagnostics") or {})
                        .get(track, {}).get("bucket_sd_R"))
                for track in TRACKS},
            # D4：逐列 μ/σ/φ 的录制出口（供 freeze_rank_scale.py 固化）。
            # 只在**未冻结**时发布：已冻结的构建里这些数就是冻结值本身，
            # 再发一遍会让读者误以为它们是从当期数据估出来的。
            "rank_scale_diagnostics": (
                None if (SCORE_RANK_FROZEN_SCALE or (SCORE_SCHEME in SKILL_SCHEMES)) else
                {track: ((resolution_out.get("rank_diagnostics") or {})
                         .get(track, {}).get("column_scale"))
                 for track in TRACKS}),
            # 展示层维度分增益（当期生效值）：**只作用于展示**。名次、难度对齐、
            # CI 与显著性都在未缩放原始分上算（2026-10-31 复核 P0-3）。
            "score_index_gain": (1.0 if is_unified_family() else float(_stats.SCORE_INDEX_GAIN)),
            "score_index_center": float(_stats.SCORE_INDEX_CENTER),
            # 综合分视图的**总**展示增益（原两层合并）：只作用于榜面综合分与
            # 其 CI 端点的展示映射，不改名次。skill-v16/v17 无展示增益（恒等 1.0）。
            "score_composite_gain": (1.0 if is_unified_family() else float(_stats.SCORE_COMPOSITE_GAIN)),
            # 展示缩放口径标记：v16/v17 内核分数即展示分数（恒等），不做任何二次拉伸/截断。
            "score_scale_mode": ("identity" if is_unified_family() else "display_only"),
            # 降水分"最小存活权重"门槛（当期实际生效值，P8 修法披露）：降水维
            # 存活子分权重低于名义总权重 × 该比例的格判缺测。与点估计/bootstrap
            # 共用同一全局，读者据此能复算"哪些格应该消失"。
            "precip_min_surviving_weight": float(_stats.PRECIP_MIN_WEIGHT_FRAC),
            "min_sample": min_sample,
            "min_board_neff": min_board_neff,
            "min_board_neff_rain": min_board_neff_rain,
            # 日榜温度维的门槛与逐小时侧不是一个单位，页面上要分别报数
            "min_board_neff_daily": min_board_neff_daily,
            # 降水事件证据门（2026-10-23）：小时轨独立 ≥1mm/h 事件数、日轨独立
            # ≥1mm 雨日数；与 n_eff 门并列，未达标者同样标"样本积累中"。
            "min_board_rain_events": min_board_rain_events,
            "min_board_rain_days": min_board_rain_days,
            # 入设计格子数门（2026-10-25，复核 P0-1）：与 n_eff / 事件门并列
            "min_board_cells": min_board_cells,
            # ---- 7 天日历分块（方案 A，2026-10-31）----
            "board_block_days": block_days_cfg,
            "board_min_qualified_days": gate_limits["need_days"],
            "board_block_min_days": gate_limits["need_block_days"],
            "board_block_min_rain_events": gate_limits["need_events"],
            "board_block_min_rain_days": gate_limits["need_rain_days"],
            "board_block_min_cells": gate_limits["need_cells"],
            "block_fingerprint": block_fp,
            # 只披露块的日历范围；`cached` 是运行期缓存状态（同一份数据在不同
            # 机器上可能命中/未命中），不是结论，不能进 Golden 对拍。
            "blocks": [{k: b[k] for k in ("start", "end", "days")}
                       for b in block_panel["blocks"]],
            # 小时:日的宏观权重（2026-10-25，复核 P1）：0.5 = 2:1
            "daily_track_weight": daily_track_weight,
            "bootstrap_runs": bootstrap_runs,
            # 不确定性口径披露：bootstrap 的单位是 7 天日历块
            "bootstrap_days": len(eval_days_list),
            "bootstrap_block_days": block_days_cfg,
            "bootstrap_blocks": len(block_panel["blocks"]),
            # 显著性校正口径：max-T 单步（族内极值）而不是 Holm——
            # Holm 的阈值 α/m 在 R=500 下低于 bootstrap p 的离散下界 2/(R+1)，
            # 于是恒不显著（见 stats._max_t_pvalues 的推导）。family_actual 仍是
            # 实际进入校正族的比较数（逐榜），供读者对账。
            # k_eff 继续并列披露——"27 家其实只相当于约 1.6 家独立信源"是读者
            # 判断这张榜含金量时必须知道的事实，与用哪种校正无关。
            "holm": {**holm_disclosure,
                     "method": ("paired_block_bootstrap_holm" if is_unified_family() else "max_t"),
                     "family_actual": resolution_out.get("holm_family") or {}},
            # 天桶难度的劈分设计与各桶难度值：各榜公平性的可核对凭据。
            # 三张榜各一份：总榜的列是 (天桶 × 分辨率) 的笛卡尔积，列标签形如
            # "hourly:3d" / "daily:3d"；小时榜与日榜是各自的 1..N 天桶。
            "difficulty_window": difficulty_window,
            # C3：冠军表述与第一梯队判定（领先 < 中位 CI 宽或夺冠率 <30% → 降级）
            "champion_view": resolution_out.get("champion_view"),
            "tracks": [{"key": k, "label": TRACK_LABELS[k]} for k in _BOARD_ORDER],
            # 榜单菜单：分辨率层三张 + 每条轨道的分时效子榜。前端只按这张菜单
            # 渲染切换按钮，不再靠 key 形状猜（"1d" 曾是混合口径的产物）。
            "board_menu": _board_menu(models, leaderboards),
            # 日历跨度：入围源各自被验证的自然日数区间（差异大 = 时期效应风险）
            "calendar_span": calendar_span,
            "daily_min_hours": daily_min_hours,
            "daily_source_fallback": daily_source_fallback,
            # 日轨来源构成的窗口级汇总（P5/P6 披露）：逐小时聚合是默认路径、
            # 原生日产品是覆盖不足时的罕见回退，这些比例随报告留档，读者不必
            # 自己从逐格明细里再聚合一次
            "daily_track_provenance": (daily_source_mix_summary(daily_mix)
                                       if daily_source_fallback else {}),
            "model_caveats": model_caveats,
            # 数据充分性披露（P2-1/P2-2/P2-3）
            "model_status": model_status,
            "snapshot_quality": snapshot_quality,
            # ---- 可审计性（§7.1）：本轮存档的哈希链根与抓取时刻范围 ----
            # 任何人拿仓库里的快照文件重算一遍，就能验证"这批预报确实在实况之前
            # 封存、且事后未被修改"——把项目最大的护城河从自律升级为可验证。
            "integrity": _integrity_summary_persistent(
                [s for lst in snapshots.values() for s in lst]),
            # 完整性门槛排除的快照数（P0-6）：残缺快照不再与完整快照同权进榜
            "excluded_incomplete": excluded_incomplete,
            "require_complete_snapshots": require_complete,
            # ---- 封存时点披露（审查 P1-4）----
            # "封存滞后"从此是榜上可见的一列：哪家是在实况之后才把值抓回来的、
            # 滞后多久、因此被排除了多少条样本——不再只存在于日志里。
            "seal_lag": _summarize_seal_lag(collect_stats),
            # 按天轨道的未封存小时（第四轮 P1-1）：修复前这些小时被无声折进
            # 日最高/最低/累计，披露对按天侧完全失明
            "n_malformed_snaps": collect_stats.get("n_malformed_snaps", 0),
            "seal_lag_daily_unfrozen_hours": (
                dict(sorted(collect_stats["daily_unfrozen_hours_by_model"].items()))
                if collect_stats.get("daily_unfrozen_hours_by_model") else {}),
            "missing_fetched_at_count": int(collect_stats.get("missing_fetched_at_count", 0)),
            "require_frozen_samples": require_frozen,
            # ---- 起报锚点语义（P0-6）：每源 declaration + 争议理由 ----
            "issue_anchors": model_issue,
            # 总榜拟合口径（P0-1/P1-4）：加权方式、门槛、收缩强度
            "board_cell_weighting": cell_weighting,
            "min_cell_neff": min_cell_neff,
            "board_min_col_frac": min_col_frac,
            "board_ridge": ridge,
            # 不确定性披露：冠军在不同权重方案下的分布（P0-2.2）
            "weight_sensitivity": weight_sensitivity,
            # ---- 来源留痕（I5/I6，TASK-00c）----
            # "同数据 + 同代码 + 同依赖 + 同种子 ⇒ 同一份报告" 从此是一条**可核对**
            # 的陈述：code_sha 锁算法、lock_hash 锁依赖、bootstrap_seed 锁随机性。
            # 缺了它，README 承诺的"固定种子可复现"无从兑现——换一个小版本依赖
            # 就可能给出不同的浮点结果，而读者分辨不出来。
            "provenance": provenance(seed=BOOTSTRAP_SEED),
        },
        "coverage": coverage,
        "scorecard": scorecard,
        "temp_hourly": temp_hourly,
        "precip_hourly": precip_hourly,
        "temp_lead_curve": temp_lead_curve,
        "temp_daily": temp_daily,
        "precip_daily": precip_daily,
        # 降水的评分轨道指标（按天累计 + 1mm 阈值），榜单与明细共用
        "precip_score_daily": precip_score_daily,
        # 小时榜的降水评分轨道（逐小时 + rain_hourly_threshold_mm 阈值）。
        # 与上面的日累计口径是**两件事**，不做合并：前者回答"这一小时在不在下雨"，
        # 后者回答"这一天下没下够 1mm"。
        "precip_hourly_score": precip_hourly_score,
        # 按天样本的来源构成（逐小时聚合 / 源自带日产品补位），分模型分日偏移
        "daily_source_mix": daily_mix,
        "per_station": per_station,
        "timeseries": timeseries,
        "heatmap": heatmap,
        "leaderboards": leaderboards,
        "score_trend": score_trend,
    }
    # skill-v18：覆盖旧版 meta 中的锚点/复合分话术，确保页面与导出 JSON 的
    # 口径说明与实际评分一致（不留“打平气候参照/无技巧 50”等误导描述）。
    if is_v18_family() and v18_out is not None:
        _m18 = v18_out.get("meta") or {}
        report["meta"]["score_skill_anchors"] = {
            "temp": "100=理论零误差；50=等效温度损失等于 τ_T=5.0°C 的效用中点（不是气候基准/无技巧）",
            "precip": "100=理论零误差；50=等效 SPois 损失等于 τ_P 的效用中点（小时 0.50 / 日 10.0；不是无技巧）",
            "composite": "α=0.50 温度 + 0.50 降水；all 轨小时:日 = 1:1；无锚定组/气候基准/免费基线",
            "rank": "严格竞赛名次 rk（1+严格高于它的源数）；tier 为传递闭包统计不可分辨集",
        }
        report["meta"]["score_composite"] = {
            "alpha": _m18.get("alpha", 0.5),
            "skill": {
                "definition": "score = alpha*temp_score + (1-alpha)*precip_score",
                "scale": "100=理论零误差；50=等效损失等于尺度 τ 的效用中点（不是无技巧/气候基准）",
            },
            "rank": {
                "definition": "覆盖内期望效用 + 严格竞赛名次；tier=传递闭包不可分辨集；孤立源只展示绝对分不赋名次",
                "scale_definition": (
                    "L_m = L_ref* × Σ_{b∈covered(m)} W_b·r_{m,b} / Σ W_b；"
                    "Q=100/(1+L/τ)；同台非平衡面板扣掉题目难度，缺失带不外推"),
                "sd_temp": None, "sd_precip": None,
                "alpha_weighting": "α 直接作用于 0–100 效用分；实际方差份额见 dimension_share",
                "composite_mode": "coverage_internal_expected_utility",
                "scale": 1.0, "scale_frozen": True,
                "lead_weights": [
                    {"day": h, "weight": w}
                    for h, w in enumerate(_m18.get("main_lead_weights") or [], start=1)],
            },
            "display": "恒等（无展示增益/无硬截断）",
        }
        report["meta"]["score_skill_penalties"] = {
            "temp": {"lambda": 0.0, "max_points": 0.0, "note": "v18 不使用校准扣分项"},
            "precip": {"lambda": 0.0, "max_points": 0.0, "note": "v18 不使用校准扣分项"},
        }
        report["meta"]["score_skill_parts"] = {
            "temp": [{"key": "mae", "weight": 1.0,
                      "label": "逐样本绝对误差 MAE（°C）"}],
            "precip": [{"key": "ms_spois", "weight": 1.0,
                        "label": "多尺度守恒移位泊松偏差（1h/3h/6h × 日 SPois）"}],
        }
    if is_v19_family() and v19_out is not None:
        _m19 = v19_out.get("meta") or {}
        report["meta"]["score_skill_anchors"] = {
            "temp": "100=每道题零损失；1 分 ≈ 0.05°C 的平均误差（未截断时）；平均误差 ≥5°C 得 0 分",
            "precip": "100=完美；0=对下不下雨毫无识别能力（永远无雨/永远有雨同得 0 分）；等权漏报率+空报率",
            "composite": "α=0.50 温度 + 0.50 降水；all 轨小时:日 = 1:1；无锚定组/气候基准/免费基线",
            "rank": "严格竞赛名次 rk；tier 为按序消除的统计不可分辨梯队（不做传递闭包）",
        }
        report["meta"]["score_composite"] = {
            "alpha": _m19.get("alpha", 0.5),
            "skill": {
                "definition": "score = alpha*temp_score + (1-alpha)*precip_score",
                "scale": "100=每道题零损失；0=毫无识别能力；分数 = 100×(1−期望归一化损失)",
            },
            "rank": {
                "definition": "同题精确配对相对损失 + 标准考卷锚；严格竞赛名次；梯队为按序消除配对差区间",
                "scale_definition": (
                    "S_m = 100×clip(1−(L_std+a_m),0,100)；主榜为 16 个提前天带固定权重平均，"
                    "未覆盖格记 0；all = C×A"),
                "sd_temp": None, "sd_precip": None,
                "alpha_weighting": "α 直接作用于 0–100 分数；实际方差份额见 dimension_share",
                "composite_mode": "standard_exam_anchor_with_coverage_decomposition",
                "scale": 1.0, "scale_frozen": True,
                "lead_weights": [
                    {"day": h, "weight": w}
                    for h, w in enumerate(_m19.get("main_lead_weights") or [], start=1)],
            },
            "display": "恒等（无展示增益/无硬截断）",
        }
        report["meta"]["score_skill_penalties"] = {
            "temp": {"lambda": 0.0, "max_points": 0.0, "note": "v19 不使用校准扣分项"},
            "precip": {"lambda": 0.0, "max_points": 0.0, "note": "v19 不使用校准扣分项"},
        }
        report["meta"]["score_skill_parts"] = {
            "temp": [{"key": "temp_loss", "weight": 1.0,
                      "label": "温度逐题有界损失 min(|误差|/5°C,1)"}],
            "precip": [{"key": "equitable_precip", "weight": 1.0,
                        "label": "降水等权漏报率+空报率+等级错位（1h/3h/6h × 日 24h）"}],
        }

    # ---- 诊断层接入（审查 P1-3）----
    # report/diagnostics.py 写了 705 行却零调用：结论可信度的硬数字（跨源相关、
    # 指纹漂移、留一源 jackknife、口径走廊）算得出来却没人看。这里把它接进
    # meta.diagnostics，由报告页渲染——诊断层只读冻结数据与已算好的榜单，
    # 不改任何指标口径，因此它永远不会改变总榜逐位结果（回归测试锁定）。
    # 失败降级而非崩溃：诊断层的定位是"补充披露"，绝不能因为它把报告构建搞挂。
    if eval_cfg.get("enable_diagnostics", True):
        report["meta"]["diagnostics"] = _compute_diagnostics(
            report, start_dt, end_dt, eval_cfg.get("data_root"),
            obs_maps=obs_maps, snapshots=snapshots)
        # k_eff 无论采用哪套 Holm 口径都要披露——它直接决定"第一名领先第二名"
        # 这句话的含金量。诊断层已经算过跨源相关了，这里回填即可，零额外开销。
        _backfill_k_eff(report["meta"])
    else:
        report["meta"]["diagnostics"] = {"available": False, "reason": "已在配置中关闭"}
    return report


def _backfill_k_eff(meta: dict) -> None:
    """把诊断层算出的 k_eff 回填进 Holm 披露块（默认口径下它是 None）。"""
    holm = meta.get("holm")
    if not isinstance(holm, dict):
        return
    corr = ((meta.get("diagnostics") or {}).get("source_correlation") or {})
    if holm.get("k_eff") is None and corr.get("k_eff") is not None:
        holm["k_eff"] = corr.get("k_eff")
        holm["mean_rho"] = corr.get("mean_rho")
        holm["reason"] = corr.get("available") and "由诊断层回填" or holm.get("reason")


def _months_between(start_dt, end_dt) -> list[str]:
    """[start_dt, end_dt] 覆盖的全部自然月（"YYYY-MM"，升序）。

    评估窗口自 2026-10 起支持跨月（实时总榜持续累计历史样本），凡"按月组织
    的冻结数据"（观测月文件、快照 bundle）都要按窗口枚举月份去读——枚举逻辑
    只此一份，Holm 校正与诊断层共用，避免两处各自维护产生口径漂移。
    """
    months: list[str] = []
    y, mth = start_dt.year, start_dt.month
    while (y, mth) <= (end_dt.year, end_dt.month):
        months.append(f"{y:04d}-{mth:02d}")
        mth += 1
        if mth > 12:
            mth, y = 1, y + 1
    return months


def _resolve_holm_m_eff(eval_cfg: dict, models: list[str], start_dt, end_dt,
                        data_root=None) -> tuple[float | None, dict]:
    """按配置决定 Holm 校正的有效检验数；返回 (m_eff, 披露用 dict)。

    两套口径：
      * ``m``（默认，保守）——用实际比较数。同榜各家高度相关时这会过度保守，
        但方向是"多说不清"，与项目"宁可少给结论也不错给结论"一致。
      * ``k_eff``——按跨源相关折算 m/(1+(m−1)ρ̄)。放松校正、增加被判"显著"的
        家数，方向是**增加假阳性**，故必须显式开启。

    无论选哪套，k_eff 都会被算出来并原样披露：读者有权知道"27 家其实只相当于
    约 1.6 家独立信源"这个事实，也有权知道当前结论用的是哪套口径。
    """
    from .report import diagnostics as _dg
    from .storage import _root as _data_root

    mode = str(eval_cfg.get("holm_effective_tests", "m")).lower()
    months = _months_between(start_dt, end_dt)

    root = Path(data_root) if data_root else _data_root()
    k_eff = None
    reason = "未计算"
    try:
        obs_by_station = {}
        obs_root = root / "obs"
        if obs_root.exists():
            for st_dir in sorted(obs_root.iterdir()):
                if st_dir.is_dir():
                    obs_by_station[st_dir.name] = _dg.load_observations(st_dir, months)
        fc_root = root / "forecasts"
        if fc_root.exists() and obs_by_station:
            temp_err, _rain = _dg.iter_error_samples(
                fc_root, obs_by_station, months,
                start=start_dt.strftime("%Y-%m-%dT%H:%M") or None,
                end=end_dt.strftime("%Y-%m-%dT%H:%M") or None)
            corr = _dg.cross_source_correlation(temp_err)
            k_eff = corr.get("k_eff")
            reason = "ok"
        else:
            reason = "data/forecasts 不可用"
    except Exception as exc:                      # pragma: no cover - 兜底
        reason = f"{type(exc).__name__}: {exc}"

    disclosure = {"mode": mode, "k_eff": k_eff, "m": len(models),
                  "reason": reason,
                  "note": ("显著性检定用 max-T 单步（族内极值）校正；k_eff 为"
                           "并列披露的折算值，不改变判定"
                           if mode != "k_eff" else
                           "显著性检定用 max-T 单步（族内极值）校正；k_eff 已算出并"
                           "并列披露（旧的 k_eff 折算开关不再改变判定）")}
    if mode == "k_eff" and k_eff:
        return float(k_eff), disclosure
    return None, disclosure


def _compute_diagnostics(report: dict, start_dt, end_dt, data_root=None,
                         *, obs_maps=None, snapshots=None) -> dict:
    """调用诊断层，并把任何异常收敛成"不可用 + 原因"（诊断层不得拖垮报告）。

    obs_maps / snapshots：`build_report` 已在内存里的观测与快照（TASK-04）。传给
    诊断层后它就不再二次读盘。⚠️ 必须是**未过滤的全量快照**——诊断层的口径是
    "窗口内全部快照"，含被评估排除的残缺与未封存快照；传被过滤的集合会让
    跨源相关与指纹漂移的口径静默改变，那比慢 4 秒严重得多。


    月份必须按评估窗口显式枚举传入（诊断层要读的观测月文件/快照 bundle 是
    按月组织的）。此前不传，compute_all 拿 meta.period_label 当月份——旧口径
    下"实时总榜的 period_label 恰好等于窗口月份"才碰巧正确；总榜改跨月累计后
    period_label 变成区间标签，靠它找文件会静默读不到任何数据。这是把"巧合
    正确"升级为"契约正确"的那一步。
    """
    import logging
    from pathlib import Path
    from .report import diagnostics as _dg
    from .storage import _root as _data_root

    root = Path(data_root) if data_root else _data_root()
    try:
        diag = _dg.compute_all(report, root, months=_months_between(start_dt, end_dt),
                               obs_maps=obs_maps, snapshots=snapshots)
        diag["available"] = True
        return diag
    except Exception as exc:                      # pragma: no cover - 兜底路径
        logging.getLogger(__name__).warning(
            "诊断层计算失败，报告继续生成但缺诊断披露：%s", exc)
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}



def _count_incomplete(snapshots: dict) -> dict[str, int]:
    """按源统计被完整性门槛排除的快照数（披露用，P0-6）。"""
    out: dict[str, int] = defaultdict(int)
    for (_sid, m), snaps in (snapshots or {}).items():
        for s in snaps:
            if not snapshot_complete(s):
                out[m] += 1
    return dict(out)


# 起报锚点语义（P0-6 / §6.1）：五种互不等价的物理语义，却在同一张榜上比较。
# 词汇表本体在 snapshot_meta（契约层），此处只做引用，避免两处词表漂移。
_SUSPECT_ISSUE_SOURCES = SUSPECT_ISSUE_SOURCES


def _issue_anchor_meta(models: list[str], snapshots: dict,
                       require_complete: bool = True) -> dict[str, dict]:
    """每源的起报锚点语义与争议口径清单（P0-6）。

    快照的 issue_source 由各 provider 按契约声明（见 forecast/base.py）。缺失
    （历史存档）一律记 "unknown" 而不是猜一个——"不知道"本身就是要披露的事实。

    争议项（disputed）判定：**只认正面证据**，不把"历史存档没这个字段"当成争议。
    旧存档（2026-09 之前）没有 issue_source，若一律记 "unknown" 并判争议，则全榜
    27 家会被同时标红——标记一旦对所有人都亮，就等于没有标记。
      1. 该源**显式声明**的锚点语义属于"≈抓取时刻"或"未知"（suspect 集合）；
      2. 快照存在残缺（complete=false）或携带 missing_shards；
      3. 存在空间吸附（location_distance_km）——样本代表城市而非站点；
      4. 温度被量化（quantized_temp）——整数摄氏度自带 ±0.5°C 量化误差。
    只声明了轴首点/模式轮次的源不算争议（它们只是口径不同，不是被评在更容易的
    样本上）。未声明的情形单独进 issue_source_note，由页面作为"可审计性进度"披露。
    """
    out: dict[str, dict] = {}
    for m in models:
        sources: dict[str, int] = defaultdict(int)
        reasons: list[str] = []
        quantized = False
        partial = 0
        adsorption_km: list[float] = []
        declared = 0
        total_seen = 0
        for (sid, smodel), snaps in (snapshots or {}).items():
            if smodel != m:
                continue
            for s in snaps:
                total_seen += 1
                if require_complete and not snapshot_complete(s):
                    partial += 1
                    continue
                # "声明过"= provider 真的给出了锚点语义（见 snapshot_meta 的
                # issue_source_declared）。历史存档没有它——这正是"锚点语义未知"
                # 与"provider 明确说不知道"的区别所在。
                if s.get("issue_source_declared"):
                    declared += 1
                    sources[str(s.get("issue_source") or "unknown")] += 1
                if s.get("quantized_temp"):
                    quantized = True
                if s.get("missing_shards"):
                    partial += 1
                d = s.get("location_distance_km")
                if d is not None:
                    try:
                        adsorption_km.append(float(d))
                    except (TypeError, ValueError):
                        pass
        if not sources:
            # legacy 分支（第四轮 P2-6）：锚点语义未声明≠无争议。量化温度、
            # 城市吸附、残缺快照这三类正面证据不依赖 issue_source，旧实现
            # 在这里全部丢弃——一个带 quantized_temp 的老存档源会被标成
            # "口径无争议"。
            legacy_reasons: list[str] = []
            if partial:
                legacy_reasons.append(f"{partial} 份快照残缺（分片未取全）")
            if adsorption_km:
                avg = sum(adsorption_km) / len(adsorption_km)
                legacy_reasons.append(f"最近城市吸附（平均 {avg:.1f} km，代表城市而非站点）")
            if quantized:
                legacy_reasons.append("温度被量化到整数摄氏度（自带 ±0.5°C 量化误差）")
            out[m] = {"issue_source": "unknown",
                      "issue_source_label": ISSUE_SOURCE_LABELS["unknown"],
                      "issue_source_undeclared": total_seen,
                      "issue_source_note": ("历史存档早于元数据契约，起报锚点语义未声明"
                                            if declared == 0 else None),
                      "disputed": bool(legacy_reasons),
                      "disputed_reasons": legacy_reasons}
            continue
        # 主导语义 = 出现最多的那一种（多语义混合时如实列出）
        dom = max(sources, key=lambda k: sources[k])
        mixed = len(sources) > 1
        if dom in _SUSPECT_ISSUE_SOURCES:
            reasons.append(f"起报锚点语义为「{ISSUE_SOURCE_LABELS[dom]}」，"
                           "声明时效可能系统性长于实际时效")
        if partial:
            reasons.append(f"{partial} 份快照残缺（分片未取全）")
        if adsorption_km:
            avg = sum(adsorption_km) / len(adsorption_km)
            reasons.append(f"最近城市吸附（平均 {avg:.1f} km，代表城市而非站点）")
        if quantized:
            reasons.append("温度被量化到整数摄氏度（自带 ±0.5°C 量化误差）")
        if mixed:
            reasons.append("同一源混用多种起报锚点语义：" + "、".join(
                f"{ISSUE_SOURCE_LABELS.get(k, k)}×{v}" for k, v in sorted(sources.items())))
        out[m] = {
            "issue_source": dom if not mixed else "mixed",
            "issue_source_label": ISSUE_SOURCE_LABELS.get(dom, dom),
            "issue_source_counts": {k: int(v) for k, v in sorted(sources.items())},
            "issue_source_declared": declared,
            # 未声明份数：可审计性覆盖率的直接指标（随归档自然递减，不判争议）
            "issue_source_undeclared": max(0, total_seen - declared),
            "issue_source_note": ("全部快照早于元数据契约，起报锚点语义未声明"
                                  if declared == 0 else
                                  ("仍有 %d 份快照未声明锚点语义"
                                   % (total_seen - declared) if total_seen > declared
                                   else None)),
            "disputed": bool(reasons),
            "disputed_reasons": reasons,
        }
    return out


def _weight_sensitivity_champions(models, track_sources, hourly_lead_days,
                                  daily_max_offset, runs,
                                  qualified: set[str],
                                  adj_row: np.ndarray | None = None,
                                  adj_col: np.ndarray | None = None,
                                  adj_w: np.ndarray | None = None,
                                  adj_ridge: float = 0.0,
                                  macro_weight_range: tuple = (0.30, 0.70)
                                  ) -> tuple[list[dict], list[dict]]:
    """权重 ±40% + 宏观权重扰动下的冠军分布，以及宏观端点的固定 α 冠军。

    返回 (champions, macro_champions)：
      champions       随机权重扰动下的夺冠频率（旧口径）
      macro_champions α 固定为区间下/上端时的第一名（P0-2 前置披露）

    指标值不随权重变化，只需把**已换算并截断**的子分张量按扰动权重重组——
    向量化实现（stats.weight_champion_distribution），成本可忽略。
    qualified：总榜入围者（n_eff 门槛 + 维度齐备）；敏感性回答的是
    "入围者之间的冠军之争对权重有多敏感"，未入围者不在轮换范围内。
    macro_weight_range：温度:降水宏观权重的扰动区间（P1-2）——旧实现恒为 50:50，
    等于把最有争议的那个权重排除在敏感性分析之外。

    track_sources：两条轨道的 (模型, 天桶) 指标源。总榜的列布局是
    [hourly 1..H | daily 1..D]，故这里的子分张量也必须按同一串列拼好——
    敏感性回答的是"总榜那个名次有多稳"，
    若用另一把（另一串列的）尺子重组，答的就不是同一个冠军了。
    """
    eligible = [m in qualified for m in models]

    def track_tensor(track, parts):
        src = track_sources[track]["temp"] if parts is TEMP_SCORE_PARTS \
            else track_sources[track]["precip"]
        days = hourly_lead_days if track == "hourly" else daily_max_offset
        T = np.full((len(models), days, len(parts)), np.nan)
        for mi, m in enumerate(models):
            if not eligible[mi]:
                continue      # 未入围者不参与冠军竞争（即使扰动权重也不会轮到它）
            for b in range(1, days + 1):
                md = src[m].get(f"{b}d")
                if not md:
                    continue
                # 日温度维有两个量（最高/最低）：TRACK_LABELS 的 temp 源形如
                # {"max": {...}, "min": {...}}，子分取两量的均值——与 daily_temp_score
                # 同源，否则敏感性分析跑的就是另一套分数
                if parts is TEMP_SCORE_PARTS and track == "daily":
                    sub: dict = {}
                    for k, _w, _lb, _mp, fn in parts:
                        vs = []
                        for half in ("max", "min"):
                            v = (md.get(half) or {}).get(k)
                            if v is not None:
                                vs.append(_clamp100(fn(v)))
                        if vs:
                            sub[k] = sum(vs) / len(vs)
                    for ki, (key, *_r) in enumerate(parts):
                        if sub.get(key) is not None:
                            T[mi, b - 1, ki] = sub[key]
                    continue
                for ki, (key, _w, _l, _mp, fn) in enumerate(parts):
                    v = md.get(key)
                    if v is None:
                        continue
                    T[mi, b - 1, ki] = _clamp100(fn(v))
        return T

    t_sub = np.concatenate([track_tensor("hourly", TEMP_SCORE_PARTS),
                            track_tensor("daily", TEMP_SCORE_PARTS)], axis=1)
    p_sub = np.concatenate([track_tensor("hourly", PRECIP_SCORE_PARTS),
                            track_tensor("daily", PRECIP_SCORE_PARTS)], axis=1)
    dist = weight_champion_distribution(t_sub, p_sub, TEMP_SCORE_PARTS,
                                        PRECIP_SCORE_PARTS, runs=runs,
                                        adj_row=adj_row, adj_col=adj_col,
                                        adj_w=adj_w, adj_ridge=adj_ridge,
                                        macro_weight_range=tuple(macro_weight_range))
    # 宏观权重的**端点冠军**（P0-2 的"前置披露"）：随机扰动把最有争议的旋钮
    # 平均掉了，读者看不到"温度占 30% / 70% 时冠军是谁"。端点用同一批子分、
    # 同一张设计、同一组赛段权重重算，只是 α 固定。
    macro_endpoints = []
    for alpha in (float(macro_weight_range[0]), float(macro_weight_range[1])):
        got = _stats.macro_champion_at_alpha(
            t_sub, p_sub, TEMP_SCORE_PARTS, PRECIP_SCORE_PARTS, alpha,
            adj_row=adj_row, adj_col=adj_col, adj_w=adj_w, adj_ridge=adj_ridge)
        if got is not None:
            macro_endpoints.append({"alpha": alpha, "model": models[got["index"]],
                                    "score": got["score"]})
    return ([{"model": models[d["index"]], "pct": d["pct"]} for d in dist],
            macro_endpoints)


def _weight_sensitivity_champions_panel(
        models, panel, blocks, H, D, runs, qualified: set[str], *,
        adj_row=None, adj_col=None, adj_w=None, adj_ridge=0.0,
        macro_weight_range=(0.30, 0.70), n_blocks: int | None = None) -> tuple[list[dict], list[dict]]:
    """权重敏感性（分块面板版）：与总榜同一批列、同一张设计、同一组权重。

    旧实现只重排全窗口的 32 列；分块榜的列是 (块×天桶)，敏感性必须回答
    "分块榜那个名次对权重有多敏感"，否则答的是另一个估计量。
    """
    if SCORE_SCHEME in SKILL_SCHEMES:
        t_parts, p_parts = TEMP_SKILL_PARTS, PRECIP_SKILL_PARTS
        t_sub = np.concatenate([
            _panel_track_tensor_skill(models, panel, blocks, "hourly", t_parts, H),
            _panel_track_tensor_skill(models, panel, blocks, "daily", t_parts, D)],
            axis=1)
        p_sub = np.concatenate([
            _panel_track_tensor_skill(models, panel, blocks, "hourly", p_parts, H),
            _panel_track_tensor_skill(models, panel, blocks, "daily", p_parts, D)],
            axis=1)
    else:
        t_parts, p_parts = TEMP_SCORE_PARTS, PRECIP_SCORE_PARTS
        t_sub = np.concatenate([
            _panel_track_tensor(models, panel, blocks, "hourly", t_parts, H),
            _panel_track_tensor(models, panel, blocks, "daily", t_parts, D)],
            axis=1)
        p_sub = np.concatenate([
            _panel_track_tensor(models, panel, blocks, "hourly", p_parts, H),
            _panel_track_tensor(models, panel, blocks, "daily", p_parts, D)],
            axis=1)
    for i, m in enumerate(models):
        if m not in qualified:
            t_sub[i, :, :] = np.nan
            p_sub[i, :, :] = np.nan
    # skill-v8：绝对技能分不做桶内标准化；敏感性链直接重算 αT+(1−α)P。
    _rank_normalize = False
    # A1.4：敏感性链传入**基线池化 ρ**（扰动的是权重不是数据，ρ 的变化是二阶）
    rho_t_base = rho_p_base = None
    if _rank_normalize:
        def _dim_score(sub, parts):
            w = np.array([p[1] for p in parts], dtype=float)
            mask = np.isfinite(sub)
            num = np.einsum("k,mbk->mb", w, np.where(mask, sub, 0.0))
            den = np.einsum("k,mbk->mb", w, mask.astype(float))
            with np.errstate(invalid="ignore", divide="ignore"):
                return num / np.where(den > 0, den, np.nan)
        rho_t_base = _stats.icc1_reliability(_dim_score(t_sub, t_parts))
        rho_p_base = _stats.icc1_reliability(_dim_score(p_sub, p_parts))
        if not np.isfinite(rho_t_base):
            rho_t_base = float(SCORE_RELIABILITY_EXIT)
        if not np.isfinite(rho_p_base):
            rho_p_base = float(SCORE_RELIABILITY_EXIT)
    # v7：敏感性链与正式榜同式——把基线 ICC(1) 换算成 K 块的聚合信度，
    # 再用 √ρ_K 作证据权重（K 由调用方传入的 7 天块数，而不是列数）。
    if False and _rank_normalize:
        _k_sens = int(n_blocks or t_sub.shape[1] or 1)
        rho_t_base = _stats.aggregate_reliability(rho_t_base, _k_sens)
        rho_p_base = _stats.aggregate_reliability(rho_p_base, _k_sens)
        w_t_sens = (np.sqrt(max(0.0, float(rho_t_base)))
                    if SCORE_RELIABILITY_WEIGHTING else 1.0)
        w_p_sens = (np.sqrt(max(0.0, float(rho_p_base)))
                    if SCORE_RELIABILITY_WEIGHTING else 1.0)
        _rank_mode = "evidence"
    else:
        w_t_sens = w_p_sens = None
        _rank_mode = "common_shrink"
    dist = weight_champion_distribution(
        t_sub, p_sub, t_parts, p_parts, runs=runs,
        adj_row=adj_row, adj_col=adj_col, adj_w=adj_w, adj_ridge=adj_ridge,
        macro_weight_range=tuple(macro_weight_range),
        rank_normalize=_rank_normalize,
        rho_t=rho_t_base, rho_p=rho_p_base,
        weight_t=w_t_sens, weight_p=w_p_sens, mode=_rank_mode)
    macro_endpoints = []
    for alpha in (float(macro_weight_range[0]), float(macro_weight_range[1])):
        got = _stats.macro_champion_at_alpha(
            t_sub, p_sub, t_parts, p_parts, alpha,
            adj_row=adj_row, adj_col=adj_col, adj_w=adj_w, adj_ridge=adj_ridge,
            rank_normalize=_rank_normalize,
            rho_t=rho_t_base, rho_p=rho_p_base,
            weight_t=w_t_sens, weight_p=w_p_sens, mode=_rank_mode,
            raw_score=(SCORE_SCHEME in SKILL_SCHEMES))
        if got is not None:
            score = got["score"]
            if _rank_normalize:
                score = float(50.0 + float(SCORE_RANK_SCALE) * score)
            elif (SCORE_SCHEME in SKILL_SCHEMES):
                pass      # 已经是 0~100 的绝对技能综合分
            elif SCORE_SCHEME in SKILL_SCHEMES:
                score = float(50.0 + 50.0 * score)
            macro_endpoints.append({"alpha": alpha, "model": models[got["index"]],
                                    "score": score})
    return ([{"model": models[d["index"]], "pct": d["pct"]} for d in dist],
            macro_endpoints)


def _build_timeseries(station_ids, models, ts_start, end_dt, *,
                      obs_maps=None, snapshots=None) -> dict:
    """最近 72h 的"预报 vs 实况"叠图数据。

    预报线的取值口径：对每个时刻，取**该时刻之前已发布的最新一版预报**（按起报
    时间升序遍历快照，后发布的覆盖同一时刻的旧值）。

    两条门槛缺一不可：
      * 起报必须**早于有效时刻**（至少提前 1 小时）。否则一个 10-14 20:00 的
        模式轮次会把 10-13 20:00 的回算值画成"预报"——那是事后取数，正是本
        项目"预报必须在实况之前封存"要排除的东西；
      * 起报不得晚于窗口末尾：月度归档时排除归档之后新抓的快照，保证归档页与
        当时可见的预报一致（若始终取全局最新快照，归档页的预报线会整段缺失）。
    """
    def r2(v):
        return None if v is None else round(float(v), 2)

    out: dict[str, Any] = {}
    for sid in station_ids:
        obs_map = obs_maps[sid] if obs_maps is not None and sid in obs_maps \
            else load_obs(sid)
        series = []
        # 以 obs 时间轴为准（取窗口内 obs 时间）
        for tstr, rec in sorted(obs_map.items()):
            vt = parse_iso(tstr)
            if vt < ts_start or vt > end_dt:
                continue
            series.append({"t": tstr, "temp": r2(rec.get("temp")),
                           "rain": r2(rec.get("rain"))})
        model_series: dict[str, list] = {m: [] for m in models}
        out[sid] = {"obs": series, "models": model_series}
    for sid in station_ids:
        for m in models:
            snaps = (snapshots[(sid, m)] if snapshots is not None
                     and (sid, m) in snapshots
                     else list_forecast_snapshots(sid, m))
            tmap: dict[str, tuple] = {}
            for snap in snaps:
                issue_dt = parse_iso(snap["issue_iso"])
                if issue_dt > end_dt:
                    continue
                # 数据键按沿袭解析：接替 id 的系列包含旧 id 目录归并来的存档，
                # 其物理键仍是旧 id（payload_sha256 锚定，读取侧不改写）
                key = m if m in snap["data"] else next(
                    (old for old, new in FORECAST_MODEL_LINEAGE.items()
                     if new == m and old in snap["data"]), None)
                if key is None:
                    continue
                arr_t = snap["data"][key]["temperature_2m"]
                arr_p = snap["data"][key]["precipitation"]
                # 只铺窗口内的点：绘图只查 ts_start..end_dt 这几个时刻，旧实现
                # 却把每条 400 点时间轴整条写进 tmap（11008 份快照 ≈ 190 万次
                # 字典写入）。定界与 collect 共用 timeutil 的二分，逐点等价。
                times = snap["hourly_time"]
                lo = lower_split(times, ts_start)
                hi = upper_split(times, end_dt)
                for i in range(lo, hi):
                    t = times[i]
                    # 只让"在该时刻之前发布"的起报参与：起报晚于有效时刻的快照
                    # 对这个点而言是回算值，不是预报（lead ≥ 1h）
                    if issue_dt >= parse_iso(t):
                        continue
                    # 数组越界按缺测处理（畸形存档不拖垮报告）
                    tmap[t] = (arr_t[i] if i < len(arr_t) else None,
                               arr_p[i] if i < len(arr_p) else None)  # 后发布的覆盖同刻旧值
            if not tmap:
                continue
            arr = []
            for pt in out[sid]["obs"]:
                v = tmap.get(pt["t"])
                arr.append({"t": pt["t"],
                            "temp": r2(v[0]) if v else None,
                            "rain": r2(v[1]) if v else None})
            out[sid]["models"][m] = arr
    return out


def _build_heatmap(models, hourly, limits, min_sample, thr_hourly,
                   *, pt: "PairTable | None" = None) -> list[dict]:
    """返回 rows: 每天一行；每模型温度（±1/±2°C、RMSE/MAE/|MBE|）与逐小时晴雨
    （≥thr_hourly 的 TS/ETS/晴雨准确率/POD/FAR）。用于 ECharts 热力图的温度/降水
    两要素视图——指标下拉与 §03 的两族指标同集合（|MBE| 取绝对值：热力图只表达
    "偏差幅度"，正负号去 §03/§06 看；BIAS 需要以 =1 为参考的双向刻度，不进热力图）。

    降水分级与小时榜同口径（rain_hourly_threshold_mm，1mm/h）：0.1mm 口径被
    毛毛雨偏差主导，画在"哪天翻车"的热力图上整片发红，读者读不出天气突变。
    降水样本不足 min_sample 的格子置 None（空白 = 数据不足，与温度格一致）。
    指标经 _fin 落值：NaN（如干日的 POD 0/0）与 None 一样按缺测显示 —，
    绝不让 NaN 混进页面内联数据。"""
    if pt is not None:
        return _build_heatmap_columnar(models, pt, min_sample, thr_hourly)
    by_day_model: dict[str, dict[str, tuple]] = defaultdict(
        lambda: defaultdict(lambda: ([], [], [], [])))
    for r in hourly:
        cell = by_day_model[r["valid_iso"][:10]][r["model"]]
        cell[0].append(r["temp_obs"])
        cell[1].append(r["temp_fcst"])
        cell[2].append(r["rain_obs"])
        cell[3].append(r["rain_fcst"])
    days = sorted(by_day_model.keys())
    cells = []
    for d in days:
        for m in models:
            to, tf, ro, rf = by_day_model[d][m]
            tc = temp_core_numpy(np.asarray(to, dtype=float),
                                 np.asarray(tf, dtype=float))
            t_ok = tc["n"] >= min_sample
            mbe = _fin(tc["mbe"], 3)
            cell = {"date": d, "model": m,
                    "acc2": _fin(tc["acc2"], 3) if t_ok else None,
                    "acc1": _fin(tc["acc1"], 3) if t_ok else None,
                    "rmse": _fin(tc["rmse"], 3) if t_ok else None,
                    "mae": _fin(tc["mae"], 3) if t_ok else None,
                    "mbe": (abs(mbe) if mbe is not None else None) if t_ok else None,
                    "n": tc["n"],
                    "ts": None, "ets": None, "acc": None,
                    "pod": None, "far": None, "n_rain": 0}
            n_rain = _valid_n(np.asarray(ro, dtype=float), np.asarray(rf, dtype=float))
            cell["n_rain"] = n_rain
            if n_rain >= min_sample and n_rain > 0:
                h, fa, mi, c = binary_counts(
                    np.asarray(ro, dtype=float), np.asarray(rf, dtype=float), thr_hourly)
                bm = binary_metrics_from_counts(h, fa, mi, c)
                for k in ("ts", "ets", "acc", "pod", "far"):
                    cell[k] = _fin(bm.get(k), 3)
            cells.append(cell)
    return cells


def _build_heatmap_columnar(models, pt: "PairTable", min_sample: int,
                            thr_hourly: float) -> list[dict]:
    """`_build_heatmap` 的列式路径：同样的格子、同样的指标、同样的顺序。

    dict 路径要先对 270 万条记录做 Python 级 append（4 列 × 270 万次），再把每个
    (日, 模型) 的 list 转数组（实测 2.6 s）。PairTable 已经有这四列，只需一次
    （模型, 日）稳定排序即可零拷贝切出每个格子——稳定排序保证格内记录顺序与
    dict 路径一致，`temp_core_numpy` 的求和顺序因此逐位不变。
    """
    if not models or pt.h_day.size == 0:
        return []
    day_codes = np.unique(pt.h_day)
    span = int(day_codes.max()) + 1
    key = pt.h_model.astype(np.int64) * span + pt.h_day
    order = np.argsort(key, kind="stable")
    key_sorted = key[order]

    def _cell_idx(mi: int, dc: int) -> np.ndarray:
        target = mi * span + dc
        lo = int(np.searchsorted(key_sorted, target, side="left"))
        hi = int(np.searchsorted(key_sorted, target, side="right"))
        return order[lo:hi]

    cells = []
    for dc in day_codes:
        d = pt.days[int(dc)]
        for mi, m in enumerate(models):
            idx = _cell_idx(mi, int(dc))
            to, tf = pt.h_temp_o[idx], pt.h_temp_f[idx]
            ro, rf = pt.h_rain_o[idx], pt.h_rain_f[idx]
            tc = temp_core_numpy(to, tf)
            t_ok = tc["n"] >= min_sample
            mbe = _fin(tc["mbe"], 3)
            cell = {"date": d, "model": m,
                    "acc2": _fin(tc["acc2"], 3) if t_ok else None,
                    "acc1": _fin(tc["acc1"], 3) if t_ok else None,
                    "rmse": _fin(tc["rmse"], 3) if t_ok else None,
                    "mae": _fin(tc["mae"], 3) if t_ok else None,
                    "mbe": (abs(mbe) if mbe is not None else None) if t_ok else None,
                    "n": tc["n"],
                    "ts": None, "ets": None, "acc": None,
                    "pod": None, "far": None, "n_rain": 0}
            n_rain = _valid_n(ro, rf)
            cell["n_rain"] = n_rain
            if n_rain >= min_sample and n_rain > 0:
                h, fa, mi_, c = binary_counts(ro, rf, thr_hourly)
                bm = binary_metrics_from_counts(h, fa, mi_, c)
                for k in ("ts", "ets", "acc", "pod", "far"):
                    cell[k] = _fin(bm.get(k), 3)
            cells.append(cell)
    return cells


def _coverage(station_ids, start_dt, end_dt, *, obs_maps=None) -> dict:
    """观测覆盖率。分母按"该站实际已有观测的时段"截断：观测开始前/月初尚不存在
    的时段计入分母只会稀释数字、误导读者（样本不是缺失，而是尚不存在）。
    last_obs = 全站最新观测时刻：观测源静默停摆（页面数据滞后）时这是读者
    可见的直接信号（P2-1 的报告侧配套）。"""
    expected = 0
    got = 0
    first_obs: str | None = None
    last_obs: str | None = None
    for sid in station_ids:
        obs_map = obs_maps[sid] if obs_maps is not None and sid in obs_maps \
            else load_obs(sid)
        # 每个键只解析一次：旧写法在列表推导的条件与表达式里各调一次 parse_iso，
        # 分母截断与计数读的是同一批时刻，没有任何理由解析两遍。
        times_in_window = []
        for t in obs_map:
            dt = parse_iso(t)
            if start_dt <= dt <= end_dt:
                times_in_window.append(dt)
        got += len(times_in_window)
        if obs_map:
            latest = max(obs_map)
            if last_obs is None or latest > last_obs:
                last_obs = latest
        if times_in_window:
            eff_start = max(start_dt, min(times_in_window))
            expected += int((end_dt - eff_start).total_seconds() // 3600) + 1
            iso_start = eff_start.strftime("%Y-%m-%dT%H:%M")
            if first_obs is None or iso_start < first_obs:
                first_obs = iso_start
    return {
        "expected_hours": expected,
        "got_hours": got,
        "coverage_pct": round(100.0 * got / expected, 1) if expected else None,
        "first_obs": first_obs,
        "last_obs": last_obs,
    }


def _model_caveats(station_ids, models, *, snapshots=None) -> dict[str, str]:
    """从快照 meta 提取影响榜单解读的口径注记（数据驱动，模板只负责呈现）。

    已知注记：AccuWeather / MSN（中国天气网）等"最近城市吸附"定位——快照留档了
    location_name 与 haversine 吸附距离，其样本代表距站点数公里的城市而非站点
    格点，公开榜单必须让读者知情（README 有说明，但只看报告的读者看不到）。
    吸附距离是全站均值，而各站吸附到的城市名不同——只取第一站的名字会让人误以为
    所有站都定位到同一城市，故多站时列全（名称集合天然去重）。
    """
    dist: dict[str, list[float]] = defaultdict(list)
    names: dict[str, set[str]] = defaultdict(set)
    for sid in station_ids:
        for model in models:
            for snap in (snapshots[(sid, model)] if snapshots is not None
                         and (sid, model) in snapshots
                         else list_forecast_snapshots(sid, model)):
                d = snap.get("location_distance_km")
                if d is not None:
                    dist[model].append(float(d))
                nm = snap.get("location_name")
                if nm:
                    names[model].add(str(nm))
    out = {}
    for model, ds in dist.items():
        avg = round(sum(ds) / len(ds), 1)
        got = sorted(names.get(model, ()))
        who = f"「{got[0]}」" if len(got) == 1 else \
            (f"各站最近城市（{'、'.join(got)}）" if got else "最近城市")
        out[model] = (f"最近城市吸附：定位到距站点平均约 {avg} km 的{who}，"
                      "样本代表该城市而非站点格点，雨温气候可能与站点本地不同")
    return out


def _board_row(m: str, t: dict, p: dict, **extra) -> dict:
    # track 只影响 v6 的降水族内尺度归一（D3），缺省 hourly 与旧调用点一致。
    """榜单行：得分（与趋势图同一套公式，榜单与曲线永不分叉）
    + 榜面直接可读的关键指标（±2°C 准确率 / RMSE / TS / ETS / 样本数）。

    传入的 score/temp_score/precip_score 一律是**未缩放的原始分**；本函数在
    装配行时统一施加展示层增益（`display_*`）。名次、CI、显著性在调用方仍用
    原始分——展示增益是仿射单调映射，只拉开展示刻度，不参与任何统计判定
    （2026-10-31 复核 P0-3）。

    2026-10 起关键指标扩到两维全部已评测指标（总榜 §01 的温度/降水页签）：
    传入的 t/p 里有什么就透传什么，缺的键为 None（页面显示 —）—— hourly/daily
    分榜的行来自原始桶字典（全量指标自动带上），all:Nd 综合天榜的行来自
    两轨 _mean2 的合成视图（见 _combined_day_boards）。
    """
    row = {
        "model": m,
        "score": overall_score(t, p),
        "temp_score": temp_score(t),
        "precip_score": precip_score(
            p, track=str(extra.get("track") or "hourly")),
        "acc2": t.get("acc2"), "rmse": t.get("rmse"),
        "acc1": t.get("acc1"), "mae": t.get("mae"), "mbe": t.get("mbe"),
        "r": t.get("r"), "slope": t.get("slope"), "mbe_bdisp": t.get("mbe_bdisp"),
        # r_anom（异常相关）：skill-v5 温度维入分项（20%），必须与 rmse/mae
        # 同样逐源可见——评分的每一项输入都该能被读者核对（2026-11 全指标披露）。
        "r_anom": t.get("r_anom"),
        "ts": p.get("ts"), "ets": p.get("ets"),
        "accr": p.get("acc"), "pod": p.get("pod"), "far": p.get("far"),
        "bias": p.get("bias"), "amt_mae": p.get("amt_mae"),
        "amt_bias": p.get("amt_bias"), "grade_ets": p.get("grade_ets"),
        # amt_skill / ord_skill：skill-v5 降水维入分项（40% / 12%），同上披露。
        # 只有评分轨（_precip_score_cell）的格子有它们；诊断口径格子缺键 → None → —。
        "amt_skill": p.get("amt_skill"), "ord_skill": p.get("ord_skill"),
        "n": t.get("n", 0), "n_precip": p.get("n", 0),
    }
    row.update(extra)
    # 展示层一次映射：原始分 → 0~100 的"拉开"刻度。必须在 extra 合并之后做，
    # 否则显式传入的 score 会把展示值覆盖回原始值。
    row["score"] = display_composite_score(row.get("score"))
    row["temp_score"] = display_dim_score(row.get("temp_score"))
    row["precip_score"] = display_dim_score(row.get("precip_score"))
    # skill-v5 的绝对技能分（与名次分解列分开命名，避免一号两义）
    if "temp_skill" in row:
        row["temp_skill"] = display_dim_score(row.get("temp_skill"))
    if "precip_skill" in row:
        row["precip_skill"] = display_dim_score(row.get("precip_skill"))
    return row


def _mark_ci_quality(rows: list[dict], wide_threshold: float = 10.0) -> None:
    """给每行 CI 打质量标记：退化 / 过宽 / 中心不稳（发现 7 / B8）。

    * 退化：多家 CI 下界完全相同（稀疏源的 EB 哨兵值），或下界低于 10 分；
      这类区间不参与"并列/第一梯队"判定。
    * 过宽：宽度 > `wide_threshold`（B8 改为 **2×桶内 R 的实测 sd**，
      不再用绝对 10 分；ρ=1 时桶内 sd=10，旧阈值只在 ρ=1 时成立）。
    * 中心不稳：bootstrap 分布均值与榜面点估计差 > 2 分（非线性 EB 收缩的
      抽样偏差），标记为区间不稳。
    """
    lows = [round(float(r["ci90"][0]), 2) for r in rows
            if r.get("ci90") and r.get("ci90")[0] is not None]
    counts: dict[float, int] = defaultdict(int)
    for lo in lows:
        counts[lo] += 1
    thr = max(0.0, float(wide_threshold))
    for r in rows:
        ci = r.get("ci90")
        if not ci or ci[0] is None or ci[1] is None:
            r["ci_width"] = None
            r["ci_degenerate"] = bool(r.get("qualified") and ci is None)
            r["ci_degenerate_reason"] = ("证据不足/未发布区间"
                                         if r["ci_degenerate"] else None)
            r["ci_wide"] = None
            r["ci_unstable"] = None
            r["ci_wide_threshold"] = round(thr, 2)
            continue
        lo, hi = float(ci[0]), float(ci[1])
        width = max(0.0, hi - lo)
        reason = None
        degenerate = False
        if lo < 10.0:
            degenerate, reason = True, "区间下界低于 10 分（哨兵值）"
        elif counts.get(round(lo, 2), 0) >= 3:
            degenerate, reason = True, "多家区间下界完全相同（哨兵值）"
        r["ci_width"] = round(width, 2)
        r["ci_degenerate"] = degenerate
        r["ci_degenerate_reason"] = reason
        r["ci_wide"] = bool(width > thr)
        r["ci_wide_threshold"] = round(thr, 2)
        bcd = r.get("bootstrap_center_delta")
        r["ci_unstable"] = bool(isinstance(bcd, (int, float))
                                and abs(float(bcd)) > 2.0)


def _rank_rows(rows: list[dict], keys: tuple[str, ...] = ("score",)) -> list[dict]:
    """综合分降序、None 沉底；未达 n_eff 门槛的源（qualified=False）排在其后、
    仍按分数序——榜单语义是"达标者先竞技，未达标者列样本积累中"（P0-2.3）。

    keys：依次降级的排序键——取第一个非 None 的键决定名次，全 None 者沉底。
    """
    def key(r):
        q = r.get("qualified", True)
        for k in keys:
            s = r.get(k)
            if s is not None:
                return (0, not q, -s)
        return (1, not q, 0.0)
    return sorted(rows, key=key)


def _rain_no_skill_buckets(leaderboards: dict[str, list[dict]]) -> dict[str, list[str]]:
    """标出“本窗口未检出降水技巧”的天桶（>60% 格 |ETS|≤0.05）。

    50 分附近的降水分有两种读法：刻度修正后的“无技巧”与“表现中等”。这里把
    前者显式标出来，避免读者把“没有证据”读成“大家都还行”。
    """
    out: dict[str, list[str]] = {}
    for key, rows in (leaderboards or {}).items():
        if ":" not in key:
            continue
        track, day = key.split(":", 1)
        if track not in ("hourly", "daily"):
            continue
        vals = []
        for r in rows:
            v = r.get("ets")
            if v is not None:
                vals.append(abs(float(v)))
        if len(vals) >= 3 and sum(1 for v in vals if v <= 0.05) / len(vals) >= 0.60:
            out.setdefault(track, []).append(day)
    return out


def _track_lead_boards(models, track: str, src: dict, days: int) -> dict[str, list[dict]]:
    """某条轨道的分时效榜：{f"{track}:{b}d": 该提前天数的完整行}。

    同分辨率、同提前天数内的**直接对照**：不经过任何难度对齐，是最保守的视角。
    两族分开命名（"hourly:2d" vs "daily:2d"）——此前这两个数共用 "2d" 这个名字，
    可它们一个是"逐小时打分 + 该小时晴雨"、一个是"日最高最低 + 日累计降水"，
    挂同一个名下等于宣称它们可比。
    """
    boards: dict[str, list[dict]] = {}
    temp_src, precip_src = src["temp"], src["precip"]
    absent = {
        m: _series_absent_families(temp_src.get(m) or {},
                                   precip_src.get(m) or {}, track)
        for m in models}
    for b in range(1, days + 1):
        bk = f"{b}d"
        cells = []
        for m in models:
            t = temp_src[m].get(bk) or {}
            p = precip_src[m].get(bk) or {}
            # 分数三件套**显式给出**：日榜的温度分必须由日最高/日最低两个量算出
            # （daily_temp_score），而 _board_row 默认会对传入的"显示视图"直接套
            # temp_score——那只是 acc2/rmse/n 三个字段，算出来的是另一个数
            # （实测 97.5 vs 96.56）。榜单、走势图、冠军横幅同式，杜绝"同名不同值"。
            ts = (daily_temp_score(t, absent_families=absent[m])
                  if track == "daily"
                  else temp_score(t, absent_families=absent[m]))
            ps = precip_score(p, absent_families=absent[m], track=track)
            cells.append((m, t, p, ts, ps))
        # skill-v5：同一桶内的分数先做桶内标准化（R），名次由 R 决定；
        # 绝对技能分 S 仍以 temp_skill/precip_skill 随行发布，供 §02 对照。
        # skill-v8：直接给出绝对综合分 C（50=气候参照），同台家数不再是前提。
        #
        # `_bucket_absolute_rows` 是 **skill-v8 专属**的桶内合成：它会把温度/降水
        # 列在桶内再归一化一次，于是发布出来的 `temp_score` 不再等于该行的逐源指标
        # 复算值（实测 msn_v1 daily:1d 发布 76.06 vs 复算 79.87），也让台账式的
        # "分半指标复算发布分"契约当场失效。v9 与 v13 在历史上都走 `else` 分支
        # 直接 `_composite_score(ts, ps)`、`tc=ts`；2026-12-13 的清理把 `is_v8_family()`
        # 折叠成"恒真"，等于把 v8 机制悄悄套到了 v13 的分时效榜上。
        # 现存两套口径都不是 v8 家族 ⇒ 这里恒为 None（分支保留给归档回放）。
        rank_map = None
        rows = []
        for m, t, p, ts, ps in cells:
            if rank_map is not None:
                score, tc, pc, basis = rank_map[m]
                qualified = bool(score is not None and basis == "both")
                extra = {"qualified": qualified, "temp_skill": ts,
                         "precip_skill": ps, "composite_basis": basis}
            else:
                # 综合分仍缺一即缺（MSN 凭纯温度分登顶的教训，与 _score_trend 同式）；
                # 但**两维分数各自可见**：第 6~16 天只有逐日温度产品的源（星图），
                # 综合分就该是空的，而温度维在同一天桶里与满分工的源同难度直接可比，
                # 把它连同温度分一起置空等于把"它报了 15 天温度"这一事实藏起来。
                score = _composite_score(ts, ps)
                tc, pc = ts, ps
                extra = {"qualified": (score is not None)}
            # P2（score_review_proposal）：日榜行**随行发布分半指标**——温度分
            # 是 max/min 两个各自独立归一的分数取均值，均值指标列复算不出它
            # （mbe 分半异号相消）。分半值让读者拿同一把尺逐位复算；render.py
            # 的 lbtemp 块与复算不变量（_verify_daily_temp_halves）以此字段为
            # 唯一数据源。小时轨单序列无分半语义，不附。
            if track == "daily":
                extra["temp_halves"] = daily_temp_halves_view(t)
            rows.append(_board_row(
                m,
                daily_temp_view(t) if track == "daily" else t,
                p,
                score=score, temp_score=tc, precip_score=pc,
                **extra))
        boards[f"{track}:{bk}"] = _rank_rows(rows)
    return boards


def _combined_day_boards(models, track_sources, days: int,
                         daily_track_weight: float = 0.5) -> dict[str, list[dict]]:
    """综合天榜（"all:Nd"）：把"提前第 N 天"的小时榜与日榜合成一个该天综合分。

    动机：小时榜与日榜分开后，"提前 5 天这天综合谁最准"要读者自己在两张子榜
    之间换算。这里按天给出合成口径——总榜（跨分辨率对齐分）在单天粒度上的
    对应物。

    为什么是"按固定轨道权重直接合成"而不是总榜那套双向劈分（第一性原理）：总榜的
    对齐吸收的是"各家覆盖天数不同"的偏差——那只在**跨天桶**比较时才存在；
    同一天桶之内所有模型面对同一批难度，不存在覆盖偏差。此时合成只剩两条纪律：
      * **两轨缺一即缺**——与总榜"行须在两条轨道都有格子"同一底线，单轨分
        不配叫综合分（MSN 凭纯温度分登顶的教训）；
      * **小时:日 = 1:daily_track_weight（缺省 2:1）**——这正是总榜走势线
        （页面 TREND_OV）已在用的口径，榜单与走势图永不分叉。日轨对多数源是
        同一份逐小时预报重新分箱，独立性有限，故其话语权降为 1/3；两轨真正的
        独立部分（日最高/最低）仍保留。名次上它与"先扣列效应再平均"严格等价：
        同一批列的列效应是全体模型共享的常数，不改变名次，故无需为单天榜重跑劈分。
    行内诊断列（两维全部已评测指标）同样两轨各取均值、缺一即缺——与综合分
    同一条纪律，不给"半截证据"留展示位。完备性判定分层：**综合分**是格子级
    （两轨两维四方齐备）；**维度分/诊断列**是维度级（该维度两轨齐备即可）——
    日轨温度缺失只判死温度维与综合分，不该让两轨齐备的降水维陪葬。
    """
    boards: dict[str, list[dict]] = {}
    absent_h = {m: _series_absent_families(
        track_sources["hourly"]["temp"][m],
        track_sources["hourly"]["precip"][m], "hourly") for m in models}
    absent_d = {m: _series_absent_families(
        track_sources["daily"]["temp"][m],
        track_sources["daily"]["precip"][m], "daily") for m in models}
    for b in range(1, days + 1):
        bk = f"{b}d"
        cells = []
        for m in models:
            t_h = track_sources["hourly"]["temp"][m].get(bk) or {}
            p_h = track_sources["hourly"]["precip"][m].get(bk) or {}
            t_d = track_sources["daily"]["temp"][m].get(bk) or {}
            p_d = track_sources["daily"]["precip"][m].get(bk) or {}
            # 维度分**按维度**各自合成（温度分要求小时榜温度与日榜温度齐备，
            # 降水分同理），与 track_cells 的格子级全有全无不同：格子综合分要求
            # 两维齐备，但"温度维两轨齐备、降水维也两轨齐备"与"格子齐备"是
            # 四个独立的完备性判定——日轨温度缺失只该判死温度维与综合分，
            # 不该连两轨都齐备的降水维一起陪葬。
            ts_h = temp_score(t_h, absent_families=absent_h[m])
            ps_h = precip_score(p_h, absent_families=absent_h[m], track="hourly")
            ts_d = daily_temp_score(t_d, absent_families=absent_d[m])
            ps_d = precip_score(p_d, absent_families=absent_d[m], track="daily")
            comp_h = _mean2(ts_h, ps_h)
            comp_d = _mean2(ts_d, ps_d)
            t_s = _track_mean(ts_h, ts_d, daily_track_weight)
            p_s = _track_mean(ps_h, ps_d, daily_track_weight)
            v_d = daily_temp_view(t_d)
            # 诊断列（全部已评测指标）同样两轨各取均值、缺一即缺——与综合分
            # 同一条纪律（_DAILY_TEMP_VIEW_KEYS 与降水键集即"行内诊断列"的口径清单）。
            t_row = {k: _mean2(t_h.get(k), v_d.get(k)) for k in _DAILY_TEMP_VIEW_KEYS}
            t_row["n"] = (t_h.get("n") or 0)
            p_row = {k: _mean2(p_h.get(k), p_d.get(k))
                     for k in ("ts", "ets", "acc", "pod", "far", "bias",
                               "amt_mae", "amt_bias", "grade_ets",
                               "amt_skill", "ord_skill")}
            p_row["n"] = (p_d.get("n") or 0)
            cells.append((m, t_row, p_row, t_s, p_s,
                          _track_mean(comp_h, comp_d, daily_track_weight)))
        # 同 `_track_lead_boards`：`_bucket_absolute_rows` 属 skill-v8 专属机制，
        # v9/v13 历史上都直接发 `comp`（两轨合成综合分）与逐维 `t_s`/`p_s`。
        rank_map = None
        rows = []
        for m, t_row, p_row, t_s, p_s, comp in cells:
            if rank_map is not None:
                score, tc, pc, basis = rank_map[m]
                extra = {"score": score, "temp_score": tc, "precip_score": pc,
                         "temp_skill": t_s, "precip_skill": p_s,
                         "composite_basis": basis,
                         "qualified": bool(score is not None and basis == "both")}
            else:
                extra = {"score": comp, "temp_score": t_s, "precip_score": p_s,
                         "qualified": comp is not None}
            rows.append(_board_row(m, t_row, p_row, **extra))
        boards[f"all:{bk}"] = _rank_rows(rows)
    return boards


def _metric_matrix(models: list[str], days: int, value_of) -> np.ndarray:
    """(m, b) 指标矩阵：value_of(model, "Nd") → 数值，None 一律记 NaN。

    days 即该轨道的天桶数；hourly/daily 两榜天数不同时各自传自己的值——
    此前把按天的 daily_max_offset_days 与逐小时的 hourly_lead_days 混用，会让
    "按天能评到哪一天"被逐小时配置悄悄截断（P2-10）。
    """
    S = np.full((len(models), days), np.nan)
    for i, m in enumerate(models):
        for b in range(1, days + 1):
            v = value_of(m, f"{b}d")
            if v is not None:
                S[i, b - 1] = float(v)
    return S




def _neff_matrix(models: list[str], days: int, src: dict,
                 daily_temp: bool = False) -> np.ndarray:
    """(m, b) 该维度的有效样本量矩阵；日温度维有 max/min 两个量，取较薄的一侧。

    日最高/最低的指标里可能没有 n_eff（老口径只给名义 n）——逐半回退到各自的 n，
    再取两半中较薄的一个。**绝不能返回全 NaN**：格子权重 √min(n_eff) 靠它出数，
    全 NaN 会把权重全打 0，劈分设计退化成"所有源一个分"（2026-09-25 审查实锤）。
    """
    M = np.full((len(models), days), np.nan)
    for i, m in enumerate(models):
        for b in range(1, days + 1):
            md = src[m].get(f"{b}d") or {}
            if daily_temp:
                halves = [(md.get(k) or {}) for k in ("max", "min")]
                per = []
                for half in halves:
                    v = half.get("n_eff")
                    if v is None:
                        v = half.get("n")
                    if v is not None:
                        per.append(float(v))
                v = min(per) if per else None
            else:
                v = md.get("n_eff")
                v = float(v) if v is not None else None
                if v is None and md.get("n") is not None:
                    v = float(md["n"])
            if v is not None:
                M[i, b - 1] = v
    return M


def _track_matrices(models: list[str], days: int, track: str,
                    src: dict) -> dict[str, np.ndarray]:
    """某条轨道的全部 (m, days) 矩阵。

    出给劈分用的：composite / temp_score / precip_score（没得小数点后的列，
    全部走同一张设计归总，见 stats.difficulty_adjusted 的 valid= 参数）；
    出给页面显示用的：两维全部已评测指标（acc2/rmse 之外，2026-10 起补齐
    acc1/mae/mbe/r/slope/mbe_bdisp 与 acc/pod/far/bias/amt_mae/amt_bias/
    grade_ets——总榜 §01 的温度/降水页签逐列渲染，劈分时与综合分走**同一张
    设计**，见 _build_board_rows 的 _aligned）+ 两维样本量与有效样本量。
    """
    temp_src, precip_src = src["temp"], src["precip"]
    is_daily = track == "daily"

    def t_view(m, bk):
        t = temp_src[m].get(bk) or {}
        return daily_temp_view(t) if is_daily else t

    def _take(idx):
        return lambda m, bk: track_cells(
            track, temp_src[m].get(bk) or {}, precip_src[m].get(bk) or {})[idx]

    def _t_metric(key):
        return _metric_matrix(models, days, lambda m, bk: t_view(m, bk).get(key))

    def _p_metric(key):
        return _metric_matrix(models, days,
                              lambda m, bk: (precip_src[m].get(bk) or {}).get(key))

    return {
        "composite": _metric_matrix(models, days, _take(0)),
        "temp_score": _metric_matrix(models, days, _take(1)),
        "precip_score": _metric_matrix(models, days, _take(2)),
        "acc2": _t_metric("acc2"),
        "rmse": _t_metric("rmse"),
        "acc1": _t_metric("acc1"),
        "mae": _t_metric("mae"),
        "mbe": _t_metric("mbe"),
        "r": _t_metric("r"),
        "slope": _t_metric("slope"),
        "mbe_bdisp": _t_metric("mbe_bdisp"),
        "ts": _p_metric("ts"),
        "ets": _p_metric("ets"),
        "accr": _p_metric("acc"),
        "pod": _p_metric("pod"),
        "far": _p_metric("far"),
        "bias": _p_metric("bias"),
        "amt_mae": _p_metric("amt_mae"),
        "amt_bias": _p_metric("amt_bias"),
        "grade_ets": _p_metric("grade_ets"),
        "n_temp": _metric_matrix(models, days, lambda m, bk: t_view(m, bk).get("n")),
        "n_rain": _metric_matrix(models, days,
                                 lambda m, bk: (precip_src[m].get(bk) or {}).get("n")),
        "neff_t": _neff_matrix(models, days, temp_src, daily_temp=is_daily),
        "neff_r": _neff_matrix(models, days, precip_src),
    }


def _fin(x, digits: int = 3):
    """NaN/inf/None → None（在页面上显示 —），有限值按位数取整。"""
    if x is None:
        return None
    x = float(x)
    return round(x, digits) if np.isfinite(x) else None


def _board_cell_weights(neff_t: np.ndarray, neff_r: np.ndarray,
                        weighting: str,
                        min_cell_neff: float = 0.0) -> tuple[np.ndarray | None, float]:
    """格子权重矩阵（P0-1）：√(两维有效样本量的较小者)，以及**权重单位下的门槛**。

    为什么取"两维的较小者"：综合分承诺温度/降水各半，一格能不能说话取决于**更薄的
    那一维**——温度有 2,360 个有效样本、降水只有 5 个时，这个格子的综合分实质上
    是"5 个样本的降水分 + 大量温度分"的混合物。
    为什么取平方根而不是原始样本量：格子样本量跨三个数量级（5~2,360），直接用
    原始量会让最厚的格子垄断整个拟合（权重占比 >90%），√ 把它压到 8 倍量级，
    既保留"信息多的格子更可信"的方向，又不至于让长尾格子集体失声。

    返回值第二项是"把 min_cell_neff 换算到权重单位"后的门槛——**必须换算**：
    门槛与权重量纲不同时（拿 √n_eff 去比 n_eff 门槛），门槛会要么形同虚设、要么
    把所有格子一次清空，而两种失败都表现为"设计被降级"，不报错。
    返回 (None, 0.0) 表示等权口径（旧行为，用于对照披露）。
    """
    if weighting != "neff":
        return None, 0.0
    with np.errstate(invalid="ignore"):
        n = np.minimum(np.asarray(neff_t, dtype=float), np.asarray(neff_r, dtype=float))
    n = np.where(np.isfinite(n) & (n > 0), n, 0.0)
    w = np.sqrt(n)
    # 安全网（2026-09-25 对抗式审查在真实数据上实锤）：有效样本量整矩阵缺失时
    # （日温度轨道曾因指标没算 n_eff 而全 NaN），权重会全部落到 0。全 0 权重继续
    # 往下传会让加权归一化全部失效，劈分退化成"每个源都拿同一个全场均分"——
    # 那是榜单能出的最坏结果。此时退回等权（None），并把这个事实原样交出去。
    if not np.any(w > 0):
        logger.warning("格子权重矩阵整体失效（两维有效样本量均缺失），本榜退回等权口径")
        return None, 0.0
    return w, float(np.sqrt(max(0.0, float(min_cell_neff))))


def _segment_board(S: np.ndarray, W: np.ndarray | None, cols: list[int],
                   min_cell_neff: float, min_col_frac: float = 0.0) -> dict[int, float]:
    """在给定列子集上单独跑一次双向劈分，返回 {模型下标: 难度对齐行分}。

    用于长尾参考榜（board_long_tail_board）：被主设计剔除的天桶单独对齐，
    供追踪趋势，不参与正式名次。
    """
    if not cols:
        return {}
    sub = S[:, cols]
    w = W[:, cols] if W is not None else None
    n_with = int(np.isfinite(sub).any(axis=1).sum())
    if n_with < 2:
        return {i: (float(sub[i, np.isfinite(sub[i])].mean())
                    if np.isfinite(sub[i]).any() else np.nan) for i in range(sub.shape[0])}
    min_col = max(2, min(_stats.MIN_MODELS_PER_BUCKET, n_with))
    adj = two_way_adjust(sub, min_col=min_col, min_row=1, weights=w,
                         min_cell_weight=(min_cell_neff if w is not None else 0.0),
                         min_col_frac=min_col_frac)
    return {i: float(adj["scores"][i]) for i in range(sub.shape[0])}


# ============================================================================
# 7 天日历分块（2026-10-31，方案 A：单榜 + 分块难度轴 + 经验贝叶斯收缩）
#
# 为什么需要分块：新源只覆盖最近 7 天、老源覆盖整个季节，两者的分数不是在同一批
# 天气样本上算出来的。累计窗口的难度对齐只能扣掉"提前天数"的难度，扣不掉"这段
# 日历时间的天气整体更难/更易"。把时间按周一锚定的 7 天块切开，每个块作为加法
# 模型的**第二个列轴**（S(m, 块×天桶) = 技巧_m + 难度_(块, 天桶) + 噪声），块效应
# 就能吸收"9 月这段好报、10 月这段难报"的差异；新源只在自己的块里有格子，老源
# 在每个块都有格子，两者的行效应被拉到同一把"平均难度"的尺子上。
#
# 为什么不能再给新源"参考分"：参考分不是同一把尺子上的分数，读者无法据此比较。
# 新源 7 天后拿到的就是正式分数、正式名次和正式 CI；证据量少带来的不确定性由
# 经验贝叶斯收缩（stats.eb_shrink）与更宽的 bootstrap 区间如实披露。
# ============================================================================
_BLOCK_SCHEMA = 11  # 双口径共缓存：无论当前 v15/v16 均同时落 p.v15、p.v16 与 t.v16（单向落盘缺陷后升 11 清旧缓存）

# 分块缓存里只存入分/展示真正用到的字段（温度 8 项 + 样本量，降水 8 项 + 样本量）。
_BLOCK_TEMP_KEYS = ("n", "n_eff", "rmse", "mae", "mbe", "acc1", "acc2", "r",
                    "slope", "mbe_bdisp", "r_anom")
_BLOCK_PRECIP_KEYS = ("n", "n_eff", "acc", "pod", "far", "ts", "ets", "bias",
                      "amt_mae", "amt_bias", "grade_ets", "amt_skill",
                      "ord_skill", "amt_mae_wet", "amt_mean_wet",
                      "amt_n_wet",
                      # skill-v6 D1：湿域对数比的三个充分统计量必须随块缓存
                      # 落盘，否则复算时拿不到 E_log / E_ref / q_ref，
                      # 只能退回 v5 的全样本口径（数值与发布分不符）。
                      "amt_log_err", "amt_log_err_ref", "amt_q_ref",
                      # skill-v9：proper 损失的可加原料（嵌套结构，单独处理）
                      "v9")


def _seven_day_blocks(start_dt, end_dt, block_days: int = 7) -> list[dict]:
    """把评估窗口按**周一锚定**的 N 天日历块切开，返回裁剪后的块列表。

    每个块：
      key       实际生效起止日（"YYYY-MM-DD_YYYY-MM-DD"，缓存文件名）
      anchor    日历锚点（周一）
      start/end 裁剪到窗口后的起止日（ISO 字符串）
      days      生效自然日数
      closed    该块是否已完整结束（可安全缓存；当前开着的块每轮重算）
    """
    block_days = max(1, int(block_days))
    lo, hi = start_dt.date(), end_dt.date()
    anchor = lo - timedelta(days=lo.weekday())
    out: list[dict] = []
    while anchor <= hi:
        s = max(anchor, lo)
        e = min(anchor + timedelta(days=block_days - 1), hi)
        # 月报/冻结窗口的 end_dt 是 23:00（当天已走完）；实时榜的 end_dt 是当前
        # 整点。只要块的最后一天**已经结束**（e < hi，或 e == hi 且窗口止于 23:00），
        # 该块的数据就不再变化，可以按"裁剪后的起止"缓存。窗口首尾的裁剪块
        # 也一并缓存——缓存键含实际起止，不同裁剪范围不会混用。
        closed = bool(e < hi or (e == hi and end_dt.hour >= 23))
        out.append({
            "anchor": anchor.isoformat(),
            "start": s.isoformat(),
            "end": e.isoformat(),
            "days": (e - s).days + 1,
            "closed": closed,
            "key": f"{s.isoformat()}_{e.isoformat()}",
        })
        anchor += timedelta(days=block_days)
    return out


def _block_source_digest() -> str | None:
    """只对**决定格子数值**的函数源码取哈希（取不到源码时返回 None）。

    这是分块缓存真正的"评分指纹"：换 UI、改 EB、改 bootstrap 不该让 14 个块
    全部重算；但 `temp_metrics` / 降水列联表 / 评分权重 / n_eff 的任何变化都
    会改变格子的值，必须让缓存失效。用 `inspect.getsource` 而不是整包哈希，
    既自动、又不会因无关改动误伤。源码不可读（wheel）时调用方退回整包指纹。
    """
    import hashlib
    import inspect
    from . import graded as _graded

    funcs = (
        temp_metrics, precip_binary_metrics, precip_amount_metrics,
        _precip_score_cell, _v9_precip_stats, _precip_ref_arrays,
        _weighted_score, _skill_mean, _weighted_skill,
        _soft_skill, _skill_value,
        _q_mbe, _q_slope, _q_fbias, _weighted_penalty,
        _ref_stats, _temp_reference_stats, _anomaly_corr,
        _ReferenceIndex, _build_ref_grids, _temp_reference_stats_grid,
        _anomaly_corr_arr,
        temp_score, daily_temp_score, precip_score, _composite_score,
        _track_mean, _clamp100, _station_groups, _farrays, _pool,
        _n_eff_temp_min_lead, _n_eff_rain, _n_eff_daily_temp,
        _n_eff_temp, _stats.n_eff_from_station_series,
        _stats.binary_counts, _stats.binary_metrics_from_counts,
        _stats.grade_bounds, _stats.grade_ets_point, _stats.grade_counts,
        _stats.grade_bounds_all, _stats.ordinal_precip_skill,
        _graded.precip_graded_metrics,
        # 2026-11 v6：**落盘裁剪白名单也是口径**。此前 `_compact_precip` 不在
        # 指纹里，于是"往白名单里加一个字段"不会让块缓存失效——新字段被静默
        # 丢弃，复算时拿不到充分统计量，只能退回旧口径（实测 v6 的
        # amt_q_ref/amt_log_err 就是这样消失的，发布分与复算分对不上）。
        _compact_precip, _compact_temp,
    )
    h = hashlib.sha256()
    try:
        for fn in funcs:
            h.update(inspect.getsource(fn).encode("utf-8"))
            h.update(b"\0")
        from . import precip_v15 as _p15
        h.update(inspect.getsource(_p15).encode("utf-8"))
        h.update(b"\0")
        from . import precip_v16 as _p16
        h.update(inspect.getsource(_p16).encode("utf-8"))
        h.update(b"\0")
    except (OSError, TypeError):
        return None
    # 只哈希**真正的源码常量**。下面这批模块级名字是 build_report 入口按 config
    # 装载的运行时参数（apply_score_scheme / apply_score_composite_params ...），
    # 把它们塞进"源码指纹"会让同一份代码在装载前后算出两个值：CI 里先按未装载
    # 状态算指纹写缓存，下一轮装载后指纹又变，历史块每轮白重算一遍。
    # 配置本身已由 _block_scoring_fingerprint 的 eval 载荷覆盖，此处重复只会
    # 把"代码视图"和"配置视图"混成第三条不可复现的口径。
    for const in (TEMP_SCORE_FAMILIES, _TEMP_FAMILY_MEMBER_SHARES,
                  _BLOCK_PRECIP_KEYS, _BLOCK_TEMP_KEYS,
                  PRECIP_SCORE_FAMILIES, _PRECIP_FAMILY_MEMBER_SHARES,
                  TEMP_SKILL_PARTS, PRECIP_SKILL_PARTS, SKILL_SCHEMES):
        h.update(repr(const).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def _block_scoring_fingerprint(eval_cfg: dict, models: list[str],
                               station_ids: list[str]) -> str:
    """分块缓存的口径指纹：评分函数源码 + 影响格子的配置 + 模型/站点集合。

    代码口径只取"决定格子数值"的那批函数（`_block_source_digest`），不取整包
    源码——改 EB/bootstrap/UI 不该让历史块重算。源码不可读时退回整包视图指纹。
    缓存命中不依赖开发者记得改版本号；评分口径一变，指纹自动变。
    """
    import hashlib
    import json as _json
    import os
    from .report.render import view_fingerprint

    # 开发期可临时忽略"代码内容哈希"（只靠配置/模型/数据哨兵校验），
    # 免得每改一行非评分代码就重算 14 个块；**生产路径必须走严格指纹**。
    if os.environ.get("WEATHER_EVAL_BLOCK_CACHE_IGNORE_CODE") == "1":
        code_fp = "dev-ignore"
    else:
        code_fp = _block_source_digest() or view_fingerprint()

    keys = (
        "temp_accuracy_limits", "rain_threshold_mm", "rain_daily_threshold_mm",
        "rain_hourly_threshold_mm", "hourly_lead_days", "daily_max_offset_days",
        "daily_min_hours", "daily_source_fallback", "min_sample",
        # 注意：**不要**把 score_index_gain / score_index_center /
        # score_composite_gain 放进指纹。它们只作用于展示层，不改变格子的
        # 原始指标（temp_score/precip_score/所有诊断列），放进来会让每次
        # 调展示刻度就把 17 个历史块全部重算（实测 +40 s）。同理，
        # bootstrap_runs / sensitivity_runs / 渲染参数也不属于格子口径。
        "score_scheme", "score_ref_window_days", "score_ref_min_days",
        "score_ref_mode", "score_ref_smooth_days",
        "score_reliability_exit",
        # v7：证据门/发布门槛直接改变格子目录里的 R，必须进指纹。
        "score_publish_min_evidence",
        "score_skill_k", "score_slopes", "precip_min_surviving_weight",
        "score_amt_floor_hourly_mm", "score_amt_floor_daily_mm",
        "score_penalty_lambda_temp", "score_penalty_lambda_precip",
        # v6 D1 的湿域信度收缩系数：它直接改变 amt_skill 的数值，
        # 不进指纹的话改 k 不会让块缓存失效（新参数被静默忽略）。
        "score_amt_wet_shrink_k",
        "graded_backend", "require_complete_snapshots", "require_frozen_samples",
        "board_block_days", "board_block_min_days",
        "board_block_min_rain_events", "board_block_min_rain_days",
        "board_block_min_cells", "board_min_qualified_days",
        "board_cell_weighting", "min_cell_neff", "board_min_col_frac",
        "board_ridge",
        # skill-v15：全谱降水 + 时间容差 + 单一综合分口径参数
        "score_v15_beta_occ", "score_v15_full_leads",
        "score_v15_lead_half_life_days", "score_v15_min_rank_blocks",
        "score_v15_min_coverage_rank", "score_v15_min_rain_blocks",
        "score_v15_kappa_fa", "score_v15_evidence_ref_events",
        "score_v15_temp_w_rmse", "score_v15_temp_w_mae",
        "score_v15_loss_ratio_cap",
        # skill-v16：只有影响格内原始充分统计量的参数才进块指纹；α/β/刻度等纯聚合参数不进。
        "score_v16_hourly_radius",
    )
    eval_fp = {k: eval_cfg.get(k) for k in keys}
    # skill-v14 只改聚合层：它消费的格子充分统计量与 v13 逐位相同（温度
    # rmse/mae/ref，降水 v9 计数 / sum_* / amt_log_err），因此两者共享同一份
    # 块缓存；换口径不应触发 16 个历史块从原始快照全量重算。
    if eval_fp.get("score_scheme") == "skill-v14":
        eval_fp["score_scheme"] = "skill-v13"
    # skill-v15 与 skill-v16 的块内原始充分统计量完全相同（两者都同时落盘 v15 与 v16 原料，
    # 且都不在 SKILL_SCHEMES 中、格子诊断指标一致），共享同一份块缓存、切换口径不重算块。
    if eval_fp.get("score_scheme") in ("skill-v16", "skill-v17", "skill-v18", "skill-v19"):
        eval_fp["score_scheme"] = "skill-v15"
    payload = {
        "code": code_fp,
        "eval": eval_fp,
        "models": list(models),
        "stations": list(station_ids),
        "schema": _BLOCK_SCHEMA,
    }
    raw = _json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _cache_num(v) -> float | None:
    """缓存里的数值：非有限值一律写 None（JSON 不允许 NaN/Inf 的标准表示）。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _compact_temp(t: dict) -> dict:
    out = {k: _cache_num(t.get(k)) for k in _BLOCK_TEMP_KEYS}
    out["ref"] = t.get("ref")
    if isinstance(t.get("v16"), (list, tuple)):
        out["v16"] = t["v16"]
    return out


def _compact_precip(p: dict) -> dict:
    out = {k: _cache_num(p.get(k)) for k in _BLOCK_PRECIP_KEYS if k != "v9"}
    # skill-v9：多阈值列联与雨量误差和是嵌套结构，原样保留（不参与 _cache_num）。
    v9 = p.get("v9")
    if isinstance(v9, dict):
        out["v9"] = v9
    # skill-v15：全谱阈值软计数 + 全样本对数雨量误差（嵌套结构，原样保留）
    v15 = p.get("v15")
    if isinstance(v15, dict):
        out["v15"] = v15
    v16 = p.get("v16")
    if isinstance(v16, dict):
        out["v16"] = v16
    # P3（skill-v6）：强降水专项卡是**嵌套结构**（不是标量），不能走 _cache_num。
    # 它必须随块落盘：报告页的 `precip_hourly_score` 就是从这里重建的，
    # 丢了它专项卡就只活在当次构建里、刷新页面即消失。
    hr = p.get("heavy_rain")
    if isinstance(hr, dict):
        out["heavy_rain"] = hr
    return out


def _series_absent_families(temp_buckets: dict, precip_buckets: dict,
                            track: str) -> set[str]:
    """全窗口桶字典版的源级结构性缺席判定（与面板版同一口径）。"""
    has_amp = has_shape = has_disc = has_amt = False
    for md in (temp_buckets or {}).values():
        md = md or {}
        halves = ([md.get("max") or {}, md.get("min") or {}]
                  if track == "daily" else [md])
        for h in halves:
            if any(h.get(k) is not None
                   for k in ("rmse", "mae", "acc2", "acc1")):
                has_amp = True
            if h.get("r_anom") is not None:
                has_shape = True
    for p in (precip_buckets or {}).values():
        p = p or {}
        if any(p.get(k) is not None for k in ("ets", "ord_skill", "grade_ets")):
            has_disc = True
        if p.get("amt_skill") is not None:
            has_amt = True
    out: set[str] = set()
    if not has_amp:
        out.add("误差幅度/命中")
    if not has_shape:
        out.add("形态与相位")
    if not has_disc:
        out.add("晴雨判别/雨强分档")
    if not has_amt:
        out.add("雨量精度")
    return out


def _source_absent_families(buckets: dict[str, dict], track: str) -> set[str]:
    """该源在**整个面板**结构性缺席的证据族（从未提供该族任一指标）。

    B4：结构性缺席必须在源级判定——"源在别处提供、这里缺"是半截证据，
    不能从单格缺项反推。族名与 `TEMP_SKILL_FAMILIES` / `PRECIP_SKILL_FAMILIES`
    的键一致。
    """
    has_amp = has_shape = has_disc = has_amt = False
    for cell in (buckets or {}).values():
        t = (cell or {}).get("t") or {}
        halves = ([t.get("max") or {}, t.get("min") or {}]
                  if track == "daily" else [t])
        for h in halves:
            if any(h.get(k) is not None
                   for k in ("rmse", "mae", "acc2", "acc1")):
                has_amp = True
            if h.get("r_anom") is not None:
                has_shape = True
        p = (cell or {}).get("p") or {}
        if any(p.get(k) is not None for k in ("ets", "ord_skill", "grade_ets")):
            has_disc = True
        if p.get("amt_skill") is not None:
            has_amt = True
    out: set[str] = set()
    if not has_amp:
        out.add("误差幅度/命中")
    if not has_shape:
        out.add("形态与相位")
    if not has_disc:
        out.add("晴雨判别/雨强分档")
    if not has_amt:
        out.add("雨量精度")
    return out


def _block_cell_scores(cell: dict, track: str,
                       absent_families: set[str] | None = None) -> tuple[float | None, ...]:
    """分块格子 → (综合分 S, 温度分, 降水分)。

    **S 侧仍缺一即缺**（绝对技能分是两维共同承诺的构念）；但温度/降水分
    各自独立返回，供 R 侧的单维存活分支使用（2026-11：R 不再因一维缺测
    连坐整格）。
    """
    if track == "daily":
        ts = daily_temp_score(cell.get("t") or {},
                              absent_families=absent_families)
    else:
        ts = temp_score(cell.get("t") or {},
                        absent_families=absent_families)
    ps = precip_score(cell.get("p") or {},
                      absent_families=absent_families, track=track)
    comp = _composite_score(ts, ps) if (ts is not None and ps is not None) else None
    return (comp, ts, ps)


def _block_daily_view(cell: dict) -> dict:
    """分块日温度格的显示视图（max/min 两量各指标取均值）。"""
    return daily_temp_view(cell.get("t") or {})


def _block_gate_limits(eval_cfg: dict, window_days: int, block_days: int,
                       hourly_lead_days: int, daily_max_offset: int) -> dict:
    """入围门槛（方案 A）：7 天样本 + 至少一个有效块。

    有效块 = 该源在这个块里
      * 至少 `block_min_days`（默认 5）个自然日有可评样本；
      * 小时轨 ≥ `block_min_rain_events`（默认 8）个独立 ≥1mm/h 观测事件；
        日轨 ≥ `block_min_rain_days`（默认 3）个独立 ≥1mm 雨日；
      * 每条轨道在该块内至少 `block_min_cells`（默认 3）个综合分格子。
    窗口短于标定尺度时按窗口长度缩放到可行值（合成夹具/当月头几天不能假装
    有 7 天证据；这是"证据量不足时不伪造精度"的同一纪律，不是放宽标准）。
    """
    need_days = min(int(eval_cfg.get("board_min_qualified_days", 7)), max(1, window_days))
    need_block_days = min(int(eval_cfg.get("board_block_min_days", 5)),
                          max(1, block_days))
    # 事件门只在**窗口本身短于标定尺度**时缩放（合成夹具/当月头几天）。
    # 不能按 need_days 缩放：正常窗口的 need_days=7，而标定的 8 个事件是
    # 一个完整 7 天块可以达到的数量（实测大多数块 9~50 个），按 7 封顶会
    # 把"8 个事件"的验收标准悄悄降成 7。
    need_events = min(int(eval_cfg.get("board_block_min_rain_events", 8)),
                      max(1, int(window_days)))
    need_rain_days = min(int(eval_cfg.get("board_block_min_rain_days", 3)),
                         max(1, int(window_days)))
    need_cells = min(int(eval_cfg.get("board_block_min_cells", 3)),
                     max(1, min(hourly_lead_days, daily_max_offset)))
    return {"need_days": need_days, "need_block_days": need_block_days,
            "need_events": need_events, "need_rain_days": need_rain_days,
            "need_cells": need_cells}


def _block_obs_digest(obs_maps, station_ids, start: str, end: str) -> str | None:
    """块内观测输入指纹（只含评估消费的气温/降水，来源不计）。

    观测是**会被后续轮次回改**的那一半输入（预报快照按设计不可变）。已结束块
    的缓存必须能发现"同一小时的实况被改过"，否则页面会停留在旧值的结论上。
    优先用 `obs_maps`（build_report 已经载入内存，零磁盘 IO）；没有则返回 None，
    退化为只按评分指纹/记录数校验。
    """
    if not obs_maps:
        return None
    import hashlib
    import json as _json

    lo = parse_iso(f"{start}T00:00")
    hi = parse_iso(f"{end}T23:00")
    lines: list[str] = []
    for sid in sorted(station_ids):
        for t_iso, rec in (obs_maps.get(sid) or {}).items():
            try:
                t = parse_iso(t_iso)
            except (TypeError, ValueError):
                continue
            if t < lo or t > hi:
                continue
            lines.append(_json.dumps([sid, t_iso, (rec or {}).get("temp"),
                                      (rec or {}).get("rain")],
                                     ensure_ascii=False, separators=(",", ":")))
    lines.sort()
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def _block_panel(models, blocks, hourly, daily, *, obs_maps, station_ids,
                 limits, min_sample, thr_hourly, thr_daily,
                 gb_hourly, gb_daily, graded_backend,
                 fingerprint: str, ref_index: _ReferenceIndex | None = None,
                 pt=None, ref_grids: "_RefGrids | None" = None,
                 v16_hourly_radius: int = 3) -> dict:
    """算出/读出每个 7 天块的全部 (模型, 轨道, 天桶) 格子与证据量。

    结构：
      {"blocks": [块 + cached 标记],
       "cells": {block_key: {"hourly": {m: {"b": cell}}, "daily": {...}}},
       "stats": {block_key: {"days_h": {m:int}, "days_d": ..., "rain_events_h": ...,
                             "rain_days_d": ..., "cells_h": {m:int}, "cells_d": ...,
                             "n_hourly": {m:int}, "n_daily": {m:int}}},
       "fingerprint": ...}

    已结束且 7 天完整的块走 data/metrics/blocks 缓存；当前开着的块、以及被
    窗口裁剪的首/末块每轮重算（它们本来就不完整，缓存会被下一轮数据改写）。
    """
    from . import storage as _storage
    from .parallel import map_metric_calls

    if ref_index is None:
        ref_index = _build_reference_index(
            station_ids, obs_maps,
            mode=(SCORE_REF_MODE if (SCORE_SCHEME in SKILL_SCHEMES) else "target"))
    model_set = set(models)
    day_map: dict[str, str] = {}
    for b in blocks:
        d0 = date.fromisoformat(b["start"])
        d1 = date.fromisoformat(b["end"])
        for off in range((d1 - d0).days + 1):
            day_map[(d0 + timedelta(days=off)).isoformat()] = b["key"]
    key_to_block = {b["key"]: b for b in blocks}

    # ---- 记录数（缓存的数据变化哨兵）：只数入分桶（bucket/offset ≥ 1） ----
    n_hourly: dict[str, dict[str, int]] = {k: {} for k in key_to_block}
    n_daily: dict[str, dict[str, int]] = {k: {} for k in key_to_block}
    for r in hourly:
        if r.get("bucket", 0) < 1 or r["model"] not in model_set:
            continue
        k = day_map.get(r["valid_iso"][:10])
        if k:
            n_hourly[k][r["model"]] = n_hourly[k].get(r["model"], 0) + 1
    for r in daily:
        if r.get("offset", 0) < 1 or r["model"] not in model_set:
            continue
        k = day_map.get(r["valid_day"])
        if k:
            n_daily[k][r["model"]] = n_daily[k].get(r["model"], 0) + 1

    # ---- 缓存命中：口径指纹、模型集合、记录数、观测指纹逐项核对 ----
    cached: dict[str, dict] = {}
    for b in blocks:
        if not b["closed"]:
            continue
        data = _storage.load_block_cells(b["start"], b["end"])
        if not data:
            continue
        if (int(data.get("schema") or 0) != _BLOCK_SCHEMA
                or data.get("fingerprint") != fingerprint):
            continue
        if sorted(data.get("models") or []) != sorted(models):
            continue
        if ({m: int((data.get("n_hourly") or {}).get(m, 0)) for m in models}
                != {m: n_hourly[b["key"]].get(m, 0) for m in models}):
            continue
        if ({m: int((data.get("n_daily") or {}).get(m, 0)) for m in models}
                != {m: n_daily[b["key"]].get(m, 0) for m in models}):
            continue
        dg = _block_obs_digest(obs_maps, station_ids, b["start"], b["end"])
        if dg is not None and data.get("obs_digest") not in (None, dg):
            continue
        cached[b["key"]] = data

    need = {k for k in key_to_block if k not in cached}

    # ---- 只为未命中的块建格子分组与证据集合 ----
    hgroups: dict[tuple, list] = defaultdict(list)
    dagroups: dict[tuple, list] = defaultdict(list)
    days_h: dict[str, dict[str, set]] = {k: {m: set() for m in models} for k in need}
    days_d: dict[str, dict[str, set]] = {k: {m: set() for m in models} for k in need}
    ev_h: dict[str, dict[str, set]] = {k: {m: set() for m in models} for k in need}
    ev_d: dict[str, dict[str, set]] = {k: {m: set() for m in models} for k in need}

    for i, r in enumerate(hourly):
        if r.get("bucket", 0) < 1 or r["model"] not in model_set:
            continue
        k = day_map.get(r["valid_iso"][:10])
        if not k or k not in need:
            continue
        m = r["model"]
        # 存**行下标**而不是记录本身：index 是 PairTable 的行号（同一张 hourly
        # 列表、同一个顺序），于是参照统计可以直接走列式网格，不必再逐条记录
        # 做两次函数调用。记录本身按需用 `hourly[i]` 取回，不复制任何 dict。
        hgroups[(k, m, int(r["bucket"]))].append(i)
        if ((r["temp_obs"] is not None and r["temp_fcst"] is not None)
                or (r["rain_obs"] is not None and r["rain_fcst"] is not None)):
            days_h[k][m].add(r["valid_iso"][:10])
        if (r["rain_obs"] is not None and r["rain_fcst"] is not None
                and r["rain_obs"] >= thr_hourly):
            ev_h[k][m].add((r["station"], r["valid_iso"]))
    for i, r in enumerate(daily):
        if r.get("offset", 0) < 1 or r["model"] not in model_set:
            continue
        k = day_map.get(r["valid_day"])
        if not k or k not in need:
            continue
        m = r["model"]
        dagroups[(k, m, int(r["offset"]))].append(i)
        if ((r["temp_max_obs"] is not None and r["temp_max_fcst"] is not None)
                or (r["temp_min_obs"] is not None and r["temp_min_fcst"] is not None)
                or (r["rain_obs"] is not None and r["rain_fcst"] is not None)):
            days_d[k][m].add(r["valid_day"])
        if (r["rain_obs"] is not None and r["rain_fcst"] is not None
                and r["rain_obs"] >= thr_daily):
            ev_d[k][m].add((r["station"], r["valid_day"]))

    def _grid_stats(rows, kind: str, half: str | None):
        """该分组走参照网格；网格不可用（时间轴退化/非 fixed 口径）时返回 None。"""
        if ref_grids is None or pt is None or not rows:
            return None
        idx = np.asarray(rows, dtype=np.int64)
        return _temp_reference_stats_grid(
            pt, idx, ref_grids, kind=kind, half=half,
            limits=limits, min_sample=min_sample)

    # ---- 温度指标走并行批处理；降水评分格 numpy 路径直接算 ----
    jobs_t: list[tuple[tuple, dict]] = []
    slots_t: list[tuple[dict, str]] = []
    refs_t: list[dict | None] = []
    computed: dict[str, dict] = {k: {"hourly": {}, "daily": {}} for k in need}
    for (k, m, b), rows in hgroups.items():
        recs = [hourly[i] for i in rows]
        cell: dict = {}
        ne_t = _n_eff_temp_min_lead(recs)
        ne_r = _n_eff_rain(recs, thr_hourly, "valid_iso", "lead")
        to, tf = _farrays(recs, ("temp_obs", "temp_fcst"))
        ro, rf = _pool(recs, ("rain_obs", "rain_fcst"))
        jobs_t.append(((to, tf, limits, min_sample),
                       {"n_eff": ne_t,
                        "groups": _station_groups(recs, "temp_obs", "temp_fcst")}))
        slots_t.append((cell, "t"))
        _g = _grid_stats(rows, "hourly", None)
        refs_t.append(_g if _g is not None else _temp_reference_stats(
            recs, ref_index, "hourly", None, limits, min_sample))
        cell["p"] = _precip_score_cell(
            ro, rf, thr_hourly, min_sample, ne_r,
            gb_hourly, amt_floor=SCORE_AMT_FLOOR_HOURLY,
            grade_kind="1h",
            precip_ref=(_precip_ref_arrays(ref_index, recs, "hourly",
                                            V9_HOURLY_THRESHOLDS)
                        if is_v9_family() else None))
        computed[k]["hourly"].setdefault(m, {})[str(b)] = cell
    for (k, m, off), rows in dagroups.items():
        recs = [daily[i] for i in rows]
        cell = {}
        ne_t = _n_eff_daily_temp(recs)
        ne_r = _n_eff_rain(recs, thr_daily, "valid_day", "offset")
        for half, oka, okb in (("max", "temp_max_obs", "temp_max_fcst"),
                               ("min", "temp_min_obs", "temp_min_fcst")):
            o, f = _farrays(recs, (oka, okb))
            jobs_t.append(((o, f, limits, min_sample),
                           {"n_eff": ne_t,
                            "groups": _station_groups(recs, oka, okb)}))
            slots_t.append((cell.setdefault(half, {}), "x"))  # 占位，见下方替换
            _g = _grid_stats(rows, "daily", half)
            refs_t.append(_g if _g is not None else _temp_reference_stats(
                recs, ref_index, "daily", half, limits, min_sample))
        ro, rf = _pool(recs, ("rain_obs", "rain_fcst"))
        cell["p"] = _precip_score_cell(
            ro, rf, thr_daily, min_sample, ne_r,
            gb_daily, amt_floor=SCORE_AMT_FLOOR_DAILY,
            grade_kind="24h",
            precip_ref=(_precip_ref_arrays(ref_index, recs, "daily",
                                            V9_DAILY_THRESHOLDS)
                        if is_v9_family() else None))
        computed[k]["daily"].setdefault(m, {})[str(off)] = cell

    for (target, key), res, ref in zip(
            slots_t, map_metric_calls("temp_metrics", jobs_t), refs_t):
        if key == "x":
            target.clear()
            target.update(res)
            if ref is not None:
                target["ref"] = ref
                target["r_anom"] = ref.get("r_anom")
        else:
            target[key] = res
            if ref is not None:
                target[key]["ref"] = ref
                target[key]["r_anom"] = ref.get("r_anom")

    # ---- skill-v15 与 skill-v16 共用块：两版充分统计量必须同时落盘 ----
    # 块缓存指纹把 skill-v16 映射到 skill-v15（两者共用块文件），因此无论先用哪个口径生成缓存，
    # 缓存内都必须同时含有 p["v15"] 与 p["v16"]，否则先跑 v16 会让随后回放 v15 读到缺 v15 的缓存块
    # （真实审计中已抓到过这一单向污染并升 schema 清库）。
    if (is_v15_family() or is_unified_family()) and pt is not None:
        from .precip_v15 import block_precip_v15_stats
        for b in blocks:
            k = b["key"]
            if k not in need:
                continue
            v15_stats = block_precip_v15_stats(
                pt, b["start"], int(b.get("days") or 7), models)
            for track_name in ("hourly", "daily"):
                for (mi, bucket), st in (v15_stats.get(track_name) or {}).items():
                    if mi < 0 or mi >= len(pt.models):
                        continue
                    mname = pt.models[mi]
                    cell = ((computed[k][track_name].get(mname) or {})
                            .get(str(bucket)))
                    if not cell:
                        continue
                    p = cell.get("p")
                    if isinstance(p, dict):
                        p["v15"] = st

    # ---- skill-v16 / v15 共用块：v16 原始充分统计量同步落盘 ----
    # 样本掩膜与 _block_panel 分组逐位一致；序列邻域查找使用含 bucket=0 与块外 halo 的完整同轮序列。
    if (is_v15_family() or is_unified_family()) and pt is not None:
        from .precip_v16 import block_stats_v16
        for b in blocks:
            k = b["key"]
            if k not in need:
                continue
            v16_stats = block_stats_v16(
                pt, b["start"], int(b.get("days") or 7), models,
                full_leads=16, hourly_radius=int(v16_hourly_radius))
            for track_name in ("hourly", "daily"):
                for (mname, bucket), st in (v16_stats.get(track_name) or {}).items():
                    cell = (computed[k][track_name].get(mname) or {}).get(str(bucket))
                    if not cell:
                        continue
                    if "p" in st and isinstance(cell.get("p"), dict):
                        cell["p"]["v16"] = st["p"]
                    if track_name == "hourly":
                        if "t" in st and isinstance(cell.get("t"), dict):
                            cell["t"]["v16"] = st["t"]
                    else:
                        # 日轨在压缩之前两半以 max/min 键挂在 cell 顶层
                        if "t_max" in st and isinstance(cell.get("max"), dict):
                            cell["max"]["v16"] = st["t_max"]
                        if "t_min" in st and isinstance(cell.get("min"), dict):
                            cell["min"]["v16"] = st["t_min"]

    # 压缩到缓存/面板真正需要的字段
    for k in need:
        for m, by_b in computed[k]["hourly"].items():
            for b, cell in by_b.items():
                by_b[b] = {"t": _compact_temp(cell.get("t") or {}),
                           "p": _compact_precip(cell.get("p") or {})}
        for m, by_b in computed[k]["daily"].items():
            for b, cell in by_b.items():
                by_b[b] = {"t": {half: _compact_temp(cell.get(half) or {})
                                 for half in ("max", "min")},
                           "p": _compact_precip(cell.get("p") or {})}

    def _merge_stats(k: str) -> dict:
        if k in cached:
            src = cached[k]
            return {
                "days_h": {m: int((src.get("days_h") or {}).get(m, 0)) for m in models},
                "days_d": {m: int((src.get("days_d") or {}).get(m, 0)) for m in models},
                "rain_events_h": {m: int((src.get("rain_events_h") or {}).get(m, 0))
                                  for m in models},
                "rain_days_d": {m: int((src.get("rain_days_d") or {}).get(m, 0))
                                for m in models},
                "n_hourly": {m: int((src.get("n_hourly") or {}).get(m, 0)) for m in models},
                "n_daily": {m: int((src.get("n_daily") or {}).get(m, 0)) for m in models},
            }
        return {
            "days_h": {m: len(days_h[k][m]) for m in models},
            "days_d": {m: len(days_d[k][m]) for m in models},
            "rain_events_h": {m: len(ev_h[k][m]) for m in models},
            "rain_days_d": {m: len(ev_d[k][m]) for m in models},
            "n_hourly": {m: n_hourly[k].get(m, 0) for m in models},
            "n_daily": {m: n_daily[k].get(m, 0) for m in models},
        }

    out_cells: dict[str, dict] = {}
    out_stats: dict[str, dict] = {}
    for b in blocks:
        k = b["key"]
        if k in cached:
            out_cells[k] = {"hourly": cached[k].get("hourly") or {},
                            "daily": cached[k].get("daily") or {}}
        else:
            out_cells[k] = computed[k]
        out_stats[k] = _merge_stats(k)
    # B4：源级结构性缺席——该源在**整个面板**是否提供过该族任一指标。
    absent_families = {
        track: {m: _source_absent_families(
            {bb: (out_cells[bb][track].get(m) or {})
             for bb in out_cells}, track)
            for m in models}
        for track in TRACKS}
    # 综合分格子数（门槛"每条轨道 ≥3 格"）：温度/降水两维都必须可评。
    for track in TRACKS:
        key = "cells_h" if track == "hourly" else "cells_d"
        for k in out_cells:
            out_stats[k][key] = {}
            for m in models:
                by_b = out_cells[k][track].get(m) or {}
                out_stats[k][key][m] = sum(
                    1 for cell in by_b.values()
                    if _block_cell_scores(cell, track, absent_families[track][m])[0]
                    is not None)

    # ---- 已结束块落盘（只有完整 7 天块才缓存；裁剪块每轮重算） ----
    for b in blocks:
        if not b["closed"] or b["key"] in cached:
            continue
        k = b["key"]
        st = out_stats[k]
        payload = {
            "schema": _BLOCK_SCHEMA,
            "fingerprint": fingerprint,
            "block": {"start": b["start"], "end": b["end"], "days": b["days"]},
            "models": models,
            "n_hourly": st["n_hourly"],
            "n_daily": st["n_daily"],
            "days_h": st["days_h"],
            "days_d": st["days_d"],
            "rain_events_h": st["rain_events_h"],
            "rain_days_d": st["rain_days_d"],
            "obs_digest": _block_obs_digest(obs_maps, station_ids,
                                            b["start"], b["end"]),
            "hourly": out_cells[k]["hourly"],
            "daily": out_cells[k]["daily"],
        }
        try:
            _storage.save_block_cells(b["start"], b["end"], payload)
        except OSError as e:  # 缓存写失败不能拖垮报告
            logger.warning("分块缓存写入失败（%s），本轮改用内存结果: %s", k, e)

    return {
        "blocks": [{**b, "cached": b["key"] in cached} for b in blocks],
        "cells": out_cells,
        "stats": out_stats,
        "absent_families": absent_families,
        "fingerprint": fingerprint,
    }


def _daily_error_lag1_rho_columnar(pt: "PairTable") -> float | None:
    """`stats.daily_error_lag1_rho` 的列式等价实现（同一批样本、同一套合并）。

    旧实现对 270 万条记录做 Python 级分组，只为得到"每站每日的平均误差"这一条
    时间序列（实测 3.6 s）。这里用 PairTable 的列做同样的事：
      * 只取两侧都有值的小时（h_temp_ok），与旧实现的 `o is None or f is None`
        入样判据同源（上游清洗已保证存档里没有 NaN）；
      * 按（站, 日）稳定排序后逐组 `np.mean`——组内顺序与旧实现按记录顺序
        append 的列表完全一致，因此均值逐位相同；
      * 站序按**首个有效样本**的出现顺序重排（不是 PairTable 的全记录站序）：
        旧实现 `by` 只收录有效样本，Fisher-z 的合并顺序取决于它，两者必须一致。
    """
    idx = np.flatnonzero(pt.h_temp_ok)
    if idx.size < 4:
        return None
    st = pt.h_station[idx]
    day = pt.h_day[idx]
    err = pt.h_temp_f[idx] - pt.h_temp_o[idx]
    # 旧实现的站序 = 该站在第一条**有效**记录中的出现顺序
    uniq, first = np.unique(st, return_index=True)
    station_order = uniq[np.argsort(first, kind="stable")]
    code = np.searchsorted(station_order, st)
    order = np.lexsort((day, code))
    code_s, day_s, err_s = code[order], day[order], err[order]
    change = np.empty(code_s.size, dtype=bool)
    change[0] = True
    change[1:] = (code_s[1:] != code_s[:-1]) | (day_s[1:] != day_s[:-1])
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], code_s.size]
    means = np.array([float(np.mean(err_s[a:b]))
                      for a, b in zip(starts, ends)])
    rs: list[float] = []
    ns: list[int] = []
    group_station = code_s[starts]
    for c in range(station_order.size):
        groups = np.flatnonzero(group_station == c)
        if groups.size < 4:
            continue
        series = means[groups]
        rho = _stats.pearson_r(series[:-1], series[1:])
        if rho is None:
            continue
        rs.append(max(-0.999, min(0.999, rho)))
        ns.append(len(series) - 1)
    if not rs:
        return None
    return _stats.fisher_z_combine(rs, ns)


def _n_eff_daily_temp(recs: list[dict]) -> int | None:
    """日温度维的有效样本量：每个（站, 日）取最高/最低两个偏差的平均作一个误差值。

    日最高与日最低是两个不同的量，但它们描述同一天的同一种偏差水平；取平均既
    保留了"这一天的温度偏差有多大"的含义，又不把一个自然日当成两天的信息——
    否则同一天的两个极值误差会被当成两次独立观测，n_eff 凭空翻倍。
    同一天被多个起报覆盖时取最小日偏移（最新一版起报），与逐小时侧同款去重。

    误差值的浮点序与旧实现逐位一致：`sum([a]) / 1 == a`（IEEE 除以 1.0 精确），
    `sum([a, b]) / 2 == (a + b) / 2`（0 + a 精确等于 a），且 max 在前、min 在后。
    """
    def _daily_err(r: dict) -> float:
        emo = r["temp_max_obs"]
        emf = r["temp_max_fcst"]
        if emo is not None and emf is not None:
            nmi = r["temp_min_obs"]
            nmf = r["temp_min_fcst"]
            if nmi is not None and nmf is not None:
                return ((emf - emo) + (nmf - nmi)) / 2.0
            return emf - emo
        return r["temp_min_fcst"] - r["temp_min_obs"]

    got = _min_lead_bucket(
        recs,
        lambda r: ((r.get("temp_max_obs") is not None
                    and r.get("temp_max_fcst") is not None)
                   or (r.get("temp_min_obs") is not None
                       and r.get("temp_min_fcst") is not None)),
        _daily_err,
        "valid_day", "offset")
    if got is None:
        return None
    return _stats.n_eff_from_station_series(got[0], got[1])


_PANEL_METRIC_KEYS = (
    "composite", "temp_score", "precip_score",
    "rank_score", "temp_contrib", "precip_contrib",
    "acc2", "rmse", "acc1", "mae", "mbe", "r", "slope", "mbe_bdisp",
    "r_anom",
    "ts", "ets", "accr", "pod", "far", "bias", "amt_mae", "amt_bias",
    "grade_ets", "amt_skill", "ord_skill", "neff_t", "neff_r",
    "n_temp", "n_rain",
)


def _panel_cell_values(cell: dict, track: str,
                       absent_families: set[str] | None = None) -> dict:
    """一个分块格子 → 面板矩阵需要的全部字段（缺项 None）。"""
    comp, ts, ps = _block_cell_scores(cell, track, absent_families)
    if track == "daily":
        tv = _block_daily_view(cell)
        halves = cell.get("t") or {}
        ne_t = [((halves.get(h) or {}).get("n_eff")) for h in ("max", "min")]
        ne_t = min([v for v in ne_t if v is not None], default=None)
        n_t = [((halves.get(h) or {}).get("n")) for h in ("max", "min")]
        n_temp = max([v for v in n_t if v is not None], default=None)
    else:
        tv = cell.get("t") or {}
        ne_t = tv.get("n_eff")
        n_temp = tv.get("n")
    p = cell.get("p") or {}
    out = {
        "composite": comp, "temp_score": ts, "precip_score": ps,
        "acc2": tv.get("acc2"), "rmse": tv.get("rmse"), "acc1": tv.get("acc1"),
        "mae": tv.get("mae"), "mbe": tv.get("mbe"), "r": tv.get("r"),
        "slope": tv.get("slope"), "mbe_bdisp": tv.get("mbe_bdisp"),
        # 入分项逐源披露（2026-11）：r_anom 小时轨直接在 t、日轨经
        # daily_temp_view（分半均值）；amt_skill/ord_skill 在评分轨 p 格。
        "r_anom": tv.get("r_anom"),
        "ts": p.get("ts"), "ets": p.get("ets"), "accr": p.get("acc"),
        "pod": p.get("pod"), "far": p.get("far"), "bias": p.get("bias"),
        "amt_mae": p.get("amt_mae"), "amt_bias": p.get("amt_bias"),
        "grade_ets": p.get("grade_ets"),
        "amt_skill": p.get("amt_skill"), "ord_skill": p.get("ord_skill"),
        "neff_t": ne_t, "neff_r": p.get("n_eff"),
        "n_temp": n_temp, "n_rain": p.get("n"),
    }
    return {k: _cache_num(v) for k, v in out.items()}


def _panel_matrices(models: list[str], panel: dict, blocks: list[dict],
                    track: str, days: int) -> dict[str, np.ndarray]:
    """分块网格 → (m, 块×天桶) 的矩阵组（列序：块优先，块内按天桶升序）。"""
    K = len(blocks)
    absent_map = ((panel.get("absent_families") or {}).get(track) or {})
    mats = {k: np.full((len(models), K * days), np.nan) for k in _PANEL_METRIC_KEYS}
    for ki, b in enumerate(blocks):
        cells = (panel["cells"].get(b["key"]) or {}).get(track) or {}
        for mi, m in enumerate(models):
            by_b = cells.get(m) or {}
            for d in range(1, days + 1):
                cell = by_b.get(str(d))
                if not cell:
                    continue
                vals = _panel_cell_values(cell, track, absent_map.get(m))
                col = ki * days + d - 1
                for key in _PANEL_METRIC_KEYS:
                    v = vals.get(key)
                    if v is not None:
                        mats[key][mi, col] = v
    if (SCORE_SCHEME in SKILL_SCHEMES):
        mats = _attach_rank_matrices(mats, n_blocks=K, days=days, track=track)
    return mats


def _bucket_reliability(X: np.ndarray, n_blocks: int, days: int) -> np.ndarray:
    """逐天桶估计**单格信度** ICC(1)，返回长度 days 的数组（不可估处 NaN）。

    对每个天桶 d，把 K 个 7 天块看作同一批模型技巧的重复测量，用
    `stats.icc1_reliability` 的加性模型剥掉块效应 β_k（块内主要是天气难度），
    再估计 `ρ = σ²_a/(σ²_a+σ²_e)`。块数<3、可估模型<5 或自由度不足 → NaN，
    由调用方按"该维可估桶的中位数 → ρ_exit"回填并标记 imputed（**不再按 1.0**）。
    """
    X = np.asarray(X, dtype=float)
    out = np.full(max(0, int(days)), np.nan)
    K = int(n_blocks or 0)
    D = int(days or 0)
    if K < 3 or D <= 0:
        return out
    for d in range(D):
        cols = [k * D + d for k in range(K)]
        out[d] = _stats.icc1_reliability(X[:, cols])
    return out


def _impute_reliability(base: np.ndarray, fallback: float) -> tuple[np.ndarray, np.ndarray]:
    """不可估桶回填：中位数 → ρ_exit；返回 (filled, imputed_mask)。"""
    base = np.asarray(base, dtype=float)
    finite = np.isfinite(base)
    imputed = ~finite
    if finite.any():
        fallback_val = float(np.median(base[finite]))
    else:
        fallback_val = float(fallback)
    return np.where(finite, base, fallback_val), imputed


def _bucket_repeat_counts(X: np.ndarray, n_blocks: int, days: int,
                          min_per_block: int = 2) -> np.ndarray:
    """每个天桶实际可用几个 7 天块作重复测量（Spearman-Brown 的 K）。

    不能写死 K=13：某些天桶只在少数块里有数据（典型：日轨第 16 天、只在
    部分源/部分周有逐日产品）。K 用"该桶至少有 `min_per_block` 个可评模型的
    块数"，与 `icc1_reliability` 的组间模型集保持一致。
    """
    X = np.asarray(X, dtype=float)
    out = np.zeros(max(0, int(days)), dtype=float)
    K = int(n_blocks or 0)
    D = int(days or 0)
    if K <= 0 or D <= 0:
        return out
    for d in range(D):
        cols = [k * D + d for k in range(K)]
        sub = X[:, cols]
        out[d] = float(np.sum(np.isfinite(sub).sum(axis=0) >= int(min_per_block)))
    return out


def _winsorize_column(X: np.ndarray, valid: np.ndarray,
                      k: float | None = None) -> np.ndarray:
    """按列做 中位数 ± k·1.4826·MAD 双侧 Winsorize（唯一实现在 stats）。"""
    return _stats.winsorize_column(X, valid,
                                   float(SCORE_WINSOR_K if k is None else k))


def _attach_rank_matrices(mats: dict[str, np.ndarray],
                          n_blocks: int | None = None,
                          days: int | None = None,
                          track: str | None = None) -> dict[str, np.ndarray]:
    """在已算好的 T/P 矩阵上派生**桶内名次分 R** 与两维分解（唯一实现）。

    调用 `stats.rank_from_scores`：μ/σ 用稳健中心/尺度（Winsor 只进 μ/σ），
    标准化用原始 X；ρ 按（维 × 天桶）估计并只作为公共收缩因子 √ρ_c；
    证据门按（轨道 × 天桶）判定（同桶所有块一致），单维存活格按同一合成式给分。
    """
    T = np.asarray(mats["temp_score"], dtype=float)
    P = np.asarray(mats["precip_score"], dtype=float)
    K = int(n_blocks or 0)
    D = int(days or 0)
    # ICC(1)：单格信度（v5/v6 的收缩与门都直接用它）。v7 仍保留它作披露，
    # 但不再拿它决定"这一维能不能进榜"——那是聚合估计的问题。
    icc_t_day = _bucket_reliability(T, K, D)
    icc_p_day = _bucket_reliability(P, K, D)
    icc_t_day, imp_icc_t_day = _impute_reliability(icc_t_day,
                                                   SCORE_RELIABILITY_EXIT)
    icc_p_day, imp_icc_p_day = _impute_reliability(icc_p_day,
                                                   SCORE_RELIABILITY_EXIT)
    C = T.shape[1]
    # v7：Spearman-Brown 聚合信度 + 每个天桶真正可用的重复块数。
    if False:
        k_t_day = _bucket_repeat_counts(T, K, D)
        k_p_day = _bucket_repeat_counts(P, K, D)
        agg_t_day = np.array([
            _stats.aggregate_reliability(icc_t_day[d], k_t_day[d])
            if k_t_day[d] > 0 else np.nan for d in range(max(D, 0))])
        agg_p_day = np.array([
            _stats.aggregate_reliability(icc_p_day[d], k_p_day[d])
            if k_p_day[d] > 0 else np.nan for d in range(max(D, 0))])
        agg_t_day, imp_agg_t_day = _impute_reliability(
            agg_t_day, SCORE_RELIABILITY_EXIT)
        agg_p_day, imp_agg_p_day = _impute_reliability(
            agg_p_day, SCORE_RELIABILITY_EXIT)
        rel_t_day, rel_p_day = agg_t_day, agg_p_day
        imp_t_day, imp_p_day = imp_agg_t_day, imp_agg_p_day
    else:
        k_t_day = np.full(max(D, 0), float(K))
        k_p_day = np.full(max(D, 0), float(K))
        rel_t_day, rel_p_day = icc_t_day, icc_p_day
        imp_t_day, imp_p_day = imp_icc_t_day, imp_icc_p_day
    rel_t_col = np.tile(rel_t_day, K) if D else np.full(C, 1.0)
    rel_p_col = np.tile(rel_p_day, K) if D else np.full(C, 1.0)
    imp_t_col = np.tile(imp_t_day, K) if D else np.ones(C, dtype=bool)
    imp_p_col = np.tile(imp_p_day, K) if D else np.ones(C, dtype=bool)
    # ---- 降水桶级"未检出技巧"判据（与页面 rain_no_skill_buckets 同一阈值）----
    no_skill_day = np.zeros(max(D, 0), dtype=bool)
    ets = mats.get("ets")
    if ets is not None and D:
        ets = np.asarray(ets, dtype=float)
        for d in range(D):
            vals = ets[:, [k * D + d for k in range(K)]]
            if False:
                # v7：判据的决策单位必须是**桶级聚合估计**，不是单格。
                # 一个 7 天块里的单格 ETS 在旱季经常是 0（事件太少），
                # 但把同一源的 K 个块聚合后，日桶 5~7 的中位 ETS 仍有
                # 0.07~0.12——那是真实技巧，不该被"逐格 ≤0.05 占比"清零。
                # 这里先按源跨块取均值，再看"多少比例的源聚合后仍无技巧"，
                # 与页面 rain_no_skill_buckets 的口径一致。
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    vals = np.nanmean(vals, axis=1)
                vals = vals[np.isfinite(vals)]
            else:
                vals = vals[np.isfinite(vals)]
            if vals.size >= 3 and float(np.mean(np.abs(vals) <= 0.05)) >= 0.60:
                no_skill_day[d] = True
    no_skill_col = np.tile(no_skill_day, K) if D else np.zeros(C, dtype=bool)
    # ---- skill-v8：绝对技能综合分（不做桶内标准化/证据权重）----
    # 这是 v8 与 v5/v6/v7 的唯一分叉点：单格贡献直接在 0~100 的绝对技能尺
    # 上算，μ/σ/φ/ρ 都不再进入点估计。ρ 仍计算并发布，只作"这份证据有多稳"
    # 的描述，不参与打分——把测量精度和成绩混成一个乘数正是 v5-v7 的可解释性
    # 债务。聚合层的可靠性由分块 EB 收缩承担（见 _resolution_boards_blocks）。
    if (SCORE_SCHEME in SKILL_SCHEMES):
        active_t = np.isfinite(T)
        active_p = np.isfinite(P) & ~np.broadcast_to(no_skill_col[None, :], P.shape)
        got8 = _stats.composite_from_skill(
            T, P, alpha=float(SCORE_COMPOSITE_ALPHA),
            active_t=active_t, active_p=active_p)
        mats["rank_score"] = got8["rank_score"]
        mats["temp_contrib"] = got8["temp_contrib"]
        mats["precip_contrib"] = got8["precip_contrib"]
        mats["_single_dim"] = got8["single_dim"]
        mats["_rel_temp"] = rel_t_col
        mats["_rel_precip"] = rel_p_col
        mats["_rel_temp_raw"] = np.tile(icc_t_day, K) if D else np.ones(C)
        mats["_rel_precip_raw"] = np.tile(icc_p_day, K) if D else np.ones(C)
        mats["_rel_temp_agg"] = rel_t_col
        mats["_rel_precip_agg"] = rel_p_col
        mats["_n_blocks_temp"] = np.tile(k_t_day, K) if D else np.zeros(C)
        mats["_n_blocks_precip"] = np.tile(k_p_day, K) if D else np.zeros(C)
        # 证据权重是**列级**披露量（v7 同形）：该列至少一家有该维可评格即 1。
        mats["_evidence_w_temp"] = np.where(
            np.isfinite(T).any(axis=0), 1.0, 0.0)
        mats["_evidence_w_precip"] = np.where(
            (np.isfinite(P) & ~np.broadcast_to(no_skill_col[None, :], P.shape)).any(axis=0),
            1.0, 0.0)
        mats["_rel_temp_imputed"] = imp_t_col
        mats["_rel_precip_imputed"] = imp_p_col
        mats["_gate_temp"] = np.broadcast_to(active_t, T.shape)
        mats["_gate_precip"] = np.broadcast_to(active_p, T.shape)
        mats["_no_skill_bucket"] = no_skill_col
        mats["_phi"] = np.zeros_like(T)
        mats["_rho_composite"] = np.ones(C)
        return mats
    # ---- 证据门（v7 用聚合信度；v5/v6 用单格信度）----
    # gate_* 只作**披露**：v7 的实际打分权重是连续的 √ρ_K（no-skill 桶才硬置 0），
    # 因此不会在 0.20 附近出现"0.205 存活 / 0.155 清零"的悬崖。
    if SCORE_RELIABILITY_EXIT > 0 and SCORE_RELIABILITY_WEIGHTING:
        gate_t = rel_t_col >= float(SCORE_RELIABILITY_EXIT)
        gate_p = (rel_p_col >= float(SCORE_RELIABILITY_EXIT)) & ~no_skill_col
    else:
        gate_t = np.ones(C, dtype=bool)
        gate_p = ~no_skill_col
    if SCORE_RELIABILITY_WEIGHTING:
        rho_t = np.clip(rel_t_col, float(SCORE_RELIABILITY_MIN), 1.0)
        rho_p = np.clip(rel_p_col, float(SCORE_RELIABILITY_MIN), 1.0)
    else:
        rho_t = np.ones(C)
        rho_p = np.ones(C)
    if False:
        # 证据权重：w_d = √ρ_K,d。no-skill 桶的降水证据物理上为零 → w=0。
        w_t = (np.sqrt(np.clip(rel_t_col, 0.0, 1.0))
               if SCORE_RELIABILITY_WEIGHTING else np.ones(C))
        w_p = (np.sqrt(np.clip(rel_p_col, 0.0, 1.0))
               if SCORE_RELIABILITY_WEIGHTING else np.ones(C))
        w_p = np.where(no_skill_col, 0.0, w_p)
        gate_score_t, gate_score_p = w_t > 0, w_p > 0
        mode = "evidence"
    else:
        w_t = w_p = None
        gate_score_t, gate_score_p = gate_t, gate_p
        mode = "common_shrink"
    got = _stats.rank_from_scores(
        T, P, alpha=float(SCORE_COMPOSITE_ALPHA),
        rho_t=rho_t, rho_p=rho_p,
        gate_t=gate_score_t, gate_p=gate_score_p,
        min_models=int(SCORE_BUCKET_MIN_MODELS),
        prior_sd=(float(SCORE_COMPOSITE_SD_TEMP),
                  float(SCORE_COMPOSITE_SD_PRECIP)),
        prior_n=float(SCORE_BUCKET_SD_PRIOR_N),
        floor_frac=float(SCORE_BUCKET_SD_FLOOR_FRAC),
        winsor_k=float(SCORE_WINSOR_K), scale=float(SCORE_RANK_SCALE),
        weight_t=w_t, weight_p=w_p, mode=mode,
        # D4：只在 v6+ 且已装载冻结尺度时启用；否则逐位回到旧行为。
        frozen_scale=(_frozen_scale_for(T, track)
                      if ((SCORE_SCHEME in SKILL_SCHEMES) and SCORE_RANK_FROZEN_SCALE)
                      else None))
    mats["rank_score"] = got["rank_score"]
    mats["temp_contrib"] = got["temp_contrib"]
    mats["precip_contrib"] = got["precip_contrib"]
    mats["_single_dim"] = got["single_dim"]
    mats["_rel_temp"] = rho_t
    mats["_rel_precip"] = rho_p
    # `*_raw` 保持"未截断的 ICC(1)"语义（v6 及以前的页面字段不变）；
    # v7 额外发布聚合信度与证据权重，读者能复算每个桶的贡献打折比例。
    mats["_rel_temp_raw"] = np.tile(icc_t_day, K) if D else np.ones(C)
    mats["_rel_precip_raw"] = np.tile(icc_p_day, K) if D else np.ones(C)
    mats["_rel_temp_agg"] = rel_t_col
    mats["_rel_precip_agg"] = rel_p_col
    mats["_n_blocks_temp"] = np.tile(k_t_day, K) if D else np.zeros(C)
    mats["_n_blocks_precip"] = np.tile(k_p_day, K) if D else np.zeros(C)
    mats["_evidence_w_temp"] = (np.asarray(w_t, dtype=float).copy()
                                if w_t is not None else np.ones(C))
    mats["_evidence_w_precip"] = (np.asarray(w_p, dtype=float).copy()
                                  if w_p is not None else np.ones(C))
    # D4 录制出口：把**当前列**的 μ/σ/φ 逐列留在矩阵里，供
    # `_rank_scale_diagnostics` 汇总成 meta 字段，再由
    # scripts/freeze_rank_scale.py 固化成 eval.score_rank_frozen_scale。
    # 只披露、不回写：录制是**离线一次性**动作，生产路径绝不自我冻结。
    mats["_rank_mu_t"] = got["mu_t"][0] if got["mu_t"].ndim == 2 else got["mu_t"]
    mats["_rank_sd_t"] = got["sd_t"][0] if got["sd_t"].ndim == 2 else got["sd_t"]
    mats["_rank_mu_p"] = got["mu_p"][0] if got["mu_p"].ndim == 2 else got["mu_p"]
    mats["_rank_sd_p"] = got["sd_p"][0] if got["sd_p"].ndim == 2 else got["sd_p"]
    mats["_rank_phi"] = got["phi"][0] if got["phi"].ndim == 2 else got["phi"]
    mats["_rel_temp_imputed"] = imp_t_col
    mats["_rel_precip_imputed"] = imp_p_col
    mats["_gate_temp"] = np.broadcast_to(gate_t[None, :], T.shape)
    mats["_gate_precip"] = np.broadcast_to(gate_p[None, :], T.shape)
    mats["_no_skill_bucket"] = no_skill_col
    mats["_phi"] = got["phi"]
    mats["_rho_composite"] = got["rho_composite"]
    return mats


def _rank_diagnostics(mat: dict, K: int, days: int, track: str) -> dict:
    """逐（轨道 × 天桶）汇总 ρ / imputed / 证据门，供 meta 与页面披露。"""
    out: dict = {"track": track, "days": int(days), "buckets": []}
    if days <= 0 or K <= 0:
        return out
    rel_t = np.asarray(mat.get("_rel_temp_raw", np.full(days, np.nan)),
                       dtype=float)[:days]
    rel_p = np.asarray(mat.get("_rel_precip_raw", np.full(days, np.nan)),
                       dtype=float)[:days]
    agg_t = np.asarray(mat.get("_rel_temp_agg", rel_t), dtype=float)[:days]
    agg_p = np.asarray(mat.get("_rel_precip_agg", rel_p), dtype=float)[:days]
    imp_t = np.asarray(mat.get("_rel_temp_imputed", np.zeros(days, bool)),
                       dtype=bool)[:days]
    imp_p = np.asarray(mat.get("_rel_precip_imputed", np.zeros(days, bool)),
                       dtype=bool)[:days]
    _gt = np.asarray(mat.get("_gate_temp", np.ones((1, days))), dtype=bool)
    _gp = np.asarray(mat.get("_gate_precip", np.ones((1, days))), dtype=bool)
    if (SCORE_SCHEME in SKILL_SCHEMES) and _gt.ndim == 2:
        # v8 的门是**逐格**数据可得性（不是列级信度门）：逐天桶披露取
        # "该天桶的任一 7 天块里至少一家有该维可评格"。取第 0 行/第 0 块
        # 会把第一个源或第一个块的无数据误报成整天桶退出。
        K_eff = max(1, _gt.shape[1] // max(days, 1))
        gate_t = _gt.any(axis=0).reshape(K_eff, days).any(axis=0)
        gate_p = _gp.any(axis=0).reshape(K_eff, days).any(axis=0)
    else:
        gate_t = _gt[0, :days]
        gate_p = _gp[0, :days]
    no_skill = np.asarray(mat.get("_no_skill_bucket", np.zeros(days, bool)),
                          dtype=bool)[:days]
    w_t = np.asarray(mat.get("_evidence_w_temp", np.ones(days)),
                     dtype=float)[:days]
    w_p = np.asarray(mat.get("_evidence_w_precip", np.ones(days)),
                     dtype=float)[:days]
    nb_t = np.asarray(mat.get("_n_blocks_temp", np.full(days, float(K))),
                      dtype=float)[:days]
    nb_p = np.asarray(mat.get("_n_blocks_precip", np.full(days, float(K))),
                      dtype=float)[:days]
    single = np.asarray(mat.get("_single_dim", np.zeros((1, days))), dtype=bool)
    rank = np.asarray(mat.get("rank_score", np.full((1, days), np.nan)),
                      dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        col_sd = np.nanstd(rank, axis=0)
    sd_med = (float(np.nanmedian(col_sd)) if np.isfinite(col_sd).any() else None)
    for d in range(days):
        out["buckets"].append({
            "day": d + 1,
            # rho_* 是**当期打分实际使用的信度**（v7=ICC(K)，v5/v6=ICC(1)）；
            # icc1 与 aggregate 都并列发布，读者不必猜是哪一种。
            "rho_temp": (None if not np.isfinite(agg_t[d])
                         else round(float(agg_t[d]), 4)),
            "rho_precip": (None if not np.isfinite(agg_p[d])
                           else round(float(agg_p[d]), 4)),
            "rho_temp_icc1": (None if not np.isfinite(rel_t[d])
                              else round(float(rel_t[d]), 4)),
            "rho_precip_icc1": (None if not np.isfinite(rel_p[d])
                                else round(float(rel_p[d]), 4)),
            "rho_temp_aggregate": (None if not np.isfinite(agg_t[d])
                                   else round(float(agg_t[d]), 4)),
            "rho_precip_aggregate": (None if not np.isfinite(agg_p[d])
                                     else round(float(agg_p[d]), 4)),
            "n_blocks_temp": (None if not np.isfinite(nb_t[d])
                              else int(round(float(nb_t[d])))),
            "n_blocks_precip": (None if not np.isfinite(nb_p[d])
                                else int(round(float(nb_p[d])))),
            "evidence_weight_temp": (None if not np.isfinite(w_t[d])
                                     else round(float(w_t[d]), 4)),
            "evidence_weight_precip": (None if not np.isfinite(w_p[d])
                                       else round(float(w_p[d]), 4)),
            "imputed_temp": bool(imp_t[d]),
            "imputed_precip": bool(imp_p[d]),
            "gate_temp": bool(gate_t[d]),
            "gate_precip": bool(gate_p[d]),
            "no_skill_precip": bool(no_skill[d]),
        })
    # D4 录制出口：逐**列**（块 × 天桶）的 μ/σ/φ。列数 = K × days，与
    # `rank_from_scores` 的输入列轴一一对应；`scripts/freeze_rank_scale.py`
    # 用它固化 `eval.score_rank_frozen_scale`。缺列时给 None（不伪造）。
    _scale_keys = ("_rank_mu_t", "_rank_sd_t", "_rank_mu_p", "_rank_sd_p",
                   "_rank_phi")
    if all(k in mat for k in _scale_keys):
        out["column_scale"] = {
            k.replace("_rank_", ""): [
                (None if not np.isfinite(float(x)) else round(float(x), 6))
                for x in np.asarray(mat[k], dtype=float).reshape(-1)]
            for k in _scale_keys}
    out["gate_counts"] = {
        "temp_exit": int((~gate_t).sum()),
        "precip_exit": int((~gate_p).sum()),
        "precip_no_skill": int(no_skill.sum()),
        "single_dim_cols": int(single.sum()),
        "gate_basis": ("data_availability_absolute" if (SCORE_SCHEME in SKILL_SCHEMES) else
                       ("aggregate_icc_k" if False else "icc1")),
        "weighted": bool(False) and bool(SCORE_RELIABILITY_WEIGHTING),
    }
    out["bucket_sd_R"] = None if sd_med is None else round(sd_med, 3)
    finite_t = rel_t[np.isfinite(rel_t)]
    out["reliability_floor_rate"] = (
        round(float(np.mean(finite_t <= float(SCORE_RELIABILITY_MIN) + 1e-9)), 3)
        if finite_t.size else None)
    return out


def _board_gate_info(models: list[str], panel: dict, blocks: list[dict],
                     gate_limits: dict,
                     track_present: dict | None = None) -> dict[str, dict[str, dict]]:
    """按方案 A 的门槛给出每张榜的入围状态与具体缺口文案。

    hourly / daily 各看自己的轨道；all 要求两条轨道都达标（分块模型的总榜
    同样不允许"单轨分冒充综合分"）。门槛在**单个有效块**内考核，但总样本
    还须达到 need_days（7 天）——块内 5 天 + 另一块 2 天也算攒满 7 天。
    """
    need = gate_limits
    stats = panel["stats"]
    # 结构性缺席 vs 证据不足：如果整个面板在某条轨道上**一个格子都没有**
    # （典型：夹具只有逐小时产品、窗口太短还没聚合出按天样本），总榜不该
    # 要求那条轨道——这与旧赛段门槛"整段无列即不要求"是同一条纪律。
    has_track = track_present or {
        "hourly": any(int(st["cells_h"][m]) > 0 for st in stats.values() for m in models),
        "daily": any(int(st["cells_d"][m]) > 0 for st in stats.values() for m in models),
    }
    out = {"hourly": {}, "daily": {}, "all": {}}
    for m in models:
        hist = {"hourly": [], "daily": []}
        totals = {"hourly": 0, "daily": 0}
        for b in blocks:
            st = stats[b["key"]]
            for track, cells_key, ev_key, ev_need in (
                    ("hourly", "cells_h", "rain_events_h", need["need_events"]),
                    ("daily", "cells_d", "rain_days_d", need["need_rain_days"])):
                days = int(st["days_h"][m] if track == "hourly" else st["days_d"][m])
                cells = int(st[cells_key][m])
                ev = int(st[ev_key][m])
                totals[track] += days
                hist[track].append({
                    "block": b, "days": days, "cells": cells, "events": ev,
                    "valid": (days >= need["need_block_days"]
                              and ev >= ev_need and cells >= need["need_cells"]),
                })
        for track in hist:
            hist[track].sort(key=lambda x: (x["days"], x["cells"], x["events"]),
                             reverse=True)
        valid = {t: next((x for x in hist[t] if x["valid"]), None) for t in hist}
        diag = {t: (hist[t][0] if hist[t] else None) for t in hist}
        q = {t: bool(totals[t] >= need["need_days"] and valid[t] is not None)
             for t in hist}

        def _note(track: str) -> tuple[bool, str, str]:
            if diag[track] is None or diag[track]["days"] == 0:
                return False, "样本积累中", "样本积累中"
            d = diag[track]
            if totals[track] < need["need_days"]:
                return (False, f"样本积累中（{totals[track]}/{need['need_days']} 天）",
                        f"样本积累中（{totals[track]}/{need['need_days']} 天）")
            if valid[track] is not None:
                return False, "样本积累中", "样本积累中"
            if d["days"] < need["need_block_days"]:
                return (False,
                        f"样本积累中（最长块 {d['days']}/{need['need_block_days']} 天）",
                        f"样本积累中（{d['days']}/{need['need_block_days']} 天）")
            if track == "hourly":
                if d["events"] < need["need_events"]:
                    return (True,
                            f"降水证据不足（块内 {d['events']}/{need['need_events']} "
                            "个 ≥1mm/h 事件）",
                            f"降水证据不足（{d['events']}/{need['need_events']}）")
            elif d["events"] < need["need_rain_days"]:
                return (True,
                        f"降水证据不足（块内 {d['events']}/{need['need_rain_days']} "
                        "个 ≥1mm 雨日）",
                        f"降水证据不足（{d['events']}/{need['need_rain_days']}）")
            return (False,
                    f"入设计格子不足（块内 {d['cells']}/{need['need_cells']} 格）",
                    f"入设计格子不足（{d['cells']}/{need['need_cells']}）")

        nh, h_note, h_short = _note("hourly")
        nd, d_note, d_short = _note("daily")
        out["hourly"][m] = {
            "qualified": q["hourly"], "days": totals["hourly"],
            "best_days": (diag["hourly"] or {}).get("days", 0),
            "best_cells": (diag["hourly"] or {}).get("cells", 0),
            "best_events": (diag["hourly"] or {}).get("events", 0),
            "valid_block": (valid["hourly"] or {}).get("block", {}).get("start"),
            "rain_short": nh, "note": h_note, "short": h_short, **need,
        }
        out["daily"][m] = {
            "qualified": q["daily"], "days": totals["daily"],
            "best_days": (diag["daily"] or {}).get("days", 0),
            "best_cells": (diag["daily"] or {}).get("cells", 0),
            "best_events": (diag["daily"] or {}).get("events", 0),
            "valid_block": (valid["daily"] or {}).get("block", {}).get("start"),
            "rain_short": nd, "note": d_note, "short": d_short, **need,
        }
        # 总榜：两条**有数据**的轨道都要有正式资格；缺口文案把两条轨道都说清楚
        qual_tracks = [t for t in ("hourly", "daily")
                       if has_track[t]]
        qa = all(q[t] for t in qual_tracks) if qual_tracks else False
        notes = []
        if has_track["hourly"] and not q["hourly"]:
            notes.append("小时轨 " + h_short)
        if has_track["daily"] and not q["daily"]:
            notes.append("日轨 " + d_short)
        track_days = [totals[t] for t in qual_tracks] or [0]
        track_best = [(diag[t] or {}).get("days", 0) for t in qual_tracks] or [0]
        track_cells = [(diag[t] or {}).get("cells", 0) for t in qual_tracks] or [0]
        out["all"][m] = {
            "qualified": qa, "days": min(track_days),
            "best_days": min(track_best),
            "best_cells": min(track_cells),
            "best_events": (diag["hourly"] or {}).get("events", 0),
            "valid_block": ((valid["hourly"] or {}).get("block", {}).get("start")
                            if all(valid[t] is not None for t in qual_tracks)
                            else None),
            "rain_short": (nh if has_track["hourly"] else False) or (
                nd if has_track["daily"] else False),
            "note": "；".join(notes) if notes else (h_note if has_track["hourly"]
                                                    else d_note),
            "short": "；".join(notes) if notes else (h_short if has_track["hourly"]
                                                     else d_short),
            **need,
        }
    return out


def _block_col_bounds(name: str, days_h: int, days_d: int) -> list[tuple[int, int]]:
    """每张榜的列布局：[(块起点, 该块列数)]（块优先）。

    all 的列布局是 [hourly 块0..K-1 | daily 块0..K-1]，每块 H / D 列。
    """
    if name == "hourly":
        return [(0, days_h)]
    if name == "daily":
        return [(0, days_d)]
    return [(0, days_h), (days_d, days_d)]


def _board_block_cols(name: str, K: int, H: int, D: int) -> list[np.ndarray]:
    """bootstrap 的整块重采样列组：同一块的各轨道列必须一起进/一起出。"""
    cols = []
    for k in range(K):
        if name == "hourly":
            cols.append(np.arange(k * H, (k + 1) * H))
        elif name == "daily":
            cols.append(np.arange(k * D, (k + 1) * D))
        else:
            cols.append(np.concatenate([np.arange(k * H, (k + 1) * H),
                                        np.arange(K * H + k * D,
                                                  K * H + (k + 1) * D)]))
    return cols


def _board_block_ids(name: str, K: int, H: int, D: int) -> np.ndarray:
    if name == "hourly":
        return np.repeat(np.arange(K), H)
    if name == "daily":
        return np.repeat(np.arange(K), D)
    return np.concatenate([np.repeat(np.arange(K), H), np.repeat(np.arange(K), D)])


def _panel_track_tensor_skill(models, panel, blocks, track, parts, days):
    """skill-v3/v4/v5 的权重敏感性张量：列 = 技能变量 s（不是 slope-v2 子分）。

    与 `_panel_track_tensor` 同一列布局；日温度仍按 max/min 两半各自求 s 再平均，
    与 `daily_temp_score` 同源。**维度证据门与点估计同源**（2026-11，发现 16）：
    温度至少一个误差/命中项存活；降水要求 ETS 存活且（v5）证据族完整。
    旧实现只在点估计里做门控，敏感性路径会把"只剩 ETS"的半证据重归一成
    100% 权重，于是敏感性与榜面回答的不是同一个估计量。
    """
    K = len(blocks)
    T = np.full((len(models), K * days, len(parts)), np.nan)
    is_temp = parts is TEMP_SKILL_PARTS
    keys = [k for k, *_r in parts]
    for ki, b in enumerate(blocks):
        cells = (panel["cells"].get(b["key"]) or {}).get(track) or {}
        for mi, m in enumerate(models):
            by_b = cells.get(m) or {}
            for d in range(1, days + 1):
                cell = by_b.get(str(d))
                if not cell:
                    continue
                col = ki * days + d - 1
                if is_temp and track == "daily":
                    halves = cell.get("t") or {}
                    for pi, (key, *_r) in enumerate(parts):
                        vs = []
                        for half in ("max", "min"):
                            s = _skill_value(key, halves.get(half) or {})
                            if s is not None:
                                vs.append(s)
                        if vs:
                            T[mi, col, pi] = sum(vs) / len(vs)
                else:
                    md = (cell.get("t") if is_temp else cell.get("p")) or {}
                    for pi, (key, *_r) in enumerate(parts):
                        s = _skill_value(key, md)
                        if s is not None:
                            T[mi, col, pi] = s
                alive = {k: (0.0 if np.isfinite(T[mi, col, pi]) else None)
                         for pi, k in enumerate(keys)}
                if is_temp:
                    if not any(alive.get(k) is not None
                               for k in ("rmse", "mae", "acc1", "acc2")):
                        T[mi, col, :] = np.nan
                else:
                    if alive.get("ets") is None:
                        T[mi, col, :] = np.nan
                    elif (SCORE_SCHEME in SKILL_SCHEMES) and not _precip_evidence_family_ok(
                            parts, alive, families=PRECIP_SKILL_FAMILIES):
                        T[mi, col, :] = np.nan
    return T


def _panel_track_tensor(models, panel, blocks, track, parts, days):
    """分块网格 → (m, 块×天桶, 子分) 张量（权重敏感性用，与总榜同列布局）。"""
    K = len(blocks)
    T = np.full((len(models), K * days, len(parts)), np.nan)
    for ki, b in enumerate(blocks):
        cells = (panel["cells"].get(b["key"]) or {}).get(track) or {}
        for mi, m in enumerate(models):
            by_b = cells.get(m) or {}
            for d in range(1, days + 1):
                cell = by_b.get(str(d))
                if not cell:
                    continue
                if parts is TEMP_SCORE_PARTS and track == "daily":
                    halves = cell.get("t") or {}
                    for pi, (key, _w, _l, _mp, fn) in enumerate(parts):
                        vs = []
                        for half in ("max", "min"):
                            v = (halves.get(half) or {}).get(key)
                            if v is not None:
                                vs.append(_clamp100(fn(v)))
                        if vs:
                            T[mi, ki * days + d - 1, pi] = sum(vs) / len(vs)
                else:
                    md = (cell.get("t") if parts is TEMP_SCORE_PARTS
                          else cell.get("p")) or {}
                    for pi, (key, _w, _l, _mp, fn) in enumerate(parts):
                        v = md.get(key)
                        if v is not None:
                            T[mi, ki * days + d - 1, pi] = _clamp100(fn(v))
    return T


def _lead_weight_for_day(day: int) -> float:
    """提前第 day 天的显式业务权重 w_b（config score_lead_weights）。"""
    for lo, hi, w in SCORE_LEAD_WEIGHTS:
        if lo <= day <= hi:
            return float(w)
    return 1.0


def _lead_weight_columns(name: str, K: int, H: int, D: int) -> np.ndarray:
    """某张榜的列布局 → 每列的 lead 权重（块优先：块内按天桶升序）。"""
    if name == "hourly":
        day_of = [(c % H) + 1 for c in range(K * H)]
        return np.array([_lead_weight_for_day(d) for d in day_of], dtype=float)
    if name == "daily":
        day_of = [(c % D) + 1 for c in range(K * D)]
        return np.array([_lead_weight_for_day(d) for d in day_of], dtype=float)
    hw = [_lead_weight_for_day((c % H) + 1) for c in range(K * H)]
    dw = [_lead_weight_for_day((c % D) + 1) for c in range(K * D)]
    return np.array(hw + dw, dtype=float)


def _lead_weight_shares(W, S: np.ndarray, name: str,
                        K: int, H: int, D: int) -> dict:
    """各 lead 段的**实际合成权重占比**（√n_eff × w_lead 归一，发现 10）。

    名义 w_b（如 16d=0.2）不是实际话语权：格子权重还乘了 √n_eff，长时效样本
    薄，实际占比会再降一次（旧口径实测 16d 只有 1d 的 0.138）。这里按轨道
    分别归一，页面披露"名义 vs 实际"，读者不必自己猜。
    """
    valid = np.isfinite(S)
    if W is None:
        W = valid.astype(float)
    W = np.where(valid, np.asarray(W, dtype=float), 0.0)
    groups = [(lo, hi, float(w)) for lo, hi, w in SCORE_LEAD_WEIGHTS]
    out: dict[str, dict] = {}
    for track, start, n in (("hourly", 0, K * H), ("daily", K * H, K * D)):
        if name not in (track, "all"):
            continue
        block = W[:, start:start + n]
        total = float(block.sum())
        if total <= 0:
            continue
        # 该轨道的列下标 → lead 天（块优先布局）
        days = np.array([(c % (H if track == "hourly" else D)) + 1
                         for c in range(n)])
        rows = []
        for lo, hi, nominal in groups:
            sel = (days >= lo) & (days <= hi)
            got = float(block[:, sel].sum()) / total
            rows.append({"from_day": lo, "to_day": hi,
                         "nominal_weight": nominal,
                         "realized_weight_share": round(got, 4)})
        out[track] = {"rows": rows,
                      "note": "实际占比 = Σ(√n_eff × w_lead/typ(√n_eff)) / 该轨道"
                              "总权重，已按正式榜格子掩膜归一；w_lead 是相对偏好"}
    return out


def _apply_lead_weights(W, S: np.ndarray, name: str, K: int, H: int, D: int):
    """把 lead 业务偏好乘进格子权重（B6：相对于该段的典型 √n_eff）。

    旧口径直接乘 w_b，于是"长时效样本少"被 √n_eff 与 w_b **罚两次**：
    名义 8–16d 权重 0.4/0.2，实际份额只有 0.4%（页面自曝）。这里把每个天桶
    的 w_b 除以该段 √n_eff 的典型值（列中位数），使 w_b 表达的是**相对偏好**
    而不是绝对缩放；实际份额因此接近名义，且不再随覆盖长度二次衰减。
    """
    if SCORE_SCHEME not in SKILL_SCHEMES:
        return W
    lw = _lead_weight_columns(name, K, H, D)[None, :]
    V = np.isfinite(S)
    if W is None:
        base = np.where(V, 1.0, 0.0)
    else:
        base = np.asarray(W, dtype=float)
    with np.errstate(invalid="ignore"):
        typ = np.nanmedian(np.where(V, base, np.nan), axis=0)
    typ = np.where(np.isfinite(typ) & (typ > 0), typ, 1.0)
    return base * (lw / typ[None, :])


def _lead_hours_profile(hourly: list[dict], days: int,
                        pt: "PairTable | None" = None) -> dict:
    """每个"提前 N 天"桶里**真实 lead 小时**的分布（P10/P50/P90）。

    日历天分桶是粗粒度的：同一"提前 3 天"桶里，实际提前量可能从 48h 到 71h。
    页面上的"提前 N 天"因此不是一个精确的时效刻度。这里把每个桶的真实小时
    分布发布出来，读者能判断"第 3 天"到底是 60h 还是 70h（发现 13 的缓解披露）。

    实现（2026-12 性能轮）：旧版对每个桶 `sorted(全部 lead)`，在 430 万条记录
    上是 O(n log n) 的纯 Python 排序，而 lead 是范围有限的整数（≤ 384）。改用
    计数排序：`np.bincount` 出频数、前缀和定位分位下标。分位定义不变
    （`vals[int(q × (n−1))]`，取值 = 升序序列的第 i 个），故结果逐位相同。
    """
    if pt is not None and pt.h_lead is not None and pt.h_lead.size:
        lead = pt.h_lead
        bucket = pt.h_bucket
        out: dict[str, dict] = {}
        max_lead = int(lead.max()) + 1 if lead.size else 1
        for b in range(1, days + 1):
            v = lead[bucket == b]
            if v.size == 0:
                continue
            counts = np.bincount(v, minlength=max_lead)
            cum = np.cumsum(counts)
            n = int(v.size)
            vals = []
            for q in (0.10, 0.50, 0.90):
                i = int(q * (n - 1))
                vals.append(int(np.searchsorted(cum, i + 1, side="left")))
            out[f"{b}d"] = {"n": n, "p10_h": vals[0], "p50_h": vals[1],
                            "p90_h": vals[2]}
        return out
    by_day: dict[int, list[int]] = defaultdict(list)
    for r in hourly:
        b = int(r.get("bucket") or 0)
        lead = r.get("lead")
        if 1 <= b <= days and isinstance(lead, (int, float)):
            by_day[b].append(int(lead))
    out = {}
    for b in range(1, days + 1):
        vals = sorted(by_day.get(b) or [])
        if not vals:
            continue
        p10 = vals[int(0.10 * (len(vals) - 1))]
        p50 = vals[int(0.50 * (len(vals) - 1))]
        p90 = vals[int(0.90 * (len(vals) - 1))]
        out[f"{b}d"] = {"n": len(vals), "p10_h": p10, "p50_h": p50,
                        "p90_h": p90}
    return out


def _lead_weight_columns_from(groups, name: str,
                              K: int, H: int, D: int) -> np.ndarray:
    """给定 lead 权重分组 (lo, hi, w) → 每列权重（与 _lead_weight_columns 同布局）。"""
    def w_of(day: int) -> float:
        for lo, hi, w in groups:
            if lo <= day <= hi:
                return float(w)
        return 1.0
    if name == "hourly":
        return np.array([w_of((c % H) + 1) for c in range(K * H)], dtype=float)
    if name == "daily":
        return np.array([w_of((c % D) + 1) for c in range(K * D)], dtype=float)
    hw = [w_of((c % H) + 1) for c in range(K * H)]
    dw = [w_of((c % D) + 1) for c in range(K * D)]
    return np.array(hw + dw, dtype=float)


def _lead_weight_sensitivity(models, S: np.ndarray, W_base, *,
                             row_keep, col_keep, ridge,
                             K: int, H: int, D: int) -> list[dict]:
    """lead 权重方案的敏感性：当前 / 等权 / 只到 7d 三组（发现 10）。

    回答"把长时效话语权改成等权、或干脆只评前 7 天，冠军会不会换"。
    三组都走**同一张设计、同一批列、同一个 rank_score 矩阵**，只改格子权重，
    与点估计同尺（否则答的是另一个估计量）。
    """
    schemes = {
        "当前（名义 1.0/0.7/0.4/0.2）": tuple(SCORE_LEAD_WEIGHTS),
        "lead 等权": tuple((lo, hi, 1.0) for lo, hi, _w in SCORE_LEAD_WEIGHTS),
        "只到 7 天（8d+ 权重 0）": tuple(
            (lo, hi, (1.0 if hi <= 7 else 0.0))
            for lo, hi, _w in SCORE_LEAD_WEIGHTS),
    }
    out: list[dict] = []
    V = np.isfinite(S) & np.asarray(row_keep, dtype=bool)[:, None] \
        & np.asarray(col_keep, dtype=bool)[None, :]
    base = (np.where(V, np.asarray(W_base, dtype=float), 0.0)
            if W_base is not None else np.where(V, 1.0, 0.0))
    for label, groups in schemes.items():
        lw = _lead_weight_columns_from(groups, "all", K, H, D)[None, :]
        with np.errstate(invalid="ignore"):
            typ = np.nanmedian(np.where(V, base, np.nan), axis=0)
        typ = np.where(np.isfinite(typ) & (typ > 0), typ, 1.0)
        W = base * (lw / typ[None, :])
        adj = _stats.difficulty_adjusted(
            S[None, ...], np.asarray(row_keep, dtype=bool),
            np.asarray(col_keep, dtype=bool), weights=W[None, ...],
            ridge=ridge, valid=V[None, ...])[0]
        finite = np.isfinite(adj)
        champ = models[int(np.where(finite, adj, -np.inf).argmax())] \
            if finite.any() else None
        out.append({"scheme": label, "champion": champ,
                    "n_ranked": int(finite.sum())})
    return out


def _clip100(v: float | None) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return round(max(0.0, min(100.0, float(v))), 2)


def _overlay_v13_rows(rows: list[dict], scores: dict[str, dict]) -> None:
    """把 skill-v13 的**单榜** `Q` 覆盖到既有榜行。

    v13 只有一个排序键：`score = Q`（经验贝叶斯收缩后的技能分）。
      * `Q`   ：`50 + 50·clip(ΣW·SS/ΣW)`，`50` = 打平参照链，`100` = 完美；
      * `q_cond`：未收缩的实测分（诊断用，页面可并列展示）；
      * `q_lb` ：**实用下界**——覆盖不足按"打平参照"折算，只减不增；
      * `coverage` / `n_blocks` / `ci90` / `top1_pct` 只作披露列。
    `temp_score` / `precip_score` 是两维的分项分（同尺 0–100），
    `precip_occurrence_skill` / `precip_amount_skill` 是降水维的两个子支。
    """
    for r in rows:
        s = scores.get(r.get("model"))
        if not s:
            continue
        score = s.get("score")
        r["score"] = score
        r["score_raw"] = s.get("score_raw")
        r["q_cond"] = s.get("q_cond")
        r["q_lb"] = s.get("q_lb")
        r["q_shrunk"] = s.get("q_shrunk")
        r["score_shrunk"] = s.get("score_shrunk")
        r["p_adj_vs_top"] = s.get("p_adj_vs_top")
        r["dimension_y_temp"] = s.get("dimension_y_temp")
        r["dimension_y_precip"] = s.get("dimension_y_precip")
        # v14：service_score 是覆盖折扣后的服务效用；q_lb 是 90% 置信下界。
        # 两者语义不同，不能再用 q_lb 覆盖 service_score。
        r["service_score"] = (s.get("service_score")
                              if s.get("service_score") is not None
                              else s.get("q_lb"))
        r["temp_score"] = s.get("temp_score")
        r["precip_score"] = s.get("precip_score")
        r["temp_skill"] = s.get("temp_skill")
        r["precip_skill"] = s.get("precip_skill")
        r["temp_score_raw"] = s.get("temp_score_raw")
        r["precip_score_raw"] = s.get("precip_score_raw")
        r["precip_occurrence_skill"] = s.get("precip_occurrence_skill")
        r["precip_amount_skill"] = s.get("precip_amount_skill")
        r["coverage"] = s.get("coverage")
        r["coverage_temp"] = s.get("coverage_temp")
        r["coverage_precip"] = s.get("coverage_precip")
        r["u_cond"] = s.get("u_cond")
        r["u_cond_temp"] = s.get("u_cond_temp")
        r["u_cond_precip"] = s.get("u_cond_precip")
        r["gap_to_perfect"] = s.get("gap_to_perfect")
        r["tier"] = s.get("tier")
        r["l_star"] = s.get("l_star")
        r["ci90"] = s.get("ci90")
        r["champion_pct"] = s.get("champion_pct")
        r["top1_pct"] = s.get("top1_pct")
        r["top5_pct"] = s.get("top5_pct")
        r["top10_pct"] = s.get("top10_pct")
        r["rank_lo"] = s.get("rank_lo")
        r["rank_hi"] = s.get("rank_hi")
        r["sig_vs_top"] = s.get("sig_vs_top")
        r["p_vs_top"] = s.get("p_vs_top")
        r["afs"] = score          # 兼容旧字段名；v13 中它就是综合分
        r["skill_score"] = s.get("skill_score")
        r["n_blocks"] = s.get("n_blocks")
        r["tenure_blocks"] = s.get("tenure_blocks")
        r["first_block"] = s.get("first_block")
        r["horizon_days"] = s.get("horizon_days")
        r["lead_days"] = s.get("horizon_days")
        r["lead_temp_days"] = s.get("horizon_days")
        r["lead_rain_days"] = s.get("horizon_days")
        r["n_temp_targets"] = s.get("n_temp_targets")
        r["n_precip_targets"] = s.get("n_precip_targets")
        r["temp_ref_rmse"] = s.get("temp_ref_rmse")
        r["temp_persist_rmse"] = s.get("temp_persist_rmse")
        r["shrink"] = s.get("shrink")
        r["risk_flags"] = s.get("risk_flags")
        r["qualified"] = bool(s.get("qualified")) and score is not None
        r["evidence_note"] = s.get("evidence_note")
        r["evidence_short"] = "合格" if r["qualified"] else "观察中"
        r["rain_evidence_short"] = False
        r["composite_basis"] = (
            "both" if (s.get("temp_score") is not None
                       and s.get("precip_score") is not None) else
            "temp_only" if s.get("temp_score") is not None else
            "precip_only" if s.get("precip_score") is not None else "none")
        r["temp_basis"] = ("measured" if s.get("temp_score") is not None
                           else "no_evidence")
        r["precip_basis"] = ("measured" if s.get("precip_score") is not None
                             else "no_evidence")


def _overlay_v15_rows(rows: list[dict], scores: dict[str, dict]) -> None:
    """把 skill-v15 的**单一综合分**覆盖到既有榜行（一榜一分）。

    行里只保留一个排序键 ``score``；service_score / 收缩分 / 下界分 / 条件分等
    历史多分数语义全部移除，避免读者在一个单元格上读到 3 个"综合分"。
    """
    drop = (
        "service_score", "q_lb", "q_shrunk", "score_shrunk", "q_cond",
        "q_prior", "shrink", "u_cond", "u_cond_temp", "u_cond_precip",
        "afs", "score_raw", "skill_score", "temp_score_raw",
        "precip_score_raw", "dimension_y_temp", "dimension_y_precip",
        "temp_persist_rmse", "temp_skill_store_ratio",
    )
    for r in rows:
        s = scores.get(r.get("model"))
        if not s:
            continue
        for k, v in s.items():
            if k == "pairwise":
                r["pairwise"] = v
            else:
                r[k] = v
        for k in drop:
            r.pop(k, None)
        r["lead_days"] = s.get("horizon_days")
        r["lead_temp_days"] = s.get("horizon_days")
        r["lead_rain_days"] = s.get("horizon_days")
        r["evidence_short"] = s.get("evidence_short")
        r["rain_evidence_short"] = bool(
            s.get("qualified") is False and s.get("precip_basis") == "no_evidence")


def _overlay_v16_rows(rows: list[dict], scores: dict[str, dict]) -> None:
    """把 skill-v16 内核分数覆盖到榜行（保留全部诊断列，仅一个排序键 score）。

    行内 ``score/temp_score/precip_score/ci90/rk/tier/qualified`` 全部来自
    ``score_v16.score_panel`` 的同一内核输出；覆盖不足/样本积累中的行保留真实分数
    但 ``qualified=False``、``rk=None``。不得在此之后再调 ``display_*`` 或重编 ``rk``。
    """
    drop = (
        "service_score", "q_lb", "q_shrunk", "score_shrunk", "q_cond",
        "q_prior", "shrink", "u_cond", "u_cond_temp", "u_cond_precip",
        "afs", "score_raw", "skill_score", "temp_score_raw",
        "precip_score_raw", "dimension_y_temp", "dimension_y_precip",
        "temp_persist_rmse", "temp_skill_store_ratio",
    )
    for r in rows:
        s = scores.get(r.get("model"))
        if not s:
            continue
        for k, v in s.items():
            r[k] = v
        for k in drop:
            r.pop(k, None)
        r["lead_days"] = s.get("horizon_days")
        r["lead_temp_days"] = s.get("lead_temp_days", s.get("horizon_days"))
        r["lead_rain_days"] = s.get("lead_rain_days", s.get("horizon_days"))
        r["rain_evidence_short"] = False


def _overlay_v9_rows(rows: list[dict], scores: dict[str, dict],
                     min_coverage: float = 0.10,
                     min_events: int = 30) -> None:
    """把 skill-v9 的发布分覆盖到既有榜行（行骨架/诊断列沿用 v8 路径）。

    v9 的分数来自 `score_v9` 的 **loss 先累加后作比**，不是 `_build_board_rows`
    里的双向劈分/EB 结果。这里只改“发布分及其分解”，不碰其余诊断列，确保
    页面上的每一个数字都能从 v9 的 SS/损失比复算。
    """
    for r in rows:
        s = scores.get(r.get("model"))
        if not s:
            continue
        c = s.get("score_raw")
        t = s.get("temp_score_raw")
        p = s.get("precip_score_raw")
        qualified = bool(s.get("qualified")) and s.get("score") is not None
        r["score"] = (_clip100(c) if qualified else None)
        r["score_raw"] = c
        r["temp_score"] = _clip100(t)
        r["precip_score"] = _clip100(p)
        r["temp_skill"] = _clip100(t)
        r["precip_skill"] = _clip100(p)
        r["temp_score_raw"] = t
        r["precip_score_raw"] = p
        r["ss_t"] = s.get("ss_t")
        r["ss_p"] = s.get("ss_p")
        r["loss_ratio_t"] = s.get("loss_ratio_t")
        r["loss_ratio_p"] = s.get("loss_ratio_p")
        r["loss_ratio_occ"] = s.get("loss_ratio_occ")
        r["loss_ratio_amt"] = s.get("loss_ratio_amt")
        r["in_range_score"] = _clip100(s.get("in_range_score"))
        r["in_range_temp_score"] = _clip100(s.get("in_range_temp_score"))
        r["in_range_precip_score"] = _clip100(s.get("in_range_precip_score"))
        r["coverage"] = s.get("coverage")
        r["coverage_temp"] = s.get("coverage_temp")
        r["coverage_precip"] = s.get("coverage_precip")
        r["v9_events"] = s.get("events")
        r["gap_to_perfect"] = s.get("gap_to_perfect")
        r["qualified"] = qualified
        r["composite_basis"] = s.get("basis")
        r["temp_basis"] = ("measured" if t is not None else "no_evidence")
        r["precip_basis"] = ("measured" if p is not None else "no_evidence")
        r["temp_evidence_share"] = s.get("coverage_temp")
        r["precip_evidence_share"] = s.get("coverage_precip")
        ci = s.get("ci90")
        r["ci90"] = ([_clip100(ci[0]), _clip100(ci[1])]
                     if ci and ci[0] is not None and ci[1] is not None else None)
        r["champion_pct"] = s.get("champion_pct")
        r["sig_vs_top"] = (s.get("sig_vs_top") if qualified else None)
        r["sig_vs_top_raw"] = (s.get("sig_vs_top_raw") if qualified else None)
        r["p_vs_top"] = (s.get("p_vs_top") if qualified else None)
        r["bootstrap_center_delta"] = (s.get("bootstrap_center_delta")
                                       if qualified else None)
        r["ci_width"] = (round(max(0.0, r["ci90"][1] - r["ci90"][0]), 2)
                         if r["ci90"] else None)
        if qualified:
            r["evidence_note"] = "合格"
            r["evidence_short"] = "合格"
            r["rain_evidence_short"] = False
            r["cells_short"] = False
        else:
            basis = str(s.get("basis") or "none")
            cov = float(s.get("coverage") or 0.0)
            events = float(s.get("events") or 0.0)
            if basis != "both":
                note = ("综合分需要温度与降水两维证据"
                        if basis == "none" else
                        "只有单维证据，不产生综合名次")
            elif cov < min_coverage:
                note = f"覆盖不足（{cov:.0%} < {min_coverage:.0%}）"
            elif events < min_events:
                note = f"降水事件证据不足（{events:.0f} < {min_events}）"
            else:
                note = "样本积累中"
            r["evidence_note"] = note
            r["evidence_short"] = note
            r["rain_evidence_short"] = bool(events < min_events)
            r["cells_short"] = bool(cov < min_coverage)
        # 原始 v9 诊断（JSON 导出与页面浮层可直接读取，不参与二次计算）
        r["v9"] = {
            "ss_t": s.get("ss_t"), "ss_p": s.get("ss_p"),
            "loss_ratio_t": s.get("loss_ratio_t"),
            "loss_ratio_p": s.get("loss_ratio_p"),
            "loss_ratio_occ": s.get("loss_ratio_occ"),
            "loss_ratio_amt": s.get("loss_ratio_amt"),
            "loss_ratio_occ_in": s.get("loss_ratio_occ_in"),
            "loss_ratio_amt_in": s.get("loss_ratio_amt_in"),
            "score_raw": c, "temp_raw": t, "precip_raw": p,
            "in_range_score": s.get("in_range_score"),
            "coverage": s.get("coverage"),
            "coverage_temp": s.get("coverage_temp"),
            "coverage_precip": s.get("coverage_precip"),
            "events": s.get("events"),
            "gap_to_perfect": s.get("gap_to_perfect"),
            "ci90_raw": ci,
        }


def _resolution_boards_v18(models, v18_out: dict, leaderboards: dict,
                         K: int, H: int) -> dict:
    """skill-v18：把内核结果覆盖到 51 张既有榜骨架，不运行旧劈分/锚定链路。

    行骨架（29 列诊断指标）来自 collect 的逐格诊断；排序分/维度分/CI/名次/
    档位全部来自 ``score_panel_v18``。不设共同窗口、锚定组、外推或覆盖门槛。
    """
    # 旧设计矩阵在 v18 下不再运行；主榜行骨架由同一轨道 48 张分时效榜的
    # 诊断列按源汇总得到（只用于页面诊断展示，**不参与任何排序/区间**）。
    from .score_v18 import _empty_row_v18

    _DIAG_COLS = ("acc2", "rmse", "acc1", "mae", "mbe", "r", "slope",
                  "mbe_bdisp", "r_anom", "ts", "ets", "accr", "pod", "far",
                  "bias", "amt_mae", "amt_bias", "grade_ets", "amt_skill",
                  "ord_skill")
    _CLEAR_COLS = ("score", "temp_score", "precip_score", "temp_skill",
                   "precip_skill", "rk", "tier", "ci90", "ci_width",
                   "ci_degenerate", "ci_wide", "ci_unstable", "rank_lo",
                   "rank_hi", "champion_pct", "sig_vs_top", "p_vs_top",
                   "p_adj_vs_top", "pairwise", "l_star", "gap_to_perfect",
                   "is_top", "qualified", "rank_eligible", "comparable")

    def _main_skeleton(name: str) -> list[dict]:
        if name == "all":
            lead_keys = [f"{trk}:{h}d" for trk in ("hourly", "daily")
                         for h in range(1, 17)]
        else:
            lead_keys = [f"{name}:{h}d" for h in range(1, 17)]
        by_model_rows: dict[str, list[dict]] = {}
        for key in lead_keys:
            for row in (leaderboards.get(key) or []):
                mk = row.get("model")
                if mk is not None:
                    by_model_rows.setdefault(mk, []).append(row)
        # 样本计数沿用旧主榜语义：all 取小时轨（n_temp_h/n_rain_h），
        # hourly 取小时轨，daily 取日轨；把同一轨各带计数相加即总样本数。
        count_keys = ([f"hourly:{h}d" for h in range(1, 17)] if name in ("all", "hourly")
                      else [f"daily:{h}d" for h in range(1, 17)])
        by_model_count: dict[str, list[dict]] = {}
        for key in count_keys:
            for row in (leaderboards.get(key) or []):
                mk = row.get("model")
                if mk is not None:
                    by_model_count.setdefault(mk, []).append(row)
        out: list[dict] = []
        for m in models:
            cand = by_model_rows.get(m) or []
            if cand:
                base = dict(cand[0])
                for c in _CLEAR_COLS:
                    base[c] = None
                for c in _DIAG_COLS:
                    vals = [float(r[c]) for r in cand
                            if isinstance(r.get(c), (int, float))]
                    base[c] = (round(float(np.mean(vals)), 3) if vals else None)
                ccand = by_model_count.get(m) or []
                for c in ("n", "n_precip"):
                    vals = [int(r[c]) for r in ccand
                            if isinstance(r.get(c), (int, float))]
                    base[c] = int(sum(vals)) if vals else 0
            else:
                base = _empty_row_v18()
                base["model"] = m
                base["evidence_note"] = "无可用目标案例"
            base["model"] = m
            out.append(base)
        return out

    def _overlay_main(name: str) -> list[dict]:
        base = _main_skeleton(name)
        scores = v18_out["boards"].get(name) or {}
        _overlay_v16_rows(base, scores)
        ranked = _rank_rows(base, keys=("score",))
        top = next((r["model"] for r in ranked
                    if r.get("qualified") and r.get("score") is not None), None)
        for r in ranked:
            r["is_top"] = bool(top is not None and r["model"] == top)
        return ranked

    boards = {name: _overlay_main(name) for name in _BOARD_ORDER}

    # 轻量 windows：只提供 v18 覆盖/口径说明，不让依赖旧劈分矩阵的诊断项误读。
    windows: dict[str, dict] = {}
    for name in _BOARD_ORDER:
        q_flat = []
        lead_map = v18_out.get("lead_boards") or {}
        for m in models:
            for h in range(1, H + 1):
                rr = (lead_map.get(f"{name}:{h}d") or {}).get(m) or {}
                q_flat.append(bool(rr.get("score") is not None))
        windows[name] = {
            "buckets": [], "score_scheme": "skill-v18",
            "cell_valid": q_flat,
            "note": ("v18 主榜为覆盖内期望效用：源按冻结时效价值权重在自身实测带上"
                     "重归一；缺失带不外推、不填值；分时效榜为纯实测带"),
        }

    # 冠军/第一梯队：A 档（传递闭包不可分辨集）仅 1 家且 bootstrap 夺冠率
    # ≥60% 才报单一领先者；否则如实报“第一梯队（统计不可分辨）”。
    all_rows = [r for r in boards["all"]
                if r.get("qualified") and r.get("score") is not None]
    champion_view = None
    if len(all_rows) >= 2:
        widths = [float(r["ci_width"]) for r in all_rows
                  if isinstance(r.get("ci_width"), (int, float))]
        med_ci = float(np.median(widths)) if widths else None
        margin = float(all_rows[0]["score"] - all_rows[1]["score"])
        top = all_rows[0]
        pct = top.get("champion_pct")
        tier_a = [r for r in all_rows if r.get("tier") == "A"]
        single = (len(tier_a) == 1 and isinstance(pct, (int, float))
                  and float(pct) >= 60.0)
        if single:
            note = "唯一 A 档且 bootstrap 夺冠率 ≥ 60%，可报领先"
            tier_models = [top["model"]]
            downgraded = False
        else:
            ms = [r["model"] for r in tier_a] or [top["model"]]
            tier_models = ms
            downgraded = True
            note = (f"第一梯队共 {len(ms)} 家（传递闭包统计不可分辨；"
                    f"最高 bootstrap 夺冠频率 {pct if pct is not None else '—'}%）")
        champion_view = {
            "model": top["model"], "score": top["score"],
            "margin": round(margin, 2),
            "median_ci_width": None if med_ci is None else round(med_ci, 2),
            "champion_pct": pct, "downgraded": downgraded,
            "tier_models": tier_models, "note": note,
        }
    return {
        "boards": boards,
        "windows": windows,
        "weights": {name: None for name in _BOARD_ORDER},
        "scores": {name: None for name in _BOARD_ORDER},
        "holm_family": {}, "gate_info": {},
        "panel": {"blocks": []},
        "rank_diagnostics": {},
        "champion_view": champion_view,
        "point_scores": v18_out.get("point_scores") or {},
        "v9": None, "v13": None, "v14": None, "v15": None,
        "v16": None, "v17": None, "v18": v18_out,
    }


def _resolution_boards_v19(models, v19_out: dict, leaderboards: dict,
                           K: int, H: int) -> dict:
    """skill-v19：把内核结果覆盖到 51 张既有榜骨架，不运行旧劈分/锚定链路。"""
    from .score_v19 import _empty_row_v19

    _DIAG_COLS = ("acc2", "rmse", "acc1", "mae", "mbe", "r", "slope",
                  "mbe_bdisp", "r_anom", "ts", "ets", "accr", "pod", "far",
                  "bias", "amt_mae", "amt_bias", "grade_ets", "amt_skill",
                  "ord_skill")
    _CLEAR_COLS = ("score", "temp_score", "precip_score", "temp_skill",
                   "precip_skill", "rk", "tier", "tier_seq", "ci90", "ci_width",
                   "ci_degenerate", "ci_wide", "ci_unstable", "rank_lo",
                   "rank_hi", "champion_pct", "sig_vs_top", "p_vs_top",
                   "p_adj_vs_top", "pairwise", "l_star", "gap_to_perfect",
                   "is_top", "qualified", "rank_eligible", "comparable",
                   "coverage", "cov_lead", "acc_in_cov", "gap_inacc",
                   "gap_missing", "cov_hT", "cov_hP", "cov_dT", "cov_dP",
                   "flags", "risk_flags", "wet_q_share", "pofd", "pss",
                   "grade_confusion", "data_days", "lead_min", "lead_max")

    def _main_skeleton(name: str) -> list[dict]:
        if name == "all":
            lead_keys = [f"{trk}:{h}d" for trk in ("hourly", "daily")
                         for h in range(1, 17)]
        else:
            lead_keys = [f"{name}:{h}d" for h in range(1, 17)]
        by_model_rows: dict[str, list[dict]] = {}
        for key in lead_keys:
            for row in (leaderboards.get(key) or []):
                mk = row.get("model")
                if mk is not None:
                    by_model_rows.setdefault(mk, []).append(row)
        count_keys = ([f"hourly:{h}d" for h in range(1, 17)]
                      if name in ("all", "hourly")
                      else [f"daily:{h}d" for h in range(1, 17)])
        by_model_count: dict[str, list[dict]] = {}
        for key in count_keys:
            for row in (leaderboards.get(key) or []):
                mk = row.get("model")
                if mk is not None:
                    by_model_count.setdefault(mk, []).append(row)
        out: list[dict] = []
        for m in models:
            cand = by_model_rows.get(m) or []
            if cand:
                base = dict(cand[0])
                for c in _CLEAR_COLS:
                    base[c] = None
                for c in _DIAG_COLS:
                    vals = [float(r[c]) for r in cand
                            if isinstance(r.get(c), (int, float))]
                    base[c] = (round(float(np.mean(vals)), 3) if vals else None)
                ccand = by_model_count.get(m) or []
                for c in ("n", "n_precip"):
                    vals = [int(r[c]) for r in ccand
                            if isinstance(r.get(c), (int, float))]
                    base[c] = int(sum(vals)) if vals else 0
            else:
                base = _empty_row_v19()
                base["model"] = m
                base["evidence_note"] = "无可用目标案例"
            base["model"] = m
            out.append(base)
        return out

    def _overlay_main(name: str) -> list[dict]:
        base = _main_skeleton(name)
        scores = v19_out["boards"].get(name) or {}
        _overlay_v16_rows(base, scores)
        ranked = _rank_rows(base, keys=("score",))
        top = next((r["model"] for r in ranked
                    if r.get("qualified") and r.get("score") is not None), None)
        for r in ranked:
            r["is_top"] = bool(top is not None and r["model"] == top)
        return ranked

    boards = {name: _overlay_main(name) for name in _BOARD_ORDER}

    windows: dict[str, dict] = {}
    lead_map = v19_out.get("lead_boards") or {}
    for name in _BOARD_ORDER:
        q_flat = []
        for m in models:
            for h in range(1, H + 1):
                rr = (lead_map.get(f"{name}:{h}d") or {}).get(m) or {}
                q_flat.append(bool(rr.get("score") is not None))
        windows[name] = {
            "buckets": [], "score_scheme": "skill-v19",
            "cell_valid": q_flat,
            "note": ("v19 主榜为 16 个提前天带固定权重平均，未覆盖格记 0 分并给出"
                     "覆盖 C × 覆盖内准确度 A 分解；分时效榜为同一内核的逐带实测分"),
        }

    all_rows = [r for r in boards["all"]
                if r.get("qualified") and r.get("score") is not None]
    champion_view = None
    if len(all_rows) >= 2:
        widths = [float(r["ci_width"]) for r in all_rows
                  if isinstance(r.get("ci_width"), (int, float))]
        med_ci = float(np.median(widths)) if widths else None
        margin = float(all_rows[0]["score"] - all_rows[1]["score"])
        top = all_rows[0]
        pct = top.get("champion_pct")
        tier_a = [r for r in all_rows if r.get("tier") == "A"]
        single = (len(tier_a) == 1 and isinstance(pct, (int, float))
                  and float(pct) >= 60.0)
        if single:
            note = "唯一 A 档且 bootstrap 夺冠率 ≥ 60%，可报领先"
            tier_models = [top["model"]]
            downgraded = False
        else:
            ms = [r["model"] for r in tier_a] or [top["model"]]
            tier_models = ms
            downgraded = True
            note = (f"第一梯队共 {len(ms)} 家（按序消除配对差不可分辨；"
                    f"最高 bootstrap 夺冠频率 {pct if pct is not None else '—'}%）")
        champion_view = {
            "model": top["model"], "score": top["score"],
            "margin": round(margin, 2),
            "median_ci_width": None if med_ci is None else round(med_ci, 2),
            "champion_pct": pct, "downgraded": downgraded,
            "tier_models": tier_models, "note": note,
        }
    return {
        "boards": boards,
        "windows": windows,
        "weights": {name: None for name in _BOARD_ORDER},
        "scores": {name: None for name in _BOARD_ORDER},
        "holm_family": {}, "gate_info": {},
        "panel": {"blocks": []},
        "rank_diagnostics": {},
        "champion_view": champion_view,
        "point_scores": v19_out.get("point_scores") or {},
        "v9": None, "v13": None, "v14": None, "v15": None,
        "v16": None, "v17": None, "v18": None, "v19": v19_out,
    }


def _resolution_boards_blocks(
        models, panel, hourly_lead_days, daily_max_offset, *,
        by_model, daily_by_model, thr_daily, thr_hourly, min_sample,
        gate_limits, bootstrap_runs, cell_weighting, min_cell_neff,
        min_col_frac, ridge, long_tail_board, daily_track_weight,
        model_issue, m_eff=None, pt=None, eval_cfg: dict | None = None,
        v14_refs: tuple | None = None, v15_refs: dict | None = None,
        v16_obs_exam: dict | None = None, v17_obs_exam: dict | None = None,
        daily_api_share: dict[str, float | None] | None = None,
        v18_out: dict | None = None) -> dict:
    """方案 A 的三张分辨率榜：分块加法模型 + 经验贝叶斯收缩 + 分块 bootstrap。

    S(m, (块, 天桶)) = α_m + β_(块,天桶) + ε
    行分 = μ + α_shrunk（α 按有效块数向面板均值收缩，见 stats.eb_shrink）；
    分数刻度 = "所有块×所有天桶的平均难度"——新源与老源因此可比。
    """
    from .parallel import map_metric_calls  # noqa: F401  （保留导入点，便于替换后端）

    blocks = panel["blocks"]
    K = len(blocks)
    H, D = hourly_lead_days, daily_max_offset
    v9_out = None
    v9_cfg = None
    v13_out = None
    v14_out = None
    v15_out = None
    v16_out = None
    v17_out = None
    _v17_cfg = None
    _v16_cfg = None
    if is_v17_family():
        from .score_v17 import config_from_mapping as _cfg17, score_panel as _score_panel_v17
        _v17_cfg = _cfg17(eval_cfg or {})
        v17_out = _score_panel_v17(
            pt, models, blocks, H, D, _v17_cfg,
            obs_exam=v17_obs_exam, daily_api_share=daily_api_share,
            bootstrap=True)
    elif is_v16_family():
        from .score_v16 import config_from_mapping, score_panel as _score_panel_v16
        _v16_cfg = config_from_mapping(
            eval_cfg or {}, alpha=float(SCORE_COMPOSITE_ALPHA),
            daily_track_weight=float(daily_track_weight),
            min_sample=int(min_sample),
            bootstrap_runs=int(max(100, bootstrap_runs)))
        v16_out = _score_panel_v16(
            panel, models, H, D, _v16_cfg,
            obs_exam=v16_obs_exam, bootstrap=True)
    elif is_v15_family():
        from .score_v15 import V15Config, score_panel as _score_panel_v15
        from .score_v15 import DEFAULT_DESIGN_MODELS as _V15_DESIGN
        _v15 = (eval_cfg or {})
        _design = _v15.get("score_v15_design_models") or list(_V15_DESIGN)
        v15_cfg = V15Config(
            alpha=float(SCORE_COMPOSITE_ALPHA),
            beta_occ=float(_v15.get("score_v15_beta_occ", 0.7)),
            lead_half_life_days=float(
                _v15.get("score_v15_lead_half_life_days", 3.5)),
            full_leads=int(_v15.get("score_v15_full_leads", 16)),
            min_rank_blocks=int(
                _v15.get("score_v15_min_rank_blocks", 3)),
            min_coverage_rank=float(
                _v15.get("score_v15_min_coverage_rank", 0.60)),
            min_rain_blocks=int(
                _v15.get("score_v15_min_rain_blocks", 3)),
            kappa_fa=float(_v15.get(
                "score_v15_kappa_fa", 1.0 / 3.0)),
            evidence_ref_events=float(
                _v15.get("score_v15_evidence_ref_events", 60.0)),
            temp_w_rmse=float(_v15.get("score_v15_temp_w_rmse", 0.65)),
            temp_w_mae=float(_v15.get("score_v15_temp_w_mae", 0.35)),
            loss_ratio_cap=float(
                _v15.get("score_v15_loss_ratio_cap", 5.0)),
            tie_min_gap=float(_v15.get("score_v15_tie_min_gap", 0.0)),
            min_sample=int(min_sample),
            bootstrap_runs=int(max(100, bootstrap_runs)),
        )
        _refs = v15_refs or {}
        v15_out = _score_panel_v15(
            panel, models, H, D, v15_cfg,
            design_models=list(_design),
            temp_ref=_refs.get("temp_ref"),
            temp_ref_block=_refs.get("temp_ref_block"),
            evidence_counts=_refs.get("evidence_counts"))
    elif is_v14_family():
        from .score_v14 import V14Config, score_panel as _score_panel_v14
        _v14 = (eval_cfg or {})
        _scales = {}
        for _k in ("score_v14_scale_temp", "score_v14_scale_precip"):
            _v = _v14.get(_k)
            try:
                _scales[_k] = float(_v) if _v is not None else None
            except (TypeError, ValueError):
                _scales[_k] = None
        _design = _v14.get("score_v14_design_models")
        if not _design:
            from .score_v14 import DEFAULT_DESIGN_MODELS
            _design = list(DEFAULT_DESIGN_MODELS)
        v14_cfg = V14Config(
            alpha=float(SCORE_COMPOSITE_ALPHA),
            beta_occ=float(_v14.get("score_v14_beta_occ", 0.7)),
            lead_half_life_days=float(
                _v14.get("score_v14_lead_half_life_days", 3.5)),
            full_leads=int(_v14.get("score_v14_full_leads", 16)),
            min_rank_blocks=int(
                _v14.get("score_v14_min_rank_blocks", 3)),
            tie_min_gap=float(_v14.get("score_v14_tie_min_gap", 0.0)),
            display_gain=float(_v14.get("score_v14_display_gain", 0.2)),
            scale_temp=_scales.get("score_v14_scale_temp"),
            scale_precip=_scales.get("score_v14_scale_precip"),
            amt_vol_lambda=float(_v14.get("score_v14_amt_vol_lambda", 0.5)),
            amt_vol_floor_frac=float(
                _v14.get("score_v14_amt_vol_floor_frac", 0.05)),
            amt_wet_shrink_k=float(
                _v14.get("score_v14_amt_wet_shrink_k", 8.0)),
            temp_w_rmse=float(_v14.get("score_v14_temp_w_rmse", 0.65)),
            temp_w_mae=float(_v14.get("score_v14_temp_w_mae", 0.35)),
            min_sample=int(min_sample),
            bootstrap_runs=int(max(100, bootstrap_runs)),
        )
        _tref, _aref = (v14_refs if v14_refs else (None, None))
        v14_out = _score_panel_v14(
            panel, models, H, D, v14_cfg,
            design_models=list(_design), temp_ref=_tref, amt_ref=_aref)
        # 下游发布/覆盖层按单榜 Q 的统一结构读取 `v13` 槽位；v14 复用同一槽位。
        v13_out = v14_out
    elif is_v13_family():
        from .score_v13 import V13Config, score_panel as _score_panel_v13
        _v13 = (eval_cfg or {})
        v13_cfg = V13Config(
            alpha=float(SCORE_COMPOSITE_ALPHA),
            beta_occ=float(_v13.get("score_v13_beta_occ", 0.7)),
            lead_half_life_days=float(
                _v13.get("score_v13_lead_half_life_days", 3.5)),
            full_leads=int(_v13.get("score_v13_full_leads", 16)),
            evidence_ref_events=float(
                _v13.get("score_v13_evidence_ref_events", 60.0)),
            ref_base_rate_prior=float(
                _v13.get("score_v13_ref_base_rate_prior", 30.0)),
            min_rank_blocks=int(
                _v13.get("score_v13_min_rank_blocks", 3)),
            tie_min_gap=float(_v13.get("score_v13_tie_min_gap", 0.5)),
            min_sample=int(min_sample),
            bootstrap_runs=int(max(100, bootstrap_runs)),
        )
        v13_out = _score_panel_v13(panel, models, H, D, v13_cfg,
                                   design_models=models)
    if is_v9_family():
        from .score_v9 import V9Config, score_panel
        v9_cfg = V9Config(
            alpha=float(SCORE_COMPOSITE_ALPHA),
            lead_weights=tuple(SCORE_LEAD_WEIGHTS),
            daily_track_weight=float(daily_track_weight),
            occ_weight=float(V9_OCC_WEIGHT),
            amt_weight=float(V9_AMT_WEIGHT),
            min_coverage=float(V9_MIN_COVERAGE),
            min_events=int(V9_MIN_EVENTS),
            min_sample=int(min_sample),
            bootstrap_runs=int(max(100, bootstrap_runs)),
        )
        v9_out = score_panel(panel, models, H, D, v9_cfg)
    mats = {"hourly": _panel_matrices(models, panel, blocks, "hourly", H),
            "daily": _panel_matrices(models, panel, blocks, "daily", D)}
    combined = {key: np.hstack([mats["hourly"][key], mats["daily"][key]])
                for key in _PANEL_METRIC_KEYS}
    rank_diag = {
        "hourly": _rank_diagnostics(mats["hourly"], K, H, "hourly"),
        "daily": _rank_diagnostics(mats["daily"], K, D, "daily"),
    }
    # 可靠性/触底率是列级披露量（形状 (C,)），也要拼进总榜的 mat 供页面读取。
    # 可靠性/证据门是列级披露量，也要拼进总榜的 mat 供页面读取。
    _float_col = ("_rel_temp", "_rel_precip", "_rel_temp_raw",
                  "_rel_precip_raw", "_rel_temp_agg", "_rel_precip_agg",
                  "_evidence_w_temp", "_evidence_w_precip",
                  "_n_blocks_temp", "_n_blocks_precip")
    _bool_col = ("_rel_temp_imputed", "_rel_precip_imputed",
                 "_no_skill_bucket")
    _bool_grid = ("_gate_temp", "_gate_precip", "_single_dim")
    for _k in (*_float_col, *_bool_col, *_bool_grid):
        if _k not in mats["hourly"] and _k not in mats["daily"]:
            continue
        if _k in _float_col:
            dflt_h, dflt_d = np.full(K * H, np.nan), np.full(K * D, np.nan)
            typ = float
        elif _k in _bool_col:
            dflt_h, dflt_d = np.zeros(K * H, bool), np.zeros(K * D, bool)
            typ = bool
        else:
            dflt_h = np.zeros((len(models), K * H), bool)
            dflt_d = np.zeros((len(models), K * D), bool)
            typ = bool
        combined[_k] = np.hstack([
            np.asarray(mats["hourly"].get(_k, dflt_h), dtype=typ),
            np.asarray(mats["daily"].get(_k, dflt_d), dtype=typ)])
    specs = {
        "hourly": {"days": H, "mat": mats["hourly"], "segments": None,
                   "n_hourly": H, "n_daily": 0},
        "daily": {"days": D, "mat": mats["daily"], "segments": None,
                  "n_hourly": 0, "n_daily": D},
        "all": {"days": K * (H + D), "mat": combined,
                "segments": (K * H, K * D), "n_hourly": H, "n_daily": D},
    }
    # 每列所属块与其有效天数（薄格门槛按块长缩放：7 天块不可能要求 15 个
    # 独立日样本；块越短，门槛越低，但至少 2）
    block_ids = {"hourly": _board_block_ids("hourly", K, H, D),
                 "daily": _board_block_ids("daily", K, H, D),
                 "all": _board_block_ids("all", K, H, D)}
    block_days_col = {
        name: np.array([max(2, blocks[k]["days"]) for k in block_ids[name]])
        for name in _BOARD_ORDER}
    # 块级降水证据门（列级）：一个"整块只有 1~3 场雨"的时段，其降水分不是
    # "这家在这一段报得差"，而是**没有证据**——把它等权并进面板会让所有源的
    # 降水分被干燥时段拉低（实测降水原始分从 ~38 掉到 ~20，展示刻度整列饱和）。
    # 这里按**块内最强模型的独立事件数**判定该块是否值得作为降水证据（天气是
    # 共享的，某模型缺测不该让整块作废）；不足的块整列不进设计。
    block_ok = {"hourly": [], "daily": []}
    for b in blocks:
        st = panel["stats"][b["key"]]
        max_h = max(list(st["rain_events_h"].values()) or [0])
        max_d = max(list(st["rain_days_d"].values()) or [0])
        block_ok["hourly"].append(max_h >= gate_limits["need_events"])
        block_ok["daily"].append(max_d >= gate_limits["need_rain_days"])
    evidence_excluded = {"hourly": [], "daily": []}

    designs: dict[str, dict] = {}
    for name in _BOARD_ORDER:
        spec = specs[name]
        # skill-v5：总榜/分轨榜的名次依据是**桶内名次分 R**；技能分 S 只进
        # §02 走势图。v3/v4 回放仍用 composite=S，历史归档不受影响。
        S0 = (spec["mat"]["rank_score"]
              if (SCORE_SCHEME in SKILL_SCHEMES) else spec["mat"]["composite"])
        W0, _cell_min_w = _board_cell_weights(spec["mat"]["neff_t"],
                                              spec["mat"]["neff_r"],
                                              cell_weighting, min_cell_neff)
        if name == "hourly":
            col_ok = np.repeat(np.array(block_ok["hourly"], dtype=bool), H)
        elif name == "daily":
            col_ok = np.repeat(np.array(block_ok["daily"], dtype=bool), D)
        else:
            col_ok = np.concatenate([
                np.repeat(np.array(block_ok["hourly"], dtype=bool), H),
                np.repeat(np.array(block_ok["daily"], dtype=bool), D)])
        if not col_ok.all():
            if name == "hourly":
                evidence_excluded[name] = [
                    blocks[k]["start"] for k, ok in enumerate(block_ok["hourly"])
                    if not ok]
            elif name == "daily":
                evidence_excluded[name] = [
                    blocks[k]["start"] for k, ok in enumerate(block_ok["daily"])
                    if not ok]
            else:
                evidence_excluded[name] = {
                    "hourly": [blocks[k]["start"] for k, ok
                               in enumerate(block_ok["hourly"]) if not ok],
                    "daily": [blocks[k]["start"] for k, ok
                              in enumerate(block_ok["daily"]) if not ok],
                }
            S0 = np.where(col_ok[None, :], S0, np.nan)
            if W0 is not None:
                W0 = np.where(col_ok[None, :], W0, 0.0)
        dropped_thin = 0
        S = S0
        W = W0
        if W0 is not None:
            # 逐列薄格门槛：min_cell_neff 与块长取小（块内独立日上限）
            thr = np.minimum(float(min_cell_neff),
                             block_days_col[name].astype(float))
            thin = np.isfinite(S0) & ~(W0 >= np.sqrt(thr)[None, :])
            dropped_thin = int(thin.sum())
            S = np.where(thin, np.nan, S0)
            W = np.where(thin, 0.0, W0)
        # P2-3：薄格判定必须用**基权重**（√n_eff）的尺度；显式 lead 权重在
        # 判定之后才乘进去，否则长时效的 w_b<1 会让它被同一条门槛误杀。
        W = _apply_lead_weights(W, S, name, K, H, D)
        n_with = int(np.isfinite(S).any(axis=1).sum())
        min_col = max(2, min(_stats.MIN_MODELS_PER_BUCKET, n_with)) if n_with else 1
        seg_w = ((1.0, daily_track_weight) if spec["segments"] else None)
        adj = _stats.two_way_adjust(S, min_col=min_col, min_row=2, weights=W,
                                    min_cell_weight=0.0,
                                    min_col_frac=min_col_frac, ridge=ridge,
                                    segment_sizes=spec["segments"],
                                    segment_weights=seg_w)
        gate_relaxed = row_relaxed = False

        def _design_ok(a):
            return bool(a["row_keep"].any() and a["col_keep"].any())

        if not _design_ok(adj):
            adj = _stats.two_way_adjust(S, min_col=min_col, min_row=1, weights=W,
                                        min_cell_weight=0.0,
                                        min_col_frac=min_col_frac, ridge=ridge,
                                        segment_sizes=spec["segments"],
                                        segment_weights=seg_w)
            row_relaxed = True
        if not _design_ok(adj):
            adj = _stats.two_way_adjust(S, min_col=1, min_row=1, weights=W,
                                        min_cell_weight=0.0, min_col_frac=0.0,
                                        ridge=ridge, segment_sizes=spec["segments"],
                                        segment_weights=seg_w)
            gate_relaxed = True
            row_relaxed = False
        degraded = not _design_ok(adj)
        if degraded:
            adj_seg = _stats.two_way_adjust(
                S, min_col=1, min_row=1, weights=W, min_cell_weight=0.0,
                min_col_frac=0.0, ridge=ridge, segment_sizes=spec["segments"],
                segment_weights=seg_w)
            if adj_seg["row_keep"].any() and adj_seg["col_keep"].any():
                adj = adj_seg
            else:
                adj = _stats.two_way_adjust(
                    S, min_col=1, min_row=1, weights=W, min_cell_weight=0.0,
                    min_col_frac=0.0, ridge=ridge, segment_sizes=None,
                    segment_weights=None)
        W_fit = adj.get("fit_weights")
        if W_fit is not None:
            W = W_fit
        # ---- 经验贝叶斯收缩：α 按有效块数向面板均值靠拢 ----
        eb_info = None
        cov8 = None
        if _design_ok(adj) and adj.get("mu") is not None:
            alpha = np.asarray(adj["row_effects"], dtype=float)
            beta = np.asarray(adj["col_effects"], dtype=float)
            V = np.asarray(adj["cell_valid"], dtype=bool)
            if (SCORE_SCHEME in SKILL_SCHEMES):
                # 目标覆盖份额：只看"目标人口里的哪些桶有格子"，与样本量无关。
                cov8 = _stats.coverage_share(
                    V, _lead_weight_columns(name, K, H, D))
            beta0 = np.where(np.isfinite(beta), beta, 0.0)
            Wres = (W if W is not None else np.where(V, 1.0, 0.0))
            resid = np.where(V, S - alpha[:, None] - beta0[None, :], 0.0)
            rb, wb = _stats.block_residuals(resid, Wres, block_ids[name], K)
            present = np.isfinite(rb) & (wb > 0)
            a_shrunk, eb_info = _stats.eb_shrink(alpha, rb, wb, present,
                                                 n_eff=cov8)
            row_keep = np.asarray(adj["row_keep"], dtype=bool)
            adj["row_effects"] = np.where(row_keep, a_shrunk, np.nan)
            adj["scores"] = np.where(row_keep, float(adj["mu"]) + a_shrunk, np.nan)
        designs[name] = {
            "spec": spec, "adj": adj, "W_cell": W, "S": S,
            "gate_relaxed": gate_relaxed, "degraded": degraded,
            "row_relaxed": row_relaxed, "dropped_thin_cells": dropped_thin,
            "eb": eb_info, "block_ids": block_ids[name],
            "coverage": cov8,
            "lead_weight_cols": _lead_weight_columns(name, K, H, D),
            "evidence_excluded": evidence_excluded.get(name),
            "lead_weight_shares": _lead_weight_shares(W, S, name, K, H, D),
            "n_hourly": spec["n_hourly"], "n_daily": spec["n_daily"],
            "gate_params": {
                "cell_weighting": cell_weighting,
                "min_cell_neff": float(min_cell_neff),
                "min_col_frac": float(min_col_frac),
                "ridge": float(ridge),
                "segment_weights": (list(seg_w) if seg_w else None),
            },
        }

    # ---- 逐榜行 + 名次 ----
    scored = {m: [r for r in by_model[m] if r.get("bucket", 0) >= 1] for m in models}
    if pt is not None:
        # 行级 n_eff 只是**披露**（门槛已改由分块判定）：列式路径与 dict 路径
        # 逐位同值（test_columnar_parity 锁定），但快一个量级。
        neff_t_hourly = {m: _n_eff_temp_columnar(pt, pt.hourly_scored(mi))
                         for mi, m in enumerate(models)}
        neff_t_daily = {m: _n_eff_daily_temp_columnar(pt, pt.daily_model(mi))
                        for mi, m in enumerate(models)}
        neff_r_hourly = {m: _n_eff_rain_columnar(pt, pt.hourly_scored(mi), thr_hourly)
                         for mi, m in enumerate(models)}
        neff_r_daily = {m: _n_eff_rain_columnar(pt, pt.daily_model(mi), thr_daily,
                                                daily=True)
                        for mi, m in enumerate(models)}
    else:
        neff_t_hourly = {m: _n_eff_temp(scored[m]) for m in models}
        neff_t_daily = {m: _n_eff_daily_temp(daily_by_model[m]) for m in models}
        neff_r_hourly = {m: _n_eff_rain(scored[m], thr_hourly, "valid_iso", "lead")
                         for m in models}
        neff_r_daily = {m: _n_eff_rain(daily_by_model[m], thr_daily, "valid_day",
                                       "offset") for m in models}
    neff_detail = {
        m: {"n_eff_temp_hourly": neff_t_hourly[m],
            "n_eff_rain_hourly": neff_r_hourly[m],
            "n_eff_temp_daily": neff_t_daily[m],
            "n_eff_rain_daily": neff_r_daily[m]}
        for m in models}
    # 总榜的"两轨都要"只对**设计里真的有列**的轨道成立：日段整段被同台家数
    # 门槛剔除时（例如只有一家有日产品），总榜实际退成小时榜，不能再要求
    # 每个源都有日格——那会把旧版"单轨退化成总榜"的合法路径重新堵死。
    all_col_keep = np.asarray(designs["all"]["adj"]["col_keep"], dtype=bool)
    track_present = {
        "hourly": bool(all_col_keep[:K * H].any()),
        "daily": bool(all_col_keep[K * H:].any()),
    }
    gate_info = _board_gate_info(models, panel, blocks, gate_limits,
                                 track_present=track_present)

    def _cells_in_design(name: str, i: int) -> tuple[int | None, int | None]:
        cv = np.asarray(designs[name]["adj"]["cell_valid"], dtype=bool)
        if name == "all":
            return int(cv[i, :K * H].sum()), int(cv[i, K * H:].sum())
        if name == "hourly":
            return int(cv[i].sum()), None
        return None, int(cv[i].sum())

    row_facts: dict[str, dict] = {}
    rows_by_board: dict[str, list[dict]] = {}
    point_champs: dict[str, str | None] = {}
    for name in _BOARD_ORDER:
        rows_by_board[name] = _build_board_rows(
            models, name, designs[name],
            by_model=by_model, daily_by_model=daily_by_model,
            neff_pair=({"hourly": (neff_t_hourly, neff_r_hourly),
                        "daily": (neff_t_daily, neff_r_daily),
                        "all": (neff_t_hourly, neff_r_daily)}[name]),
            neff_detail=neff_detail, model_issue=model_issue,
            gate_info=gate_info[name], gate_limits=gate_limits,
            cells_in_design={m: _cells_in_design(name, i)
                             for i, m in enumerate(models)},
            thr_hourly=thr_hourly, thr_daily=thr_daily,
            facts_cache=row_facts)
        if v18_out is not None and name in v18_out["boards"]:
            _overlay_v16_rows(rows_by_board[name], v18_out["boards"][name])
        elif v17_out is not None and name in v17_out["boards"]:
            _overlay_v16_rows(rows_by_board[name], v17_out["boards"][name])
        elif v16_out is not None and name in v16_out["boards"]:
            _overlay_v16_rows(rows_by_board[name], v16_out["boards"][name])
        elif v15_out is not None and name in v15_out["boards"]:
            _overlay_v15_rows(rows_by_board[name], v15_out["boards"][name])
        elif v13_out is not None and name in v13_out["boards"]:
            _overlay_v13_rows(rows_by_board[name], v13_out["boards"][name])
        elif v9_out is not None:
            _overlay_v9_rows(rows_by_board[name], v9_out["boards"][name],
                             min_coverage=(v9_cfg.min_coverage if v9_cfg else 0.10),
                             min_events=(v9_cfg.min_events if v9_cfg else 30))
        ranks = _rank_rows(rows_by_board[name], keys=("score",))
        point_champs[name] = next((r["model"] for r in ranks
                                   if r.get("qualified") and r.get("score") is not None),
                                  None)
        if v18_out is not None or v17_out is not None or v16_out is not None:
            # v16/v17/v18 的 rk/tier 来自内核，绝不在此重编为连续整数
            for r in rows_by_board[name]:
                r["is_top"] = bool(r["model"] == point_champs[name])
        else:
            rank = 0
            for r in ranks:
                if r.get("qualified") and r.get("score") is not None:
                    rank += 1
                    r["rk"] = rank
                else:
                    r["rk"] = None
            for r in rows_by_board[name]:
                if r["model"] == point_champs[name]:
                    r["is_top"] = True
        rows_by_board[name] = ranks

    # ---- 分块 bootstrap：同一批块重采样，各榜各用自己的设计 ----
    boot_out: dict[str, dict] = {}
    holm_family: dict[str, int | None] = {}
    for name in _BOARD_ORDER:
        if v18_out is not None or v17_out is not None or v16_out is not None:
            # skill-v16/v17/v18 自带全部 51 张榜的配对块 bootstrap，跳过旧 rank 分重采样
            continue
        if v15_out is not None:
            # skill-v15 自带配对块 bootstrap（score_panel 内完成），跳过旧 rank 分
            for r in rows_by_board[name]:
                r["bootstrap_center_delta"] = 0.0
            continue
        if v13_out is not None:
            # 单榜 Q（skill-v13 / v14）自带配对块 bootstrap（在 score_panel 内
            # 重估模型并给出 CI / P(top-k) / 档位 / Holm 校正）；下面这套旧
            # rank_score bootstrap 的结果随后会被 `_overlay_v13_rows` 全部覆盖，
            # 跑它纯属浪费（实测 3 张榜 × 500 次约 60~90 s）。跳过，并把
            # 中心差置 0（v13/v14 的 CI 中心就是点估计本身）。
            for r in rows_by_board[name]:
                r["bootstrap_center_delta"] = 0.0
            continue
        d = designs[name]
        S = d["S"]
        W = d["W_cell"] if d["W_cell"] is not None else np.where(
            np.isfinite(S) & np.asarray(d["adj"]["cell_valid"], dtype=bool), 1.0, 0.0)
        if SCORE_SCHEME in SKILL_SCHEMES:
            # A6：CI 不由单列 rank_score 单独劈分，而是把**两维贡献**分别走
            # 与点估计同一套逐列 EB，再按 R = t_c + p_c − 50 合成。这样
            # 榜面分、分解列与 CI 中心是同一个泛函。
            # 两个分量用**同一 seed、同一块布局**独立重采样：picks 逐位相同，
            # 因此仍是同一次重采样；逐分量调用把峰值内存压回单列水平。
            mat = d["spec"]["mat"]
            common_kw = dict(
                row_keep=np.asarray(d["adj"]["row_keep"], dtype=bool),
                col_keep=np.asarray(d["adj"]["col_keep"], dtype=bool),
                block_cols=_board_block_cols(name, K, H, D),
                runs=max(100, int(bootstrap_runs)), seed=BOOTSTRAP_SEED,
                ridge=ridge, chunk=50,
                cell_valid=np.asarray(d["adj"]["cell_valid"], dtype=bool),
                min_valid_cells=BOOTSTRAP_MIN_VALID_CELLS)
            tc_runs = _stats.block_bootstrap_scores(
                np.asarray(mat["temp_contrib"], dtype=float), W,
                coverage=d.get("coverage"), **common_kw)
            pc_runs = _stats.block_bootstrap_scores(
                np.asarray(mat["precip_contrib"], dtype=float), W,
                coverage=d.get("coverage"), **common_kw)
            runs_scores = tc_runs + pc_runs - 50.0
        else:
            runs_scores = _stats.block_bootstrap_scores(
                S, W, np.asarray(d["adj"]["row_keep"], dtype=bool),
                np.asarray(d["adj"]["col_keep"], dtype=bool),
                _board_block_cols(name, K, H, D),
                runs=max(100, int(bootstrap_runs)), seed=BOOTSTRAP_SEED, ridge=ridge,
                # 与点估计共用同一张格子掩膜：CI 的中心必须落在榜面那个估计量上
                cell_valid=np.asarray(d["adj"]["cell_valid"], dtype=bool),
                min_valid_cells=BOOTSTRAP_MIN_VALID_CELLS)
        eligible = [bool(gate_info[name][m]["qualified"]) for m in models]
        got = _stats._summarize_bootstrap(
            runs_scores, models, eligible, top_model=point_champs[name],
            m_eff=m_eff,
            point_scores=np.asarray(d.get("point_scores", d["adj"]["scores"]),
                                    dtype=float))
        holm_family[name] = got.get("__family__")
        boot_out[name] = got

    for name in _BOARD_ORDER:
        got = boot_out.get(name, {})
        for r in rows_by_board[name]:
            b = got.get(r["model"], {})
            rankable = bool(r.get("qualified")) and r.get("score") is not None
            r["ci90"] = display_ci(b.get("ci90")) if rankable else None
            r["champion_pct"] = b.get("champion_pct")
            r["sig_vs_top"] = b.get("sig_vs_top") if rankable else None
            r["sig_vs_top_raw"] = b.get("sig_vs_top_raw") if rankable else None
            r["p_vs_top"] = b.get("p_vs_top") if rankable else None
            r["bootstrap_center_delta"] = (b.get("bootstrap_center_delta")
                                           if rankable else None)
        if v18_out is not None and name in v18_out["boards"]:
            _overlay_v16_rows(rows_by_board[name], v18_out["boards"][name])
            continue
        if v17_out is not None and name in v17_out["boards"]:
            _overlay_v16_rows(rows_by_board[name], v17_out["boards"][name])
            continue
        if v16_out is not None and name in v16_out["boards"]:
            # 覆盖回 v16 分数/CI（上面旧循环可能写入空 boot_out 的 None CI），保留 v16 自有 CI 标记
            _overlay_v16_rows(rows_by_board[name], v16_out["boards"][name])
            continue
        if v15_out is not None and name in v15_out["boards"]:
            _overlay_v15_rows(rows_by_board[name], v15_out["boards"][name])
            if name == "all":
                _mark_ci_quality(rows_by_board[name], wide_threshold=10.0)
            continue
        if v13_out is not None and name in v13_out["boards"]:
            _overlay_v13_rows(rows_by_board[name], v13_out["boards"][name])
        elif v9_out is not None:
            # v9 的 CI/冠军频率/显著性由 proper-loss 的分块 bootstrap 直接给出；
            # 旧的 rank_score bootstrap 只用来填骨架，这里覆盖回 v9 口径。
            _overlay_v9_rows(rows_by_board[name], v9_out["boards"][name],
                             min_coverage=(v9_cfg.min_coverage if v9_cfg else 0.10),
                             min_events=(v9_cfg.min_events if v9_cfg else 30))
        sd_r = None
        if name in rank_diag:
            sd_r = rank_diag[name].get("bucket_sd_R")
        else:
            S_name = np.asarray(designs[name]["S"], dtype=float)
            with np.errstate(invalid="ignore"):
                col_sd = np.nanstd(S_name, axis=0)
            if np.isfinite(col_sd).any():
                sd_r = float(np.nanmedian(col_sd))
        _mark_ci_quality(rows_by_board[name],
                         wide_threshold=(2.0 * float(sd_r)
                                         if sd_r is not None else 10.0))

    # ---- 披露：跨轨分歧 + 每榜的难度/收缩/敏感性 ----
    windows: dict[str, dict] = {}
    weights_out: dict[str, np.ndarray | None] = {}
    for name in _BOARD_ORDER:
        d = designs[name]
        rows = rows_by_board[name]
        if v18_out is not None or v17_out is not None or v16_out is not None:
            # v16/v17/v18 不走双向劈分/EB 设计，给空 buckets 让依赖劈分矩阵的诊断项安全跳过
            q_lead_flat = []
            _u_out = (v18_out if v18_out is not None else
                      (v17_out if v17_out is not None else v16_out))
            _u_cfg = _v17_cfg if v18_out is None and v17_out is not None else _v16_cfg
            lmx_win = int((v18_out["meta"].get("main_leads") if v18_out is not None
                           else (_u_cfg.main_leads if _u_cfg is not None else 16)))
            lead_q_map = (_u_out.get("lead_boards") or {}) if _u_out else {}
            for _m in models:
                for _li in range(1, max(lmx_win, 1) + 1):
                    _r_q = (lead_q_map.get(f"{name}:{_li}d") or {}).get(_m) or {}
                    q_lead_flat.append(bool(_r_q.get("score") is not None))
            _u_scheme = ("skill-v18" if v18_out is not None else
                         ("skill-v17" if v17_out is not None else "skill-v16"))
            win = {"buckets": [], "score_scheme": _u_scheme,
                   "cell_valid": q_lead_flat,
                   "note": ("v18 主榜为覆盖内期望效用：源按冻结时效价值权重在自身实测带上重归一，"
                            "缺失带不外推、不填值；分时效榜为纯实测带"
                            if v18_out is not None else
                            ("v17 主榜为 1~16 天物理时效带分的时效加权平均（缺失时效仅主榜用锚定组冻结斜率外推）"
                             if v17_out is not None else
                             "v16 主榜为同一内核 1~7 天时效分的时效加权平均（无双向难度劈分、无 EB 收缩）"))}
        else:
            win = _board_window_blocks(
                models, name, d, specs[name], H, D, K, blocks, long_tail_board)
        if name == "all":
            h_row = {r["model"]: r.get("score") for r in rows_by_board["hourly"]}
            d_row = {r["model"]: r.get("score") for r in rows_by_board["daily"]}
            for r in rows:
                a, b = h_row.get(r["model"]), d_row.get(r["model"])
                r["hourly_score"] = a
                r["daily_score"] = b
                r["track_gap"] = (round(a - b, 2)
                                  if a is not None and b is not None else None)
            win["track_gap_max"] = max(
                (abs(r["track_gap"]) for r in rows if r.get("track_gap") is not None),
                default=None)
            win["track_gap_note"] = (
                "总榜是跨分辨率的一个数；小时榜与日榜的差（`track_gap`）表示这家"
                "在不同分辨率上的强弱不一致。")
        windows[name] = win
        weights_out[name] = d["W_cell"]
        deltas = [float(r["bootstrap_center_delta"]) for r in rows
                  if isinstance(r.get("bootstrap_center_delta"), (int, float))]
        if deltas:
            win["bootstrap_center_delta"] = {
                "median": round(float(np.median(np.abs(deltas))), 3),
                "max": round(float(np.max(np.abs(deltas))), 3),
                "n": len(deltas),
                "note": ("bootstrap 分布中心与榜面点估计的差（绝对值）；"
                         "A6 后两者由同一组 tc/pc 逐列 EB 构造。"),
            }
    # C3：冠军表述降级为"第一梯队"（领先幅度小于中位 CI 宽或夺冠率 <30%）。
    champion_view: dict | None = None
    all_rows = [r for r in rows_by_board.get("all", [])
                if r.get("qualified") and r.get("score") is not None]
    if len(all_rows) >= 2:
        widths = [float(r["ci_width"]) for r in all_rows
                  if isinstance(r.get("ci_width"), (int, float))]
        med_ci = float(np.median(widths)) if widths else None
        margin = float(all_rows[0]["score"] - all_rows[1]["score"])
        champ_pct = all_rows[0].get("champion_pct")
        tier_rows = [all_rows[0]]
        if is_v9_family() or is_v13_family() or is_unified_family():
            # 不再用边缘 CI 宽：绝对分的边缘区间含共享天气块的共同波动，
            # 用 8 分的边缘宽去圈并列会把 30/33 家都圈成第一梯队，那不是
            # 保守，是把"分不出"变成一个无信息的答案。配对差分的噪声小
            # 得多，且它回答的正是"与第一名相比能不能分出高下"。
            # v9/v13 的 sig_vs_top 来自各自分块 bootstrap 的配对检验。
            tier_rows += [r for r in all_rows[1:] if not r.get("sig_vs_top")]
        elif med_ci is not None:
            tier_rows += [r for r in all_rows[1:]
                          if float(all_rows[0]["score"] - r["score"]) <= med_ci]
        tier_n = len(tier_rows)
        downgraded = bool(tier_n > 1
                          or (isinstance(champ_pct, (int, float))
                              and float(champ_pct) < 30.0))
        champion_view = {
            "model": all_rows[0]["model"],
            "score": all_rows[0]["score"],
            "margin": round(margin, 2),
            "median_ci_width": None if med_ci is None else round(med_ci, 2),
            "champion_pct": champ_pct,
            "downgraded": downgraded,
            "tier_models": [r["model"] for r in tier_rows],
            "note": ("领先幅度小于中位 CI 宽或权重扰动下夺冠率 <30% 时，"
                     "主标题只报“第一梯队（统计不可分辨）”，不报单一冠军。"
                     + (" v9/v13 的不可分辨集用配对差分检验判定，不用边缘 CI 重叠。")),
        }
    if v18_out is not None and champion_view is not None:
        # v18：tier 是传递闭包统计不可分辨集；单一冠军仅在 A 档仅 1 家且
        # bootstrap 夺冠率 ≥60% 时上报，否则如实报“第一梯队（统计不可分辨）”。
        _tier_a = [r for r in all_rows if r.get("tier") == "A"]
        _top = all_rows[0]
        _pct = _top.get("champion_pct")
        _single_lead = (len(_tier_a) == 1
                        and isinstance(_pct, (int, float)) and float(_pct) >= 60.0)
        if _single_lead:
            champion_view = dict(champion_view, downgraded=False,
                                 tier_models=[_top["model"]],
                                 note="唯一 A 档且 bootstrap 夺冠率 ≥ 60%，可报领先")
        else:
            _ms = [r["model"] for r in _tier_a] or [_top["model"]]
            champion_view = dict(
                champion_view, downgraded=True, tier_models=_ms,
                note=(f"第一梯队共 {len(_ms)} 家（传递闭包统计不可分辨；"
                      f"最高 bootstrap 夺冠频率 {_pct if _pct is not None else '—'}%）"))
    elif v17_out is not None and champion_view is not None:
        _tier_a = [r for r in all_rows if r.get("tier") == "A"]
        _top = all_rows[0]
        _pct = _top.get("champion_pct")
        _single_lead = (len(_tier_a) == 1
                        and isinstance(_pct, (int, float))
                        and float(_pct) >= float(_v17_cfg.champion_pct_min if _v17_cfg else 0.60))
        if _single_lead:
            champion_view = dict(champion_view, downgraded=False,
                                 tier_models=[_top["model"]],
                                 note="唯一第一档且 bootstrap 夺冠率 ≥ 60%，可报领先")
        else:
            _ms = [r["model"] for r in _tier_a] or [r["model"] for r in all_rows
                                                    if r.get("rk") == 1]
            champion_view = dict(
                champion_view, downgraded=True, tier_models=_ms,
                note=f"第一梯队共 {len(_ms)} 家（统计并列，最高 bootstrap 夺冠频率 "
                     f"{_pct if _pct is not None else '—'}%）")
    elif is_v16_family() and champion_view is not None:
        # v16 榜面为连续名次 1..N，横幅直接报第 1 名领先者，不报“第一梯队 N 家不可分辨”
        champion_view = dict(champion_view, downgraded=False,
                             tier_models=[champion_view["model"]])
    boards_out = rows_by_board
    point_out = (
        {name: v18_out["point_scores"].get(name, v18_out["point_scores"]["all"])
         for name in _BOARD_ORDER}
        if v18_out is not None else
        {name: v17_out["point_scores"].get(name, v17_out["point_scores"]["all"])
         for name in _BOARD_ORDER}
        if v17_out is not None else
        {name: v16_out["point_scores"].get(name, v16_out["point_scores"]["all"])
         for name in _BOARD_ORDER}
        if v16_out is not None else
        {name: v15_out["point_scores"].get(name, v15_out["point_scores"]["all"])
         for name in _BOARD_ORDER}
        if v15_out is not None else
        ({name: v13_out["point_scores"][name] for name in _BOARD_ORDER}
         if v13_out is not None else
         ({name: v9_out["point_scores"][name] for name in _BOARD_ORDER}
          if v9_out is not None else
          {name: designs[name].get("point_scores")
           for name in _BOARD_ORDER})))
    return {
        "boards": boards_out, "windows": windows, "weights": weights_out,
        "scores": {name: designs[name]["S"] for name in _BOARD_ORDER},
        "holm_family": holm_family, "gate_info": gate_info,
        "panel": panel,
        "rank_diagnostics": rank_diag,
        "champion_view": champion_view,
        "point_scores": point_out,
        "v9": v9_out,
        "v13": v13_out,
        "v14": v14_out,
        "v15": v15_out,
        "v16": v16_out,
        "v17": v17_out,
        "v18": v18_out,
    }


def _panel_label(name: str, c: int, H: int, D: int, K: int,
                 blocks: list[dict]) -> str:
    """分块列号 → 可读标签（如 ``hourly:3d@2026-09-07``）。"""
    if name == "hourly":
        ki, b = divmod(c, H)
        return f"{b + 1}d@{blocks[ki]['start']}"
    if name == "daily":
        ki, b = divmod(c, D)
        return f"{b + 1}d@{blocks[ki]['start']}"
    if c < K * H:
        ki, b = divmod(c, H)
        return f"hourly:{b + 1}d@{blocks[ki]['start']}"
    c -= K * H
    ki, b = divmod(c, D)
    return f"daily:{b + 1}d@{blocks[ki]['start']}"


def _board_window_blocks(models, name, design, spec, H, D, K, blocks,
                         long_tail_board) -> dict:
    """把分块榜的"难度/收缩/敏感性"做成可读披露。

    `buckets` 仍保持**全窗口分时效榜的键**（`hourly:1d`…`daily:16d`）：
    诊断层的重建设计按这些键读 leaderboards；分块模型的真实列在
    `panel_columns` 里逐列披露。两者不是同一批列，`reconstruction_fidelity`
    会把这个差异量化出来。
    """
    adj = design["adj"]
    S = design["S"]
    W_cell = design["W_cell"]
    row_keep, col_keep = adj["row_keep"], adj["col_keep"]
    cols = np.asarray(adj["col_effects"], dtype=float)
    C = S.shape[1]
    kept = [c for c in range(C) if col_keep[c]]
    dropped = [c for c in range(C) if not col_keep[c] and bool(np.isfinite(S[:, c]).any())]
    labels = {c: _panel_label(name, c, H, D, K, blocks) for c in range(C)}
    vdec = _stats.variance_decomposition(S, row_keep, col_keep, W_cell)
    seg = ((K * H, K * D) if name == "all" else None)
    stability = _stats.bucket_rank_stability(S, row_keep, col_keep,
                                             segment_sizes=seg)
    cell_valid = np.asarray(adj["cell_valid"], dtype=bool)
    win_valid = W_cell[cell_valid] if W_cell is not None else None
    lead_labels = ([f"hourly:{b}d" for b in range(1, H + 1)]
                   if name != "daily" else [])
    if name != "hourly":
        lead_labels += [f"daily:{b}d" for b in range(1, D + 1)]
    win = {
        "board": name,
        # 诊断层重建用的全窗口分时效键（不是分块模型的列）
        "buckets": lead_labels,
        "bucket_indices": ([b for b in range(1, H + 1)] if name != "daily" else []) +
                          ([b for b in range(1, D + 1)] if name != "hourly" else []),
        "panel_columns": [{"label": labels[c], "column": c,
                           "block": blocks[design["block_ids"][c]]["start"],
                           "kept": bool(col_keep[c])} for c in range(C)],
        "blocks": [{"start": b["start"], "end": b["end"], "days": b["days"]}
                   for b in blocks],
        "days": (max(H, D) if name == "all" else (H if name == "hourly" else D)),
        "models": int(row_keep.sum()),
        "degraded": bool(design["degraded"]),
        "gate_relaxed": bool(design["gate_relaxed"]),
        "row_relaxed": bool(design.get("row_relaxed", False)),
        "difficulty": {labels[c]: (_fin(cols[c], 2)
                                   if np.isfinite(cols[c]) else None)
                       for c in range(C)},
        "coverage": {labels[c]: int((np.isfinite(S[:, c]) & row_keep).sum())
                     for c in range(C)},
        "min_models_per_bucket": int(_stats.MIN_MODELS_PER_BUCKET),
        "row_keep": [bool(v) for v in row_keep],
        "col_keep": [bool(v) for v in col_keep],
        "cell_valid": [[bool(v) for v in row] for row in cell_valid],
        "dropped_thin_cells": int(design.get("dropped_thin_cells", 0)),
        **design["gate_params"],
        "excluded_long_tail_buckets": [labels[c] for c in dropped],
        "evidence_excluded_blocks": design.get("evidence_excluded"),
        "variance": vdec,
        "rank_stability": stability,
        "cell_weights": (None if win_valid is None or win_valid.size == 0 else {
            "min": round(float(np.min(win_valid)), 2),
            "median": round(float(np.median(win_valid)), 2),
            "max": round(float(np.max(win_valid)), 2)}),
        # 名义 lead 权重 vs 实际合成占比（√n_eff × w_lead）：长时效的二次降权
        # 必须披露，读者才不会把名义 0.2 当实际话语权（发现 10）。
        "lead_weight_shares": design.get("lead_weight_shares") or {},
    }
    eb = design.get("eb") or {}
    if eb:
        win["eb"] = {
            "sigma_block": _fin(float(np.asarray(eb["sigma2"]).reshape(-1)[0]), 2),
            "tau": _fin(float(np.sqrt(max(0.0, float(
                np.asarray(eb["tau2"]).reshape(-1)[0])))), 2),
            "n_blocks": {m: int(eb["n_blocks"][i]) for i, m in enumerate(models)},
            "shrink": {m: round(float(eb["shrink"][i]), 3)
                       for i, m in enumerate(models)},
            "note": "只覆盖少数块的源，行效应向面板均值收缩；块数越少收缩越强。",
        }
    if name == "all":
        present = [t for t, lo, hi in (("hourly", 0, K * H),
                                       ("daily", K * H, K * (H + D)))
                   if any(lo <= c < hi for c in kept)]
        win["tracks_present"] = present
        if len(present) < 2:
            only = present[0] if present else "—"
            win["single_track_note"] = (
                "本轮只有「" + TRACK_LABELS.get(only, only)
                + "」这一条分辨率的天桶凑得出可横向比较的设计，另一条同台家数不足。")
    # 等权对照：同一张设计、同一批格子，只把格子样本量权重换成等权
    seg_weights = (design.get("gate_params") or {}).get("segment_weights")
    W_eq = None
    if seg_weights:
        mult = np.concatenate([
            np.full(int(n), float(w), dtype=float)
            for n, w in zip((K * H, K * D), seg_weights)])
        W_eq = np.where(cell_valid, mult[None, :], 0.0)
    scores_equal = _stats.difficulty_adjusted(
        S[None, ...], row_keep, col_keep,
        weights=(W_eq[None, ...] if W_eq is not None else None), ridge=0.0,
        valid=cell_valid[None, ...])[0]
    scores_w = np.where(row_keep, np.asarray(adj["scores"], dtype=float), np.nan)
    win["rank_sensitivity"] = _stats.rank_sensitivity(scores_equal, scores_w)
    win["rank_sensitivity"].setdefault("primary", "weighted")
    win["rank_sensitivity"].setdefault(
        "spearman_label", "按样本量加权 vs 段内等权")
    for mv in win["rank_sensitivity"].get("movers", []):
        mv["model"] = models[mv["index"]]
    win["equal_weight_scores"] = {m: (_fin(scores_equal[i], 2)
                                      if np.isfinite(scores_equal[i]) else None)
                                  for i, m in enumerate(models)}
    if long_tail_board and dropped:
        tail = _segment_board(S, W_cell, dropped, 0.0, 0.0)
        win["long_tail"] = {
            "buckets": [labels[c] for c in dropped],
            "note": "样本量与同台家数均不足，仅供追踪趋势，不参与总榜名次",
            "scores": {m: (_fin(tail[i], 2)
                           if (i in tail and tail[i] is not None
                               and np.isfinite(tail[i])) else None)
                       for i, m in enumerate(models)},
            "coverage": {labels[c]: int((np.isfinite(S[:, c]) & row_keep).sum())
                         for c in dropped},
        }
    # 可靠性/证据门披露：逐天桶 ρ（原始估计与 imputed 标记）与门触发计数。
    mat = design.get("spec", {}).get("mat") or {}
    rel_t = np.asarray(mat.get("_rel_temp_raw", []), dtype=float)
    rel_p = np.asarray(mat.get("_rel_precip_raw", []), dtype=float)
    gate_t = np.asarray(mat.get("_gate_temp", []), dtype=bool)
    gate_p = np.asarray(mat.get("_gate_precip", []), dtype=bool)
    if rel_t.size and np.isfinite(rel_t).any():
        def _q(v):
            v = v[np.isfinite(v)]
            return {"min": round(float(np.min(v)), 3),
                    "median": round(float(np.median(v)), 3),
                    "max": round(float(np.max(v)), 3)} if v.size else None
        win["rank_reliability"] = {
            "temp": _q(rel_t), "precip": _q(rel_p),
            "imputed_temp": int(np.asarray(
                mat.get("_rel_temp_imputed", []), dtype=bool).sum()),
            "imputed_precip": int(np.asarray(
                mat.get("_rel_precip_imputed", []), dtype=bool).sum()),
            "gate_temp_exit": int((~gate_t).sum()) if gate_t.size else 0,
            "gate_precip_exit": int((~gate_p).sum()) if gate_p.size else 0,
            "single_dim_cols": int(np.asarray(
                mat.get("_single_dim", []), dtype=bool).sum()),
            "min_rho": float(SCORE_RELIABILITY_MIN),
            "exit_rho": float(SCORE_RELIABILITY_EXIT),
            "note": "ρ = ICC(1)（剥掉 7 天块效应、组间组内同一模型集）；"
                    "ρ < exit_rho 的维在该天桶退出 R，只发布 S；"
                    "降水另用 |ETS|≤0.05 占比 >60% 的桶级判据。",
        }
    return win


def _board_menu(models: list[str], leaderboards: dict[str, list[dict]]) -> list[dict]:
    """页面上的榜单切换菜单：分辨率层三张打头，其后是每条轨道的分时效子榜。

    菜单只做**描述**（有哪些榜、叫什么、有几家有分），不重算任何分数——
    前端拿到菜单后仍从 report.leaderboards 里按 key 取现成的行。
    """
    menu: list[dict] = []
    if is_v19_family():
        _v16_desc_map = {
            "all": ("把小时与日两轨合成（1:1）：温度分与降水分各半；主榜为未来 1~16 天各提前天带分的"
                    "半衰期 5 天加权平均，未覆盖格记 0 分；同题配对+标准考卷锚，100=每道题零损失、"
                    "0=毫无识别能力（恒定降水预报得 0 分）。"),
            "hourly": "只看「某日几点」准不准：逐小时温度有界损失（min(|Δ|/5°C,1)）+ 等权降水漏报/空报率。",
            "daily": "只看「这一天」准不准：日最高/最低温度有界损失均值 + 日 24h 等权降水损失。",
        }
    elif is_v17_family():
        _v16_desc_map = {
            "all": ("把小时与日两轨合成（1:1）：温度分与降水分各半；主榜为未来 1~16 天物理时效带分的"
                    "半衰期 2.0 天加权平均（外推占比 >30% 仅展示分不赋名次）。"),
            "hourly": "只看「某日几点」准不准（小时轨）：exp(-MAE/4) 温度分 + 守恒 1h/3h 窗 HSS + 全样本雨量 CCC。",
            "daily": "只看「这一天」准不准（日轨）：日最高/最低合并 MAE 温度分 + 日累计 24h HSS 与全样本雨量 CCC。",
        }
    elif is_v18_family():
        _v16_desc_map = {
            "all": ("小时与日两轨按 1:1 合成；温度用 MAE、降水用多尺度 MS-SPois；同台非平衡面板扣除"
                    "题目难度后的覆盖内期望效用（缺失时效不外推、不填值；100=理论零误差，50=效用中点）。"),
            "hourly": "只看「某日几点」准不准：逐小时温度 MAE + 1h/3h/6h 守恒窗 MS-SPois，同台面板扣难度后合成。",
            "daily": "只看「这一天」准不准：日最高/最低 MAE 均值 + 日 24h 累计 SPois，同台面板扣难度后合成。",
        }
    elif is_unified_family():
        _v16_desc_map = {
            "all": ("把小时与日两轨合成：温度分与降水分各半，主榜为未来 1~7 天各时效分的时效加权平均"
                    "（100=完美、50=无技巧平衡点；覆盖≥90%且有效周块达标者参与正式排名）。"),
            "hourly": "只看「某日几点」准不准（小时轨）：逐小时温度分 + 多阈值邻域容差晴雨判别分 + 湿域雨量分。",
            "daily": "只看「这一天」准不准（日轨）：日最高/最低温度分均值 + 日累计降水多阈值判别与雨量分。",
        }
    else:
        _v16_desc_map = None
    for key in _BOARD_ORDER:
        rows = leaderboards.get(key) or []
        n = sum(1 for r in rows if r.get("score") is not None)
        menu.append({"key": key, "label": TRACK_LABELS[key], "group": "resolution",
                     "n_models": n,
                     "desc": (_v16_desc_map.get(key, "") if _v16_desc_map is not None
                              else _BOARD_DESC.get(key, ""))})
    # 综合天榜（all:1d..all:Nd）：分辨率层之后、两条单轨子榜之前——它是总榜
    # 在单天粒度的对应物，读者按"天"找综合结论时第一眼就该看到这一族。
    for k in sorted((k for k in leaderboards if k.startswith("all:")),
                    key=lambda k: int(k.split(":", 1)[1][:-1])):
        rows = leaderboards.get(k) or []
        n = sum(1 for r in rows if r.get("score") is not None)
        day = k.split(":", 1)[1]
        menu.append({"key": k, "label": f"综合·提前{day[:-1]}天", "group": "all",
                     "day": int(day[:-1]), "n_models": n,
                     "desc": (f"只看提前 {day[:-1]} 天：同一内核的小时轨与日轨分按小时:日权重合成综合分"
                              f"（两轨缺一即缺，与综合口径走势曲线同点同值）" if is_unified_family() else
                              f"只看提前 {day[:-1]} 天：小时榜与日榜的分数各半合成一个"
                              f"综合分（两轨缺一即缺，单轨无结论不进综合）")})
    for track in TRACKS:
        prefix = f"{track}:"
        keys = sorted((k for k in leaderboards if k.startswith(prefix)),
                      key=lambda k: int(k.split(":")[1][:-1]))
        for k in keys:
            rows = leaderboards.get(k) or []
            n = sum(1 for r in rows if r.get("score") is not None)
            day = k.split(":")[1]
            menu.append({"key": k, "label": f"{TRACK_LABELS[track]}·提前{day[:-1]}天",
                         "group": track, "day": int(day[:-1]), "n_models": n,
                         "desc": f"只看提前 {day[:-1]} 天的{_TRACK_QUESTION[track]}预报"})
    return menu


_BOARD_DESC = {
    "all": "把小时预报与日预报放在一起：这一个数是跨两种时间分辨率的综合技巧，"
           "两榜各自的难度由各自的列效应扣掉（不需要假设两个分数可直接相减），"
           "两轨按 2:1 合成（日轨独立性有限）。只纳入两种分辨率都被验证过、"
           "且每条轨道有足够天桶的源。",
    "hourly": "只看「某日几点」准不准：逐小时温度 + 该小时是否够得上在下雨（≥"
              + "1mm/h 口径，见 0.1mm 被毛毛雨偏差主导的标定）。",
    "daily": "只看「这一天」准不准：日最高/最低温度（两个量各评一次再平均）+ "
             "日累计降水是否够得上有效降水日（≥1mm/日）。",
}
_TRACK_QUESTION = {"hourly": "逐小时", "daily": "逐日"}




def _build_row_facts(scored: list[dict], all_recs: list[dict],
                     daily_recs: list[dict]) -> dict:
    """按模型计算三张榜共用的样本量、验证日和覆盖时效。

    同一模型的记录只扫描一次；榜单各自选择小时或日计数，统计口径不变。
    缓存由 _resolution_boards 局部持有，独立调用 _build_board_rows 时仍可重建。
    """
    # 同一批记录只扫一遍：此前这里对 scored / daily_recs 各做了 4~5 次全量推导
    # （2.7M 条 × 32 个模型），每一次都在回答同一个问题——"哪些记录两侧都有值"。
    # 计数、验证日集合与按维覆盖时效在语义上互不依赖，合并扫描不改变任何口径。
    n_temp_h = n_rain_h = 0
    days_temp: set[str] = set()
    h_temp_max = h_rain_max = -1
    for r in scored:
        if r["temp_obs"] is not None and r["temp_fcst"] is not None:
            n_temp_h += 1
            days_temp.add(r["valid_iso"][:10])
            if r["lead"] > h_temp_max:
                h_temp_max = r["lead"]
        if r["rain_obs"] is not None and r["rain_fcst"] is not None:
            n_rain_h += 1
            if r["lead"] > h_rain_max:
                h_rain_max = r["lead"]
    n_temp_d = n_rain_d = 0
    days_rain: set[str] = set()
    d_temp_max = d_rain_max = -1
    for r in daily_recs:
        if r["rain_obs"] is not None and r["rain_fcst"] is not None:
            n_rain_d += 1
            days_rain.add(r["valid_day"])
            if r["offset"] > d_rain_max:
                d_rain_max = r["offset"]
        if (r["temp_max_obs"] is not None and r["temp_max_fcst"] is not None):
            n_temp_d += 1
        # 日温度维要求最高/最低两对同时成立（缺一即该天没有温度维结论）
        if (r["temp_max_obs"] is not None and r["temp_max_fcst"] is not None
                and r["temp_min_obs"] is not None and r["temp_min_fcst"] is not None):
            if r["offset"] > d_temp_max:
                d_temp_max = r["offset"]
    # 全 lead 的配对数（含起报当日 bucket=0）：明细口径核对用，不参与名次
    n_all_leads = sum(1 for r in all_recs
                      if r["temp_obs"] is not None and r["temp_fcst"] is not None)
    return {
        "n_temp_h": n_temp_h, "n_rain_h": n_rain_h,
        "n_temp_d": n_temp_d, "n_rain_d": n_rain_d,
        "n_all_leads": n_all_leads,
        "n_issues": len({r.get("issue_iso") for r in all_recs if r.get("issue_iso")}),
        "days_temp": days_temp, "days_rain": days_rain,
        "h_temp": math.ceil(h_temp_max / 24) if h_temp_max >= 0 else None,
        "h_rain": math.ceil(h_rain_max / 24) if h_rain_max >= 0 else None,
        "d_temp": d_temp_max if d_temp_max >= 0 else None,
        "d_rain": d_rain_max if d_rain_max >= 0 else None,
    }


def _build_board_rows(models, name, design, *, by_model,
                      daily_by_model, neff_pair, neff_detail,
                      qualified_of=None, model_issue=None,
                      rain_evidence: dict | None = None,
                      min_board_rain_events: int = 8,
                      min_board_rain_days: int = 3,
                      min_board_cells: int = 3,
                      cells_in_design: dict | None = None,
                      thr_hourly: float = 1.0, thr_daily: float = 1.0,
                      gate_info: dict | None = None,
                      gate_limits: dict | None = None,
                      facts_cache: dict | None = None) -> list[dict]:
    """按一张劈分设计生成该榜的行（含派生列与样本充分性字段）。

    gate_info（分块榜）给出每个模型的入围状态与具体缺口文案；不传时退回旧
    门槛（qualified_of 回调），供历史调用点/测试使用。
    """
    adj = design["adj"]
    spec = design["spec"]
    mat = spec["mat"]
    row_keep, col_keep = adj["row_keep"], adj["col_keep"]
    W_cell = design["W_cell"]
    cell_valid = np.asarray(adj["cell_valid"], dtype=bool)
    # 注意：本函数的 score 行值取 aligned["composite"]（两维对齐分的均值），
    # 不再取 adj["scores"]。后者的设计矩阵里 composite 与两维缺项位置不同，
    # 单独拟合一列会让"综合 = 两维平均"在页面上永远对不上（实测最大 11.2 分）。
    # adj["scores"] 仍用于 CI/冠军等**综合分本身**的统计推断——它在行级与
    # aligned["composite"] 的差别只来自缺项格与 EB 列组合，二者在合格行上
    # 应当一致；由 test_board_composite_equals_dim_mean 锁定。
    neff_t_map, neff_r_map = neff_pair

    # 榜面显示列与综合分走**同一张设计**（同一批格子、同一组权重、同一收缩）：
    # P1-3 的口径纪律从 4 列扩到两维全部已评测指标——页面上任何两列都不允许
    # 来自两批不同的格子。
    # 22 个派生列共享同一套 row/col/权重/掩膜，唯一不同的是待劈分的分数矩阵。
    # 旧实现逐个调用 difficulty_adjusted，等于把同一套 300 轮 ALS 的 Python
    # 开销重复 19 次（三张榜 ≈ 6 s）。two_way_fit 本来就支持 (r, m, b) 批量，
    # 把指标堆成 r 维一次拟合：每行的迭代只读自己的切片，结果与逐列调用逐位
    # 相同，只是 NumPy 调用次数从 19×N 降到 N。
    # 派生列与综合分必须来自**同一个估计量**。旧实现把 composite 作为一列单独
    # 做 difficulty_adjusted + EB，而 temp_score/precip_score 又各自拟合一列；
    # batch 拟合中每列有自己的 mu/α/β（两维缺项的位置不同、权重不同），于是
    # `composite` 并不等于 `(temp_score+precip_score)/2`。实测小时榜平均差
    # −5.9 分、最大 11.2 分，读者按三列复算永远对不上。
    #
    # 修法：**综合分不再单独拟合一列**，而是由两维对齐分按定义合成。这样
    # `score=(temp+precip)/2` 是构造出来的恒等式，不依赖各列拟合是否恰好同尺；
    # 两维仍各自过同一张设计/同一组权重/同一套 EB，缺项规则也只在一处生效。
    # 单项指标列（acc2/rmse/...）保留独立对齐——它们是诊断列，不参与综合分合成。
    # skill-v5：综合分是**名次分 R**，两维列是 R 的分解量；绝对技能分 T/P 仍
    # 对齐发布为 temp_skill/precip_skill，供读者区分"名次"与"技能"。
    _METRIC_COLS = ("acc2", "rmse", "acc1", "mae", "mbe", "r", "slope",
                    "mbe_bdisp", "r_anom",
                    "ts", "ets", "accr", "pod", "far", "bias",
                    "amt_mae", "amt_bias", "grade_ets", "amt_skill",
                    "ord_skill")
    if (SCORE_SCHEME in SKILL_SCHEMES):
        # v8 也走同一组键：temp_contrib/precip_contrib 是 50 居中的绝对贡献，
        # 综合分仍由 tc+pc−50 构造；区别只在单格贡献的算法（绝对 vs z）。
        _ALIGNED_KEYS = ("temp_contrib", "precip_contrib", "rank_score",
                         "temp_score", "precip_score", *_METRIC_COLS)
    else:
        _ALIGNED_KEYS = ("temp_score", "precip_score", *_METRIC_COLS)
    stack = np.stack([mat[k] for k in _ALIGNED_KEYS])
    aligned_parts = _stats._fit_parts(
        stack, row_keep, col_keep, 300, 1e-8,
        weights=(W_cell[None, ...] if W_cell is not None else None),
        ridge=float(design["gate_params"]["ridge"]),
        valid=cell_valid[None, ...])
    if aligned_parts is None:
        aligned_mat = np.full((len(_ALIGNED_KEYS) + 1, len(models)), np.nan)
    else:
        a_mu, alpha_raw, beta_raw, _v = aligned_parts
        V = np.asarray(cell_valid, dtype=bool)
        Wres = W_cell if W_cell is not None else np.where(V, 1.0, 0.0)
        block_ids = np.asarray(design["block_ids"])
        n_blocks = int(block_ids.max()) + 1
        # 两维列共享同一套设计/权重/掩膜；EB 收缩系数在 skill-v5 下**逐列**
        # 估计（综合分由 tc+pc−50 构造，不依赖列间同尺），旧口径仍共享 B
        # 以保持"综合 = 两维平均"收缩后不破。
        # skill-v8：目标覆盖份额 q。短覆盖源（只报 1–3 天、或只覆盖少数块）
        # 在"综合榜"这个目标人口上只有部分证据；EB 的重复数乘以 q，等价于
        # 把它向面板均值多收缩一截，而不是让"覆盖短"本身变成排名优势。
        cov8 = None
        if (SCORE_SCHEME in SKILL_SCHEMES):
            tw = design.get("lead_weight_cols")
            if tw is None:
                tw = np.ones(cell_valid.shape[1], dtype=float)
            cov8 = _stats.coverage_share(cell_valid, np.asarray(tw, dtype=float))
            design["coverage"] = cov8
        beta0 = np.where(np.isfinite(beta_raw[0]), beta_raw[0], 0.0)
        resid0 = np.where(V, stack[0] - alpha_raw[0][:, None]
                          - beta0[None, :], 0.0)
        rb0, wb0 = _stats.block_residuals(resid0, Wres, block_ids, n_blocks)
        present0 = np.isfinite(rb0) & (wb0 > 0)
        _a0, info0 = _stats.eb_shrink(alpha_raw[0], rb0, wb0, present0,
                                      n_eff=cov8)
        B_shared = np.asarray(info0["shrink"], dtype=float).reshape(-1)
        alpha_shrunk = np.array(alpha_raw, dtype=float, copy=True)
        for ri in range(len(_ALIGNED_KEYS)):
            beta_i = np.where(np.isfinite(beta_raw[ri]), beta_raw[ri], 0.0)
            resid = np.where(V, stack[ri] - alpha_raw[ri][:, None]
                             - beta_i[None, :], 0.0)
            rb, wb = _stats.block_residuals(resid, Wres, block_ids, n_blocks)
            present = np.isfinite(rb) & (wb > 0)
            if (SCORE_SCHEME in SKILL_SCHEMES):
                # v5 的综合分由 tc+pc−50 构造，不依赖"各列同尺"，因此收缩
                # 系数必须**逐列**估计：拿温度列的 τ/σ 去收缩降水列，会把
                # 降水真实信号当成噪声压掉（实测降水贡献 sd 1.74→0.49）。
                a_shr, _info = _stats.eb_shrink(alpha_raw[ri], rb, wb, present,
                                                n_eff=cov8)
            else:
                a_shr, _info = _stats.eb_shrink(
                    alpha_raw[ri], rb, wb, present, shrink_override=B_shared)
            alpha_shrunk[ri] = a_shr
        aligned_mat = np.where(
            row_keep[None, :],
            np.asarray(a_mu, dtype=float)[:, None] + alpha_shrunk, np.nan)
        aligned = {k: aligned_mat[i] for i, k in enumerate(_ALIGNED_KEYS)}
        if (SCORE_SCHEME in SKILL_SCHEMES):
            # 名次分 R 与其两维分解：t_contrib + p_contrib − 50 = R。
            # 三者走同一张设计、同一组权重、同一套 EB，恒等式逐行成立。
            tc = aligned["temp_contrib"]
            pc = aligned["precip_contrib"]
            with np.errstate(invalid="ignore"):
                composite_aligned = np.where(
                    np.isfinite(tc) & np.isfinite(pc), tc + pc - 50.0, np.nan)
        else:
            temp_score_aligned = aligned["temp_score"]
            precip_score_aligned = aligned["precip_score"]
            # 综合分 = 两维对齐分的均值；任一维缺即缺（与 _composite_score 同纪律）。
            with np.errstate(invalid="ignore"):
                composite_aligned = np.where(
                    np.isfinite(temp_score_aligned) & np.isfinite(precip_score_aligned),
                    (temp_score_aligned + precip_score_aligned) / 2.0, np.nan)
        aligned["composite"] = composite_aligned
        aligned_mat = np.vstack([composite_aligned[None, :], aligned_mat])
    if aligned_parts is None:
        aligned = {k: aligned_mat[i + 1] for i, k in enumerate(_ALIGNED_KEYS)}
        aligned["composite"] = aligned_mat[0]

    # A6：把**点估计的同一组对齐结果**交给 CI 与第 4 节披露，bootstrap 用
    # [temp_contrib, precip_contrib] 两个分量重跑同一套逐列 EB 再相加，
    # 确保"榜面数字、分解列、CI 中心"是同一个泛函。
    design["aligned"] = aligned
    design["point_scores"] = np.asarray(aligned["composite"], dtype=float)

    # ---- skill-v7：逐源证据份额（覆盖 × 可评格 × 聚合信度）----
    # 计算层用中性 50 保证 R 可加；发布层必须知道"这一维到底有多少证据"。
    # 份额的分母是**该源在设计内的全部格子**（不是只看该维有数的格子）：
    # 只在 2 个桶里有降水数据的源，不该因为那 2 个桶的信度尚可就拿到
    # 一个和全窗口源同权的降水贡献。
    share_t = share_p = None
    if False or (SCORE_SCHEME in SKILL_SCHEMES):
        V = np.asarray(cell_valid, dtype=bool)
        Wbase = (np.asarray(W_cell, dtype=float) if W_cell is not None
                 else np.where(V, 1.0, 0.0))
        Wbase = np.where(V & np.isfinite(Wbase) & (Wbase > 0), Wbase, 0.0)
        den = Wbase.sum(axis=1)

        def _evidence_share(score_key: str, weight_key: str) -> np.ndarray:
            sc = np.asarray(mat.get(score_key), dtype=float)
            ww = np.asarray(mat.get(weight_key, np.ones(sc.shape[1])),
                            dtype=float)
            if ww.ndim == 1:
                ww = np.broadcast_to(ww[None, :], sc.shape)
            ok = np.isfinite(sc) & np.isfinite(ww) & (ww > 0)
            num = np.sum(np.where(ok, Wbase * ww, 0.0), axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)

        share_t = _evidence_share("temp_score", "_evidence_w_temp")
        share_p = _evidence_share("precip_score", "_evidence_w_precip")

    rows: list[dict] = []
    for i, m in enumerate(models):
        # 行级派生量的跨榜共享（性能轮）：下面这批计数、验证日集合与按维覆盖时效
        # 只依赖**模型自己的记录**，与"此刻正在生成哪张榜"无关；三张榜各调一次
        # 本函数时原本要把同一批 155 万条记录扫三遍。facts_cache 由
        # _resolution_boards 传入（按模型记忆化），榜单只在**取数**时按自己的口径
        # 挑小时侧或日侧的那一份——统计口径一字未改，只是不再算三遍。
        f = facts_cache.get(m) if facts_cache is not None else None
        if f is None:
            f = _build_row_facts(
                [r for r in by_model[m] if r.get("bucket", 0) >= 1],
                by_model[m], daily_by_model[m])
            if facts_cache is not None:
                facts_cache[m] = f
        # 行级样本数保持既有语义：本榜那批"两侧值同时非缺测"的配对样本数，与
        # "是否留在劈分设计里"无关（设计内家数不足的桶照样是这家被验证过的样本，
        # n 回答的是"这份分数有多厚的底子"，comparable 才回答"能不能横比"）。
        # 两条轨道的计数单位不同（小时对 vs 天对），总榜沿用历史约定：
        #   n = 逐小时温度对，n_precip = 日累计降水对；日最高/最低对另存 n_daily_days。
        if name == "daily":
            n_temp, n_rain, n_daily = f["n_temp_d"], f["n_rain_d"], f["n_temp_d"]
        elif name == "hourly":
            n_temp, n_rain, n_daily = f["n_temp_h"], f["n_rain_h"], None
        else:
            n_temp, n_rain, n_daily = f["n_temp_h"], f["n_rain_d"], f["n_temp_d"]
        n_all_leads, n_issues = f["n_all_leads"], f["n_issues"]
        days_temp, days_rain = f["days_temp"], f["days_rain"]
        h_temp, h_rain, d_temp, d_rain = (f["h_temp"], f["h_rain"],
                                          f["d_temp"], f["d_rain"])
        neff, neff_rain = neff_t_map.get(m), neff_r_map.get(m)
        score_raw = _fin(aligned["composite"][i], 2)
        if (SCORE_SCHEME in SKILL_SCHEMES):
            # 总榜的 score/temp/precip 三列是 R 与 R 的两维分解；
            # temp_skill/precip_skill 另行保留绝对技能分（§02 同尺）。
            t_score = _fin(aligned["temp_contrib"][i], 2)
            p_score = _fin(aligned["precip_contrib"][i], 2)
            t_skill = _fin(aligned["temp_score"][i], 2)
            p_skill = _fin(aligned["precip_score"][i], 2)
        else:
            t_score = _fin(aligned["temp_score"][i], 2)
            p_score = _fin(aligned["precip_score"][i], 2)
            t_skill = p_skill = None
        # ---- skill-v7 发布语义：无证据 ≠ 平均 ----
        # 计算层的 50 是中性占位（保证 R = t + p − 50 可加）；发布层若该维
        # 证据份额不足，就发布 null（页面 —），绝不把占位 50 当成"表现中等"。
        basis = None
        ev_share_t = ev_share_p = None
        if False:
            ev_share_t = (float(share_t[i]) if share_t is not None else 0.0)
            ev_share_p = (float(share_p[i]) if share_p is not None else 0.0)
            min_ev = float(SCORE_PUBLISH_MIN_EVIDENCE)
            t_ok = t_score is not None and ev_share_t >= min_ev
            p_ok = p_score is not None and ev_share_p >= min_ev
            if t_score is not None and not t_ok:
                t_score, t_skill = None, None
            if p_score is not None and not p_ok:
                p_score, p_skill = None, None
            basis = ("both" if (t_ok and p_ok) else
                     "temp_only" if t_ok else
                     "precip_only" if p_ok else "none")
            if basis == "none":
                score_raw = None
        elif (SCORE_SCHEME in SKILL_SCHEMES):
            # v8：综合分只在**两维都有已发布证据**时成立。单维分不是综合分
            #（MSN 教训），只作为该维的可见分数保留，不参与综合名次。
            ev_share_t = (float(share_t[i]) if share_t is not None else 0.0)
            ev_share_p = (float(share_p[i]) if share_p is not None else 0.0)
            min_ev = float(SCORE_PUBLISH_MIN_EVIDENCE)
            t_meas = bool(np.isfinite(mat["temp_score"][i]).any())
            p_meas = bool(np.isfinite(mat["precip_score"][i]).any())
            t_ok = t_meas and ev_share_t >= min_ev
            p_ok = p_meas and ev_share_p >= min_ev
            if not t_ok:
                t_score, t_skill = None, None
            if not p_ok:
                p_score, p_skill = None, None
            basis = ("both" if (t_ok and p_ok) else
                     "temp_only" if t_ok else
                     "precip_only" if p_ok else "none")
            if basis != "both":
                score_raw = None
        ev = (rain_evidence or {}).get(m) or {}
        cells_h, cells_d = (cells_in_design or {}).get(m, (None, None))
        cells_shown = [c for c in (cells_h, cells_d) if c is not None]
        gate = (gate_info or {}).get(m) if gate_info else None
        if gate is not None:
            need_cells = int((gate_limits or {}).get("need_cells", min_board_cells))
            need_days = int((gate_limits or {}).get("need_days", 7))
            need_block_days = int((gate_limits or {}).get("need_block_days", 5))
            need_events = int((gate_limits or {}).get("need_events", 8))
            need_rain_days = int((gate_limits or {}).get("need_rain_days", 3))
            # 方案 A：达标源拿正式分数/名次/CI；未达标源**不发布分数**
            #（不设参考分通道）。设计外（row_keep=False）的源同样不可比。
            # v7：两维证据份额都够才要求两列齐备；只有一维有证据时按
            # composite_basis 显式标注（不再静默把单维分冒充综合分）。
            if False:
                qualified = bool(gate.get("qualified")) and bool(row_keep[i]) \
                    and score_raw is not None and basis in (
                        "both", "temp_only", "precip_only")
            elif (SCORE_SCHEME in SKILL_SCHEMES):
                # 单维可见但不参与综合名次；这是"综合分"与"单维分"的分界线。
                qualified = bool(gate.get("qualified")) and bool(row_keep[i]) \
                    and score_raw is not None and basis == "both"
            else:
                qualified = bool(gate.get("qualified")) and bool(row_keep[i]) \
                    and score_raw is not None and t_score is not None \
                    and p_score is not None
            score = score_raw if qualified else None
            rain_short = bool(gate.get("rain_short")) and not qualified
            ev_note = str(gate.get("note") or "样本积累中")
            ev_short_note = str(gate.get("short") or ev_note)
            cells_short = (not qualified
                           and int(gate.get("best_cells") or 0) < need_cells)
        else:
            # 旧路径（历史调用点/测试）：保留 2026-10-25 之前的门槛行为
            cells_short = bool(
                score_raw is not None and cells_shown
                and any(c < min_board_cells for c in cells_shown))
            if name == "all":
                tracks = tuple(t for t, c in (("hourly", cells_h), ("daily", cells_d))
                               if c and c > 0)
            else:
                tracks = (name,)
            if score_raw is None and not (ev.get("rain_events_h")
                                          or ev.get("rain_days_d")):
                rain_short, ev_note = False, "样本积累中"
            else:
                rain_short, ev_note = _rain_evidence_note(
                    name, ev, min_board_rain_events, min_board_rain_days,
                    thr_hourly, thr_daily, tracks=tracks or None)
            score = None if rain_short else score_raw
            ev_short_note = ("降水证据不足（"
                             f"{ev.get('rain_events_h', 0)}/{ev.get('rain_days_d', 0)}）"
                             if rain_short else
                             (f"入设计格子不足（{'/'.join(str(c) for c in cells_shown)}）"
                              if cells_short else "样本积累中"))
            if cells_short:
                gap = "、".join(str(c) for c in cells_shown)
                ev_note = ((ev_note + "；") if rain_short else "") + \
                    f"入设计格子不足（{gap} < {min_board_cells}）"
            if qualified_of is not None:
                qualified = qualified_of(name, i, m, score, t_score, p_score,
                                         bool(row_keep[i]), ev)
            else:
                qualified = bool(score is not None and row_keep[i])
        # 覆盖时效按**本榜口径**取数（第四轮 P3-b），且**按维拆开**（2026-10）：
        # "覆盖"回答的是"这家实际参与计算的样本最远到了第几天"——温度维与降水
        # 维的答案可以不同（典型：星图逐日产品把温度维带到第 16 天、降水维只有
        # 逐小时聚合的 5 天），单一数字必然谎报其中一维。lead_days 取两维最远值
        # （与名词词典"实际参与计算的样本最长覆盖到提前第几天"一致），
        # lead_temp_days / lead_rain_days / rain_days 逐维披露，页面在两维不一致
        # 时括注。旧口径的日榜 lead_days 实际数的是**降水**天（与 rain_days 重复），
        # 温度维的延伸完全不可见——读者看到"15 天逐日源只显示覆盖 5 天"的根源。
        if name == "hourly":
            lead_temp, lead_rain = h_temp, h_rain
        elif name == "daily":
            lead_temp, lead_rain = d_temp, d_rain
        else:  # 总榜跨两条轨道：同一维取两轨的最远（单位同为"天"）
            lead_temp, lead_rain = (_max_or_none(h_temp, d_temp),
                                    _max_or_none(h_rain, d_rain))
        row = _board_row(
            m,
            {"acc2": _fin(aligned["acc2"][i]), "rmse": _fin(aligned["rmse"][i], 3),
             "acc1": _fin(aligned["acc1"][i]), "mae": _fin(aligned["mae"][i], 3),
             "mbe": _fin(aligned["mbe"][i], 3), "r": _fin(aligned["r"][i], 3),
             "slope": _fin(aligned["slope"][i], 3),
             "mbe_bdisp": _fin(aligned["mbe_bdisp"][i], 3),
             "r_anom": _fin(aligned["r_anom"][i], 3),
             "n": n_temp},
            {"ts": _fin(aligned["ts"][i], 3), "ets": _fin(aligned["ets"][i], 3),
             # _board_row 按原始桶键取数并自行改名（acc → accr），这里传原始键
             "acc": _fin(aligned["accr"][i]), "pod": _fin(aligned["pod"][i]),
             "far": _fin(aligned["far"][i]), "bias": _fin(aligned["bias"][i], 3),
             "amt_mae": _fin(aligned["amt_mae"][i], 3),
             "amt_bias": _fin(aligned["amt_bias"][i], 3),
             "grade_ets": _fin(aligned["grade_ets"][i], 3),
             "amt_skill": _fin(aligned["amt_skill"][i], 3),
             "ord_skill": _fin(aligned["ord_skill"][i], 3),
             "n": n_rain},
            score=score,
            temp_score=t_score, precip_score=p_score,
            temp_skill=t_skill, precip_skill=p_skill,
            # v7 证据发布语义：null 的含义是"本期没有足够证据"，
            # 不是"表现中等"；页面据此显示 — 与原因。
            temp_basis=("measured" if t_score is not None else
                        ("no_evidence" if False else None)),
            precip_basis=("measured" if p_score is not None else
                          ("no_evidence" if False else None)),
            temp_evidence_share=(None if ev_share_t is None
                                 else round(float(ev_share_t), 3)),
            precip_evidence_share=(None if ev_share_p is None
                                   else round(float(ev_share_p), 3)),
            composite_basis=basis,
            n=n_temp, n_precip=n_rain, n_eff=neff, n_eff_rain=neff_rain,
            # 日榜那半截的样本数（总榜才有，与 n 分开披露，单位不同不相加）
            n_daily_days=n_daily,
            # 全 lead 的配对数（含起报当日）：明细口径核对用，不参与名次
            n_all_leads=n_all_leads,
            n_buckets=int(np.isfinite(
                mat["rank_score" if (SCORE_SCHEME in SKILL_SCHEMES) else "composite"][i]).sum()),
            lead_days=_max_or_none(lead_temp, lead_rain),
            rain_days=lead_rain,
            lead_temp_days=lead_temp,
            lead_rain_days=lead_rain,
            n_days=len(days_temp | days_rain),
            # 降水维单独的验证日数（前端"验证日数"列的括号注）：日累计降水的
            # 样本日与逐小时温度的样本日可能不同（补位/覆盖差异），分开披露
            n_days_rain=len(days_rain),
            n_issues=n_issues,
            comparable=bool(row_keep[i]),
            qualified=qualified,
            # 降水事件证据量（2026-10-23）：独立（站,时刻）/（站,日）事件数，
            # 未达标者附具体原因；分块榜的"有效块"证据见 gate_* 字段。
            rain_events_h=ev.get("rain_events_h"),
            rain_events_fcst_h=ev.get("rain_events_fcst_h"),
            rain_days_d=ev.get("rain_days_d"),
            rain_days_fcst_d=ev.get("rain_days_fcst_d"),
            rain_evidence_short=rain_short,
            # 入设计格子数（全窗口设计；分块门槛看"单块内格子数" gate_*）
            n_cells_hourly_design=cells_h,
            n_cells_daily_design=cells_d,
            n_cells_design=(sum(cells_shown) if cells_shown else None),
            min_board_cells=(need_cells if gate is not None else min_board_cells),
            cells_short=cells_short,
            evidence_note=ev_note,
            evidence_short=ev_short_note,
            # ---- 分块门槛披露（方案 A）：读者的"为什么还没分"直接读数 ----
            gate_days=(int(gate.get("days") or 0) if gate is not None else None),
            gate_best_days=(int(gate.get("best_days") or 0) if gate is not None else None),
            gate_best_cells=(int(gate.get("best_cells") or 0) if gate is not None else None),
            gate_best_events=(int(gate.get("best_events") or 0) if gate is not None else None),
            gate_valid_block=(gate.get("valid_block") if gate is not None else None),
            gate_need_days=(need_days if gate is not None else None),
            gate_need_block_days=(need_block_days if gate is not None else None),
            gate_need_events=(need_events if gate is not None else None),
            gate_need_rain_days=(need_rain_days if gate is not None else None),
            # 四个（分辨率 × 维度）的有效样本量逐项披露：门槛各有各的单位，
            # 读者要能自己核对"这一家到底在哪一维度上还没攒够"
            **neff_detail[m],
            **((model_issue or {}).get(m) or {}),
        )
        rows.append(row)
    return rows


def _valid_lead_days(recs: list[dict], ka: str, kb: str) -> int | None:
    """温度轨道覆盖时效：实际参与指标计算的样本（两侧值同时非缺测）的最长 lead，
    向上取整到天。collect 对"有观测但值为 null"的时刻也生成 record——旧实现
    用全量 records 的 max(lead) 会把序列尾部的 null 段虚报成覆盖（P1-1）。"""
    leads = [r["lead"] for r in recs if r[ka] is not None and r[kb] is not None]
    return math.ceil(max(leads) / 24) if leads else None


def _valid_rain_days(recs: list[dict]) -> int | None:
    """降水轨道覆盖时效：按天样本里两侧同时非缺测的最长日偏移。"""
    offs = [r["offset"] for r in recs
            if r["rain_obs"] is not None and r["rain_fcst"] is not None]
    return max(offs) if offs else None


def _valid_daily_temp_days(recs: list[dict]) -> int | None:
    """按天轨道的温度覆盖时效：日最高与日最低**两对**同时非缺测的最长日偏移。

    为什么要求两对齐备：日榜温度维的得分（daily_temp_score）是 max/min 两量
    缺一即缺——只报最高不报最低的源在那一天根本没有温度维结论，把它数进
    覆盖就是虚报。典型如中科星图：逐日产品把温度维带到第 16 天而降水维止于
    逐小时的第 5 天，覆盖时效必须把"这家实际被验证到了多远"如实说出来。
    """
    offs = [r["offset"] for r in recs
            if r["temp_max_obs"] is not None and r["temp_max_fcst"] is not None
            and r["temp_min_obs"] is not None and r["temp_min_fcst"] is not None]
    return max(offs) if offs else None


def _max_or_none(*vals: int | None) -> int | None:
    """多值取最大，全 None 才 None（覆盖时效按维取最远）。"""
    got = [v for v in vals if v is not None]
    return max(got) if got else None


def _model_status(models: list[str], snapshots: dict,
                  station_ids: list[str]) -> dict[str, str]:
    """各源的数据接入状态（P2-3）："ok" 有快照；"no_data" 已配置但从未产出数据。

    读者看到榜单末尾一个 0 分的源，无法区分"它报得差"和"它压根没数据"
    （fuxi_det 需 FUXI_DATA_TOKEN，未配置时就是后者）——状态必须显式标注。
    """
    out = {}
    for m in models:
        have = any(snapshots.get((sid, m)) for sid in station_ids)
        out[m] = "ok" if have else "no_data"
    return out


def _snapshot_quality(models: list[str], snapshots: dict) -> dict[str, dict]:
    """各源快照的序列完整性（P2-2）：残缺快照计数与中位序列长度。

    抓取中断/接口限流会留下"只有几十个小时"的残缺快照（实测 MSN 25~240 条
    剧烈波动）。它们仍会入库参与评估，虽然只影响名义样本量（n_eff 已处理），
    但"这家的数据有多少是残的"应当可见——否则读者会把样本量当成可靠性。
    判定：序列长度 < 该源中位长度 70% 记为残缺。
    """
    out: dict[str, dict] = {}
    for m in models:
        lens = []
        for (_sid, smodel), snaps in snapshots.items():
            if smodel != m:
                continue
            for snap in snaps:
                times = snap.get("hourly_time")
                if isinstance(times, list):
                    lens.append(len(times))
        if not lens:
            continue
        ordered = sorted(lens)
        median = ordered[len(ordered) // 2]
        truncated = sum(1 for L in lens if L < 0.7 * median)
        out[m] = {"snapshots": len(lens), "median_len": median,
                  "min_len": ordered[0], "truncated": truncated}
        if truncated:
            _warn_data_quality(
                f"truncated|{m}",
                "源 %s 有 %d/%d 份残缺快照（序列长度 < 中位 %d 的 70%%，最短 %d）",
                m, truncated, len(lens), median, ordered[0])
    return out


def _score_trend(models, track_sources, hourly_lead_days,
                 daily_max_offset, daily_track_weight: float = 0.5) -> dict:
    """各口径的"得分随时效衰减"：{track: {overall/temp/precip: {m: {bk: 分}}}}。

    track = hourly / daily（两条分辨率轨道各一份）+ all（小时与日综合）。
    与各自的榜单共用同一套桶得分——榜单与趋势图永不分叉。两条轨道分开出：
    此前趋势图上的那条"综合分"同时含着逐小时温度和日累计降水，读者无法分辨
    衰减来自哪条分辨率；现在小时榜与日榜各有一条自己的曲线。

    "all"（综合口径）与综合天榜（_combined_day_boards）完全同式：同一提前天数上
    小时榜与日榜按 1:daily_track_weight（缺省 2:1）合成（两轨缺一即缺）；
    天数取两轨的较小者，单轨延伸出去的天数挤不进综合——与综合天榜同一条纪律。
    """
    trend: dict = {}
    for track in TRACKS:
        src = track_sources[track]
        days = hourly_lead_days if track == "hourly" else daily_max_offset
        temp_src, precip_src = src["temp"], src["precip"]
        absent = {m: _series_absent_families(temp_src.get(m) or {},
                                              precip_src.get(m) or {}, track)
                  for m in models}
        block: dict[str, dict] = {"overall": {}, "temp": {}, "precip": {}}
        for m in models:
            for key in block:
                block[key][m] = {}
            for b in range(1, days + 1):
                bk = f"{b}d"
                t = temp_src[m].get(bk) or {}
                p = precip_src[m].get(bk) or {}
                ts = (daily_temp_score(t, absent_families=absent[m])
                      if track == "daily"
                      else temp_score(t, absent_families=absent[m]))
                ps = precip_score(p, absent_families=absent[m], track=track)
                # 趋势图是展示层：与榜单行同一套 display_* 映射，两者永不分叉。
                block["temp"][m][bk] = display_dim_score(ts)
                block["precip"][m][bk] = display_dim_score(ps)
                # 缺一即缺，与 track_cells 同纪律（审查 P1-5）。
                # 这里必须是 _mean2 而不是 _mean_or_none：后者在降水维缺测时会把
                # 温度分原样输出成"综合分"，于是榜单写"无结论"的那一格，趋势图上
                # 却画出一条 86 分的综合曲线——恰好是本项目反复批判的"半个证据当
                # 整个用"。docstring 承诺"榜单与趋势图永不分叉"，靠的就是这一行。
                block["overall"][m][bk] = display_composite_score(
                    _composite_score(ts, ps))
        trend[track] = block

    # 综合口径（"all"）：与 _combined_day_boards 逐桶同式——维度分按维度合成
    # （温度分要求两轨温度齐备，降水分同理），格子综合分要求两轨两维四方齐备。
    days = min(hourly_lead_days, daily_max_offset)
    h_src, d_src = track_sources["hourly"], track_sources["daily"]
    absent_h = {m: _series_absent_families(h_src["temp"][m],
                                           h_src["precip"][m], "hourly")
                for m in models}
    absent_d = {m: _series_absent_families(d_src["temp"][m],
                                           d_src["precip"][m], "daily")
                for m in models}
    block: dict[str, dict] = {"overall": {}, "temp": {}, "precip": {}}
    for m in models:
        for key in block:
            block[key][m] = {}
        for b in range(1, days + 1):
            bk = f"{b}d"
            ts_h = temp_score(h_src["temp"][m].get(bk) or {},
                              absent_families=absent_h[m])
            ps_h = precip_score(h_src["precip"][m].get(bk) or {},
                                absent_families=absent_h[m], track="hourly")
            ts_d = daily_temp_score(d_src["temp"][m].get(bk) or {},
                                    absent_families=absent_d[m])
            ps_d = precip_score(d_src["precip"][m].get(bk) or {},
                                absent_families=absent_d[m], track="daily")
            block["temp"][m][bk] = display_dim_score(
                _track_mean(ts_h, ts_d, daily_track_weight))
            block["precip"][m][bk] = display_dim_score(
                _track_mean(ps_h, ps_d, daily_track_weight))
            block["overall"][m][bk] = display_composite_score(_track_mean(
                _composite_score(ts_h, ps_h), _composite_score(ts_d, ps_d),
                daily_track_weight))
    trend["all"] = block
    return trend


def build_report(station_ids, models, eval_cfg, start_dt, end_dt,
                 period_label: str, is_monthly: bool = False) -> dict:
    """构建报告：评分参数装载与全部重算在**同一把锁**内完成。

    实现体是 `_build_report_unlocked`（原函数逐行不变）；这层包装只负责把
    "装载 config 的 λ / gain / 门槛 + 用它们算完整份报告"变成临界区。没有它，
    同进程并发构建（服务化、并行测试、边渲染边重算）会交错修改模块级评分参数，
    产出无法从任何一份 meta 复算的混合口径报告。

    ---- 结果级物化（2026-12 性能轮）----
    `build_report` 是一个**纯函数**：它的全部输入是（窗口, 站/模型集合, 评分配置,
    data/ 下的文件内容, 代码）。`meta.generated_at` 取的是 `floor_to_hour(end_dt)`
    而不是墙钟，所以同一批输入必然产出同字节的结论——这一点由 `tests/baseline`
    的 golden 对拍长期锁定。

    既然输出是输入的纯函数，而每天三次的报告里输入几乎不变（新增几十份快照），
    那么"重算 93 个有效日"本身就是重复劳动。于是这里做**内容寻址的结果缓存**：
    键 = 窗口 + 集合 + 配置 + 数据文件清单指纹 + 源码指纹；命中直接反序列化。

    纪律（三条都不许松）：
      * 键里包含**源码指纹**：改任何一行评分/配对代码，缓存立刻失效；
      * 键里包含**数据清单指纹**（路径 + 大小 + mtime_ns）：任何新增/回改/
        替换都会失效；宁可误 miss 多算一次，绝不误命中给旧结论；
      * `WEATHER_EVAL_NO_RESULT_CACHE=1` 可整体关闭（CI 对拍、审计复算用它）。
    """
    cache_key = None
    if _result_cache_enabled():
        try:
            cache_key = _report_cache_key(station_ids, models, eval_cfg,
                                          start_dt, end_dt, period_label,
                                          is_monthly)
        except Exception as exc:                  # pragma: no cover - 兜底
            logger.warning("结果缓存键计算失败，本轮全量重算：%s", exc)
            cache_key = None
        if cache_key is not None:
            from .storage import load_json_cache
            hit = load_json_cache("report", cache_key, max_entries=6)
            if isinstance(hit, dict) and hit.get("_cache_schema") == \
                    _REPORT_CACHE_SCHEMA and isinstance(hit.get("report"), dict):
                logger.info("报告结果缓存命中（%s…），跳过全量重算", cache_key[:12])
                return hit["report"]
    with _SCORE_PARAMS_LOCK:
        report = _build_report_unlocked(
            station_ids, models, eval_cfg, start_dt, end_dt,
            period_label, is_monthly=is_monthly)
    if cache_key is not None:
        from .storage import save_json_cache
        save_json_cache("report", cache_key,
                        {"_cache_schema": _REPORT_CACHE_SCHEMA, "report": report},
                        max_entries=6)
    return report


# 结果缓存 schema 号：结论结构一变就加一（旧缓存自然不再被认作命中）。
_REPORT_CACHE_SCHEMA = "report-cache-v1"
_REPORT_CACHE_DISABLE_ENV = "WEATHER_EVAL_NO_RESULT_CACHE"
_SOURCE_DIGEST: str | None = None


def _result_cache_enabled() -> bool:
    import os as _os
    return not str(_os.environ.get(_REPORT_CACHE_DISABLE_ENV, "")).strip()


def _source_tree_digest() -> str:
    """`src/weather_eval` 全部源码 + 模板 + `config/` 的内容指纹（进程内只算一次）。

    为什么取整棵树的**内容**而不是 `inspect.getsource` 的那批函数：结果缓存的
    失效边界必须覆盖"任何可能改变报告字节的代码"，而 `collect`、`_preload`、
    排序、渲染前的组装都在别的函数里。内容哈希约 2 MB，一次 ~5 ms——比一次
    误命中便宜六个数量级。

    `config/` 必须在里面：`meta.provenance.code_dirty` 的判定范围正是
    `git status -- src config`，配置改动会翻转它；若只哈希 `src/`，一份在干净
    工作区产出的缓存会在配置被改后继续自称 `code_dirty: false`。
    """
    global _SOURCE_DIGEST
    if _SOURCE_DIGEST is not None:
        return _SOURCE_DIGEST
    import hashlib
    from pathlib import Path as _Path
    pkg = _Path(__file__).resolve().parent
    roots = [(pkg, pkg), (pkg.parents[1] / "config", pkg.parents[1])]
    h = hashlib.sha256()
    for base, rel_base in roots:
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in (".py", ".j2", ".yaml", ".yml",
                                                  ".json", ".toml"):
                continue
            h.update(str(p.relative_to(rel_base)).encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    _SOURCE_DIGEST = h.hexdigest()[:32]
    return _SOURCE_DIGEST


def _report_cache_key(station_ids, models, eval_cfg, start_dt, end_dt,
                      period_label: str, is_monthly: bool) -> str | None:
    """结果缓存键：窗口 + 集合 + 配置 + 数据清单 + 源码指纹。"""
    import hashlib
    import json as _json
    from .storage import forecast_catalog_digest
    from .timeutil import iso as _iso
    payload = {
        "schema": _REPORT_CACHE_SCHEMA,
        "window": [_iso(start_dt), _iso(end_dt), str(period_label),
                   bool(is_monthly)],
        "stations": list(station_ids),
        "models": list(models),
        "eval": eval_cfg,
        "source": _source_tree_digest(),
    }
    try:
        blob = _json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return None
    h = hashlib.sha256(blob.encode("utf-8"))
    fc = forecast_catalog_digest()
    if fc is None:
        return None
    h.update(fc.encode("ascii"))
    obs = _obs_catalog_digest()
    h.update(obs.encode("ascii"))
    return h.hexdigest()


def _obs_catalog_digest() -> str:
    """`data/obs` 的清单指纹（与预报侧同款：路径 + 大小 + mtime_ns）。"""
    import hashlib
    from .storage import _root
    base = _root() / "obs"
    h = hashlib.sha256()
    rows: list[tuple[str, int, int]] = []
    if base.exists():
        for p in sorted(base.rglob("*.json")):
            try:
                st = p.stat()
            except OSError:
                continue
            rows.append((str(p.relative_to(base)), st.st_size, st.st_mtime_ns))
    for rel, size, mtime in sorted(rows):
        h.update(f"{rel}\0{size}\0{mtime}\n".encode("utf-8"))
    return h.hexdigest()
