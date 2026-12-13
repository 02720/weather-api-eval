"""墨迹天气官网天气接口预报快照器。

数据源：https://www.moji.com/zh-CN 页面自身调用的内部 JSON 接口（2026-12-13
线上实测；由 Nuxt 运行时配置 + 前端 JS 分块逆向得到，无官方开放平台契约、
无需 API Key / Token）：

  GET https://wwwapi.moji.com/app-api/cms/official-website/getCityWeatherAndIndex
      ?lat={lat}&lon={lon}       # 只传坐标；**绝不能带 cityId**（实测 cityId 会压过坐标）
      → data.current    实况/分析块（**本源绝不使用**：观测另有编排，且把实况
                        当预报入库等于事后诸葛亮）
      → data.hourly     逐小时预报 25 点（首点=数据更新所在整点，覆盖约 24h）
      → data.daily      逐日预报 16 条（**首条是昨天**；今天起 15 条）
  GET https://wwwapi.moji.com/app-api/cms/official-website/getCityData
      ?lat={lat}&lon={lon}
      → data.city       坐标解析到的最近行政区（id/name/latitude/longtitude）
                        ——仅用于身份披露与吸附距离，失败不阻断天气快照

─────────────────────────────────────────────────────────────────────
关键契约（2026-12-13 线上实测；非官方契约，改版即可能失效，改动前必须复核）
─────────────────────────────────────────────────────────────────────
1. ── 只吃预报块，实况块一个字段都不进快照 ──
   `data.current` 是实况/分析（`obs_time` 是观测时刻，`precip_1h` 是过去 1 小时
   降水量），不是预报。本项目的地基是"预报必须在实况之前封存"；把 current
   里的数值当预报会直接制造 hindsight 污染，且从分数上完全看不出来。快照只由
   `data.hourly` 与 `data.daily` 构造。

2. ── 坐标寻址：lat/lon 是唯一地址参数，cityId 绝不能传 ──
   主天气接口有三种参数形态，实测优先级是 **cityId > lat/lon**：
     * `cityId=2&lat=23.4783&lon=111.304` → 返回北京（cityId 压过坐标）；
     * 只传 `lat/lon` → 按坐标解析到最近行政区（梧州站 → 万秀区 285163、
       博白 → 845、平南 → 839、万宁 → 1025）。
   因此本 provider 的天气请求只传站点经纬度，**绝不带 cityId**——否则
   "改为坐标寻址"只是形式，实际仍被配置的 cityId 覆盖。
   坐标解析粒度是**行政区**（不是精细格点）：站点坐标与解析到的行政区 ID
   返回同一套数据（实测 lat/lon 站址 == cityId=285163）；偏出行政区（如梧州站
   东北约 20km → 苍梧县 811）序列就不同。
   **行政区口径的数据形态可能与市级口径不同**：2026-12-13 16:10 实测万秀区
   逐小时前 6 小时恒为 15°C，而同一时刻梧州市（cityId=809）是 14→19→18…
   的日变化曲线。接入层照实入库、由观测评估判定优劣，**绝不为了曲线好看而
   回退 cityId**——那会把"选一个更好看的行政区"变成隐式的数据挑选。
   getCityData 只用于回显解析到的行政区名/坐标并计算 haversine 吸附距离
   （实测 1.8~8.5 km），失败不阻断天气快照（预报值不依赖它，快照错过无法
   追补）；快照不再需要 `moji_city_id` 配置。距离 >50km 时在 issue_notes
   里额外告警（坐标可能落在无城市覆盖的偏远区域），但不阻断。

3. ── 时间语义：三重声明互证，单值小时不补零 ──
   逐小时条目同时携带 `predict_time`（"YYYY-MM-DD HH:MM:SS" 北京墙钟）、
   `predict_date`（自然日）与 `predict_hour`（0~23 整数）。实测 `predict_time`
   的**小时位不补零**（如 "2026-12-14 0:00:00"），解析必须接受 1~2 位小时。
   三个声明必须逐点一致；任一缺位/形态漂移/对不齐 → 该点跳过并计数。若契约
   整体漂移（如换 UTC），全部点跳过 → 0 点 → 空快照拒绝（响亮失败）。

4. ── 起报锚点：数据更新时间下取整，且不早于逐小时轴首点 ──
   逐小时条目自带 `update_time`（同一份响应内实测恒相同）。它**不是**模式轮次，
   而是产品数据更新时间——与 MSN 的 lastUpdated 同构：本源刷新频率高于逐小时，
   锚点实质上接近抓取时刻，声明时效会系统性长于真实时效。故：
     * `issue = max(轴首点, floor_hour(min(update_time)))`；
     * `issue_source = "data_updated"`（`issue_anchor_field = "hourly[].update_time"`），
       原始字段全文写入 `issue_raw` / `last_updated`；
     * update_time 全部缺失时退回轴首点，`issue_source = "axis_start"`。
   为什么不是直接用轴首点：实测上海 15:05 抓取时数据更新停在 14:45、轴首点为
   14:00（首点=更新所在整点，不保证等于抓取整点）。若 update_time 已跨到下一
   整点（如 15:45 发布、轴首点仍是 14:00），直接用 14:00 会把 15:00 当作
   lead 1——而 15:00 的数值其实在 15:45 已被修订过，属于事后信息。取
   max(轴首点, floor(update_time)) 后，15:00 变成 lead 0（评估层丢弃），
   16:00 才是 lead 1，物理语义正确。

5. ── 逐点"事后修订"闸门：update_time 不早于有效时刻的未来点必须丢弃 ──
   第 4 条只保证锚点不早于**最早**一次更新。若同一响应混了多个 update_time，
   某个未来时刻可能在它自己过点之后才被更新（nowcast/修订值）。逐点再校验：
   `update_time >= 该点有效时刻` 的未来点按"事后修订"丢弃并计数（lead 0 的点
   照常保留，评估层会丢）。没有这道闸门，混版本响应会把 hindsight 静默喂进
   评分，且分数只会显得更好。

6. ── 逐小时视野只有 25 点（约 24h），这是产品事实而非接入缺陷 ──
   首点=数据更新所在整点，向后铺 24 个整点；lead 0 评估层丢弃，可评 lead
   1..24h。总榜"覆盖时效"列会如实显示约 1 天，跨源比较时必须计入该差异。
   原生 1h 产品缺某个整点即留真实缺口，**绝不插值**（逐点配对天然跳过缺口）。

7. ── 逐日列表首条是昨天，真预报从今天起 15 条 ──
   实测 `daily` 恒为 16 条：昨天 + 今天 + 未来 14 天。昨天那条是官网日历组件
   的回看项（update_time 也是昨天的），按 `predict_date < 起报日` 一律排除；
   过滤后首日必须等于起报日（否则疑似请求跨日界/契约漂移，整块丢弃并留痕）。
   可评 offset 1..14（offset 0 是今天，评估层不评）。

8. ── 降水口径：逐小时按 (t−1h, t] 假设；逐日按自然日 24h 累计假设 ──
   逐小时 `qpf` 实测为逐小时量级（上海 2026-12-13 样本 0.2~3.0mm，非自起报
   累计），单位 mm；窗口方向接口未说明，单份快照也无法判定，按国内业务惯例
   与观测 `rain@t`=(t−1h, t] 的配对方式假设为**结束于 t 的 1 小时累计**入库
   （同彩云/和风/AccuWeather/最美天气的处置原则），待雨季按 README「降水口径」
   的 −1/0/+1h 平移标定法复核。
   逐日 `qpf` 实测与天气现象同日量级一致（上海今日中雨/小雨 26.5mm），按
   **北京时自然日 24h 累计**假设入库；日界窗口接口未说明，日产品与逐小时聚合
   的固有差异由报告 `rain_src="daily"` 路径单独披露。`pop` 是概率百分数，
   **绝不**折算成 mm。

9. ── 温度是整数摄氏度，必须显式披露量化误差 ──
   2026-12-13 抽样 11 城 627 个逐小时/逐日温度值，全部为整数（无 0.5 小数）。
   整数摄氏度自带约 ±0.5°C 量化误差，RMSE/±1°C 准确率等指标相对小数温度的源
   存在系统性劣势。快照写 `quantized_temp: True`，报告口径注记会像 MSN 一样
   展示该标记。

10. ── 逐日块是延长线，失败绝不拖垮逐小时主干 ──
   逐小时是评估主干，逐日只是按天评估的补位（见 forecast/base.py）。同一响应
   里的 daily 缺失/畸形/过滤后为空时，只丢弃逐日块并写 issue_notes，不阻断
   逐小时快照入库（快照错过即无法追补）。

11. ── 非物理值与占位哨兵一律按缺测，绝不伪装成 0 ──
   温度 ±100℃ 之外、降水负值、降水 ≥999mm（占位哨兵）与 >2000mm（物理上界）
   一律 None 并计数。逐小时数组的写路径还会按 snapshot_meta.FCST_PLAUSIBLE
   再洗一遍（温度 −90~60℃、降水 0~2000mm），两层判据同源、不冲突。

12. ── 失效形态与请求头 ──
   业务失败以 `code != 0` 表达（如坐标越界的 code=10）；HTTP 200 + 空
   hourly 同样按确定性失败处理（空快照会被同 issue 幂等键永久锁死）。接口
   要求 `x-Language: zh-CN`、`Content-Type: application/json`，建议带
   Referer/UA；仓库统一 UA 实测 200，且由 tests/test_provider_contract.py
   钉住与 http.DEFAULT_UA 一致。403/风控属确定性失败，不重试。

已知风险：无官方契约的公开网页接口，改版即可能失效（失败只影响该源，不阻断
其他源）；最危险的三种失效形态——"把 current 当预报"、"把昨天当今天"、
"混版本的事后修订"——都已转为显式过滤/计数/响亮失败，绝不静默落库。另有
一条本项目特有的陷阱：**把 cityId 混进坐标请求**会让城市 ID 静默压过站点
坐标，返回行政区级而非站点坐标解析的数据；实现以"天气请求只允许 lat/lon"为
不变量，并由测试机器校验。
"""
from __future__ import annotations

import logging
import math
import re
from datetime import date, datetime
from typing import Any

import requests

from .base import ForecastProvider
from .http import (
    DEFAULT_TIMEOUT as HTTP_DEFAULT_TIMEOUT,
    DEFAULT_UA,
    TimeBudget,
    request_with_retries,
)
from ..timeutil import floor_to_hour

logger = logging.getLogger(__name__)

BASE_URL = "https://wwwapi.moji.com/app-api"
WEATHER_PATH = "/cms/official-website/getCityWeatherAndIndex"
CITY_PATH = "/cms/official-website/getCityData"
HEADERS = {
    "User-Agent": DEFAULT_UA,
    "x-Language": "zh-CN",
    "Content-Type": "application/json",
    "Referer": "https://www.moji.com/",
}
SOURCE = "moji"
MODEL_NAME = "moji_v1"

# 实测产品形态：逐小时 25 点（首点=更新所在整点，约 24h）、逐日 16 条
# （昨天 + 今天 + 未来 14 天）。数量漂移只告警、不拒绝（视野扩展是好事）。
HOURLY_POINTS = 25
DAILY_POINTS = 16

# 非物理值哨兵：降水 ≥999mm 视为占位（同 cma_public/最美天气口径）、
# 温度 ±100℃ 物理上界、降水 2000mm 与 snapshot_meta.FCST_PLAUSIBLE 上限同源。
SENTINEL_MIN = 999.0
PRECIP_ABS_MAX = 2000.0
TEMP_ABS_MAX = 100.0

# `predict_time` / `update_time` 的实测形态："YYYY-MM-DD H:MM:SS"——小时位
# **不补零**（"2026-12-14 0:00:00"），故小时用 1~2 位匹配；分秒必须两位。
_RE_TIME = re.compile(r"^(\d{4})-(\d{2})-(\d{2}) (\d{1,2}):(\d{2}):(\d{2})$")
_RE_DAY = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


class MojiPayloadError(RuntimeError):
    """响应外壳/业务码/数据为空/形态漂移——确定性失败，重试无意义。"""


def _num(v: Any) -> float | None:
    """数值归一：非法/bool/NaN/inf → None，绝不把缺测伪装成 0。"""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def _temp(v: Any, stats: dict[str, int]) -> float | None:
    """温度归一：非物理值（±100℃ 之外）按缺测并计数。"""
    f = _num(v)
    if f is None:
        return None
    if abs(f) > TEMP_ABS_MAX:
        stats["temp_implausible"] = stats.get("temp_implausible", 0) + 1
        return None
    return f


def _precip(v: Any, stats: dict[str, int]) -> float | None:
    """降水归一：负值/占位哨兵/超物理上界按缺测并计数（同 cma_public 纪律）。"""
    f = _num(v)
    if f is None:
        return None
    # 先判更宽泛的物理上界，再判厂商占位哨兵：999.9 更像占位、2500 更像非物理值，
    # 两者都按缺测，但分开计数能让"契约漂移"与"脏数据"在日志里可区分。
    if f > PRECIP_ABS_MAX:
        stats["precip_implausible"] = stats.get("precip_implausible", 0) + 1
        return None
    if f >= SENTINEL_MIN:
        stats["sentinel"] = stats.get("sentinel", 0) + 1
        return None
    if f < 0:
        stats["negative"] = stats.get("negative", 0) + 1
        return None
    return f


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """haversine 大圆距离（km），量化城市级产品偏离站点的程度。"""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(6371.0 * 2 * math.asin(math.sqrt(a)), 3)


def check_envelope(payload: Any, endpoint: str) -> dict:
    """校验业务外壳（code=0 / rc.c=0），返回 payload。

    `code != 0` 是本源表达"参数不合法/越界/无数据"的唯一方式（实测坐标
    越界返回 code=10 + 空 data）。这类失败重试不会改变结果，故在调用侧
    直接上抛，绝不进入退避循环。
    """
    if not isinstance(payload, dict):
        raise MojiPayloadError(
            f"墨迹 {endpoint} 响应不是 JSON 对象: {str(payload)[:200]!r}")
    code = payload.get("code")
    # bool 是 int 的子类：False 会以 "== 0" 混成成功，必须先挡（同 spanDaysNew 的纪律）
    if isinstance(code, bool) or code not in (0, "0"):
        raise MojiPayloadError(
            f"墨迹 {endpoint} 业务码非 0: code={code!r} msg={payload.get('msg')!r} "
            f"rc={payload.get('rc')!r}")
    rc = payload.get("rc")
    if isinstance(rc, dict):
        rc_code = rc.get("c")
        if isinstance(rc_code, bool) or rc_code not in (0, "0", None):
            raise MojiPayloadError(
                f"墨迹 {endpoint} 响应 rc.c 非 0: rc={rc!r} msg={payload.get('msg')!r}")
    return payload


def _id_text(v: Any) -> str | None:
    """城市 ID 归一为可比较的文本：int/整值 float/非空字符串 → 文本，其余 None。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else None
    if isinstance(v, str) and v.strip():
        return v.strip()
    return None


def check_city_resolution(payload: Any) -> dict:
    """校验 getCityData 的坐标解析回显，返回 city 映射（契约第 2 条）。

    只校验结构：code=0、`data.city` 为映射、`id` 可归一为文本。**不再与配置的
    cityId 比对**——本源按坐标寻址，解析到哪个行政区由站点经纬度决定；回执
    仅用于身份披露（行政区名/坐标/吸附距离），调用方失败降级为"无城市名"，
    绝不因元数据端点失败而丢掉时间敏感的天气快照。
    """
    check_envelope(payload, "getCityData")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise MojiPayloadError(
            f"墨迹 getCityData 响应 data 缺失或非映射: {str(data)[:120]!r}")
    city = data.get("city")
    if not isinstance(city, dict):
        raise MojiPayloadError(
            f"墨迹 getCityData 响应缺 data.city（无法解析坐标归属）: {str(city)[:120]!r}")
    echoed = city.get("id")
    if _id_text(echoed) is None:
        raise MojiPayloadError(
            f"墨迹 getCityData 的 city.id 缺失或非法: {echoed!r}（契约可能已变化）")
    return city


def _parse_clock(v: Any) -> datetime | None:
    """解析 "YYYY-MM-DD H:MM:SS" 形态的北京墙钟；形态不符返回 None。"""
    m = _RE_TIME.match(str(v or ""))
    if not m:
        return None
    y, mo, d, h, mi, s = map(int, m.groups())
    try:
        return datetime(y, mo, d, h, mi, s)
    except ValueError:
        return None


def _point_time(entry: dict, stats: dict[str, int]) -> datetime | None:
    """解析一个逐小时条目的有效时刻，并让三个时间声明互证（契约第 3 条）。

    主锚：`predict_time`；交叉校验：`predict_date`（自然日）与 `predict_hour`
    （0~23 整数）。任一声明缺位/形态漂移/对不齐 → 跳过并计数。系统性漂移会让
    全部点跳过 → 0 点 → 调用方拒绝空快照（响亮失败，绝不静默错位 8 小时）。
    """
    t = _parse_clock(entry.get("predict_time"))
    if t is None:
        stats["bad_time"] = stats.get("bad_time", 0) + 1
        return None
    if (t.minute, t.second) != (0, 0):
        stats["non_hour"] = stats.get("non_hour", 0) + 1
        return None

    agree = True
    m = _RE_DAY.match(str(entry.get("predict_date") or ""))
    if not m or "-".join(m.groups()) != t.strftime("%Y-%m-%d"):
        agree = False
    ph = entry.get("predict_hour")
    if isinstance(ph, bool) or not isinstance(ph, (int, float, str)):
        agree = False
    else:
        try:
            if int(ph) != t.hour:
                agree = False
        except (TypeError, ValueError):
            agree = False
    if not agree:
        stats["time_disagreement"] = stats.get("time_disagreement", 0) + 1
        return None
    return t


def extract_hour_points(data: dict, stats: dict[str, int]
                        ) -> tuple[list[tuple[datetime, dict]], dict]:
    """`data` → ([(有效时刻, {temperature_2m, precipitation, update_time})], meta)。

    点列按时刻升序、按时刻去重（重复且数值不一致计入 conflicts——同一份响应
    混了两个版本必须可见）。返回空列表由调用方按"空快照"拒绝。
    """
    hours = data.get("hourly")
    if not isinstance(hours, list) or not hours:
        raise MojiPayloadError(
            f"墨迹响应 hourly 列表为空或非列表（无逐小时产品或接口契约已变化）: "
            f"{str(hours)[:120]!r}")

    points: dict[datetime, dict] = {}
    for entry in hours:
        if not isinstance(entry, dict):
            stats["malformed"] = stats.get("malformed", 0) + 1
            continue
        t = _point_time(entry, stats)
        if t is None:
            continue
        update = _parse_clock(entry.get("update_time"))
        if update is None:
            stats["bad_update_time"] = stats.get("bad_update_time", 0) + 1
        row = {
            "temperature_2m": _temp(entry.get("temp"), stats),
            "precipitation": _precip(entry.get("qpf"), stats),
            "update_time": update,
        }
        prev = points.get(t)
        if prev is not None:
            if (prev["temperature_2m"], prev["precipitation"]) != (
                    row["temperature_2m"], row["precipitation"]):
                stats["conflicts"] = stats.get("conflicts", 0) + 1
            continue
        points[t] = row

    ordered = sorted(points.items())
    update_values = sorted({r["update_time"] for _, r in ordered
                            if r["update_time"] is not None})
    meta = {
        "raw_count": len(hours),
        "update_values": update_values,
        "earliest_update": update_values[0] if update_values else None,
        "latest_update": update_values[-1] if update_values else None,
    }
    return ordered, meta


def choose_issue(points: list[tuple[datetime, dict]]
                 ) -> tuple[datetime, str, str]:
    """从点列选择起报锚点（契约第 4 条）。

    返回 `(issue, issue_source, issue_raw)`：
      * 有 update_time：issue = max(轴首点, floor(min(update_time)))，语义
        `data_updated`——本源刷新频率高于逐小时，锚点实质接近抓取时刻，必须
        按"疑似口径"披露；取 min 是对混版本的保守选择（配合逐点 nowcast 闸门，
        每条保留点仍保证"发布于有效时刻之前"）。
      * 无 update_time：退回轴首点，语义 `axis_start`。
    """
    axis_start = points[0][0]
    updates = [r["update_time"] for _, r in points if r["update_time"] is not None]
    if not updates:
        return axis_start, "axis_start", axis_start.strftime("%Y-%m-%dT%H:%M")
    anchor = floor_to_hour(min(updates))
    issue = max(axis_start, anchor)
    return issue, "data_updated", min(updates).strftime("%Y-%m-%d %H:%M:%S")


def extract_daily_block(data: dict, issue_day: date,
                        stats: dict[str, int]) -> list[tuple[str, dict]]:
    """`data` → [(自然日, {temp_max, temp_min, precipitation})]（升序、去重）。

    逐日列表首条实测是**昨天**（契约第 7 条）：早于起报日的条目一律排除并计数。
    数值按契约第 11 条清洗：温度 ±100℃、降水负值/≥999 占位/超 2000mm 均按
    缺测。`pop` 是概率，绝不折算成 mm。
    """
    daily = data.get("daily")
    if not isinstance(daily, list) or not daily:
        raise MojiPayloadError(
            f"墨迹响应 daily 列表为空或非列表（无逐日产品或接口契约已变化）: "
            f"{str(daily)[:120]!r}")
    stats["daily_raw"] = len(daily)

    days: dict[str, dict] = {}
    for entry in daily:
        if not isinstance(entry, dict):
            stats["daily_malformed"] = stats.get("daily_malformed", 0) + 1
            continue
        m = _RE_DAY.match(str(entry.get("predict_date") or ""))
        if not m:
            stats["daily_bad_day"] = stats.get("daily_bad_day", 0) + 1
            continue
        try:
            day = date.fromisoformat("-".join(m.groups()))
        except ValueError:
            stats["daily_bad_day"] = stats.get("daily_bad_day", 0) + 1
            continue
        if day < issue_day:
            stats["pre_issue_days"] = stats.get("pre_issue_days", 0) + 1
            continue
        row = {
            "temp_max": _temp(entry.get("temp_high"), stats),
            "temp_min": _temp(entry.get("temp_low"), stats),
            "precipitation": _precip(entry.get("qpf"), stats),
        }
        key = day.isoformat()
        prev = days.get(key)
        if prev is not None:
            if prev != row:
                stats["daily_conflicts"] = stats.get("daily_conflicts", 0) + 1
            continue
        days[key] = row
    return sorted(days.items())


class MojiProvider(ForecastProvider):
    """墨迹天气官网接口快照器：无需凭据，单模型快照 dict（逐小时 + 逐日块）。"""

    def __init__(self, timeout: int | tuple = HTTP_DEFAULT_TIMEOUT, retries: int = 3,
                 session: requests.Session | None = None):
        self.timeout = timeout
        self.retries = retries
        self.session = session or requests.Session()
        self._budget = TimeBudget()  # 单源单轮总预算（同其他 provider）

    # ------------------------------------------------------------------ 对外
    def fetch_snapshot(self, station: Any, models: list[str] | None = None) -> dict:
        # 预算是每站各自的额度：provider 实例被 CLI 在所有站点间复用，
        # 不重置会让第 1 站耗尽预算后，后续站全部零重试（同最美天气的处置）。
        self._budget.reset()
        lat, lon = float(station.lat), float(station.lon)
        notes: list[str] = []
        stats: dict[str, int] = {}

        # ---- 天气主接口：只传站点经纬度，绝不带 cityId（契约第 2 条）----
        # 实测 cityId 会压过坐标：cityId=2 + 梧州坐标 → 北京。带 cityId 的
        # "坐标寻址"是假坐标寻址，实际仍由行政区码决定数据。
        payload = self._request(WEATHER_PATH, {"lat": lat, "lon": lon})
        check_envelope(payload, "getCityWeatherAndIndex")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise MojiPayloadError(
                f"墨迹天气响应 data 缺失或非映射（lat={lat}, lon={lon}）: "
                f"{str(data)[:120]!r}")

        # ---- 行政区回显（契约第 2 条）：仅用于身份披露，失败不阻断快照 ----
        city_name: str | None = None
        city_id: str | None = None
        city_lat: float | None = None
        city_lon: float | None = None
        distance: float | None = None
        try:
            city_payload = self._request(CITY_PATH, {"lat": lat, "lon": lon})
            city = check_city_resolution(city_payload)
            city_name = city.get("name")
            city_id = _id_text(city.get("id"))
            # 注意：接口把 longitude 拼成 `longtitude`（官网契约如此），按原样
            # 解析，不要"纠正"——改正拼写会让坐标永远读不到且不报错。
            city_lat = _num(city.get("latitude"))
            city_lon = _num(city.get("longtitude"))
            if city_lat is not None and city_lon is not None:
                distance = _distance_km(lat, lon, city_lat, city_lon)
                if distance > 50.0:
                    notes.append(
                        f"坐标解析到的行政区中心距站点 {distance:.1f} km（>50km），"
                        "站点可能落在无城市覆盖的偏远区域；天气仍按坐标入库")
            else:
                notes.append(
                    "getCityData 未返回行政区经纬度，grid_* 退回站点坐标，"
                    "吸附距离无法计算（契约可能已变化）")
        except Exception as e:  # noqa: BLE001  元数据失败不阻断天气快照
            notes.append(
                f"getCityData 行政区回显不可用（{e}），本次快照仍按坐标入库，"
                "city_name/吸附距离留空")

        # ---- 逐小时主干（契约第 3/4/5/6 条）
        points, meta = extract_hour_points(data, stats)
        if not points:
            raise RuntimeError(
                f"墨迹天气站点 {station.id}（lat={lat}, lon={lon}）解析出 0 个有效"
                "逐小时时刻，拒绝入库空快照（空快照会被同 issue 幂等键永久锁死；"
                "若三重时间声明全部不一致，说明契约已漂移）")
        issue, issue_source, issue_raw = choose_issue(points)
        raw_points = points

        kept: list[tuple[datetime, dict]] = []
        for t, row in points:
            if t < issue:
                stats["pre_issue_points"] = stats.get("pre_issue_points", 0) + 1
                continue
            update = row["update_time"]
            # 逐点 nowcast 闸门（契约第 5 条）：在有效时刻当时或之后才发布的
            # 未来点不是预报。lead 0 保留（评估层会丢）。
            if t > issue and update is not None and update >= t:
                stats["nowcast_points"] = stats.get("nowcast_points", 0) + 1
                continue
            kept.append((t, row))
        if not any(t > issue for t, _ in kept):
            raise RuntimeError(
                f"墨迹天气站点 {station.id}（lat={lat}, lon={lon}）没有任何 lead>0 的"
                "有效预报点（全部被 nowcast/事后修订闸门丢弃），拒绝入库")
        points = kept

        # ---- 结构性哨兵（契约第 6/7/8/9 条）
        # 产品形态看**原始条目数**；过滤后的点数差异另算（否则"丢了一个事后
        # 修订点"会被误报成"产品只有 24 点"）。
        if meta["raw_count"] != HOURLY_POINTS:
            notes.append(
                f"逐小时轴原始 {meta['raw_count']} 点（实测恒为 {HOURLY_POINTS} 点），"
                "产品形态可能已变化")
        raw_gaps = [b for a, b in zip([t for t, _ in raw_points],
                                      [t for t, _ in raw_points][1:])
                    if (b - a).total_seconds() != 3600]
        if raw_gaps:
            notes.append(
                f"逐小时轴有 {len(raw_gaps)} 处缺口（原生 1h 产品缺点即缺口，"
                "已按真实缺口入库、绝不插值）")
        if len(points) != len(raw_points):
            notes.append(
                f"逐小时过滤后 {len(points)} 点（原始解析 {len(raw_points)} 点；"
                f"{len(raw_points) - len(points)} 个点位被起报锚点/事后修订闸门丢弃）")
        if stats.get("nowcast_points"):
            notes.append(
                f"{stats['nowcast_points']} 个未来时刻的 update_time 不早于其有效"
                "时刻（疑似延迟更新/混版本），已按缺测丢弃，绝不把事后修订当预报")
        if stats.get("pre_issue_points"):
            notes.append(
                f"{stats['pre_issue_points']} 个点位早于起报锚点，已丢弃"
                "（锚点取 update_time 下取整与轴首点的较晚者）")
        if len(meta["update_values"]) > 1:
            notes.append(
                f"逐小时条目含 {len(meta['update_values'])} 个不同的 update_time，"
                "锚点取最早者并逐点校验（混版本必须可见）")
        if any(r["update_time"] is None for _, r in points):
            notes.append(
                f"{sum(1 for _, r in points if r['update_time'] is None)} 个条目缺"
                "可解析的 update_time（起报锚点按轴首点或其余条目的最早更新）")
        if issue_source == "axis_start":
            notes.append(
                "逐小时条目均无 update_time，起报锚点退回轴首点（axis_start）")
        max_lead = int((points[-1][0] - issue).total_seconds() // 3600)
        if max_lead < 24:
            notes.append(
                f"逐小时最大时效仅 {max_lead}h（产品实测约 24h），视野可能被截断")

        temp_col = [r["temperature_2m"] for _, r in points]
        precip_col = [r["precipitation"] for _, r in points]
        if all(v is None for v in temp_col) and all(v is None for v in precip_col):
            raise RuntimeError(
                f"墨迹天气站点 {station.id} 起报 {issue:%Y-%m-%dT%H:%M} 的温度与"
                "降水均无有效值，拒绝入库空快照")
        if all(v is None for v in temp_col):
            notes.append("逐小时温度全缺测，契约可能已变化")
        if all(v is None for v in precip_col):
            notes.append("逐小时降水全缺测（可能是产品侧清零或契约变化，留意与"
                         "真实无雨区分）")

        # ---- 逐日延长线（契约第 7/10 条）：失败绝不拖垮逐小时主干
        issue_day = issue.date()
        daily_block: dict[str, Any] | None = None
        try:
            days = extract_daily_block(data, issue_day, stats)
            if not days:
                notes.append(
                    "逐日响应过滤后 0 个不早于起报日的预报日——契约可能已漂移，"
                    "本次快照不带逐日预报块")
            elif days[0][0] != issue_day.isoformat():
                notes.append(
                    f"逐日块不含起报日（首日 {days[0][0]}，起报日 "
                    f"{issue_day.isoformat()}）——疑似请求跨日界或契约漂移，"
                    "丢弃逐日预报块")
            else:
                if stats.get("daily_raw") != DAILY_POINTS:
                    notes.append(
                        f"逐日列表 {stats.get('daily_raw')} 条（实测恒为 "
                        f"{DAILY_POINTS} 条：昨天 + 今天 + 未来 "
                        f"{DAILY_POINTS - 2} 天），产品形态可能已变化")
                daily_block = {
                    "daily_time": [d for d, _ in days],
                    MODEL_NAME: {
                        "temp_max": [row["temp_max"] for _, row in days],
                        "temp_min": [row["temp_min"] for _, row in days],
                        "precipitation": [row["precipitation"] for _, row in days],
                    },
                }
        except Exception as e:  # noqa: BLE001  逐日块失败绝不拖垮整份快照
            notes.append(f"逐日块不可用（{e}），本次快照不带逐日预报块")

        self._warn_health(station, notes, stats, temp_col, precip_col, max_lead)

        snapshot: dict[str, Any] = {
            "issue_iso": issue.strftime("%Y-%m-%dT%H:%M"),
            "station_id": station.id,
            "source": SOURCE,
            "models": [MODEL_NAME],
            # grid_* 是城市回显坐标（城市级产品语义，同 MSN/AccuWeather/最美天气）；
            # 坐标缺失时退回站点坐标并在 issue_notes 说明，绝不留 None 冒充成功
            "grid_lat": city_lat if city_lat is not None else float(station.lat),
            "grid_lon": city_lon if city_lon is not None else float(station.lon),
            "elevation": None,
            "requested_lat": station.lat,
            "requested_lon": station.lon,
            "city_code": city_id,
            "city_name": city_name,
            "location_name": city_name,
            "location_distance_km": distance,
            # 整数摄氏度（契约第 9 条）：±0.5°C 量化误差必须跨源知情
            "quantized_temp": True,
            # 起报锚点语义（契约第 4 条）：本源是数据更新时间，不是模式轮次
            "issue_source": issue_source,
            "issue_anchor_field": "hourly[].update_time",
            "issue_raw": issue_raw,
            "last_updated": meta["latest_update"].strftime("%Y-%m-%d %H:%M:%S")
            if meta["latest_update"] is not None else None,
            "issue_notes": notes,
            "resolution_hours": 1,
            "precip_unit": "mm",
            # 逐小时 qpf 按"结束于 t 的 1h 累计"假设入库（契约第 8 条，待标定）
            "precip_accum_window_hours": 1,
            "precip_alignment": (
                "qpf@t 的累计窗口方向接口未说明；按国内业务惯例与观测 "
                "rain@t=(t-1h,t] 的配对方式假设为结束于 t 的 1 小时累计，"
                "待样本积累后按 README「降水口径」的 -1/0/+1h 平移标定法复核。"
                "逐日 qpf 假设为北京时自然日 24h 累计（日界窗口未说明）。"
            ),
            "grid_step_hours": 1,
            "expansion": "native 1h passthrough; no interpolation (contract #6)",
            "missing_sentinel_precip": stats.get("sentinel", 0),
            "negative_precip": stats.get("negative", 0),
            "implausible_temp": stats.get("temp_implausible", 0),
            "hourly_time": [t.strftime("%Y-%m-%dT%H:%M") for t, _ in points],
            "data": {MODEL_NAME: {
                "temperature_2m": temp_col,
                "precipitation": precip_col,
            }},
        }
        if daily_block is not None:
            snapshot["daily_time"] = daily_block["daily_time"]
            snapshot["daily"] = {MODEL_NAME: daily_block[MODEL_NAME]}
        logger.info(
            "站点 %s 已抓取墨迹天气起报 %s（%d 个逐小时点，逐日 %s 天，城市 %s，"
            "距站点 %s km）", station.id, snapshot["issue_iso"], len(points),
            len(daily_block["daily_time"]) if daily_block else 0,
            city_name, f"{distance:.1f}" if distance is not None else "—")
        return snapshot

    # ------------------------------------------------------------------ 内部
    def _request(self, path: str, params: dict) -> Any:
        """抓取并解析 JSON（退避/熔断统一走共享助手）。

        200 但非 JSON 是确定性失败（接口改版/风控页），不重试；4xx（除 429）
        同为确定性失败；仅 5xx/429/网络错误退避重试。
        """
        url = f"{BASE_URL}{path}"

        def _classify(resp: Any) -> tuple[str, Any]:
            status = getattr(resp, "status_code", None)
            if status == 200:
                try:
                    return "return", resp.json()
                except Exception as e:  # noqa: BLE001  200 但非 JSON 属确定性失败
                    raise MojiPayloadError(f"墨迹天气响应非 JSON: {e}") from e
            digest = ""
            try:
                digest = (resp.text or "")[:200]
            except Exception:  # noqa: BLE001
                pass
            if isinstance(status, int) and 400 <= status < 500 and status != 429:
                return "fatal", MojiPayloadError(
                    f"墨迹天气请求被拒: HTTP {status} body={digest!r}")
            return "retry", f"HTTP {status} body={digest!r}"

        return request_with_retries(
            self.session, url, params=params, headers=HEADERS,
            timeout=self.timeout, retries=self.retries, source="墨迹天气",
            classify=_classify, budget=self._budget)

    @staticmethod
    def _warn_health(station: Any, notes: list[str], stats: dict[str, int],
                     temp_col: list, precip_col: list, max_lead: int) -> None:
        """把静默退化变成可见日志（本源失效多为"少一部分数据"或"错一座城市"）。"""
        for note in notes:
            logger.warning("墨迹天气站点 %s：%s", station.id, note)
        if stats.get("time_disagreement"):
            logger.warning(
                "墨迹天气站点 %s 有 %d 个时刻的三重时间声明互不一致"
                "（predict_time/predict_date/predict_hour），已按缺测跳过；"
                "若全部点位如此，本轮该站将响亮失败",
                station.id, stats["time_disagreement"])
        if stats.get("bad_time"):
            logger.warning("墨迹天气站点 %s 有 %d 个时刻缺可解析的 predict_time",
                           station.id, stats["bad_time"])
        if stats.get("non_hour"):
            logger.warning(
                "墨迹天气站点 %s 有 %d 个时刻不落在整点上（原生 1h 产品应恒为整点）",
                station.id, stats["non_hour"])
        if stats.get("bad_update_time"):
            logger.warning(
                "墨迹天气站点 %s 有 %d 个条目缺可解析的 update_time（锚点退回"
                "轴首点或其余条目的最早更新）", station.id, stats["bad_update_time"])
        if stats.get("conflicts"):
            logger.warning(
                "墨迹天气站点 %s 逐小时有 %d 个重复时刻数值不一致（疑似混版本）",
                station.id, stats["conflicts"])
        if stats.get("malformed"):
            logger.warning("墨迹天气站点 %s 有 %d 个畸形逐小时条目",
                           station.id, stats["malformed"])
        if stats.get("daily_malformed") or stats.get("daily_bad_day") \
                or stats.get("daily_conflicts"):
            logger.warning(
                "墨迹天气站点 %s 逐日条目异常（畸形 %d、日期不可解析 %d、重复冲突 %d）",
                station.id, stats.get("daily_malformed", 0),
                stats.get("daily_bad_day", 0), stats.get("daily_conflicts", 0))
        if stats.get("sentinel"):
            logger.warning(
                "墨迹天气站点 %s 有 %d 个降水是占位哨兵值（≥%.0f），已按缺测处理",
                station.id, stats["sentinel"], SENTINEL_MIN)
        if stats.get("negative"):
            logger.warning("墨迹天气站点 %s 有 %d 个降水为负值（非物理），已按缺测处理",
                           station.id, stats["negative"])
        if stats.get("precip_implausible"):
            logger.warning(
                "墨迹天气站点 %s 有 %d 个降水超出物理上界（>%.0fmm），已按缺测处理",
                station.id, stats["precip_implausible"], PRECIP_ABS_MAX)
        if stats.get("temp_implausible"):
            logger.warning(
                "墨迹天气站点 %s 有 %d 个温度超出物理上界（±%.0f℃），已按缺测处理",
                station.id, stats["temp_implausible"], TEMP_ABS_MAX)
        if stats.get("pre_issue_days"):
            logger.info(
                "墨迹天气站点 %s 逐日列表排除 %d 个早于起报日的条目（首条实测为"
                "昨天，属官网日历回看项）", station.id, stats["pre_issue_days"])
        if max_lead < 24:
            logger.warning(
                "墨迹天气站点 %s 逐小时最大时效仅 %dh（产品实测约 24h）",
                station.id, max_lead)
