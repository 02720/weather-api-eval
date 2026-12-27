"""命令行入口。

用法：
  python -m weather_eval fetch-obs                抓取 4 站近 24h 实况并归档（多源编排：
                                                  主源 eia-data，失败/陈旧时自动降级到
                                                  中国气象数据网备用源）
  python -m weather_eval fetch-obs --source cma_data   只用中国气象数据网实况源（对照/排障）
  python -m weather_eval fetch-forecast           抓取 Open-Meteo 多模型起报快照并归档
  python -m weather_eval fetch-forecast --source caiyun    抓取彩云天气 v2.6 起报
  python -m weather_eval fetch-forecast --source qweather  抓取和风天气起报
  python -m weather_eval fetch-forecast --source tianji    抓取中科天机起报（网页接口，无需凭据）
  python -m weather_eval fetch-forecast --source fuxi      抓取伏羲中期 FuXi-C88 起报（网页接口，无需凭据）
  python -m weather_eval fetch-forecast --source fuxi_data 抓取伏羲确定性 FuXi-Det 起报（需 FUXI_DATA_TOKEN）
  python -m weather_eval fetch-forecast --source fengwu    抓取风乌 FengWu-GHR-9km 起报（可选 FENGWU_API_KEY）
  python -m weather_eval fetch-forecast --source geovis    抓取中科星图逐小时预报起报（需 GEVIS_TOKEN）
  python -m weather_eval fetch-forecast --source accuweather 抓取 AccuWeather 逐小时预报起报（需 ACCUWEATHER_API_KEY）
  python -m weather_eval fetch-forecast --source msn        抓取 MSN 天气（中国天气网）起报（网页接口，无需凭据）
  python -m weather_eval fetch-forecast --source cma_public 抓取中国气象局公众网
                                        （weather.cma.cn）起报（公开接口，无需凭据）
  python -m weather_eval fetch-forecast --source cma_gowfs  抓取中国气象数据网
                                        （data.cma.cn）智能网格预报起报（公开格点接口，无需凭据）
  python -m weather_eval fetch-forecast --source zuimeitianqi 抓取最美天气起报
                                        （网页接口，无需凭据，按行政区 cityCode 寻址）
  python -m weather_eval fetch-forecast --source moji       抓取墨迹天气起报
                                        （官网内部接口，无需凭据，按站点经纬度寻址）
  python -m weather_eval report                   用跨月累计窗口（最早可用数据 → 现在）
                                                  重建主报告 reports/index.html
  python -m weather_eval monthly [--month YYYY-MM] 生成月度归档报告 reports/monthly/YYYY-MM.html
  python -m weather_eval archive [--days 60] [--apply]  把超窗口的旧快照 gzip 归档（默认 dry-run）
  python -m weather_eval compact [--retain-months 13] [--apply]  月度冻结 + 超期出仓
                                                   （体积治理主线：默认 dry-run，幂等）
  python -m weather_eval footprint [--warn-mb 400] [--fail-mb 900]  仓库体量看门狗
                                                   （超硬阈值非零退出，CI 据此告警）
  python -m weather_eval all                       抓取观测+预报+更新主报告（GitHub Action 调用）

报告体系（2026-08 重设计；2026-10 总榜改跨月累计）：
  index.html 是"数据起点至今"的**跨月累计**视图，每次运行覆盖更新（不再保留
  每次运行一份的 runs/）。总榜回答"到现在为止谁最准"——历史月的预报误差与
  本月是同一个物理量的独立观测，样本只增不减，每月 1 号不清零、不退回
  "样本积累中"；窗口的天然上界是数据保留期（compact_retain_months，默认
  滚动 13 个月）。monthly/ 每月归档一份冻结的历史月份，回答"那个自然月谁
  最准"，与总榜分工互不干扰；主报告页脚自动列出归档链接。

  月榜的冻结语义（2026-10 修正）：冻结的是该月**数据**，不是 HTML 视图。归档页
  = ``render(该月数据, 代码)`` 的纯函数结果，代码一变（UI/评分口径）就该重求值。
  每次 ``report`` / ``all`` / ``monthly`` 写主报告后都会调用
  ``refresh_monthly_archives``：比对产物头部盖下的视图指纹（``render.view_fingerprint``），
  不一致即用最新代码重建（有原始快照则全量重算，只剩结论摘要则渲染结论级页面）。

快照粒度说明：Open-Meteo/彩云/和风的一次抓取共享同一条时间轴与起报口径，按模型拆分
存档；中科天机各模式最新可用起报轮次可能不同步（发布进度独立），故其提供方直接按
模型返回独立快照（各自 issue_iso 与时间轴），保证时效（lead）分组不被跨模式错位污染。
"""
from __future__ import annotations

import argparse
import calendar
import json
import logging
import math
import os
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from .config import DEFAULT_EVAL, load_config
from .evaluate import build_report
from .timeutil import now_beijing, parse_iso, floor_to_hour, ym
from .storage import (
    _atomic_write_json,
    PROJECT_ROOT, available_months, compact_snapshots, data_footprint,
    has_period_summary, period_summary_path, reports_footprint,
    save_obs,
    save_forecast_snapshot,
)
from .obs import EiaDataObsSource, ObsChain
from .forecast import (
    OpenMeteoProvider, CaiyunProvider, QWeatherProvider, TianjiProvider,
    FuxiC88Provider, FuxiDetProvider, FengWuProvider, GevisProvider,
    AccuWeatherProvider, MsnProvider, Ew4allProvider, CmaPublicProvider,
    CmaGowfsProvider, ZuimeitianqiProvider, MojiProvider,
)
from .forecast.caiyun import DEFAULT_NAME as CAIYUN_DEFAULT_MODEL
from .forecast.qweather import DEFAULT_NAME as QWEATHER_DEFAULT_MODEL
from .forecast.tianji import MODEL_SPECS as TJ_MODEL_SPECS
from .forecast.fuxi import MODEL_NAME as FUXI_C88_MODEL
from .forecast.fuxi_data import MODEL_NAME as FUXI_DET_MODEL
from .forecast.fengwu import MODEL_NAME as FENGWU_MODEL
from .forecast.geovis import MODEL_NAME as GEVIS_MODEL
from .forecast.accuweather import MODEL_NAME as ACCUWEATHER_MODEL
from .forecast.msn import MODEL_NAME as MSN_MODEL
from .forecast.ew4all import MODEL_SPECS as EW4ALL_MODEL_SPECS
from .forecast.cma_public import MODEL_NAME as CMA_PUBLIC_MODEL
from .forecast.cma_gowfs import MODEL_NAME as CMA_GOWFS_MODEL
from .forecast.zuimeitianqi import MODEL_NAME as ZMTQ_MODEL
from .forecast.moji import MODEL_NAME as MOJI_MODEL
from .report import write_live_report, write_monthly_report
# 独立抓取源（非 Open-Meteo 模型）的登记处：source -> (模型集合, 提供方类)。
# 单一数据源：模型集合与提供方类必须同步登记，此前分成两张表（SOURCE_MODELS 与
# _build_provider 内的内联字典）手工同步，新增源漏登其一会退化成运行期 KeyError
# 且只在运行到该源时才暴露。这里合并后两张派生表自动同步，新增源只需改一处。
# 提供方登记为**零参工厂**而非类对象：lambda 体内对模块级符号的解析发生在调用时，
# 保留了晚绑定（测试以 monkeypatch 替换 m.<Xxx>Provider 来注入假实现；若在此处按值
# 绑定类对象，替换将失效——这不是测试细节，而是"CLI 应可被注入"的可测性契约）。
SOURCE_SPECS: dict[str, tuple[set[str], Any]] = {
    # 伏羲中期：可视化接口，游客可用
    "fuxi": ({FUXI_C88_MODEL}, lambda: FuxiC88Provider()),
    # 伏羲确定性：数据服务，需 FUXI_DATA_TOKEN
    "fuxi_data": ({FUXI_DET_MODEL}, lambda: FuxiDetProvider()),
    "fengwu": ({FENGWU_MODEL}, lambda: FengWuProvider()),       # 风乌 GHR-9km：可选 FENGWU_API_KEY
    "geovis": ({GEVIS_MODEL}, lambda: GevisProvider()),         # 中科星图：需 GEVIS_TOKEN
    # AccuWeather：需 ACCUWEATHER_API_KEY（Enterprise 入口）
    "accuweather": ({ACCUWEATHER_MODEL}, lambda: AccuWeatherProvider()),
    "msn": ({MSN_MODEL}, lambda: MsnProvider()),                # MSN 天气：无凭据，底层中国天气网
    # EW4ALL（云上早期预警支撑系统）：网页接口，无凭据；一次抓取返回各模型
    # 独立的快照（起报轮次发布进度不同步，见 forecast/ew4all.py）
    "ew4all": (set(EW4ALL_MODEL_SPECS), lambda: Ew4allProvider()),
    # 中国气象局公众气象服务网：公开 JSON 接口，无凭据（站点须配 cma_id = WMO 站号）
    "cma_public": ({CMA_PUBLIC_MODEL}, lambda: CmaPublicProvider()),
    # 中国气象数据网 data.cma.cn 智能网格预报：公开格点接口，无凭据，按经纬度寻址
    # （与 cma_public 的 WMO 站号寻址是两套体系）；逐小时 10 天 + 逐日 30 天
    "cma_gowfs": ({CMA_GOWFS_MODEL}, lambda: CmaGowfsProvider()),
    # 最美天气 PC 网页接口：无凭据，按行政区 cityCode 寻址（站点须配 zmtq_city_id）；
    # 逐小时 24h（滚动窗口）+ 逐日 16 天（见 forecast/zuimeitianqi.py）
    "zuimeitianqi": ({ZMTQ_MODEL}, lambda: ZuimeitianqiProvider()),
    # 墨迹天气官网内部接口：无凭据，按站点经纬度寻址（无需额外站点配置；
    # 天气请求只传 lat/lon，绝不带 cityId——实测 cityId 会压过坐标）；
    # 逐小时仅 25 点（约 24h）+ 逐日 16 条（昨天 + 今天 + 未来 14 天），
    # 只吃预报块不吃 current 实况（见 forecast/moji.py）
    "moji": ({MOJI_MODEL}, lambda: MojiProvider()),
}
# 各独立源的模型集合（config 中按此过滤，防止把别家的模型传进去刷缺失警告）
SOURCE_MODELS: dict[str, set[str]] = {s: ms for s, (ms, _) in SOURCE_SPECS.items()}
# 非第三方模式名的"独立抓取源"，Open-Meteo 抓取分支必须排除，
# 否则会被当作 Open-Meteo 响应里缺失的模型而刷警告。
NON_OPENMETEO_MODELS = {
    CAIYUN_DEFAULT_MODEL, QWEATHER_DEFAULT_MODEL, *TJ_MODEL_SPECS,
    *(m for ms in SOURCE_MODELS.values() for m in ms),
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("weather_eval")


def _month_window(month_str: str):
    start = parse_iso(f"{month_str}-01T00:00")
    _, last = calendar.monthrange(start.year, start.month)
    end = parse_iso(f"{month_str}-{last:02d}T23:00")
    return start, end


def _default_month() -> str:
    now = now_beijing()
    prev = (now.replace(day=1) - timedelta(days=1))
    return prev.strftime("%Y-%m")


# 合法月份：YYYY-MM，月 01-12（避免 "2026-13" 之类的输入裸 traceback）
_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _known_obs_hours(station_id: str) -> set[str]:
    """该站已入库的观测时刻（ISO 北京时）。

    给 CMA 备用源做 `skip_hours`：一次只返回一个时刻的接口，不该把上一轮刚写过的
    24 小时再问一遍。只读最近两个月的文件——回看窗口只有 26 小时，读全量历史没有意义。
    """
    from .storage import load_obs
    from .timeutil import ym as _ym
    now = now_beijing()
    months = {_ym(now), _ym(now - timedelta(days=31))}
    out: set[str] = set()
    for m in months:
        out.update(load_obs(station_id, m))
    return out


def _build_obs_sources(cfg, source: str, station):
    """按 --source 构造观测源字典（顺序由 cfg.obs_sources 决定）。

    auto = 把配置里登记的全部源都交给编排层，主源可用时不惊动备用源；
    指定单个源 = 只跑该源（用于对照、故障定位与单源复算）。
    """
    from .obs import CmaDataObsSource
    wanted = list(cfg.obs_sources) if source == "auto" else [source]
    out: dict[str, Any] = {}
    for name in wanted:
        if name == "eia_data":
            out[name] = EiaDataObsSource()
        elif name == "cma_data":
            out[name] = CmaDataObsSource(skip_hours=_known_obs_hours(station.id))
        else:
            raise RuntimeError(
                f"未知观测源 {name!r}（可用：eia_data、cma_data；"
                "见 obs/chain.py 的 OBS_SOURCE_PRIORITY）")
    if not out:
        raise RuntimeError("观测源列表为空：请检查 config 的 obs_sources")
    return out


def cmd_fetch_obs(args):
    """抓取各站观测并归档。

    多源编排（2026-09）：主源（eia-data）失败、或抓通了但**数据陈旧/窗口截断**时，
    自动降级到备用源（中国气象数据网）补位；合并结果的来源构成写进日志留痕。
    观测是评估里唯一的真值来源，单点依赖等于把全部结论押在一个第三方页面上。

    站间并行（线程池）：抓取是网络 IO 密集型——主源降级时最坏路径是
    4 站 × 27 个逐整点请求全串行叠加。各站使用独立的源实例（各自 session、
    各自 TimeBudget）、save_obs 按站按月持文件锁，站与站之间没有任何共享
    可变状态，线程池并行不改变任何合并语义，只压缩墙钟时间。
    """
    cfg = load_config(args.config)
    source = getattr(args, "source", "auto")
    stale_hours = float(cfg.eval.get("obs_stale_hours", 3.0))
    min_hours = int(cfg.eval.get("obs_min_hours", 6))

    def _fetch_one(st):
        sources = _build_obs_sources(cfg, source, st)
        chain = ObsChain(sources, priority=tuple(cfg.obs_sources),
                         stale_hours=stale_hours, min_hours=min_hours)
        recs, report = chain.fetch(st)
        n = save_obs(st.id, recs)
        log.info("站点 %s 写入 %d 条（累计去重后）；来源构成：%s",
                 st.id, n, report.describe())
        if report.degraded:
            log.warning("站点 %s 本轮观测已降级（%d 条由备用源补位）——"
                        "请核对首选源是否改版或停摆", st.id, report.n_filled)
        return report.as_dict()

    chain_reports: dict[str, dict] = {}
    failures = 0
    stations = list(cfg.stations)
    if len(stations) == 1:
        # 单站无并行收益，直连保持栈回溯的直观性
        try:
            chain_reports[stations[0].id] = _fetch_one(stations[0])
        except Exception as e:  # noqa: BLE001
            failures += 1
            log.error("站点 %s 抓取失败: %s", stations[0].id, e)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(len(stations), 4)) as pool:
            futures = [(st, pool.submit(_fetch_one, st)) for st in stations]
            for st, fut in futures:
                try:
                    chain_reports[st.id] = fut.result()
                except Exception as e:  # noqa: BLE001
                    failures += 1
                    log.error("站点 %s 抓取失败: %s", st.id, e)
    # ChainReport 落盘（第四轮 P1-5）：此前 as_dict 全仓零调用，降级信息只活在
    # 当轮日志里——"备用源已经独自支撑多久"在进程重启后无从追查，那正是这个
    # 机制立项要防的"静默死亡"的另一种写法。逐轮追加，健康核查有据可依。
    if chain_reports:
        _save_obs_chain_report(chain_reports)
    return failures


def _save_obs_chain_report(reports: dict[str, dict]) -> None:
    """把本轮各站的编排留痕追加到 data/health/obs_chain/{date}.json。"""
    # 与 storage 里所有读-改-写窗口同一把锁（第五轮 P2-3）：这是**追加**写，
    # 两个并发的 `all` 各自"读旧列表 → append 本轮 → 写回"会互相覆盖，丢掉的
    # 正是"备用源已经独自支撑多久"这条追踪"静默死亡"的证据。
    from .storage import _atomic_write_json, _exclusive_lock, _root
    from .timeutil import now_beijing
    date = now_beijing().strftime("%Y-%m-%d")
    path = _root() / "health" / "obs_chain" / f"{date}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "at": now_beijing().strftime("%Y-%m-%dT%H:%M:%S"),
        "stations": reports,
    }
    with _exclusive_lock(path):
        history: list = []
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    history = loaded
            except (json.JSONDecodeError, OSError) as e:
                log.warning("观测编排留痕文件不可读，重新开始记录: %s (%s)", path, e)
        history.append(entry)
        # 每天 ≤3 轮 × 4 站，96 条封顶防膨胀
        _atomic_write_json(path, history[-96:])


def _build_provider(source: str, cfg):
    """按 --source 构造预报快照器及其模型列表。

    独立源的凭据缺失属于配置错误：在构造期即失败并给出可操作提示，
    而非带着 traceback 崩溃（此前缺 Token 时会直接抛出未捕获异常）。
    """
    prov: Any
    if source == "caiyun":
        prov = CaiyunProvider()
        return prov, [prov.name]
    if source == "qweather":
        prov = QWeatherProvider()
        return prov, [prov.name]
    if source == "tianji":
        # 中科天机无需凭据；仅交其自身模型（config 中以 tj_ 前缀区分）
        tjs = [m for m in cfg.models if m in TJ_MODEL_SPECS]
        if not tjs:
            raise RuntimeError(
                "config models 中未配置任何中科天机模型（tj_*），无法抓取该源"
            )
        return TianjiProvider(), tjs
    if source in SOURCE_MODELS:
        wanted = [m for m in cfg.models if m in SOURCE_MODELS[source]]
        if not wanted:
            raise RuntimeError(
                f"config models 中未配置任何 {source} 源模型（{sorted(SOURCE_MODELS[source])}），"
                "无法抓取该源"
            )
        _, provider_factory = SOURCE_SPECS[source]
        return provider_factory(), wanted
    # Open-Meteo 无需凭据；仅交其自身模型，避免把独立源模型当作缺失模型刷警告
    return OpenMeteoProvider(), [m for m in cfg.models if m not in NON_OPENMETEO_MODELS]


def cmd_fetch_forecast(args):
    cfg = load_config(args.config)
    source = getattr(args, "source", "open_meteo")
    try:
        prov, model_list = _build_provider(source, cfg)
    except Exception as e:  # noqa: BLE001
        log.error("预报源 %s 初始化失败（请检查相应环境变量/凭据配置）: %s", source, e)
        sys.exit(1)
    failures = 0
    for st in cfg.stations:
        try:
            snap = prov.fetch_snapshot(st, model_list)
            if isinstance(snap, dict):
                # 共享时间轴的多模型快照（Open-Meteo/彩云/和风）：按模型拆为独立存档单元
                subs = []
                for m in snap["models"]:
                    sub = dict(snap)
                    sub["models"] = [m]
                    sub["data"] = {m: snap["data"][m]}
                    # 逐日预报块（可选扩展，见 forecast/base.py）：与 hourly 一样
                    # 按模型拆分，否则拆分后的子快照会带着别家的日产品
                    if isinstance(snap.get("daily"), dict) and m in snap["daily"]:
                        sub["daily"] = {m: snap["daily"][m]}
                    subs.append(sub)
            else:
                # 中科天机：各模式最新可用起报可能不同步，提供方直接返回按模型独立的快照列表
                # （每份各自 issue_iso 与时间轴），保证时效（lead）分组不被跨模式错位污染。
                subs = list(snap)
            saved = 0
            for sub in subs:
                # 日产品评测范围必须**显式**随调用传入：save 路径虽有缺省回退
                # （读默认配置），但本 CLI 支持 --config 覆盖——缺省回退只认
                # 仓库默认配置，会让自定义配置的评测范围与入库截断口径分裂
                if save_forecast_snapshot(
                        st.id, sub["models"][0], sub,
                        daily_max_offset_days=int(cfg.eval.get(
                            "daily_max_offset_days",
                            DEFAULT_EVAL["daily_max_offset_days"]))):
                    saved += 1
            # 幂等跳过是常态（Open-Meteo 按当日 00:00、MSN 按整点），把跳过
            # 一并说成"已存档"会让运维误判"这源今天有没有更新"——分开计数
            log.info("站点 %s 起报新存档 %d 份，幂等跳过 %d 份（模型 %s）",
                     st.id, saved, len(subs) - saved, [s["models"][0] for s in subs])
        except Exception as e:  # noqa: BLE001
            failures += 1
            log.error("站点 %s 预报抓取失败: %s", st.id, e)
    return failures


def _live_window(cfg) -> tuple[datetime, datetime, str]:
    """实时总榜的对账窗口：起点 = 最早可用数据月，终点 = 当前整点。

    第一性原理：总榜回答"**到现在为止**谁最准"。这个问题只能用保留期内的
    全部样本回答——8 月的预报误差和 10 月的预报误差是同一个物理量的独立
    观测，历史样本的信息量不因换月失效。旧口径把窗口钉在"本月 1 号至今"，
    等于每月 1 号人为清零样本量，让全榜退回"样本积累中"——那是把日历的
    节奏误当成了统计的节奏。

    起点 resolution 顺序：
      1. eval.live_window_start 显式指定（"YYYY-MM" 或 "YYYY-MM-DD"）；
      2. 自动：data/ 里最早可用数据的月份（storage.available_months，
         覆盖观测与快照冷热两层）。
    数据保留期（compact_retain_months）是自动窗口的天然上界：更早的原始
    快照已出仓，重算无米下锅——窗口因此表现为"保留期内的滚动累计"。
    """
    now = floor_to_hour(now_beijing())
    override = cfg.eval.get("live_window_start")
    if override:
        s = str(override).strip()
        if _MONTH_RE.match(s):
            start = parse_iso(f"{s}-01T00:00")
        else:
            # ⚠️ 日期分支此前**零校验**（第五轮 P3-b）：只校验了 YYYY-MM，其余
            # 一律 `parse_iso(f"{s[:10]}T00:00")`，于是 `2026/10/01`、
            # `2026-13-45`、"下个月" 都以裸 ValueError traceback 崩在 `cmd_report`
            # 里——报错里没有"哪个配置项写错了、期望什么格式"，改 YAML 的人只能
            # 去读源码。显式校验并给出可操作的 SystemExit。
            try:
                start = parse_iso(f"{date.fromisoformat(s[:10]).isoformat()}T00:00")
            except ValueError as e:
                raise SystemExit(
                    f"配置 eval.live_window_start 无效：{override!r}（{e}）。"
                    "应为 \"YYYY-MM\" 或 \"YYYY-MM-DD\"") from e
    else:
        months = available_months()
        first = min(months) if months else ym(now)  # 尚无数据时退回当月（空窗口不崩）
        start = parse_iso(f"{first}-01T00:00")
    return start, now, f"{start:%Y-%m-%d} ~ {now:%Y-%m-%d}"


def _rebuild_month_data(cfg, month: str):
    """取某月用于「以最新代码重渲」的数据源；None = 无原料可重建。

    三级来源（耐久性递减，对应"视图 = render(数据, 代码)"里的**数据**那一半）：
      ① 保留期内的原始快照（obs + forecasts）仍在 → ``build_report`` 全量重算，
         页面与主报告同款、图表齐全；
      ② 原始快照已出仓，但该月结论摘要 ``data/metrics/{month}/summary.json`` 还在
         → 用它作 report_data 渲染**结论级**页面（榜单/评分卡是当年结果，逐样本
         图表无原料，模板据数据缺失自动不渲染该几节）；
      ③ 两者皆无 → None，调用方保留原样并告警（无法重建是事实，如实告知）。
    """
    if month in available_months():
        start, end = _month_window(month)
        return build_report(cfg.station_ids, cfg.models, cfg.eval, start, end,
                            period_label=month, is_monthly=True)
    if has_period_summary(month):
        try:
            return json.loads(period_summary_path(month).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            log.warning("月度结论摘要不可读，跳过重建 %s: %s", month, e)
            return None
    return None


def refresh_monthly_archives(cfg) -> int:
    """把历史月度归档刷新到**当前代码**渲染的版本（数据冻结、视图随代码重建）。

    第一性原理：归档页 = ``render(该月数据, 代码)`` 的纯函数结果。过去把它的
    **HTML** 当冻结对象，于是程序一改（UI 重构、评分口径更新），历史月榜就停在
    旧代码的样貌上。修正后：HTML 只是"该月数据在当前代码下的视图缓存"，代码
    一变（参见 render.view_fingerprint）就该重求值——这里逐份比对产物头部盖下
    的视图指纹，一致即跳过（平时零成本），不一致才用最新代码重建。

    重建数据源与降级见 ``_rebuild_month_data``；重建以 force 落盘（绕过
    ``write_monthly_report`` 对冻结档案的保护——被冻结的是**数据**，不是视图）。
    由 ``_update_live_report`` 在每次写主报告后调用，故 ``report`` / ``all`` /
    ``monthly`` 三条路径都会自动刷新。

    "无法重建"（原料双缺）是**永久且不可行动**的事实：首次出现时 WARNING（新
    信号：又一个月丢了原料），此后每轮只 INFO——同一句话每轮刷一遍只会训练
    运维忽略告警。已上报清单持久化在 data/health/unrebuildable_months.json。
    """
    from .report import render as _render
    from .storage import _exclusive_lock, _root

    monthly = _render._reports_root() / "monthly"
    if not monthly.is_dir():
        return 0
    cur = _render.view_fingerprint()
    labels = {s.id: s.name for s in cfg.stations}
    state_path = _root() / "health" / "unrebuildable_months.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive_lock(state_path):
        known: set[str] = set()
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                known = {str(m) for m in loaded}
        except (OSError, json.JSONDecodeError):
            known = set()
        rebuilt = unrebuildable = newly_lost = 0
        for p in sorted(monthly.glob("*.html")):
            if _render._embedded_fingerprint(p) == cur:
                continue        # 已是当前代码的视图，无需重算
            # 单份归档的失败**不得中止整条刷新链**（失败隔离）：index.html 已经
            # 写完，一份归档重建炸掉（如旧数据缺字段、原料口径突变）若把循环
            # 整个带走，后面的月份就全部停在旧代码视图上——与诊断层"不得拖垮
            # 报告"的同一条纪律。失败保留原样 + WARNING，下轮自动重试。
            try:
                data = _rebuild_month_data(cfg, p.stem)
                if data is None:
                    unrebuildable += 1
                    if p.stem in known:
                        log.info("月度归档 %s 无法用最新代码重建（原料双缺，已知情况，保留原样）",
                                 p.stem)
                    else:
                        newly_lost += 1
                        log.warning(
                            "月度归档 %s 无法用最新代码重建（原始快照与结论摘要均缺失），"
                            "保留原样；该情况不可行动，此后不再重复告警", p.stem)
                    known.add(p.stem)
                    continue
                write_monthly_report(data, station_labels=labels, force=True)
                rebuilt += 1
            except Exception as e:  # noqa: BLE001  单份失败不影响其余归档
                log.warning("月度归档 %s 重建失败（保留原样，下轮重试）: %s", p.stem, e)
        if known:
            _atomic_write_json(state_path, sorted(known))
    if rebuilt:
        log.info("月度归档已按当前代码重建 %d 份（其余为最新版%s）",
                 rebuilt, f"，另有 {unrebuildable} 份因无原料无法重建" if unrebuildable else "")
    return rebuilt




# ---- 全量评测结果导出（reports/eval_all.json）的瘦身口径 ----
# 结果层白名单：榜单/评分卡/分站/曲线/来源构成/覆盖度 + meta 口径参数。
# 评测的**全部指标列**都在 leaderboards 的行里（榜单即由明细表聚合而来），
# 外部程序拿它即可复现页面上的每一个数字；不进导出的是三类重算原料——
#   · timeseries / heatmap：图表逐样本原料（§04/§05 的画图数据）
#   · temp_*/precip_* 六张逐桶明细表：指标列与榜单重复，独有部分只有逐格
#     显著性诊断（chi2/pvalue/rss 等统计审计中间量）
#   · meta.difficulty_window：逐桶气候参照窗口的内部计算原料（2.3 MB，
#     窗口级曲线已在 meta.reference_profile）
# 这三类都可从 data/ 快照重算（与 index.html 同级，是派生视图而非证据）。
_EVAL_EXPORT_RESULT_KEYS = (
    "coverage", "scorecard", "leaderboards", "per_station",
    "temp_lead_curve", "score_trend", "daily_source_mix",
)
_EVAL_EXPORT_META_DROP_KEYS = ("difficulty_window",)
# 结果表浮点统一 3 位小数：页面展示精度本就是 2~3 位（score 71.26 / rmse
# 1.173），17 位有效数字纯为浮点运算残留；只 round 结果表，meta 里的标定
# 参数（斜率/λ/门槛）保持原精度——那是复算分数的输入，不能失真。
_EVAL_EXPORT_ROUND_DIGITS = 3


def _export_round_floats(obj: Any, ndigits: int) -> Any:
    """递归把结果表里的浮点收敛到展示精度（返回纯 Python 值，可直接序列化）。"""
    if isinstance(obj, float):
        return round(obj, ndigits) if math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _export_round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_export_round_floats(v, ndigits) for v in obj]
    return obj


def write_eval_data_export(data: dict) -> Path:
    """把**实时累计评测结果**（全部指标）导出为 reports/eval_all.json。

    第一性原理：外部程序要的不是 HTML，也不是重算原料，而是"评测算出了
    什么"这一层**结果**——而它在内存里已经完整存在：渲染 index.html 的正是
    同一个 build_report 字典。导出按白名单取其结果层：

    * **单一事实源**：页面与 JSON 永远同一次 build_report 的产物，不存在
      "HTML 说了 A、JSON 说了 B"的分叉；meta 带全套口径参数（阈值/斜率/
      scheme/门槛），外部程序可自行复核每个分数怎么来的。
    * **所有指标都在**：51 张榜（总榜/小时榜/日榜 × 全部 lead 档）每行含
      全部指标列（score/temp/precip/acc/rmse/mae/mbe/r/slope/TS/ETS/POD/
      FAR/BIAS/amt_*/skill*/bootstrap CI/资格门槛...），另有 scorecard、
      per_station（分站×分模型）、衰减曲线、score_trend、覆盖度与来源构成。
    * **体积（结果 ≠ 原料）**：全量字典约 8 MB，其中逐样本图表原料与逐桶
      明细/参照窗口占 2/3 且可从快照重算——只导出结果层 + 浮点收敛到展示
      精度后约 1.5 MB。它随 reports/ 写入 data 分支的单提交快照（main 忽略
      data/ 与 reports/，运行数据不进入 git 历史）；当前快照体积由
      compact/footprint 看门狗监控。
    * **随 action 自动更新**：挂在 _update_live_report 尾部——all / report /
      monthly 每一轮都会顺带重写本文件。外部调用入口是 Pages（reports/ 即
      部署根目录），稳定 URL 形如 ``https://<owner>.github.io/<repo>/eval_all.json``；
      raw 直链在 data 分支：``https://raw.githubusercontent.com/<owner>/<repo>/data/reports/eval_all.json``。
    * **schema 版本化**：``weather-eval/export@v2``（v1 曾为全量字典，已被
      结果层白名单取代）；exported_at 为北京时。months_available 指向逐月
      冻结结论 data/metrics/{m}/summary.json——本文件只承载跨月累计窗口
      （起点=数据起点，已覆盖全部月份的累计口径），两份产物分工互不复制。

    序列化沿用 _atomic_write_json（原子 + _json_safe 把 inf 折成 None），
    与 monthly summary.json 同一条写入纪律。
    """
    from .report.render import _reports_root
    path = _reports_root() / "eval_all.json"
    nd = _EVAL_EXPORT_ROUND_DIGITS
    report = {
        "meta": {k: v for k, v in data["meta"].items()
                 if k not in _EVAL_EXPORT_META_DROP_KEYS},
        **{k: _export_round_floats(data[k], nd)
           for k in _EVAL_EXPORT_RESULT_KEYS},
    }
    payload = {
        "schema": "weather-eval/export@v2",
        "exported_at": now_beijing().strftime("%Y-%m-%dT%H:%M:%S"),
        "timezone": "Asia/Shanghai",
        "months_available": sorted(available_months()),
        "report": report,
    }
    _atomic_write_json(path, payload, indent=None)
    size = path.stat().st_size
    log.info("评测结果数据已导出（外部调用入口）：%s（%.0f KB）", path, size / 1024)
    return path


def _update_live_report(cfg):
    """用跨月累计窗口（数据起点 → 现在）重建主报告 reports/index.html（覆盖写）。

    月度归档（monthly 命令）不受影响：它用自然月窗口 + is_monthly 语义回答
    "那个月谁最准"，与总榜分工（见模块 docstring 的报告体系说明）。

    同一轮顺带导出全量评测数据 reports/eval_all.json（write_eval_data_export）：
    外部程序消费的唯一数据入口，与 HTML 同源同轮更新。
    """
    start, end, label = _live_window(cfg)
    month = ym(end)  # 哈希链清单的期号：manifest 审计的是"快照封存完整性"，
    # 与评估窗口正交（历史月的清单已在其月度归档轮生成），故按当前月落盘。
    data = build_report(cfg.station_ids, cfg.models, cfg.eval, start, end,
                        period_label=label)
    out = write_live_report(data, station_labels={s.id: s.name for s in cfg.stations})
    write_eval_data_export(data)
    # 哈希链清单（§7.1）：把当轮全部快照的 Merkle 根落盘，供 verify 与月度归档公示
    from .storage import save_manifest
    save_manifest(month, {
        **data["meta"].get("integrity", {}),
        "period_label": month,
        "generated_at": data["meta"]["generated_at"],
        # 主报告的对账区间留痕：跨月累计后"窗口"≠"期号"，verify/公示时可对账
        "window": {"start": data["meta"]["start"], "end": data["meta"]["end"]},
    })
    # 源健康度看板与主报告同批刷新（P1-8）：让"静默死亡"变成"一眼可见"。
    # 它不进主报告（主报告面向读者，健康度面向维护者），但必须与主报告同时是新
    # 的——否则看板会变成一份没人更新的摆设。
    n_stale = write_health_report(cfg, stale_hours=int(cfg.eval.get("source_stale_hours", 30)))
    if n_stale:
        log.warning("有 %d 个源已陈旧，详见 reports/health.html", n_stale)
    # 历史月度归档随代码刷新（数据冻结、视图随代码重建）：每次写主报告后顺手
    # 比对一遍视图指纹，过期才重算——程序改动后月榜自动跟上，平时零成本。
    refresh_monthly_archives(cfg)
    return label, out


def _compute_and_write_health(cfg, stale_hours: int) -> list:
    """全量计算源健康度并写 reports/health.html + 陈旧状态，返回陈旧源名单。"""
    from . import health as _health
    from .evaluate import _preload
    from .report.render import write_health_page
    from .timeutil import now_beijing as _now

    _obs_maps, snapshots = _preload(cfg.station_ids, cfg.models)
    h = _health.of(snapshots, cfg.station_ids, cfg.models)
    h = _health.evaluate_staleness(h, stale_hours=stale_hours)
    now = _now()
    meta = {
        "period_label": ym(now),
        "generated_at": now.strftime("%Y-%m-%d %H:%M"),
        "start": f"{ym(now)}-01 00:00",
        "end": floor_to_hour(now).strftime("%Y-%m-%d %H:%M"),
        # 真值传输方案审计（审查 P1-6）：明文主源在看板上留痕，绝不静默
        "truth_transport": _health.truth_transport(cfg.stations),
    }
    write_health_page(_health.render_health_html(h, meta, stale_hours))
    stale = list(_health.stale_sources(h))
    from .storage import _root
    state_path = _root() / "health" / "source_staleness.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(state_path, {
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%S"),
        "stale_hours": int(stale_hours),
        "stale_sources": stale,
    })
    return stale


def write_health_report(cfg, stale_hours: int = 30):
    """写 reports/health.html，返回陈旧源个数（0 = 全部健康）。

    同时把陈旧判定落成轻量状态（data/health/source_staleness.json）：CI 的
    `health` 步骤紧随 `all` 之后，而 `all` 内部刚刚做过同一份全量计算——
    两次之间数据不会变，重读数千个文件只为再算一遍同样的结论。状态带时间戳，
    cmd_health 只在"新鲜且口径一致"时复用，否则照常全量重算。
    """
    return len(_compute_and_write_health(cfg, stale_hours))


# 陈旧状态的复用窗口（分钟）：超过即视为"不是同一轮流水线的产物"，回退全量重算。
_HEALTH_STATE_MAX_AGE_MIN = 120


def _read_health_state(stale_hours: int) -> dict | None:
    """读上一次陈旧判定；不新鲜/口径不同/不可读一律返回 None（= 重算）。"""
    from .storage import _root
    from .timeutil import now_beijing, parse_iso
    path = _root() / "health" / "source_staleness.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(state, dict) or int(state.get("stale_hours", -1)) != int(stale_hours):
        return None
    try:
        age_min = (now_beijing() - parse_iso(str(state["generated_at"]))).total_seconds() / 60
    except (KeyError, ValueError, TypeError):
        return None
    if not 0 <= age_min <= _HEALTH_STATE_MAX_AGE_MIN:
        return None
    return state


def cmd_health(args):
    """源健康度检查（CI 用）：陈旧源存在时以非零退出，供自动开 Issue 步骤捕捉。"""
    cfg = load_config(args.config)
    state = _read_health_state(args.stale_hours)
    if state is None:
        stale = [str(s) for s in _compute_and_write_health(cfg, args.stale_hours)]
    else:
        log.info("复用 %s 生成的陈旧判定（%d 分钟内、阈值一致时不重复全量重算）",
                 state.get("generated_at"), _HEALTH_STATE_MAX_AGE_MIN)
        stale = [str(s) for s in (state.get("stale_sources") or [])]
    if stale:
        log.error("有 %d 个源超过 %d 小时未成功抓取（详见 reports/health.html）：%s",
                  len(stale), args.stale_hours, ", ".join(stale))
        # 退出码只表示"有/无"，不表示条数：Linux 把 exit code 截断到 8 位，
        # 返回陈旧源个数会让 256 个陈旧源"变回" 0（= 成功），CI 因此看不见失败。
        return 1
    log.info("全部源健康（阈值 %d 小时）", args.stale_hours)
    return 0


def cmd_verify(args):
    """重算全部快照的 Merkle 根并与清单比对（§7.1）。

    这是"预报必须在实况之前封存"这条地基从**自我声明**变成**可机器核验**的那一步：
    清单（data/manifest/{period}.json）记录了当轮全部快照的哈希聚合根，任何人克隆
    仓库后重算一遍即可验证存档未被事后改写。根不一致 = 有文件被改过/被补写/丢失，
    以非零退出让 CI 变红——绝不静默通过。
    """
    from .snapshot_meta import integrity_summary
    from .storage import load_manifest

    cfg = load_config(args.config)
    _obs, snapshots = _preload_snapshots(cfg)
    all_snaps = [s for lst in snapshots.values() for s in lst]
    live = integrity_summary(all_snaps)
    stored = load_manifest(args.period)
    if not stored:
        log.warning("未找到哈希链清单（data/manifest/*.json），跳过校验；"
                    "下一次 report/all 运行会自动生成")
        return 0
    if stored.get("merkle_root") is None:
        log.warning("清单中没有 Merkle 根（可能来自更早的版本），跳过校验")
        return 0
    # 第一道闸：逐份快照重算内容哈希，比对封存时盖下的内嵌哈希。
    # 这一道必须在比对 Merkle 根之前——根只证明"这批文件整体没变"，而清单是
    # 跟着报告一起重新生成的；若有人改了快照又重跑了 report，根会跟着一起变，
    # 与清单"自洽"却与事实不符。只有"重算 vs 内嵌"这条比对不依赖任何外部
    # 产物，是唯一能抓出事后篡改的信号。
    if live.get("n_hash_mismatch"):
        log.error(
            "内容哈希失配：%d 份快照的实测内容与封存时盖下的 payload_sha256 不一致。\n"
            "  含义：这些快照在封存之后被修改过（误操作编辑、git 冲突残留、\n"
            "        工具链自动格式化，或刻意篡改）。哈希链的根也一并作废。\n"
            "  明细（至多 20 条）：", live["n_hash_mismatch"])
        for m in live.get("hash_mismatches") or []:
            log.error("    %s/%s issue=%s 内嵌 %s… 实测 %s…",
                      m.get("station"), m.get("source"), m.get("issue_iso"),
                      m.get("stored"), m.get("recomputed"))
        return 1

    if live["merkle_root"] != stored.get("merkle_root"):
        log.error(
            "哈希链校验失败：存档内容与清单不一致。\n"
            "  清单（%s）：%s（%s 份快照）\n  实测：%s（%s 份快照）\n"
            "  含义：有快照文件在清单生成之后被修改、补写或删除。",
            stored.get("period_label") or "最新", stored.get("merkle_root"),
            stored.get("n_snapshots"), live["merkle_root"], live["n_snapshots"])
        return 1
    log.info("哈希链校验通过：%d 份快照，Merkle 根 %s（抓取时刻 %s ~ %s）",
             live["n_snapshots"], live["merkle_root"],
             live["fetched_first"], live["fetched_last"])
    if live.get("n_with_embedded_hash"):
        log.info("  其中 %d 份带内嵌哈希，已逐份重算比对（%d 份失配）",
                 live["n_with_embedded_hash"], live.get("n_hash_mismatch") or 0)
    return 0


def _preload_snapshots(cfg):
    from .evaluate import _preload
    return _preload(cfg.station_ids, cfg.models)


def cmd_report(args):
    cfg = load_config(args.config)
    label, out = _update_live_report(cfg)
    log.info("主报告已更新（对账区间 %s，跨月累计）: %s", label, out)


def cmd_monthly(args):
    """把某个自然月冻结为月度归档 reports/monthly/YYYY-MM.html（默认上一自然月）。

    已存在的归档默认拒绝重写（冻结档案永不改动）；--force 才允许重建。

    同时把该月**结论**固化成 data/metrics/{month}/summary.json（体积治理的前提）：
    原始快照将在保留期后出仓，出仓之前必须先有这份摘要，否则"删掉原始数据"就等于
    "结论不可复核"。`compact` 出仓前会检查它是否存在，不存在就拒绝删除。
    """
    cfg = load_config(args.config)
    month = args.month or _default_month()
    if not _MONTH_RE.match(month):
        raise SystemExit(f"无效月份: {month!r}（应为 YYYY-MM，如 2026-07）")
    start, end = _month_window(month)
    # 冻结档案已存在且未 --force → 整体短路（第四轮 P1-2/P2-13）：旧实现只护住
    # HTML，summary.json 仍被无条件覆写、主报告再白跑 80 秒；归档已出仓的月份
    # 重跑还会用一份空/降级报告静默替换已固化的结论
    from .report.render import _reports_root
    if (_reports_root() / "monthly" / f"{month}.html").exists() and not args.force:
        log.info("月度归档 %s 已存在（冻结档案不再变动），整体跳过；确需重建请用 --force",
                 month)
        return 0
    data = build_report(cfg.station_ids, cfg.models, cfg.eval, start, end,
                        period_label=month, is_monthly=True)
    out = write_monthly_report(data, station_labels={s.id: s.name for s in cfg.stations},
                               force=args.force)
    log.info("月度归档就绪（已存在的冻结档案保留不动）: %s", out)
    _write_period_summary(month, data)
    # 归档列表是主报告渲染时快照的：立即重建一次主报告，
    # 让新归档在本次部署就出现在首页页脚，而不是等下一次定时运行。
    _update_live_report(cfg)


def cmd_archive(args):
    """把 issue 早于保留窗口的旧快照 gzip 归档（P3-5）。

    默认 dry-run 只列出候选；--apply 才真正压缩并删除源 .json。评估读取侧对
    .json/.json.gz 一视同仁，归档不改变任何指标口径。结果随下一轮 data 分支
    单提交快照更新。"""
    from .storage import archive_old_snapshots
    candidates = archive_old_snapshots(args.days, apply=False)
    n = len(candidates)
    if n == 0:
        log.info("没有早于 %d 天的快照需要归档", args.days)
        return 0
    if not args.apply:
        log.info("dry-run：%d 份快照早于 %d 天可归档（加 --apply 执行）", n, args.days)
        for p in candidates[:10]:
            log.info("  %s", p)
        if n > 10:
            log.info("  … 及另外 %d 份", n - 10)
        return 0
    # ⚠️ TOCTOU：此前先 dry-run 拿 candidates、再**重新扫描**执行一次 apply，
    # 然后按旧的 candidates 逐个 `.gz.stat()`。两次扫描之间文件可能被并发的
    # compact 干掉（或单份压缩失败），此时 `.stat()` 抛 FileNotFoundError，
    # 把已经压缩成功的所有份数留在半途、命令整体炸掉。apply=True 的返回值
    # 就是**真正处理过**的列表，直接用它，逐份容错。
    total_in = sum(p.stat().st_size for p in candidates if p.exists())
    done = archive_old_snapshots(args.days, apply=True)
    gz_sizes = []
    n_failed = 0
    for p in done:
        gz = p.with_name(p.name + ".gz")
        try:
            gz_sizes.append(gz.stat().st_size)
        except OSError:
            n_failed += 1
    log.info("已归档 %d 份旧快照（%.1f MB -> %.1f MB，%.1f×）",
             len(done) - n_failed, total_in / 1e6, sum(gz_sizes) / 1e6,
             (total_in / sum(gz_sizes)) if sum(gz_sizes) else 0.0)
    if n_failed:
        log.error("%d 份压缩后未找到 .gz 产物，请复查上述清单", n_failed)
        return 1
    return 0


def _write_period_summary(period: str, data: dict) -> Path:
    """把某月的**结论**固化成一份轻量摘要，写进 data/metrics/{period}/summary.json。

    这是"先固化、后删除"里的那一步固化，也是体积治理能安全成立的**前提**：
    原始快照终将从仓库出仓（默认保留 13 个月），出仓之后，"那个月谁最准、差多少"
    这个问题只能靠这份摘要回答。因此这里只保留**结论与口径**（排行榜、评分卡、
    元数据、覆盖率），不保留逐样本的明细数组（temp_hourly / heatmap / timeseries
    / per_station）——那些是重算用的原料，正是要出仓的东西。

    摘要的体积本身必须小且稳定：它永久留在仓库里，不能变成新的增长源。
    """
    summary = {
        "period": period,
        "frozen_at": now_beijing().strftime("%Y-%m-%d %H:%M"),
        "note": "原始预报快照出仓后，本文件是该月结论的唯一可复核来源",
        "meta": data.get("meta", {}),
        "coverage": data.get("coverage"),
        "scorecard": data.get("scorecard"),
        "leaderboards": data.get("leaderboards"),
    }
    path = period_summary_path(period)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 原子写（第四轮 P1-2）：摘要是出仓闸门的凭据，半截/0 字节的摘要曾让
    # has_period_summary 判"已固化"（配合裸 open 的截断写，中断即伪造凭据）
    _atomic_write_json(path, summary)
    size = path.stat().st_size
    log.info("月度结论已固化：%s（%.0f KB，含总榜与分时效榜）", path, size / 1024)
    return path


def cmd_compact(args):
    """月度冻结 + 超期出仓：让仓库能**持续**自动化运行的那一步。

    为什么必须做：起报快照是只增不减的证据流（实测 ~170 份/天、单份中位 18.9 KB、
    约 2.8 MB/天，一年 ≈ 6 万文件 / 1 GB 原始 JSON）。不治理，git 的每次
    add/status/clone 都会肉眼可见地变慢，最终把"每天自动跑三次"变成不可能。

    分层与不变量（详见 storage.compact_snapshots 的 docstring）：
        当月                逐份 .json（热层，追加写入、随时可读）
        已结束的自然月      一份 {YYYY-MM}.json.gz（冻结，永不重写）
        超过保留月数        出仓（先确认该月结论摘要已固化，否则拒绝删除）

    默认 dry-run。--apply 才落盘；幂等（再跑一次无候选）。
    """
    cfg = load_config(args.config)
    grace = args.grace_days if args.grace_days is not None \
        else int(cfg.eval.get("compact_grace_days", 2))
    retain = args.retain_months if args.retain_months is not None \
        else int(cfg.eval.get("compact_retain_months", 13))

    fp0 = data_footprint()
    log.info("治理前：data/ 共 %.1f MB / %d 个文件（热层 %d 个，冷层 %d 个）",
             fp0["total_bytes"] / 1e6, fp0["total_files"],
             fp0["forecast_hot_files"], fp0["forecast_cold_files"])

    rep = compact_snapshots(grace_days=grace, retain_months=retain,
                            apply=args.apply, force=args.force)
    n_new = len(rep["bundles_created"])
    n_pending = rep["files_pending"]
    n_removed = rep["files_removed"]
    saved = rep["bytes_before"] - rep["bytes_after"]

    if n_new == 0 and not rep["expired"] and not rep["expiry_blocked"]:
        log.info("没有需要冻结或出仓的月份（保留期 %d 个月，宽限 %d 天）", retain, grace)
    if n_new:
        verb = "已冻结" if args.apply else "可冻结"
        log.info("%s %d 个月度 bundle：%.2f MB → %.2f MB（%.1f×），%s %d 个散装快照",
                 verb, n_new, rep["bytes_before"] / 1e6, rep["bytes_after"] / 1e6,
                 (rep["bytes_before"] / rep["bytes_after"]) if rep["bytes_after"] else 0.0,
                 "已删除" if args.apply else "将删除",
                 n_removed if args.apply else n_pending)
    if rep["bundles_skipped"]:
        log.info("%d 个包已冻结（冻结档案永不重写），本次跳过", len(rep["bundles_skipped"]))
    if rep["expired"]:
        log.info("%s %d 个超期 bundle（%.1f MB）",
                 "已出仓" if args.apply else "可出仓",
                 len(rep["expired"]), rep["expired_bytes"] / 1e6)
    if rep["expiry_blocked"]:
        log.error("有 %d 个超期 bundle 因结论摘要缺失被拒绝出仓（先跑 monthly 固化该月，"
                  "或用 --force 明确接受代价）", len(rep["expiry_blocked"]))

    if args.apply and (n_new or rep["expired"]):
        fp1 = data_footprint()
        log.info("治理后：data/ 共 %.1f MB / %d 个文件（热层 %d 个，冷层 %d 个）",
                 fp1["total_bytes"] / 1e6, fp1["total_files"],
                 fp1["forecast_hot_files"], fp1["forecast_cold_files"])
    elif not args.apply and n_new:
        log.info("dry-run 结束：预计释放 %.1f MB（加 --apply 执行）", saved / 1e6)

    # 出仓/冻结改变了工作区的快照集合，哈希链清单必须跟着刷新（第四轮 P1-4）：
    # 否则从第 14 个月起 verify 每轮必红——那不是"证据被篡改"的红，是政策冲突
    # 的红，而红即失效（真正的问题信号会被淹没）。
    if args.apply and (n_new or rep["expired"]):
        _refresh_manifest(cfg)
    if rep["expiry_blocked"]:
        # 体积治理停滞是 CI 必须看见的信号（第四轮 P2-4）：旧实现只打日志、
        # 退出码仍为 0，"先固化后删除"的闸门卡住时没人知道
        return 1
    if rep["errors"]:
        for e in rep["errors"][:10]:
            log.error("治理错误：%s", e)
        # 退出码只能是 0/1：Linux 把 exit code 截断到 8 位，返回错误条数
        # 会让 256 个错误"变回" 0（= 成功），CI 因此看不见失败。
        return 1
    return 0


def _refresh_manifest(cfg):
    """按当前工作区快照重算并落盘哈希链清单（compact 出仓后调用）。"""
    from .snapshot_meta import integrity_summary
    from .storage import save_manifest, ym
    _obs, snapshots = _preload_snapshots(cfg)
    all_snaps = [s for lst in snapshots.values() for s in lst]
    now = floor_to_hour(now_beijing())
    month = ym(now)
    save_manifest(month, {
        **integrity_summary(all_snaps),
        "period_label": month,
        "generated_at": now.strftime("%Y-%m-%d %H:%M"),
    })
    log.info("哈希链清单已按出仓后的工作区刷新：%s", month)


def cmd_footprint(args):
    """仓库体量看门狗：报告 data/ 分层占用与 .git 体积，超阈值即非零退出。

    为什么需要它：体积治理的所有机制（bundle 冻结、月度出仓）都只在"按月"这个
    节奏上生效，而一次意外的写入（某源疯狂重试、分片爆炸、误提交大文件）可以在
    一天内把仓库推高几个数量级。没有看门狗，这类事故的表现是"某天起 clone 变慢"，
    等被发现时已经很难收拾——那正是这个项目最想避免的"静默劣化"。

    阈值语义：**超过 --fail-mb 让作业变红并自动开 Issue**（CI 会据此喊人）；
    --warn-mb 只打印提醒。默认值参考 GitHub 的实际约束：仓库软上限 1 GB、
    单次 push 建议 2 GB 以内，超出后 Pages 部署与 clone 都会开始明显变慢。
    """
    from .storage import _root  # 数据根可能被 WEATHER_EVAL_DATA_ROOT 覆盖
    fp = data_footprint()
    root = _root()
    # .git 目录允许由环境变量指定（审查 P2-9）：本命令的默认路径是仓库根下的
    # .git，而 sdist/源码 tarball 里根本没有它，于是"阈值压到 0 必定超限"这条
    # 断言在非 checkout 环境下会静默不成立。给出注入点与 WEATHER_EVAL_DATA_ROOT
    # 同款，测试即可用替身目录隔离，不必依赖开发者机器上恰好有 .git。
    git_dir = Path(os.environ.get("WEATHER_EVAL_GIT_DIR")
                   or (PROJECT_ROOT / ".git"))
    git_bytes = 0
    if git_dir.is_dir():
        for p in git_dir.rglob("*"):
            try:
                if p.is_file():
                    git_bytes += p.stat().st_size
            except OSError:
                continue

    log.info("data/      ：%.1f MB / %d 个文件", fp["total_bytes"] / 1e6, fp["total_files"])
    log.info("  ├ 热层（当月散装快照）：%.1f MB / %d 个文件",
             fp["forecast_hot_bytes"] / 1e6, fp["forecast_hot_files"])
    log.info("  ├ 冷层（月度 bundle）  ：%.1f MB / %d 个文件",
             fp["forecast_cold_bytes"] / 1e6, fp["forecast_cold_files"])
    log.info("  ├ 观测档案             ：%.1f MB / %d 个文件",
             fp["obs_bytes"] / 1e6, fp["obs_files"])
    log.info("  └ 清单/其他            ：%.1f MB / %d 个文件",
             (fp["manifest_bytes"] + fp["other_bytes"]) / 1e6,
             fp["manifest_files"] + fp["other_files"])
    log.info(".git/      ：%.1f MB（main 只含代码历史；运行数据在 data 分支单提交快照中）",
             git_bytes / 1e6)
    # reports/ 此前完全不在看门狗视野里（对抗式审查 P0-3）：它是"每轮全量重写、
    # 且体积是冷层 bundle 三倍"的产物，却无人测量。补上之后，".git 涨了"这类
    # 归因才不会一律落到 data/ 头上。
    rf = reports_footprint(PROJECT_ROOT / "reports")
    log.info("reports/   ：%.1f MB / %d 个文件", rf["total_bytes"] / 1e6, rf["total_files"])
    log.info("  ├ 主报告（每轮重写）  ：%.1f MB", rf["main_bytes"] / 1e6)
    log.info("  ├ 月度归档（只增不改）：%.1f MB / %d 个文件",
             rf["monthly_bytes"] / 1e6, rf["monthly_files"])
    log.info("  ├ 外置数据 JSON（data/） ：%.1f MB", rf["data_bytes"] / 1e6)
    log.info("  └ 静态资源（assets/vendor）：%.1f MB",
             (rf["assets_bytes"] + rf["vendor_bytes"]) / 1e6)
    for item in rf["over_single_threshold"]:
        log.warning("单文件超软阈值：%s %.2f MB", item["file"], item["bytes"] / 1e6)
    log.info("数据根     ：%s", root)
    log.info("可回收量估计：.git %.1f MB − data/ %.1f MB − reports/ %.1f MB ≈ %.1f MB"
             " 历史可回收量（粗估，需用 git count-objects -vH 定量）",
             git_bytes / 1e6, fp["total_bytes"] / 1e6, rf["total_bytes"] / 1e6,
             max(0.0, (git_bytes - fp["total_bytes"] - rf["total_bytes"]) / 1e6))

    rc = 0
    if rf["over_fail"]:
        log.error("reports/ %.1f MB 已超过硬阈值 %.0f MB",
                  rf["total_bytes"] / 1e6, rf["fail_bytes"] / 1e6)
        rc = 1
    elif rf["over_warn"]:
        log.warning("reports/ %.1f MB 已超过提醒阈值 %.0f MB",
                    rf["total_bytes"] / 1e6, rf["warn_bytes"] / 1e6)
    if git_bytes > args.fail_mb * 1e6:
        log.error("仓库体积 %.0f MB 已超过硬阈值 %d MB：请执行 compact "
                  "并考虑 README「历史体积的人工回收」一节", git_bytes / 1e6, args.fail_mb)
        rc = 1
    elif git_bytes > args.warn_mb * 1e6:
        log.warning("仓库体积 %.0f MB 已超过提醒阈值 %d MB（硬阈值 %d MB）",
                    git_bytes / 1e6, args.warn_mb, args.fail_mb)
    if fp["total_files"] > args.max_files:
        log.error("data/ 文件数 %d 已超过阈值 %d：热层可能未按月冻结，请检查 compact 步骤",
                  fp["total_files"], args.max_files)
        rc = 1
    if rc == 0:
        log.info("体积检查通过")
    return rc


def cmd_all(args):
    f1 = cmd_fetch_obs(args)
    f2 = cmd_fetch_forecast(args)
    cmd_report(args)
    total = (f1 or 0) + (f2 or 0)
    if total:
        log.error("本次运行有 %d 个站点抓取失败", total)
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="weather_eval", description="天气预报 API 准确度评估")
    p.add_argument("--config", default=None, help="stations.yaml 路径")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_obs = sub.add_parser("fetch-obs")
    p_obs.add_argument(
        "--source",
        choices=["auto", "eia_data", "cma_data"],
        default="auto",
        help="观测源：auto（默认，按 config 的 obs_sources 编排：主源可用时不惊动"
             "备用源，主源失败/陈旧/截断时自动降级补位）、eia_data（环境气象数据"
             "服务平台，页面内嵌 JSON，一次返回近 24h）、cma_data（中国气象数据网"
             " data.cma.cn 站点实况接口，按 cma_id 的 WMO 站号逐整点抓取）",
    )
    p_fetch = sub.add_parser("fetch-forecast")
    p_fetch.add_argument(
        "--source", choices=["open_meteo", "caiyun", "qweather", "tianji",
                             "fuxi", "fuxi_data", "fengwu", "geovis",
                             "accuweather", "msn", "ew4all", "cma_public",
                             "cma_gowfs", "zuimeitianqi", "moji"],
        default="open_meteo",
        help="预报源：open_meteo（默认）、caiyun（需 CAIYUN_TOKEN）、qweather"
             "（需 QWEATHER_API_KEY）、tianji（网页接口，无需凭据）、fuxi（伏羲中期"
             " FuXi-C88，网页接口，无需凭据）、fuxi_data（伏羲确定性 FuXi-Det，需 "
             "FUXI_DATA_TOKEN）、fengwu（FengWu-GHR-9km，可选 FENGWU_API_KEY 延长"
             "时效）、geovis（中科星图，需 GEVIS_TOKEN）、accuweather（AccuWeather"
             " Enterprise，需 ACCUWEATHER_API_KEY）、msn（MSN 天气/中国天气网，"
             "无需凭据，时效上限约 9.3 天）、ew4all（CMA 云上早期预警支撑系统，"
             "无需凭据，含 CMA-NDFS、风清AI模式与 CMA-GFS；温度 10/15 天，"
             "降水 10 天）、"
             "cma_public（中国气象局公众气象服务网 weather.cma.cn，无需凭据，"
             "以 WMO 站号寻址、站点须配 cma_id；3 小时分辨率，覆盖约 7 天）、"
             "cma_gowfs（中国气象数据网 data.cma.cn 智能网格预报，无需凭据，"
             "以经纬度寻址；逐小时 10 天 + 逐日 30 天）、"
             "zuimeitianqi（最美天气 PC 网页接口，无需凭据，以行政区 cityCode "
             "寻址、站点须配 zmtq_city_id；逐小时 360h/15 天 + 逐日 16 天）、"
             "moji（墨迹天气官网内部接口，无需凭据，按站点经纬度寻址、无需额外"
             "配置；天气请求只传 lat/lon，绝不带 cityId；逐小时约 24h + 逐日 "
             "15 天，只吃预报块不吃实况）",
    )
    sub.add_parser("report")
    pm = sub.add_parser("monthly")
    pm.add_argument("--month", default=None, help="YYYY-MM，默认上一自然月")
    pm.add_argument("--force", action="store_true",
                    help="已存在同名归档时强制重写（默认拒绝改动冻结档案）")
    pa = sub.add_parser("archive")
    pa.add_argument("--days", type=int, default=60,
                    help="保留窗口（天）：issue 早于该窗口的快照被归档，默认 60")
    pa.add_argument("--apply", action="store_true",
                    help="真正执行压缩并删除源文件（默认 dry-run 只列出候选）")
    ph = sub.add_parser("health")
    ph.add_argument("--stale-hours", type=int, default=30,
                    help="陈旧阈值（小时）：超过该时长未成功抓取的源会使命令以非零退出")
    pc = sub.add_parser("compact")
    pc.add_argument("--grace-days", type=int, default=None,
                    help="月度冻结宽限期（天）：自然月结束满该天数后，该月快照才合并为"
                         "月度 bundle。缺省取 config 的 compact_grace_days（2）")
    pc.add_argument("--retain-months", type=int, default=None,
                    help="月度 bundle 保留月数，更早的出仓。缺省取 config 的"
                         " compact_retain_months（13）")
    pc.add_argument("--apply", action="store_true",
                    help="真正落盘（冻结 bundle 并删除超期冷层）；默认 dry-run 只报告")
    pc.add_argument("--force", action="store_true",
                    help="出仓时跳过'该月结论摘要必须已固化'的检查（慎用：会让该月"
                         "结论失去可复核性）")
    pf = sub.add_parser("footprint")
    pf.add_argument("--warn-mb", type=int, default=400,
                    help=".git 体积提醒阈值（MB），默认 400")
    pf.add_argument("--fail-mb", type=int, default=900,
                    help=".git 体积硬阈值（MB），超过即非零退出，默认 900")
    pf.add_argument("--max-files", type=int, default=20000,
                    help="data/ 文件数硬阈值，超过即非零退出（热层可能未按月冻结）")
    pv = sub.add_parser("verify")
    pv.add_argument("--period", default=None,
                    help="要核对的清单月份 YYYY-MM（缺省 = 最新一份）")
    sub.add_parser("all")

    args = p.parse_args(argv)
    rc = {
        "fetch-obs": cmd_fetch_obs,
        "fetch-forecast": cmd_fetch_forecast,
        "report": cmd_report,
        "monthly": cmd_monthly,
        "archive": cmd_archive,
        "health": cmd_health,
        "compact": cmd_compact,
        "footprint": cmd_footprint,
        "verify": cmd_verify,
        "all": cmd_all,
    }[args.cmd](args)
    # 抓取类命令的失败数必须反映到退出码：否则单独运行 fetch-forecast 失败也会
    # 以 0 退出，CI 的 continue-on-error 步骤（彩云/和风/中科天机）连"失败标注"都不会出现。
    if rc:
        log.error("本次运行有 %d 项失败", rc)
        sys.exit(1)


if __name__ == "__main__":
    main()
