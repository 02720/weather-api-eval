"""HTML 报告渲染：Jinja2 模板 + ECharts（仓库内本地副本）。

报告体系（2026-09 再设计）：

- ``reports/index.html``           **主报告（数据起点至今，跨月累计）**。每次 Action 运行覆盖更新，
  GitHub Pages 首页打开即是它 —— 数据在 ``data/`` 里持续积累，报告只是当前累计数据
  的一个"视图"，没必要每次运行留一份文件（那是旧版 reports/runs/ 的做法，已废弃）。
  2026-10 起总榜窗口跨月：样本只增不减，月初不清零。
- ``reports/monthly/YYYY-MM.html`` **月度归档**。每月 1 号把上个月的数据冻结成一份
  永久档案；主报告页脚会自动列出所有归档链接。
  **数据冻结、视图随代码重建**（2026-10）：归档页不是"改不得的冻结文件"，而是
  该月数据在"当时代码"下的一个视图——代码变了（UI/评分口径），视图就该重求值。
  每份产物头部盖一份 ``view_fingerprint()``（见该函数），``__main__`` 的
  ``refresh_monthly_archives`` 逐份比对：指纹一致即跳过，不一致才用最新代码
  重建（有原始快照则全量重算，只剩结论摘要则渲染结论级页面）。

2026-09 第一性原理重构：页面只回答一个问题——"谁家预报最准？"。结构收敛为
  答案（Hero）→ 证据（一张服务端渲染的总榜）→ 理解（五张各司其职的图）→
  深挖（折叠的方法论与词典）。两张配套约束：

- **内联体积 ∝ 页面画的东西**：``_slim_report`` 只内联图表真正用到的字段
  （完整数据在 data/ 与 data/metrics/ 里随仓库公开）；
- **能服务端渲染的不留给 JS**：总榜表格、走势线 SVG、Hero 实况曲线都在
  Python 侧生成——无 JS 也能读到完整榜单，"榜单静默消失"级事故失去载体。

模板里所有面向读者的措辞都按"小白能看懂"的标准撰写，图表配一行"怎么看"提示；
改动文案请保持同一风格。
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from ..evaluate import (_DAILY_TEMP_RECON_KEYS, PRECIP_SCORE_PARTS,
                        PRECIP_SKILL_PARTS, SKILL_SCHEMES, TEMP_SCORE_PARTS,
                        TEMP_SKILL_PARTS,
                        apply_composite_gain, apply_score_index_gain,
                        apply_score_skill_k, apply_score_scheme,
                        apply_score_amt_floors, apply_score_penalty_lambdas,
                        apply_score_composite_params,
                        apply_score_slopes, daily_temp_score,
                        display_dim_score, is_v5_family, is_v7_family,
                        is_v8_family, is_v9_family, is_v10_family,
                        is_v11_family, is_v12_family, is_v13_family,
                        score_map_text,
                        score_params_lock)
from ..timeutil import now_beijing

logger = logging.getLogger(__name__)

TPL_DIR = Path(__file__).resolve().parent / "templates"
env = Environment(loader=FileSystemLoader(str(TPL_DIR)), autoescape=True,
                   trim_blocks=True, lstrip_blocks=True)

# 模型的中文显示名：原始 id（如 ecmwf_ifs）对读者不友好，
# 页面上的排行榜、图表图例统一用这里的名字；未收录的模型回退为原始 id。
# 命名规范（2026-09-27）：
#   * Open-Meteo 模型一律用 Open-Meteo 官方选择器里的名称（与 api.open-meteo.com
#     的模型 id 一一核对过，如 ecmwf_ifs → "ECMWF IFS HRES 9km"）；
#   * 中科天机 = 平台名 + 官方产品名（公里级融合 / T2-Early / T2 / T1-AI / T1H-AI）；
#   * 平台型源不重复用途后缀（中科星图、AccuWeather 不带"逐小时"）；
#   * MSN天气 / CMA-NDFS 用简短官方名，不挂渠道备注。
MODEL_LABELS = {
    "ecmwf_ifs": "ECMWF IFS HRES 9km",
    "ncep_gfs_global": "NCEP GFS Global 0.11°/0.25°",
    # DWD ICON Global 是**一个系列**：2026-10-24 起服务 id 由 dwd_icon_global
    # 切换为 dwd_icon_global_native（Open-Meteo 2026-11-30 起该系列改用原生格点，
    # 提前切换；经逐站核对两 id 序列基本一致）。两个 id 映射到**同一个显示名/
    # 同一配色**：接替 id 在榜上直接继承旧 id 的全部历史样本（读取侧沿袭归并，
    # 见 storage.FORECAST_MODEL_LINEAGE）；旧 id 仍登记在此，是为了切换前归档的
    # 月度结论摘要（data/metrics/*/summary.json）重放时显示一致。
    "dwd_icon_global": "DWD ICON Global Native",
    "dwd_icon_global_native": "DWD ICON Global Native",
    "dwd_aicon_global_native": "DWD AICON Global Native",
    "meteofrance_arpege_world": "Météo-France ARPEGE World",
    "best_match": "Best match",
    "cma_grapes_global": "CMA GRAPES Global",
    "cmc_gem_gdps": "GEM Global",
    "jma_gsm": "JMA GSM",
    "ukmo_global_deterministic_10km": "UK Met Office Global 10km",
    "ecmwf_ifs025": "ECMWF IFS 0.25°",
    "ecmwf_aifs025_single": "ECMWF AIFS 0.25° Single",
    "ncep_aigfs025": "NCEP AIGFS 0.25°",
    "ncep_hgefs025_ensemble_mean": "NCEP HGEFS 0.25° Ensemble Mean",
    "caiyun_v2_6": "彩云天气",
    "qweather_v1": "和风天气",
    "tj_km_fusion": "中科天机 公里级融合",
    "tj_t2_early": "中科天机 T2-Early",
    "tj_t2": "中科天机 T2",
    "tj_t1": "中科天机 T1-AI",
    "tj_t1h_ai": "中科天机 T1H-AI",
    "fuxi_c88": "伏羲中期 (FuXi-C88)",
    "fuxi_det": "伏羲确定性 (FuXi-Det)",
    "fengwu_ghr_9km": "风乌 GHR-9km",
    "geovis_v1": "中科星图",
    "accuweather_v1": "AccuWeather",
    "msn_v1": "MSN天气",
    "cma_ndfs": "CMA-NDFS",
    "fengqing_ai": "风清AI模式",
    "cma_gfs_ew4all": "CMA-GFS（EW4ALL）",
    "cma_public_v1": "中国气象局公众网",
    "cma_gowfs_v1": "中国气象数据网",
    "zmtq_v1": "最美天气",
}

# 模型家族分组（选源器按此分组展示）。源多了以后，读者按"这家是什么来头"找源，
# 比在一长串列表里按颜色找快得多；组内展示顺序由前端按排行榜名次排。
# 守卫：tests/test_render.py 的 test_all_models_registered_in_report_layer 会
# 校验 config 的每个模型都登记在 LABELS/COLORS/FAMILIES 三张表里——新源接入
# 漏登任何一张表都会在 CI 红（MSN 曾以原始 id 显示在总榜第 3 名附近，P2-2）。
MODEL_FAMILIES = [
    {"icon": "🌐", "name": "Open-Meteo 全球模式", "models": [
        "best_match",
        "ecmwf_ifs", "ecmwf_ifs025", "ecmwf_aifs025_single",
        "ncep_gfs_global", "ncep_aigfs025", "ncep_hgefs025_ensemble_mean",
        # dwd_icon_global 与 _native 是同一系列的新旧服务 id（沿袭归并），
        # 旧 id 保留在此供切换前结论摘要重放时的分组着色
        "dwd_icon_global", "dwd_icon_global_native", "dwd_aicon_global_native",
        "meteofrance_arpege_world",
        "cma_grapes_global", "cmc_gem_gdps",
        "jma_gsm", "ukmo_global_deterministic_10km",
    ]},
    {"icon": "🏢", "name": "商业天气 API", "models": [
        "caiyun_v2_6", "qweather_v1", "accuweather_v1", "msn_v1", "zmtq_v1",
    ]},
    {"icon": "🔬", "name": "中科天机", "models": [
        "tj_km_fusion", "tj_t2_early", "tj_t2", "tj_t1", "tj_t1h_ai",
    ]},
    {"icon": "🤖", "name": "AI 气象大模型", "models": [
        "fuxi_c88", "fuxi_det", "fengwu_ghr_9km", "geovis_v1",
    ]},
    {"icon": "🇨🇳", "name": "中国气象局（CMA）", "models": [
        "cma_ndfs", "fengqing_ai", "cma_gfs_ew4all", "cma_public_v1", "cma_gowfs_v1",
    ]},
]

# 每个模型的固定配色（图表/排行榜共用，全站一致，方便读者形成"颜色=模型"的记忆）。
MODEL_COLORS = {
    "ecmwf_ifs": "#2563eb",      # 蓝
    "ncep_gfs_global": "#f59e0b",  # 橙
    # 系列同一（见 MODEL_LABELS 注释）：新旧服务 id 共用同一配色
    "dwd_icon_global": "#047857",          # 深翠绿（DWD 家族色，暗于原 #10b981）
    "dwd_icon_global_native": "#047857",   # 同上（dwd_icon_global 的接替 id）
    "dwd_aicon_global_native": "#be123c",  # 深玫红（与 #e11d48/#f43f5e 同族但暗一档）
    "meteofrance_arpege_world": "#0c4a6e",  # 深海蓝（与 #0ea5e9/#2563eb 拉开明度）
    "best_match": "#0ea5e9",     # 天蓝
    "cma_grapes_global": "#dc2626",  # 深红
    "cmc_gem_gdps": "#eab308",   # 黄
    "jma_gsm": "#f97316",        # 橙红
    "ukmo_global_deterministic_10km": "#14b8a6",  # 青
    "ecmwf_ifs025": "#3b82f6",   # 亮蓝
    "ecmwf_aifs025_single": "#6366f1",  # 靛蓝
    "ncep_aigfs025": "#a855f7",  # 亮紫
    "ncep_hgefs025_ensemble_mean": "#d946ef",  # 品红
    "caiyun_v2_6": "#8b5cf6",    # 紫
    "qweather_v1": "#ef4444",    # 红
    "tj_km_fusion": "#e11d48",   # 玫红
    "tj_t2_early": "#22c55e",    # 亮绿
    "tj_t2": "#84cc16",          # 黄绿
    "tj_t1": "#f472b6",          # 粉
    "tj_t1h_ai": "#c084fc",      # 浅紫
    "fuxi_c88": "#0d9488",       # 深青
    "fuxi_det": "#06b6d4",       # 青
    "fengwu_ghr_9km": "#f43f5e", # 玫红偏红
    "geovis_v1": "#6b7280",      # 灰
    "accuweather_v1": "#b45309", # 棕橙（AccuWeather 橙红系，与现有橙/红均拉开明度）
    "msn_v1": "#4d7c0f",         # 橄榄绿（与既有亮绿/黄绿拉开明度与色相）
    "cma_ndfs": "#1e3a8a",       # 深海军蓝（明显暗于既有各蓝）
    "fengqing_ai": "#c026d3",    # 洋红（与亮紫/品红拉开明度）
    # 与 cma_grapes_global（#dc2626 深红）同源模式：EW4ALL 加工版用同族更暗一档的
    # 砖红，保留"同一模式"的视觉亲缘，又足以在图上区分两条序列
    "cma_gfs_ew4all": "#991b1b",  # 深砖红（cma_grapes_global 深红的暗档同族色）
    "cma_public_v1": "#0e7490",  # 深青（CMA 家族色：与 cma_ndfs 深海军蓝同族；与 #06b6d4/#14b8a6 靠明度拉开）
    "cma_gowfs_v1": "#7c2d12",   # 深赭（CMA 家族第三色：与深海军蓝/深青拉开色相，暗于既有棕橙 #b45309）
    "zmtq_v1": "#7e22ce",        # 深紫（与亮紫 #a855f7/浅紫 #c084fc/靛蓝 #6366f1 靠明度与色相拉开）
}


def _r(v, nd: int = 1):
    """四舍五入到 nd 位小数；None 原样返回（缺测在页面显示 —）。"""
    return None if v is None else round(v, nd)


def _fin(v, nd: int = 2):
    """非有限值统一折成 None（页面 —），有限值按发布精度取整。

    v10 的 d_*/coverage/ci 等对某些源可能是 NaN（例如该维全场缺证据）；
    `_js_json` 用 allow_nan=False 守门，清洗必须在装配点完成，不能放宽守门。
    """
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def _median(vals: list[float]) -> float | None:
    """统计中位数（偶数长度取两中点均值）。

    旧实现 `sorted(vals)[len // 2]` 取的是**上中位**：偶数长度时偏向较大一侧，
    与"中位分"的文案不符。灰色参考线是全体的对照基线，应当是教科书意义的中位数。
    """
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


# lb 行分数三件套的发布小数位——`_r` 的缺省是 1，复算不变量必须按同一档判等
# （见 `_recon_ok`）。单独具名是为了让"发布精度"只有一个定义可改。
_PUB_ND = 1


def _recon_ok(recon, pub) -> bool:
    """P2 复算不变量的判等——按**发布精度**判等，不是按内部精度。

    lb 行的分数三件套（综合分/温度分/降水分）经 `_r(v)` 发布，而 `_r` 的缺省
    小数位是 **1**（render.py:155）。所以"逐位"的真实含义是"逐位复现**发布
    精度下的值**"：内部 96.95 发布成 97.0，复算得 96.95，二者按 1 位判等即相等。

    直接拿 2 位的内部值去比 1 位的发布值，是把契约写错了——那不是更严，是
    不可满足：它会在**每一个**正常格上炸掉（实测 lb.daily[1][0] 首格即炸），
    于是这条锁变成"渲染期必崩"，而不是一道可判准的锁。1 位容差之下仍然能抓住
    真正的契约破坏：键集错、max/min 半映射搞反、发布时二次取整、精度档位写错
    ——这些都会让偏差远超 0.05。
    """
    if recon is None or pub is None:
        return recon is None and pub is None
    return math.isclose(round(float(recon), _PUB_ND), float(pub),
                        rel_tol=0.0, abs_tol=1e-9)


def _verify_daily_temp_halves(lb: dict, lbtemp: dict,
                              scheme: str = "slope-v2") -> None:
    """P2 复算不变量（score_review_proposal）：**发布**的分半指标必须能复算出
    **发布**的日温度分。

    在这里锁（而不是在 evaluate 里）是因为不变量的宾语是"发布契约"——键集/
    精度/半映射/行对齐，全部在 `lbtemp` 块的装配点才成立；evaluate 侧按构造
    就成立（daily_temp_score 本就是两半各自过尺再均值），锁不着发布环节。检查
    拿发布值沿 daily_temp_score 同一把尺重走一遍，按**发布精度**判等（见 `_recon_ok`）：

    * 此断言跑在报告构建路径上——一旦有人改了分半键集、加了发布精度取整、
      或把 mx/mn 两半的映射搞反，报告构建当场炸出来，绝不带病上线；
    * 判等按**发布精度**（`_PUB_ND = 1`）而非内部 2 位：lb 行经 `_r` 发布，
      内部 96.95 发布成 97.0，按 2 位判等会在每个正常格上误炸；
    * 只锁 daily 轨的分时效榜（lb.daily）：总榜与综合天榜温度维是难度对齐/
      两轨合成口径，不是单格 daily_temp_score，不在不变量覆盖面内；
    * 只对**发布字段足以复算**的口径设锁：`SKILL_SCHEMES`（v3/v4/v5）的日温度
      分依赖每半的 `ref`（r_anom 已在 §03 分半矩阵披露，但 ref 未发布），
      lbtemp 只发布 8 个复算指标，复算结果必然不可信——那不是"契约破了"，
      是"这把锁不适用于这个口径"。判据必须取自 `SKILL_SCHEMES` 这个单一事实
      源，而不是在这里手写名单；
    * 分半字段整体缺席（旧结论摘要数据重渲染）时无事可对，跳过不误伤；
      一旦有任何分半值，对不上就是发布坏了，就地炸。
    """
    if scheme in SKILL_SCHEMES:
        # 技能量表家族：分半 8 指标不是温度分的充分统计量（还差 ref/r_anom），
        # 无法从发布字段逐位复算。“子分→维度”的一致性由 evaluate 的性质测试
        # 锁定；这里只保留 slope-v2 家族（分半指标即全部输入）的发布契约检查。
        return
    for day, hal_rows in (lbtemp or {}).items():
        lb_rows = ((lb or {}).get("daily") or {}).get(day) or []
        if len(hal_rows) != len(lb_rows):
            raise RuntimeError(
                f"lbtemp[{day}] 与 lb.daily[{day}] 行数不一致："
                f"{len(hal_rows)} vs {len(lb_rows)}——lbtemp 必须与 lb.daily 同序对齐")
        for i, (row, hal) in enumerate(zip(lb_rows, hal_rows)):
            pub, mxs, mns = row[2], hal["mx"], hal["mn"]
            if all(v is None for v in mxs + mns):
                continue    # 分半字段整体缺席（旧数据）：无可对账，不得误伤
            recon = display_dim_score(daily_temp_score({
                "max": dict(zip(_DAILY_TEMP_RECON_KEYS, mxs)),
                "min": dict(zip(_DAILY_TEMP_RECON_KEYS, mns))}))
            if not _recon_ok(recon, pub):
                # 显式 raise 而非 assert（-O 会剥离 assert，让这道"发布不变量锁"
                # 在优化模式下静默消失——锁必须与运行模式无关）
                raise RuntimeError(
                    f"P2 复算不变量破了：lb.daily[{day}][{i}] 发布温度分 {pub}，"
                    f"但按发布分半指标复算得 {recon}（逐位应为同一值）——"
                    "发布契约（键集/精度/半映射）与赋分口径已分叉")


def _slim_report(report_data: dict) -> dict:
    """构建内联进页面的**精简数据视图**。

    旧版把 evaluate 的完整输出（≈1.8MB）原样内联，其中九成字段页面根本不画：
    明细表数据、难度对齐的设计矩阵、每桶全指标……全量数据已在 data/ 与
    data/metrics/ 里随仓库公开，页面只内联"画图真正需要的字段"，并把数值
    取整到显示精度。这是页面体积的第一性约束：**内联体积 ∝ 页面画的东西，
    而不是 ∝ 评估算过的东西**。字段命名取短键（JSON 体积大头是键名）。
    """
    meta = report_data.get("meta", {})
    lbs = report_data.get("leaderboards", {})
    # 渲染是**纯函数**（归档页随代码重求值的前提）：评分换算尺不能依赖"调用方
    # 恰好在此进程里先跑过 build_report"。从 meta 回放当期冻结值——报告自己
    # 携带了它（score_slopes / score_index_gain / score_composite_gain），
    # 缺字段时回到代码缺省。此前在独立进程里渲染月度结论摘要会因为全局尺还是
    # 默认值而触发 P2 复算不变量报错（发布分 74.2 vs 复算 63.1）。
    scheme = str(meta.get("score_scheme") or "slope-v2")
    apply_score_scheme(scheme)
    # 这里若漏掉某个 vN，归档页重渲染会用代码缺省的 τ/σ/lead 权重去复算一份
    # 按 v5 尺度发布的日温度分，P2 发布不变量随即误炸。
    # 口径家族判定**必须与 evaluate.is_v5_family 同源**：这里漏掉 v6 会让归档页
    # 重渲染用代码缺省的 τ/σ/lead 权重去复算一份按 v6 尺度发布的分数，P2 发布
    # 不变量随即误炸（旧 bug 类别见下方注释）。
    _SKILL_SCHEMES_HERE = ("skill-v3", "skill-v4", "skill-v5", "skill-v6",
                           "skill-v7", "skill-v8", "skill-v9", "skill-v10",
                           "skill-v11")
    if scheme in _SKILL_SCHEMES_HERE:
        apply_score_skill_k(meta.get("score_skill_k"))
        if scheme in ("skill-v4", "skill-v5", "skill-v6", "skill-v7",
                      "skill-v8", "skill-v9", "skill-v10", "skill-v11"):
            _floors = meta.get("score_amt_floors") or {}
            apply_score_amt_floors(_floors.get("hourly_mm"),
                                  _floors.get("daily_mm"))
            _pen = meta.get("score_skill_penalties") or {}
            apply_score_penalty_lambdas(
                (_pen.get("temp") or {}).get("lambda"),
                (_pen.get("precip") or {}).get("lambda"))
        if scheme in ("skill-v5", "skill-v6", "skill-v7", "skill-v8",
                      "skill-v9", "skill-v10", "skill-v11"):
            _c = meta.get("score_composite") or {}
            _rk = _c.get("rank") or {}
            _lw = {
                f"{w.get('from_day')}-{w.get('to_day')}": w.get("weight")
                for w in (_rk.get("lead_weights") or [])}
            apply_score_composite_params(
                _c.get("alpha"), _rk.get("sd_temp"), _rk.get("sd_precip"),
                _rk.get("scale"), _c.get("skill_tau"),
                _c.get("display_gain"), _lw)
    else:
        apply_score_slopes(meta.get("score_slopes"))
        apply_score_index_gain(meta.get("score_index_gain"),
                               meta.get("score_index_center"))
        apply_composite_gain(meta.get("score_composite_gain"),
                             meta.get("score_index_center"))

    board = []
    for i, row in enumerate(lbs.get("all") or [], 1):
        board.append({
            "m": row.get("model"), "rk": i,
            "s": _fin(row.get("score")), "t": _fin(row.get("temp_score")),
            "p": _fin(row.get("precip_score")), "a2": _r(row.get("acc2")),
            "rmse": _r(row.get("rmse")), "ts": row.get("ts"),
            "ets": row.get("ets"), "lead": row.get("lead_days"),
            "n": row.get("n"),
            "ci": ([_fin(x) for x in row.get("ci90")]
                   if row.get("ci90") else None),
            "sig": row.get("sig_vs_top"), "disp": bool(row.get("disputed")),
            "ok": bool(row.get("qualified")),
            # bootstrap 分布中心与点估计的偏差（原始分），负值=重采样均值偏低
            "bcd": _fin(row.get("bootstrap_center_delta")),
            # C2：行级 CI 质量标记——宽/退化/不稳的区间不得混进"并列/第一梯队"
            "ci_width": _fin(row.get("ci_width")),
            "ci_wide": row.get("ci_wide"),
            "ci_degenerate": row.get("ci_degenerate"),
            "ci_degenerate_reason": row.get("ci_degenerate_reason"),
            "ci_unstable": row.get("ci_unstable"),
            # skill-v7：绝对技能分与证据披露。p 为 null 时页面显示 —，
            # 而不是把"没有证据"渲染成 50。
            "ps": _fin(row.get("precip_skill")),
            "pbs": row.get("precip_basis"),
            "pes": _fin(row.get("precip_evidence_share"), 4),
            "tbs": row.get("temp_basis"),
            "tes": _fin(row.get("temp_evidence_share"), 4),
            "cb": row.get("composite_basis"),
            # skill-v10：梯队 / 责任分 / 覆盖 / 可信提前量 / 差距账单。
            # 不参与前端排序，只供 PQS 专属披露区复算，缺字段时页面显示 —。
            "tier": row.get("tier"), "ls": row.get("l_star"),
            "cov": _fin(row.get("coverage"), 4),
            "full": _fin(row.get("score_full")),
            "dt": _fin(row.get("d_temp")),
            "dtb": _fin(row.get("d_temp_bias")),
            "dts": _fin(row.get("d_temp_spread")),
            "dp": _fin(row.get("d_precip")),
            # skill-v11：CFU 的覆盖/条件效用分解（100−CFU 可精确加回）
            "uc": _fin(row.get("u_cond"), 4),
            "uct": _fin(row.get("u_cond_temp"), 4),
            "ucp": _fin(row.get("u_cond_precip"), 4),
            "gp": _fin(row.get("gap_to_perfect")),
        })

    def _curve(track: dict) -> dict:
        return {m: {b: _r(v) for b, v in (per or {}).items()}
                for m, per in track.items()}

    trend = {}
    for trk, dims in (report_data.get("score_trend") or {}).items():
        trend[trk] = {dim: _curve(per) for dim, per in dims.items()}

    temp = {}
    # P2（score_review_proposal）：键集从 6 扩到全部 8 个已评测温度指标——
    # 日温度分是 max/min 两个**各自独立归一**的分半分数取均值，slope 与
    # mbe_bdisp 的分半值此前在任何产物里都不存在，分数无法复算。§03 的日口径
    # 温度图按 max/min 切换（wxHalf），现在两半的 8 个指标全部可画、可查。
    # 2026-11 全指标披露补齐：r_anom（入分项）+ intercept/pvalue（2026-11
    # 回归四参数披露）——入分与声明披露的指标都须有页面出口（逐桶明细不落盘，
    # 页面是唯一披露面）。
    _TEMP_FIELDS = ("acc1", "acc2", "rmse", "mae", "mbe", "r",
                    "slope", "mbe_bdisp", "r_anom", "intercept", "pvalue")
    for m, buckets in (report_data.get("temp_hourly") or {}).items():
        temp[m] = {b: {k: _r(v, 2) for k, v in d.items()
                       if k in _TEMP_FIELDS}
                   for b, d in buckets.items()}

    rain = {}
    # 2026-11 全指标披露补齐：连续量 MBE（RMSE/MAE 已在此）+ 降水量误差准确率
    # 三档（accerr_*，README 声明的"诊断列"）——§03 指标下拉按同一键集渲染。
    for m, buckets in (report_data.get("precip_hourly") or {}).items():
        rain[m] = {b: {k: _r(v, 2) for k, v in d.items()
                       if k in ("acc", "pod", "far", "ts", "ets", "bias",
                                "rmse", "mae", "mbe", "accerr_0p1",
                                "accerr_1p0", "accerr_2p0")}
                   for b, d in buckets.items()}

    # 日口径（§03 的"日口径"页签）：日最高/最低各一份温度指标矩阵 + 24h 累计
    # 降水的指标矩阵。字段集与逐小时侧一致，页面复用同一套指标下拉；日温度的
    # max/min 是日预报的两个独立交付量，分开成两张矩阵（最高/最低切换）而不
    # 合并——混成一条序列会让两端相互遮盖（与 daily_temp_score 同一原则）。
    # 降水侧此前只发布晴雨 6 项，连续量（rmse/mae/mbe）与误差准确率三档其实
    # 都已计算——页签下拉共享，键集必须两侧一致，否则日口径下拉是半空的。
    _TD_FIELDS = _TEMP_FIELDS
    _RD_FIELDS = ("acc", "pod", "far", "ts", "ets", "bias",
                  "rmse", "mae", "mbe", "accerr_0p1", "accerr_1p0",
                  "accerr_2p0")
    tdmax, tdmin, rdaily = {}, {}, {}
    for m, buckets in (report_data.get("temp_daily") or {}).items():
        tdmax[m] = {b: {k: _r(v, 2) for k, v in ((d.get("max") or {}).items())
                        if k in _TD_FIELDS}
                    for b, d in buckets.items()}
        tdmin[m] = {b: {k: _r(v, 2) for k, v in ((d.get("min") or {}).items())
                        if k in _TD_FIELDS}
                    for b, d in buckets.items()}
    for m, buckets in (report_data.get("precip_daily") or {}).items():
        rdaily[m] = {b: {k: _r(v, 2) for k, v in d.items() if k in _RD_FIELDS}
                     for b, d in buckets.items()}

    # 热力图：行 = 模型（按总榜名次），列 = 日期；矩阵 = 各要素指标。
    # 温度：±2°C/±1°C 准确率、RMSE、MAE、|MBE|；降水（该天逐小时 ≥1mm 晴雨）：
    # TS/ETS/晴雨准确率/POD/FAR——与 §03 指标下拉同一集合；样本数两轨各一份。
    heat_rows = report_data.get("heatmap") or []
    order = [r["m"] for r in board] or [r["model"] for r in heat_rows]
    dates = sorted({r["date"] for r in heat_rows})
    heat_idx = {(r["model"], r["date"]): r for r in heat_rows}
    # 热力行只保留"在热力图里有数据"的模型：先建集合再求交，避免
    # O(len(order) × len(heat_rows)) 的逐对字符串比较（热力图扩到一年时会放大）
    heat_model_set = {r["model"] for r in heat_rows}
    heat_models = [r for r in order if r in heat_model_set]
    heat_mats: dict[str, list] = {k: [] for k in ("acc", "acc1", "rmse", "mae",
                                                  "mbe", "ts", "ets", "accr",
                                                  "pod", "far", "n", "nr")}
    for m in heat_models:
        # .get 防御（第四轮 P2-10）：直接下标遇任一缺字段即 KeyError → 整份
        # 报告构建失败 → index.html 本轮不更新（Pages 部署旧报告）
        def row_at(key, nd=3):
            return [_r(heat_idx[(m, d)].get(key), nd) if (m, d) in heat_idx else None
                    for d in dates]
        heat_mats["acc"].append(row_at("acc2", 1))
        heat_mats["acc1"].append(row_at("acc1", 1))
        heat_mats["rmse"].append(row_at("rmse", 2))
        heat_mats["mae"].append(row_at("mae", 2))
        heat_mats["mbe"].append(row_at("mbe", 2))
        heat_mats["ts"].append(row_at("ts", 2))
        heat_mats["ets"].append(row_at("ets", 2))
        heat_mats["accr"].append(row_at("acc", 1))
        heat_mats["pod"].append(row_at("pod", 1))
        heat_mats["far"].append(row_at("far", 1))
        heat_mats["n"].append([heat_idx[(m, d)].get("n") if (m, d) in heat_idx else None
                               for d in dates])
        heat_mats["nr"].append([heat_idx[(m, d)].get("n_rain") if (m, d) in heat_idx else None
                                for d in dates])
    heat = {"dates": [d[5:] for d in dates], "models": heat_models, **heat_mats}

    # 分时效榜（"hourly:Nd" / "daily:Nd" / "all:Nd"，服务端已按综合分排好序）：
    # 行压缩成 [总榜名次索引, 综合分, 温度分, 降水分, ±2°C, 晴雨TS, acc1, RMSE,
    # MAE, MBE, r, 斜率, 站间偏差, 晴雨准确率, ETS, POD, FAR, BIAS, 雨量误差,
    # 雨量比, 雨强ETS, 异常相关, 雨量技能, 有序雨强] —— 键名只出现一次、模型
    # 只传索引；下标即模板 JS 侧 LB_METRIC_COLS 的行数组下标，两处必须同步。
    # 2026-11 全指标披露：尾部追加 3 个**入分**指标槽（r_anom/amt_skill/
    # ord_skill，skill-v5 温度 20% / 降水 40% / 12% 权重的输入）。只追加在
    # 尾部、不动既有 0..20 的下标——行数组下标是页面 JS 与外部对账脚本共同
    # 消费的 load-bearing 契约。置信区间/覆盖时效只在总榜有意义（分榜不做
    # bootstrap）。单项指标值是分榜行自带的同档原始口径（_board_row 透传），
    # 页面页签直接渲染。无任何得分的榜不进内联（空榜没有读者）。
    #
    # **布局决策（P2，score_review_proposal）**：日温度的**分半指标**不进这张
    # 24 列行（不往行数组里加宽），改走独立的 `lbtemp` 块（下方）——行数组
    # 的 24 列下标是页面 JS（LB_METRIC_COLS）与外部对账脚本都在消费的
    # load-bearing 契约，加列就要三处同步并可能带坏既有消费者；分半值是
    # "日榜温度分如何复算" 的旁证数据，不是新的表列。两块靠
    # `lbtemp[day][i] ↔ lb.daily[day][i]`（第 i 项对第 i 行）对应。
    rank_idx = {r["m"]: i for i, r in enumerate(board)}
    lb: dict[str, dict] = {}
    for key, rows in lbs.items():
        if ":" not in key:
            continue
        track, _, day = key.partition(":")
        day_n = day[:-1] if day.endswith("d") else ""
        if track not in ("hourly", "daily", "all") or not day_n.isdigit():
            continue
        if not any(r.get("score") is not None for r in rows):
            continue
        lb.setdefault(track, {})[day_n] = [
            [rank_idx[r["model"]], _r(r.get("score")), _r(r.get("temp_score")),
             _r(r.get("precip_score")), _r(r.get("acc2"), 1),
             None if r.get("ts") is None else round(r["ts"], 2),
             _r(r.get("acc1"), 1), _r(r.get("rmse"), 2), _r(r.get("mae"), 2),
             _r(r.get("mbe"), 2), _r(r.get("r"), 2), _r(r.get("slope"), 2),
             _r(r.get("mbe_bdisp"), 2), _r(r.get("accr"), 1), _r(r.get("ets"), 2),
             _r(r.get("pod"), 1), _r(r.get("far"), 1), _r(r.get("bias"), 2),
             _r(r.get("amt_mae"), 2), _r(r.get("amt_bias"), 2),
             _r(r.get("grade_ets"), 2), _r(r.get("r_anom"), 2),
             _r(r.get("amt_skill"), 2), _r(r.get("ord_skill"), 2)]
            for r in rows if r["model"] in rank_idx
        ]

    # 日温度**分半**指标块（P2）：`{day: [{"mx": [8 值], "mn": [8 值]}, …]}`。
    # mx/mn 数组按 _DAILY_TEMP_RECON_KEYS 顺序（acc2, acc1, rmse, mae, mbe, r,
    # slope, mbe_bdisp），第 i 项对应 `lb.daily[day][i]`（同序数组）。这个块的
    # 内容由"复算需要什么"定义（slope-v2 的充分统计量；r_anom 属显示集，
    # 走 §03 的日最高/最低矩阵），不是"全部已评测指标"。精度取
    # 赋分时的原值（temp_metrics 的 round3），**不做二次取整**——否则复算
    # 从"逐位相等"掉回"近似成立"，核对就不再是可判准的断言。这是"发布"口径
    # 的唯一高精度分半通道：日榜行的均值列是给看数的读者，这个块是给复算的读者。
    def _half_keys(hal: dict) -> list:
        values = hal or {}
        return [values.get(k) for k in _DAILY_TEMP_RECON_KEYS]

    lbtemp: dict[str, list] = {}
    for key, rows in lbs.items():
        track, _, day = key.partition(":")
        day_n = day[:-1] if day.endswith("d") else ""
        if track != "daily" or not day_n.isdigit():
            continue
        if not any(r.get("score") is not None for r in rows):
            continue
        lbtemp[day_n] = [{"mx": _half_keys((r.get("temp_halves") or {}).get("max") or {}),
                          "mn": _half_keys((r.get("temp_halves") or {}).get("min") or {})}
                         for r in rows if r["model"] in rank_idx]
    # 复算不变量（P2）：发布出来的分半指标走 daily_temp_score 同一把尺，
    # 必须逐位复现发布出来的温度分。这条锁的是**发布契约**（键集/精度/半映射/
    # 对齐关系），不是评分本身——评分路径从不读 lbtemp。旧数据没有 temp_halves
    # 字段时（结论摘要级的月度归档重渲染）无值可对，跳过不报错；一旦有分半值，
    # 对不上就是发布坏了，就地炸出来（不允许"悄悄复算不上"）。
    _verify_daily_temp_halves(lb, lbtemp, scheme=scheme)

    # 实况对比：每站最近 72 小时，全部压成数值数组（键名只出现一次）
    WIN = 72
    ts = {}
    for st, payload in (report_data.get("timeseries") or {}).items():
        obs = payload.get("obs") or []
        obs = obs[-WIN:]
        models_ts = payload.get("models") or {}
        src = {}
        for m, series in models_ts.items():
            series = series[-WIN:]
            src[m] = {"t": [_r(x.get("temp")) for x in series],
                      "r": [_r(x.get("rain"), 2) for x in series]}
        ts[st] = {"t": [x["t"][5:16] for x in obs],
                  "obs": {"t": [_r(x.get("temp")) for x in obs],
                          "r": [_r(x.get("rain"), 2) for x in obs]},
                  "src": src}

    # 分站对比：每站每源带上全部已评测指标（温度 8 项 + 降水 10 项，与 §06
    # 指标下拉同一集合；降水为逐小时 0.1mm 诊断口径，与 §03 同源）。
    # 2026-11 全指标披露补齐：温度补 slope/intercept（单站口径就是该站自己的
    # 回归线，此前算而未示）、降水补连续量 rmse/mae/mbe 与误差准确率 1mm 档。
    stations: dict[str, dict] = {}
    for st, per_model in (report_data.get("per_station") or {}).items():
        stations[st] = {}
        for m, dims in per_model.items():
            t, p = dims.get("temp") or {}, dims.get("precip") or {}
            stations[st][m] = {
                "t": {k: _r(t.get(k), 2)
                      for k in ("acc1", "acc2", "rmse", "mae", "mbe", "r",
                                "slope", "intercept")},
                "r": {k: _r(p.get(k), 2)
                      for k in ("acc", "pod", "far", "ts", "ets", "bias",
                                "rmse", "mae", "mbe", "accerr_1p0")},
            }

    slim_meta = {
        "period_label": meta.get("period_label"),
        "is_monthly": bool(meta.get("is_monthly")),
        "start": meta.get("start"), "end": meta.get("end"),
        "effective_start": meta.get("effective_start"),
        "effective_end": meta.get("effective_end"),
        "effective_days": meta.get("effective_days"),
        "models": meta.get("models"), "stations": meta.get("stations"),
        "rain_threshold_mm": meta.get("rain_threshold_mm"),
        "rain_daily_threshold_mm": meta.get("rain_daily_threshold_mm"),
        "min_sample": meta.get("min_sample"),
        # 评分口径：归档重渲染据此回放；skill-v3 还要 k/参照窗口。
        "score_scheme": meta.get("score_scheme"),
        "score_ref_window_days": meta.get("score_ref_window_days"),
        "score_ref_min_days": meta.get("score_ref_min_days"),
        "score_ref_mode": meta.get("score_ref_mode"),
        "score_ref_smooth_days": meta.get("score_ref_smooth_days"),
        "rain_no_skill_buckets": meta.get("rain_no_skill_buckets"),
        # A7：R 的可审计披露（与 meta 同源，前端可逐项展示）
        "score_composite": meta.get("score_composite"),
        "score_v11": ({k: (meta.get("score_v11") or {}).get(k)
                       for k in ("alpha", "sigma_temp_c", "lead_half_life_days",
                                 "track_weights", "temp_target_weights",
                                 "min_events")}
                      if meta.get("score_v11") else None),
        "score_skill_parts": meta.get("score_skill_parts"),
        "score_skill_anchors": meta.get("score_skill_anchors"),
        "score_skill_penalties": meta.get("score_skill_penalties"),
        "reference_profile": meta.get("reference_profile"),
        "rank_reliability": meta.get("rank_reliability"),
        "gate_counts": meta.get("gate_counts"),
        "single_dim_summary": meta.get("single_dim_summary"),
        # skill-v7：逐行发布构成与证据门槛（页面首屏据此说明"谁在撑综合分"）
        "composite_basis_summary": meta.get("composite_basis_summary"),
        "publish_min_evidence": meta.get("publish_min_evidence"),
        "bucket_sd_R": meta.get("bucket_sd_R"),
        "champion_view": meta.get("champion_view"),
        # 份额在 v8 由 `diagnostics` 直接写到 meta 顶层；旧口径在 diagnostics 里。
        "composite_share": (meta.get("composite_share")
                            or (meta.get("diagnostics") or {}).get("composite_share")),
    }
    # P3（skill-v6）：强降水专项卡。只披露、不进任何分数，因此不参与这里的
    # 任何分数回放；按（轨道, 模型, 天桶）原样搬运，缺项留空。
    heavy = {}
    for src_key, out_key in (("precip_hourly_score", "hourly"),
                             ("precip_score_daily", "daily")):
        per_model = {}
        for m, buckets in (report_data.get(src_key) or {}).items():
            per_model[m] = {
                b: card for b, cell in (buckets or {}).items()
                if isinstance(card := (cell or {}).get("heavy_rain"), dict)}
            if not per_model[m]:
                del per_model[m]
        if per_model:
            heavy[out_key] = per_model
    slim_meta["heavy_rain_note"] = (
        "强降水（+4/+5/+6）只披露、不并入综合分：未检验 ≠ 能力为 0，"
        "也 ≠ 能力良好；事件数 <10 的档位不参与任何平均。"
        "1h 无独立第 6 级，只列到 +5。")
    return {"meta": slim_meta, "board": board, "lb": lb, "lbtemp": lbtemp,
            "heavy": heavy,
            "trend": trend,
            "temp": temp, "rain": rain, "tdmax": tdmax, "tdmin": tdmin,
            "rdaily": rdaily, "heat": heat, "ts": ts,
            "stations": stations, "coverage": {
                k: report_data.get("coverage", {}).get(k)
                for k in ("coverage_pct", "first_obs", "last_obs")}}


def _sparkline_svg(values: list, med: float | None = None,
                   w: int = 110, h: int = 30, color: str = "#205fa7") -> str:
    """服务端生成"得分随时效衰减"的行内走势 SVG（无 JS、无全局状态）。

    values 为按提前 1..N 天排列的综合分，None = 该档样本不足（折线在此断开）。
    med 为该榜全体源的中位分（灰色虚线参考线）——旧版这条线由前端 JS 按
    "当前轨道"注入全局变量，出现过"拆了声明忘了改引用→榜单整表消失"的
    事故（fc7c402 回归）；改为服务端渲染后，这条 bug 类别被整类消灭。
    """
    pts = [(i, v) for i, v in enumerate(values) if v is not None]
    if not pts:
        return ""
    vs = [p[1] for p in pts]
    lo, hi = min(vs + ([med] if med is not None else [])), \
        max(vs + ([med] if med is not None else []))
    span = (hi - lo) or 1.0
    pad = 3.0
    def px(i):
        return round(pad + i * (w - 2 * pad) / max(len(values) - 1, 1), 1)

    def py(v):
        return round(h - pad - (v - lo) * (h - 2 * pad) / span, 1)
    # None 断开处拆成多段 polyline
    segs, cur = [], [pts[0]]
    for prev, item in zip(pts, pts[1:]):
        if item[0] == prev[0] + 1:
            cur.append(item)
        else:
            segs.append(cur)
            cur = [item]
    segs.append(cur)
    lines = "".join(
        f'<polyline fill="none" stroke="{color}" stroke-width="1.6" '
        f'stroke-linejoin="round" stroke-linecap="round" '
        f'points="{" ".join(f"{px(i)},{py(v)}" for i, v in seg)}"/>' for seg in segs)
    med_line = ""
    if med is not None:
        med_line = (f'<line x1="{pad}" x2="{w - pad}" y1="{py(med)}" y2="{py(med)}" '
                    f'stroke="#94a3b8" stroke-width="1" stroke-dasharray="3 3"/>')
    dot = (f'<circle cx="{px(pts[-1][0])}" cy="{py(pts[-1][1])}" r="2.2" '
           f'fill="{color}"/>')
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'aria-hidden="true">{med_line}{lines}{dot}</svg>')


def _hero_curve_svg(report_data: dict, w: int = 1440, h: int = 220) -> str:
    """Hero 背景装饰：第一站最近 72 小时**实况气温**的平滑曲线。

    报告的全部结论都建立在"拿实况说话"上——把真实观测画进版面，装饰即方法论。
    温度是逐小时原值，跨日夜的锯齿正是"天气"本身，不做平滑处理。

    72h 窗口在**本函数内部**裁剪，不依赖上游 _build_timeseries 恰好已截到 72h：
    那是隐式前提，上游窗口一变（或 summary 重放带来更长 obs）曲线点数就失控，
    与文档"最近 72 小时"不再相符。取站显式按最小站 id，不依赖 dict 插入序。
    """
    ts = report_data.get("timeseries") or {}
    if not ts:
        return ""
    first = ts[min(ts)]
    temps = [x.get("temp") for x in (first.get("obs") or [])[-72:]
             if x.get("temp") is not None]
    if len(temps) < 24:
        return ""
    lo, hi = min(temps), max(temps)
    span = (hi - lo) or 1.0
    n = len(temps)
    pts = " ".join(
        f"{round(i * w / (n - 1), 1)},{round(h - 30 - (v - lo) * (h - 70) / span, 1)}"
        for i, v in enumerate(temps))
    return (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" '
            f'aria-hidden="true"><polyline fill="none" stroke="rgba(125,211,252,.55)" '
            f'stroke-width="2" points="{pts}"/></svg>')


def _reports_root() -> Path:
    """报告输出根目录；每次调用动态读环境变量，便于测试用 monkeypatch 重定向。"""
    return Path(os.environ.get(
        "WEATHER_EVAL_REPORTS_ROOT",
        Path(__file__).resolve().parents[3] / "reports",
    ))


def _list_archives(root: Path) -> list[str]:
    """扫描月度归档目录，返回月份列表（新→旧，如 ["2026-08", "2026-07"]）。"""
    monthly_dir = root / "monthly"
    if not monthly_dir.exists():
        return []
    return sorted((p.stem for p in monthly_dir.glob("*.html")), reverse=True)


@lru_cache(maxsize=1)
def view_fingerprint() -> str:
    """**视图指纹**：决定报告页面样貌的那批源码的内容哈希（短十六进制串）。

第一性原理（2026-10 引入）：报告页 = ``render(数据, 代码)`` 的纯函数结果。
    数据（某自然月的评估结论）应当冻结；HTML 只是该数据在**当前代码**下的一个
    视图（缓存）。代码一变（UI 重构、评分斜率调整……），缓存即过期，须重求值。
    指纹把"代码版本"从抽象变成可比较的字符串：产物里盖一个，重建前比一次，
    一致就跳过、不一致才重算——平时零成本，改代码时自动刷新历史月榜。

    取源码内容哈希而非版本号/git sha：内容《改了什么》比提交时间更贴近"视图会
    不会变"；也不依赖 git 在场。覆盖范围 = 决定视图的三类源：包内 ``*.py``、
    模板 ``*.j2``、以及配置 ``config/stations.yaml``（含评分斜率等口径，使
    "评分体系更新"同样触发重建）。源码不可读（打包成 wheel 等无源码场景）时
    该文件被跳过，指纹退化为其余文件的哈希，不会抛错。
    """
    # 本文件在 .../src/weather_eval/report/render.py。
    #   pkg_root = .../src/weather_eval   （包内所有 *.py 与模板）
    #   project  = .../                   （仓库根，config/ 在这里）
    # 旧实现把 `base` 取成了 `report/`（本文件的 parent），于是只哈希到 3 个
    # 报告模块 + 1 个模板，`diagnostics.py` 之外的评分代码全在指纹之外；而配置
    # 用 `base.parents[1]` 算成 `src/config/stations.yaml`——那个路径**不存在**，
    # `is_file()` 静默为假，配置从未被纳入指纹。两头都错，且都不报错：指纹依然
    # 稳定地算出一个值，只是它不代表"决定这张视图的那批源"，历史月榜在评分口径
    # 变更后不会失效。逐个显式判定，取不到再退到上一级，绝不静默跳过配置。
    pkg_root = Path(__file__).resolve().parent.parent        # .../src/weather_eval
    project_root = pkg_root.parent.parent                    # 仓库根
    files: list[tuple[str, Path]] = []
    for p in sorted(pkg_root.rglob("*.py")) + sorted(pkg_root.rglob("*.j2")):
        if "__pycache__" in p.parts:
            continue
        files.append((p.relative_to(pkg_root).as_posix(), p))
    cfg = project_root / "config" / "stations.yaml"
    if cfg.is_file():
        files.append(("config/stations.yaml", cfg))
    else:
        # 源码树里的 config 缺失（打包安装等）→ 明确说出来，不要静默少哈希一项
        logging.getLogger(__name__).debug(
            "视图指纹未纳入配置（%s 不存在）", cfg)
    h = hashlib.sha256()
    for name, p in files:
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        try:
            h.update(p.read_bytes())
        except OSError:
            continue
    return h.hexdigest()[:16]


_FP_RE = re.compile(r'name="wx-render-fp" content="([0-9a-f]{8,64})"')


def _embedded_fingerprint(path: Path) -> str | None:
    """读回产物头部盖下的视图指纹（``<head>`` 的 meta，见模板头部）。

    只读文件头 ~4KB——meta 紧邻 ``<title>``，远在前段；避免为几个字节把整份
    MB 级 HTML 读进内存。无指纹（旧版产物/非本模板产物）返回 None，调用方据此
    判为"过期"并重建。
    """
    try:
        head = path.open(encoding="utf-8").read(4096)
    except OSError:
        return None
    m = _FP_RE.search(head)
    return m.group(1) if m else None



def _js_json(obj) -> str:
    """序列化为紧凑 JSON 并转义 </：防止数据中的 </script> 提前闭合内联脚本。

    separators 显式去掉默认的 ", "/": " 空格——内联 JSON 达 MB 级，紧凑分隔符
    白省 10~15% 页面体积（P3-4）。对所有内联进 <script> 的 JSON 统一走这里
    （与 storage 的原子写一样，是"写进仓库的每一份产物都要过"的基础防护）。"""
    # allow_nan=False（第四轮 P2-6）：裸 NaN 不是合法 JSON（RFC 8259），
    # JS 侧会显示成字面量 "NaN" 而不是 "—"。非有限值让它在**生成期**炸出来
    # （上游的 _fin/_r 才是清洗点），绝不带病上线。
    # `</` 之外还要转义 `<!--`：HTML 规范里 <script> 内出现 "<!--" + "<script"
    # 序列会进入 script data escaped 解析状态，可致脚本提前截断——数据键来自
    # 站点 id/模型名（可控），一行成本把这一类整族堵死。
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False)
            .replace("</", "<\\/").replace("<!--", "<\\!--"))


def _atomic_write_text(path: Path, text: str) -> None:
    """临时文件 + 原子 rename 落盘，避免中途失败留下半截 HTML
    （半文件会被 git-auto-commit 收走并部署到 Pages）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, 0o644)   # mkstemp 默认 0600，恢复常规读权限
        os.replace(tmp, path)
    except BaseException:
        # os.fdopen 抛错时它还没接管 fd，描述符会就此泄漏（与
        # storage._atomic_write_json 同一教训：长跑进程最终撞 ulimit）
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _split_map(text: str) -> tuple[str, str]:
    """把一条换算白话拆成「主式」与「括注」两段。

    SCORE_MAP_TEMPLATES 的条目形状都是 ``主式（括注说明）``——表格里主式要
    一眼可读、括注是次要说明。混成一整行既难扫（十几行长句连成一片），也难换行
    （长句是把表格顶出卡片的元凶之一）。不符合该形状的原样整段进主式，信息不丢。
    """
    if "（" in text and text.endswith("）"):
        head, tail = text.split("（", 1)
        return head.strip(), tail[:-1].strip()
    return text, ""


def _score_parts_rows(parts) -> list[dict]:
    """把得分构成表转成模板可渲染的行（权重百分比 + 白话换算说明）；函数本体不序列化。

    换算说明是带 {lam}/{per}/{sat} 槽位的模板，这里按**当期斜率**填成白话——
    斜率是季度标定值（config eval.score_slopes），重标定后页面自动跟着走。
    """
    rows = []
    for (k, w, label, mp, _fn) in parts:
        text = score_map_text(k, mp)
        formula, note = _split_map(text)
        rows.append({"key": k, "weight": w, "pct": round(w * 100), "label": label,
                     "map": text, "formula": formula, "note": note})
    return rows


def _issue_anchor_rows(report_data: dict) -> dict | None:
    """起报锚点披露表的分组视图（页面「🧭 各源的"起报时刻"到底是什么」一节）。

    这一节存在的理由是**给榜上的 ⚠️ 口径存疑一个出处**，而不是逐条复述契约。
    旧版是一张平表，两个第一性问题没被回答：

    - 逐行重复同一句「（另有 N 份历史存档未声明，随归档递减）」，多数行的存疑列
      是一串「—」——真正要看的挂旗源混在灰字里；
    - 语义 + 存疑都是长句，单元格 nowrap 把表顶出卡片（body 是 overflow-x:clip，
      溢出部分直接被裁掉，桌面端连横向滚动条都拿不回来）。

    重排成两块：**挂旗的在前**（理由原样保留，即榜上 ⚠️ 悬停看到的同一段话），
    **其余按锚点语义归组**（语义用 rowspan 只说一遍，未声明份数退成一列数字）。
    组内沿用榜内序（dict 插入序），读者仍可按名次找家。

    ``issue_source_note``（"仍有 N 份快照未声明锚点语义"）不上屏：它只是把已经
    成列的未声明数字换个说法再念一遍，重复即噪音；未声明的**含义**由页面在表头
    前用一句话统一解释（早于元数据契约的历史快照，不计争议）。
    """
    anchors = ((report_data.get("meta") or {}).get("issue_anchors")) or {}
    flagged: list[dict] = []
    clean: list[dict] = []
    for m, ia in anchors.items():
        # 与旧版同一过滤：没有 issue_source、且也没有"历史未声明"可披露的不进表
        if not (ia.get("issue_source")
                and (ia.get("issue_source") != "unknown"
                     or ia.get("issue_source_undeclared"))):
            continue
        row = {
            "m": m,
            "name": MODEL_LABELS.get(m, m),
            "semantic": ia.get("issue_source_label") or "—",
            "undeclared": ia.get("issue_source_undeclared") or None,
            "reason_text": "；".join(ia.get("disputed_reasons") or []),
        }
        (flagged if ia.get("disputed") else clean).append(row)

    groups: list[dict] = []
    by_semantic: dict[str, dict] = {}
    for row in clean:
        g = by_semantic.get(row["semantic"])
        if g is None:
            g = {"semantic": row["semantic"], "members": []}
            by_semantic[row["semantic"]] = g
            groups.append(g)
        g["members"].append(row)

    if not flagged and not groups:
        return None
    return {"flagged": flagged, "groups": groups,
            "n_flagged": len(flagged), "n_clean": len(clean),
            "n_total": len(flagged) + len(clean)}


def render_report_html(report_data: dict, title: str | None = None,
                       base: str = "./", archives: list[str] | None = None,
                       station_labels: dict[str, str] | None = None) -> str:
    """渲染一份报告 HTML。

    base：本报告文件到 reports/ 根的相对前缀（根目录 ./ ，monthly/ 子目录 ../ ），
          用于定位 vendor/echarts.min.js 与归档链接。
    archives：月度归档月份列表，显示在页脚"月度归档"区。
    station_labels：站点 id → 中文名（如 wuzhou → 梧州气象站），缺省时页面显示 id。
    """
    tpl = env.get_template("report.html.j2")
    # 评分斜率/缩放的回放统一由 _slim_report 入口负责（必须先于任何复算，
    # 见该函数内的注释）——这里不再重复装载，避免"两处各自决定用哪把尺"。
    # 锁住"回放 meta 参数 + 生成内联复算视图"：与 build_report 共用同一把锁，
    # 防止同进程另一份报告在回放之后、复算之前把全局参数改掉。
    with score_params_lock():
        slim_json = _js_json(_slim_report(report_data))
    labels_json = _js_json(MODEL_LABELS)
    colors_json = _js_json(MODEL_COLORS)

    # 排行榜每行的"得分随时效衰减"走势线在服务端算好（小时口径，1~16 天）：
    # 中位参考线也在此计算——旧版这条线由前端 JS 按"当前轨道"注入全局变量，
    # 出现过"拆了声明忘了改引用 → 榜单整表消失"的事故（fc7c402 回归）；
    # 改为服务端渲染后，这一 bug 类别被整类消灭。
    trend_hourly = ((report_data.get("score_trend") or {}).get("hourly") or {})
    overall_trend = trend_hourly.get("overall") or {}
    lb_all_rows = (report_data.get("leaderboards") or {}).get("all") or []
    _med_vals = sorted(v for per in overall_trend.values()
                       for v in per.values() if v is not None)
    spark_med = _median(_med_vals)
    spark_svg = {r["model"]: _sparkline_svg(
        [overall_trend.get(r["model"], {}).get(f"{i}d") for i in range(1, 17)],
        spark_med)
        for r in lb_all_rows}
    hero_curve = _hero_curve_svg(report_data)
    # 诊断层（审查 P1-3）：跨源相关 / 留一源 / 口径走廊 / 指纹漂移 / 封存滞后。
    # 这些数字回答的是"这个第几名值多少信任"，与"谁第几名"属于两类问题，
    # 因此单开一个折叠区，绝不塞进榜单里干扰名次阅读。
    diag = (report_data.get("meta") or {}).get("diagnostics") or {}

    # 起报锚点披露：挂旗的源在前、其余按语义归组（见 _issue_anchor_rows 的 docstring）
    anchors = _issue_anchor_rows(report_data)

    # P3（skill-v6）：强降水专项卡的**服务端**视图。
    # 只给小时轨最近一个提前量的卡片做样例展示（全部明细走 slim_json），
    # 因为服务端表格的价值是"读者能一眼看到它存在且不参与综合分"，
    # 而不是把 33 源 × 16 档铺满页面（内联体积 ∝ 页面画的东西）。
    heavy_view = None
    for _track, _src_key in (("hourly", "precip_hourly_score"),
                             ("daily", "precip_score_daily")):
        _per = report_data.get(_src_key) or {}
        for _m, _buckets in _per.items():
            for _bk, _cell in (_buckets or {}).items():
                _card = (_cell or {}).get("heavy_rain")
                if isinstance(_card, dict) and _card.get("levels"):
                    heavy_view = {"track": _track, "model": _m,
                                  "bucket": _bk, **(_card or {})}
                    break
            if heavy_view:
                break
        if heavy_view:
            break

    _scheme = str((report_data.get("meta") or {}).get("score_scheme")
                  or "slope-v2")
    # skill-v6 也是技能量表口径：漏掉它会让页面回落到 slope-v2 的旧权重表，
    # 于是"评分构成"表与生产权重逐项不符（single-source-of-truth 破功）。
    _skill_scheme = _scheme in ("skill-v3", "skill-v4", "skill-v5",
                                "skill-v6", "skill-v7", "skill-v8",
                                "skill-v9", "skill-v10", "skill-v11")
    # "名次分 R / 技能分 S 是两个构念"是 v5 家族语义：模板里凡是解释这套语义的
    # 门控一律引用这里的家族判定，不得各自写死口径名（§11.8 事故类别——
    # 写死 'skill-v5' 曾让 v6 页面静默失去全部 R/S 解释，读者拿榜面的 R 去对
    # §02 走势图的 S，自然"对不上"）。取本报告自己的 meta 而非进程全局尺：
    # 归档月报重渲染时全局尺可能属于另一份报告。
    _v5_family = is_v5_family(_scheme)
    _v7_family = is_v7_family(_scheme)
    _v8_family = is_v8_family(_scheme)
    _v9_family = is_v9_family(_scheme)
    _v10_family = is_v10_family(_scheme)
    _v11_family = is_v11_family(_scheme)
    _v12_family = is_v12_family(_scheme)
    _v13_family = is_v13_family(_scheme)
    _temp_parts = TEMP_SKILL_PARTS if _skill_scheme else TEMP_SCORE_PARTS
    _precip_parts = (PRECIP_SKILL_PARTS if _skill_scheme
                     else PRECIP_SCORE_PARTS)
    return tpl.render(
        report=report_data,
        v5_family=_v5_family,
        v7_family=_v7_family,
        v8_family=_v8_family,
        v9_family=_v9_family,
        v10_family=_v10_family,
        v11_family=_v11_family,
        v12_family=_v12_family,
        v13_family=_v13_family,
        diag=diag,
        anchors=anchors,
        heavy_view=heavy_view,
        slim_json=slim_json,
        spark_med=spark_med,
        spark_svg=spark_svg,
        hero_curve=hero_curve,
        model_labels=MODEL_LABELS,
        model_colors=MODEL_COLORS,
        model_labels_json=labels_json,
        model_colors_json=colors_json,
        model_families_json=_js_json(MODEL_FAMILIES),
        score_temp_parts=_score_parts_rows(_temp_parts),
        score_precip_parts=_score_parts_rows(_precip_parts),
        station_labels=station_labels or {},
        station_labels_json=_js_json(station_labels or {}),
        archives=archives or [],
        title=title or "天气预报准确度检验报告",
        generated_at=now_beijing().strftime("%Y-%m-%d %H:%M"),
        view_fp=view_fingerprint(),
        base=base,
    )


def write_health_page(html: str) -> Path:
    """写 reports/health.html（源健康度看板，P1-8）。与主报告同根、同样原子写。"""
    root = _reports_root()
    root.mkdir(parents=True, exist_ok=True)
    out = root / "health.html"
    _atomic_write_text(out, html)
    return out


def write_live_report(report_data: dict, station_labels: dict[str, str] | None = None) -> Path:
    """写主报告：覆盖 reports/index.html（Pages 首页）。

    每次运行都基于跨月累计窗口（数据起点 → 现在）重算——月度归档另有
    write_monthly_report，两榜分工见模块 docstring。"""
    root = _reports_root()
    root.mkdir(parents=True, exist_ok=True)
    out = root / "index.html"
    _atomic_write_text(out, render_report_html(
        report_data, base="./", archives=_list_archives(root),
        station_labels=station_labels))
    return out


def write_monthly_report(report_data: dict, station_labels: dict[str, str] | None = None,
                         force: bool = False) -> Path:
    """写月度归档：reports/monthly/YYYY-MM.html，写后不再变动（冻结档案）。

    已存在的归档默认拒绝重写——防止手动 dispatch 或归档条件重复触发悄悄改写
    冻结数据；确需重建时显式传 force=True。
    归档页脚的归档列表包含自身——读者在任意归档页应看到完整的归档导航。
    """
    root = _reports_root()
    monthly_dir = root / "monthly"
    monthly_dir.mkdir(parents=True, exist_ok=True)
    month = report_data["meta"]["period_label"]
    out = monthly_dir / f"{month}.html"
    if out.exists() and not force:
        logger.warning("月度归档 %s 已存在，跳过重写（冻结档案不再变动；确需重建请使用 --force）", out)
        return out
    archives = sorted({*_list_archives(root), month}, reverse=True)
    _atomic_write_text(out, render_report_html(
        report_data, title=f"{month} 月度归档 · 天气预报准确度检验报告",
        base="../", archives=archives,
        station_labels=station_labels))
    return out
