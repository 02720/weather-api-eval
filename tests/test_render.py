from datetime import datetime, timedelta

from weather_eval import storage
from weather_eval.evaluate import build_report
from weather_eval.report.render import render_report_html, write_live_report, write_monthly_report
from weather_eval.timeutil import iso


def _populate(tmp_path, monkeypatch):
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    # 30 天观测（用确定性模式）
    obs = []
    for h in range(30 * 24):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 5),
                    "rain": 1.0 if h % 12 == 0 else 0.0})
    storage.save_obs("s1", obs)
    # 多个起报快照，使按天 offset 与逐小时桶都有足够样本
    for day in range(0, 6):
        issue = start + timedelta(days=day, hours=0)
        times = [iso(start + timedelta(days=day, hours=hh)) for hh in range(24 * 4)]
        snap = {
            "issue_iso": iso(issue), "station_id": "s1", "source": "open-meteo",
            "models": ["ecmwf_ifs"], "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
            "hourly_time": times,
            "data": {"ecmwf_ifs": {
                "temperature_2m": [20.0 + (day + hh % 5) % 5 + 0.5 for hh in range(24 * 4)],
                "precipitation": [1.0 if hh % 12 == 0 else 0.0 for hh in range(24 * 4)],
            }},
        }
        storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)
def test_inline_json_is_slim(tmp_path, monkeypatch):
    """2026-09 体积守卫：内联 JSON ∝ 页面画的东西，而不是 ∝ 评估算过的东西。

    旧版把完整评估输出（≈1.8MB）原样内联；重构后只内联图表用字段。
    本测试用"多源大窗口"的真实形状数据锁住上限——任何把全量数据重新塞回
    页面的改动都会在这里变红。"""
    from weather_eval.report.render import _slim_report

    _populate(tmp_path, monkeypatch)
    start = datetime(2026, 8, 1, 0, 0)
    end = datetime(2026, 8, 30, 23, 0)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5}
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start, end, "2026-08")
    slim = _slim_report(data)
    import json as _json
    size = len(_json.dumps(slim, ensure_ascii=False))
    assert size < 60_000, f"内联视图 {size:,} 字节，超出预算（检查 _slim_report 是否泄漏了全量字段）"
    # 页面产物整体也设上限（真实数据 ≈330KB；放宽到 600KB 覆盖模板自身变化）
    html = render_report_html(data)
    assert len(html.encode()) < 600_000
def test_write_monthly_report_creates_frozen_archive(tmp_path, monkeypatch):
    """月度归档写入 monthly/YYYY-MM.html：相对路径前缀 ../、返回链接、归档列表。"""
    _populate(tmp_path, monkeypatch)
    monkeypatch.setenv("WEATHER_EVAL_REPORTS_ROOT", str(tmp_path / "reports"))
    start = datetime(2026, 8, 1, 0, 0)
    end = datetime(2026, 8, 30, 23, 0)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5}
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start, end, "2026-08", is_monthly=True)

    out = write_monthly_report(data, station_labels={"s1": "一号站"})
    assert out.name == "2026-08.html"
    html = out.read_text(encoding="utf-8")
    # 子目录页面：ECharts 与返回链接都走 ../ 前缀
    assert '"../vendor/echarts.min.js"' in html or "'../vendor/echarts.min.js'" in html \
        or "../vendor/echarts.min.js" in html
    assert "index.html" in html                # 返回本月实时报告的链接
    assert "月度归档" in html                   # 冻结徽章
    assert "一号站" in html
    # 归档页脚的归档列表包含自身（读者在任意归档页看到完整归档导航）
    assert "monthly/2026-08.html" in html


def test_write_monthly_report_never_rewrites_frozen_archive(tmp_path, monkeypatch):
    """冻结档案保护：已存在的归档默认拒绝重写（内容与 mtime 均不变），--force 才重建。"""
    _populate(tmp_path, monkeypatch)
    monkeypatch.setenv("WEATHER_EVAL_REPORTS_ROOT", str(tmp_path / "reports"))
    start = datetime(2026, 8, 1, 0, 0)
    end = datetime(2026, 8, 30, 23, 0)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5}
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start, end, "2026-08", is_monthly=True)

    first = write_monthly_report(data)
    mtime = first.stat().st_mtime_ns
    content = first.read_text(encoding="utf-8")
    # 再次写入（如同 1 号当天的后续运行/手动 dispatch）：内容与 mtime 均不变
    again = write_monthly_report(data)
    assert again == first
    assert first.stat().st_mtime_ns == mtime
    assert first.read_text(encoding="utf-8") == content
    # --force 显式重建：允许重写
    write_monthly_report(data, force=True)
    assert first.stat().st_mtime_ns != mtime


def test_all_models_registered_in_report_layer():
    """P2-2 守卫：config 的每个模型必须登记在报告层三张表里。

    README 的扩展契约写明"新增源只需改 SOURCE_SPECS + config + CI，评估与报告
    逻辑无需改动"——但 MSN 接入时漏登了 MODEL_LABELS/MODEL_COLORS/MODEL_FAMILIES，
    它以原始 id 显示在总榜第 3 名附近且不属于任何源分组。这条测试把该契约变成
    机器可校验的：任何新源漏登任何一张表，CI 直接红。"""
    from weather_eval.config import load_config
    from weather_eval.report import render

    cfg = load_config()
    fam = {m for f in render.MODEL_FAMILIES for m in f["models"]}
    for m in cfg.models:
        assert m in render.MODEL_LABELS, f"{m} 缺中文名（MODEL_LABELS）"
        assert m in render.MODEL_COLORS, f"{m} 缺配色（MODEL_COLORS）"
        assert m in fam, f"{m} 缺源分组（MODEL_FAMILIES）"


def test_inline_json_is_compact():
    """P3-4：内联 JSON 用紧凑分隔符（MB 级内联数据白省 10~15% 体积）。"""
    from weather_eval.report.render import _js_json
    out = _js_json({"a": [1, 2], "b": "中文</script>"})
    assert ": " not in out and ", " not in out
    assert "<\\/" in out            # </ 转义仍在
    import json as _json
    assert _json.loads(out.replace("<\\/", "</")) == {"a": [1, 2], "b": "中文</script>"}
def test_issue_anchor_rows_puts_flags_first_then_groups():
    """起报锚点披露重排（2026-10 呈现重构）：例外优先、其余按语义归组。

    旧版是一张平表：同一句「（另有 N 份历史存档未声明，随归档递减）」逐行重复、
    20 行存疑列是一串「—」，真正要看的挂旗源埋在灰字里（且长句 nowrap 把表顶出
    卡片）。这里锁住新结构的性质：disputed 单独成块在前、其余按语义归组且组内
    保序、未声明只留一个数字。
    """
    from weather_eval.report.render import _issue_anchor_rows

    anchors = {
        "a1": {"issue_source": "axis_start",
               "issue_source_label": "时间轴首点（产品的起始时刻）",
               "issue_source_undeclared": 100,
               "issue_source_note": "仍有 100 份快照未声明锚点语义",
               "disputed": False, "disputed_reasons": []},
        "a2": {"issue_source": "axis_start",
               "issue_source_label": "时间轴首点（产品的起始时刻）",
               "issue_source_undeclared": 96,
               "disputed": False, "disputed_reasons": []},
        "b1": {"issue_source": "model_run", "issue_source_label": "模式轮次（真实起报时次）",
               "issue_source_undeclared": 188,
               "disputed": False, "disputed_reasons": []},
        "bad": {"issue_source": "request_floor",
                "issue_source_label": "请求时刻下取整（≈抓取时刻）",
                "issue_source_undeclared": 316, "disputed": True,
                "disputed_reasons": ["起报锚点语义为「请求时刻下取整（≈抓取时刻）」",
                                     "最近城市吸附（平均 3.5 km，代表城市而非站点）"]},
        "none": {"issue_source": None, "issue_source_undeclared": 0,
                 "disputed": False, "disputed_reasons": []},   # 无可披露 → 不进表
    }
    out = _issue_anchor_rows({"meta": {"issue_anchors": anchors}})

    assert (out["n_total"], out["n_flagged"], out["n_clean"]) == (4, 1, 3)
    # 例外在前：挂旗的源单独成块，理由原样保留（= 榜上 ⚠️ 悬停看到的同一段话）
    assert [r["m"] for r in out["flagged"]] == ["bad"]
    assert out["flagged"][0]["reason_text"] == "；".join(anchors["bad"]["disputed_reasons"])
    # 其余按语义归组，组内保持榜内序（dict 插入序）
    assert [g["semantic"] for g in out["groups"]] == ["时间轴首点（产品的起始时刻）",
                                                      "模式轮次（真实起报时次）"]
    assert [r["m"] for r in out["groups"][0]["members"]] == ["a1", "a2"]
    # 未声明只留数字；逐行复述该数字的 note 不上屏（重复即噪音）
    assert out["groups"][0]["members"][0]["undeclared"] == 100
    rows = out["flagged"] + [r for g in out["groups"] for r in g["members"]]
    assert all("note" not in r for r in rows)
    # 一份可披露信息都没有 → None，模板据此整节不渲染
    assert _issue_anchor_rows({"meta": {}}) is None


def test_score_parts_rows_split_formula_from_note():
    """评分构成表把换算白话拆成「主式 + 括注」：信息一条不丢（可拼回原文）。

    SCORE_MAP_TEMPLATES 的每条都是 ``主式（说明）`` 的形状；页面里主式要一眼
    可读、括注退灰并放开换行——旧版整句一格、且 nowrap，正是把表顶出卡片的长句。
    """
    from weather_eval.report.render import _score_parts_rows, _split_map, TEMP_SCORE_PARTS

    assert _split_map("主式（括注）") == ("主式", "括注")
    assert _split_map("没有括注") == ("没有括注", "")

    rows = _score_parts_rows(TEMP_SCORE_PARTS)
    assert len(rows) == 8          # 2026-10 全指标审计 7 项 + 第二轮新增站间一致性
    for r in rows:
        rebuilt = f"{r['formula']}（{r['note']}）" if r["note"] else r["formula"]
        assert rebuilt == r["map"], "拆分不得丢字：主式+括注必须拼回原文"
        assert r["formula"]
    acc2 = next(r for r in rows if r["key"] == "acc2")
    assert acc2["formula"].startswith("百分比×") and "个百分点扣 1 分" in acc2["note"]


def render_mod_path():
    from weather_eval.report import render
    return render.__file__


# --------------------------------------------------------------- 视图随代码重建
# 第一性原理（2026-10）：报告页 = render(该月数据, 代码)。数据冻结、视图随代码
# 重求值——产物头部盖一份"视图指纹"，重建前逐份比对，一致即跳过、不一致才重渲。
# 这几条测试锁住该机制：指纹入产物、陈旧触发重建、最新不重写、无原料不崩。

def _monthly_fixture(tmp_path, monkeypatch):
    """铺 2026-08 的观测+快照，返回 (cfg_stub 用不到, 该月 build_report 结果)。"""
    _populate(tmp_path, monkeypatch)
    monkeypatch.setenv("WEATHER_EVAL_REPORTS_ROOT", str(tmp_path / "reports"))
    start = datetime(2026, 8, 1, 0, 0)
    end = datetime(2026, 8, 30, 23, 0)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5}
    return build_report(["s1"], ["ecmwf_ifs"], cfg, start, end,
                        "2026-08", is_monthly=True)


class _StubCfg:
    """refresh_monthly_archives 只从 cfg 取 stations（用于站点中文名）。"""
    stations: list = []


def test_report_embeds_view_fingerprint(tmp_path, monkeypatch):
    """主报告与月榜都盖视图指纹 meta，且可由 _embedded_fingerprint 读回。"""
    from weather_eval.report import render

    data = _monthly_fixture(tmp_path, monkeypatch)
    fp = render.view_fingerprint()
    assert fp and len(fp) >= 8

    html = render.render_report_html(data)
    assert f'name="wx-render-fp" content="{fp}"' in html

    out = render.write_monthly_report(data, force=True)
    assert render._embedded_fingerprint(out) == fp
    # 无指纹/非本模板产物回退为 None（调用方据此判过期）
    plain = tmp_path / "reports" / "monthly" / "2020-01.html"
    plain.write_text("<html><head></head></html>", encoding="utf-8")
    assert render._embedded_fingerprint(plain) is None


def test_refresh_rebuilds_stale_archive(tmp_path, monkeypatch):
    """产物指纹陈旧时，refresh 用最新代码重建，并盖上当前指纹。"""
    from weather_eval.report import render
    import weather_eval.__main__ as m

    data = _monthly_fixture(tmp_path, monkeypatch)
    out = render.write_monthly_report(data, force=True)

    # 模拟"代码变了"：当前指纹换成一个与产物不同的值（重建数据源已备好，
    # 直接注入，跳过昂贵的全量重算——本测试只锁指纹判定与落盘这一环）
    monkeypatch.setattr(render, "view_fingerprint", lambda: "deadbeefcafe0000")
    monkeypatch.setattr(m, "_rebuild_month_data", lambda cfg, month: data)

    n = m.refresh_monthly_archives(_StubCfg())
    assert n == 1
    assert render._embedded_fingerprint(out) == "deadbeefcafe0000"


def test_refresh_skips_when_fingerprint_current(tmp_path, monkeypatch):
    """指纹与当前代码一致 → 零重建、零重算，产物 mtime 不变。"""
    from weather_eval.report import render
    import weather_eval.__main__ as m

    data = _monthly_fixture(tmp_path, monkeypatch)
    out = render.write_monthly_report(data, force=True)
    mtime = out.stat().st_mtime_ns

    called = []
    monkeypatch.setattr(m, "_rebuild_month_data",
                        lambda cfg, month: (called.append(month), data)[1])
    assert m.refresh_monthly_archives(_StubCfg()) == 0
    assert called == []                            # 未触发任何重算
    assert out.stat().st_mtime_ns == mtime         # 未重写


def test_refresh_keeps_unrebuildable_month(tmp_path, monkeypatch, caplog):
    """原始快照与结论摘要皆缺失的月份：告警并保留原样，不写坏产物。"""
    import logging
    from weather_eval.report import render
    import weather_eval.__main__ as m

    data = _monthly_fixture(tmp_path, monkeypatch)
    out = render.write_monthly_report(data, force=True)
    before = out.read_text(encoding="utf-8")

    monkeypatch.setattr(render, "view_fingerprint", lambda: "newfpmustdiffer")
    monkeypatch.setattr(m, "_rebuild_month_data", lambda cfg, month: None)

    with caplog.at_level(logging.WARNING):
        assert m.refresh_monthly_archives(_StubCfg()) == 0
    assert "无法用最新代码重建" in caplog.text
    assert out.read_text(encoding="utf-8") == before


def test_rebuild_month_data_source_priority(tmp_path, monkeypatch):
    """重建数据源优先级：保留期内原始快照 > 结论摘要 > 无（None）。"""
    import json as _json
    import weather_eval.__main__ as m

    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))   # 空数据根

    class _C:
        station_ids: list = []
        models: list = []
        eval: dict = {}

    # 两者皆无 → None（如 2026-07）
    assert m._rebuild_month_data(_C(), "2026-07") is None

    # 只有结论摘要 → 用它渲染结论级页面（期号/总榜非空才判为已固化）
    storage._atomic_write_json(storage.period_summary_path("2026-07"), {
        "period": "2026-07", "meta": {"period_label": "2026-07"},
        "leaderboards": {"all": [{"model": "ecmwf_ifs", "score": 1.0}]},
    })
    data = m._rebuild_month_data(_C(), "2026-07")
    assert isinstance(data, dict) and data["period"] == "2026-07"
    assert _json.loads(storage.period_summary_path("2026-07").read_text(encoding="utf-8"))


def test_summary_only_report_hides_detail_sections(tmp_path, monkeypatch):
    """结论级页面（原始快照已出仓、只剩 summary.json）：隐藏需逐样本原料的图节，
    榜单仍服务端渲染，并给出"结论摘要版"说明——不留空图框。

    摘要形状与 ``__main__._write_period_summary`` 固化的完全一致（meta/coverage/
    scorecard/leaderboards，无逐样本明细数组），故用真实 build_report 结果裁剪而来。
    """
    from weather_eval.report import render

    data = _monthly_fixture(tmp_path, monkeypatch)
    summary = {
        "period": data["meta"]["period_label"], "frozen_at": "2026-09-01 06:00",
        "note": "原始快照出仓后的唯一可复核来源",
        "meta": data["meta"], "coverage": data.get("coverage"),
        "scorecard": data.get("scorecard"), "leaderboards": data["leaderboards"],
    }
    html = render.render_report_html(summary, title="摘要版")

    assert 'id="summary-only"' in html            # 摘要版说明在
    for el in ("chartDecay", "chartWx", "chartHeat", "chartTs", "chartStation"):
        assert f'id="{el}"' not in html, f"无原料却渲染了 {el}"
    assert 'id="lbTable"' in html                 # 榜单照常服务端渲染




# ---------------------------------------------------------------------------
# P2 复算不变量（score_review_proposal §2 P2）：日榜温度分必须能由**发布的
# 分半指标**复算出来。为什么单独锁：这条不变量守的是"发布契约"——键集、精度档
# 位、max/min 半映射、行对齐。之前它只在真实整跑里生效，测试套件的
# `_slim_report` 调用喂的是合成 fixture、`temp_halves` 整体缺席，于是
# `_verify_daily_temp_halves` 每格都走 `continue` 分支——**锁从未被测过**。
# 实际后果：它一度按内部 2 位精度去比发布 1 位精度的分数，在**第一个**正常格上
# 就炸（lb.daily[1][0] 发布 97.0 / 复算 96.95），即"渲染期必崩"，而测试全绿。
# ---------------------------------------------------------------------------


def _half_case(mb_max=-1.22, mb_min=0.32):
    """一个日温度格的发布三件套：分半指标 + 它的真分数。

    mbe 刻意取**异号**——那正是 P2 的病根（显示列取均值会让两半偏差相消，
    分数不会），异号时"用均值复算"必然对不上，用分半复算才对得上。
    分半数组的键集 = 发布方（render._half_keys）的同一把尺：
    _DAILY_TEMP_RECON_KEYS（复算充分集；r_anom 属显示集，走 §03 分半矩阵）。
    """
    from weather_eval.evaluate import (_DAILY_TEMP_RECON_KEYS,
                                       apply_score_scheme, daily_temp_score,
                                       display_dim_score)
    # 这条 P2 契约锁的是 slope-v2 的"分半指标即充分统计量"；生产缺省已切到
    # skill-v10（分半 8 项不足以复算 PQS_T），必须显式指定被锁的口径。
    apply_score_scheme("skill-v13")
    mx = {"acc2": 80.4, "acc1": 45.2, "rmse": 1.63, "mae": 1.29,
          "mbe": mb_max, "r": 0.71, "slope": 0.96, "mbe_bdisp": 0.42}
    mn = {"acc2": 91.7, "acc1": 61.3, "rmse": 1.05, "mae": 0.86,
          "mbe": mb_min, "r": 0.83, "slope": 1.02, "mbe_bdisp": 0.31}
    keys = list(_DAILY_TEMP_RECON_KEYS)
    return (
        {"daily": {"1": [[0, None, None, None] + [None] * 20]},
         "hourly": {}},                                   # 行占位，仅第 2 列(温度分)参与
        {"1": [{"mx": [mx[k] for k in keys], "mn": [mn[k] for k in keys]}]},
        display_dim_score(daily_temp_score({"max": mx, "min": mn})),
    )
def test_daily_temp_halves_invariant_tolerates_absent_halves():
    """旧结论摘要重渲染时没有分半字段：无可对账，不得误伤。"""
    from weather_eval.evaluate import _DAILY_TEMP_RECON_KEYS
    from weather_eval.report.render import _verify_daily_temp_halves
    lb, lbtemp, _ = _half_case()
    lbtemp["1"][0]["mx"] = [None] * len(_DAILY_TEMP_RECON_KEYS)
    lbtemp["1"][0]["mn"] = [None] * len(_DAILY_TEMP_RECON_KEYS)
    lb["daily"]["1"][0][2] = 97.0
    _verify_daily_temp_halves(lb, lbtemp)     # 不抛 = 通过
