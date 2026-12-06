import math
from datetime import datetime, timedelta

import pytest

from weather_eval import storage
from weather_eval.evaluate import (
    build_report, collect, temp_metrics, precip_metrics,
    temp_score, precip_score, overall_score, daily_temp_score, _mean_or_none,
    _combined_day_boards, _track_mean, display_composite_score,
    display_dim_score, track_cells, PRECIP_SCORE_PARTS, _weighted_score,
)
from weather_eval.timeutil import iso

# 合成夹具的窗口只有 1~2 天：分块入围门槛（7 天 + 有效 7 天块）与本文件
# 大多数用例要考察的语义无关，显式降到"有数据即可"，避免门槛掩盖被测行为。
# 门槛本身由 test_rain_evidence_gate / test_block_model_* 专门锁定。
GATE_OFF = {
    "board_min_qualified_days": 1,
    "board_block_min_days": 1,
    "board_block_min_rain_events": 1,
    "board_block_min_rain_days": 1,
    "board_block_min_cells": 1,
}


@pytest.fixture(autouse=True)
def _legacy_v11_for_this_module(monkeypatch):
    """本文件的合成用例锁的是 v5/v11 的机制（难度对齐、维度均值恒等式等）。

    v12 的 AFS 是另一套构念（缺报=气候态、覆盖单列、桥接），这些恒等式
    本来就不成立；v12 的测量机制由 `tests/test_skill_v12.py` 覆盖，
    生产报告的端到端构建由 `python -m weather_eval report` 与报告页锁定。
    这里显式把本模块的 build_report 缺省口径钉回 v11，避免“升级生产口径”
    把历史机制测试一起改写。
    """
    import weather_eval.evaluate as ev  # noqa: F401  （保证模块已导入）
    from weather_eval.config import DEFAULT_EVAL
    monkeypatch.setitem(DEFAULT_EVAL, "score_scheme", "skill-v11")
    yield


def _precip_raw(metrics: dict) -> float | None:
    """换算语义单测的对照通道：P8"最小存活权重"门槛关闭（= 旧重归一口径）。

    P8 起生产入口 precip_score 对存活权重低于门槛的 dict 判缺测（见
    tests/test_precip_weight_gate.py）；本文件用单指标 dict 检查的是换算
    方向/截断/对称本身，门槛在此只会掩盖被测语义，故显式走门槛关闭通道，
    逐位复现旧口径。
    """
    return _weighted_score(PRECIP_SCORE_PARTS, metrics, min_weight_frac=0.0)


@pytest.fixture(autouse=True)
def _index_gain_identity():
    """评分函数单测断言的是**原始度量尺**：把综合分技能指数缩放重置为恒等。

    生产路径（build_report）会在内部按 config 装载缩放值；本夹具只保证直接调用
    temp_score / precip_score 的单测看到未缩放原值，测完复位、不跨用例泄漏。
    """
    import weather_eval.evaluate as ev
    ev.apply_score_index_gain(1.0, 50.0)
    ev.apply_composite_gain(1.0, 50.0)
    yield
    ev.apply_score_index_gain(1.0, 50.0)
    ev.apply_composite_gain(1.0, 50.0)


def test_temp_metrics_handcalc():
    # 误差 [0, 2, 0, 0] -> |err|<=2 全部成立；|err|<=1 仅有 3/4
    m = temp_metrics([20, 21, 19, 22], [20, 23, 19, 22], [1, 2], 0)
    assert m["acc2"] == 100.0
    assert m["acc1"] == 75.0
    assert abs(m["rmse"] - 1.0) < 1e-6
    assert abs(m["mae"] - 0.5) < 1e-6
    # cyeva 全量指标键齐备（相关系数/斜率/截距/P 值 4 点样本可算）
    for k in ("mbe", "rss", "chi2", "r", "slope", "intercept", "pvalue"):
        assert m[k] is not None, k


def test_temp_metrics_tiny_sample_regress_none():
    """cyeva 两点回归仍给 slope/r，但 P 值无定义；1 点/零方差才整体缺失。"""
    m = temp_metrics([20, 21], [20, 23], [1, 2], 0)
    assert m["rmse"] is not None
    assert round(m["slope"], 3) == 0.333 and round(m["intercept"], 3) == 13.333
    assert m["pvalue"] is None

    one = temp_metrics([20.0], [21.0], [1, 2], 0)
    assert all(one[k] is None for k in ("r", "slope", "intercept", "pvalue"))


def test_precip_metrics_handcalc():
    # obs=[0,1,1,0,0,1] fcst=[0,1,0,0,1,1]  (>=0.1)
    # 命中 idx1,idx5 -> a=2；空报 idx4 -> b=1；漏报 idx2 -> c=1；正确否定 idx0,idx3 -> d=2
    # TS(a/(a+b+c))=0.5（比值）；acc/pod/far/miss 为百分数；bias 为比值
    m = precip_metrics([0, 1, 1, 0, 0, 1], [0, 1, 0, 0, 1, 1], 0.1, 0)
    assert abs(m["ts"] - 0.5) < 1e-6
    assert abs(m["acc"] - 100 * 2 / 3) < 1e-2
    assert abs(m["pod"] - 100 * 2 / 3) < 1e-2
    assert abs(m["far"] - 100 * 1 / 3) < 1e-2
    assert abs(m["bias"] - 1.0) < 1e-6
    # ETS 手算：(a - a_ref)/(a+b+c-a_ref)，a_ref=(a+c)(a+b)/total=3*3/6=1.5 -> 0.5/2.5=0.2
    assert abs(m["ets"] - 0.2) < 1e-6
    # 空报频率 POFD = b/(b+d) = 1/3
    assert abs(m["farate"] - 100 / 3) < 1e-2
    # 连续量指标键齐备
    for k in ("rmse", "mae", "mbe"):
        assert m[k] is not None, k

    # cyeva 降水量误差准确率：|Δ雨量| ≤ 0.1 / 1 / 2 mm 三档（只披露不入分）
    from cyeva import PrecipitationComparison
    pc = PrecipitationComparison([0, 1, 1, 0, 0, 1], [0, 1, 0, 0, 1, 1], unit="mm")
    for lim, key in ((0.1, "accerr_0p1"), (1.0, "accerr_1p0"), (2.0, "accerr_2p0")):
        assert m[key] == round(float(pc.calc_diff_accuracy_ratio(limit=lim)), 3)


def test_precip_metrics_graded_structure():
    m = precip_metrics([0, 5, 30, 0], [0, 3, 20, 0.2], 0.1, 0,
                       kind="24h", graded_levs=("+1", "+2", "+3"))
    assert set(m["graded"].keys()) == {"+1", "+2", "+3"}
    for lev, g in m["graded"].items():
        assert set(g.keys()) == {"acc", "pod", "far", "miss", "ts", "ets", "bias"}, lev


def test_precip_metrics_inf_mask_aligns_with_cyeva():
    # cyeva 的 drop_nan 只剔 NaN、保留 inf（inf 会被 threshold_binarize 判为"有雨"）。
    # ets/farate 的手工二值化必须同口径：若误用 isfinite 掩膜，下例 idx2（obs=inf）
    # 会被丢弃，TS 从 0.5 变 0、ETS 从 0.25 变 None。
    obs = [0.0, 5.0, float("inf")]
    fcst = [0.0, 0.0, 0.5]
    m = precip_metrics(obs, fcst, 0.1, 0)
    # ob=[F,T,T] fb=[F,F,T]：命中1/漏报1/空报0 -> TS=1/2
    assert abs(m["ts"] - 0.5) < 1e-6
    # ETS：hits_ref=(1+1)*(1+0)/3=2/3 -> (1-2/3)/(1+0+1-2/3)=0.25
    assert abs(m["ets"] - 0.25) < 1e-6
    # 空报频率 POFD = fa/(fa+cr) = 0/1 = 0
    assert abs(m["farate"] - 0.0) < 1e-6


def test_min_sample_suppresses():
    m = temp_metrics([20, 21], [20, 23], [1, 2], 5)
    assert m["rmse"] is None
    assert m["n"] == 2


def test_scores_weighted_multi_metric():
    import weather_eval.evaluate as ev
    from weather_eval.evaluate import (PRECIP_SCORE_PARTS, SCORE_SLOPES,
                                       TEMP_SCORE_PARTS)
    # 温度分：只有 acc2/rmse 时，缺项按剩余权重归一——两者的有效权重不再是
    # 旧口径的 0.15625 各半，而是新族结构里的 0.15 : 0.20。
    t = {"acc2": 90.0, "rmse": 1.0}
    a, r = 90.0 * SCORE_SLOPES["acc2"], 100.0 - 1.0 * SCORE_SLOPES["rmse"]
    w_t = {k: w for k, w, *_ in TEMP_SCORE_PARTS}
    assert temp_score(t) == round(
        (w_t["acc2"] * a + w_t["rmse"] * r) / (w_t["acc2"] + w_t["rmse"]), 2)
    # 全项在位：按 TEMP_SCORE_PARTS 权重加权（子分 = 指标 × 各自标定斜率）
    t_full = {"acc2": 80, "acc1": 55, "rmse": 2.0, "mae": 1.6,
              "r": 0.9, "mbe": 0.5, "slope": 1.1, "mbe_bdisp": 0.3}
    subs = {"acc2": 80 * SCORE_SLOPES["acc2"],
            "acc1": 55 * SCORE_SLOPES["acc1"],
            "rmse": 100 - 2.0 * SCORE_SLOPES["rmse"],
            "mae": 100 - 1.6 * SCORE_SLOPES["mae"],
            "r": 0.9 * SCORE_SLOPES["r"],
            "mbe": 100 - 0.5 * SCORE_SLOPES["mbe"],
            "slope": 100 - abs(math.log2(1.1)) * SCORE_SLOPES["slope"],
            "mbe_bdisp": 100 - 0.3 * SCORE_SLOPES["mbe_bdisp"]}
    expect = round(sum(w * min(100.0, max(0.0, subs[k]))
                       for k, w, *_ in TEMP_SCORE_PARTS), 2)
    assert abs(temp_score(t_full) - expect) < 1e-9
    # 2026-10-06 全指标审计：acc1/mae **入分**（命中轮廓族 / 误差幅度族的第二个
    # 成员，族权重在成员间平分），在不在**会**改变温度分——机器守卫反过来锁：
    # 之前"在不在都不变"的断言若是复活，说明族内等权被改回了旧的单成员口径。
    assert temp_score(dict(t_full, acc1=60, mae=1.5)) != temp_score(t_full)
    # 站间一致性（2026-10-06 第二轮新增）：池化 MBE 相同但各站偏差互相抵消的源
    # 必须在这里赔分——这是 |mbe| 看不见的维度（实测两者跨源相关仅 0.115）
    assert temp_score(dict(t_full, mbe_bdisp=0.8)) < temp_score(dict(
        t_full, mbe_bdisp=0.05))
    # 拒收项（数学上是入分项的函数 / 样本量的函数）：在不在都不改变分数
    assert temp_score(dict(t_full, chi2=4.0, rss=1e5)) == temp_score(t_full)
    # 降水分：acc/ts 均不入分（acc 由气候基率主导且与 ETS/POD/FAR 同源同一张
    # 列联表；ts 是未做基率校正的 ETS）。换算语义对照走门槛关闭通道：P8 起
    # 生产 precip_score 对存活权重不足的 dict 判缺测（tests/test_precip_weight_gate.py）。
    assert _precip_raw({"ets": 0.2, "acc": 80.0}) == round(0.2 * SCORE_SLOPES["ets"], 2)
    assert _precip_raw({"ets": 0.2, "acc": 0.0}) == round(0.2 * SCORE_SLOPES["ets"], 2)
    assert _precip_raw({"ets": 0.2, "ts": 0.9}) == _precip_raw({"ets": 0.2})
    # 雨量精度入分（2026-10-25：amt_bias 与 amt_mae 桶内相关 0.995/1.000，
    # 已合并为"雨量精度族"、只留 amt_mae；amt_bias 只列明细）
    base = {"ets": 0.2, "pod": 50.0, "far": 60.0, "bias": 1.5}
    assert precip_score(base) is not None          # P8：0.675 ≥ 门槛 0.5
    assert precip_score(dict(base, amt_mae=1.2)) != precip_score(base)
    # 不再入分的 amt_bias 在不在都不改变分数（去冗余的机器守卫）
    assert precip_score(dict(base, amt_bias=1.1)) == precip_score(base)
    # 雨强分辨力（2026-10-06 第二轮新增：中雨/大雨档 ETS，与晴雨 ETS 近乎正交）
    assert precip_score(dict(base, grade_ets=0.30)) > precip_score(dict(
        base, grade_ets=0.02))
    # 该档样本不足 → None（缺项按剩余权重归一），**不是** 0 分
    assert precip_score(dict(base, grade_ets=None)) == precip_score(base)
    # 子分截断到 [0,100]：ETS 为负记 0 分，不拖成负总分（在位的两项按剩余权重归一）
    w_p = {k: w for k, w, *_ in PRECIP_SCORE_PARTS}
    assert _precip_raw({"ets": -0.5, "pod": 50.0}) == round(
        (0.0 * w_p["ets"] + 50.0 * SCORE_SLOPES["pod"] * w_p["pod"])
        / (w_p["ets"] + w_p["pod"]), 2)
    # RMSE 大到换算分为负时截断为 0
    assert temp_score({"rmse": 30.0}) == 0.0
    # 缺项按剩余权重归一：只有 r 时常数为 r×λ
    assert temp_score({"r": 0.8}) == round(0.8 * SCORE_SLOPES["r"], 2)
    # 综合分 = 两者均分（P8 门槛下 base 的 0.675 存活权重仍可评）
    p = base
    assert overall_score(t, p) == round((temp_score(t) + precip_score(p)) / 2, 2)
    # 缺一即缺（2026-10-05：_mean2 语义，单维分不冒充综合分——MSN 教训）
    assert overall_score(t, {"ets": None, "pod": None}) is None
    # 全缺 -> None
    assert overall_score({}, {}) is None
    assert ev._mean2(None, 50.0) is None


def test_score_parts_contract():
    # 权重表契约：指标键、权重和为 1、每项带白话标签与换算函数
    from weather_eval.evaluate import (PRECIP_SCORE_FAMILIES,
                                       PRECIP_SCORE_PARTS,
                                       TEMP_SCORE_FAMILIES, TEMP_SCORE_PARTS,
                                       _PRECIP_FAMILY_MEMBER_SHARES,
                                       _TEMP_FAMILY_MEMBER_SHARES)
    for parts, keys in (
        (TEMP_SCORE_PARTS, {"acc2", "acc1", "rmse", "mae", "r", "mbe", "slope",
                            "mbe_bdisp"}),
        (PRECIP_SCORE_PARTS, {"ets", "pod", "far", "amt_mae", "grade_ets"}),
    ):
        assert {k for k, *_ in parts} == keys
        assert abs(sum(w for _k, w, *_ in parts) - 1.0) < 1e-9
        for _k, _w, label, mp, fn in parts:
            assert label and mp and callable(fn)
    # 族结构契约（2026-10-31）：族权重和=1、族内份额和=1、成员有效权重
    # = 族权重 × 族内份额——"新开一个槽位"不能悄悄稀释既有族。
    for families, shares, parts in (
        (TEMP_SCORE_FAMILIES, _TEMP_FAMILY_MEMBER_SHARES, TEMP_SCORE_PARTS),
        (PRECIP_SCORE_FAMILIES, _PRECIP_FAMILY_MEMBER_SHARES, PRECIP_SCORE_PARTS),
    ):
        assert abs(sum(fw for _f, fw, _m in families) - 1.0) < 1e-9
        w = {k: weight for k, weight, *_ in parts}
        for family, fw, members in families:
            assert abs(sum(shares[family][k] for k in members) - 1.0) < 1e-9
            assert abs(sum(w[k] for k in members) - fw) < 1e-9
    # 全指标审计的**拒收契约**（2026-10-06；2026-10-31 补 BIAS）：这些指标照算、
    # 明细表照列，但绝不回到加权和里——它们数学上是入分项的函数（χ²=RMSE²、
    # RSS=n·χ²、ts/acc/漏报率/POFD/BIAS 与 ETS/POD/FAR 同源同一张 2×2 列联表）
    # 或样本量的函数。恒等式与残差留档 docs/metric_coverage.md、
    # 脚本 scripts/audit_metric_redundancy.py。
    scored = {k for k, *_ in (*TEMP_SCORE_PARTS, *PRECIP_SCORE_PARTS)}
    assert not {"chi2", "rss", "ts", "acc", "miss", "farate", "bias"} & scored
    # 同族主/复核契约（2026-11 权重再复核）：同族高度相关的第二成员降为
    # 复核项，主指标承担该族大部分权重。旧"各半"把同一份证据计两遍，
    # 实测 mae↔rmse 0.76/0.79、acc1↔acc2 0.92、r↔slope 0.59/0.72。
    w_t = {k: w for k, w, *_ in TEMP_SCORE_PARTS}
    assert w_t["rmse"] > w_t["mae"] and w_t["acc2"] > w_t["acc1"]
    assert w_t["r"] > w_t["slope"]
    assert abs(w_t["rmse"] - 0.35) < 1e-9 and abs(w_t["mae"] - 0.10) < 1e-9
    # 雨量精度族与雨强分辨力的比例契约（2026-11）：25% / 15%
    w_p = {k: w for k, w, *_ in PRECIP_SCORE_PARTS}
    assert abs(w_p["amt_mae"] - 0.25) < 1e-9
    assert abs(w_p["grade_ets"] - 0.15) < 1e-9
    # 去冗余契约：amt_bias / bias 永不回到评分表
    assert "amt_bias" not in w_p and "bias" not in w_p
    # P0-3 契约：acc 不入分（气候基率主导）；ETS 是降水维最大单项；
    # POD 与 FAR 仍等权（不预设超报/欠报方向偏好），但只作方向复核的小份额。
    keys = [k for k, *_ in PRECIP_SCORE_PARTS]
    assert "acc" not in keys
    assert max(w_p, key=w_p.get) == "ets"
    assert w_p["far"] == w_p["pod"]
    assert w_p["ets"] > 5 * w_p["pod"]


def test_score_slopes_frozen_and_log_symmetric():
    """换算斜率：标定冻结值 + config 可覆盖 + log 口径双向对称。

    三条纪律（第一性原理审查 P1-1/P1-2）：
    * 斜率来自 config 的标定冻结值（DEFAULT_EVAL.score_slopes），不在代码里散落；
    * 斜率（以及已退出评分的 BIAS 旧口径）的超报与欠报在 log₂ 尺度上同罚
      （|log₂k| 相等）——旧线性式"超报 2 倍 = 0 分、欠报一半 = 50 分"的不对称
      必须回不来；
    * v≤0 是"该维度的最大错误"而不是缺项，不得借缺项归一把它洗成中性分。
    """
    import weather_eval.evaluate as ev
    from weather_eval.config import DEFAULT_EVAL
    try:
        assert ev.SCORE_SLOPES == DEFAULT_EVAL["score_slopes"]
        assert set(ev.SCORE_SLOPES) == {k for k, *_ in
                                       (*ev.TEMP_SCORE_PARTS, *ev.PRECIP_SCORE_PARTS)}
        # log 口径对称：偏 k 倍与偏 1/k 同罚
        assert temp_score({"slope": 1.4}) == temp_score({"slope": 1 / 1.4})
        assert temp_score({"slope": -0.5}) == 0.0       # 幅度关系反向 = 最大错误
        # config 覆盖即时生效（换算函数在调用时读当期斜率）
        ev.apply_score_slopes({"rmse": 10.0})
        assert temp_score({"rmse": 2.0}) == 80.0
        assert "10" in ev.score_map_text("rmse")
        ev.apply_score_slopes(None)                      # None = 回到代码内缺省
        assert ev.SCORE_SLOPES == DEFAULT_EVAL["score_slopes"]
    finally:
        ev.apply_score_slopes(None)


def test_score_clamps_and_dimension_conventions():
    from weather_eval.evaluate import SCORE_SLOPES
    # 换算方向与截断的守卫：任一翻脸即红
    assert temp_score({"r": -0.5}) == 0.0            # r 为负 -> 截断 0
    assert temp_score({"slope": 0.0}) == 0.0         # 斜率 0（幅度全丢）-> 0 分
    assert temp_score({"slope": 1.0}) == 100.0       # 斜率恰为 1 -> 满分
    assert temp_score({"mbe": -2.5}) == temp_score({"mbe": 2.5})   # |MBE| 双向对称
    assert _precip_raw({"ets": 0.0}) == 0.0         # ETS=0 不因截断变 None
    assert _precip_raw({"ets": -0.5}) == 0.0        # ETS 负值记 0 分
    # BIAS 已退出评分表：即使传入也不再改变降水分（只作为明细列发布）
    base_p = {"ets": 0.2, "pod": 50.0, "far": 30.0, "amt_mae": 0.5}
    assert _precip_raw(dict(base_p, bias=1.0)) == _precip_raw(base_p)
    assert _precip_raw(dict(base_p, bias=4.6)) == _precip_raw(base_p)
    # far 是百分比(0~100)的关键约定：100 − (100/3)×λ；
    # 若上游漂移成比值(0~1)，这里会得到 ≈100 分，即暴露量纲回归
    assert abs(_precip_raw({"far": 100.0 / 3})
               - (100.0 - 100.0 / 3 * SCORE_SLOPES["far"])) < 0.01
    # far 缺项（如从不报雨的源）按剩余权重归一，不整行出局
    assert _precip_raw({"far": None, "ets": 0.2}) == round(
        0.2 * SCORE_SLOPES["ets"], 2)


def test_bias_removed_and_extra_false_alarm_never_raises_precip_score():
    """P0-2 单调性回归：多一个空报不得提高降水分（BIAS 退役的直接理由）。

    构造 h=0、mi=20 的极端欠报格：把 1 个正确否定改成 1 个空报，FAR 恒 100%、
    POD/ETS 恒 0，唯一变化是 BIAS 0.05→0.10。旧表因 BIAS 的"靠近 1"奖励让
    降水分 +1.68 分；BIAS 退出后两者必须逐位相等（FAR 没变、其余项没变）。
    """
    base = {"ets": 0.0, "pod": 0.0, "far": 100.0, "bias": 0.05,
            "amt_mae": 1.0, "grade_ets": 0.0}
    extra_fa = dict(base, bias=0.10)
    assert _precip_raw(extra_fa) == _precip_raw(base)
    # 有命中时多一个空报：FAR 变差，降水分必须严格下降（方向性不得翻转）
    hit_base = {"ets": 0.2, "pod": 50.0, "far": 10.0, "amt_mae": 0.5,
                "grade_ets": 0.1}
    hit_extra = dict(hit_base, far=20.0)
    assert _precip_raw(hit_extra) < _precip_raw(hit_base)


def test_score_index_gain_is_display_only_and_frozen():
    """展示层技能指数缩放：仿射、严格保序、端点不动、config 冻结。

    2026-10-31 第一性原理复核 P0-3：缩放**只作用于展示**，评分管道（temp_score /
    precip_score / overall_score / 双向对齐 / bootstrap）一律用未缩放原始分。
    否则缩放先于缺项归一、截断与维度合成发生，一旦撞到 0/100 就不再是单调映射，
    名次与显著性都可能被展示参数改变。

    gain 的取值规则（不是拍数）：取标定窗口全部维度分的 P99.5 映到软上限 98，
    gain=(98−50)/(P99.5−50)=1.744（P99.5=77.53，新族权重窗口）。
    """
    import weather_eval.evaluate as ev
    from weather_eval import stats as st
    from weather_eval.config import DEFAULT_EVAL
    try:
        # 恒等缺省：未装载缩放时逐位不变
        ev.apply_score_index_gain(1.0, 50.0)
        raw = temp_score({"acc2": 80, "rmse": 2.0})
        assert st.index_gain(raw) == raw
        # 装载 config 冻结值：gain = (98 − 50) / (P99.5 − 50)（留白规则）
        g = float(DEFAULT_EVAL["score_index_gain"])
        assert abs(g - 1.744) < 1e-12
        ev.apply_score_index_gain(None, None)
        assert st.SCORE_INDEX_GAIN == g
        assert st.SCORE_INDEX_CENTER == 50.0
        # 仿射：g(s)=center+gain·(s−center)；端点不动；严格保序
        assert abs(st.index_gain(60.0) - (50.0 + g * 10.0)) < 1e-9
        assert st.index_gain(0.0) == 0.0 and st.index_gain(100.0) == 100.0
        assert st.index_gain(55.0) > st.index_gain(45.0)
        # 规则锚点：P99.5=77.53 的维度分映到软上限 98（3 位小数的 gain 与
        # 精确反解值差 ≤0.02 分）
        assert abs(st.index_gain(77.53) - 98.0) < 0.02
        # **展示缩放不进入评分**：换一个 gain，原始分逐位不变
        ev.apply_score_index_gain(2.0, 50.0)
        assert temp_score({"acc2": 80, "rmse": 2.0}) == raw
        ev.apply_score_index_gain(None, None)
        # 综合分 = 两维原始分的均值（未缩放）；展示层再各自映射
        pd = {"ets": 0.2, "pod": 50.0, "far": 30.0}
        t = temp_score({"acc2": 80, "rmse": 2.0})
        p = precip_score(pd)
        assert abs(overall_score({"acc2": 80, "rmse": 2.0}, pd)
                   - round((t + p) / 2, 2)) <= 0.01
    finally:
        ev.apply_score_index_gain(1.0, 50.0)


def test_build_report_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(48):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3), "rain": 1.0 if h % 6 == 0 else 0.0})
    storage.save_obs("s1", obs)

    times = [iso(start + timedelta(hours=h)) for h in range(48)]
    snap = {
        "issue_iso": iso(start), "station_id": "s1", "source": "open-meteo",
        "models": ["ecmwf_ifs"], "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
        "hourly_time": times,
        "data": {"ecmwf_ifs": {
            "temperature_2m": [20.0 + (h % 3) + 1.0 for h in range(48)],
            "precipitation": [1.0 if h % 6 == 0 else 0.0 for h in range(48)],
        }},
    }
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)

    end = start + timedelta(hours=47)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 1,
           "min_board_neff_rain": 1,
           # 降水事件证据门在夹具规模下同样下调（真实缺省 30/20 见 config）
           "min_board_rain_events": 1, "min_board_rain_days": 1,
           # 夹具只有 2 个自然日：进天桶的样本 24 条，门槛相应下调（默认 30 是
           # 为真实 25 天样本期设的；跨站相关校正后 n_eff 会比名义 n 更低）
           "min_board_neff": 20,
           # 日最高/最低的 n_eff 数的是"独立自然日"，夹具只有 1 个可用自然日，
           # 同门槛也要下调（默认 20 是为真实样本期设的）
           "min_board_neff_daily": 1,
           # 单站夹具的格子 n_eff≈1：薄格门槛与格子数门相应下调（本用例考察
           # 报告装配本身，格子数门由专门用例锁定）
           "min_cell_neff": 1, "min_board_cells": 1,
           # 本用例断言旧绝对量表与报告装配；skill-v3 的技能分/参照语义
           # 由专门用例锁定。显式钉在 slope-v2，避免口径默认值变化把
           # “报告装配”测试变成“评分语义”测试。
           "score_scheme": "slope-v2",
           "score_index_gain": 1.0, "score_composite_gain": 1.0, **GATE_OFF}
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start, end, "2026-08")

    # 逐小时 24h 桶：lead 1..24 共 24 对，且预报=观测+1 -> 误差恒为 1 -> ±2°C 准确率 100%，RMSE=1
    sc_t = data["scorecard"]["ecmwf_ifs"]["temp_24h"]
    assert sc_t["n"] == 24
    assert sc_t["acc2"] == 100.0
    assert abs(sc_t["rmse"] - 1.0) < 1e-6

    # 降水：预报与观测逐小时完全一致 -> TS=1，准确率=100
    pb = data["scorecard"]["ecmwf_ifs"]["precip_24h"]
    assert abs(pb["ts"] - 1.0) < 1e-6
    assert pb["acc"] == 100.0

    # 天桶按**日历时窗**（P0-3）：起报 08-24T00:00，48h 序列覆盖 08-24 与 08-25，
    # 故 1d 桶 = 08-25 全天 24 个样本；起报当日（08-24）落 bucket=0，不进天桶榜。
    # 2d 桶（08-26）无序列覆盖 -> 0 样本。
    assert data["temp_hourly"]["ecmwf_ifs"]["1d"]["n"] == 24
    assert data["temp_hourly"]["ecmwf_ifs"]["2d"]["n"] == 0

    # 逐小时降水桶含 1h 雨强分级结构；按天降水桶含 24h 累计分级结构
    assert set(data["precip_hourly"]["ecmwf_ifs"]["1d"]["graded"].keys()) == {"1", "2", "3", "4", "5"}
    assert set(data["precip_daily"]["ecmwf_ifs"]["1d"]["graded"].keys()) == {"+1", "+2", "+3", "+4", "+5", "+6"}

    # 按天：offset 1（有效日 08-25）存在样本
    assert data["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["n"] == 1

    # 时间序列与热力图结构存在
    assert "s1" in data["timeseries"]
    assert isinstance(data["heatmap"], list)

    # 分时效排行榜按分辨率分开命名（2026-09 重构）：温度分来自逐小时轨道、
    # 降水分来自**同一分辨率**的降水轨道。此前 "1d" 一个名字混了两个口径
    # （逐小时温度 + 日累计降水），现在是 hour榜 与 日榜 各自闭环。
    lb1 = data["leaderboards"]["hourly:1d"]
    assert lb1 and lb1[0]["model"] == "ecmwf_ifs"
    row = lb1[0]
    assert row["score"] is not None and row["temp_score"] is not None and row["precip_score"] is not None
    assert 0 <= row["score"] <= 100 and 0 <= row["temp_score"] <= 100
    # 榜单分数与该桶同分辨率两条轨道完全一致，冠军横幅与榜单不分叉
    t1 = data["temp_hourly"]["ecmwf_ifs"]["1d"]
    p1 = data["precip_hourly_score"]["ecmwf_ifs"]["1d"]
    assert row["score"] == overall_score(t1, p1)
    # 日榜同一提前天数：温度=日最高/最低、降水=日累计，全部来自 daily 那一族
    lb1d = data["leaderboards"]["daily:1d"]
    rowd = next(r for r in lb1d if r["model"] == "ecmwf_ifs")
    assert rowd["temp_score"] == display_dim_score(
        daily_temp_score(data["temp_daily"]["ecmwf_ifs"]["1d"]))
    assert rowd["precip_score"] == display_dim_score(
        precip_score(data["precip_score_daily"]["ecmwf_ifs"]["1d"]))
    # 分辨率层三张榜与菜单齐备
    for key in ("all", "hourly", "daily"):
        assert data["leaderboards"][key], key
    assert {m["key"] for m in data["meta"]["board_menu"]} >= {
        "all", "hourly", "daily", "all:1d", "hourly:1d", "daily:1d"}
    assert row["acc2"] == t1["acc2"] and row["ts"] == p1["ts"]
    # 全部时效桶都有榜单行（无数据的桶行内分数为 None、沉底）——按分辨率分开命名，
    # 故是两条各 16 档 + 综合天榜 16 档 + 分辨率层三张榜
    assert set(data["leaderboards"]) == {"all", "hourly", "daily"} | {
        f"{tr}:{i}d" for tr in ("hourly", "daily") for i in range(1, 17)} | {
        f"all:{i}d" for i in range(1, 17)}
    assert all(len(rows) == 1 for rows in data["leaderboards"].values())
    assert data["leaderboards"]["hourly:5d"][0]["score"] is None
    assert data["leaderboards"]["daily:5d"][0]["score"] is None
    assert data["leaderboards"]["all:5d"][0]["score"] is None

    # 综合天榜（all:Nd）：同一天桶内小时榜与日榜各半的合成，两轨缺一即缺——
    # 分数与走势线（总榜趋势 = 两轨桶分均值）同口径，榜单与图不得分叉。
    rowa = next(r for r in data["leaderboards"]["all:1d"] if r["model"] == "ecmwf_ifs")
    # 综合天榜的轨道权重 = 1 : daily_track_weight（缺省 0.5 = 2:1），
    # 不是旧的各半均值（2026-10-25 复核 P1）
    assert rowa["score"] == round(
        (lb1[0]["score"] + 0.5 * rowd["score"]) / 1.5, 2)
    # 展示层增益在**合成之后**施加一次：先按 2:1 合原始维度分，再映射；
    # 不能拿两个已展示（可能被截断）的轨道分再加权，否则截断会让顺序不可交换。
    assert rowa["temp_score"] == display_dim_score(_track_mean(
        temp_score(t1), daily_temp_score(data["temp_daily"]["ecmwf_ifs"]["1d"]),
        0.5))
    assert rowa["precip_score"] == display_dim_score(_track_mean(
        precip_score(p1),
        precip_score(data["precip_score_daily"]["ecmwf_ifs"]["1d"]), 0.5))
    assert rowa["qualified"] is True
    # 诊断列（±2°C）也是两轨各半：逐小时 100%、日最高/最低两量取均值
    assert rowa["acc2"] == round((t1["acc2"] + rowd["acc2"]) / 2, 2)

    # 总榜（2026-09 跨分辨率重构）：把小时榜与日榜两个分辨率的桶分放进同一个
    # 加法模型，列 = (天桶 × 分辨率)。只有一家源时设计降级为"所有可用格子的均值"，
    # 于是总榜分 = 两轨全部两维齐备桶分的等权平均——这正好被断言锁住。
    all_row = data["leaderboards"]["all"][0]
    assert all_row["model"] == "ecmwf_ifs" and all_row["score"] is not None
    # 天桶按日历时窗（P0-3）：48h 序列里 08-24 属起报当日（bucket=0，不进天桶），
    # 故进天桶的样本是 08-25 的 24 条；lead_days 仍按这些样本的最远 lead（47h→2 天）
    assert all_row["n"] == 24 and all_row["lead_days"] == 2
    th, ph = data["temp_hourly"]["ecmwf_ifs"], data["precip_hourly_score"]["ecmwf_ifs"]
    td, pd = data["temp_daily"]["ecmwf_ifs"], data["precip_score_daily"]["ecmwf_ifs"]

    def _cells(temp_src, precip_src, tscore):
        out = []
        for b in (1, 2):
            t, p = temp_src[f"{b}d"], precip_src[f"{b}d"]
            ts, ps = tscore(t), precip_score(p)
            if ts is not None and ps is not None:
                out.append(_mean_or_none([ts, ps]))
        return out

    hourly_cells = _cells(th, ph, temp_score)
    daily_cells = _cells(td, pd, daily_temp_score)
    assert hourly_cells and daily_cells      # 两轨都有两维齐备的桶
    # 单源降级口径下难度不可识别：行分 = 各桶分的等权平均（赛段权重只在多源
    # 拟合里改变 α 的合成权重）。多源下的 2:1 合成由 test_track_weight_* 专门锁定。
    assert all_row["score"] == _mean_or_none(hourly_cells + daily_cells)
    assert all_row["n_buckets"] == len(hourly_cells) + len(daily_cells)
    # 两条单轨各自的对齐分（单源降级口径下 = 该轨桶分的等权平均）
    assert data["leaderboards"]["hourly"][0]["score"] == _mean_or_none(hourly_cells)
    assert data["leaderboards"]["daily"][0]["score"] == _mean_or_none(daily_cells)
    # 总榜逐行披露两轨分歧（源 × 分辨率的交互，单一数字表达不了）
    assert all_row["hourly_score"] == _mean_or_none(hourly_cells)
    assert all_row["daily_score"] == _mean_or_none(daily_cells)
    assert all_row["track_gap"] == round(all_row["hourly_score"]
                                         - all_row["daily_score"], 2)
    # 不确定性（P0-2）：90% 置信区间、冠军频率、n_eff 门槛达标标记齐备。
    # 误差恒定的确定性夹具 → 每次重采样分数相同 → CI 坍缩为点值、冠军频率 100%
    assert all_row["ci90"] is not None and all_row["ci90"][0] <= all_row["score"] <= all_row["ci90"][1]
    assert all_row["champion_pct"] == 100.0
    # n_eff 只算进天桶的样本（24 条，P0-3），并已扣除跨站相关（P0-4）
    assert all_row["n_eff"] == 24 and all_row["qualified"] is True
    assert all_row["n_buckets"] == len(hourly_cells) + len(daily_cells)
    # 四个（分辨率 × 维度）的有效样本量逐项披露（门槛各有各的单位）
    for k in ("n_eff_temp_hourly", "n_eff_rain_hourly",
              "n_eff_temp_daily", "n_eff_rain_daily"):
        assert all_row[k] is not None, k

    # 得分趋势：按分辨率分层 + 两轨各半合成的综合口径；与榜单共用同一套桶得分
    st = data["score_trend"]
    assert set(st.keys()) == {"hourly", "daily", "all"}
    for b in ("1d", "2d"):
        tv = st["hourly"]["temp"]["ecmwf_ifs"][b]
        pv = st["hourly"]["precip"]["ecmwf_ifs"][b]
        ov = st["hourly"]["overall"]["ecmwf_ifs"][b]
        if tv is None and pv is None:
            # 天桶按日历时窗（P0-3）：2d 桶 = 08-26，48h 序列之外，两维都无样本
            assert ov is None, b
            continue
        # 综合分 = 温度/降水的均分，缺项不计
        expected = round((tv + pv) / 2, 2) if tv is not None and pv is not None else tv
        assert abs(ov - expected) < 0.011, b


def test_build_report_empty_is_safe(tmp_path, monkeypatch):
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    end = datetime(2026, 8, 2, 0, 0)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5}
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start, end, "2026-08")
    # 无数据时不崩溃，指标均为 None/空，得分为 None
    assert data["scorecard"]["ecmwf_ifs"]["temp_24h"]["n"] == 0
    assert data["temp_hourly"]["ecmwf_ifs"]["1d"]["rmse"] is None
    # 分时效榜按分辨率分开命名；三条轨道、综合天榜与总榜在无数据时都安全
    for key in ("hourly:1d", "daily:1d", "all:1d", "all", "hourly", "daily"):
        assert data["leaderboards"][key][0]["score"] is None, key
    # 趋势图同样按轨道分层给出；综合口径两轨缺一即缺，无数据时安全
    assert data["score_trend"]["hourly"]["overall"]["ecmwf_ifs"]["1d"] is None
    assert data["score_trend"]["daily"]["overall"]["ecmwf_ifs"]["1d"] is None
    assert data["score_trend"]["all"]["overall"]["ecmwf_ifs"]["1d"] is None
    # 总榜在无数据时同样安全：分数与覆盖时效均为 None
    assert data["leaderboards"]["all"][0]["score"] is None
    assert data["leaderboards"]["all"][0]["lead_days"] is None


def test_overall_board_pools_all_leads_and_discloses_coverage(tmp_path, monkeypatch):
    """总榜 macro 化后的语义：各天桶等权平均 + 覆盖时效按有效样本披露。

    两个模型：short_range 只覆盖前 24h（全部落在**起报当日**，即 bucket=0，不进任何
    天桶），ecmwf_ifs 覆盖 48h（08-24 + 08-25 两天，温度恒偏高 1°C）。
    天桶已按日历时窗对齐（P0-3）：起报当日不进天桶榜，故 short_range 在天桶评估里
    没有任何样本 -> 温度单维度都没有 -> 未达标；ecmwf 两维度齐备 -> 达标第一。
    lead_days 按实际参与天桶计算的样本计（ecmwf = 2 天；short_range = 无）。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(48):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3), "rain": 1.0 if h % 6 == 0 else 0.0})
    storage.save_obs("s1", obs)

    def make_snap(model, hours, temp_bias):
        times = [iso(start + timedelta(hours=h)) for h in range(hours)]
        return {
            "issue_iso": iso(start), "station_id": "s1", "source": "test",
            "models": [model], "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
            "hourly_time": times,
            "data": {model: {
                "temperature_2m": [20.0 + (h % 3) + temp_bias for h in range(hours)],
                "precipitation": [1.0 if h % 6 == 0 else 0.0 for h in range(hours)],
            }},
        }

    storage.save_forecast_snapshot("s1", "short_range", make_snap("short_range", 24, 0.0))
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", make_snap("ecmwf_ifs", 48, 1.0))

    end = start + timedelta(hours=47)
    # min_sample=1：单站单起报的按天降水只有 1 对样本，也让它入样，
    # 使"维度齐备"门槛（温度+降水都有分）可以独立于样本量被观察
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 1,
           "min_board_neff": 10, "min_board_neff_rain": 1,
           "min_board_rain_events": 1, "min_board_rain_days": 1,
           "min_board_neff_daily": 1,   # 夹具只有 2 个自然日（日最高/最低 n_eff 按天计）
           # 本用例考察的是"两维齐备才进 macro"的语义，故显式用等权口径；
           # 样本量加权本身由 test_weighted_board_* 专门锁定。
           # min_board_cells=0：本夹具只有 2 个天桶，格子数门由专门用例锁定。
           "board_cell_weighting": "equal", "min_board_cells": 0,
           # 本用例断言原始量表下的等权/两维齐备语义；第二层缩放单独用例锁定
           "score_composite_gain": 1.0, **GATE_OFF}
    data = build_report(["s1"], ["ecmwf_ifs", "short_range"], cfg, start, end, "2026-08")
    board = data["leaderboards"]["all"]
    # short_range 只覆盖逐小时前 23h：没有任何按天降水样本 -> 温度单维度，
    # "综合"未到位 -> 未达标（哪怕桶内满分）；ecmwf 两维度齐备 -> 达标第一
    assert [r["model"] for r in board] == ["ecmwf_ifs", "short_range"]
    by_model = {r["model"]: r for r in board}
    # n 只统计**进天桶评估**的样本（bucket ≥ 1）：short_range 全部落在起报当日，
    # 故 n=0、无覆盖时效；全 lead 的配对数另存 n_all_leads（这里是 24）
    assert by_model["short_range"]["n"] == 0 and by_model["short_range"]["lead_days"] is None
    assert by_model["short_range"]["n_all_leads"] == 23
    assert by_model["ecmwf_ifs"]["n"] == 24 and by_model["ecmwf_ifs"]["lead_days"] == 2
    # short_range 的 24h 序列全部落在起报当日（bucket=0），没有任何进天桶的
    # 样本 → 不存在综合分；日段整段缺席时总榜虽退成小时榜，它也仍无格可评。
    assert by_model["short_range"]["qualified"] is False
    assert by_model["short_range"]["score"] is None
    assert by_model["ecmwf_ifs"]["qualified"] is True
    # 旧的 n_eff 入围门槛已由 7 天分块门槛取代（这里不再抬门槛制造未达标）。
    # 完美预报顶到量表上限；有偏差的源低于上限（macro 是各自桶分的平均）。
    # 2026-10-18 起综合分多做一次技能指数缩放 g(s)=center+gain·(s−center) 并截断
    # [0,100]，故"完美源"落在上限 100（不再是恰好 <100 的窄带顶）。
    assert 0 < by_model["ecmwf_ifs"]["score"] <= 100
    # 分块模型下行分 = α + 参考难度 + 经验贝叶斯收缩，不再是"桶分均值"。
    # 这里只钉住"两维齐备才出分"与格子计数如实披露；对齐/收缩的数学由
    # tests/test_stats_core.py 的 eb_shrink / block_bootstrap 用例锁定。
    for m in ("ecmwf_ifs",):
        assert by_model[m]["score"] is not None
        assert by_model[m]["temp_score"] is not None
        assert by_model[m]["precip_score"] is not None
        assert by_model[m]["n_buckets"] >= 1
    # 分时效榜：short_range 在 2d 桶无样本，分数为 None 沉底；
    # ecmwf 在 2d 桶只有温度维（无按天降水）-> 维度不齐 -> 未达标（分数保留）
    # 2d 桶 = 起报后第 2 个自然日（08-26）：48h 序列之外，两维都无样本
    b2 = data["leaderboards"]["hourly:2d"]
    assert [r["model"] for r in b2] == ["ecmwf_ifs", "short_range"]
    assert b2[1]["score"] is None
    e2 = next(r for r in b2 if r["model"] == "ecmwf_ifs")
    assert e2["score"] is None and e2["qualified"] is False
    # "某桶只有温度维"的情形：1d 桶里 ecmwf 两维齐备、short_range 一维都没有
    b1 = data["leaderboards"]["hourly:1d"]
    e1 = next(r for r in b1 if r["model"] == "ecmwf_ifs")
    s1 = next(r for r in b1 if r["model"] == "short_range")
    assert e1["temp_score"] is not None and e1["precip_score"] is not None
    assert s1["temp_score"] is None and s1["precip_score"] is None
    # 展示用 n 仍是全时效池化的配对数（天桶对 lead 1..N*24 完整划分）
    for m in ("short_range", "ecmwf_ifs"):
        sum_buckets = sum(
            next(r for r in data["leaderboards"][f"hourly:{i}d"] if r["model"] == m)["n"]
            for i in range(1, 17))
        assert by_model[m]["n"] == sum_buckets, m


def test_overall_board_boundaries_and_pooling_benefit(tmp_path, monkeypatch):
    """总榜的边界语义、样本量门槛与"两维齐备才进 macro"。

    - lead_days 上限边界：lead 24h -> 1 天；lead 383h -> 16 天。
    - 展示 n == 各分桶 n 之和（天桶按日历时窗，bucket ≥ 1 的样本与分桶一一对应）。
    - 样本量门槛（P0-2.3）：sparse 模型每个天桶只有 6 个样本但**没有任何按天
      降水样本**（逐小时只给到 6 个孤立时刻，日聚合覆盖不足被门槛挡下）——
      旧池化口径会把这些样本凑成一份"总榜分数"，macro 化 + 两维齐备门槛后
      总榜不给分、行未达标（qualified=False），杜绝"156 条样本争冠军"类假结论。
    - day1 只覆盖第 1 桶的温度（没有按天降水样本）-> 维度不齐 -> 无综合分。

    用 5 个站：按天轨道每个日偏移 5 条样本，达到 min_sample=5 的门槛，
    使"维度齐备"能被独立于样本量观察。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    stations = [f"s{i}" for i in range(1, 6)]
    obs = []
    for h in range(16 * 24):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3), "rain": 1.0 if h % 6 == 0 else 0.0})
    for sid in stations:
        storage.save_obs(sid, obs)

    def make_snap(station, model, hours, temp_bias):
        times = [iso(start + timedelta(hours=h)) for h in range(hours)]
        return {
            "issue_iso": iso(start), "station_id": station, "source": "test",
            "models": [model], "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
            "hourly_time": times,
            "data": {model: {
                "temperature_2m": [20.0 + (h % 3) + temp_bias for h in range(hours)],
                "precipitation": [1.0 if h % 6 == 0 else 0.0 for h in range(hours)],
            }},
        }

    for sid in stations:
        storage.save_forecast_snapshot(sid, "day1", make_snap(sid, "day1", 25, 0.0))
        storage.save_forecast_snapshot(sid, "wide", make_snap(sid, "wide", 16 * 24, 1.0))
        # sparse：6 个互不同桶的孤立时刻（lead 1/25/49/73/97/121 -> 桶 1..6）
        sparse_snap = make_snap(sid, "sparse", 0, 1.0)
        sparse_times = [1, 25, 49, 73, 97, 121]
        sparse_snap["hourly_time"] = [iso(start + timedelta(hours=h)) for h in sparse_times]
        sparse_snap["data"]["sparse"] = {
            "temperature_2m": [21.0 + (h % 3) for h in sparse_times],
            "precipitation": [1.0 if h % 6 == 0 else 0.0 for h in sparse_times],
        }
        storage.save_forecast_snapshot(sid, "sparse", sparse_snap)

    end = start + timedelta(hours=16 * 24 - 1)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5,
           **GATE_OFF}
    data = build_report(stations, ["day1", "wide", "sparse"], cfg, start, end, "2026-08")

    board = data["leaderboards"]["all"]
    info = {r["model"]: r for r in board}
    # ceil 边界：24h -> 1 天；383h -> 16 天；121h -> 6 天（n 为 5 站合计）
    # n 只统计进天桶的样本（bucket ≥ 1，P0-3）：
    #   day1（25h 序列）只有 08-02T00:00 落在 1d 桶 -> 5 站各 1 条；
    #   wide（384h 序列）08-02..08-16 共 15 个整天 -> 360 条/站；
    #   sparse（6 个孤立时刻）落在 1d..5d 五个桶 -> 5 条/站。
    assert info["day1"]["lead_days"] == 1 and info["day1"]["n"] == 1 * 5
    assert info["wide"]["lead_days"] == 16 and info["wide"]["n"] == 360 * 5
    assert info["sparse"]["lead_days"] == 6 and info["sparse"]["n"] == 5 * 5
    # day1（25h 序列）在**小时榜**上两维齐备（1 个整点 × 5 站 = 5 对，≥min_sample）
    # -> 小时榜有分（夹具预报≈观测，子分都落在各自量表的顶部）；但日聚合覆盖
    # 不足 20h -> 日榜无格。本轮只有 wide 凑得出日榜天桶，日段同台家数不足
    # min_col -> 总榜的赛段门槛被跳过（没有可要求的赛段），总榜退成小时榜，
    # 并**如实标注**在 window 里。
    # 钉语义而非绝对值（2026-10-05 起换算斜率是标定值，完美预报的综合分不再
    # 恰好 100）：综合分 = 两维各半，且完美源的分数处在这套量表的顶部。
    row = info["day1"]
    assert row["temp_score"] is not None and row["precip_score"] is not None
    assert abs(row["score"] - round((row["temp_score"] + row["precip_score"]) / 2, 2)) < 1e-9
    assert row["score"] >= 75.0
    # 日段整段缺席 → 总榜退成小时榜；day1/sparse 的小时两维齐备，在 GATE_OFF
    # 的夹具里都合格（真实门槛会给"只有 1 天"的源判样本积累中）。
    assert info["day1"]["qualified"] is True
    # 近似完美源顶到量表上限（综合分缩放后截断 [0,100]，见 test_score_index_gain…）
    assert 0 < info["wide"]["score"] <= 100
    # sparse 的降水维在孤立时刻上不齐备；综合分仍判缺测、未达标
    assert info["sparse"]["score"] is None and info["sparse"]["qualified"] is False
    win = data["meta"]["difficulty_window"]["all"]
    assert win["tracks_present"] == ["hourly"] and win["single_track_note"]
    # sparse 六点分布在 1d..5d 五桶，日聚合覆盖不足 -> 日榜无格 -> 沉底
    assert [r["model"] for r in board][-1] == "sparse"
    # 展示 n 不变量：总榜 n == 分桶 n 之和
    for m in ("day1", "wide", "sparse"):
        sum_buckets = sum(
            next(r for r in data["leaderboards"][f"hourly:{i}d"] if r["model"] == m)["n"]
            for i in range(1, 17))
        assert info[m]["n"] == sum_buckets, m


# ---------------------------------------------------------------- 回归：按天口径
def _save_day_snapshot(station, model, issue, day_hours, temps, precs, **extra):
    """构造并保存一份快照：day_hours 为 (day_offset, 小时数) 的逐日样本数。"""
    times, tvals, pvals = [], [], []
    for off, hours in day_hours:
        for h in range(hours):
            times.append(iso(issue + timedelta(days=off, hours=h)))
            tvals.append(temps(off, h))
            pvals.append(precs(off, h))
    snap = {
        "issue_iso": iso(issue), "station_id": station, "source": "test",
        "models": [model], "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
        "hourly_time": times,
        "data": {model: {"temperature_2m": tvals, "precipitation": pvals}},
    }
    snap.update(extra)
    storage.save_forecast_snapshot(station, model, snap)
    return snap


CFG = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
       "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5,
       **GATE_OFF}


def test_daily_all_none_precip_day_not_folded_to_zero(tmp_path, monkeypatch):
    """H1 回归：某天降水全缺测时，该天绝不折算成 0.0 的假"预报无雨"进入按天降水评估。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(72):   # 3 天完整观测，第 3 天有明显降雨
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3),
                    "rain": 5.0 if h >= 48 else 0.0})
    storage.save_obs("s1", obs)

    # 快照覆盖 3 天：第 3 天（offset 2）温度完整、降水全缺测（如超出模式真实时效）
    def temps(off, h):
        return 21.0
    def precs(off, h):
        return None if off == 2 else 0.0
    _save_day_snapshot("s1", "ecmwf_ifs", start, [(0, 24), (1, 24), (2, 24)],
                       temps, precs)

    data = build_report(["s1"], ["ecmwf_ifs"], CFG, start, start + timedelta(hours=71),
                        "2026-08")
    # 修复前：offset 2 的降水以 rain_fcst=0.0 参与评估，把实况 5mm/h 判成一片"漏报"
    # 修复后：该天降水不入样（n=0、指标 None），温度指标不受影响
    p2 = data["precip_daily"]["ecmwf_ifs"]["2d"]
    assert p2["n"] == 0 and p2["ts"] is None
    t2 = data["temp_daily"]["ecmwf_ifs"]["2d"]
    assert t2["max"]["n"] == 1


def test_daily_partial_coverage_day_gated(tmp_path, monkeypatch):
    """覆盖门槛：预报只覆盖当天部分小时（模式时效边界）时，该天不入按天评估。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(24 * 3):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3), "rain": 0.0})
    storage.save_obs("s1", obs)

    # offset 1 仅覆盖 9 个小时（< daily_min_hours=20），offset 2 完整
    def temps(off, h):
        return 21.0 if (off == 1 and h >= 9) or off == 2 else None
    def precs(off, h):
        return 0.0 if temps(off, h) is not None else None
    _save_day_snapshot("s1", "ecmwf_ifs", start, [(0, 24), (1, 24), (2, 24)],
                       temps, precs)

    data = build_report(["s1"], ["ecmwf_ifs"], CFG, start, start + timedelta(hours=71),
                        "2026-08")
    assert data["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["n"] == 0   # 9/24 小时 -> 剔除
    assert data["temp_daily"]["ecmwf_ifs"]["2d"]["max"]["n"] == 1   # 完整天保留


def test_daily_aggregation_on_common_hours(tmp_path, monkeypatch):
    """按天聚合必须在两侧共同有值的小时集合上进行（口径对齐）。

    此前两侧各自独立聚合：观测 24h 全在、预报缺的恰好是最热/最雨的 4 个小时
    （仍有 20h 达门槛）时，日最高"误差"里混进了纯缺测分量——观测侧 max=30
    （含缺测时段），预报侧 max=21（不含），把 9°C 的假误差当成模式失误。
    共同小时口径下，缺测小时对两侧同时消失，误差回归真实水平。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    # 观测 3 天完整：offset 1 当天 12–15 时出现 30°C 高温，其余 20°C；雨只在 13 时 10mm
    obs = []
    for h in range(24 * 3):
        t = start + timedelta(hours=h)
        hot = (24 <= h < 48) and (12 <= h - 24 <= 15)
        obs.append({"time": iso(t),
                    "temp": 30.0 if hot else 20.0,
                    "rain": 10.0 if h == 24 + 13 else 0.0})
    storage.save_obs("s1", obs)

    # 预报 offset 1 当天恰好缺 12–15 时（20/24 小时，仍过旧的小时数门槛）
    def temps(off, h):
        if off != 1:
            return None if off == 0 else 21.0
        return None if 12 <= h <= 15 else 21.0
    def precs(off, h):
        if off != 1:
            return 0.0
        return None if 12 <= h <= 15 else 0.0
    _save_day_snapshot("s1", "ecmwf_ifs", start, [(0, 24), (1, 24), (2, 24)],
                       temps, precs)

    cfg = dict(CFG, min_sample=1)   # 单配对日也要出指标（本测试只关心口径对齐）
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start,
                        start + timedelta(hours=71), "2026-08")
    t1 = data["temp_daily"]["ecmwf_ifs"]["1d"]
    # 共同小时 = 20（12–15 时两侧同时消失）：两侧 max 都是各自 20h 上的 21/20
    assert t1["max"]["n"] == 1
    assert t1["max"]["rmse"] == 1.0      # 21 − 20（共同小时上），而非旧口径的 9
    # 降水同理：13 时（10mm）不在共同集合，两侧日累计同为 0 → 无假"漏报"
    p1 = data["precip_daily"]["ecmwf_ifs"]["1d"]
    assert p1["n"] == 1
    assert p1["pod"] is None or p1["pod"] == 0.0   # 无雨日无命中可言，不产生漏报


def test_daily_multi_model_snapshot_attributed_separately(tmp_path, monkeypatch):
    """M5 回归：多模型共享时间轴的存档，按天聚合必须按模型分别展开，
    不能把所有模型混算后全部记到最后一个模型名下。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(48):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3), "rain": 0.0})
    storage.save_obs("s1", obs)

    times = [iso(start + timedelta(hours=h)) for h in range(48)]
    snap = {
        "issue_iso": iso(start), "station_id": "s1", "source": "test",
        "models": ["ecmwf_ifs", "other_model"], "grid_lat": 23.0, "grid_lon": 111.0,
        "elevation": 50, "hourly_time": times,
        "data": {
            "ecmwf_ifs": {"temperature_2m": [20.0] * 48, "precipitation": [0.0] * 48},
            "other_model": {"temperature_2m": [30.0] * 48, "precipitation": [0.0] * 48},
        },
    }
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)   # 存档目录只挂一个模型

    cfg = dict(CFG, min_sample=1)   # 单样本天也出指标（本测试只关心按模型分账）
    data = build_report(["s1"], ["ecmwf_ifs", "other_model"], cfg,
                        start, start + timedelta(hours=47), "2026-08")
    # 两个模型各自与观测的偏差被分开记账（修复前 other_model 独占全部按天样本）
    assert data["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["n"] == 1
    assert data["temp_daily"]["other_model"]["1d"]["max"]["n"] == 1
    # 日最高温：观测 max=22°C（20/21/22 周期），预报恒 20 / 30
    assert data["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["rmse"] == 2.0   # |20-22|
    assert data["temp_daily"]["other_model"]["1d"]["max"]["rmse"] == 8.0  # |30-22|


def test_coverage_denominator_truncated_to_first_obs(tmp_path, monkeypatch):
    """L9 回归：覆盖率分母按各站实际有实况的时段截断，不把接入前的整月时段
    算成缺失。观测从窗口第 3 天开始且逐小时完整 -> 覆盖率应为 100%。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    obs = []
    for h in range(3 * 24, 6 * 24):   # 08-04 00:00 起 3 天完整逐小时
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0, "rain": 0.0})
    storage.save_obs("s1", obs)

    from weather_eval.evaluate import _coverage
    # 窗口 08-01 起：若不截断，分母是 08-01 起的 144 小时；截断后分母 = 08-04 起的 72 小时
    cov = _coverage(["s1"], start, datetime(2026, 8, 6, 23, 0))
    assert cov["got_hours"] == cov["expected_hours"] == 3 * 24
    assert cov["coverage_pct"] == 100.0
    assert cov["first_obs"] == "2026-08-04T00:00"


def test_model_caveats_surfaced_from_snapshot_meta(tmp_path, monkeypatch):
    """M2 回归：快照留档的"最近城市吸附"元数据进入报告 meta.model_caveats。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = [{"time": iso(start + timedelta(hours=h)), "temp": 20.0, "rain": 0.0}
           for h in range(24)]
    storage.save_obs("s1", obs)

    def temps(off, h):
        return 20.0
    def precs(off, h):
        return 0.0
    snap = _save_day_snapshot("s1", "accuweather_v1", start, [(0, 24)], temps, precs,
                              location_key="323883", location_name="梧州市",
                              location_distance_km=38.2)
    assert snap["location_distance_km"] == 38.2

    data = build_report(["s1"], ["accuweather_v1"], CFG, start,
                        start + timedelta(hours=23), "2026-08")
    note = data["meta"]["model_caveats"]["accuweather_v1"]
    assert "38.2" in note and "梧州" in note


def test_model_caveats_lists_all_station_names_not_just_first(tmp_path, monkeypatch):
    """吸附距离是全站均值，而各站吸附到的城市不同——只写第一站名会误导读者
    （MSN/中国天气网 4 站各吸附到不同城市，该缺陷因新源接入而显性化）。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    for sid in ("s1", "s2"):
        obs = [{"time": iso(start + timedelta(hours=h)), "temp": 20.0, "rain": 0.0}
               for h in range(24)]
        storage.save_obs(sid, obs)

    for sid, nm, km in (("s1", "万秀", 1.8), ("s2", "wanning", 7.0)):
        _save_day_snapshot(sid, "msn_v1", start, [(0, 24)],
                           lambda off, h: 20.0, lambda off, h: 0.0,
                           location_name=nm, location_distance_km=km)

    data = build_report(["s1", "s2"], ["msn_v1"], CFG, start,
                        start + timedelta(hours=23), "2026-08")
    note = data["meta"]["model_caveats"]["msn_v1"]
    assert "4.4" in note                     # 均值 (1.8+7.0)/2
    assert "万秀" in note and "wanning" in note   # 两站城市名都必须出现


# ------------------------------------------------- 逐日预报补位（2026-09 新增）
def _snap_with_daily(model, issue, hourly_days, temps, precs,
                     daily_days, daily_max, daily_min, daily_rain, **extra):
    """构造带可选逐日预报块的快照。

    hourly_days: [(日偏移, 该日逐小时点数)]；daily_*: 与 daily_days 等长的日产品值。
    """
    times, tvals, pvals = [], [], []
    for off, hours in hourly_days:
        for h in range(hours):
            times.append(iso(issue + timedelta(days=off, hours=h)))
            tvals.append(temps(off, h))
            pvals.append(precs(off, h))
    snap = {
        "issue_iso": iso(issue), "station_id": "s1", "source": "test",
        "models": [model], "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
        "hourly_time": times,
        "data": {model: {"temperature_2m": tvals, "precipitation": pvals}},
    }
    if daily_days is not None:
        snap["daily_time"] = [str(issue.date() + timedelta(days=off)) for off in daily_days]
        snap["daily"] = {model: {"temp_max": daily_max, "temp_min": daily_min,
                                 "precipitation": daily_rain}}
    snap.update(extra)
    return snap


def _obs_days(start, days, temp=20.0, rain=0.0):
    obs = []
    for h in range(days * 24):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": temp + (h % 3), "rain": rain})
    return obs


def test_daily_fallback_extends_beyond_hourly_coverage(tmp_path, monkeypatch):
    """核心回归：逐小时只覆盖前 2 天，第 3~5 天靠源自带日产品继续做按天评估。

    补位前 offset 3~5 完全无样本（按天评估止于第 2 天）；补位后这些日子的
    日最高/最低温与日降水都入样，且来源标记为 "daily"。
    """
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(5 * 24):     # 5 天完整观测：前 2 天无雨，后 3 天有雨
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3),
                    "rain": 5.0 if h >= 2 * 24 else 0.0})
    storage.save_obs("s1", obs)

    snap = _snap_with_daily(
        "ecmwf_ifs", start,
        hourly_days=[(0, 24), (1, 24)],          # 逐小时只覆盖到 offset 1（08-25）
        temps=lambda off, h: 21.0, precs=lambda off, h: 0.0,
        # 日产品覆盖 offset 2~4（08-26..28）—— 完美预报：日最高 22 / 最低 20 / 日雨 120
        daily_days=[2, 3, 4],
        daily_max=[22.0, 22.0, 22.0],
        daily_min=[20.0, 20.0, 20.0],
        daily_rain=[120.0, 120.0, 120.0],
    )
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)

    cfg = dict(CFG, min_sample=1)   # 单样本天也要出指标（本测试只关心入样与来源）
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start, start + timedelta(hours=5 * 24 - 1),
                        "2026-08")
    # 观测侧：offset 2~4 每天 5mm/h × 24h = 120mm，日最高 22 / 最低 20
    for off in (2, 3, 4):
        t = data["temp_daily"]["ecmwf_ifs"][f"{off}d"]
        assert t["max"]["n"] == 1, off          # 补位前为 0
        assert abs(t["max"]["rmse"]) < 1e-9     # 日最高完全吻合
        assert abs(t["min"]["rmse"]) < 1e-9
        p = data["precip_daily"]["ecmwf_ifs"][f"{off}d"]
        assert p["n"] == 1 and p["ts"] == 1.0   # 有雨且报中
    # 来源构成：offset 2~4 三桶全部标记为日产品补位
    mix = data["daily_source_mix"]["ecmwf_ifs"]
    for off in (2, 3, 4):
        assert mix[f"{off}d"] == {"temp": {"hourly": 0, "daily": 1},
                                  "rain": {"hourly": 0, "daily": 1}}, off
    # 逐小时轨道完全不受影响：日产品绝不反推逐小时样本
    # 天桶按日历时窗（P0-3）：逐小时只覆盖 08-24/08-25，2d 桶 = 08-26 无覆盖
    assert data["temp_hourly"]["ecmwf_ifs"]["1d"]["n"] == 24   # 08-25 全天
    assert data["temp_hourly"]["ecmwf_ifs"]["2d"]["n"] == 0
    assert data["temp_hourly"]["ecmwf_ifs"]["3d"]["n"] == 0
    # 覆盖时效按"实际参与计算的样本最远到了第几天"核计：日产品让两维都到第 4 天，
    # 总榜必须报 4（2026-10 起两维拆分后的口径；旧口径只数逐小时，报 2——与本
    # 测试名"逐日补位延伸到逐小时覆盖之外"自相矛盾）
    all_row = data["leaderboards"]["all"][0]
    assert all_row["lead_days"] == 4
    assert all_row["lead_temp_days"] == 4 and all_row["lead_rain_days"] == 4
    assert data["leaderboards"]["hourly"][0]["lead_days"] == 2      # 逐小时榜不受影响
    assert data["leaderboards"]["daily"][0]["lead_days"] == 4       # 日榜数到补位桶


def test_daily_temp_only_extension_disclosed_not_scored(tmp_path, monkeypatch):
    """逐日产品只有温度半块时：温度维覆盖如实外延、综合分仍判死。

    形态与任何"日产品缺累计降水"的源一致——逐小时产品 5 天（温度+降水），
    逐日产品 15 天但降水为 null。两条纪律同时成立：
      * 覆盖时效按维披露：温度维到第 4 天（日产品补位），降水维止于第 2 天
        （逐小时聚合），总榜取最远并把拆分写进行内字段；
      * 第 3~4 天综合分仍为 None——只有温度半边，不配叫综合分（MSN 教训）。
        但温度维分数必须可见：它与同档满分工的源同难度，是这家的真实水平。
    """
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(5 * 24):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3),
                    "rain": 5.0 if h >= 2 * 24 else 0.0})
    storage.save_obs("s1", obs)

    snap = _snap_with_daily(
        "geovis_v1", start,
        hourly_days=[(0, 24), (1, 24)],
        temps=lambda off, h: 21.0, precs=lambda off, h: 0.0,
        daily_days=[2, 3, 4],
        daily_max=[22.0, 22.0, 22.0],
        daily_min=[20.0, 20.0, 20.0],
        daily_rain=[None, None, None],        # 日产品无降水 → 全 null，绝不折算
    )
    storage.save_forecast_snapshot("s1", "geovis_v1", snap)

    data = build_report(["s1"], ["geovis_v1"], dict(CFG, min_sample=1), start,
                        start + timedelta(hours=5 * 24 - 1), "2026-08")

    # 温度维：第 2~4 天（桶 3d/4d…按自然日口径 offset=3,4）都入样且进了温度指标
    for off in (2, 3, 4):
        assert data["temp_daily"]["geovis_v1"][f"{off}d"]["max"]["n"] == 1
        assert data["precip_daily"]["geovis_v1"][f"{off}d"]["n"] == 0   # 降水维无样本

    # 覆盖时效按维拆分
    all_row = data["leaderboards"]["all"][0]
    assert (all_row["lead_temp_days"], all_row["lead_rain_days"]) == (4, 2)
    assert all_row["lead_days"] == 4
    d_row = data["leaderboards"]["daily"][0]
    # 日榜各维数本榜自己的轨道：温度到补位桶第 4 天；降水只到 offset 1——
    # 起报当日（offset 0）按口径不入按天轨道，逐小时聚合在日榜里只留下 08-25
    assert (d_row["lead_temp_days"], d_row["lead_rain_days"]) == (4, 1)
    assert d_row["lead_days"] == 4
    # 总榜的降水维取两轨最远（逐小时 lead 48h → 2 天），与日榜的 1 天并不矛盾
    assert all_row["lead_rain_days"] == 2

    # skill-v11 起，缺一维不再是"综合分判死"：缺报=0 效用且分母保留，
    # 所以只有温度半边时综合分 = α×温度分（α=0.5），降水维发布 None
    # （"没有证据"与"交付了 0 效用"必须分开）。温度分仍然可见。
    daily_lead_rows = {off: next(r for r in data["leaderboards"][f"daily:{off}d"]
                                 if r["model"] == "geovis_v1")
                       for off in (2, 3, 4)}
    for off, row in daily_lead_rows.items():
        assert row["temp_score"] is not None, off
        assert row["precip_score"] is None, off
        assert row["score"] == pytest.approx(0.5 * row["temp_score"], abs=0.02), off
        assert row["coverage_precip"] == 0.0, off


def test_temp_metrics_cyeva_regression_args_complete():
    """cyeva calc_linregress_args 的四项均已发布（截距、P 值补齐）。

    权威值直接取 cyeva 0.2.3；本项目对外统一 3 位，cyeva 保留 4 位，故按
    同一舍入终点比较。两个后端必须给出完全相同的四元组，避免切后端改数字。
    """
    import numpy as np
    from cyeva import Comparison

    rng = np.random.default_rng(20261121)
    obs = np.round(rng.normal(22.0, 4.0, 30), 1)
    fcst = np.round(obs + rng.normal(0.0, 1.5, 30), 1)
    slope, intercept, r, pvalue = Comparison(obs, fcst).calc_linregress_args()
    for backend in ("cyeva", "numpy"):
        got = temp_metrics(obs, fcst, [1, 2], 2, backend=backend)
        # cyeva 已在内核里 round4，本项目指标对外只保留 3 位，直接比对外值
        assert got["slope"] == float(slope)
        assert got["intercept"] == float(intercept)
        assert got["r"] == float(r)
        assert got["pvalue"] == float(pvalue)
        assert got["intercept_pooled"] == got["intercept"]
        assert got["pvalue_pooled"] == got["pvalue"]


def test_temp_regression_args_degenerate_are_missing():
    """零方差/单点回归不给伪数值；截距与 P 值同纪律缺失。"""
    flat = temp_metrics([20.0] * 5, [20.0] * 5, [1, 2], 0)
    assert flat["r"] is None and flat["slope"] is None
    assert flat["intercept"] is None and flat["pvalue"] is None
    one = temp_metrics([20.0], [21.0], [1, 2], 0)
    assert one["intercept"] is None and one["pvalue"] is None


def test_daily_prefers_hourly_aggregation_when_covered(tmp_path, monkeypatch):
    """逐小时覆盖充足的日子继续用逐小时聚合——补位不得改变已有口径的样本。

    构造一个"逐小时聚合与日产品给出不同答案"的日子：日最高 22（逐小时）/ 30（日产品）。
    若实现误把日产品当首选，指标会立刻翻脸。
    """
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    storage.save_obs("s1", _obs_days(start, 2, temp=20.0))

    snap = _snap_with_daily(
        "ecmwf_ifs", start,
        hourly_days=[(0, 24), (1, 24)],
        temps=lambda off, h: 22.0, precs=lambda off, h: 0.0,   # 逐小时恒温 22
        daily_days=[0, 1], daily_max=[30.0, 30.0], daily_min=[30.0, 30.0],
        daily_rain=[99.0, 99.0],                                # 日产品故意给出不同答案
    )
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)

    data = build_report(["s1"], ["ecmwf_ifs"], dict(CFG, min_sample=1), start,
                        start + timedelta(hours=47), "2026-08")
    t1 = data["temp_daily"]["ecmwf_ifs"]["1d"]
    # 观测日最高 22（20+(h%3) -> 22），逐小时聚合亦为 22 -> RMSE=0；若误用日产品则为 8
    assert abs(t1["max"]["rmse"]) < 1e-9
    assert data["daily_source_mix"]["ecmwf_ifs"]["1d"]["temp"] == {"hourly": 1, "daily": 0}


def test_daily_fallback_fills_partially_covered_day(tmp_path, monkeypatch):
    """时效边界日（逐小时只有部分小时）由日产品补位：原本这整天会被覆盖门槛剔除。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    storage.save_obs("s1", _obs_days(start, 2, temp=20.0))

    # offset 1 只预报了 9 个小时（< daily_min_hours=20）
    def temps(off, h):
        return 22.0 if off == 0 or (off == 1 and h < 9) else None
    snap = _snap_with_daily(
        "ecmwf_ifs", start,
        hourly_days=[(0, 24), (1, 24)],
        temps=temps, precs=lambda off, h: 0.0 if temps(off, h) is not None else None,
        daily_days=[1], daily_max=[22.0], daily_min=[20.0], daily_rain=[0.0],
    )
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)

    data = build_report(["s1"], ["ecmwf_ifs"], CFG, start, start + timedelta(hours=47),
                        "2026-08")
    mix = data["daily_source_mix"]["ecmwf_ifs"]["1d"]
    assert mix == {"temp": {"hourly": 0, "daily": 1}, "rain": {"hourly": 0, "daily": 1}}
    assert data["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["n"] == 1
    # 关掉开关则回到旧行为：该天被剔除
    off_cfg = dict(CFG, daily_source_fallback=False)
    data_off = build_report(["s1"], ["ecmwf_ifs"], off_cfg, start,
                            start + timedelta(hours=47), "2026-08")
    assert data_off["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["n"] == 0
    assert data_off["daily_source_mix"] == {}


def test_daily_fallback_never_invents_missing_values(tmp_path, monkeypatch):
    """补位也不得把缺测伪装成数值：日产品该要素为 null 时该要素照样不入样。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(3 * 24):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3), "rain": 5.0 if h >= 2 * 24 else 0.0})
    storage.save_obs("s1", obs)

    snap = _snap_with_daily(
        "ecmwf_ifs", start,
        hourly_days=[(0, 24), (1, 24)],
        temps=lambda off, h: 21.0, precs=lambda off, h: 0.0,
        daily_days=[2], daily_max=[22.0], daily_min=[20.0], daily_rain=[None],
    )
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)

    data = build_report(["s1"], ["ecmwf_ifs"], CFG, start, start + timedelta(hours=3 * 24 - 1),
                        "2026-08")
    p2 = data["precip_daily"]["ecmwf_ifs"]["2d"]
    assert p2["n"] == 0 and p2["ts"] is None     # 日产品降水缺测 -> 绝不折算 0.0
    t2 = data["temp_daily"]["ecmwf_ifs"]["2d"]
    assert t2["max"]["n"] == 1                   # 温度照常入样
    # 降水缺测不影响温度来源标记，两者分开记账（未配对成样本的要素不出现在构成里）
    assert data["daily_source_mix"]["ecmwf_ifs"]["2d"] == {"temp": {"hourly": 0, "daily": 1}}


def test_daily_fallback_multimodel_snapshot_attributed_per_model(tmp_path, monkeypatch):
    """多模型共享时间轴的存档带日产品块时，各模型只取自己的那一列。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    storage.save_obs("s1", _obs_days(start, 3, temp=20.0))
    times = [iso(start + timedelta(hours=h)) for h in range(24)]
    snap = {
        "issue_iso": iso(start), "station_id": "s1", "source": "test",
        "models": ["ecmwf_ifs", "other_model"],
        "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
        "hourly_time": times,
        "data": {
            "ecmwf_ifs": {"temperature_2m": [22.0] * 24, "precipitation": [0.0] * 24},
            "other_model": {"temperature_2m": [22.0] * 24, "precipitation": [0.0] * 24},
        },
        "daily_time": [str(start.date() + timedelta(days=1)),
                       str(start.date() + timedelta(days=2))],
        "daily": {
            "ecmwf_ifs": {"temp_max": [22.0, 22.0], "temp_min": [20.0, 20.0],
                          "precipitation": [0.0, 0.0]},
            "other_model": {"temp_max": [40.0, 40.0], "temp_min": [40.0, 40.0],
                            "precipitation": [50.0, 50.0]},
        },
    }
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)

    cfg = dict(CFG, min_sample=1)
    data = build_report(["s1"], ["ecmwf_ifs", "other_model"], cfg,
                        start, start + timedelta(hours=3 * 24 - 1), "2026-08")
    # 两家各自记账：ecmwf 的日产品与观测吻合（RMSE 0），other_model 明显偏差（18）
    t2 = data["temp_daily"]
    assert abs(t2["ecmwf_ifs"]["2d"]["max"]["rmse"]) < 1e-9
    assert abs(t2["other_model"]["2d"]["max"]["rmse"] - 18.0) < 1e-9
    # 降水（雨量 RMSE 在全零样本上仍有定义）：ecmwf 与实况一致 -> 0；
    # other_model 用了自己那一列的 50mm -> 50。若两家混用同一列，两者会相等
    assert abs(data["precip_daily"]["ecmwf_ifs"]["2d"]["rmse"]) < 1e-9
    assert abs(data["precip_daily"]["other_model"]["2d"]["rmse"] - 50.0) < 1e-9


def test_daily_block_missing_or_malformed_is_backward_compatible(tmp_path, monkeypatch):
    """旧存档无 daily 块 / 结构畸形：行为完全回退到纯逐小时聚合，且不崩溃。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    storage.save_obs("s1", _obs_days(start, 2, temp=20.0))

    base = _snap_with_daily("ecmwf_ifs", start, [(0, 24), (1, 24)],
                            lambda off, h: 22.0, lambda off, h: 0.0,
                            None, None, None, None)
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", base)   # 无 daily 块

    cfg = dict(CFG, min_sample=1)
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start, start + timedelta(hours=47),
                        "2026-08")
    assert data["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["n"] == 1
    assert data["daily_source_mix"]["ecmwf_ifs"]["1d"]["temp"] == {"hourly": 1, "daily": 0}

    # 畸形块不得拖垮报告：每份快照只有一种畸形形态，故各自独立跑一次
    for bad in ({"daily_time": ["2026-08-25"], "daily": {}},                    # 缺模型
                {"daily_time": "2026-08-25", "daily": {"ecmwf_ifs": {}}},       # 时间轴非数组
                {"daily_time": ["2026-08-25"], "daily": {"ecmwf_ifs": {
                    "temp_max": ["x"], "temp_min": [None], "precipitation": [0.0]}}},  # 非数值
                {"daily_time": [123], "daily": {"ecmwf_ifs": {                  # 日期非字符串
                    "temp_max": [1.0], "temp_min": [1.0], "precipitation": [0.0]}}}):
        import shutil
        shutil.rmtree(tmp_path / "forecasts", ignore_errors=True)
        broken = dict(base)
        broken.update(bad)
        storage.save_forecast_snapshot("s1", "ecmwf_ifs", broken)
        d = build_report(["s1"], ["ecmwf_ifs"], cfg, start, start + timedelta(hours=47),
                         "2026-08")
        assert d["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["n"] == 1   # 逐小时口径不受影响
        assert d["temp_daily"]["ecmwf_ifs"]["1d"]["max"]["rmse"] == 0.0


def test_daily_fallback_respects_observation_gate(tmp_path, monkeypatch):
    """补位不放松观测侧门槛：实况当天不足 daily_min_hours 时该天照样不入样。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []   # 第 3 天只有 10 个小时的实况
    for h in range(2 * 24 + 10):
        obs.append({"time": iso(start + timedelta(hours=h)), "temp": 20.0, "rain": 0.0})
    storage.save_obs("s1", obs)

    snap = _snap_with_daily("ecmwf_ifs", start, [(0, 24), (1, 24)],
                            lambda off, h: 21.0, lambda off, h: 0.0,
                            [2], [21.0], [21.0], [0.0])
    storage.save_forecast_snapshot("s1", "ecmwf_ifs", snap)

    data = build_report(["s1"], ["ecmwf_ifs"], CFG, start,
                        start + timedelta(hours=2 * 24 + 9), "2026-08")
    assert data["temp_daily"]["ecmwf_ifs"]["2d"]["max"]["n"] == 0
    assert data["daily_source_mix"]["ecmwf_ifs"].get("2d") is None


def test_daily_all_none_precip_excluded_even_if_gate_disabled(tmp_path, monkeypatch):
    """第二轮审查回归：即使 daily_min_hours 被配成 0（门槛关闭），降水全缺测的
    天也绝不折算成 0.0 —— "缺测不折算"是无条件下限，门槛只是额外的公平性要求。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(72):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3),
                    "rain": 5.0 if h >= 48 else 0.0})
    storage.save_obs("s1", obs)

    def temps(off, h):
        return 21.0
    def precs(off, h):
        return None if off == 2 else 0.0
    _save_day_snapshot("s1", "ecmwf_ifs", start, [(0, 24), (1, 24), (2, 24)],
                       temps, precs)

    cfg = dict(CFG, daily_min_hours=0, min_sample=1)
    data = build_report(["s1"], ["ecmwf_ifs"], cfg, start,
                        start + timedelta(hours=71), "2026-08")
    p2 = data["precip_daily"]["ecmwf_ifs"]["2d"]
    assert p2["n"] == 0 and p2["ts"] is None   # 假 0.0 依然被拒绝


# ------------------------------------------------- 统计推断层（2026-09-06 新增）
def test_lead_days_uses_valid_pairs_not_series_length(tmp_path, monkeypatch):
    """P1-1 回归：「覆盖时效」按实际参与计算的样本（两侧同时非缺测）计。

    cma_grapes 类源的部分模型序列尾部是大片 null：全量 record 的 max(lead)
    会把尾部虚报成覆盖（旧实现 384h 序列只有 119h 有效却披露 16 天）。
    构造 lead 1..96 中只有前 48h 有温度值 -> 覆盖时效应为 2 天而非 4 天。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 24, 0, 0)
    obs = []
    for h in range(48):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3), "rain": 0.0})
    storage.save_obs("s1", obs)

    times = [iso(start + timedelta(hours=h)) for h in range(96)]
    temps = [20.0 + (h % 3) if h < 48 else None for h in range(96)]
    snap = {
        "issue_iso": iso(start), "station_id": "s1", "source": "test",
        "models": ["trailing_null"], "grid_lat": 23.0, "grid_lon": 111.0,
        "elevation": 50, "hourly_time": times,
        "data": {"trailing_null": {"temperature_2m": temps,
                                   "precipitation": [0.0] * 96}},
    }
    storage.save_forecast_snapshot("s1", "trailing_null", snap)

    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5}
    data = build_report(["s1"], ["trailing_null"], cfg, start,
                        start + timedelta(hours=95), "2026-08")
    row = data["leaderboards"]["all"][0]
    assert row["lead_days"] == 2          # 温度有效样本最远到 lead 48 -> 2 天
    # 天桶按日历时窗（P0-3）：进天桶的样本 = 08-25 全天 24 条（lead 24..47）
    assert row["n"] == 24
    # 观测只有 2 天：观测缺位同样限制有效覆盖，绝不按 96h 序列长度虚报


def test_neff_effective_sample_size_and_gate():
    """P1-2：有效样本量与门槛。

    - AR(1) 误差（ρ≈0.9）的 n_eff ≈ n·(1−ρ)/(1+ρ)（约 1/19）；
    - 白噪声误差 n_eff ≈ n；
    - min_sample 门槛作用于 n_eff：名义 n 达标但 n_eff 不达标同样不出结论。"""
    import numpy as np
    from weather_eval.evaluate import temp_metrics, _n_eff_temp
    from weather_eval.stats import effective_n

    rng = np.random.default_rng(7)
    ar = np.empty(600)
    ar[0] = 0.0
    for i in range(1, 600):
        ar[i] = 0.9 * ar[i - 1] + rng.normal(0, 0.2)
    assert 20 < effective_n(ar) < 80          # 理论 ~31
    white = rng.normal(0, 1, 600)
    assert effective_n(white) > 400           # 无自相关几乎不折损

    # 名义 n=600 但误差强自相关 -> n_eff < min_sample 时指标置 None（不报假精度）
    obs = [20.0] * 600
    fcst = [20.0 + float(e) for e in ar]
    m = temp_metrics(obs, fcst, [1, 2], 5, n_eff=3)
    assert m["rmse"] is None and m["n"] == 600 and m["n_eff"] == 3
    # n_eff 达标则正常出指标
    m2 = temp_metrics(obs, fcst, [1, 2], 5, n_eff=500)
    assert m2["rmse"] is not None

    # _n_eff_temp 沿时间轴去重（同一有效时刻只保留最新一版起报）
    recs = []
    for h in range(100):
        recs.append({"station": "s1", "valid_iso": f"2026-08-{h // 24 + 1:02d}T{h % 24:02d}:00",
                     "lead": 24, "temp_obs": 20.0, "temp_fcst": 20.1})
    recs.append({"station": "s1", "valid_iso": "2026-08-02T00:00", "lead": 48,
                 "temp_obs": 20.0, "temp_fcst": 25.0})   # 旧起报对同一时刻（被最新版覆盖）
    assert _n_eff_temp(recs) == 100                      # 100 个不同时刻、误差近常数


def test_temp_metrics_per_station_fisher_z(tmp_path):
    """P1-3：r/slope 站内计算后 Fisher-z / n 加权合并；池化值并列披露。

    两站：A 站误差与观测强相关（r≈1）、B 站反相关（r≈−1）。池化后两站的
    站间均值差会主导 r（池化 r 接近 1，纯粹的"复现气候差异"红利）；
    站内合并的 r 应显著低于池化值——这才度量"站内起伏同步程度"。"""
    import numpy as np
    from weather_eval.evaluate import temp_metrics

    rng = np.random.default_rng(11)
    n = 200
    obs_a = 20 + rng.normal(0, 2, n)          # A 站均温 20
    fcst_a = obs_a + rng.normal(0, 0.3, n)    # 同步起伏 r≈1
    obs_b = 32 + rng.normal(0, 2, n)          # B 站均温 32（站间差 12°C）
    # B 站镜像预报（绕均值 32 反相）：站内 r≈−1，与 A 站 r≈+1 合并后应接近 0
    fcst_b = 64.0 - obs_b + rng.normal(0, 0.3, n)

    groups = [(obs_a, fcst_a), (obs_b, fcst_b)]
    m = temp_metrics(np.concatenate([obs_a, obs_b]),
                     np.concatenate([fcst_a, fcst_b]),
                     [1, 2], 5, groups=groups)
    assert m["r_pooled"] is not None and m["r"] is not None
    # 池化 r 因站间均值差虚高（接近 1）；站内合并（+1 与 −1 抵消）应接近 0
    assert m["r_pooled"] > 0.9
    assert m["r"] < m["r_pooled"] - 0.5
    assert abs(m["r"]) < 0.3
    # 单组时站内合并退化为该组自身
    m1 = temp_metrics(obs_a, fcst_a, [1, 2], 5, groups=[(obs_a, fcst_a)])
    assert abs(m1["r"] - m1["r_pooled"]) < 1e-9


def test_numpy_fast_paths_match_cyeva(tmp_path, monkeypatch):
    """快速路径（曲线 rmse/acc2、按天二分类 8 项）与 cyeva 全量路径同数值。

    用真实随机数据对拍：报告里的数字不允许"曲线一套、表格一套"。"""
    import numpy as np
    from weather_eval.evaluate import (temp_curve_metrics, precip_binary_metrics,
                                       precip_metrics)
    rng = np.random.default_rng(3)
    o = rng.normal(25, 2, 500).round(1)
    f = o + rng.normal(0, 1.5, 500).round(1)

    fast = temp_curve_metrics(o, f, 5)
    full = temp_metrics(o, f, [2], 5)
    assert fast["rmse"] == full["rmse"] and fast["acc2"] == full["acc2"]

    # 按天二分类（1mm 阈值）与 cyeva threshold 路径
    ro = (rng.random(400) < 0.15).astype(float) * rng.uniform(0, 30, 400).round(1)
    rf = (rng.random(400) < 0.3).astype(float) * rng.uniform(0, 25, 400).round(1)
    mine = precip_binary_metrics(ro, rf, 1.0, 5)
    cy = precip_metrics(ro, rf, 1.0, 5)
    for k in ("acc", "pod", "far", "miss", "ts", "ets", "bias", "farate"):
        assert mine[k] == cy[k], (k, mine[k], cy[k])


def test_precip_fast_path_matches_cyeva():
    """晴雨二分类的快速路径（一次列联计数）与 cyeva 逐个调用**逐格同值**。

    这是把 `precip_metrics` 里 6 次 `calc_threshold_*` 换成一次列联计数的
    唯一凭据。覆盖的边界不是"随机数据对拍"能碰巧覆盖到的，而是刻意构造的：
      * 阈值下沿 ±0.005（0.097 vs 阈值 0.1）——round2 二值化与原值二值化在这
        里分裂，是全套口径里最容易改坏榜上数字的一处；
      * 分母为 0 的四种退化（命中 0 / 空报 0 / 正确否定 0 / 全 NaN）；
      * inf 与 -inf（cyeva 的 drop_nan 只剔 NaN，inf 会被判"有雨"）。
    """
    import numpy as np
    from cyeva import PrecipitationComparison

    from weather_eval.evaluate import (_r, precip_metrics,
                                       _stat_ets, _stat_farate)

    rng = np.random.default_rng(20261006)
    cases = []
    for _ in range(120):
        n = int(rng.integers(5, 200))
        o = np.round(rng.exponential(1.0, n) * rng.random(n), 3)
        f = np.round(rng.exponential(1.0, n) * rng.random(n), 3)
        o[rng.random(n) < 0.08] = np.nan
        f[rng.random(n) < 0.08] = np.nan
        cases.append((o, f, float(rng.choice([0.1, 1.0, 5.0]))))
    zero, ones = np.zeros(40), np.full(40, 3.0)
    cases += [
        (zero, ones.copy(), 1.0),                     # 命中 0、正确否定 0
        (ones.copy(), zero, 1.0),                     # 空报 0
        (ones.copy(), ones.copy(), 1.0),              # 全命中
        (np.array([1.0, np.inf, 0.0, 2.0]),           # inf 判"有雨"
         np.array([1.0, 0.0, np.inf, 2.0]), 1.0),
        (np.array([0.097, 1.0, 0.101]),               # 阈值下沿 ±0.005
         np.array([1.0, 0.099, 1.0]), 0.1),
    ]

    for i, (o, f, thr) in enumerate(cases):
        if not (~np.isnan(o) & ~np.isnan(f)).any():
            continue                                   # 全 NaN：cyeva 自身会抛错
        pc = PrecipitationComparison(o, f, unit="mm")
        ref = {
            "acc": pc.calc_threshold_accuracy_ratio(threshold=thr, compare=">="),
            "pod": pc.calc_threshold_hit_ratio(threshold=thr, compare=">="),
            "far": pc.calc_threshold_false_alarm_ratio(threshold=thr, compare=">="),
            "miss": pc.calc_threshold_miss_ratio(threshold=thr, compare=">="),
            "ts": pc.calc_threshold_ts(threshold=thr, compare=">="),
            "bias": pc.calc_threshold_bias_score(threshold=thr, compare=">="),
        }
        got = precip_metrics(o, f, thr, 2)
        for k, v in ref.items():
            v_nan = isinstance(v, float) and np.isnan(v)
            want = None if (v is None or v_nan) else round(float(v), 3)
            assert got[k] == want, f"case {i} {k}: {got[k]!r} != {want!r}"
        # ETS / farate：裸函数路径（原值二值化），一并锁定
        m = ~np.isnan(o) & ~np.isnan(f)
        assert got["ets"] == _r(_stat_ets(o[m] >= thr, f[m] >= thr)), f"case {i} ets"
        assert got["farate"] == _r(_stat_farate(o[m] >= thr, f[m] >= thr)), \
            f"case {i} farate"


def test_temp_fast_path_matches_cyeva():
    """温度标量六项 + ±N°C 准确率的 numpy 快速路径与 cyeva **逐位同值**。

    这是把 `temp_metrics` 里的 `TemperatureComparison` 换成 numpy 的唯一单元级
    凭据（全量真实格子对拍在 scripts/parity_temp.py）。覆盖的边界刻意构造：
      * 全 NaN / 单边 NaN / inf——cyeva 的 drop_nan 只剔 NaN，inf 参与运算后
        由 `_r` 归 None；两条路径必须给出**同一个** None/数值；
      * 单样本、零方差、|d| 恰落在 ±N°C 边界；
      * 非整数档位（0.5）与多档位 limits；降水连续量共用同一条等价实现，
        由 precip 侧的 backend 对拍一并覆盖（test_precip_continuous_fast_path）。
    """
    import numpy as np
    from weather_eval.evaluate import temp_metrics

    rng = np.random.default_rng(20261101)
    cases = []
    for _ in range(120):
        n = int(rng.integers(2, 200))
        o = np.round(rng.normal(18.0, 6.0, n), 1)
        f = np.round(o + rng.normal(0, 2.0, n), 1)
        o[rng.random(n) < 0.08] = np.nan
        f[rng.random(n) < 0.08] = np.nan
        cases.append((o, f, [1, 2], 2))
    cases += [
        # inf：drop_nan 保留 inf，d=inf → ss=inf → rss/chi2/rmse 经 _r 归 None
        (np.array([1.0, np.inf, 3.0, 4.0]), np.array([1.5, 2.0, np.inf, 4.0]),
         [1, 2], 2),
        # 单样本（n=1 ≥ min_sample=1）：r/slope 退化路径
        (np.array([20.0]), np.array([21.0]), [1, 2], 1),
        # 零方差：r_slope_numpy 返回 None，标量六项照常
        (np.full(8, 20.0), np.full(8, 20.0), [1, 2], 2),
        # |d| 恰等于档位：acc 边界（<= lim 判"准确"）
        (np.array([20.0, 20.0, 20.0, 20.0]), np.array([21.0, 19.0, 22.0, 20.0]),
         [1, 2], 2),
        # 非整数档位
        (np.array([10.0, 11.0, 12.0, 13.0]), np.array([10.4, 11.6, 12.5, 13.0]),
         [0.5, 1.5], 2),
        # 大样本含 ±inf 与 NaN 混合
        (np.concatenate([rng.normal(15, 5, 300), [np.inf, np.nan]]),
         np.concatenate([rng.normal(15, 5, 300), [3.0, np.nan]]), [2], 5),
    ]

    for i, (o, f, limits, ms) in enumerate(cases):
        kw_common = dict(n_eff=None)
        a = temp_metrics(o, f, limits, ms, backend="cyeva", **kw_common)
        b = temp_metrics(o, f, limits, ms, backend="numpy", **kw_common)
        assert set(a) == set(b), f"case {i}: 字段集不一致"
        for k in a:
            va, vb = a[k], b[k]
            if va is None or vb is None:
                assert va is None and vb is None, \
                    f"case {i} {k}: None 处置不一致 cyeva={va!r} numpy={vb!r}"
            elif isinstance(va, float) and isinstance(vb, float):
                if np.isnan(va):
                    assert np.isnan(vb), f"case {i} {k}: {va!r} vs {vb!r}"
                else:
                    assert va.hex() == vb.hex(), \
                        f"case {i} {k}: {va!r} ({va.hex()}) != {vb!r} ({vb.hex()})"
            else:
                assert va == vb, f"case {i} {k}: {va!r} != {vb!r}"


def test_precip_continuous_fast_path_matches_cyeva():
    """降水连续量（rmse/mae/mbe）的 numpy 快速路径与 cyeva **逐位同值**。

    晴雨二分类与分级各有自己的后端开关与对拍（上面与 parity_graded），这里只
    锁连续量后端切换：同一批 case 上 `backend="cyeva"` 与 `backend="numpy"`
    的输出必须逐字段相同（分级字段两边同走 numpy 分级路径，恰好充当恒等哨兵）。
    """
    import numpy as np
    from weather_eval.evaluate import precip_metrics

    rng = np.random.default_rng(20261102)
    cases = []
    for _ in range(80):
        n = int(rng.integers(5, 200))
        o = np.round(rng.exponential(0.8, n) * rng.random(n), 3)
        f = np.round(rng.exponential(0.8, n) * rng.random(n), 3)
        o[rng.random(n) < 0.1] = np.nan
        f[rng.random(n) < 0.1] = np.nan
        cases.append((o, f))
    cases += [
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])),   # 全零：rmse=0
        (np.array([1.0, np.inf]), np.array([np.inf, 2.0])),       # inf−inf → None
        (np.array([5.0]), np.array([7.0])),                       # 单样本
    ]
    for i, (o, f) in enumerate(cases):
        if not (~np.isnan(o) & ~np.isnan(f)).any():
            continue
        a = precip_metrics(o, f, 0.1, 2, kind="1h", graded_levs=("1", "2"),
                           backend="cyeva")
        b = precip_metrics(o, f, 0.1, 2, kind="1h", graded_levs=("1", "2"),
                           backend="numpy")
        for k in ("rmse", "mae", "mbe"):
            va, vb = a[k], b[k]
            if va is None or vb is None:
                assert va is None and vb is None, \
                    f"case {i} {k}: None 处置不一致 cyeva={va!r} numpy={vb!r}"
            else:
                assert va.hex() == vb.hex(), \
                    f"case {i} {k}: {va!r} ({va.hex()}) != {vb!r} ({vb.hex()})"
        # 分级与二分类字段与后端开关无关（同一实现），顺带断言不受污染
        assert a["graded"] == b["graded"], f"case {i}: 分级字段被 backend 污染"
        assert a["ts"] == b["ts"] and a["ets"] == b["ets"], f"case {i}: 二分类被污染"


def test_bootstrap_ci_deterministic_and_honest(tmp_path, monkeypatch):
    """P0-2：bootstrap 置信区间。

    - 同一天数据 + 固定种子 -> 完全相同的 CI（可复现性）；
    - 噪声数据 -> CI 有真实宽度且冠军频率不武断（无一家 100% 时不应报 100%）。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    import numpy as np
    rng = np.random.default_rng(5)
    obs = []
    for h in range(16 * 24):
        t = start + timedelta(hours=h)
        obs.append({"time": iso(t), "temp": 20.0 + (h % 3),
                    "rain": 1.0 if h % 12 == 0 else 0.0})
    storage.save_obs("s1", obs)
    for model, noise in (("noisy_a", 1.0), ("noisy_b", 1.2)):
        times = [iso(start + timedelta(hours=h)) for h in range(16 * 24 - 1)]
        vals = [20.0 + (h % 3) + float(rng.normal(0, noise)) for h in range(16 * 24 - 1)]
        rains = [1.0 if h % 12 == 0 else 0.0 for h in range(16 * 24 - 1)]
        snap = {"issue_iso": iso(start), "station_id": "s1", "source": "test",
                "models": [model], "grid_lat": 23.0, "grid_lon": 111.0,
                "elevation": 50, "hourly_time": times,
                "data": {model: {"temperature_2m": vals,
                                 "precipitation": rains}}}
        storage.save_forecast_snapshot("s1", model, snap)

    # min_sample=1：单站单起报的按天降水只有 1 对样本，也让它入样，
    # 使两源达到"两维度齐备"的入围条件（本测试关注 CI 与冠军频率本身）
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 1,
           "bootstrap_runs": 200, "min_board_neff_rain": 1,
           "min_board_rain_events": 1, "min_board_rain_days": 1,
           # 日最高/最低的 n_eff 数的是"独立自然日"（本夹具 15 天），与逐小时
           # 的"独立小时误差"不同单位，同门槛也要下调
           "min_board_neff_daily": 1,
           # 单站夹具每个（源,天桶）格子的 n_eff≈1：薄格门槛与格子数门相应下调，
           # 本用例考察 CI 机制本身
           "min_cell_neff": 1, "min_board_cells": 1,
           # CI 宽度在**原始尺**上断言（展示增益会把高分往 100 截断）
           "score_index_gain": 1.0, "score_composite_gain": 1.0}
    d1 = build_report(["s1"], ["noisy_a", "noisy_b"], cfg, start,
                      start + timedelta(hours=16 * 24 - 2), "2026-08")
    d2 = build_report(["s1"], ["noisy_a", "noisy_b"], cfg, start,
                      start + timedelta(hours=16 * 24 - 2), "2026-08")
    r1 = {r["model"]: r for r in d1["leaderboards"]["all"]}
    r2 = {r["model"]: r for r in d2["leaderboards"]["all"]}
    for m in ("noisy_a", "noisy_b"):
        assert r1[m]["ci90"] == r2[m]["ci90"]
        assert r1[m]["ci90"][0] < r1[m]["ci90"][1]        # 噪声数据 CI 有宽度
    champ_total = sum(r["champion_pct"] for r in r1.values())
    assert 99.0 <= champ_total <= 101.0                   # 冠军频率归一


def test_weight_sensitivity_in_meta(tmp_path, monkeypatch):
    """P0-2.2：权重敏感性进报告 meta——冠军分布、扰动次数齐备。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    obs = [{"time": iso(start + timedelta(hours=h)), "temp": 20.0 + (h % 3),
            "rain": 1.0 if h % 12 == 0 else 0.0} for h in range(48)]
    storage.save_obs("s1", obs)
    for model, bias in (("m_a", 0.0), ("m_b", 1.0)):
        times = [iso(start + timedelta(hours=h)) for h in range(47)]
        snap = {"issue_iso": iso(start), "station_id": "s1", "source": "test",
                "models": [model], "grid_lat": 23.0, "grid_lon": 111.0,
                "elevation": 50, "hourly_time": times,
                "data": {model: {
                    "temperature_2m": [20.0 + (h % 3) + bias for h in range(47)],
                    "precipitation": [1.0 if h % 12 == 0 else 0.0 for h in range(47)]}}}
        storage.save_forecast_snapshot("s1", model, snap)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 1,
           "sensitivity_runs": 100, "min_board_neff_rain": 1,
           "min_board_rain_events": 1, "min_board_rain_days": 1,
           # 本用例考察敏感性机制本身：晋级天桶的样本只有 23 条，门槛相应下调
           "min_board_neff": 20, "min_board_neff_daily": 1,
           "min_cell_neff": 1, "min_board_cells": 1, **GATE_OFF}
    data = build_report(["s1"], ["m_a", "m_b"], cfg, start,
                        start + timedelta(hours=46), "2026-08")
    ws = data["meta"]["weight_sensitivity"]
    assert ws["runs"] == 100
    assert ws["champions"] and sum(c["pct"] for c in ws["champions"]) <= 100.5
    names = {c["model"] for c in ws["champions"]}
    assert names <= {"m_a", "m_b"}
    # 宏观权重端点冠军（2026-10-25，复核 P0-2 前置披露）：两个端点各一条，
    # 且模型名必须是入围者（不能把未达标源写成冠军）
    mac = ws.get("macro_champions") or []
    assert [round(c["alpha"], 2) for c in mac] == [0.3, 0.7]
    assert {c["model"] for c in mac} <= {"m_a", "m_b"}


def test_bootstrap_rain_sample_size_counts_all_cells_not_hits():
    """P0-1 回归：降水的样本量门槛用 h+fa+mi+c，不是命中数 hits。

    构造一个"真实样本 32 条、但命中只有 2 次"的桶：晴天多的桶命中数天然稀少，
    按 hits 判门槛会把 32 条样本的降水分误剔，桶分退化为纯温度分（虚高）。
    """
    import numpy as np
    from weather_eval import stats
    from weather_eval.evaluate import TEMP_SCORE_PARTS, PRECIP_SCORE_PARTS

    n_m, n_b, n_s, n_d = 1, 2, 1, 3
    T = np.zeros((n_m, n_b, n_s, n_d, len(stats._TEMP_STATS)))
    R = np.zeros((n_m, n_b, n_s, n_d, len(stats._RAIN_STATS)))
    # 桶 1：三天合计 h=2 / fa=0 / mi=6 / c=24 → 真实样本 32（> min_sample=5），
    # 但命中数只有 2（落在 1~4 之间，正是旧代码误判为"样本不足"的区间）。
    # 后三列是 2026-10 起的雨量累计量（Σ实况 / Σ预报 / Σ|误差|），按"每次雨 1mm"
    # 构造：8 次实况雨 → Σ实况=8；2 次命中各报 1mm → Σ预报=2；6 次漏报各差 1mm
    # → Σ|误差|=6。三天均分：8/3 ≈ 2.67 / 0.67 / 2（可加量直接相加即可）。
    # 末 6 列是 2026-10-06 起的分级计数（两个雨强档各自的 h/fa/mi），本用例全 0
    # → 各档事件数 0 < min_sample → grade_ets 缺项（按剩余权重归一），不影响断言。
    _rain_row = [1, 0, 2, 8, 8 / 3, 2 / 3, 6 / 3, 0, 0, 0, 0, 0, 0]
    R[0, 0, 0, 0] = _rain_row
    R[0, 0, 0, 1] = _rain_row
    R[0, 0, 0, 2] = [0, 0, 2, 8, 8 / 3, 2 / 3, 6 / 3, 0, 0, 0, 0, 0, 0]
    # 温度：同样 32 条样本，恒定误差 0.5°C（r/slope 因零方差退化，按缺项处理）
    for d, n in enumerate((11, 11, 10)):
        T[0, 0, 0, d] = [n, n * 0.25, n * 0.5, n * 0.5, n, n,
                         n * 20.0, n * 19.5, n * 390.0, n * 400.0, n * 380.25]
    W = np.ones((1, n_d))                      # 退化权重：不做重采样
    # 双轨道后证据表拆成五张：本用例的样本放进**小时榜**那两张，日榜留空
    # （留空则在 2b 列里恒为 NaN，nanmean 自然只在小时段那半截上取值）
    tables = {
        "temp_hourly": T, "rain_hourly": R,
        "temp_daily_max": np.zeros_like(T), "temp_daily_min": np.zeros_like(T),
        "rain_daily": np.zeros_like(R),
    }
    macro = stats.macro_scores_from_weights(
        W, tables, TEMP_SCORE_PARTS, PRECIP_SCORE_PARTS, 5)
    temp_only = float(stats._temp_scores_from_aggregate(
        stats.aggregate_day_stats(W, T), TEMP_SCORE_PARTS)[0, 0, 0])
    rain = float(stats._rain_scores_from_aggregate(
        stats.aggregate_day_stats(W, R), PRECIP_SCORE_PARTS)[0, 0, 0])
    # 降水分 = 各子分按权重加权（2026-10-31 三族口径）。本桶 h=2 / fa=0 / mi=6 /
    # c=24 的人工可算期望：ets=0.2 记 0.2×120.4≈24.1 分、pod=25%（百分比口径）
    # 记 15.8 分、far=0 记 100 分；BIAS 已退出评分表，不再参与。
    from weather_eval.evaluate import SCORE_SLOPES
    w_p = {k: w for k, w, *_ in PRECIP_SCORE_PARTS}
    sub = {"ets": min(100.0, 0.2 * SCORE_SLOPES["ets"]),
           "pod": 25.0 * SCORE_SLOPES["pod"],
           "far": 100.0,
           # 雨量精度（2026-10-25：amt_bias 已并入 amt_mae、不再入分）：
           # 相对量级误差 = Σ|误差|/Σ实况 = 6/8 = 0.75
           "amt_mae": 100.0 - 0.75 * SCORE_SLOPES["amt_mae"]}
    # grade_ets 在本桶缺项（分级计数全 0 → 各档事件数 0 < min_sample）→ 不入权，
    # 期望 = 在位子分的加权和 ÷ 在位权重和（缺项按剩余权重归一）
    expect_rain = sum(w_p[k] * sub[k] for k in sub) / sum(
        w_p[k] for k in sub)
    assert abs(rain - expect_rain) < 0.05, rain
    # 桶分必须含降水分：若被误剔，macro 会等于纯温度分
    assert abs(macro[0, 0] - (temp_only + rain) / 2) < 0.05
    assert abs(macro[0, 0] - temp_only) > 10.0    # 与"只剩温度分"明确区分
    # （2026-10-05：斜率标定后两维量表更接近，实测差 17.7 分——仍远离 0，
    #  这条断言守的是"降水维在不在桶分里"，不是两维的具体分差）


def test_degenerate_bootstrap_reproduces_point_estimate(tmp_path, monkeypatch):
    """不变量：权重全置 1 的退化 bootstrap 必须精确复现点估计的桶 macro 分。

    这条不变量一次性兜住所有"bootstrap 与点估计口径漂移"类缺陷（P0-1 的教训：
    注释里写了"与点估计缺项口径一致"，却没有机器校验）。容差 0.05 分——
    点估计的指标经 round3 后再算分，与未舍入的聚合路径有 ≤0.02 的差。
    """
    import numpy as np
    from weather_eval import stats

    # 分块 bootstrap 的核心不变量（2026-10-31 替换旧的逐日 bootstrap）：
    #   * 固定种子 → 逐位可复现；
    #   * 只有一个块时，每次重采样都是原面板 → 每次重拟合+EB 的结果必须
    #     与"点估计（two_way_adjust + eb_shrink）"逐位相同；
    #   * 同一块的多次抽样不改变 n_block 的证据计数（去重逻辑）。
    S = np.array([[62.0, 70.0, 55.0, 60.0, 58.0, 66.0],
                  [60.0, 68.0, 54.0, 59.0, 57.0, 64.0],
                  [58.0, 66.0, 52.0, 57.0, 55.0, 62.0],
                  [56.0, 64.0, 50.0, 55.0, 53.0, 60.0]])
    W = np.ones_like(S)
    row_keep = np.ones(S.shape[0], dtype=bool)
    col_keep = np.ones(S.shape[1], dtype=bool)
    block_cols = [np.arange(S.shape[1])]
    kw = dict(runs=5, seed=7, max_iter=100, tol=1e-10)
    a = stats.block_bootstrap_scores(S, W, row_keep, col_keep, block_cols, **kw)
    b = stats.block_bootstrap_scores(S, W, row_keep, col_keep, block_cols, **kw)
    assert np.allclose(a, b), "固定种子必须逐位可复现"
    assert np.allclose(a, np.repeat(a[:1], 5, axis=0)), "单块时每次重采样都是原面板"
    adj = stats.two_way_adjust(S, weights=W)
    beta0 = np.where(np.isfinite(adj["col_effects"]), adj["col_effects"], 0.0)
    resid = S - adj["row_effects"][:, None] - beta0[None, :]
    rb, wb = stats.block_residuals(resid, W, np.zeros(S.shape[1], dtype=int), 1)
    present = np.isfinite(rb) & (wb > 0)
    a_shrunk, _info = stats.eb_shrink(adj["row_effects"], rb, wb, present)
    expected = adj["mu"] + a_shrunk
    assert np.allclose(a[0], expected, atol=1e-8)


def test_significance_test_can_actually_reject():
    """显著性检验必须**有可能判显著**——旧实现在数学上恒为 False。

    旧实现：配对 bootstrap 双侧 p 的离散下界是 2/(R+1)（Phipson–Smyth 的 +1
    修正），R=500 时 = 0.003992；而 Holm 在 26 家同榜下的首道阈值是
    α/m = 0.1/26 = 0.003846。**下界高于阈值** ⇒ 任何非冠军都永远判不显著，
    报告上每一行都挂着 †（"与第一名无显著差异"）。那不是保守，是静默失效：
    读者看到的是"26 家全都测不出差别"这个假事实。

    这条测试从两个方向钉住修复：
      1. 差距极大时必须能判显著（否则标记永远不出现）；
      2. 无真实差距时不许假阳性（否则标记变成噪声）。
    """
    import numpy as np

    from weather_eval.stats import _max_t_pvalues
    rng = np.random.default_rng(11)
    runs, n_models = 500, 8

    # (1) 冠军遥遥领先：每一家都必须被判显著
    macro = 50.0 + rng.normal(0, 0.5, size=(runs, n_models))
    for m in range(1, n_models):
        macro[:, m] -= 10.0 * m
    diff = np.full((runs, n_models), np.nan)
    for m in range(1, n_models):
        diff[:, m] = macro[:, 0] - macro[:, m]
    p = _max_t_pvalues(diff, 0)
    assert all(np.isfinite(p[m]) and p[m] <= 0.10 for m in range(1, n_models)), \
        f"差距 10 分以上仍判不显著，检验依然失效: {p}"

    # (2) 零假设：所有模型同分布，FWER 必须受控（不许集体假阳性）
    base = rng.normal(0, 2.0, size=(runs, 1))
    macro = 50.0 + base + rng.normal(0, 1.0, size=(runs, n_models))
    diff = np.full((runs, n_models), np.nan)
    for m in range(1, n_models):
        diff[:, m] = macro[:, 0] - macro[:, m]
    p = _max_t_pvalues(diff, 0)
    n_sig = sum(1 for m in range(1, n_models)
                if np.isfinite(p[m]) and p[m] <= 0.10)
    assert n_sig == 0, f"零假设下出现 {n_sig} 个假阳性（FWER 失控）"

def test_holm_bonferroni_step_down():
    """P1-3：Holm–Bonferroni 逐步校正（一旦不显著，此后全部不显著）。"""
    from weather_eval.stats import holm_bonferroni
    # α=0.1、4 次检验：阈值依次为 .025 / .033 / .05 / .1
    assert holm_bonferroni([0.01, 0.02, 0.04, 0.09], 0.1) == [True, True, True, True]
    assert holm_bonferroni([0.01, 0.04, 0.04, 0.09], 0.1) == [True, False, False, False]
    assert holm_bonferroni([0.9, 0.9], 0.1) == [False, False]
    assert holm_bonferroni([], 0.1) == []
    # None（样本不足无法求 p）视为不显著，并阻断其后的判定
    assert holm_bonferroni([0.001, None, 0.001], 0.1) == [True, False, True]
    # 校正必然不比未校正更宽松
    ps = [0.01, 0.04, 0.2]
    flags = holm_bonferroni(ps, 0.1)
    assert all((not f) or (p <= 0.1) for f, p in zip(flags, ps))


def test_block_length_respects_decorrelation_and_block_count():
    """P1-1：块长取误差去相关时间，但块数不足时收缩（退化比偏短更糟）。"""
    from weather_eval.stats import (resolve_block_days, MIN_BOOTSTRAP_BLOCKS,
                                    MAX_BOOTSTRAP_BLOCK_DAYS)
    # ρ=0.5 → τ=3 天；12 天只有 4 块 < 下限 6 → 收缩到 2
    assert resolve_block_days(12, None, 0.5) == 2
    # 18 天 → 6 块，够用 → 3
    assert resolve_block_days(18, None, 0.5) == 3
    # 无自相关信息（ρ 未知/为 None）→ 1 天
    assert resolve_block_days(30, None, None) == 1
    # ρ=0.9 → τ=19 → 截断到上限
    assert resolve_block_days(200, None, 0.9) == MAX_BOOTSTRAP_BLOCK_DAYS
    # 显式指定同样受块数下限约束
    assert resolve_block_days(12, 5, None) == 2
    assert resolve_block_days(0, None, None) == 1
    assert resolve_block_days(12, None, 0.5) <= 12 // MIN_BOOTSTRAP_BLOCKS + 1


def test_day_block_weights_weights_sum_to_n_days():
    """块重采样：每次重复的总权重 == 天数（与点估计同量级），块内整体抽。"""
    import numpy as np
    from weather_eval.stats import day_block_weights
    for L in (1, 2, 3):
        W = day_block_weights(50, 12, L, seed=7)
        assert W.shape == (50, 12)
        assert np.allclose(W.sum(axis=1), 12)
        # 块长 L 时，同一块内的天必然同进退（权重相等）
        for row in W:
            for s in range(0, 12, L):
                grp = row[s:min(s + L, 12)]
                assert len(set(grp.tolist())) == 1


def test_difficulty_adjusted_board_removes_coverage_bias(tmp_path, monkeypatch):
    """总榜公平性：名次由"真本事"决定，不受"这家能预报多少天"影响。

    构造三家（同样的"误差随时效增长"规律，只有起点偏差不同）：
      short 只覆盖第 1 桶（起点偏差 0.15°C）；
      mid   覆盖 1~2 桶（起点偏差 0.10°C）；
      wide  覆盖 1~5 桶，第 1 桶报得**最准**（起点偏差 0.05°C）。
    起点偏差差被刻意压小：这样"只覆盖近端"的源在旧口径下靠"白拿简单桶"胜出，
    而真本事（起点偏差）却把它排在最后——偏置与真相方向相反，测得出实现的对错。
    旧口径（各源自家桶等权平均）下 short 只吃最容易的第 1 桶 -> 名次被覆盖长度
    顶上去；难度对齐后各家都在同一批天桶上比，名次回到真本事（wide > mid > short）。
    """
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    stations = [f"s{i}" for i in range(1, 6)]
    obs = [{"time": iso(start + timedelta(hours=h)), "temp": 24.0,
            "rain": 2.0 if h % 24 < 2 else 0.0} for h in range(8 * 24)]
    for sid in stations:
        storage.save_obs(sid, obs)

    def err(h, bias0):
        # 误差 = 起点偏差 + 随时效线性增长 + 低自相关的确定性抖动
        return bias0 + 0.9 * (h / 24.0) + (((h * 7919) % 100) / 100.0 - 0.5) * 0.8

    def snap(sid, model, hours, bias0):
        times, vals, rains = [], [], []
        for h in range(1, hours + 1):
            times.append(iso(start + timedelta(hours=h)))
            vals.append(24.0 + err(h, bias0))
            rains.append(2.0 if h % 24 < 2 else 0.0)
        return {"issue_iso": iso(start), "station_id": sid, "source": "test",
                "models": [model], "grid_lat": 23.0, "grid_lon": 111.0,
                "elevation": 50, "hourly_time": times,
                "data": {model: {"temperature_2m": vals, "precipitation": rains}}}

    for sid in stations:
        storage.save_forecast_snapshot(sid, "short", snap(sid, "short", 48, 0.15))
        storage.save_forecast_snapshot(sid, "mid", snap(sid, "mid", 3 * 24, 0.10))
        storage.save_forecast_snapshot(sid, "wide", snap(sid, "wide", 6 * 24, 0.05))
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5,
           # 本用例的合成误差在 5 个站上**完全相同**（抖动只依赖 h），跨站 ρ̄≈1，
           # n_eff 校正后只剩个位数——这是 P0-4 修复的正确后果，与本用例要考察的
           # "覆盖偏差"无关，故把入围门槛降到 1（跨站校正本身由
           # tests/test_stats_core.py::test_n_eff_cross_station_correction 专门锁定）。
           "min_board_neff": 1, "min_board_neff_rain": 1, "min_board_neff_daily": 1,
           "min_board_rain_events": 1, "min_board_rain_days": 1,
           # 本用例考察难度对齐本身：短覆盖源只有 1~5 个天桶，格子数门由专门用例锁定；
           # 第二层综合分缩放会让高分撞顶、把排序压平，故这里用恒等缩放
           "min_board_cells": 0, "score_composite_gain": 1.0,
           "bootstrap_runs": 30, "sensitivity_runs": 30, **GATE_OFF}
    end = start + timedelta(hours=7 * 24)
    data = build_report(stations, ["short", "mid", "wide"], cfg, start, end, "2026-08")
    board = data["leaderboards"]["all"]
    by_model = {r["model"]: r for r in board}
    assert by_model["short"]["qualified"] and by_model["wide"]["qualified"]
    # 覆盖：wide 最远、short 最近（这是要被消掉的混淆变量）
    assert by_model["wide"]["n_buckets"] > by_model["mid"]["n_buckets"] > by_model["short"]["n_buckets"]
    # 名次由真本事决定：起点偏差最小的 wide 第一，其次 mid，short 垫底
    assert [r["model"] for r in board] == ["wide", "mid", "short"]
    # 旧口径（各源自家桶等权平均）会把只覆盖最容易一档的 short 顶到前面——偏置的实证
    raw = {}
    for m in ("short", "mid", "wide"):
        vals = [overall_score(data["temp_hourly"][m].get(f"{b}d") or {},
                              data["precip_score_daily"][m].get(f"{b}d") or {})
                for b in range(1, 17)]
        vals = [v for v in vals if v is not None]
        raw[m] = sum(vals) / len(vals)
    assert raw["short"] > raw["wide"]
    # 设计信息随报告披露（各天桶难度、参与家数），供读者核对。三张榜各一份 window：
    # 单轨榜是 16 个天桶；总榜的列是 (天桶 × 分辨率) 的笛卡尔积，故 32 个。
    dw = data["meta"]["difficulty_window"]
    for name in ("all", "hourly", "daily"):
        assert dw[name]["buckets"] and dw[name]["coverage"], name
    # 分块模型：列 = (块 × 天桶)，窗口 7 天 → 2 个块，故每轨 32 列、总榜 64 列
    assert len(dw["hourly"]["difficulty"]) == 32 and len(dw["daily"]["difficulty"]) == 32
    assert len(dw["all"]["difficulty"]) == 64
    # 总榜的列标签要能读出是哪个分辨率的哪一档
    assert any(k.startswith("hourly:1d@") for k in dw["all"]["difficulty"])
    assert any(k.startswith("daily:1d@") for k in dw["all"]["difficulty"])


def test_snapshot_quality_and_model_status_disclosed(tmp_path, monkeypatch):
    """P2-1/P2-2/P2-3：起报轮次、残缺快照、零数据状态进报告。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    obs = [{"time": iso(start + timedelta(hours=h)), "temp": 20.0,
            "rain": 0.0} for h in range(96)]
    storage.save_obs("s1", obs)
    # full：3 个起报轮次，序列长度一致；trunc：第 3 份只有 12 小时
    for k in range(3):
        hours = 48 if k < 2 else 12
        times = [iso(start + timedelta(days=k, hours=h)) for h in range(hours)]
        storage.save_forecast_snapshot("s1", "full", {
            "issue_iso": iso(start + timedelta(days=k)), "station_id": "s1",
            "source": "test", "models": ["full"], "grid_lat": 23.0, "grid_lon": 111.0,
            "elevation": 50, "hourly_time": times,
            "data": {"full": {"temperature_2m": [20.0] * hours,
                              "precipitation": [0.0] * hours}}})
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 1}
    data = build_report(["s1"], ["full", "ghost"], cfg, start,
                        start + timedelta(hours=71), "2026-08")
    assert data["meta"]["model_status"]["full"] == "ok"
    assert data["meta"]["model_status"]["ghost"] == "no_data"
    q = data["meta"]["snapshot_quality"]["full"]
    assert q["snapshots"] == 3 and q["truncated"] == 1 and q["median_len"] == 48
    row = next(r for r in data["leaderboards"]["all"] if r["model"] == "full")
    assert row["n_issues"] == 3      # 起报轮次数（不是覆盖天数）


# --------------------------------------------------------------- 综合天榜（all:Nd）
def test_combined_day_board_merges_tracks_and_gates_on_missing():
    """综合天榜：两轨各半合成、缺一即缺、None 沉底、诊断列同一条纪律。"""
    temp_full = {"acc2": 80.0, "rmse": 1.0, "r": 0.9, "acc1": 60.0, "mae": 0.8,
                 "mbe": 0.1, "slope": 1.0, "n": 10}
    precip_full = {"ets": 0.3, "ts": 0.4, "pod": 50.0, "far": 20.0,
                   "bias": 1.1, "n": 8}
    daily_temp_full = {"max": dict(temp_full), "min": dict(temp_full)}
    src = {
        "hourly": {"temp": {"a": {"1d": dict(temp_full)}, "b": {"1d": dict(temp_full)}},
                   "precip": {"a": {"1d": dict(precip_full)},
                              "b": {"1d": dict(precip_full)}}},
        "daily": {"temp": {"a": {"1d": daily_temp_full}, "b": {}},
                  "precip": {"a": {"1d": dict(precip_full)},
                             "b": {"1d": dict(precip_full)}}},
    }
    boards = _combined_day_boards(["a", "b"], src, 1)
    assert set(boards) == {"all:1d"}
    rows = {r["model"]: r for r in boards["all:1d"]}
    comp_h, ts_h, ps_h = track_cells("hourly", temp_full, precip_full)
    comp_d, ts_d, ps_d = track_cells("daily", daily_temp_full, precip_full)
    # a 两轨齐备：综合分 = 两轨格子综合分各半；温度分/降水分各自两轨各半，
    # 且 mean(温度分, 降水分) == 综合分（分解自洽）
    assert rows["a"]["score"] == round((comp_h + comp_d) / 2, 2)
    assert rows["a"]["temp_score"] == round((ts_h + ts_d) / 2, 2)
    assert rows["a"]["precip_score"] == round((ps_h + ps_d) / 2, 2)
    assert rows["a"]["score"] == _mean_or_none(
        [rows["a"]["temp_score"], rows["a"]["precip_score"]])
    assert rows["a"]["qualified"] is True
    # 诊断列两轨各半（acc2：逐小时与日最高/最低两量均值一致 → 80）
    assert rows["a"]["acc2"] == 80.0 and rows["a"]["ts"] == 0.4
    assert rows["a"]["n"] == 10 and rows["a"]["n_precip"] == 8
    # b 缺日轨温度：综合分为 None（缺一即缺，绝不用单轨分充数）、温度维两半缺一
    # 亦为 None；但降水维两轨齐备，其诊断列照常给出——诊断列按"该维度两轨是否
    # 齐备"独立判定，综合分则要求两轨格子整体齐备，两者不互相迁就
    assert rows["b"]["score"] is None and rows["b"]["qualified"] is False
    assert rows["b"]["temp_score"] is None
    assert rows["b"]["precip_score"] == precip_score(precip_full)
    assert rows["b"]["acc2"] is None and rows["b"]["ets"] == 0.3
    # None 沉底：两轨齐备者排在前面
    assert [r["model"] for r in boards["all:1d"]] == ["a", "b"]


def test_collect_daily_offset_capped_at_eval_range(tmp_path, monkeypatch):
    """评测范围锁定（需求 2）：日产品铺到 90 天也只评 offset 1..16。

    观测刻意覆盖到 offset 17，排除"因无观测被跳过"的混淆——超出 16 天的日子
    是被 offset 过滤器拒掉的，不是被数据缺失拒掉的。
    """
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 9, 1, 0, 0)
    n_days = 18                      # 观测覆盖 offset 0..17
    obs = [{"time": iso(start + timedelta(days=d, hours=h)),
            "temp": 20.0 + (h % 3), "rain": 1.0 if h == 12 else 0.0}
           for d in range(n_days) for h in range(24)]
    obs_map = {r["time"]: r for r in obs}
    model = "geovis_like"
    # 日产品铺 90 天（offset 0..89），远超评测范围
    daily_days = 90
    snap = {
        "issue_iso": iso(start), "station_id": "s1", "source": "test",
        "models": [model], "grid_lat": 23.0, "grid_lon": 111.0, "elevation": 50,
        "hourly_time": [],
        "data": {model: {"temperature_2m": [], "precipitation": []}},
        "daily_time": [str((start + timedelta(days=off)).date())
                       for off in range(daily_days)],
        "daily": {model: {"temp_max": [22.0] * daily_days,
                          "temp_min": [18.0] * daily_days,
                          "precipitation": [1.0] * daily_days}},
    }
    hourly, daily = collect(["s1"], [model], start,
                            start + timedelta(days=n_days - 1, hours=23),
                            16, 16, 20, True,
                            obs_maps={"s1": obs_map},
                            snapshots={("s1", model): [snap]})
    assert hourly == []
    offs = {r["offset"] for r in daily}
    assert offs == set(range(1, 17)), offs     # 1..16，含 16 不含 17
    # offset 17 的日产品与观测都在，但被评测范围拒之门外
    assert all(r["temp_src"] == "daily" for r in daily)


# ------------------------------------------------------------------ 模型 id 沿袭
def _lineage_scenario(tmp_path, monkeypatch, n_days: int = 6):
    """沿袭归并的最小场景：旧 id 目录里 5 个起报的存档（物理键 = 旧 id），
    观测与预报值恒定可核对。返回 (start, end, legacy_id, native_id)。"""
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    legacy, native = "dwd_icon_global", "dwd_icon_global_native"
    start = datetime(2026, 8, 1, 0, 0)
    obs = [{"time": iso(start + timedelta(hours=h)), "temp": 24.0, "rain": 0.0}
           for h in range(n_days * 24)]
    storage.save_obs("s1", obs)
    for issue_d in range(n_days - 1):
        issue = start + timedelta(days=issue_d)
        times = [iso(issue + timedelta(hours=h)) for h in range(1, 49)]
        storage.save_forecast_snapshot("s1", legacy, {
            "issue_iso": iso(issue), "station_id": "s1", "source": "open-meteo",
            "models": [legacy], "grid_lat": 23.0, "grid_lon": 111.0,
            "elevation": 50, "hourly_time": times,
            "data": {legacy: {"temperature_2m": [24.5] * 48,
                              "precipitation": [0.0] * 48}}})
    return start, start + timedelta(hours=n_days * 24 - 1), legacy, native


def test_lineage_records_attributed_to_successor(tmp_path, monkeypatch):
    """记录归属：旧 id 目录归并进来的存档，两条轨道的记录都记在接替 id 名下。

    物理数据键不改（哈希链锚定），系列身份以接替 id 计——这是"同一产品换
    服务 id 不构成新系列"在评估层的落点。"""
    start, end, legacy, native = _lineage_scenario(tmp_path, monkeypatch)
    hourly, daily = collect(["s1"], [native], start, end, 16, 16, 20, True)
    assert hourly, "归并后的历史存档必须产生样本"
    assert {r["model"] for r in hourly} == {native}, \
        "逐小时记录必须归属接替 id，旧 id 不得再作为独立系列出现"
    assert {r["model"] for r in daily} == {native}, "按天轨道同口径归属"


def test_lineage_successor_inherits_full_history_on_board(tmp_path, monkeypatch):
    """榜单上接替 id 直接继承旧 id 的全部历史样本，绝不重开零样本系列；
    旧 id + 接替 id 并存（旧配置残留）时折叠去重，同一样本绝不入样两次。"""
    start, end, legacy, native = _lineage_scenario(tmp_path, monkeypatch)
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 5}
    data = build_report(["s1"], [native], cfg, start, end, "2026-08")
    rows = {r["model"]: r for r in data["leaderboards"]["all:1d"]}
    assert set(rows) == {native}, "旧 id 不得作为独立系列出现在榜单上"
    assert (rows[native]["n"] or 0) > 0, "接替 id 必须带着归并的历史样本进榜"

    both = build_report(["s1"], [legacy, native], cfg, start, end, "2026-08")
    rows_both = {r["model"]: r for r in both["leaderboards"]["all:1d"]}
    assert set(rows_both) == {native}, "旧 id 折叠后不得多出一行"
    assert rows_both[native]["n"] == rows[native]["n"], \
        "折叠去重失败：同一样本被两条 id 各计了一次"


def test_combined_day_boards_use_daily_track_weight():
    """综合天榜按小时:日 = 1:daily_track_weight 合成（2026-10-25 复核 P1）。

    两轨分数不同时，top 行的综合分必须是加权均值而不是各半均值；
    daily_track_weight=1.0 时退回旧口径（各半），作为对照。
    """
    t_h = {"acc2": 90.0, "acc1": 70.0, "rmse": 1.0, "mae": 0.8,
           "r": 0.9, "mbe": 0.2, "slope": 1.0, "mbe_bdisp": 0.1}
    t_d = {"max": {"acc2": 50.0, "acc1": 30.0, "rmse": 3.0, "mae": 2.5,
                   "r": 0.5, "mbe": 0.8, "slope": 1.2, "mbe_bdisp": 0.6},
           "min": {"acc2": 50.0, "acc1": 30.0, "rmse": 3.0, "mae": 2.5,
                   "r": 0.5, "mbe": 0.8, "slope": 1.2, "mbe_bdisp": 0.6}}
    p = {"ets": 0.2, "pod": 50.0, "far": 30.0, "bias": 1.0,
         "amt_mae": 0.6, "grade_ets": 0.1}
    src = {"hourly": {"temp": {"m": {"1d": t_h}},
                      "precip": {"m": {"1d": p}}},
           "daily": {"temp": {"m": {"1d": t_d}},
                     "precip": {"m": {"1d": p}}}}
    h = _mean_or_none([temp_score(t_h), precip_score(p)])
    d = _mean_or_none([daily_temp_score(t_d), precip_score(p)])
    assert h is not None and d is not None and h != d
    row = _combined_day_boards(["m"], src, 1, daily_track_weight=0.5)["all:1d"][0]
    assert row["score"] == display_composite_score(_track_mean(h, d, 0.5))
    old = _combined_day_boards(["m"], src, 1, daily_track_weight=1.0)["all:1d"][0]
    assert old["score"] == display_composite_score(_mean_or_none([h, d]))
    assert row["score"] != old["score"]       # 2:1 与 1:1 必须给出不同数字


def test_min_board_cells_gate_excludes_thin_sources(tmp_path, monkeypatch):
    """分块模型的有效块格子门：7 天样本 + 只有 1~2 个时效的源不配正式分。

    构造 thin/mid/wide 三家，都是 7 天起报，但每次起报的时效分别是 24h / 48h /
    168h——thin 在每个块里只有 1 个综合分格子，mid 2 个，wide 7 个。前两家
    不满足"有效块内 ≥3 格"，综合分判 None、不参与名次；wide 正常出分。
    """
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 3, 0, 0)      # 周一
    obs = [{"time": iso(start + timedelta(hours=h)), "temp": 24.0,
            "rain": 2.0 if h % 24 < 2 else 0.0} for h in range(9 * 24)]
    storage.save_obs("s1", obs)

    def snap(model, issue_day, horizon_h, bias):
        issue = start + timedelta(days=issue_day)
        times = [iso(issue + timedelta(hours=h)) for h in range(1, horizon_h + 1)]
        return {"issue_iso": iso(issue), "station_id": "s1", "source": "test",
                "models": [model], "grid_lat": 23.0, "grid_lon": 111.0,
                "elevation": 50, "hourly_time": times,
                "data": {model: {
                    "temperature_2m": [24.0 + bias + 0.1 * (h / 24.0)
                                       for h in range(1, horizon_h + 1)],
                    "precipitation": [2.0 if h % 24 < 2 else 0.0
                                      for h in range(1, horizon_h + 1)]}}}

    for model, horizon, bias in (("thin", 24, 0.0), ("mid", 48, 0.2),
                                 ("wide", 168, 0.4)):
        for day in range(7):
            storage.save_forecast_snapshot("s1", model, snap(model, day, horizon, bias))

    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 16, "daily_max_offset_days": 16, "min_sample": 1,
           "min_cell_neff": 1, "min_board_cells": 3,
           "board_cell_weighting": "equal",
           "bootstrap_runs": 10, "sensitivity_runs": 10,
           "board_block_min_cells": 3,
           # 本条只考察"每块格子数"这一道门：降水事件门降到 1，避免它先拦截
           "board_block_min_rain_events": 1, "board_block_min_rain_days": 1}
    data = build_report(["s1"], ["thin", "mid", "wide"], cfg, start,
                        start + timedelta(days=8), "2026-08")
    rows = {r["model"]: r for r in data["leaderboards"]["all"]}
    for m in ("thin", "mid"):
        assert rows[m]["score"] is None
        assert rows[m]["qualified"] is False
        assert rows[m]["cells_short"] is True
        assert "入设计格子不足" in (rows[m]["evidence_note"] or "")
    assert rows["wide"]["qualified"] is True
    # 门槛数的是"有效块内的综合分格子"（这里是 7 个时效），不是入设计后的
    # 列数——后者会被其他源没有的长时效列按 min_col 门槛剔掉（本夹具只剩 2）。
    assert rows["wide"]["gate_best_cells"] >= 3
    assert rows["wide"]["n_cells_hourly_design"] >= 2
    # 单轨榜同一条门：thin 在小时轨也只有 1 个格子
    hrows = {r["model"]: r for r in data["leaderboards"]["hourly"]}
    assert hrows["thin"]["score"] is None
    assert hrows["thin"]["qualified"] is False
    assert "入设计格子不足" in (hrows["thin"]["evidence_note"] or "")
    assert hrows["wide"]["qualified"] is True


def test_timeseries_uses_only_forecasts_issued_before_valid_time():
    """§05 叠图只能画"当时已经发布"的预报（封存纪律在图表层同样成立）。

    旧实现按快照发布时间升序覆盖同一时刻，却不检查"起报是否晚于该时刻"：
    一个 10-14 20:00 的轮次会把 10-13 20:00 的回算值画成预报。这里用两份快照
    锁死门槛——晚发布的那份只能覆盖严格晚于其起报时刻的点。
    """
    from weather_eval.evaluate import _build_timeseries
    from weather_eval.timeutil import parse_iso

    obs_times = ["2026-08-01T01:00", "2026-08-01T02:00", "2026-08-01T03:00"]
    obs_map = {t: {"temp": 20.0, "rain": 0.0} for t in obs_times}
    times = ["2026-08-01T00:00"] + obs_times

    def snap(issue: str, base: float) -> dict:
        return {"issue_iso": issue, "hourly_time": times,
                "data": {"m": {"temperature_2m": [base + i for i in range(4)],
                               "precipitation": [0.0] * 4}}}

    out = _build_timeseries(
        ["s1"], ["m"], parse_iso("2026-08-01T00:00"), parse_iso("2026-08-01T03:00"),
        obs_maps={"s1": obs_map},
        snapshots={("s1", "m"): [snap("2026-08-01T00:00", 10.0),
                                 snap("2026-08-01T02:00", 90.0)]})
    temps = [p["temp"] for p in out["s1"]["models"]["m"]]
    # 01:00 / 02:00：晚发布的快照起报时刻 >= 有效时刻，不得覆盖（取早报的 11/12）；
    # 03:00：02:00 的起报早于有效时刻，按"后发布覆盖"取 93。
    assert temps == [11.0, 12.0, 93.0]



def test_board_composite_is_dimension_mean_by_construction(tmp_path, monkeypatch):
    """总榜每行必须满足 `score = (temp_score + precip_score) / 2`。

    这是页面三列的**可复算契约**：旧实现把 composite 与 temp/precip 当三列各自
    做双向拟合 + 经验贝叶斯收缩，每列有自己的 μ/α/β，于是三列不是同一个估计量。
    实测小时榜平均差 −5.9 分、最大 11.2 分——读者按"温度/降水各半"永远算不出
    综合分。修法是综合分由两维对齐分按定义合成（不是再拟合一列）；本测试在
    原始分上验证恒等式成立（展示层在 0 处截断后不可反演，故必须用原始分）。
    """
    from weather_eval import evaluate as ev
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    start = datetime(2026, 8, 1, 0, 0)
    end = datetime(2026, 8, 30, 23, 0)
    obs = [{"time": iso(start + timedelta(hours=h)), "temp": 20.0 + (h % 5),
            "rain": 1.0 if h % 12 == 0 else 0.0} for h in range(30 * 24)]
    storage.save_obs("s1", obs)
    for sid in ("a", "b", "c"):
        for day in range(0, 10):
            issue = start + timedelta(days=day)
            times = [iso(issue + timedelta(hours=hh)) for hh in range(24 * 8)]
            bias = {"a": 0.2, "b": 1.0, "c": 2.0}[sid]
            storage.save_forecast_snapshot("s1", sid, {
                "issue_iso": iso(issue), "station_id": "s1", "source": "test",
                "models": [sid], "hourly_time": times,
                "data": {sid: {
                    "temperature_2m": [20.0 + (hh % 5) + bias for hh in range(24 * 8)],
                    "precipitation": [1.0 if hh % 12 == 0 else 0.0 for hh in range(24 * 8)],
                }}})
    cfg = {"temp_accuracy_limits": [1, 2], "rain_threshold_mm": 0.1,
           "hourly_lead_days": 8, "daily_max_offset_days": 8, "min_sample": 3,
           "bootstrap_runs": 20, "sensitivity_runs": 20,
           "board_min_qualified_days": 1, "board_block_min_days": 1,
           "board_block_min_rain_events": 1, "board_block_min_rain_days": 1,
           "board_block_min_cells": 1, "min_cell_neff": 0,
           "board_min_col_frac": 0.0}
    ev.apply_score_index_gain(1.0, 50.0)
    ev.apply_composite_gain(1.0, 50.0)
    try:
        data = ev.build_report(["s1"], ["a", "b", "c"], cfg, start, end, "2026-08")
    finally:
        ev.apply_score_index_gain(None, 50.0)
        ev.apply_composite_gain(None, 50.0)
    checked = 0
    for board in ("hourly", "daily", "all"):
        for row in data["leaderboards"][board]:
            if row.get("score") is None:
                continue
            checked += 1
            # skill-v11：缺一维时该维发布 None（缺报按 0 效用计入综合分），
            # 此时恒等式退化为 score = α×另一维；两维都有值时仍是平均值。
            if row["temp_score"] is None or row["precip_score"] is None:
                only = row["temp_score"] if row["temp_score"] is not None \
                    else row["precip_score"]
                assert row["score"] == pytest.approx(0.5 * only, abs=0.02), (
                    board, row["model"], row["score"], only)
                continue
            # 展示层在 [0,100] 截断；只在三元组都未被截断时比较原始恒等式
            vals = (row["score"], row["temp_score"], row["precip_score"])
            if any(v <= 0.0 or v >= 100.0 for v in vals):
                continue
            assert abs(row["score"] - (row["temp_score"] + row["precip_score"]) / 2) <= 0.011, (
                board, row["model"], row["score"], row["temp_score"], row["precip_score"])
    assert checked > 0, "夹具没有产出任何可复算的行"


def test_daily_fallback_respects_freeze_window(tmp_path, monkeypatch):
    """日产品补位不得绕过"封存时点"门槛。

    快照在 T 日之后抓取、但 daily 块回填了 T 日之前（或当天已开始）的日预报时，
    这些"日预报"是事后才取回的，可能含实况。逐小时路径早已按 fetched_at 排除；
    日产品补位此前漏掉同一门槛，两条轨道因此不是同一批样本。
    """
    monkeypatch.setenv("WEATHER_EVAL_DATA_ROOT", str(tmp_path))
    # 抓取时刻固定为 08-23 06:00；08-22 的日产品是"抓取前已开始"的，必须排除
    monkeypatch.setenv("WEATHER_EVAL_FETCHED_AT", "2026-08-23T06:00:00")
    start = datetime(2026, 8, 21, 0, 0)
    obs = [{"time": iso(start + timedelta(hours=h)), "temp": 20.0,
            "rain": 0.0} for h in range(96)]
    storage.save_obs("s1", obs)
    snap = {
        "issue_iso": iso(start), "station_id": "s1", "source": "test",
        "models": ["m"], "hourly_time": [],
        "data": {"m": {"temperature_2m": [], "precipitation": []}},
        "daily_time": ["2026-08-21", "2026-08-22", "2026-08-23", "2026-08-24"],
        "daily": {"m": {"temp_max": [25.0] * 4, "temp_min": [15.0] * 4,
                        "precipitation": [0.0] * 4}},
    }
    storage.save_forecast_snapshot("s1", "m", snap)
    from weather_eval.evaluate import collect, clear_preload_cache
    clear_preload_cache()
    _hourly, daily = collect(["s1"], ["m"], start,
                             start + timedelta(hours=95), 16, 16, 20)
    by_day = {r["valid_day"]: r for r in daily}
    # 08-21/08-22 的日产品在抓取前已开始 → 不得提供预报值；08-23 00:00 也早于
    # 06:00 → 同样不可用；只有 08-24（抓取之后才开始）允许作为日产品。
    # 记录本身可以存在（观测侧仍有数据），但预报侧必须为空。
    for day in ("2026-08-21", "2026-08-22", "2026-08-23"):
        r = by_day.get(day)
        assert r is None or (r["temp_max_fcst"] is None
                             and r["temp_min_fcst"] is None
                             and r["rain_fcst"] is None), day
    assert by_day["2026-08-24"]["temp_max_fcst"] == 25.0
    assert by_day["2026-08-24"]["temp_src"] == "daily"
