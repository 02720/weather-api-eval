"""降水分"最小存活权重"证据门槛（score_review_proposal §2 P8，2026-10-18 修）。

P8 的全部要点是**区分两种缺失**：

* "这项指标对该源/该桶不存在" —— 缺项按剩余权重归一（旧口径，保留正确）；
* "该桶根本**没有可评降水事件**" —— 7 项入分指标里 ets/pod/far/bias/grade_ets
  共 0.775 权重需要真实降水事件才存在，amt_mae/amt_bias 只需要 Σ实况雨量 > 0。
  一个整桶只有不达标小雨的格会退化成只剩 0.225 权重的雨量两项，旧口径把它们
  抬成 100% 话语权 → 降水分 100 分，把分时效榜第 1/2 名制造了出来。
  新口径：整维存活（换算后有效）子分权重低于名义总权重 × 门槛时判缺测。

三条入口必须**同一把尺**：点估计 `evaluate.precip_score`、bootstrap
`stats._score_from_parts`（同一门槛值）与 `stats._rain_scores_from_aggregate`
（读模块级门槛全局，即 build_report 装载 config 值的那条路）。

测试纪律：`_stats.PRECIP_MIN_WEIGHT_FRAC` 是模块级可装载量，与 SCORE_SLOPES /
SCORE_INDEX_GAIN 的既有测试同套自我复位模式——改变它之后 finally/夹具复位，
绝不跨用例泄漏（否则同进程后续每个用例都在另一把门槛上跑）；单测同时把
技能指数缩放钉回恒等（同 test_evaluate 的 _index_gain_identity），断言原始尺。
"""
from __future__ import annotations

import numpy as np
import pytest

from weather_eval import evaluate as ev
from weather_eval import stats as st
from weather_eval.evaluate import (
    DEFAULT_PRECIP_MIN_WEIGHT,
    PRECIP_SCORE_PARTS,
    _weighted_score,
    apply_precip_min_weight,
    precip_score,
    temp_score,
)
from weather_eval.config import DEFAULT_EVAL


@pytest.fixture(autouse=True)
def _identity_gain_and_default_gate():
    """单测看**原始度量尺 + config 缺省门槛**：缩放钉恒等，门槛复位缺省。"""
    ev.apply_score_index_gain(1.0, 50.0)
    yield
    ev.apply_score_index_gain(1.0, 50.0)
    ev.apply_precip_min_weight(None)      # None = 回到代码内缺省


def _set_gate(frac) -> None:
    """经生产装载入口改门槛（而非直接写全局——顺带测 apply 通路）。"""
    apply_precip_min_weight(frac)


def _weighted_raw(parts, metrics) -> float | None:
    """未缩放的子分加权均值复算，供断言对照（不是生产路径）。"""
    num = den = 0.0
    for key, w, _lb, _mp, fn in parts:
        v = metrics.get(key)
        if v is None:
            continue
        c = ev._clamp100(fn(v))
        if c is None:
            continue
        num += w * c
        den += w
    return (num / den) if den else None


# 只剩雨量两维的格：P8 的触发形态（整桶没有可评降水事件 → 事件五项全缺席）
AMT_ONLY = {"amt_mae": 0.5, "amt_bias": 1.0}
# 全量在位的格
FULL = {"ets": 0.2, "pod": 50.0, "far": 30.0, "bias": 1.0, "grade_ets": 0.1,
        "amt_mae": 0.6, "amt_bias": 1.05}
def test_threshold_boundary_is_strictly_less_than():
    """存活权重**恰好**达门槛仍有效（< 门槛才判缺测），门槛显式可配。"""
    # 借降水换算函数造一张名义权重 1.0 的小表，便于精确踩边界
    parts = (("ets", 0.6, "边界表·a", "", PRECIP_SCORE_PARTS[0][4]),
             ("amt_mae", 0.4, "边界表·b", "", PRECIP_SCORE_PARTS[3][4]))
    m = {"ets": 0.2}
    # _weighted_score 的门槛是显式参数（None = 不设门槛，温度维语义）；
    # precip_score 才负责把 stats 全局（config 装载值）塞进来。
    assert _weighted_score(parts, m) is not None            # None = 无门槛
    assert _weighted_score(parts, m, min_weight_frac=0.6) is not None   # 0.6 == 门槛
    assert _weighted_score(parts, m, min_weight_frac=0.61) is None      # 0.6 < 门槛
    # 全量在位恒有效，哪怕门槛压到接近 1
    assert _weighted_score(parts, {"ets": 0.2, "amt_mae": 0.5},
                           min_weight_frac=0.99) is not None
    assert _weighted_score(parts, {}, min_weight_frac=0.99) is None
    # 门槛关闭 = 旧口径逐位复现（对照通道；全缺仍 None）
    assert _weighted_score(parts, m, min_weight_frac=0.0) == round(0.2 * 120.368, 2)
    assert _weighted_score(parts, {}, min_weight_frac=0.0) is None


def test_config_knob_is_registered_not_call_site_only():
    """门槛建在 config（DEFAULT_EVAL + stations.yaml eval 段），不在调用点散落。"""
    from weather_eval.config import load_config
    cfg = load_config(None)                    # 读仓库的 config/stations.yaml
    assert "precip_min_surviving_weight" in DEFAULT_EVAL
    assert "precip_min_surviving_weight" in cfg.eval
    assert abs(cfg.eval["precip_min_surviving_weight"] - 0.5) < 1e-12
    # 装载入口拒绝越界值
    with pytest.raises(ValueError):
        apply_precip_min_weight(1.5)
def _synthetic_aggregate(amt_only: bool) -> np.ndarray:
    """(m, b, s, 13) 一格聚合计数：1 模型 × 1 桶 × 1 站。

    13 列 = h, fa, mi, c, Σo, Σf, Σ|f−o|, …（后 6 列为分级计数，置 0）。
    n = c = 10（正确否定，样本量过 min_sample）。
    amt_only=False 模拟"干桶只有 ets+far 在位"（事件缺失的一种真实形态）；
    amt_only=True 再给 Σo/Σf/Σ|f−o| 充上证据 → 模拟 P8 的
    "只剩雨量两维"退化格。
    """
    A = np.zeros((1, 1, 1, 13))
    A[0, 0, 0, 3] = 10.0                       # correct_negatives = 10
    if amt_only:
        A[0, 0, 0, 4] = 5.0                    # Σ实况
        A[0, 0, 0, 5] = 1.0                    # Σ预报
        A[0, 0, 0, 6] = 4.0                    # Σ|预报−实况|
    return A
