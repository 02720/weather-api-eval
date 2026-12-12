"""SCORING.md 与生产权重表的契约测试（发现 9：单一事实源）。

文档、配置、代码、页面、测试必须描述同一套口径。这里只锁最容易腐烂的一处：
SCORING.md 的权重表逐项等于 `TEMP_SKILL_PARTS` / `PRECIP_SKILL_PARTS`。
"""
from __future__ import annotations

import re
from pathlib import Path

from weather_eval import evaluate as ev
from weather_eval.config import DEFAULT_EVAL, load_config

ROOT = Path(__file__).resolve().parents[1]
SCORING = ROOT / "SCORING.md"


def _section(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i:j]


def _weight_table(section: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in section.splitlines():
        m = re.match(r"^\|\s*([a-z0-9_]+)\s*\|\s*([0-9.]+)\s*\|", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def test_scoring_doc_matches_production_skill_parts():
    text = SCORING.read_text(encoding="utf-8")
    temp = _weight_table(_section(text, "## 2. 温度维", "## 3. 降水维"))
    precip = _weight_table(_section(text, "## 3. 降水维", "## 4. 参照"))
    assert temp == {k: float(w) for k, w, *_ in ev.TEMP_SKILL_PARTS}
    assert precip == {k: float(w) for k, w, *_ in ev.PRECIP_SKILL_PARTS}


def test_scoring_doc_states_current_alpha_and_reference_mode():
    text = SCORING.read_text(encoding="utf-8")
    assert "α = 0.5" in text or "alpha=0.5" in text
    assert "score_ref_mode: fixed" in text
    assert "score_ref_mode: issue_trailing" in text
    cfg = load_config(None)
    assert float(cfg.eval["score_composite_alpha"]) == 0.5
    assert str(cfg.eval["score_ref_mode"]) == "issue_trailing"


def test_scoring_doc_states_current_production_scheme():
    """生产口径必须是 skill-v13（单榜实力分 Q）；v12 及更早只作历史回放。"""
    text = SCORING.read_text(encoding="utf-8")
    cfg = load_config(None)
    assert str(cfg.eval["score_scheme"]) == "skill-v13"
    assert str(DEFAULT_EVAL["score_scheme"]) == "skill-v13"
    # 文档必须声明当期口径，并给出它自己的锚点语义
    assert "skill-v13" in text
    assert "打平免费参照" in text or "打平**参照链**" in text
    assert "SS_i = 1 − clip" in text or "SS_i = 1 − ℓ_i / ℓ_ref,i" in text
    # 历史口径定义保留、但不是生产口径（文档顶部只能有一句生产声明）
    assert "skill-v12" in text and "AFS" in text
    assert "skill-v11" in text and "CFU" in text
    assert "skill-v10" in text and "PQS" in text
    assert "skill-v9" in text and "proper" in text
    assert "生产口径：`score_scheme=skill-v11`" not in text
    assert "生产口径：`score_scheme=skill-v10`" not in text
    assert "生产口径：`score_scheme=skill-v9`" not in text
    # 页面必须认识 v13：否则分数换了、说明仍是旧口径
    template = (ROOT / "src" / "weather_eval" / "report" / "templates"
                / "report.html.j2").read_text(encoding="utf-8")
    assert "v13_family" in template
    # 内核必须存在且导出当期参数
    from weather_eval.score_v13 import V13Config
    assert V13Config().alpha == 0.5


def test_deprecated_params_are_declared_not_active_knobs():
    cfg = load_config(None)
    declared = set(cfg.eval.get("deprecated_in_skill_v5") or [])
    assert {"score_skill_k", "score_index_gain", "score_composite_gain",
            "score_penalty_lambda_temp", "score_penalty_lambda_precip",
            "score_slopes"} <= declared
    # 退役参数仍在 DEFAULT_EVAL/配置里供归档回放，但 skill-v5 生产路径不读
    # 其中任何一项（grep 级断言由源码导出的口径测试覆盖；这里锁清单本身）。
    assert isinstance(DEFAULT_EVAL["score_skill_k"], float)
    assert isinstance(cfg.eval["score_skill_k"], float)


def test_v5_copy_and_dead_params_are_cleaned():
    """A7/C1：页面模板与单一事实源不得残留旧机制文案/死参数。"""
    template = (ROOT / "src" / "weather_eval" / "report" / "templates"
                / "report.html.j2").read_text(encoding="utf-8")
    scoring = SCORING.read_text(encoding="utf-8")
    assert "±10≈1 个桶内标准差" not in template
    # skill-v6：雨量技能已从"全样本相对 MAE"换成"湿域对数比"，
    # 模板必须跟着换——留着旧文案等于在页面上声明一个已经不存在的口径。
    assert "全样本相对雨量技能" not in template
    assert "湿域" in template and "q_ref" in template
    assert "判别/分档族 60%" in template
    assert "r_anom 权重已按其实测方差兑现降到 7%" not in template
    assert "s(a_ref)=0 / s(1)=1 / s(0)=−1" not in scoring
    # 死参数已从配置与评分指纹中彻底删除
    cfg = load_config(None)
    assert "score_ref_shrink_n" not in cfg.eval
    assert "score_ref_shrink_n" not in (ROOT / "src" / "weather_eval"
                                        / "evaluate.py").read_text(encoding="utf-8")
