"""评分口径单一事实源（SCORING.md ↔ V16Config ↔ DEFAULT_EVAL ↔ stations.yaml）对拍测试。

历史版本曾有同名测试文件，后被删除而文档仍在引用——本文件重建并锁定**当前生产口径
skill-v16** 的参数四方一致，杜绝 v15 曾出现的“文档写固定考卷填 50、代码却按实际覆盖平均”
式漂移。历史口径（skill-v15 等）的内部逻辑测试见 `test_skill_v15.py` 等回放测试。
"""
from __future__ import annotations

import re
from dataclasses import fields
from pathlib import Path

from weather_eval.config import DEFAULT_EVAL, load_config
from weather_eval.evaluate import KNOWN_SCHEMES, is_v16_family
from weather_eval.score_v16 import V16Config

ROOT = Path(__file__).resolve().parents[1]

# 参数表里的 config 键（或特殊键名）→ V16Config 字段名；与 SCORING.md §21 参数表逐行对应。
PARAM_KEY_TO_FIELD = {
    "score_composite_alpha": "alpha",
    "score_v16_beta_occ": "beta_occ",
    "daily_track_weight": "daily_track_weight",
    "score_v16_main_leads": "main_leads",
    "score_v16_lead_half_life_days": "lead_half_life_days",
    "score_v16_hourly_radius": "hourly_radius",
    "score_v16_tanh_scale": "tanh_scale",
    "score_v16_temp_u1_weight": "temp_u1_weight",
    "score_v16_evidence_ref_events": "evidence_ref_events",
    "score_v16_min_thr_events": "min_thr_events",
    "score_v16_min_pool_samples": "min_pool_samples",
    "score_v16_min_wet_samples": "min_wet_samples",
    "score_v16_min_coverage_rank": "min_coverage_rank",
    "score_v16_min_rank_blocks": "min_rank_blocks",
    "score_v16_min_rank_block_frac": "min_rank_block_frac",
    "score_v16_min_lead_blocks": "min_lead_blocks",
    "score_v16_seed": "seed",
}


def _parse_param_table(md_text: str) -> list[tuple[str, str, float]]:
    m = re.search(
        r"<!-- V16_PARAMS_TABLE_START -->(.*?)<!-- V16_PARAMS_TABLE_END -->",
        md_text, flags=re.S)
    assert m is not None, "SCORING.md §21 缺少 V16_PARAMS_TABLE 标记块"
    rows = []
    for line in m.group(1).strip().splitlines():
        line = line.strip()
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        key = cells[0].strip("`")
        field = cells[1].strip("`")
        val_s = cells[2]
        rows.append((key, field, float(val_s)))
    return rows


def test_v16_code_config_yaml_and_doc_param_table_match():
    md = (ROOT / "SCORING.md").read_text(encoding="utf-8")
    rows = _parse_param_table(md)
    parsed_keys = {k for k, _, _ in rows}
    assert parsed_keys == set(PARAM_KEY_TO_FIELD), f"参数表键集合不一致: {parsed_keys ^ set(PARAM_KEY_TO_FIELD)}"

    cfg_yaml = load_config(None).eval
    default_obj = V16Config()
    fmap = {f.name: f for f in fields(V16Config)}
    assert set(PARAM_KEY_TO_FIELD.values()).issubset(set(fmap))

    for key, field, doc_val in rows:
        assert field == PARAM_KEY_TO_FIELD[key], f"{key} 字段名错配: {field}"
        dataclass_val = getattr(default_obj, field)
        assert float(dataclass_val) == doc_val, f"{field}: V16Config={dataclass_val} 文档={doc_val}"
        assert key in DEFAULT_EVAL, f"DEFAULT_EVAL 缺 {key}"
        assert float(DEFAULT_EVAL[key]) == doc_val, f"{key}: DEFAULT_EVAL 与文档不符"
        assert key in cfg_yaml, f"config/stations.yaml 缺 {key}"
        assert float(cfg_yaml[key]) == doc_val, f"{key}: stations.yaml 与文档不符"


def test_v16_is_production_default_and_historical_schemes_replayable():
    cfg_yaml = load_config(None).eval
    assert DEFAULT_EVAL["score_scheme"] == "skill-v16"
    assert cfg_yaml["score_scheme"] == "skill-v16"
    assert is_v16_family("skill-v16")
    assert not is_v16_family("skill-v15")
    for hist in ("skill-v9", "skill-v13", "skill-v14", "skill-v15"):
        assert hist in KNOWN_SCHEMES, f"历史回放口径 {hist} 被误删"
    md = (ROOT / "SCORING.md").read_text(encoding="utf-8")
    assert "score_scheme=skill-v16" in md
