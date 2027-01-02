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
    from weather_eval.evaluate import is_v17_family
    from weather_eval.score_v17 import V17Config
    cfg_yaml = load_config(None).eval
    assert DEFAULT_EVAL["score_scheme"] == "skill-v19"
    assert cfg_yaml["score_scheme"] == "skill-v19"
    assert is_v17_family("skill-v17")
    assert not is_v17_family("skill-v16")
    assert is_v16_family("skill-v16") and not is_v16_family("skill-v15")
    for hist in ("skill-v9", "skill-v13", "skill-v14", "skill-v15", "skill-v16"):
        assert hist in KNOWN_SCHEMES, f"历史回放口径 {hist} 被误删"
    # v17 参数四方对拍：V17Config ↔ DEFAULT_EVAL ↔ stations.yaml
    cfg17 = V17Config()
    for key, val in (
        ("score_v17_main_leads", cfg17.main_leads),
        ("score_v17_lead_half_life_days", cfg17.lead_half_life_days),
        ("score_v17_alpha_temp", cfg17.alpha_temp),
        ("score_v17_daily_track_weight", cfg17.daily_track_weight),
        ("score_v17_temp_tau", cfg17.temp_tau),
        ("score_v17_beta_occ", cfg17.beta_occ),
        ("score_v17_hourly_1h_weight", cfg17.hourly_1h_weight),
        ("score_v17_extrap_unranked_threshold", cfg17.extrap_unranked_threshold),
        ("score_v17_bootstrap_runs", cfg17.bootstrap_runs),
        ("score_v17_bootstrap_seed", cfg17.seed),
    ):
        assert key in DEFAULT_EVAL and key in cfg_yaml, key
        assert float(DEFAULT_EVAL[key]) == float(val)
        assert float(cfg_yaml[key]) == float(val)
    md = (ROOT / "SCORING.md").read_text(encoding="utf-8")
    assert "score_scheme=skill-v17" in md or "skill-v17" in md


# --------------------------------------------------------------------------- #
# skill-v18 四方对拍（现行生产口径，SCORING.md §23）
# --------------------------------------------------------------------------- #
V18_PARAM_KEY_TO_FIELD = {
    "score_v18_main_leads": "main_leads",
    "score_v18_full_leads": "full_leads",
    "score_v18_alpha_temp": "alpha_temp",
    "score_v18_daily_track_weight": "daily_track_weight",
    "score_v18_lead_half_life_days": "lead_half_life_days",
    "score_v18_spois_a_hourly": "spois_a_hourly",
    "score_v18_spois_a_daily": "spois_a_daily",
    "score_v18_tau_temp": "tau_temp",
    "score_v18_tau_precip_hourly": "tau_precip_hourly",
    "score_v18_tau_precip_daily": "tau_precip_daily",
    "score_v18_shrink_prior_days": "shrink_prior_days",
    "score_v18_huber_k": "huber_k",
    "score_v18_fit_max_iter": "fit_max_iter",
    "score_v18_fit_tol": "fit_tol",
    "score_v18_fit_warmup": "fit_warmup",
    "score_v18_daily_min_hours": "daily_min_hours",
    "score_v18_daily_api_mode_min_share": "daily_api_mode_min_share",
    "score_v18_lead_max_hours": "lead_max_hours",
    "score_v18_bootstrap_runs": "bootstrap_runs",
    "score_v18_bootstrap_iters": "bootstrap_iters",
    "score_v18_bootstrap_batch": "bootstrap_batch",
    "score_v18_bootstrap_seed": "bootstrap_seed",
    "score_v18_ci_level": "ci_level",
    "score_v18_ci_wide_threshold": "ci_wide_threshold",
}


def _parse_v18_param_table(md_text: str) -> list[tuple[str, str, float]]:
    m = re.search(
        r"<!-- V18_PARAMS_TABLE_START -->(.*?)<!-- V18_PARAMS_TABLE_END -->",
        md_text, flags=re.S)
    assert m is not None, "SCORING.md §23 缺少 V18_PARAMS_TABLE 标记块"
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


def test_v18_code_config_yaml_and_doc_param_table_match():
    from dataclasses import fields as dc_fields
    from weather_eval.score_v18 import V18Config

    md = (ROOT / "SCORING.md").read_text(encoding="utf-8")
    rows = _parse_v18_param_table(md)
    assert {k for k, _, _ in rows} == set(V18_PARAM_KEY_TO_FIELD)
    cfg_yaml = load_config(None).eval
    fmap = {f.name for f in dc_fields(V18Config)}
    assert set(V18_PARAM_KEY_TO_FIELD.values()).issubset(fmap)
    obj = V18Config()
    for key, field, doc_val in rows:
        assert field == V18_PARAM_KEY_TO_FIELD[key]
        assert float(getattr(obj, field)) == doc_val
        assert key in DEFAULT_EVAL, f"DEFAULT_EVAL 缺 {key}"
        assert float(DEFAULT_EVAL[key]) == doc_val
        assert key in cfg_yaml, f"config/stations.yaml 缺 {key}"
        assert float(cfg_yaml[key]) == doc_val


def test_v18_is_production_default():
    from weather_eval.evaluate import is_v18_family, is_unified_family
    cfg_yaml = load_config(None).eval
    assert DEFAULT_EVAL["score_scheme"] == "skill-v19"
    assert cfg_yaml["score_scheme"] == "skill-v19"
    assert is_v18_family("skill-v18") and not is_v18_family("skill-v17")
    assert is_unified_family("skill-v18")
    for hist in ("skill-v9", "skill-v13", "skill-v14", "skill-v15",
                 "skill-v16", "skill-v17", "skill-v18"):
        assert hist in KNOWN_SCHEMES
    md = (ROOT / "SCORING.md").read_text(encoding="utf-8")
    assert "skill-v18" in md and "§23" in md


# --------------------------------------------------------------------------- #
# skill-v19 四方对拍（现行生产口径，SCORING.md §24）
# --------------------------------------------------------------------------- #
V19_PARAM_KEY_TO_FIELD = {
    "score_v19_main_leads": "main_leads",
    "score_v19_lead_half_life_days": "lead_half_life_days",
    "score_v19_alpha_temp": "alpha_temp",
    "score_v19_daily_track_weight": "daily_track_weight",
    "score_v19_temp_cap_c": "temp_cap_c",
    "score_v19_slot_hours": "slot_hours",
    "score_v19_lead_max_hours": "lead_max_hours",
    "score_v19_daily_min_hours": "daily_min_hours",
    "score_v19_daily_api_mode_min_share": "daily_api_mode_min_share",
    "score_v19_min_pair_days": "min_pair_days",
    "score_v19_min_pair_blocks": "min_pair_blocks",
    "score_v19_bootstrap_runs": "bootstrap_runs",
    "score_v19_bootstrap_seed": "bootstrap_seed",
    "score_v19_ci_level": "ci_level",
    "score_v19_ci_wide_threshold": "ci_wide_threshold",
    "score_v19_short_sample_days": "short_sample_days",
}


def _parse_v19_param_table(md_text: str) -> list[tuple[str, str, float]]:
    m = re.search(
        r"<!-- V19_PARAMS_TABLE_START -->(.*?)<!-- V19_PARAMS_TABLE_END -->",
        md_text, flags=re.S)
    assert m is not None, "SCORING.md §24 缺少 V19_PARAMS_TABLE 标记块"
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


def test_v19_code_config_yaml_and_doc_param_table_match():
    from dataclasses import fields as dc_fields
    from weather_eval.score_v19 import V19Config

    md = (ROOT / "SCORING.md").read_text(encoding="utf-8")
    rows = _parse_v19_param_table(md)
    assert {k for k, _, _ in rows} == set(V19_PARAM_KEY_TO_FIELD)
    cfg_yaml = load_config(None).eval
    fmap = {f.name for f in dc_fields(V19Config)}
    assert set(V19_PARAM_KEY_TO_FIELD.values()).issubset(fmap)
    obj = V19Config()
    for key, field, doc_val in rows:
        assert field == V19_PARAM_KEY_TO_FIELD[key]
        assert float(getattr(obj, field)) == doc_val
        assert key in DEFAULT_EVAL, f"DEFAULT_EVAL 缺 {key}"
        assert float(DEFAULT_EVAL[key]) == doc_val
        assert key in cfg_yaml, f"config/stations.yaml 缺 {key}"
        assert float(cfg_yaml[key]) == doc_val
    # 非标量参数：V19Config ↔ DEFAULT_EVAL ↔ stations.yaml
    assert [list(x) for x in obj.precip_window_weights] == [
        list(x) for x in DEFAULT_EVAL["score_v19_precip_window_weights"]]
    assert [list(x) for x in obj.precip_window_weights] == [
        list(x) for x in cfg_yaml["score_v19_precip_window_weights"]]
    assert [list(x) for x in obj.precip_thresholds] == [
        list(x) for x in DEFAULT_EVAL["score_v19_precip_thresholds"]]
    assert [list(x) for x in obj.precip_thresholds] == [
        list(x) for x in cfg_yaml["score_v19_precip_thresholds"]]


def test_v19_is_production_default():
    from weather_eval.evaluate import is_v19_family, is_unified_family
    from weather_eval.score_v19 import config_from_mapping
    cfg_yaml = load_config(None).eval
    assert DEFAULT_EVAL["score_scheme"] == "skill-v19"
    assert cfg_yaml["score_scheme"] == "skill-v19"
    assert is_v19_family("skill-v19") and not is_v19_family("skill-v18")
    assert is_unified_family("skill-v19")
    assert config_from_mapping(dict(DEFAULT_EVAL)).main_leads == 16
    md = (ROOT / "SCORING.md").read_text(encoding="utf-8")
    assert "skill-v19" in md and "§24" in md
