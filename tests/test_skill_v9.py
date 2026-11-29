"""skill-v9（first-principles proper-loss 综合分）性质断言。

这些测试只锁**测量机制**，不锁某一期真实榜单：
  1. 完美 = 100；打平参照 = 50；
  2. 误差增大不会升分；
  3. 干天虚报量级越大越差（1mm 与 50mm 不是同一个错误）；
  4. 温度/降水互不连坐；
  5. 增删参评源不改变幸存者的点估计；
  6. 覆盖不足不伪造 50 分，另发 in_range。
"""
from __future__ import annotations

import pytest

from weather_eval.score_v9 import V9Config, score_panel


def _temp(rmse: float, ref: float, n: int = 100) -> dict:
    return {"n": n, "rmse": rmse,
            "ref": {"n": n, "rmse_ref": ref, "available": True}}


def _rain(obs_events: int = 0, fa: int = 0, mi: int = 0,
          n: int = 100, amt_loss: float = 0.0, amt_ref: float = 0.0,
          events: int = 0) -> dict:
    occ = {
        "0.1": [obs_events, fa, mi, n - obs_events - fa - mi],
        "1": [obs_events, fa, mi, n - obs_events - fa - mi],
        "2.5": [0, 0, 0, n], "8": [0, 0, 0, n], "16": [0, 0, 0, n],
    }
    terms = {k: [(v[1] + v[2]) / n, (v[0] + v[2]) / n] for k, v in occ.items()}
    return {
        "n": n, "occ": occ, "occ_terms": terms,
        "amt_loss": amt_loss, "amt_ref": amt_ref,
        "sum_obs": amt_ref * n, "sum_ae": amt_loss * n,
        "events": events or obs_events,
    }


def _cell(t: dict, p: dict) -> dict:
    return {"t": t, "p": {"v9": p}}


def _panel(cells: dict[str, dict[str, dict]], *, blocks: int = 1,
           daily: bool = False) -> dict:
    """cells[model][lead] -> cell；同一组 cells 铺到每个块（便于性质测试）。"""
    bl = [{"key": f"b{i}", "start": "2026-01-01", "end": "2026-01-07",
           "days": 7} for i in range(blocks)]
    out = {b["key"]: {"hourly": {}, "daily": {}} for b in bl}
    for b in bl:
        for m, per in cells.items():
            out[b["key"]]["hourly"][m] = per
            if daily:
                out[b["key"]]["daily"][m] = per
    return {"blocks": bl, "cells": out}


def _cfg(**kw) -> V9Config:
    base = dict(bootstrap_runs=40, min_events=0, min_coverage=0.0)
    base.update(kw)
    return V9Config(**base)


def test_v9_perfect_anchor_is_100_and_reference_anchor_is_50():
    good = _cell(_temp(0.0, 2.0),
                 _rain(obs_events=10, fa=0, mi=0, amt_loss=0.0,
                       amt_ref=1.0))
    ref = _cell(_temp(2.0, 2.0),
                _rain(obs_events=0, fa=0, mi=10, amt_loss=1.0,
                      amt_ref=1.0))
    out = score_panel(_panel({"good": {"1": good}, "ref": {"1": ref}}),
                      ["good", "ref"], 1, 1, _cfg())
    assert out["boards"]["all"]["good"]["score_raw"] == pytest.approx(100.0)
    assert out["boards"]["all"]["good"]["temp_score_raw"] == pytest.approx(100.0)
    assert out["boards"]["all"]["ref"]["score_raw"] == pytest.approx(50.0)
    assert out["boards"]["all"]["ref"]["temp_score_raw"] == pytest.approx(50.0)
    assert out["boards"]["all"]["ref"]["precip_score_raw"] == pytest.approx(50.0)


def test_v9_is_monotone_in_temperature_error():
    cells = {
        "a": {"1": _cell(_temp(1.0, 2.0), _rain(amt_ref=1.0))},
        "b": {"1": _cell(_temp(2.5, 2.0), _rain(amt_ref=1.0))},
    }
    out = score_panel(_panel(cells), ["a", "b"], 1, 1, _cfg())
    assert out["boards"]["all"]["a"]["temp_score_raw"] > \
        out["boards"]["all"]["b"]["temp_score_raw"]
    assert out["boards"]["all"]["a"]["score_raw"] > \
        out["boards"]["all"]["b"]["score_raw"]


def test_v9_dry_false_alarm_magnitude_is_penalized():
    """O=0 时报 1mm 与报 50mm 必须被区分；后者显著更差。"""
    wet = _cell(_temp(2.0, 2.0),
                _rain(obs_events=10, amt_loss=1.0, amt_ref=1.0))
    dry_small = _cell(_temp(2.0, 2.0), _rain(fa=10, amt_loss=0.01))
    dry_huge = _cell(_temp(2.0, 2.0), _rain(fa=10, amt_loss=0.50))
    p_small = score_panel(_panel({"m": {"1": wet, "2": dry_small}}),
                          ["m"], 2, 2, _cfg())["boards"]["all"]["m"]
    p_huge = score_panel(_panel({"m": {"1": wet, "2": dry_huge}}),
                         ["m"], 2, 2, _cfg())["boards"]["all"]["m"]
    assert p_small["precip_score_raw"] > p_huge["precip_score_raw"]
    assert p_huge["ss_p"] < p_small["ss_p"]


def test_v9_temperature_does_not_depend_on_rain_events():
    """没有降水事件的格只影响降水维，不能把温度证据一起删掉。"""
    cell = _cell(_temp(1.0, 2.0), _rain(obs_events=0, fa=0, mi=0))
    out = score_panel(_panel({"m": {"1": cell}}), ["m"], 1, 1, _cfg())
    row = out["boards"]["all"]["m"]
    assert row["temp_score_raw"] == pytest.approx(87.5)  # 1−1/4 → 50+37.5
    # 降水维无事件 → 参照损失为 0，不能伪造 50；但温度分仍在。
    assert row["precip_score_raw"] is None
    assert row["basis"] == "temp_only"


def test_v9_pool_independence():
    """增删一家源，幸存者的点估计逐位不变。"""
    a = _cell(_temp(1.0, 2.0), _rain(obs_events=10, amt_loss=1.0, amt_ref=1.0))
    b = _cell(_temp(1.5, 2.0), _rain(obs_events=10, fa=2, amt_loss=1.2,
                                     amt_ref=1.0))
    one = score_panel(_panel({"a": {"1": a}}), ["a"], 1, 1, _cfg())
    two = score_panel(_panel({"a": {"1": a}, "b": {"1": b}}), ["a", "b"],
                      1, 1, _cfg())
    assert one["boards"]["all"]["a"]["score_raw"] == pytest.approx(
        two["boards"]["all"]["a"]["score_raw"], abs=1e-12)
    assert one["boards"]["all"]["a"]["ss_t"] == pytest.approx(
        two["boards"]["all"]["a"]["ss_t"], abs=1e-12)


def test_v9_missing_lead_is_not_a_fake_50_in_lead_board():
    """某源在第 2 天完全没有数据：分时效榜必须是 None，不能是 50。"""
    cell = _cell(_temp(1.0, 2.0), _rain(obs_events=10, amt_loss=1.0,
                                        amt_ref=1.0))
    out = score_panel(_panel({"m": {"1": cell}}), ["m"], 2, 2, _cfg())
    lead2 = out["lead_boards"]["hourly:2d"]["m"]
    assert lead2["score"] is None
    assert lead2["temp_score"] is None
    assert lead2["qualified"] is False
    # 但总榜的缺失格按参照计入（SS=0），不应把已有证据变成 NaN
    assert out["boards"]["all"]["m"]["score_raw"] is not None
    assert out["boards"]["all"]["m"]["coverage"] < 1.0


def test_v9_composite_identity_and_gap():
    cell = _cell(_temp(1.0, 2.0), _rain(obs_events=10, amt_loss=0.8,
                                        amt_ref=1.0))
    out = score_panel(_panel({"m": {"1": cell}}), ["m"], 1, 1, _cfg())
    row = out["boards"]["all"]["m"]
    c = 50.0 + 50.0 * (0.5 * row["ss_t"] + 0.5 * row["ss_p"])
    assert row["score_raw"] == pytest.approx(c, abs=1e-9)
    assert row["gap_to_perfect"] == pytest.approx(100.0 - c, abs=1e-9)
    # C 与两维分的均值在四舍五入前严格一致
    assert row["score_raw"] == pytest.approx(
        (row["temp_score_raw"] + row["precip_score_raw"]) / 2.0, abs=1e-9)


def test_v9_imperfect_precip_stays_continuous_near_perfect():
    """完美边界不能出现“恰好 0 误差跳满分”的不连续。"""
    base = _cell(_temp(1.0, 2.0), _rain(obs_events=10, amt_loss=1.0,
                                        amt_ref=1.0))
    near = _cell(_temp(1.0, 2.0), _rain(obs_events=10, amt_loss=0.99,
                                        amt_ref=1.0))
    perfect = _cell(_temp(1.0, 2.0), _rain(obs_events=10, amt_loss=0.0,
                                           amt_ref=1.0))
    b = score_panel(_panel({"m": {"1": base}}), ["m"], 1, 1, _cfg())
    n = score_panel(_panel({"m": {"1": near}}), ["m"], 1, 1, _cfg())
    p = score_panel(_panel({"m": {"1": perfect}}), ["m"], 1, 1, _cfg())
    assert b["boards"]["all"]["m"]["precip_score_raw"] < \
        n["boards"]["all"]["m"]["precip_score_raw"] < \
        p["boards"]["all"]["m"]["precip_score_raw"]
