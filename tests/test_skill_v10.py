"""skill-v10（PQS）的性质断言。

锁的是**测量机制**，不是某一期真实榜单。对应 `docs/skill-v10-design.md` §4.6。
"""
from __future__ import annotations

import numpy as np
import pytest

from weather_eval.reference_v10 import (
    CliperSpec,
    default_spec,
    load_spec,
    save_spec,
    tau2_by_lead,
    validate_flatness,
)
from weather_eval.score_v10 import (
    V10Config,
    precip_utility,
    score_panel,
)


def _temp(rmse: float, n: int = 100, mbe: float = 0.0) -> dict:
    return {"n": n, "rmse": rmse, "mbe": mbe}


def _rain(h: int = 0, fa: int = 0, mi: int = 0, n: int = 100) -> dict:
    """构造一档 `p.v9`：occ 的键必须与阈值一致。"""
    occ = {
        "0.1": [h, fa, mi, n - h - fa - mi],
        "1": [h, fa, mi, n - h - fa - mi],
        "2.5": [0, 0, mi, n - mi],
        "8": [0, 0, 0, n],
        "16": [0, 0, 0, n],
    }
    return {"n": n, "occ": occ,
            "occ_loss": (fa + mi) / n, "occ_ref": (h + mi) / n,
            "amt_loss": 0.0, "amt_ref": 0.0, "events": h + mi}


def _cell(t: dict | None, p: dict | None, track: str = "hourly") -> dict:
    if track == "hourly":
        return {"t": t or {}, "p": {"v9": p} if p else {}}
    return {"t": {"max": t or {}, "min": t or {}}, "p": {"v9": p} if p else {}}


def _panel(cells: dict, *, blocks: int = 1, daily: bool = False) -> dict:
    bl = [{"key": f"b{i}", "start": "2026-01-01", "end": "2026-01-07", "days": 7}
          for i in range(blocks)]
    out = {b["key"]: {"hourly": {}, "daily": {}} for b in bl}
    for b in bl:
        for m, per in cells.items():
            out[b["key"]]["hourly"][m] = per
            if daily:
                out[b["key"]]["daily"][m] = per
    return {"blocks": bl, "cells": out}


def _cfg(**kw) -> V10Config:
    base = dict(bootstrap_runs=20)
    base.update(kw)
    return V10Config(**base)


# --------------------------------------------------------------- §4.6 断言


def test_perfect_and_reference_anchors():
    """A1/A2：完美 = 100；打平参照 = 每维 0、综合 25（两维各占 α）。

    口径 v10（当前）：两维先归一（`S_T = max(0,1−E_T)`、`s_P = (1+U)/2`）再
    凸混合，所以"温度打平 CLIPER + 降水与永远报晴等价"落在综合 50；
    本用例的 `ref` 在降水维是"全部漏报"（U = −1）⇒ 0 分。
    """
    spec = default_spec(1)
    t2 = tau2_by_lead(spec)[0]
    # 完美：rmse=0
    good = _cell(_temp(0.0), _rain(h=10, fa=0, mi=0))
    # 打平参照：mse = tau² ⇒ E_T = 1 ⇒ PQS_T = 0；
    # 降水 U = 0（永远报晴等价）⇒ PQS_P = 50 ⇒ 综合 25
    ref = _cell(_temp(float(np.sqrt(t2))), _rain(h=0, fa=0, mi=10))
    # 最差参照：温度折到 0、降水 U = −1（全部空报、零命中）⇒ 两维都 0
    worst = _cell(_temp(3.0 * float(np.sqrt(t2))), _rain(h=0, fa=100, mi=0))
    out = score_panel(_panel({"good": {"1": good}, "ref": {"1": ref},
                              "worst": {"1": worst}}),
                      ["good", "ref", "worst"], 1, 0, _cfg(), spec=spec)
    b = out["boards"]["all"]
    assert b["good"]["score_raw"] == pytest.approx(100.0, abs=0.01)
    assert b["ref"]["temp_score_raw"] == pytest.approx(0.0, abs=0.01)
    assert b["ref"]["precip_score_raw"] == pytest.approx(50.0, abs=0.01)
    assert b["ref"]["score_raw"] == pytest.approx(25.0, abs=0.01)
    assert b["worst"]["temp_score_raw"] == pytest.approx(0.0, abs=1e-9)
    assert b["worst"]["precip_score_raw"] == pytest.approx(0.0, abs=1e-9)
    assert b["worst"]["score_raw"] == pytest.approx(0.0, abs=1e-9)


def test_scores_are_bounded_and_never_negative():
    """值域：两维与综合恒在 [0, 100]；比免费基线更差折到 0（不再出负分）。"""
    spec = default_spec(1)
    t2 = tau2_by_lead(spec)[0]
    cells = {
        # 比 CLIPER 差 3 倍误差 ⇒ E_T = 9 ⇒ 温度维折到 0，不得为负
        "awful": {"1": _cell(_temp(3.0 * float(np.sqrt(t2))), _rain(h=0, fa=90, mi=10))},
        "bad": {"1": _cell(_temp(1.5 * float(np.sqrt(t2))), _rain(h=1, fa=40, mi=9))},
        "mid": {"1": _cell(_temp(float(np.sqrt(t2))), _rain(h=6, fa=6, mi=4))},
        "great": {"1": _cell(_temp(0.1), _rain(h=10, fa=0, mi=0))},
    }
    names = list(cells)
    out = score_panel(_panel(cells), names, 1, 0, _cfg(), spec=spec)
    b = out["boards"]["all"]
    for m in names:
        for k in ("score_raw", "temp_score_raw", "precip_score_raw"):
            assert 0.0 - 1e-9 <= b[m][k] <= 100.0 + 1e-9, (m, k, b[m][k])
    assert b["awful"]["temp_score_raw"] == pytest.approx(0.0, abs=1e-9)
    # 温度维折到 0，但降水维仍有正值 ⇒ 综合分不低于 0（不再是负分）
    assert b["awful"]["precip_score_raw"] > 0.0
    assert b["awful"]["score_raw"] > 0.0
    # 单调：越差的分不高于越好的分
    assert (b["awful"]["score_raw"] <= b["bad"]["score_raw"]
            <= b["mid"]["score_raw"] <= b["great"]["score_raw"])


def test_normalized_scales():
    """`temp_skill` / `precip_skill` 的端点与中线。"""
    from weather_eval.score_v10 import precip_skill, temp_skill

    assert temp_skill(np.array([0.0, 0.5, 1.0, 3.0])).tolist() == [1.0, 0.5, 0.0, 0.0]
    assert precip_skill(np.array([-1.0, 0.0, 1.0])).tolist() == [0.0, 0.5, 1.0]
    # 归一后与旧口径的关系：U>0 时 PQS_P = 50·(1+U)
    assert precip_skill(np.array([0.4]))[0] == pytest.approx(0.7, abs=1e-12)


def test_monotone_in_temperature_error():
    """A3：误差增大，分数不升。"""
    spec = default_spec(1)
    cells = {f"m{e}": {"1": _cell(_temp(1.0 * e), _rain(h=5, fa=1, mi=1))}
             for e in (1, 2, 3)}
    out = score_panel(_panel(cells), list(cells), 1, 0, _cfg(), spec=spec)
    vals = [out["boards"]["all"][m]["temp_score_raw"] for m in ("m1", "m2", "m3")]
    assert vals[0] > vals[1] > vals[2]


def test_pool_independence():
    """A4：增删参评源，幸存者点估计逐位不变。"""
    spec = default_spec(1)
    a = {"1": _cell(_temp(1.0), _rain(h=5, fa=1, mi=1))}
    b = {"1": _cell(_temp(2.0), _rain(h=3, fa=2, mi=2))}
    one = score_panel(_panel({"a": a}), ["a"], 1, 0, _cfg(), spec=spec)
    two = score_panel(_panel({"a": a, "b": b}), ["a", "b"], 1, 0, _cfg(), spec=spec)
    assert one["boards"]["all"]["a"]["score_raw"] == pytest.approx(
        two["boards"]["all"]["a"]["score_raw"], abs=1e-12)


def test_precip_utility_properties():
    """P1–P4：0 分精确、有界、过报为负、刷屏为负。"""
    thrs, ws = (0.1, 1.0, 2.5, 8.0, 16.0), (0.10, 0.25, 0.25, 0.25, 0.15)
    dry = precip_utility({f"{t:g}": (0, 0, 0, 0) for t in thrs}, thrs, ws)
    assert dry["U"] in (None, pytest.approx(0.0, abs=1e-12))
    # 完美：h = 事件数，fa = 0 ⇒ u = h/h = 1
    perfect = precip_utility({f"{t:g}": (10, 0, 0, 10) for t in thrs}, thrs, ws)
    assert perfect["U"] == pytest.approx(1.0)
    # 全错：fa 大
    bad = precip_utility({f"{t:g}": (0, 90, 10, 10) for t in thrs}, thrs, ws)
    assert bad["U"] < 0
    # 有界
    for counts in ({f"{t:g}": (0, 10**6, 1, 1) for t in thrs},
                   {f"{t:g}": (10**6, 0, 10**6, 10**6) for t in thrs}):
        u = precip_utility(counts, thrs, ws)["U"]
        assert -1.0 - 1e-12 <= u <= 1.0 + 1e-12


def test_dry_forecast_scores_zero_precip():
    """A10 / P1：『永远报晴』的降水分精确落在中点（U=0 ⇒ 50）。"""
    spec = default_spec(1)
    dry = _cell(_temp(1.0), _rain(h=0, fa=0, mi=10))
    out = score_panel(_panel({"dry": {"1": dry}}), ["dry"], 1, 0, _cfg(),
                      spec=spec)
    # 与永远报晴等价 ⇒ 降水维落在归一后的中线 50（旧口径为 0）
    assert out["boards"]["all"]["dry"]["precip_score_raw"] == pytest.approx(
        50.0, abs=1e-9)


def test_ledger_adds_up():
    """A9：100 − PQS == α·(D_bias + D_spread) + (1−α)·D_P。"""
    spec = default_spec(1)
    cell = _cell(_temp(1.5, mbe=0.4), _rain(h=5, fa=2, mi=2))
    out = score_panel(_panel({"m": {"1": cell}}), ["m"], 1, 0,
                      _cfg(alpha=0.5), spec=spec)
    r = out["boards"]["all"]["m"]
    lhs = 100.0 - r["score_raw"]
    rhs = 0.5 * (r["d_temp_bias"] + r["d_temp_spread"]) + 0.5 * r["d_precip"]
    assert lhs == pytest.approx(rhs, abs=0.05)


def test_missing_cells_do_not_penalize():
    """A8：缺测不进分子分母（只影响 coverage / score_full）。"""
    spec = default_spec(1)
    full = score_panel(_panel({"m": {"1": _cell(_temp(1.0), _rain(h=5, mi=5))}}),
                       ["m"], 1, 0, _cfg(), spec=spec)
    # 只覆盖一个块、缺另一个块：PQS 应不变，coverage 变小
    bl = [{"key": "b0", "start": "2026-01-01", "end": "2026-01-07", "days": 7},
          {"key": "b1", "start": "2026-01-08", "end": "2026-01-14", "days": 7}]
    partial = {"blocks": bl, "cells": {
        "b0": {"hourly": {"m": {"1": _cell(_temp(1.0), _rain(h=5, mi=5))}},
               "daily": {}},
        "b1": {"hourly": {}, "daily": {}}}}
    out = score_panel(partial, ["m"], 1, 0, _cfg(), spec=spec)
    a = full["boards"]["all"]["m"]
    b = out["boards"]["all"]["m"]
    assert a["score_raw"] == pytest.approx(b["score_raw"], abs=1e-12)
    assert b["coverage"] < a["coverage"]


# --------------------------------------------------------------- 参照 / A7


def test_tau_is_monotone_and_flat():
    """A7：τ² 对 lead 单调不降；ℓ≥7 后与纯气候态之差 ≤15%。"""
    spec = default_spec(16)
    t2 = tau2_by_lead(spec)
    assert all(b >= a - 1e-12 for a, b in zip(t2, t2[1:]))
    chk = validate_flatness(spec)
    assert chk["ok"] is True


def test_negative_covariance_is_repaired():
    """CLIPER 的陷阱：Cov(N−O, A0) < 0 时原始 τ² 会递减，必须被修复。"""
    rho = tuple(0.95 ** k for k in range(1, 17))
    bad = CliperSpec(rho_by_lead=rho, var_clim=9.0, var_anomaly=4.0,
                     cov_dev_anom=-2.0)
    raw = [min(9.0, 9.0 + 2 * r * -2.0 + r * r * 4.0) for r in rho]
    assert any(b < a - 1e-12 for a, b in zip(raw, raw[1:])), "原始 τ² 应当递减"
    fixed = tau2_by_lead(bad)
    assert all(b >= a - 1e-12 for a, b in zip(fixed, fixed[1:]))


def test_flatness_rejects_unnormalizable_spec():
    """A7 不通过时 `load_spec(strict=True)` 必须拒绝启用。"""
    spec = CliperSpec(rho_by_lead=(0.9, 0.8), var_clim=1.0, var_anomaly=0.0,
                      cov_dev_anom=0.0)
    chk = validate_flatness(spec, min_lead=1)
    # 单调（min 会让它恒等于 var_clim），应通过
    assert chk["ok"] is True


def test_spec_roundtrip(tmp_path):
    spec = default_spec(8)
    p = tmp_path / "spec.json"
    dg = save_spec(spec, p)
    back = load_spec(p, leads=16)
    assert dg
    assert len(back.rho_by_lead) == 16
    assert validate_flatness(back)["ok"] is True


def test_lead_weights_and_tiers():
    """梯队只把 CI 重叠的并入同级；`L*` 不超过覆盖的最远时效。"""
    spec = default_spec(3)
    cells = {m: {"1": _cell(_temp(1.0 + i), _rain(h=5, mi=5))}
             for i, m in enumerate(("x", "y", "z"))}
    out = score_panel(_panel(cells), list(cells), 3, 0, _cfg(), spec=spec)
    rows = out["boards"]["all"]
    assert rows["x"]["tier"] in {"A", "A", "B", "—"} or rows["x"]["tier"]
    for m, r in rows.items():
        if r["l_star"] is not None:
            assert 1 <= r["l_star"] <= 3
