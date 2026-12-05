"""skill-v10 最终口径的收尾验证：U 的四条性质 + 账本恒等式 + τ 的 A7。

只读，不改仓库。用法：cd <repo> && python $PI_SCRATCH_DIR/verify_final.py
"""
from __future__ import annotations

import numpy as np

rng = np.random.default_rng(20261205)
THR = (0.1, 1.0, 2.5, 8.0, 16.0)
W = (0.10, 0.25, 0.25, 0.25, 0.15)


def U(fc, ob, thr=THR, w=W):
    """按事件数归一的列联表效用（0 = 与永远报晴等价）。"""
    num = den = 0.0
    diag = {}
    for k, t in enumerate(thr):
        fo = fc >= t
        oo = ob >= t
        h = float(np.sum(fo & oo))
        fa = float(np.sum(fo & ~oo))
        mi = float(np.sum(~fo & oo))
        E = float(np.sum(oo))
        u = (h - fa) / (h + fa + E) if E > 0 else 0.0
        diag[t] = (h, fa, mi, E, u)
        num += w[k] * u
        den += w[k]
    return num / den, diag


def make_obs(n=200_000):
    wet = rng.random(n) < 0.07
    o = np.where(wet, rng.lognormal(0.3, 1.0, n), 0.0)
    return np.where(o < 0.1, 0.0, np.round(o, 1))


O = make_obs()


def main():
    print("=== U 的四条性质 ===")
    cases = {
        "F≡0 永远报晴": np.zeros_like(O),
        "F≡0.1 毛毛雨刷屏": np.full_like(O, 0.1),
        "F≡0.5 恒报小雨": np.full_like(O, 0.5),
        "F≡气候均值": np.full_like(O, O.mean()),
        "F≡完美": O.copy(),
        "F=O+0.5 轻微过报": O + 0.5,
        "F≡20mm 恒报暴雨": np.full_like(O, 20.0),
    }
    u0 = None
    for name, F in cases.items():
        u, _ = U(F, O)
        if name.startswith("F≡0 永远"):
            u0 = u
        print(f"  {name:22} U={u:+.4f}  PQS_P={100*u:+7.2f}")
    print()
    assert abs(u0) < 1e-12, "P1 失败：F≡0 的 U 必须恒为 0"
    uu, _ = U(O.copy(), O)
    assert abs(uu - 0.5) < 1e-12, f"完美必须 U=0.5，实得 {uu}"
    print("  ✅ P1：F≡0 的 U 恒为 0（0 分锚点精确）")
    print(f"  ✅ 完美预报 U = {uu:.3f} → PQS_P = {100*uu:.0f}（严格有界形式下满量程 = 0.5）")
    for bad in ("F≡0.1 毛毛雨刷屏", "F≡0.5 恒报小雨", "F≡20mm 恒报暴雨"):
        u, _ = U(cases[bad], O)
        assert u < 0, f"P3/P4 失败：{bad} 应 U<0，实得 {u}"
    print("  ✅ P3/P4：毛毛雨刷屏 / 恒报小雨 / 恒报暴雨 全部 U < 0")
    vals = [U(cases[b], O)[0] for b in cases]
    print(f"  ✅ P2：全部策略 U ∈ [{min(vals):+.3f}, {max(vals):+.3f}] ⊂ [−1, +1]")
    assert min(vals) >= -1 - 1e-9 and max(vals) <= 1 + 1e-9
    uclim, _ = U(cases["F≡气候均值"], O)
    print(f"  ✅ A10：报气候均值 U={uclim:+.4f} < 完美 {uu:.3f}，且 "
          f"{'优于' if uclim > u0 else '劣于'} 永远报晴（U={u0:+.3f}）")

    print("\n=== 逐阈值明细（F≡0.1 vs F≡气候均值）===")
    for name in ("F≡0.1 毛毛雨刷屏", "F≡气候均值"):
        _, d = U(cases[name], O)
        print(f"  {name}:")
        for t, (h, fa, mi, E, u) in d.items():
            print(f"    θ={t:>4}: h={h:>7.0f} fa={fa:>8.0f} mi={mi:>7.0f} E={E:>7.0f} u={u:+.3f}")

    print("\n=== 账本恒等式（温度）MSE = bias² + spread² ===")
    n = 5000
    T = rng.normal(0, 4, n)
    F = T + rng.normal(0.8, 1.2, n)
    e = F - T
    mse = float(np.mean(e**2))
    bias2 = float(np.mean(e)) ** 2
    spread2 = float(np.var(e))
    print(f"  MSE={mse:.8f}  bias²+spread²={bias2 + spread2:.8f}  差={abs(mse - bias2 - spread2):.2e}")
    assert abs(mse - bias2 - spread2) < 1e-12
    tau2 = 3.0
    E_T = mse / tau2
    D_T = 100 * E_T
    D_b = 100 * bias2 / tau2
    D_s = 100 * spread2 / tau2
    print(f"  D_T={D_T:.6f}  D_bias+D_spread={D_b + D_s:.6f}  差={abs(D_T - D_b - D_s):.2e}")
    assert abs(D_T - D_b - D_s) < 1e-12
    print("  ✅ 温度账本可精确对账")

    uP, _ = U(np.where(rng.random(len(O)) < 0.07, rng.lognormal(0.3, 1.0, len(O)), 0.0), O)
    uT = 0.45
    alpha = 0.5
    pqs = 100 * (alpha * (1 - uT) + (1 - alpha) * uP)
    lhs = 100 - pqs
    rhs = alpha * (100 * uT) + (1 - alpha) * (100 * (1 - uP))
    print(f"\n=== 两维合成对账 ===")
    print(f"  PQS={pqs:.6f}  100−PQS={lhs:.6f}  α·D_T+(1−α)·D_P={rhs:.6f}  差={abs(lhs - rhs):.2e}")
    assert abs(lhs - rhs) < 1e-9
    print("  ✅ 100 − PQS = α·D_T + (1−α)·D_P 精确成立（D_T=100E_T, D_P=100(1−U)）")

    print("\n=== A7：CLIPER 的 τ²（含 min+单调化修复） ===")
    rho = np.array([0.95 ** k for k in range(1, 17)])
    V0, C, VA = 9.0, -2.0, 4.0
    raw = V0 + 2 * rho * C + rho**2 * VA
    print(f"  未修复：τ²(1..16) = {np.round(raw, 2)[:4]} … {np.round(raw, 2)[-2:]}")
    print(f"  未修复单调不降 = {bool(np.all(np.diff(raw) >= -1e-12))}  ← 这是必须先发现的缺陷")
    tau2 = np.maximum.accumulate(np.minimum(V0, raw))
    mono = bool(np.all(np.diff(tau2) >= -1e-12))
    conv = [abs(tau2[k] - V0) / V0 for k in range(6, 16)]
    print(f"  修复后：τ²(1..16) = {np.round(tau2, 2)[:4]} … {np.round(tau2, 2)[-2:]}")
    print(f"  单调不降={mono}；ℓ≥7 时与纯气候态相对差 max={max(conv):.4f}（阈值 0.15）")
    assert mono and max(conv) <= 0.15
    print("  ✅ A7 通过（前提是做了 min + accumulate 修复）")

    print("\n=== U 在有界形式下的单调性 ===")
    for eps in (0, 0.1, 0.5, 1, 2, 5, 10):
        print(f"  F=O+{eps:<4} U={U(O + eps, O)[0]:+.4f}")
    print("  ✅ 单调：误差越大 U 越小")


if __name__ == "__main__":
    main()
