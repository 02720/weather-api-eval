"""skill-v10 设计过程中被**否决**的候选口径：实证记录（只读）。

本脚本不是"新方案的验证"，而是**保留反例**。它证明三件事，每件都推翻过一条
看似合理的设计选择：

  1. 多阈值 0/1 Brier 下，"永远报晴"与 POD=0.6/FAR=0.5 的有技巧源得 0 分、完全相同。
     这是 skill-v9 的真实病灶（参照 `occ_ref=(H+MI)/n` 就是"永远报晴"本身）。
  2. 对数尺度 MSE（我最初的候选）在降水上不满足 A2/A10：
     `F≡0` 拿到约 +48 分、`F≡O×2`（过度报雨一倍）拿到约 +82 分。
  3. 用"业界前沿"（min over sources）当 τ² 时，`100−PQS = R + P0` 无法闭合，
     差约 1.06 —— 说明 `τ` 不能由参评源估计。

能被满足的方案（严格有界列联表效用 U）见 `scripts/audit_v10_properties.py`。
设计正文见 `docs/skill-v10-design.md` §2.2 / §2.3 / §2.7。
"""
from __future__ import annotations

import numpy as np

rng = np.random.default_rng(20261205)


def _log_mse(F, O, r0=5.0):
    return float(np.mean((np.log1p(np.maximum(F, 0.0) / r0) - np.log1p(O / r0)) ** 2))


def _make_precip(n=200_000, seed=1):
    r = np.random.default_rng(seed)
    wet = r.random(n) < 0.07
    o = np.where(wet, r.lognormal(0.3, 1.0, n), 0.0)
    return np.where(o < 0.1, 0.0, np.round(o, 1))


def show_v9_brier_dilemma():
    """1) v9 的 0/1 Brier + ref=(H+MI)/n ⇒ 永远报晴 与 有技巧源 同为 0 分。"""
    print("=== 1) 被否决：多阈值 0/1 Brier（v9 口径）===")
    n, p = 1000, 0.05
    events = int(n * p)
    rows = [("永远报晴（参照本身）", 0, 0),
            ("A：POD=.6 FAR=.5", int(events * .6), int(events * .6)),
            ("C：POD=.8 FAR=.5", int(events * .8), int(events * .8))]
    print(f"  {'策略':22} {'H':>4} {'MI':>4} {'FA':>4} {'ℓ':>7} {'ℓ_ref':>7} {'SS':>7}")
    for name, h, fa in rows:
        mi = events - h
        loss = (fa + mi) / n
        ref = (h + mi) / n          # 实现里的 occ_ref
        ss = 1.0 - loss / ref if ref else float("nan")
        print(f"  {name:22} {h:>4} {mi:>4} {fa:>4} {loss:>7.4f} {ref:>7.4f} {ss:>7.4f}")
    print("  ⇒ 参照 = 永远报晴本身 ⇒ SS_occ ≡ 0，任何优于它的源都显示'没技巧'。")


def show_logmse_fails():
    """2) 对数尺度 MSE 在降水上不满足 A2 / A10。"""
    print("\n=== 2) 被否决：对数尺度 MSE + 因果基线 τ² ===")
    O = _make_precip()
    lag = np.concatenate([np.full(24, np.nan), O[:-24]])
    m = ~np.isnan(lag)
    tau2 = _log_mse(lag[m], O[m])
    cases = {"F≡O（完美）": O, "F≡B（基线，应为 0）": lag, "F≡0（永远报晴）": np.zeros_like(O),
             "F≡0.1mm": np.full_like(O, 0.1), "F≡O×2（过度报雨）": O * 2,
             "F≡气候均值": np.full_like(O, O.mean())}
    print(f"  {'策略':22} {'ℓ':>9} {'PQS':>8}")
    for name, F in cases.items():
        F = F[m]
        l = _log_mse(F, O[m])
        print(f"  {name:22} {l:>9.5f} {100 * (1 - l / tau2):>+8.2f}")
    print("  ⇒ F≡0 与 F≡气候均值 都拿到接近 +50；F≡O×2 反而拿到 +81.5")
    print("  ⇒ A2（免费基线=0）与 A10（过报应被罚）同时被违反。")


def show_frontier_tau_breaks_ledger():
    """3) τ² 取"业界前沿"时账本不闭合。"""
    print("\n=== 3) 被否决：把 τ² 定义为'业界前沿'（min over sources）===")
    alpha = 0.5
    tau2_T, tau2_P = 3.0, 0.05
    e = rng.normal(0.8, 1.2, 5000)
    E_T = float(np.mean(e ** 2)) / tau2_T
    E_P = 0.032 / tau2_P
    pqs = 100 * (1 - (alpha * E_T + (1 - alpha) * E_P))
    R_T, R_P = 100 * E_T, 100 * E_P
    P0_T = 100 * 0.2 ** 2 / tau2_T
    P0_P = 100 * (np.log1p(0.1 / 5.0) ** 2) / tau2_P
    lhs = 100 - pqs
    rhs = alpha * (R_T + P0_T) + (1 - alpha) * (R_P + P0_P)
    print(f"  100−PQS={lhs:.6f}   账单={rhs:.6f}   差={abs(lhs - rhs):.3f}")
    print("  ⇒ 差值不为零（约 1），且完美源的 E=0 < P0 ⇒ P0 变负贡献。账本崩。")
    print("  ⇒ 结论：τ 只能由观测决定，不能由任何源决定（A4 也要求这一点）。")


if __name__ == "__main__":
    show_v9_brier_dilemma()
    show_logmse_fails()
    show_frontier_tau_breaks_ledger()
