"""生成 skill-v10 的冻结参照 `config/reference/skill-v10.json`。

用法：
    python scripts/build_reference_v10.py --write
    python scripts/build_reference_v10.py            # 只打印，不写盘

拟合什么
========
`reference_v10.CliperSpec` 的四个量，全部**只由观测决定**（不含任何参评源）：

    ρ_ℓ  —— 逐时效的持续性系数（观测异常的 lag-ℓ 自相关）
    V₀   —— 纯气候态 `N` 的误差方差 `Var(N − O)`
    V_A  —— 起报前异常的方差 `Var(A0)`
    C    —— `Cov(N − O, A0)`（**允许为负**，这是 τ² 自动"长时效更准"的根源）

`N` 用"±7 天邻域均值（剔除当日）"的因果代理；`A0` 用"起报日前 1 天同小时的
异常"。这与 `reference_v10.climatology_n / anomaly_a0` 的口径**同一个定义**，
保证生成的文件与实际打分时用的算子一致。

A7 自检
=======
写盘前必须通过 `validate_flatness`（单调不降 + ℓ≥7 与纯气候态之差 ≤15%）。
不通过则**拒绝写盘**并以非零码退出 —— 宁可没有冻结文件（运行时退回 default
并在 meta 标注），也不要静默写一个会让长时效白送分的坏算子进去。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from weather_eval.reference_v10 import (  # noqa: E402
    CliperSpec,
    climatology_n,
    build_series,
    save_spec,
    tau2_by_lead,
    validate_flatness,
)

OBS_DIR = REPO / "data" / "obs"
DEFAULT_OUT = REPO / "config" / "reference" / "skill-v10.json"


def _load_obs() -> dict[str, dict]:
    """读 `data/obs/<station>/YYYY-MM.json` → `{station: {(day,hour): temp}}`。"""
    rows = []
    for f in sorted(glob.glob(str(OBS_DIR / "*" / "*.json"))):
        sid = Path(f).parent.name
        try:
            data = json.loads(Path(f).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        for rec in data.values():
            if not isinstance(rec, dict):
                continue
            t = rec.get("time")
            v = rec.get("temp")
            if t and v is not None:
                rows.append({"station": sid, "time": t, "value": v})
    return build_series(rows)


def _fit(series: dict, leads: int = 16, smooth_days: int = 7,
         max_lag_days: int = 16) -> CliperSpec:
    """在全部站点上做**池化**拟合（站点权重等权，与评分口径一致）。"""
    import statistics as st

    # ---- 1) ρ_ℓ：观测异常相对 N 的 lag-ℓ 自相关（逐站算再池化） ----
    rho: list[float] = []
    for lag in range(1, leads + 1):
        num = den = 0.0
        for sid, s in series.items():
            days = sorted({d for (d, _h) in s.values})
            x: list[float] = []
            y: list[float] = []
            for d0 in days:
                d1 = _plus(d0, lag)
                for h in range(24):
                    v0 = s.at(d0, h)
                    v1 = s.at(d1, h)
                    n0 = climatology_n(s, d0, h, smooth_days)
                    n1 = climatology_n(s, d1, h, smooth_days)
                    if None in (v0, v1, n0, n1):
                        continue
                    x.append(v0 - n0)
                    y.append(v1 - n1)
            if len(x) >= 30:
                mx, my = st.fmean(x), st.fmean(y)
                sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
                sxx = sum((a - mx) ** 2 for a in x)
                syy = sum((b - my) ** 2 for b in y)
                if sxx > 0 and syy > 0:
                    num += sxy / math.sqrt(sxx * syy)
                    den += 1.0
        rho.append(max(0.0, min(1.0, num / den if den else 0.0)))
    # 单调不增（数值噪声会让它抖一下，取 running min 保证物理合理）
    for i in range(1, len(rho)):
        rho[i] = min(rho[i], rho[i - 1])

    # ---- 2) V₀ / V_A / C：池化二阶矩 ----
    dev: list[float] = []      # N − O
    a0: list[float] = []       # 起报前异常
    for sid, s in series.items():
        days = sorted({d for (d, _h) in s.values})
        for d0 in days:
            prev = _plus(d0, -1)
            for h in range(24):
                v = s.at(d0, h)
                n = climatology_n(s, d0, h, smooth_days)
                if v is None or n is None:
                    continue
                dev.append(n - v)
                vp = s.at(prev, h)
                np_ = climatology_n(s, prev, h, smooth_days)
                if vp is not None and np_ is not None:
                    a0.append(vp - np_)
    if not dev:
        raise SystemExit("观测不足，无法拟合（检查 data/obs）")
    md = st.fmean(dev)
    var_clim = st.fmean([(d - md) ** 2 for d in dev])
    var_anom = st.fmean([a * a for a in a0]) if a0 else 0.0
    if a0:
        ma = st.fmean(a0)
        cov = st.fmean([(d - md) * (a - ma) for d, a in zip(dev[:len(a0)], a0)])
    else:
        cov = 0.0
    return CliperSpec(
        rho_by_lead=tuple(rho), var_clim=float(var_clim),
        var_anomaly=float(var_anom), cov_dev_anom=float(cov),
        source="fit:data/obs (pooled, causal ±%dd neighbourhood)" % smooth_days)


def _plus(day: str, delta: int) -> str:
    from datetime import date, timedelta
    return (date.fromisoformat(day) + timedelta(days=delta)).isoformat()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="写盘（默认只打印）")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--leads", type=int, default=16)
    args = ap.parse_args(argv)

    series = _load_obs()
    if not series:
        print("数据目录为空：data/obs", file=sys.stderr)
        return 2
    spec = _fit(series, leads=args.leads)
    chk = validate_flatness(spec)
    print("站点:", ", ".join(sorted(series)))
    print("rho_by_lead:", [round(x, 4) for x in spec.rho_by_lead])
    print(f"V0={spec.var_clim:.4f}  V_A={spec.var_anomaly:.4f}  C={spec.cov_dev_anom:.4f}")
    print("tau2_by_lead:", [round(t, 3) for t in tau2_by_lead(spec)])
    print(f"A7: ok={chk['ok']} monotone={chk['monotone']} "
          f"max_rel_gap={chk['max_rel_gap']:.4f}")
    if not chk["ok"]:
        print(f"A7 未通过：{chk['reason']} ⇒ 拒绝写盘", file=sys.stderr)
        return 1
    if args.write:
        p = Path(args.out)
        dg = save_spec(spec, p)
        print(f"已写 {p}  digest={dg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
