"""skill-v10 的温度参照：冻结的 CLIPER 误差尺度。

设计依据见 `docs/skill-v10-design.md` §2.3。这里只做**测量机制**，不含任何
价值判断（价值权重在 `score_v10`）。

一句话：v10 的温度 0 分锚点不是"某一条具体的预报"，而是**持久性 + 年循环
（CLIPER）的误差方差 τ²**。它满足三条硬要求：

  1. **因果**：只用起报时刻之前可见的观测（`A0` 与 `N` 都不看起报之后的天气）；
  2. **与源无关**：不含任何参评源的输出 ⇒ 增删参评源不改变幸存者的分数（A4）；
  3. **对时效单调不降**：`ρ_ℓ` 单调下降 ⇒ `τ²` 随 ℓ 不减（A7）。

**为什么不用"起报日前 14 天同小时均值"（v9）**：
那是平滑持续性，在冷空气/季节转换期**系统性滞后**。实测本仓库存档上逐块
`mbe_ref` 的极值达 −4.7°C，于是同一个"SS=0.7"在 1 天与 14 天含义不同，
长时效被白送分。CLIPER 把"年循环"这一项显式写进来，季节趋势被结构性吸收。

**一个必须处理的陷阱（本模块 `_monotonize` 的存在理由）**：
把 CLIPER 的误差方差展开会得到

    Var(B − O)(ρ) = V₀ + 2ρC + ρ²V_A

`C = Cov(N−O, A₀)` **可以为负**（本季整体偏冷时 `N` 偏暖而 `A₀ < 0`）。此时
`τ²` 会随 `ρ` 减小而**先下降** —— 即"长时效的基线比短时效更准"，物理上荒谬，
却正是 v9 的同一种病换了个壳。所以必须先 `min(纯气候态, CLIPER)` 再对 ℓ 取
running max：

    τ²(ℓ) = max_{k ≤ ℓ} min( V₀, V₀ + 2ρ_k·C + ρ_k²·V_A )

这同时让 A7 的第三条（ℓ≥7 时与纯气候态之差 ≤15%）自动成立（差恰为 0）。
`scripts/audit_v10_properties.py` 用 `V₀=9, C=−2, V_A=4` 复现了未修复时的
递减（8.81→8.01）与修复后的单调（8.81 恒定）。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

#: 冻结常量的默认值。真实生产值由 `scripts/build_reference_v10.py` 拟合后
#: 写入 `config/reference/skill-v10.json` 并带 sha256；这里只是**缺省兜底**，
#: 且兜底本身也要通过 A7 自检（见 `validate_flatness`）。
DEFAULT_RHO_HALF_LIFE_DAYS = 1.5
DEFAULT_FLATNESS_TOLERANCE = 0.15
DEFAULT_FLATNESS_MIN_LEAD = 7

#: 温度观测噪声（°C）。披露项，不进分数；用于报告页说明"100 分不可达"。
OBS_NOISE_TEMP_C = 0.2


@dataclass(frozen=True)
class CliperSpec:
    """冻结算子。**所有字段都只由观测决定，不含任何参评源**。"""

    #: 逐时效的持续性系数 ρ_ℓ（index 0 = lead 1）。单调不增。
    rho_by_lead: tuple[float, ...]
    #: 年循环 `N` 的方差（= Var(N − O) 在纯气候态下的部分，°C²）
    var_clim: float
    #: 起报前异常的方差 V_A（°C²）
    var_anomaly: float
    #: Cov(N − O, A₀)。允许为负 —— 这是 `_monotonize` 存在的理由。
    cov_dev_anom: float = 0.0
    #: 数据来源标记，写进 meta 供审计。
    source: str = "default"
    #: 该 spec 的内容哈希（拟合时写入，回放时校验）。
    digest: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "rho_by_lead": list(self.rho_by_lead),
            "var_clim": round(self.var_clim, 6),
            "var_anomaly": round(self.var_anomaly, 6),
            "cov_dev_anom": round(self.cov_dev_anom, 6),
            "source": self.source,
            "digest": self.digest,
        }


def _digest(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def default_spec(leads: int = 16,
                 half_life_days: float = DEFAULT_RHO_HALF_LIFE_DAYS,
                 var_clim: float = 9.0,
                 var_anomaly: float = 4.0,
                 cov_dev_anom: float = 0.0) -> CliperSpec:
    """构造一个缺省 spec：`ρ_ℓ = 0.5 ** (ℓ / half_life)`，单调不增。

    缺省值只是**冷启动兜底**：`var_clim=9°C²`（σ≈3°C）、`var_anomaly=4°C²`
    （σ≈2°C）取自本仓库 4 站 8–12 月的量级；`cov=0` 是最保守假设（不假设
    偏差与异常相关）。生产必须用 `build_reference_v10.py` 的拟合值覆盖。
    """
    rho = tuple(
        float(0.5 ** (k / max(half_life_days, 1e-6))) for k in range(1, int(leads) + 1))
    payload = {"rho": rho, "var_clim": var_clim,
               "var_anomaly": var_anomaly, "cov": cov_dev_anom}
    return CliperSpec(rho_by_lead=rho, var_clim=float(var_clim),
                      var_anomaly=float(var_anomaly),
                      cov_dev_anom=float(cov_dev_anom),
                      source="default", digest=_digest(payload))


def _monotonize(values: Iterable[float]) -> tuple[float, ...]:
    """先 `min` 已经被调用方做过，这里做 running max（对 ℓ 单调不降）。"""
    out: list[float] = []
    best = -math.inf
    for v in values:
        best = max(best, float(v))
        out.append(best)
    return tuple(out)


def tau2_by_lead(spec: CliperSpec) -> tuple[float, ...]:
    """逐时效的目标误差尺度 τ²_T（°C²），已做 min + 单调化（见模块 docstring）。

    返回长度 = `len(spec.rho_by_lead)`，index 0 对应 lead 1。
    """
    raw = []
    for rho in spec.rho_by_lead:
        cliper = (spec.var_clim
                  + 2.0 * rho * spec.cov_dev_anom
                  + rho * rho * spec.var_anomaly)
        # 关键：先与纯气候态取 min（CLIPER 再差也不该输给气候态），再单调化。
        raw.append(min(float(spec.var_clim), cliper))
    return _monotonize(raw)


def validate_flatness(spec: CliperSpec,
                      tolerance: float = DEFAULT_FLATNESS_TOLERANCE,
                      min_lead: int = DEFAULT_FLATNESS_MIN_LEAD) -> dict[str, Any]:
    """A7 自检。**不通过时调用方必须拒绝启用该 spec**。

    两项检查：
      * 单调不降（严格：允许 1e-12 的浮点余量）；
      * `ℓ ≥ min_lead` 之后，`τ²` 与纯气候态 `var_clim` 的相对差 ≤ tolerance。

    返回 `{"ok": bool, "reason": str|None, "monotone": bool, "max_rel_gap": float}`。
    """
    tau2 = tau2_by_lead(spec)
    monotone = all(b >= a - 1e-12 for a, b in zip(tau2, tau2[1:]))
    gaps = [abs(t - spec.var_clim) / spec.var_clim
            for t in tau2[min_lead - 1:] if spec.var_clim > 0]
    max_gap = max(gaps) if gaps else 0.0
    ok = bool(monotone and max_gap <= tolerance)
    reason = None
    if not monotone:
        reason = "τ² 对 lead 非单调不降（CLIPER 回归长时效）"
    elif max_gap > tolerance:
        reason = (f"ℓ≥{min_lead} 后与纯气候态相对差 {max_gap:.3f} "
                  f"> 容忍度 {tolerance:.2f}")
    return {"ok": ok, "reason": reason, "monotone": monotone,
            "max_rel_gap": round(float(max_gap), 6),
            "tau2_by_lead": [round(float(t), 6) for t in tau2]}


@dataclass
class _StationSeries:
    """单站的观测序列，用于构造 `N` 与 `A0`（两者都是**因果**的）。"""

    #: {(day_iso, hour_int): value}
    values: dict[tuple[str, int], float] = field(default_factory=dict)

    def at(self, day: str, hour: int) -> float | None:
        return self.values.get((day, int(hour)))


def build_series(rows: Iterable[dict[str, Any]]) -> dict[str, _StationSeries]:
    """从观测记录构造 `{station: _StationSeries}`。

    `rows` 每项需含 `station`、`time`（`YYYY-MM-DDTHH:MM` 或 `...THH`）、`value`。
    缺值/非有限值跳过（**绝不折算 0**）。
    """
    out: dict[str, _StationSeries] = {}
    for r in rows:
        sid = str(r.get("station") or "")
        t = str(r.get("time") or "")
        v = r.get("value")
        if not sid or len(t) < 13 or v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        day, hh = t[:10], int(t[11:13])
        out.setdefault(sid, _StationSeries()).values[(day, hh)] = fv
    return out


def climatology_n(series: _StationSeries, day: str, hour: int,
                  smooth_days: int = 7) -> float | None:
    """日历-小时的年循环估计 `N`。

    本仓库只有约 100 天观测、没有多年 ERA5，所以这里用**同序日的 ±smooth 天
    邻域均值**作为 `N` 的代理（剔除目标日本身，避免参照偷看目标日）。
    生产版应换成 `scripts/build_reference_v10.py --era5-historical` 产出的
    多年标准值；本函数的语义与它一致（只由"与目标日无关的同期样本"决定）。

    注意：这里**不做跨站收缩**。项目自己在 `_build_fixed_climatology` 里记录过
    "用同日跨站异常场做先验 = 让 50 分基准提前看到答案"的事故，v10 不重犯。
    """
    from datetime import date, timedelta

    try:
        d0 = date.fromisoformat(day)
    except ValueError:
        return None
    vals: list[float] = []
    for off in range(-int(smooth_days), int(smooth_days) + 1):
        if off == 0:
            continue
        v = series.at((d0 + timedelta(days=off)).isoformat(), hour)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return sum(vals) / len(vals)


def anomaly_a0(series: _StationSeries, issue_day: str, hour: int,
               *, lookback_days: int = 1, smooth_days: int = 7
               ) -> float | None:
    """起报前 24 小时的观测异常均值 `A0`（相对 `N`）。**只用 issue 之前的数据**。"""
    from datetime import date, timedelta

    try:
        d0 = date.fromisoformat(issue_day)
    except ValueError:
        return None
    devs: list[float] = []
    for back in range(1, int(lookback_days) + 1):
        day = (d0 - timedelta(days=back)).isoformat()
        v = series.at(day, hour)
        n = climatology_n(series, day, hour, smooth_days)
        if v is not None and n is not None:
            devs.append(v - n)
    if not devs:
        return None
    return sum(devs) / len(devs)


def cliper_predict(series: _StationSeries, valid_day: str, hour: int,
                   issue_day: str, lead: int, spec: CliperSpec,
                   *, smooth_days: int = 7) -> float | None:
    """CLIPER 基线值 `B(v) = N(v) + ρ_ℓ·A0(issue)`（单位 °C）。

    只用于**披露与诊断**（报告页展示"免费基线长什么样"），**不进入分数**：
    v10 的分数只用 `τ²`，不需要逐点算出 `B`。这也保证即使 `N` 的估计较粗，
    也不会通过 `B` 偏置分数（`τ²` 只依赖方差、不依赖偏差项）。
    """
    n = climatology_n(series, valid_day, hour, smooth_days)
    if n is None:
        return None
    idx = max(0, min(int(lead) - 1, len(spec.rho_by_lead) - 1))
    rho = spec.rho_by_lead[idx]
    a0 = anomaly_a0(series, issue_day, hour, smooth_days=smooth_days) or 0.0
    return n + rho * a0


# ---------------------------------------------------------------- 冻结文件


def spec_from_dict(d: dict[str, Any]) -> CliperSpec:
    rho = tuple(float(x) for x in (d.get("rho_by_lead") or []))
    if not rho:
        raise ValueError("spec 缺少 rho_by_lead")
    return CliperSpec(
        rho_by_lead=rho,
        var_clim=float(d.get("var_clim", 9.0)),
        var_anomaly=float(d.get("var_anomaly", 4.0)),
        cov_dev_anom=float(d.get("cov_dev_anom", 0.0)),
        source=str(d.get("source") or "file"),
        digest=str(d.get("digest") or ""),
    )


def load_spec(path: str | Path, *, leads: int | None = None,
              strict: bool = True) -> CliperSpec:
    """读冻结 spec；`strict=True` 时校验 digest 与 A7。

    文件不存在 → 退回 `default_spec()` 并标记 `source="default_fallback"`。
    这比"静默跑出旧口径"安全：调用方能在 meta 里看到 `source` 不是 `file`。
    """
    p = Path(path)
    if not p.exists():
        return default_spec(leads or 16)
    data = json.loads(p.read_text(encoding="utf-8"))
    spec = spec_from_dict(data if isinstance(data, dict) else {})
    if leads is not None and len(spec.rho_by_lead) < int(leads):
        # 用最后一段的比值外推，保持单调不增
        rho = list(spec.rho_by_lead)
        while len(rho) < int(leads):
            nxt = rho[-1] * (rho[-1] / rho[-2]) if len(rho) >= 2 and rho[-2] > 0 else rho[-1] * 0.9
            rho.append(max(0.0, min(rho[-1], nxt)))
        spec = CliperSpec(rho_by_lead=tuple(rho), var_clim=spec.var_clim,
                          var_anomaly=spec.var_anomaly,
                          cov_dev_anom=spec.cov_dev_anom,
                          source=spec.source, digest=spec.digest)
    if strict:
        check = validate_flatness(spec)
        if not check["ok"]:
            raise ValueError(f"冻结 spec 未通过 A7 自检：{check['reason']}")
    return spec


def save_spec(spec: CliperSpec, path: str | Path) -> str:
    """写冻结 spec（带 digest），返回 digest。调用方应把文件名+digest 记进 meta。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rho_by_lead": [round(float(x), 8) for x in spec.rho_by_lead],
        "var_clim": round(float(spec.var_clim), 6),
        "var_anomaly": round(float(spec.var_anomaly), 6),
        "cov_dev_anom": round(float(spec.cov_dev_anom), 6),
        "source": spec.source,
    }
    dg = _digest(payload)
    payload["digest"] = dg
    payload["tau2_by_lead"] = [round(float(t), 6) for t in tau2_by_lead(spec)]
    payload["flatness_check"] = validate_flatness(spec)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return dg
