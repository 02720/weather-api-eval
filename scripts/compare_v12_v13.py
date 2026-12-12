"""并排对照 skill-v12 与 skill-v13（只读块缓存，不改任何生产数据）。

用法：
    python scripts/compare_v12_v13.py            # 用 data/metrics/blocks 的 7 天块
    python scripts/compare_v12_v13.py --json out.json

输出（stdout）：
  * 两榜的分数跨度 / 标准差 / 档位数 / champion_pct 合计；
  * 与"原始池化温度 MSE"的秩相关（测量是否引入噪声）；
  * 奇数块 vs 偶数块的分半可复现性（排序是否可复现）；
  * corr(综合分, 覆盖率)（覆盖是否偷偷抬高实力分）。

这些数字就是 `SCORING.md §18`、`docs/skill-v13-first-principles.md §7` 里
引用的实测值（15 个 7 天块、33 源，2026-08-24 ～ 12-06）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from weather_eval.score_v12 import V12Config, score_panel as v12_panel  # noqa: E402
from weather_eval.score_v13 import (  # noqa: E402
    V13Config, _temp_cells, score_panel as v13_panel)


def load_blocks(pattern: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if d.get("block", {}).get("days") == 7 and d.get("hourly"):
            out.append(d)
    return out


def make_panel(blocks: list[dict]) -> dict:
    cells, bl = {}, []
    for b in blocks:
        k = f"{b['block']['start']}_{b['block']['end']}"
        bl.append({"key": k, "start": b["block"]["start"],
                   "end": b["block"]["end"], "days": b["block"]["days"]})
        cells[k] = {"hourly": b["hourly"], "daily": b["daily"]}
    return {"blocks": bl, "cells": cells}


def spearman(a: list[float], b: list[float]) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def raw_temp_mse(panel: dict, models: list[str]) -> dict[str, float]:
    """参照量：池化到 (源, 分量) 的 lead 加权 MSE（不含任何参照扣除）。"""
    cfg = V13Config()
    out: dict[str, list[float]] = {}
    for name, track, part in (("t_hourly", "hourly", None),
                              ("t_max", "daily", "max"),
                              ("t_min", "daily", "min")):
        raw = _temp_cells(panel, models, track, part, 16, cfg.min_sample)
        lead = cfg.lead_weights(raw["loss"].shape[2])
        for i, m in enumerate(models):
            ok = np.isfinite(raw["loss"][i])
            if not ok.any():
                continue
            w = np.where(ok, lead[None, :], 0.0)
            out.setdefault(m, []).append(
                float(np.nansum(np.where(ok, raw["loss"][i], 0) * w)
                      / np.nansum(w)))
    return {m: float(np.mean(v)) for m, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="data/metrics/blocks/*.json")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--json")
    args = ap.parse_args()

    blocks = load_blocks(args.blocks)
    if not blocks:
        print("没有可用的 7 天块", file=sys.stderr)
        return 2
    models = list(blocks[0]["models"])
    panel = make_panel(blocks)
    cfg13 = V13Config(bootstrap_runs=args.runs)
    cfg12 = V12Config(bootstrap_runs=args.runs)

    v12 = v12_panel(panel, models, 16, 16, cfg12,
                    design_models=models, bootstrap=True)
    v13 = v13_panel(panel, models, 16, 16, cfg13,
                    design_models=models, bootstrap=True)

    def col(out: dict, key: str = "score") -> dict[str, float]:
        return {m: out["boards"]["all"][m][key]
                for m in models if out["boards"]["all"][m].get(key) is not None}

    a, b = col(v12), col(v13)
    common = [m for m in models if m in a and m in b]
    res: dict = {"n_blocks": len(blocks), "n_sources": len(common)}

    for tag, d in (("v12", a), ("v13", b)):
        vals = [d[m] for m in common]
        res[tag] = {
            "spread": round(max(vals) - min(vals), 2),
            "sd": round(float(np.std(vals)), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }
    res["v12"]["champion_pct_sum"] = round(sum(
        v12["boards"]["all"][m].get("champion_pct") or 0 for m in common), 1)
    res["v13"]["champion_pct_sum"] = round(sum(
        v13["boards"]["all"][m].get("champion_pct") or 0 for m in common), 1)
    res["v12"]["n_tiers"] = len({v12["boards"]["all"][m].get("tier")
                                for m in common} - {None})
    res["v13"]["n_tiers"] = len({v13["boards"]["all"][m].get("tier")
                                for m in common} - {None})

    # 与原始温度 MSE 的秩相关（取负号：MSE 越小越好）
    rmse = raw_temp_mse(panel, models)
    ks = [m for m in common if m in rmse]
    res["rank_corr_with_raw_temp_mse"] = {
        "v12": round(spearman([a[m] for m in ks], [-rmse[m] for m in ks]), 3),
        "v13": round(spearman([b[m] for m in ks], [-rmse[m] for m in ks]), 3),
    }

    # 分半可复现性（奇数块 vs 偶数块）
    odd, even = make_panel(blocks[0::2]), make_panel(blocks[1::2])
    h1_12 = col(v12_panel(odd, models, 16, 16, cfg12, design_models=models,
                         bootstrap=False))
    h2_12 = col(v12_panel(even, models, 16, 16, cfg12, design_models=models,
                         bootstrap=False))
    h1_13 = col(v13_panel(odd, models, 16, 16, cfg13, design_models=models,
                         bootstrap=False))
    h2_13 = col(v13_panel(even, models, 16, 16, cfg13, design_models=models,
                         bootstrap=False))

    def split_corr(x: dict, y: dict) -> float:
        ks2 = [m for m in models if m in x and m in y]
        return round(spearman([x[m] for m in ks2], [y[m] for m in ks2]), 3)

    res["split_half_rank_corr"] = {"v12": split_corr(h1_12, h2_12),
                                   "v13": split_corr(h1_13, h2_13)}

    # 覆盖是否偷偷抬高实力
    cov12 = [v12["boards"]["all"][m].get("coverage") or 0 for m in common]
    cov13 = [v13["boards"]["all"][m].get("coverage") or 0 for m in common]
    res["corr_score_coverage"] = {
        "v12": round(float(np.corrcoef([a[m] for m in common], cov12)[0, 1]), 3),
        "v13": round(float(np.corrcoef([b[m] for m in common], cov13)[0, 1]), 3),
    }
    res["rank_corr_v12_vs_v13"] = round(
        spearman([a[m] for m in common], [b[m] for m in common]), 3)

    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
