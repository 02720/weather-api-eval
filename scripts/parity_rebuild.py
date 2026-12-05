"""在**不修改仓库块缓存**的前提下，生成一份带逐档 2×2 计数的对照块缓存。

为什么需要它
============
`skill-v10` 的降水维用严格有界的列联表效用

    u_k = (h_k − fa_k) / (h_k + mi_k + fa_k)

它需要**逐阈值**的 `(h, fa, mi)`。而仓库已归档的 38 个块文件（schema 6）里，
`p.v9` 只存了聚合后的 `occ_loss` / `occ_ref`——注意 `occ_ref = (h+mi)/n` 是
「永远报晴」的误分类率，**不是事件数**，无法从中还原 `(h, fa, mi)`。
实测 11785 个格**全部缺失**，直接双跑会得到 0 个合格源。

`skill-v10` 的改动已把 `occ` 加进 `_v9_precip_stats` 并把 `_BLOCK_SCHEMA` 升到
7；但**重算会改写 38 个被 git 跟踪的数据文件**。本脚本把结果写到临时目录，
用途只有一个：证明 v10 的度量在真实数据上算得出来、且性质成立。

用法：
    python scripts/parity_rebuild.py --out <临时目录>

产物：`<临时目录>/blocks/*.json`（schema 7），可直接喂给
`parity_v9_v10.py --blocks <临时目录>/blocks`。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="输出目录（临时目录）")
    ap.add_argument("--leads", type=int, default=16)
    ap.add_argument("--daily-offset", type=int, default=16)
    ap.add_argument("--block-days", type=int, default=7)
    args = ap.parse_args(argv)

    from weather_eval import evaluate as ev
    from weather_eval import storage as _storage

    # **绝不写仓库缓存**：`_block_panel` 在返回前会把每块 `_storage.save_block_cells`
    # 写回 data/metrics/blocks。本脚本的用途只是"取一份带 occ 的对照面板"，
    # 改写 38 个被 git 跟踪的数据文件是不可接受的副作用 —— 因此把保存函数
    # 临时替换成空操作（只影响本进程）。
    _orig_save = getattr(_storage, "save_block_cells", None)

    def _no_save(*_a, **_k):
        return None

    _storage.save_block_cells = _no_save
    try:
        return _run(ev, args)
    finally:
        if _orig_save is not None:
            _storage.save_block_cells = _orig_save


def _run(ev, args) -> int:

    # **必须先装载口径**：`_block_panel` 只在 v9/v10 家族下才调用
    # `_v9_precip_stats` 生成 `p.v9`（含逐档 2×2 计数）。缺省 SCORE_SCHEME 是
    # slope-v2，不装载就会拿到 p.v9=null —— 这正是第一次重建"格数 0"的原因。
    ev.apply_score_scheme("skill-v10")
    ev.apply_score_v9_params(0.10, 30, 0.50, 0.50)

    fdir = REPO / "data" / "forecasts"
    odir = REPO / "data" / "obs"
    stations = sorted(p.name for p in odir.iterdir() if p.is_dir()) if odir.exists() else []
    models: set[str] = set()
    if fdir.exists():
        for sdir in fdir.iterdir():
            if sdir.is_dir():
                models |= {p.name for p in sdir.iterdir() if p.is_dir()}
    models_l = sorted(models)
    if not stations or not models_l:
        print("缺少 data/forecasts 或 data/obs", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    obs_maps, snapshots = ev._preload(stations, models_l)
    days = sorted({t[:10] for per in obs_maps.values() for t in per})
    if not days:
        print("观测为空", file=sys.stderr)
        return 2
    from datetime import datetime
    # `collect` 吃的是**无时区**的北京时 datetime（项目内部统一去掉 tzinfo）。
    start = datetime.fromisoformat(days[0] + "T00:00")
    end = datetime.fromisoformat(days[-1] + "T23:59")
    print(f"预读 {len(stations)} 站 × {len(models_l)} 源，窗口 {days[0]}~{days[-1]} "
          f"({time.perf_counter() - t0:.0f}s)")

    hourly, daily = ev.collect(
        stations, models_l, start, end, args.leads, args.daily_offset,
        obs_maps=obs_maps, snapshots=snapshots,
        require_complete=False, require_frozen=False)
    print(f"配对记录：hourly={len(hourly):,}  daily={len(daily):,} "
          f"({time.perf_counter() - t0:.0f}s)")

    blocks = ev._seven_day_blocks(start, end, args.block_days)
    panel = ev._block_panel(
        models_l, blocks, hourly, daily,
        obs_maps=obs_maps, station_ids=stations,
        limits=(1, 2), min_sample=5,
        # thr_hourly/thr_daily 是**事件计数门槛**（标量），不是阈值数组；
        # 阈值数组由 cfg 决定，走 `apply_*` 装载。
        thr_hourly=1.0, thr_daily=1.0,
        gb_hourly=(), gb_daily=(), graded_backend=None,
        fingerprint="parity-rebuild")
    print(f"分块面板就绪：{len(panel['blocks'])} 块 ({time.perf_counter() - t0:.0f}s)")

    out = Path(args.out) / "blocks"
    out.mkdir(parents=True, exist_ok=True)
    n_occ = n_cell = 0
    for b in panel["blocks"]:
        cells = panel["cells"].get(b["key"]) or {}
        payload = {
            "schema": 7,
            "fingerprint": "parity-rebuild",
            "block": {"start": b["start"], "end": b["end"], "days": b["days"]},
            "models": models_l,
            "hourly": cells.get("hourly") or {},
            "daily": cells.get("daily") or {},
        }
        for tr in ("hourly", "daily"):
            for mv in payload[tr].values():
                for c in mv.values():
                    v = (c.get("p") or {}).get("v9") or {}
                    if v.get("n"):
                        n_cell += 1
                        if v.get("occ"):
                            n_occ += 1
        (out / f"{b['start']}_{b['end']}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"写出 {len(panel['blocks'])} 块 → {out}")
    print(f"格：{n_cell}，其中带逐档计数的：{n_occ} "
          f"({100.0 * n_occ / max(n_cell, 1):.1f}%)")
    if n_occ == 0:
        print("警告：没有任何格带 occ，v10 降水分将无法计算", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
