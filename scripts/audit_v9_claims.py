"""复核三份报告的关键数字（只读，不改仓库）。

用法：cd <repo> && python <this file>
"""
from __future__ import annotations

import glob
import json
import math
import pathlib

REPO = str(pathlib.Path(__file__).resolve().parents[1])


def load_report():
    return json.load(open(f"{REPO}/reports/eval_all.json"))["report"]


def block_files():
    return sorted(glob.glob(f"{REPO}/data/metrics/blocks/*.json"))


def v9_board():
    rows = [r for r in load_report()["leaderboards"]["all"] if r.get("score") is not None]
    rows.sort(key=lambda r: -r["score"])
    print("=== v9 总榜（32 家合格）===")
    print(f"{'rk':>3} {'model':28} {'C':>6} {'T':>6} {'P':>6} {'cov':>5} {'inR':>6} {'ss_t':>6} {'ss_p':>6}")
    for r in rows:
        print(f"{r.get('rk'):>3} {r['model'][:28]:28} {r['score']:6.2f} "
              f"{(r.get('temp_score') or 0):6.2f} {(r.get('precip_score') or 0):6.2f} "
              f"{(r.get('coverage') or 0):5.2f} {(r.get('in_range_score') or 0):6.2f} "
              f"{(r.get('ss_t') or 0):6.3f} {(r.get('ss_p') or 0):6.3f}")
    return rows


def precip_sign_split(rows):
    """F2 复核：晴雨项 SS>0 的源数 vs 雨量项 SS>0 的源数。"""
    occ = [r for r in rows if (r.get("loss_ratio_occ") is not None)]
    amt = [r for r in rows if (r.get("loss_ratio_amt") is not None)]
    print("\n=== 降水两项方向 ===")
    print(f"晴雨项 loss_ratio_occ<1（比参照好）的源: {sum(1 for r in occ if r['loss_ratio_occ'] < 1)}/{len(occ)}")
    print(f"雨量项 loss_ratio_amt<1（比参照好）的源: {sum(1 for r in amt if r['loss_ratio_amt'] < 1)}/{len(amt)}")
    mid = [r["loss_ratio_occ"] for r in occ if r["loss_ratio_occ"] is not None]
    mid.sort()
    print(f"晴雨项 loss_ratio_occ 中位数: {mid[len(mid)//2]:.3f}")
    mad = [r["loss_ratio_amt"] for r in amt if r["loss_ratio_amt"] is not None]
    mad.sort()
    print(f"雨量项 loss_ratio_amt 中位数: {mad[len(mad)//2]:.3f}")


def alpha_share(rows):
    """F5 复核：综合分方差里温度/降水份额。"""
    def var(xs):
        m = sum(xs) / len(xs)
        return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)

    T = [r["temp_score"] for r in rows]
    P = [r["precip_score"] for r in rows]
    C = [r["score"] for r in rows]
    vT, vP, vC = var(T), var(P), var(C)
    cov = sum((t - sum(T) / len(T)) * (p - sum(P) / len(P)) for t, p in zip(T, P)) / (len(T) - 1)
    print("\n=== 综合分方差份额（全榜，含覆盖惩罚）===")
    print(f"VarT={vT:.1f} VarP={vP:.1f} Cov={cov:.1f} VarC={vC:.1f}")
    print(f"份额: T {(0.25*vT)/vC*100:.0f}%  P {(0.25*vP)/vC*100:.0f}%  cov {(2*0.25*cov)/vC*100:.0f}%")
    print(f"sd(T)={math.sqrt(vT):.2f} sd(P)={math.sqrt(vP):.2f} sd(C)={math.sqrt(vC):.2f}")


def lead_weight_audit():
    """F8 复核：时效名义权重占总人口的比例。"""
    lw = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.7, 5: 0.7, 6: 0.7, 7: 0.7,
          8: 0.4, 9: 0.4, 10: 0.4, 11: 0.4, 12: 0.4, 13: 0.4, 14: 0.4,
          15: 0.2, 16: 0.2}
    tot = sum(lw.values())
    near = sum(v for k, v in lw.items() if k <= 3) / tot
    mid = sum(v for k, v in lw.items() if 4 <= k <= 7) / tot
    far = sum(v for k, v in lw.items() if k >= 8) / tot
    print("\n=== 时效名义权重份额 ===")
    print(f"1-3d {near*100:.0f}%  4-7d {mid*100:.0f}%  8-16d {far*100:.0f}%")


def ref_by_lead():
    """参照退化复核：逐 lead 的参照 rmse 与模型 rmse（全源等权汇总）。"""
    by = {}
    for f in block_files():
        b = json.load(open(f))
        for m, mv in (b.get("hourly") or {}).items():
            for lead, c in mv.items():
                t = c.get("t") or {}
                r = t.get("ref") or {}
                if not t.get("n") or not r.get("rmse_ref") or not t.get("rmse"):
                    continue
                d = by.setdefault(int(lead), {"n": 0.0, "ref2": 0.0, "m2": 0.0})
                d["n"] += t["n"]
                d["ref2"] += r["rmse_ref"] ** 2 * t["n"]
                d["m2"] += t["rmse"] ** 2 * t["n"]
    print("\n=== 逐 lead 参照与模型（小时轨，全源汇总）===")
    print(f"{'lead':>4} {'ref_rmse':>9} {'model_rmse':>11} {'SS=1-m2/r2':>11}")
    for lead in sorted(by)[:16]:
        d = by[lead]
        ref = math.sqrt(d["ref2"] / d["n"])
        mod = math.sqrt(d["m2"] / d["n"])
        print(f"{lead:>4} {ref:>9.2f} {mod:>11.2f} {1 - d['m2']/d['ref2']:>11.3f}")


def effective_threshold_weights():
    """F3 复核：小时阈值有效权重（用块缓存的 occ_loss/occ_ref 无法拆档，
    改用事件基率近似 + 报告页无法拆档，因此这里给出下界口径说明）。"""
    print("\n=== 阈值有效权重（本次复核无法从块缓存逐档拆分，需重算）===")
    print("说明：块缓存的 p.v9 只有聚合后的 occ_loss/occ_ref，没有逐档 occ_terms；"
          "三份报告的有效权重表均来自重新配对（复算脚本不在仓库内），本次未独立复核。")


def main():
    rows = v9_board()
    precip_sign_split(rows)
    alpha_share(rows)
    lead_weight_audit()
    ref_by_lead()
    effective_threshold_weights()


if __name__ == "__main__":
    main()
