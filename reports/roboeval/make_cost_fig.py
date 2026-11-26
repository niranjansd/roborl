"""H200 training cost scenarios for the RoboEval reproduction (learnrl).  python3 -I make_cost_fig.py

Prices: fetched 2026-11-24 (AWS price feeds, AWS Capacity Block page, Vantage spot averages, Anyscale pricing-detail).
Hours: paper (~600 trainer GPU-hours, 1x H200 to step 42k then 8x B300, ~9 days, generic loop ~2 days) plus the
assumptions named below. Every assumption is a constant at the top so the table can be re-run.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "roboeval"  # figures and data live outside the repo

# ── prices, USD per 8x H200 instance-hour (p5e/p5en.48xlarge; AWS sells no smaller H200 size) ──
OD = 63.296  # on-demand p5e/p5en, us-east-2 (p5en also us-east-1, us-west-2)
CB = 54.924  # Capacity Block p5e, us-east-2 / us-west-2; whole days, paid upfront
SPOT = 30.65  # spot average p5e us-east-2 (Vantage); interruptible
ANY_FEE = 85.4496 * 0.185  # Anyscale BYOC fee: 85.45 AC/inst-h x ~$0.185/AC (A100 ratio; NOT a published H200 rate)
ANY = OD + ANY_FEE
ONE_GPU = (3.59, 5.29)  # 1x H200 elsewhere (RunPod community / secure), reference only

# ── hours ──
SETUP_H = 2.0  # env build + 96 GB demo download + store conversion on the rented box (my estimate)
BC_GPU_H = (20.0, 60.0)  # L2 BC on the demos, H200 GPU-hours (my guess; the paper reports no BC run)
L3_H = 48.0  # generic RL loop to ~0.85: ~2 days, 1 trainer GPU (paper)
# full recipe: 600 GPU-h = 24*T1 + 192*T2 with T1 + T2 = trainer days (7 if the last 2 of 9 days were search only, 9 if not)


def split(train_days):
    t2 = (600 - 24 * train_days) / (192 - 24)
    return train_days - t2, t2  # days on 1x H200, days on 8x B300


B300_TO_H200 = (2.0, 2.5)  # one B300-hour ~ this many H200-hours (ratio of BF16 peak; assumption)


def l4():
    lo1, lo2 = split(7.0)  # 4.43 d on 1 GPU, 2.57 d on 8 B300
    hi1, hi2 = split(9.0)  # 6.71 d, 2.29 d
    p1_days = (lo1, hi1)
    b300_gpu_h = (hi2 * 192, lo2 * 192)  # 439 .. 494
    p2_inst_h = (b300_gpu_h[0] * B300_TO_H200[0] / 8, b300_gpu_h[1] * B300_TO_H200[1] / 8)
    return p1_days, b300_gpu_h, p2_inst_h


def main():
    rows = []
    # L2: BC data-parallel on all 8 GPUs of one box
    inst = [g / 8 + SETUP_H for g in BC_GPU_H]
    rows.append(("L2 · BC baseline", "AWS on-demand", [h * OD for h in inst]))
    rows.append(("L2 · BC baseline", "AWS Capacity Block", [24 * CB, 24 * CB]))
    rows.append(("L2 · BC baseline", "AWS spot", [h * SPOT for h in inst]))
    rows.append(("L2 · BC baseline", "Anyscale on AWS (est.)", [h * ANY for h in inst]))
    rows.append(("L2 · BC baseline", "1x H200 elsewhere (ref.)",
                 [(BC_GPU_H[0] + SETUP_H) * ONE_GPU[0], (BC_GPU_H[1] + SETUP_H) * ONE_GPU[1]]))
    # L3: one trainer GPU for 2 days, but AWS rents 8
    h = L3_H + SETUP_H
    rows.append(("L3 · 2-day RL loop", "AWS on-demand", [h * OD] * 2))
    rows.append(("L3 · 2-day RL loop", "AWS Capacity Block", [2 * 24 * CB, 3 * 24 * CB]))
    rows.append(("L3 · 2-day RL loop", "AWS spot", [h * SPOT] * 2))
    rows.append(("L3 · 2-day RL loop", "Anyscale on AWS (est.)", [h * ANY] * 2))
    rows.append(("L3 · 2-day RL loop", "1x H200 elsewhere (ref.)", [h * ONE_GPU[0], h * ONE_GPU[1]]))
    # L4 all on one 8x H200 box: phase 1 (1 GPU busy) + phase 2 (8 GPUs)
    p1_days, b300, p2_inst = l4()
    box_h = [p1_days[0] * 24 + p2_inst[0] + SETUP_H, p1_days[1] * 24 + p2_inst[1] + SETUP_H]
    rows.append(("L4 · full recipe, one AWS box", "AWS on-demand", [x * OD for x in box_h]))
    rows.append(("L4 · full recipe, one AWS box", "AWS Capacity Block",
                 [np.ceil(x / 24) * 24 * CB for x in box_h]))
    rows.append(("L4 · full recipe, one AWS box", "Anyscale on AWS (est.)", [x * ANY for x in box_h]))
    # L4 hybrid: phase 1 on a 1-GPU H200 elsewhere, phase 2 on AWS
    p1 = [p1_days[0] * 24 * ONE_GPU[0], p1_days[1] * 24 * ONE_GPU[1]]
    p2h = [p2_inst[0] + SETUP_H, p2_inst[1] + SETUP_H]
    rows.append(("L4 · hybrid: phase 1 on 1 GPU elsewhere", "AWS on-demand", [p1[0] + p2h[0] * OD, p1[1] + p2h[1] * OD]))
    rows.append(("L4 · hybrid: phase 1 on 1 GPU elsewhere", "AWS Capacity Block",
                 [p1[0] + np.ceil(p2h[0] / 24) * 24 * CB, p1[1] + np.ceil(p2h[1] / 24) * 24 * CB]))
    rows.append(("L4 · hybrid: phase 1 on 1 GPU elsewhere", "Anyscale on AWS (est.)",
                 [p1[0] + p2h[0] * ANY, p1[1] + p2h[1] * ANY]))

    with open(HERE / "cost_h200.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "option", "low_usd", "high_usd"])
        for s, o, (a, b) in rows:
            w.writerow([s, o, round(a), round(b)])
    for s, o, (a, b) in rows:
        print(f"{s:45s} {o:28s} ${a:>9,.0f} – ${b:>9,.0f}")
    print("L4 phase-1 days", [round(x, 2) for x in p1_days], "B300 GPU-h", [round(x) for x in b300],
          "phase-2 8xH200 inst-h", [round(x) for x in p2_inst], "days", [round(x / 24, 2) for x in p2_inst],
          "box hours", [round(x) for x in box_h], "Anyscale $/inst-h", round(ANY, 2), "fee", round(ANY_FEE, 2))

    # ── figure ──
    BLUE, VIOLET, AQUA, ORANGE, GREY, INK, INK2, GRID = ("#257de0", "#6a4ce2", "#00b894", "#f47230", "#9c9c9c",
                                                         "#191919", "#666666", "#e3e3e3")
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "font.family": "DejaVu Sans"})
    col = {"AWS on-demand": BLUE, "AWS Capacity Block": VIOLET, "AWS spot": AQUA,
           "Anyscale on AWS (est.)": ORANGE, "1x H200 elsewhere (ref.)": GREY}
    scen = list(dict.fromkeys(r[0] for r in rows))
    fig, ax = plt.subplots(figsize=(13, 7.2))
    y = 0.0
    yt, yl = [], []
    for s in scen:
        sub = [r for r in rows if r[0] == s]
        ys = []
        for _, o, (a, b) in sub:
            hatch = "///" if "est." in o or "ref." in o else None
            width = max(b - a, a * 0.04)
            ax.barh(y, width, left=a, height=0.72, color=col[o], alpha=0.9 if hatch is None else 0.55,
                    hatch=hatch, ec="white", lw=0)
            txt = f"${a:,.0f}" if abs(b - a) < 1 else f"${a:,.0f} – ${b:,.0f}"
            ax.text(a + width * 1.06, y, txt.replace("$", r"\$"), va="center", fontsize=11.5, color=INK)
            ys.append(y)
            y += 1
        yt.append(np.mean(ys))
        yl.append(s.replace(": ", ":\n").replace(", ", ",\n"))
        y += 0.9
    ax.set_xscale("log")
    ax.set_xlim(50, 60000)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=12.5)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xticks([100, 300, 1000, 3000, 10000, 30000])
    ax.set_xticklabels(["$100", "$300", "$1k", "$3k", "$10k", "$30k"])
    ax.set_xlabel("total cloud cost, USD (log scale); bar = range from the hour assumptions")
    ax.set_title("H200 training cost per reproduction level (prices fetched 2026-11-24)", loc="left")
    from matplotlib.patches import Patch
    handles = [Patch(fc=c, alpha=0.9 if "est." not in o and "ref." not in o else 0.55,
                     hatch="///" if "est." in o or "ref." in o else None, ec="white", label=o) for o, c in col.items()]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=3)
    fig.savefig(HERE / "fig_cost_h200.png", dpi=130, bbox_inches="tight")
    print("wrote fig_cost_h200.png")


if __name__ == "__main__":
    main()
