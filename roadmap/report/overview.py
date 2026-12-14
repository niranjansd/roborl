"""Overview figure for the do-first report: RL's final success on the 2M/6M/12M models next to each cheap measurement.

    python3 -I roadmap/report/overview.py      # reads the i1, jac and b1 outputs; writes reports/roadmap/fig_overview.png
"""
import csv
import json
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path.home() / "data/learnrl/reports/roadmap"
G = ["2M", "6M", "12M"]
CK = {"2M": "nano_12M_cos/ckpt_002000k", "6M": "nano_12M_cos/ckpt_006000k", "12M": "nano_12M_cos/ckpt_012000k"}
INK, INK2, GREY, BLUE, DARK = "#1a1a1a", "#5f5f5f", "#9a9a9a", "#1f6fd6", "#1a1a1a"
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13.5, "axes.labelsize": 13, "xtick.labelsize": 13,
                     "ytick.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6"})


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def rows(path):
    return list(csv.DictReader(open(path)))


i1 = {r["generator"]: r for r in rows(R / "i1/i1_metrics.csv")}
out = {(r["stage"], r["metric"], r["ck"]): r for r in rows(R / "jac/summary_outcomes.csv")}
vp = {(r["label"], r["stage"], r["model"], r["n"], r["ck"]): r for r in rows(R / "jac/summary_vp.csv")}
b1 = json.load(open(R / "b1/summary.json"))
rl_b = {t["generator"]: t["mean"] for t in b1["totals"] if t["block"] == "b1_actor"}
n_b = {t["generator"]: t["size"] for t in b1["totals"] if t["block"] == "b1_actor"}

panels = []
# 1. the result to explain
e2 = {"2M": 74, "6M": 74, "12M": 59}  # E2: successes in the last two tests, 80 episodes each
panels.append(dict(
    title="The result to explain:\nRL's final success (%)", color=DARK, verdict=None,
    series=[("first RL test, 40 scenes", [100 * e2[g] / 80 for g in G], [wilson(e2[g], 80) for g in G], "-o"),
            ("this week, 120 scenes", [100 * rl_b[g] for g in G],
             [wilson(round(rl_b[g] * n_b[g]), n_b[g]) for g in G], "--s")],
    ylim=(50, 100)))
# 2. spread
panels.append(dict(title="Spread of random movements\nafter 0.4 s (mm)", color=GREY, verdict="falls at every step",
                   series=[("", [float(i1[CK[g]]["spread_e1"]) for g in G], None, "-o")], ylim=(0, 40)))
# 3. distinct movements
panels.append(dict(title="Distinct movements\nper situation", color=GREY, verdict="falls at every step",
                   series=[("", [float(i1[CK[g]]["modes"]) for g in G], None, "-o")], ylim=(1, 1.6)))
# 4. unseen demos reachable (16 frames)
cv = [float(i1[CK[g]]["coverage_val"]) for g in G]
panels.append(dict(title="Unseen demos reachable with\nsmall noise (%, of 16)", color=BLUE,
                   verdict="flat, then drops",
                   series=[("", [100 * c for c in cv], [wilson(round(16 * c), 16) for c in cv], "-o")], ylim=(0, 100)))
# 5. outcome variety just before the lift
ent = [out[("prelift", "H8_bits", g)] for g in G]
panels.append(dict(title="Just before the lift: variety of\noutcomes across noises (bits)", color=BLUE,
                   verdict="flat, then drops",
                   series=[("", [float(e["mean"]) for e in ent], [(float(e["lo"]), float(e["hi"])) for e in ent], "-o")],
                   ylim=(0, 0.8)))
# 6. predicting success from the noise
v = [vp[("gain8", "prelift", "noise_lr", "256", g)] for g in G]
panels.append(dict(title="Just before the lift: success predicted\nfrom the noise alone (0.5 = coin flip)",
                   color=GREY, verdict="rises", vloc="bottom",
                   series=[("", [float(x["auc"]) for x in v], [(float(x["lo"]), float(x["hi"])) for x in v], "-o")],
                   ylim=(0.5, 0.85)))

fig, axs = plt.subplots(2, 3, figsize=(13, 8.2))
for ax, P in zip(axs.flat, panels):
    for lab, ys, ci, style in P["series"]:
        xs = range(len(G))
        if ci:
            lo = [y - c[0] for y, c in zip(ys, ci)]; hi = [c[1] - y for y, c in zip(ys, ci)]
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=style, color=P["color"], ms=8, lw=2.4, capsize=0, elinewidth=1.4,
                        label=lab or None, alpha=1 if style.startswith("-o") else 0.75)
        else:
            ax.plot(xs, ys, style, color=P["color"], ms=8, lw=2.4)
    ax.set_xticks(range(len(G)), [f"{g} model" for g in G])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(*P["ylim"])
    ax.set_title(P["title"], loc="left", color=INK, fontsize=13.5)
    if P["verdict"]:
        follows = P["color"] == BLUE
        top = P.get("vloc", "top") == "top"
        ax.text(0.98, 0.96 if top else 0.04, ("✓ " if follows else "✗ ") + P["verdict"], transform=ax.transAxes,
                ha="right", va="top" if top else "bottom", fontsize=13, fontweight="bold",
                color=BLUE if follows else INK2)
    if P["series"][0][0]:
        ax.legend(frameon=False, loc="lower left", fontsize=11.5)
fig.text(0.012, 0.975, "Only two cheap measurements match RL's result: same at 2M and 6M, lower at 12M",
         fontsize=16, fontweight="bold", color=INK, va="top")
fig.text(0.012, 0.925, "Lifting task. The 2M, 6M and 12M models are one BC training run saved after 2, 6 and 12 "
         "million examples. Bars: 95% intervals where available", fontsize=12.5, color=INK2, va="top")
fig.tight_layout(rect=[0, 0, 1, 0.88], h_pad=2.2)
fig.savefig(R / "fig_overview.png", dpi=130)
print("wrote", R / "fig_overview.png")
