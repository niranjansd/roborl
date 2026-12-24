"""Figures for the reader-first rewrite of tab "Next size: micro16 five-checkpoint RL test" (24 Dec).

One message per figure, shown in success rates rather than differences where possible:
  fig_r1_levels.png   mean success before RL (320-scene BC eval) and after RL (each run's best test, mean of 8 tasks),
                      nano vs micro16, at each of the five BC models; the gap is written above each pair
  fig_r2_tasks.png    after RL, micro16 - nano per task x BC model (heat map with the numbers), plus task means
  fig_r3_curves.png   what RL does over time: mean success over the 8 tasks vs RL attempts (0 = the BC model on the
                      same test scenes), per BC model
Reads compare.json, compare_cells.csv, analysis_full.json, curves.csv (run analysis_full.py first).
Run: python3 -I fig_report.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

HERE = Path.home() / "data/learnrl/reports/roadmap/next_size"  # data and figures stay out of git
NANO, M16 = "#257de0", "#f47230"  # categorical slots 1-2 (validated; orange < 3:1 contrast, so every series is labelled)
INK, INK2, GRID, MID = "#191919", "#5c5c5c", "#e6e6e6", "#f0f0f0"
CK = ["2M", "cool2M", "6M", "fin6M", "12M"]
CKLAB = {"2M": "2M\nsnapshot", "cool2M": "2.4M\nown run", "6M": "6M\nsnapshot", "fin6M": "6M\nown run",
         "12M": "12M\nend of run"}
CKTITLE = {"2M": "2M (snapshot)", "cool2M": "2.4M (own run)", "6M": "6M (snapshot)",
           "fin6M": "6M (own run)", "12M": "12M (end of run)"}
TASKS = ["LiftTray", "PickSingleBookFromTable", "PackBox", "StackTwoBlocks", "CubeHandover", "LiftPot",
         "StackSingleBookShelf", "RotateValve"]
TLAB = {"PickSingleBookFromTable": "PickBook", "StackSingleBookShelf": "BookShelf"}
plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 16, "axes.titlelocation": "left"})

cmp_ = json.loads((HERE / "compare.json").read_text())
an = json.loads((HERE / "analysis_full.json").read_text())
cells = pd.read_csv(HERE / "compare_cells.csv")
curves = pd.read_csv(HERE / "curves.csv")
fmt = lambda v: "0" if abs(v) < 0.05 else f"{v + 1e-9 * np.sign(v):+.1f}".replace("-", "−")  # noqa: E731  (true minus sign; halves round away from 0, as in the tables)


def gap_label(ax, x, top, g, y_off=2.0):
    ax.text(x, top + y_off, fmt(g), ha="center", va="bottom", color=INK, fontsize=15, fontweight="bold")


# ---------------------------------------------------------------- figure 1: levels, before and after RL
bc = {e["ckpt"]: e for e in cmp_["bc"]}
after = {m: {b: 100 * cells[(cells.backbone == b) & (cells.model == m)].rl_max.mean() for b in ("nano", "micro16")}
         for m in CK}
fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
x = np.arange(len(CK))
w = 0.38
for ax, title, val in (
        (axes[0], "Before RL: imitation learning only", lambda m, b: 100 * bc[m][b]),
        (axes[1], "After RL (each run's best test)", lambda m, b: after[m][b])):
    for i, m in enumerate(CK):
        vn, vm = val(m, "nano"), val(m, "micro16")
        ax.bar(i - w / 2 - 0.01, vn, w, color=NANO, label="nano (356M parameters)" if i == 0 else None)
        ax.bar(i + w / 2 + 0.01, vm, w, color=M16, label="micro16 (451M)" if i == 0 else None)
        gap_label(ax, i, max(vn, vm), vm - vn)
    ax.set_title(title, pad=12, color=INK)
    ax.set_xticks(x, [CKLAB[m] for m in CK], fontsize=13.5)
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
axes[0].set_ylabel("success (%), mean of 8 tasks")
axes[0].legend(loc="upper left", frameon=False, fontsize=14)
fig.text(0.5, 0.005, "BC model, by training samples seen  ·  bold numbers: micro16 − nano, in points",
         ha="center", color=INK2, fontsize=14)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(HERE / "fig_r1_levels.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- figure 2: after-RL gap per task x BC model
piv = cells.pivot_table(index=["task", "model"], columns="backbone", values=["rl_max", "attempts"], aggfunc="first")
G = np.array([[100 * (piv.loc[(t, m), ("rl_max", "micro16")] - piv.loc[(t, m), ("rl_max", "nano")]) for m in CK]
              for t in TASKS])
clock = np.array([[piv.loc[(t, m), ("attempts", "nano")] < 1500 for m in CK] for t in TASKS])
cmap = LinearSegmentedColormap.from_list("div", [NANO, MID, M16])
V = 25.0  # colour saturates at +-25 points
fig = plt.figure(figsize=(13, 8.0))
gs = fig.add_gridspec(2, 2, width_ratios=[5, 1.25], height_ratios=[len(TASKS), 1], wspace=0.06, hspace=0.08)
ax, axm = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axb, axc = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])


def cell_text(axx, j, i, v, star=False, bold=False):
    r, g, b = cmap(np.clip((v + V) / (2 * V), 0, 1))[:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    axx.text(j, i, fmt(v) + ("*" if star else ""), ha="center", va="center", fontsize=15,
             color="white" if lum < 0.5 else INK, fontweight="bold" if bold else "normal")


def grid_axes(axx, nrow, ncol):
    for sp in axx.spines.values():
        sp.set_visible(False)
    axx.set_xticks(np.arange(-0.5, ncol), minor=True)
    axx.set_yticks(np.arange(-0.5, nrow), minor=True)
    axx.grid(which="minor", color="white", linewidth=2.5)
    axx.tick_params(which="both", length=0)


tm, cm_, allm = G.mean(1, keepdims=True), G.mean(0, keepdims=True), np.array([[G.mean()]])
for axx, M_, bold in ((ax, G, False), (axm, tm, True), (axb, cm_, True), (axc, allm, True)):
    axx.imshow(M_, cmap=cmap, vmin=-V, vmax=V, aspect="auto")
    grid_axes(axx, *M_.shape)
    for i in range(M_.shape[0]):
        for j in range(M_.shape[1]):
            cell_text(axx, j, i, M_[i, j], star=(axx is ax and clock[i, j]), bold=bold)
ax.set_xticks(range(len(CK)), [CKLAB[m] for m in CK], fontsize=13.5)
ax.set_yticks(range(len(TASKS)), [TLAB.get(t, t) for t in TASKS])
ax.xaxis.tick_top()
axm.set_xticks([0], ["task\nmean"], fontsize=13.5)
axm.xaxis.tick_top()
axm.set_yticks([])
axb.set_xticks([])
axb.set_yticks([0], ["mean of 8 tasks"])
axc.set_xticks([])
axc.set_yticks([])
axc.set_xlabel("all 40", fontsize=13.5, color=INK2)
fig.text(0.02, 0.975, "After RL: micro16 \u2212 nano, in points of success, per task and BC model", color=INK,
         fontsize=16, va="top")
fig.text(0.02, 0.012, "Orange: micro16 ended higher; blue: nano ended higher (colour saturates at \u00b125). Each cell: "
         "the difference\nbetween the two runs' best 40-scene tests.  * nano's run hit its wall-clock limit before "
         "1,500 attempts.", color=INK2, fontsize=13)
fig.subplots_adjust(left=0.17, right=0.98, top=0.83, bottom=0.12)
fig.savefig(HERE / "fig_r2_tasks.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- figure 3: success vs RL attempts
xs = [0, 500, 1000, 1500]
fig, axes = plt.subplots(1, 5, figsize=(13, 5.0), sharey=True)
for ax, m in zip(axes, CK):
    for b, col in (("nano", NANO), ("micro16", M16)):
        g = curves[(curves.backbone == b) & (curves.ckpt == m)]
        y = [100 * g[k].mean() for k in ("base", "t500", "t1000", "t1500")]
        ax.plot(xs, y, color=col, lw=2.2, marker="o", ms=7, mec="white", mew=1.2)
        if m == "2M":
            ax.text(1550, y[-1] + (3 if b == "micro16" else -3), b, color=INK, fontsize=14, va="center",
                    ha="left")
    ax.set_title(CKTITLE[m], fontsize=14, pad=8, color=INK)
    ax.set_xticks(xs, ["BC\nalone", "500", "1k", "1.5k"], fontsize=13)
    ax.set_xlim(-150, 1800 if m == "2M" else 1650)
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
axes[0].set_ylabel("success (%), mean of 8 tasks")
fig.text(0.5, 0.01, "RL attempts (each point: a test on the same 40 scenes per task)", ha="center", color=INK2,
         fontsize=14)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6)
fig.savefig(HERE / "fig_r3_curves.png", dpi=130)
plt.close(fig)
print("wrote fig_r1_levels.png fig_r2_tasks.png fig_r3_curves.png")
