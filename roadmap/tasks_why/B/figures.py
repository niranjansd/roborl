"""Figures for analysis B (reads the CSVs written by stages.py). Run with `python3 -I figures.py`.

fig_B_stage_rates.png   per task: chance to pass each sub-goal stage given the previous one, BC (hollow) vs RL (filled),
                        one colour per BC model (light = least BC training)
fig_B_signal.png        warm-up success share (how often pure BC + random noise succeeds in the ~100 warm-up attempts)
                        against RL's gain, 40 task x model cells, coloured by how RL-best moves with BC training
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = Path.home() / "data/learnrl/reports/roadmap/tasks_why/B"
MODELS = ["2M", "cool2M", "6M", "fin6M", "12M"]
MODEL_LABEL = {"2M": "2M", "cool2M": "2.4M cooled", "6M": "6M snapshot", "fin6M": "6M finished", "12M": "12M"}
MODEL_SHORT = {"2M": "2M", "cool2M": "2.4M", "6M": "6M snap.", "fin6M": "6M fin.", "12M": "12M"}
MCOL = {"2M": "#84b9f3", "cool2M": "#519ced", "6M": "#257de0", "fin6M": "#1b64be", "12M": "#0e3d7e"}
GCOL = {"falling": "#f47230", "flat": "#00b894", "rising": "#257de0"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
ORDER = ["LiftTray", "PackBox", "LiftPot", "PickSingleBookFromTable",
         "RotateValve", "CubeHandover", "StackSingleBookShelf", "StackTwoBlocks"]
TITLE = {"LiftTray": "LiftTray", "PackBox": "PackBox", "LiftPot": "LiftPot",
         "PickSingleBookFromTable": "PickBook", "RotateValve": "RotateValve",
         "CubeHandover": "CubeHandover", "StackSingleBookShelf": "BookShelf (stack one)",
         "StackTwoBlocks": "StackTwoBlocks"}
SHORT_T = {"LiftTray": "LiftTray", "PackBox": "PackBox", "LiftPot": "LiftPot", "PickSingleBookFromTable": "PickBook",
           "RotateValve": "Valve", "CubeHandover": "Handover", "StackSingleBookShelf": "BookShelf",
           "StackTwoBlocks": "Stack2"}
# x tick labels: the stage reached by each transition
TICKS = {
    "LiftTray": ["1\nhand", "2\nhands", "held\nclear", "lifted\n5 cm", "done"],
    "LiftPot": ["1\nhand", "2\nflags", "lifted", "up-\nright", "done"],
    "PickSingleBookFromTable": ["grasp", "off\ncounter", "done\n(raised)"],
    "CubeHandover": ["grasp", "other\nhand", "in\nthe air", "done"],
    "PackBox": ["1 flag", "2 flags", "3+\nflags", "done"],
    "RotateValve": ["grasp\n1st", "turn\n1st", "grasp\n2nd", "turn\n2nd", "done"],
    "StackTwoBlocks": ["grasp", "stacked", "done\n(let go)"],
    "StackSingleBookShelf": ["grasp", "lifted", "on\nshelf", "done"],
}
NOTE_NAME = {
    "LiftTray": ["1 hand", "2 hands", "held clear", "lift 5 cm", "done"],
    "LiftPot": ["1 hand", "2 flags", "lifted", "upright", "done"],
    "PickSingleBookFromTable": ["grasp", "off counter", "done"],
    "CubeHandover": ["grasp", "other hand", "in the air", "done"],
    "PackBox": ["1 flag", "2 flags", "3+ flags", "done"],
    "RotateValve": ["grasp 1st", "turn 1st", "grasp 2nd", "turn 2nd", "done"],
    "StackTwoBlocks": ["grasp", "stacked", "done"],
    "StackSingleBookShelf": ["grasp", "lifted", "on shelf", "done"],
}
TREND = {"LiftTray": "falling", "PackBox": "falling", "LiftPot": "falling", "PickSingleBookFromTable": "falling",
         "RotateValve": "flat", "CubeHandover": "flat", "StackSingleBookShelf": "flat", "StackTwoBlocks": "rising"}

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def fig_stage_rates():
    s = pd.read_csv(OUT / "stages_per_cell.csv")
    s = s[s.pass_rate.notna()]
    tr = pd.read_csv(OUT / "stage_trends.csv")
    fig, axes = plt.subplots(2, 4, figsize=(13, 8.6), sharey=True)
    off = np.linspace(-0.28, 0.28, 5)
    for ax, task in zip(axes.flat, ORDER):
        nt = s[(s.task == task) & (s.group == "bc") & (s.model == "2M")].shape[0]
        # shade the transition whose RL rate (pooled over the 5 models) is lowest
        rl = s[(s.task == task) & (s.group == "rl_pool")].groupby("stage")[["n_reached", "n_pass"]].sum()
        jb = int((rl.n_pass / rl.n_reached).idxmin())
        ax.axvspan(jb - 0.45, jb + 0.45, color="#efefef", zorder=0)
        for i, m in enumerate(MODELS):
            b = s[(s.task == task) & (s.group == "bc") & (s.model == m)].sort_values("stage")
            r = s[(s.task == task) & (s.group == "rl_pool") & (s.model == m)].sort_values("stage")
            x = b.stage.to_numpy() + off[i]
            for xx, yb, yr in zip(x, 100 * b.pass_rate, 100 * r.pass_rate):
                ax.plot([xx, xx], [yb, yr], color=MCOL[m], lw=1.6, alpha=0.7, zorder=2)
            ax.scatter(x, 100 * b.pass_rate, s=46, facecolor="white", edgecolor=MCOL[m], lw=1.8, zorder=3)
            ax.scatter(x, 100 * r.pass_rate, s=46, color=MCOL[m], edgecolor="white", lw=0.6, zorder=4)
        ax.set_xticks(range(nt))
        ax.set_xticklabels(TICKS[task], fontsize=12)
        ax.set_xlim(-0.55, nt - 0.45)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(f"{TITLE[task]} - {TREND[task]}", fontsize=14, color=INK, loc="left", pad=24)
        # the stage whose RL rate changes most from early (2M, 2.4M) to late (6M finished, 12M) models;
        # for falling tasks the largest drop
        q = tr[(tr.task == task) & (tr.group == "rl_pool")]
        k = q.loc[q.late_minus_early.idxmin()] if TREND[task] == "falling" else q.loc[q.late_minus_early.abs().idxmax()]
        lab = NOTE_NAME[task][int(k.stage)]
        ax.text(0, 1.015, f"after RL: {lab} {100 * k.rate_early:.0f}→{100 * k.rate_late:.0f}%",
                transform=ax.transAxes, fontsize=12, color=INK2, va="bottom")
    fig.supylabel("passes this stage, given it reached the one before (%)", fontsize=13, color=INK2, x=0.005)
    for ax in axes[1, :]:
        ax.set_xlabel("stage reached", color=INK2)
    handles = [Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, mew=1.8, ms=8, label="BC (random noise)"),
               Line2D([], [], marker="o", ls="none", color=INK2, ms=8, label="after RL"),
               Line2D([], [], ls="none", label="  BC model:")]
    handles += [Line2D([], [], marker="o", ls="none", color=MCOL[m], ms=9, label=MODEL_LABEL[m]) for m in MODELS]
    fig.legend(handles=handles, loc="upper left", ncol=8, frameon=False, bbox_to_anchor=(0.0, 0.91),
               fontsize=12, handletextpad=0.1, columnspacing=0.8)
    fig.suptitle("BC training mostly raises the early stages (grasp, second hand, hand-over, stacking); in 3 of 4\n"
                 "falling tasks the later models lose after RL at the last physical step (tray lift, second flap,\n"
                 "book off the counter)",
                 fontsize=15, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.005, "Grey band: lowest pass rate after RL (5 models pooled). 'after RL: x→y%' = that stage's RL rate, "
             "2M and 2.4M models → 6M finished and 12M.\ndone = task success. BC = 71 test + ~100 warm-up attempts per model; "
             "RL = the controller's tests after 1,000+ training attempts (80; LiftTray 200).",
             fontsize=12, color=INK2)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.775, bottom=0.135, hspace=0.62, wspace=0.1)
    fig.savefig(OUT / "fig_B_stage_rates.png", dpi=130)
    plt.close(fig)


def fig_signal():
    c = pd.read_csv(OUT / "cells.csv")
    summ = pd.read_json(OUT / "summary.json", typ="series")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    # (task, model) -> label offsets (points) for the left and right panel
    labels = {("StackTwoBlocks", "2M"): ((7, 5), (7, 5)),
              ("StackTwoBlocks", "cool2M"): ((9, -5), (9, -5)),
              ("StackSingleBookShelf", "2M"): ((-7, 5), (-7, 5)),
              ("CubeHandover", "2M"): ((-7, -13), (-7, -13)),
              ("PackBox", "12M"): ((-7, -6), (-7, -4))}
    right_aligned = {("StackSingleBookShelf", "2M"), ("CubeHandover", "2M"), ("PackBox", "12M")}
    names = {("StackTwoBlocks", "2M"): "StackTwoBlocks 2M", ("StackTwoBlocks", "cool2M"): "StackTwoBlocks 2.4M",
             ("StackSingleBookShelf", "2M"): "BookShelf 2M", ("CubeHandover", "2M"): "CubeHandover 2M",
             ("PackBox", "12M"): "PackBox 12M"}
    panels = (("gain_max", "RL gain: RL best minus BC (points)", "spearman_gain_max_vs_warm_success",
               "less room to gain"),
              ("headroom_closed", "share of BC's failures that RL fixed (%)", "spearman_headroom_closed_vs_warm_success",
               "no relation"))
    for i, (ax, (ycol, ylab, rho, note)) in enumerate(zip(axes, panels)):
        ax.axvspan(0, 10, color="#efefef", zorder=0)
        for g in ("falling", "flat", "rising"):
            q = c[c.trend == g]
            ax.scatter(100 * q.warm_success, 100 * q[ycol], s=80, color=GCOL[g], edgecolor="white", lw=0.8, zorder=3,
                       label={"falling": "falling: RL best drops with BC training (4 tasks)",
                              "flat": "flat (3 tasks)", "rising": "rising (StackTwoBlocks)"}[g] if i == 0 else None)
        for _, r in c.iterrows():
            key = (r.task, r.model)
            if key in labels:
                ax.annotate(names[key], (100 * r.warm_success, 100 * r[ycol]), xytext=labels[key][i],
                            textcoords="offset points", fontsize=12, color=INK,
                            ha="right" if key in right_aligned else "left")
        ax.axhline(0, color="#c2c2c2", lw=1, zorder=1)
        ax.text(0.98, 0.97 if i == 0 else 0.03, f"rank correlation {summ[rho]:+.2f}\n({note})",
                transform=ax.transAxes, ha="right", va="top" if i == 0 else "bottom", fontsize=12, color=INK2)
        ax.text(5, ax.get_ylim()[0] + 1, "< 10%", ha="center", va="bottom", fontsize=12, color=INK2)
        ax.set_xlabel("warm-up attempts that succeed (%)\n(BC + random noise, ~100 attempts before RL starts)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, 72)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.legend(loc="upper left", ncol=3, frameon=False, fontsize=12, handletextpad=0.1, columnspacing=1.2,
               bbox_to_anchor=(0.0, 0.885))
    fig.suptitle("RL fixes as large a share of BC's failures after 14 warm-up successes in 100 as after 60; only\n"
                 "StackTwoBlocks 2M (5 in 100) looks starved, and StackTwoBlocks 2.4M fails despite 27 in 100",
                 fontsize=15, x=0.01, ha="left", y=0.99)
    fig.text(0.01, 0.01, "40 cells = 8 tasks x 5 BC models. RL best = best 40-attempt test in the run; "
             "BC = 71 attempts on the same 40 scenes.\nShare fixed = gain / (100% - BC).", fontsize=12, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.23, wspace=0.22)
    fig.savefig(OUT / "fig_B_signal.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    fig_stage_rates()
    fig_signal()
