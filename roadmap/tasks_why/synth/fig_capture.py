"""Headline figure: as BC trains, the BC model's coverage (fitted best-of-10 with random noise) rises or holds, while
the share of it RL captures (RL best) falls. Per task thin lines, mean thick. Data: A/cells.csv."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = Path.home() / "data/learnrl/reports/roadmap/tasks_why"
c = pd.read_csv(W / "A/cells.csv")
ORDER = ["2M", "cool2M", "6M", "fin6M", "12M"]
LAB = ["2M", "2.4M\ncool", "6M", "6M\nfin", "12M"]
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
x = np.arange(5)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
series = [("bc_pass1_all", "BC, one try", "#9a9a9a", "--"), ("pass10", "BC, best of 10 (fitted)", "#6b4fa0", "-"),
          ("rl_max", "RL best", "#0e3d7e", "-")]
ax = axes[0]
for col, lab, color, ls in series:
    p = c.pivot(index="task", columns="model", values=col).reindex(columns=ORDER) * 100
    m = p.mean()
    ax.plot(x, m, ls, color=color, lw=3, marker="o", ms=9, mec="white", mew=1.5)
    ax.annotate(f"{lab}", (4, m.iloc[-1]), xytext=(10, 0), textcoords="offset points", va="center", fontsize=12.5,
                color=color, fontweight="bold")
    for i, v in enumerate(m):
        off = (0, -18) if col == "bc_pass1_all" else ((-24, -4) if (col == "rl_max" and i == 0) else (0, 9))
        ax.annotate(f"{v:.0f}", (i, v), xytext=off, textcoords="offset points", ha="center", fontsize=11.5,
                    color="#1a1a1a")
ax.set_xticks(x, LAB)
ax.set_xlim(-0.3, 5.6)
ax.set_ylim(0, 105)
ax.set_ylabel("success (%), mean over 8 tasks")
ax.set_title("Coverage rises with BC training; RL's result does not follow it", loc="left", fontsize=13)
ax = axes[1]
gap = (c.pivot(index="task", columns="model", values="rl_max") - c.pivot(index="task", columns="model",
                                                                          values="pass10")).reindex(columns=ORDER) * 100
for t, r in gap.iterrows():
    ax.plot(x, r, "-", color="#c9c9c9", lw=1.3)
ax.plot(x, gap.mean(), "-o", color="#d1495b", lw=3, ms=9, mec="white", mew=1.5)
for i, v in enumerate(gap.mean()):
    ax.annotate(f"{v:+.0f}", (i, v), xytext=(0, -20), textcoords="offset points", ha="center", fontsize=12,
                color="#1a1a1a", fontweight="bold")
ax.axhline(0, color="#999999", lw=1)
ax.set_xticks(x, LAB)
ax.set_xlim(-0.3, 4.3)
ax.set_ylim(-90, 25)
ax.set_title("RL best minus BC best-of-10, points", loc="left", fontsize=13)
fig.suptitle("BC training buys coverage, but RL that steers the noise captures less of it", x=0.01, ha="left",
             fontsize=16, fontweight="bold")
fig.text(0.01, 0.905, "BC: random noise, 40 test scenes + ~100 warm-up scenes per run. Best of 10: beta-binomial fit per run "
         "(validated on LiftTray\nto within 2-7 points). RL best: the run's best 40-try test (reads a few points high). "
         "Right: one grey line per task, mean in red.", fontsize=12, color="#555555", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(W / "synth/fig_capture.png", dpi=130)
print(gap.mean().round(1).to_dict())
