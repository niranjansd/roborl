"""Two panels: (left) what the between-model spread within each task is made of; (right) what doubling RL attempts did."""
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = Path.home() / "data/learnrl/reports/roadmap/tasks_why/deadhorse"
r = pd.read_csv(W / "signal_noise_by_task.csv")
b = json.load(open(W / "budget.json"))
NAME = {"PickSingleBookFromTable": "PickBook", "StackSingleBookShelf": "BookShelf"}
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1.25, 1]))

# left: shares of the between-model variance
noise = (r.sd_noise ** 2 / r.sd_between ** 2).clip(upper=1)
trend = (r.share_trend - noise / 4).clip(lower=0)  # the trend's 1 df of the 4 carries a quarter of the noise
trend = pd.concat([trend, 1 - noise], axis=1).min(axis=1)
rest = (1 - noise - trend).clip(lower=0)
order = (trend).sort_values().index
y = range(len(order))
cols = [("test noise (40-try tests)", noise, "#c9c9c9"), ("smooth trend with BC training", trend, "#2a6fdb"),
        ("other model-to-model differences", rest, "#f0a35e")]
left = pd.Series(0.0, index=r.index)
for lab, v, col in cols:
    ax.barh(list(y), v[order] * 100, left=left[order] * 100, color=col, edgecolor="white", linewidth=2, height=0.7,
            label=lab)
    left = left + v
for i, k in enumerate(order):
    ax.text(102, i, f"SD {r.sd_between[k]:.0f}", va="center", fontsize=12, color="#333333")
ax.set_yticks(list(y), [NAME.get(r.task[k], r.task[k]) for k in order])
ax.set_xlim(0, 120)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("share of the spread between the 5 models (%); right: its size, points")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, frameon=False, fontsize=11.5)
ax.set_title("What the spread between BC models after RL is made of\n(same 1,500-attempt budget, one run each)",
             loc="left", fontsize=13)

# right: doubling RL attempts
L = pd.DataFrame(b["long"])
for row in L.itertuples():
    col = "#0e3d7e" if row.task == "LiftTray" and row.model != "12M" else (
        "#d1495b" if row.model == "12M" else "#2a9d8f")
    bx.plot([0, 1], [row.at_1000_1500, row.at_2000_3000], "-o", color=col, lw=2.2, ms=8, mec="white", mew=1.5)
bx.annotate("LiftTray, first four models", (1, 93), xytext=(8, 4), textcoords="offset points", fontsize=12,
            color="#0e3d7e", va="center")
bx.annotate("LiftTray 12M", (1, L[(L.task == "LiftTray") & (L.model == "12M")].at_2000_3000.iloc[0]),
            xytext=(8, 0), textcoords="offset points", fontsize=12, color="#d1495b", va="center")
for m in ("2M", "6M"):
    v = L[(L.task == "PackBox") & (L.model == m)].at_2000_3000.iloc[0]
    bx.annotate(f"PackBox {m}", (1, v), xytext=(8, 0), textcoords="offset points", fontsize=12, color="#2a9d8f",
                va="center")
bx.set_xticks([0, 1], ["1,000–1,500\nattempts", "2,000–3,000\nattempts"])
bx.set_xlim(-0.2, 1.75)
bx.set_ylim(40, 100)
bx.set_ylabel("success after RL (%), pooled tests")
bx.set_title(f"Doubling RL attempts: +{b['long_mean_change']:.0f} points on average,\nall 7 runs rose", loc="left",
             fontsize=13)
fig.suptitle("Real differences at a fixed RL budget; doubling the attempts closes them, except for 12M",
             x=0.01, ha="left", fontsize=15, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(W / "fig_deadhorse.png", dpi=130)
