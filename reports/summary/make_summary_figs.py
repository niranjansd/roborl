"""Figure for the "What we've learnt" summary tab (CPU only, system python3 -I).

    python3 -I make_summary_figs.py

fig_where_we_stand.png: success on the 150 eval seeds shared by every policy vs the training money behind it.
  - nano VLA 1M / 3M: success and Wilson 95% intervals from ../vlapilot tasks.csv (make_pilot_figs.py tasks);
    spend = feature cache ($3.0, prodjob cache run) + L4 training time to that checkpoint at $1.01/h
    (3.00M samples in 4.40 h, so 1M = 1.47 h). Sim evals (~$0.5 each) are not training spend.
  - released 1st-place π0.5 solution: 150/150 on the same seeds (L0 reference episodes). Its training spend is
    not measured: the range is tab "RoboEval 9"'s estimate for reproducing the fine-tuning + RL recipe (L4) on
    H200s, $7.0k (hybrid, low) to $20.1k (one AWS box, high). Physical Intelligence's π0.5 pretraining comes on
    top and is unpublished, so the true cost is higher still.
"""
import csv
from pathlib import Path

OUT = Path.home() / "data/learnrl/reports/summary"
TASKS = Path.home() / "data/learnrl/reports/vlapilot/tasks.csv"
L4_PER_H, CACHE, HOURS_3M = 1.01, 3.0, 4.40


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    INK, BLUE, GREY = "#1f2328", "#2a6fdb", "#8a919c"
    rows = {r["policy"]: r for r in csv.DictReader(open(TASKS)) if r["task"] == "All tasks"}
    nano = [("nano VLA, 1M samples", "nano 1M", CACHE + L4_PER_H * HOURS_3M / 3),
            ("nano VLA, 3M samples", "nano 3M", CACHE + L4_PER_H * HOURS_3M)]
    pi = rows["released π0.5 solution"]
    fig, ax = plt.subplots(figsize=(13, 5.6), dpi=130)
    for label, key, usd in nano:
        r = rows[key]
        s, lo, hi = (float(r[k]) * 100 for k in ("success", "success_lo95", "success_hi95"))
        ax.plot([usd, usd], [lo, hi], color=BLUE, lw=2.4, alpha=0.6)
        ax.plot(usd, s, "o", color=BLUE, ms=11, mec="white", mew=2, zorder=3)
        ax.annotate(f"{label}\n{s:.0f}% for ${usd:.1f}", (usd, s), (14, -4), textcoords="offset points",
                    color=INK, va="center")
    s, lo = float(pi["success"]) * 100, float(pi["success_lo95"]) * 100
    ax.plot([7.0e3, 20.1e3], [s, s], color=GREY, lw=9, alpha=0.55, solid_capstyle="butt")
    ax.plot([11.9e3, 11.9e3], [lo, s], color=GREY, lw=2.4, alpha=0.6)
    ax.annotate("released 1st-place π0.5 solution\n100% (150/150); fine-tuning + RL estimated $7k–20k,\n"
                "plus π0.5 pretraining (unpublished)", (7.0e3, s), (-12, -38), textcoords="offset points",
                ha="right", va="center", color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1.5, 6e4)
    ax.set_ylim(0, 108)
    ax.set_xticks([3, 10, 100, 1e3, 1e4], ["$3", "$10", "$100", "$1k", "$10k"])
    ax.set(xlabel="training spend (log scale; nano = measured cloud bill, π0.5 = estimate)",
           ylabel="success on 150 shared scenes (%)",
           title="Where we stand: same 150 simulated scenes, three orders of magnitude apart in training money")
    ax.grid(axis="y", color=GREY, alpha=0.2)
    ax.text(1.6, 3, "bars = 95% Wilson interval over the 150 scenes", color=GREY, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_where_we_stand.png", bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "fig_where_we_stand.png")


if __name__ == "__main__":
    main()
