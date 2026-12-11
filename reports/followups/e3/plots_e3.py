"""E3 report figures (house style: one message per figure, direct labels) from analyze_e3.py's summary tables.

    python3 -I reports/followups/e3/plots_e3.py      # from the roborl folder, after analyze_e3.py

Reads reports/followups/e3/summary_{states,continuation,auc}.csv; writes fig_e3_*.png (13 x 5.5 in at 130 dpi) to
~/data/learnrl/reports/followups/e3/. analyze_e3.py's own figures (fig_paths_*, fig_sensitivity, ...) stay as they are.
States: 12 LiftTray episodes recorded by the 12M checkpoint (6 successes, 6 failures) x start / pre-grasp / pre-lift,
replayed exactly; 256 seeded noises (+ zero) per state and checkpoint; "one decision" = the 8 actions executed before
the policy looks again.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = Path.home() / "data/learnrl/reports/followups/e3"
CKS = ("2M", "6M", "12M")
CK_COL = {"2M": "#84b9f3", "6M": "#257de0", "12M": "#0e3d7e"}
ST_COL = {"start": "#9c9c9c", "pregrasp": "#257de0", "prelift": "#f47230"}
ST_LAB = {"start": "start", "pregrasp": "pre-grasp", "prelift": "pre-lift"}
GREEN, RED, INK, INK2, GREY = "#00b894", "#ec4647", "#191919", "#666666", "#9c9c9c"

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.dpi": 130, "lines.linewidth": 2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
})


def title(fig, line1: str, line2: str = ""):
    fig.text(0.01, 0.985, line1, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    if line2:
        fig.text(0.01, 0.925, line2, ha="left", va="top", fontsize=14.5, color=INK2)


def finish(fig, name: str, top: float = 0.84):
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    print("wrote", FIG / name)


def spread_labels(ax, items, gap):
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _, y, _, _ in items:
        ys.append(y if not ys else max(y, ys[-1] + gap))
    for (x, _, text, c), yl in zip(items, ys):
        ax.annotate(text, (x, yl), xytext=(10, 0), textcoords="offset points", va="center", color=c, fontsize=13,
                    fontweight="bold", annotation_clip=False)


# ------------------------------------------------------------------------------------------------------------- 1
def fig_fan(st: pd.DataFrame):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5))
    x = np.arange(len(CKS))
    ends = []
    for s in ("start", "pregrasp", "prelift"):
        m = st[st.stage == s].groupby("ckpt_label").spread8_mm.mean().reindex(CKS)
        ax.plot(x, m, "-o", color=ST_COL[s], ms=8)
        ends.append((x[-1], m.iloc[-1], ST_LAB[s], ST_COL[s]))
    spread_labels(ax, ends, gap=3.5)
    ax.set_xticks(x, [f"{c} samples" for c in CKS])
    ax.set_xlim(-0.2, 2.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("spread of fingertip positions after\none decision (mm, 256 noises)")
    ax.set_title("How far apart the noises put the hands", fontsize=14, color=INK2)
    ends = []
    for s in ("pregrasp", "prelift"):
        d = st[st.stage == s]
        avg = d.groupby("ckpt_label").rate_gain8.mean().reindex(CKS)
        best = d.groupby("ckpt_label").any_gain8.mean().reindex(CKS)
        bx.plot(x, 100 * best, "--s", color=ST_COL[s], ms=8)
        bx.plot(x, 100 * avg, "-o", color=ST_COL[s], ms=8)
        ends += [(x[-1], 100 * best.iloc[-1], f"{ST_LAB[s]}: best of 256", ST_COL[s]),
                 (x[-1], 100 * avg.iloc[-1], f"{ST_LAB[s]}: average noise", ST_COL[s])]
    spread_labels(bx, ends, gap=7.5)
    bx.set_xticks(x, [f"{c} samples" for c in CKS])
    bx.set_xlim(-0.2, 2.9)
    bx.set_ylim(0, 105)
    bx.set_ylabel("reach the next sub-goal in one\ndecision (% of noises / of states)")
    bx.set_title("What one decision achieves (12 states per stage)", fontsize=14, color=INK2)
    pg = st[st.stage == "pregrasp"].groupby("ckpt_label").spread8_mm.mean()
    title(fig, "More imitation training narrows the fan: the average noise gets better, the best one does not",
          f"12M run's checkpoints; pre-grasp spread {pg['2M']:.0f} → {pg['12M']:.0f} mm; best of 256 = states where "
          "any noise reaches it")
    finish(fig, "fig_e3_fan.png")


# ------------------------------------------------------------------------------------------------------------- 2
def fig_failed(st: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    rng = np.random.default_rng(0)
    msg = {}
    for ax, s in zip(axs, ("pregrasp", "prelift")):
        d = st[st.stage == s]
        for j, (ok, lab, col) in enumerate(((True, "recorded success", GREEN), (False, "recorded failure", RED))):
            for i, c in enumerate(CKS):
                e = d[(d.ckpt_label == c) & (d.episode_success == ok)]
                xs = j * 4 + i + rng.uniform(-0.15, 0.15, len(e))
                ax.scatter(xs, 100 * e.rate_gain8, s=60, color=col, alpha=0.85, edgecolor="white", zorder=3)
                n_any = int(e.any_gain8.sum())
                ax.annotate(f"{n_any}/{len(e)}", (j * 4 + i, 103), ha="center", fontsize=12, color=col)
                msg[(s, ok, c)] = (n_any, len(e))
            ax.annotate(lab, (j * 4 + 1, 0), xycoords=("data", "axes fraction"), xytext=(0, -46),
                        textcoords="offset points", ha="center", fontsize=13, color=col, fontweight="bold",
                        annotation_clip=False)
        ax.set_xticks([0, 1, 2, 4, 5, 6], list(CKS) * 2, fontsize=13)
        ax.set_title(f"{ST_LAB[s]} (n/6 = states where any noise does)", fontsize=14, color=INK2)
        ax.set_ylim(-3, 110)
    axs[0].set_ylabel("noises whose one decision reaches\nthe next sub-goal (%)")
    f = [msg[("prelift", False, c)] for c in CKS]
    title(fig, f"Where episodes fail, at pre-lift, no noise lifts the tray in {6 - max(a for a, _ in f)}–"
          f"{6 - min(a for a, _ in f)} of 6 states",
          "one dot = one state (256 noises); at pre-grasp nearly every state has a noise that grasps")
    finish(fig, "fig_e3_failed.png", top=0.86)


# ------------------------------------------------------------------------------------------------------------- 3
def fig_signal(auc: pd.DataFrame, cont: pd.DataFrame):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5))
    a = auc[(auc.label == "gain8") & auc.stage.isin(["pregrasp", "prelift"])]
    w = (a.pivot_table(index="model", values="auc_within", aggfunc=lambda v: np.average(
        v, weights=a.loc[v.index, "states"])))
    names = [("noise_knn", "from the noise\n(15 nearest)"), ("noise_lr", "from the noise\n(logistic)"),
             ("chunk_lr", "from the executed\nchunk (logistic)")]
    vals = [float(w.loc[m].iloc[0]) for m, _ in names]
    ax.bar(range(3), vals, color=[GREY, GREY, "#257de0"], width=0.6)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=13)
    ax.axhline(0.5, color=INK2, lw=1, ls=":")
    ax.annotate("chance", (2.45, 0.5), va="center", fontsize=12, color=INK2, annotation_clip=False)
    ax.set_xticks(range(3), [n for _, n in names], fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUC, reaching the sub-goal in one\ndecision (noises of the same state)")
    ax.set_title("Can a model tell good noises from bad?", fontsize=14, color=INK2)
    c = cont[cont.stage.isin(["pregrasp", "prelift"])]
    x = np.arange(2)
    for k, (fg, lab, col) in enumerate(((True, "first decision reached it", GREEN),
                                        (False, "it did not", RED))):
        m = c[c.first_gain8 == fg].groupby("stage").p_success.agg(["mean", "size"]).reindex(["pregrasp", "prelift"])
        bx.bar(x + (k - 0.5) * 0.36, 100 * m["mean"], width=0.34, color=col, label=lab)
        for xi, (mu, n) in zip(x, m.itertuples(index=False)):
            bx.annotate(f"{100 * mu:.0f}%\n(n={n})", (xi + (k - 0.5) * 0.36, 100 * mu), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=12)
    bx.set_xticks(x, ["pre-grasp", "pre-lift"])
    bx.set_ylim(0, 115)
    bx.set_ylabel("episode success after\nthis first noise (%)")
    bx.legend(frameon=False, fontsize=13, loc="upper left")
    bx.set_title("Does one decision matter? (closed loop afterwards)", fontsize=14, color=INK2)
    title(fig, "One decision matters, but the raw noise is a poor handle on it",
          "left: out-of-fold AUC, pre-grasp + pre-lift states, 3 checkpoints; right: 4 first noises per state, "
          "then closed loop")
    finish(fig, "fig_e3_signal.png")


def main():
    st = pd.read_csv(HERE / "summary_states.csv")
    fig_fan(st)
    fig_failed(st)
    fig_signal(pd.read_csv(HERE / "summary_auc.csv"), pd.read_csv(HERE / "summary_continuation.csv"))


if __name__ == "__main__":
    main()
