"""Why the advantage token did nothing: its effect on held-out rollout frames over the three RL rounds, and its size.
    python3 -I fig_token.py  -> fig_token.png (here); reads ~/data/learnrl/vla_runs/smolvla_pt_6M_rl_r{1,2,3}/metrics.jsonl
The token-size numbers come from checks/token_size_r1.txt (CPU probes of the checkpoints)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path.home() / "data/learnrl/reports/roadmap/winner_small"
RUNS = Path.home() / "data/learnrl/vla_runs"
POS, NEG, INK, INK2, GRID = "#0984e3", "#e17055", "#191919", "#5c5c5c", "#e6e6e6"
TOKEN_NORM = {1: (1.536, 51.37), 2: (2.217, 51.17), 3: (2.504, 51.17)}  # adv_vec norm, median action-token norm
# (checks/token_size_r1.txt; round 3 against round 2's measured action-token norm)
plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 16, "axes.titlelocation": "left"})


def gaps(k):
    """One round's held-out gaps (each round holds out frames from its own pool, so rounds are separate lines)."""
    xs, pos, neg, seen = [], [], [], set()
    for r in (json.loads(x) for x in (RUNS / f"smolvla_pt_6M_rl_r{k}" / "metrics.jsonl").open()):
        if "rl_val_pos_gap" in r and round(r["samples"], -4) not in seen:
            seen.add(round(r["samples"], -4))
            xs.append((k - 1) + r["samples"] / 1e6)
            pos.append(1000 * r["rl_val_pos_gap"])
            neg.append(1000 * r["rl_val_neg_gap"])
    return xs, pos, neg


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=130, gridspec_kw={"width_ratios": [1.7, 1]})
    a.axhline(0, color=INK2, lw=1)
    for k in (1, 2, 3):
        xs, pos, neg = gaps(k)
        a.plot(xs, pos, color=POS, lw=2, marker="o", ms=8)
        a.plot(xs, neg, color=NEG, lw=2, marker="o", ms=8)
    a.text(xs[-1] + 0.08, pos[-1] - 0.4, "better-than-expected\nframes", color=INK, va="top", fontsize=13)
    a.text(xs[-1] + 0.08, neg[-1] + 0.4, "worse-than-expected\nframes", color=INK, va="bottom", fontsize=13)
    for x in (1, 2):
        a.axvline(x, color=GRID, lw=1.5, ls="--")
    a.text(0.5, 19.5, "round 1", ha="center", color=INK2, fontsize=13)
    a.text(1.5, 19.5, "round 2", ha="center", color=INK2, fontsize=13)
    a.text(2.5, 19.5, "round 3", ha="center", color=INK2, fontsize=13)
    a.annotate("a working token would put\nthe blue line below zero", xy=(0.3, -0.5), xytext=(0.05, -6),
               fontsize=13, color=INK2, arrowprops=dict(arrowstyle="->", color=INK2))
    a.set_xlim(-0.05, 3.75)
    a.set_ylim(-9, 21.5)
    a.set_xlabel("RL fine-tuning samples (millions, three rounds)")
    a.set_ylabel("loss with token on − off (×1000)")
    a.set_title("Effect of the token on held-out rollout frames", fontsize=15)
    a.grid(axis="y", color=GRID)
    a.set_axisbelow(True)
    # size of the token next to the action tokens it is added to
    labels = ["action\ntoken\n(median)", "token,\nround 1", "token,\nround 2", "token,\nround 3"]
    vals = [TOKEN_NORM[1][1], TOKEN_NORM[1][0], TOKEN_NORM[2][0], TOKEN_NORM[3][0]]
    b.bar(range(4), vals, 0.6, color=[INK2, POS, POS, POS], edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        txt = f"{v:.1f}" if i == 0 else f"{v:.1f}\n({100 * v / TOKEN_NORM[i][1]:.0f}%)"
        b.text(i, v + 1.2, txt, ha="center", va="bottom", color=INK, fontsize=13)
    b.set_xticks(range(4), labels, fontsize=13)
    b.set_ylim(0, 62)
    b.set_ylabel("vector length (L2 norm)")
    b.set_title("The token stayed small", fontsize=15)
    b.grid(axis="y", color=GRID)
    b.set_axisbelow(True)
    fig.suptitle("The advantage token never learned to tell better frames from worse ones", x=0.01, ha="left",
                 fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "fig_token.png")
    print("wrote", HERE / "fig_token.png")


if __name__ == "__main__":
    main()
