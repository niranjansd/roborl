"""DSRL run diagnosis: training success, evaluation rounds, and the critic's value against the returns it predicts.

    python3 -I dsrl_diag.py [run]       # default dsrl_lifttray1; syncs $ROBORL_S3/vla/dsrl/<run>/ logs

Reads episodes.jsonl (every episode with its per-decision rewards), learner.jsonl (SAC statistics every 500 gradient
steps: q = the critics' mean Q(s, w) on replayed batches) and evals.jsonl (evaluation rounds). The check: a critic's
Q on replayed transitions should match the discounted return-to-go those transitions actually earned, averaged over
the buffer. Both are computed here on the same footing (gamma from the run's config, the buffer = every training
transition so far). Writes ~/data/learnrl/reports/levers/fig_dsrl_<run>_success.png (test success of the
imitation policy alone vs with the RL actor) and fig_dsrl_<run>_critic.png (Q vs real return), and prints the
numbers.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else "dsrl_lifttray1"
D = Path.home() / "data/learnrl/vla_eval" / RUN
OUT = Path.home() / "data/learnrl/reports/levers"
# BASE = the pilot-3M checkpoint's colour in the lever figures (it is the policy DSRL starts from); the critic figure
# uses the RL actor's orange for the critic and a dark grey for the real return, colours no checkpoint uses
INK, GREY, ACTOR, BASE, CRITIC, REAL = "#1f2328", "#8a919c", "#c2410c", "#7b4fd6", "#c2410c", "#57606a"


def sync():
    s3 = os.environ.get("ROBORL_S3")
    D.mkdir(parents=True, exist_ok=True)
    if s3:
        for f in ("config.json", "episodes.jsonl", "evals.jsonl", "learner.jsonl", "status.json"):
            prof = os.environ.get("ROBORL_AWS_PROFILE")  # from roborl/.env, as in ledger.py
            subprocess.run(["aws", "s3", "cp", "--quiet", f"{s3}/vla/dsrl/{RUN}/{f}", str(D / f)]
                           + (["--profile", prof] if prof else []), capture_output=True)


def main():
    sync()
    cfg = json.load(open(D / "config.json"))["cfg"]
    g, bonus = cfg["gamma"], cfg["success_bonus"]
    eps = [json.loads(x) for x in open(D / "episodes.jsonl")]
    train = [e for e in eps if e["mode"] == "train"]
    learner = [json.loads(x) for x in open(D / "learner.jsonl")]
    evals = [json.loads(x) for x in open(D / "evals.jsonl")]
    # discounted return-to-go of every stored transition, in episode order (the buffer grows in that order)
    rtg_sum, rtg_n, cum = 0.0, 0, []
    for e in train:
        G = 0.0
        for r in e["rewards"][::-1]:
            G = r + g * G
            rtg_sum += G
            rtg_n += 1
        cum.append(rtg_sum / rtg_n)
    succ = np.array([e["success"] for e in train], float)
    k = 50
    w_x = np.arange(k, len(succ) + 1)
    w_y = np.convolve(succ, np.ones(k) / k, "valid") * 100
    warm = cfg["warmup_episodes"]
    print(f"{RUN}: {len(train)} training episodes; warm-up (first {warm}, random noise): {succ[:warm].mean():.0%} "
          f"success; after: {succ[warm:].mean():.0%}")
    print(f"critic Q last {learner[-1]['q']:.1f} vs buffer mean discounted return {cum[-1]:.2f}; "
          f"max possible return 1 + {bonus:.2f} = {1 + bonus:.2f}")
    for ev in evals:
        print(f"  round {ev['round']} {ev['arm']:<6} after {ev['train_done']:>5} episodes: {ev['success']:.0%} "
              f"of {ev['n']}")

    fig_success(succ, w_x, w_y, warm, evals)
    fig_critic(learner, cum, bonus, warm)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "axes.titlesize": 17, "xtick.color": INK, "ytick.color": INK})
    return plt


def fig_success(succ, w_x, w_y, warm, evals):
    """Test success of the imitation policy alone vs with the RL actor, over training attempts."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=130)
    n_ep = len(succ)
    ax.axvspan(0, warm, color="#e9ecef", lw=0, zorder=0)
    ax.text(warm + 25, 97, f"first {warm} attempts: random noise,\nfills the replay buffer", fontsize=13,
            color=INK, va="top", ha="left")
    # training attempts: thin and light, context only
    ax.plot(w_x, w_y, color=ACTOR, lw=1.6, alpha=0.35, zorder=1)
    ax.text(1780, 27, "training attempts, rolling mean of 50\n(the actor's choice plus exploration noise)",
            fontsize=13, color=ACTOR, alpha=0.9, ha="left")
    # imitation policy alone: a band between its two test scores
    base = [ev for ev in evals if ev["arm"] == "base"]
    b_lo, b_hi = min(ev["success"] for ev in base) * 100, max(ev["success"] for ev in base) * 100
    ax.axhspan(b_lo, b_hi, color=BASE, alpha=0.10, lw=0, zorder=0)
    for ev in base:
        ax.axhline(ev["success"] * 100, color=BASE, lw=2.5, alpha=0.8, xmax=1, zorder=2)
    b0, b1 = (ev["success"] * 100 for ev in (base[0], base[-1]))
    ax.text(n_ep / 2, b_hi + 2.5, f"imitation policy alone (pilot at 3M, random noise): {b0:g}% at the start, "
            f"{b1:g}% at the end",
            fontsize=15, color=INK, ha="center", va="bottom", fontweight="bold")
    # the actor's test rounds
    act = [ev for ev in evals if ev["arm"] == "actor"]
    for ev in act:
        x, y = ev["train_done"], ev["success"] * 100
        lo, hi = ev["success_ci95"]
        ax.plot([x, x], [lo * 100, hi * 100], color=ACTOR, lw=2.5, alpha=0.5, zorder=3)
        ax.plot(x, y, "o", color=ACTOR, ms=12, mec="white", mew=2, zorder=4)
        ax.text(x + 45, y + 1.2, f"{y:g}%", fontsize=15, color=INK, ha="left", va="bottom", fontweight="bold",
                zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.text(act[1]["train_done"] + 60, 44,
            "imitation policy + RL actor choosing its noise", fontsize=15, color=ACTOR, ha="left", va="bottom",
            fontweight="bold")
    ax.set_xlim(-60, n_ep + 220)
    ax.set_ylim(-3, 100)
    ax.set_ylabel("LiftTray success (%)")
    ax.set_xlabel("training attempts (one attempt = one LiftTray episode)")
    ax.set_title("RL on top of the imitation policy made LiftTray worse", loc="left", pad=52)
    ax.text(0, 1.015, "DSRL: an RL actor picks the frozen imitation policy's input noise. Dots: tests on the same 40 "
            "LiftTray scenes\n(DSRL's own, not the 320 of the lever study); vertical bars: 95% interval; thin line: "
            "training attempts.",
            transform=ax.transAxes, fontsize=13, color=INK, ha="left", va="bottom")
    out = OUT / f"fig_dsrl_{RUN}_success.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_critic(learner, cum, bonus, warm):
    """The critic's mean Q on replayed transitions against the discounted return those transitions earned."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=130)
    lx = np.array([x["train_done"] for x in learner])
    q = np.array([x["q"] for x in learner])
    rx = np.arange(1, len(cum) + 1)
    ax.plot(lx, q, color=CRITIC, lw=2.5)
    ax.plot(rx, cum, color=REAL, lw=2.5)
    ax.axhline(1 + bonus, color=GREY, lw=2, ls="--")
    end = max(lx[-1], rx[-1])
    ax.text(end + 40, q[-1], f"critic's prediction: {q[-1]:.1f}", fontsize=15, color=CRITIC, fontweight="bold",
            va="center", ha="left")
    ax.text(end + 40, cum[-1], f"actually earned: {cum[-1]:.2f}\n(mean over every stored\ntransition so far)",
            fontsize=14, color=REAL, fontweight="bold", va="center", ha="left")
    ax.text(end + 40, 1 + bonus, f"maximum possible\nreturn: {1 + bonus:.2f}", fontsize=14, color=INK,
            va="center", ha="left")
    ax.annotate(f"the critic starts learning\nafter the {warm} warm-up attempts", (lx[0], q[0]), xytext=(330, 1.3),
                fontsize=13, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2))
    ax.set_yscale("log")
    ax.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_xlim(0, end)
    ax.set_ylabel("expected discounted return\n(log scale)")
    ax.set_xlabel("training attempts")
    ax.set_title(f"Why: the critic's predictions ran away from the real returns (~{q[-1] / cum[-1]:.0f}× too high "
                 "at the end)", loc="left")
    out = OUT / f"fig_dsrl_{RUN}_critic.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
