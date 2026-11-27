"""DSRL run diagnosis: training success, evaluation rounds, and the critic's value against the returns it predicts.

    python3 -I dsrl_diag.py [run]       # default dsrl_lifttray1; syncs $ROBORL_S3/vla/dsrl/<run>/ logs

Reads episodes.jsonl (every episode with its per-decision rewards), learner.jsonl (SAC statistics every 500 gradient
steps: q = the critics' mean Q(s, w) on replayed batches) and evals.jsonl (evaluation rounds). The check: a critic's
Q on replayed transitions should match the discounted return-to-go those transitions actually earned, averaged over
the buffer. Both are computed here on the same footing (gamma from the run's config, the buffer = every training
transition so far). Writes ~/data/learnrl/reports/levers/fig_dsrl_<run>.png and prints the numbers.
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
INK, GREY, ACTOR, BASE, CRITIC = "#1f2328", "#8a919c", "#c2410c", "#1f2328", "#7b4fd6"


def sync():
    s3 = os.environ.get("ROBORL_S3")
    D.mkdir(parents=True, exist_ok=True)
    if s3:
        for f in ("config.json", "episodes.jsonl", "evals.jsonl", "learner.jsonl", "status.json"):
            subprocess.run(["aws", "s3", "cp", "--quiet", f"{s3}/vla/dsrl/{RUN}/{f}", str(D / f)], capture_output=True)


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

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 9.5), dpi=130, sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 1], hspace=0.12))
    a1.axvspan(0, warm, color="#eef0f2", lw=0)
    a1.text(warm / 2, 96, "warm-up:\nrandom\nnoise", ha="center", va="top", fontsize=11, color=INK)
    a1.plot(w_x, w_y, color=ACTOR, lw=2.2, label="training episodes (RL actor acting, with exploration), last 50")
    for ev in evals:
        lo, hi = ev["success_ci95"]
        c = ACTOR if ev["arm"] == "actor" else BASE
        mk = {"actor": "o", "base": "s", "zero": "^"}[ev["arm"]]
        x = ev["train_done"] + (0 if ev["arm"] != "zero" else 40)
        a1.plot([x, x], [lo * 100, hi * 100], color=c, lw=2, alpha=0.5)
        a1.plot(x, ev["success"] * 100, mk, color=c, ms=10, mec="white", mew=2)
    a1.plot([], [], "s", color=BASE, ms=9, label="evaluation, 40 fixed scenes: BC policy, random noise (round 0)")
    a1.plot([], [], "^", color=BASE, ms=9, label="evaluation, 40 fixed scenes: BC policy, zero noise (round 0)")
    a1.plot([], [], "o", color=ACTOR, ms=9, label="evaluation, 40 fixed scenes: the actor's chosen noise")
    a1.set_ylim(0, 100)
    a1.set_ylabel("LiftTray success (%)")
    a1.legend(loc="upper right", frameon=False, fontsize=11.5)
    a1.set_title("DSRL on LiftTray: success fell as soon as the actor took over", loc="left")

    lx = [x["train_done"] for x in learner]
    a2.plot(lx, [x["q"] for x in learner], color=CRITIC, lw=2.2, label="critic's estimate Q(s, w) on replayed transitions")
    a2.plot(np.arange(1, len(cum) + 1), cum, color=INK, lw=2.2,
            label="what those transitions actually returned (discounted, mean over the buffer)")
    a2.axhline(1 + bonus, color=GREY, lw=1.5, ls="--")
    a2.text(300, (1 + bonus) * 1.12, f"highest return any episode can earn ({1 + bonus:.2f})", ha="left",
            fontsize=11.5, color=INK)
    a2.set_yscale("log")
    a2.set_ylabel("value (log scale)")
    a2.set_xlabel("training episodes")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, frameon=False, fontsize=11.5)
    a2.set_title("...because the critic's values ran away from the real returns", loc="left")
    out = OUT / f"fig_dsrl_{RUN}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
