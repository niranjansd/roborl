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
                         "axes.edgecolor": GREY, "axes.titlesize": 14})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 12.5), dpi=130, sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.66))
    fig.suptitle("RL on top of the imitation policy (DSRL), one task (LiftTray): an RL actor chooses the policy's "
                 "input noise;\nthe imitation policy itself is frozen. Success fell as soon as the actor took over.",
                 x=0.06, y=0.995, ha="left", fontsize=15, color=INK)
    n_ep = len(succ)
    a1.axvspan(0, warm, color="#eef0f2", lw=0)
    a1.annotate(f"first {warm} episodes: random noise, as the\nimitation policy normally runs; "
                f"{succ[:warm].mean():.0%} success.\nFills the RL replay buffer.",
                xy=(warm, 62), xytext=(warm + 60, 88), fontsize=11.5, color=INK, va="top",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2))
    a1.plot(w_x, w_y, color=ACTOR, lw=2.2,
            label="training episodes, RL actor choosing the noise (with exploration), rolling mean of 50")
    base_evals = [ev for ev in evals if ev["arm"] == "base"]
    zero_ev = next((ev for ev in evals if ev["arm"] == "zero"), None)
    for ev in evals:
        lo, hi = ev["success_ci95"]
        c = ACTOR if ev["arm"] == "actor" else BASE
        mk = {"actor": "o", "base": "s", "zero": "^"}[ev["arm"]]
        x = ev["train_done"] + {"actor": 0, "base": 0, "zero": 45}[ev["arm"]]
        if ev["arm"] == "base" and ev["train_done"] > 0:
            x += 45
        a1.plot([x, x], [lo * 100, hi * 100], color=c, lw=2, alpha=0.45)
        a1.plot(x, ev["success"] * 100, mk, color=c, ms=10, mec="white", mew=2, zorder=5)
        if ev["arm"] == "actor":
            a1.text(x + 40, ev["success"] * 100 + 3, f"{ev['success'] * 100:g}%", fontsize=12, color=INK,
                    ha="left", va="bottom", fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    b0 = base_evals[0]["success"]
    a1.text(-50, b0 * 100, f"{b0:.1%}", ha="right", va="center", fontsize=12, color=INK, fontweight="bold")
    if len(base_evals) > 1:
        bl = base_evals[-1]
        a1.text(bl["train_done"] + 85, bl["success"] * 100, f"{bl['success'] * 100:g}%\n(re-run)", ha="left",
                va="center", fontsize=11.5, color=INK, fontweight="bold")
    base_txt = " and ".join(f"{ev['success']:.1%}".replace(".0%", "%") for ev in base_evals)
    a1.plot([], [], "s", color=BASE, ms=9,
            label=f"test, 40 fixed scenes: imitation policy alone, random noise ({base_txt}; at the start and the end)")
    if zero_ev:
        a1.plot([], [], "^", color=BASE, ms=9,
                label=f"test, 40 fixed scenes: imitation policy alone, noise set to zero ({zero_ev['success'] * 100:g}%; "
                      "measured at 0, drawn just right)")
    a1.plot([], [], "o", color=ACTOR, ms=9,
            label="test, 40 fixed scenes: imitation policy with the actor's chosen noise (no exploration)")
    a1.plot([], [], color=GREY, lw=2, alpha=0.6, label="vertical bars: 95% interval (Wilson, 40 scenes)")
    a1.set_xlim(-160, n_ep + 230)
    a1.set_ylim(0, 100)
    a1.set_ylabel("LiftTray success (%)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1, frameon=False, fontsize=11.5)
    a1.set_title("Success: training attempts and test evaluations", loc="left")
    a1.tick_params(labelbottom=True)

    lx = [x["train_done"] for x in learner]
    a2.plot(lx, [x["q"] for x in learner], color=CRITIC, lw=2.2,
            label="critic's prediction Q(state, chosen noise), mean over replayed transitions")
    a2.plot(np.arange(1, len(cum) + 1), cum, color=INK, lw=2.2,
            label="return those transitions actually earned (discounted), mean over the replay buffer")
    a2.axhline(1 + bonus, color=GREY, lw=1.5, ls="--")
    a2.text(warm + 20, (1 + bonus) * 1.15,
            f"most any episode can earn: {1 + bonus:.2f} (progress 1 + success bonus {bonus:.2f})",
            ha="left", va="bottom", fontsize=11.5, color=INK)
    q_last, r_last = learner[-1]["q"], cum[-1]
    a2.annotate(f"critic {q_last:.0f} vs real {r_last:.2f}:\n~{q_last / r_last:.0f}\u00d7 too high",
                xy=(lx[-1], q_last), xytext=(lx[-1] - 700, q_last * 0.18), fontsize=12, color=INK,
                ha="left", fontweight="bold", arrowprops=dict(arrowstyle="->", color=GREY, lw=1.3))
    a2.set_yscale("log")
    a2.set_ylabel("expected discounted return\n(log scale)")
    a2.set_xlabel("training episodes (each = one LiftTray attempt)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=11.5)
    a2.set_title("Why: the critic's predictions ran away from the real returns, and the actor chased them",
                 loc="left")
    out = OUT / f"fig_dsrl_{RUN}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
