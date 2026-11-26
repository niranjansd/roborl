"""Figures for the RoboEval solution study report (learnrl).

    python3 -I make_figs.py            # writes fig_*.png next to this file

Numbers come from three places, named on each figure:
  - the repo (configs/settings.json, training/config.py, tuning/param_search.py, data/score_reward.py), run here;
  - the official human reference (RoboEval @ c8b7959 roboeval/challenge/human_reference.json, cached in src/);
  - the paper (arXiv:2611.11464, Tables 1, 4, 5) and the challenge results page, transcribed below.
"""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "roboeval"  # figures and data live outside the repo
REPO = (Path.home() / "code/learnrl/RoboEvalSolution")
sys.path.insert(0, str(REPO / "src"))

from roboeval_solution.data import score_reward as sr  # noqa: E402

sr._REFERENCE_PATH = HERE / "src" / "human_reference.json"

# palette (dataviz reference instance, light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, GREY = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": False, "font.family": "DejaVu Sans",
})
TASKS = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve")
SHORT = {"LiftPot": "Lift pot", "LiftTray": "Lift tray", "StackTwoBlocks": "Stack blocks",
         "StackSingleBookShelf": "Book to shelf", "CubeHandover": "Rod handover", "PackBox": "Pack box",
         "PickSingleBookFromTable": "Pick book", "RotateValve": "Rotate valves"}


def save(fig, name):
    p = HERE / name
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def tint(hex_, a=0.14):
    h = hex_.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def box(ax, x, y, w, h, text, color=BLUE, fs=12, dashed=False, hatch=None, bold_first=True, fill=True):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                       fc=tint(color) if fill else "white", ec=color, lw=2.0,
                       ls=(0, (5, 3)) if dashed else "-", hatch=hatch)
    ax.add_patch(p)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h / 2, lines[0] + "\n" + " " * 0, ha="center", va="bottom", fontsize=fs,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h / 2, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs - 1, color=INK,
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold_first else "normal")
    return p


def arrow(ax, x0, y0, x1, y1, color=INK2, text=None, fs=11, rad=0.0, lw=2.0, toff=(0, 0.012), style="-|>"):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=16, lw=lw, color=color,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    if text:
        ax.text((x0 + x1) / 2 + toff[0], (y0 + y1) / 2 + toff[1], text, ha="center", va="bottom", fontsize=fs,
                color=INK, bbox=dict(fc="white", ec="none", pad=1.5))


def canvas(w=13, h=6.5):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# ── Tab 0: overview ───────────────────────────────────────────────────────────────────────────────────────────────
def fig_system():
    fig, ax = canvas(13, 7.2)
    # trainer
    ax.add_patch(Rectangle((0.01, 0.06), 0.34, 0.86, fc="none", ec=BLUE, lw=1.5, ls=(0, (2, 3))))
    ax.text(0.18, 0.94, "TRAINER  (1x H200, then 8x B300)", ha="center", fontsize=13, fontweight="bold", color=BLUE)
    box(ax, 0.03, 0.70, 0.30, 0.17, "train.py\none long run, 58k steps\nexports a policy every 250 steps", BLUE)
    box(ax, 0.03, 0.44, 0.30, 0.19, "DataRefresher (flywheel.py)\nnew data swapped in while training\nage-decayed source shares",
        BLUE)
    box(ax, 0.03, 0.12, 0.30, 0.24, "compute_advantages.py\nscore-exact reward r = g·Δm\nbaseline α·V̂ from recorded heads\nGAE λ=0.95 → Ã per frame",
        BLUE)
    arrow(ax, 0.18, 0.36, 0.18, 0.44)
    arrow(ax, 0.18, 0.63, 0.18, 0.70)
    # bucket
    box(ax, 0.40, 0.33, 0.20, 0.36,
        "HF Storage Bucket\npolicies/  (exports)\nrollouts/  (collects)\nrecovery/ (branches)\nscripted/  (demos)\n\nbucket_daemon.py\non both machines",
        VIOLET, fs=12)
    # collector
    ax.add_patch(Rectangle((0.65, 0.06), 0.34, 0.86, fc="none", ec=ORANGE, lw=1.5, ls=(0, (2, 3))))
    ax.text(0.82, 0.94, "COLLECTOR  (1 GPU + 24 CPU cores)", ha="center", fontsize=13, fontweight="bold",
            color=ORANGE)
    box(ax, 0.67, 0.70, 0.30, 0.17, "1. Recovery cascade\nbranch last collect's failures,\nkeep full-reward continuations", ORANGE)
    box(ax, 0.67, 0.44, 0.30, 0.19, "2. Scripted generation\nprivileged controllers, 8 tasks\n+ injected-error hard cases", ORANGE)
    box(ax, 0.67, 0.12, 0.30, 0.24,
        "3. Collect 2,000 episodes\nserve_policy.py (batched, best-of-N)\n20 MuJoCo workers, official scorer\nThompson-sampled settings / episode",
        ORANGE)
    arrow(ax, 0.82, 0.70, 0.82, 0.63)
    arrow(ax, 0.82, 0.44, 0.82, 0.36)
    arrow(ax, 0.97, 0.20, 0.97, 0.80, rad=0.0, color=GREY, lw=1.5)
    ax.text(0.985, 0.50, "loop forever", rotation=90, ha="center", va="center", fontsize=11, color=INK2)
    # flows
    arrow(ax, 0.33, 0.73, 0.40, 0.62, color=BLUE)
    ax.text(0.375, 0.77, "policy\nexports", ha="center", fontsize=11.5, color=BLUE)
    arrow(ax, 0.60, 0.62, 0.67, 0.73, color=BLUE)
    ax.text(0.625, 0.77, "newest\npolicy", ha="center", fontsize=11.5, color=BLUE)
    arrow(ax, 0.67, 0.20, 0.60, 0.36, color=ORANGE)
    ax.text(0.618, 0.12, "episodes\n+ head\noutputs", ha="center", fontsize=11.5, color=ORANGE)
    arrow(ax, 0.40, 0.36, 0.33, 0.20, color=ORANGE)
    ax.text(0.375, 0.15, "new\ndata", ha="center", fontsize=11.5, color=ORANGE)
    ax.text(0.5, 0.01, "Both roles are one command: scripts/rl_loop.py --config configs/{trainer,collector}.yaml",
            ha="center", fontsize=12, color=INK2)
    save(fig, "fig_system.png")


def fig_milestones():
    # author-reported milestones (paper §3.6 / Tables 1, 4, 5; challenge results page)
    rows = [
        ("Human demos, replayed under the rules", 0.875, "demo"),
        ("Generic RL loop, ~2 days on 1 GPU", 0.85, "collect"),
        ("+ scripted data, plateau from ~step 50k", 0.97, "collect"),
        ("Best single checkpoint, tuned settings", 0.981, "heldout"),
        ("Final: weight average + per-task settings", 0.990, "heldout"),
        ("Organisers' re-run, 1,000 hidden seeds/task", 0.988, "official"),
        ("Official seeds 1000-1049 (50/task)", 0.987, "official"),
    ]
    style = {"demo": (GREY, "s", "demonstrations (Table 1 mean)"),
             "collect": (ORANGE, "o", "collect episodes (settings still exploring)"),
             "heldout": (BLUE, "D", "author's held-out seeds, 500 episodes/task"),
             "official": (AQUA, "^", "challenge evaluation")}
    fig, ax = plt.subplots(figsize=(13, 5.6))
    y = np.arange(len(rows))[::-1]
    seen = set()
    for yi, (lab, v, kind) in zip(y, rows):
        c, m, leg = style[kind]
        ax.plot([0.80, v], [yi, yi], color=GRID, lw=2, zorder=1)
        ax.scatter([v], [yi], s=130, color=c, marker=m, zorder=3, edgecolor="white", linewidth=2,
                   label=None if kind in seen else leg)
        seen.add(kind)
        ax.text(v + 0.003, yi, f"{v:.3f}" if kind != "collect" else f"~{v:.2f}", va="center", fontsize=12)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.80, 1.005)
    ax.set_xlabel("RoboEval Diagnostic Score (RDS, 1.0 = perfect)")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, bbox_to_anchor=(-0.3, -0.33), ncol=2)
    ax.set_title("The score journey, as reported by the author (different seed sets; read across rows with care)",
                 loc="left", fontsize=14)
    save(fig, "fig_milestones.png")


# ── Tab 1: challenge and score ────────────────────────────────────────────────────────────────────────────────────
def fig_rds_tree():
    fig, ax = canvas(13, 5.4)
    box(ax, 0.36, 0.80, 0.28, 0.15, "Task score  (per task, mean over episodes)", INK2, fs=13, bold_first=True)
    box(ax, 0.02, 0.42, 0.22, 0.24, "Outcome  O\n0.7·success\n+ 0.3·stage progress", BLUE)
    box(ax, 0.29, 0.42, 0.21, 0.24, "Safety  S  (×0.3)\nself / env collisions,\nslips, joint & Cart. jerk", ORANGE)
    box(ax, 0.54, 0.42, 0.21, 0.24, "Efficiency  E  (×0.2)\nCart. / joint / orient.\npath length, time", AQUA)
    box(ax, 0.78, 0.42, 0.21, 0.24, "Coordination C (×0.1)\narm-speed and\ngripper-height gaps", VIOLET)
    for x in (0.13, 0.395, 0.645, 0.885):
        arrow(ax, x, 0.66, 0.5, 0.80, color=GREY, lw=1.5)
    ax.text(0.5, 0.28, "score = 0.4·O  +  O · (0.3·S + 0.2·E + 0.1·C)", ha="center", fontsize=17,
            fontweight="bold", family="DejaVu Sans Mono")
    ax.text(0.5, 0.15, "Each behaviour metric scores 1 at or better than the human median, else (ref + c)/(v + c).\n"
                       "Behaviour is multiplied by O: doing nothing scores 0.  RDS = mean of the 8 task scores.",
            ha="center", fontsize=12.5, color=INK2, linespacing=1.4)
    save(fig, "fig_rds_tree.png")


def fig_phi():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    ax = axes[0]
    x = np.linspace(0, 3, 400)
    ax.plot(x, sr._phi("cpl", x, 1.0), color=BLUE, lw=2.5)
    ax.axvline(1.0, color=GREY, lw=1.5, ls=(0, (4, 3)))
    ax.text(1.03, 0.30, "human median", color=INK2, fontsize=12)
    ax.set_xlabel("metric value / human median (e.g. path length)")
    ax.set_ylabel("metric score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Continuous metric: c = 10% of the reference", loc="left", fontsize=13.5)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    for v in (1.5, 2.0):
        s = float(sr._phi("cpl", v, 1.0))
        ax.scatter([v], [s], color=BLUE, s=60, zorder=3)
        ax.text(v + 0.05, s + 0.03, f"{v:.1f}x → {s:.2f}", fontsize=12)
    ax = axes[1]
    ev = np.arange(0, 7)
    ax.bar(ev, sr._phi("ecc", ev, 0.0), color=ORANGE, width=0.6)
    for e in ev:
        ax.text(e, float(sr._phi("ecc", e, 0.0)) + 0.02, f"{float(sr._phi('ecc', e, 0.0)):.2f}", ha="center",
                fontsize=12)
    ax.set_xlabel("collisions in the episode (human median = 0)")
    ax.set_ylim(0, 1.12)
    ax.set_title("Count metric: c = 1 event", loc="left", fontsize=13.5)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    fig.suptitle("Behaviour metrics saturate at the human median: no reward for beating it, a hyperbolic penalty for "
                 "falling short", x=0.01, ha="left", fontsize=14.5, y=1.02)
    save(fig, "fig_phi.png")


def fig_cost_heatmap():
    """Task score lost when ONE metric's episode mean is worse than the human median (success = 1, every other metric
    at the median), computed with the repo's score_reward.task_score_and_grad (the official formula). The loss is
    relative to each task's own reference, so it is the same for every task except where a count metric's reference
    is not 0 (env collisions: StackSingleBookShelf 1, RotateValve 6)."""
    ref = sr.human_reference()
    metrics = ["cpl", "jpl", "opl", "ct", "scc", "ecc", "sc", "mjj", "mcj", "bavd", "bgvd"]
    names = {"cpl": "Cart. path", "jpl": "joint path", "opl": "orient. path", "ct": "time", "scc": "self collisions",
             "ecc": "env collisions", "sc": "slips", "mjj": "joint jerk", "mcj": "Cart. jerk", "bavd": "arm-speed gap",
             "bgvd": "grip-height gap"}
    fam_of = {k: f for f, ks in sr.FAMILIES.items() for k in ks}
    col = {"safety": ORANGE, "efficiency": AQUA, "coordination": VIOLET}
    M = np.zeros((len(TASKS), len(metrics) + 2))
    for i, f in enumerate(TASKS):
        base = np.array([1.0, 1.0] + [ref[f][k] for k in sr.BEHAVIOUR])
        for j, k in enumerate(metrics):
            m = base.copy()
            idx = sr.MI[k]
            m[idx] = m[idx] + 1.0 if k in sr.COUNT_METRICS else 1.5 * m[idx]
            M[i, j] = 1.0 - sr.task_score_and_grad(f, m, None)[0]
        m = base.copy()  # one failure in 50 episodes, stage progress 0.5 on it
        m[sr.MI["success"]] = 49 / 50
        m[sr.MI["tp"]] = (49 + 0.5) / 50
        M[i, -2] = 1.0 - sr.task_score_and_grad(f, m, None)[0]
        m = base.copy()  # one env collision in ONE of 50 episodes
        m[sr.MI["ecc"]] += 1 / 50
        M[i, -1] = 1.0 - sr.task_score_and_grad(f, m, None)[0]
    lift = TASKS.index("LiftPot")
    vals = list(M[lift, :len(metrics)]) + [M[lift, -2]]
    labs = [names[k] + ("\n(+1 per ep.)" if k in sr.COUNT_METRICS else "\n(1.5x)") for k in metrics] + \
        ["1 failure\nin 50 eps"]
    colors = [col[fam_of[k]] for k in metrics] + [BLUE]
    labs = [l.replace("\n", " ") for l in labs]
    fig, ax = plt.subplots(figsize=(13, 6.0))
    x = np.arange(len(vals))[::-1]
    ax.barh(x, vals, color=colors, height=0.62)
    for xi, v in zip(x, vals):
        ax.text(v + 0.0003, xi, f"{v:.3f}", va="center", fontsize=12)
    ax.set_yticks(x, labs, fontsize=12)
    ax.set_xlabel("task score lost")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f) for f, c in col.items()] + [Patch(color=BLUE, label="outcome")],
              frameon=False, ncol=1, loc="lower right")
    ax.set_title("What a shortfall costs: one metric worse than the human median vs one failed episode",
                 loc="left", fontsize=14)
    save(fig, "fig_cost.png")
    np.savetxt(HERE / "cost_by_task.csv", M, delimiter=",", fmt="%.5f",
               header="rows=" + ";".join(TASKS) + " cols=" + ";".join(metrics + ["one_failure_in_50",
                                                                                   "one_env_collision_in_50"]))
    return M, metrics


def fig_demo_quality():
    # paper Table 1: demos successful/all, reaching every stage ("full"), demo RDS
    t1 = {"LiftPot": (72, 77, 68, 0.914), "LiftTray": (100, 154, 100, 0.698), "StackTwoBlocks": (135, 141, 1, 0.830),
          "StackSingleBookShelf": (66, 73, 66, 0.909), "CubeHandover": (98, 101, 98, 0.938),
          "PackBox": (98, 99, 2, 0.850), "PickSingleBookFromTable": (83, 92, 83, 0.882),
          "RotateValve": (115, 115, 115, 0.981)}
    fig, ax = plt.subplots(figsize=(13, 5.2))
    x = np.arange(len(TASKS))
    succ = [100 * t1[t][0] / t1[t][1] for t in TASKS]
    full = [100 * t1[t][2] / t1[t][1] for t in TASKS]
    w = 0.36
    ax.bar(x - w / 2 - 0.01, succ, w, color=BLUE, label="succeed")
    ax.bar(x + w / 2 + 0.01, full, w, color=ORANGE, label="succeed AND reach every scored stage")
    for xi, (s, f, t) in enumerate(zip(succ, full, TASKS)):
        ax.text(xi - w / 2 - 0.01, s + 1.5, f"{s:.0f}", ha="center", fontsize=11)
        ax.text(xi + w / 2 + 0.01, f + 1.5, f"{f:.0f}", ha="center", fontsize=11)
    ax.set_xticks(x, [f"{SHORT[t]}\nn={t1[t][1]}\ndemo RDS {t1[t][3]:.2f}" for t in TASKS], fontsize=11.5)
    ax.set_ylabel("% of the task's demonstrations")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2)
    ax.set_title("The human demos are not a ceiling: two tasks' demos almost never reach every stage", loc="left",
                 fontsize=14, pad=34)
    save(fig, "fig_demo_quality.png")


# ── Tab 2: model ──────────────────────────────────────────────────────────────────────────────────────────────────
def fig_arch():
    fig, ax = canvas(13, 7.6)
    # inputs
    box(ax, 0.01, 0.78, 0.17, 0.13, "5 cameras\n256x256 RGB each", ORANGE)
    box(ax, 0.01, 0.60, 0.17, 0.12, "Joint state, 30-D\npositions, grippers,\nvelocities", ORANGE, fs=11)
    box(ax, 0.01, 0.45, 0.17, 0.10, "Task id\n(no text prompt)", ORANGE)
    box(ax, 0.01, 0.30, 0.17, 0.10, "Advantage token\non / off (CFG)", ORANGE)
    box(ax, 0.01, 0.13, 0.17, 0.12, "FAST tokens\nof the target chunk", GREY, dashed=True, hatch="//")
    # encoders
    box(ax, 0.22, 0.78, 0.17, 0.13, "SigLIP So400m/16\nshared, trained;\nper-camera Linear", BLUE)
    box(ax, 0.22, 0.60, 0.17, 0.12, "State tokenizer\n2 continuous +\n30 binned tokens", BLUE, fs=11)
    for y0, y1 in ((0.845, 0.845), (0.66, 0.66)):
        arrow(ax, 0.18, y0, 0.22, y1)
    # VLM
    box(ax, 0.43, 0.40, 0.20, 0.51,
        "Gemma 2B VLM\n(prefix, 18 layers,\n≈1.98B params)\n\n1,280 image tokens\n+ value query VV\n+ task token\n+ 32 state tokens\n+ advantage token",
        BLUE, fs=12)
    for y in (0.845, 0.66):
        arrow(ax, 0.39, y, 0.43, y)
    arrow(ax, 0.18, 0.50, 0.43, 0.50)
    arrow(ax, 0.18, 0.35, 0.43, 0.43)
    # value heads
    box(ax, 0.67, 0.76, 0.32, 0.15,
        "Value heads on VV\nP(success), completion, P(stage j) x5,\nbehaviour-to-go x11  (+ elapsed time)", AQUA, fs=11)
    arrow(ax, 0.63, 0.835, 0.67, 0.835)
    # KV + expert
    box(ax, 0.67, 0.56, 0.16, 0.15, "KV transform\nlearned mix of the\nVLM layers' KV cache", BLUE, fs=11)
    arrow(ax, 0.63, 0.635, 0.67, 0.635)
    box(ax, 0.67, 0.21, 0.32, 0.30,
        "Action expert  Gemma 300M\n≈0.31B params; AdaRMS on\nflow time + task + advantage\n\nsuffix: 30 noisy action tokens\n+ Q query QQ",
        BLUE, fs=12)
    arrow(ax, 0.75, 0.56, 0.80, 0.51)
    # outputs
    box(ax, 0.67, 0.01, 0.15, 0.15, "Velocity field\n30 x 14 actions\n(flow matching)", INK2, fs=11)
    box(ax, 0.84, 0.01, 0.15, 0.15, "Q head on QQ\nΔ[success, stages,\nto-go] = 17 values", AQUA, fs=11)
    arrow(ax, 0.745, 0.21, 0.745, 0.16)
    arrow(ax, 0.915, 0.21, 0.915, 0.16)
    # training-only FAST
    box(ax, 0.22, 0.10, 0.17, 0.18, "FAST-QQ query\ntraining only:\nsame values, from\nthe FAST tokens", GREY, dashed=True,
        hatch="//", fs=11)
    arrow(ax, 0.18, 0.19, 0.22, 0.19, color=GREY)
    arrow(ax, 0.39, 0.22, 0.43, 0.41, color=GREY)
    # legend
    lx, ly = 0.43, 0.13
    for i, (c, t, dash, hatch) in enumerate([(ORANGE, "input", False, None), (BLUE, "trained network", False, None),
                                             (AQUA, "value / Q heads (critic)", False, None),
                                             (GREY, "training-only", True, "//")]):
        ax.add_patch(FancyBboxPatch((lx, ly - i * 0.045), 0.025, 0.028, boxstyle="round,pad=0.002",
                                    fc=tint(c), ec=c, lw=1.8, ls=(0, (4, 2)) if dash else "-", hatch=hatch))
        ax.text(lx + 0.035, ly - i * 0.045 + 0.014, t, va="center", fontsize=11.5)
    ax.text(0.01, 0.97, "PiModified (π0.5 + critic heads): one network is both the policy and its own critic; "
                        "all of it is trained (≈2.7B params)", fontsize=13.5, fontweight="bold")
    save(fig, "fig_arch.png")


def fig_attention():
    """Attention mask with the repo's rules (openpi make_attn_mask: cumsum of ar flags; a token sees every token
    whose group <= its own), group sizes compressed for drawing."""
    groups = [("images\n1,280", 4, False, "p"), ("VV", 1, False, "p"), ("task", 1, False, "p"),
              ("state\n32", 2, True, "p"), ("adv", 1, True, "p"), ("FAST\n≤96", 3, "causal", "p"),
              ("FAST-QQ", 1, True, "p"), ("actions\n30", 3, True, "s"), ("QQ", 1, False, "s")]
    labels, ar, kind = [], [], []
    for name, n, a, k in groups:
        for i in range(n):
            labels.append(name if i == 0 else "")
            if a == "causal":
                ar.append(True)
            else:
                ar.append(bool(a) if i == 0 else False)
            kind.append(k)
    ar = np.array(ar)
    kind = np.array(kind)
    N = len(ar)
    pre = kind == "p"
    cs = np.cumsum(ar[pre])
    P = pre.sum()
    M = np.zeros((N, N), bool)
    M[:P, :P] = cs[None, :] <= cs[:, None]
    # suffix: sees the prefix without FAST / FAST-QQ (dropped from the KV cache) + its own group (bidirectional)
    visible_prefix = np.ones(P, bool)
    visible_prefix[-4:] = False  # FAST (3 drawn) + FAST-QQ
    M[P:, :P] = visible_prefix[None, :]
    M[P:, P:] = True
    fig, ax = plt.subplots(figsize=(10.5, 9.2))
    img = np.where(M, 1.0, 0.0)
    ax.imshow(img, cmap=matplotlib.colors.ListedColormap(["#ffffff", BLUE]), vmin=0, vmax=1)
    for k in range(N + 1):
        ax.axhline(k - 0.5, color=GRID, lw=0.8)
        ax.axvline(k - 0.5, color=GRID, lw=0.8)
    edges = np.cumsum([0] + [g[1] for g in groups])
    centers = [(edges[i] + edges[i + 1] - 1) / 2 for i in range(len(groups))]
    names = [g[0] for g in groups]
    ax.set_xticks(centers, names, fontsize=11)
    ax.set_yticks(centers, names, fontsize=11)
    for e in edges[1:-1]:
        ax.axhline(e - 0.5, color=INK2, lw=1.4)
        ax.axvline(e - 0.5, color=INK2, lw=1.4)
    ax.axhline(P - 0.5, color=ORANGE, lw=3)
    ax.axvline(P - 0.5, color=ORANGE, lw=3)
    ax.set_xlabel("key (is attended to)")
    ax.set_ylabel("query (attends)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_title("Who sees whom (blue = allowed). VV sees only images + task; actions never see FAST.\n"
                 "Prefix = VLM (above/left of the orange line), suffix = action expert. Block sizes not to scale.",
                 fontsize=12.5, loc="left", y=-0.10)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig_attention.png")


# ── Tab 3: reward and advantages ──────────────────────────────────────────────────────────────────────────────────
def fig_adv_pipeline():
    fig, ax = canvas(13, 5.0)
    steps = [("Per-step metric\nincrements Δm_t\n(13 official metrics,\nfail fine at the end)", ORANGE),
             ("Reward\n$r_t = g \\cdot \\Delta m_t$\n+ completion\nshaping Φ", BLUE),
             ("Baseline\n$b_t = \\alpha \\hat V_t$\n$\\hat V$ from the heads\nrecorded at collect", AQUA),
             ("GAE (γ=1, λ=0.95)\n$\\delta_t = r_t + b_{t+1} - b_t$\n$A_t = \\sum_k \\lambda^k \\delta_{t+k}$", BLUE),
             ("Normalise\nper task, −0.2,\nclip to ±2  →  Ã", VIOLET)]
    w, gap = 0.17, 0.03
    for i, (t, c) in enumerate(steps):
        x = 0.01 + i * (w + gap)
        box(ax, x, 0.42, w, 0.42, t, c, fs=12)
        if i:
            arrow(ax, x - gap, 0.63, x, 0.63)
    box(ax, 0.30, 0.03, 0.31, 0.24, "Use 1: sampling weight\nframe drawn ∝ exp(Ã)\n(advantage-weighted regression)", GREEN,
        fs=12)
    box(ax, 0.65, 0.03, 0.34, 0.24, "Use 2: advantage token\nÃ ≥ 0 → token on (mostly)\nÃ < 0 → off;  CFG at inference",
        GREEN, fs=12)
    arrow(ax, 0.905, 0.42, 0.50, 0.27, rad=-0.1)
    arrow(ax, 0.905, 0.42, 0.82, 0.27)
    ax.text(0.01, 0.30, "g = gradient of the task score\nat the policy's current\nmean metrics (re-fit per collect)",
            fontsize=11.5, color=INK2, va="top")
    save(fig, "fig_adv_pipeline.png")


def fig_adv_usage():
    A = np.linspace(-3, 3, 601)
    w = np.exp(np.clip(A, -2, 2))
    t = np.clip(A / 2.0, 0, 1)
    p_neutral = np.where(A < 0, 1.0, (1 - t) * 0.5 + t * 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.plot(A, w / np.exp(0), color=GREEN, lw=2.5)
    ax.set_yscale("log")
    ax.set_xlabel("normalised advantage Ã")
    ax.set_ylabel("sampling weight (vs Ã = 0)")
    ax.set_title("Use 1: how often a frame is trained on", loc="left", fontsize=13.5)
    ax.grid(color=GRID, lw=1)
    ax.text(2.05, 6.0, "capped at e² ≈ 7.4x", fontsize=12)
    ax.text(-2.95, 0.16, "floor e⁻² ≈ 0.14x", fontsize=12)
    ax = axes[1]
    ax.plot(A, 1 - p_neutral, color=GREEN, lw=2.5)
    ax.set_xlabel("normalised advantage Ã")
    ax.set_ylabel("P(advantage token is on)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Use 2: the 'good action' label in training", loc="left", fontsize=13.5)
    ax.grid(color=GRID, lw=1)
    ax.text(0.15, 0.25, "0.5 at Ã = 0, rising to 0.9 at Ã ≥ 2", fontsize=12)
    ax.text(-2.9, 0.06, "always off when Ã < 0", fontsize=12)
    save(fig, "fig_adv_usage.png")


def fig_gae_toy():
    """A synthetic 200-step episode scored with the repo's sr.gae: the recorded P(success) dips at a fumble and
    recovers after a regrasp; success at the end. Shows that A_t concentrates where the value changes."""
    T = 200
    t = np.arange(T)
    p = np.full(T, 0.62)
    p[60:80] = np.linspace(0.62, 0.20, 20)
    p[80:110] = 0.20
    p[110:140] = np.linspace(0.20, 0.90, 30)
    p[140:] = np.linspace(0.90, 0.98, T - 140)
    rng = np.random.default_rng(0)
    p = np.clip(p + rng.normal(0, 0.015, T), 0, 1)
    g_succ = 0.655 + 0.3  # success weight at the reference + the completion-potential term (code: g_success + 0.3)
    r = np.zeros(T)
    r[:] = -0.0004  # tiny per-step time / path cost
    r[-1] += g_succ
    alpha = 0.8
    V = alpha * g_succ * p
    A = sr.gae(r, V, 0.95)
    A_mc = sr.returns_to_go(r) - V  # λ = 1 (Monte-Carlo) for contrast
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
    ax = axes[0]
    ax.plot(t, p, color=AQUA, lw=2.5)
    ax.set_ylabel("recorded P(success)")
    ax.set_ylim(0, 1.05)
    ax.axvspan(60, 80, color=tint(RED, 0.18), lw=0)
    ax.axvspan(110, 140, color=tint(GREEN, 0.18), lw=0)
    ax.text(61, 0.85, "fumble", fontsize=12)
    ax.text(111, 0.4, "regrasp works", fontsize=12)
    ax.grid(color=GRID, lw=1)
    ax.set_title("Illustration (synthetic episode, real GAE code): the advantage marks the frames where the "
                 "outlook changed", loc="left", fontsize=13.5)
    ax = axes[1]
    ax.axhline(0, color=GREY, lw=1.2)
    ax.plot(t, A, color=BLUE, lw=2.5, label="GAE λ = 0.95 (used)")
    ax.plot(t, A_mc, color=ORANGE, lw=2.0, ls=(0, (5, 3)), label="λ = 1: return − baseline")
    ax.axvspan(60, 80, color=tint(RED, 0.18), lw=0)
    ax.axvspan(110, 140, color=tint(GREEN, 0.18), lw=0)
    ax.set_ylabel("advantage A_t")
    ax.set_xlabel("frame (20 Hz)")
    ax.grid(color=GRID, lw=1)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_gae_toy.png")


# ── Tab 4: loop and infra ─────────────────────────────────────────────────────────────────────────────────────────
def fig_lr():
    """LR as configured in configs/trainer.yaml through CosineDecayWithCooldown (openpi warmup+cosine)."""
    warm, peak, decay_steps, decay_lr = 1000, 1.36e-4, 100_000, 1.36e-5
    c0, cn, clr, stop = 56_000, 2500, 3.0e-6, 58_000
    s = np.arange(0, stop + 1)

    def base(step):
        step = np.asarray(step, float)
        w = peak * step / warm
        prog = np.clip((step - warm) / (decay_steps - warm), 0, 1)
        cos = decay_lr + 0.5 * (peak - decay_lr) * (1 + np.cos(np.pi * prog))
        return np.where(step < warm, w, cos)

    lr_s = float(base(c0))
    frac = np.clip((s - c0) / cn, 0, 1)
    lr = np.where(s < c0, base(s), clr + 0.5 * (lr_s - clr) * (1 + np.cos(np.pi * frac)))
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(s / 1000, lr * 1e5, color=BLUE, lw=2.5)
    ax.plot(np.arange(stop, decay_steps) / 1000, base(np.arange(stop, decay_steps)) * 1e5, color=GREY, lw=1.8,
            ls=(0, (4, 3)), label="cosine to 100k (never reached)")
    ax.axvline(42, color=ORANGE, lw=1.8, ls=(0, (2, 2)))
    ax.text(42.4, 12.0, "step 42k: moved\nto 8x B300", fontsize=12, color=INK)
    ax.text(c0 / 1000 - 0.5, 2.0, "cooldown\n56k→58.5k", fontsize=12, ha="right")
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel("learning rate (×1e-5)")
    ax.set_xlim(0, 100)
    ax.grid(color=GRID, lw=1)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Learning-rate schedule as configured in trainer.yaml (batch 2,816; peak = 2.5e-5·√(2816/96))",
                 loc="left", fontsize=13.5)
    save(fig, "fig_lr.png")


def fig_mix():
    """Sampling mass of one data source vs its age (flywheel.age_decay with the final run's defaults)."""
    age = np.linspace(0, 8000, 400)
    share = 0.8 ** (age / 1000)
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(age / 1000, share, color=ORANGE, lw=2.5, label="a collect / recovery run / scripted generation")
    ax.axhline(0.5, color=BLUE, lw=2.5, label="human demos (fixed share 0.5, advantage −1)")
    for k in (1, 3, 5):
        v = 0.8 ** k
        ax.scatter([k], [v], color=ORANGE, s=50, zorder=3)
        ax.text(k + 0.08, v + 0.03, f"{v:.2f}", fontsize=12)
    ax.set_xlabel("training steps since the source joined (thousands)")
    ax.set_ylabel("sample share per frame")
    ax.set_ylim(0, 1.08)
    ax.grid(color=GRID, lw=1)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Fresh on-policy data dominates: each source's share decays ×0.8 per 1,000 steps "
                 "(newest 6 collects / 6 recovery runs / 8 scripted generations kept)", loc="left", fontsize=13)
    save(fig, "fig_mix.png")


# ── Tab 5: inference and Thompson sampling ────────────────────────────────────────────────────────────────────────
def fig_inference():
    fig, ax = canvas(13, 5.6)
    seq = [("Observation\n5 images, state,\ntask, elapsed time", ORANGE),
           ("Prefix once\nVLM → KV cache,\nP(success), stages", BLUE),
           ("N candidates\ncorrelated noise ×\ntemperature, 5-19\nwarped flow steps", BLUE),
           ("CFG each step\n$v = v_u + w\\,(v_c - v_u)$\n+ inpaint the first\n'keep' actions", BLUE),
           ("Q head ranks\nby Δsuccess or\nscore-weighted Δψ\n→ best chunk", AQUA),
           ("Execute 'replan'\nactions, resampled\nto 'speed';\ngripper threshold", ORANGE)]
    w, gap = 0.145, 0.022
    for i, (t, c) in enumerate(seq):
        x = 0.01 + i * (w + gap)
        box(ax, x, 0.42, w, 0.44, t, c, fs=11.5)
        if i:
            arrow(ax, x - gap, 0.64, x, 0.64)
    ax.text(0.5, 0.18, "↻  the next call comes after 'replan' env steps.  Stall boost: if P(success) drops or stays flat, the next 3 calls\n"
                       "use 1.5x noise and the best of all N candidates.", ha="center", fontsize=12, color=INK2)
    ax.text(0.01, 0.95, "One policy call. Every quoted setting is chosen per task by the Thompson sampler.", fontsize=13.5,
            fontweight="bold")
    save(fig, "fig_inference.png")


def fig_settings():
    from roboeval_solution.tuning.param_search import DEFAULT_SPACE

    best = json.loads((REPO / "configs" / "settings.json").read_text())["best"]
    space = {p.name: p for p in DEFAULT_SPACE}
    order = ["num_steps", "noise_temperature", "correlation_beta", "cfg_scale", "num_candidates", "rank_full",
             "time_warp", "replan", "keep", "inpaint_snap", "inpaint_pin_alpha", "inpaint_correction_step_cap",
             "time_threshold_inpaint", "exec_speed", "gripper_threshold", "hide_velocity", "hide_front",
             "hide_external", "stall_boost"]
    nice = {"num_steps": "flow steps", "noise_temperature": "noise temperature", "correlation_beta": "noise correlation β",
            "cfg_scale": "CFG scale", "num_candidates": "best of k", "rank_full": "rank by full score",
            "time_warp": "flow time warp", "replan": "actions executed", "keep": "actions inpainted",
            "inpaint_snap": "hard inpaint pin", "inpaint_pin_alpha": "soft pin α",
            "inpaint_correction_step_cap": "inpaint step cap", "time_threshold_inpaint": "inpaint until t",
            "exec_speed": "playback speed", "gripper_threshold": "gripper threshold", "hide_velocity": "hide velocity",
            "hide_front": "hide front cam", "hide_external": "hide external cam", "stall_boost": "stall boost mode"}
    U = np.full((len(order), len(TASKS)), np.nan)
    txt = [["" for _ in TASKS] for _ in order]
    for j, t in enumerate(TASKS):
        for i, k in enumerate(order):
            v = best[t].get(k)
            if v is None:
                txt[i][j] = "–"
                continue
            p = space[k]
            if p.kind == "binary":
                U[i, j] = float(v)
                txt[i][j] = "on" if v else "off"
            else:
                U[i, j] = float(np.clip(p.to_u(float(v)), 0, 1))
                txt[i][j] = f"{v:g}" if p.kind == "integer" else f"{v:.2g}"
    fig, ax = plt.subplots(figsize=(13, 9.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd",
                                                                     "#0e3d7e"])
    cmap.set_bad("#f4f4f4")
    ax.imshow(np.ma.masked_invalid(U), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(order)):
        for j in range(len(TASKS)):
            u = U[i, j]
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=11.5,
                    color="white" if (np.isfinite(u) and u > 0.62) else INK)
    ranges = []
    for k in order:
        p = space[k]
        ranges.append("0/1" if p.kind == "binary" else f"{p.lo:g}–{p.hi:g}" + (" log" if p.log else ""))
    ax.set_yticks(range(len(order)), [f"{nice[k]}  [{r}]" for k, r in zip(order, ranges)])
    ax.set_xticks(range(len(TASKS)), [SHORT[t] for t in TASKS], rotation=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    for b in (6.5, 12.5, 14.5):
        ax.axhline(b, color=INK2, lw=1.5)
    ax.set_title("Final per-task inference settings (configs/settings.json); shade = position in the searched range, "
                 "'–' = inactive", loc="left", fontsize=13, y=-0.06)
    save(fig, "fig_settings.png")


# ── Tab 6: scripted demos and recovery ────────────────────────────────────────────────────────────────────────────
def fig_recovery():
    """Schematic P(success) trace of a failed episode with recovery's branch points (sim/recovery.py)."""
    T = 300
    t = np.arange(T)
    rng = np.random.default_rng(3)
    p = np.interp(t, [0, 60, 110, 160, 175, 188, 230, 300], [0.55, 0.65, 0.82, 0.66, 0.56, 0.15, 0.08, 0.05])
    p = np.clip(p + rng.normal(0, 0.012, T), 0, 1)
    run = np.maximum.accumulate(p)
    cand = np.flatnonzero((run - p >= 0.3) & (p < 0.5) & (run >= 0.6))
    t_drop = int(cand[0])
    lo = max(t_drop - 60, 0)
    t_peak = lo + int(np.argmax(p[lo:t_drop + 1]))
    t_back = t_drop - 40
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.plot(t / 20, p, color=AQUA, lw=2.5, label="recorded P(success) of the failed episode")
    for tt, name, c, dy in ((t_peak, "peak: P̂ max in the 3 s before the drop", VIOLET, 0.12),
                            (t_back, "back2s: 2 s before the drop", BLUE, 0.30),
                            (t_drop, "drop / reverse / perturb / retry: at the drop", RED, 0.48)):
        ax.axvline(tt / 20, color=c, lw=2.0, ls=(0, (4, 3)))
        ax.text(tt / 20 + 0.1, dy + 0.4, name, fontsize=12, color=INK,
                bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlabel("episode time (s)")
    ax.set_ylabel("P̂(success)")
    ax.set_ylim(0, 1.05)
    ax.grid(color=GRID, lw=1)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Where recovery branches a failed episode (schematic trace; the rules are the code's: drop ≥ 0.3 "
                 "below a running max ≥ 0.6)", loc="left", fontsize=13)
    save(fig, "fig_recovery.png")


def fig_cascade():
    fig, ax = canvas(13, 4.6)
    box(ax, 0.01, 0.35, 0.16, 0.36, "Failed or\nstage-skipping\nepisode", RED)
    box(ax, 0.22, 0.55, 0.36, 0.33, "Chain 1 (policy continues)\ndrop → perturb → reverse\n→ peak → back2s\nfirst full-reward try wins",
        BLUE, fs=12)
    box(ax, 0.22, 0.08, 0.36, 0.33, "Chain 2 (scripted takes over)\nretry: open, rise, fresh\nscripted attempt from the\nprops as they lie", ORANGE, fs=12)
    box(ax, 0.63, 0.24, 0.17, 0.52, "track\nDTW-align to a\nscripted run; take\nover at the onset\nof deviation", ORANGE, fs=12)
    box(ax, 0.84, 0.30, 0.15, 0.42, "Keep only\nfull-reward\ncontinuations\n(~100 per\ncollect)", GREEN, fs=12)
    arrow(ax, 0.17, 0.60, 0.22, 0.70)
    arrow(ax, 0.17, 0.45, 0.22, 0.25)
    arrow(ax, 0.17, 0.53, 0.63, 0.51, rad=0.0, color=GREY)
    arrow(ax, 0.58, 0.72, 0.84, 0.62)
    arrow(ax, 0.58, 0.25, 0.84, 0.40)
    arrow(ax, 0.80, 0.51, 0.84, 0.51)
    ax.text(0.5, 0.96, "The recovery cascade (rollout.py --recover), run on the newest policy before each collect",
            ha="center", fontsize=13.5, fontweight="bold")
    save(fig, "fig_cascade.png")


# ── Tab 7: results ────────────────────────────────────────────────────────────────────────────────────────────────
T4 = {  # paper Table 4: held-out seeds, 500 episodes/task: Success, Full, Outcome, Safety, Efficiency, Coord., Score
    "LiftPot": (1.000, 0.986, 0.999, 1.000, 1.000, 1.000, 0.999),
    "LiftTray": (0.998, 0.998, 0.998, 1.000, 1.000, 1.000, 0.998),
    "StackTwoBlocks": (0.996, 0.994, 0.997, 0.993, 0.920, 1.000, 0.979),
    "StackSingleBookShelf": (0.998, 0.998, 0.998, 0.999, 1.000, 1.000, 0.998),
    "CubeHandover": (1.000, 1.000, 1.000, 0.993, 1.000, 1.000, 0.998),
    "PackBox": (1.000, 0.990, 0.999, 0.918, 1.000, 1.000, 0.974),
    "PickSingleBookFromTable": (0.988, 0.988, 0.990, 0.995, 0.995, 1.000, 0.988),
    "RotateValve": (0.988, 0.980, 0.989, 1.000, 1.000, 1.000, 0.989),
}
T5 = {  # paper Table 5: official seeds, 50 episodes/task
    "LiftPot": (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000),
    "LiftTray": (0.980, 0.980, 0.984, 1.000, 1.000, 1.000, 0.984),
    "StackTwoBlocks": (1.000, 1.000, 1.000, 0.978, 0.919, 1.000, 0.977),
    "StackSingleBookShelf": (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000),
    "CubeHandover": (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000),
    "PackBox": (1.000, 1.000, 1.000, 0.898, 1.000, 1.000, 0.969),
    "PickSingleBookFromTable": (0.960, 0.960, 0.972, 0.992, 0.984, 1.000, 0.967),
    "RotateValve": (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000),
}


def fig_results():
    fig, ax = plt.subplots(figsize=(13, 5.4))
    order = sorted(TASKS, key=lambda t: T4[t][6])
    y = np.arange(len(order))
    h = np.array([T4[t][6] for t in order])
    o = np.array([T5[t][6] for t in order])
    # binomial-ish noise scale for a success-driven score: sd of the mean of n episodes ~ sqrt(p(1-p)/n)
    for yi, hv, ov in zip(y, h, o):
        ax.plot([min(hv, ov), max(hv, ov)], [yi, yi], color=GRID, lw=3, zorder=1)
    ax.scatter(h, y, s=140, color=BLUE, zorder=3, label="author's held-out seeds (500 episodes/task)",
               edgecolor="white", linewidth=2)
    ax.scatter(o, y, s=140, color=ORANGE, marker="D", zorder=3, label="official seeds 1000-1049 (50 episodes/task)",
               edgecolor="white", linewidth=2)
    ax.set_yticks(y, [SHORT[t] for t in order])
    ax.set_xlim(0.958, 1.003)
    ax.set_xlabel("task score")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Submitted policy per task: mean 0.990 held-out, 0.987 official (paper Tables 4 and 5)", loc="left",
                 fontsize=14)
    save(fig, "fig_results.png")


def fig_family():
    cols = ["Success", "All stages", "Safety", "Efficiency", "Coordination", "Task score"]
    idx = [0, 1, 3, 4, 5, 6]
    L = np.array([[1 - T4[t][i] for i in idx] for t in TASKS])
    fig, ax = plt.subplots(figsize=(13, 5.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("o", ["#ffffff", "#fde0cf", "#f9a77a", "#f47230",
                                                                     "#b44a14"])
    im = ax.imshow(L, cmap=cmap, vmin=0, vmax=0.085, aspect="auto")
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            ax.text(j, i, f"{T4[TASKS[i]][idx[j]]:.3f}", ha="center", va="center", fontsize=12,
                    color="white" if L[i, j] > 0.05 else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(TASKS)), [SHORT[t] for t in TASKS])
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("shortfall from 1.0")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where the last 1% goes (held-out, 500 episodes/task): PackBox safety and StackTwoBlocks efficiency",
                 loc="left", fontsize=13.5, y=-0.1)
    save(fig, "fig_family.png")


def fig_leaderboard():
    teams = [("Ilia Larchenko (this repo)\nVLA + off-policy RL", 0.988, 0.987, 0.993),
             ("Metric AI Lab\nRDB-ChunkFlow", 0.982, 0.986, 0.991),
             ("LocalModels\nACT-bimanual", 0.978, 0.987, 0.989)]
    fig, ax = plt.subplots(figsize=(13, 4.4))
    y = np.arange(len(teams))[::-1]
    for yi, (n, h, o, s) in zip(y, teams):
        ax.plot([0.970, h], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter([t[1] for t in teams], y, s=160, color=BLUE, zorder=3, label="organisers' re-run, 1,000 hidden seeds/task "
               "(decides the ranking)", edgecolor="white", linewidth=2)
    ax.scatter([t[2] for t in teams], y, s=140, color=ORANGE, marker="D", zorder=3,
               label="official 50 seeds/task (ties at the top)", edgecolor="white", linewidth=2)
    for yi, t in zip(y, teams):
        ax.text(t[1], yi + 0.22, f"{t[1]:.3f}", ha="center", fontsize=12)
    ax.set_yticks(y, [t[0] for t in teams])
    ax.set_xlim(0.970, 0.992)
    ax.set_ylim(-0.5, 2.6)
    ax.set_xlabel("RDS")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.18), fontsize=12, ncol=2)
    ax.set_title("Final leaderboard, top 3 (challenge results page)", loc="left", fontsize=14)
    save(fig, "fig_leaderboard.png")


# ── Tab 8: reproduction ───────────────────────────────────────────────────────────────────────────────────────────
def fig_ladder():
    # (label, GPU-hours low, high, estimated?, expected outcome)
    rows = [("L0  Evaluate the released checkpoint", 1, 3, True, "RDS ≈ 0.99 (paper: 0.990)"),
            ("L1  Scripted experts + simulator tests", 0.5, 2, True, "scripts ≥ 0.997 on 7/8 tasks"),
            ("L2  BC on the human demos only", 20, 60, True, "not reported; expect < demos"),
            ("L3  Generic RL loop (no scripted data)", 90, 110, False, "~0.85 after ~2 days"),
            ("L4  Full recipe", 600, 830, False, "0.99 after ~9 days")]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, lo, hi, est, out) in zip(y, rows):
        ax.barh(yi, hi, left=0, height=0.5, color=tint(BLUE, 0.35) if est else BLUE, edgecolor=BLUE, lw=1.5,
                hatch="//" if est else None)
        ax.text(hi * 1.15, yi, f"{lo:g}–{hi:g} GPU-h  ·  {out}", va="center", fontsize=12)
    ax.set_xscale("log")
    ax.set_xlim(0.3, 3e4)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("GPU-hours (log scale)")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_title("Reproduction ladder: solid = from the paper, hatched = my estimate (to be measured)", loc="left",
                 fontsize=14)
    save(fig, "fig_ladder.png")


if __name__ == "__main__":
    fig_system()
    fig_milestones()
    fig_rds_tree()
    fig_phi()
    M, metrics = fig_cost_heatmap()
    fig_demo_quality()
    fig_arch()
    fig_attention()
    fig_adv_pipeline()
    fig_adv_usage()
    fig_gae_toy()
    fig_lr()
    fig_mix()
    fig_inference()
    fig_settings()
    fig_recovery()
    fig_cascade()
    fig_results()
    fig_family()
    fig_leaderboard()
    fig_ladder()
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    print(metrics)
    print(M)
