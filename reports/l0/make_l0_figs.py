"""L0: the released RoboEval policy evaluated on this PC. Figures and table from runs/<run>/episodes.jsonl.

    python3 -I make_l0_figs.py [run_dir]        (default ~/code/learnrl/runs/l0_eval)
"""
import json
import sys
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "l0"  # figures and data live outside the repo
REPO = (Path.home() / "code/learnrl/RoboEvalSolution")
sys.path.insert(0, str(REPO / "src"))
from roboeval_solution.data import score_reward as sr  # noqa: E402

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else (Path.home() / "code/learnrl/runs/l0_eval")
TASKS = list(sr.BUDGET_SECONDS)
# the author's held-out random seeds, 500 episodes per task (checkpoint card, huggingface.co/IliaLarchenko/RoboEvalSolution)
AUTHOR = {"LiftPot": (1.000, 0.999), "LiftTray": (0.998, 0.998), "StackTwoBlocks": (0.996, 0.979),
          "StackSingleBookShelf": (0.998, 0.998), "CubeHandover": (1.000, 0.998), "PackBox": (1.000, 0.974),
          "PickSingleBookFromTable": (0.988, 0.988), "RotateValve": (0.988, 0.989)}
AUTHOR_OVERALL = (0.996, 0.990)

BLUE, ORANGE, GREEN, RED = "#257de0", "#f47230", "#008a17", "#ec4647"
INK, INK2, GRID, GREY = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans",
})

eps = [json.loads(line) for line in (RUN / "episodes.jsonl").read_text().splitlines() if line.strip()]
summary = json.loads((RUN / "summary.json").read_text())
by_task = {t: [e for e in eps if e["family"] == t and e.get("termination") != "error"] for t in TASKS}
rng = np.random.default_rng(0)
B = 4000


def task_rds(M):
    return sr.task_score_and_grad(t, M.mean(0), None)[0]


rows, boots = [], {}
for t in TASKS:
    E = by_task[t]
    M = np.stack([sr._as_vec(e["metrics"]) for e in E])
    rds = task_rds(M)
    bs = np.array([task_rds(M[rng.integers(0, len(M), len(M))]) for _ in range(B)])
    boots[t] = bs
    fam = sr.task_score_and_grad  # noqa: F841
    S = summary["score"]["tasks"][t]
    rows.append({"task": t, "n": len(E), "success": float(np.mean([e["success"] for e in E])),
                 "rds": rds, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                 "official_rds": S["score"], "safety": S["safety"], "efficiency": S["efficiency"],
                 "coordination": S["coordination"], "author_success": AUTHOR[t][0], "author_rds": AUTHOR[t][1],
                 "failures": sum(not e["success"] for e in E),
                 "ep_scores": [e["score_ep"]["score"] for e in E], "ep_success": [e["success"] for e in E],
                 "mean_ct": float(np.mean([e["metrics"]["ct"] for e in E]))})
    assert abs(rds - S["score"]) < 1e-9, (t, rds, S["score"])
overall = float(np.mean([r["rds"] for r in rows]))
ob = np.mean(np.stack([boots[t] for t in TASKS]), 0)
o_lo, o_hi = np.percentile(ob, [2.5, 97.5])
n_all = sum(r["n"] for r in rows)
succ_all = float(np.mean([e["success"] for t in TASKS for e in by_task[t]]))

# ── figure 1: per-task RDS with CI vs the author's held-out run ──
fig, ax = plt.subplots(figsize=(13, 5.8))
labels = [r["task"] for r in rows] + ["OVERALL (mean of tasks)"]
y = np.arange(len(labels))[::-1]
for i, r in enumerate(rows):
    ax.plot([r["lo"], r["hi"]], [y[i]] * 2, color=BLUE, lw=2.5, solid_capstyle="round")
    ax.plot(r["rds"], y[i], "o", color=BLUE, ms=9, zorder=3)
    ax.plot(r["author_rds"], y[i], "D", mfc="white", mec=INK, mew=1.8, ms=8, zorder=4)
ax.plot([o_lo, o_hi], [y[-1]] * 2, color=BLUE, lw=3.5, solid_capstyle="round")
ax.plot(overall, y[-1], "o", color=BLUE, ms=11, zorder=3, label=f"this PC: {n_all} episodes ({rows[0]['n']} per task), 95% CI")
ax.plot(AUTHOR_OVERALL[1], y[-1], "D", mfc="white", mec=INK, mew=1.8, ms=9, zorder=4,
        label="author's held-out run (500 per task, checkpoint card)")
ax.axhline(y[-1] + 0.5, color=GRID, lw=1.2)
ax.set_yticks(y, labels)
ax.set_xlabel("RoboEval Diagnostic Score (task score on the episodes' mean metrics)")
lo_x = min(min(r["lo"] for r in rows), 0.94)
ax.set_xlim(lo_x - 0.005, 1.003)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(HERE / "fig_l0_rds.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ── figure 2: per-episode scores ──
fig, ax = plt.subplots(figsize=(13, 5.8))
for i, r in enumerate(rows):
    s = np.array(r["ep_scores"])
    ok = np.array(r["ep_success"], bool)
    jit = rng.uniform(-0.25, 0.25, len(s))
    ax.scatter(s[ok], y[i] + jit[ok], s=30, color=BLUE, alpha=0.55, lw=0)
    ax.scatter(s[~ok], y[i] + jit[~ok], s=70, color=RED, marker="X", lw=0, zorder=3)
ax.scatter([], [], s=30, color=BLUE, label="successful episode")
ax.scatter([], [], s=70, color=RED, marker="X", label="failed episode")
ax.set_yticks(y[:-1], labels[:-1])
ax.set_xlabel("score of each episode on its own metrics")
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(HERE / "fig_l0_episodes.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ── table + numbers ──
with open(HERE / "l0_per_task.csv", "w") as f:
    f.write("task,n,success,failures,rds,ci_lo,ci_hi,author_success,author_rds,safety,efficiency,coordination,mean_ct_s\n")
    for r in rows:
        f.write(f"{r['task']},{r['n']},{r['success']:.3f},{r['failures']},{r['rds']:.4f},{r['lo']:.4f},{r['hi']:.4f},"
                f"{r['author_success']:.3f},{r['author_rds']:.3f},{r['safety']:.4f},{r['efficiency']:.4f},"
                f"{r['coordination']:.4f},{r['mean_ct']:.2f}\n")
print(f"OVERALL rds {overall:.4f} [{o_lo:.4f}, {o_hi:.4f}]  success {succ_all:.4f}  n {n_all}  "
      f"wall {summary['wall_s'] / 60:.1f} min  env steps {summary['env_steps']}")
for r in rows:
    print(f"{r['task']:24s} n {r['n']:3d} succ {r['success']:.3f} fail {r['failures']} rds {r['rds']:.4f} "
          f"[{r['lo']:.4f}, {r['hi']:.4f}] author {r['author_rds']:.3f}  safe {r['safety']:.3f} eff {r['efficiency']:.3f} "
          f"coord {r['coordination']:.3f} ct {r['mean_ct']:.2f}")
infer = [e["infer_ms_mean"] for e in eps if e.get("infer_ms_mean")]
print("infer ms mean (client side)", round(float(np.mean(infer))), "policy calls/ep", round(float(np.mean([e['policy_calls'] for e in eps])), 1))
tm = {k: float(np.mean([e["timing_s"].get(k, 0) for e in eps])) for k in ("reset", "policy", "env", "make_env")}
print("timing s/episode", {k: round(v, 2) for k, v in tm.items()}, "wall s/ep", round(float(np.mean([e['wall_s'] for e in eps])), 1))
