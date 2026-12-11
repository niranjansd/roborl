"""E5 figures: BC at different chunk lengths (1.5 s to one action, control fixed at 20 Hz), E(a)'s 1M-sample recipe.

    python3 -I reports/followups/e5/plots_e5.py      # from the roborl folder (system python: matplotlib + pandas)

Reads
  ~/data/learnrl/vla_eval/nano_h<H>_1M_eval40_k<k>/{summary.json,episodes.jsonl}   the E5 models, k = executed steps
  results/eval/<1M H=30 runs>_eval40/ (or ~/data/learnrl/vla_eval)                 the H = 30 reference, 3 trainings
  ~/data/learnrl/vla_runs/nano_h<H>_1M/metrics.jsonl and results/training/<run>/metrics.jsonl   offline errors
Writes PNGs (13 x 5.5 in at 130 dpi) to ~/data/learnrl/reports/followups/e5/ and results/e5_summary.csv. Missing
evals are left out, so it can be rerun as they land.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RES = HERE / "results"
FIG = Path.home() / "data/learnrl/reports/followups/e5"
EVAL_DIRS = (REPO / "results/eval", Path.home() / "data/learnrl/vla_eval")
RUN_DIRS = (REPO / "results/training", Path.home() / "data/learnrl/vla_runs")
HZ = 20
TASKS = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve")
# (H, executed k, eval name, training run)
E5 = [(20, 10, "nano_h20_1M_eval40_k10", "nano_h20_1M"), (10, 5, "nano_h10_1M_eval40_k5", "nano_h10_1M"),
      (5, 2, "nano_h5_1M_eval40_k2", "nano_h5_1M"), (2, 2, "nano_h2_1M_eval40_k2", "nano_h2_1M"),
      (1, 1, "nano_h1_1M_eval40_k1", "nano_h1_1M")]
REF = [("nano_ea_1M_cos_eval40", "nano_ea_1M_cos"), ("nano_ea_1M_cos_s1_eval40", "nano_ea_1M_cos_s1"),
       ("nano_ema_1M_eval40", "nano_ema_1M")]  # H = 30, executed 8: the same recipe trained three times
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.dpi": 130, "lines.linewidth": 2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
})


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def title(fig, line1: str, line2: str = ""):
    fig.text(0.01, 0.985, line1, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    if line2:
        fig.text(0.01, 0.925, line2, ha="left", va="top", fontsize=14.5, color=INK2)


def finish(fig, name: str, top: float = 0.84):
    fig.tight_layout(rect=(0, 0, 1, top))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    print("wrote", FIG / name)


def find(dirs, name: str, f: str) -> Path | None:
    for root in dirs:
        if (root / name / f).exists():
            return root / name / f
    return None


def read_eval(name: str) -> dict | None:
    p = find(EVAL_DIRS, name, "summary.json")
    if p is None:
        return None
    fam = json.loads(p.read_text()).get("per_family", {})
    if not all(t in fam for t in TASKS):
        return None
    eps = [json.loads(l) for l in (p.parent / "episodes.jsonl").read_text().splitlines() if l.strip()]
    calls = np.mean([e["policy_calls"] for e in eps if "policy_calls" in e]) if eps else np.nan
    wall = np.mean([e["wall_s"] for e in eps if "wall_s" in e]) if eps else np.nan
    return dict(success=float(np.mean([fam[t]["success"] for t in TASKS])), n=len(TASKS) * 40,
                calls=float(calls), wall=float(wall), **{t: float(fam[t]["success"]) for t in TASKS})


def read_metrics(run: str) -> dict:
    p = find(RUN_DIRS, run, "metrics.jsonl")
    if p is None:
        return {}
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "val_loss" in r]
    return rows[-1] if rows else {}


def table() -> pd.DataFrame:
    rows = []
    for ev, run in REF:
        e, m = read_eval(ev), read_metrics(run)
        if e:
            rows.append(dict(H=30, k=8, eval=ev, kind="reference", **e, val_loss=m.get("val_loss"),
                             pos_exec=m.get("pos_err_mm_step8"), pos_last=m.get("pos_err_mm_step30")))
    for H, k, ev, run in E5:
        e, m = read_eval(ev), read_metrics(run)
        rows.append(dict(H=H, k=k, eval=ev, kind="E5", **(e or dict(success=np.nan, n=0)),
                         val_loss=m.get("val_loss"), pos_exec=m.get("pos_err_mm_exec"),
                         pos_last=m.get("pos_err_mm_last")))
    return pd.DataFrame(rows)


def sec(h: int) -> str:
    s = h / HZ
    return f"{s:g} s"


# ------------------------------------------------------------------------------------------------------------- 1
def fig_success(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ref = df[df.kind == "reference"]
    e5 = df[(df.kind == "E5") & df.success.notna()].sort_values("H", ascending=False)
    if len(ref):
        ax.scatter([30 / HZ] * len(ref), 100 * ref.success, s=60, color=GREY, zorder=3)
        m = ref.success.mean()
        ax.hlines(100 * m, 0.035, 2.2, color=GREY, lw=1.2, ls=":")
        ax.annotate(f"1.5 s reference, mean of 3 trainings: {100 * m:.0f}%", (0.036, 100 * m), xytext=(0, 6),
                    textcoords="offset points", fontsize=13, color=INK2)
    for _, r in e5.iterrows():
        lo, hi = wilson(r.success, int(r.n))
        x = r.H / HZ
        ax.errorbar(x, 100 * r.success, yerr=[[100 * (r.success - lo)], [100 * (hi - r.success)]], fmt="o",
                    color=BLUE, ms=11, mec="white", mew=1.5, elinewidth=1.2, capsize=0, zorder=4)
        below = 100 * lo > 9
        ax.annotate(f"{100 * r.success:.0f}%\nruns {int(r.k)} of {int(r.H)}", (x, 100 * (lo if below else hi)),
                    xytext=(0, -6 if below else 6), textcoords="offset points", ha="center",
                    va="top" if below else "bottom", fontsize=12.5, color=INK)
    ax.set_xscale("log")
    ticks = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5]
    ax.set_xticks(ticks, ["1 action\n(0.05 s)", "0.1 s", "0.25 s", "0.5 s", "1 s", "1.5 s"])
    ax.minorticks_off()
    ax.set_xlim(0.035, 2.2)
    ax.set_ylim(0, max(45, 100 * df.success.max() + 15) if df.success.notna().any() else 45)
    ax.set_xlabel("predicted chunk length (20 Hz control; 'runs k of H' = actions executed before replanning)")
    ax.set_ylabel("task success, 320 scenes (%)")
    if len(e5):
        best = e5.loc[e5.success.idxmax()]
        line1 = (f"At 1M samples, success falls as the chunk shortens: {100 * ref.success.mean():.0f}% at 1.5 s → "
                 f"{100 * e5.success.iloc[-1]:.0f}% at {sec(int(e5.H.iloc[-1]))}")
        k2 = e5[e5.k == 2].set_index("H").success
        line2 = (f"same 2 steps executed, longer prediction wins: 0.25 s {100 * k2[5]:.0f}% vs 0.1 s {100 * k2[2]:.0f}%; "
                 if 5 in k2 and 2 in k2 else "") + "one training per length (±~7 points)"
        title(fig, line1, line2)
    finish(fig, "fig_e5_success.png")


# ------------------------------------------------------------------------------------------------------------- 2
def fig_offline(df: pd.DataFrame):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5))
    d = df.groupby("H").agg(pos_exec=("pos_exec", "mean"), pos_last=("pos_last", "mean"), calls=("calls", "mean"),
                             k=("k", "first")).reset_index().sort_values("H")
    x = d.H / HZ
    ax.plot(x, d.pos_last, "-o", color=BLUE, ms=8, label="at the chunk's last step (H)")
    ax.plot(x, d.pos_exec, "-s", color=ORANGE, ms=8, label="at step min(8, H)")
    for xi, h, y in zip(x, d.H, d.pos_last):
        ax.annotate(f"{y:.0f}", (xi, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=12,
                    color=BLUE)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1.0, 1.5], ["0.05", "0.1", "0.25", "0.5", "1", "1.5"])
    ax.minorticks_off()
    ax.set_xlabel("predicted chunk length (s)")
    ax.set_ylabel("hand position error, held-out (mm)")
    ax.legend(loc="upper left", frameon=False, fontsize=13)
    ax.set_title("Offline: error grows with how far ahead it predicts", fontsize=14, color=INK2)
    ok = d.calls.notna()
    bx.bar(np.arange(ok.sum()), d.calls[ok], color=BLUE, width=0.6)
    for i, (h, k, c) in enumerate(zip(d.H[ok], d.k[ok], d.calls[ok])):
        bx.annotate(f"{c:.0f}", (i, c), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=12)
    bx.set_xticks(np.arange(ok.sum()), [f"{sec(int(h))}\nruns {int(k)}" for h, k in zip(d.H[ok], d.k[ok])],
                  fontsize=12)
    bx.set_ylabel("policy calls per episode (mean)")
    bx.set_title("Decisions an RL agent would have to credit", fontsize=14, color=INK2)
    title(fig, "Shorter chunks are no more accurate per step, and need more decisions per episode",
          "left: held-out position error from the training logs (1.5 s = mean of 3 trainings); right: the evals")
    finish(fig, "fig_e5_offline.png")


# ------------------------------------------------------------------------------------------------------------- 3
def fig_per_task(df: pd.DataFrame):
    ref = df[df.kind == "reference"]
    e5 = df[(df.kind == "E5") & df.success.notna()].sort_values("H", ascending=False)
    cols = (["1.5 s (3 runs)"] if len(ref) else []) + [f"{sec(int(h))}" for h in e5.H]
    mat = ([ref[list(TASKS)].mean().to_numpy()] if len(ref) else []) + [r[list(TASKS)].to_numpy(float)
                                                                         for _, r in e5.iterrows()]
    if not mat:
        return
    M = 100 * np.array(mat).T
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=13,
                    color="white" if M[i, j] > 55 else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(TASKS)), TASKS)
    ax.grid(False)
    ax.set_xlabel("predicted chunk length")
    title(fig, "Per-task success (%) by chunk length, 40 scenes each",
          "one cell = 40 episodes: a 95% interval is about ±15 points")
    finish(fig, "fig_e5_per_task.png")


def main():
    df = table()
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "e5_summary.csv", index=False, float_format="%.4f")
    print(df[["H", "k", "eval", "success", "calls", "val_loss", "pos_exec", "pos_last"]].to_string())
    fig_success(df)
    fig_offline(df)
    fig_per_task(df)


if __name__ == "__main__":
    main()
