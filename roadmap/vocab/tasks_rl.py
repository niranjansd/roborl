"""Does losing reach hurt RL on tasks other than LiftTray? Per task: E1.2 reach of the five RL-tested BC models
against their DSRL v4 outcome on that task.

    python3 -I roadmap/vocab/tasks_rl.py [--out DIR]      # from the roborl folder (system python: numpy pandas scipy
                                                          # matplotlib)

The question (from the E1.1/E1.2 results): within DSRL's noise budget (RMS <= 0.5) the share of moves the BC model
can still produce falls from 97% (2M samples) to 64% (6M) to 34% (12M), but on LiftTray RL ends at about 93% from
both the 2M and the 6M model and only the 12M model falls behind (74%). Maybe LiftTray does not need the moves the
6M model lost. If reach matters, on other tasks the 6M model should fall behind the 2M model too, and most on the
tasks where its reach fell most.

Models (the five RL-tested on LiftTray): 2M and 6M snapshots of the 12M run, the 2.4M cooldown (the 6M run's 2M
checkpoint + 0.4M samples annealed), the finished 6M run, the finished 12M run.

Reach per task: E1.2 (roadmap/vocab/probe.py --mode invert) on the 6 demo states of each task in frames48.npz
(3 held-out + 3 training), 2 arms x 53 first moves each; 'reach' = share of (state, arm, move) reached within RMS
0.5, as in analyze.py's coverage. Read from every run folder given in E12_DIRS (merged per model).

RL per task: DSRL v4 (vla/dsrl.py: MC critic target, 10 critics, noise budget RMS 0.5, utd 5) with the task's own
episode budget (BUDGET_SECONDS x 20 Hz: 200 steps for LiftPot / LiftTray, 300 PickSingleBookFromTable, 400 for
CubeHandover / PackBox / RotateValve / StackTwoBlocks, 800 StackSingleBookShelf) and up to 1,500 training attempts
or the job's wall-clock cap, whichever comes first (4 of 35 runs stopped early, at 1,268-1,473 attempts; LiftTray's
runs had 3,000 and are read at their tests after 1,000 and 1,500).
Tests use the same 40 scenes per task for every model (seeds 200000-200039):
  base = the BC model with random noise, tested before and after training (80 tries minus the 9 that were the
         first episode of a fresh env slot: see fresh_slot)
  rl   = the trained controller's test after 1,000 attempts + its next test (1,500 on LiftTray, else the final test
         where training stopped: rl_end_at) (80 tries); rl1000 = the 1,000 test alone (40 tries, same point for all)
  gain = rl - base
  rl_max = the best single test (40 tries) of the trained controller within the run's budget: every test from 500
         attempts to where training stopped (3,000 on LiftTray; 1,268-1,500 elsewhere; PackBox 2M and 6M also have a
         second, 3,000-attempt run, LONG_RUNS, used for rl_max once it has finished). The figures plot rl_max. It is
         the best of 2-6 noisy tests, so it reads high: by about 0.8-1.3 standard errors of one test (4-10 points)
         for 3-6 tests if the run were flat.
BC on the benchmark = the 40-scene evaluation of each model per task (results/eval, different seeds).

Writes tasks_rl.csv, tasks_rl_summary.json and figures to --out (default ~/data/learnrl/reports/roadmap/vocab/
tasks_rl). Runs still in progress are shown as far as they got (their 'attempts' column says how far).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402  (style, TASKS, load_runs, e12_cells, title, finish)

plt = A.plt
from scipy import stats  # noqa: E402

DATA = Path.home() / "data/learnrl"
VOCAB = DATA / "reports/roadmap/vocab"
E12_DIRS = [VOCAB / "e12_final", VOCAB / "vocab_e12c"]
DSRL = DATA / "dsrl"
EVAL = A.REPO / "results/eval"
BUNDLE = VOCAB / "frames48.npz"

# model key -> (label, generator, BC benchmark eval run, colour)
MODELS = {
    "2M": ("2M snapshot", "nano_12M_cos/ckpt_002000k", "nano_12M_cos_ckpt2M_eval40", "#84b9f3"),
    "cool2M": ("2.4M cooldown", "nano_eb_cool2M/ckpt_000400k", "nano_eb_cool2M_eval40", "#8a5cc2"),
    "6M": ("6M snapshot", "nano_12M_cos/ckpt_006000k", "nano_12M_cos_ckpt6M_eval40", "#257de0"),
    "fin6M": ("6M finished", "nano_eb_6M_cos/ckpt_006000k", "nano_eb_6M_cos_eval40", "#2a9d5c"),
    "12M": ("12M finished", "nano_12M_cos/ckpt_012000k", "nano_12M_cos_eval40", "#0e3d7e"),
}
ORDER = list(MODELS)
SHORT = {"LiftPot": "lpot", "PickSingleBookFromTable": "pick", "CubeHandover": "cube", "PackBox": "pack",
         "RotateValve": "valve", "StackTwoBlocks": "stack2", "StackSingleBookShelf": "shelf"}
TASK_LABEL = {"LiftPot": "LiftPot", "LiftTray": "LiftTray", "StackTwoBlocks": "StackTwoBlocks",
              "StackSingleBookShelf": "BookShelf", "CubeHandover": "CubeHandover", "PackBox": "PackBox",
              "PickSingleBookFromTable": "PickBook", "RotateValve": "RotateValve"}
BUDGET_STEPS = {"LiftPot": 200, "LiftTray": 200, "PickSingleBookFromTable": 300, "CubeHandover": 400, "PackBox": 400,
                "RotateValve": 400, "StackTwoBlocks": 400, "StackSingleBookShelf": 800}
RL_FIRST = 1000  # 'rl' pools the test after 1,000 attempts with the next actor test after it


def run_name(task: str, m: str) -> str:
    return f"dsrl4_{m}" if task == "LiftTray" else f"dsrl4t_{SHORT[task]}_{m}"


# (task, model) -> a second, longer run of the same setting (3,000 attempts), used for rl_max and the curves
LONG_RUNS = {("PackBox", "2M"): "dsrl4t_pack_2M_3k", ("PackBox", "6M"): "dsrl4t_pack_6M_3k"}


def max_run(task: str, m: str) -> str:
    """The run rl_max is read from: the long run once its job has completed, else the standard one."""
    lr = LONG_RUNS.get((task, m))
    if lr and (DSRL / lr / "job_status.json").exists():
        try:
            if json.loads((DSRL / lr / "job_status.json").read_text()).get("status") == "complete":
                return lr
        except json.JSONDecodeError:
            pass
    return run_name(task, m)


def actor_tests(run: str) -> pd.DataFrame:
    """The trained controller's tests (40 tries each), by attempts done when the test started."""
    ev = pd.DataFrame(jsonl(DSRL / run / "evals.jsonl"))
    if not len(ev):
        return ev
    ev["k"] = (ev.success * ev.n).round()
    return ev[(ev.arm == "actor") & (ev.n >= 40)].sort_values("train_done").reset_index(drop=True)


def jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut by an upload in progress
            pass
    return out


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fresh_slot(e: dict) -> bool:
    """FRESH_SLOT: the first episode an env slot runs right after building its env (timing_s.make_env > 0). Found
    post hoc on the first 17 runs: the BC model with random noise succeeded on 24.8% of these (153 episodes, round 0)
    against 39.2% on the same seeds in the final round (p = 0.008). It did not replicate on the next 23 runs (34.8%
    vs 36.2%, p = 0.81); other round-0 episodes read 37.3% vs 40.6% over all 40 (p = 0.06). Still dropped, so every
    run's BC is computed the same way (+0.9 points on average). Only round 0's first 9 base episodes are ever first
    in a slot."""
    return (e.get("timing_s") or {}).get("make_env", 0) > 0


def rl_rows() -> pd.DataFrame:
    """Per task x model, from the run's evals.jsonl (one line per finished round x arm; train_done = attempts done
    when the round started, exact for the final round, which runs after training has drained)."""
    rows = []
    for task in A.TASKS:
        for m in ORDER:
            run = run_name(task, m)
            ev = pd.DataFrame(jsonl(DSRL / run / "evals.jsonl"))
            eps = jsonl(DSRL / run / "episodes.jsonl")
            st = {}
            if (DSRL / run / "status.json").exists():
                try:
                    st = json.loads((DSRL / run / "status.json").read_text())
                except json.JSONDecodeError:
                    pass
            tr = [e for e in eps if e.get("mode") == "train"]
            r = dict(task=task, model=m, run=run, attempts=len(tr), base_k=np.nan, base_n=0, rl_k=np.nan, rl_n=0,
                     rl1000=np.nan, rl_end=np.nan, rl_end_at=np.nan, rl_last=np.nan, rl_last_at=np.nan,
                     phase=st.get("phase", "missing" if not eps else "running"),
                     steps_mean_train=float(np.mean([e.get("steps", np.nan) for e in tr])) if tr else np.nan,
                     decisions_per_s=st.get("decisions_per_s", np.nan))
            bep = [e for e in eps if e.get("mode") == "eval" and e.get("arm") == "base"]
            if bep:  # BC baseline: every base episode except the first one in each fresh env slot (see FRESH_SLOT)
                keep = [e for e in bep if not fresh_slot(e)]
                r["base_k"], r["base_n"] = float(sum(e["success"] for e in keep)), len(keep)
                r["base_fresh_dropped"] = len(bep) - len(keep)
                r["base_r0"] = float(np.mean([e["success"] for e in keep if e["round"] == 0] or [np.nan]))
                r["base_end"] = float(np.mean([e["success"] for e in keep if e["round"] > 0] or [np.nan]))
            if len(ev):
                ev["k"] = (ev.success * ev.n).round()
                a = ev[(ev.arm == "actor") & (ev.n >= 40)].sort_values("train_done")
                t1 = a[a.train_done == RL_FIRST]
                nxt = a[a.train_done > RL_FIRST]
                if len(t1):
                    r["rl1000"] = float(t1.success.iloc[0])
                if len(nxt):
                    r["rl_end"], r["rl_end_at"] = float(nxt.success.iloc[0]), int(nxt.train_done.iloc[0])
                if len(t1) and len(nxt):
                    r["rl_k"] = float(t1.k.iloc[0] + nxt.k.iloc[0])
                    r["rl_n"] = int(t1.n.iloc[0] + nxt.n.iloc[0])
                if len(a):
                    r["rl_last"], r["rl_last_at"] = float(a.success.iloc[-1]), int(a.train_done.iloc[-1])
            mr = max_run(task, m)
            am = actor_tests(mr)
            if len(am):  # best test within the run's budget (the earliest of ties)
                b = am.loc[am.success.idxmax()]
                r.update(rl_max_run=mr, rl_max_k=float(b.k), rl_max_n=int(b.n), rl_max_at=int(b.train_done),
                         rl_max_tests=len(am), rl_max_budget=len([e for e in jsonl(DSRL / mr / "episodes.jsonl")
                                                                  if e.get("mode") == "train"]))
            rows.append(r)
    d = pd.DataFrame(rows)
    d["base"] = d.base_k / d.base_n.replace(0, np.nan)
    d["rl"] = d.rl_k / d.rl_n.replace(0, np.nan)
    if "rl_max_k" not in d:
        d["rl_max_k"], d["rl_max_n"] = np.nan, 0
    d["rl_max_n"] = d.rl_max_n.fillna(0).astype(int)
    d["rl_max"] = d.rl_max_k / d.rl_max_n.replace(0, np.nan)
    d["gain_max"] = d.rl_max - d.base
    d["gain"] = d.rl - d.base
    d["gain1000"] = d.rl1000 - d.base
    # share of the BC model's failures that RL fixed (post hoc). Not a test of reach: if a task has a common ceiling
    # c that RL reaches from any model, fixed = (c - base) / (1 - base) is lower for the model that starts higher.
    d["fixed"] = d.gain / (1 - d.base)
    for c in ("base", "rl", "rl_max"):
        lo, hi = zip(*[wilson(k, n) if n else (np.nan, np.nan) for k, n in zip(d[f"{c}_k"], d[f"{c}_n"])])
        d[f"{c}_lo"], d[f"{c}_hi"] = lo, hi
    return d


def reach_rows() -> pd.DataFrame:
    """Per task x model: E1.2 reach within RMS 0.5 / of ordinary size / any, over the task's finished frames."""
    B = dict(np.load(BUNDLE))
    runs = A.load_runs([str(p) for p in E12_DIRS if p.exists()])["e12"]
    rows = []
    for m, (_, g, _, _) in MODELS.items():
        if g not in runs:
            continue
        z = runs[g]
        c = A.e12_cells(z)
        tb = z["target_bins"]
        ref = tb < A.K
        fast = (tb >= A.grid.N_DIR) & (tb < A.grid.HOLD_BIN)
        b05 = int(np.flatnonzero(np.isclose(z["budgets"], 0.5))[0])
        binf = int(np.flatnonzero(~np.isfinite(z["budgets"]))[0])
        for t, task in enumerate(A.TASKS):
            f = z["done"] & (B["task"] == t)
            if not f.any():
                continue

            def cov(bi, mask=ref, typical=False):
                R = c["reached"][f][:, bi][:, :, mask]
                if typical:
                    S, rms = c["sampled"][f][:, bi][:, :, mask], c["rms"][f][:, bi][:, :, mask]
                    R = np.where(np.isfinite(R), (R == 1) & ((S > 0) | (rms <= A.RMS_RANDOM_MAX)), np.nan)
                return float(np.nanmean(R))

            per_frame = np.nanmean(c["reached"][f][:, b05][:, :, ref].reshape(int(f.sum()), -1), axis=1)
            rows.append(dict(task=task, model=m, n_frames=int(f.sum()), reach05=cov(b05),
                             reach05_se=float(per_frame.std(ddof=1) / np.sqrt(len(per_frame))) if len(per_frame) > 1
                             else np.nan,
                             reach05_fast=cov(b05, ref & fast), reach_typ=cov(binf, typical=True),
                             reach_any=cov(binf)))
    return pd.DataFrame(rows)


def e11_rows() -> pd.DataFrame:
    p = VOCAB / "analysis/vocab_e11_by_task.csv"
    if not p.exists():
        return pd.DataFrame(columns=["task", "model"])
    e = pd.read_csv(p)
    e = e[(e.sigma == 1.0) & (e.horizon == "0.05s")]
    g2m = {g: m for m, (_, g, _, _) in MODELS.items()}
    e = e[e.generator.isin(g2m)].assign(model=lambda x: x.generator.map(g2m))
    return e[["task", "model", "eff", "top1", "top3", "unseen"]]


def bench_rows() -> pd.DataFrame:
    rows = []
    for m, (_, _, ev, _) in MODELS.items():
        p = EVAL / ev / "summary.json"
        if p.exists():
            for task, v in json.loads(p.read_text())["per_family"].items():
                rows.append(dict(task=task, model=m, bc_bench=float(v["success"])))
    return pd.DataFrame(rows)


def table() -> pd.DataFrame:
    d = rl_rows()
    for other in (reach_rows(), e11_rows(), bench_rows()):
        if len(other):
            d = d.merge(other, on=["task", "model"], how="left")
    return d


# ---------------------------------------------------------------- statistics
def within_task_spearman(d: pd.DataFrame, x: str, y: str) -> dict:
    """Spearman of y on x across the models of each task, averaged over tasks with >= 4 models (each task is
    its own comparison: tasks differ in difficulty, so pooling raw values would mostly rank tasks)."""
    rs = {}
    for task, g in d.dropna(subset=[x, y]).groupby("task"):
        if len(g) >= 4 and g[x].nunique() > 1 and g[y].nunique() > 1:
            rs[task] = float(stats.spearmanr(g[x], g[y]).statistic)
    return dict(mean=float(np.mean(list(rs.values()))) if rs else np.nan, n_tasks=len(rs), per_task=rs)


def pooled_demeaned(d: pd.DataFrame, x: str, y: str) -> dict:
    """Pearson r and slope of y on x after removing each task's mean from both (task fixed effects)."""
    g = d.dropna(subset=[x, y]).copy()
    g = g[g.groupby("task")[x].transform("size") >= 2]
    if len(g) < 4:
        return dict(r=np.nan, slope=np.nan, n=len(g))
    xd = g[x] - g.groupby("task")[x].transform("mean")
    yd = g[y] - g.groupby("task")[y].transform("mean")
    r = float(np.corrcoef(xd, yd)[0, 1])
    slope = float((xd * yd).sum() / (xd * xd).sum())
    return dict(r=r, slope=slope, n=len(g), n_tasks=int(g.task.nunique()))


def pair_change(d: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Per task: model b minus model a, for reach and RL outcomes."""
    cols = ["reach05", "reach_typ", "eff", "bc_bench", "base", "rl", "gain", "rl_max", "gain_max"]
    p = d.pivot(index="task", columns="model", values=[c for c in cols if c in d])
    out = pd.DataFrame({c: p[c][b] - p[c][a] for c in cols if c in d and a in p[c] and b in p[c]})
    out["rl_a"], out["rl_b"] = p["rl"][a], p["rl"][b]
    return out.reset_index()


# ---------------------------------------------------------------- figures
def ordered_tasks(d: pd.DataFrame) -> list[str]:
    """Tasks by how much reach the 6M snapshot lost against the 2M snapshot (most first)."""
    r = d.pivot(index="task", columns="model", values="reach05")
    if "2M" in r and "6M" in r:
        return list((r["2M"] - r["6M"]).sort_values(ascending=False).index)
    return list(A.TASKS)


def fig_grid(d: pd.DataFrame, out: Path) -> str:
    """One panel per task: reach within RMS 0.5 (bars) and BC / RL success (dots), per model."""
    tasks = ordered_tasks(d)
    fig, axes = plt.subplots(2, 4, figsize=(13, 8.6), sharey=True)
    x = np.arange(len(ORDER))
    for ax, task in zip(axes.flat, tasks):
        g = d[d.task == task].set_index("model").reindex(ORDER)
        ax.bar(x, 100 * g.reach05, width=0.62, color="#dbe8f7", edgecolor="#9cbfe8", lw=0.8, zorder=1,
               label="reach within RMS 0.5")
        low = np.fmin(g.base_lo.fillna(1).to_numpy(), g.rl_max_lo.fillna(1).to_numpy()) < 0.13  # a dot in the label row
        for i, v in enumerate(g.reach05):
            if np.isfinite(v):  # reach value at the foot of the bar, or above it if a dot sits there
                ax.text(i, 100 * v + 1.5 if low[i] else 2, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=12,
                        color=INK2)
        ok = g.base_n > 0
        ax.errorbar(x[ok], 100 * g.base[ok], yerr=100 * np.abs(np.vstack([g.base - g.base_lo, g.base_hi - g.base]))[:, ok],
                    fmt="o", mfc="white", mec=A.GREY, ecolor=A.GREY, ms=8, mew=1.8, capsize=0, zorder=3,
                    label="BC (random noise)")
        ok = g.rl_max_n > 0
        ax.errorbar(x[ok], 100 * g.rl_max[ok],
                    yerr=100 * np.abs(np.vstack([g.rl_max - g.rl_max_lo, g.rl_max_hi - g.rl_max]))[:, ok],
                    fmt="o", color="#0e3d7e", ms=9, capsize=0, zorder=4, label="after RL (best test within the run's budget)")
        ax.set_title(TASK_LABEL[task], fontsize=15, fontweight="bold")
        ax.set_xticks(x, ["2M", "2.4M\ncool", "6M", "6M\nfin", "12M"], fontsize=12)
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("%")
    for ax in axes.flat[len(tasks):]:
        ax.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    top = A.title(fig, "Per task: reach within RL's noise budget (bars), success before and after RL (dots)",
                  "Bars: share of 53 first moves the model can still produce with noise RMS ≤ 0.5 (6 demo states x 2 "
                  "arms per task).\nDots: the same 40 test scenes. BC: 71 tries. After RL: the run's best test (40 tries) of "
                  "3 (6 to 3,000 attempts on LiftTray\nand PackBox 2M/6M, from repeat runs). 95% intervals.")
    fig.legend(h, lab, loc="upper right", bbox_to_anchor=(0.995, top + 0.005), ncol=3, frameon=False, fontsize=13)
    A.finish(fig, out, "fig_tasks_rl.png", top - 0.035)
    return "fig_tasks_rl.png"


INK2 = A.INK2


def fig_pairs(d: pd.DataFrame, out: Path) -> str:
    """Per task, change from the 2M snapshot: reach lost (x) against RL success lost (y), for 6M and 12M."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    for ax, (b, lab) in zip(axes, (("6M", "2M → 6M snapshot"), ("12M", "2M → 12M finished"))):
        pc = pair_change(d, "2M", b).dropna(subset=["reach05", "rl_max"])
        ax.axhline(0, color=A.GREY, lw=1)
        ax.axvline(0, color=A.GREY, lw=1)
        ax.scatter(100 * pc.reach05, 100 * pc.rl_max, s=70, color=MODELS[b][3], zorder=3)
        for r in pc.itertuples():
            below = b == "6M" and r.task == "LiftPot"  # sits next to CubeHandover at the same y in the 6M panel
            ax.annotate(TASK_LABEL[r.task], (100 * r.reach05, 100 * r.rl_max), xytext=(6, -16 if below else 4),
                        textcoords="offset points", ha="right" if below else "left", fontsize=12.5, color=A.INK)
        if len(pc) >= 3:
            rho = stats.spearmanr(pc.reach05, pc.rl_max).statistic
            ax.text(0.98, 0.97, f"Spearman ρ = {rho:+.2f} over {len(pc)} tasks".replace("-", "−"), transform=ax.transAxes,
                    fontsize=13, color=INK2, ha="right", va="top")  # top right: no task sits there in either panel
        ax.set_title(lab)
        ax.set_xlabel("change in reach within RMS 0.5 (points)")
    axes[0].set_ylabel("change in best RL success (points)")
    top = A.title(fig, "Do the tasks where a model lost more reach also lose more of RL's result?",
                  "One dot per task: the later model minus the 2M snapshot. RL success: each run's best test within its "
                  "budget\n(40 tries each); one task's change is within noise up to about ±20 points (95%).")
    A.finish(fig, out, "fig_tasks_pairs.png", top)
    return "fig_tasks_pairs.png"


def curve_points(task: str, m: str, run: str | None = None) -> pd.DataFrame:
    """Success per test against training attempts: x = 0 is the BC baseline, pooled over the tests before and after
    training as in rl_rows (fresh-slot episodes dropped), then the trained controller's tests (500, 1,000, then 1,500 or wherever the time cap stopped training)."""
    run = run or run_name(task, m)
    eps = [e for e in jsonl(DSRL / run / "episodes.jsonl") if e.get("mode") == "eval"]
    ev = pd.DataFrame(jsonl(DSRL / run / "evals.jsonl"))
    if not len(ev):
        return pd.DataFrame()
    b = [e["success"] for e in eps if e.get("arm") == "base" and not fresh_slot(e)]
    pts = [dict(x=0, y=float(np.mean(b)) if b else np.nan, n=len(b))]
    a = ev[(ev.arm == "actor") & (ev.n >= 40)].sort_values("train_done")
    pts += [dict(x=int(r.train_done), y=float(r.success), n=int(r.n)) for r in a.itertuples()]
    return pd.DataFrame(pts)


LABEL_X = 1640  # x of the curves' label column


def fig_models(d: pd.DataFrame, out: Path) -> str:
    """Model level: BC and after-RL success per task (thin) and the mean over tasks (thick), models in reach order."""
    tasks = [t for t in ordered_tasks(d) if d[(d.task == t)].rl_max.notna().all()]
    reach = d[d.task.isin(tasks)].groupby("model").reach05.mean().reindex(ORDER)
    x = np.arange(len(ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    for ax, (col, lab) in zip(axes, (("base", "BC model with random noise"), ("rl_max", "after RL (best test within the run's budget)"))):
        p = d[d.task.isin(tasks)].pivot(index="task", columns="model", values=col).reindex(columns=ORDER)
        for t in tasks:
            ax.plot(x, 100 * p.loc[t], "-", color="#c9c9c9", lw=1.2, zorder=1)
        mean = 100 * p.mean()
        ax.plot(x, mean, "-o", color="#0e3d7e", lw=2.6, ms=10, mec="white", mew=1.5, zorder=3)
        for i, v in enumerate(mean):
            ax.annotate(f"{v:.0f}", (i, v), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=13,
                        color=A.INK, fontweight="bold")
        ax.set_title(lab, loc="left")
        ax.set_xticks(x, [f"{m}\nreach {100 * r:.0f}" for m, r in zip(ORDER, reach)], fontsize=12)
        ax.set_xlim(-0.35, len(ORDER) - 0.65)
        ax.set_ylim(-3, 103)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("success (%)")
    # name the thin lines once, at the right edge of the RL panel
    axes[1].annotate("each grey line: one task", (len(ORDER) - 1, 100 * d[d.task.isin(tasks) & (d.model == ORDER[-1])].rl_max.min()),
                     xytext=(-8, -16), textcoords="offset points", ha="right", fontsize=12, color=INK2)
    mx = 100 * d[d.task.isin(tasks)].groupby("model").rl_max.mean().reindex(ORDER)
    top = A.title(fig, f"Averaged over {len(tasks)} tasks, RL's best is {mx.iloc[:4].min():.0f}–{mx.iloc[:4].max():.0f}% "
                  f"from the first four models and {mx.iloc[4]:.0f}% from 12M",
                  "Models in order of reach within RMS 0.5 (mean over the tasks, under each name). Thick line and "
                  "numbers: the mean over tasks.\nBC: 71 tries per task. After RL: each run's best test (40 tries) within "
                  "its budget. Same 40 scenes per task for every model.")
    A.finish(fig, out, "fig_tasks_models.png", top)
    return "fig_tasks_models.png"


def fig_curves(d: pd.DataFrame, out: Path) -> str:
    """One panel per task: success against training attempts, one line per model."""
    tasks = ordered_tasks(d)
    fig, axes = plt.subplots(2, 4, figsize=(13, 8.6), sharey=True)
    for ax, task in zip(axes.flat, tasks):
        ends = []
        curves = {m: curve_points(task, m, max_run(task, m)) for m in ORDER}
        long = max((float(c.x.max()) for c in curves.values() if len(c)), default=1500) > 1600
        sc = 2 if long else 1  # panels whose runs went to 3,000 attempts get twice the x range
        for m, c in curves.items():
            if not len(c):
                continue
            col = MODELS[m][3]
            ax.plot(c.x, 100 * c.y, "-o", color=col, lw=2, ms=6, mec="white", mew=1.2, zorder=3)
            t = c[c.x > 0]
            if len(t):  # ring the run's best test: the value plotted as "after RL" in the other figures
                b = t.loc[t.y.idxmax()]
                ax.scatter([b.x], [100 * b.y], s=170, facecolors="none", edgecolors=col, lw=2, zorder=4)
            ends.append((float(c.x.iloc[-1]), 100 * float(c.y.iloc[-1]), m, col))
        # direct labels in one column right of the last test (runs the time limit stopped end further left),
        # nudged apart vertically, each tied to its line end by a thin leader in the line's colour
        ends.sort(key=lambda t: t[1])
        ys, last = [], -99.0
        for _, y, _, _ in ends:  # bottom up, at least 7.5 apart
            ys.append(max(y, last + 7.5))
            last = ys[-1]
        top_y = 99.0  # then top down, so the column stays under the panel title
        for i in range(len(ys) - 1, -1, -1):
            ys[i] = min(ys[i], top_y)
            top_y = ys[i] - 7.5
        for (x, y, m, col), yl in zip(ends, ys):
            ax.annotate(m, (x, y), xytext=(sc * LABEL_X, yl), fontsize=12, color=A.INK, va="center",
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.9, shrinkA=2, shrinkB=3))
        ax.set_title(TASK_LABEL[task], fontsize=13, fontweight="bold", loc="left")
        ax.set_title(f"{BUDGET_STEPS[task]} steps", fontsize=11, color=INK2, loc="right")
        ax.set_xlim(-60 * sc, 2080 * sc)
        ax.set_xticks([0, 1000, 2000, 3000] if long else [0, 500, 1000, 1500])
        ax.set_ylim(-3, 103)
    for ax in axes[:, 0]:
        ax.set_ylabel("success (%)")
    for ax in axes[1]:
        ax.set_xlabel("training attempts")
    for ax in axes.flat[len(tasks):]:
        ax.axis("off")
    top = A.title(fig, "Per task: success of the trained controller during RL, from each BC model",
                  "x = 0: the BC model with random noise. Then a test every 500 attempts to where training stopped "
                  "(3,000 on LiftTray and in PackBox's 2M\nand 6M repeat runs). Ring: each run's best test, plotted as 'after RL' in the other figures. "
                  "One 40-scene test is uncertain by about ±15 points.")
    A.finish(fig, out, "fig_tasks_curves.png", top)
    return "fig_tasks_curves.png"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(VOCAB / "tasks_rl"))
    a = p.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    d = table()
    d.to_csv(out / "tasks_rl.csv", index=False)
    show = d[["task", "model", "attempts", "n_frames", "reach05", "reach_typ", "eff", "bc_bench", "base", "rl",
              "rl_max", "rl_max_at", "gain"]].copy() if "reach05" in d else d
    with pd.option_context("display.width", 200, "display.max_rows", 100, "display.precision", 2):
        print(show)
    summ = {}
    for x in ("reach05", "reach_typ", "eff"):
        if x in d:
            for y in ("rl", "gain", "rl1000", "gain1000", "fixed", "rl_max", "gain_max"):
                summ[f"{y}~{x}"] = dict(within_task_spearman=within_task_spearman(d, x, y),
                                        task_demeaned=pooled_demeaned(d, x, y))
    for b in ("cool2M", "6M", "fin6M", "12M"):
        pc = pair_change(d, "2M", b) if "reach05" in d else pd.DataFrame()
        if len(pc):
            pc = pc.dropna(subset=["reach05", "rl"])
            summ[f"2M->{b}"] = dict(n_tasks=len(pc), mean_reach_change=float(pc.reach05.mean()),
                                    mean_rl_change=float(pc.rl.mean()), mean_rl_max_change=float(pc.rl_max.mean()),
                                    spearman_max=float(stats.spearmanr(pc.reach05, pc.rl_max).statistic)
                                    if len(pc) >= 3 else np.nan,
                                    spearman=float(stats.spearmanr(pc.reach05, pc.rl).statistic) if len(pc) >= 3
                                    else np.nan, per_task=pc.set_index("task")[["reach05", "rl"]].round(3).to_dict())
    (out / "tasks_rl_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: (v if not isinstance(v, dict) or "per_task" not in v else
                          {kk: vv for kk, vv in v.items() if kk != "per_task"}) for k, v in summ.items()}, indent=1,
                     default=float)[:3000])
    if "reach05" in d:
        fig_grid(d, out)
        fig_pairs(d, out)
        fig_curves(d, out)
        fig_models(d, out)


if __name__ == "__main__":
    main()
