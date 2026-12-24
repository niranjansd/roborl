"""micro16 vs nano on the five-checkpoint test, all stages, scored as fixed in preregistration.md (20 Dec).

Cells: task x checkpoint. Checkpoints: 2M / 6M / 12M of each backbone's 12M run (micro16_12M_cos, nano_12M_cos),
  plus (Stage 3) the end of a separate 6M run ("fin6M") and a 2.4M cooldown from that run's 2M ("cool2M").
Scored three times: Stage 2a (4 tasks x 2M/6M/12M), Stage 2b (8 tasks x 2M/6M/12M), full (8 tasks x 5 checkpoints).
  BC  = the 320-scene evaluation (vla_eval/<run>/episodes.jsonl), paired scene by scene (McNemar).
  RL  = DSRL v4 per task (dsrl/<run>/evals.jsonl): rl_max (best 40-try test within budget) and rl (the test after
        1,000 attempts pooled with the next), read by roadmap/vocab/tasks_rl.py's rl_rows with the run names swapped.
  P3  = rl_max - fitted BC best-of-2 (beta-binomial on the run's warm-up + base tries, tasks_why/A/coverage.py).
Nano's PackBox 2M/6M cells use their standard 1,500-attempt runs here (not the 3,000-attempt repeats), so both
backbones have the same budget.

Run: python3 -I compare.py   (CPU only; reads synced runs, writes compare.json / compare_cells.csv here)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HOME = Path.home()
OUT = HOME / "data/learnrl/reports/roadmap/next_size"  # data and figures stay out of git
sys.path.insert(0, str(HOME / "code/learnrl/roborl/roadmap/vocab"))
sys.path.insert(0, str(HOME / "code/learnrl/roborl/roadmap/tasks_why/A"))
import tasks_rl as T  # noqa: E402
import coverage as C  # noqa: E402

EVAL = HOME / "data/learnrl/vla_eval"
CKPTS = ["2M", "cool2M", "6M", "fin6M", "12M"]  # nano's order (tasks_rl.MODELS)
SNAP = ["2M", "6M", "12M"]  # the 12M run's snapshots: Stages 2a / 2b
TASKS_A = ["LiftTray", "PickSingleBookFromTable", "PackBox", "StackTwoBlocks"]  # Stage 2a
TASKS = TASKS_A + ["CubeHandover", "LiftPot", "StackSingleBookShelf", "RotateValve"]  # + Stage 2b
SHORT = {"LiftTray": "lifttray", **T.SHORT}
BC_RUN = {"nano": {"2M": "nano_12M_cos_ckpt2M_eval40", "6M": "nano_12M_cos_ckpt6M_eval40", "12M": "nano_12M_cos_eval40",
                   "cool2M": "nano_eb_cool2M_eval40", "fin6M": "nano_eb_6M_cos_eval40"},
          "micro16": {"2M": "micro16_12M_cos_ckpt2M_eval40", "6M": "micro16_12M_cos_ckpt6M_eval40",
                      "12M": "micro16_12M_cos_eval40", "cool2M": "micro16_cool2M_eval40",
                      "fin6M": "micro16_6M_cos_eval40"}}


NANO_RUN = T.run_name  # nano's naming, kept before rl_table patches T.run_name


def rl_name(backbone: str, task: str, m: str) -> str:
    if backbone == "nano":
        return NANO_RUN(task, m)
    return f"dsrl4t_{SHORT[task]}_m16_{m}"


# ---------------------------------------------------------------- BC
def bc_eps(run: str) -> pd.DataFrame | None:
    p = EVAL / run / "episodes.jsonl"
    if not p.exists():
        return None
    d = pd.DataFrame([json.loads(x) for x in p.open()])
    return d.assign(success=d.success.astype(int))


def bc_compare() -> list[dict]:
    rows = []
    for m in CKPTS:
        a, b = bc_eps(BC_RUN["nano"][m]), bc_eps(BC_RUN["micro16"][m])
        if a is None or b is None:
            rows.append(dict(ckpt=m, nano=None if a is None else a.success.mean(), micro16=None))
            continue
        key = ["family", "variation", "seed", "repeat"]
        j = a[key + ["success"]].merge(b[key + ["success"]], on=key, suffixes=("_n", "_m"))
        n01 = int(((j.success_n == 0) & (j.success_m == 1)).sum())  # micro16 only
        n10 = int(((j.success_n == 1) & (j.success_m == 0)).sum())  # nano only
        diff = j.success_m.mean() - j.success_n.mean()
        # paired difference: SE from the discordant pairs; exact McNemar p
        se = np.sqrt(n01 + n10 - (n01 - n10) ** 2 / len(j)) / len(j)
        p = stats.binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0
        per_task = {t: dict(nano=float(g.success_n.mean()), micro16=float(g.success_m.mean()))
                    for t, g in j.groupby("family")}
        rows.append(dict(ckpt=m, scenes=len(j), nano=float(j.success_n.mean()), micro16=float(j.success_m.mean()),
                         diff=float(diff), lo=float(diff - 1.96 * se), hi=float(diff + 1.96 * se),
                         micro16_only=n01, nano_only=n10, mcnemar_p=float(p), per_task=per_task))
    return rows


# ---------------------------------------------------------------- RL
def rl_table(backbone: str) -> pd.DataFrame:
    T.run_name = lambda task, m: rl_name(backbone, task, m)
    T.LONG_RUNS = {}  # the same 1,500-attempt budget for both backbones
    T.ORDER = CKPTS
    T.A.TASKS = TASKS
    d = T.rl_rows()
    return d.assign(backbone=backbone)


def p3_row(backbone: str, task: str, m: str, rl_max: float) -> dict:
    run = rl_name(backbone, task, m)
    C.run_name = lambda t, mm: rl_name(backbone, t, mm)
    try:
        per, warm, _, _ = C.load_run(task, m)
    except FileNotFoundError:
        return {}
    base_c = np.array([sum(per[s]["base"]) for s in C.SEEDS])
    n_base = np.array([len(per[s]["base"]) for s in C.SEEDS])
    warm = np.array(warm)
    a, b, _, _ = C.fit_bb(np.concatenate([base_c, warm]), np.concatenate([n_base, np.ones(len(warm), int)]))
    p2 = float(C.bb_passk(a, b, 2))
    return dict(run=run, bc_pass1_fit=float(a / (a + b)), bc_pass2_fit=p2, rl_minus_pass2=rl_max - p2,
                p3_within12=bool(abs(rl_max - p2) <= 0.12))


def score(d: pd.DataFrame, tasks: list[str], ckpts: list[str]) -> dict:
    """P2-P4 on the cells of these tasks x checkpoints (P4 needs the 2M/6M/12M snapshots)."""
    d = d[d.task.isin(tasks) & d.model.isin(ckpts)]
    w = d.pivot_table(index=["task", "model"], columns="backbone", values=["rl_max", "rl"])
    w.columns = [f"{v}_{b}" for v, b in w.columns]
    both = all(c in w for c in ("rl_max_micro16", "rl_max_nano"))
    w = w.dropna(subset=["rl_max_micro16", "rl_max_nano"]) if both else w.iloc[:0]
    res = dict(tasks=len(tasks), ckpts=ckpts, cells_planned=len(tasks) * len(ckpts), cells_both=len(w))
    if len(w):
        res.update(p2(w, ckpts))
    res.update(p34(d, tasks))
    return res


def p2(w: pd.DataFrame, ckpts: list[str]) -> dict:
    res = {}
    for v in ("rl_max", "rl"):
        x = (w[f"{v}_micro16"] - w[f"{v}_nano"]).dropna()
        if len(x):
            res[f"{v}_diff_mean"] = float(x.mean())
            res[f"{v}_diff_se"] = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None
            res[f"{v}_wilcoxon_p"] = float(stats.wilcoxon(x).pvalue) if len(x) > 1 and x.abs().sum() else None
            res[f"{v}_cells_micro16_higher"] = int((x > 0).sum())
    x = (w.rl_max_micro16 - w.rl_max_nano).groupby(level="model").mean()
    res["rl_max_diff_by_ckpt"] = {m: float(x[m]) for m in ckpts if m in x}
    res["P2_holds"] = bool(abs(res["rl_max_diff_mean"]) < 0.07)
    res["P2_by_ckpt_within5"] = {m: bool(abs(v) <= 0.05) for m, v in res["rl_max_diff_by_ckpt"].items()}
    return res


def p34(d: pd.DataFrame, tasks: list[str]) -> dict:
    res = {}
    for bb in ("nano", "micro16"):  # P4 per backbone, on the 12M run's snapshots
        g = d[d.backbone == bb].set_index(["task", "model"]).rl_max
        p4 = {}
        have = lambda t, *ms: all((t, m) in g.index and g[(t, m)] == g[(t, m)] for m in ms)  # noqa: E731
        a_ok = [abs(g[(t, "2M")] - g[(t, "6M")]) <= 0.10 for t in tasks if have(t, "2M", "6M")]
        p4["a_2M_6M_within10"] = f"{sum(a_ok)} of {len(a_ok)}"
        b_ok = [g[(t, "12M")] < max(g[(t, "2M")], g[(t, "6M")]) for t in
                ("LiftTray", "PickSingleBookFromTable", "PackBox") if have(t, "2M", "6M", "12M")]
        p4["b_12M_below_on_falling"] = f"{sum(b_ok)} of {len(b_ok)}"
        if have("StackTwoBlocks", "2M", "12M"):
            p4["c_stack2_12M_above_2M"] = bool(g[("StackTwoBlocks", "12M")] > g[("StackTwoBlocks", "2M")])
        short = [g[(t, "12M")] - (g[(t, "2M")] + g[(t, "6M")]) / 2 for t in tasks if have(t, "2M", "6M", "12M")]
        p4["d_12M_vs_mean_2M_6M"] = float(np.mean(short)) if short else None
        res[f"P4_{bb}"] = p4
    for bb in ("nano", "micro16"):
        p3 = d[(d.backbone == bb) & d.p3_within12.notna()] if "p3_within12" in d else d.iloc[:0]
        res[f"P3_{bb}_within12"] = f"{int(p3.p3_within12.sum())} of {len(p3)}" if len(p3) else None
    return res


def main():
    out = dict(bc=bc_compare())
    tabs = [rl_table(b) for b in ("nano", "micro16")]
    d = pd.concat(tabs, ignore_index=True)
    keep = ["backbone", "task", "model", "run", "attempts", "base", "rl", "rl_max", "rl_max_at", "rl_max_tests",
            "rl1000", "phase"]
    d = d[keep]
    p3 = [p3_row(r.backbone, r.task, r.model, r.rl_max) if r.rl_max == r.rl_max else {} for r in d.itertuples()]
    d = pd.concat([d, pd.DataFrame(p3, index=d.index).drop(columns=["run"], errors="ignore")], axis=1)
    d.to_csv(OUT / "compare_cells.csv", index=False)
    out["rl"] = {"stage2a": score(d, TASKS_A, SNAP), "stage2b": score(d, TASKS, SNAP), "full": score(d, TASKS, CKPTS)}
    (OUT / "compare.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    print(d.drop(columns=["phase"]).round(3).to_string())


if __name__ == "__main__":
    main()
