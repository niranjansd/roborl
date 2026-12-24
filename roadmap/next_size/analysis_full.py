"""micro16 vs nano, five-checkpoint test: the analyses behind the reader-first rewrite of tab
"Next size: micro16 five-checkpoint RL test" (24 Dec). Reads what compare.py reads; changes no scored number.

  1. RL curves: success on the run's 40 test scenes vs RL attempts, per backbone x checkpoint (mean of 8 tasks).
     0 attempts = the BC model itself on those scenes (base arm, pooled over its rounds); then the RL policy's test
     after 500, 1,000 and 1,500 attempts (a run that hit its clock first: its last test, flagged).
  2. How robust the after-RL gap is: the same micro16 - nano difference under four measures, with and without nano's
     four clock-limited cells, and summarised per checkpoint and per task (cells are not independent).
  3. Per-task gaps before RL (320-scene BC eval, 40 scenes per task) and after RL (best test).

Run: python3 -I analysis_full.py  -> analysis_full.json, curves.csv (here)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HOME = Path.home()
OUT = HOME / "data/learnrl/reports/roadmap/next_size"  # data and figures stay out of git
DSRL = HOME / "data/learnrl/dsrl"
CKPTS = ["2M", "cool2M", "6M", "fin6M", "12M"]
TASKS = ["LiftTray", "PickSingleBookFromTable", "PackBox", "StackTwoBlocks", "CubeHandover", "LiftPot",
         "StackSingleBookShelf", "RotateValve"]
CELLS = pd.read_csv(OUT / "compare_cells.csv")
CMP = json.loads((OUT / "compare.json").read_text())


def tests(run: str) -> pd.DataFrame:
    ev = pd.DataFrame([json.loads(x) for x in (DSRL / run / "evals.jsonl").open()])
    return ev[(ev.arm == "actor") & (ev.n >= 40)].sort_values("train_done")


rows = []
for _, c in CELLS.iterrows():
    a = tests(c.run)
    r = dict(backbone=c.backbone, task=c.task, ckpt=c.model, attempts=int(c.attempts), base=c.base,
             rl_max=c.rl_max, rl_pooled=c.rl)
    for k in (500, 1000, 1500):
        hit = a[a.train_done == k]
        r[f"t{k}"] = float(hit.success.iloc[0]) if len(hit) else np.nan
    # a run that stopped on its clock before 1,500 attempts: its last test stands in for the 1,500 one
    r["clock_limited"] = bool(c.attempts < 1500)
    if np.isnan(r["t1500"]):
        last = a[a.train_done < 1500].iloc[-1]
        r["t1500"], r["t1500_at"] = float(last.success), int(last.train_done)
    else:
        r["t1500_at"] = 1500
    r["t_mean3"] = float(np.mean([r["t500"], r["t1000"], r["t1500"]]))
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(OUT / "curves.csv", index=False)

# ---- 1. curves: mean over the 8 tasks
curves = {}
for (b, m), g in d.groupby(["backbone", "ckpt"]):
    assert len(g) == 8, (b, m, len(g))
    curves.setdefault(m, {})[b] = {k: round(100 * g[k].mean(), 2) for k in ("base", "t500", "t1000", "t1500", "rl_max")}

# ---- 2. robustness of the after-RL gap
w = d.pivot_table(index=["task", "ckpt"], columns="backbone",
                  values=["rl_max", "t1500", "rl_pooled", "t_mean3", "base", "clock_limited"], aggfunc="first")
clock = w["clock_limited"]["nano"].astype(bool) | w["clock_limited"]["micro16"].astype(bool)


def gap(measure: str, mask=None) -> dict:
    x = 100 * (w[measure]["micro16"] - w[measure]["nano"]).astype(float)
    if mask is not None:
        x = x[mask]
    nz = x[x != 0]
    return dict(n=int(len(x)), mean=round(float(x.mean()), 2), se=round(float(x.std(ddof=1) / np.sqrt(len(x))), 2),
                wilcoxon_p=round(float(stats.wilcoxon(nz).pvalue), 4), higher=int((x > 0).sum()),
                lower=int((x < 0).sum()), level=int((x == 0).sum()),
                per_ckpt={m: round(float(x.xs(m, level="ckpt").mean()), 2) for m in CKPTS},
                per_task={t: round(float(x.xs(t, level="task").mean()), 2) for t in TASKS})


rob = {m: gap(m) for m in ("rl_max", "t1500", "rl_pooled", "t_mean3")}
rob["rl_max_no_clock"] = gap("rl_max", ~clock)
rob["t1500_no_clock"] = gap("t1500", ~clock)
g = rob["rl_max"]
pc = np.array(list(g["per_ckpt"].values()))
pt = np.array(list(g["per_task"].values()))
rob["coarse"] = dict(
    ckpts_positive=int((pc > 0).sum()), ckpt_sign_p_two_sided=round(float(stats.binomtest(int((pc > 0).sum()), 5).pvalue), 4),
    tasks_positive=int((pt > 0).sum()), task_sign_p_two_sided=round(float(stats.binomtest(int((pt > 0).sum()), 8).pvalue), 4),
    task_t_p=round(float(stats.ttest_1samp(pt, 0).pvalue), 4), task_mean=round(float(pt.mean()), 2),
    task_se=round(float(pt.std(ddof=1) / np.sqrt(8)), 2),
    leave_one_task_out=[round(float(np.delete(pt, i).mean()), 2) for i in range(8)])

# ---- RL gain over the BC model (same 40 scenes): what RL adds, per backbone and checkpoint
gain = {m: {b: round(curves[m][b]["rl_max"] - curves[m][b]["base"], 2) for b in ("nano", "micro16")} for m in CKPTS}

# ---- 3. per-task BC gaps (320-scene eval: 40 scenes per task)
bc = {}
for e in CMP["bc"]:
    bc[e["ckpt"]] = dict(nano=round(100 * e["nano"], 2), micro16=round(100 * e["micro16"], 2),
                         diff=round(100 * e["diff"], 2), lo=round(100 * e["lo"], 2), hi=round(100 * e["hi"], 2),
                         p=round(e["mcnemar_p"], 4),
                         per_task={t: round(100 * (v["micro16"] - v["nano"]), 1) for t, v in e["per_task"].items()},
                         per_task_level={t: {k: round(100 * v[k], 1) for k in ("nano", "micro16")}
                                         for t, v in e["per_task"].items()})
bc_task = np.array([[bc[m]["per_task"][t] for m in CKPTS] for t in TASKS])
res = dict(curves=curves, robustness=rob, rl_gain=gain, bc=bc,
           bc_task_gap_mean=round(float(bc_task.mean()), 2),
           bc_task_cells_higher=int((bc_task > 0).sum()), bc_task_cells_lower=int((bc_task < 0).sum()),
           clock_limited_cells=[f"{t} {m}" for (t, m), v in clock.items() if v])
(OUT / "analysis_full.json").write_text(json.dumps(res, indent=1))
for m in CKPTS:
    print(m, curves[m], "gain", gain[m])
for k, v in rob.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ("per_task",)} if isinstance(v, dict) else v)
print("per task (rl_max):", rob["rl_max"]["per_task"])
print("bc:", {m: (bc[m]["diff"], bc[m]["p"]) for m in CKPTS}, "bc task cells +/-:", res["bc_task_cells_higher"],
      res["bc_task_cells_lower"])
print("clock-limited:", res["clock_limited_cells"])
