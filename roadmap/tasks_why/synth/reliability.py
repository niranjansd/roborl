"""How much of RL's per-cell result is measurable at all: test-retest of the trained controller within a run (test at
1,000 attempts vs the run's last test), the share of variance across the 40 cells that is task-level, model-level and
residual, and the binomial noise floor of one 40-try test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

D = Path.home() / "data/learnrl/dsrl"
W = Path.home() / "data/learnrl/reports/roadmap/tasks_why"
c = pd.read_csv(Path.home() / "data/learnrl/reports/roadmap/vocab/tasks_rl/tasks_rl.csv")
c["t1000"], c["tlast"] = c.rl1000, c.rl_last
# LiftTray: use the 1,500 test as "last" so every task compares two tests 500 attempts apart at the same stage
for i, r in c[c.task == "LiftTray"].iterrows():
    ev = [json.loads(l) for l in open(D / r.run / "evals.jsonl")]
    a = {e["train_done"]: e["success"] for e in ev if e["arm"] == "actor" and e["n"] >= 40}
    c.loc[i, "tlast"] = a.get(1500, np.nan)
rs = [stats.spearmanr(g.t1000, g.tlast).statistic for _, g in c.groupby("task")]
print("within-task Spearman, test@1000 vs next test:", round(float(np.nanmean(rs)), 2), [round(x, 2) for x in rs])
print("pearson over 40 cells:", round(stats.pearsonr(c.t1000, c.tlast).statistic, 2))
# task-demeaned retest correlation
dm = lambda s: s - c.groupby("task")[s.name].transform("mean")
print("task-demeaned pearson:", round(stats.pearsonr(dm(c.t1000), dm(c.tlast)).statistic, 2))
# variance decomposition of rl_max (two-way, no interaction: 1 obs per cell)
y = 100 * c.rl_max
tot = ((y - y.mean()) ** 2).sum()
task_ss = (c.groupby("task").rl_max.transform("mean") * 100 - y.mean()).pow(2).sum()
model_ss = (c.groupby("model").rl_max.transform("mean") * 100 - y.mean()).pow(2).sum()
resid = tot - task_ss - model_ss
print(f"rl_max variance: task {task_ss / tot:.0%}, model {model_ss / tot:.0%}, task x model residual {resid / tot:.0%}")
print("residual SD (points):", round(np.sqrt(resid / ((8 - 1) * (5 - 1))), 1))
p = c.rl_max.clip(0.05, 0.95)
print("binomial SD of one 40-try test (points), mean over cells:", round(100 * np.sqrt(p * (1 - p) / 40).mean(), 1))
