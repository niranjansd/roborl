"""Budget pressure per DSRL run: the Lagrange multiplier lambda that holds the actor's noise at RMS <= 0.5 grows while
the actor pushes past the budget and decays to its floor (0.01) while the budget is slack. Median over the last 30% of
learner records; also the actor's deterministic noise RMS. Joined with A's capture gap (RL best - fitted BC best-of-10)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

D = Path.home() / "data/learnrl/dsrl"
W = Path.home() / "data/learnrl/reports/roadmap/tasks_why"
cells = pd.read_csv(W / "A/cells.csv")
rows = []
for r in cells.itertuples():
    L = [json.loads(l) for l in open(D / r.run / "learner.jsonl")]
    L = [x for x in L if "lam" in x]
    tail = L[int(0.7 * len(L)):]
    rows.append(dict(task=r.task, model=r.model, lam_end=float(np.median([x["lam"] for x in tail])),
                     lam_max=float(np.max([x["lam"] for x in L])),
                     wrms_end=float(np.median([x["w_det_rms"] for x in tail])),
                     lam_mid=float(np.median([x["lam"] for x in L[int(0.3 * len(L)):int(0.6 * len(L))]]))))
b = pd.DataFrame(rows)
d = cells.merge(b, on=["task", "model"])
order = {"2M": 0, "cool2M": 1, "6M": 2, "fin6M": 3, "12M": 4}
d["mi"] = d.model.map(order)
d["capture"] = d.rl_max - d.pass10
d.to_csv(W / "synth/budget_pressure.csv", index=False)
print(d.pivot(index="task", columns="model", values="lam_end").reindex(columns=list(order)).round(2))
print(d.pivot(index="task", columns="model", values="wrms_end").reindex(columns=list(order)).round(3))
print("mean lam_end by model", d.groupby("model").lam_end.mean().reindex(list(order)).round(2).to_dict())


def within(x, y):
    rs = [stats.spearmanr(g[x], g[y]).statistic for _, g in d.groupby("task")]
    return round(float(np.nanmean(rs)), 2), [round(v, 2) for v in rs]


for x, y in [("mi", "lam_end"), ("lam_end", "capture"), ("lam_end", "rl_max"), ("mi", "capture"), ("pass10", "rl_max"),
             ("zero", "rl_max"), ("reach05", "rl_max"), ("bc_pass1_all", "rl_max")]:
    print(x, "~", y, within(x, y))
