"""Would more RL attempts lift the end level? Per run: tests every 500 attempts. Compare the level at 1,000-1,500
attempts with 2,000-3,000 for the runs that went to 3,000 (LiftTray x5, PackBox 2M/6M repeats), and the change from
the test at 500 to the last test for the 1,500-attempt runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

D = Path.home() / "data/learnrl/dsrl"
W = Path.home() / "data/learnrl/reports/roadmap/tasks_why/deadhorse"
c = pd.read_csv(Path.home() / "data/learnrl/reports/roadmap/vocab/tasks_rl/tasks_rl.csv")


def tests(run):
    ev = [json.loads(line) for line in open(D / run / "evals.jsonl")]
    return {e["train_done"]: (round(e["success"] * e.get("n", 40)), e.get("n", 40)) for e in ev
            if e["arm"] == "actor" and e.get("n", 40) >= 40}


long_runs = [(r.task, r.model, r.run) for r in c.itertuples() if r.task == "LiftTray"]
long_runs += [("PackBox", "2M", "dsrl4t_pack_2M_3k"), ("PackBox", "6M", "dsrl4t_pack_6M_3k")]
rows = []
for t, m, run in long_runs:
    ts = tests(run)
    mid = [ts[a] for a in (1000, 1500) if a in ts]
    late = [ts[a] for a in (2000, 2500, 3000) if a in ts]
    k1, n1 = map(sum, zip(*mid))
    k2, n2 = map(sum, zip(*late))
    rows.append(dict(task=t, model=m, at_1000_1500=round(100 * k1 / n1, 1), at_2000_3000=round(100 * k2 / n2, 1),
                     change=round(100 * (k2 / n2 - k1 / n1), 1),
                     p=round(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]]).pvalue, 3)))
L = pd.DataFrame(rows)
short = []
for r in c.itertuples():
    if r.task == "LiftTray":
        continue
    ts = tests(r.run)
    a = sorted(ts)
    short.append(dict(task=r.task, model=r.model, first=100 * ts[a[0]][0] / ts[a[0]][1],
                      last=100 * ts[a[-1]][0] / ts[a[-1]][1], at_last=a[-1],
                      mid=100 * ts[a[1]][0] / ts[a[1]][1] if len(a) > 2 else np.nan))
S = pd.DataFrame(short)
S["late_change"] = S["last"] - S["mid"]
res = dict(long=L.to_dict("records"), long_mean_change=round(L.change.mean(), 1),
           short_mean_late_change=round(S.late_change.mean(), 1),
           short_rising=int((S.late_change > 0).sum()), short_falling=int((S.late_change < 0).sum()), short_n=len(S),
           short_by_task=S.groupby("task").late_change.mean().round(1).to_dict(),
           short_wilcoxon_p=round(stats.wilcoxon(S.late_change.dropna()).pvalue, 3))
print(L.to_string(index=False))
print(json.dumps({k: v for k, v in res.items() if k != "long"}, indent=1))
json.dump(res, open(W / "budget.json", "w"), indent=1)
