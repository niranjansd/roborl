"""Post-hoc (exploratory, n = 8 tasks): does the 2M model's BC coverage predict a task's RL trend?

Idea from the cell table: RL best is close to the fitted BC best-of-10 for 2M and 14-35 points below it
for later models. If coverage saturates with BC training while RL's capture of it falls, tasks where 2M
is already well covered should fall, and tasks where 2M has little coverage should rise.

Reads cells.csv (from coverage.py), writes posthoc.csv and prints the correlations.
Run: python3 -I posthoc.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = str(Path.home() / "data/learnrl/reports/roadmap/tasks_why/A")
MODELS = ['2M', 'cool2M', '6M', 'fin6M', '12M']
c = pd.read_csv(f'{OUT}/cells.csv')
rows = []
for task, sub in c.groupby('task', sort=False):
    sub = sub.set_index('model').loc[MODELS]
    rows.append(dict(task=task, group=sub.group.iloc[0],
                     rl_trend_rho=stats.spearmanr(np.arange(5), sub.rl_max).statistic,
                     rl_later_minus_2M=sub.rl_max.iloc[1:].mean() - sub.rl_max.iloc[0],
                     bc2M_pass1=sub.bc_test.iloc[0], bc2M_pass2_obs=sub.bc_pass2_emp.iloc[0],
                     bc2M_pass10_fit=sub.pass10.iloc[0],
                     cov_gain_pass2_obs=sub.bc_pass2_emp.iloc[1:].mean() - sub.bc_pass2_emp.iloc[0],
                     cov_gain_pass10_fit=sub.pass10.iloc[1:].mean() - sub.pass10.iloc[0],
                     capture_2M=sub.rl_max.iloc[0] - sub.pass10.iloc[0],
                     capture_later=(sub.rl_max - sub.pass10).iloc[1:].mean()))
d = pd.DataFrame(rows)
d.to_csv(f'{OUT}/posthoc.csv', index=False)
print(d.round(3).to_string())
for y in ['rl_trend_rho', 'rl_later_minus_2M']:
    for x in ['bc2M_pass1', 'bc2M_pass2_obs', 'bc2M_pass10_fit', 'cov_gain_pass2_obs', 'cov_gain_pass10_fit']:
        r = stats.spearmanr(d[x], d[y])
        print(f'{y:18s} ~ {x:20s} Spearman {r.statistic:+.2f} (p = {r.pvalue:.2f}, n = 8)')
print('capture 2M mean %.3f, later mean %.3f; Wilcoxon over tasks p = %.3f' % (
    d.capture_2M.mean(), d.capture_later.mean(), stats.wilcoxon(d.capture_2M - d.capture_later).pvalue))
