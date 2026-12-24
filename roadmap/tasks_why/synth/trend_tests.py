"""Are the per-task trends real? Per task, the 5 models' pooled after-RL tries (rl_k / rl_n: the test after 1,000
attempts + the next, 80 tries): chi-square test of any difference, and a Cochran-Armitage trend test on log BC samples."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

c = pd.read_csv(Path.home() / "data/learnrl/reports/roadmap/vocab/tasks_rl/tasks_rl.csv")
X = {"2M": 2.0, "cool2M": 2.4, "6M": 6.0, "fin6M": 6.0, "12M": 12.0}
out = []
for t, g in c.groupby("task"):
    k, n = g.rl_k.to_numpy(), g.rl_n.to_numpy()
    chi = stats.chi2_contingency(np.vstack([k, n - k]))
    x = np.log(g.model.map(X).to_numpy())
    p = k.sum() / n.sum()
    T = np.sum(k * (x - np.average(x, weights=n)))
    V = p * (1 - p) * np.sum(n * (x - np.average(x, weights=n)) ** 2)
    z = T / np.sqrt(V)
    out.append(dict(task=t, rl=list(np.round(100 * k / n).astype(int)), chi2_p=round(chi.pvalue, 4),
                    trend_z=round(z, 2), trend_p=round(2 * stats.norm.sf(abs(z)), 4)))
o = pd.DataFrame(out)
print(o.to_string(index=False))
o.to_csv(Path.home() / "data/learnrl/reports/roadmap/tasks_why/synth/trend_tests.csv", index=False)
