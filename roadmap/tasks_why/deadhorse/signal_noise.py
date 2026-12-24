"""Is the task x model pattern in RL's result signal or noise? Uses the 40 per-task DSRL runs (tasks_rl.csv).
(a) Equal-budget measure rl = pooled tests after 1,000 attempts + the next (80 tries): split the between-model
    variance within each task into binomial test noise, a smooth trend in log BC samples, and the rest (zigzag).
(b) The plotted measure rl_max (best single 40-try test): same split, with the noise of a best-of-n by simulation.
(c) The two PackBox repeat pairs: run-to-run spread beyond test noise.
(d) 12M against the other four models."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

W = Path.home() / "data/learnrl/reports/roadmap/tasks_why/deadhorse"
c = pd.read_csv(Path.home() / "data/learnrl/reports/roadmap/vocab/tasks_rl/tasks_rl.csv")
X = {"2M": 2.0, "cool2M": 2.4, "6M": 6.0, "fin6M": 6.0, "12M": 12.0}
rng = np.random.default_rng(0)
out = {}


def split(g, val, noise_var):
    """Between-model SS within one task: total, expected from noise, trend (linear in log samples)."""
    y = g[val].to_numpy() * 100
    x = np.log(g.model.map(X).to_numpy())
    tot = np.sum((y - y.mean()) ** 2)
    b = np.polyfit(x, y, 1)
    trend = np.sum((np.polyval(b, x) - y.mean()) ** 2)
    noise = noise_var * (len(y) - 1)  # expected SS of pure noise around the task mean
    return tot, trend, noise, b[0] * np.log(2)


rows = []
for t, g in c.groupby("task"):
    p = g.rl_k.sum() / g.rl_n.sum()
    nv = p * (1 - p) / 80 * 1e4  # binomial variance of one 80-try rate, in points^2
    tot, trend, noise, slope = split(g, "rl", nv)
    # trend expected from noise alone (1 df of the 4): noise_var; best-of-n by simulation
    ntest = int(g.rl_max_tests.median())
    sims = np.array([[rng.binomial(40, p, ntest).max() / 40 * 100 for _ in range(5)] for _ in range(4000)])
    nv_max = sims.var(axis=1, ddof=1).mean()
    tot_m, trend_m, _, slope_m = split(g, "rl_max", nv_max)
    rows.append(dict(task=t, level=round(100 * p), sd_between=round(np.sqrt(tot / 4), 1),
                     sd_noise=round(np.sqrt(nv), 1), share_noise=round(min(1, noise / tot), 2),
                     share_trend=round(trend / tot, 2), slope_per_doubling=round(slope, 1),
                     sd_between_max=round(np.sqrt(tot_m / 4), 1), sd_noise_max=round(np.sqrt(nv_max), 1),
                     tot=tot, trend=trend, noise=noise, nv=nv, tot_m=tot_m, trend_m=trend_m, nv_max=nv_max))
r = pd.DataFrame(rows)
T, TR, N = r.tot.sum(), r.trend.sum(), r.noise.sum()
# trend SS includes 1 df of noise per task: subtract it
trend_beyond = TR - r.nv.sum()
out["equal_budget"] = dict(
    total_ss=round(T), noise_ss=round(N), share_noise=round(N / T, 2),
    share_trend_beyond_noise=round(trend_beyond / T, 2),
    share_zigzag_beyond_noise=round((T - N - trend_beyond + 0) / T, 2),
    sd_between_pooled=round(np.sqrt(T / 32), 1), sd_noise_pooled=round(np.sqrt(N / 32), 1),
    chi2_all_tasks_p=None)
chi = 0.0
for t, g in c.groupby("task"):
    chi += stats.chi2_contingency(np.vstack([g.rl_k, g.rl_n - g.rl_k]))[0]
out["equal_budget"]["chi2_all_tasks"] = round(chi, 1)
out["equal_budget"]["chi2_all_tasks_p"] = float(stats.chi2.sf(chi, 32))
Tm, TRm, Nm = r.tot_m.sum(), r.trend_m.sum(), (r.nv_max * 4).sum()
out["best_test"] = dict(share_noise=round(Nm / Tm, 2), share_trend_beyond_noise=round((TRm - r.nv_max.sum()) / Tm, 2),
                        sd_between_pooled=round(np.sqrt(Tm / 32), 1), sd_noise_pooled=round(np.sqrt(Nm / 32), 1))
# (c) repeat pairs, tests after 1,000 and 1,500 attempts pooled (80 tries each)
pairs = {"PackBox 2M": (52, 46), "PackBox 6M": (34, 39)}
d2, ev = [], []
for k, (a, b) in pairs.items():
    p = (a + b) / 160
    d2.append(((a - b) / 80 * 100) ** 2)
    ev.append(2 * p * (1 - p) / 80 * 1e4)
run_var = max(0.0, (np.mean(d2) - np.mean(ev)) / 2)
hi = (np.sum(d2) / stats.chi2.ppf(0.05, 2) - np.mean(ev)) / 2
out["repeats"] = dict(diffs=[round(np.sqrt(x), 1) for x in d2], diff_sd_from_tests=round(np.sqrt(np.mean(ev)), 1),
                      run_sd_estimate=round(np.sqrt(run_var), 1), run_sd_upper90=round(np.sqrt(max(hi, 0)), 1))
# (d) 12M vs the mean of the other four
d12 = []
for t, g in c.groupby("task"):
    s = g.set_index("model")
    d12.append(dict(task=t, rl=100 * (s.rl["12M"] - s.rl.drop("12M").mean()),
                    rl_max=100 * (s.rl_max["12M"] - s.rl_max.drop("12M").mean()),
                    lowest=bool(s.rl_max["12M"] <= s.rl_max.min())))
d12 = pd.DataFrame(d12)
out["12M"] = dict(mean_rl=round(d12.rl.mean(), 1), mean_rl_max=round(d12.rl_max.mean(), 1),
                  below_in=int((d12.rl_max < 0).sum()), lowest_in=int(d12.lowest.sum()),
                  sign_p=round(stats.binomtest(int((d12.rl_max < 0).sum()), 8).pvalue, 3),
                  wilcoxon_p=round(stats.wilcoxon(d12.rl_max).pvalue, 3), per_task=d12.round(1).to_dict("records"))
r.drop(columns=["tot", "trend", "noise", "nv", "tot_m", "trend_m", "nv_max"]).to_csv(W / "signal_noise_by_task.csv",
                                                                                      index=False)
json.dump(out, open(W / "signal_noise.json", "w"), indent=1)
print(r.drop(columns=["tot", "trend", "noise", "nv", "tot_m", "trend_m", "nv_max"]).to_string(index=False))
print(json.dumps(out, indent=1))
