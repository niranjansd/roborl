"""Roadmap Stage A, probe-kit metrics from E3's stored records (no new simulation, no model runs). CPU only.

    python3 -I roadmap/jac/vp_outcomes.py            # from ~/code/learnrl/roborl; system python (numpy, scipy, sklearn, mpl)

Inputs: ~/data/learnrl/reports/followups/e3/probe/<ckpt>/LiftTray_s<seed>_<stage>.npz (vla/noise_probe.py): per state
(12 LiftTray episodes of the 12M checkpoint's 40-scene eval x 3 stages: start, pre-grasp, pre-lift) and checkpoint
(the 2M / 6M / 12M snapshots of nano_12M_cos), the fixed noise set (256 draws of N(0, I) [30, 14] + the zero noise,
seed 20261211), each noise's decoded chunk, and its open-loop execution from the exact state (bit-exact fork): fingertip
paths, sub-goal flags per step, termination.

(a) Value predictability from noise (VP). Label: does the noise's chunk newly set a LiftTray sub-goal flag within one
    decision (gain8: the 8 executed steps) / within the whole chunk open loop (gainS: 30 steps). Per state with >= 5
    noises of each class, out-of-fold scores from
      noise_lr   the noise w (420 numbers), StandardScaler + L2 logistic regression, C by inner 4-fold CV over
                 {1e-3, 1e-2, 1e-1, 1} (scoring ROC AUC), outer StratifiedKFold(5, shuffle), 3 repeats (seeds 0-2), the
                 out-of-fold probabilities averaged over the repeats;
      noise_knn  the same w, 15-nearest-neighbour vote (Euclidean), same outer CV;
      chunk_lr   the executed chunk (E3's chunk features: commanded fingertip offsets in mm for the window's steps and
                 the gripper commands), same classifier as noise_lr. The ceiling: what is predictable once the chunk is
                 known.
    Metric = AUC over within-state pairs of noises, pooled over the states of a stage (ties count 1/2); 95% interval by
    bootstrap over states (2,000 resamples). Derived: VP_rel = (AUC_noise - 0.5) / (AUC_chunk - 0.5), the share of the
    chunk-level predictability that a linear model of the noise recovers. A learning curve (n = 64, 128, 256 noises
    per state, noise_lr) shows how much of the gap is sample size.
(b) Outcome diversity per state. Each noise's outcome category = the 4 sub-goal flags at the end of the window (they
    latch) + how the window ended (success / failure / still running). Per state: Shannon entropy H (bits) of the
    category distribution over the 256 noises, the effective number of outcomes 2^H, distinct categories, and the
    fraction reaching the next sub-goal (gain rate); best-of-256 = any noise does.
Baseline: sample spread (E1's): mean pairwise distance (mm) of the commanded fingertip points of the 256 chunks after
step 8 and after step 30, per hand, averaged over hands (E3's spread8 / spreadH, the same states), and E1's
checkpoint-level LiftTray held-out spread. Outputs to ~/data/learnrl/reports/roadmap/jac/.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
E3 = Path.home() / "data/learnrl/reports/followups/e3"
OUT = Path.home() / "data/learnrl/reports/roadmap/jac"
CKPTS = ("nano_12M_cos__ckpt_002000k", "nano_12M_cos__ckpt_006000k", "nano_12M_cos__ckpt_012000k")
CK = {c: l for c, l in zip(CKPTS, ("2M", "6M", "12M"))}
STAGES = ("start", "pregrasp", "prelift")
N, K8, S, MIN_CLASS, JOBS = 256, 8, 30, 5, 6


def noise_set(n=N, H=30, seed=20261211):
    return np.random.default_rng([seed, H, 0]).standard_normal((n, H, 14)).astype(np.float32)


def mean_pairwise(X):
    from scipy.spatial.distance import pdist

    return float(pdist(X).mean())


def labels(z, k):
    fl = z["base_flags"][:N]
    return (fl[:, k, :4] > fl[:, 0, :4]).any(-1)


def categories(z, k):
    fl, code, end = z["base_flags"][:N], z["base_code"][:N], z["base_end"][:N]
    bits = (fl[:, k, :4].astype(int) * (1 << np.arange(4))).sum(-1)
    term = np.where(end <= k, np.where(code == 1, 1, np.where(np.isin(code, (2, 3)), 2, 0)), 0)
    return bits + 16 * term


def entropy_bits(cat):
    _, c = np.unique(cat, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum()), int(len(c))


def chunk_feats(z, k):
    cmd = z["base_cmd_path"][:N].astype(np.float64)
    rel = (cmd[:, 1:k + 1] - cmd[:, :1]).reshape(N, -1) * 1000
    grip = z["base_chunk"][:N, :k, 12:14].reshape(N, -1)
    return np.concatenate([rel, grip], 1)


def oof(X, y, kind, seeds=(0, 1, 2)):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = []
    for sd in seeds:
        cv = StratifiedKFold(5, shuffle=True, random_state=sd)
        if kind == "knn":
            m = KNeighborsClassifier(n_neighbors=min(15, int(0.8 * len(y)) - 1))
        else:
            m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1.0], cv=4,
                                                                       scoring="roc_auc", max_iter=3000))
        out.append(cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1])
    return np.mean(out, 0)


def u_stat(s, y):
    from scipy.stats import rankdata

    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    r = rankdata(s)
    return float(r[y].sum() - n1 * (n1 + 1) / 2), n1 * n0


def one_state(c, seed, stage):
    z = dict(np.load(E3 / "probe" / c / f"LiftTray_s{seed}_{stage}.npz"))
    W = noise_set().reshape(N, -1)
    cmd = z["base_cmd_path"][:N].astype(np.float64)
    r = {"ckpt": c, "ck": CK[c], "seed": seed, "stage": stage}
    r["spread8_mm"] = np.mean([mean_pairwise(cmd[:, K8, a]) for a in range(2)]) * 1000
    r["spreadH_mm"] = np.mean([mean_pairwise(cmd[:, S, a]) for a in range(2)]) * 1000
    auc = []
    for tag, k in (("8", K8), ("S", S)):
        y = labels(z, k)
        cat = categories(z, k)
        h, nc = entropy_bits(cat)
        r[f"H{tag}_bits"], r[f"ncat{tag}"], r[f"gain{tag}"] = h, nc, float(y.mean())
        r[f"any{tag}"] = bool(y.any())
        zf = z["base_flags"][N]  # the zero noise (row N of the set)
        r[f"zero_gain{tag}"] = bool((zf[k, :4] > zf[0, :4]).any())
        if min(y.sum(), (~y).sum()) < MIN_CLASS:
            continue
        for kind, X in (("noise_lr", W), ("noise_knn", W), ("chunk_lr", chunk_feats(z, k))):
            s = oof(X, y, "knn" if kind == "noise_knn" else "lr")
            u, d = u_stat(s, y)
            auc.append({"ckpt": c, "ck": CK[c], "seed": seed, "stage": stage, "label": f"gain{tag}", "model": kind,
                        "n": N, "u": u, "pairs": d})
        if tag == "8":  # learning curve of the noise model: fewer noises per state (first n of the fixed set)
            for n in (64, 128):
                yy = y[:n]
                if min(yy.sum(), (~yy).sum()) < MIN_CLASS:
                    continue
                s = oof(W[:n], yy, "lr")
                u, d = u_stat(s, yy)
                auc.append({"ckpt": c, "ck": CK[c], "seed": seed, "stage": stage, "label": "gain8",
                            "model": "noise_lr", "n": n, "u": u, "pairs": d})
    return r, auc


def pooled(rows, rng=None, B=2000):
    u = np.array([r["u"] for r in rows])
    d = np.array([r["pairs"] for r in rows], float)
    est = u.sum() / d.sum()
    if rng is None or len(rows) < 2:
        return est, np.nan, np.nan
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(rows), len(rows))
        bs.append(u[i].sum() / d[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def main():
    from joblib import Parallel, delayed

    OUT.mkdir(parents=True, exist_ok=True)
    states = json.loads((E3 / "states.json").read_text())
    seeds = [e["seed"] for e in states["episodes"]]
    ep_ok = {e["seed"]: e["success"] for e in states["episodes"]}
    jobs = [(c, sd, st) for c in CKPTS for sd in seeds for st in STAGES]
    res = Parallel(n_jobs=JOBS, verbose=0)(delayed(one_state)(*j) for j in jobs)
    rows = [r for r, _ in res]
    for r in rows:
        r["episode_success"] = ep_ok[r["seed"]]
    aucs = [a for _, al in res for a in al]
    json.dump({"states": rows, "auc_units": aucs}, open(OUT / "vp_outcomes_raw.json", "w"), indent=1)
    print(f"{len(rows)} state rows, {len(aucs)} AUC units -> {OUT / 'vp_outcomes_raw.json'}")


if __name__ == "__main__":
    main()
