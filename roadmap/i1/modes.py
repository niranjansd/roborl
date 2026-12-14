"""I1 (a) chunk-level mode count and (b) sample spread, per generator, on the fixed frame subset. CPU only.

    ~/code/learnrl/.venv-vla/bin/python -I roadmap/i1/modes.py --gens 0,2,4 --threads 4

Per frame: N seeded samples (common random numbers: the same noise for every generator of the same H), 10 Euler
steps. Features: the executed segment, k = min(8, H) steps (0.4 s at H = 30), both arms' end-effector positions,
cumulative from the chunk start, in mm -> a 6k-dim path per sample.
  modes_gmm   scale-free mode count: PCA of the frame's N paths to 3 dims (mm, not whitened), Gaussian mixtures with
              K = 1..4 full-covariance components (EM, 4 k-means++ inits each), K chosen by BIC; modes = components
              holding >= 5% of the samples. A broad unimodal cloud counts as ONE mode however wide it is, so the
              count separates "distinct behaviours" from "jitter around one behaviour" (spread measures the latter).
  modes_agg   absolute-scale cross-check: average-linkage clustering of the paths with the cut at 20 mm (RMS distance
              between two paths over the k steps, averaged over arms); clusters holding >= 5%.
  spread      E1's definition: mean pairwise distance between the samples' hand positions at step 8 (or step H if
              H < 8), mm, mean over the two arms. E1 used K = 4 samples; the mean pairwise distance does not depend
              on K in expectation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i1lib  # noqa: E402

N_SAMPLES = 32
MIN_SHARE = 0.05
AGG_CUT_MM = 20.0


def gmm_bic_count(X: np.ndarray, kmax: int = 4, inits: int = 4, seed: int = 0) -> tuple[int, int]:
    """X [n, d] -> (K chosen by BIC, components with weight >= MIN_SHARE)."""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    best = (np.inf, 1, np.array([1.0]))
    reg = 1e-3 * max(X.var(0).mean(), 1e-9) + 1e-6
    for K in range(1, kmax + 1):
        if n < 3 * K:
            break
        for _ in range(inits if K > 1 else 1):
            # k-means++ init
            c = [X[rng.integers(n)]]
            for _k in range(1, K):
                d2 = np.min([((X - m) ** 2).sum(1) for m in c], 0)
                c.append(X[rng.choice(n, p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(n)])
            mu = np.array(c)
            cov = np.array([np.cov(X.T) + reg * np.eye(d) for _ in range(K)]).reshape(K, d, d)
            w = np.full(K, 1.0 / K)
            ll_old = -np.inf
            for _it in range(200):
                logp = np.zeros((n, K))
                for j in range(K):
                    L = np.linalg.cholesky(cov[j])
                    sol = np.linalg.solve(L, (X - mu[j]).T)
                    logp[:, j] = (np.log(w[j]) - 0.5 * (sol ** 2).sum(0) - np.log(np.diag(L)).sum()
                                  - 0.5 * d * np.log(2 * np.pi))
                mx = logp.max(1, keepdims=True)
                ll = float((mx[:, 0] + np.log(np.exp(logp - mx).sum(1))).sum())
                r = np.exp(logp - mx)
                r /= r.sum(1, keepdims=True)
                nk = r.sum(0) + 1e-10
                w = nk / n
                mu = (r.T @ X) / nk[:, None]
                for j in range(K):
                    D = X - mu[j]
                    cov[j] = (r[:, j, None] * D).T @ D / nk[j] + reg * np.eye(d)
                if ll - ll_old < 1e-6 * abs(ll):
                    break
                ll_old = ll
            p = (K - 1) + K * d + K * d * (d + 1) / 2
            bic = -2 * ll + p * np.log(n)
            if bic < best[0]:
                best = (bic, K, w.copy())
    return best[1], int((best[2] >= MIN_SHARE).sum())


def frame_modes(paths: np.ndarray) -> tuple[int, int, int]:
    """paths [N, k, 2, 3] mm -> (K_bic, modes_gmm, modes_agg)."""
    N, k = paths.shape[:2]
    X = paths.reshape(N, -1)
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:3].T
    K, m = gmm_bic_count(Z)
    # path distance: RMS over steps of the per-step Euclidean distance, averaged over arms
    P = paths.reshape(N, k, 2, 3)
    D = np.zeros(N * (N - 1) // 2)
    for a in range(2):
        D += np.sqrt(pdist(P[:, :, a].reshape(N, -1), "sqeuclidean") / k)
    D /= 2
    lab = fcluster(linkage(D, "average"), AGG_CUT_MM, "distance")
    _, cnt = np.unique(lab, return_counts=True)
    return K, m, int((cnt >= MIN_SHARE * N).sum())


def spread_at(pos: np.ndarray) -> float:
    """pos [N, 2, 3] mm at one step -> mean pairwise distance, mean over arms."""
    return float(np.mean([pdist(pos[:, a]).mean() for a in range(2)]))


def run(name: str, F: i1lib.Frames, threads: int) -> dict:
    torch.set_num_threads(threads)
    e = i1lib.load_expert(name)
    H = e.H
    k = min(8, H)
    hs = min(8, H)
    rng = np.random.default_rng(i1lib.FRAME_SEED + H)
    noise = torch.from_numpy(rng.standard_normal((len(F.idx), N_SAMPLES, H, 14)).astype(np.float32))
    s = (F.state - e.state_mean) / e.state_std
    pos_exec = np.zeros((len(F.idx), N_SAMPLES, k, 2, 3), np.float32)
    t0 = time.time()
    B = 4
    with torch.no_grad():
        for b0 in range(0, len(F.idx), B):
            loc = np.arange(b0, min(len(F.idx), b0 + B))
            x = i1lib.sample(e, noise[loc], s[loc], F.kvs(loc), F.pmask[loc], F.lengths[loc])
            raw = i1lib.to_raw(e, x).numpy()  # [b, N, H, 14]
            for a, (p0, p1) in enumerate(i1lib.ARMS_POS):
                pos_exec[loc, :, :, a] = 1000 * raw[:, :, :k, p0:p1]
    secs = time.time() - t0
    rows = []
    for f in range(len(F.idx)):
        K, mg, ma = frame_modes(pos_exec[f])
        rows.append(dict(frame=int(F.idx[f]), task=i1lib.TASKS[F.task[f]], val=bool(F.is_val[f]), K_bic=K,
                         modes_gmm=mg, modes_agg=ma, spread=spread_at(pos_exec[f, :, hs - 1])))
    out = dict(generator=name, H=H, k=k, n_samples=N_SAMPLES, frames=len(F.idx), seconds=round(secs, 1), rows=rows)
    for split, sel in (("all", lambda r: True), ("val", lambda r: r["val"]), ("train", lambda r: not r["val"])):
        rr = [r for r in rows if sel(r)]
        out[f"modes_gmm_{split}"] = float(np.mean([r["modes_gmm"] for r in rr]))
        out[f"multimodal_frac_{split}"] = float(np.mean([r["modes_gmm"] >= 2 for r in rr]))
        out[f"modes_agg_{split}"] = float(np.mean([r["modes_agg"] for r in rr]))
        out[f"spread_{split}"] = float(np.mean([r["spread"] for r in rr]))
    np.savez_compressed(i1lib.OUT / "samples" / f"{i1lib.tag(name)}.npz", pos_exec=pos_exec.astype(np.float16),
                        idx=F.idx)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gens", default="", help="comma list of indices into i1lib.GENERATORS (default: all)")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    (i1lib.OUT / "samples").mkdir(parents=True, exist_ok=True)
    (i1lib.OUT / "modes").mkdir(parents=True, exist_ok=True)
    idx = i1lib.frame_subset(3, 3)
    np.save(i1lib.OUT / "frames_modes.npy", idx)
    F = i1lib.Frames(idx)
    gens = [i1lib.GENERATORS[int(i)] for i in a.gens.split(",")] if a.gens else i1lib.GENERATORS
    for name, group, samples in gens:
        dst = i1lib.OUT / "modes" / f"{i1lib.tag(name)}.json"
        if dst.exists():
            continue
        out = run(name, F, a.threads)
        out.update(group=group, samples=samples)
        dst.write_text(json.dumps(out, indent=1))
        print(f"{name}: modes {out['modes_gmm_all']:.2f} multimodal {out['multimodal_frac_all']:.2f} "
              f"agg {out['modes_agg_all']:.2f} spread {out['spread_val']:.1f} mm ({out['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
