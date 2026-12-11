"""E3 (the noise-to-action map): metrics, tables and figures from vla/noise_probe.py's outputs. CPU only.

    CUDA_VISIBLE_DEVICES= python3 -I reports/followups/e3/analyze_e3.py [--data ~/data/learnrl/reports/followups/e3]

Needs numpy, scipy, scikit-learn, matplotlib (any Python with them; the simulator and torch venvs lack the last two).
Reads <data>/states.json, <data>/probe/<ckpt>/*.npz, <data>/continue/<ckpt>/*.json, <data>/checks/*.json.
Writes the figures to <data>/fig_*.png and the small summaries next to this file (summary_*.csv, summary.json).

Definitions (one row per state x checkpoint; "noises" = the N random noises of the fixed set, the zero noise apart):
  spread@k       mean pairwise distance (mm) between the N commanded fingertip points after chunk step k, per hand,
                 averaged over the two hands (commanded = the chunk applied to the commanded flange pose; play.py)
  PR             participation ratio of the covariance of the commanded fingertip path (steps 1..H, both hands)
  modes          Gaussian-mixture components (1..5, full covariance) chosen by BIC on [step-8, step-H] fingertip points
  grip disagree  mean over steps 1..8 and the arms of 2 min(p, 1 - p), p = share of noises commanding "closed"
  switch / sd    share of noises whose chunk switches an arm's gripper command within 8 steps / sd of the switch step
  gain@k         a sub-goal flag newly set within the first k executed steps (the "successful transition"); k = 8
                 (one decision, b-i) and k = H (the whole chunk open loop, b-ii)
  base rate      share of the N noises with gain; best-of-N = any of them
  AUC            out-of-fold ROC AUC of gain@8 from the noise w (L2 logistic regression, C by inner CV; 15-NN) and
                 from the executed chunk (fingertip points and gripper commands of steps 1..8), per state with >= 5 of
                 each class, pooled within states (the AUC over pairs of noises of the same state)
  flip           sensitivity: the perturbed noise's gain@k differs from its base noise's
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = Path.home() / "data" / "learnrl" / "reports" / "followups" / "e3"
STAGES = ("start", "pregrasp", "prelift")
STAGE_LABEL = {"start": "start (t = 0)", "pregrasp": "pre-grasp", "prelift": "pre-lift"}
STAGE_COL = {"start": "#7f7f7f", "pregrasp": "#1f77b4", "prelift": "#d62728"}
CK_COL = ("#9ecae1", "#4292c6", "#08306b")
FS = 15
warnings.filterwarnings("ignore")


# ── loading ───────────────────────────────────────────────────────────────────────────────────────────────────────
def ck_label(meta: dict) -> str:
    s = meta.get("samples")
    return f"{s / 1e6:g}M" if s else meta.get("path", "?").rsplit("/", 1)[-1]


def load(data: Path):
    states = json.loads((data / "states.json").read_text())
    eps = {e["seed"]: e for e in states["episodes"]}
    probe = {}  # (ckpt_tag, seed, stage) -> npz dict
    ck_meta = {}
    for d in sorted((data / "probe").glob("*")):
        for f in sorted(d.glob("*.npz")):
            if f.stem.endswith("_extra"):
                continue
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            seed, stage = int(meta["seed"]), meta["stage"]
            probe[(d.name, seed, stage)] = {k: z[k] for k in z.files if k != "images"} | {"meta": meta,
                                                                                          "_file": f}
            ck_meta[d.name] = meta["ckpt_meta"]
    cont = {}
    for d in sorted((data / "continue").glob("*")) if (data / "continue").is_dir() else []:
        for f in sorted(d.glob("*.json")):
            seed, stage = f.stem.split("_s")[1].split("_", 1)
            cont[(d.name, int(seed), stage)] = json.loads(f.read_text())
    checks = {}
    for f in sorted((data / "checks").glob("*.json")) if (data / "checks").is_dir() else []:
        if not f.stem.endswith("_extra"):
            checks[int(f.stem.split("_s")[1])] = json.loads(f.read_text())
    ckpts = sorted(ck_meta, key=lambda c: ck_meta[c].get("samples") or 0)
    return eps, probe, cont, checks, ckpts, ck_meta


def recorded_grip_cmd(run_dir: Path, eps: dict) -> dict:
    """(seed, t) -> the recorded gripper command [2] in force before step t (open at t = 0)."""
    out = {}
    lines = [json.loads(x) for x in (run_dir / "episodes.jsonl").read_text().splitlines() if x.strip()]
    stores = {}
    for e in lines:
        if e["family"] != "LiftTray" or int(e["seed"]) not in eps:
            continue
        st = run_dir / "stores" / Path(e["store"]).name / "arrays"
        if st not in stores:
            if not (st / "actions.npy").is_file():
                return {}
            stores[st] = (np.load(st / "actions.npy"), np.load(st / "episode_index.npy"))
        A, idx = stores[st]
        a = A[idx == int(e["store_episode_index"])]
        for stage, t in eps[int(e["seed"])]["states"].items():
            out[(int(e["seed"]), t)] = (a[t - 1, 12:14] > 0.5) if t > 0 else np.zeros(2, bool)
    return out


# ── per state x checkpoint metrics ────────────────────────────────────────────────────────────────────────────────
def mean_pairwise(X: np.ndarray) -> float:
    from scipy.spatial.distance import pdist

    return float(pdist(X).mean())


def gained(flags: np.ndarray, k: int) -> np.ndarray:
    k = min(k, flags.shape[1] - 1)
    return (flags[:, k, :4] > flags[:, 0, :4]).any(-1)


def participation_ratio(X: np.ndarray) -> float:
    Xc = X - X.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(Xc, rowvar=False)), 0, None)
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-30))


def gmm_modes(X: np.ndarray, kmax: int = 5) -> int:
    from sklearn.mixture import GaussianMixture

    best, bk = np.inf, 1
    for k in range(1, kmax + 1):
        g = GaussianMixture(k, covariance_type="full", reg_covar=1e-1, n_init=2, random_state=0).fit(X)
        b = g.bic(X)
        if b < best:
            best, bk = b, k
    return bk


def first_gain(flags: np.ndarray) -> np.ndarray:
    """[K] executed steps until a sub-goal flag is newly set (1..S), or S + 1 if none within the chunk."""
    new = (flags[:, 1:, :4] > flags[:, :1, :4]).any(-1)  # [K, S]
    return np.where(new.any(1), new.argmax(1) + 1, flags.shape[1])


def outcomes(z: dict, prefix: str, k8: int) -> dict:
    flags = z[f"{prefix}_flags"]
    S = flags.shape[1] - 1
    code, end, obj = z[f"{prefix}_code"], z[f"{prefix}_end"], z[f"{prefix}_obj"]
    return {"gain8": gained(flags, k8), "gainS": gained(flags, S), "t_gain": first_gain(flags),
            "succ8": (code == 1) & (end <= k8), "succS": code == 1,
            "fail8": np.isin(code, (2, 3)) & (end <= k8), "failS": np.isin(code, (2, 3)),
            "dprog8": (flags[:, k8, :4].sum(-1).astype(float) - flags[:, 0, :4].sum(-1)) / 4,
            "dprogS": (flags[:, S, :4].sum(-1).astype(float) - flags[:, 0, :4].sum(-1)) / 4,
            "dz8_mm": (obj[:, k8, 2] - obj[:, 0, 2]) * 1000, "dzS_mm": (obj[:, S, 2] - obj[:, 0, 2]) * 1000,
            "dxyS_mm": np.linalg.norm(obj[:, S, :2] - obj[:, 0, :2], axis=-1) * 1000,
            "approach8_mm": (z[f"{prefix}_gap0"] - z[f"{prefix}_gap_dec"]).mean(-1) * 1000, "S": S}


def state_metrics(z: dict, n: int, k8: int, grip_now) -> dict:
    cmd = z["base_cmd_path"][:n].astype(np.float64)  # [n, H + 1, 2, 3]
    H = cmd.shape[1] - 1
    meas = z["base_tip_meas"][:n].astype(np.float64)
    S = meas.shape[1] - 1
    r = {"H": H}
    for k, tag in ((k8, "8"), (H, "H")):
        r[f"spread{tag}_mm"] = np.mean([mean_pairwise(cmd[:, k, a]) for a in range(2)]) * 1000
        km = min(k, S)
        r[f"spread{tag}_meas_mm"] = np.mean([mean_pairwise(meas[:, km, a]) for a in range(2)]) * 1000
    r["pr_path"] = participation_ratio(cmd[:, 1:].reshape(n, -1))
    r["modes"] = gmm_modes(np.concatenate([cmd[:, k8].reshape(n, -1), cmd[:, H].reshape(n, -1)], 1) * 1000)
    g = z["base_chunk"][:n, :, 12:14] > 0.5  # [n, H, 2]
    p = g[:, :k8].mean(0)
    r["grip_disagree8"] = float((2 * np.minimum(p, 1 - p)).mean())
    if grip_now is not None:
        sw = g != np.asarray(grip_now, bool)[None, None]
        first = np.where(sw.any(1), sw.argmax(1) + 1, -1)  # [n, 2] switch step (1-based), -1 none within H
        r["switch8"] = float((first[(first > 0)] <= k8).sum() / first.size)
        steps = first[first > 0]
        r["switch_sd"] = float(steps.std()) if len(steps) >= 5 else np.nan
    o = outcomes(z, "base", k8)
    for key in ("gain8", "gainS", "succ8", "succS", "fail8", "failS"):
        r[f"rate_{key}"] = float(o[key][:n].mean())
        r[f"any_{key}"] = bool(o[key][:n].any())
        r[f"zero_{key}"] = bool(o[key][n])
    tg = o["t_gain"][:n]
    r["t_gain_median"] = float(np.median(tg[tg <= o["S"]])) if (tg <= o["S"]).any() else np.nan
    r["t_gain_iqr"] = float(np.subtract(*np.percentile(tg[tg <= o["S"]], [75, 25]))) if (tg <= o["S"]).sum() > 3 else np.nan
    for key in ("dprog8", "dprogS", "dz8_mm", "dzS_mm", "dxyS_mm", "approach8_mm"):
        r[f"mean_{key}"] = float(np.mean(o[key][:n]))
        r[f"max_{key}"] = float(np.max(o[key][:n]))
        r[f"zero_{key}"] = float(o[key][n])
    return r


# ── predictability ────────────────────────────────────────────────────────────────────────────────────────────────
def oof_scores(X: np.ndarray, y: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    if kind == "knn":
        m = KNeighborsClassifier(n_neighbors=min(15, int(0.8 * len(y)) - 1))
    else:
        m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1.0], cv=4, scoring="roc_auc",
                                                                   max_iter=3000))
    return cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]


def transfer_auc(items: list, lab: str, min_class: int) -> list:
    """One L2 logistic model of the outcome on the noise, shared by all states of a stage, trained on the other states
    (leave one state out): does a single direction in noise space help everywhere? -> [(scores, labels)] per state."""
    from sklearn.linear_model import LogisticRegression

    out = []
    for k, it in enumerate(items):
        y = it[lab]
        if min(y.sum(), (~y).sum()) < min_class:
            continue
        tr = [x for j, x in enumerate(items) if j != k]
        if not tr:
            continue
        Xtr = np.concatenate([x["W"].reshape(len(x[lab]), -1) for x in tr])
        ytr = np.concatenate([x[lab] for x in tr])
        if ytr.all() or not ytr.any():
            continue
        m = LogisticRegression(C=1e-2, max_iter=3000).fit(Xtr, ytr)
        out.append((m.decision_function(it["W"].reshape(len(y), -1)), y))
    return out


def within_auc(groups: list) -> tuple:
    """groups: [(scores, labels)] per state -> (AUC over within-state pairs, mean per-state AUC, n states)."""
    from scipy.stats import rankdata

    num, den, per = 0.0, 0.0, []
    for s, y in groups:
        y = np.asarray(y, bool)
        n1, n0 = y.sum(), (~y).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(s)
        u = r[y].sum() - n1 * (n1 + 1) / 2
        num += u
        den += n1 * n0
        per.append(u / (n1 * n0))
    return (num / den if den else np.nan), (float(np.mean(per)) if per else np.nan), len(per)


def chunk_features(z: dict, n: int, k8: int) -> np.ndarray:
    cmd = z["base_cmd_path"][:n].astype(np.float64)
    rel = (cmd[:, 1:k8 + 1] - cmd[:, :1]).reshape(n, -1) * 1000
    grip = z["base_chunk"][:n, :k8, 12:14].reshape(n, -1)
    return np.concatenate([rel, grip], 1)


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--run", default=str(Path.home() / "data/learnrl/vla_eval/nano_12M_cos_eval40"))
    ap.add_argument("--min-class", type=int, default=5)
    ap.add_argument("--dirs", action="store_true", help="also fit + save the per-state success directions (dirs.npz)")
    a = ap.parse_args()
    data = Path(a.data).expanduser()
    eps, probe, cont, checks, ckpts, ck_meta = load(data)
    labels = {c: ck_label(ck_meta[c]) for c in ckpts}
    grip_now = recorded_grip_cmd(Path(a.run), eps)
    rows, auc_groups, sens_rows, interp_rows, cont_rows = [], defaultdict(list), [], [], []
    floor_rows = []
    noise_cache = {}
    transfer_data = defaultdict(list)
    dir_fit = {}
    for (c, seed, stage), z in sorted(probe.items()):
        meta = z["meta"]
        n, k8 = int(meta["n"]), int(meta["replan"])
        H = int(meta["ckpt_meta"]["horizon"])
        k8 = min(k8, H)
        if H not in noise_cache:
            import sys

            sys.path.insert(0, str(HERE.parents[2] / "vla"))
            noise_cache[H] = np.random.default_rng([int(meta["noise_seed"]), H, 0]).standard_normal(
                (n, H, 14)).astype(np.float32)
        W = noise_cache[H]
        t = int(z["state_t"])
        r = {"ckpt": c, "ckpt_label": labels[c], "seed": seed, "stage": stage, "t": t,
             "episode_success": eps[seed]["success"], "termination": eps[seed]["termination"]}
        r |= state_metrics(z, n, k8, grip_now.get((seed, t)))
        chk = meta["check"]
        r["replay_exact"] = bool(chk["replay"]["exact"])
        r["branch_exact"] = bool(chk["branch"]["exact"])
        o = outcomes(z, "base", k8)
        if stage in ("pregrasp", "prelift"):
            for lab in ("gain8", "gainS"):
                y = o[lab][:n]
                if min(y.sum(), (~y).sum()) >= a.min_class:
                    dir_fit[f"{c}|{seed}|{stage}"] = (W, y, lab)
                    break
        transfer_data[(c, stage)].append({lab: o[lab][:n] for lab in ("gain8", "gainS")} | {"W": W, "seed": seed})
        # predictability of gain@8 / gain@H from the noise and from the chunk
        for lab in ("gain8", "gainS"):
            y = o[lab][:n]
            if min(y.sum(), (~y).sum()) >= a.min_class:
                Xw = W.reshape(n, -1)
                for kind, X in (("noise_lr", Xw), ("noise_knn", Xw), ("chunk_lr", chunk_features(z, n, k8))):
                    s = oof_scores(X, y, "knn" if kind.endswith("knn") else "lr", seed=seed % 1000)
                    auc_groups[(c, stage, lab, kind)].append((s, y))
        # sensitivity
        if "sens_flags" in z:
            B, D, E_ = int(meta["sens_bases"]), int(meta["sens_dirs"]), meta["eps"]
            so = outcomes(z, "sens", k8)
            sc = z["sens_cmd_path"].astype(np.float64).reshape(B, len(E_), D, H + 1, 2, 3)
            bc = z["base_cmd_path"][:B].astype(np.float64)
            for ei, eps_v in enumerate(E_):
                d8 = np.linalg.norm(sc[:, ei, :, k8] - bc[:, None, k8], axis=-1).mean(-1) * 1000  # [B, D]
                dH = np.linalg.norm(sc[:, ei, :, H] - bc[:, None, H], axis=-1).mean(-1) * 1000
                sr = {"ckpt": c, "ckpt_label": labels[c], "seed": seed, "stage": stage, "eps": eps_v,
                      "dchunk8_med_mm": float(np.median(d8)), "dchunkH_med_mm": float(np.median(dH)),
                      "dchunk8_mean_mm": float(d8.mean()), "dchunkH_mean_mm": float(dH.mean())}
                tb = o["t_gain"][:B][:, None]
                tp = so["t_gain"].reshape(B, len(E_), D)[:, ei]
                both = (tb <= o["S"]) & (tp <= o["S"])
                sr["dt_gain_mean"] = float(np.abs(tp - tb)[both].mean()) if both.any() else np.nan
                sr["dt_gain_ge2"] = float((np.abs(tp - tb)[both] >= 2).mean()) if both.any() else np.nan
                for lab in ("gain8", "gainS"):
                    base = o[lab][:B][:, None]
                    pert = so[lab].reshape(B, len(E_), D)[:, ei]
                    flip = pert != base
                    sr[f"flip_{lab}"] = float(flip.mean())
                    sr[f"up_{lab}"] = float(flip[~base[:, 0]].mean()) if (~base).any() else np.nan  # fail -> success
                    sr[f"down_{lab}"] = float(flip[base[:, 0]].mean()) if base.any() else np.nan  # success -> fail
                    sr[f"base_rate_{lab}"] = float(o[lab][:n].mean())
                sens_rows.append(sr)
        # interpolation
        if "interp_flags" in z:
            pairs, al = z["interp_pairs"], z["interp_alpha"]
            Ls = int(z["interp_label_steps"])
            P, Q = len(pairs), len(al)
            fl = z["interp_flags"].reshape(P, Q, *z["interp_flags"].shape[1:])
            ch = z["interp_chunk"].reshape(P, Q, H, 14)
            cp = z["interp_cmd_path"].astype(np.float64).reshape(P, Q, H + 1, 2, 3)
            # numerical floor: the endpoints re-decode the same noises as base rows pp / qq in a different batch, so
            # their chunks differ only by float rounding (~1e-7); how far apart do the executions end up?
            tm = z["interp_tip_meas"].reshape(P, Q, *z["interp_tip_meas"].shape[1:])
            for pi, (pp, qq) in enumerate(pairs):
                for ai, bi in ((0, qq), (Q - 1, pp)):
                    da = float(np.abs(z["interp_chunk_env"].reshape(P, Q, H, 14)[pi, ai] - z["base_chunk_env"][bi]).max())
                    dt = np.linalg.norm(tm[pi, ai] - z["base_tip_meas"][bi], axis=-1).max(-1) * 1000  # [S + 1]
                    floor_rows.append({"ckpt": c, "ckpt_label": labels[c], "seed": seed, "stage": stage,
                                       "action_maxdiff": da, "tip_dev8_mm": float(dt[min(k8, len(dt) - 1)]),
                                       "tip_devS_mm": float(dt[-1]),
                                       "flip_gain8": bool(gained(fl[pi][ai:ai + 1], k8)[0] != o["gain8"][bi]),
                                       "flip_gainS": bool(gained(fl[pi][ai:ai + 1], fl.shape[2] - 1)[0] != o["gainS"][bi]),
                                       "flags_differ": bool((fl[pi, ai] != z["base_flags"][bi]).any())})
            for pi, (pp, qq) in enumerate(pairs):
                lab = gained(fl[pi], Ls)
                det = float(max(np.abs(ch[pi, 0] - z["base_chunk"][qq]).max(), np.abs(ch[pi, -1] - z["base_chunk"][pp]).max()))
                step = np.linalg.norm(np.diff(cp[pi, :, k8], axis=0), axis=-1).mean(-1) * 1000
                interp_rows.append({"ckpt": c, "ckpt_label": labels[c], "seed": seed, "stage": stage, "pair": pi,
                                    "pos": int(pp), "neg": int(qq), "label_steps": Ls,
                                    "labels": "".join("1" if x else "0" for x in lab),
                                    "switches": int((np.diff(lab.astype(int)) != 0).sum()),
                                    "endpoint_chunk_maxdiff": det, "max_step_mm": float(step.max()),
                                    "median_step_mm": float(np.median(step))})
        # continuation
        cd = cont.get((c, seed, stage))
        if cd:
            per = defaultdict(list)
            for k, v in cd.items():
                if v.get("success") is None:
                    continue
                i, j = (int(x) for x in k.split("_"))
                per[i].append((bool(v["success"]), float(v["progress"])))
            for i, vals in sorted(per.items()):
                cont_rows.append({"ckpt": c, "ckpt_label": labels[c], "seed": seed, "stage": stage, "noise": i,
                                  "n": len(vals), "p_success": float(np.mean([s for s, _ in vals])),
                                  "progress": float(np.mean([p for _, p in vals])),
                                  "first_gain8": bool(o["gain8"][i]), "first_gainS": bool(o["gainS"][i]),
                                  "episode_success": eps[seed]["success"]})
        rows.append(r)

    HERE.mkdir(parents=True, exist_ok=True)
    write_csv(HERE / "summary_states.csv", rows)
    write_csv(HERE / "summary_sensitivity.csv", sens_rows)
    write_csv(HERE / "summary_interp.csv", interp_rows)
    write_csv(HERE / "summary_continuation.csv", cont_rows)
    write_csv(HERE / "summary_numerical_floor.csv", floor_rows)
    for (c, stage), items in sorted(transfer_data.items()):
        for lab in ("gain8", "gainS"):
            groups = transfer_auc(items, lab, a.min_class)
            if groups:
                auc_groups[(c, stage, lab, "noise_lr_transfer")] = groups
    auc_rows = []
    for (c, stage, lab, kind), groups in sorted(auc_groups.items()):
        pooled, mean_per, ns = within_auc(groups)
        auc_rows.append({"ckpt": c, "ckpt_label": labels[c], "stage": stage, "label": lab, "model": kind,
                         "auc_within": pooled, "auc_mean_per_state": mean_per, "states": ns})
    write_csv(HERE / "summary_auc.csv", auc_rows)
    table = stage_table(rows, sens_rows, interp_rows, cont_rows, auc_rows, ckpts, labels)
    write_csv(HERE / "summary_stage_ckpt.csv", table)
    floor = {"pairs": len(floor_rows)}
    if floor_rows:
        floor |= {"action_maxdiff": max(r["action_maxdiff"] for r in floor_rows),
                  "tip_dev8_mm_median": float(np.median([r["tip_dev8_mm"] for r in floor_rows])),
                  "tip_devS_mm_median": float(np.median([r["tip_devS_mm"] for r in floor_rows])),
                  "tip_devS_mm_max": float(np.max([r["tip_devS_mm"] for r in floor_rows])),
                  "flip_gain8": float(np.mean([r["flip_gain8"] for r in floor_rows])),
                  "flip_gainS": float(np.mean([r["flip_gainS"] for r in floor_rows])),
                  "flags_differ": float(np.mean([r["flags_differ"] for r in floor_rows]))}
    summary = {"checks": checks_summary(checks, rows), "numerical_floor": floor, "table": table, "ckpt_labels": labels,
               "n_states": len({(r["seed"], r["stage"]) for r in rows})}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print_table(table, summary["checks"])
    print("numerical floor (same noise, chunk differs by float rounding only):", floor)
    if a.dirs:
        save_directions(dir_fit, data / "dirs.npz")
    extra_rows = extras(data, probe, labels, eps)
    if extra_rows:
        write_csv(HERE / "summary_extra.csv", extra_rows)
        summary["extra"] = extra_table(extra_rows, ckpts, labels)
        (HERE / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
        for r in summary["extra"]:
            print("extra:", r)
    figures(data, rows, sens_rows, interp_rows, cont_rows, auc_rows, probe, ckpts, labels, eps)


def save_directions(dir_fit: dict, path: Path):
    """Per state x checkpoint with both outcomes present: the L2 logistic weight vector of outcome ~ noise, fitted on
    all N noises (C by CV), as a unit vector in noise space -> the probe's "dir" set moves fresh noises along it."""
    from sklearn.linear_model import LogisticRegressionCV

    out, labs = {}, {}
    for k, (W, y, lab) in sorted(dir_fit.items()):
        m = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1.0], cv=4, scoring="roc_auc", max_iter=3000).fit(
            W.reshape(len(y), -1), y)
        u = m.coef_[0] / np.linalg.norm(m.coef_[0])
        out[k] = u.reshape(W.shape[1:]).astype(np.float32)
        labs[k] = lab
    np.savez(path, **out)
    (path.with_suffix(".json")).write_text(json.dumps(labs, indent=1))
    print(f"wrote {len(out)} directions -> {path}")


def extras(data: Path, probe: dict, labels: dict, eps: dict) -> list:
    """The add-on pass (<state>_extra.npz): 'dir' = fresh noises shifted along the fitted direction by delta (RMS per
    coordinate); 'scale' = s * w for the first noises of the set (paired with their base rows)."""
    rows = []
    dlabs = json.loads((data / "dirs.json").read_text()) if (data / "dirs.json").is_file() else {}
    for d in sorted((data / "probe").glob("*")):
        for f in sorted(d.glob("*_extra.npz")):
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            seed, stage, c = int(meta["seed"]), meta["stage"], d.name
            k8 = int(meta["replan"])
            base = probe.get((c, seed, stage))
            if "dir_flags" in z.files:
                deltas = [float(x) for x in str(meta.get("dir_deltas", "0,0.25,0.5,1.0")).split(",")]
                lab = dlabs.get(f"{c}|{seed}|{stage}", "gain8")
                o = outcomes(z, "dir", k8)
                y = o[lab].reshape(len(deltas), -1)
                for di, dv in enumerate(deltas):
                    rows.append({"kind": "dir", "ckpt": c, "ckpt_label": labels.get(c, c), "seed": seed,
                                 "stage": stage, "label": lab, "x": dv, "rate": float(y[di].mean()),
                                 "rate_gain8": float(o["gain8"].reshape(len(deltas), -1)[di].mean()),
                                 "rate_gainS": float(o["gainS"].reshape(len(deltas), -1)[di].mean())})
            if "scale_flags" in z.files and base is not None:
                scales = [float(x) for x in str(meta.get("scales", "0.5")).split(",")]
                m = int(meta.get("scale_n", 32))
                o = outcomes(z, "scale", k8)
                ob = outcomes(base, "base", k8)
                for lab in ("gain8", "gainS"):
                    y = o[lab].reshape(m, len(scales))
                    rows.append({"kind": "scale", "ckpt": c, "ckpt_label": labels.get(c, c), "seed": seed,
                                 "stage": stage, "label": lab, "x": 1.0, "rate": float(ob[lab][:m].mean())})
                    for si, sv in enumerate(scales):
                        rows.append({"kind": "scale", "ckpt": c, "ckpt_label": labels.get(c, c), "seed": seed,
                                     "stage": stage, "label": lab, "x": sv, "rate": float(y[:, si].mean())})
                rows.append({"kind": "scale", "ckpt": c, "ckpt_label": labels.get(c, c), "seed": seed,
                             "stage": stage, "label": "gain8", "x": 0.0, "rate": float(ob["gain8"][-1])})
    return rows


def extra_table(rows: list, ckpts: list, labels: dict) -> list:
    out = []
    for kind in ("dir", "scale"):
        for stage in ("pregrasp", "prelift"):
            for c in ckpts:
                R = [r for r in rows if r["kind"] == kind and r["stage"] == stage and r["ckpt"] == c
                     and (kind == "dir" or r["label"] == "gain8")]
                if not R:
                    continue
                xs = sorted({r["x"] for r in R})
                out.append({"kind": kind, "stage": stage, "ckpt": labels[c], "states": len({r["seed"] for r in R}),
                            **{f"rate@{x:g}": float(np.mean([r["rate"] for r in R if r["x"] == x])) for x in xs}})
    return out


def write_csv(path: Path, rows: list):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})


def checks_summary(checks: dict, rows: list) -> dict:
    ep = [v.get("episode", {}) for v in checks.values()]
    return {"episodes_checked": len(ep), "episodes_exact": int(sum(bool(e.get("exact")) for e in ep)),
            "max_hand_dev_mm": max([e.get("max_hand_dev_mm", 0) for e in ep] or [0]),
            "flag_mismatch_steps": int(sum(e.get("flag_mismatch_steps", 0) for e in ep)),
            "outcome_same": int(sum(bool(e.get("outcome_same")) for e in ep)),
            "states_replay_exact": int(sum(r["replay_exact"] for r in rows)),
            "states_branch_exact": int(sum(r["branch_exact"] for r in rows)), "state_rows": len(rows)}


def stage_table(rows, sens_rows, interp_rows, cont_rows, auc_rows, ckpts, labels) -> list:
    out = []
    for stage in STAGES:
        for c in ckpts:
            R = [r for r in rows if r["stage"] == stage and r["ckpt"] == c]
            if not R:
                continue
            t = {"stage": stage, "ckpt": labels[c], "states": len(R)}
            for k in ("spread8_mm", "spreadH_mm", "spread8_meas_mm", "spreadH_meas_mm", "pr_path", "modes",
                      "grip_disagree8", "switch8", "switch_sd", "t_gain_median", "t_gain_iqr"):
                v = [r.get(k, np.nan) for r in R]
                t[k] = float(np.nanmean(v))
            for k in ("gain8", "gainS", "succ8", "succS", "fail8"):
                v = np.array([r[f"rate_{k}"] for r in R])
                t[f"base_{k}"] = float(v.mean())
                t[f"base_{k}_min"], t[f"base_{k}_max"] = float(v.min()), float(v.max())
                t[f"bestN_{k}"] = float(np.mean([r[f"any_{k}"] for r in R]))
                t[f"mixed_{k}"] = int(sum(0 < r[f"rate_{k}"] < 1 for r in R))
                t[f"zero_{k}"] = float(np.mean([r[f"zero_{k}"] for r in R]))
            t["mean_approach8_mm"] = float(np.mean([r["mean_approach8_mm"] for r in R]))
            for grp, ok in (("succ_eps", True), ("fail_eps", False)):  # states of recorded successes / failures
                G = [r for r in R if r["episode_success"] == ok]
                for k in ("gain8", "gainS"):
                    t[f"base_{k}_{grp}"] = float(np.mean([r[f"rate_{k}"] for r in G])) if G else np.nan
                    t[f"bestN_{k}_{grp}"] = f"{sum(r[f'any_{k}'] for r in G)}/{len(G)}"
            C = [r for r in cont_rows if r["stage"] == stage and r["ckpt"] == c]
            if C:
                p = np.array([r["p_success"] for r in C])
                t["cont_noises"] = len(C)
                t["cont_success_mean"] = float(p.mean())
                by_state = defaultdict(list)
                for r in C:
                    by_state[r["seed"]].append(r["p_success"])
                sm = np.array([np.mean(v) for v in by_state.values()])
                t["cont_state_min"], t["cont_state_max"] = float(sm.min()), float(sm.max())
                # states where the first noise matters: some noises succeed and some fail
                t["cont_states_mixed"] = int(sum(0 < np.mean(v) < 1 for v in by_state.values()))
                g = np.array([r["first_gain8"] for r in C])
                t["cont_success_if_gain8"] = float(p[g].mean()) if g.any() else np.nan
                t["cont_success_if_not_gain8"] = float(p[~g].mean()) if (~g).any() else np.nan
                t["cont_n_gain8"] = int(g.sum())
            for model in ("noise_lr", "noise_knn", "chunk_lr", "noise_lr_transfer"):
                A = [r for r in auc_rows if r["stage"] == stage and r["ckpt"] == c and r["label"] == "gain8"
                     and r["model"] == model]
                t[f"auc8_{model}"] = A[0]["auc_within"] if A else np.nan
                t["auc8_states"] = A[0]["states"] if A else 0
                A = [r for r in auc_rows if r["stage"] == stage and r["ckpt"] == c and r["label"] == "gainS"
                     and r["model"] == model]
                t[f"aucS_{model}"] = A[0]["auc_within"] if A else np.nan
                t["aucS_states"] = A[0]["states"] if A else 0
            S = [r for r in sens_rows if r["stage"] == stage and r["ckpt"] == c]
            if S:
                for e in sorted({r["eps"] for r in S}):
                    Se = [r for r in S if r["eps"] == e]
                    t[f"flip8@{e:g}"] = float(np.mean([r["flip_gain8"] for r in Se]))
                    t[f"flipS@{e:g}"] = float(np.mean([r["flip_gainS"] for r in Se]))
                    t[f"dchunk8@{e:g}"] = float(np.mean([r["dchunk8_med_mm"] for r in Se]))
                    t[f"dchunkH@{e:g}"] = float(np.mean([r["dchunkH_med_mm"] for r in Se]))
                    t[f"up8@{e:g}"] = float(np.nanmean([r["up_gain8"] for r in Se]))
                    t[f"down8@{e:g}"] = float(np.nanmean([r["down_gain8"] for r in Se]))
                    t[f"upS@{e:g}"] = float(np.nanmean([r["up_gainS"] for r in Se]))
                    t[f"dt_gain@{e:g}"] = float(np.nanmean([r["dt_gain_mean"] for r in Se]))
                eps_sorted = sorted({r["eps"] for r in S})
                t["eps_flip8_5pct"] = next((e for e in eps_sorted if t[f"flip8@{e:g}"] >= 0.05), np.nan)
                t["eps_flipS_5pct"] = next((e for e in eps_sorted if t[f"flipS@{e:g}"] >= 0.05), np.nan)
                rates = np.array([r["rate_gain8"] for r in R])
                t["flip8_independent"] = float(np.mean(2 * rates * (1 - rates)))
            I = [r for r in interp_rows if r["stage"] == stage and r["ckpt"] == c]
            if I:
                sw = np.array([r["switches"] for r in I])
                t["interp_pairs"] = len(I)
                t["interp_switch_once"] = float((sw == 1).mean())
                t["interp_switch_mean"] = float(sw.mean())
                t["interp_endpoint_maxdiff"] = float(max(r["endpoint_chunk_maxdiff"] for r in I))
            out.append(t)
    return out


def print_table(table: list, checks: dict):
    print("checks:", checks)
    cols = ("stage", "ckpt", "states", "spread8_mm", "spreadH_mm", "pr_path", "modes", "grip_disagree8",
            "base_gain8", "bestN_gain8", "base_gainS", "bestN_gainS", "cont_success_mean", "cont_success_if_gain8",
            "cont_success_if_not_gain8", "auc8_noise_lr", "auc8_noise_knn", "auc8_chunk_lr", "eps_flip8_5pct",
            "interp_switch_mean")
    print(" | ".join(cols))
    for t in table:
        print(" | ".join(f"{t.get(c, np.nan):.3g}" if isinstance(t.get(c), float) else str(t.get(c, "-"))
                         for c in cols))


# ── figures ───────────────────────────────────────────────────────────────────────────────────────────────────────
def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 1, "axes.labelsize": FS, "xtick.labelsize": FS - 1,
                         "ytick.labelsize": FS - 1, "legend.fontsize": FS - 1, "figure.titlesize": FS + 2,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(fig, data: Path, name: str):
    fig.savefig(data / name, dpi=130)
    import matplotlib.pyplot as plt

    plt.close(fig)
    print("wrote", data / name)


def figures(data, rows, sens_rows, interp_rows, cont_rows, auc_rows, probe, ckpts, labels, eps):
    plt = setup_mpl()
    ck_x = np.arange(len(ckpts))
    ck_names = [f"{labels[c]}" for c in ckpts]
    xlabel = "checkpoint (training samples, one run: nano_12M_cos)"

    # 1. paths at a pre-grasp state, coloured by outcome, three checkpoints side by side
    cand = [r for r in rows if r["stage"] == "pregrasp" and r["ckpt"] == ckpts[-1]]
    if cand:
        pick = min(cand, key=lambda r: abs(r["rate_gain8"] - 0.5))
        seed = pick["seed"]
        fig, axs = plt.subplots(1, len(ckpts), figsize=(13, 5.5), sharex=True, sharey=True)
        for ax, c in zip(np.atleast_1d(axs), ckpts):
            z = probe.get((c, seed, "pregrasp"))
            if z is None:
                continue
            n = int(z["meta"]["n"])
            k8 = int(z["meta"]["replan"])
            P = z["base_cmd_path"][:n]
            ok = gained(z["base_flags"], k8)[:n]
            for arm in range(2):
                for i in np.argsort(ok):  # successes drawn last
                    ax.plot(P[i, :, arm, 1], P[i, :, arm, 0], lw=0.6, alpha=0.35 if ok[i] else 0.25,
                            color="#2ca02c" if ok[i] else "#7f7f7f")
                ax.plot(P[i, :1, arm, 1], P[i, :1, arm, 0], "ko", ms=6)
            ob = z["state_obj"]
            ax.plot(ob[1], ob[0], marker="s", color="#8c564b", ms=12, ls="")
            ax.set_title(f"{labels[c]}: {ok.mean():.0%} grasp in 8 steps")
            ax.set_xlabel("y (m, world)")
        np.atleast_1d(axs)[0].set_ylabel("x (m, world)")
        ax0 = np.atleast_1d(axs)[0]
        ax0.text(0.02, 0.02, "green: chunk's first 8 steps reach a grasp flag\ngrey: they do not\n"
                 "black dot: fingertips now; brown square: tray centre", transform=ax0.transAxes, fontsize=FS - 3,
                 va="bottom")
        fig.suptitle(f"Pre-grasp state (LiftTray eval episode {seed - 200000}, step {pick['t']}): the 256 noises' "
                     f"commanded fingertip paths,\n30 steps, top view; the later checkpoints fan out less",
                     y=0.995, fontsize=FS)
        fig.tight_layout()
        save(fig, data, "fig_paths_pregrasp_topview.png")

    # 1a. the same pre-grasp state: where one decision (8 steps) puts each fingertip, side view, by outcome
    if cand:
        fig, axs = plt.subplots(1, len(ckpts), figsize=(13, 5.5), sharex=True, sharey=True)
        for ax, c in zip(np.atleast_1d(axs), ckpts):
            z = probe.get((c, seed, "pregrasp"))
            if z is None:
                continue
            n, k8 = int(z["meta"]["n"]), int(z["meta"]["replan"])
            P = z["base_cmd_path"][:n].astype(np.float64)
            ok = gained(z["base_flags"], k8)[:n]
            for arm, mk in ((0, "o"), (1, "^")):
                d = (P[:, k8, arm] - P[:, 0, arm]) * 1000  # mm from the fingertip now
                for sel, col in ((~ok, "#7f7f7f"), (ok, "#2ca02c")):
                    ax.scatter(d[sel, 0], d[sel, 2], s=14, marker=mk, color=col, alpha=0.6, lw=0)
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(0, color="k", lw=0.5)
            ax.set_title(f"{labels[c]}: {ok.mean():.0%} grasp")
            ax.set_xlabel("forward x after 8 steps (mm)")
        np.atleast_1d(axs)[0].set_ylabel("height z after 8 steps (mm)")
        np.atleast_1d(axs)[0].text(0.02, 0.98, "o left hand, ^ right hand\ngreen: grasp flag within 8 steps",
                                   transform=np.atleast_1d(axs)[0].transAxes, va="top", fontsize=FS - 3)
        fig.suptitle(f"Pre-grasp, eval episode {seed - 200000} (t = {pick['t']}): fingertip displacement after one "
                     f"decision, 256 noises (side view)", y=0.99)
        fig.tight_layout()
        save(fig, data, "fig_pregrasp_step8_sideview.png")

    # 1b. pre-lift: tray-height outcome over the chunk, three checkpoints
    cand = [r for r in rows if r["stage"] == "prelift" and r["ckpt"] == ckpts[-1] and 0 < r["rate_gain8"] < 1]
    if not cand:
        cand = [r for r in rows if r["stage"] == "prelift" and r["ckpt"] == ckpts[-1]]
    if cand:
        pick = min(cand, key=lambda r: abs(r["rate_gainS"] - 0.5))
        seed = pick["seed"]
        fig, axs = plt.subplots(1, len(ckpts), figsize=(13, 5.5), sharex=True, sharey=True)
        for ax, c in zip(np.atleast_1d(axs), ckpts):
            z = probe.get((c, seed, "prelift"))
            if z is None:
                continue
            n = int(z["meta"]["n"])
            S = z["base_flags"].shape[1] - 1
            ob = z["base_obj"][:n]
            okS = gained(z["base_flags"], S)[:n]
            for i in np.argsort(okS):
                ax.plot(np.arange(S + 1), (ob[i, :, 2] - ob[i, 0, 2]) * 1000, lw=0.7,
                        color="#d62728" if okS[i] else "#7f7f7f", alpha=0.4)
            ax.axhline(50 - 0, color="k", ls=":", lw=1)
            ax.axvline(int(z["meta"]["replan"]), color="k", ls="--", lw=1)
            ax.set_title(f"{labels[c]}: {okS.mean():.0%} reach the next flag")
            ax.set_xlabel("steps executed open loop")
        np.atleast_1d(axs)[0].set_ylabel("tray height change (mm)")
        fig.suptitle(f"Pre-lift, eval episode {seed - 200000} (t = {pick['t']}): tray height under each of the 256 "
                     f"noises' chunks (red = next sub-goal reached)", y=0.99)
        fig.tight_layout()
        save(fig, data, "fig_prelift_tray_height.png")

    # 2. spread vs checkpoint per stage
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)
    for ax, key, ttl in ((axs[0], "spread8_mm", "after 8 steps (one decision)"),
                         (axs[1], "spreadH_mm", "after 30 steps (the whole chunk)")):
        for stage in STAGES:
            v = [[r[key] for r in rows if r["stage"] == stage and r["ckpt"] == c] for c in ckpts]
            if not any(v):
                continue
            m = [np.mean(x) if x else np.nan for x in v]
            lo = [np.min(x) if x else np.nan for x in v]
            hi = [np.max(x) if x else np.nan for x in v]
            ax.plot(ck_x, m, "o-", color=STAGE_COL[stage], lw=2.5, ms=8)
            ax.fill_between(ck_x, lo, hi, color=STAGE_COL[stage], alpha=0.12)
            ax.text(ck_x[-1] + 0.08, m[-1], STAGE_LABEL[stage], color=STAGE_COL[stage], va="center", fontsize=FS - 1)
        ax.set_xticks(ck_x, ck_names)
        ax.set_xlim(-0.2, len(ckpts) - 0.2)
        ax.set_title(ttl)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mean pairwise fingertip distance (mm)")
    fig.suptitle("Spread of the 256 noises' commanded fingertip positions: lines = mean over 12 states, band = "
                 "range", y=0.99)
    fig.tight_layout()
    save(fig, data, "fig_spread_vs_ckpt.png")

    # 3. base rate per state and best-of-N vs checkpoint, pre-grasp and pre-lift
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, stage in zip(axs, ("pregrasp", "prelift")):
        seeds = sorted({r["seed"] for r in rows if r["stage"] == stage})
        for sd in seeds:
            v = [next((r["rate_gain8"] for r in rows if r["stage"] == stage and r["ckpt"] == c and r["seed"] == sd),
                      np.nan) for c in ckpts]
            ok = eps[sd]["success"]
            ax.plot(ck_x, v, "-", color="#2ca02c" if ok else "#d62728", lw=1.2, alpha=0.55)
        m = [np.mean([r["rate_gain8"] for r in rows if r["stage"] == stage and r["ckpt"] == c] or [np.nan])
             for c in ckpts]
        mS = [np.mean([r["rate_gainS"] for r in rows if r["stage"] == stage and r["ckpt"] == c] or [np.nan])
              for c in ckpts]
        ax.plot(ck_x, m, "o-", color="k", lw=3, ms=9)
        ax.plot(ck_x, mS, "s--", color="k", lw=1.5, ms=6, alpha=0.7)
        ax.text(ck_x[-1] + 0.06, m[-1], "mean,\n8 steps", va="center", fontsize=FS - 3)
        ax.text(ck_x[-1] + 0.06, mS[-1], "mean, 30 steps", va="bottom", fontsize=FS - 3, alpha=0.8)
        for xi, c in enumerate(ckpts):
            R = [r for r in rows if r["stage"] == stage and r["ckpt"] == c]
            if R:
                ax.text(xi, -0.12, f"any: {sum(r['any_gain8'] for r in R)}/{len(R)}", ha="center",
                        fontsize=FS - 3)
        ax.set_xticks(ck_x, ck_names)
        ax.set_xlim(-0.3, len(ckpts) - 0.1)
        ax.set_ylim(-0.17, 1.05)
        ax.set_title(f"{STAGE_LABEL[stage]} ({len(seeds)} states)")
        ax.set_xlabel(xlabel, fontsize=FS - 2)
    axs[0].set_ylabel("share of 256 noises reaching the next sub-goal")
    axs[0].plot([], [], color="#2ca02c", label="state from a recorded success")
    axs[0].plot([], [], color="#d62728", label="state from a recorded failure")
    axs[0].legend(frameon=False, fontsize=FS - 4, loc="upper left")
    fig.suptitle("Share of noises whose chunk reaches the next sub-goal within one decision (8 steps), per state;\n"
                 "'any' = states where at least one of the 256 noises does", y=0.995, fontsize=FS)
    fig.tight_layout()
    save(fig, data, "fig_success_bestofn_vs_ckpt.png")

    # 4. sensitivity curves
    if sens_rows:
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
        eps_v = sorted({r["eps"] for r in sens_rows})
        for stage, ls in (("pregrasp", "-"), ("prelift", "--")):
            for ci, c in enumerate(ckpts):
                S = [r for r in sens_rows if r["stage"] == stage and r["ckpt"] == c]
                if not S:
                    continue
                d = [np.mean([r["dchunk8_med_mm"] for r in S if r["eps"] == e]) for e in eps_v]
                f = [np.mean([r["flip_gain8"] for r in S if r["eps"] == e]) for e in eps_v]
                axs[0].plot(eps_v, d, ls, marker="o", color=CK_COL[ci % 3], lw=2)
                axs[1].plot(eps_v, f, ls, marker="o", color=CK_COL[ci % 3], lw=2)
            ind = np.mean([2 * r["rate_gain8"] * (1 - r["rate_gain8"]) for r in rows if r["stage"] == stage])
            axs[1].axhline(ind, color=STAGE_COL[stage], ls=":", lw=1.5)
            axs[1].text(eps_v[0], ind, f"independent noises, {STAGE_LABEL[stage]}", color=STAGE_COL[stage],
                        fontsize=FS - 4, va="bottom")
        for ax in axs:
            ax.set_xscale("log")
            ax.set_xlabel("eps = |w' - w| / |w|  (random direction)")
        axs[0].set_yscale("log")
        axs[0].set_ylabel("chunk change at step 8 (mm, median)")
        axs[1].set_ylabel("share whose outcome flips")
        axs[0].set_title("chunk change")
        axs[1].set_title("outcome flips (one decision)")
        for ci, c in enumerate(ckpts):
            axs[0].plot([], [], color=CK_COL[ci % 3], lw=2, label=labels[c])
        axs[0].plot([], [], "k-", label="pre-grasp")
        axs[0].plot([], [], "k--", label="pre-lift")
        axs[0].legend(frameon=False, fontsize=FS - 3)
        fig.suptitle("Sensitivity: the chunk moves smoothly with the noise, and outcomes flip only for "
                     "perturbations of size ~eps", y=0.99)
        fig.tight_layout()
        save(fig, data, "fig_sensitivity.png")

    # 5. AUC per stage and checkpoint
    if auc_rows:
        fig, ax = plt.subplots(figsize=(13, 5.5))
        models = (("noise_lr", "noise w, logistic"), ("noise_knn", "noise w, 15-NN"),
                  ("chunk_lr", "executed chunk, logistic"))
        groups = [(s, c) for s in ("pregrasp", "prelift", "start") for c in ckpts]
        xs = np.arange(len(groups))
        for mi, (m, ml) in enumerate(models):
            vals = []
            for s, c in groups:
                A = [r for r in auc_rows if r["stage"] == s and r["ckpt"] == c and r["label"] == "gain8"
                     and r["model"] == m]
                vals.append(A[0]["auc_within"] if A else np.nan)
            ax.bar(xs + (mi - 1) * 0.27, vals, 0.27, label=ml, color=("#6baed6", "#c6dbef", "#fd8d3c")[mi])
        for gi, (s, c) in enumerate(groups):
            A = [r for r in auc_rows if r["stage"] == s and r["ckpt"] == c and r["label"] == "gain8"
                 and r["model"] == "noise_lr"]
            ax.text(gi, 0.02, f"{A[0]['states'] if A else 0} st.", ha="center", fontsize=FS - 4)
        ax.axhline(0.5, color="k", ls=":", lw=1)
        ax.set_xticks(xs, [f"{STAGE_LABEL[s]}\n{labels[c]}" for s, c in groups], fontsize=FS - 3)
        ax.set_ylim(0, 1)
        ax.set_ylabel("out-of-fold AUC within states")
        ax.legend(frameon=False, loc="upper right", fontsize=FS - 3)
        fig.suptitle("Is reaching the sub-goal in one decision predictable? From the chunk: yes; from the noise: "
                     "much less", y=0.99)
        fig.tight_layout()
        save(fig, data, "fig_auc.png")

    # 6. continuation
    if cont_rows:
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
        for ax, stage in zip(axs, ("pregrasp", "prelift")):
            for ci, c in enumerate(ckpts):
                C = [r for r in cont_rows if r["stage"] == stage and r["ckpt"] == c]
                if not C:
                    continue
                by = defaultdict(list)
                for r in C:
                    by[r["seed"]].append(r)
                seeds_sorted = sorted(by, key=lambda s: (not eps[s]["success"], s))
                for si, s in enumerate(seeds_sorted):
                    p = [r["p_success"] for r in by[s]]
                    g = [r["first_gain8"] for r in by[s]]
                    xx = si + (ci - 1) * 0.25
                    ax.scatter(np.full(len(p), xx) + np.random.default_rng(si).uniform(-0.06, 0.06, len(p)),
                               np.array(p) + np.random.default_rng(si + 1).uniform(-0.03, 0.03, len(p)),
                               s=22, color=CK_COL[ci % 3], marker="o", alpha=0.8,
                               edgecolors=["k" if x else "none" for x in g])
                ax.set_xticks(range(len(seeds_sorted)),
                              [f"{s - 200000}{'S' if eps[s]['success'] else 'F'}" for s in seeds_sorted],
                              fontsize=FS - 5)
            ax.set_ylim(-0.1, 1.1)
            ax.set_title(STAGE_LABEL[stage])
            ax.set_xlabel("eval episode (S = recorded success, F = failure)")
            ax.set_ylabel("episode success after this first noise")
        for ci, c in enumerate(ckpts):
            axs[0].scatter([], [], color=CK_COL[ci % 3], label=labels[c])
        axs[0].scatter([], [], facecolor="w", edgecolor="k", label="first chunk reached the sub-goal")
        axs[0].legend(frameon=False, fontsize=FS - 4, loc="center left")
        fig.suptitle("Closed loop after one chosen noise: does the first decision decide the episode?", y=0.99)
        fig.tight_layout()
        save(fig, data, "fig_continuation.png")

    # 7. interpolation
    if interp_rows:
        fig, ax = plt.subplots(figsize=(13, 5.5))
        I = sorted(interp_rows, key=lambda r: (r["stage"], r["ckpt"], r["seed"], r["pair"]))
        M = np.array([[int(ch) for ch in r["labels"]] for r in I])
        ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=-0.3, vmax=1.3, interpolation="nearest")
        Q = M.shape[1]
        ax.set_xticks([0, Q // 2, Q - 1], ["0 (fails)", "0.5", "1 (succeeds)"])
        ax.set_xlabel("alpha in (1 - alpha) w_fail + alpha w_success")
        yt = [i for i in range(len(I)) if i == 0 or (I[i]["stage"], I[i]["ckpt"]) != (I[i - 1]["stage"], I[i - 1]["ckpt"])]
        ax.set_yticks(yt, [f"{STAGE_LABEL[I[i]['stage']]} {labels[I[i]['ckpt']]}" for i in yt], fontsize=FS - 4)
        sw = np.array([r["switches"] for r in I])
        ax.set_title(f"{len(I)} interpolation paths: green = next sub-goal reached; {np.mean(sw == 1):.0%} switch "
                     f"once, mean {sw.mean():.1f} switches")
        fig.tight_layout()
        save(fig, data, "fig_interpolation.png")


if __name__ == "__main__":
    main()
