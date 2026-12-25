"""Score-exact advantages for our RL collects: a port of RoboEvalSolution's scripts/compute_advantages.py (05b530d) to
our data, with our value model (vla/value.py) in place of the collecting policy's recorded value heads.

    # inside anyscale/jobs/rl_round.sh (after vla/rl_prep.py; the pool oldest first, the newest collect last):
    python vla/advantages.py --res <RoboEvalSolution checkout> --state <dir> --round K --out <dir> \
        --collect <name>=<stores dir>,<pooled dir>,<policy dir> [--collect ...]
    # home PC smoke test (tiny pool; the value model on <1/4 of the GPU, or --device cpu): add --smoke

What it computes, per collect in the pool (as the winner's, unless marked OURS):
  reward     r_t = g_f . dm_t: the RoboEval Diagnostic Score linearised at the current policy (score_reward.py
             step_increments: per-step metric increments, Rao-Blackwellised collision / slip counts, the fail fine),
             g_f re-estimated from the newest collects' successful episodes and EMA'd once per newest collect
             (<state>/score_weights.jsonl); the subtask-progress weight times --tp-weight (3). Plus the completion
             shaping F_t = Phi_{t+1} - Phi_t, Phi = 0.3 C^ (Phi_T = 0.3 success).
  value      OURS: C^, P^ and the expected score return G^ come from vla/value.py's out-of-fold predictions (K folds by
             episode) on pooled image tokens + state + clock, EMA-held along the episode as the winner holds its
             recorded head outputs (alpha 0.2). Baseline V^ = G^ + 0.3 P^ - Phi_t: the winner's (Vo - Phi_t) + Vb, with
             its outcome block (g_succ + w) P^ + g_tp-weighted stage terms and its behaviour block (11 to-go heads)
             replaced by one regression of the score return-to-go. Dampened b_t = alpha V^_t, one alpha per collect and
             task = Cov(G, V^) / Var(V^), episode-weighted, ridge toward the previous collect's alpha, clipped to [0, 1]
             (score_reward.fit_alpha, unchanged).
  advantage  A = GAE_lambda(r, b), lambda 0.95, b_T = 0; per task centred and scaled by the newest collect's frames, minus
             --pos-threshold (0.2), clipped to +-2: A~ >= 0 marks the frames whose advantage token is active.
Writes, per collect: <out>/adv_<name>.npy (A~ per pooled row; NaN for skipped episodes), <out>/value_<name>.npy (the
OOF predictions), <policy dir>/adv.npy (A~ of the policy cache's rows); <out>/advantages_round_<K>.json (diagnostics).

Deviations from the winner (all forced by our setup, none by choice of numbers):
  - value: a separate network trained after the collect, not heads of the collecting policy recorded online;
    one return head instead of stage + 11 behaviour-to-go heads; the clock as an input.
  - no TD(lambda) behaviour-to-go targets (togo_td.npy): they train the winner's to-go heads, which we do not have.
  - no recovery runs (--extra) and no scripted generations in the pool.
  - every collect is one run of PositionAndOrientation episodes; there are no demo stores in the pool (same as the
    winner: demos never get computed advantages, they train at a fixed -1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla import action_repr as ar  # noqa: E402
from vla.value import auc, fit_oof  # noqa: E402

SR_ARRAYS = ("m_run", "ev_acc", "stage_flags", "rb_counts")
ON_CLOUD = os.environ.get("ROBORL_ON_ANYSCALE") == "1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def import_sr(res: str | Path):
    """RoboEvalSolution's data/score_reward.py (numpy only) from a checkout at 05b530d with its RoboEval submodule
    (human_reference.json)."""
    src = Path(res) / "src"
    if not (src / "roboeval_solution" / "data" / "score_reward.py").exists():
        raise SystemExit(f"{res}: no src/roboeval_solution/data/score_reward.py")
    sys.path.insert(0, str(src))
    from roboeval_solution.data import score_reward as sr

    if not sr._REFERENCE_PATH.exists():
        raise SystemExit(f"{sr._REFERENCE_PATH} missing (RoboEval submodule not checked out)")
    return sr


class Ep:
    __slots__ = ("run", "name", "meta", "family", "length", "ok", "arr", "rows", "out", "gid")

    def __init__(self, run, name, meta, arr, rows, gid):
        self.run, self.name, self.meta, self.arr, self.rows, self.gid = run, name, meta, arr, rows, gid
        self.family = meta["family"]
        self.length = int(meta["length"])
        self.ok = (meta.get("termination") != "error" and bool(meta.get("recording_ok")) and self.length > 0
                   and rows is not None and bool((rows >= 0).all()))
        self.out = {}

    @property
    def success(self) -> bool:
        return bool(self.meta.get("success"))

    @property
    def metrics(self) -> dict:
        return self.meta["metrics"]


class Concat:
    """Row-indexable view over several arrays (the collects' pooled tokens) with a row subset; reads ascending."""

    def __init__(self, arrs: list, rows: np.ndarray):
        self.arrs, self.rows = arrs, np.asarray(rows, np.int64)
        self.off = np.cumsum([0] + [len(a) for a in arrs])
        self.shape = (len(self.rows),) + tuple(arrs[0].shape[1:])
        self.dtype = arrs[0].dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        g = self.rows[np.asarray(idx)]
        out = np.empty((len(g),) + self.shape[1:], self.dtype)
        part = np.searchsorted(self.off, g, side="right") - 1
        for p in np.unique(part):
            m = part == p
            out[m] = self.arrs[p][g[m] - self.off[p]]
        return out


def load_collect(run: int, name: str, stores: Path, pooled: Path, gid0: int) -> tuple[list[Ep], dict]:
    meta = json.loads((pooled / "meta.json").read_text())
    sid, sfr = np.load(pooled / "store_id.npy"), np.load(pooled / "store_frame.npy")
    eps, skipped = [], defaultdict(int)
    for si, sname in enumerate(meta["store_names"]):
        root = stores / sname
        emeta = json.loads((root / "episodes.json").read_text())
        n = int(json.loads((root / "meta.json").read_text())["num_frames"])
        arrs = {k: np.load(root / "arrays" / f"{k}.npy")[:n] for k in SR_ARRAYS}
        lookup = np.full(n, -1, np.int64)
        m = sid == si
        lookup[sfr[m]] = np.flatnonzero(m)
        for e in emeta:
            s, L = int(e["start"]), int(e["length"])
            rows = lookup[s:s + L] if L > 0 else None
            ep = Ep(run, name, e, {k: v[s:s + L] for k, v in arrs.items()}, rows, gid0 + len(eps))
            if not ep.ok:
                skipped["error" if e.get("termination") == "error" else "recording_not_ok_or_uncached"] += 1
            eps.append(ep)
    return eps, dict(skipped)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--collect", action="append", required=True,
                   help="<name>=<stores dir>,<pooled dir>[,<policy dir>]; the pool oldest first, the newest last")
    p.add_argument("--res", required=True, help="RoboEvalSolution checkout at 05b530d (score_reward.py)")
    p.add_argument("--state", required=True, help="dir of score_weights.jsonl (kept across rounds)")
    p.add_argument("--out", required=True)
    p.add_argument("--round", type=int, default=0)
    # the winner's defaults (scripts/compute_advantages.py)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--ema", type=float, default=0.2)
    p.add_argument("--clip", type=float, default=2.0)
    p.add_argument("--tp-weight", type=float, default=3.0)
    p.add_argument("--pos-threshold", type=float, default=0.2)
    p.add_argument("--completion-weight", type=float, default=0.3)
    p.add_argument("--alpha-prior-episodes", type=int, default=30)
    p.add_argument("--g-ema", type=float, default=0.5)
    p.add_argument("--n-boot", type=int, default=2000)
    # our value model (vla/value.py)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--value-steps", type=int, default=3000)
    p.add_argument("--value-batch", type=int, default=256)
    p.add_argument("--value-lr", type=float, default=3e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not (ON_CLOUD or a.smoke):
        sys.exit("runs on Anyscale (anyscale/jobs/rl_round.sh); on the home PC use --smoke")
    import torch

    if a.smoke and a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.25)
    sr = import_sr(a.res)
    t0 = time.time()
    out, state = Path(a.out), Path(a.state)
    out.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    specs = []
    for c in a.collect:
        name, _, dirs = c.partition("=")
        d = dirs.split(",")
        specs.append((name, Path(d[0]), Path(d[1]), Path(d[2]) if len(d) > 2 and d[2] else None))
    names = [s[0] for s in specs]
    if len(set(names)) != len(names):
        raise SystemExit(f"a collect is listed twice: {names}")
    newest = names[-1]

    # ── episodes, pooled rows ──
    eps, skipped, pooled_arrs = [], {}, []
    row_off = 0
    for i, (name, stores, pooled, _) in enumerate(specs):
        e, sk = load_collect(i, name, stores, pooled, len(eps))
        tok = np.load(pooled / "tokens.npy", mmap_mode="r")
        for x in e:
            if x.rows is not None:
                x.rows = x.rows + row_off
        row_off += len(tok)
        pooled_arrs.append(dict(tok=tok, state=np.load(pooled / "state.npy"), task=np.load(pooled / "task.npy"),
                                frame=np.load(pooled / "frame.npy")))
        eps += e
        skipped[name] = sk
    ok = [e for e in eps if e.ok]
    if not ok:
        raise SystemExit("no usable episodes")
    log(f"{len(eps)} episodes ({len(ok)} usable) in {len(specs)} collects; skipped {skipped}")

    # ── score weights g (the winner's logic: one EMA step per newest collect) ──
    sw_path = state / "score_weights.jsonl"
    last = None
    if sw_path.exists():
        lines = [json.loads(x) for x in sw_path.read_text().splitlines() if x.strip()]
        last = lines[-1] if lines else None
    prev = {f: np.asarray(v["g"]) for f, v in last["per_task"].items()} if last else None
    by_fam = defaultdict(list)
    for e in ok:
        by_fam[e.family].append({"metrics": e.metrics, "success": e.success, "variation": e.meta.get("variation"),
                                 "termination": e.meta.get("termination"), "run_order": len(specs) - 1 - e.run})
    info: dict = {}
    reuse = {f for f in by_fam if last is not None and last.get("newest") == newest and f in prev}
    g = {f: prev[f] for f in reuse}
    info.update({f: {k: v for k, v in last["per_task"][f].items() if k != "g"} for f in reuse})
    todo = {f: L for f, L in by_fam.items() if f not in reuse}
    if todo:
        g.update(sr.score_weights(todo, n_boot=a.n_boot, prev=prev, ema=a.g_ema, seed=a.round, info=info))
    with open(sw_path, "a") as f:
        f.write(json.dumps({"round": a.round, "newest": newest, "time": time.time(), "reused": sorted(reuse),
                            "tp_weight": a.tp_weight, "g": {k: v.tolist() for k, v in g.items()},
                            "per_task": {k: {"g": g[k].tolist(), **info.get(k, {})} for k in g}}) + "\n")
    g_exact = g
    g = {f: v.copy() for f, v in g_exact.items()}
    for v in g.values():
        v[sr.MI["tp"]] *= a.tp_weight
    g_hash = hashlib.sha1(json.dumps({k: np.round(v, 12).tolist() for k, v in sorted(g.items())}).encode()).hexdigest()[:12]

    # ── per episode: score increments, score return-to-go ──
    for e in ok:
        incr = sr.step_increments(e.arr, e.meta)
        r_score = sr.step_rewards(incr, g[e.family])
        e.out.update(incr=incr, r_score=r_score, G_score=sr.returns_to_go(r_score),
                     J=int(e.meta.get("stage_count") or sr.STAGE_COUNT[e.family]),
                     fined=(e.meta.get("termination") in ("fail", "unhealthy")
                            and int(e.meta.get("t0") or 0) + e.length < int(e.meta["budget_steps"])))

    # ── value model: targets, out-of-fold predictions ──
    rows = np.concatenate([e.rows for e in ok])
    cat = {k: np.concatenate([pa[k] for pa in pooled_arrs]) for k in ("state", "task", "frame")}
    fam_id = np.concatenate([np.full(e.length, ar.TASK_TO_ID[e.family]) for e in ok])
    assert (cat["task"][rows] == fam_id).all(), "pooled task ids disagree with the stores' families"
    y_succ = np.concatenate([np.full(e.length, float(e.success)) for e in ok]).astype(np.float32)
    y_comp = np.concatenate([(np.arange(e.length) / e.length if e.success else np.zeros(e.length))
                             for e in ok]).astype(np.float32)
    G_score = np.concatenate([e.out["G_score"] for e in ok])
    ret_norm = {}
    y_ret = np.empty(len(rows), np.float32)
    for f in sorted({e.family for e in ok}):
        m = fam_id == ar.TASK_TO_ID[f]
        mu, sd = float(G_score[m].mean()), float(G_score[m].std())
        ret_norm[f] = (mu, sd if sd > 1e-9 else 1.0)
        y_ret[m] = (G_score[m] - ret_norm[f][0]) / ret_norm[f][1]
    clock = np.concatenate([(np.arange(e.length) + int(e.meta.get("t0") or 0)) / float(e.meta["budget_steps"])
                            for e in ok]).astype(np.float32)
    st = cat["state"][rows]
    smu, ssd = st.mean(0), np.maximum(st.std(0), 1e-3)
    state_n = ((st - smu) / ssd).astype(np.float32)
    ep_id = np.concatenate([np.full(e.length, e.gid) for e in ok])
    tokens = Concat([pa["tok"] for pa in pooled_arrs], rows)
    nbytes = int(np.prod(tokens.shape)) * 2
    avail = 0
    try:
        avail = int([x for x in open("/proc/meminfo") if x.startswith("MemAvailable")][0].split()[1]) * 1024
    except Exception:  # noqa: BLE001
        pass
    if nbytes < 0.4 * avail:
        t1 = time.time()
        tokens = tokens[np.arange(len(rows))]
        log(f"value tokens in RAM: {nbytes / 1e9:.1f} GB ({time.time() - t1:.0f}s)")
    else:
        log(f"value tokens memory-mapped: {nbytes / 1e9:.1f} GB (available {avail / 1e9:.1f} GB)")
    vpred, vdiag = fit_oof(tokens, state_n, clock, fam_id, y_succ, y_comp, y_ret, ep_id, folds=a.folds,
                           steps=a.value_steps, batch=a.value_batch, lr=a.value_lr, seed=a.round, device=a.device,
                           log=lambda *x: log(x[0] % x[1:] if len(x) > 1 else x[0]))
    pos = 0
    for e in ok:
        vp = vpred[pos:pos + e.length]
        pos += e.length
        mu, sd = ret_norm[e.family]
        e.out["pred"] = {"success": vp[:, 0], "completion": vp[:, 1], "ret": vp[:, 2] * sd + mu}

    # ── reward with completion shaping, baseline blocks (OURS: see the module docstring) ──
    cw = a.completion_weight
    for e in ok:
        o = e.out
        P = sr.ema_hold(o["pred"]["success"], a.ema)
        C = sr.ema_hold(o["pred"]["completion"], a.ema)
        Gh = sr.ema_hold(o["pred"]["ret"], a.ema)
        r = o["r_score"] + sr.completion_rewards(C, e.success, cw)
        phi = cw * np.nan_to_num(np.asarray(C, np.float64))
        o.update(r=r, G=sr.returns_to_go(r), Vo=Gh + cw * P - phi, Vb=np.zeros(e.length), P=P, C=C)

    # ── alpha per collect and task, oldest -> newest; prior = the previous collect's fit ──
    prior = defaultdict(lambda: {"alpha": 0.5})
    alphas: dict = {}
    for i, name in enumerate(names):
        al = {}
        for fam in sorted({e.family for e in ok if e.run == i}):
            sel = [e for e in ok if e.run == i and e.family == fam]
            G = np.concatenate([e.out["G"] for e in sel])
            Vo = np.concatenate([e.out["Vo"] for e in sel])
            Vb = np.concatenate([e.out["Vb"] for e in sel])
            ids = np.concatenate([np.full(e.length, j) for j, e in enumerate(sel)])
            fit = sr.fit_alpha(G, Vo, Vb, ids, prior=prior[fam], prior_episodes=a.alpha_prior_episodes, n_boot=500,
                               seed=a.round)
            fit["g"] = g[fam].tolist()
            al[fam] = fit
            prior[fam] = {"a": fit["a"], "alpha": fit["alpha"]}
        alphas[name] = al

    # ── advantages ──
    for e in ok:
        o = e.out
        V = alphas[e.name][e.family]["alpha"] * (o["Vo"] + o["Vb"])
        o["A"] = sr.gae(o["r"], V, a.lam)
        o["V"] = V
    new_eps = [e for e in ok if e.name == newest]
    var_by_task = [np.var(np.concatenate([e.out["A"] for e in new_eps if e.family == f]))
                   for f in sorted({e.family for e in new_eps})]
    sigma = float(np.sqrt(np.mean(var_by_task))) if var_by_task else 1.0
    sigma = sigma if sigma > 1e-12 else 1.0
    norm_by_task = {}
    for f in sorted({e.family for e in ok}):
        A = np.concatenate([e.out["A"] for e in ([x for x in new_eps if x.family == f]
                                                 or [x for x in ok if x.family == f])])
        sd = float(A.std())
        norm_by_task[f] = (float(A.mean()), sd if sd > 1e-12 else sigma)
    for e in ok:
        mu, sd = norm_by_task[e.family]
        e.out["A_norm"] = np.clip((e.out["A"] - mu) / sd - a.pos_threshold, -a.clip, a.clip).astype(np.float32)

    # ── write ──
    adv_all = np.full(row_off, np.nan, np.float32)
    val_all = np.full((row_off, 3), np.nan, np.float32)
    for e in ok:
        adv_all[e.rows] = e.out["A_norm"]
        val_all[e.rows] = np.stack([e.out["P"], e.out["C"], e.out["Vo"]], 1)
    off = 0
    for i, (name, _, pooled, policy) in enumerate(specs):
        n = len(pooled_arrs[i]["task"])
        np.save(out / f"adv_{name}.npy", adv_all[off:off + n])
        np.save(out / f"value_{name}.npy", val_all[off:off + n])
        if policy is not None:
            prow = np.load(policy / "pooled_row.npy")
            np.save(policy / "adv.npy", adv_all[off:off + n][prow])
            log(f"{name}: adv.npy for {len(prow)} policy rows ({np.isfinite(adv_all[off:off + n][prow]).mean():.1%} "
                f"finite, {(adv_all[off:off + n][prow] >= 0).mean():.1%} >= 0)")
        off += n

    # ── diagnostics (the winner's, where our data has them) ──
    d = {"round": a.round, "pool": names, "newest": newest, "g_hash": g_hash, "sigma": sigma, "skipped": skipped,
         "settings": {k: getattr(a, k) for k in ("lam", "ema", "clip", "tp_weight", "pos_threshold",
                                                 "completion_weight", "alpha_prior_episodes", "g_ema", "folds",
                                                 "value_steps", "value_batch", "value_lr")},
         "g": {f: v.tolist() for f, v in g.items()}, "score_weight_info": info, "norm_by_task": norm_by_task,
         "return_norm": ret_norm, "value": vdiag, "tasks": {}}
    for f in sorted({e.family for e in ok}):
        allf = [e for e in ok if e.family == f]
        new = [e for e in new_eps if e.family == f]
        succ = np.array([e.success for e in allf])
        t = {"episodes": len(allf), "newest_episodes": len(new), "success": float(succ.mean()),
             "fined": int(sum(e.out["fined"] for e in allf)),
             "alpha": {n: alphas[n][f] for n in names if f in alphas[n]}}
        frames = np.concatenate([e.out["A_norm"] for e in allf])
        t["pct_positive_frames"] = float((frames >= 0).mean())
        ends = [e.out["A_norm"][-20:] for e in allf if e.success]
        t["succ_last20_mean_adv"] = float(np.concatenate(ends).mean()) if ends else None
        A_ep = np.array([e.out["A_norm"].mean() for e in allf])
        if (~succ).any():
            t["fail_frac_negative"] = float((A_ep[~succ] < 0).mean())
        if succ.sum() > 2:
            ct = np.array([e.length for e in allf])[succ]
            t["succ_corr_adv_ct"] = (float(np.corrcoef(A_ep[succ], ct)[0, 1])
                                     if np.std(ct) > 0 and np.std(A_ep[succ]) > 0 else None)
        pr = [e for e in new if e.meta.get("variation") == "PositionAndOrientation"]
        if len(pr) >= 5:
            M = np.stack([sr._as_vec(e.metrics) for e in pr])
            S = sr.task_score_and_grad(f, M.mean(0), None)[0]
            dS = np.array([S - sr.task_score_and_grad(f, np.delete(M, i, 0).mean(0), None)[0] for i in range(len(pr))])
            R = M @ g_exact[f]
            t["linearisation_corr"] = float(np.corrcoef(dS, R)[0, 1]) if np.std(dS) > 0 and np.std(R) > 0 else None
        for tag, sel in (("pool", allf), ("newest", new)):
            if not sel:
                continue
            p_ = np.concatenate([e.out["pred"]["success"] for e in sel])
            y_ = np.concatenate([np.full(e.length, float(e.success)) for e in sel])
            t[f"value_auc_{tag}"] = auc(p_, y_)
            G_ = np.concatenate([e.out["G_score"] for e in sel])
            Gp = np.concatenate([e.out["pred"]["ret"] for e in sel])
            t[f"value_return_r2_{tag}"] = float(1 - np.mean((Gp - G_) ** 2) / np.var(G_)) if np.var(G_) > 0 else None
        d["tasks"][f] = t
    d["seconds"] = time.time() - t0
    js = out / f"advantages_round_{a.round}.json"
    js.write_text(json.dumps(d, indent=1, default=lambda o: None if isinstance(o, float) and not np.isfinite(o)
                             else (o.tolist() if hasattr(o, "tolist") else str(o))))
    print(f"{'task':24s} {'eps':>5s} {'succ':>5s} {'α_new':>6s} {'%Ã>=0':>6s} {'AUC':>6s} {'R2':>6s} {'Ã_end':>6s}")
    nan = float("nan")
    for f, t in d["tasks"].items():
        al = t["alpha"].get(newest, {})
        print(f"{f:24s} {t['episodes']:5d} {t['success']:5.2f} {al.get('alpha', nan):6.2f} "
              f"{100 * t['pct_positive_frames']:6.1f} {(t.get('value_auc_pool') or nan):6.3f} "
              f"{(t.get('value_return_r2_pool') if t.get('value_return_r2_pool') is not None else nan):6.3f} "
              f"{(t['succ_last20_mean_adv'] if t['succ_last20_mean_adv'] is not None else nan):+6.2f}")
    print(f"σ = {sigma:.4f}; diagnostics -> {js} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
