"""E1 offline analysis, step 4: tables from the raw outputs of analyze.py (no model needed, seconds to run).

    ../.venv-vla/bin/python -I reports/followups/e1/metrics.py

Reads ~/data/learnrl/reports/followups/e1/{frames/frames.npz, draws.npz, raw/*.npz}; writes CSVs to
reports/followups/e1/results/. Definitions (all on the held-out frames unless the column says train):
  loss            flow-matching loss as in VLA.loss: squared error of the predicted velocity, mean over the 14
                  normalised action dims, pooled over unpadded chunk steps (frames weighted by unpadded steps).
                  Averaged over the 2 Beta(1.5, 1) draws per frame. val_loss_trainpy = draw 0 only, aggregated as
                  train.py does (mean over batches of 64 of the pooled batch mean): the number to compare with
                  metrics.jsonl's val_loss.
  loss_t<a>_<b>   the same loss restricted to the draws with t in [a, b); contrib_t<a>_<b> = that bin's share of the
                  overall loss (the bins' contributions sum to loss).
  frame loss      per frame, from the uniform t grid weighted by the Beta(1.5, 1) density (10 t values, 10 noises:
                  a low-noise estimate of each frame's expected loss) -> q50, q75, q90, q99 over frames.
  pos_err_s<k>    hand position error at chunk step k (1-based), mm, mean over both arms and frames (pad-masked),
                  averaged over the K = 4 sampled chunks (train.py's pos_err_mm_step8 uses one sampled chunk).
  zero_*          the chunk sampled from the zero noise. best_* = per frame the smallest of the K errors (mean over
                  arms). meanchunk_* = error of the average of the K chunks. spread_s<k> = mean pairwise distance
                  between the K chunks' hand positions at step k (mm, mean over arms).
  rot_err_s8      |rotvec_pred - rotvec_target| in degrees (train.py's definition). grip_acc_s1_8 = mean accuracy of
                  the thresholded (0.5) gripper commands over steps 1-8.
  calib_s<k>      pos_err / spread: 1 if the demo looked like one more sample of the model (E|S-Y| = E|S-S'|), > 1 when
                  the K samples agree with each other more than with the demo. energy_s<k> = pos_err - spread / 2, the
                  energy score of the sampled hand positions (a proper scoring rule; lower is better).
  x0_mse (t grid) t^2 * loss = squared error of the clean chunk the model implies at noise level t, x_t - t * v.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path.home() / "data/learnrl/reports/followups/e1"
OUT = Path(__file__).resolve().parent / "results"
TASKS = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve")
BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)
POS = np.r_[0:3, 6:9]
ROT = np.r_[3:6, 9:12]
GRIP = np.r_[12:14]
ARMS = ((0, 3, 3, 6), (6, 9, 9, 12))
STEPS_REPORT = (1, 2, 3, 4, 5, 6, 7, 8, 30)

# which checkpoints are what (samples seen in total; finished = the learning-rate schedule ended there)
CKPT_INFO = {
    "nano_12M_cos": dict(label="12M run", finished_at=12_000_000),
    "nano_eb_6M_cos": dict(label="6M run (E(b))", finished_at=6_000_000),
    "nano_ea_1M_cos": dict(label="1M (E(a))", finished_at=1_000_000),
    "nano_bc1": dict(label="3M (pilot)", finished_at=3_000_000),
    "nano_eb_cool2M": dict(label="2.4M cooldown", finished_at=None, base=2_000_000),
    "nano_eb_cool4M": dict(label="4.8M cooldown", finished_at=None, base=4_000_000),
}


def bin_name(a, b):
    return f"t{a:.1f}_{b:.1f}"


def pooled(err, keep):
    """err [..., H] (already mean over dims), keep [..., H] -> pooled masked mean."""
    return float((err * keep).sum() / keep.sum())


def load_common():
    fr = dict(np.load(DATA / "frames/frames.npz"))
    dr = dict(np.load(DATA / "draws.npz"))
    return fr, dr


def ckpt_samples(run, ckpt, info):
    s = info.get("samples") or int(ckpt.split("_")[1].rstrip("k")) * 1000
    base = CKPT_INFO.get(run, {}).get("base", 0)
    return int(round((base + s) / 1000.0)) * 1000


def analyse(path: Path, fr, dr) -> dict:
    z = np.load(path)
    info = json.loads(str(z["info"]))
    run, ckpt = info["ckpt"].split("/")
    is_val = fr["is_val"]
    keep = (~fr["pad"]).astype(np.float64)  # [N, 30]
    task = fr["task"].astype(int)
    out = dict(run=run, ckpt=ckpt, samples=ckpt_samples(run, ckpt, info))
    fin = CKPT_INFO.get(run, {}).get("finished_at")
    out["finished"] = bool(fin == out["samples"] or run in ("nano_eb_cool2M", "nano_eb_cool4M"))
    rows_t, rows_step, rows_task = [], [], []

    # ---- loss from the Beta draws ----
    be = z["beta_err"].astype(np.float64)  # [N, 2, 30, 14]
    bt = dr["beta_t"]  # [N, 2]
    e_all = be.mean(-1)  # [N, 2, 30]
    kk = np.broadcast_to(keep[:, None], e_all.shape)
    for split, m in (("val", is_val), ("train", ~is_val)):
        sfx = "" if split == "val" else "_train"
        out["loss" + sfx] = pooled(e_all[m], kk[m])
        tot_keep = kk[m].sum()
        for a, b in zip(BINS[:-1], BINS[1:]):
            sel = (bt[m] >= a) & (bt[m] < b) if b < 1 else (bt[m] >= a)
            ee, kb = e_all[m][sel], kk[m][sel]
            out[f"loss_{bin_name(a, b)}{sfx}"] = pooled(ee, kb) if kb.sum() else math.nan
            out[f"contrib_{bin_name(a, b)}{sfx}"] = float((ee * kb).sum() / tot_keep)
        for gname, gd in (("pos", POS), ("rot", ROT), ("grip", GRIP)):
            eg = be[m][..., gd].mean(-1)
            out[f"loss_{gname}{sfx}"] = pooled(eg, kk[m])
            out[f"contrib_{gname}{sfx}"] = float((be[m][..., gd].sum(-1) * kk[m]).sum() / (14 * tot_keep))
        for h in range(30):
            rows_step.append(dict(run=run, ckpt=ckpt, samples=out["samples"], split=split, step=h + 1,
                                  loss=pooled(e_all[m][..., h], kk[m][..., h])))
        for ti, tn in enumerate(TASKS):
            mt = m & (task == ti)
            r = dict(run=run, ckpt=ckpt, samples=out["samples"], split=split, task=tn, loss=pooled(e_all[mt], kk[mt]))
            for a, b in ((0.0, 0.4), (0.4, 0.8), (0.8, 1.0)):
                sel = (bt[mt] >= a) & (bt[mt] < b) if b < 1 else (bt[mt] >= a)
                r[f"loss_{bin_name(a, b)}"] = pooled(e_all[mt][sel], kk[mt][sel])
            rows_task.append(r)
    # train.py's aggregation of draw 0 on the held-out frames
    vi = np.flatnonzero(is_val)
    out["val_loss_trainpy"] = float(np.mean([pooled(e_all[vi[s:s + 64], 0], keep[vi[s:s + 64]])
                                             for s in range(0, len(vi), 64)]))
    out["val_loss_draw1"] = pooled(e_all[vi, 1], keep[vi])

    # ---- loss on the uniform t grid ----
    ge = z["grid_err"].astype(np.float64)  # [Ng, G, 30, 14]
    gi, gt = dr["grid_idx"], dr["grid_t"]
    gk = keep[gi]  # [Ng, 30]
    g_all = ge.mean(-1)  # [Ng, G, 30]
    w = 1.5 * np.sqrt(gt)
    w = w / w.sum()  # Beta(1.5, 1) density on the grid
    frame_loss = ((g_all * gk[:, None]).sum(-1) / gk.sum(-1)[:, None] * w).sum(-1)  # [Ng]
    gval = is_val[gi]
    for split, m in (("val", gval), ("train", ~gval)):
        for j, t in enumerate(gt):
            r = dict(run=run, ckpt=ckpt, samples=out["samples"], split=split, t=float(t),
                     loss=pooled(g_all[m, j], gk[m]))
            r["x0_mse"] = float(t) ** 2 * r["loss"]  # error of the implied clean chunk x_t - t * v (normalised units)
            for gname, gd in (("pos", POS), ("rot", ROT), ("grip", GRIP)):
                r[f"loss_{gname}"] = pooled(ge[m, j][..., gd].mean(-1), gk[m])
            rows_t.append(r)
    sfl = {"val": frame_loss[gval], "train": frame_loss[~gval]}
    for split, fl in sfl.items():
        sfx = "" if split == "val" else "_train"
        out[f"gridloss{sfx}"] = float(fl.mean())
        for q in (50, 75, 90, 99):
            out[f"q{q}{sfx}"] = float(np.percentile(fl, q))

    # ---- sampled chunks ----
    ch = z["chunks"].astype(np.float64)  # [S, 1 + K, 30, 14]
    si = dr["samp_idx"]
    tgt = fr["actions"][si].astype(np.float64)  # [S, 30, 14]
    sk = keep[si] > 0  # [S, 30]
    sval = is_val[si]
    zero, smp = ch[:, 0], ch[:, 1:]
    Kn = smp.shape[1]

    def pos_err(pred, h):  # pred [S, (K,) 30, 14] -> per-frame (per-sample) mean over arms, mm
        return 1000 * np.mean([np.linalg.norm(pred[..., h, p0:p1] - tgt_b(pred)[..., h, p0:p1], axis=-1)
                               for p0, p1, _, _ in ARMS], 0)

    def rot_err(pred, h):
        return np.degrees(np.mean([np.linalg.norm(pred[..., h, r0:r1] - tgt_b(pred)[..., h, r0:r1], axis=-1)
                                   for _, _, r0, r1 in ARMS], 0))

    def tgt_b(pred):
        return tgt if pred.ndim == 3 else tgt[:, None]

    def spread(h):  # mean pairwise distance between the K samples, mm, mean over arms -> [S]
        d = []
        for p0, p1, _, _ in ARMS:
            P = smp[:, :, h, p0:p1]  # [S, K, 3]
            D = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1)  # [S, K, K]
            d.append(D.sum((1, 2)) / (Kn * (Kn - 1)))
        return 1000 * np.mean(d, 0)

    per_frame = {}
    for h in range(30):
        per_frame[("pos", h)] = pos_err(smp, h).mean(1)  # [S] mean over K
        per_frame[("zero", h)] = pos_err(zero, h)
        per_frame[("best", h)] = pos_err(smp, h).min(1)
        per_frame[("meanchunk", h)] = pos_err(smp.mean(1), h)
        per_frame[("spread", h)] = spread(h)
        per_frame[("rot", h)] = rot_err(smp, h).mean(1)
        per_frame[("grip", h)] = ((smp[:, :, h, 12:14] > 0.5) == (tgt[:, None, h, 12:14] > 0.5)).mean((1, 2))
        per_frame[("zgrip", h)] = ((zero[:, h, 12:14] > 0.5) == (tgt[:, h, 12:14] > 0.5)).mean(1)
    rows_pos = []
    for split, m in (("val", sval), ("train", ~sval)):
        sfx = "" if split == "val" else "_train"
        for h in range(30):
            mm = m & sk[:, h]
            rows_pos.append(dict(run=run, ckpt=ckpt, samples=out["samples"], split=split, step=h + 1,
                                 **{k: float(per_frame[(k, h)][mm].mean())
                                    for k in ("pos", "zero", "best", "meanchunk", "spread", "rot", "grip")}))
        for h in STEPS_REPORT:
            mm = m & sk[:, h - 1]
            out[f"pos_err_s{h}{sfx}"] = float(per_frame[("pos", h - 1)][mm].mean())
        for h in (8, 30):
            mm = m & sk[:, h - 1]
            for k in ("zero", "best", "meanchunk", "spread"):
                out[f"{k}_s{h}{sfx}"] = float(per_frame[(k, h - 1)][mm].mean())
            out[f"rot_err_s{h}{sfx}"] = float(per_frame[("rot", h - 1)][mm].mean())
            # calibration of the sampled chunks: if the demo were one more draw from the model, E|S - Y| = E|S - S'|
            # (ratio 1); > 1 = the samples agree with each other more than with the demo (over-confident or biased).
            # energy = E|S - Y| - E|S - S'| / 2 is the energy score, a proper scoring rule for the sampler (lower = better)
            out[f"calib_s{h}{sfx}"] = out[f"pos_err_s{h}{sfx}"] / out[f"spread_s{h}{sfx}"]
            out[f"energy_s{h}{sfx}"] = out[f"pos_err_s{h}{sfx}"] - 0.5 * out[f"spread_s{h}{sfx}"]
        g18 = np.stack([per_frame[("grip", h)] for h in range(8)], 1)
        out[f"grip_acc_s1_8{sfx}"] = float((g18 * sk[:, :8])[m].sum() / sk[m, :8].sum())
        out[f"grip_acc_s8{sfx}"] = float(per_frame[("grip", 7)][m & sk[:, 7]].mean())
    # per task (held-out sampled frames)
    stask = task[si]
    for r in rows_task:
        if r["split"] != "val":
            continue
        ti = TASKS.index(r["task"])
        mm = sval & (stask == ti) & sk[:, 7]
        for k in ("pos", "zero", "best", "meanchunk", "spread"):
            r[f"{k}_s8"] = float(per_frame[(k, 7)][mm].mean())
        mm30 = sval & (stask == ti) & sk[:, 29]
        r["pos_s30"] = float(per_frame[("pos", 29)][mm30].mean())
        r["spread_s30"] = float(per_frame[("spread", 29)][mm30].mean())
        r["grip_s8"] = float(per_frame[("grip", 7)][mm].mean())
        r["n_frames_sampled"] = int(mm.sum())

    # per-frame / per-demo quantities kept for the rise analysis
    fl_beta = (e_all * kk).sum(-1).sum(-1) / kk.sum(-1).sum(-1)  # [N] frame loss, mean of the 2 draws
    extra = dict(frame_loss_grid=frame_loss, grid_idx=gi, frame_loss_beta=fl_beta,
                 pos8=per_frame[("pos", 7)], samp_idx=si)
    return dict(summary=out, t=rows_t, step=rows_step, task=rows_task, pos=rows_pos, extra=extra)


def rise_table(res: dict, fr) -> pd.DataFrame:
    """How much of the held-out loss rise between two checkpoints comes from the worst 10% of frames / demos."""
    is_val = fr["is_val"]
    ep_key = fr["var"].astype(np.int64) * 100_000 + fr["episode"]
    pairs = [("nano_12M_cos/ckpt_002000k", "nano_12M_cos/ckpt_012000k"),
             ("nano_12M_cos/ckpt_002000k", "nano_12M_cos/ckpt_006000k"),
             ("nano_eb_6M_cos/ckpt_002000k", "nano_eb_6M_cos/ckpt_006000k"),
             ("nano_eb_6M_cos/ckpt_001000k", "nano_eb_6M_cos/ckpt_006000k")]
    rows = []
    for a, b in pairs:
        if a not in res or b not in res:
            continue
        A, B = res[a]["extra"], res[b]["extra"]
        for est in ("grid", "beta"):
            if est == "grid":
                m = is_val[A["grid_idx"]]
                la, lb, keys = A["frame_loss_grid"][m], B["frame_loss_grid"][m], ep_key[A["grid_idx"]][m]
            else:
                la, lb, keys = A["frame_loss_beta"][is_val], B["frame_loss_beta"][is_val], ep_key[is_val]
            d = lb - la
            n10 = max(1, int(round(0.1 * len(d))))
            r = dict(frm=a, to=b, estimate=est, n_frames=len(d), mean_from=la.mean(), mean_to=lb.mean(),
                     rise=d.mean(), median_rise=float(np.median(d)), frac_frames_rising=float((d > 0).mean()),
                     share_top10pct_frames_by_rise=float(np.sort(d)[::-1][:n10].sum() / d.sum()),
                     share_top10pct_frames_by_loss=float(d[np.argsort(-lb)[:n10]].sum() / d.sum()))
            uk, inv = np.unique(keys, return_inverse=True)
            da = np.bincount(inv, d) / np.bincount(inv)
            cnt = np.bincount(inv)
            dsum = np.bincount(inv, d)
            n10d = max(1, int(round(0.1 * len(uk))))
            r.update(n_demos=len(uk), frac_demos_rising=float((da > 0).mean()),
                     share_top10pct_demos_by_rise=float(np.sort(dsum)[::-1][:n10d].sum() / dsum.sum()),
                     median_demo_rise=float(np.median(da)))
            del cnt
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    fr, dr = load_common()
    OUT.mkdir(exist_ok=True)
    res = {}
    for p in sorted((DATA / "raw").glob("*.npz")):
        name = p.stem.replace("__", "/")
        res[name] = analyse(p, fr, dr)
        print("ok", name)
    summ = pd.DataFrame([r["summary"] for r in res.values()]).sort_values(["run", "samples"])
    summ.to_csv(OUT / "ckpt_summary.csv", index=False, float_format="%.5g")
    for key, fname in (("t", "loss_by_t_grid.csv"), ("step", "loss_by_step.csv"), ("task", "per_task.csv"),
                       ("pos", "sampled_by_step.csv")):
        pd.DataFrame([x for r in res.values() for x in r[key]]).to_csv(OUT / fname, index=False, float_format="%.5g")
    rise_table(res, fr).to_csv(OUT / "rise_top10.csv", index=False, float_format="%.4g")
    # per-demo held-out loss (beta frame loss averaged per demo), one column per checkpoint
    is_val = fr["is_val"]
    ep_key = (fr["var"].astype(np.int64) * 100_000 + fr["episode"])[is_val]
    dem = pd.DataFrame({"demo": ep_key, "task": [TASKS[i] for i in fr["task"][is_val]]})
    for name, r in res.items():
        dem[name] = r["extra"]["frame_loss_beta"][is_val]
    dem.groupby(["demo", "task"]).mean().reset_index().to_csv(OUT / "per_demo_loss.csv", index=False,
                                                                  float_format="%.4g")
    print(summ[["run", "ckpt", "samples", "val_loss_trainpy", "loss", "loss_train", "q50", "q90", "pos_err_s8",
                "best_s8", "spread_s8"]].to_string())


if __name__ == "__main__":
    main()
