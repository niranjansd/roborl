"""Advantage-conditioned fine-tuning (RoboEvalSolution's RL step, small): one round of training a SmolVLA-expert policy
on the demos plus its own rollouts, where every rollout frame carries a score-exact advantage (vla/advantages.py) and
the policy is told, through an advantage token, which frames were better than expected.

    # inside anyscale/jobs/rl_round.sh (Anyscale L4; the demo cache from S3, the rollout caches prepared there):
    python vla/train_rl.py --name <run> --init-from s3://.../ckpt_006000k --rollout-root <dir> \
        --rollouts <collect 1>,<collect 2> --samples 1e6
    # home PC smoke test (tiny caches, <1/4 of the GPU):
    ../.venv-vla/bin/python vla/train_rl.py --smoke --demo-cache /path/to/cache --rollout-root /path/to/rl \
        --rollouts c1 --init-from /path/to/ckpt --name smoke_rl

What one step does (supervised view): a batch of 64 frames, each from the demos or from a rollout; the target is the
next 30 actions as in behaviour cloning. The only new input is the advantage token, a learned vector added to the action
expert's tokens (vla/smolvla.py adv_vec, zero at the start, so step 0 is the initial policy exactly). As the winner's
(models/pi_modified.py _compute_advantage_token, flywheel.py, data/dataset.py):
  - demo frames: advantage -1, so their token is always off: the demos are learned as plain behaviour;
  - rollout frames: A~ (the normalised, thresholded advantage); the token is off when A~ < 0, and when A~ >= 0 it is
    on except with probability p_neutral ramping 0.5 (A~ = 0) -> 0.1 (A~ >= 2): the off samples train the
    unconditional model that classifier-free guidance needs;
  - sampling: data mass demos = demo_weight (0.5) x demo frames, each collect = its frames x 0.8^age (age in rounds),
    and inside a collect frames are drawn by exp(clip(A~, -2, 2)), so good frames are seen more often.
At inference the policy runs with the token on (cfg 1) or with classifier-free guidance (cfg > 1, vla/policy.py).
Training frames of a collect are every stride-th frame of each episode (vla/rl_prep.py); the mass counts all its frames.

Logged on held-out data every --eval-every samples: the demos' validation loss and sampled-action errors without the
token (vla/train.py evaluate: does the policy drift from its BC behaviour?), and on held-out rollout episodes the flow
loss with the token on and off, separately for frames with A~ >= 0 and A~ < 0 (does the token carry information?).
Saved like vla/train.py (ckpt_<samples>k/config.json + expert.pt, metrics.jsonl), config.json = the initial checkpoint's
plus expert.advantage = true and an "rl" record (data mix, advantage settings, the pool).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla import train as T  # noqa: E402  (Demos, evaluate, fetch_cache, amp, log, to_dev, s3_parts)
from vla.common import BACKBONES, load_tokenizer, load_vlm  # noqa: E402
from vla.smolvla import SmolExpertCfg, SmolVLA  # noqa: E402

ON_CLOUD = os.environ.get("ROBORL_ON_ANYSCALE") == "1"
log = T.log


def fetch_init(src: str) -> Path:
    src = src.rstrip("/")
    if not src.startswith("s3://"):
        return Path(src)
    import boto3

    d = Path(tempfile.mkdtemp(prefix="rl_init_"))
    b, k = src[5:].split("/", 1)
    s3 = boto3.client("s3")
    for f in ("config.json", "expert.pt"):
        s3.download_file(b, f"{k}/{f}", str(d / f))
    return d


def sorted_rows(D, idx: np.ndarray) -> np.ndarray:
    """idx in the order Demos.batch returns its rows."""
    return idx[np.argsort(D.var[idx].astype(np.int64) * 10_000_000 + D.row[idx])]


def mixed_loader(demos, roll, p_demo: float, roll_cdf: np.ndarray, roll_adv: np.ndarray, batch: int, seed: int,
                 pin: bool, depth: int = 8, workers: int = 3):
    """Batches of `batch` frames: Binomial(batch, p_demo) demo frames (uniform over the demos' training frames, advantage
    -1), the rest from the rollouts by roll_cdf (over roll.train_idx), each with its A~. Demo rows first."""
    q: queue.Queue = queue.Queue(depth)

    def work(k):
        rng = np.random.default_rng(seed + k)
        while True:
            nd = int(rng.binomial(batch, p_demo))
            parts = []
            if nd:
                idx = rng.choice(demos.train_idx, nd)
                b = demos.batch(idx)
                b["adv"] = torch.full((nd,), -1.0)
                parts.append(b)
            if batch - nd:
                u = rng.random(batch - nd) * roll_cdf[-1]
                idx = roll.train_idx[np.minimum(np.searchsorted(roll_cdf, u), len(roll_cdf) - 1)]
                b = roll.batch(idx)
                b["adv"] = torch.from_numpy(roll_adv[sorted_rows(roll, idx)].astype(np.float32))
                parts.append(b)
            b = {key: torch.cat([p[key] for p in parts]) for key in parts[0]}
            b["n_demo"] = torch.tensor(nd)
            q.put({key: v.pin_memory() for key, v in b.items()} if pin else b)

    for k in range(workers):
        threading.Thread(target=work, args=(k,), daemon=True).start()
    while True:
        yield q.get()


def token_mask(adv: torch.Tensor, p0: float, p1: float, amax: float) -> torch.Tensor:
    """pi_modified._compute_advantage_token (training): off when adv < 0; when adv >= 0 off with probability
    (1 - t) p0 + t p1, t = clip(adv / amax, 0, 1); on otherwise. -> float 0/1 [B]."""
    t = (adv / amax).clamp(0.0, 1.0)
    p_neutral = (1.0 - t) * p0 + t * p1
    on = (adv >= 0) & (torch.rand(adv.shape, device=adv.device) >= p_neutral)
    return on.float()


@torch.no_grad()
def token_eval(model, roll, rows: dict, batch: int) -> dict:
    """Flow loss on held-out rollout rows with the token on and off (fixed noise and times per batch)."""
    model.expert.eval()
    out = {}
    for tag, idx in rows.items():
        if not len(idx):
            continue
        for on in (0, 1):
            ls = []
            for s in range(0, len(idx), batch):
                b = T.to_dev(roll.batch(idx[s:s + batch]))
                torch.manual_seed(2000 + s)
                adv = torch.full((len(b["task"]),), float(on), device=b["task"].device)
                with T.amp():
                    ls.append(float(model.loss(b["feats"], b["task"], b["state"], b["actions"], b["pad"], adv=adv)))
            out[f"rl_val_{tag}_token{'on' if on else 'off'}"] = float(np.mean(ls))
        out[f"rl_val_{tag}_gap"] = out[f"rl_val_{tag}_tokenon"] - out[f"rl_val_{tag}_tokenoff"]
    model.expert.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init-from", required=True, help="checkpoint dir (s3:// or local) with config.json + expert.pt")
    p.add_argument("--demo-cache", default="s3", help="'s3' (the variant's cache on $ROBORL_S3) or a local dir")
    p.add_argument("--rollout-root", required=True, help="dir of policy caches (vla/rl_prep.py), each with adv.npy")
    p.add_argument("--rollouts", required=True, help="comma-separated dir names under --rollout-root, oldest first")
    p.add_argument("--samples", type=float, default=1e6)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--lr-min", type=float, default=2.5e-6)
    p.add_argument("--adv-lr-mult", type=float, default=10.0, help="learning-rate multiplier of the new adv_vec")
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--demo-weight", type=float, default=0.5, help="flywheel demo_weight: a demo frame's mass")
    p.add_argument("--rollout-decay", type=float, default=0.8, help="flywheel rollout_decay per round of age")
    p.add_argument("--adv-clip", type=float, default=2.0, help="priority exp(clip(A~, -c, c)) (dataset advantage_clip)")
    p.add_argument("--neutral-at-zero", type=float, default=0.5)
    p.add_argument("--neutral-at-max", type=float, default=0.1)
    p.add_argument("--max-adv-for-neutral", type=float, default=2.0)
    p.add_argument("--ckpt-at", default="", help="extra checkpoints at these sample counts")
    p.add_argument("--eval-every", type=float, default=2.5e5)
    p.add_argument("--val-frames", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not (ON_CLOUD or a.smoke):
        sys.exit("training runs on Anyscale (anyscale/jobs/rl_round.sh); on the home PC use --smoke")
    T.DEV = a.device
    cuda = a.device.startswith("cuda")
    if a.smoke and cuda:
        torch.cuda.set_per_process_memory_fraction(0.25)
    if a.smoke:
        a.samples, a.batch, a.eval_every, a.val_frames, a.warmup = 160, 4, 80, 8, 5
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    init = fetch_init(a.init_from)
    icfg = json.loads((init / "config.json").read_text())
    variant = icfg.get("variant", "nano")
    if (icfg.get("expert") or {}).get("type") != "smolvla":
        raise SystemExit("the advantage token is implemented for the SmolVLA expert only")

    s3 = bucket = run_prefix = None
    if ON_CLOUD:
        import boto3

        s3 = boto3.client("s3")
        bucket, root = T.s3_parts(os.environ["ROBORL_S3"])
        run_prefix = f"{root}/vla/runs/{a.name}"
    base = "/mnt/local_storage" if os.path.isdir("/mnt/local_storage") else None
    if a.demo_cache == "s3":
        cache = T.fetch_cache(Path(tempfile.mkdtemp(prefix="vla_cache_", dir=base)), BACKBONES[variant].cache)
    else:
        cache = Path(a.demo_cache)
    out = Path(tempfile.mkdtemp(prefix=f"vla_run_{a.name}_", dir=base)) if ON_CLOUD else Path(a.rollout_root) / f"run_{a.name}"
    out.mkdir(parents=True, exist_ok=True)

    demos = T.Demos(cache, val_every=2 if a.smoke else 20, horizon=icfg["expert"]["horizon"], variant=variant)
    names = [x for x in a.rollouts.split(",") if x]
    rroot = Path(a.rollout_root)
    # a Demos over exactly the listed collects (oldest first), in Demos' own (sorted) order
    view = Path(tempfile.mkdtemp(prefix="rl_rollouts_", dir=base if ON_CLOUD else str(rroot)))
    for n in names:
        if not (rroot / n / "adv.npy").exists():
            raise SystemExit(f"{rroot / n}: no adv.npy (run vla/advantages.py for this round first)")
        (view / n).symlink_to((rroot / n).resolve())
    roll = T.Demos(view, val_every=2 if a.smoke else 20, horizon=icfg["expert"]["horizon"], variant=variant)
    age = {n: len(names) - 1 - i for i, n in enumerate(names)}
    roll_adv = np.concatenate([np.load(d / "adv.npy").astype(np.float64) for d in roll.dirs])
    assert len(roll_adv) == len(roll.state), (len(roll_adv), len(roll.state))
    strides = [int(json.loads((d / "meta.json").read_text()).get("stride", 1)) for d in roll.dirs]

    # ── data mass (flywheel.build_sources + dataset.py prioritisation) ──
    tr = roll.train_idx
    adv_tr = roll_adv[tr]
    fin = np.isfinite(adv_tr)
    w = np.where(fin, np.exp(np.clip(np.nan_to_num(adv_tr), -a.adv_clip, a.adv_clip)), 0.0)
    mix = {"demos": a.demo_weight * len(demos.train_idx)}
    var_tr = roll.var[tr]
    for v, d in enumerate(roll.dirs):
        m = var_tr == v
        frames = int(m.sum()) * strides[v]  # mass counts every frame of the collect, not only the stride-th
        mass = frames * a.rollout_decay ** age[d.name]
        if w[m].sum() > 0:
            w[m] *= mass / w[m].sum()
        mix[d.name] = mass
    total = sum(mix.values())
    shares = {k: round(v / total, 4) for k, v in mix.items()}
    p_demo = mix["demos"] / total
    roll_cdf = np.cumsum(w)
    if roll_cdf[-1] <= 0:
        raise SystemExit("no rollout frame with a finite advantage")
    log(f"demos: {len(demos.train_idx)} training frames; rollouts: {len(roll.dirs)} collects, {len(tr)} training rows "
        f"({fin.mean():.1%} with an advantage, {(adv_tr[fin] >= 0).mean():.1%} of those >= 0); draw shares {shares}")

    # ── model: the initial checkpoint + a zero advantage vector ──
    vlm = load_vlm("cuda", variant=variant) if cuda else load_vlm(a.device, dtype=torch.float32, variant=variant)
    ecfg = SmolExpertCfg(**{**icfg["expert"], "advantage": True})
    model = SmolVLA(vlm, load_tokenizer(icfg.get("vlm_revision", "main"), variant=variant), ecfg)
    sd = torch.load(init / "expert.pt", map_location="cpu")
    missing, unexpected = model.expert.load_state_dict(sd, strict=False)
    if unexpected or set(missing) - {"adv_vec"}:
        raise SystemExit(f"init checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    log(f"expert from {a.init_from} ({'new' if missing else 'its'} advantage vector)")
    model.expert.to(a.device).train()
    adv_p = [model.expert.adv_vec]
    rest = [q for n_, q in model.expert.named_parameters() if n_ != "adv_vec" and q.requires_grad]
    opt = torch.optim.AdamW([{"params": rest, "mult": 1.0}, {"params": adv_p, "mult": a.adv_lr_mult}], lr=a.lr,
                            betas=(0.9, 0.95), weight_decay=0.0, fused=True if cuda else None)
    params = rest + adv_p
    steps = int(math.ceil(a.samples / a.batch))

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        f = min(1.0, (step - a.warmup) / max(1, steps - a.warmup))
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * f))

    # held-out rows: demos as train.py; rollouts split by the sign of A~
    rng = np.random.default_rng(1)
    val = np.sort(rng.choice(demos.val_idx, min(a.val_frames, len(demos.val_idx)), replace=False))
    rv = roll.val_idx[np.isfinite(roll_adv[roll.val_idx])]
    rv_rows = {}
    for tag, m in (("pos", roll_adv[rv] >= 0), ("neg", roll_adv[rv] < 0)):
        c = rv[m]
        rv_rows[tag] = np.sort(rng.choice(c, min(a.val_frames // 2, len(c)), replace=False)) if len(c) else c

    run_info = dict(icfg, name=a.name, expert=model.config(), commit=os.environ.get("GIT_COMMIT", ""),
                    rl=dict(round=a.round, init_from=a.init_from, init_name=icfg.get("name"), args=vars(a),
                            rollouts=names, age=age, strides=dict(zip([d.name for d in roll.dirs], strides)),
                            draw_shares=shares, demo_train_frames=int(len(demos.train_idx)),
                            rollout_train_rows=int(len(tr)), rollout_rows_with_adv=int(fin.sum()),
                            rollout_frac_positive=float((adv_tr[fin] >= 0).mean()),
                            token="adv_vec added to the action tokens after the time MLP (vla/smolvla.py)",
                            recipe="RoboEvalSolution 05b530d: pi_modified advantage token, flywheel demo_advantage -1, "
                                   "dataset exp(clip(A)) priority"))
    for k in ("step", "samples", "weights"):
        run_info.pop(k, None)
    metrics_f = (out / "metrics.jsonl").open("a")

    def record(row):
        metrics_f.write(json.dumps(row) + "\n")
        metrics_f.flush()
        log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    def upload(path: Path, key: str):
        if s3:
            s3.upload_file(str(path), bucket, f"{run_prefix}/{key}")

    def save(step):
        d = out / f"ckpt_{step * a.batch // 1000:06d}k"
        d.mkdir(exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in model.expert.state_dict().items()}, d / "expert.pt")
        (d / "config.json").write_text(json.dumps(dict(run_info, step=step, samples=step * a.batch, weights="raw"),
                                                  indent=1, default=str))
        for f in d.iterdir():
            upload(f, f"{d.name}/{f.name}")
        upload(out / "metrics.jsonl", "metrics.jsonl")
        log(f"checkpoint {d.name}" + (f" -> s3://{bucket}/{run_prefix}/{d.name}/" if s3 else f" -> {d}"))
        return d

    def evaluate_all(step, seen):
        # held-out metrics use fixed seeds; the training stream of noise, flow times and token draws continues after
        rs = torch.get_rng_state(), torch.cuda.get_rng_state() if cuda else None
        row = dict(step=step, samples=seen, **T.evaluate(model, demos, val, a.batch))
        row.update(token_eval(model, roll, rv_rows, a.batch))
        row["adv_vec_norm"] = float(model.expert.adv_vec.detach().norm())
        torch.set_rng_state(rs[0])
        if cuda:
            torch.cuda.set_rng_state(rs[1])
        record(row)

    ckpt_steps = {int(float(x) / a.batch) for x in a.ckpt_at.split(",") if x} | {steps}
    eval_steps = max(1, int(a.eval_every / a.batch))
    log(f"training for {steps} steps x {a.batch} = {steps * a.batch / 1e6:.2f}M samples, lr {a.lr} -> {a.lr_min} "
        f"(adv_vec x{a.adv_lr_mult})")
    evaluate_all(0, 0)
    data = mixed_loader(demos, roll, p_demo, roll_cdf, roll_adv, a.batch, a.seed, pin=cuda)
    t0, seen, ema, on_frac, nd_sum = time.time(), 0, None, 0.0, 0
    t_last, s_last = t0, 0
    for step in range(1, steps + 1):
        b = next(data)
        nd_sum += int(b.pop("n_demo"))
        b = T.to_dev(b)
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step - 1) * gr["mult"]
        mask = token_mask(b["adv"], a.neutral_at_zero, a.neutral_at_max, a.max_adv_for_neutral)
        on_frac += float(mask.mean()) if step % 25 == 0 else 0.0
        with T.amp():
            loss = model.loss(b["feats"], b["task"], b["state"], b["actions"], b["pad"], adv=mask)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += a.batch
        lv = float(loss.detach()) if step % 25 == 0 or a.smoke else None
        if lv is not None:
            ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        if step % (10 if a.smoke else 200) == 0:
            now = time.time()
            k = max(1, step // 25 - (step - (10 if a.smoke else 200)) // 25)
            record(dict(step=step, samples=seen, train_loss=ema, lr=lr_at(step - 1), grad_norm=float(gn),
                        demo_share=nd_sum / seen, token_on=on_frac / k, samples_per_s=(seen - s_last) / (now - t_last),
                        hours=(now - t0) / 3600))
            t_last, s_last, on_frac = now, seen, 0.0
        if step % eval_steps == 0 or step == steps:
            evaluate_all(step, seen)
        if step in ckpt_steps:
            save(step)
    (out / "rl_info.json").write_text(json.dumps(run_info["rl"], indent=1, default=str))
    upload(out / "rl_info.json", "rl_info.json")
    log(f"DONE {steps} steps, {seen / 1e6:.2f}M samples in {(time.time() - t0) / 3600:.2f} h; "
        + (f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if cuda else f"device {a.device}"))
    if a.smoke:
        print(f"SMOKE OK: {out}")


if __name__ == "__main__":
    main()
