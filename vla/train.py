"""Behaviour cloning of the small VLA on the RoboEval demos: only the action expert trains, on cached image features.

    # cloud (Anyscale L4): cache from S3 -> local disk, train, checkpoints + metrics -> $ROBORL_S3/vla/runs/<name>/
    .venv/bin/python anyscale/submit.py vla-train --instance g6.xlarge --hours 7 \
        --pip torch==2.9.0,transformers==4.57.1,boto3,scipy -- python vla/train.py --name nano_bc1 --samples 3e6
    # the next size up: --variant micro16 (SmolVLM2-500M, first 16 LM layers; its own feature cache, see vla/common.py)
    # home PC smoke test on the local smoke cache (tiny, <1/4 of the GPU), or on the CPU (fp32, no GPU at all):
    ../.venv-vla/bin/python vla/train.py --smoke --cache /path/to/scratch/cache --name smoke
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 ../.venv-vla/bin/python vla/train.py --smoke --device cpu \
        --cache /path/to/scratch/cache --name smoke_h2 --horizon 2

What one step does (the supervised-learning view): sample 64 demo frames; inputs = cached image tokens of 3 cameras
+ the task's instruction + the robot state; target = the next 30 actions. The frozen language model reads the
prefix (forward only); the expert learns, by flow matching, to turn noise into that action chunk. 5% of episodes
are held out: the validation flow loss uses fixed noise and times (comparable across checkpoints), and the
"sampled action error" runs the full 10-step sampler, like the policy does in the simulator.

Backbone (--variant, default nano): the frozen VLM, the expert's shape (model.expert_cfg) and the feature cache
($ROBORL_S3/<common.BACKBONES[variant].cache>, or a local --cache built by cache_features.py --variant <same>; a cache
of another variant is refused). Saved as config.json's "variant"; every script that loads the checkpoint reads it.

Expert type (--expert, default adaln): adaln = model.py's Expert (every run before the SmolVLA expert); smolvla = a copy
of SmolVLA's action expert and how SmolVLA feeds it (vla/smolvla.py; --variant micro16 only), started from
lerobot/smolvla_base's expert (--expert-init smolvla_base: 16 layers, final norm and time MLP; state/action projections
fresh) or from scratch (--expert-init scratch). Saved in config.json's "expert" dict (type, init, init_revision); the
loaders rebuild the model from it (model.build_vla). adaln runs are unchanged, bit for bit.

Chunk length (experiment E5): --horizon H (default 30) trains a model that predicts H actions; the targets and pad masks
are the first H steps of the cached 30-step chunks (the "cumulative" representation is relative to the chunk start, so a
prefix of a chunk is the H-step chunk; no re-caching). H is saved as config.json's expert.horizon. The training frames
and held-out frames are the same for every H, and H = 30 draws the same random numbers as before (bit-identical runs).
Held-out metrics (evaluate) at 1-based chunk steps:
  val_loss             flow loss over the H steps (an average over H steps: compare it across H with care)
  *_exec               at step min(8, H): what one policy call executes at the usual replan 8 (all of it when H < 8)
  pos_err_mm_last      at step H, the end of the chunk
  *_step8              = *_exec, logged when H >= 8 (the keys of every run before E5)
  pos_err_mm_step30    = pos_err_mm_last, logged when H = 30
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla.common import BACKBONES, CAMERAS, HORIZON, TOKENS_PER_CAM, VARIANT, load_tokenizer, load_vlm  # noqa: E402
from vla.model import VLA, expert_cfg  # noqa: E402

ON_CLOUD = os.environ.get("ROBORL_ON_ANYSCALE") == "1"
SMALL = ("state", "actions", "pad", "episode", "frame", "task", "instr")
# evaluate() seeds torch's global RNG (fixed noise and flow times for comparable held-out losses). Up to aded47a that
# also reset the TRAINING noise/time stream after every evaluation, so the same sequence of draws repeats every
# --eval-every samples (paired with different frames). Kept as the default so lever-study arms stay comparable with
# their reference runs; --independent-eval-rng restores the training RNG after each evaluation.
INDEPENDENT_EVAL_RNG = False
DEV = "cuda"  # --device; "cpu" runs everything in fp32 without autocast (home-PC smoke tests without the GPU)


def amp():
    """bf16 autocast on the GPU (as every run so far), nothing on the CPU."""
    return torch.autocast("cuda", dtype=torch.bfloat16) if DEV.startswith("cuda") else contextlib.nullcontext()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def s3_parts(uri: str) -> tuple[str, str]:
    b, _, k = uri.removeprefix("s3://").partition("/")
    return b, k.rstrip("/")


def fetch_cache(dest: Path, cache: str = BACKBONES[VARIANT].cache) -> Path:
    """Copy every finished variation of $ROBORL_S3/<cache> (vla/cache/v1 = nano's) to local disk (parallel ranged
    downloads)."""
    import boto3
    from boto3.s3.transfer import TransferConfig

    s3 = boto3.client("s3")
    bucket, prefix = s3_parts(os.environ["ROBORL_S3"])
    prefix += f"/{cache}/"
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [(o["Key"], o["Size"]) for o in page.get("Contents", [])]
    done = {k.split("/")[-2] for k, _ in keys if k.endswith("/meta.json")}
    keys = [(k, s) for k, s in keys if k.split("/")[-2] in done]
    total = sum(s for _, s in keys)
    free = shutil.disk_usage(dest).free
    log(f"cache: {len(done)} variations, {total / 1e9:.1f} GB to {dest} ({free / 1e9:.0f} GB free)")
    if total > 0.95 * free:
        sys.exit(f"not enough local disk: need {total / 1e9:.0f} GB, have {free / 1e9:.0f} GB")
    cfg = TransferConfig(multipart_chunksize=64 << 20, max_concurrency=8)
    t0 = time.time()

    def get(item):
        k, _ = item
        out = dest / k[len(prefix):]
        out.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, k, str(out), Config=cfg)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, sorted(keys, key=lambda x: -x[1])))
    log(f"cache downloaded in {time.time() - t0:.0f}s ({total / 1e6 / max(time.time() - t0, 1):.0f} MB/s)")
    return dest


def fetch_extra(spec: str, base: str | None) -> Path:
    """An --extra-cache entry -> a local dir of variation dirs: a local dir as is; an s3:// prefix, or a key relative
    to $ROBORL_S3 (e.g. vla/cache/v1_micro16_scripted), copied to a new local dir vla_cache_extra_* (every variation
    dir with a meta.json, i.e. complete; train_eval.sh deletes vla_cache_* before its evaluation)."""
    if Path(spec).is_dir():
        return Path(spec)
    import boto3

    if spec.startswith("s3://"):
        bucket, prefix = s3_parts(spec)
    else:
        bucket, root = s3_parts(os.environ["ROBORL_S3"])
        prefix = f"{root}/{spec.strip('/')}"
    dest = Path(tempfile.mkdtemp(prefix="vla_cache_extra_", dir=base))
    s3 = boto3.client("s3")
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "/"):
        keys += [(o["Key"], o["Size"]) for o in page.get("Contents", [])]
    done = {k.split("/")[-2] for k, _ in keys if k.endswith("/meta.json")}
    keys = [(k, sz) for k, sz in keys if k.split("/")[-2] in done and k.count("/") == prefix.count("/") + 2]
    total = sum(sz for _, sz in keys)
    free = shutil.disk_usage(dest).free
    log(f"extra cache s3://{bucket}/{prefix}: {len(done)} variations, {total / 1e9:.1f} GB ({free / 1e9:.0f} GB free)")
    if not keys:
        sys.exit(f"--extra-cache {spec}: no complete variation dirs")
    if total > 0.95 * free:
        sys.exit(f"not enough local disk for the extra cache: need {total / 1e9:.0f} GB, have {free / 1e9:.0f} GB")
    from boto3.s3.transfer import TransferConfig

    cfg = TransferConfig(multipart_chunksize=64 << 20, max_concurrency=8)

    def get(item):
        k, _ = item
        out = dest / k[len(prefix) + 1:]
        out.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, k, str(out), Config=cfg)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, sorted(keys, key=lambda x: -x[1])))
    return dest


class Demos:
    """All cached variations: features stay memory-mapped on disk; states, actions and ids are loaded in RAM."""

    def __init__(self, root: Path, val_every: int = 20, horizon: int = HORIZON, variant: str = VARIANT):
        self.dirs = sorted(d for d in root.iterdir() if (d / "meta.json").exists())
        bb = BACKBONES[variant]
        for d in self.dirs:  # a cache of another backbone is never read (caches before variants are nano's)
            meta = json.loads((d / "meta.json").read_text())
            got = (meta.get("variant", "nano"), meta.get("model"))
            if got != (variant, bb.vlm_id):
                raise SystemExit(f"{d}: a cache of {got}, not of --variant {variant} ({bb.vlm_id})")
        self.feats = [np.load(d / "feats.npy", mmap_mode="r") for d in self.dirs]
        self.width = bb.width  # image token width
        bad = [d.name for d, f in zip(self.dirs, self.feats) if f.shape[1:] != (len(CAMERAS), TOKENS_PER_CAM, bb.width)]
        if bad:
            raise SystemExit(f"feats.npy of {bad} are not [N, {len(CAMERAS)}, {TOKENS_PER_CAM}, {bb.width}]")
        parts = {k: [np.load(d / f"{k}.npy") for d in self.dirs] for k in SMALL}
        self.var = np.concatenate([np.full(len(p), i, np.int16) for i, p in enumerate(parts["state"])])
        self.row = np.concatenate([np.arange(len(p)) for p in parts["state"]])
        for k, v in parts.items():
            setattr(self, k, np.concatenate(v))
        # held-out episodes: every `val_every`-th episode in the GLOBAL order of (variation, episode) keys, i.e. index
        # % val_every == val_every // 2 over all 3,060 episodes, never trained on (2-9 per variation, 153 in total)
        ep_key = self.var.astype(np.int64) * 100_000 + self.episode
        uniq, inv = np.unique(ep_key, return_inverse=True)
        val_ep = (np.arange(len(uniq)) % val_every) == (val_every // 2)
        usable = ~self.pad.all(1)  # the last frame of an episode has no future actions
        self.val_idx = np.flatnonzero(val_ep[inv] & usable)
        self.train_idx = np.flatnonzero(~val_ep[inv] & usable)
        self.n_episodes, self.n_val_episodes = len(uniq), int(val_ep.sum())
        # chunk length H <= the cached length: targets and pad = the first H steps of each cached chunk. The frames
        # above are the same for every H (pad runs False then True along a chunk, so the first step decides).
        if not 1 <= horizon <= self.actions.shape[1]:
            raise SystemExit(f"--horizon {horizon}: the cache holds {self.actions.shape[1]}-step chunks")
        if horizon < self.actions.shape[1]:
            self.actions = np.ascontiguousarray(self.actions[:, :horizon])
            self.pad = np.ascontiguousarray(self.pad[:, :horizon])
        # optional per-row demo reward (reward.npy, added to the cache later; > 0 from the first success row on)
        rew = [np.load(d / "reward.npy") if (d / "reward.npy").exists() else None for d in self.dirs]
        self.reward = None if any(r is None for r in rew) else np.concatenate(rew)
        self.p_train = None  # None = uniform over train_idx (the pilot's sampler)
        # --extra-cache (add_extra): the normalisation stays the demos' (stats_idx) and so do the held-out frames
        self.stats_idx = self.train_idx
        self.row_weight = None  # per-row sampling multiplier (None = 1 everywhere)
        self.extra = None

    def add_extra(self, roots: list, weight: float = 1.0, variant: str = VARIANT) -> dict:
        """More variation dirs (vla/cache_stores.py: the scripted demos, rollouts), trained on with the demos.
        Train-only: val_idx (the demos' held-out episodes) and the normalisation statistics (stats_idx = the demos'
        training frames) stay exactly what they are without them. weight multiplies their frames' sampling weight
        relative to a demo frame (1 = every frame drawn alike, i.e. pooled by frames)."""
        bb = BACKBONES[variant]
        dirs = [d for r in roots for d in sorted(Path(r).iterdir()) if (d / "meta.json").exists()]
        if not dirs:
            raise SystemExit(f"--extra-cache {[str(r) for r in roots]}: no variation dirs with a meta.json")
        for d in dirs:
            meta = json.loads((d / "meta.json").read_text())
            got = (meta.get("variant", "nano"), meta.get("model"))
            if got != (variant, bb.vlm_id):
                raise SystemExit(f"{d}: a cache of {got}, not of --variant {variant} ({bb.vlm_id})")
        feats = [np.load(d / "feats.npy", mmap_mode="r") for d in dirs]
        bad = [d.name for d, f in zip(dirs, feats) if f.shape[1:] != (len(CAMERAS), TOKENS_PER_CAM, bb.width)]
        if bad:
            raise SystemExit(f"feats.npy of {bad} are not [N, {len(CAMERAS)}, {TOKENS_PER_CAM}, {bb.width}]")
        parts = {k: [np.load(d / f"{k}.npy") for d in dirs] for k in SMALL}
        H = self.actions.shape[1]
        parts["actions"] = [np.ascontiguousarray(p[:, :H]) for p in parts["actions"]]
        parts["pad"] = [np.ascontiguousarray(p[:, :H]) for p in parts["pad"]]
        n0, v0 = len(self.state), len(self.dirs)
        var = np.concatenate([np.full(len(p), v0 + i, np.int16) for i, p in enumerate(parts["state"])])
        row = np.concatenate([np.arange(len(p)) for p in parts["state"]])
        self.dirs, self.feats = self.dirs + dirs, self.feats + feats
        self.var, self.row = np.concatenate([self.var, var]), np.concatenate([self.row, row])
        for k, v in parts.items():
            setattr(self, k, np.concatenate([getattr(self, k)] + v))
        n_new = len(self.state) - n0
        usable = ~self.pad[n0:].all(1)
        self.train_idx = np.concatenate([self.train_idx, n0 + np.flatnonzero(usable)])
        if self.reward is not None:  # (trim_after_success) extra episodes are never trimmed
            self.reward = np.concatenate([self.reward, np.zeros(n_new, self.reward.dtype)])
        self.row_weight = np.ones(len(self.state))
        self.row_weight[n0:] = weight
        ep_key = var.astype(np.int64) * 100_000 + self.episode[n0:]
        self.extra = dict(dirs=[str(d) for d in dirs], frames=int(n_new), train_frames=int(usable.sum()),
                          episodes=int(len(np.unique(ep_key))), weight=float(weight),
                          sources=sorted({str(json.loads((d / "meta.json").read_text()).get("source", "?"))
                                          for d in dirs}))
        return self.extra

    def _family_layout(self, d: Path) -> tuple[str, str]:
        """(family, layout) of a variation dir from its name; an extra dir whose name is no variation name (e.g. a
        rollout cache mixing families) counts as the evaluation layout PositionAndOrientation of its meta family."""
        from vla import action_repr as ar

        try:
            f, l = ar.split_variation_name(d.name)
            return f, l or "base"
        except ValueError:
            return json.loads((d / "meta.json").read_text()).get("family", "mixed"), "PositionAndOrientation"

    def set_weights(self, layout_weights: dict, task_balance: float, trim_after_success: bool) -> dict:
        """The 1st-place solution's frame weighting (RoboEvalSolution src/roboeval_solution/data/dataset.py
        SamplingConfig), each part switchable so a lever-study arm can isolate it:
          layout_weights      multiplier per object layout, e.g. {"PositionAndOrientation": 2.0} (the eval's layout)
          task_balance        family weight ∝ (training frames of the family) ** -task_balance (0 = by frames,
                              1 = every task equal; the solution uses 0.5)
          trim_after_success  drop rows after a demo's first success, keeping the last decision that leads to it
                              (the solution's rule: reward at row r is the reward after a_{r-1}, so the success state is
                              row r-1 and the last useful anchor is r-2)
        Returns the resulting share of training draws per layout and per family (logged and saved in run_info)."""
        from vla import action_repr as ar

        fam_lay = [self._family_layout(d) for d in self.dirs]
        # family per row from task.npy (= the dir's family for every demo dir; a rollout cache may mix families)
        fam_of = self.task.astype(np.int64)
        lay_names = sorted({l for _, l in fam_lay})
        lay_of = np.array([lay_names.index(l) for _, l in fam_lay])[self.var]
        w = np.zeros(len(self.var))
        w[self.train_idx] = 1.0
        if trim_after_success:
            if self.reward is None:
                raise SystemExit("trim_after_success needs reward.npy in every cache variation")
            keep = np.ones(len(self.var), bool)
            key = self.var.astype(np.int64) * 100_000 + self.episode
            starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
            ends = np.r_[starts[1:], len(key)]
            for st, en in zip(starts, ends):
                hit = np.flatnonzero(self.reward[st:en] > 0)
                if len(hit):
                    keep[st + max(hit[0] - 1, 0):en] = False  # rows after the last anchor r-2
            w *= keep
        if task_balance:
            frames = np.bincount(fam_of[self.train_idx], minlength=fam_of.max() + 1).astype(float)
            w *= (np.maximum(frames, 1.0) ** -task_balance)[fam_of]
        for lay, m in layout_weights.items():
            if lay not in lay_names:
                log(f"layout weight {lay}={m} ignored: no such layout in the cache ({lay_names})")
                continue
            w *= np.where(lay_of == lay_names.index(lay), m, 1.0)
        if self.row_weight is not None:  # add_extra's weight on the extra dirs' frames
            w *= self.row_weight
        p = w[self.train_idx]
        self.p_train = p / p.sum()
        share = lambda ids, names: {n: round(float(self.p_train[ids[self.train_idx] == i].sum()), 4)  # noqa: E731
                                    for i, n in enumerate(names)}
        return dict(layout=share(lay_of, lay_names), family=share(fam_of, list(ar.TASK_FAMILIES)),
                    frames_with_weight=int((p > 0).sum()))

    def stats(self):
        """Normalisation from the training frames: state mean/std per dim, action mean/std per (step, dim). With
        --extra-cache: the demos' training frames only (stats_idx), so the normalisation is the reference run's."""
        idx = self.stats_idx
        s = self.state[idx]
        a = self.actions[idx]
        keep = ~self.pad[idx]
        w = keep[..., None].astype(np.float64)
        am = (a * w).sum(0) / w.sum(0)
        asd = np.sqrt((((a - am) ** 2) * w).sum(0) / w.sum(0))
        clamp = lambda x: np.maximum(x, 1e-3)  # noqa: E731  (constant dims would divide by ~0)
        return dict(state_mean=s.mean(0), state_std=clamp(s.std(0)), act_mean=am, act_std=clamp(asd))

    def batch(self, idx: np.ndarray):
        order = np.argsort(self.var[idx].astype(np.int64) * 10_000_000 + self.row[idx])  # sequential-ish disk reads
        idx = idx[order]
        feats = np.empty((len(idx), len(CAMERAS), TOKENS_PER_CAM, self.width), np.float16)
        for v in np.unique(self.var[idx]):
            m = self.var[idx] == v
            feats[m] = self.feats[v][self.row[idx][m]]  # rows ascending within a variation (sorted above)
        return dict(feats=torch.from_numpy(feats.reshape(len(idx), -1, self.width)),
                    task=torch.from_numpy(self.task[idx].astype(np.int64)),
                    state=torch.from_numpy(self.state[idx]), actions=torch.from_numpy(self.actions[idx]),
                    pad=torch.from_numpy(self.pad[idx]))


def loader(demos: Demos, batch: int, seed: int, depth: int = 8, workers: int = 3):
    """Background threads that keep `depth` random training batches ready (pinned, on the host)."""
    q: queue.Queue = queue.Queue(depth)

    def work(k):
        rng = np.random.default_rng(seed + k)
        cdf = None if demos.p_train is None else np.cumsum(demos.p_train)
        while True:
            if cdf is None:  # uniform with replacement (the pilot's sampler)
                idx = rng.choice(demos.train_idx, batch)
            else:  # weighted with replacement
                idx = demos.train_idx[np.minimum(np.searchsorted(cdf, rng.random(batch) * cdf[-1]), len(cdf) - 1)]
            b = demos.batch(idx)
            q.put({key: v.pin_memory() for key, v in b.items()} if DEV.startswith("cuda") else b)

    for k in range(workers):
        threading.Thread(target=work, args=(k,), daemon=True).start()
    while True:
        yield q.get()


def to_dev(b, dev=None):
    return {k: v.to(dev or DEV, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def evaluate(model: VLA, demos: Demos, val: np.ndarray, batch: int) -> dict:
    """Held-out flow loss (fixed noise and times) and the error of fully sampled actions on held-out frames, at chunk
    step min(8, H) ("exec") and at step H ("last"); see the module docstring for the keys."""
    from vla import action_repr as ar

    model.expert.eval()
    cuda = DEV.startswith("cuda")
    # restored below when --independent-eval-rng
    rng_state = torch.get_rng_state(), torch.cuda.get_rng_state() if cuda else None
    g = torch.Generator(device=DEV).manual_seed(0)
    H = model.horizon
    # 0-based indices: step 8 (what one policy call executes at replan 8), or H if the chunk is shorter; step H
    e, last = min(8, H) - 1, H - 1
    losses, pos_e, pos_l, rot_e, grip_e = [], [], [], [], []
    for s in range(0, len(val), batch):
        b = to_dev(demos.batch(val[s:s + batch]))
        torch.manual_seed(1000 + s)  # same noise and flow times every evaluation
        with amp():
            losses.append(float(model.loss(b["feats"], b["task"], b["state"], b["actions"], b["pad"])))
            pred = model.sample(b["feats"], b["task"], b["state"], generator=g).float()
        tgt, ok = b["actions"], ~b["pad"]
        for (p0, p1, r0, r1) in ar.POSE_SLICES:  # per arm
            pos_e.append(((pred[:, e, p0:p1] - tgt[:, e, p0:p1]).norm(dim=-1))[ok[:, e]])
            pos_l.append(((pred[:, last, p0:p1] - tgt[:, last, p0:p1]).norm(dim=-1))[ok[:, last]])
            rot_e.append(((pred[:, e, r0:r1] - tgt[:, e, r0:r1]).norm(dim=-1))[ok[:, e]])
        grip_e.append(((pred[:, e, ar.GRIP] > 0.5) == (tgt[:, e, ar.GRIP] > 0.5)).float()[ok[:, e]].flatten())
    model.expert.train()
    if INDEPENDENT_EVAL_RNG:
        torch.set_rng_state(rng_state[0])
        if cuda:
            torch.cuda.set_rng_state(rng_state[1])
    cat = lambda xs: torch.cat(xs).float()  # noqa: E731
    m = dict(pos_err_mm_exec=1000 * float(cat(pos_e).mean()), pos_err_mm_last=1000 * float(cat(pos_l).mean()),
             rot_err_deg_exec=math.degrees(float(cat(rot_e).mean())), grip_acc_exec=float(cat(grip_e).mean()))
    out = dict(val_loss=float(np.mean(losses)))
    if H >= 8:  # the keys of every run before E5, in their order
        out["pos_err_mm_step8"] = m["pos_err_mm_exec"]
        if H == 30:
            out["pos_err_mm_step30"] = m["pos_err_mm_last"]
        out.update(rot_err_deg_step8=m["rot_err_deg_exec"], grip_acc_step8=m["grip_acc_exec"])
    return {**out, **m}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--variant", choices=tuple(BACKBONES), default=VARIANT,
                   help="backbone (vla/common.py BACKBONES): nano = SmolVLM2-256M; micro16 = SmolVLM2-500M, first 16 "
                        "LM layers. Sets the expert's shape and the cache; saved as config.json's variant")
    p.add_argument("--cache", default="s3",
                   help="'s3' = $ROBORL_S3/<the variant's cache> (nano: vla/cache/v1), or a local cache folder")
    p.add_argument("--samples", type=float, default=3e6, help="training samples (frames) seen in total")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-min", type=float, default=2.5e-6)
    p.add_argument("--warmup", type=int, default=1000, help="linear warm-up steps")
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="AdamW decoupled weight decay (default 0, as SmolVLA-style runs so far); its averaging timescale "
                        "is 1/(lr x wd) steps")
    p.add_argument("--ema", type=float, default=0.0,
                   help="keep an exponential moving average of the expert weights with this decay (e.g. 0.999 = ~1k "
                        "steps); every checkpoint is also saved as <ckpt>_ema/ and held-out metrics are logged for it "
                        "(prefixed ema_); 0 = off")
    p.add_argument("--schedule", choices=("cosine", "cooldown"), default="cosine",
                   help="cosine: warm-up, then cosine from --lr to --lr-min over the run. cooldown: warm-up to --lr, "
                        "then 1-sqrt decay to --lr-min (Hagele et al. 2024), for branching a cooldown off a checkpoint")
    p.add_argument("--init-from", default="",
                   help="start the expert from this checkpoint dir (local path or s3://.../ckpt_XXXXk/); weights only, "
                        "so AdamW's moments restart: keep a short --warmup")
    p.add_argument("--ckpt-at", default="0.5e6,1e6,2e6", help="extra checkpoints at these sample counts")
    p.add_argument("--eval-every", type=float, default=2.5e5, help="samples between held-out evaluations")
    p.add_argument("--val-frames", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layout-weight", action="append", default=[],
                   help="LAYOUT=W multiplies the sampling weight of a layout, e.g. PositionAndOrientation=2 (repeatable)")
    p.add_argument("--task-balance", type=float, default=0.0, help="family weight ∝ frames**-x (1st place: 0.5)")
    p.add_argument("--trim-after-success", action="store_true", help="never sample rows after a demo's first success")
    p.add_argument("--independent-eval-rng", action="store_true",
                   help="restore the training RNG after each held-out evaluation (default off: see INDEPENDENT_EVAL_RNG)")
    p.add_argument("--sampler", choices=("uniform", "winner"), default="uniform",
                   help="winner = the 1st-place weighting: PositionAndOrientation=2, --task-balance 0.5, trimmed")
    p.add_argument("--extra-cache", default="",
                   help="comma-separated extra caches trained on with the demos (vla/cache_stores.py dirs, e.g. the "
                   "scripted demos): local dirs, s3:// prefixes or keys under $ROBORL_S3; train-only (the held-out "
                   "frames and the normalisation stay the demos'); none = the run is unchanged, bit for bit")
    p.add_argument("--extra-weight", type=float, default=1.0,
                   help="sampling weight of an extra frame relative to a demo frame (1 = pooled by frames)")
    p.add_argument("--horizon", type=int, default=HORIZON,
                   help="action chunk length H the model predicts (1..30, steps at 20 Hz): targets = the first H steps "
                        "of the cached 30-step chunks; saved as config.json's expert.horizon (experiment E5)")
    p.add_argument("--expert", choices=("adaln", "smolvla"), default="adaln",
                   help="adaln = model.py's expert; smolvla = SmolVLA's expert and prefix layout (vla/smolvla.py, "
                        "--variant micro16 only). Saved as config.json's expert.type")
    p.add_argument("--expert-init", choices=("smolvla_base", "scratch"), default=None,
                   help="--expert smolvla only (required): start from lerobot/smolvla_base's expert (pinned revision; "
                        "state/action projections fresh) or from scratch (SmolVLA's own init)")
    p.add_argument("--device", default="cuda", help="cuda, or cpu (fp32, no autocast; home-PC smoke tests only)")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not (ON_CLOUD or a.smoke):
        sys.exit("training runs on Anyscale (see the docstring); on the home PC use --smoke")
    if a.expert == "smolvla" and (a.variant != "micro16" or a.expert_init is None):
        sys.exit("--expert smolvla needs --variant micro16 (SmolVLA's backbone) and --expert-init smolvla_base|scratch")
    if a.expert != "smolvla" and a.expert_init is not None:
        sys.exit("--expert-init is for --expert smolvla")
    global DEV
    DEV = a.device
    cuda = DEV.startswith("cuda")
    if a.smoke and cuda:
        torch.cuda.set_per_process_memory_fraction(0.25)
    if a.smoke:
        a.samples, a.batch, a.eval_every, a.val_frames, a.warmup, a.ckpt_at = 120, 4, 40, 8, 5, "60"
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.system("df -h /tmp /mnt/local_storage 2>/dev/null; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")

    s3 = bucket = run_prefix = None
    if ON_CLOUD:
        import boto3

        s3 = boto3.client("s3")
        bucket, root = s3_parts(os.environ["ROBORL_S3"])
        run_prefix = f"{root}/vla/runs/{a.name}"
    if a.cache == "s3":
        base = "/mnt/local_storage" if os.path.isdir("/mnt/local_storage") else None
        cache = fetch_cache(Path(tempfile.mkdtemp(prefix="vla_cache_", dir=base)), BACKBONES[a.variant].cache)
    else:
        cache = Path(a.cache)
    out = Path(tempfile.mkdtemp(prefix=f"vla_run_{a.name}_")) if ON_CLOUD else cache.parent / f"run_{a.name}"
    out.mkdir(parents=True, exist_ok=True)

    demos = Demos(cache, val_every=2 if a.smoke else 20, horizon=a.horizon, variant=a.variant)
    log(f"{len(demos.dirs)} variations, {demos.n_episodes} episodes ({demos.n_val_episodes} held out), "
        f"{len(demos.train_idx)} training frames, {len(demos.val_idx)} validation frames")
    if a.extra_cache:
        base = "/mnt/local_storage" if os.path.isdir("/mnt/local_storage") else None
        roots = [fetch_extra(x.strip(), base) for x in a.extra_cache.split(",") if x.strip()]
        extra = demos.add_extra(roots, a.extra_weight, a.variant)
        log(f"extra caches: {len(extra['dirs'])} variation dirs, {extra['episodes']} episodes, {extra['frames']} frames "
            f"({extra['train_frames']} trainable), sources {extra['sources']}, weight {a.extra_weight}")
    log(f"chunk length H = {a.horizon} ({a.horizon / 20:.2f} s at 20 Hz)")
    global INDEPENDENT_EVAL_RNG
    INDEPENDENT_EVAL_RNG = a.independent_eval_rng
    if a.sampler == "winner":
        a.layout_weight = a.layout_weight or ["PositionAndOrientation=2"]
        a.task_balance = a.task_balance or 0.5
        a.trim_after_success = True
    sampling = None
    if a.layout_weight or a.task_balance or a.trim_after_success or (a.extra_cache and a.extra_weight != 1.0):
        lw = {k: float(v) for k, v in (x.split("=", 1) for x in a.layout_weight)}
        sampling = demos.set_weights(lw, a.task_balance, a.trim_after_success)
        log(f"weighted sampler: {sampling}")
    if demos.extra is not None:
        n_dem = len(demos.stats_idx)
        if demos.p_train is None:
            share = 1.0 - n_dem / len(demos.train_idx)
        else:
            share = float(demos.p_train[n_dem:].sum())  # train_idx = the demos' training rows, then the extras'
        demos.extra["draw_share"] = round(share, 4)
        log(f"extra caches: {100 * share:.1f}% of training draws")
    rng = np.random.default_rng(1)
    val = np.sort(rng.choice(demos.val_idx, min(a.val_frames, len(demos.val_idx)), replace=False))

    bb = BACKBONES[a.variant]
    log(f"backbone {a.variant}: {bb.vlm_id}, first {bb.lm_layers} LM layers, width {bb.width}")
    vlm = load_vlm("cuda", variant=a.variant) if cuda else load_vlm(DEV, dtype=torch.float32, variant=a.variant)
    smolvla_base = None
    if a.expert == "smolvla":
        from vla.smolvla import SmolVLA, load_smolvla_base, smolvla_base_file, smolvla_cfg

        model = SmolVLA(vlm, load_tokenizer(variant=a.variant), smolvla_cfg(a.expert_init, a.horizon))
        if a.expert_init == "smolvla_base":
            sb_file = smolvla_base_file(model.expert.c.init_revision)
            smolvla_base = dict(load_smolvla_base(model.expert, sb_file), revision=model.expert.c.init_revision)
            log(f"expert from {smolvla_base['repo']}@{smolvla_base['revision'][:10]} ({sb_file}): "
                f"{smolvla_base['loaded_params'] / 1e6:.2f}M of {smolvla_base['total_params'] / 1e6:.2f}M params "
                f"({100 * smolvla_base['loaded_fraction']:.2f}%); fresh: {', '.join(smolvla_base['fresh'])}")
    else:
        model = VLA(vlm, load_tokenizer(variant=a.variant), expert_cfg(a.variant, a.horizon))
    for k, v in demos.stats().items():
        getattr(model.expert, k).copy_(torch.as_tensor(v, dtype=torch.float32))
    model.expert.to(DEV).train()
    params = [q for q in model.expert.parameters() if q.requires_grad]
    n_params = sum(q.numel() for q in params)
    if a.init_from:
        src = a.init_from.rstrip("/")
        if src.startswith("s3://"):
            b_, k_ = src[5:].split("/", 1)
            local = Path(tempfile.mkdtemp(prefix="vla_init_")) / "expert.pt"
            boto3.client("s3").download_file(b_, f"{k_}/expert.pt", str(local))
        else:
            local = Path(src) / "expert.pt"
        model.expert.load_state_dict(torch.load(local, map_location=DEV), strict=True)
        log(f"expert initialised from {a.init_from}")
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay,
                            fused=True if cuda else None)
    steps = int(math.ceil(a.samples / a.batch))

    def lr_at(step):  # linear warm-up, then cosine (SmolVLA's schedule) or 1-sqrt cooldown to lr_min
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        f = min(1.0, (step - a.warmup) / max(1, steps - a.warmup))
        if a.schedule == "cooldown":
            return a.lr_min + (a.lr - a.lr_min) * (1 - math.sqrt(f))
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * f))

    # EMA of the trainable weights (fp32), with the usual warm-up of the decay so early weights do not linger
    ema_w = [q.detach().clone().float() for q in params] if a.ema else None

    class swapped_in_ema:  # temporarily put the EMA weights into the model (evaluation, saving)
        def __enter__(self):
            self.raw = [q.detach().clone() for q in params]
            with torch.no_grad():
                for q, e in zip(params, ema_w):
                    q.copy_(e)

        def __exit__(self, *exc):
            with torch.no_grad():
                for q, r in zip(params, self.raw):
                    q.copy_(r)

    ckpt_steps = {int(float(x) / a.batch) for x in a.ckpt_at.split(",") if x} | {steps}
    eval_steps = max(1, int(a.eval_every / a.batch))
    from vla import common

    run_info = dict(name=a.name, args=vars(a), variant=a.variant, vlm=bb.vlm_id, vlm_revision=bb.revision,
                    lm_layers=bb.lm_layers, cameras=list(CAMERAS), instructions=common.INSTRUCTIONS,
                    horizon=model.horizon, expert=model.config(), trainable=n_params,
                    metric_steps=dict(exec=min(8, model.horizon), last=model.horizon),
                    variations=[d.name for d in demos.dirs], train_frames=int(len(demos.train_idx)),
                    val_frames=int(len(demos.val_idx)), sampling=sampling, commit=os.environ.get("GIT_COMMIT", ""))
    if demos.extra is not None:  # (absent without --extra-cache: config.json as before)
        run_info.update(extra_cache=demos.extra, demo_train_frames=int(len(demos.stats_idx)))
    if a.expert == "smolvla":  # (an adaln run's config.json gains only args.expert and args.expert_init)
        run_info.update(expert_type=a.expert, expert_init=a.expert_init, smolvla_base=smolvla_base,
                        instruction_layout="smolvla: instruction + newline, right-padded to 48 tokens")
    log(f"training {n_params / 1e6:.1f}M expert params for {steps} steps x {a.batch} = {steps * a.batch / 1e6:.2f}M samples")

    metrics_f = (out / "metrics.jsonl").open("a")

    def record(row):
        metrics_f.write(json.dumps(row) + "\n")
        metrics_f.flush()
        log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    def upload(path: Path, key: str):
        if s3:
            s3.upload_file(str(path), bucket, f"{run_prefix}/{key}")

    def save(step, suffix=""):
        d = out / f"ckpt_{step * a.batch // 1000:06d}k{suffix}"
        d.mkdir(exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in model.expert.state_dict().items()}, d / "expert.pt")
        (d / "config.json").write_text(json.dumps(dict(run_info, step=step, samples=step * a.batch,
                                                       weights="ema" if suffix else "raw"), indent=1))
        for f in d.iterdir():
            upload(f, f"{d.name}/{f.name}")
        upload(out / "metrics.jsonl", "metrics.jsonl")
        log(f"checkpoint {d.name}" + (f" -> s3://{bucket}/{run_prefix}/{d.name}/" if s3 else f" -> {d}"))

    row = dict(step=0, samples=0, **evaluate(model, demos, val, a.batch))
    record(row)
    data = loader(demos, a.batch, a.seed)
    t0, seen, ema = time.time(), 0, None
    t_last, s_last = t0, 0
    for step in range(1, steps + 1):
        b = to_dev(next(data))
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1)
        with amp():
            loss = model.loss(b["feats"], b["task"], b["state"], b["actions"], b["pad"])
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)  # read only when logged (no per-step sync)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ema_w is not None:
            d = min(a.ema, (1 + step) / (10 + step))
            torch._foreach_mul_(ema_w, d)
            torch._foreach_add_(ema_w, [q.detach().float() for q in params], alpha=1 - d)
        seen += a.batch
        lv = float(loss.detach()) if step % 25 == 0 or a.smoke else None
        if lv is not None:
            ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        if step % (10 if a.smoke else 200) == 0:
            now = time.time()
            record(dict(step=step, samples=seen, train_loss=ema, lr=lr_at(step - 1), grad_norm=float(gn),
                        samples_per_s=(seen - s_last) / (now - t_last), hours=(now - t0) / 3600))
            t_last, s_last = now, seen
        if step % eval_steps == 0 or step == steps:
            row = dict(step=step, samples=seen, **evaluate(model, demos, val, a.batch))
            if ema_w is not None:
                with swapped_in_ema():
                    row.update({f"ema_{k}": v for k, v in evaluate(model, demos, val, a.batch).items()})
                model.expert.train()
            record(row)
        if step in ckpt_steps:
            save(step)
            if ema_w is not None:
                with swapped_in_ema():
                    save(step, "_ema")
    log(f"DONE {steps} steps, {seen / 1e6:.2f}M samples in {(time.time() - t0) / 3600:.2f} h; "
        + (f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if cuda else f"device {DEV}"))
    if a.smoke:
        print(f"SMOKE OK: {out}")


if __name__ == "__main__":
    main()
