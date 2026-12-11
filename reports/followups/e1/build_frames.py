"""E1 offline analysis, step 1: the fixed frame set (held-out and training frames) with their cached image features.

    set -a; . .env; set +a
    CUDA_VISIBLE_DEVICES= ../.venv-vla/bin/python -I reports/followups/e1/build_frames.py \
        --cache ~/data/learnrl/reports/followups/e1/cache_v1 --out ~/data/learnrl/reports/followups/e1/frames

--cache holds every variation's small files of $ROBORL_S3/vla/cache/v1/<variation>/ (all but feats.npy, ~0.7 GB).
The held-out frames are exactly train.py's: Demos' episode split (every 20th episode in the global (variation,
episode) order, index % 20 == 10) and its 2048-frame sample (np.random.default_rng(1).choice(val_idx, 2048,
replace=False), sorted). The training frames are drawn the same way from train_idx (default_rng(1), 2048, sorted).
Only the feature rows of these 4096 frames are fetched from S3 (ranged GETs on feats.npy, ~0.9 GB), not the 92 GB cache.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SMALL = ("state", "actions", "pad", "episode", "frame", "task", "instr")
ROW_SHAPE = (3, 64, 576)  # cameras x tokens x width, float16
ROW_BYTES = int(np.prod(ROW_SHAPE)) * 2


def split(cache: Path, val_every: int = 20):
    """train.py's Demos index logic, without the features."""
    dirs = sorted(d for d in cache.iterdir() if (d / "meta.json").exists())
    parts = {k: [np.load(d / f"{k}.npy") for d in dirs] for k in SMALL}
    var = np.concatenate([np.full(len(p), i, np.int16) for i, p in enumerate(parts["state"])])
    row = np.concatenate([np.arange(len(p)) for p in parts["state"]])
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    ep_key = var.astype(np.int64) * 100_000 + cat["episode"]
    uniq, inv = np.unique(ep_key, return_inverse=True)
    val_ep = (np.arange(len(uniq)) % val_every) == (val_every // 2)
    usable = ~cat["pad"].all(1)
    val_idx = np.flatnonzero(val_ep[inv] & usable)
    train_idx = np.flatnonzero(~val_ep[inv] & usable)
    return dirs, var, row, cat, val_idx, train_idx, len(uniq), int(val_ep.sum())


def npy_offset(head: bytes) -> int:
    import io

    f = io.BytesIO(head)
    major, minor = np.lib.format.read_magic(f)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if major == 1 else
                             np.lib.format.read_array_header_2_0)(f)
    assert dtype == np.float16 and tuple(shape[1:]) == ROW_SHAPE and not fortran, (shape, dtype)
    return f.tell()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val-frames", type=int, default=2048)
    p.add_argument("--train-frames", type=int, default=2048)
    p.add_argument("--profile", default="ml")
    a = p.parse_args()
    cache, out = Path(a.cache).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dirs, var, row, cat, val_idx, train_idx, n_ep, n_val_ep = split(cache)
    print(f"{len(dirs)} variations, {n_ep} episodes ({n_val_ep} held out), {len(train_idx)} training frames, "
          f"{len(val_idx)} validation frames")
    val = np.sort(np.random.default_rng(1).choice(val_idx, min(a.val_frames, len(val_idx)), replace=False))
    trn = np.sort(np.random.default_rng(1).choice(train_idx, min(a.train_frames, len(train_idx)), replace=False))
    idx = np.concatenate([val, trn])
    is_val = np.r_[np.ones(len(val), bool), np.zeros(len(trn), bool)]

    import boto3

    s3 = boto3.Session(profile_name=a.profile).client("s3")
    bucket, _, root = os.environ["ROBORL_S3"].removeprefix("s3://").partition("/")
    root = root.rstrip("/") + "/vla/cache/v1"
    offsets = {}
    for v in np.unique(var[idx]):
        key = f"{root}/{dirs[v].name}/feats.npy"
        head = s3.get_object(Bucket=bucket, Key=key, Range="bytes=0-1023")["Body"].read()
        offsets[int(v)] = (key, npy_offset(head))
    feats = np.lib.format.open_memmap(out / "feats.npy", mode="w+", dtype=np.float16, shape=(len(idx), *ROW_SHAPE))

    def get(i):
        key, off = offsets[int(var[idx[i]])]
        lo = off + int(row[idx[i]]) * ROW_BYTES
        for attempt in range(5):
            try:
                b = s3.get_object(Bucket=bucket, Key=key, Range=f"bytes={lo}-{lo + ROW_BYTES - 1}")["Body"].read()
                assert len(b) == ROW_BYTES
                feats[i] = np.frombuffer(b, np.float16).reshape(ROW_SHAPE)
                return
            except Exception as e:  # noqa: BLE001
                if attempt == 4:
                    raise
                print("retry", i, type(e).__name__, flush=True)

    with ThreadPoolExecutor(32) as pool:
        for n, _ in enumerate(pool.map(get, range(len(idx)))):
            if n % 512 == 0:
                print(f"{n}/{len(idx)} rows", flush=True)
    feats.flush()
    np.savez(out / "frames.npz", global_idx=idx, is_val=is_val, var=var[idx], row=row[idx],
             **{k: cat[k][idx] for k in SMALL})
    (out / "frames.json").write_text(json.dumps(dict(
        variations=[d.name for d in dirs], n_val=int(len(val)), n_train=int(len(trn)), n_episodes=n_ep,
        n_val_episodes=n_val_ep, train_frames_total=int(len(train_idx)), val_frames_total=int(len(val_idx)),
        rule="held-out: sort(default_rng(1).choice(val_idx, 2048)); train: sort(default_rng(1).choice(train_idx, 2048))"),
        indent=1))
    print("absmax feats", float(np.abs(feats[:256].astype(np.float32)).max()), "->", out)


if __name__ == "__main__":
    sys.exit(main())
