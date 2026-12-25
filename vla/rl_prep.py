"""Turn one RL collect (an eval_vla.sh run with UPLOAD_STORE_IMAGES=1) into the two caches an RL round reads, once:

    $ROBORL_S3/vla/rl/cache/<collect>/pooled/   every frame: 2x2-pooled image tokens [N, 12, 960] for the value model
                                                 (vla/value.py) + state, task, clock and the store bookkeeping
    $ROBORL_S3/vla/rl/cache/<collect>/policy/   every `stride`-th frame of each episode: a feature-cache variation dir
                                                 (vla/cache_features.py's format) for vla/train_rl.py, plus pooled_row.npy
                                                 (row -> pooled row, where the round's advantages are written)

Why two: the full features are 368 KB a frame (micro16), ~50 GB for a 640-episode collect, and a training node has
~227 GB of local disk, 152 GB of which the demo cache takes. The value model needs every frame (GAE reads V at t and
t + 1) but only a coarse summary of each image; the policy learns from every stride-th frame (consecutive frames are
50 ms apart; the policy replans every 8).

    # inside anyscale/jobs/rl_round.sh (Anyscale, GPU):
    python vla/rl_prep.py --collect smolvla_pt_6M_rl_r1_collect80 --stride 3
    # home PC smoke test on a local run dir (its stores/ with images), <1/4 of the GPU:
    ../.venv-vla/bin/python vla/rl_prep.py --smoke --collect-dir /path/to/run --out /path/to/rlcache --stride 3

Pooling: the connector's 64 tokens per camera are its 8 x 8 grid (row-major); each 4 x 4 block is averaged, giving
4 tokens per camera (head, left wrist, right wrist), 12 per frame, float16 (23 KB a frame).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla.cache_features import log, s3_parts  # noqa: E402
from vla.common import CAMERAS, TOKENS_PER_CAM  # noqa: E402

ON_CLOUD = os.environ.get("ROBORL_ON_ANYSCALE") == "1"
GRID, POOL = 8, 2  # 8 x 8 tokens per camera -> 2 x 2
N_TOK = len(CAMERAS) * POOL * POOL
BOOK = ("state", "task", "frame", "episode", "store_frame", "store_id", "store_episode")


def rl_prefix(collect: str) -> str:
    return f"{os.environ['ROBORL_S3'].rstrip('/')}/vla/rl/cache/{collect}"


def pool_tokens(feats: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """[N, 3, 64, W] -> [N, 12, W] float16: mean over each 4 x 4 block of every camera's 8 x 8 token grid."""
    N, C, T, W = feats.shape
    assert (C, T) == (len(CAMERAS), TOKENS_PER_CAM) and T == GRID * GRID, feats.shape
    out = np.empty((N, C * POOL * POOL, W), np.float16)
    k = GRID // POOL
    for b in range(0, N, chunk):
        x = np.asarray(feats[b:b + chunk], np.float32).reshape(-1, C, POOL, k, POOL, k, W)
        out[b:b + chunk] = x.mean((3, 5)).reshape(-1, C * POOL * POOL, W).astype(np.float16)
    return out


def split_cache(full: Path, pooled: Path, policy: Path, stride: int, store_names: list[str]) -> dict:
    """From a cache_stores.py dir of every frame: the pooled dir (every row) and the strided policy dir."""
    meta = json.loads((full / "meta.json").read_text())
    feats = np.load(full / "feats.npy", mmap_mode="r")
    small = {k: np.load(full / f"{k}.npy") for k in BOOK + ("actions", "pad", "instr")}
    # every episode's own clock (frame within the episode) decides the stride, so each episode keeps frame 0
    keep = np.flatnonzero(small["frame"] % stride == 0)
    for d in (pooled, policy):
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").unlink(missing_ok=True)
    t0 = time.time()
    np.save(pooled / "tokens.npy", pool_tokens(feats))
    for k in BOOK:
        np.save(pooled / f"{k}.npy", small[k])
    out = np.lib.format.open_memmap(policy / "feats.npy", mode="w+", dtype=np.float16,
                                    shape=(len(keep),) + feats.shape[1:])
    for b in range(0, len(keep), 2048):
        out[b:b + 2048] = feats[keep[b:b + 2048]]
    out.flush()
    del out
    for k in ("state", "actions", "pad", "episode", "frame", "task", "instr", "store_frame", "store_id",
              "store_episode"):
        np.save(policy / f"{k}.npy", small[k][keep])
    np.save(policy / "pooled_row.npy", keep.astype(np.int64))
    common = dict(meta, store_names=store_names, rows_full=int(len(small["frame"])), stride=stride)
    (pooled / "meta.json").write_text(json.dumps(dict(common, kind="pooled", tokens=N_TOK, frames=int(len(small["frame"])),
                                                      pool=f"{GRID}x{GRID} -> {POOL}x{POOL} per camera, mean"), indent=1))
    (policy / "meta.json").write_text(json.dumps(dict(common, kind="policy", frames=int(len(keep))), indent=1))
    log(f"split: {len(small['frame'])} frames -> pooled tokens, {len(keep)} policy rows (stride {stride}) in "
        f"{time.time() - t0:.0f}s")
    return common


def download(uri: str, dest: Path, exclude_images: bool = False) -> Path:
    import boto3
    from boto3.s3.transfer import TransferConfig

    s3 = boto3.client("s3")
    bucket, prefix = s3_parts(uri)
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "/"):
        keys += [o["Key"] for o in page.get("Contents", []) if not (exclude_images and "/images/" in o["Key"])]
    if not keys:
        raise SystemExit(f"nothing under {uri}")
    cfg = TransferConfig(multipart_chunksize=64 << 20, max_concurrency=8)
    from concurrent.futures import ThreadPoolExecutor

    def get(k):
        f = dest / k[len(prefix) + 1:]
        f.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, k, str(f), Config=cfg)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, keys))
    return dest


def upload(src: Path, uri: str) -> None:
    from vla.cache_stores import upload_dir

    upload_dir(src, uri.rstrip("/"))


def on_s3(uri: str) -> bool:
    import boto3

    bucket, key = s3_parts(uri)
    r = boto3.client("s3").list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    return bool(r.get("KeyCount"))


def store_dirs(stores: Path) -> list[Path]:
    return sorted(d for d in stores.iterdir() if (d / "meta.json").exists() and (d / "episodes.json").exists())


def prep(stores: Path, work: Path, stride: int, vlm, variant: str = "micro16", max_frames: int = 0) -> tuple[Path, Path]:
    """Encode every frame of the stores (cache_stores.encode_store, all stores in one dir), split into pooled + policy,
    delete the full features. Returns (pooled dir, policy dir)."""
    from vla.cache_stores import encode_store

    roots = store_dirs(stores)
    if not roots:
        raise SystemExit(f"{stores}: no stores")
    full, pooled, policy = work / "full", work / "pooled", work / "policy"
    info = encode_store(roots, full, vlm, variant=variant, max_frames=max_frames)
    log(f"encoded {info['frames']} frames, {info['episodes']} episodes from {len(roots)} stores in {info['seconds']:.0f}s "
        f"({info['frames'] / max(info['seconds'], 1e-6):.0f} frames/s)")
    split_cache(full, pooled, policy, stride, [r.name for r in roots])
    shutil.rmtree(full)
    return pooled, policy


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--collect", help="eval run name: $ROBORL_S3/vla/eval/<collect>/stores/ (with images)")
    g.add_argument("--collect-dir", help="local run dir with stores/ (smoke tests)")
    p.add_argument("--out", default="", help="local output dir (--collect-dir); --collect uploads to vla/rl/cache/")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--variant", default="micro16")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not (ON_CLOUD or a.smoke):
        sys.exit("runs on Anyscale (anyscale/jobs/rl_round.sh); on the home PC use --smoke on a few episodes")
    import torch

    from vla.common import load_vlm

    if a.smoke:
        torch.cuda.set_per_process_memory_fraction(0.25)
    if a.collect:
        dest = rl_prefix(a.collect)
        if on_s3(f"{dest}/policy/meta.json") and on_s3(f"{dest}/pooled/meta.json"):
            log(f"{a.collect}: already prepared ({dest}/)")
            return
        work = Path(tempfile.mkdtemp(prefix="rl_prep_", dir="/mnt/local_storage" if os.path.isdir(
            "/mnt/local_storage") else None))
        t0 = time.time()
        download(f"{os.environ['ROBORL_S3'].rstrip('/')}/vla/eval/{a.collect}/stores", work / "stores")
        log(f"stores downloaded in {time.time() - t0:.0f}s")
        stores = work / "stores"
    else:
        work = Path(a.out)
        stores = Path(a.collect_dir) / "stores"
    vlm = load_vlm("cuda", variant=a.variant)
    pooled, policy = prep(stores, work, a.stride, vlm, a.variant, a.max_frames)
    if a.collect:
        upload(pooled, f"{dest}/pooled")
        upload(policy, f"{dest}/policy")
        log(f"uploaded -> {dest}/")
        shutil.rmtree(work, ignore_errors=True)
    if a.smoke:
        print(f"SMOKE OK: {pooled} {policy}; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
