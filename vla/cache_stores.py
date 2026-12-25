"""Encode rbe_store_v1 stores (RoboEvalSolution's data/store.py, written by its scripts/rollout.py --record: our eval
jobs' rollouts and the privileged scripted demos of rollout.py --scripted) into feature-cache variation dirs in
vla/cache_features.py's format, so train.py reads them like the demos.

    # cloud (inside a job: anyscale/jobs/scripted_gen.sh, or an RL round's training job)
    python vla/cache_stores.py --variant micro16 --store <run>/stores/w00 --store <run>/stores/w01 \
        --out s3://<bucket>/<prefix>/vla/cache/v1_micro16_scripted/LiftPotPositionAndOrientation
    # home PC smoke test (a few episodes, <1/4 of the GPU):
    ../.venv-vla/bin/python vla/cache_stores.py --smoke --variant micro16 --store /path/to/stores/w00 --out /path/to/dir

API: encode_store(store_root, out_dir, vlm, batch=48, variant="micro16", max_frames=0) -> meta dict. store_root is one
store dir, or a list of them concatenated (in the order given) into one cache dir. --store also takes s3:// prefixes
(downloaded first; images/ included).

Files written into out_dir (cache_features.py's, plus the store bookkeeping):
  feats.npy        float16 [N, 3, 64, W]  connector output for head, left_wrist, right_wrist (W = 960 micro16)
  state.npy        float32 [N, 30]        make_state(store "state" [36] = obs proprioception, "state_gripper" [2])
  actions.npy      float32 [N, 30, 14]    the 30 actions from this frame's chunk start, cumulative (action_repr.to_model)
  pad.npy          bool    [N, 30]        steps past the episode's end (masked out of the loss)
  episode.npy      int32   [N]            the store's episode index (with several stores: a running episode number
                                          over them; store_id / store_episode give the store and its own index)
  frame.npy        int32   [N]            frame within the episode
  task.npy         int8    [N]            family id of each row's episode (a rollout store mixes families)
  instr.npy        int8    [N]            0 (rollouts use the canonical instruction)
  store_frame.npy  int64   [N]            row -> frame index inside its store (arrays/*.npy row)
  store_id.npy     int16   [N]            row -> index into meta.json "stores"
  store_episode.npy int32  [N]            row -> episode index inside its store
  meta.json        counts, cameras, variant, model, revision, width, shift per store, source, stores, timings

Observation / action alignment (the "shift"): the released demos hold the observation AFTER each action (shift 1:
the chunk for row t starts at action t + 1; cache_features.SHIFT); rollout.py's stores hold the observation BEFORE
action t (frame t = state and images, then actions[t] is executed: shift 0, the chunk starts at action t). The rule
is RoboEvalSolution's data/dataset.py _obs_action_shift: shift 1 only for stores converted from the released dataset
(meta info.source == "roboeval_ee_delta_20hz_scaled"). Checked numerically on scripted and demo data (see
~/data/learnrl/reports/roadmap/winner_small/build_scripted.md).

Images: rollout stores hold JPEG (quality 95) frames at the rollout resolution (256 px, what the policy sees at
evaluation); the demo cache was made from the dataset's PNGs. Both are decoded with PIL, then the same preprocess.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla import action_repr as ar  # noqa: E402
from vla.cache_features import decode, log, s3_parts  # noqa: E402
from vla.common import BACKBONES, CAMERAS, HORIZON, TOKENS_PER_CAM  # noqa: E402

ON_CLOUD = os.environ.get("ROBORL_ON_ANYSCALE") == "1"
DEMO_SOURCE = "roboeval_ee_delta_20hz_scaled"


def obs_action_shift(meta: dict) -> int:
    """1 for a store converted from the released demos (observation after the action), else 0 (rollout.py's stores:
    observation before the action). RoboEvalSolution data/dataset.py _obs_action_shift."""
    return 1 if (meta.get("info") or {}).get("source") == DEMO_SOURCE else 0


def chunks(actions: np.ndarray, ep_start: int, ep_end: int, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """cache_features.chunks with the shift as an argument (identical at shift 1): model-representation action chunks
    and pad masks for every row of one episode (rows ep_start..ep_end-1 of the store)."""
    n = ep_end - ep_start
    out = np.zeros((n, HORIZON, ar.ACTION_DIM), np.float32)
    pad = np.zeros((n, HORIZON), bool)
    for i in range(n):
        a0 = min(ep_start + i + shift, ep_end)
        hi = min(a0 + HORIZON, ep_end)
        raw = np.zeros((HORIZON, ar.ACTION_DIM), np.float32)
        raw[: hi - a0] = actions[a0:hi]
        if hi - a0 < HORIZON:  # past the end: hold the pose and the last gripper command, and mask it
            pad[i, hi - a0:] = True
            raw[hi - a0:, ar.GRIP] = actions[max(hi - 1, ep_start), ar.GRIP]
        out[i] = ar.to_model(raw)
    return out, pad


class Store:
    """Minimal reader of one rbe_store_v1 dir (numpy only): meta, episodes, the arrays we need, images by frame."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        if self.meta.get("format") != "rbe_store_v1":
            raise SystemExit(f"{root}: not an rbe_store_v1 store")
        self.episodes = json.loads((self.root / "episodes.json").read_text())
        self.n = int(self.meta["num_frames"])
        missing = [c for c in CAMERAS if c not in self.meta["cameras"]]
        if missing:
            raise SystemExit(f"{root}: no camera(s) {missing} (has {self.meta['cameras']})")
        self.arr = {k: np.load(self.root / "arrays" / f"{k}.npy", mmap_mode="r")[: self.n]
                    for k in ("state", "state_gripper", "actions")}
        self.shift = obs_action_shift(self.meta)
        self._mm, self._off = {}, {}

    def image_bytes(self, cam: str, frame: int) -> bytes:
        if cam not in self._mm:
            self._off[cam] = np.load(self.root / "images" / f"{cam}.offsets.npy")
            self._mm[cam] = np.memmap(self.root / "images" / f"{cam}.bin", dtype=np.uint8, mode="r")
        o = self._off[cam]
        return self._mm[cam][o[frame]: o[frame + 1]].tobytes()


def encode_store(store_root: Path | Sequence[Path], out_dir: Path, vlm, batch: int = 48, variant: str = "micro16",
                 max_frames: int = 0) -> dict:
    """Encode one store (or several, concatenated in order) into the cache variation dir out_dir; returns its meta.
    Every episode with at least one frame is kept (rollout stores carry failures too: filter later by episode)."""
    import torch

    from vla.common import image_features, preprocess

    roots = [Path(store_root)] if isinstance(store_root, (str, Path)) else [Path(r) for r in store_root]
    # a rollout worker that kept no episode leaves a store with no frames (and no arrays): skipped
    empty = [r for r in roots if not (r / "meta.json").exists() or
             int(json.loads((r / "meta.json").read_text()).get("num_frames", 0)) == 0]
    if empty:
        log(f"skipping {len(empty)} empty store(s): {[str(r) for r in empty]}")
    roots = [r for r in roots if r not in empty]
    bb = BACKBONES[variant]
    width = bb.width
    t0 = time.time()
    stores = [Store(r) for r in roots]
    # rows: every frame of every kept episode, episode-contiguous, store by store
    parts = {k: [] for k in ("state", "actions", "pad", "episode", "frame", "task", "store_frame", "store_id",
                             "store_episode")}
    sources, families, n_eps, total = set(), set(), 0, 0
    for si, st in enumerate(stores):
        sources.add((st.meta.get("info") or {}).get("source", "?"))
        for e in st.episodes:
            s, L = int(e["start"]), int(e["length"])
            if L <= 0:
                continue
            if max_frames and total >= max_frames:
                break
            fam = e["family"]
            families.add(fam)
            a, p = chunks(st.arr["actions"], s, s + L, st.shift)
            parts["state"].append(ar.make_state(st.arr["state"][s:s + L], st.arr["state_gripper"][s:s + L]))
            parts["actions"].append(a)
            parts["pad"].append(p)
            parts["episode"].append(np.full(L, n_eps if len(stores) > 1 else int(e["episode_index"]), np.int32))
            parts["frame"].append(np.arange(L, dtype=np.int32))
            parts["task"].append(np.full(L, ar.TASK_TO_ID[fam], np.int8))
            parts["store_frame"].append(np.arange(s, s + L, dtype=np.int64))
            parts["store_id"].append(np.full(L, si, np.int16))
            parts["store_episode"].append(np.full(L, int(e["episode_index"]), np.int32))
            n_eps += 1
            total += L
    if not total:
        raise SystemExit(f"{[str(r) for r in roots]}: no frames")
    cols = {k: np.concatenate(v) for k, v in parts.items()}
    if max_frames:
        cols = {k: v[:max_frames] for k, v in cols.items()}
    N = len(cols["state"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").unlink(missing_ok=True)  # meta.json last = complete
    feats = np.lib.format.open_memmap(out_dir / "feats.npy", mode="w+", dtype=np.float16,
                                      shape=(N, len(CAMERAS), TOKENS_PER_CAM, width))
    dev = next(vlm.parameters()).device
    absmax = 0.0
    pool = ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 1))  # PIL releases the GIL while decoding
    for b in range(0, N, batch):
        idx = np.arange(b, min(b + batch, N))
        blobs = [stores[cols["store_id"][i]].image_bytes(c, int(cols["store_frame"][i])) for i in idx for c in CAMERAS]
        frames = torch.from_numpy(np.stack(list(pool.map(decode, blobs)))).to(dev, non_blocking=True)
        with torch.no_grad():
            h = image_features(vlm, preprocess(frames))  # [n * 3, 64, width]
        absmax = max(absmax, float(h.abs().max()))
        feats[idx] = h.view(len(idx), len(CAMERAS), TOKENS_PER_CAM, width).half().cpu().numpy()
    pool.shutdown()
    feats.flush()
    del feats
    for k, v in cols.items():
        np.save(out_dir / f"{k}.npy", v)
    np.save(out_dir / "instr.npy", np.zeros(N, np.int8))
    fam = sorted(families)
    info = dict(variation=out_dir.name, family=fam[0] if len(fam) == 1 else "mixed", families=fam, frames=N,
                episodes=int(len(np.unique(cols["store_id"].astype(np.int64) * 1_000_000 + cols["store_episode"]))),
                cameras=list(CAMERAS), variant=variant, model=bb.vlm_id, revision=bb.revision, width=width,
                feats_absmax=absmax, shift=sorted({s.shift for s in stores}), horizon=HORIZON,
                source=sorted(sources)[0] if len(sources) == 1 else sorted(sources),
                image_format="jpeg q95 (rollout.py stores)" if 0 in {s.shift for s in stores} else "png",
                stores=[str(r) for r in roots], seconds=round(time.time() - t0, 1),
                commit=os.environ.get("GIT_COMMIT", ""))
    (out_dir / "meta.json").write_text(json.dumps(info, indent=1))
    return info


def fetch_s3_dir(uri: str, dest: Path) -> Path:
    """Download every object under the s3:// prefix `uri` into dest (keeping relative paths); returns dest."""
    import boto3

    s3 = boto3.client("s3")
    bucket, prefix = s3_parts(uri)
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "/"):
        for o in page.get("Contents", []):
            f = dest / o["Key"][len(prefix) + 1:]
            f.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, o["Key"], str(f))
            n += 1
    if not n:
        raise SystemExit(f"nothing under {uri}")
    return dest


def upload_dir(src: Path, uri: str) -> None:
    """Upload src's files to the s3:// prefix uri, meta.json last (its presence marks a complete variation dir)."""
    import boto3

    s3 = boto3.client("s3")
    bucket, prefix = s3_parts(uri)
    for f in sorted((f for f in src.iterdir() if f.is_file()), key=lambda f: f.name == "meta.json"):
        s3.upload_file(str(f), bucket, f"{prefix}/{f.name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--store", action="append", required=True,
                   help="store dir (meta.json + arrays/ + images/) or s3:// prefix of one; repeat to concatenate")
    p.add_argument("--out", required=True, help="local variation dir, or an s3:// prefix (written locally, uploaded)")
    p.add_argument("--variant", choices=tuple(BACKBONES), default="micro16")
    p.add_argument("--batch", type=int, default=48, help="frames per encoder batch (x3 cameras)")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="home PC: <1/4 of the GPU (keep the stores tiny)")
    a = p.parse_args()
    if not (ON_CLOUD or a.smoke):
        sys.exit("full runs go to Anyscale; on the home PC use --smoke on a few episodes")
    import torch

    from vla.common import load_vlm

    if a.smoke:
        torch.cuda.set_per_process_memory_fraction(0.25)
    work = Path(tempfile.mkdtemp(prefix="cache_stores_", dir="/mnt/local_storage" if os.path.isdir(
        "/mnt/local_storage") else None))
    try:
        roots = [fetch_s3_dir(s, work / f"store{i}") if s.startswith("s3://") else Path(s.removeprefix("file://"))
                 for i, s in enumerate(a.store)]
        if a.out.startswith("file://"):  # local tests of the job scripts (ROBORL_S3=file:///abs/dir)
            a.out = a.out[len("file://"):]
        out = work / "out" / Path(s3_parts(a.out)[1]).name if a.out.startswith("s3://") else Path(a.out)
        vlm = load_vlm("cuda", variant=a.variant)
        info = encode_store(roots, out, vlm, a.batch, a.variant, a.max_frames)
        log(f"{info['variation']}: {info['frames']} frames, {info['episodes']} episodes, "
            f"{info['frames'] / max(info['seconds'], 1e-6):.0f} frames/s, absmax {info['feats_absmax']:.0f}")
        if a.out.startswith("s3://"):
            upload_dir(out, a.out.rstrip("/"))
            log(f"uploaded {len(list(out.iterdir()))} files")
        if a.smoke:
            print(f"SMOKE OK: peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
