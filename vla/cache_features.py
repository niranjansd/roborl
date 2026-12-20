"""Encode every RoboEval demo frame once with the frozen SmolVLM2 vision encoder + connector, and save the features
with the matching states and action chunks. Training then never runs the vision encoder (78-91% of a small VLA's
compute at 512 px, see the "Small-VLA benchmark" tab).

    # cloud (Anyscale L4, ~3 h): every variation -> $ROBORL_S3/vla/cache/v1/<variation>/
    .venv/bin/python anyscale/submit.py vla-cache --instance g6.xlarge --hours 5 \
        --pip torch==2.9.0,transformers==4.57.1,huggingface_hub,boto3,pyarrow,pandas,pillow,scipy \
        -- python vla/cache_features.py --out s3
    # home PC smoke test (tiny: one parquet file, 120 frames, <1/4 of the GPU), written to a local folder:
    ../.venv-vla/bin/python vla/cache_features.py --smoke --out /path/to/scratch/cache

--variant (default nano) picks the backbone (vla/common.py BACKBONES). Each variant has its own cache: on S3
$ROBORL_S3/<BACKBONES[variant].cache> (nano: vla/cache/v1, micro16: vla/cache/v1_micro16); locally, give each its own
--out. meta.json records the variant, and train.py refuses a cache of another one. Image tokens are the connector's
output, as wide as the LM: 576 (nano), 960 (micro16).

Per variation (e.g. LiftTrayPosition) it writes:
  feats.npy    float16 [N, 3, 64, W]    connector output for head, left_wrist, right_wrist (the LM's input tokens);
                                        W = the LM width, 576 nano / 960 micro16 (221,184 / 368,640 bytes per frame)
  state.npy    float32 [N, 30]          make_state(proprio, grippers): 14 arm joints, 2 grippers, 14 joint speeds
  actions.npy  float32 [N, 30, 14]      the next 30 actions in the cumulative representation (action_repr.to_model)
  pad.npy      bool    [N, 30]          steps past the episode's end (masked out of the loss)
  episode.npy, frame.npy int32 [N];  task.npy int8 [N] family id;  instr.npy int8 [N] paraphrase index
  meta.json    counts, cameras, variant, model, revision, width, timings
The demos store the observation AFTER each action (RoboEvalSolution's dataset.py, shift = 1), so the chunk for the
observation in row i starts at action i + 1.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla import action_repr as ar  # noqa: E402
from vla.common import BACKBONES, CAMERAS, HORIZON, TOKENS_PER_CAM, VARIANT  # noqa: E402

REPO = "helen9975/roboeval_ee_delta_20hz_scaled"
CAM_COL = {"head": "cam_head", "front": "cam_front", "external": "cam_external",
           "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
ON_CLOUD = os.environ.get("ROBORL_ON_ANYSCALE") == "1"
SHIFT = 1


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def variations() -> list[str]:
    from huggingface_hub import HfApi

    tops = {f.path.split("/")[0] for f in HfApi().list_repo_tree(REPO, repo_type="dataset")}
    return sorted(t for t in tops if not t.startswith("."))


def download(var: str, dest: Path, max_files: int = 0) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    files = [f.path for f in HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo=var, recursive=True)
             if hasattr(f, "size")]
    data = sorted(f for f in files if "/data/" in f)
    keep = [f for f in files if "/data/" not in f] + (data[:max_files] if max_files else data)
    for f in keep:
        for attempt in range(8):  # anonymous Hub requests are rate limited: back off and retry
            try:
                hf_hub_download(REPO, f, repo_type="dataset", local_dir=dest)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 7:
                    raise
                log(f"  retry {f}: {type(e).__name__}")
                time.sleep(15 * 2 ** attempt)
    return dest / var


def chunks(actions: np.ndarray, ep_start: int, ep_end: int) -> tuple[np.ndarray, np.ndarray]:
    """Model-representation action chunks and pad masks for every row of one episode (rows ep_start..ep_end-1)."""
    n = ep_end - ep_start
    out = np.zeros((n, HORIZON, ar.ACTION_DIM), np.float32)
    pad = np.zeros((n, HORIZON), bool)
    for i in range(n):
        a0 = min(ep_start + i + SHIFT, ep_end)
        hi = min(a0 + HORIZON, ep_end)
        raw = np.zeros((HORIZON, ar.ACTION_DIM), np.float32)
        raw[: hi - a0] = actions[a0:hi]
        if hi - a0 < HORIZON:  # past the end: hold the pose and the last gripper command, and mask it
            pad[i, hi - a0:] = True
            raw[hi - a0:, ar.GRIP] = actions[max(hi - 1, ep_start), ar.GRIP]
        out[i] = ar.to_model(raw)
    return out, pad


def decode(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def encode_variation(var_dir: Path, out: Path, vlm, batch: int, max_frames: int = 0, variant: str = VARIANT) -> dict:
    import pandas as pd
    import torch

    from vla.common import image_features, preprocess

    bb = BACKBONES[variant]
    width = bb.width
    t0 = time.time()
    name = var_dir.name
    family, _ = ar.split_variation_name(name)
    files = sorted(var_dir.glob("data/chunk-*/*.parquet"))
    cols = ["episode_index", "frame_index", "state", "state_gripper", "actions", "task_index"]
    meta = pd.concat([pd.read_parquet(f, columns=cols) for f in files])
    meta = meta.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    if max_frames:
        meta = meta.iloc[:max_frames]
    # rows grouped by episode, frames contiguous
    ep = meta.episode_index.to_numpy().astype(np.int32)
    fr = meta.frame_index.to_numpy().astype(np.int32)
    N = len(meta)
    state = ar.make_state(np.stack(meta.state.values), np.stack(meta.state_gripper.values)).astype(np.float32)
    acts = np.stack(meta.actions.values).astype(np.float32)
    actions = np.zeros((N, HORIZON, ar.ACTION_DIM), np.float32)
    pad = np.zeros((N, HORIZON), bool)
    bounds = np.flatnonzero(np.diff(ep)) + 1
    for s, e in zip(np.r_[0, bounds], np.r_[bounds, N]):
        if not np.array_equal(fr[s:e], np.arange(e - s)) and not max_frames:
            raise RuntimeError(f"{name} episode {ep[s]}: frames not contiguous")
        actions[s:e], pad[s:e] = chunks(acts, s, e)
    out.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(out / "feats.npy", mode="w+", dtype=np.float16,
                                      shape=(N, len(CAMERAS), TOKENS_PER_CAM, width))
    row_of = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(ep, fr))}
    absmax, done = 0.0, 0
    pool = ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 1))  # PIL releases the GIL while decoding PNGs
    for f in files:  # images, one parquet file at a time (bounded host memory)
        df = pd.read_parquet(f, columns=["episode_index", "frame_index"] + [CAM_COL[c] for c in CAMERAS])
        rows = np.array([row_of.get((int(e), int(r)), -1) for e, r in zip(df.episode_index, df.frame_index)])
        sel = np.flatnonzero(rows >= 0)
        for b in range(0, len(sel), batch):
            idx = sel[b:b + batch]
            pngs = [df[CAM_COL[c]].iloc[i]["bytes"] for i in idx for c in CAMERAS]
            frames = torch.from_numpy(np.stack(list(pool.map(decode, pngs)))).cuda(non_blocking=True)
            with torch.no_grad():
                h = image_features(vlm, preprocess(frames))  # [n * 3, 64, width]
            absmax = max(absmax, float(h.abs().max()))
            feats[rows[idx]] = h.view(len(idx), len(CAMERAS), TOKENS_PER_CAM, width).half().cpu().numpy()
            done += len(idx)
        del df
    pool.shutdown()
    if done != N:
        raise RuntimeError(f"{name}: encoded {done} of {N} frames")
    feats.flush()
    del feats
    for k, v in dict(state=state, actions=actions, pad=pad, episode=ep, frame=fr,
                     task=np.full(N, ar.TASK_TO_ID[family], np.int8),
                     instr=meta.task_index.to_numpy().astype(np.int8)).items():
        np.save(out / f"{k}.npy", v)
    info = dict(variation=name, family=family, frames=N, episodes=int(len(np.unique(ep))), cameras=list(CAMERAS),
                variant=variant, model=bb.vlm_id, revision=bb.revision, width=width, feats_absmax=absmax, shift=SHIFT,
                horizon=HORIZON, seconds=round(time.time() - t0, 1), commit=os.environ.get("GIT_COMMIT", ""))
    (out / "meta.json").write_text(json.dumps(info, indent=1))
    return info


def s3_parts(uri: str) -> tuple[str, str]:
    b, _, k = uri.removeprefix("s3://").partition("/")
    return b, k.rstrip("/")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True,
                   help="'s3' = $ROBORL_S3/<the variant's cache> (nano: vla/cache/v1), or a local folder")
    p.add_argument("--variant", choices=tuple(BACKBONES), default=VARIANT,
                   help="backbone whose vision encoder + connector make the features (vla/common.py BACKBONES)")
    p.add_argument("--variations", nargs="*", default=None)
    p.add_argument("--batch", type=int, default=48, help="frames per encoder batch (x3 cameras)")
    p.add_argument("--smoke", action="store_true", help="home PC: one parquet file, 120 frames, <1/4 of the GPU")
    p.add_argument("--max-frames", type=int, default=0, help="frames per variation (0 = all; --smoke: 120)")
    a = p.parse_args()
    if not (ON_CLOUD or a.smoke):
        sys.exit("full runs go to Anyscale (see the docstring); on the home PC use --smoke")
    import torch

    from vla.common import load_vlm

    if a.smoke:
        torch.cuda.set_per_process_memory_fraction(0.25)
    s3 = None
    if a.out == "s3":
        import boto3

        s3 = boto3.client("s3")
        bucket, prefix = s3_parts(os.environ["ROBORL_S3"])
        prefix = f"{prefix}/{BACKBONES[a.variant].cache}"
    vars_ = a.variations or (["LiftTray"] if a.smoke else variations())
    log(f"{len(vars_)} variations, cameras {CAMERAS}, variant {a.variant} ({BACKBONES[a.variant].vlm_id}), out "
        + (f"s3://{bucket}/{prefix}" if s3 else a.out))
    vlm = load_vlm("cuda", variant=a.variant)
    if ON_CLOUD:  # the node's local disk (NVMe when the instance has one)
        work = Path(tempfile.mkdtemp(prefix="vla_cache_", dir="/mnt/local_storage" if os.path.isdir(
            "/mnt/local_storage") else None))
    else:
        work = Path(a.out) / "_work"
        work.mkdir(parents=True, exist_ok=True)
    os.system(f"df -h {work} | tail -1; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")

    def done_on_s3(v):
        try:
            s3.head_object(Bucket=bucket, Key=f"{prefix}/{v}/meta.json")
            return True
        except Exception:  # noqa: BLE001
            return False

    todo = [v for v in vars_ if not (s3 and done_on_s3(v))]
    log(f"to do: {len(todo)} ({len(vars_) - len(todo)} already on S3)")
    # download variation k+1 while encoding variation k
    fetched: dict[str, Path] = {}

    def fetch(v):
        fetched[v] = download(v, work / "raw", max_files=1 if a.smoke else 0)

    nxt = threading.Thread(target=fetch, args=(todo[0],)) if todo else None
    if nxt:
        nxt.start()
    total = 0
    for i, v in enumerate(todo):
        nxt.join()
        if i + 1 < len(todo):
            nxt = threading.Thread(target=fetch, args=(todo[i + 1],))
            nxt.start()
        out = (work / "feat" / v) if s3 else Path(a.out) / v
        info = encode_variation(fetched.pop(v), out, vlm, a.batch, max_frames=a.max_frames or (120 if a.smoke else 0),
                                variant=a.variant)
        total += info["frames"]
        log(f"[{i + 1}/{len(todo)}] {v}: {info['frames']} frames, {info['episodes']} episodes, "
            f"{info['frames'] / info['seconds']:.0f} frames/s, absmax {info['feats_absmax']:.0f}")
        if s3:
            for f in sorted(out.iterdir(), key=lambda f: f.name == "meta.json"):  # meta.json last = complete
                s3.upload_file(str(f), bucket, f"{prefix}/{v}/{f.name}")
            shutil.rmtree(out)
            shutil.rmtree(work / "raw" / v, ignore_errors=True)
            log(f"  uploaded s3://{bucket}/{prefix}/{v}/")
        if a.smoke:
            print(f"SMOKE OK {v}: peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    log(f"DONE {total} frames")


if __name__ == "__main__":
    main()
