"""E1 offline analysis, step 2: the frozen language model's keys/values over the prefix (3 cameras + instruction) for
every frame of the fixed set. The prefix is identical for every checkpoint (the VLM is frozen), so it is computed once,
in fp32 on the CPU, and stored as float16 (21 GB for 4096 frames) under ~/data/learnrl/reports/followups/e1/prefix/.

    CUDA_VISIBLE_DEVICES= ../.venv-vla/bin/python -I reports/followups/e1/precompute_prefix.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1lib  # noqa: E402  (puts the frozen code snapshot first on sys.path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vla.common import load_tokenizer, load_vlm  # noqa: E402
from vla.model import VLA  # noqa: E402


def main():
    torch.set_num_threads(8)
    fr = e1lib.DATA / "frames"
    out = e1lib.DATA / "prefix"
    out.mkdir(exist_ok=True)
    meta = np.load(fr / "frames.npz")
    feats = np.load(fr / "feats.npy", mmap_mode="r")
    task = torch.from_numpy(meta["task"].astype(np.int64))
    N = len(task)
    revision = json.loads((e1lib.CKPTS / "nano_12M_cos/ckpt_012000k/config.json").read_text())["vlm_revision"]
    model = VLA(load_vlm("cpu", dtype=torch.float32, revision=revision), load_tokenizer(revision))
    Lp = model.prompt.length
    kv = np.lib.format.open_memmap(out / "kv.npy", mode="w+", dtype=np.float16, shape=(N, 30, 2, 3, Lp, 64))
    pmask = np.zeros((N, Lp), bool)
    lengths = np.zeros(N, np.int64)
    absmax, t0, B = 0.0, time.time(), 32
    for s in range(0, N, B):
        f = torch.from_numpy(feats[s:s + B].astype(np.float32)).reshape(-1, 192, 576)
        kvs, m, ln = model.prefix(f, task[s:s + B])
        x = torch.stack([torch.stack([k, v], 1) for k, v in kvs], 1)  # [B, 30, 2, 3, Lp, 64]
        absmax = max(absmax, float(x.abs().max()))
        kv[s:s + B] = x.numpy().astype(np.float16)
        pmask[s:s + B], lengths[s:s + B] = m.numpy(), ln.numpy()
        if s % 512 == 0:
            print(f"{s}/{N} frames, {time.time() - t0:.0f}s, absmax {absmax:.1f}", flush=True)
    assert absmax < 6e4, absmax
    kv.flush()
    np.savez(out / "mask.npz", pmask=pmask, lengths=lengths)
    (out / "prefix.json").write_text(json.dumps(dict(frames=N, Lp=Lp, absmax=absmax, vlm_revision=revision,
                                                     seconds=round(time.time() - t0)), indent=1))
    print(f"done {N} frames in {time.time() - t0:.0f}s, absmax {absmax:.1f}")


if __name__ == "__main__":
    main()
