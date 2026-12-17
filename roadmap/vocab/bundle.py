"""Pack the E1.1/E1.2 state set into one file for the cloud probe (local, CPU; ~0.25 GB out).

    ~/code/learnrl/.venv-vla/bin/python -I roadmap/vocab/bundle.py [--upload]

State set: I1's 48 demo frames (roadmap/i1, seed 20261213): per task 3 held-out + 3 training frames, 8 tasks. For each,
the normalisation-free inputs the action expert needs: robot state, the frozen VLM's prefix keys/values (E1's cache;
the VLM is frozen, so they are the same for every checkpoint), prefix mask and length, and the demo chunk. Also the
first-step and step-8 demo actions of all 4,096 E1 frames: the demo data the reference grid is fixed from.
Out: ~/data/learnrl/reports/roadmap/vocab/frames48.npz; --upload copies it to $ROBORL_S3/vla/roadmap/vocab/.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

E1 = Path.home() / "data/learnrl/reports/followups/e1"
I1 = Path.home() / "data/learnrl/reports/roadmap/i1"
OUT = Path.home() / "data/learnrl/reports/roadmap/vocab"
ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upload", action="store_true")
    a = p.parse_args()
    idx = np.load(I1 / "frames_modes.npy")
    fr = np.load(E1 / "frames/frames.npz")
    kv = np.load(E1 / "prefix/kv.npy", mmap_mode="r")
    m = np.load(E1 / "prefix/mask.npz")
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "frames48.npz"
    np.savez(dst, idx=idx, task=fr["task"][idx], is_val=fr["is_val"][idx], state=fr["state"][idx],
             actions=fr["actions"][idx], pad=fr["pad"][idx], episode=fr["episode"][idx], frame=fr["frame"][idx],
             kv=np.stack([np.asarray(kv[i]) for i in idx]), pmask=m["pmask"][idx], lengths=m["lengths"][idx],
             demo_first=fr["actions"][:, 0], demo_step8=fr["actions"][:, 7], demo_task=fr["task"],
             demo_is_val=fr["is_val"], demo_pad8=fr["pad"][:, 7])
    print(f"wrote {dst} ({dst.stat().st_size / 1e6:.0f} MB, {len(idx)} frames)")
    if a.upload:
        env = dict(os.environ)
        for ln in (ROOT / ".env").read_text().splitlines():
            if "=" in ln and not ln.lstrip().startswith("#"):
                k, v = ln.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        uri = env["ROBORL_S3"].rstrip("/") + "/vla/roadmap/vocab/"
        subprocess.run(["aws", "--profile", env["ROBORL_AWS_PROFILE"], "s3", "cp", str(dst), uri, "--only-show-errors"],
                       check=True)
        print("uploaded to the vocab prefix")


if __name__ == "__main__":
    main()
