"""The trained nano VLA as a policy: raw simulator observations in, an action chunk out.

    policy = VLAPolicy.load("/path/to/ckpt_03000k")          # expert.pt + config.json from vla/train.py
    chunk = policy.predict(images, proprio, grippers, task_id)  # [B, 30, 14] cumulative action representation

The vision encoder runs live here (in training its output came from the cache); everything else is the training
model. serve.py wraps this in RoboEvalSolution's websocket protocol so its rollout.py can drive the simulator.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from vla import action_repr as ar
from vla.common import CAMERAS, HORIZON, VLM_WIDTH, image_features, load_tokenizer, load_vlm, preprocess
from vla.model import VLA, ExpertCfg


class VLAPolicy:
    cameras: tuple[str, ...] = CAMERAS
    horizon: int = HORIZON

    def __init__(self, model: VLA, config: dict, device: str, steps: int = 10):
        self.model, self.config, self.device, self.steps = model, config, device, steps

    @classmethod
    def load(cls, ckpt: str, device: str = "cuda", steps: int = 10) -> "VLAPolicy":
        ckpt = Path(ckpt)
        config = json.loads((ckpt / "config.json").read_text())
        assert tuple(config["cameras"]) == CAMERAS, config["cameras"]
        vlm = load_vlm(device, revision=config.get("vlm_revision", "main"))
        model = VLA(vlm, load_tokenizer(config.get("vlm_revision", "main")), ExpertCfg(**config["expert"]))
        model.expert.load_state_dict(torch.load(ckpt / "expert.pt", map_location="cpu"))
        model.expert.to(device).eval()
        return cls(model, config, device, steps)

    def metadata(self) -> dict:
        c = self.config
        return dict(name=c.get("name"), samples=c.get("samples"), step=c.get("step"), commit=c.get("commit"),
                    vlm=c.get("vlm"), cameras=list(CAMERAS), action_horizon=HORIZON, flow_steps=self.steps)

    @torch.no_grad()
    def predict(self, images: dict, proprio: np.ndarray, grippers: np.ndarray, task_id: np.ndarray) -> np.ndarray:
        """images: camera -> uint8 [B, H, W, 3]; proprio [B, 36]; grippers [B, 2]; task_id [B] -> [B, 30, 14]."""
        frames = torch.from_numpy(np.stack([np.asarray(images[c]) for c in CAMERAS], 1))  # [B, 3, H, W, 3]
        B = frames.shape[0]
        frames = frames.to(self.device).flatten(0, 1)
        state = torch.from_numpy(ar.make_state(proprio, grippers)).float().to(self.device)
        task = torch.as_tensor(np.asarray(task_id), dtype=torch.long, device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = image_features(self.model.vlm, preprocess(frames)).reshape(B, -1, VLM_WIDTH)
            actions = self.model.sample(feats, task, state, steps=self.steps)
        return actions.float().cpu().numpy()


if __name__ == "__main__":  # smoke: python -m vla.policy <ckpt dir>  (home PC: <1/4 of the GPU)
    import sys

    torch.cuda.set_per_process_memory_fraction(0.25)
    pol = VLAPolicy.load(sys.argv[1])
    B = 2
    imgs = {c: np.random.randint(0, 255, (B, 256, 256, 3), np.uint8) for c in CAMERAS}
    t0 = time.time()
    out = pol.predict(imgs, np.zeros((B, 36), np.float32), np.zeros((B, 2), np.float32), np.array([0, 5]))
    print("predict", out.shape, out.dtype, f"{(time.time() - t0) * 1000:.0f} ms (first call)", pol.metadata())
    t0 = time.time()
    pol.predict(imgs, np.zeros((B, 36), np.float32), np.zeros((B, 2), np.float32), np.array([0, 5]))
    print(f"second call {(time.time() - t0) * 1000:.0f} ms; env deltas {ar.to_env(out[0]).shape}")
