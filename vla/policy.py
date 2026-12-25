"""The trained VLA (nano or micro16; adaLN or SmolVLA expert; both from the checkpoint's config) as a policy: raw
simulator observations in, an action chunk out.

    policy = VLAPolicy.load("/path/to/ckpt_03000k")          # expert.pt + config.json from vla/train.py
    chunk = policy.predict(images, proprio, grippers, task_id)  # [B, H, 14] cumulative action representation
    policy.horizon                                               # H, the checkpoint's chunk length (30 if not stored)
    policy.variant                                               # the backbone, config.json "variant" (nano if absent)
    VLAPolicy.load(ckpt, cfg_scale=2.5)                          # a checkpoint trained with the advantage token
                                                                 # (vla/train_rl.py) needs cfg_scale: 0 unconditional,
                                                                 # 1 conditional, > 1 classifier-free guidance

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
from vla.common import (BACKBONES, CAMERAS, HORIZON, config_horizon, config_variant, image_features, load_tokenizer,
                        load_vlm, preprocess)
from vla.model import build_vla, expert_type


class VLAPolicy:
    cameras: tuple[str, ...] = CAMERAS
    horizon: int = HORIZON  # the default; an instance reports its model's chunk length

    def __init__(self, model: VLA, config: dict, device: str, steps: int = 10, temp: float = 1.0,
                 cfg_scale: float | None = None):
        self.model, self.config, self.device, self.steps, self.temp = model, config, device, steps, temp
        self.cfg_scale = cfg_scale
        self._kw = {} if cfg_scale is None else {"cfg": float(cfg_scale)}  # sample()'s cfg only when set
        self.horizon = int(model.horizon)
        self.variant = config_variant(config)

    @classmethod
    def load(cls, ckpt: str, device: str = "cuda", steps: int = 10, temp: float = 1.0,
             cfg_scale: float | None = None) -> "VLAPolicy":
        """On a GPU the frozen backbone runs in bf16 under autocast (as in training); on the CPU everything is fp32,
        because CPUs without AMX / AVX512-BF16 emulate bf16 matmuls slowly. The backbone is the checkpoint's variant,
        the expert its config["expert"] type (model.build_vla). cfg_scale: required for a checkpoint trained with the
        advantage token (config["expert"]["advantage"]), refused for any other."""
        ckpt = Path(ckpt)
        config = json.loads((ckpt / "config.json").read_text())
        has_token = bool((config.get("expert") or {}).get("advantage"))
        if cfg_scale is not None and not has_token:
            raise SystemExit(f"{ckpt}: cfg_scale {cfg_scale} needs a checkpoint trained with the advantage token "
                             "(vla/train_rl.py); this one has none")
        if has_token and cfg_scale is None:
            raise SystemExit(f"{ckpt}: trained with the advantage token; say how to use it with cfg_scale "
                             "(0 unconditional, 1 conditional, > 1 classifier-free guidance)")
        assert tuple(config["cameras"]) == CAMERAS, config["cameras"]
        variant = config_variant(config)
        assert config.get("vlm", BACKBONES[variant].vlm_id) == BACKBONES[variant].vlm_id, (config.get("vlm"), variant)
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        revision = config.get("vlm_revision", "main")
        vlm = load_vlm(device, dtype=dtype, revision=revision, variant=variant)
        model = build_vla(vlm, load_tokenizer(revision, variant=variant), config["expert"])  # VLA, or SmolVLA
        assert model.horizon == config_horizon(config), (model.horizon, config_horizon(config))
        model.expert.load_state_dict(torch.load(ckpt / "expert.pt", map_location="cpu"))
        model.expert.to(device).eval()
        return cls(model, config, device, steps, temp, cfg_scale)

    def metadata(self) -> dict:
        c = self.config
        out = dict(name=c.get("name"), samples=c.get("samples"), step=c.get("step"), commit=c.get("commit"),
                   vlm=c.get("vlm"), variant=self.variant, cameras=list(CAMERAS), action_horizon=self.horizon,
                   flow_steps=self.steps, noise_temp=self.temp)
        if expert_type(c["expert"]) != "adaln":  # (adaLN checkpoints report what they always did)
            out.update(expert_type=expert_type(c["expert"]), expert_init=c["expert"].get("init"))
        if self.cfg_scale is not None:  # (and checkpoints without the advantage token report what they always did)
            out.update(advantage_token=True, cfg_scale=self.cfg_scale)
        return out

    @torch.no_grad()
    def predict(self, images: dict, proprio: np.ndarray, grippers: np.ndarray, task_id: np.ndarray,
                generator: torch.Generator | None = None, n: int = 1) -> np.ndarray:
        """images: camera -> uint8 [B, h, w, 3]; proprio [B, 36]; grippers [B, 2]; task_id [B] -> [B, H, 14] with H =
        self.horizon ([B, n, H, 14] when n > 1: n chunks per input from different starting noise, sharing one VLM pass).
        `generator` fixes the flow's starting noise (the same noise gives the same chunk for the same input)."""
        frames = torch.from_numpy(np.stack([np.asarray(images[c]) for c in CAMERAS], 1))  # [B, 3, H, W, 3]
        B = frames.shape[0]
        frames = frames.to(self.device).flatten(0, 1)
        state = torch.from_numpy(ar.make_state(proprio, grippers)).float().to(self.device)
        task = torch.as_tensor(np.asarray(task_id), dtype=torch.long, device=self.device)
        cuda = str(self.device).startswith("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            feats = image_features(self.model.vlm, preprocess(frames)).reshape(B, -1, self.model.width)
            actions = self.model.sample(feats, task, state, steps=self.steps, generator=generator, n=n, temp=self.temp,
                                        **self._kw)
        actions = actions.float().cpu().numpy()
        return actions.reshape(B, n, *actions.shape[1:]) if n > 1 else actions

    # predict() in two halves, for DSRL (vla/dsrl.py): an RL actor picks the flow's starting noise from what the policy
    # sees, so the image features come first, then the noise is chosen, then the chunk is decoded from that noise.
    # encode + decode(noise=torch.randn(B, H, 14, generator=g)) == predict(generator=g)  (vla/dsrl.py --selftest).
    @torch.no_grad()
    def encode(self, images: dict, proprio: np.ndarray, grippers: np.ndarray, task_id: np.ndarray) -> dict:
        """-> {"feats": [B, 3*64, width] image tokens (SigLIP + connector), "state": [B, 30] raw model state
        (action_repr.make_state), "task": [B]}, on the policy's device."""
        frames = torch.from_numpy(np.stack([np.asarray(images[c]) for c in CAMERAS], 1))  # [B, 3, H, W, 3]
        B = frames.shape[0]
        frames = frames.to(self.device).flatten(0, 1)
        state = torch.from_numpy(ar.make_state(proprio, grippers)).float().to(self.device)
        task = torch.as_tensor(np.asarray(task_id), dtype=torch.long, device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            feats = image_features(self.model.vlm, preprocess(frames)).reshape(B, -1, self.model.width)
        return {"feats": feats, "state": state, "task": task}

    @torch.no_grad()
    def decode(self, enc: dict, noise: torch.Tensor) -> np.ndarray:
        """encode()'s output + the flow's starting noise [B, H, 14] (normalised action space, H = self.horizon) -> chunk
        [B, H, 14]."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            actions = self.model.sample(enc["feats"], enc["task"], enc["state"], steps=self.steps, noise=noise,
                                        **self._kw)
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
