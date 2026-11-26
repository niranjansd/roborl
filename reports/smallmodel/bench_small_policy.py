"""Benchmark a ~100M-parameter mini RoboEval policy on this PC's GPU.

The model is a small stand-in for the pi0.5 policy: a shared ResNet-18 per camera, a 12-layer transformer
(d=768) over image tokens + state/task/advantage/flow-time tokens + 30 noisy action tokens + a value query,
a flow-matching velocity head (14-D actions, 30-step chunks) and a value head. Synthetic data on the GPU, so this
measures model compute only (no data loading, no simulator).

    python3 bench_small_policy.py            -> prints a table and writes bench.json next to this file
"""
import json
import math
import time
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "smallmodel"  # figures and data live outside the repo
DEV = "cuda"
A_DIM, CHUNK, STATE_DIM, N_TASKS, N_VALUES = 14, 30, 30, 8, 17


class MiniPolicy(nn.Module):
    def __init__(self, n_cams, res, d=768, layers=12, heads=12):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(r.children())[:-2])          # -> (B, 512, res/32, res/32)
        g = res // 32
        self.n_img_tok = n_cams * g * g
        self.proj = nn.Conv2d(512, d, 1)
        self.cam_pos = nn.Parameter(torch.zeros(1, self.n_img_tok, d))
        self.state_in = nn.Linear(STATE_DIM, d)
        self.task_emb = nn.Embedding(N_TASKS, d)
        self.adv_emb = nn.Embedding(3, d)                                   # bad / good / null (CFG dropout)
        self.time_in = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.act_in = nn.Linear(A_DIM, d)
        self.act_pos = nn.Parameter(torch.zeros(1, CHUNK, d))
        self.vq = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.v_head = nn.Linear(d, A_DIM)
        self.value_head = nn.Linear(d, N_VALUES)
        self.n_cams = n_cams

    @staticmethod
    def t_embed(t):
        f = torch.exp(torch.linspace(0, math.log(1000), 32, device=t.device))
        return torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], -1)

    def forward(self, imgs, state, task, adv, x_t, t):
        B = imgs.shape[0]
        z = self.proj(self.backbone(imgs.flatten(0, 1)))                    # (B*cams, d, g, g)
        z = z.flatten(2).transpose(1, 2).reshape(B, self.n_img_tok, -1) + self.cam_pos
        ctx = torch.stack([self.state_in(state), self.task_emb(task), self.adv_emb(adv),
                           self.time_in(self.t_embed(t))], 1)
        h = torch.cat([z, ctx, self.act_in(x_t) + self.act_pos, self.vq.expand(B, -1, -1)], 1)
        h = self.norm(self.trunk(h))
        return self.v_head(h[:, -CHUNK - 1:-1]), self.value_head(h[:, -1])


def batch(B, n_cams, res):
    return dict(imgs=torch.randn(B, n_cams, 3, res, res, device=DEV), state=torch.randn(B, STATE_DIM, device=DEV),
                task=torch.randint(0, N_TASKS, (B,), device=DEV), adv=torch.randint(0, 3, (B,), device=DEV),
                actions=torch.randn(B, CHUNK, A_DIM, device=DEV),
                values=torch.rand(B, N_VALUES, device=DEV))


def train_bench(n_cams, res, B, iters=30, warm=8):
    torch.manual_seed(0)
    m = MiniPolicy(n_cams, res).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    data = batch(B, n_cams, res)
    torch.cuda.reset_peak_memory_stats()

    def step():
        a = data["actions"]
        t = torch.rand(a.shape[0], device=DEV)
        noise = torch.randn_like(a)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * a        # t=1 noise, t=0 data (repo convention)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, val = m(data["imgs"], data["state"], data["task"], data["adv"], x_t, t)
            loss = F.mse_loss(v.float(), noise - a) + 0.1 * F.binary_cross_entropy_with_logits(val.float(), data["values"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    n_params = sum(p.numel() for p in m.parameters())
    n_vis = sum(p.numel() for p in m.backbone.parameters())
    mem = torch.cuda.max_memory_allocated() / 2**30
    del m, opt, data
    torch.cuda.empty_cache()
    return dict(n_cams=n_cams, res=res, batch=B, step_s=dt, samples_per_s=B / dt, peak_gb=mem,
                params_m=n_params / 1e6, vision_params_m=n_vis / 1e6)


@torch.no_grad()
def infer_bench(n_cams, res, B, flow_steps=5, iters=30, warm=5):
    m = MiniPolicy(n_cams, res).to(DEV).eval()
    d = batch(B, n_cams, res)

    def call():
        x = torch.randn(B, CHUNK, A_DIM, device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(flow_steps):                                     # naive: re-encodes images every step
                t = torch.full((B,), 1 - k / flow_steps, device=DEV)
                v, _ = m(d["imgs"], d["state"], d["task"], d["adv"], x, t)
                x = x - v.float() / flow_steps
        return x

    for _ in range(warm):
        call()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        call()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    del m
    torch.cuda.empty_cache()
    return dict(n_cams=n_cams, res=res, batch=B, flow_steps=flow_steps, call_ms=dt * 1e3)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "train": [], "infer": []}
    for n_cams, res, batches in [(5, 256, [32, 64, 128]), (3, 128, [64, 128, 256])]:
        for B in batches:
            r = train_bench(n_cams, res, B)
            out["train"].append(r)
            print(f"train {n_cams}cam {res}px B={B:4d}: {r['step_s']*1e3:7.1f} ms/step  {r['samples_per_s']:7.0f} samples/s"
                  f"  peak {r['peak_gb']:.1f} GB  params {r['params_m']:.1f}M (vision {r['vision_params_m']:.1f}M)", flush=True)
        for B in [1, 16]:
            r = infer_bench(n_cams, res, B)
            out["infer"].append(r)
            print(f"infer {n_cams}cam {res}px B={B:3d}: {r['call_ms']:6.1f} ms per policy call (5 flow steps)", flush=True)
    (HERE / "bench.json").write_text(json.dumps(out, indent=1))
