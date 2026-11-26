"""Time a 2M -> 100M family of flow-matching policy trunks on this PC's GPU, for planning a scaling-law sweep.

Design under test: image features are precomputed once by a frozen ResNet-18 (3 cameras x 4x4 grid x 512 dims),
so the trained model is only the transformer trunk + small input/output layers. Tokens per sample: 48 image +
4 context (task, advantage, state, flow time) + 30 action + 1 value query = 83.

    python3 -I bench_scaling_family.py      -> prints a table, writes family.json next to this file
"""
import json
import time
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "scaling"  # figures and data live outside the repo
DEV = "cuda"
A_DIM, CHUNK, STATE_DIM, N_TASKS, N_VALUES, FEAT, N_IMG = 14, 30, 38, 8, 17, 512, 48
SIZES = {"2M": (128, 10), "5M": (192, 12), "13M": (320, 10), "30M": (448, 12), "60M": (640, 12), "100M": (768, 14)}


class Trunk(nn.Module):
    def __init__(self, d, layers):
        super().__init__()
        self.img_in = nn.Linear(FEAT, d)
        self.img_pos = nn.Parameter(torch.zeros(1, N_IMG, d))
        self.state_in = nn.Linear(STATE_DIM, d)
        self.task = nn.Embedding(N_TASKS, d)
        self.adv = nn.Embedding(3, d)
        self.t_in = nn.Linear(1, d)
        self.act_in = nn.Linear(A_DIM, d)
        self.act_pos = nn.Parameter(torch.zeros(1, CHUNK, d))
        self.vq = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, max(2, d // 64), 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.v_out = nn.Linear(d, A_DIM)
        self.val_out = nn.Linear(d, N_VALUES)

    def forward(self, feats, state, task, adv, x_t, t):
        B = feats.shape[0]
        ctx = torch.stack([self.state_in(state), self.task(task), self.adv(adv), self.t_in(t[:, None])], 1)
        h = torch.cat([self.img_in(feats) + self.img_pos, ctx, self.act_in(x_t) + self.act_pos,
                       self.vq.expand(B, -1, -1)], 1)
        h = self.norm(self.trunk(h))
        return self.v_out(h[:, -CHUNK - 1:-1]), self.val_out(h[:, -1])


def bench_train(d, layers, B, iters=25, warm=6):
    m = Trunk(d, layers).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    feats = torch.randn(B, N_IMG, FEAT, device=DEV)
    state = torch.randn(B, STATE_DIM, device=DEV)
    task = torch.randint(0, N_TASKS, (B,), device=DEV)
    adv = torch.randint(0, 3, (B,), device=DEV)
    a = torch.randn(B, CHUNK, A_DIM, device=DEV)
    vals = torch.rand(B, N_VALUES, device=DEV)

    def step():
        t = torch.rand(B, device=DEV)
        noise = torch.randn_like(a)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * a
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, val = m(feats, state, task, adv, x_t, t)
            loss = F.mse_loss(v.float(), noise - a) + 0.1 * F.binary_cross_entropy_with_logits(val.float(), vals)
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
    n_all = sum(p.numel() for p in m.parameters())
    n_trunk = sum(p.numel() for p in m.trunk.parameters())
    del m, opt
    torch.cuda.empty_cache()
    return dict(d=d, layers=layers, batch=B, samples_per_s=B / dt, params=n_all, trunk_params=n_trunk)


@torch.no_grad()
def bench_features(B=512, res=128, iters=20):
    r = torchvision.models.resnet18(weights=None)
    enc = nn.Sequential(*list(r.children())[:-2]).to(DEV).eval().to(memory_format=torch.channels_last)
    x = torch.randn(B, 3, res, res, device=DEV).to(memory_format=torch.channels_last)
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc(x)
    torch.cuda.synchronize()
    return B * iters / (time.perf_counter() - t0)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out = {"gpu": torch.cuda.get_device_name(0), "tokens_per_sample": N_IMG + 4 + CHUNK + 1, "train": {}}
    for name, (d, L) in SIZES.items():
        best = max((bench_train(d, L, B) for B in (256, 1024)), key=lambda r: r["samples_per_s"])
        out["train"][name] = best
        print(f"{name:>5}: d={d:4d} L={L:2d}  params {best['params']/1e6:6.2f}M (trunk {best['trunk_params']/1e6:6.2f}M)"
              f"  {best['samples_per_s']:9.0f} samples/s  (batch {best['batch']})", flush=True)
    out["resnet18_128px_images_per_s"] = bench_features()
    print(f"frozen ResNet-18 feature extraction, 128 px: {out['resnet18_128px_images_per_s']:.0f} images/s")
    (HERE / "family.json").write_text(json.dumps(out, indent=1))
