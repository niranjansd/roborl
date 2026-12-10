"""π0.5-style VLAs at small scale: parameters, training throughput, memory and inference latency on one cloud GPU.

The full benchmark runs on Anyscale only; on the home PC only the smoke test runs (the owner's rule, and filling that
GPU crashed Windows on 2026-11-25):
    python3 -I bench_small_vla.py --smoke     # home PC: tiny shapes, batch 2, every regime once, <1/4 of the card
    python3 anyscale/submit.py smallvla-bench --instance g6e.xlarge --hours 0.75 --pip torch==2.9.0,boto3 \
        -- python reports/smallvla/bench_small_vla.py    # cloud: bench.json -> $ROBORL_S3/reports/smallvla/

The model follows openpi's pi0/pi05 layout. A vision encoder turns each camera into tokens; a connector maps them to
the language model's width; the language model (LM) runs over [image tokens, prompt + discretised state tokens].
A smaller "action expert" transformer with the same depth and attention heads runs over the 50 noisy action
tokens. At every layer its queries attend to its own keys/values and to that LM layer's keys/values over the prefix
(images + text): one attention, two sets of weights (a mixture of transformers). The expert is conditioned on the
flow time through adaptive RMSNorm (π0.5) and outputs a flow-matching velocity.

Shapes come from real public models (configs read from Hugging Face; parameter counts checked against transformers):
SmolVLM2-256M = SigLIP-B/16 at 512 px (86M) + pixel-shuffle connector (64 tokens/image) + SmolLM2-135M;
SmolVLM2-500M = the same encoder + SmolLM2-360M; π0.5 = SigLIP So400m/14 at 224 px + Gemma 2B + Gemma-300M expert.

Random weights: this measures cost only, not quality. Training regimes:
  full        : every weight trained by the flow loss (π0-style)
  ki          : "knowledge insulation" (Driess et al. 2025; used by π0.6/π0.7): the LM learns from a next-token loss on
                50 FAST action tokens, the expert from the flow loss, and the expert's gradient is stopped at the LM
  expert_only : the whole VLM frozen, only the expert trained (SmolVLA's fine-tuning default)
  cached_vision: the vision encoder frozen and its features cached; connector, LM and expert trained (flow loss)
  cached_expert_only: cached features, LM frozen, only the expert trained
"""
import json
import math
import os
import time
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

ON_CLOUD = os.environ.get("ROBORL_ON_ANYSCALE") == "1"

DEV = "cuda"


@dataclass(frozen=True)
class Cfg:
    vit_w: int; vit_depth: int; vit_heads: int; vit_mlp: int; patch: int; img: int; shuffle: int  # noqa: E702
    lm_w: int; lm_depth: int; heads: int; kv: int; hd: int; lm_mlp: int; vocab: int; tied: bool  # noqa: E702
    ex_w: int; ex_mlp: int  # noqa: E702
    cams: int = 3
    text: int = 48       # prompt + discretised state tokens
    fast: int = 50       # FAST action tokens (ki regime only)
    chunk: int = 50
    adim: int = 32       # padded action dim, as openpi does
    steps: int = 10      # flow-matching integration steps at inference

    @property
    def img_tokens(self):
        return (self.img // self.patch) ** 2 // self.shuffle ** 2


SIGLIP_B512 = dict(vit_w=768, vit_depth=12, vit_heads=12, vit_mlp=3072, patch=16, img=512, shuffle=4)
VARIANTS = {
    # SmolVLM2-256M backbone (SmolLM2-135M: 30 layers, width 576, 9 heads, 3 KV heads), expert 0.75x as wide
    "nano": Cfg(**SIGLIP_B512, lm_w=576, lm_depth=30, heads=9, kv=3, hd=64, lm_mlp=1536, vocab=49280, tied=False,
                ex_w=432, ex_mlp=1152),
    # SmolVLM2-500M backbone cut to its first 16 LM layers, as SmolVLA does
    "micro16": Cfg(**SIGLIP_B512, lm_w=960, lm_depth=16, heads=15, kv=5, hd=64, lm_mlp=2560, vocab=49280,
                   tied=False, ex_w=720, ex_mlp=1920),
    # SmolVLM2-500M backbone, all 32 LM layers
    "micro": Cfg(**SIGLIP_B512, lm_w=960, lm_depth=32, heads=15, kv=5, hd=64, lm_mlp=2560, vocab=49280, tied=False,
                 ex_w=720, ex_mlp=1920),
    # π0.5 as in openpi: SigLIP So400m/14 at 224 px (256 tokens/image), Gemma 2B, Gemma-300M-shaped expert
    "pi05": Cfg(vit_w=1152, vit_depth=27, vit_heads=16, vit_mlp=4304, patch=14, img=224, shuffle=1, lm_w=2048,
                lm_depth=18, heads=8, kv=1, hd=256, lm_mlp=16384, vocab=257152, tied=True, ex_w=1024, ex_mlp=4096,
                text=200),
}


class RMS(nn.Module):
    """RMSNorm; with a condition it is adaptive (scale, shift and a residual gate from the flow time), as in π0.5."""

    def __init__(self, w, cond=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(w))
        self.mod = nn.Linear(cond, 3 * w) if cond else None

    def forward(self, x, c=None):
        y = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
        if self.mod is None:
            return y * (1 + self.weight), None
        scale, shift, gate = self.mod(c)[:, None].chunk(3, -1)
        return y * (1 + scale) + shift, gate


class Layer(nn.Module):
    """A Gemma/Llama-style decoder layer split in two halves, so two of them can share one attention."""

    def __init__(self, w, heads, kv, hd, mlp, cond=None):
        super().__init__()
        self.heads, self.kv, self.hd = heads, kv, hd
        self.n1, self.n2 = RMS(w, cond), RMS(w, cond)
        self.q, self.k = nn.Linear(w, heads * hd, bias=False), nn.Linear(w, kv * hd, bias=False)
        self.v, self.o = nn.Linear(w, kv * hd, bias=False), nn.Linear(heads * hd, w, bias=False)
        self.gate, self.up = nn.Linear(w, mlp, bias=False), nn.Linear(w, mlp, bias=False)
        self.down = nn.Linear(mlp, w, bias=False)

    def qkv(self, x, rope, c=None):
        h, g = self.n1(x, c)
        B, N, _ = x.shape
        q = self.q(h).view(B, N, self.heads, self.hd).transpose(1, 2)
        k = self.k(h).view(B, N, self.kv, self.hd).transpose(1, 2)
        v = self.v(h).view(B, N, self.kv, self.hd).transpose(1, 2)
        return rope(q), rope(k), v, g

    def finish(self, x, a, g, c=None):
        a = self.o(a.transpose(1, 2).flatten(2))
        x = x + (a if g is None else a * g)
        h, g2 = self.n2(x, c)
        m = self.down(F.gelu(self.gate(h), approximate="tanh") * self.up(h))
        return x + (m if g2 is None else m * g2)


def rope_fn(pos, hd):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=DEV).float() / hd))
    ang = pos.float()[:, None] * inv[None]
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]

    def apply(x):
        x1, x2 = x.float().chunk(2, -1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)
    return apply


class VLA(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        g = c.img // c.patch
        self.patch = nn.Conv2d(3, c.vit_w, c.patch, c.patch)
        self.pos = nn.Parameter(torch.zeros(1, g * g, c.vit_w))
        self.vit = nn.ModuleList(nn.TransformerEncoderLayer(c.vit_w, c.vit_heads, c.vit_mlp, activation="gelu",
                                                            batch_first=True, norm_first=True)
                                 for _ in range(c.vit_depth))
        self.vit_norm = nn.LayerNorm(c.vit_w)
        self.connector = nn.Linear(c.vit_w * c.shuffle ** 2, c.lm_w, bias=c.shuffle == 1)
        self.embed = nn.Embedding(c.vocab, c.lm_w)
        self.lm = nn.ModuleList(Layer(c.lm_w, c.heads, c.kv, c.hd, c.lm_mlp) for _ in range(c.lm_depth))
        self.lm_norm = RMS(c.lm_w)
        self.lm_head = None if c.tied else nn.Linear(c.lm_w, c.vocab, bias=False)
        # action expert: same depth and heads as the LM, its own (smaller) width
        self.act_in = nn.Linear(c.adim, c.ex_w)
        self.time_mlp = nn.Sequential(nn.Linear(c.ex_w, c.ex_w), nn.SiLU(), nn.Linear(c.ex_w, c.ex_w), nn.SiLU())
        self.expert = nn.ModuleList(Layer(c.ex_w, c.heads, c.kv, c.hd, c.ex_mlp, cond=c.ex_w)
                                    for _ in range(c.lm_depth))
        self.ex_norm = RMS(c.ex_w, cond=c.ex_w)
        self.act_out = nn.Linear(c.ex_w, c.adim)

    def groups(self):
        out = {}
        for n, p in self.named_parameters():
            k = n.split(".")[0]
            k = {"patch": "vision", "pos": "vision", "vit": "vision", "vit_norm": "vision", "lm_norm": "lm",
                 "lm_head": "embed", "act_in": "expert", "time_mlp": "expert", "ex_norm": "expert",
                 "act_out": "expert"}.get(k, k)
            out[k] = out.get(k, 0) + p.numel()
        return out

    def vit_features(self, images):
        """Vision encoder output, pixel-shuffled; with a frozen encoder this is what gets cached."""
        c = self.c
        x = self.patch(images).flatten(2).transpose(1, 2) + self.pos
        for blk in self.vit:
            x = blk(x)
        x = self.vit_norm(x)
        if c.shuffle > 1:  # SmolVLM pixel shuffle: r x r neighbouring patches -> one token with r^2 x the channels
            B, N, W = x.shape
            g, r = int(N ** 0.5), c.shuffle
            x = x.view(B, g // r, r, g // r, r, W).permute(0, 1, 3, 2, 4, 5).reshape(B, (g // r) ** 2, r * r * W)
        return x

    def prefix(self, images, text, fast=None, feats=None):
        """LM pass over [image tokens, text tokens(, FAST tokens)]. Returns each layer's K/V over images + text
        (what the expert attends to) and the final hidden states of the FAST tokens. `feats` = cached
        vit_features (frozen encoder), which skips the vision encoder."""
        c, B = self.c, text.shape[0]
        if feats is None:
            feats = self.vit_features(images.flatten(0, 1))
        img = self.connector(feats).view(B, -1, c.lm_w)
        x = torch.cat([img, self.embed(text)] + ([self.embed(fast)] if fast is not None else []), 1)
        n_ctx, N = img.shape[1] + text.shape[1], x.shape[1]
        rope = rope_fn(torch.arange(N, device=DEV), c.hd)
        mask = None
        if fast is not None:  # images + text see each other; FAST tokens see those and earlier FAST tokens
            mask = torch.ones(N, N, dtype=torch.bool, device=DEV).tril()
            mask[:n_ctx, :n_ctx] = True
        kvs = []
        for layer in self.lm:
            q, k, v, _ = layer.qkv(x, rope)
            kvs.append((k[:, :, :n_ctx], v[:, :, :n_ctx]))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            x = layer.finish(x, a, None)
        return kvs, (self.lm_norm(x[:, n_ctx:])[0] if fast is not None else None)

    def velocity(self, x_t, t, kvs):
        """Expert pass over the noisy action chunk; each layer attends to [LM K/V over the prefix, its own K/V]."""
        c = self.c
        n_ctx = kvs[0][0].shape[2]
        rope = rope_fn(torch.arange(n_ctx, n_ctx + c.chunk, device=DEV), c.hd)
        half = c.ex_w // 2
        freq = torch.exp(-math.log(250.0) * torch.arange(half, device=DEV) / half) / 0.004  # sin-cos time embedding
        cond = self.time_mlp(torch.cat([(t[:, None] * freq).sin(), (t[:, None] * freq).cos()], -1).to(x_t.dtype))
        x = self.act_in(x_t)
        for layer, (kp, vp) in zip(self.expert, kvs):
            q, k, v, g = layer.qkv(x, rope, cond)
            a = F.scaled_dot_product_attention(q, torch.cat([kp, k], 2), torch.cat([vp, v], 2), enable_gqa=True)
            x = layer.finish(x, a, g, cond)
        return self.act_out(self.ex_norm(x, cond)[0])


def batch(c: Cfg, B):
    return (torch.randn(B, c.cams, 3, c.img, c.img, device=DEV), torch.randint(0, c.vocab, (B, c.text), device=DEV),
            torch.randint(0, c.vocab, (B, c.fast), device=DEV), torch.randn(B, c.chunk, c.adim, device=DEV))


def train_step(model, opt, data, regime):
    images, text, fast, actions = data[:4]
    feats = data[4] if len(data) > 4 else None  # cached vision features (cached_* regimes)
    with torch.autocast(DEV, dtype=torch.bfloat16):
        if regime in ("expert_only", "cached_expert_only"):
            with torch.no_grad():
                kvs, _ = model.prefix(images, text, feats=feats)
        elif regime == "ki":
            kvs, h = model.prefix(images, text, fast)
            head = model.embed.weight if model.lm_head is None else model.lm_head.weight
            ce = F.cross_entropy((h[:, :-1] @ head.T).float().flatten(0, 1), fast[:, 1:].flatten())
            kvs = [(k.detach(), v.detach()) for k, v in kvs]  # stop the expert's gradient at the LM
        else:
            kvs, _ = model.prefix(images, text, feats=feats)
        B = actions.shape[0]
        t = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(DEV) * 0.999 + 0.001  # π0's time distribution
        noise = torch.randn_like(actions)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * actions  # t = 1 noise, t = 0 data
        loss = F.mse_loss(model.velocity(x_t, t, kvs).float(), noise - actions)
        if regime == "ki":
            loss = loss + ce
    loss.backward()
    if opt is not None:
        opt.step()
    model.zero_grad(set_to_none=True)


@torch.no_grad()
def infer(model, data):
    """One policy call: the prefix once (its K/V cached), then `steps` Euler steps of the expert alone."""
    images, text, _, actions = data[:4]
    c = model.c
    with torch.autocast(DEV, dtype=torch.bfloat16):
        kvs, _ = model.prefix(images, text)
        x = torch.randn_like(actions)
        for i in range(c.steps):
            t = torch.full((x.shape[0],), 1 - i / c.steps, device=DEV)
            x = x - model.velocity(x, t, kvs).float() / c.steps
    return x


def matmul_peak():
    """Achieved bf16 TFLOP/s on a large square matmul: the denominator for model-FLOPs utilisation on this GPU."""
    a = torch.randn(8192, 8192, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device=DEV, dtype=torch.bfloat16)
    s = timed(lambda: a @ b, 20)
    del a, b
    return 2 * 8192 ** 3 / s / 1e12


def timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def bench(name, c: Cfg, regime, pure_bf16=False, batches=(8, 16, 32, 64, 128)):
    torch.manual_seed(0)
    # build straight on the GPU (and in bf16 for the π0.5 shape): building π0.5 in fp32 on the CPU needs 13.4 GB of
    # host RAM, and the 16 GB L4 node's kernel killed the process doing exactly that (in one of the benchmark jobs)
    torch.set_default_dtype(torch.bfloat16 if pure_bf16 else torch.float32)
    with torch.device(DEV):
        model = VLA(c)
    torch.set_default_dtype(torch.float32)
    groups = model.groups()
    if regime == "expert_only":
        for n, p in model.named_parameters():
            p.requires_grad = n.split(".")[0] in {"act_in", "time_mlp", "expert", "ex_norm", "act_out"}
    cached = regime.startswith("cached")
    if cached:  # frozen SigLIP, features computed once and cached; the step starts at the connector
        for n, p in model.named_parameters():
            p.requires_grad = n.split(".")[0] not in {"patch", "pos", "vit", "vit_norm"}
            if regime == "cached_expert_only":
                p.requires_grad = n.split(".")[0] in {"act_in", "time_mlp", "expert", "ex_norm", "act_out"}
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = None if pure_bf16 else torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4,
                                                   fused=True)
    best = None
    for B in batches:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            data = batch(c, B)
            if cached:  # computed once, outside the timed step, as a feature cache on disk would be
                with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
                    data = data + (model.vit_features(data[0].flatten(0, 1)),)
            s = timed(lambda: train_step(model, opt, data, regime), 4)
            print(f"  {name} {regime} batch {B}: {B / s:,.1f} samples/s", flush=True)
            mem = torch.cuda.max_memory_allocated() / 2 ** 30
            if best is None or B / s > best["samples_per_s"]:
                best = {"batch": B, "samples_per_s": B / s, "peak_gb": mem}
            del data
        except torch.OutOfMemoryError:
            break
    model.eval()
    lat = {}
    for B in (1, 16):
        try:
            data = batch(c, B)
            lat[f"infer_ms_b{B}"] = 1000 * timed(lambda: infer(model, data), 5)
        except torch.OutOfMemoryError:
            lat[f"infer_ms_b{B}"] = None
    res = {"variant": name, "regime": regime, "img_px": c.img, "img_tokens_per_cam": c.img_tokens,
           "prefix_tokens": c.cams * c.img_tokens + c.text, "params": groups, "params_total": sum(groups.values()),
           "trainable": trainable, "pure_bf16_no_optimizer": pure_bf16, **(best or {}), **lat}
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return res


REGIMES = ("full", "ki", "cached_vision", "expert_only", "cached_expert_only")
BATCHES = (8, 16, 32, 64, 128)


def plan(smoke):
    """(name, config, regime, pure_bf16, batch sizes) for every run."""
    if smoke:  # tiny shapes: every code path once, well under a quarter of the card
        tiny = dict(vit_depth=2, lm_depth=2, vocab=1024)
        return ([(f"smoke_nano", replace(VARIANTS["nano"], img=256, **tiny), r, False, (2,)) for r in REGIMES]
                + [("smoke_pi05", replace(VARIANTS["pi05"], **tiny), "full", True, (2,))])
    runs = [(n, VARIANTS[n], r, False, BATCHES) for n in ("nano", "micro16", "micro") for r in REGIMES]
    small = replace(VARIANTS["micro16"], img=256)  # 16 tokens per camera: 4x fewer encoder patches
    runs += [("micro16_256px", small, r, False, BATCHES) for r in ("full", "cached_vision", "expert_only")]
    runs.append(("pi05", VARIANTS["pi05"], "full", True, (2, 4, 8, 16)))
    return runs


if __name__ == "__main__":
    import datetime as dt
    import sys
    smoke = "--smoke" in sys.argv[1:]
    if not (ON_CLOUD or smoke):
        sys.exit("The home PC's GPU is for smoke tests only. Run with --smoke here, or submit the full benchmark "
                 "through anyscale/submit.py (see the docstring).")
    torch.backends.cuda.matmul.allow_tf32 = True
    # The home PC's GPU also drives the Windows display; filling it crashed Windows on 2026-11-25 (bugcheck 0x116
    # VIDEO_TDR_FAILURE), so the smoke test is capped at a quarter of the card. A cloud node has no display, so the
    # batch sweep may run into OOM there (it stops at the first OOM).
    torch.cuda.set_per_process_memory_fraction(0.95 if ON_CLOUD else 0.25)
    utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    s3 = os.environ.get("ROBORL_S3", "")

    def save(res):  # after every run, so a killed job keeps what it measured
        if not s3.startswith("s3://"):
            return
        import boto3
        bucket, _, prefix = s3[5:].partition("/")
        key = f"{prefix.rstrip('/')}/reports/smallvla/bench_{utc}.json"
        boto3.client("s3").put_object(Bucket=bucket, Key=key, Body=json.dumps(res, indent=1).encode())
        return f"s3://{bucket}/{key}"

    peak = matmul_peak()
    print(f"bf16 matmul peak: {peak:.1f} TFLOP/s", flush=True)
    res = {"utc": utc, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "git_commit": os.environ.get("GIT_COMMIT"), "matmul_tflops": round(peak, 1), "runs": []}
    runs = res["runs"]
    for name, cfg, regime, bf16, batches in plan(smoke):
        try:
            runs.append(bench(name, cfg, regime, pure_bf16=bf16, batches=batches))
        except Exception as e:  # noqa: BLE001  one broken run must not lose the others on a paid node
            print(f"RUN_FAILED {name} {regime}: {type(e).__name__}: {e}"[:400], flush=True)
            runs.append({"variant": name, "regime": regime, "error": f"{type(e).__name__}: {e}"[:400]})
            torch.cuda.empty_cache()
        if not smoke:
            save(res)
    if smoke:
        bad = [r for r in runs if "error" in r]
        print(f"SMOKE {'FAILED' if bad else 'OK'}: {len(runs) - len(bad)}/{len(runs)} runs, peak "
              f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
        sys.exit(1 if bad else 0)
    print("BENCH_RESULT " + json.dumps(res), flush=True)
    print(f"wrote {save(res)}", flush=True)
