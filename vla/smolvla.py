"""SmolVLA's action expert (lerobot/smolvla_base) and the way SmolVLA feeds it, on the micro16 backbone and its cache.

    python vla/train.py --variant micro16 --expert smolvla --expert-init smolvla_base ...   # robot-pretrained expert
    python vla/train.py --variant micro16 --expert smolvla --expert-init scratch ...        # same architecture, fresh

micro16 IS SmolVLA's backbone (SmolVLM2-500M, first 16 LM layers; smolvla_base's VLM tensors are bit-identical to the
pinned SmolVLM2-500M revision), but model.py's Expert is our own design. This file is a second expert type that copies
SmolVLA's, so that smolvla_base's expert weights load into it. config.json's "expert" dict carries type "smolvla" and
the init (a missing type = model.py's adaLN expert), and model.build_vla / model.make_expert rebuild it from there.

Reference: lerobot 0.7.1, policies/smolvla/modeling_smolvla.py (VLAFlowMatching) and smolvlm_with_expert.py
(SmolVLMWithExpertModel), with smolvla_base's config (attention_mode cross_attn, self_attn_every_n_layers 2,
add_image_special_tokens false, tokenizer_max_length 48, min/max_period 0.004/4.0, num_steps 10). What it does:
  prefix   3 cameras x 64 image tokens (the connector's output, as cached) x sqrt(960), no image special tokens;
           the instruction + "\\n" (lerobot's newline step), tokenized as lerobot does (this tokenizer adds no special
           tokens), right-padded to 48 with <|im_end|>, embedded x sqrt(960); then ONE state token, state_proj(state
           padded to 32 dims), at the LM's width. 192 + 48 + 1 = 241 tokens.
           Attention (make_att_2d_masks): images and words form one block that attends both ways (not causal); the state
           token sees that block and itself; nothing in the prefix sees the state; pads are masked as keys everywhere.
           Position ids = (running count of valid tokens) - 1, so pads do not advance them.
           The frozen LM's 16 layers run with SmolVLA's own attention code, whose RoPE base is 10,000 (apply_rope's
           default), not the 100,000 the LM was pretrained with: copied, as the pretrained expert reads these K/V.
  suffix   H action tokens: action_time_mlp_out(silu(action_time_mlp_in([action_in_proj(x_t), sincos(t)]))), with
           sincos = sin and cos of 2 pi t / period over 360 periods geometric from 0.004 to 4.0 (computed in float64).
  expert   16 Llama decoder layers of width 720 (RMSNorm eps 1e-5, q 720 -> 960 = 15 heads x 64, k/v -> 320 = 5 KV heads
           x 64, SiLU MLP 2048, no biases), one per LM layer:
             even layers (0, 2, ..., 14): self-attention jointly with the prefix. Keys/values = [LM layer i's roped K/V
               of the 241 prefix tokens, the expert's own roped K/V]; RoPE at positions n_valid + 0..H-1; the action
               tokens are CAUSAL among themselves (each att_mask is 1) and see every valid prefix token.
             odd layers: cross-attention to the prefix only. K = k_proj(LM layer i's roped prefix keys, 5 x 64 = 320
               wide), V = v_proj(its values) (k/v_proj are 320 -> 320; the projected keys are not roped again);
               queries roped at positions 0..H-1.
           final RMSNorm, then action_out_proj in float32 -> velocity.
  flow     x_t = t * noise + (1 - t) * actions, target noise - actions, t ~ Beta(1.5, 1) * 0.999 + 0.001, loss = MSE on
           the real action dims and valid steps. Sampling: Euler from t = 1, dt = -1/steps, x += dt * v (10 steps).
  advantage token (ours, off unless SmolExpertCfg.advantage; vla/train_rl.py): adv_vec, one zero-initialised vector of
           the expert's width, added to every action token after the time MLP for samples whose token is active, the
           analogue of RoboEvalSolution's advantage AdaRMS vector (pi_modified.py). sample(cfg=w) runs classifier-free
           guidance: v_u + w (v_c - v_u), token off / on, the prefix shared. Without the flag nothing changes, bit for
           bit (checked on smolvla_pt_6M_cos: ~/data/learnrl/reports/roadmap/winner_small/build_rl.md).
Training: the LM stays frozen and runs forward only for images + words (they never attend to the state), but state_proj
trains (smolvla_base's train_state_proj), so the state token's own path through the 16 LM layers keeps its graph:
one token per sample, a small extra cost.

Deviations from SmolVLA, forced by our data or chosen to keep the comparison with micro16 clean:
  - chunk H = 30 (not 50). The action tokens attend causally, so a 30-token chunk computes exactly what the first 30
    tokens of a 50-token chunk would.
  - state (30 dims: joints, grippers, joint speeds) and actions (14 dims, cumulative end-effector representation)
    are not SO100's; they are padded with zeros to 32. state_proj, action_in_proj and action_out_proj are fresh (not
    loaded) in both arms, keeping their smolvla_base shapes ([960, 32], [720, 32], [32, 720]).
  - noise lives in the 14 real action dims only; the 18 padded dims of x_t are 0 in training and in sampling, and the
    velocity's padded dims are dropped. SmolVLA draws noise in all 32 dims, trains on the real dims only and lets the
    padded dims drift under an untrained velocity at inference. Equivalent to a 14-input action_in_proj, which is
    fresh anyway; it keeps DSRL's and the noise probes' 14-dim noise.
  - normalisation: our mean/std per state dim and per (chunk step, action dim) from the training frames (SmolVLA:
    mean/std per dim), the same as nano/micro16.
  - instruction: one canonical sentence per task (common.INSTRUCTIONS), as for nano/micro16; not SmolVLA's data.
  - images: the cache was made with bicubic upsampling 256 -> 512 (SmolVLA's resize_with_pad is bilinear; the frames
    are square, so no padding either way). Camera order head, left wrist, right wrist.
  - precision: fp32 master weights under bf16 autocast (SmolVLA stored the expert's layers in bf16, its cross k/v and
    projections in fp32, and ran without autocast); attention through SDPA (SmolVLA: eager, fp32 softmax). Padded
    prefix tokens attend to themselves here instead of uniformly to every token (their outputs are masked everywhere,
    so valid tokens are unaffected).
  - scratch init: SmolVLA's own (Llama init, normal(0, 0.02) for the expert's layers, ones for the norms, PyTorch's
    default for the cross-attention k/v and the five projections). The fresh projections draw the same numbers in
    both arms (they are created before anything loads).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from vla.common import ACTION_DIM, CAMERAS, HORIZON, INSTRUCTIONS, STATE_DIM, TOKENS_PER_CAM

SMOLVLA_BASE = "lerobot/smolvla_base"
SMOLVLA_BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"  # the Hub's main on 2026-12-23 (last modified
# 2026-10-06); its VLM tensors equal SmolVLM2-500M at common.BACKBONES["micro16"].revision bit for bit
SMOLVLA_BASE_LOCAL = Path.home() / "data" / "learnrl" / "smolvla_base"  # hf_hub_download(local_dir=...) copy, if any
INITS = ("smolvla_base", "scratch")
EXPERT_KEY = "model.vlm_with_expert.lm_expert."  # smolvla_base's names for the expert's layers and final norm
LOADED_TOP = ("action_time_mlp_in", "action_time_mlp_out")  # loaded from model.<name>
FRESH = ("state_proj", "action_in_proj", "action_out_proj")  # robot-specific: never loaded (SO100 semantics)


@dataclass(frozen=True)
class SmolExpertCfg:
    type: str = "smolvla"        # model.expert_type(): config.json's expert["type"]
    init: str = "scratch"        # how training started: "smolvla_base" (pretrained) or "scratch"; a record only
    init_revision: str = ""      # smolvla_base's revision when init == "smolvla_base"
    depth: int = 16              # one expert layer per LM layer (micro16 keeps 16)
    width: int = 720             # 0.75 x 960
    mlp: int = 2048              # lerobot's get_intermediate_size(720)
    heads: int = 15              # the LM's query heads, KV heads and head dim (shared attention)
    kv: int = 5
    hd: int = 64
    vlm_width: int = 960
    self_attn_every: int = 2     # layers i % 2 == 0 self-attend jointly with the prefix, the others cross-attend
    max_state_dim: int = 32
    max_action_dim: int = 32
    lang_len: int = 48           # tokenizer_max_length, padding "max_length"
    min_period: float = 0.004
    max_period: float = 4.0
    rope_base: float = 10000.0   # SmolVLA's apply_rope default, for the LM layers and the expert alike
    rms_eps: float = 1e-5
    init_std: float = 0.02       # the LM config's initializer_range (scratch init)
    horizon: int = HORIZON       # action chunk length H
    advantage: bool = False      # advantage conditioning (vla/train_rl.py): adv_vec, a zero-init vector added to every
    #                              action token after the time MLP when the sample's advantage token is active

    def __post_init__(self):
        assert self.type == "smolvla", self.type
        assert self.init in INITS, self.init


def smolvla_cfg(init: str, horizon: int = HORIZON) -> SmolExpertCfg:
    return SmolExpertCfg(init=init, init_revision=SMOLVLA_BASE_REVISION if init == "smolvla_base" else "",
                         horizon=horizon)


def rope_cs(pos: torch.Tensor, hd: int, base: float):
    """SmolVLA's apply_rope, part 1 (its math verbatim): positions [B, L] -> cos, sin [B, L, 1, hd/2]. Computed once per
    pass and shared by every layer (apply_rope recomputes them per call: the same numbers, more kernels)."""
    freq_exponents = (2.0 / hd) * torch.arange(hd // 2, dtype=torch.float32, device=pos.device)
    timescale = base ** freq_exponents
    radians = (pos[..., None].to(torch.float32) / timescale[None, None, :])[..., None, :]
    return torch.cos(radians), torch.sin(radians)


def rope(x: torch.Tensor, cs) -> torch.Tensor:
    """SmolVLA's apply_rope, part 2: x [B, L, H, D] rotated by rope_cs's (cos, sin), halves convention, in fp32."""
    cos, sin = cs
    dtype = x.dtype
    x = x.to(torch.float32)
    x1, x2 = x.split(x.shape[-1] // 2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(dtype)


def sincos_time(t: torch.Tensor, dim: int, min_period: float, max_period: float) -> torch.Tensor:
    """create_sinusoidal_pos_embedding (openpi / lerobot), in float64: t [B] -> [B, dim]."""
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64, device=t.device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = t[..., None] * scaling_factor
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=-1)


def pad_to(x: torch.Tensor, dim: int) -> torch.Tensor:
    return F.pad(x, (0, dim - x.shape[-1])) if x.shape[-1] < dim else x


def attend(q, k, v, mask):
    """q [B, H, Tq, hd], k/v [B, KV, Tk, hd] (grouped-query: query head h reads KV head h // (H / KV)), bool mask."""
    rep = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, k.to(q.dtype).repeat_interleave(rep, 1),
                                          v.to(q.dtype).repeat_interleave(rep, 1), attn_mask=mask)


class RMSNorm(nn.Module):
    """transformers' LlamaRMSNorm."""

    def __init__(self, w: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(w))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        h = x.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dt)


class Attn(nn.Module):
    def __init__(self, c: SmolExpertCfg, cross: bool):
        super().__init__()
        kv_in = c.kv * c.hd if cross else c.width  # cross: re-projects the LM's 5 x 64 keys / values
        self.q_proj = nn.Linear(c.width, c.heads * c.hd, bias=False)
        self.k_proj = nn.Linear(kv_in, c.kv * c.hd, bias=False)
        self.v_proj = nn.Linear(kv_in, c.kv * c.hd, bias=False)
        self.o_proj = nn.Linear(c.heads * c.hd, c.width, bias=False)


class MLP(nn.Module):
    def __init__(self, c: SmolExpertCfg):
        super().__init__()
        self.gate_proj = nn.Linear(c.width, c.mlp, bias=False)
        self.up_proj = nn.Linear(c.width, c.mlp, bias=False)
        self.down_proj = nn.Linear(c.mlp, c.width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SmolLayer(nn.Module):
    def __init__(self, c: SmolExpertCfg, i: int):
        super().__init__()
        self.c, self.i = c, i
        self.cross = not (c.self_attn_every > 0 and i % c.self_attn_every == 0)
        self.input_layernorm = RMSNorm(c.width, c.rms_eps)
        self.self_attn = Attn(c, self.cross)
        self.post_attention_layernorm = RMSNorm(c.width, c.rms_eps)
        self.mlp = MLP(c)

    def forward(self, x, ctx):
        c, (B, T, _) = self.c, x.shape
        a = self.self_attn
        h = self.input_layernorm(x)
        if self.cross:
            q = rope(a.q_proj(h).view(B, T, c.heads, c.hd), ctx["cs_cross"])
            k, v = ctx["cross"][self.i]
            mask = ctx["cross_mask"]
        else:
            q = rope(a.q_proj(h).view(B, T, c.heads, c.hd), ctx["cs_self"])
            k = rope(a.k_proj(h).view(B, T, c.kv, c.hd), ctx["cs_self"]).transpose(1, 2)
            v = a.v_proj(h).view(B, T, c.kv, c.hd).transpose(1, 2)
            k = torch.cat([ctx["k"][self.i].to(k.dtype), k], 2)
            v = torch.cat([ctx["v"][self.i].to(v.dtype), v], 2)
            mask = ctx["self_mask"]
        o = attend(q.transpose(1, 2), k, v, mask)
        x = x + a.o_proj(o.transpose(1, 2).flatten(2))
        return x + self.mlp(self.post_attention_layernorm(x))


class SmolExpert(nn.Module):
    """Every trainable tensor of the SmolVLA policy (the 16 expert layers, final norm, state / action projections and
    time MLP) plus our normalisation buffers. Parameter names follow lerobot's, so smolvla_base loads by name."""

    def __init__(self, c: SmolExpertCfg = SmolExpertCfg()):
        super().__init__()
        self.c = c
        self.layers = nn.ModuleList(SmolLayer(c, i) for i in range(c.depth))
        self.norm = RMSNorm(c.width, c.rms_eps)
        self.state_proj = nn.Linear(c.max_state_dim, c.vlm_width)
        self.action_in_proj = nn.Linear(c.max_action_dim, c.width)
        self.action_out_proj = nn.Linear(c.width, c.max_action_dim)
        self.action_time_mlp_in = nn.Linear(2 * c.width, c.width)
        self.action_time_mlp_out = nn.Linear(c.width, c.width)
        # SmolVLA's init: the expert is a transformers LlamaModel (normal(0, initializer_range) for its Linear layers,
        # ones for its norms); the cross-attention k/v_proj replace those after it is built (PyTorch's default init),
        # and so are the projections above.
        for layer in self.layers:
            a, m = layer.self_attn, layer.mlp
            for lin in (a.q_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj) + (() if layer.cross else
                                                                                   (a.k_proj, a.v_proj)):
                nn.init.normal_(lin.weight, 0.0, c.init_std)
        self.register_buffer("state_mean", torch.zeros(STATE_DIM))
        self.register_buffer("state_std", torch.ones(STATE_DIM))
        self.register_buffer("act_mean", torch.zeros(c.horizon, ACTION_DIM))
        self.register_buffer("act_std", torch.ones(c.horizon, ACTION_DIM))
        if c.advantage:  # created last and zero: the other tensors draw the same init, and the model starts unchanged
            self.adv_vec = nn.Parameter(torch.zeros(c.width))

    def context(self, pre: dict, H: int) -> dict:
        """The prefix (SmolVLA.prefix) -> everything the H action tokens attend to, per layer: the cross layers' K/V
        projections (they depend only on the prefix, so sampling computes them once for all Euler steps), masks and
        positions."""
        c = self.c
        pm = pre["pmask"]
        B, L = pm.shape
        cross = []
        for i, layer in enumerate(self.layers):
            if not layer.cross:
                cross.append(None)
                continue
            a = layer.self_attn
            k = pre["k"][i].transpose(1, 2).reshape(B, L, c.kv * c.hd)  # [B, L, 5 x 64], heads-major as lerobot's
            v = pre["v"][i].transpose(1, 2).reshape(B, L, c.kv * c.hd)
            cross.append((a.k_proj(k).view(B, L, c.kv, c.hd).transpose(1, 2),
                          a.v_proj(v).view(B, L, c.kv, c.hd).transpose(1, 2)))
        ar = torch.arange(H, device=pm.device)
        causal = torch.ones(H, H, dtype=torch.bool, device=pm.device).tril()
        return dict(pre, cross=cross, cs_self=rope_cs(pre["n_valid"][:, None] + ar, c.hd, c.rope_base),
                    cs_cross=rope_cs(ar[None].expand(B, H), c.hd, c.rope_base),
                    self_mask=torch.cat([pm[:, None, None, :].expand(B, 1, H, L), causal.expand(B, 1, H, H)], -1),
                    cross_mask=pm[:, None, None, :])

    def velocity(self, x_t, t, ctx, hidden: list | None = None, adv: torch.Tensor | None = None):
        """x_t [B, H, 14] normalised noisy actions, t [B], ctx (context()) -> velocity [B, H, 14] (float32).
        `hidden`, if a list, receives the action tokens after the time MLP and after every layer. `adv` [B] (bool or
        0/1): where true, adv_vec is added to every action token after the time MLP (the advantage token is active;
        RoboEvalSolution's pi_modified.py adds its advantage_adarms_vec to the action expert's conditioning the same
        way). None = no advantage term at all (the unconditional model, and every model without the token)."""
        c = self.c
        emb = self.action_in_proj(pad_to(x_t, c.max_action_dim))
        te = sincos_time(t, c.width, c.min_period, c.max_period).to(emb.dtype)
        x = torch.cat([emb, te[:, None, :].expand_as(emb)], 2)
        x = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(x)))
        if adv is not None:
            if not c.advantage:
                raise ValueError("this expert has no advantage token (SmolExpertCfg.advantage is False)")
            x = x + adv.to(x.dtype)[:, None, None] * self.adv_vec.to(x.dtype)
        if hidden is not None:
            hidden.append(x)
        for layer in self.layers:
            x = layer(x, ctx)
            if hidden is not None:
                hidden.append(x)
        x = self.norm(x)
        with torch.autocast(x.device.type, enabled=False):  # SmolVLA: suffix_out.to(float32), fp32 action_out_proj
            v = self.action_out_proj(x.to(torch.float32))
        return v[..., :ACTION_DIM]


class SmolPrompt:
    """The language tokens SmolVLA's preprocessor makes: instruction + "\\n", right-padded to 48 (one per task)."""

    def __init__(self, tokenizer, length: int = 48):
        enc = [tokenizer(INSTRUCTIONS[f] + "\n", max_length=length, truncation=True, padding="max_length",
                         padding_side="right") for f in INSTRUCTIONS]
        self.ids = torch.tensor([e["input_ids"] for e in enc], dtype=torch.long)  # [n_tasks, 48]
        self.mask = torch.tensor([e["attention_mask"] for e in enc], dtype=torch.bool)
        self.length = length


class SmolVLA(nn.Module):
    """Frozen SmolVLM2-500M (micro16: common.load_vlm(variant="micro16")) + SmolExpert; the same interface as
    model.VLA (expert, horizon, width, config, prefix, loss, sample)."""

    def __init__(self, vlm, tokenizer, cfg: SmolExpertCfg = SmolExpertCfg()):
        super().__init__()
        self.vlm = vlm  # frozen; not part of the saved state
        self.prompt = SmolPrompt(tokenizer, cfg.lang_len)
        self.expert = SmolExpert(cfg)
        tc = vlm.text_model.config
        hd = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
        assert (tc.hidden_size, tc.num_attention_heads, tc.num_key_value_heads, hd) == (
            cfg.vlm_width, cfg.heads, cfg.kv, cfg.hd), "the SmolVLA expert needs micro16's LM (960 wide, 15/5 heads)"
        assert len(vlm.text_model.layers) == cfg.depth, (len(vlm.text_model.layers), cfg.depth)
        self.width = int(tc.hidden_size)
        self.n_img = len(CAMERAS) * TOKENS_PER_CAM

    def config(self) -> dict:
        return asdict(self.expert.c)

    @property
    def horizon(self) -> int:
        return self.expert.c.horizon

    def _lm_layer(self, layer, x, cs, mask, past=None, mlp=True):
        """One frozen LM layer as SmolVLA runs it (forward_attn_layer + the residual / MLP of its forward): x [B, T, W],
        cs = rope_cs(positions [B, T]); past = (K, V) [B, kv, L, hd] of earlier tokens to attend to as well.
        -> x, this layer's K, V."""
        c, (B, T, _) = self.expert.c, x.shape
        sa = layer.self_attn
        h = layer.input_layernorm(x)
        q = rope(sa.q_proj(h).view(B, T, -1, c.hd), cs).transpose(1, 2)
        k = rope(sa.k_proj(h).view(B, T, -1, c.hd), cs).transpose(1, 2)
        v = sa.v_proj(h).view(B, T, -1, c.hd).transpose(1, 2)
        kk, vv = (k, v) if past is None else (torch.cat([past[0], k], 2), torch.cat([past[1], v], 2))
        x = x + sa.o_proj(attend(q, kk, vv, mask).transpose(1, 2).flatten(2))
        if mlp:
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return x, k, v

    def prefix(self, feats, task, state_n):
        """feats [B, 3*64, 960] cached image tokens, task [B], state_n [B, 30] normalised state -> dict with per-layer
        roped K/V of the 241 prefix tokens (k, v: lists of [B, 5, 241, 64]), pmask [B, 241] (valid tokens) and n_valid
        [B]. Images + words go through the frozen LM without a graph (they never attend to the state); the state
        token's path keeps its graph when grad is enabled, so state_proj trains."""
        tm, e = self.vlm.text_model, self.expert
        dev, B, W = feats.device, feats.shape[0], self.width
        dt = tm.embed_tokens.weight.dtype
        ids, lmask = self.prompt.ids.to(dev)[task], self.prompt.mask.to(dev)[task]
        valid = torch.cat([torch.ones(B, feats.shape[1], dtype=torch.bool, device=dev), lmask], 1)  # [B, L0]
        L0 = valid.shape[1]
        n_ctx = valid.sum(1)  # valid image + word tokens = the state token's position
        with torch.no_grad():
            img = feats.to(dt)
            img = img * torch.tensor(W ** 0.5, dtype=img.dtype, device=dev)  # as embed_prefix (in the LM's dtype)
            x = torch.cat([img, tm.embed_tokens(ids) * math.sqrt(W)], 1)
            cs = rope_cs(valid.long().cumsum(1) - 1, e.c.hd, e.c.rope_base)  # position ids = valid count - 1
            # one bidirectional block over the valid tokens; a pad attends only to itself (finite, never read)
            mask = ((valid[:, None, :] & valid[:, :, None]) | torch.eye(L0, dtype=torch.bool, device=dev))[:, None]
            ks, vs = [], []
            n = len(tm.layers)
            for i, layer in enumerate(tm.layers):
                x, k, v = self._lm_layer(layer, x, cs, mask, mlp=i < n - 1)  # the last MLP feeds nothing
                ks.append(k)
                vs.append(v)
        s = e.state_proj(pad_to(state_n, e.c.max_state_dim))[:, None]  # [B, 1, 960]
        scs = rope_cs(n_ctx[:, None], e.c.hd, e.c.rope_base)
        smask = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)[:, None, None]
        for i, layer in enumerate(tm.layers):
            s, k, v = self._lm_layer(layer, s, scs, smask, past=(ks[i], vs[i]), mlp=i < n - 1)
            ks[i] = torch.cat([ks[i], k.to(ks[i].dtype)], 2)
            vs[i] = torch.cat([vs[i], v.to(vs[i].dtype)], 2)
        return dict(k=ks, v=vs, pmask=smask[:, 0, 0], n_valid=n_ctx + 1)

    def loss(self, feats, task, state, actions, pad, adv: torch.Tensor | None = None):
        """Flow-matching loss as SmolVLA's (and VLA.loss's): state [B, 30] and actions [B, H, 14] raw, pad [B, H].
        adv [B]: the per-sample advantage-token mask (SmolExpert.velocity); None = no token (every run before RL)."""
        e = self.expert
        assert actions.shape[1] == e.c.horizon, (tuple(actions.shape), e.c.horizon)
        s = (state - e.state_mean) / e.state_std
        a = (actions - e.act_mean) / e.act_std
        ctx = e.context(self.prefix(feats, task, s), a.shape[1])
        B = a.shape[0]
        t = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(a.device) * 0.999 + 0.001
        noise = torch.randn_like(a)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * a
        v = e.velocity(x_t, t, ctx, adv=adv)
        err = (v.float() - (noise - a)).pow(2).mean(-1)  # [B, H]
        keep = (~pad).float()
        return (err * keep).sum() / keep.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, feats, task, state, steps=10, generator=None, n=1, noise=None, temp=1.0, cfg=None):
        """As VLA.sample (same arguments, same draws): Euler from noise at t = 1 to actions at t = 0, x += dt * v with
        dt = -1/steps (SmolVLA's euler_integrate) -> raw actions [B*n, H, 14].
        cfg (models trained with the advantage token only): None = no token (as before); 0 = unconditional (token
        off); 1 = conditional (token on); otherwise classifier-free guidance v = v_u + cfg * (v_c - v_u), the two
        passes sharing the prefix and its K/V (RoboEvalSolution: cfg_scale 2.5-9.4 per task)."""
        e, H = self.expert, self.expert.c.horizon
        s = (state - e.state_mean) / e.state_std
        pre = self.prefix(feats, task, s)
        if n > 1:
            pre = dict(k=[k.repeat_interleave(n, 0) for k in pre["k"]], v=[v.repeat_interleave(n, 0) for v in pre["v"]],
                       pmask=pre["pmask"].repeat_interleave(n, 0), n_valid=pre["n_valid"].repeat_interleave(n, 0))
            state = state.repeat_interleave(n, 0)
        ctx = e.context(pre, H)
        if noise is None:
            x = torch.randn(state.shape[0], H, ACTION_DIM, device=state.device, generator=generator) * temp
        else:
            assert tuple(noise.shape) == (state.shape[0], H, ACTION_DIM), (tuple(noise.shape), state.shape[0], H)
            x = noise.to(device=state.device, dtype=torch.float32)
        dt = -1.0 / steps
        for i in range(steps):
            t = torch.full((x.shape[0],), 1.0 + i * dt, dtype=torch.float32, device=x.device)
            if cfg is None:
                v = e.velocity(x, t, ctx).float()
            else:
                on = torch.ones(x.shape[0], device=x.device)
                if cfg == 0:
                    v = e.velocity(x, t, ctx, adv=on * 0).float()
                elif cfg == 1:
                    v = e.velocity(x, t, ctx, adv=on).float()
                else:
                    v_u = e.velocity(x, t, ctx, adv=on * 0).float()
                    v = v_u + cfg * (e.velocity(x, t, ctx, adv=on).float() - v_u)
            x = x + dt * v
        return x * e.act_std + e.act_mean


def smolvla_base_file(revision: str = SMOLVLA_BASE_REVISION) -> Path:
    """smolvla_base's model.safetensors at `revision`: the local copy in SMOLVLA_BASE_LOCAL when there is one (an
    hf_hub_download(local_dir=...) of that revision), else downloaded anonymously into the HF cache (the cloud)."""
    from huggingface_hub import hf_hub_download

    local = SMOLVLA_BASE_LOCAL if (SMOLVLA_BASE_LOCAL / "model.safetensors").exists() else None
    return Path(hf_hub_download(SMOLVLA_BASE, "model.safetensors", revision=revision, token=False,
                                local_dir=str(local) if local else None))


@torch.no_grad()
def load_smolvla_base(expert: SmolExpert, path: str | Path, projections: bool = False) -> dict:
    """Copy smolvla_base's expert into `expert`: the 16 layers, the final norm and the time MLP. The robot-specific
    state_proj / action_in_proj / action_out_proj stay as they are, unless `projections` (equivalence tests only).
    Every other expert parameter must be loaded, with smolvla_base's exact shape. -> counts for the run's config."""
    from safetensors import safe_open

    sd = expert.state_dict()
    top = LOADED_TOP + (FRESH if projections else ())
    got = {}
    with safe_open(str(path), "pt") as f:
        for k in f.keys():
            if k.startswith(EXPERT_KEY):
                name = k[len(EXPERT_KEY):]
            elif k.startswith("model.") and k.split(".")[1] in top:
                name = k[len("model."):]
            else:
                continue
            if name not in sd:
                raise KeyError(f"smolvla_base tensor {k} has no place in the expert ({name})")
            t = f.get_tensor(k)
            if tuple(t.shape) != tuple(sd[name].shape):
                raise ValueError(f"{k}: smolvla_base {tuple(t.shape)} vs expert {tuple(sd[name].shape)}")
            got[name] = t
    params = dict(expert.named_parameters())
    fresh = sorted(k for k in params if k not in got)
    want_fresh = [] if projections else sorted(f"{p}.{w}" for p in FRESH for w in ("weight", "bias"))
    if fresh != want_fresh:
        raise ValueError(f"expert parameters not in smolvla_base: {fresh} (expected {want_fresh})")
    for k, t in got.items():
        sd[k].copy_(t.to(sd[k].dtype))
    loaded = sum(t.numel() for t in got.values())
    total = sum(p.numel() for p in params.values())
    return dict(repo=SMOLVLA_BASE, file=Path(path).name, loaded_params=loaded, total_params=total,
                loaded_fraction=loaded / total, fresh=fresh)
