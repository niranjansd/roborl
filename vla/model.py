"""The small VLA: a frozen SmolVLM2 prefix and a trainable flow-matching action expert (π0 / SmolVLA layout).

Training sees cached image features (cache_features.py); the policy (policy.py) computes them live with the same
frozen encoder. Shapes for one sample (nano; micro16 in brackets, see expert_cfg):
  prefix  : ~225 tokens = 3 cameras x (64 image tokens + 3 markers) + chat words + instruction, through the frozen LM
  suffix  : 1 state token + H noisy action tokens, through the expert (30 layers, width 432 [16, 720]); H =
            ExpertCfg.horizon, the chunk length (30 = 1.5 s at 20 Hz for every run before E5; saved in config.json's
            "expert" dict, and a checkpoint whose config lacks it is a 30-step model)
  attention: at layer i, every suffix token attends to [LM layer i keys/values over the prefix, suffix keys/values]
The expert's layers start as the identity (adaLN-Zero, as in DiT): every residual branch is multiplied by a gate
that the flow time predicts and that is initialised to zero.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from vla.common import ACTION_DIM, BACKBONES, HORIZON, STATE_DIM, VARIANT, Prompt


@dataclass(frozen=True)
class ExpertCfg:
    depth: int = 30          # one expert layer per LM layer (SmolLM2-135M has 30)
    width: int = 432         # 0.75 x the LM width, as SmolVLA sizes its expert
    mlp: int = 1152
    heads: int = 9           # must equal the LM's query heads / KV heads / head dim to share its attention
    kv: int = 3
    hd: int = 64
    rope_theta: float = 100000.0  # the LM's RoPE base, so expert positions continue the prefix's
    horizon: int = HORIZON   # action chunk length H (steps at 20 Hz); only the normalisation buffers' shape and the
    # number of action tokens depend on it, so the weights' shapes do not: an H-step expert has the same parameters


def expert_cfg(variant: str = VARIANT, horizon: int = HORIZON) -> ExpertCfg:
    """The expert's shape for a backbone variant, by the rules behind nano's numbers (expert_cfg("nano") equals
    ExpertCfg()): one layer per kept LM layer; the LM's query heads, KV heads, head dim and RoPE base (to share its
    attention); width 0.75 x the LM width (SmolVLA); MLP 8/3 x the width (nano: 432 -> 1152; the small-VLA
    benchmark's micro16, 720 -> 1920, reports/smallvla/bench_small_vla.py). micro16: 16 layers, width 720, MLP 1920,
    15 / 5 heads."""
    bb = BACKBONES[variant]
    width, mlp = bb.width * 3 // 4, bb.width * 2  # 8/3 x (0.75 x LM width) = 2 x LM width
    assert width * 4 == bb.width * 3 and mlp * 3 == width * 8, (bb.width, width, mlp)
    return ExpertCfg(depth=bb.lm_layers, width=width, mlp=mlp, heads=bb.heads, kv=bb.kv, hd=bb.hd,
                     rope_theta=bb.rope_theta, horizon=horizon)


class RMS(nn.Module):
    """RMSNorm; with a condition it is adaptive (scale, shift, residual gate from the flow time), zero-initialised."""

    def __init__(self, w, cond=None):
        super().__init__()
        self.mod = nn.Linear(cond, 3 * w) if cond else None
        if self.mod is None:
            self.weight = nn.Parameter(torch.zeros(w))
        else:
            nn.init.zeros_(self.mod.weight)
            nn.init.zeros_(self.mod.bias)

    def forward(self, x, c=None):
        y = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
        if self.mod is None:
            return y * (1 + self.weight), None
        scale, shift, gate = self.mod(c)[:, None].chunk(3, -1)
        return y * (1 + scale) + shift, gate


class Layer(nn.Module):
    def __init__(self, c: ExpertCfg):
        super().__init__()
        w = c.width
        self.c = c
        self.n1, self.n2 = RMS(w, w), RMS(w, w)
        self.q, self.k = nn.Linear(w, c.heads * c.hd, bias=False), nn.Linear(w, c.kv * c.hd, bias=False)
        self.v, self.o = nn.Linear(w, c.kv * c.hd, bias=False), nn.Linear(c.heads * c.hd, w, bias=False)
        self.gate, self.up = nn.Linear(w, c.mlp, bias=False), nn.Linear(w, c.mlp, bias=False)
        self.down = nn.Linear(c.mlp, w, bias=False)

    def forward(self, x, cond, rope, kp, vp, mask):
        c, (B, T, _) = self.c, x.shape
        h, g = self.n1(x, cond)
        q = rope(self.q(h).view(B, T, c.heads, c.hd).transpose(1, 2))
        k = rope(self.k(h).view(B, T, c.kv, c.hd).transpose(1, 2))
        v = self.v(h).view(B, T, c.kv, c.hd).transpose(1, 2)
        k, v = torch.cat([kp.to(k.dtype), k], 2), torch.cat([vp.to(v.dtype), v], 2)
        rep = c.heads // c.kv  # grouped-query attention: each KV head serves `rep` query heads
        a = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).flatten(2)) * g
        h, g = self.n2(x, cond)
        return x + self.down(F.gelu(self.gate(h), approximate="tanh") * self.up(h)) * g


def rope_fn(pos: torch.Tensor, hd: int, theta: float):
    """RoPE in the Llama convention (rotate the two halves), positions [B, T] -> apply([B, H, T, hd])."""
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=pos.device).float() / hd))
    ang = pos.float()[..., None] * inv  # [B, T, hd/2]
    cos, sin = ang.cos()[:, None], ang.sin()[:, None]

    def apply(x):
        x1, x2 = x.float().chunk(2, -1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)
    return apply


def cache_kv(cache):
    """Per-layer (keys, values) [B, kv, L, hd] out of a transformers Cache (keys already rotated by RoPE)."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return [(k, v) for k, v in cache]


class Expert(nn.Module):
    def __init__(self, c: ExpertCfg = ExpertCfg()):
        super().__init__()
        self.c = c
        w = c.width
        self.state_in = nn.Linear(STATE_DIM, w)
        self.act_in = nn.Linear(ACTION_DIM, w)
        self.time_mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.depth))
        self.norm = RMS(w, w)
        self.act_out = nn.Linear(w, ACTION_DIM)
        # normalisation of the inputs and targets (set from the training data, saved with the weights)
        self.register_buffer("state_mean", torch.zeros(STATE_DIM))
        self.register_buffer("state_std", torch.ones(STATE_DIM))
        self.register_buffer("act_mean", torch.zeros(c.horizon, ACTION_DIM))
        self.register_buffer("act_std", torch.ones(c.horizon, ACTION_DIM))

    def time_embedding(self, t):
        half = self.c.width // 2
        freq = torch.exp(-math.log(250.0) * torch.arange(half, device=t.device) / half) / 0.004
        return self.time_mlp(torch.cat([(t[:, None] * freq).sin(), (t[:, None] * freq).cos()], -1))

    def velocity(self, x_t, t, state, kvs, pmask, lengths):
        """x_t [B, H, 14] normalised noisy actions, t [B], state [B, 30] normalised, kvs per-layer prefix K/V,
        pmask [B, L] valid prefix tokens, lengths [B] -> flow velocity [B, H, 14]."""
        B, T = x_t.shape[0], 1 + x_t.shape[1]
        x = torch.cat([self.state_in(state)[:, None], self.act_in(x_t)], 1)
        cond = self.time_embedding(t).to(x.dtype)
        rope = rope_fn(lengths[:, None] + torch.arange(T, device=x.device), self.c.hd, self.c.rope_theta)
        mask = torch.cat([pmask, torch.ones(B, T, dtype=torch.bool, device=x.device)], 1)[:, None, None]
        for layer, (kp, vp) in zip(self.layers, kvs):
            x = layer(x, cond, rope, kp, vp, mask)
        return self.act_out(self.norm(x, cond)[0])[:, 1:]


class VLA(nn.Module):
    """Frozen SmolVLM2 (passed in, common.load_vlm) + trainable expert (its shape: expert_cfg(variant), or a
    checkpoint's config["expert"])."""

    def __init__(self, vlm, tokenizer, cfg: ExpertCfg = ExpertCfg()):
        super().__init__()
        self.vlm = vlm  # frozen; not part of the saved state
        self.prompt = Prompt(tokenizer)
        self.expert = Expert(cfg)
        tc = vlm.text_model.config
        assert (tc.num_attention_heads, tc.num_key_value_heads, tc.num_hidden_layers) == (cfg.heads, cfg.kv, cfg.depth)
        assert len(vlm.text_model.layers) == cfg.depth, (len(vlm.text_model.layers), cfg.depth)  # one per expert layer
        assert (getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads) == cfg.hd
        assert float(tc.rope_theta) == cfg.rope_theta
        self.width = int(tc.hidden_size)  # the image tokens' width (common.Backbone.width)

    def config(self) -> dict:
        return asdict(self.expert.c)

    @property
    def horizon(self) -> int:
        """Action chunk length H of this model (ExpertCfg.horizon)."""
        return self.expert.c.horizon

    @torch.no_grad()
    def prefix(self, feats, task):
        """feats [B, 3*64, width] image tokens, task [B] -> per-layer LM K/V, prefix mask, prefix lengths.
        The LM is frozen and causal, exactly as pretrained; it runs forward only."""
        tm = self.vlm.text_model
        x, mask = self.prompt.embeds(tm.embed_tokens, feats, task)
        out = tm(inputs_embeds=x, attention_mask=mask.long(), use_cache=True)
        return cache_kv(out.past_key_values), mask, mask.sum(1)

    def loss(self, feats, task, state, actions, pad):
        """Flow-matching loss (π0): x_t = t * noise + (1 - t) * actions, the expert predicts noise - actions.
        state [B, 30] and actions [B, H, 14] raw (H = the model's horizon); pad [B, H] marks steps past the episode
        end."""
        e = self.expert
        assert actions.shape[1] == e.c.horizon, (tuple(actions.shape), e.c.horizon)  # [B, 1, 14] would broadcast
        kvs, pmask, lengths = self.prefix(feats, task)
        s = (state - e.state_mean) / e.state_std
        a = (actions - e.act_mean) / e.act_std
        B = a.shape[0]
        t = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(a.device) * 0.999 + 0.001  # π0's time distribution
        noise = torch.randn_like(a)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * a
        v = e.velocity(x_t, t, s, kvs, pmask, lengths)
        err = (v.float() - (noise - a)).pow(2).mean(-1)  # [B, H]
        keep = (~pad).float()
        return (err * keep).sum() / keep.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, feats, task, state, steps=10, generator=None, n=1, noise=None, temp=1.0):
        """Integrate the flow from noise (t = 1) to actions (t = 0) with `steps` Euler steps -> raw actions [B*n, H, 14]
        (H = self.horizon).
        n > 1 draws n chunks per input from different starting noise (rows b*n ... b*n+n-1 belong to input b); the
        prefix (images + words through the frozen VLM) is computed once and shared, so extra samples cost only the
        expert. Their spread is the model's uncertainty about what to do next.
        `noise` [B*n, H, 14] (normalised action space) replaces the N(0, I) draw: the starting point that the flow
        carries to an action chunk. DSRL (vla/dsrl.py) chooses it; `generator` is then unused.
        `temp` scales the N(0, I) draw (noise temperature): below 1 the flow starts nearer the mean of its noise, so it
        produces more typical chunks (the 1st place uses 0.1-0.4). It does not touch an explicit `noise`."""
        e, H = self.expert, self.expert.c.horizon
        kvs, pmask, lengths = self.prefix(feats, task)
        if n > 1:
            kvs = [(k.repeat_interleave(n, 0), v.repeat_interleave(n, 0)) for k, v in kvs]
            pmask, lengths, state = (x.repeat_interleave(n, 0) for x in (pmask, lengths, state))
        s = (state - e.state_mean) / e.state_std
        if noise is None:
            x = torch.randn(state.shape[0], H, ACTION_DIM, device=state.device, generator=generator) * temp
        else:
            assert tuple(noise.shape) == (state.shape[0], H, ACTION_DIM), (tuple(noise.shape), state.shape[0], H)
            x = noise.to(device=state.device, dtype=torch.float32)
        for i in range(steps):
            t = torch.full((x.shape[0],), 1 - i / steps, device=x.device)
            x = x - e.velocity(x, t, s, kvs, pmask, lengths).float() / steps
        return x * e.act_std + e.act_mean


# Expert types. config.json's "expert" dict is the expert's config; its "type" says which class: absent = "adaln"
# (Expert above, every run before the SmolVLA expert), "smolvla" = vla/smolvla.py's copy of SmolVLA's expert (micro16
# only). Scripts that rebuild a model from a checkpoint go through these two functions.
EXPERT_TYPES = ("adaln", "smolvla")


def expert_type(expert: dict) -> str:
    """The expert type of a checkpoint's config["expert"] dict ("adaln" when it has no "type")."""
    t = (expert or {}).get("type", "adaln")
    if t not in EXPERT_TYPES:
        raise ValueError(f"unknown expert type {t!r} (known: {', '.join(EXPERT_TYPES)})")
    return t


def make_expert(expert: dict) -> nn.Module:
    """A fresh expert module of the type and shape in config["expert"] (load expert.pt into it)."""
    if expert_type(expert) == "smolvla":
        from vla.smolvla import SmolExpert, SmolExpertCfg

        return SmolExpert(SmolExpertCfg(**expert))
    return Expert(ExpertCfg(**expert))


def build_vla(vlm, tokenizer, expert: dict) -> nn.Module:
    """VLA (adaln) or SmolVLA (smolvla) around the frozen `vlm`, from config["expert"]."""
    if expert_type(expert) == "smolvla":
        from vla.smolvla import SmolExpertCfg, SmolVLA

        return SmolVLA(vlm, tokenizer, SmolExpertCfg(**expert))
    return VLA(vlm, tokenizer, ExpertCfg(**expert))
