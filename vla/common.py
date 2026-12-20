"""Shared pieces of the small VLA: the frozen pretrained VLM (SmolVLM2), image preprocessing, the frozen image
features that get cached, and the prompt layout the frozen language model reads.

The policy follows SmolVLA's recipe (Shukor et al. 2025) at the smallest public size:
  frozen SigLIP-B/16 vision encoder (512 px) -> frozen pixel-shuffle connector (64 tokens per camera, width 576)
  -> frozen SmolLM2-135M language model over [User: <3 cameras> instruction <end_of_utterance> Assistant:]
  -> a NEW action expert (trained) that attends to the language model's keys/values at every layer.
Only the expert learns, so everything up to the connector is computed once per camera frame and cached
(cache_features.py), and the language model runs forward-only during training.

Backbone variants (BACKBONES): "nano" (above, the default) and "micro16", SmolVLA's own backbone: SmolVLM2-500M with
the first 16 of its 32 LM layers (width 960). A run picks one with train.py --variant; its checkpoints carry it as
config.json's "variant" (absent = nano, every run before micro16), and every script that loads a checkpoint reads it
from there (config_variant). The feature cache is per variant (Backbone.cache), as the connector's width differs.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

# nano's backbone (the default variant); BACKBONES below holds every variant
VLM_ID = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
VLM_REVISION = "9cda5c165b28c68a52e9bb542d2b89f0f6963709"  # the Hub's main on 2026-11-27 (last modified 2026-11-13,
# before the feature cache of 2026-11-26), so every run so far used these weights although they asked for "main"
CAMERAS = ("head", "left_wrist", "right_wrist")  # RoboEval camera names; one overview + both wrists (ALOHA layout)
IMG = 512           # SmolVLM's vision encoder resolution; the 256 px sim frames are upsampled (as SmolVLA does)
TOKENS_PER_CAM = 64  # 32 x 32 patches, pixel-shuffled 4 x 4 -> 8 x 8 tokens
VLM_WIDTH = 576     # nano's LM width = the connector's output width; a variant's is BACKBONES[variant].width
HORIZON = 30         # action chunk: 30 steps = 1.5 s at 20 Hz, as the reference solution uses. The DEFAULT chunk length
# and the length of the cached target chunks (cache_features.py); a model's own length is ExpertCfg.horizon (train.py
# --horizon H trains on the first H steps), read from a checkpoint with config_horizon()
STATE_DIM = 30       # 14 arm joints + 2 gripper openings + 14 joint velocities (action_repr.make_state)
ACTION_DIM = 14      # 2 arms x (3 position + 3 rotation-vector) + 2 grippers, "cumulative" representation

# One canonical instruction per task family (task_index 0 of the demos' paraphrase list). With a frozen language
# model and 8 tasks the instruction mainly tells the policy WHICH task; the demos carry 10 paraphrases each.
INSTRUCTIONS = {
    "LiftPot": "Use both grippers to pick up the kitchen pot and raise it.",
    "LiftTray": "Use both grippers to pick up the breakfast tray and raise it.",
    "StackTwoBlocks": "Take one cube and place it directly on top of the second cube.",
    "StackSingleBookShelf": "Grab the book from the counter and set it on a shelf.",
    "CubeHandover": "Grab the rod and pass it across to the opposite gripper.",
    "PackBox": "Seal the packing box by closing its two open flaps.",
    "PickSingleBookFromTable": "Pick up the book from the table.",
    "RotateValve": "Use your hands to turn both valves in the counterclockwise direction.",
}


@dataclass(frozen=True)
class Backbone:
    """A frozen pretrained SmolVLM2 and how much of its language model (LM) the policy keeps. The LM shape numbers are
    the HF text_config's (transformers.AutoConfig); VLA (model.py) checks them against the loaded model."""
    vlm_id: str
    revision: str
    width: int        # LM hidden size = the connector's output width = the width of one cached image token
    lm_layers: int    # the LM's first lm_layers layers are kept; the rest are deleted after loading (SmolVLA)
    heads: int        # LM query heads, KV heads, head dim and RoPE base: the expert shares the LM's attention
    kv: int
    hd: int
    cache: str        # the feature cache's prefix under $ROBORL_S3 (cache_features.py writes it, train.py reads it)
    rope_theta: float = 100000.0


BACKBONES = {
    # SmolVLM2-256M: SigLIP-B/16 (512 px) + SmolLM2-135M-class LM, all 30 layers (MLP 1536, vocab 49280)
    "nano": Backbone(VLM_ID, VLM_REVISION, width=VLM_WIDTH, lm_layers=30, heads=9, kv=3, hd=64, cache="vla/cache/v1"),
    # SmolVLM2-500M: the same SigLIP-B/16 at 512 px and 4 x 4 pixel shuffle (64 tokens per camera), LM of 32 layers
    # (width 960, 15 heads, 5 KV heads, head dim 64, MLP 2560, vocab 49280), cut to its first 16 layers as SmolVLA
    # does (Shukor et al. 2025: num_vlm_layers = 16). Revision: the Hub's main on 2026-12-20 (last modified 2026-11-13)
    "micro16": Backbone("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad",
                        width=960, lm_layers=16, heads=15, kv=5, hd=64, cache="vla/cache/v1_micro16"),
}
VARIANT = "nano"  # the default variant


def config_variant(config: dict) -> str:
    """Backbone variant of a checkpoint from its config.json dict (vla/train.py): config["variant"]; checkpoints from
    before variants existed lack it and are nano."""
    v = config.get("variant", VARIANT)
    if v not in BACKBONES:
        raise ValueError(f"unknown backbone variant {v!r} (known: {', '.join(BACKBONES)})")
    return v


def config_horizon(config: dict) -> int:
    """Action chunk length of a checkpoint from its config.json dict (vla/train.py): config["expert"]["horizon"];
    checkpoints from before the chunk length was configurable lack it and are 30-step models."""
    return int((config.get("expert") or {}).get("horizon", HORIZON))


def load_vlm(device="cuda", dtype=torch.bfloat16, revision=None, variant=VARIANT):
    """The pretrained SmolVLM2 backbone of `variant` (vision encoder, connector, language model), frozen, in eval mode.
    revision None = the variant's pinned revision (Backbone.revision)."""
    from transformers import AutoModelForImageTextToText

    bb = BACKBONES[variant]
    full = AutoModelForImageTextToText.from_pretrained(bb.vlm_id, revision=revision or bb.revision, torch_dtype=dtype)
    vlm = full.model  # drop the LM head: the policy never generates text
    del full
    tm = vlm.text_model
    if bb.lm_layers < len(tm.layers):  # keep the first lm_layers; the others are freed here, before .to(device)
        tm.layers = tm.layers[:bb.lm_layers]
        tm.config.num_hidden_layers = bb.lm_layers  # the KV cache allocates one entry per configured layer
        if getattr(tm.config, "layer_types", None):
            tm.config.layer_types = tm.config.layer_types[:bb.lm_layers]
    vlm = vlm.to(device).eval()
    for p in vlm.parameters():
        p.requires_grad_(False)
    return vlm


def load_tokenizer(revision=None, variant=VARIANT):
    from transformers import AutoTokenizer

    bb = BACKBONES[variant]
    return AutoTokenizer.from_pretrained(bb.vlm_id, revision=revision or bb.revision)


def preprocess(frames: torch.Tensor) -> torch.Tensor:
    """uint8 [N, H, W, 3] camera frames -> the vision encoder's input [N, 3, 512, 512] in [-1, 1]
    (SmolVLM's processor: resize to 512, rescale to [0, 1], normalise with mean = std = 0.5)."""
    x = frames.permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != IMG or x.shape[-2] != IMG:
        x = F.interpolate(x, size=(IMG, IMG), mode="bicubic", align_corners=False).clamp(0, 1)
    return (x - 0.5) / 0.5


@torch.no_grad()
def image_features(vlm, pixels: torch.Tensor) -> torch.Tensor:
    """[N, 3, 512, 512] -> [N, 64, width] (576 nano, 960 micro16): SigLIP, then the pixel-shuffle connector. This is
    what gets cached."""
    h = vlm.vision_model(pixel_values=pixels.to(vlm.dtype)).last_hidden_state  # [N, 1024, 768]
    return vlm.connector(h)


class Prompt:
    """Token layout of the prefix, as SmolVLM2's chat template lays out a user turn with images:
        <|im_start|>User:  [<fake_token_around_image><global-img><image>x64<fake_token_around_image>] x 3 cameras
        <instruction><end_of_utterance>\\nAssistant:
    Image slots come first, so they sit at the same positions for every task; only the instruction length varies
    (right-padded, with an attention mask)."""

    def __init__(self, tokenizer, n_cams=len(CAMERAS)):
        tok = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        fake, glob, img = (tokenizer.convert_tokens_to_ids(t) for t in
                           ("<fake_token_around_image>", "<global-img>", "<image>"))
        head = tok("<|im_start|>User:")
        for _ in range(n_cams):
            head += [fake, glob] + [img] * TOKENS_PER_CAM + [fake]
        self.image_token = img
        self.head = head
        self.tails = [tok(INSTRUCTIONS[f] + "<end_of_utterance>\nAssistant:") for f in INSTRUCTIONS]
        self.length = len(head) + max(len(t) for t in self.tails)
        ids = torch.zeros(len(self.tails), self.length, dtype=torch.long)
        mask = torch.zeros(len(self.tails), self.length, dtype=torch.bool)
        for i, t in enumerate(self.tails):
            ids[i, :len(head) + len(t)] = torch.tensor(head + t)
            mask[i, :len(head) + len(t)] = True
        self.ids, self.mask = ids, mask  # [n_tasks, L]
        self.image_pos = torch.tensor([i for i, t in enumerate(head) if t == img])  # [n_cams * 64]

    def embeds(self, embed_tokens, feats: torch.Tensor, task: torch.Tensor):
        """feats [B, n_cams * 64, width] cached image tokens, task [B] -> inputs_embeds [B, L, width], mask [B, L]."""
        dev = feats.device
        ids, mask = self.ids.to(dev)[task], self.mask.to(dev)[task]
        x = embed_tokens(ids)
        x[:, self.image_pos.to(dev)] = feats.to(x.dtype)
        return x, mask
