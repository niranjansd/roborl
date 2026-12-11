"""Shared pieces of the small VLA: the frozen pretrained VLM (SmolVLM2-256M), image preprocessing, the frozen image
features that get cached, and the prompt layout the frozen language model reads.

The policy follows SmolVLA's recipe (Shukor et al. 2025) at the smallest public size:
  frozen SigLIP-B/16 vision encoder (512 px) -> frozen pixel-shuffle connector (64 tokens per camera, width 576)
  -> frozen SmolLM2-135M language model over [User: <3 cameras> instruction <end_of_utterance> Assistant:]
  -> a NEW action expert (trained) that attends to the language model's keys/values at every layer.
Only the expert learns, so everything up to the connector is computed once per camera frame and cached
(cache_features.py), and the language model runs forward-only during training.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

VLM_ID = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
VLM_REVISION = "9cda5c165b28c68a52e9bb542d2b89f0f6963709"  # the Hub's main on 2026-11-27 (last modified 2026-11-13,
# before the feature cache of 2026-11-26), so every run so far used these weights although they asked for "main"
CAMERAS = ("head", "left_wrist", "right_wrist")  # RoboEval camera names; one overview + both wrists (ALOHA layout)
IMG = 512           # SmolVLM's vision encoder resolution; the 256 px sim frames are upsampled (as SmolVLA does)
TOKENS_PER_CAM = 64  # 32 x 32 patches, pixel-shuffled 4 x 4 -> 8 x 8 tokens
VLM_WIDTH = 576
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


def config_horizon(config: dict) -> int:
    """Action chunk length of a checkpoint from its config.json dict (vla/train.py): config["expert"]["horizon"];
    checkpoints from before the chunk length was configurable lack it and are 30-step models."""
    return int((config.get("expert") or {}).get("horizon", HORIZON))


def load_vlm(device="cuda", dtype=torch.bfloat16, revision=VLM_REVISION):
    """The pretrained SmolVLM2 backbone (vision encoder, connector, language model), frozen, in eval mode."""
    from transformers import AutoModelForImageTextToText

    full = AutoModelForImageTextToText.from_pretrained(VLM_ID, revision=revision, torch_dtype=dtype)
    vlm = full.model.to(device).eval()  # drop the LM head: the policy never generates text
    for p in vlm.parameters():
        p.requires_grad_(False)
    return vlm


def load_tokenizer(revision=VLM_REVISION):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(VLM_ID, revision=revision)


def preprocess(frames: torch.Tensor) -> torch.Tensor:
    """uint8 [N, H, W, 3] camera frames -> the vision encoder's input [N, 3, 512, 512] in [-1, 1]
    (SmolVLM's processor: resize to 512, rescale to [0, 1], normalise with mean = std = 0.5)."""
    x = frames.permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != IMG or x.shape[-2] != IMG:
        x = F.interpolate(x, size=(IMG, IMG), mode="bicubic", align_corners=False).clamp(0, 1)
    return (x - 0.5) / 0.5


@torch.no_grad()
def image_features(vlm, pixels: torch.Tensor) -> torch.Tensor:
    """[N, 3, 512, 512] -> [N, 64, 576]: SigLIP, then the pixel-shuffle connector. This is what gets cached."""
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
        """feats [B, n_cams * 64, 576] cached image tokens, task [B] -> inputs_embeds [B, L, 576], mask [B, L]."""
        dev = feats.device
        ids, mask = self.ids.to(dev)[task], self.mask.to(dev)[task]
        x = embed_tokens(ids)
        x[:, self.image_pos.to(dev)] = feats.to(x.dtype)
        return x, mask
