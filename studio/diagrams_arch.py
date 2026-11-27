"""(a) The nano VLA: architecture diagram (still) and data flow (animation).

Every fact is from the code or the checkpoint config (no memory):
  roborl/vla/model.py   prefix ~225 tokens = 3 cameras x (64 image tokens + 3 markers) + chat words + instruction;
                        suffix = 1 state token + 30 noisy action tokens; expert 30 layers, width 432, MLP 1152,
                        9 query / 3 KV heads; at layer i the suffix attends to [LM layer i K/V over the prefix, its
                        own K/V]; adaLN-Zero gates from the flow time, zero-initialised; sample(): 10 Euler steps
                        from t = 1 (noise) to t = 0 (actions), x <- x - v / steps
  roborl/vla/common.py  SigLIP-B/16 at 512 px, pixel shuffle -> 64 tokens per camera, width 576; SmolLM2-135M;
                        cameras head / left_wrist / right_wrist; HORIZON 30 (1.5 s at 20 Hz); STATE_DIM 30
                        (14 joints + 2 grippers + 14 joint velocities); ACTION_DIM 14 (2 arms x (3 position +
                        3 rotation vector) + 2 grippers)
  roborl/vla/train.py   only the expert trains, on cached image features; the LM runs forward-only
  vla/play.py (HZ = 20, --replan 8 "eval: 8"), RoboEvalSolution scripts/rollout.py (control_frequency 20, replan 8)
  ~/data/learnrl/vla_ckpt/nano_bc1/ckpt_003000k/config.json: trainable 99,327,614, depth 30, width 432
Images and hand paths are real: the nano 3M evaluation's LiftPot episode at seed 100002 (a success, 82 steps):
camera tiles from its recorded video, hand positions from its rollout store (state_ee, measured, 20 Hz).
The denoising picture in the animation is schematic: x_t = t*eps + (1-t)*a drawn around that measured window.
"""
from __future__ import annotations

import functools
import json

import numpy as np

from studio import common
from studio import diagrams_style as S

CKPT_CONFIG = common.DATA / "vla_ckpt/nano_bc1/ckpt_003000k/config.json"
EVAL = common.DATA / "vla_eval/nano_bc1_3M"
VIDEO = EVAL / "videos/LiftPot/LiftPot_seed100002_success.mp4"
STORE = EVAL / "stores/w02"
EPISODE_SEED = 100002
REPLAN, HZ, HORIZON, FLOW_STEPS = 8, 20, 30, 10   # play.py / rollout.py; vla/common.py HORIZON; model.sample
INSTRUCTION = "Use both grippers to pick up the kitchen pot and raise it."  # vla/common.py INSTRUCTIONS["LiftPot"]
STILL_T0 = 40                                      # the window shown in the still: contains the grasp (step 47)


@functools.lru_cache(maxsize=1)
def facts() -> dict:
    cfg = json.loads(CKPT_CONFIG.read_text())
    return dict(trainable=int(cfg["trainable"]), depth=cfg["expert"]["depth"], width=cfg["expert"]["width"],
                mlp=cfg["expert"]["mlp"], heads=cfg["expert"]["heads"], kv=cfg["expert"]["kv"],
                horizon=int(cfg["horizon"]), cameras=list(cfg["cameras"]))


@functools.lru_cache(maxsize=1)
def episode() -> dict:
    """Hand positions [T, 2, 3] (left, right; measured), gripper commands [T, 2] of the episode."""
    meta = json.loads((STORE / "episodes.json").read_text())
    ep = next(e for e in meta if e["family"] == "LiftPot" and e["seed"] == EPISODE_SEED)
    a, n = int(ep["start"]), int(ep["steps"])
    ee = np.load(STORE / "arrays/state_ee.npy", mmap_mode="r")[a:a + n]
    act = np.load(STORE / "arrays/actions.npy", mmap_mode="r")[a:a + n]
    pos = np.stack([ee[:, 0:3], ee[:, 6:9]], 1).astype(np.float64)      # per arm: position (3) + rotvec (3)
    return dict(pos=pos, grip=np.asarray(act[:, 12:14], np.float64), steps=n, success=bool(ep["success"]))


@functools.lru_cache(maxsize=16)
def camera_tiles(step: int) -> tuple:
    """The 3 policy cameras at an env step, cropped from the eval video's tiles (head | front | left | right wrist,
    256 px each under a 56 px header; the burnt-in labels are cropped off)."""
    frames = common.read_video(VIDEO, step, step + 1) or common.read_video(VIDEO, 0, 1)
    f = frames[0]
    return tuple(np.ascontiguousarray(f[56 + 30:312, x + 15:x + 241]) for x in (0, 512, 768))


def chunk_window(t0: int) -> np.ndarray:
    """Measured hand positions over the 30 steps [t0, t0 + 30) (clamped at the episode end) -> [30, 2, 3]."""
    p = episode()["pos"]
    return p[np.minimum(np.arange(t0, t0 + HORIZON), len(p) - 1)]


# ── layout ────────────────────────────────────────────────────────────────────
DESIGN_H = 1290
MAX_SQUEEZE = 12   # px per flexible gap (6 of them) before the whole drawing is scaled down instead


def layout(W: int, H: int) -> dict:
    u = W / 1080
    m = 34 * u
    gap = 150 * u
    colw = (W - 2 * m - gap) / 2
    L = dict(u=u, m=m, W=W, H=H, colw=colw, gap=gap, xl=m, xr=W - m - colw)
    g = max((H - DESIGN_H * u) / 6, -MAX_SQUEEZE * u)  # share extra height; compress gently when it is shorter
    y = 18 * u
    L["legend_y"] = y + 22 * u
    y += 58 * u + g
    cam = 150 * u
    L["cams"] = [(m + i * (cam + 12 * u), y, cam) for i in range(3)]
    ix = m + 3 * (cam + 12 * u) + 14 * u
    L["instr"] = (ix, y, W - m - ix, cam)
    y += cam + 58 * u + g
    L["vision"] = (m, y, 3 * cam + 24 * u, 92 * u)
    L["tok"] = (ix, y, W - m - ix, 92 * u)
    y += 92 * u + 26 * u + g * 0.5
    L["state"] = (L["xr"], y, colw, 84 * u)
    L["prefix_label_y"] = y + 70 * u
    y += 84 * u + 22 * u
    L["prefix"] = (m, y, colw + gap * 0.62, 56 * u)
    L["suffix"] = (L["xr"], y, colw, 56 * u)
    y += 56 * u + 44 * u + g * 0.5
    th = 262 * u + 1.6 * g
    L["lm"] = (L["xl"], y, colw, th)
    L["ex"] = (L["xr"], y, colw, th)
    y += th + 30 * u + g * 0.7
    oh = 300 * u + 0.9 * g
    L["chunk"] = (m, y, colw + gap - 26 * u, oh)
    L["flow"] = (L["xr"], y, colw, oh)
    L["note_y"] = y + oh + 30 * u
    return L


def _img(ax, arr, x, y, s, z=3):
    ax.imshow(arr, extent=(x, x + s, y + s, y), zorder=z, interpolation="lanczos")


def _layers(ax, x, y, w, h, n, color, pal, lit=None, z=3):
    """A tower of n thin layer bars (top = last layer). lit: per-layer 0..1 highlight."""
    pitch = h / n
    for i in range(n):
        yy = y + h - (i + 1) * pitch
        f = 0.0 if lit is None else float(lit[i])
        fc = S.mix(pal["bg"], color, 0.30 + 0.65 * f)
        S.box(ax, x, yy + pitch * 0.2, w, pitch * 0.6, fc, fc, lw=0, r=min(3, pitch * 0.3), z=z)


def _strip(ax, x, y, w, h, colors, alphas, u):
    n = len(colors)
    sw = w / n
    for k, (c, a) in enumerate(zip(colors, alphas)):
        S.box(ax, x + k * sw + 0.5 * u, y, max(1.0, sw - 1.0 * u), h, c, "none", lw=0, r=1.5, z=3, alpha=a)


def project(p: np.ndarray, c: np.ndarray) -> tuple:
    """Cabinet view from behind the robot: screen right = robot's right (-y), up = +z, forward (+x) recedes
    up-right at 30 degrees, half scale. Returns metres in screen axes (x right, y up)."""
    d = p - c
    k = 0.5
    return -d[..., 1] + k * np.cos(np.pi / 6) * d[..., 0], d[..., 2] + k * np.sin(np.pi / 6) * d[..., 0]


def draw(ax, pal: dict, L: dict, st: dict | None = None):
    """The diagram. st = None: the still. Otherwise one animation state:
    {"cams": env step of the images, "tok": 0..1, "lm": 0..1, "kv": 0..1, "flow": Euler steps done (0..10),
     "pulse": 0..1, "exec": actions executed of this chunk, "t0": env step of this call, "call": index}"""
    u, m, W = L["u"], L["m"], L["W"]
    F = facts()
    fg, mu = pal["fg"], pal["muted"]
    anim = st is not None
    st = st or {}
    s_lab, s_txt = 22 * u, 20 * u

    # legend
    x = m
    x += S.pill(ax, x, L["legend_y"], "FROZEN", 18 * u, "#ffffff", pal["frozen"]) + 10 * u
    S.text(ax, x, L["legend_y"] + 7 * u, "pretrained, never updated", s_txt, mu)
    x += S.text_width("pretrained, never updated", s_txt) + 30 * u
    x += S.pill(ax, x, L["legend_y"], "TRAINED", 18 * u, "#ffffff", pal["trained"]) + 10 * u
    S.text(ax, x, L["legend_y"] + 7 * u, f"{F['trainable']:,} parameters", s_txt, mu)

    # inputs: 3 cameras (real frames) and the instruction
    step = int(st.get("cams", 0)) if anim else STILL_T0
    names = ["head", "left wrist", "right wrist"]
    for (cx, cy, cs), im, nm in zip(L["cams"], camera_tiles(step), names):
        _img(ax, im, cx, cy, cs)
        S.box(ax, cx, cy, cs, cs, "none", pal["edge"], lw=1.5, r=3, z=4)
        S.text(ax, cx + cs / 2, cy + cs + 25 * u, nm, s_txt, mu, ha="center")
    ix, iy, iw, ih = L["instr"]
    S.box(ax, ix, iy, iw, ih, pal["box"], pal["edge"], lw=1.5)
    S.text(ax, ix + 16 * u, iy + 32 * u, "instruction (one per task, 8 tasks)", s_txt, mu)
    S.para(ax, ix + 16 * u, iy + 68 * u, f"“{INSTRUCTION}”", 21 * u, fg, iw - 32 * u)

    # frozen encoders
    vx, vy, vw, vh = L["vision"]
    S.box(ax, vx, vy, vw, vh, pal["frozen_fill"], pal["frozen"], lw=2.5)
    S.text(ax, vx + 16 * u, vy + 35 * u, "SigLIP-B/16 → pixel shuffle", s_lab, fg, "semibold")
    S.text(ax, vx + 16 * u, vy + 69 * u, "512 px: 1,024 patches → 64 tokens / camera", s_txt, mu)
    for (cx, cy, cs) in L["cams"]:
        S.arrow(ax, cx + cs / 2, cy + cs + 33 * u, cx + cs / 2, vy - 3 * u, pal["arrow"], lw=2, head=11)
    tx, ty, tw, th = L["tok"]
    S.box(ax, tx, ty, tw, th, pal["frozen_fill"], pal["frozen"], lw=2.5)
    S.text(ax, tx + 16 * u, ty + 35 * u, "tokenizer + word embeddings", s_lab, fg, "semibold")
    S.text(ax, tx + 16 * u, ty + 69 * u, "inside the chat template", s_txt, mu)
    S.arrow(ax, tx + tw / 2, iy + ih + 3 * u, tx + tw / 2, ty - 3 * u, pal["arrow"], lw=2, head=11)

    # the prefix strip (to the LM) and the suffix strip (to the expert)
    px, py, pw, ph = L["prefix"]
    S.text(ax, px, L["prefix_label_y"], "prefix ≈ 225 tokens", s_lab, fg, "semibold")
    S.text(ax, px + S.text_width("prefix ≈ 225 tokens", s_lab, "semibold") + 12 * u, L["prefix_label_y"],
           "3 × (64 image + 3 markers) + words", s_txt, mu)
    slots = ["t"] * 4
    for _ in range(3):
        slots += ["m", "m"] + ["i"] * 64 + ["m"]
    slots += ["t"] * 20
    tok = float(st.get("tok", 1.0)) if anim else 1.0
    word = S.mix(pal["muted"], fg, 0.35)
    cols = [pal["frozen"] if s == "i" else (pal["muted"] if s == "m" else word) for s in slots]
    n = len(slots)
    alph = [0.2 + 0.8 * float(np.clip(tok * 1.3 - 0.3 * k / n, 0, 1)) for k in range(n)]
    _strip(ax, px, py, pw, ph, cols, alph, u)
    sw = pw / n
    c0 = 4
    for nm in names:
        a0 = px + (c0 + 2) * sw
        S.text(ax, a0 + 32 * sw, py + ph + 24 * u, nm, 18 * u, mu, ha="center")
        c0 += 67
    S.text(ax, px + (c0 + 10) * sw, py + ph + 24 * u, "words", 18 * u, mu, ha="center")
    lab_top = L["prefix_label_y"] - 30 * u
    S.arrow(ax, vx + vw / 2, vy + vh + 3 * u, vx + vw / 2, lab_top, pal["arrow"], lw=2, head=11)
    S.arrow(ax, px + pw - 10 * sw, ty + th + 3 * u, px + pw - 10 * sw, lab_top, pal["arrow"], lw=2, head=11)

    sx, sy, sw_, sh = L["state"]
    S.box(ax, sx, sy, sw_, sh, pal["box"], pal["edge"], lw=1.5)
    S.text(ax, sx + 16 * u, sy + 33 * u, "robot state: 30 numbers", s_lab, fg, "semibold")
    S.text(ax, sx + 16 * u, sy + 65 * u, "14 joints · 2 grippers · 14 speeds", s_txt, mu)
    qx, qy, qw, qh = L["suffix"]
    k_done = int(st.get("flow", FLOW_STEPS)) if anim else 0
    t_now = 1 - k_done / FLOW_STEPS
    rng = np.random.default_rng(3 + k_done + 31 * int(st.get("call", 0)))
    noisy = [S.mix(pal["trained_fill"], pal["trained"], float(np.clip(0.55 + 0.45 * (t_now * rng.normal()
             + (1 - t_now) * np.sin(j / 4.0)), 0.15, 1))) for j in range(30)]
    _strip(ax, qx, qy, qw, qh, [S.mix(pal["bg"], fg, 0.75)] + noisy, [1.0] * 31, u)
    S.text(ax, qx, qy + qh + 24 * u, "1 state", 18 * u, mu)
    S.text(ax, qx + qw, qy + qh + 24 * u, r"30 noisy action tokens $x_t$", 18 * u, mu, ha="right")
    S.arrow(ax, qx + qw / 62, sy + sh + 3 * u, qx + qw / 62, qy - 3 * u, pal["arrow"], lw=2, head=10)

    # towers
    lx, ly, lw, lh = L["lm"]
    ex, ey, ew, eh = L["ex"]
    head_h, foot_h = 84 * u, 80 * u
    S.box(ax, lx, ly, lw, lh, pal["frozen_fill"], pal["frozen"], lw=2.5)
    S.text(ax, lx + 16 * u, ly + 34 * u, "SmolLM2-135M language model", s_lab, fg, "semibold")
    S.text(ax, lx + 16 * u, ly + 64 * u, "30 layers · width 576 · causal", s_txt, mu)
    S.box(ax, ex, ey, ew, eh, pal["trained_fill"], pal["trained"], lw=2.5)
    S.text(ax, ex + 16 * u, ey + 34 * u, "action expert (new)", s_lab, fg, "semibold")
    S.text(ax, ex + 16 * u, ey + 64 * u, f"{F['depth']} layers · width {F['width']} · 99.3M",
           s_txt, mu)
    bar_y, bar_h = ly + head_h, lh - head_h - foot_h
    lm_lit = ex_lit = None
    if anim:
        p = float(st.get("lm", 0.0))
        lm_lit = np.clip(p * 36 - np.arange(30), 0, 1) * (1.0 if p < 1 else 0.5)
        ex_lit = np.full(30, float(st.get("pulse", 0.0)))
    _layers(ax, lx + 16 * u, bar_y, lw - 32 * u, bar_h, 30, pal["frozen"], pal, lm_lit)
    _layers(ax, ex + 16 * u, bar_y, ew - 32 * u, bar_h, 30, pal["trained"], pal, ex_lit)
    S.text(ax, lx + 16 * u, ly + lh - 44 * u, "runs once per call, forward only", s_txt, mu)
    S.text(ax, ex + 16 * u, ey + eh - 44 * u, r"adaLN-Zero gates from flow time $t$", s_txt, mu)
    kvp = float(st.get("kv", 1.0)) if anim else 1.0
    for j in range(2, 30, 5):
        yy = bar_y + bar_h - (j + 0.5) * bar_h / 30
        S.arrow(ax, lx + lw + 8 * u, yy, ex - 8 * u, yy, pal["frozen"], lw=2.4, head=12, alpha=0.2 + 0.8 * kvp)
    mid = (lx + lw + ex) / 2
    S.text(ax, mid, bar_y - 18 * u, "K, V", s_lab, fg, "semibold", ha="center")
    S.text(ax, mid, bar_y + bar_h + 30 * u, "layer i", s_txt, mu, ha="center")
    S.text(ax, mid, bar_y + bar_h + 56 * u, "→ layer i", s_txt, mu, ha="center")
    S.arrow(ax, lx + lw / 2, py + ph + 36 * u, lx + lw / 2, ly - 3 * u, pal["arrow"], lw=2, head=11)
    S.arrow(ax, ex + ew / 2, qy + qh + 34 * u, ex + ew / 2, ey - 3 * u, pal["arrow"], lw=2, head=11)

    draw_flow(ax, pal, L, st if anim else None)
    draw_chunk(ax, pal, L, st if anim else None)


def draw_flow(ax, pal, L, st):
    u = L["u"]
    fx, fy, fw, fh = L["flow"]
    fg, mu = pal["fg"], pal["muted"]
    anim = st is not None
    S.box(ax, fx, fy, fw, fh, pal["trained_fill"], pal["trained"], lw=2.5)
    S.text(ax, fx + 16 * u, fy + 34 * u, "10 Euler steps", 22 * u, fg, "semibold")
    S.text(ax, fx + 16 * u, fy + 76 * u, r"$x \leftarrow x - v_\theta(x,\,t)\,/\,10$", 27 * u, fg)
    S.text(ax, fx + 16 * u, fy + 112 * u, r"from $t=1$ (noise) to $t=0$", 20 * u, mu)
    k_done = int(st.get("flow", FLOW_STEPS)) if anim else FLOW_STEPS
    dy = fy + 142 * u
    dw = (fw - 32 * u) / FLOW_STEPS
    for k in range(FLOW_STEPS):
        on = k < k_done
        S.box(ax, fx + 16 * u + k * dw + 2 * u, dy, dw - 4 * u, 16 * u,
              pal["trained"] if on else S.mix(pal["trained_fill"], pal["trained"], 0.3), "none", lw=0, r=4, z=4)
    if anim:
        S.text(ax, fx + 16 * u, dy + 50 * u, f"step {k_done} / 10   t = {1 - k_done / FLOW_STEPS:.1f}", 20 * u,
               fg)
    else:
        S.text(ax, fx + 16 * u, dy + 50 * u, "output: 30 steps × 14", 20 * u, fg)
    S.text(ax, fx + 16 * u, dy + 80 * u, "per arm 3 position + 3 rotation,", 20 * u, mu)
    S.text(ax, fx + 16 * u, dy + 106 * u, "+ 2 grippers", 20 * u, mu)
    # loop back to the noisy tokens, along the right margin
    ex, ey, ew, eh = L["ex"]
    S.arrow(ax, ex + ew / 2, ey + eh + 3 * u, ex + ew / 2, fy - 3 * u, pal["arrow"], lw=2, head=11)
    qx, qy, qw, qh = L["suffix"]
    xr = L["W"] - L["m"] * 0.42
    ax.plot([fx + fw + 2 * u, xr, xr], [fy + fh * 0.32, fy + fh * 0.32, qy + qh / 2], color=pal["trained"],
            lw=2 * u, ls=(0, (5, 4)), zorder=3, alpha=0.9)
    S.arrow(ax, xr, qy + qh / 2, qx + qw + 3 * u, qy + qh / 2, pal["trained"], lw=2, head=10)
    S.text(ax, xr, (qy + qh / 2 + fy + fh * 0.32) / 2, "×10", 19 * u, pal["trained"], "bold", ha="center",
           va="center", rotation=90, zorder=6, bbox=dict(fc=pal["bg"], ec="none", pad=2))


def path_frame(w: float, h: float, t_lo: int, t_hi: int) -> tuple:
    """(pixels per metre, per-arm projected centre) so that both hands' paths over steps [t_lo, t_hi) fill a w x h
    pane at the same scale."""
    p = episode()["pos"]
    idx = np.minimum(np.arange(t_lo, t_hi), len(p) - 1)
    ext, ctr = [], []
    for arm in range(2):
        X, Y = project(p[idx, arm], np.zeros(3))
        ext.append((np.ptp(X), np.ptp(Y)))
        ctr.append(((X.max() + X.min()) / 2, (Y.max() + Y.min()) / 2))
    ex = np.max(ext, 0)
    return 0.86 * min(w / max(ex[0], 1e-3), h / max(ex[1], 1e-3)), ctr


def draw_chunk(ax, pal, L, st):
    """The chunk as two hand paths, the first 8 steps executed. Real measured paths of the eval episode."""
    u = L["u"]
    cx, cy, cw, ch = L["chunk"]
    fg, mu = pal["fg"], pal["muted"]
    anim = st is not None
    panel = S.box(ax, cx, cy, cw, ch, pal["box"], pal["edge"], lw=1.5)
    S.text(ax, cx + 16 * u, cy + 34 * u, "chunk: 30 steps = 1.5 s at 20 Hz", 22 * u, fg, "semibold")
    S.text(ax, cx + 16 * u, cy + 64 * u, "bright: 8 executed (0.4 s), then replan", 20 * u, mu)
    t0 = int(st.get("t0", 0)) if anim else STILL_T0
    k_done = int(st.get("flow", FLOW_STEPS)) if anim else FLOW_STEPS
    ex_n = int(st.get("exec", 0)) if anim else REPLAN
    fx, fy, fw, fh = L["flow"]
    S.arrow(ax, fx - 3 * u, fy + fh * 0.62, cx + cw + 3 * u, fy + fh * 0.62, pal["arrow"], lw=2, head=11)

    ep = episode()
    grip, pos = ep["grip"], ep["pos"]
    py0, py1 = cy + 92 * u, cy + ch - 62 * u
    half = (cw - 48 * u) / 2
    span = (t0, t0 + HORIZON) if not anim else (int(st.get("span_lo", 0)), int(st.get("span_hi", 46)))
    sc, ctr = path_frame(half, py1 - py0, *span)
    win = chunk_window(t0)
    tt = 1 - k_done / FLOW_STEPS
    if anim and tt > 0:  # schematic denoising: x_t = t * eps + (1 - t) * a around a = the measured window
        sd = 0.22 * (py1 - py0) / sc
        eps = np.random.default_rng(11 + t0).normal(0, sd, win.shape)
        win = win + tt * eps
        # say so in the picture: the model's real intermediate chunks were not recorded, only the executed path
        S.text(ax, cx + cw - 16 * u, cy + ch - 14 * u, "denoising frames: illustrative noise around the executed path",
               15 * u, mu, ha="right")
    for arm, (col, nm) in enumerate(((pal["left"], "left hand"), (pal["right"], "right hand"))):
        x0 = cx + 16 * u + arm * (half + 16 * u)
        S.text(ax, x0 + half / 2, py1 + 30 * u, nm, 20 * u, mu, ha="center")
        X = lambda p: x0 + half / 2 + (project(p, np.zeros(3))[0] - ctr[arm][0]) * sc  # noqa: E731,B023
        Y = lambda p: (py0 + py1) / 2 - (project(p, np.zeros(3))[1] - ctr[arm][1]) * sc  # noqa: E731,B023
        arts = []
        if anim and t0 > 0:  # what earlier calls executed: the measured trail so far
            tr = pos[:t0 + 1, arm]
            arts += ax.plot(X(tr), Y(tr), color=S.mix(pal["box"], col, 0.7), lw=4 * u, zorder=4,
                            solid_capstyle="round", solid_joinstyle="round")
        w = win[:, arm]
        arts += ax.plot(X(w), Y(w), color=S.mix(pal["box"], col, 0.42), lw=3.5 * u, zorder=4,
                        solid_capstyle="round", solid_joinstyle="round")
        if k_done >= FLOW_STEPS and ex_n > 0:
            e = w[:ex_n + 1]
            arts += ax.plot(X(e), Y(e), color=col, lw=7 * u, zorder=5, solid_capstyle="round",
                            solid_joinstyle="round")
        arts.append(ax.scatter(X(w[:1]), Y(w[:1]), s=(12 * u) ** 2, color=col, zorder=6, edgecolors=pal["box"],
                               linewidths=2 * u))
        if k_done >= FLOW_STEPS:
            closes = [j for j in range(HORIZON - 1) if t0 + j + 1 < len(grip)
                      and grip[t0 + j, arm] < 0.5 <= grip[t0 + j + 1, arm]]
            for j in closes:
                arts.append(ax.scatter(X(w[j + 1:j + 2]), Y(w[j + 1:j + 2]), s=(13 * u) ** 2, marker="D", color=fg,
                                       zorder=7, edgecolors=pal["box"], linewidths=2 * u))
            j = min(max(ex_n, 1) if anim else REPLAN, HORIZON - 1)
            arts.append(ax.scatter(X(w[j:j + 1]), Y(w[j:j + 1]), s=(10 * u) ** 2, color=pal["hilite"], zorder=8,
                                   edgecolors=pal["box"], linewidths=1.5 * u))
        for a in arts:
            a.set_clip_path(panel)
    bx = cx + cw - 20 * u - 0.05 * sc
    S.box(ax, bx, cy + 70 * u, 0.05 * sc, 4 * u, mu, "none", lw=0, r=1, z=6)
    S.text(ax, bx + 0.025 * sc, cy + 60 * u, "5 cm", 18 * u, mu, ha="center")


def ring(ax, pal, L, box, pad=7):
    u = L["u"]
    x, y, w, h = box
    S.box(ax, x - pad * u, y - pad * u, w + 2 * pad * u, h + 2 * pad * u, "none", pal["hilite"], lw=3.5 * u,
          r=16 * u, z=2.6)


def highlight(ax, pal, L, st):
    """An amber ring around the stage that is working in this frame."""
    if st.get("tok", 1.0) < 1.0:
        c = L["cams"]
        ring(ax, pal, L, (c[0][0], c[0][1], L["vision"][2], L["vision"][1] + L["vision"][3] - c[0][1]))
        ring(ax, pal, L, (L["instr"][0], L["instr"][1], L["instr"][2], L["tok"][1] + L["tok"][3] - L["instr"][1]))
    elif st.get("lm", 1.0) < 1.0:
        ring(ax, pal, L, L["lm"])
    elif st.get("kv", 1.0) < 1.0:
        lx, ly, lw, lh = L["lm"]
        u = L["u"]
        ring(ax, pal, L, (lx + lw + 4 * u, ly + 40 * u, L["ex"][0] - lx - lw - 8 * u, lh - 10 * u), pad=3)
    elif st.get("flow", 10) < FLOW_STEPS or (st.get("exec", 0) == 0):
        ring(ax, pal, L, L["ex"])
        ring(ax, pal, L, L["flow"])
    else:
        ring(ax, pal, L, L["chunk"])


def call_timeline(ax, pal, L, st, calls: int):
    """Bottom row: one 30-step bar per policy call, starting every 8 steps; solid = the 8 that run."""
    u, m, W = L["u"], L["m"], L["W"]
    y = L["note_y"] - 4 * u
    if y + 40 * u > L["H"]:
        return
    fg, mu = pal["fg"], pal["muted"]
    S.text(ax, m, y + 6 * u, "calls", 18 * u, mu)
    x0, x1 = m + 70 * u, W - m
    first = int(st.get("first", 0))
    T = (calls - 1) * REPLAN + HORIZON
    k = (x1 - x0) / T
    cur = int(st.get("call", 0))
    row = 13 * u
    for c in range(calls):
        if c > cur:
            break
        t0 = c * REPLAN
        yy = y - 10 * u + c * row
        a = 1.0 if c == cur else 0.55
        S.box(ax, x0 + t0 * k, yy, HORIZON * k, row - 4 * u, S.mix(pal["bg"], pal["trained"], 0.35), "none", lw=0,
              r=3, z=3, alpha=a)
        n = REPLAN if c < cur else int(st.get("exec", 0))
        if n and (c < cur or st.get("flow", 0) >= FLOW_STEPS):
            S.box(ax, x0 + t0 * k, yy, n * k, row - 4 * u, pal["trained"], "none", lw=0, r=3, z=4, alpha=a)
    for t in range(0, T + 1, REPLAN):
        S.text(ax, x0 + t * k, y + calls * row + 12 * u, f"{(t + first * REPLAN) / HZ:.1f} s", 16 * u, mu,
               ha="center")


def source_note(ax, pal, L):
    u = L["u"]
    y = L["note_y"]
    if y > L["H"] - 6 * u:
        return
    S.text(ax, L["m"], y, "\u25c6 gripper closes   \u25cf replan point   "
           "Paths and camera frames: nano 3M eval, LiftPot (measured)", 18 * u, pal["muted"])


def _fit(W: int, H: int) -> int:
    """Drawing width: the full width, unless the frame is too short for the layout at that width; then narrower
    (everything scales with it) and centred, so nothing overlaps at 4:5 with a long caption."""
    need = (DESIGN_H - 6 * MAX_SQUEEZE) * W / 1080
    return W if H >= need else int(W * H / need)


def _canvas(theme, W, H, draw_fn):
    pal = S.palette(theme)
    Wd = _fit(W, H)
    with S.RENDER_LOCK:
        fig = S.new_fig(Wd, H, pal)
        ax = S.board(fig, Wd, H)
        L = layout(Wd, H)
        draw_fn(ax, pal, L)
        img = S.to_image(fig)
    if Wd == W:
        return img
    if isinstance(img, S.SVGContent):  # vector output: same centring, the frame's background shows around it
        return img.placed(W, H, ((W - Wd) // 2, 0))
    from PIL import Image
    out = Image.new("RGB", (W, H), common.hex_rgb(pal["bg"]))
    out.paste(img, ((W - Wd) // 2, 0))
    return out


def render_still(theme: str, W: int, H: int, params: dict | None = None):
    def fn(ax, pal, L):
        draw(ax, pal, L, None)
        source_note(ax, pal, L)
    return _canvas(theme, W, H, fn)


# ── the animation ─────────────────────────────────────────────────────────────
def timeline(calls: int = 3, fps: int = 20, first: int = 3) -> list[dict]:
    """Animation states, one per frame. Call 1 walks through the whole pipeline; later calls are quicker replans
    (new images, same frozen pass, 10 new Euler steps, 8 more actions). first = index of the first call shown
    (call 3 starts at env step 24, as the hands begin to reach; the first second of the episode barely moves)."""
    out = []

    def add(st, sec=None, n=None):
        k = n if n is not None else max(1, int(round(sec * fps)))
        out.extend([dict(st) for _ in range(k)])

    for c in range(calls):
        t0 = (first + c) * REPLAN
        slow = c == 0
        base = dict(calls=calls, first=first, span_lo=first * REPLAN, span_hi=(first + calls - 1) * REPLAN + HORIZON,
                    cams=t0, t0=t0, call=c, tok=0.0, lm=0.0, kv=0.0, flow=0, pulse=0.0, exec=0)
        add(base, 0.7 if slow else 0.2)
        n = int((1.0 if slow else 0.4) * fps)
        for i in range(n):
            out.append({**base, "tok": (i + 1) / n})
        n = int((1.1 if slow else 0.45) * fps)
        for i in range(n):
            out.append({**base, "tok": 1.0, "lm": (i + 1) / n})
        n = int((0.5 if slow else 0.25) * fps)
        for i in range(n):
            out.append({**base, "tok": 1.0, "lm": 1.0, "kv": (i + 1) / n})
        per = max(1, int(round((0.22 if slow else 0.1) * fps)))
        for k in range(FLOW_STEPS):
            for i in range(per):
                out.append({**base, "tok": 1.0, "lm": 1.0, "kv": 1.0, "flow": k + 1, "pulse": 1.0 - i / per})
        done = {**base, "tok": 1.0, "lm": 1.0, "kv": 1.0, "flow": FLOW_STEPS}
        add(done, 0.4 if slow else 0.15)
        per = max(1, int(round(fps / HZ * (2 if slow else 1))))  # real time (20 Hz); the first call at half speed
        for e in range(1, REPLAN + 1):
            add({**done, "exec": e}, n=per)
        add({**done, "exec": REPLAN}, 0.8 if slow else 0.3)
    return out


def render_frame(theme: str, W: int, H: int, st: dict):
    def fn(ax, pal, L):
        draw(ax, pal, L, st)
        highlight(ax, pal, L, st)
        call_timeline(ax, pal, L, st, int(st.get("calls", 3)))
    return _canvas(theme, W, H, fn)
