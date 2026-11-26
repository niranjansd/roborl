"""Figures for the "Small π0.5-style VLA" tab.

    python3 -I make_smallvla_figs.py   -> fig_smallvla_{arch,regimes,params,memory}.png; with bench.json also
                                         fig_smallvla_speed.png and speed.csv (CPU only; no GPU used)

Reads bench.json (bench_small_vla.py) from $ROBORL_DATA/reports/smallvla/.
"""
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "smallvla"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
LB, LO, LG = "#e3eefc", "#fde8dd", "#f1f1f1"
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12.5,
    "legend.fontsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans",
})

# ---- Fig 1: the π0.5 template, with π0.5's and our micro16's sizes in each box ---------------------------------
fig, ax = plt.subplots(figsize=(13, 7.4))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7.4)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, dashed=False, size=11.0, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=2,
                                ls="--" if dashed else "-"))
    first, _, rest = text.partition("\n")
    ax.text(x + w / 2, y + h - 0.2, first, ha="center", va="top", fontsize=size + 0.6,
            fontweight="bold" if bold_first else None)
    ax.text(x + w / 2, y + h - 0.58, rest, ha="center", va="top", fontsize=size, linespacing=1.3)


def arrow(x0, y0, x1, y1, text=None, tx=None, ty=None, color=INK2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
    if text:
        ax.text(tx, ty, text, fontsize=11.5, color=INK2, ha="left", va="center")


box(0.05, 4.75, 2.0, 1.85, "3 cameras\nπ0.5: 224 px\nmicro16: 512 px", LG, GREY)
box(2.55, 4.75, 2.85, 1.85, "Vision encoder\nSigLIP, pretrained\nπ0.5: So400m/14, 412M\nmicro16: B/16, 86M", LB, BLUE)
box(5.9, 4.75, 2.5, 1.85, "Connector\nπ0.5: linear, 2M\nmicro16: pixel\nshuffle + linear, 12M", LB, BLUE)
box(8.8, 4.75, 3.2, 1.85, "Language model\nπ0.5: Gemma 2B, 18 layers\nmicro16: SmolLM2-360M,\nfirst 16 of 32 layers, 157M",
    LB, BLUE)
box(12.35, 4.75, 1.6, 1.85, "LM head\nFAST action\ntokens\n(training only)", LB, BLUE, dashed=True, size=10.8)
box(5.9, 2.95, 2.5, 1.15, "Prompt + state\n48 text tokens", LG, GREY)
box(0.05, 0.35, 2.0, 1.85, "Noisy chunk\n50 steps × 32\n+ flow time t", LG, GREY)
box(2.55, 0.35, 2.85, 1.85, "Action in + time MLP\nnew; t drives the\nexpert's adaptive\nRMSNorms", LO, ORANGE)
box(8.8, 0.35, 3.2, 1.85, "Action expert\nnew, trained from scratch\nπ0.5: 18 layers, width 1024,\n430M · micro16: 16 layers,\nwidth 720, 148M",
    LO, ORANGE)
box(12.35, 0.35, 1.6, 1.85, "Velocity\n→ 10 Euler\nsteps →\naction chunk", LO, ORANGE, size=10.8)

arrow(2.05, 5.67, 2.55, 5.67)
arrow(5.4, 5.67, 5.9, 5.67)
arrow(8.4, 5.67, 8.8, 5.67)
ax.text(8.55, 6.75, "π0.5: 256 tokens/camera · micro16: 64", ha="center", fontsize=11.5, color=INK2)
arrow(8.4, 3.55, 8.8, 4.95)
arrow(12.0, 5.67, 12.35, 5.67)
arrow(2.05, 1.27, 2.55, 1.27)
arrow(5.4, 1.27, 8.8, 1.27)
arrow(12.0, 1.27, 12.35, 1.27)
ax.annotate("", xy=(10.4, 2.2), xytext=(10.4, 4.75), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.6))
ax.text(10.55, 3.48, "at every layer, the expert's\nqueries also read the LM's\nkeys/values over the prefix\n"
        "(π0.6/π0.7: gradient stopped here)", fontsize=11.5, va="center", ha="left")
ax.text(0.05, 7.2, "■ pretrained public weights (SigLIP + LM, already aligned as one VLM)", color=BLUE, fontsize=12.5,
        fontweight="bold", va="center")
ax.text(0.05, 2.75, "■ new, trained on robot data", color=ORANGE, fontsize=12.5, fontweight="bold", va="center")
ax.text(14, 0.02, "dashed = used only in training (π0.5 stage 1; π0.6/π0.7 alongside the flow loss); not needed at inference",
        ha="right", va="bottom", fontsize=11, color=INK2)
fig.savefig(HERE / "fig_smallvla_arch.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---- Fig 2: what each training regime trains, freezes or caches --------------------------------------------------
REG = [("full", "full fine-tune"), ("ki", "knowledge insulation (KI)"), ("cached_vision", "frozen + cached vision"),
       ("expert_only", "expert only"), ("cached_expert_only", "expert only, cached vision")]
COLS = ["Vision encoder\n(SigLIP)", "Connector +\nlanguage model", "FAST-token\nhead", "Action expert\n(new)"]
T_P, T_E, FROZ, CACHE, NONE = "trained_p", "trained_e", "frozen", "cached", "none"
CELLS = {
    "full": [(T_P, "trained\n(flow loss)"), (T_P, "trained\n(flow loss)"), (NONE, "not used"), (T_E, "trained\n(flow loss)")],
    "ki": [(T_P, "trained\n(FAST loss only)"), (T_P, "trained\n(FAST loss only)"), (T_P, "trained\n(FAST loss)"),
           (T_E, "trained (flow loss),\ngradient stops at LM")],
    "cached_vision": [(CACHE, "frozen,\nfeatures cached"), (T_P, "trained\n(flow loss)"), (NONE, "not used"),
                      (T_E, "trained\n(flow loss)")],
    "expert_only": [(FROZ, "frozen"), (FROZ, "frozen"), (NONE, "not used"), (T_E, "trained\n(flow loss)")],
    "cached_expert_only": [(CACHE, "frozen,\nfeatures cached"), (FROZ, "frozen"), (NONE, "not used"),
                           (T_E, "trained\n(flow loss)")],
}
STYLE = {T_P: dict(fc=LB, ec=BLUE, ls="-", hatch=None), T_E: dict(fc=LO, ec=ORANGE, ls="-", hatch=None),
         FROZ: dict(fc=LG, ec=GREY, ls="--", hatch=None), CACHE: dict(fc=LG, ec=GREY, ls="--", hatch="//"),
         NONE: dict(fc="white", ec=GRID, ls=":", hatch=None)}
fig, ax = plt.subplots(figsize=(13, 7.0))
ax.set_xlim(0, 13)
ax.set_ylim(0, 7.0)
ax.axis("off")
x0, cw, rh = 3.3, 2.4, 1.0
for j, c in enumerate(COLS):
    ax.text(x0 + j * cw + cw / 2, 6.5, c, ha="center", va="center", fontsize=12.5, fontweight="bold")
for i, (rg, name) in enumerate(REG):
    y = 5.0 - i * (rh + 0.12)
    ax.text(0.05, y + rh / 2, name, ha="left", va="center", fontsize=13, fontweight="bold")
    ax.text(0.05, y + rh / 2 - 0.32, f"regime: {rg}", ha="left", va="center", fontsize=11, color=INK2)
    for j, (kind, txt) in enumerate(CELLS[rg]):
        st = STYLE[kind]
        ax.add_patch(FancyBboxPatch((x0 + j * cw + 0.06, y), cw - 0.12, rh, boxstyle="round,pad=0.01,rounding_size=0.08",
                                    fc=st["fc"], ec=st["ec"], lw=2, ls=st["ls"], hatch=st["hatch"]))
        ax.text(x0 + j * cw + cw / 2, y + rh / 2, txt, ha="center", va="center", fontsize=11.5,
                color=INK2 if kind in (NONE,) else INK,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1) if kind == CACHE else None)
fig.savefig(HERE / "fig_smallvla_regimes.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---- Fig 3 and 4: parameters per component, and static training memory, from the model definition (meta device) -
import importlib.util  # noqa: E402

import torch  # noqa: E402

spec = importlib.util.spec_from_file_location("bench", Path(__file__).with_name("bench_small_vla.py"))
bench_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_mod)
from dataclasses import replace as _replace  # noqa: E402

SHAPES = [("nano", bench_mod.VARIANTS["nano"]), ("micro16", bench_mod.VARIANTS["micro16"]),
          ("micro", bench_mod.VARIANTS["micro"]), ("pi05", bench_mod.VARIANTS["pi05"])]
NICE = {"nano": "nano\n(SmolVLM2-256M)", "micro16": "micro16\n(SmolVLM2-500M, 16 L)",
        "micro": "micro\n(SmolVLM2-500M, 32 L)", "pi05": "π0.5 shape\n(PaliGemma 2B)"}
counts = {}
for name, cfg in SHAPES:
    with torch.device("meta"):
        g = bench_mod.VLA(cfg).groups()
    counts[name] = {"vision": g["vision"], "lm": g["connector"] + g["embed"] + g["lm"], "expert": g["expert"]}
with open(HERE / "params.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "vision_M", "connector_lm_embed_M", "expert_M", "total_M"])
    for n, c in counts.items():
        w.writerow([n, f"{c['vision']/1e6:.1f}", f"{c['lm']/1e6:.1f}", f"{c['expert']/1e6:.1f}",
                    f"{sum(c.values())/1e6:.1f}"])

PARTS = [("vision", "vision encoder (pretrained)", BLUE), ("lm", "connector + language model (pretrained)", AQUA),
         ("expert", "action expert (new)", ORANGE)]
fig, ax = plt.subplots(figsize=(13, 5.2))
names = [n for n, _ in SHAPES][::-1]
for k, n in enumerate(names):
    left = 0
    for key, _, col in PARTS:
        v = counts[n][key] / 1e6
        ax.barh(k, v, left=left, height=0.62, color=col, edgecolor="white", lw=2)
        left += v
    ax.text(left + 25, k, f"{left:,.0f}M", va="center", fontsize=12.5)
ax.set_yticks(range(len(names)), [NICE[n] for n in names])
ax.set_xlabel("parameters (millions)")
ax.set_xlim(0, 3900)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in PARTS], labels=[l for _, l, _ in PARTS],
          loc="upper right", frameon=False)
ax.set_title("The small variants are 9× (nano) to 4× (micro) smaller than π0.5", loc="left", pad=10)
fig.savefig(HERE / "fig_smallvla_params.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# static training memory: fp32 weights (4 B/param) + for each trained param fp32 grad + AdamW m and v (12 B/param)
fig, ax = plt.subplots(figsize=(13, 5.2))
mem_rows = []
for k, n in enumerate(names):
    c = counts[n]
    tot = sum(c.values())
    full = tot * 16 / 1e9
    exp_only = (tot * 4 + c["expert"] * 12) / 1e9
    mem_rows.append((n, full, exp_only))
    for dy, v, col in [(0.17, full, BLUE), (-0.17, exp_only, AQUA)]:
        ax.barh(k + dy, v, height=0.32, color=col, edgecolor="white", lw=2)
        ax.text(v + 0.6, k + dy, f"{v:.1f} GB", va="center", fontsize=12)
for gb, lab in [(24, "L4 / A10G: 24 GB"), (48, "L40S: 48 GB")]:
    ax.axvline(gb, color=INK2, lw=1.8, ls="--")
    ax.text(gb + 0.5, len(names) - 0.45, lab, fontsize=12, color=INK2, va="top")
ax.set_yticks(range(len(names)), [NICE[n] for n in names])
ax.set_xlabel("memory for weights + gradients + optimizer state, before any activations (GB)")
ax.set_xlim(0, 62)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, AQUA)],
          labels=["full fine-tune: 16 bytes per parameter",
                  "expert only: 4 bytes per frozen parameter, 16 per expert parameter"],
          loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
ax.set_title("Training π0.5's shape with AdamW needs more memory than one 48 GB GPU has; the small ones fit easily",
             loc="left", pad=10, fontsize=14)
fig.savefig(HERE / "fig_smallvla_memory.png", dpi=130, bbox_inches="tight")
plt.close(fig)
for n, full, eo in mem_rows:
    print(f"mem {n}: full {full:.1f} GB, expert-only {eo:.1f} GB")
for n, c in counts.items():
    print(n, {k: f"{v/1e6:.1f}M" for k, v in c.items()}, f"total {sum(c.values())/1e6:.1f}M")

# ---- Fig 5: where a training step's compute goes (pen-and-paper FLOPs from the shapes) ---------------------------
def flops(c):
    """Training FLOPs per sample, full fine-tune: 2 FLOPs per multiply-add forward, x3 for forward + backward.
    Linear layers: 2 x params x tokens. Attention scores and mixing: 4 x (queries x keys x width) per layer."""
    nv = (c.img // c.patch) ** 2                                 # patches per camera
    vit = c.cams * (2 * (3 * c.patch ** 2 * c.vit_w) * nv        # patch embedding
                    + c.vit_depth * (2 * (4 * c.vit_w ** 2 + 2 * c.vit_w * c.vit_mlp) * nv + 4 * nv * nv * c.vit_w))
    ni = c.cams * c.img_tokens
    nt = ni + c.text                                             # LM prefix length
    lm_layer = 2 * c.lm_w * c.heads * c.hd + 2 * c.lm_w * c.kv * c.hd + 3 * c.lm_w * c.lm_mlp
    lm = 2 * c.vit_w * c.shuffle ** 2 * c.lm_w * ni + c.lm_depth * (2 * lm_layer * nt + 4 * nt * nt * c.heads * c.hd)
    ex_layer = 2 * c.ex_w * c.heads * c.hd + 2 * c.ex_w * c.kv * c.hd + 3 * c.ex_w * c.ex_mlp
    ex = c.lm_depth * (2 * ex_layer * c.chunk + 4 * c.chunk * (nt + c.chunk) * c.heads * c.hd)
    return {"vision": 3 * vit, "lm": 3 * lm, "expert": 3 * ex, "prefix_tokens": nt, "patches": c.cams * nv}


FL = [("nano", bench_mod.VARIANTS["nano"]), ("micro16", bench_mod.VARIANTS["micro16"]),
      ("micro16_256px", _replace(bench_mod.VARIANTS["micro16"], img=256)), ("micro", bench_mod.VARIANTS["micro"]),
      ("pi05", bench_mod.VARIANTS["pi05"])]
NICE["micro16_256px"] = "micro16 at 256 px\n(16 tokens/camera)"
fl = {n: flops(c) for n, c in FL}
with open(HERE / "flops.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "camera_patches", "lm_prefix_tokens", "vision_TFLOP", "lm_TFLOP", "expert_TFLOP",
                "total_TFLOP", "vision_share"])
    for n, d in fl.items():
        tot = d["vision"] + d["lm"] + d["expert"]
        w.writerow([n, d["patches"], d["prefix_tokens"], f"{d['vision']/1e12:.3f}", f"{d['lm']/1e12:.3f}",
                    f"{d['expert']/1e12:.3f}", f"{tot/1e12:.3f}", f"{d['vision']/tot:.2f}"])
        print(f"flops {n}: vision {d['vision']/1e12:.2f} lm {d['lm']/1e12:.2f} expert {d['expert']/1e12:.3f} "
              f"total {tot/1e12:.2f} TFLOP/sample, vision share {d['vision']/tot:.0%}")
fig, ax = plt.subplots(figsize=(13, 5.6))
fnames = [n for n, _ in FL][::-1]
for k, n in enumerate(fnames):
    left = 0
    for key, _, col in PARTS:
        v = fl[n][key] / 1e12
        ax.barh(k, v, left=left, height=0.62, color=col, edgecolor="white", lw=2)
        left += v
    ax.text(left + 0.15, k, f"{left:.1f} TFLOP", va="center", fontsize=12.5)
ax.set_yticks(range(len(fnames)), [NICE[n] for n in fnames])
ax.set_xlabel("training compute per sample, full fine-tune (TFLOP = 10¹² floating-point operations)")
ax.set_xlim(0, max(sum(fl[n][k] for k in ("vision", "lm", "expert")) for n in fnames) / 1e12 * 1.18)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in PARTS],
          labels=["vision encoder", "connector + language model", "action expert"], loc="upper right", frameon=False)
ax.set_title("At 512 px, the vision encoder is 78–91% of a small model's training compute",
             loc="left", pad=10)
fig.savefig(HERE / "fig_smallvla_flops.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---- Fig 6: measured training throughput (needs the cloud bench.json) ------------------------------------------
if not (HERE / "bench.json").exists():
    print("no bench.json yet: skipped the throughput figure")
    raise SystemExit
bench = json.loads((HERE / "bench.json").read_text())
runs = bench["runs"]
RATE = {"L4": 0.805 * 1.25, "L40S": 1.861 * 1.25}  # AWS on-demand + 25% Anyscale fee, $/h
GPU = "L4" if "L4" in bench["gpu"] else bench["gpu"]
SAMPLES = 20e6  # tab "RoboEval 10": one BC run ≈ 49 passes over the 411k demo frames
bar = SAMPLES / ((25 / RATE.get(GPU, 1.0) - 0.1) * 3600)  # samples/s that fit 20M samples in the $25 cap
SETUP = {"full": "full fine-tune", "ki": "knowledge insulation", "cached_vision": "frozen + cached vision",
         "expert_only": "expert only", "cached_expert_only": "expert only, cached vision"}
VAR = {"nano": "nano", "micro16": "micro16", "micro": "micro", "micro16_256px": "micro16 at 256 px"}
ok = sorted([r for r in runs if r.get("samples_per_s")], key=lambda r: r["samples_per_s"])
fig, ax = plt.subplots(figsize=(13, 8.6))
for k, r in enumerate(ok):
    cached = r["regime"].startswith("cached") or r["variant"].endswith("256px")
    col = ORANGE if r["regime"].startswith("cached") else BLUE
    ax.barh(k, r["samples_per_s"], height=0.68, color=col, edgecolor="white", lw=2)
    usd = SAMPLES / r["samples_per_s"] / 3600 * RATE.get(GPU, float("nan"))
    ax.text(r["samples_per_s"] + 2, k, f'{r["samples_per_s"]:.0f}/s · ${usd:,.0f}', va="center", fontsize=11.5)
ax.set_yticks(range(len(ok)), [f'{VAR.get(r["variant"], r["variant"])} · {SETUP[r["regime"]]}' for r in ok],
              fontsize=11.5)
ax.axvline(bar, color=INK, lw=2, ls="--")
ax.text(bar + 4, len(ok) - 0.6, f"needed to fit\n20M samples in\nthe $25 cap:\n{bar:.0f}/s", ha="left", va="top",
        fontsize=12, color=INK)
ax.set_xlim(0, bar * 1.32)
ax.set_xlabel(f"training samples per second on one {GPU} (best batch size; bf16)   ·   label: speed · cost of 20M samples")
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)],
          labels=["vision encoder runs in every step", "vision features cached once"],
          loc="lower left", bbox_to_anchor=(0.3, 0.03), frameon=False)
missing = [f'{VAR.get(r["variant"], r["variant"])} · {SETUP[r["regime"]]}' for r in runs if not r.get("samples_per_s")]
if missing:
    fig.text(0.01, -0.01, "Out of memory even at batch 8 (24 GB): " + ", ".join(missing) + ".", fontsize=11, color=INK2)
ax.set_title(f"On an {GPU}, no setup trains 20M samples inside $25; caching the vision features is the biggest lever",
             loc="left", pad=10, fontsize=14)
fig.savefig(HERE / "fig_smallvla_speed.png", dpi=130, bbox_inches="tight")
plt.close(fig)

with open(HERE / "speed.csv", "w", newline="") as f:
    keys = ["variant", "regime", "img_px", "prefix_tokens", "params_total", "trainable", "batch", "samples_per_s",
            "peak_gb", "infer_ms_b1", "infer_ms_b16"]
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in runs:
        w.writerow({k: (f"{r.get(k):.4g}" if isinstance(r.get(k), float) else r.get(k)) for k in keys})
print("ok")
