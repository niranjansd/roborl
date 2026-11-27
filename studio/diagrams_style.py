"""Shared drawing kit for the "Model & loss" tab (studio/tabs/diagrams.py): figures drawn with matplotlib Agg at the
exact output pixel size, so text stays crisp, in the studio's themes and its Inter font.

Units: every figure is made at dpi 72, so one point is one pixel; sizes below are pixels at a 1080-px-wide content
and scale with `u = width / 1080`. The "board" axes covers the whole figure with x right and y DOWN, in pixels, which
is the natural frame for box-and-arrow diagrams. Maths goes through matplotlib mathtext (Computer Modern, no LaTeX).

Colours (validated with the dataviz skill's validator in both modes, all-pairs):
  frozen (pretrained, not trained) = blue, trained = magenta: never the arm colours (left cyan, right orange).
  flow-toy modes: violet and aqua; the MSE / plain-BC prediction: red.
"""
from __future__ import annotations

import dataclasses
import threading

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

from studio import common  # noqa: E402

# ── fonts ─────────────────────────────────────────────────────────────────────
_FONT_DIR = getattr(common, "FONTS", common.STATIC / "fonts")
FAMILY = "DejaVu Sans"
for _f in ("Inter-Regular.ttf", "Inter-SemiBold.ttf", "Inter-Bold.ttf"):
    try:
        font_manager.fontManager.addfont(str(_FONT_DIR / _f))
        FAMILY = "Inter"
    except (OSError, RuntimeError):
        pass
MATH = "cm"  # Computer Modern mathtext: equations look typeset

# matplotlib's text layout and font caches are shared; one render at a time keeps previews and jobs from racing.
RENDER_LOCK = threading.RLock()

# ── palettes ──────────────────────────────────────────────────────────────────
_EXTRA = {
    "dark": dict(frozen="#338ced", frozen_fill="#12233b", trained="#e24d8b", trained_fill="#371426",
                 modeA="#9887ef", modeB="#00a888", mse="#eb6263", box="#1a1d24", edge="#3a4050", arrow="#7d8592",
                 faint="#2a2f3a", obstacle="#3a2a2e", obstacle_edge="#eb6263", hilite="#fbbf24"),
    "light": dict(frozen="#257de0", frozen_fill="#e3eefc", trained="#d4357a", trained_fill="#fbe5ef",
                  modeA="#6a4ce2", modeB="#00876c", mse="#dc2626", box="#f3f4f6", edge="#c9ced6", arrow="#6b7280",
                  faint="#e5e7eb", obstacle="#fde8e8", obstacle_edge="#dc2626", hilite="#b45309"),
}


def palette(theme: str) -> dict:
    theme = theme if theme in common.THEMES else "dark"
    return {**common.THEMES[theme], **_EXTRA[theme], "theme": theme}


def mix(c1: str, c2: str, f: float) -> tuple:
    """Blend two hex colours: f = 0 -> c1, 1 -> c2 (RGB 0..1 tuple)."""
    a = np.array(common.hex_rgb(c1)) / 255
    b = np.array(common.hex_rgb(c2)) / 255
    return tuple(a + (b - a) * float(np.clip(f, 0, 1)))


# ── figure <-> image ──────────────────────────────────────────────────────────
def new_fig(W: int, H: int, pal: dict) -> Figure:
    fig = Figure(figsize=(W / 72, H / 72), dpi=72)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor(pal["bg"])
    return fig


def board(fig: Figure, W: int, H: int):
    """A full-figure axes in pixel coordinates, y pointing down."""
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    return ax


def to_image(fig: Figure) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[..., :3].copy())


# ── text ──────────────────────────────────────────────────────────────────────
def text(ax, x, y, s, size, color, weight="normal", ha="left", va="baseline", transform=None, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, family=FAMILY,
                   math_fontfamily=MATH, transform=transform or ax.transData, **kw)


def _pil_font(size: float, weight: str):
    if weight in ("semibold", 600):
        try:
            from PIL import ImageFont
            return ImageFont.truetype(getattr(common, "SEMIBOLD_FONT", str(_FONT_DIR / "Inter-SemiBold.ttf")),
                                      int(round(size)))
        except OSError:
            pass
    return common.font(int(round(size)), bold=weight in ("bold", 700))


def wrap(s: str, size: float, width: float, weight="normal") -> list[str]:
    """Greedy word wrap to a pixel width with the same font matplotlib draws (Inter)."""
    return common.wrap(s, _pil_font(size, weight), int(width))


def para(ax, x, y, s, size, color, width, weight="normal", lh=1.32, ha="left") -> float:
    """Wrapped paragraph whose first baseline is at y; returns the y just below its last line."""
    lines = wrap(s, size, width, weight)
    for i, line in enumerate(lines):
        text(ax, x, y + i * size * lh, line, size, color, weight, ha=ha)
    return y + len(lines) * size * lh


def text_width(s: str, size: float, weight="normal") -> float:
    return _pil_font(size, weight).getlength(s)


# ── shapes ────────────────────────────────────────────────────────────────────
def box(ax, x, y, w, h, fc, ec, lw=2.0, r=12, ls="-", alpha=1.0, z=2, hatch=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                       alpha=alpha, zorder=z, hatch=hatch)
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color, lw=2.5, head=14, z=3, style="-|>", alpha=1.0, rad=0.0, ls="-"):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f"{style},head_length={head * 0.9},head_width={head * 0.5}",
                        color=color, lw=lw, zorder=z, alpha=alpha, shrinkA=0, shrinkB=0,
                        connectionstyle=f"arc3,rad={rad}", linestyle=ls, mutation_scale=1)
    ax.add_patch(a)
    return a


def pill(ax, x, y, s, size, fg, bg, weight="bold", pad=0.45, ha="left", z=6):
    """A rounded label; (x, y) is its left (or centre) baseline-ish middle."""
    tw = text_width(s, size, weight)
    h = size * (1 + 2 * pad) * 0.95
    w = tw + 2 * pad * size * 1.3
    x0 = x if ha == "left" else x - w / 2
    box(ax, x0, y - h / 2, w, h, bg, bg, lw=0, r=h / 2, z=z)
    text(ax, x0 + w / 2, y + size * 0.36, s, size, fg, weight, ha="center", zorder=z + 1)
    return w


def style_axes(ax, pal: dict, size: float, grid_axis="y"):
    """Recessive axes for charts: no top/right spines, muted ticks in Inter, a faint grid."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(pal["edge"])
        ax.spines[s].set_linewidth(1.5)
    ax.tick_params(colors=pal["muted"], labelsize=size, length=0, pad=size * 0.5)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_family(FAMILY)
    if grid_axis:
        ax.grid(axis=grid_axis, color=pal["faint"], lw=1.2, zorder=0)
    ax.set_facecolor(pal["bg"])
    ax.set_axisbelow(True)


def fix_tick_fonts(ax):
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_family(FAMILY)


# ── sizing with the Decor frame ───────────────────────────────────────────────
def content_size(decor: "common.Decor", native_aspect: float) -> tuple[int, int]:
    """(width, height) of the content so that Decor.apply() needs no resampling: the title bar, caption and footer
    plus the content fill the chosen aspect exactly. native_aspect = width / height used when aspect is "native"."""
    W = decor.width
    u = W / 960
    pad = int(decor.pad * u) if decor.pad else 0
    cw = W - 2 * pad
    probe = dataclasses.replace(decor, aspect="native")
    L = probe._layout(cw, 1000)
    chrome = L["H"] - 1000 - (L["H"] % 2)
    ratio = common.ASPECTS.get(decor.aspect)
    if ratio:
        ch = int(round(W / ratio)) - chrome - 1
    else:
        ch = int(round(cw / native_aspect))
    return cw, max(240, ch)


def finish(decor: "common.Decor", content: Image.Image) -> Image.Image:
    return decor.apply(content)
