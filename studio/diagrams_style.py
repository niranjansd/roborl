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

import contextlib
import contextvars
import dataclasses
import io
import re
import threading
from xml.sax.saxutils import escape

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


def to_image(fig: Figure):
    """The drawn figure as a PIL image, or, inside `with output("svg")`, as an SVGContent (same .size)."""
    if _OUTPUT.get() == "svg":
        return SVGContent.from_fig(fig)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[..., :3].copy())


# ── vector output ─────────────────────────────────────────────────────────────
# The visual modules draw the same figure either way; only to_image() differs. Text is written as glyph outlines
# (svg.fonttype "path"), so the SVG renders in an <img> without fonts. Raster parts (the camera frames) are embedded
# as PNG at SVG_IMAGE_SCALE x their on-screen size: 1.5 x a 150 px slot ~ the 226 px source crop.
_OUTPUT: contextvars.ContextVar = contextvars.ContextVar("diagram_output", default="png")
SVG_IMAGE_SCALE = 1.5
_SVG_RC = {"svg.fonttype": "path", "svg.image_inline": True, "svg.hashsalt": "roborl-studio"}
_SVG_META = {"Date": None, "Creator": None, "Format": None, "Type": None}


@contextlib.contextmanager
def output(fmt: str):
    """Within the block, to_image() returns SVGContent when fmt == "svg" (per thread: a context variable)."""
    tok = _OUTPUT.set(fmt)
    try:
        yield
    finally:
        _OUTPUT.reset(tok)


def _savefig_svg(fig: Figure, **kw) -> str:
    buf = io.StringIO()
    with matplotlib.rc_context(_SVG_RC):
        fig.savefig(buf, format="svg", metadata=_SVG_META, **kw)
    return buf.getvalue()


@dataclasses.dataclass
class SVGContent:
    """A figure saved as SVG, standing in for a PIL image. svg: the matplotlib document (viewBox 0 0 w h, in px).
    size: the content box it fills (like PIL's .size); the drawing sits at `offset` inside it, on the theme
    background (diagrams_arch narrows the drawing for short frames and centres it)."""
    svg: str
    w: float
    h: float
    size: tuple
    offset: tuple = (0, 0)

    @classmethod
    def from_fig(cls, fig: Figure) -> "SVGContent":
        svg = _savefig_svg(fig, dpi=72 * SVG_IMAGE_SCALE, facecolor=fig.get_facecolor())
        w, h = (float(v) * 72 for v in fig.get_size_inches())
        return cls(svg, w, h, (int(round(w)), int(round(h))))

    def placed(self, W: int, H: int, offset: tuple) -> "SVGContent":
        return dataclasses.replace(self, size=(int(W), int(H)), offset=tuple(offset))


_ROOT_RE = re.compile(r"<svg\b[^>]*>")


def _nest(svg: str, prefix: str, x: float, y: float, w: float, h: float) -> str:
    """A matplotlib SVG document as a nested <svg> viewport at (x, y, w, h). Every id gets `prefix`, so two
    documents can share one file (their glyph and clip-path ids would otherwise collide)."""
    s = re.sub(r"<\?xml[^>]*\?>|<!DOCTYPE[^>]*>|<metadata>.*?</metadata>", "", svg, flags=re.S)
    m = _ROOT_RE.search(s)
    vb = re.search(r'viewBox="([^"]+)"', m.group(0)).group(1)
    head = f'<svg x="{x:.6g}" y="{y:.6g}" width="{w:.6g}" height="{h:.6g}" viewBox="{vb}" preserveAspectRatio="none">'
    body = s[m.end():]
    body = re.sub(r'\bid="', f'id="{prefix}', body)
    body = re.sub(r'((?:xlink:)?href=")#', rf"\1#{prefix}", body)
    body = body.replace("url(#", f"url(#{prefix}")
    return head + body.strip()


def frame_svg(decor: "common.Decor", content: SVGContent) -> str:
    """The SVG twin of Decor.apply(): the same layout (Decor._layout), with the title, caption, footer and badge
    drawn as Inter glyph outlines where PIL puts them (PIL anchors text at the ascender, so baseline = top + ascent)
    and the content nested in its box. Returns the document; width/height in px = the PNG's size."""
    L = decor._layout(*content.size)
    c = decor.colors()
    W, H = L["W"], L["H"]
    f_title, f_cap, f_foot = L["fonts"]
    lh_t, lh_c, lh_f = L["lh"]
    overlay = None
    with RENDER_LOCK:
        fig = Figure(figsize=(W / 72, H / 72), dpi=72)
        FigureCanvasAgg(fig)
        ax = board(fig, W, H)
        n = 0

        def line(y_top, s, f, color, weight):
            nonlocal n
            text(ax, L["m"], y_top + f.getmetrics()[0], s, f.size, color, weight, parse_math=False)
            n += 1

        y = L["extra_top"] + L["m"]
        for s in L["tl"]:
            line(y, s, f_title, c["fg"], "bold")
            y += lh_t
        y = L["cy"] + L["sh"] + int(decor.pad * L["u"]) + int(14 * L["u"])
        for s in L["cl"]:
            line(y, s, f_cap, c["fg"], "normal")
            y += lh_c
        if L["foot"]:
            y += int(10 * L["u"]) if L["cl"] else 0
            line(y, L["foot"], f_foot, c["muted"], "normal")
        if decor.badge:  # common.draw_badge: a pill in the top right corner of the content box
            fb = common.font(20 * L["u"], bold=True)
            col = decor.badge_color if str(decor.badge_color).startswith("#") else c.get(decor.badge_color, c["accent"])
            r, g, b = common.hex_rgb(col)
            ph, pw, mg = int(34 * L["u"]), int(fb.getlength(decor.badge) + 26 * L["u"]), int(12 * L["u"])
            bx, by = L["cx"] + L["sw"] - pw - mg, L["cy"] + mg
            box(ax, bx, by, pw, ph, col, col, lw=0, r=ph // 2, z=5)
            dark = 0.2126 * r + 0.7152 * g + 0.0722 * b > 150
            text(ax, bx + pw / 2, by + ph / 2, decor.badge, fb.size, "#111827" if dark else "#ffffff", "bold",
                 ha="center", va="center_baseline", zorder=6, parse_math=False)
            n += 1
        if n:
            overlay = _savefig_svg(fig, facecolor="none")
    cw, ch = content.size
    sx, sy = L["sw"] / cw, L["sh"] / ch
    ox, oy = content.offset
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
             f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             f"<title>{escape(decor.title or 'diagram')}</title>",
             f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>',
             _nest(content.svg, "c-", L["cx"] + ox * sx, L["cy"] + oy * sy, content.w * sx, content.h * sy)]
    if overlay:
        parts.append(_nest(overlay, "f-", 0, 0, W, H))
    parts.append("</svg>\n")
    return "\n".join(parts)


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
