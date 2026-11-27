"""Shared pieces of the studio: paths and settings, the export library, frame encoders (GIF / MP4 / PNG), the frame
decorator that gives every export the same look (title bar, caption, footer, social aspect ratio, outcome badge), video
reading, and a background job queue for renders that take seconds to minutes.

Tab modules (studio/tabs/*.py) import from here; nothing here imports a tab.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]  # roborl
LEARNRL = REPO.parent                        # ~/code/learnrl
STATIC = Path(__file__).resolve().parent / "static"


# ── configuration ─────────────────────────────────────────────────────────────
def load_env() -> dict:
    """KEY=VALUE lines of roborl/.env (not committed), overridden by ROBORL_* environment variables."""
    env = {}
    path = REPO / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    env.update({k: v for k, v in os.environ.items() if k.startswith("ROBORL_")})
    return env


ENV = load_env()
DATA = Path(ENV.get("ROBORL_DATA", "~/data/learnrl")).expanduser()
STUDIO = DATA / "studio"
EXPORTS = STUDIO / "exports"   # finished GIF / MP4 / PNG, each with a <name>.json sidecar
WORK = STUDIO / "work"         # intermediate frames (hero renders, previews); safe to delete
SETTINGS_FILE = STUDIO / "settings.json"
POSTS_FILE = STUDIO / "posts.json"
for _d in (EXPORTS, WORK):
    _d.mkdir(parents=True, exist_ok=True)

# Directories the /media endpoint may serve files from (videos, figures, frames).
MEDIA_ROOTS = [DATA.resolve(), (LEARNRL / "runs").resolve()]

DEFAULT_SETTINGS = {
    "handle": "",                         # e.g. "@yourname": printed in the footer of every export
    "footer": "learning RL in public",    # footer text next to the handle
    "theme": "dark",                      # default theme for new exports
}


def settings() -> dict:
    try:
        return {**DEFAULT_SETTINGS, **json.loads(SETTINGS_FILE.read_text())}
    except (OSError, ValueError):
        return dict(DEFAULT_SETTINGS)


def save_settings(d: dict) -> dict:
    s = {**settings(), **{k: v for k, v in d.items() if k in DEFAULT_SETTINGS}}
    SETTINGS_FILE.write_text(json.dumps(s, indent=1))
    return s


def media_url(path: Path | str) -> str:
    """URL under which the server serves a file below MEDIA_ROOTS (videos, figures, frames)."""
    from urllib.parse import quote
    return "/media?path=" + quote(str(Path(path).resolve()))


def media_allowed(path: Path) -> bool:
    p = path.resolve()
    return p.is_file() and any(r == p or r in p.parents for r in MEDIA_ROOTS)


# ── HTTP plumbing shared with the tab modules ─────────────────────────────────
class HTTPError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code, self.msg = code, msg


@dataclass
class FileResponse:
    path: Path
    ctype: str | None = None


@dataclass
class Request:
    method: str
    parts: list[str]          # path segments after /api/<tab>/<route>
    query: dict               # first value of each query parameter
    body: dict = field(default_factory=dict)  # parsed JSON body (POST)

    def q(self, key: str, default=None, cast=str):
        v = self.query.get(key, self.body.get(key, default))
        if v is None:
            return None
        try:
            return cast(v)
        except (TypeError, ValueError):
            raise HTTPError(400, f"bad value for {key!r}: {v!r}")


# ── look: themes, fonts ───────────────────────────────────────────────────────
THEMES = {
    "dark": dict(bg="#0f1115", panel="#1a1d24", fg="#e8eaed", muted="#9aa0a6", accent="#4cc9f0",
                 left="#22d3ee", right="#fb923c", ok="#34d399", bad="#f87171", warn="#fbbf24", grid="#2a2f3a"),
    "light": dict(bg="#ffffff", panel="#f3f4f6", fg="#111827", muted="#6b7280", accent="#0369a1",
                  left="#0891b2", right="#ea580c", ok="#059669", bad="#dc2626", warn="#b45309", grid="#e5e7eb"),
}
# Left arm = cyan, right arm = orange everywhere (play.py draws the predicted paths in these colours).

# Inter (SIL OFL, studio/static/fonts/, also used by the web UI) first: it has the glyphs these visuals need (→ π σ θ ≤ × · – … ✓); Ubuntu Sans lacks →
# and its π reads as an n. Inter has no ∇: write "grad" or render maths with matplotlib mathtext instead.
FONTS = STATIC / "fonts"
_FONT_CANDIDATES = {
    False: [str(FONTS / "Inter-Regular.ttf"), "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    True: [str(FONTS / "Inter-Bold.ttf"), "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}
SEMIBOLD_FONT = str(FONTS / "Inter-SemiBold.ttf")
MONO_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_font_cache: dict = {}


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    key = (int(size), bold, mono)
    if key in _font_cache:
        return _font_cache[key]
    f = None
    for path in ([MONO_FONT] if mono else _FONT_CANDIDATES[bold]):
        try:
            f = ImageFont.truetype(path, int(size))
            if "[" in path:  # variable font: pick the weight
                try:
                    f.set_variation_by_name("Bold" if bold else "Regular")
                except Exception:
                    try:
                        f.set_variation_by_axes([100, 700 if bold else 400])
                    except Exception:
                        pass
            break
        except OSError:
            continue
    _font_cache[key] = f or ImageFont.load_default()
    return _font_cache[key]


def hex_rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def wrap(text: str, fnt, width: int) -> list[str]:
    """Greedy word wrap to a pixel width; explicit newlines are kept."""
    out = []
    for para in str(text).split("\n"):
        line = ""
        for w in para.split(" "):
            t = (line + " " + w).strip()
            if fnt.getlength(t) <= width or not line:
                line = t
            else:
                out.append(line)
                line = w
        out.append(line)
    return out


# ── the frame decorator: one consistent look for every export ────────────────
ASPECTS = {"native": None, "1:1": 1.0, "4:5": 4 / 5, "16:9": 16 / 9, "9:16": 9 / 16, "3:2": 3 / 2}


@dataclass
class Decor:
    """How an export is framed. Parsed from the JSON every render request carries under "decor":

        {"title": "...", "caption": "...", "footer": true, "theme": "dark", "aspect": "native"|"1:1"|"4:5"|"16:9"|
         "9:16"|"3:2", "width": 960, "badge": "SUCCESS"|"", "badge_color": "ok"|"bad"|"warn"|"accent"|"#rrggbb"}

    The content (a video frame, a figure, a diagram) is scaled to fit inside the output width, a title bar goes above
    it and the caption + footer (handle · footer text from settings) below; then the whole thing is padded to the
    aspect ratio. apply() is deterministic for a given content size, so every frame of a clip gets the same layout.
    """
    title: str = ""
    caption: str = ""
    footer: bool = True
    theme: str = "dark"
    aspect: str = "native"
    width: int = 960
    badge: str = ""
    badge_color: str = "accent"
    pad: int = 0  # extra margin around the content, px at output scale

    @classmethod
    def from_json(cls, d: dict | None) -> "Decor":
        d = dict(d or {})
        s = settings()
        out = cls(theme=d.get("theme") or s["theme"])
        for k in ("title", "caption", "badge", "badge_color"):
            if d.get(k) is not None:
                setattr(out, k, str(d[k]))
        if "footer" in d:
            out.footer = bool(d["footer"])
        if d.get("aspect") in ASPECTS:
            out.aspect = d["aspect"]
        if d.get("width"):
            out.width = max(240, min(2160, int(d["width"])))
        if d.get("pad") is not None:
            out.pad = max(0, int(d["pad"]))
        if out.theme not in THEMES:
            out.theme = "dark"
        return out

    def colors(self) -> dict:
        return THEMES[self.theme]

    def _layout(self, cw: int, ch: int):
        """Positions for content of size (cw, ch): (W, H, content box, title lines, caption lines, footer y, fonts)."""
        W = self.width
        u = W / 960  # layout scale
        ut = max(u, 0.8)  # text scale: never below 0.8, so a 540 px export still has a ~14 px footer on a phone
        f_title, f_cap, f_foot = font(34 * ut, bold=True), font(24 * ut), font(18 * ut)
        m = int(round(28 * u))
        inner = W - 2 * m
        tl = wrap(self.title, f_title, inner) if self.title else []
        cl = wrap(self.caption, f_cap, inner) if self.caption else []
        foot = self.footer_text()
        lh_t, lh_c, lh_f = int(42 * ut), int(32 * ut), int(26 * ut)
        top = (m + len(tl) * lh_t + int(10 * u)) if tl else 0
        pad = int(self.pad * u) if self.pad else 0
        scale = (W - 2 * pad) / cw
        sw, sh = W - 2 * pad, int(round(ch * scale))
        bottom = 0
        if cl:
            bottom += int(14 * u) + len(cl) * lh_c
        if foot:
            bottom += int(10 * u) + lh_f
        if cl or foot:
            bottom += m - int(6 * u)
        H = top + pad + sh + pad + bottom
        ratio = ASPECTS.get(self.aspect)
        extra_top = 0
        if ratio:
            target_h = int(round(W / ratio))
            if target_h > H:
                extra_top = (target_h - H) // 2
                H = target_h
            elif target_h < H:  # too tall for the ratio: shrink the content to fit, keep the bars
                avail = target_h - top - bottom - 2 * pad
                if avail > 40:
                    scale = avail / ch
                    sh, sw = avail, int(round(cw * scale))
                    H = target_h
        cx = (W - sw) // 2
        cy = extra_top + top + pad
        return dict(W=W, H=H + (H % 2), sw=sw, sh=sh, cx=cx, cy=cy, extra_top=extra_top, m=m, u=u, tl=tl, cl=cl,
                    foot=foot, lh=(lh_t, lh_c, lh_f), fonts=(f_title, f_cap, f_foot))

    def layout(self, cw: int, ch: int) -> dict:
        """Where things go for content of size (cw, ch): W, H (output size), cx, cy, sw, sh (the content box after
        scaling), m (margin), u (layout scale). For tabs that draw extra marks inside the frame (counters, labels)."""
        L = self._layout(cw, ch)
        return {k: L[k] for k in ("W", "H", "cx", "cy", "sw", "sh", "m", "u")}

    def footer_text(self) -> str:
        if not self.footer:
            return ""
        s = settings()
        return "  ·  ".join(x for x in (s.get("handle", "").strip(), s.get("footer", "").strip()) if x)

    def size_for(self, cw: int, ch: int) -> tuple[int, int]:
        L = self._layout(cw, ch)
        return L["W"], L["H"]

    def apply(self, content) -> Image.Image:
        """content: PIL image or HxWx3 uint8 array -> decorated RGB PIL image."""
        img = content if isinstance(content, Image.Image) else Image.fromarray(np.asarray(content))
        img = img.convert("RGB")
        L = self._layout(*img.size)
        c = self.colors()
        out = Image.new("RGB", (L["W"], L["H"]), hex_rgb(c["bg"]))
        if (L["sw"], L["sh"]) != img.size:
            img = img.resize((L["sw"], L["sh"]), Image.LANCZOS)
        out.paste(img, (L["cx"], L["cy"]))
        d = ImageDraw.Draw(out)
        f_title, f_cap, f_foot = L["fonts"]
        lh_t, lh_c, lh_f = L["lh"]
        y = L["extra_top"] + L["m"]
        for line in L["tl"]:
            d.text((L["m"], y), line, font=f_title, fill=hex_rgb(c["fg"]))
            y += lh_t
        y = L["cy"] + L["sh"] + int(self.pad * L["u"]) + int(14 * L["u"])
        for line in L["cl"]:
            d.text((L["m"], y), line, font=f_cap, fill=hex_rgb(c["fg"]))
            y += lh_c
        if L["foot"]:
            y += int(10 * L["u"]) if L["cl"] else 0
            d.text((L["m"], y), L["foot"], font=f_foot, fill=hex_rgb(c["muted"]))
        if self.badge:
            draw_badge(out, self.badge, self.badge_color, theme=self.theme,
                       box=(L["cx"], L["cy"], L["cx"] + L["sw"], L["cy"] + L["sh"]), scale=L["u"])
        return out


def draw_badge(img: Image.Image, text: str, color: str = "accent", theme: str = "dark", box=None, corner: str = "tr",
               scale: float = 1.0) -> None:
    """A filled pill with text in a corner of `box` (default: the whole image)."""
    c = THEMES.get(theme, THEMES["dark"])
    fill = hex_rgb(c.get(color, color) if not str(color).startswith("#") else color)
    d = ImageDraw.Draw(img)
    f = font(20 * scale, bold=True)
    x0, y0, x1, y1 = box or (0, 0, img.width, img.height)
    tw = f.getlength(text)
    ph, pw, mg = int(34 * scale), int(tw + 26 * scale), int(12 * scale)
    bx = x1 - pw - mg if "r" in corner else x0 + mg
    by = y0 + mg if "t" in corner else y1 - ph - mg
    d.rounded_rectangle((bx, by, bx + pw, by + ph), radius=ph // 2, fill=fill)
    lum = 0.2126 * fill[0] + 0.7152 * fill[1] + 0.0722 * fill[2]  # dark text on light fills (the dark theme's mint)
    d.text((bx + pw / 2, by + ph / 2), text, font=f, fill=(17, 24, 39) if lum > 150 else (255, 255, 255), anchor="mm")


# ── encoders ──────────────────────────────────────────────────────────────────
def ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil
        return shutil.which("ffmpeg")


def _as_pil(f) -> Image.Image:
    return (f if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f))).convert("RGB")


def write_gif(frames: list, fps: float, path: Path, colors: int = 256, dither: bool = True, loop: int = 0,
              palette: str = "global") -> dict:
    """Animated GIF. palette="global": one palette built from a sample of full-resolution frames, so colours do not
    flicker between frames (right for video and animations). palette="frame": each frame gets its own palette (right
    for slideshows of unrelated images, where one shared palette would crush thin coloured lines).

    GIF delays are in 1/100 s and browsers treat delays under 2/100 s as 1/10 s, so fps is capped at 50."""
    frames = [_as_pil(f) for f in frames]
    if not frames:
        raise ValueError("no frames")
    fps = max(1.0, min(50.0, float(fps)))
    w, h = frames[0].size
    n_col = max(2, min(256, colors))
    dm = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    if palette == "frame":
        q = [f.quantize(colors=n_col, method=Image.Quantize.MEDIANCUT, dither=dm) for f in frames]
    else:
        # Sample at full resolution: downscaling first blends thin lines into the background, and the palette then
        # lacks their pure colours. Cap the mosaic at ~8 frames' worth of pixels to keep quantize fast.
        idx = sorted(set(np.linspace(0, len(frames) - 1, min(8, len(frames))).round().astype(int)))
        sample = [frames[i] for i in idx]  # evenly spaced, first and last included
        # A strip of the theme colours (badges, outcome strips, arm colours, text) so the palette always has them:
        # a small late-appearing pill would otherwise be mapped to the nearest frequent colour.
        swatch = [hex_rgb(c) for t in THEMES.values() for c in t.values()] + [(255, 255, 255), (0, 0, 0)]
        sw_h = max(8, h // 20)
        mosaic = Image.new("RGB", (w, h * len(sample) + sw_h))
        for i, t in enumerate(sample):
            mosaic.paste(t, (0, i * h))
        cw = max(1, w // len(swatch))
        d = ImageDraw.Draw(mosaic)
        for i, c in enumerate(swatch):
            d.rectangle((i * cw, h * len(sample), (i + 1) * cw - 1, h * len(sample) + sw_h), fill=c)
        pal = mosaic.quantize(colors=n_col, method=Image.Quantize.MEDIANCUT)
        q = [f.quantize(palette=pal, dither=dm) for f in frames]
    dur = int(round(100 / fps)) * 10  # ms, a multiple of 10 (the GIF unit)
    q[0].save(path, save_all=True, append_images=q[1:], duration=dur, loop=loop, disposal=1, optimize=False)
    return dict(fps=1000 / dur, frames=len(q), w=w, h=h)


def write_mp4(frames: list, fps: float, path: Path, crf: int = 20) -> dict:
    """H.264 MP4 (yuv420p, +faststart): plays everywhere, a fraction of the GIF size. Needs ffmpeg (imageio-ffmpeg)."""
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("no ffmpeg: install imageio-ffmpeg in the studio venv")
    frames = [_as_pil(f) for f in frames]
    w, h = frames[0].size
    W, H = w + (w % 2), h + (h % 2)
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in frames:
        if f.size != (W, H):
            g = Image.new("RGB", (W, H))
            g.paste(f, (0, 0))
            f = g
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.read().decode()[-500:]}")
    return dict(fps=fps, frames=len(frames), w=W, h=H)


# ── the export library ────────────────────────────────────────────────────────
def slugify(s: str, n: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", str(s)).strip("-").lower()
    return (s[:n].rstrip("-")) or "export"


def save_export(media, kind: str, slug: str, meta: dict | None = None, fps: float | None = None, **enc) -> dict:
    """Write one export and its sidecar; returns the record the UI shows.

    media: a PIL image / array (kind="png") or a list of frames (kind="gif" | "mp4").
    meta:  anything worth keeping with it: {"tab": ..., "source": ..., "caption": ..., "params": {...}}.
    enc:   passed to the encoder (gif: colors, dither, palette; mp4: crf)."""
    if kind not in ("gif", "mp4", "png"):
        raise ValueError(kind)
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:4]}_{slugify(slug)}.{kind}"
    path = EXPORTS / name
    if kind == "png":
        img = _as_pil(media)
        img.save(path, optimize=True)
        info = dict(w=img.width, h=img.height, frames=1, fps=None)
    elif kind == "gif":
        info = write_gif(media, fps or 20, path, **enc)
    else:
        info = write_mp4(media, fps or 20, path, **enc)
    rec = dict(id=name, kind=kind, file=str(path), url=f"/exports/{name}", bytes=path.stat().st_size,
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               duration_s=(round(info["frames"] / info["fps"], 2) if info.get("fps") else None),
               meta=meta or {}, **info)
    (EXPORTS / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def save_gif_fit(frames: list, fps: float, slug: str, meta: dict | None = None, max_mb: float | None = None,
                 colors: int = 256, dither: bool = True, progress: Callable | None = None,
                 palette: str = "global") -> dict:
    """save_export(kind="gif"), but if the file is over max_mb, retry down a ladder (fewer colours, then fewer frames
    per second, then smaller) until it fits. The record's meta["fit"] says what was given up."""
    frames = [_as_pil(f) for f in frames]
    if not max_mb:
        return save_export(frames, "gif", slug, meta, fps=fps, colors=colors, dither=dither, palette=palette)
    limit = max_mb * (1 << 20)
    ladder = [(1.0, 1, colors, dither)]
    for c in (min(colors, 128), 96, 64):
        ladder.append((1.0, 1, c, dither))
    # Motion reads worse at half the frame rate than at 70% of the size: shrink first, drop frames last.
    for scale in (0.85, 0.72, 0.6):
        ladder.append((scale, 1, 96, dither))
    for scale in (0.85, 0.72, 0.6, 0.5, 0.42):
        ladder.append((scale, 2, 96, dither))
    ladder.append((0.42, 3, 64, False))
    seen, rec = set(), None
    for i, (scale, step, c, dth) in enumerate(ladder):
        if (scale, step, c, dth) in seen:
            continue
        seen.add((scale, step, c, dth))
        if step > 1 and fps / step < 6:
            continue
        fr = frames[::step]
        if scale < 1:
            w, h = frames[0].size
            sz = (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2))
            fr = [f.resize(sz, Image.LANCZOS) for f in fr]
        if rec:
            delete_export(rec["id"])
        m = dict(meta or {})
        m["fit"] = dict(max_mb=max_mb, scale=scale, fps=fps / step, colors=c, dither=dth, attempt=i + 1)
        rec = save_export(fr, "gif", slug, m, fps=fps / step, colors=c, dither=dth, palette=palette)
        if progress:
            progress(min(0.99, 0.6 + 0.04 * i), f"GIF {rec['bytes'] / (1 << 20):.1f} MB at {rec['w']}px, "
                                                  f"{fps / step:.0f} fps, {c} colours")
        if rec["bytes"] <= limit:
            return rec
    rec["meta"]["fit"]["failed"] = True
    return rec


def list_exports() -> list[dict]:
    out = []
    for j in sorted(EXPORTS.glob("*.json"), reverse=True):
        try:
            rec = json.loads(j.read_text())
        except (OSError, ValueError):
            continue
        if (EXPORTS / rec.get("id", "")).is_file():
            out.append(rec)
    return out


def delete_export(name: str) -> bool:
    if "/" in name or not (EXPORTS / name).is_file():
        return False
    (EXPORTS / name).unlink()
    (EXPORTS / f"{name}.json").unlink(missing_ok=True)
    return True


# ── video reading ─────────────────────────────────────────────────────────────
def video_info(path: Path) -> dict:
    import cv2
    c = cv2.VideoCapture(str(path))
    try:
        fps = c.get(cv2.CAP_PROP_FPS) or 20.0
        n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        return dict(w=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps=fps,
                    frames=n, duration_s=round(n / fps, 2) if fps else None)
    finally:
        c.release()


def read_video(path: Path, start: int = 0, end: int | None = None, step: int = 1) -> list[np.ndarray]:
    """RGB frames [start, end) every `step` of a video (cv2 decodes H.264)."""
    import cv2
    c = cv2.VideoCapture(str(path))
    out = []
    try:
        if start:
            c.set(cv2.CAP_PROP_POS_FRAMES, start)
        i = start
        while end is None or i < end:
            ok, f = c.read()
            if not ok:
                break
            if (i - start) % step == 0:
                out.append(f[:, :, ::-1].copy())
            i += 1
    finally:
        c.release()
    return out


def resample(frames: list, src_fps: float, speed: float, out_fps: float) -> list:
    """Pick frames so the clip plays at `speed`x real time at `out_fps` (drops or repeats frames)."""
    if not frames:
        return frames
    dur = len(frames) / src_fps / max(1e-6, speed)
    n = max(1, int(round(dur * out_fps)))
    idx = np.minimum((np.arange(n) * (len(frames) / n)).astype(int), len(frames) - 1)
    return [frames[i] for i in idx]


# ── background jobs ───────────────────────────────────────────────────────────
class Jobs:
    """Renders run here, off the request thread. fn(progress, *args, **kw) -> dict (usually an export record, or
    {"exports": [records...]}); progress(fraction 0..1, message) updates what the UI polls at /api/jobs/<id>."""

    def __init__(self, workers: int = 2):
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="studio-job")
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()

    def submit(self, fn: Callable, *args, title: str = "", **kw) -> str:
        jid = uuid.uuid4().hex[:10]
        job = dict(id=jid, title=title, state="queued", progress=0.0, message="queued", result=None, error=None,
                   created=time.time(), started=None, ended=None)
        with self.lock:
            self.jobs[jid] = job

        def progress(frac: float, msg: str = ""):
            job["progress"] = float(max(0.0, min(1.0, frac)))
            if msg:
                job["message"] = msg

        def run():
            job.update(state="running", started=time.time(), message="running")
            try:
                job["result"] = fn(progress, *args, **kw)
                job.update(state="done", progress=1.0, message="done")
            except Exception as e:  # noqa: BLE001 - surfaced to the UI
                job.update(state="error", error=f"{type(e).__name__}: {e}", message="failed",
                           trace=traceback.format_exc()[-3000:])
            finally:
                job["ended"] = time.time()

        self.pool.submit(run)
        return jid

    def get(self, jid: str) -> dict | None:
        return self.jobs.get(jid)

    def recent(self, n: int = 30) -> list[dict]:
        with self.lock:
            js = sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)[:n]
        return [{k: v for k, v in j.items() if k != "trace"} for j in js]


JOBS = Jobs()


def frames_to_exports(frames: list, fmt: Iterable[str] | str, slug: str, meta: dict, fps: float, **enc) -> dict:
    """Encode the same frames as one or more of gif / mp4; returns {"exports": [records]}."""
    fmts = [fmt] if isinstance(fmt, str) else list(fmt)
    recs = []
    for k in fmts:
        if k == "gif":
            recs.append(save_export(frames, "gif", slug, meta, fps=fps,
                                    **{x: enc[x] for x in ("colors", "dither", "palette") if x in enc}))
        elif k == "mp4":
            recs.append(save_export(frames, "mp4", slug, meta, fps=fps, **{x: enc[x] for x in ("crf",) if x in enc}))
        elif k == "png":
            recs.append(save_export(frames[len(frames) // 2], "png", slug, meta))
    return {"exports": recs}
