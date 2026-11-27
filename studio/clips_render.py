"""Rendering for the Clips tab: camera layouts, overlays, timing, and encoding into the export library.

A render request (the "spec", JSON):

  {"mode": "single" | "compare" | "grid",
   "sources": [id, ...],         single: 1; compare: 2 (same task + seed from two runs); grid: 1..9 of one geometry
   "labels": ["1M samples", ...] per source, for the label bands of compare / grid (default: run label / seed)
   "trim": [in, out],            single: source frames, inclusive (frame-accurate)
   "trim_s": [start, end|null],  compare / grid: seconds into every episode
   "speed": 1.0,                 0.5 .. 4
   "hold_s": 1.0,                the last frame is held this long; shorter episodes hold until the longest ends
   "view": {"cams": [...], "arrange": "row"|"col"|"grid"|"pip", "main": "front", "strip_header": true,
            "cam_labels": true},
   "overlay": {"badge": "off"|"always"|"end", "labels": true, "progress": false},
   "stack": "h"|"v",             compare: side by side or stacked
   "cols": 0,                    grid: columns (0 = auto)
   "decor": {...},               common.Decor (its own badge is not used: badges here are per episode)
   "out": {"format": "gif"|"mp4"|"both", "fps": 15, "colors": 128, "dither": true, "max_mb": 5, "crf": 20}}

Timing: each episode's span is resampled to `speed` x real time at the output fps, then every episode holds its
last frame until the longest has ended plus hold_s. GIF frame delays are whole 1/100 s, so a GIF's fps is snapped to
100 / round(100 / fps) (15 -> 14.3) and the frames are picked for that rate, which keeps `speed` exact.
"""
from __future__ import annotations

import functools
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from studio import common
from studio.clips_sources import CACHE, Source, _key
from studio.clips_sources import get as get_source

MAX_OUT_FRAMES = 900
TILE_TRIM = 2
MAX_GRID = 9
CAM_NAMES = {"head": "head", "front": "front", "left_wrist": "left wrist", "right_wrist": "right wrist"}
DARK_INK, LIGHT_INK = (15, 17, 21), (255, 255, 255)


def gif_fps(fps: float) -> float:
    return 100.0 / max(2, round(100.0 / fps))


def _lum(rgb) -> float:
    def ch(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(float(x)) for x in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ink_on(rgb) -> tuple:
    """Dark or white text, whichever contrasts more with `rgb` (white on the dark theme's mint green is unreadable)."""
    L = _lum(rgb)
    dark = (L + 0.05) / (_lum(DARK_INK) + 0.05)
    light = 1.05 / (L + 0.05)
    return DARK_INK if dark >= light else LIGHT_INK


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ── baked camera chips (export_rollouts.py draws the camera name on a black chip at each tile's top-left) ─────────
@functools.lru_cache(maxsize=None)
def chip_box(cam: str):
    """The chip's rectangle in tile pixels, as export_rollouts.py draws it (DejaVu Sans 15 px at (6, 6), padded 4 x 3),
    grown by 2 px for compression bleed."""
    try:
        from matplotlib import font_manager
        f = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 15)
    except Exception:  # noqa: BLE001
        try:
            f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
        except OSError:
            return None
    b = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((6, 6), cam, font=f)
    return (max(0, b[0] - 6), max(0, b[1] - 5), b[2] + 6, b[3] + 5)


def clean_chip(tile: np.ndarray, cam: str) -> np.ndarray:
    import cv2
    b = chip_box(cam)
    if not b:
        return tile
    x0, y0, x1, y1 = b
    ry, rx = min(tile.shape[0], y1 + 8), min(tile.shape[1], x1 + 8)
    roi = np.ascontiguousarray(tile[:ry, :rx])
    mask = np.zeros(roi.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = 255
    out = np.array(tile)
    out[:ry, :rx] = cv2.inpaint(roi, mask, 5, cv2.INPAINT_TELEA)
    return out


# ── camera layouts ────────────────────────────────────────────────────────────
def cam_slots(n: int, arrange: str, tw: float, th: float):
    """Camera rectangles (x, y, w, h) in source pixels, and the canvas size, for n tiles of tw x th."""
    if n <= 1 or arrange == "row":
        return [(i * tw, 0, tw, th) for i in range(n)], n * tw, th
    if arrange == "col":
        return [(0, i * th, tw, th) for i in range(n)], tw, n * th
    if arrange == "grid":
        c = math.ceil(math.sqrt(n))
        r = math.ceil(n / c)
        slots = []
        for i in range(n):
            row, col = divmod(i, c)
            off = (c - min(c, n - row * c)) * tw / 2  # centre an incomplete last row
            slots.append((off + col * tw, row * th, tw, th))
        return slots, c * tw, r * th
    # pip: the first camera at 2x, the others as insets along its bottom edge (the table front: little happens there)
    W, H, k = 2 * tw, 2 * th, n - 1
    m, g = 0.06 * tw, 0.045 * tw
    iw = min(0.6 * tw, (W - 2 * m - (k - 1) * g) / k)
    ih = iw * th / tw
    slots = [(0, 0, W, H)]
    for j in range(k):
        slots.append((W - m - (k - j) * iw - (k - 1 - j) * g, H - m - ih, iw, ih))
    return slots, W, H


class Panel:
    """One episode's picture: the chosen camera tiles of a source frame, arranged, at a requested pixel size."""

    def __init__(self, src: Source, view: dict, theme: str = "dark"):
        self.src, self.theme = src, theme
        arrange = view.get("arrange") or "row"
        if src.kind == "frames":
            cams, arrange = ["view"], "row"
        else:
            cams = [c for c in (view.get("cams") or []) if c in src.cams] or list(src.cams)
            if arrange == "pip" and len(cams) > 1:
                main = view.get("main") if view.get("main") in cams else cams[0]
                cams = [main] + [c for c in cams if c != main]
        if len(cams) == 1:
            arrange = "row"
        self.cams, self.arrange = cams, arrange
        self.slots, cw, ch = cam_slots(len(cams), arrange, *src.tile)
        strip = view.get("strip_header", True)
        self.hh = 0.0 if (strip or not src.header) else src.header * cw / src.w
        self.cw, self.ch = cw, ch
        self.nw, self.nh = cw, ch + self.hh
        self.cam_labels = bool(view.get("cam_labels", True)) and src.kind != "frames"
        self._layers: dict = {}

    def height_for(self, w: int) -> int:
        return max(2, int(round(w * self.nh / self.nw)))

    def rects(self, size):
        W, H = size
        hpx = int(round(self.hh * W / self.nw)) if self.hh else 0
        sx, sy = W / self.cw, (H - hpx) / self.ch
        return hpx, [(int(round(x * sx)), hpx + int(round(y * sy)), int(round((x + w) * sx)),
                      hpx + int(round((y + h) * sy))) for x, y, w, h in self.slots]

    def min_tile_px(self, W: int) -> int:
        _, r = self.rects((W, self.height_for(W)))
        return min(x1 - x0 for x0, _, x1, _ in r)

    def tile(self, frame: np.ndarray, cam: str) -> np.ndarray:
        s = self.src
        if s.kind == "frames":
            return frame
        k = s.cams.index(cam)
        tw, th = s.tile
        # skip the tile's top TILE_TRIM rows: the caption strip's separator line bleeds into them (H.264 4:2:0)
        t = frame[s.header:s.header + th, k * tw:(k + 1) * tw]
        if s.chips:
            t = clean_chip(t, cam)
        return t[TILE_TRIM:] if s.header else t

    def _label_layer(self, size) -> Image.Image | None:
        if not self.cam_labels:
            return None
        if size in self._layers:
            return self._layers[size]
        layer = Image.new("RGBA", size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        _, rects = self.rects(size)
        for i, (cam, (x0, y0, x1, y1)) in enumerate(zip(self.cams, rects)):
            name = CAM_NAMES.get(cam, cam.replace("_", " "))
            if not name:
                continue
            tw = x1 - x0
            fs = int(_clamp(round(min(tw * 0.062, size[0] * 0.034)), 11, 24))
            f = common.font(fs, bold=True)
            m = max(4, int(round(tw * 0.03))) if not (self.arrange == "pip" and i) else max(3, int(round(tw * 0.04)))
            ph = int(round(fs * 1.6))
            px = int(round(fs * 0.55))
            # no colour-coded dot for left / right: the GIF's global palette shifts such tiny marks (cyan -> green)
            pw = int(d.textlength(name, font=f) + 2 * px)
            bx, by = x0 + m, y0 + m
            d.rounded_rectangle((bx, by, bx + pw, by + ph), radius=ph // 2, fill=(8, 10, 14, 178))
            tx = bx + px
            d.text((tx, by + ph / 2), name, font=f, fill=(255, 255, 255, 255), anchor="lm")
        self._layers[size] = layer
        return layer

    def render(self, frame: np.ndarray, size) -> Image.Image:
        W, H = size
        c = common.THEMES[self.theme]
        out = Image.new("RGB", size, common.hex_rgb(c["bg"]))
        hpx, rects = self.rects(size)
        if hpx:
            hdr = Image.fromarray(np.ascontiguousarray(frame[:self.src.header]))
            out.paste(hdr.resize((W, hpx), Image.LANCZOS), (0, 0))
        for cam, (x0, y0, x1, y1) in zip(self.cams, rects):
            im = Image.fromarray(np.ascontiguousarray(self.tile(frame, cam)))
            out.paste(im.resize((max(1, x1 - x0), max(1, y1 - y0)), Image.LANCZOS), (x0, y0))
        if self.arrange == "pip":
            d = ImageDraw.Draw(out)
            bw = max(1, int(round(W * 0.004)))
            for x0, y0, x1, y1 in rects[1:]:
                d.rectangle((x0 - bw, y0 - bw, x1 + bw - 1, y1 + bw - 1), outline=(245, 245, 245), width=bw)
        layer = self._label_layer(size)
        if layer is not None:
            out.paste(layer, (0, 0), layer)
        return out


# ── frames from a source ──────────────────────────────────────────────────────
def iter_frames(src: Source, need: list[int]):
    """(index, RGB HxWx3) for each needed frame index (sorted, unique); one sequential pass over the video."""
    if not need:
        return
    if src.kind == "frames":
        size = None
        for i in need:
            im = Image.open(src.files[i]).convert("RGB")
            size = size or (src.w, src.h)
            if im.size != size:
                im = im.resize(size, Image.LANCZOS)
            yield i, np.asarray(im)
        return
    import cv2
    cap = cv2.VideoCapture(src.path)
    try:
        i = need[0]
        if i:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        wanted, last = set(need), need[-1]
        while i <= last:
            ok, f = cap.read()
            if not ok:
                break
            if i in wanted:
                yield i, np.ascontiguousarray(f[:, :, ::-1])
            i += 1
    finally:
        cap.release()


def read_frame(src: Source, i: int) -> np.ndarray:
    for _, f in iter_frames(src, [i]):
        return f
    for _, f in iter_frames(src, [max(0, src.frames - 1)]):
        return f
    raise common.HTTPError(500, f"could not read frame {i} of {src.id}")


# ── pills and bands ───────────────────────────────────────────────────────────
def pill_image(text: str, fs: int, fill_rgb) -> Image.Image:
    f = common.font(fs, bold=True)
    ph = int(round(fs * 1.7))
    pw = int(round(f.getlength(text) + fs * 1.3))
    im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, pw - 1, ph - 1), radius=ph // 2, fill=(*fill_rgb, 255))
    d.text((pw / 2, ph / 2 + 0.5), text, font=f, fill=(*ink_on(fill_rgb), 255), anchor="mm")
    return im


def outcome_badge(src: Source):
    if src.success is None:
        return None, None
    return ("SUCCESS", "ok") if src.success else ("FAIL", "bad")


def band_image(w: int, h: int, label: str, badge, theme: str, fs: int) -> Image.Image:
    """The strip above an episode: its label on the left; once the outcome shows, the whole strip fills with the
    outcome colour and the word (SUCCESS / FAIL) sits on the right. A filled strip, not a small pill, because the GIF
    encoder's one global median-cut palette drops colours that cover few pixels (a late, small red pill came out
    brown); a strip is ~4 % of the frame and keeps its exact colour. Text shrinks to fit, then ellipsizes."""
    c = common.THEMES[theme]
    fill = common.hex_rgb(c[badge[1]]) if badge else common.hex_rgb(c["panel"])
    ink = ink_on(fill) if badge else common.hex_rgb(c["fg"])
    im = Image.new("RGB", (w, h), fill)
    d = ImageDraw.Draw(im)
    px = max(6, int(round(fs * 0.6)))
    word = badge[0] if badge else ""
    for size in range(fs, 9, -1):
        f = common.font(size, bold=True)
        wl = f.getlength(word) if word else 0
        room = w - 2 * px - (wl + px if word else 0)
        if not label or f.getlength(label) <= room:
            break
    text = label
    if label and f.getlength(text) > room:  # still too long at the smallest size: ellipsize
        while text and f.getlength(text + "…") > room:
            text = text[:-1]
        text = text + "…" if text else ""
    if text:
        d.text((px, h / 2), text, font=f, fill=ink, anchor="lm")
    if word:
        d.text((w - px, h / 2), word, font=f, fill=ink, anchor="rm")
    return im


# ── the plan: parsed spec, timing and layout, no pixels yet ───────────────────
@dataclass
class Plan:
    mode: str
    srcs: list
    panels: list
    labels: list
    spans: list               # (a, b) inclusive source frames per episode
    timelines: list           # per episode: source frame index for every output frame
    finish: list              # per episode: the output frame at which it shows its span's last frame
    fps: float
    n_out: int
    decor: common.Decor
    content: tuple            # content size before Decor
    cells: list               # per episode: {"video": (x, y, w, h), "band": (x, y, w, h) | None}
    out_size: tuple           # final frame size (Decor applied)
    badge_mode: str
    progress: bool
    band_fs: int
    fmt: str
    colors: int
    dither: bool
    max_mb: float
    crf: int
    warnings: list = field(default_factory=list)

    def summary(self) -> dict:
        return dict(w=self.out_size[0], h=self.out_size[1], frames=self.n_out, fps=round(self.fps, 3),
                    duration_s=round(self.n_out / self.fps, 2), spans=self.spans, warnings=self.warnings,
                    cams=self.panels[0].cams, arrange=self.panels[0].arrange)


def _f(v, default, lo, hi, cast=float):
    try:
        x = cast(v)
    except (TypeError, ValueError):
        x = default
    if isinstance(x, float) and not math.isfinite(x):
        x = default
    return _clamp(x, lo, hi)


def make_plan(spec: dict, preview: bool = False) -> Plan:
    mode = spec.get("mode") or "single"
    if mode not in ("single", "compare", "grid"):
        raise common.HTTPError(400, f"unknown mode {mode!r}")
    ids = [i for i in (spec.get("sources") or []) if i]
    need = {"single": (1, 1), "compare": (2, 2), "grid": (1, MAX_GRID)}[mode]
    if not need[0] <= len(ids) <= need[1]:
        raise common.HTTPError(400, f"{mode} needs {need[0]}" + (f"..{need[1]}" if need[1] != need[0] else "")
                               + f" source(s), got {len(ids)}")
    srcs = [get_source(i) for i in ids]
    if len({(s.w, s.h, s.header, tuple(s.cams)) for s in srcs}) > 1:
        raise common.HTTPError(400, "these sources have different layouts; compare / grid needs one kind of video")
    decor = common.Decor.from_json(spec.get("decor"))
    decor.badge = ""
    view = dict(spec.get("view") or {})
    panels = [Panel(s, view, decor.theme) for s in srcs]

    over = spec.get("overlay") or {}
    badge_mode = over.get("badge", "always" if mode == "single" else "end")
    badge_mode = {True: "always", False: "off", None: "off"}.get(badge_mode, badge_mode)
    if badge_mode not in ("off", "always", "end"):
        badge_mode = "always"
    show_labels = bool(over.get("labels", True)) and mode != "single"
    progress = bool(over.get("progress", False))
    labels = list(spec.get("labels") or [])
    for j, s in enumerate(srcs):
        if j >= len(labels) or labels[j] is None:
            labels[j:j + 1] = [s.run_label if mode == "compare" else
                               (f"seed {s.seed}" if s.seed is not None else s.stamp or s.run_label)]
        labels[j] = str(labels[j])[:80]

    speed = _f(spec.get("speed", 1.0), 1.0, 0.5, 4.0)
    hold = _f(spec.get("hold_s", 1.0), 1.0, 0.0, 5.0)
    out = spec.get("out") or {}
    fmt = out.get("format") if out.get("format") in ("gif", "mp4", "both") else "gif"
    fps_req = _f(out.get("fps", 15), 15, 8, 25, int)
    colors = _f(out.get("colors", 128), 128, 16, 256, int)
    dither = bool(out.get("dither", True))
    max_mb = _f(out.get("max_mb", 5) or 0, 0.0, 0.0, 100.0)
    crf = _f(out.get("crf", 20), 20, 14, 34, int)
    if preview:
        decor.width = min(decor.width, 400)
        fps_req = min(fps_req, 10)
    fps = gif_fps(fps_req) if fmt != "mp4" else float(fps_req)

    # spans and timelines
    spans, timelines = [], []
    for s in srcs:
        last = max(0, s.frames - 1)
        a, b = 0, last
        if mode == "single" and spec.get("trim"):
            t = spec["trim"]
            a, b = _f(t[0], 0, 0, last, int), _f(t[1] if len(t) > 1 and t[1] is not None else last, last, 0, last, int)
        elif spec.get("trim_s"):
            t = spec["trim_s"]
            st = _f(t[0] or 0, 0.0, 0.0, 1e6)
            a = _f(round(st * s.fps), 0, 0, last, int)
            if len(t) > 1 and t[1] not in (None, ""):
                b = _f(round(_f(t[1], 1e6, 0.0, 1e6) * s.fps) - 1, last, 0, last, int)
        b = max(a, b)
        n_src = b - a + 1
        n = max(1, int(round(n_src / s.fps / speed * fps)))
        # first output frame = a, last = b (the outcome frame is never skipped), evenly spaced in between
        idx = np.linspace(a, b, n).round().astype(int) if n > 1 else np.array([b])
        spans.append((int(a), int(b)))
        timelines.append([int(i) for i in idx])
    n_main = max(len(t) for t in timelines)
    n_out = n_main + int(round(hold * fps))
    finish = [len(t) - 1 for t in timelines]
    timelines = [t + [t[-1]] * (n_out - len(t)) for t in timelines]
    if n_out > MAX_OUT_FRAMES:
        raise common.HTTPError(400, f"that is {n_out} frames ({n_out / fps:.0f} s at {fps:.1f} fps): too long for a "
                                    f"clip. Trim it, speed it up or lower the fps (limit {MAX_OUT_FRAMES} frames).")

    # layout, fitted to Decor (re-laid out at the width Decor will show it, so text overlays are never rescaled)
    W = decor.width
    band_fs = int(_clamp(round(W * 0.036), 14, 46))  # >= ~12 css px when a 540 px GIF shows 360 px wide
    bh = int(round(band_fs * 1.9)) if (mode != "single" and (show_labels or badge_mode != "off")) else 0
    stack = spec.get("stack") if spec.get("stack") in ("h", "v") else "h"
    if mode == "single":
        cols = 1
    elif mode == "compare":
        cols = 2 if stack == "h" else 1
    else:
        cols = _f(spec.get("cols") or 0, 0, 0, MAX_GRID, int) or math.ceil(math.sqrt(len(srcs)))
        cols = min(cols, len(srcs))
    gap = max(4, int(round(W * 0.014))) if len(srcs) > 1 else 0

    def layout(cw: int):
        n = len(srcs)
        rows = math.ceil(n / cols)
        cell_w = (cw - (cols - 1) * gap) // cols
        xs = [int(round(i * (cw + gap) / cols)) for i in range(cols + 1)]
        vh = panels[0].height_for(cell_w)
        cells = []
        for j in range(n):
            r, c = divmod(j, cols)
            in_row = min(cols, n - r * cols)
            off = int(round((cols - in_row) * (cell_w + gap) / 2))
            x = xs[c] + off
            w = (xs[c + 1] - gap - xs[c]) if c < cols - 1 else (cw - xs[c])
            y = r * (bh + vh + gap)
            cells.append({"band": (x, y, w, bh) if bh else None, "video": (x, y + bh, w, vh)})
        return cells, (cw, rows * (bh + vh) + (rows - 1) * gap)

    pad = int(decor.pad * W / 960) if decor.pad else 0
    cw = W - 2 * pad
    for _ in range(4):
        cells, content = layout(cw)
        L = decor._layout(*content)  # the content box Decor will use (see proposed core change: a public accessor)
        if abs(L["sw"] - content[0]) <= 1:
            break
        cw = max(64, int(L["sw"]))
    out_size = (L["W"], L["H"])

    warnings = []
    dur = n_out / fps
    if fmt != "mp4" and dur > 12:
        warnings.append(f"{dur:.1f} s is long for a GIF: speed it up or trim it, or the size fit will shrink it a lot")
    tpx = panels[0].min_tile_px(cells[0]["video"][2])
    if srcs[0].kind != "frames" and tpx < 150:
        warnings.append(f"camera tiles are only {tpx} px wide: show fewer cameras, use a 2x2 grid or a larger width")
    if any(s.untrained for s in srcs):
        warnings.append("a stub / untrained policy drove this episode: not a result of the trained model")
    if panels[0].hh and not (panels[0].arrange == "row" and len(panels[0].cams) == len(srcs[0].cams)):
        warnings.append("the baked caption strip is scaled to the new layout; it reads best with all cameras in a row")

    return Plan(mode=mode, srcs=srcs, panels=panels, labels=labels, spans=spans, timelines=timelines, finish=finish,
                fps=fps, n_out=n_out, decor=decor, content=content, cells=cells, out_size=out_size,
                badge_mode=badge_mode if any(s.success is not None for s in srcs) else "off", progress=progress,
                band_fs=band_fs, fmt=fmt, colors=colors, dither=dither, max_mb=max_mb, crf=crf, warnings=warnings)


# ── pixels ────────────────────────────────────────────────────────────────────
def _progress_bar(img: Image.Image, box, frac: float, color, th: int):
    x, y, w, h = box
    y0 = y + h - th
    strip = img.crop((x, y0, x + w, y + h))
    img.paste(Image.blend(strip, Image.new("RGB", strip.size, (0, 0, 0)), 0.55), (x, y0))
    fw = int(round(_clamp(frac, 0.0, 1.0) * w))
    if fw > 0:
        ImageDraw.Draw(img).rectangle((x, y0, x + fw - 1, y + h - 1), fill=color)


def render_frames(plan: Plan, progress=None, p0: float = 0.0, p1: float = 0.6) -> list[Image.Image]:
    progress = progress or (lambda *a, **k: None)
    c = plan.decor.colors()
    bg = common.hex_rgb(c["bg"])
    W = plan.decor.width
    total = sum(len(set(t)) for t in plan.timelines) + plan.n_out
    done = 0

    caches = []
    for j, (src, panel, cell) in enumerate(zip(plan.srcs, plan.panels, plan.cells)):
        size = cell["video"][2:]
        need = sorted(set(plan.timelines[j]))
        cache = {}
        for i, frame in iter_frames(src, need):
            cache[i] = panel.render(frame, size)
            done += 1
            if done % 8 == 0:
                progress(p0 + (p1 - p0) * done / total, f"decoding episode {j + 1}/{len(plan.srcs)}: frame {i}")
        if not cache:
            raise common.HTTPError(500, f"could not read {src.id}")
        have = sorted(cache)
        for i in need:  # a video shorter than its index says: reuse the nearest earlier frame
            if i not in cache:
                cache[i] = cache[max([h for h in have if h <= i] or [have[0]])]
        caches.append(cache)

    badges = [outcome_badge(s) for s in plan.srcs]
    bands = []
    for j, cell in enumerate(plan.cells):
        if not cell["band"]:
            bands.append(None)
            continue
        bw, bh = cell["band"][2:]
        show_lab = plan.labels[j] if plan.mode != "single" else ""
        with_b = band_image(bw, bh, show_lab, badges[j] if badges[j][0] and plan.badge_mode != "off" else None,
                            plan.decor.theme, plan.band_fs)
        without = band_image(bw, bh, show_lab, None, plan.decor.theme, plan.band_fs)
        bands.append((without, with_b))
    single_pill = None
    if plan.mode == "single" and badges[0][0] and plan.badge_mode != "off":
        fs = int(_clamp(round(W * 0.034), 13, 42))
        single_pill = pill_image(badges[0][0], fs, common.hex_rgb(c[badges[0][1]]))
    bar_th = max(3, int(round(W * 0.0075)))

    frames = []
    for k in range(plan.n_out):
        canvas = Image.new("RGB", plan.content, bg)
        for j, cell in enumerate(plan.cells):
            x, y, w, h = cell["video"]
            idx = plan.timelines[j][k]
            canvas.paste(caches[j][idx], (x, y))
            finished = k >= plan.finish[j]
            show_badge = plan.badge_mode == "always" or (plan.badge_mode == "end" and finished)
            if bands[j]:
                canvas.paste(bands[j][1 if show_badge else 0], cell["band"][:2])
            if plan.progress:
                src = plan.srcs[j]
                frac = (idx + 1) / max(1, src.frames)
                col = c["accent"]
                if finished and idx >= src.frames - 1 and src.success is not None:
                    col = c["ok"] if src.success else c["bad"]
                _progress_bar(canvas, (x, y, w, h), frac, common.hex_rgb(col), bar_th)
            if single_pill is not None and show_badge:
                m = max(6, int(round(W * 0.018)))
                canvas.paste(single_pill, (x + w - m - single_pill.width, y + m), single_pill)
        frames.append(plan.decor.apply(canvas))
        done += 1
        if done % 8 == 0:
            progress(p0 + (p1 - p0) * done / total, f"composing frame {k + 1}/{plan.n_out}")
    return frames


# ── jobs ──────────────────────────────────────────────────────────────────────
def slug_of(plan: Plan) -> str:
    s = plan.srcs[0]
    who = f"seed{s.seed}" if s.seed is not None else (s.stamp.replace(" ", "-").replace(":", "") or "clip")
    if plan.mode == "compare":
        return f"{s.task}-{who}-{plan.srcs[0].run}-vs-{plan.srcs[1].run}"
    if plan.mode == "grid":
        return f"{s.task or s.run}-grid{len(plan.srcs)}-{s.run}"
    return f"{s.task or s.run}-{who}-{s.run}"


def export_job(progress, spec: dict) -> dict:
    plan = make_plan(spec)
    progress(0.01, f"{plan.n_out} frames at {plan.out_size[0]}x{plan.out_size[1]}")
    frames = render_frames(plan, progress, 0.02, 0.6)
    meta = dict(tab="clips", mode=plan.mode, source=[s.id for s in plan.srcs], title=plan.decor.title,
                caption=plan.decor.caption, labels=plan.labels if plan.mode != "single" else None,
                outcome=[s.success for s in plan.srcs], params=spec)
    slug = slug_of(plan)
    recs = []
    if plan.fmt in ("mp4", "both"):
        progress(0.6, "encoding MP4")
        recs.append(common.save_export(frames, "mp4", slug, meta, fps=plan.fps, crf=plan.crf))
    if plan.fmt in ("gif", "both"):
        progress(0.62, "encoding GIF")
        recs.append(common.save_gif_fit(frames, plan.fps, slug, meta, max_mb=plan.max_mb or None,
                                        colors=plan.colors, dither=plan.dither, progress=progress))
    return {"exports": recs}


def _prune_previews(keep: int = 16):
    files = sorted((CACHE / "previews").glob("*.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[keep:]:
        p.unlink(missing_ok=True)


def preview_job(progress, spec: dict) -> dict:
    """A fast low-res render (<= 400 px, <= 10 fps, no size fit) into the scratch dir, not the library; plus a
    rough size estimate for the full export."""
    plan = make_plan(spec, preview=True)
    full = make_plan(spec)
    frames = render_frames(plan, progress, 0.0, 0.85)
    _prune_previews()
    kind = "mp4" if plan.fmt == "mp4" else "gif"
    path = CACHE / "previews" / f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}.{kind}"
    progress(0.88, f"encoding preview {kind.upper()}")
    if kind == "gif":
        info = common.write_gif(frames, plan.fps, path, colors=plan.colors, dither=plan.dither)
    else:
        info = common.write_mp4(frames, plan.fps, path, crf=26)
    size = path.stat().st_size
    fw, fh = full.out_size
    # GIF bytes grow ~ with pixels per frame x frames (measured on these clips within ~25 %); MP4: too codec-dependent
    est = size * (fw * fh) / (info["w"] * info["h"]) * (full.n_out / max(1, info["frames"])) if kind == "gif" else None
    return {"preview": dict(url=common.media_url(path), kind=kind, bytes=size, w=info["w"], h=info["h"],
                            frames=info["frames"], fps=round(plan.fps, 2), duration_s=round(plan.n_out / plan.fps, 2),
                            full=full.summary(), est_gif_mb=round(est / (1 << 20), 1) if est else None)}


def poster(src: Source, frame: int | None = None, w: int = 320, cams: list[str] | None = None) -> Path:
    """A cached JPEG thumbnail: by default the last content frame (the outcome), first two cameras, no header."""
    i = src.frames - 1 if frame is None or frame < 0 else min(int(frame), src.frames - 1)
    w = int(_clamp(w, 80, 1280))
    cams = [c for c in (cams or []) if c in src.cams] or list(src.cams[:2])
    mt = Path(src.path).stat().st_mtime_ns
    out = CACHE / "posters" / f"{_key(src.id, mt, i, w, ','.join(cams), 'v2')}.jpg"
    if out.is_file():
        return out
    panel = Panel(src, {"cams": cams, "arrange": "row", "strip_header": True, "cam_labels": False})
    img = panel.render(read_frame(src, i), (w, panel.height_for(w)))
    tmp = out.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    img.save(tmp, "JPEG", quality=84)
    tmp.replace(out)
    return out
