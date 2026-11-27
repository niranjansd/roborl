"""Journey: the story so far as postable graphics. A milestone timeline and big-number stat cards, each as a PNG or an
animation (milestones appear one by one; numbers count up). The milestones and stats are editable in the tab and kept
in ~/data/learnrl/studio/journey.json; the first run copies studio/journey_seed.json (numbers from the notebook:
reports/vlapilot/explainer.md, reports/smallvla/explainer.md, the report tabs' dates)."""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from studio.common import (JOBS, STUDIO, WORK, Decor, FileResponse, HTTPError, Request, font, hex_rgb, save_export,
                           save_gif_fit, wrap)

TAB = {"id": "journey", "title": "Journey", "order": 5, "blurb": "Milestone timeline and stat cards of the story so far"}
SEED = Path(__file__).resolve().parents[1] / "journey_seed.json"
DATA_FILE = STUDIO / "journey.json"
FPS = 15


def load() -> dict:
    if not DATA_FILE.exists():
        shutil.copy(SEED, DATA_FILE)
    return json.loads(DATA_FILE.read_text())


def save(d: dict) -> dict:
    ms = [{"date": str(m.get("date", "")), "title": str(m.get("title", "")), "detail": str(m.get("detail", "")),
           "key": bool(m.get("key"))} for m in d.get("milestones", []) if str(m.get("title", "")).strip()]
    st = [{"value": str(s.get("value", "")), "from": str(s.get("from", "") or ""), "label": str(s.get("label", ""))}
          for s in d.get("stats", []) if str(s.get("value", "")).strip()]
    out = {"title": str(d.get("title", "")), "milestones": ms, "stats": st}
    tmp = DATA_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    tmp.replace(DATA_FILE)
    return out


def _ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


# ── timeline ──────────────────────────────────────────────────────────────────
def _timeline_layout(ms: list, W: int):
    u = W / 1080
    m = int(56 * u)
    date_w = int(150 * u)
    rail_x = m + date_w + int(22 * u)
    text_x = rail_x + int(36 * u)
    text_w = W - text_x - m
    ft, fd, fdate = font(34 * u, bold=True), font(25 * u), font(23 * u, bold=True)
    items, y = [], int(40 * u)
    for it in ms:
        tl = wrap(it["title"], ft, text_w)
        dl = wrap(it["detail"], fd, text_w) if it.get("detail") else []
        h = len(tl) * int(42 * u) + len(dl) * int(33 * u) + int(8 * u)
        items.append(dict(y=y, h=h, tl=tl, dl=dl, it=it))
        y += h + int(30 * u)
    H = y + int(10 * u)
    return dict(u=u, m=m, rail_x=rail_x, text_x=text_x, ft=ft, fd=fd, fdate=fdate, items=items, H=H, date_w=date_w)


def render_timeline(data: dict, theme: dict, W: int, reveal: float | None = None) -> Image.Image:
    """reveal: how many milestones are visible (fractional = the next one fading in); None = all."""
    ms = data.get("milestones", [])
    L = _timeline_layout(ms, W)
    u = L["u"]
    bg = hex_rgb(theme["bg"])
    img = Image.new("RGBA", (W, L["H"]), bg + (255,))
    d = ImageDraw.Draw(img)
    n = len(ms) if reveal is None else reveal
    if L["items"]:
        y0 = L["items"][0]["y"] + int(20 * u)
        y_last = L["items"][-1]["y"] + int(20 * u)
        d.line([(L["rail_x"], y0), (L["rail_x"], y_last)], fill=hex_rgb(theme["grid"]), width=max(2, int(4 * u)))
        # the rail fills in with accent up to the newest visible milestone
        k = min(len(ms) - 1, max(0, n - 1))
        lo = int(math.floor(k))
        y_fill = L["items"][lo]["y"] + int(20 * u)
        if lo + 1 < len(ms):
            y_fill += (L["items"][lo + 1]["y"] - L["items"][lo]["y"]) * (k - lo)
        if n > 0:
            d.line([(L["rail_x"], y0), (L["rail_x"], y_fill)], fill=hex_rgb(theme["accent"]), width=max(2, int(4 * u)))
    for i, item in enumerate(L["items"]):
        a = 1.0 if i + 1 <= n else (max(0.0, n - i) if n > i else 0.0)
        if a <= 0:
            continue
        a = _ease(a)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        dy = int((1 - a) * 24 * u)
        y = item["y"] + dy
        it = item["it"]
        key = it.get("key")
        acc = hex_rgb(theme["accent"])
        ld.text((L["m"] + L["date_w"], y + int(6 * u)), it.get("date", ""), font=L["fdate"],
                fill=hex_rgb(theme["muted"]), anchor="ra")
        r = int((13 if key else 9) * u)
        cy = item["y"] + int(20 * u)
        ld.ellipse((L["rail_x"] - r, cy - r, L["rail_x"] + r, cy + r), fill=acc if key else hex_rgb(theme["bg"]),
                   outline=acc, width=max(2, int(4 * u)))
        ty = y
        for line in item["tl"]:
            ld.text((L["text_x"], ty), line, font=L["ft"], fill=acc if key else hex_rgb(theme["fg"]))
            ty += int(42 * u)
        for line in item["dl"]:
            ld.text((L["text_x"], ty), line, font=L["fd"], fill=hex_rgb(theme["muted"]))
            ty += int(33 * u)
        if a < 1:
            alpha = layer.getchannel("A").point(lambda v: int(v * a))
            layer.putalpha(alpha)
        img = Image.alpha_composite(img, layer)
        d = ImageDraw.Draw(img)
    return img.convert("RGB")


# ── stat cards ────────────────────────────────────────────────────────────────
NUM_RE = re.compile(r"^(\D*)(\d+(?:\.\d+)?)(.*)$")


def _count(value: str, frac: float) -> str:
    m = NUM_RE.match(value.strip())
    if not m or frac >= 1:
        return value
    pre, num, post = m.groups()
    x = float(num) * _ease(frac)
    dec = len(num.split(".")[1]) if "." in num else 0
    return f"{pre}{x:.{dec}f}{post}"


def render_stats(data: dict, theme: dict, W: int, t: float | None = None) -> Image.Image:
    """t: seconds into the count-up animation (cards staggered 0.35 s, 1.2 s each); None = final values."""
    st = data.get("stats", [])
    u = W / 1080
    m, gap = int(48 * u), int(24 * u)
    cols = 1 if len(st) <= 1 else 2
    rows = max(1, math.ceil(len(st) / cols))
    cw = (W - 2 * m - (cols - 1) * gap) // cols
    fv, ffrom, fl = font(104 * u, bold=True), font(44 * u, bold=True), font(26 * u)
    lh = int(34 * u)
    label_lines = [wrap(s["label"], fl, cw - int(56 * u)) for s in st]
    ch = int(150 * u) + max([len(x) for x in label_lines] or [1]) * lh + int(40 * u)
    H = 2 * int(24 * u) + rows * ch + (rows - 1) * gap
    img = Image.new("RGB", (W, H), hex_rgb(theme["bg"]))
    d = ImageDraw.Draw(img)
    for i, s in enumerate(st):
        r, c = divmod(i, cols)
        x, y = m + c * (cw + gap), int(24 * u) + r * (ch + gap)
        d.rounded_rectangle((x, y, x + cw, y + ch), radius=int(22 * u), fill=hex_rgb(theme["panel"]),
                            outline=hex_rgb(theme["grid"]), width=max(1, int(2 * u)))
        frac = 1.0 if t is None else (t - 0.35 * i) / 1.2
        vx, vy = x + int(28 * u), y + int(26 * u)
        if s.get("from"):
            d.text((vx, vy + int(46 * u)), s["from"], font=ffrom, fill=hex_rgb(theme["muted"]))
            vx += int(ffrom.getlength(s["from"])) + int(14 * u)
            d.text((vx, vy + int(46 * u)), "→", font=ffrom, fill=hex_rgb(theme["muted"]))
            vx += int(ffrom.getlength("→")) + int(16 * u)
        if frac > 0 or t is None:
            d.text((vx, vy), _count(s["value"], frac), font=fv, fill=hex_rgb(theme["accent"]))
        ly = y + int(150 * u)
        for line in label_lines[i]:
            d.text((x + int(28 * u), ly), line, font=fl, fill=hex_rgb(theme["fg"]))
            ly += lh
    return img


# ── routes ────────────────────────────────────────────────────────────────────
def _frames(kind: str, data: dict, decor: Decor, animate: bool) -> tuple[list, float]:
    theme = decor.colors()
    W = decor.width
    if kind == "timeline":
        if not animate:
            return [decor.apply(render_timeline(data, theme, W))], FPS
        n = len(data.get("milestones", []))
        per = 0.75  # seconds per milestone
        frames = []
        steps = int(n * per * FPS)
        for f in range(steps + 1):
            frames.append(decor.apply(render_timeline(data, theme, W, reveal=f / (per * FPS))))
        frames += [frames[-1]] * int(2.5 * FPS)
        return frames, FPS
    if kind == "stats":
        if not animate:
            return [decor.apply(render_stats(data, theme, W))], FPS
        n = len(data.get("stats", []))
        dur = 0.35 * max(0, n - 1) + 1.3
        frames = [decor.apply(render_stats(data, theme, W, t=f / FPS)) for f in range(int(dur * FPS) + 1)]
        frames += [decor.apply(render_stats(data, theme, W))] * int(2.5 * FPS)
        return frames, FPS
    raise HTTPError(400, f"unknown kind {kind!r}")


def _decor(req: Request, kind: str, data: dict) -> Decor:
    d = dict(req.body.get("decor") or {})
    if kind == "timeline" and not d.get("title"):
        d["title"] = data.get("title", "")
    return Decor.from_json(d)


def get_data(req: Request):
    return load()


def post_data(req: Request):
    return save(req.body)


def preview(req: Request):
    kind = req.body.get("kind", "timeline")
    data = req.body.get("data") or load()
    decor = _decor(req, kind, data)
    full = bool(req.body.get("full"))  # the zoom viewer asks for the export-size image; the live preview stays light
    if not full:
        decor.width = min(decor.width, 720)
    img = _frames(kind, data, decor, animate=False)[0][0]
    out = WORK / "journey" / f"preview_{kind}{'_full' if full else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return FileResponse(out, "image/png")


def render(req: Request):
    kind = req.body.get("kind", "timeline")
    data = req.body.get("data") or load()
    fmt = req.body.get("format", "png")
    max_mb = req.body.get("max_mb")
    decor = _decor(req, kind, data)

    def job(progress):
        progress(0.05, "drawing frames")
        frames, fps = _frames(kind, data, decor, animate=fmt in ("gif", "mp4"))
        meta = {"tab": "journey", "source": kind, "caption": decor.caption or decor.title,
                "params": {"decor": req.body.get("decor"), "format": fmt}}
        progress(0.5, f"encoding {len(frames)} frame(s)")
        if fmt == "png":
            return save_export(frames[-1], "png", f"journey-{kind}", meta)
        if fmt == "gif":
            return save_gif_fit(frames, fps, f"journey-{kind}", meta, max_mb=float(max_mb) if max_mb else None,
                                colors=128, dither=False, progress=progress)
        return save_export(frames, "mp4", f"journey-{kind}", meta, fps=fps)

    return {"job": JOBS.submit(job, title=f"journey {kind} → {fmt}")}


ROUTES = {("GET", "data"): get_data, ("POST", "data"): post_data, ("POST", "preview"): preview,
          ("POST", "render"): render}
