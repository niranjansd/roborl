"""Figures tab helpers: find the report figures and eval contact sheets with their captions, and compose them for social
media (crop, trim, card, Decor framing, carousel numbering, slideshow frames).

Captions come from the markdown that embeds each figure: ~/data/learnrl/reports/*/tabs/*.md and */explainer.md. An image
link ![alt](...path=/abs/fig.png) gives the figure its caption (the alt text) and its report (the md's directory, titled
by its first tab's H1). Figures no markdown embeds get a caption made from the file name.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from studio import common
from studio.common import DATA, THEMES, WORK, Decor, font, hex_rgb, wrap

REPORTS = DATA / "reports"
EVAL = DATA / "vla_eval"
FIG_WORK = WORK / "figures"
THUMBS = FIG_WORK / "thumbs"
PREVIEWS = FIG_WORK / "previews"
for _d in (THUMBS, PREVIEWS):
    _d.mkdir(parents=True, exist_ok=True)
for _p in PREVIEWS.glob("*.png"):  # previews are keyed by parameters, not by code or font: start each run clean
    _p.unlink(missing_ok=True)

IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
PAD_FRAC = {"tight": 0.022, "normal": 0.04, "roomy": 0.065}  # card padding, share of the card width


# ── catalog ───────────────────────────────────────────────────────────────────
def _nat(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)]


def _h1(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def _link_target(url: str, md: Path) -> Path | None:
    q = urllib.parse.urlsplit(url)
    params = urllib.parse.parse_qs(q.query)
    if "path" in params:
        return Path(params["path"][0])
    if q.scheme in ("http", "https"):
        return None
    p = Path(urllib.parse.unquote(q.path))
    return p if p.is_absolute() else (md.parent / p)


def _report_titles() -> dict[str, str]:
    """report dir name -> title: the explainer's H1, or the first tab's H1 up to its colon."""
    out = {}
    for d in sorted(p for p in REPORTS.iterdir() if p.is_dir()) if REPORTS.is_dir() else []:
        ex = d / "explainer.md"
        tabs = sorted((d / "tabs").glob("*.md"), key=_nat) if (d / "tabs").is_dir() else []
        title = ""
        if ex.is_file():
            title = _h1(ex.read_text(errors="replace"))
        elif tabs:
            title = _h1(tabs[0].read_text(errors="replace")).split(":")[0].strip()
        out[d.name] = title or d.name
    return out


def _refs() -> dict[str, list[dict]]:
    """resolved figure path -> [{report, report_dir, tab, md, alt}] for every markdown image link."""
    titles = _report_titles()
    out: dict[str, list[dict]] = {}
    mds = sorted(REPORTS.glob("*/tabs/*.md"), key=lambda p: (p.parts[-3], _nat(p))) + sorted(REPORTS.glob("*/explainer.md"))
    for md in mds:
        try:
            text = md.read_text(errors="replace")
        except OSError:
            continue
        rdir = md.parent.parent.name if md.parent.name == "tabs" else md.parent.name
        tab = _h1(text) or md.stem
        for alt, url in IMG_RE.findall(text):
            tgt = _link_target(url, md)
            if tgt is None:
                continue
            try:
                key = str(tgt.resolve())
            except OSError:
                continue
            out.setdefault(key, []).append(dict(report=titles.get(rdir, rdir), report_dir=rdir, tab=tab,
                                                md=str(md), alt=alt.strip()))
    return out


def _fallback_caption(path: Path, kind: str, run: str = "") -> str:
    if kind == "contact":
        task = path.stem.replace("contact_", "")
        return f"{task}: eval contact sheet, {run}"
    s = path.stem.removeprefix("fig_").replace("_", " ")
    return s[:1].upper() + s[1:]


_cat_lock = threading.Lock()
_cat_cache: dict = {"key": None, "value": None}


def catalog() -> dict:
    """{"groups": [{topic, label, kind, figures: [...]}], "count": n}. Cached until a figure or markdown file changes."""
    figs = sorted(REPORTS.glob("*/fig_*.png")) + sorted(EVAL.glob("*/videos/contact_*.png"))
    mds = sorted(REPORTS.glob("*/tabs/*.md")) + sorted(REPORTS.glob("*/explainer.md"))
    key = tuple((str(p), p.stat().st_mtime) for p in figs + mds)
    with _cat_lock:
        if _cat_cache["key"] == key:
            return _cat_cache["value"]
    refs = _refs()
    titles = _report_titles()
    groups: dict[str, dict] = {}
    for p in figs:
        rp = p.resolve()
        rel = str(p.relative_to(DATA))
        if p.parts[-2] == "videos":
            kind, run = "contact", p.parts[-3]
            topic, label = f"vla_eval/{run}", f"Eval contact sheets · {run}"
        else:
            kind, run = "figure", ""
            topic = f"reports/{p.parent.name}"
            label = titles.get(p.parent.name, p.parent.name)
        rs = refs.get(str(rp), [])
        # prefer the alt text from the figure's own report, else the first reference
        own = [r for r in rs if r["report_dir"] == p.parent.name]
        first = (own or rs or [None])[0]
        try:
            with Image.open(p) as im:
                w, h = im.size
        except OSError:
            continue
        st = p.stat()
        g = groups.setdefault(topic, dict(topic=topic, label=label, kind=kind, figures=[], mtime=0.0))
        g["mtime"] = max(g["mtime"], st.st_mtime)
        reports = list(OrderedDict.fromkeys(r["report"] for r in rs))
        g["figures"].append(dict(
            id=rel, name=p.name, path=str(rp), url=common.media_url(rp),
            thumb=f"/api/figures/thumb?id={urllib.parse.quote(rel)}&v={int(st.st_mtime)}",
            w=w, h=h, topic=topic, topic_label=label, kind=kind,
            caption=first["alt"] if first else _fallback_caption(p, kind, run),
            caption_from="alt text" if first else "file name",
            reports=reports, refs=[{k: r[k] for k in ("report", "tab", "md")} for r in rs]))
    for g in groups.values():  # a figures-only directory: name the report(s) that embed its figures
        if g["kind"] == "figure" and g["label"] == g["topic"].split("/", 1)[1]:
            used = list(OrderedDict.fromkeys(r for f in g["figures"] for r in f["reports"]))
            g["label"] = f"{g['label']} · in {', '.join(used)}" if used else f"{g['label']} · not in a report"
            for f in g["figures"]:
                f["topic_label"] = g["label"]
    out = sorted(groups.values(), key=lambda g: -g["mtime"])
    for g in out:
        g["figures"].sort(key=lambda f: _nat(Path(f["name"])))
    value = dict(groups=out, count=sum(len(g["figures"]) for g in out))
    with _cat_lock:
        _cat_cache.update(key=key, value=value)
    return value


def find(fid: str) -> dict | None:
    for g in catalog()["groups"]:
        for f in g["figures"]:
            if f["id"] == fid:
                return f
    return None


# ── images ────────────────────────────────────────────────────────────────────
_img_lock = threading.Lock()
_img_cache: OrderedDict = OrderedDict()


def load(path: str | Path) -> Image.Image:
    """RGB image, alpha composited onto white; a small LRU cache, because previews re-render the same figure often."""
    p = Path(path)
    key = (str(p), p.stat().st_mtime)
    with _img_lock:
        if key in _img_cache:
            _img_cache.move_to_end(key)
            return _img_cache[key]
    im = Image.open(p)
    im.load()
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    else:
        im = im.convert("RGB")
    with _img_lock:
        _img_cache[key] = im
        while len(_img_cache) > 12:
            _img_cache.popitem(last=False)
    return im


def thumb(fig: dict, width: int = 420) -> Path:
    p = Path(fig["path"])
    h = hashlib.sha1(f"{p}|{p.stat().st_mtime}|{width}".encode()).hexdigest()[:16]
    out = THUMBS / f"{h}.jpg"
    if not out.is_file():
        im = load(p)
        im = im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS)
        tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.jpg")  # concurrent requests: unique temp names
        im.save(tmp, quality=84, optimize=True)
        tmp.replace(out)
    return out


def border_color(im: Image.Image) -> tuple[int, int, int]:
    a = np.asarray(im)
    b = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(x) for x in np.median(b, axis=0))


def crop_norm(im: Image.Image, crop) -> Image.Image:
    """crop = {x0, y0, x1, y1} in 0..1 of the source image (as sent by the browser); None/{} keeps everything."""
    if not crop:
        return im
    try:
        x0, y0, x1, y1 = (float(crop[k]) for k in ("x0", "y0", "x1", "y1"))
    except (KeyError, TypeError, ValueError):
        return im
    x0, x1 = sorted((min(1, max(0, x0)), min(1, max(0, x1))))
    y0, y1 = sorted((min(1, max(0, y0)), min(1, max(0, y1))))
    if x1 - x0 < 0.02 or y1 - y0 < 0.02 or (x0 <= 0 and y0 <= 0 and x1 >= 1 and y1 >= 1):
        return im
    W, H = im.size
    return im.crop((round(x0 * W), round(y0 * H), round(x1 * W), round(y1 * H)))


def trim(im: Image.Image, tol: int = 10, margin: float = 0.012) -> Image.Image:
    """Cut the uniform border (matplotlib's white margin) down to a thin even margin."""
    a = np.asarray(im).astype(np.int16)
    bg = np.array(border_color(im), dtype=np.int16)
    ink = np.abs(a - bg).max(axis=2) > tol
    rows, cols = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    if not len(rows) or not len(cols):
        return im
    m = round(margin * max(im.size))
    box = (max(0, cols[0] - m), max(0, rows[0] - m), min(im.width, cols[-1] + 1 + m), min(im.height, rows[-1] + 1 + m))
    return im.crop(box)


def prepare(fig: dict, crop=None, do_trim: bool = True) -> Image.Image:
    im = crop_norm(load(fig["path"]), crop)
    return trim(im) if do_trim else im


# ── composition ───────────────────────────────────────────────────────────────
def _rounded_mask(size: tuple[int, int], r: int, ss: int = 4) -> Image.Image:
    """Anti-aliased rounded-rectangle mask (drawn at ss× and downsampled)."""
    w, h = size
    m = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), radius=r * ss, fill=255)
    return m.resize((w, h), Image.LANCZOS)


def card(im: Image.Image, W: int, theme: str = "dark", pad: str = "normal", box_ratio: float | None = None) -> Image.Image:
    """The figure on a rounded card (filled with the figure's own background, usually white) with padding and a soft
    shadow, over the theme background. Output width W. box_ratio (h/w of the figure area) fixes the card's shape, so a
    carousel gets identical cards; the figure is centred in it."""
    c = THEMES.get(theme, THEMES["dark"])
    bg = hex_rgb(c["bg"])
    fill = border_color(im)
    mx = round(W * 0.03)                    # side margin around the card
    mt, mb = round(W * 0.016), round(W * 0.04)  # top / bottom margin (the shadow falls downward)
    cw = W - 2 * mx
    p = round(cw * PAD_FRAC.get(pad, PAD_FRAC["normal"]))
    fw = cw - 2 * p
    ratio = box_ratio if box_ratio else im.height / im.width
    fh = max(2, round(fw * ratio))
    ch = fh + 2 * p
    H = mt + ch + mb
    r = max(4, round(W * 0.022))
    out = Image.new("RGB", (W, H), bg)
    # soft shadow: a blurred dark rounded rect, offset down
    dark = theme != "light"
    sh = Image.new("L", (W, H), 0)
    off = round(W * 0.008)
    ImageDraw.Draw(sh).rounded_rectangle((mx, mt + off, mx + cw, mt + off + ch), radius=r,
                                         fill=150 if dark else 70)
    sh = sh.filter(ImageFilter.GaussianBlur(max(2, W * 0.012)))
    out = Image.composite(Image.new("RGB", (W, H), (0, 0, 0)), out, sh)
    # the card
    body = Image.new("RGB", (cw, ch), fill)
    s = min(fw / im.width, fh / im.height)
    iw, ih = max(1, round(im.width * s)), max(1, round(im.height * s))
    body.paste(im.resize((iw, ih), Image.LANCZOS), (p + (fw - iw) // 2, p + (fh - ih) // 2))
    out.paste(body, (mx, mt), _rounded_mask((cw, ch), r))
    if not dark:  # a hairline so a white card reads on a white page
        ImageDraw.Draw(out).rounded_rectangle((mx, mt, mx + cw - 1, mt + ch - 1), radius=r, outline=(225, 228, 233))
    return out


def letterbox(im: Image.Image, W: int, box_ratio: float) -> Image.Image:
    """Plain mode for a carousel: the figure centred in a fixed W × W·box_ratio panel of its own background colour."""
    H = max(2, round(W * box_ratio))
    out = Image.new("RGB", (W, H), border_color(im))
    s = min(W / im.width, H / im.height)
    iw, ih = max(1, round(im.width * s)), max(1, round(im.height * s))
    out.paste(im.resize((iw, ih), Image.LANCZOS), ((W - iw) // 2, (H - ih) // 2))
    return out


def content(im: Image.Image, W: int, theme: str, use_card: bool, pad: str, box_ratio: float | None = None) -> Image.Image:
    if use_card:
        return card(im, W, theme, pad, box_ratio)
    if box_ratio:
        return letterbox(im, W, box_ratio)
    return im


def make_decor(d: dict | None, width: int) -> Decor:
    dec = Decor.from_json(d or {})
    dec.width = max(240, min(2160, int(width)))
    dec.pad = 0
    dec.badge = ""
    return dec


def _footer_y(dec: Decor, L: dict) -> int | None:
    """Baseline row of the footer line, replicating Decor.apply (None if the export has no caption and no footer)."""
    if not (L["cl"] or L["foot"]):
        return None
    y = L["cy"] + L["sh"] + int(dec.pad * L["u"]) + int(14 * L["u"])
    y += len(L["cl"]) * L["lh"][1]
    if L["foot"] and L["cl"]:
        y += int(10 * L["u"])
    return y


def draw_counter(img: Image.Image, dec: Decor, cw: int, ch: int, i: int, n: int) -> None:
    """'i/N' at the right end of the footer row (or as a pill on the content when there is no footer row)."""
    L = dec._layout(cw, ch)
    c = dec.colors()
    text = f"{i}/{n}"
    y = _footer_y(dec, L)
    if y is None:
        common.draw_badge(img, text, "accent", theme=dec.theme,
                          box=(L["cx"], L["cy"], L["cx"] + L["sw"], L["cy"] + L["sh"]), corner="br", scale=L["u"])
        return
    f = font(20 * L["u"], bold=True)
    d = ImageDraw.Draw(img)
    x = L["W"] - L["m"]
    d.text((x, y), text, font=f, fill=hex_rgb(c["accent"]), anchor="ra")


def pad_caption_lines(captions: list[str], dec: Decor) -> list[str]:
    """Give every caption the same number of wrapped lines (blank lines appended), so every slide has the same layout."""
    f = font(24 * dec.width / 960)
    m = int(round(28 * dec.width / 960))
    inner = dec.width - 2 * m
    counts = [len(wrap(c, f, inner)) if c else 0 for c in captions]
    top = max(counts) if counts else 0
    out = []
    for c, k in zip(captions, counts):
        if top == 0:
            out.append("")
        elif not c:
            out.append("\n" * (top - 1) + " ")
        else:
            out.append(c + "\n" * (top - k))
    return out


def render_single(fig: dict, p: dict, width: int | None = None) -> Image.Image:
    """One reframed figure. p: {crop, decor, card, pad, trim}."""
    dec = make_decor(p.get("decor"), width or (p.get("decor") or {}).get("width") or 1080)
    im = prepare(fig, p.get("crop"), p.get("trim", True))
    body = content(im, dec.width, dec.theme, bool(p.get("card", True)), p.get("pad", "normal"))
    return dec.apply(body)


def carousel_slides(figs: list[dict], p: dict, width: int | None = None) -> list[Image.Image]:
    """Identical framing for every slide: one content-box shape (the tallest figure's), one caption line count, one
    output size. p: {crops: {id: crop}, captions: {id: text}, decor, card, pad, trim, numbers}."""
    dec0 = make_decor(p.get("decor"), width or (p.get("decor") or {}).get("width") or 1080)
    crops, caps = p.get("crops") or {}, p.get("captions") or {}
    ims = [prepare(f, crops.get(f["id"]), p.get("trim", True)) for f in figs]
    ratio = max(im.height / im.width for im in ims)
    shared_cap = (p.get("decor") or {}).get("caption", "")
    captions = [caps.get(f["id"], shared_cap) if p.get("per_slide_captions", True) else shared_cap for f in figs]
    captions = pad_caption_lines(captions, dec0)
    use_card = bool(p.get("card", True))
    out = []
    for i, (im, cap) in enumerate(zip(ims, captions)):
        dec = make_decor({**(p.get("decor") or {}), "caption": cap}, dec0.width)
        body = content(im, dec.width, dec.theme, use_card, p.get("pad", "normal"), box_ratio=ratio)
        img = dec.apply(body)
        if p.get("numbers", True) and len(figs) > 1:
            draw_counter(img, dec, body.width, body.height, i + 1, len(figs))
        out.append(img)
    sizes = {im.size for im in out}
    if len(sizes) > 1:  # belt and braces: pad to one size
        W = max(s[0] for s in sizes)
        H = max(s[1] for s in sizes)
        bg = hex_rgb(dec0.colors()["bg"])
        fixed = []
        for im in out:
            g = Image.new("RGB", (W, H), bg)
            g.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
            fixed.append(g)
        out = fixed
    return out


def slideshow_frames(slides: list[Image.Image], seconds: float, fade: bool) -> tuple[list[Image.Image], float]:
    """Frames and fps for a slideshow with `seconds` per slide (and a short crossfade if fade). Repeated frames are the
    same object; the GIF writer merges identical frames, and H.264 compresses them to almost nothing."""
    seconds = max(0.5, min(20.0, float(seconds)))
    if not fade:
        fps = 1.0 if abs(seconds - round(seconds)) < 1e-6 else 2.0
        hold = max(1, round(seconds * fps))
        frames = [s for s in slides for _ in range(hold)]
        return frames, fps
    fps, nfade = 6.0, 3
    hold = max(1, round(seconds * fps) - nfade)
    frames = []
    for i, s in enumerate(slides):
        frames += [s] * hold
        nxt = slides[(i + 1) % len(slides)]
        for k in range(1, nfade + 1):
            frames.append(Image.blend(s, nxt, k / (nfade + 1)))
    return frames, fps


def gif_local_palettes(rec: dict, frames: list[Image.Image], fps: float) -> dict:
    """Re-encode an exported GIF in place with one adaptive palette per frame, and update its sidecar.

    common.write_gif builds one global palette from half-size samples. Across slides of different figures that turns
    thin coloured chart lines muddy (a green line came out near-black). Pillow merges identical consecutive frames, so a
    slideshow stays one frame per slide (plus the crossfade frames). Proposed as a core write_gif option."""
    path = Path(rec["file"])
    dur = max(20, int(round(100 / fps)) * 10)
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp.gif")
    frames[0].save(tmp, save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=False)
    tmp.replace(path)
    rec["bytes"] = path.stat().st_size
    rec["meta"] = {**(rec.get("meta") or {}), "gif_palette": "per frame"}
    Path(str(path) + ".json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


# ── preview files ─────────────────────────────────────────────────────────────
def preview_path(params: dict) -> Path:
    h = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return PREVIEWS / f"{h}.png"


def save_preview(img: Image.Image, path: Path) -> None:
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp.png")  # two identical requests may race
    img.save(tmp, compress_level=1)
    tmp.replace(path)
    _prune()


_last_prune = [0.0]


def _prune(keep: int = 300) -> None:
    if time.time() - _last_prune[0] < 30:
        return
    _last_prune[0] = time.time()
    files = []
    for p in PREVIEWS.glob("*.png"):
        try:
            files.append((p.stat().st_mtime, p))
        except OSError:  # renamed or pruned meanwhile
            pass
    for _, p in sorted(files, reverse=True)[keep:]:
        p.unlink(missing_ok=True)
