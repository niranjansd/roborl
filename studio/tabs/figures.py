"""Figures: reframe the report figures (and the eval contact sheets) for social media.

    GET  /api/figures/catalog              every figure, grouped by topic, with its report(s) and caption (alt text)
    GET  /api/figures/thumb?id=<rel>       a cached JPEG thumbnail (id = path relative to ~/data/learnrl)
    POST /api/figures/preview              a downscaled PNG of the current settings, rendered synchronously:
         {"mode": "single", "id", "crop", "decor", "card", "pad", "trim"}            -> {url, w, h, out_w, out_h}
         {"mode": "carousel", "ids", "crops", "captions", "decor", "card", "pad", "trim", "numbers"}
                                                                                     -> {slides: [{url, w, h}], ...}
    POST /api/figures/export               same body as a single preview -> job -> one PNG export
    POST /api/figures/carousel             carousel body + {"slideshow": {"gif": bool, "mp4": bool, "seconds": 3,
                                           "fade": bool}} -> job -> numbered PNGs (1/N … N/N) and optional GIF / MP4

crop = {"x0", "y0", "x1", "y1"} in 0..1 of the source image. card = the figure on a rounded white card with a soft
shadow over the theme background; pad = "tight" | "normal" | "roomy"; trim = cut the figure's white margin first.
"""
from __future__ import annotations

from PIL import Image

from studio import common
from studio import figures_render as fr
from studio.common import JOBS, FileResponse, HTTPError, Request

TAB = {"id": "figures", "title": "Figures", "order": 40,
       "blurb": "Reframe report figures for social: crop, card mode, carousels"}

MAX_SLIDES = 20


def _fig(fid) -> dict:
    f = fr.find(str(fid or ""))
    if f is None:
        raise HTTPError(404, f"no figure {fid!r}")
    return f


def _figs(ids) -> list[dict]:
    if not isinstance(ids, list) or not ids:
        raise HTTPError(400, "ids: a non-empty list of figure ids")
    if len(ids) > MAX_SLIDES:
        raise HTTPError(400, f"at most {MAX_SLIDES} slides")
    return [_fig(i) for i in ids]


def _params(b: dict) -> dict:
    keys = ("crop", "crops", "captions", "decor", "card", "pad", "trim", "numbers", "per_slide_captions")
    p = {k: b[k] for k in keys if k in b}
    p.setdefault("card", True)
    p.setdefault("trim", True)
    p.setdefault("pad", "normal")
    if p["pad"] not in fr.PAD_FRAC:
        p["pad"] = "normal"
    return p


def catalog(req: Request):
    return fr.catalog()


def thumb(req: Request):
    return FileResponse(fr.thumb(_fig(req.q("id"))), "image/jpeg")


def preview(req: Request):
    b = req.body
    mode = b.get("mode", "single")
    p = _params(b)
    final_w = int((p.get("decor") or {}).get("width") or 1080)
    if mode == "carousel":
        figs = _figs(b.get("ids"))
        width = max(200, min(2160, int(b.get("width") or 340)))  # up to export size: the zoom viewer asks for it
        key = dict(kind="carousel", ids=[f["id"] for f in figs], p=p, width=width, s=common.settings(),
                   v=[f["thumb"] for f in figs])
        base = fr.preview_path(key)
        paths = [base.with_name(f"{base.stem}_{i}.png") for i in range(len(figs))]
        if not all(x.is_file() for x in paths):
            for img, path in zip(fr.carousel_slides(figs, p, width), paths):
                fr.save_preview(img, path)
        slides = []
        for path in paths:
            with Image.open(path) as im:
                w, h = im.size
            slides.append(dict(url=common.media_url(path) + f"&v={path.stem}", w=w, h=h))
        s = slides[0]
        return dict(slides=slides, out_w=final_w, out_h=_out_h(p, s["w"], s["h"], final_w))
    fig = _fig(b.get("id"))
    width = max(200, min(2160, int(b.get("width") or 560)))  # up to export size: the zoom viewer asks for it
    key = dict(kind="single", id=fig["id"], p=p, width=width, s=common.settings(), v=fig["thumb"])
    path = fr.preview_path(key)
    if not path.is_file():
        fr.save_preview(fr.render_single(fig, p, width), path)
    with Image.open(path) as im:
        w, h = im.size
    return dict(url=common.media_url(path) + f"&v={path.stem}", w=w, h=h, out_w=final_w,
                out_h=_out_h(p, w, h, final_w))


def _out_h(p: dict, w: int, h: int, final_w: int) -> int:
    """Export height: exact for a fixed aspect (as Decor computes it), scaled from the preview for native."""
    ratio = common.ASPECTS.get((p.get("decor") or {}).get("aspect"))
    if ratio:
        H = int(round(final_w / ratio))
        return H + (H % 2)
    return round(h * final_w / w)


def _slug(fig: dict, p: dict, extra: str = "") -> str:
    d = p.get("decor") or {}
    bits = [fig["name"].rsplit(".", 1)[0].removeprefix("fig_"), "card" if p.get("card") else "plain",
            str(d.get("aspect", "native")).replace(":", "x"), extra]
    return "-".join(b for b in bits if b)


def _export_single(progress, fig: dict, p: dict) -> dict:
    progress(0.2, "rendering")
    img = fr.render_single(fig, p)
    progress(0.8, f"saving {img.width}×{img.height} PNG")
    d = p.get("decor") or {}
    return common.save_export(img, "png", _slug(fig, p), meta=dict(
        tab="figures", source=fig["path"], caption=d.get("caption", ""), title=d.get("title", ""), params=p))


def export(req: Request):
    fig = _fig(req.body.get("id"))
    p = _params(req.body)
    return {"job": JOBS.submit(_export_single, fig, p, title=f"Figure: {fig['name']}")}


def _export_carousel(progress, figs: list[dict], p: dict, show: dict) -> dict:
    n = len(figs)
    progress(0.05, f"rendering {n} slides")
    slides = fr.carousel_slides(figs, p)
    d = p.get("decor") or {}
    caps = p.get("captions") or {}
    recs = []
    base = f"carousel-{n}"
    if show.get("png", True):
        for i, (fig, img) in enumerate(zip(figs, slides)):
            progress(0.1 + 0.5 * i / n, f"saving slide {i + 1}/{n}")
            recs.append(common.save_export(img, "png", f"{base}-{i + 1:02d}of{n:02d}-{_slug(fig, p)}", meta=dict(
                tab="figures", source=fig["path"], caption=caps.get(fig["id"], d.get("caption", "")),
                title=d.get("title", ""), slide=i + 1, of=n, params=p)))
    want_gif, want_mp4 = bool(show.get("gif")), bool(show.get("mp4"))
    if want_gif or want_mp4:
        secs = float(show.get("seconds") or 3)
        fade = bool(show.get("fade"))
        meta = dict(tab="figures", source=[f["path"] for f in figs], caption=d.get("title", ""),
                    slideshow=dict(seconds=secs, fade=fade), params=p)
        if want_mp4:
            progress(0.65, "encoding MP4 slideshow")
            frames, fps = fr.slideshow_frames(slides, secs, fade)
            if not fade:  # H.264 players dislike 1 fps; repeat frames to 4 fps
                k = max(1, round(4 / fps))
                frames, fps = [f for f in frames for _ in range(k)], fps * k
            recs.append(common.save_export(frames, "mp4", f"{base}-slideshow", meta, fps=fps, crf=18))
        if want_gif:
            progress(0.8, "encoding GIF slideshow")
            frames, fps = fr.slideshow_frames(slides, secs, fade)
            # unrelated figures: one palette per frame, or a shared palette crushes thin coloured chart lines
            recs.append(common.save_export(frames, "gif", f"{base}-slideshow", meta, fps=fps, colors=256, dither=False,
                                           palette="frame"))
    return {"exports": recs}


def carousel(req: Request):
    figs = _figs(req.body.get("ids"))
    p = _params(req.body)
    show = req.body.get("slideshow") or {}
    show = {**show, "png": req.body.get("png", True)}
    return {"job": JOBS.submit(_export_carousel, figs, p, show, title=f"Carousel: {len(figs)} figures")}


ROUTES = {
    ("GET", "catalog"): catalog,
    ("GET", "thumb"): thumb,
    ("POST", "preview"): preview,
    ("POST", "export"): export,
    ("POST", "carousel"): carousel,
}
