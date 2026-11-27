"""Model & loss: a gallery of explainer graphics for what was built. Architecture of the nano VLA (still and animated),
pi0.5 vs nano to scale, loss-function cards, an animated flow-matching toy, and animated training curves.

Each visual is a module studio/diagrams_<name>.py drawing with matplotlib Agg at the exact output pixel size (so text
stays crisp); the shared look is studio/diagrams_style.py. The content is sized so that the common Decor frame
(title bar, caption, footer, aspect) needs no resampling.

Every visual also renders as SVG (diagrams_style.output / frame_svg): the same matplotlib figure saved with text as
glyph outlines, inside the same Decor framing, so it stays sharp at any zoom and loads in an <img> without fonts.

Routes (/api/diagrams/...):
  GET  catalog                       the visuals, their own params, allowed aspects, default title and caption
  GET  preview?vis=&params=&decor=&frame=&format=&scale=
                                     a decorated image (params / decor are JSON); frame in [0, 1] previews an
                                     animation frame instead of the still; format "png" (default) or "svg"; scale 1-3
                                     renders a PNG at that multiple of the framing width (the layout scales with the
                                     width, so it is the same picture, sharper; capped at MAX_PX wide). Cached under
                                     WORK/diagrams. SVG ignores scale.
  POST export {vis, params, decor, formats: ["png", "svg", "gif", "mp4"], frame, png_scale, fps, gif_width, max_mb}
                                     a background job -> {"exports": [records]}. png / svg are one still: the final
                                     still, or for an animated visual the frame at `frame` in [0, 1] if given.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
import uuid

from studio import common
from studio import diagrams_arch, diagrams_curves, diagrams_flow, diagrams_loss, diagrams_scale
from studio import diagrams_style as S
from studio.common import EXPORTS, JOBS, WORK, Decor, FileResponse, HTTPError, Request

TAB = {"id": "diagrams", "title": "Model & loss", "order": 30,
       "blurb": "Architecture, scale, loss cards, flow-matching toy, training curves"}

CACHE = WORK / "diagrams"
CACHE.mkdir(parents=True, exist_ok=True)
MAX_PX = 4320  # widest scaled PNG (preview or export): 3x a 1440 px frame

TALL = [["native", "native"], ["4:5", "4:5"], ["9:16", "9:16"]]
SQ = [["native", "native"], ["1:1", "1:1"], ["4:5", "4:5"]]
ALL = [["native", "native"], ["1:1", "1:1"], ["4:5", "4:5"], ["16:9", "16:9"]]

VISUALS = {
    "arch": dict(
        title="Nano VLA architecture", blurb="Frozen vs trained parts, every shape from the code and checkpoint",
        animated=False, aspects=TALL, aspect="native", native=1080 / 1290, module=diagrams_arch,
        decor=dict(title="Our nano VLA: a frozen SmolVLM2 and a trained action expert",
                   caption="Behaviour cloning on RoboEval demos: 17% success at 1M samples, 39% at 3M."),
        sources=["roborl/vla/model.py", "roborl/vla/common.py", "roborl/vla/train.py", "roborl/vla/play.py",
                 "vla_ckpt/nano_bc1/ckpt_003000k/config.json", "vla_eval/nano_bc1_3M (LiftPot seed 100002)"]),
    "arch_anim": dict(
        title="Nano VLA in motion", blurb="Cameras + words → frozen VLM → 10 Euler steps → 8 actions, replan",
        animated=True, aspects=TALL, aspect="native", native=1080 / 1290, module=diagrams_arch, fps=15,
        params=[dict(key="calls", label="Policy calls", options=[[2, "2"], [3, "3"], [4, "4"]], default=3)],
        decor=dict(title="One policy call of our nano VLA, then the next",
                   caption="The frozen VLM reads 3 cameras and the instruction once; the expert runs 10 Euler steps "
                           "from noise to a 30-step chunk; 8 steps run at 20 Hz, then it replans."),
        sources=["roborl/vla/model.py", "roborl/vla/play.py", "RoboEvalSolution scripts/rollout.py",
                 "vla_eval/nano_bc1_3M (LiftPot seed 100002)"]),
    "scale": dict(
        title="π0.5 vs nano, to scale", blurb="Parameter bars by component, ratios, what differs",
        animated=False, aspects=SQ, aspect="native", native=1080 / 1110, module=diagrams_scale,
        decor=dict(title="π0.5 vs our nano VLA, to scale",
                   caption="Same recipe shape: a VLM prefix and a flow-matching action expert that outputs 30-step "
                           "chunks. Ours is 9.4× smaller, and only its expert trains."),
        sources=["reports/smallvla/params.csv", "reports/roboeval/tabs/t2_model.md", "t5_inference.md",
                 "t10_small_model.md", "nano_bc1 config.json"]),
    "loss": dict(
        title="Loss-function cards", blurb="The equations as the code and notes write them, in supervised terms",
        animated=False, aspects=SQ, aspect="native", native=1.0, module=diagrams_loss,
        params=[dict(key="card", label="Card", options=[[k, diagrams_loss.NAMES[k]] for k in diagrams_loss.ORDER],
                     default="flow")],
        decor=dict(title="", caption=""),
        sources=["roborl/vla/model.py", "roborl/vla/train.py", "reports/roboeval/tabs/t2,t3,t5",
                 "reports/rlprimer/tabs/p3,p4,p5"]),
    "flow": dict(
        title="Flow-matching toy", blurb="Two ways around an obstacle: MSE averages them, flow matching keeps both",
        animated=True, aspects=ALL, aspect="native", native=1080 / 1100, module=diagrams_flow, fps=20,
        decor=dict(title="Why our policy uses flow matching, not MSE regression",
                   caption="MSE regression predicts the mean of the demos, a path no demo took. Flow matching "
                           "learns the whole distribution and each sample commits to one way around."),
        sources=["computed in numpy (exact Gaussian-mixture velocity)", "convention: roborl/vla/model.py"]),
    "curves": dict(
        title="Training curves", blurb="Held-out loss rises after 1.5M while the sampled error keeps falling",
        animated=True, aspects=ALL, aspect="native", native=1080 / 1100, module=diagrams_curves, fps=20,
        decor=dict(title="Don't early-stop a flow policy on its flow loss",
                   caption="Nano VLA, behaviour cloning: the held-out loss bottoms at 1.5M samples and rises, while "
                           "the error of sampled actions keeps falling and success climbs."),
        sources=["reports/vlapilot/metrics_nano_bc1.jsonl", "reports/vlapilot/explainer.md §2"]),
}
ORDER = ["arch", "arch_anim", "scale", "loss", "flow", "curves"]


def _spec(vis: str) -> dict:
    if vis not in VISUALS:
        raise HTTPError(400, f"unknown visual {vis!r}; one of {', '.join(ORDER)}")
    return VISUALS[vis]


def _params(spec: dict, raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for p in spec.get("params", []):
        allowed = [o[0] for o in p["options"]]
        v = raw.get(p["key"], p["default"])
        if v not in allowed:
            try:
                v = type(p["default"])(v)
            except (TypeError, ValueError):
                v = p["default"]
        out[p["key"]] = v if v in allowed else p["default"]
    return out


def _decor(spec: dict, raw) -> Decor:
    raw = dict(raw) if isinstance(raw, dict) else {}
    if raw.get("aspect") not in [a[0] for a in spec["aspects"]]:
        raw["aspect"] = spec["aspect"]
    raw.setdefault("width", 1080)
    return Decor.from_json(raw)


def _json_arg(req: Request, key: str):
    v = req.query.get(key, req.body.get(key))
    if isinstance(v, str):
        try:
            return json.loads(v) if v.strip() else {}
        except ValueError:
            raise HTTPError(400, f"{key} must be JSON")
    return v or {}


# ── rendering ─────────────────────────────────────────────────────────────────
def _states(vis: str, params: dict, fps: int) -> list:
    if vis == "arch_anim":
        return diagrams_arch.timeline(calls=int(params.get("calls", 3)), fps=fps)
    if vis == "flow":
        return diagrams_flow.frame_times(fps)
    if vis == "curves":
        return diagrams_curves.frame_times(fps)
    raise HTTPError(400, f"{vis} is not animated")


def _frame_at(vis: str, params: dict, s: float):
    """The animation state at progress s in [0, 1] (for previews)."""
    states = _states(vis, params, VISUALS[vis].get("fps", 20))
    return states[min(len(states) - 1, max(0, int(round(s * (len(states) - 1)))))]


def scaled(decor: Decor, scale: float) -> Decor:
    """The same framing at `scale` x the width (every visual and the Decor layout scale with the width)."""
    scale = max(1.0, min(3.0, float(scale or 1)))
    w = min(MAX_PX, max(decor.width, int(round(decor.width * scale / 2)) * 2))
    return dataclasses.replace(decor, width=w) if w != decor.width else decor


def render(vis: str, params: dict, decor: Decor, state=None, fmt: str = "png"):
    """One decorated image: the still (state None) or an animation frame. fmt "png" -> PIL image, "svg" -> the
    SVG document (str) of the same picture."""
    spec = _spec(vis)
    cw, ch = S.content_size(decor, spec["native"])
    mod = spec["module"]
    with S.output(fmt):
        if state is None and vis != "arch_anim":
            content = mod.render_still(decor.theme, cw, ch, params)
        else:
            if state is None:
                state = _frame_at(vis, params, 0.55)
            content = mod.render_frame(decor.theme, cw, ch, state)
    if fmt == "svg":
        return S.frame_svg(decor, content)
    return decor.apply(content)


def catalog(req: Request):
    out = []
    for k in ORDER:
        v = VISUALS[k]
        out.append(dict(id=k, title=v["title"], blurb=v["blurb"], animated=v["animated"], aspects=v["aspects"],
                        aspect=v["aspect"], params=v.get("params", []), decor=v["decor"], sources=v["sources"],
                        fps=v.get("fps")))
    return {"visuals": out, "width": 1080}


def _prune_cache(keep: int = 300):
    files = sorted([*CACHE.glob("*.png"), *CACHE.glob("*.svg")], key=lambda p: p.stat().st_mtime)
    for p in files[:-keep]:
        p.unlink(missing_ok=True)


def _frame_arg(spec: dict, frame) -> float | None:
    """frame in [0, 1] for an animated visual, else None (the still)."""
    if frame in (None, "", "still", "null") or not spec["animated"]:
        return None
    try:
        return max(0.0, min(1.0, float(frame)))
    except (TypeError, ValueError):
        raise HTTPError(400, f"bad frame {frame!r}: a number in [0, 1] or empty")


def preview(req: Request):
    vis = req.q("vis", "arch")
    spec = _spec(vis)
    params = _params(spec, _json_arg(req, "params"))
    decor = _decor(spec, _json_arg(req, "decor"))
    s = _frame_arg(spec, req.query.get("frame", req.body.get("frame")))
    fmt = req.q("format", "png")
    if fmt not in ("png", "svg"):
        raise HTTPError(400, f"format must be png or svg, not {fmt!r}")
    if fmt == "png":
        decor = scaled(decor, req.q("scale", 1, float))
    settings = common.settings()
    key = json.dumps([vis, params, decor.__dict__, s, settings, _code_version(), fmt], sort_keys=True, default=str)
    path = CACHE / (hashlib.sha1(key.encode()).hexdigest()[:20] + "." + fmt)
    if not path.exists():
        state = _frame_at(vis, params, s) if s is not None else None
        out = render(vis, params, decor, state, fmt)
        tmp = path.with_suffix(".tmp." + fmt)
        if fmt == "svg":
            tmp.write_text(out, encoding="utf-8")
        else:
            out.save(tmp, optimize=False)
        tmp.replace(path)
        _prune_cache()
    else:
        path.touch()
    return FileResponse(path, "image/svg+xml" if fmt == "svg" else "image/png")


def _module_stamp() -> float:
    """Newest mtime of the diagram modules when THIS process imported them: cached previews are keyed on the code
    that drew them (a restart after editing a diagrams_*.py gives fresh renders)."""
    from pathlib import Path
    import studio
    return max(p.stat().st_mtime for p in Path(studio.__file__).parent.glob("diagrams_*.py"))


_STAMP = _module_stamp()


def _code_version() -> float:
    return _STAMP


def _slug(vis: str, params: dict, frame: float | None = None) -> str:
    return ("diagram-" + vis + ("-" + str(params["card"]) if "card" in params else "")
            + (f"-f{round(frame * 100):02d}" if frame is not None else ""))


def save_svg(svg: str, slug: str, meta: dict, w: int, h: int) -> dict:
    """common.save_export for an SVG document (it knows gif / mp4 / png): the file in EXPORTS plus a <name>.json
    sidecar of the same shape, so the Library lists it (kind "svg")."""
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:4]}_{common.slugify(slug)}.svg"
    path = EXPORTS / name
    tmp = EXPORTS / f".{name}.tmp"
    tmp.write_text(svg, encoding="utf-8")
    tmp.replace(path)
    rec = dict(id=name, kind="svg", file=str(path), url=f"/exports/{name}", bytes=path.stat().st_size,
               created=time.strftime("%Y-%m-%d %H:%M:%S"), duration_s=None, meta=meta, w=int(w), h=int(h), frames=1,
               fps=None)
    (EXPORTS / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def _export_job(progress, vis: str, params: dict, decor_json: dict, formats: list, fps: int, gif_width: int,
                max_mb: float, frame: float | None = None, png_scale: float = 1):
    spec = _spec(vis)
    decor = _decor(spec, decor_json)
    meta = dict(tab="diagrams", source=vis, params=params, caption=decor.caption, title=decor.title,
                sources=spec["sources"])
    recs = []
    anim_formats = [f for f in formats if f in ("gif", "mp4")]
    still = _frame_at(vis, params, frame) if frame is not None else None
    smeta = dict(meta, frame=frame) if frame is not None else meta
    slug = _slug(vis, params, frame)
    if "png" in formats:
        d = scaled(decor, png_scale)
        progress(0.02, f"rendering PNG at {d.width} px")
        img = render(vis, params, d, still)
        recs.append(common.save_export(img, "png", slug, dict(smeta, scale=round(d.width / decor.width, 3))))
    if "svg" in formats:
        progress(0.04, "rendering SVG")
        svg = render(vis, params, decor, still, "svg")
        w, h = decor.size_for(*S.content_size(decor, spec["native"]))
        recs.append(save_svg(svg, slug, smeta, w, h))
    if anim_formats:
        if not spec["animated"]:
            raise ValueError(f"{vis} has no animation; export PNG")
        states = _states(vis, params, fps)
        cache, frames = {}, []
        t0 = time.time()
        for i, st in enumerate(states):
            k = json.dumps(st, sort_keys=True, default=str)
            if k not in cache:
                cache[k] = render(vis, params, decor, st)
            frames.append(cache[k])
            if i % 5 == 0:
                progress(0.05 + 0.6 * i / len(states), f"frame {i + 1}/{len(states)} "
                                                      f"({len(cache)} unique, {time.time() - t0:.0f}s)")
        m = dict(meta, fps=fps, frames=len(frames))
        if "mp4" in anim_formats:
            progress(0.68, "encoding MP4")
            recs.append(common.save_export(frames, "mp4", _slug(vis, params), m, fps=fps))
        if "gif" in anim_formats:
            progress(0.75, "encoding GIF")
            gw = int(gif_width or frames[0].width)
            if gw < frames[0].width:
                from PIL import Image
                h = int(round(frames[0].height * gw / frames[0].width)) // 2 * 2
                small = {}
                gframes = []
                for f in frames:
                    if id(f) not in small:
                        small[id(f)] = f.resize((gw, h), Image.LANCZOS)
                    gframes.append(small[id(f)])
            else:
                gframes = frames
            recs.append(common.save_gif_fit(gframes, fps, _slug(vis, params), m, max_mb=max_mb or None,
                                            colors=256, dither=False, progress=progress))
    return {"exports": recs}


def export(req: Request):
    vis = req.q("vis", "arch")
    spec = _spec(vis)
    params = _params(spec, _json_arg(req, "params"))
    decor_json = _json_arg(req, "decor")
    formats = req.body.get("formats") or ["png"]
    formats = [f for f in formats if f in ("png", "svg", "gif", "mp4")] or ["png"]
    fps = int(req.body.get("fps") or spec.get("fps") or 20)
    fps = max(6, min(30, fps))
    gif_width = int(req.body.get("gif_width") or 0)
    max_mb = float(req.body.get("max_mb") or 0)
    frame = _frame_arg(spec, req.body.get("frame"))
    png_scale = req.q("png_scale", 1, float)
    title = f"{spec['title']}: {', '.join(f.upper() for f in formats)}"
    return {"job": JOBS.submit(_export_job, vis, params, decor_json, formats, fps, gif_width, max_mb, frame, png_scale,
                               title=title)}


ROUTES = {("GET", "catalog"): catalog, ("GET", "preview"): preview, ("POST", "preview"): preview,
          ("POST", "export"): export}
