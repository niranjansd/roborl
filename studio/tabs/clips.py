"""Clips: turn recorded simulator videos (eval runs, live play, headless snapshots) into postable GIF / MP4.

Routes (/api/clips/...):
    GET  catalog                     runs (with per-task success counts and contact sheets) and every source
    GET  poster?src=&frame=&w=&cams= cached JPEG thumbnail (default: last frame, first two cameras, no header)
    GET  proxy?src=                  H.264 MP4 for the player (eval: the file; play / headless: a cached transcode)
    POST plan      {spec}            output size, frame count, duration and warnings, without rendering
    POST preview   {spec}            job: fast low-res render into the scratch dir -> {"preview": {...}}
    POST render    {spec}            job: the full export into the library -> {"exports": [records]}

The spec is documented in studio/clips_render.py; sources in studio/clips_sources.py.
"""
from __future__ import annotations

from studio import clips_render as R
from studio import clips_sources as S
from studio.common import JOBS, FileResponse, HTTPError, Request

TAB = {"id": "clips", "title": "Clips", "order": 10,
       "blurb": "Cut eval / play videos into postable GIF and MP4: trim, cameras, compare runs, grids"}


def catalog(req: Request) -> dict:
    cat = S.catalog()
    return {"runs": cat["runs"], "sources": [s.public() for s in cat["sources"].values()],
            "tasks": list(S.TASK_ORDER), "cams": list(S.EVAL_CAMS)}


def poster(req: Request) -> FileResponse:
    src = S.get(req.q("src"))
    cams = [c for c in (req.q("cams", "") or "").split(",") if c]
    return FileResponse(R.poster(src, req.q("frame", None, int), req.q("w", 320, int), cams), "image/jpeg")


def proxy(req: Request) -> FileResponse:
    return FileResponse(S.proxy_file(S.get(req.q("src"))), "video/mp4")


def _spec(req: Request) -> dict:
    spec = req.body.get("spec", req.body)
    if not isinstance(spec, dict):
        raise HTTPError(400, "body must be a render spec (JSON object)")
    return spec


def plan(req: Request) -> dict:
    return R.make_plan(_spec(req)).summary()


def _title(spec: dict, what: str) -> str:
    p = R.make_plan(spec)  # validates before queueing: errors come back as HTTP 400, not as a failed job
    return f"Clips {what}: {R.slug_of(p)}"


def preview(req: Request) -> dict:
    spec = _spec(req)
    return {"job": JOBS.submit(R.preview_job, spec, title=_title(spec, "preview"))}


def render(req: Request) -> dict:
    spec = _spec(req)
    fmt = (spec.get("out") or {}).get("format", "gif")
    return {"job": JOBS.submit(R.export_job, spec, title=_title(spec, fmt.upper()))}


ROUTES = {("GET", "catalog"): catalog, ("GET", "poster"): poster, ("GET", "proxy"): proxy,
          ("POST", "plan"): plan, ("POST", "preview"): preview, ("POST", "render"): render}
