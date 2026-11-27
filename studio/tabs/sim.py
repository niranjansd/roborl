"""Sim renders: clean, high-resolution re-renders of recorded eval episodes (the nano VLA in RoboEval's bimanual
simulator), exported as GIF / MP4 through the studio's Decor framing.

The render itself runs in RoboEvalSolution's simulator venv (studio/sim_render.py, a subprocess under JOBS; this venv
has no MuJoCo): vla/play.py's bit-exact replay of the recorded env actions, software GL only (Mesa llvmpipe, CUDA
hidden, LP_NUM_THREADS=8). Finished renders are cached under WORK/sim/<key>/ by (run, task, episode, camera, size,
paths, trail, stride, look, render version), so re-exporting with other framing never re-renders.

Routes (/api/sim/...):
    GET  catalog              eval runs -> tasks -> episodes (seed, outcome, steps, the eval's own video), options
    GET  renders              cached renders, newest first
    GET  render?id=<key>      one cached render: meta + frame / thumb URLs
    POST render {run, task, episode, camera, size, paths, trail, stride, look, force?}
                              -> {"cached": render} or {"job": id} (result {"render": ...})
    POST stills {run, task, episode, camera, size, paths, trail, look}
                              -> job: 3 frames (start, first grasp, end) in a few seconds, not cached
    POST export {id, fmt: ["gif", "mp4"], fps, max_mb, colors, dither, decor, badge, hold_s, side, start, end}
                              -> job: {"exports": [records]}
    POST delete {id}          remove a cached render
    POST cancel {key}         stop a running render
"""
from __future__ import annotations

import collections
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw

from studio import common
from studio.common import DATA, JOBS, LEARNRL, WORK, Decor, HTTPError, draw_badge, font, hex_rgb, media_url

TAB = {"id": "sim", "title": "Sim renders", "order": 20,
       "blurb": "Cinematic high-res re-renders of recorded eval episodes (bit-exact replay)"}

EVAL_DIR = DATA / "vla_eval"
RES = LEARNRL / "RoboEvalSolution"
SIM_PY = RES / ".venv-sim" / "bin" / "python"
SCRIPT = Path(__file__).resolve().parents[1] / "sim_render.py"
SIMWORK = WORK / "sim"
STILLS = SIMWORK / "_stills"

CAMERAS = [("orbit", "Slow orbit"), ("front34", "Front 3/4"), ("side", "Side"), ("top", "Top-down"),
           ("close", "Close-up"), ("free", "Default free camera"), ("cam:head", "Scene camera: head"),
           ("cam:front", "Scene camera: front"), ("cam:external", "Scene camera: external"),
           ("cam:left_wrist", "Left wrist camera"), ("cam:right_wrist", "Right wrist camera")]
SIZES = ["640x480", "960x720", "1280x720", "1080x1080"]
LOOKS = [("studio", "studio"), ("sim", "sim (original)")]


def render_version() -> int:
    """sim_render.RENDER_VERSION (part of the cache key: a new look never reuses old frames). Read from the script,
    which runs in the other venv and cannot be imported here."""
    try:
        return int(re.search(r"^RENDER_VERSION = (\d+)", SCRIPT.read_text(), re.M)[1])
    except (OSError, TypeError):
        return 0


# Measured on this machine (Core Ultra 9, llvmpipe, LP_NUM_THREADS=8, studio look, 2048 shadows, 4x MSAA):
# LiftPot episode 0, orbit + paths, 52 frames at 960x720: 141 ms GL + 18 ms PNG = 159 ms per frame; plus ~4 s to
# build the scene and ~5 ms per step for the scouting replay. Cost scales roughly with the pixel count.
MEASURED = {"ms_per_frame_960x720": 159, "gl_ms": 141, "write_ms": 18, "build_s": 4.1, "step_ms": 5.0,
            "threads": 8, "renderer": "llvmpipe"}

_LOCK = threading.Lock()
_RUNNING: dict[str, dict] = {}   # cache key -> {"job": id, "proc": Popen | None}


# ── catalog ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _run_label(name: str, ckpt: str) -> str:
    m = re.search(r"(\d+)M$", name)
    if m:
        return f"nano VLA, {m[1]}M samples"
    return "stub policy (no model)" if ckpt == "stub" else name


def _episodes(run: Path) -> list[dict]:
    out, seen = [], set()
    for line in (run / "episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("store") is None or e.get("store_episode_index") is None or int(e.get("t0", 0) or 0):
            continue
        key = (e["family"], int(e["seed"]))
        if key in seen or int(e.get("repeat", 0) or 0):
            continue
        seen.add(key)
        seed = int(e["seed"])
        stem = f"{e['family']}_seed{seed}_{'success' if e['success'] else 'fail'}"
        vid = run / "videos" / e["family"] / f"{stem}.mp4"
        out.append({"task": e["family"], "task_index": seed // 100_000 - 1, "episode": seed % 100_000, "seed": seed,
                    "success": bool(e["success"]), "termination": e.get("termination"), "steps": int(e["steps"]),
                    "video": media_url(vid) if vid.is_file() else None})
    return out


def _runs() -> list[dict]:
    runs = []
    if not EVAL_DIR.is_dir():
        return runs
    for d in sorted(EVAL_DIR.iterdir()):
        if not (d / "episodes.jsonl").is_file() or not (d / "stores").is_dir():
            continue
        try:
            info = json.loads((d / "run_info.json").read_text()) if (d / "run_info.json").is_file() else {}
            parts = [x for x in str(info.get("checkpoint_uri") or "").rstrip("/").split("/") if x]
            ckpt = "/".join(parts[-2:]) if len(parts) >= 2 else (parts[0] if parts else "?")
            eps = _episodes(d)
        except (OSError, ValueError, KeyError):
            continue
        if not eps:
            continue
        tasks: dict[str, dict] = {}
        for e in eps:
            t = tasks.setdefault(e["task"], {"task": e["task"], "index": e["task_index"], "episodes": []})
            t["episodes"].append(e)
        tl = sorted(tasks.values(), key=lambda t: t["index"])
        for t in tl:
            t["episodes"].sort(key=lambda e: e["episode"])
            t["n"], t["success"] = len(t["episodes"]), sum(e["success"] for e in t["episodes"])
        runs.append({"name": d.name, "label": _run_label(d.name, ckpt), "policy": ckpt, "n": len(eps),
                     "success": sum(e["success"] for e in eps), "tasks": tl, "stub": ckpt == "stub"})
    runs.sort(key=lambda r: (r["stub"], r["name"]))
    return runs


def catalog(req):
    return {"runs": _runs(), "cameras": CAMERAS, "sizes": SIZES, "looks": LOOKS, "measured": MEASURED,
            "sim_ok": SIM_PY.is_file() and SCRIPT.is_file(), "sim_python": str(SIM_PY)}


# ── renders (cache) ───────────────────────────────────────────────────────────────────────────────────────────────
def _params(b: dict) -> dict:
    run, task = str(b.get("run", "")), str(b.get("task", ""))
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run) or not (EVAL_DIR / run / "episodes.jsonl").is_file():
        raise HTTPError(400, f"unknown eval run {run!r}")
    if not re.fullmatch(r"[A-Za-z]+", task):
        raise HTTPError(400, f"bad task {task!r}")
    camera = str(b.get("camera", "orbit"))
    if camera not in [c for c, _ in CAMERAS]:
        raise HTTPError(400, f"bad camera {camera!r}")
    size = str(b.get("size", "960x720"))
    if not re.fullmatch(r"\d{2,4}x\d{2,4}", size):
        raise HTTPError(400, f"bad size {size!r}")
    look = str(b.get("look", "studio"))
    if look not in [x for x, _ in LOOKS]:
        raise HTTPError(400, f"bad look {look!r}")
    try:
        episode, stride = int(b.get("episode", 0)), max(1, min(10, int(b.get("stride", 1))))
    except (TypeError, ValueError):
        raise HTTPError(400, "bad episode / stride")
    paths = bool(b.get("paths", True))
    return {"run": run, "task": task, "episode": episode, "camera": camera, "size": size, "look": look,
            "paths": paths, "trail": bool(b.get("trail", True)) and paths, "stride": stride}


def cache_key(p: dict) -> str:
    pt = ("paths-trail" if p["trail"] else "paths") if p["paths"] else "nopaths"
    return (f"{p['run']}_{p['task']}_e{p['episode']:03d}_{p['camera'].replace(':', '-')}_{p['size']}_{pt}"
            f"_s{p['stride']}_{p['look']}_v{render_version()}")


def _safe_key(key: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", key or ""):
        raise HTTPError(400, "bad render id")
    return SIMWORK / key


def _load_meta(d: Path) -> dict | None:
    try:
        m = json.loads((d / "meta.json").read_text())
        return m if m.get("complete") else None
    except (OSError, ValueError):
        return None


def summary(d: Path, meta: dict | None = None, full: bool = False) -> dict:
    m = meta or _load_meta(d) or {}
    det = m.get("determinism", {})
    uniq = list(dict.fromkeys(m.get("frames", [])))
    out = {"id": d.name, "run": m.get("run"), "task": m.get("task"), "episode": m.get("episode"),
           "seed": m.get("seed"), "camera": m.get("camera"), "size": m.get("size"), "paths": m.get("paths"),
           "trail": m.get("trail"), "stride": m.get("stride"), "look": m.get("look"), "outcome": m.get("outcome"),
           "recorded": m.get("recorded"), "policy": m.get("policy"), "instruction": m.get("instruction"),
           "verdict": det.get("verdict"), "bit_exact": det.get("bit_exact"),
           "max_hand_dev_mm": det.get("max_hand_dev_mm"), "frames": len(uniq),
           "fps_realtime": m.get("fps_realtime"), "timing": m.get("timing"), "created": m.get("created"),
           "thumb": media_url(d / m["thumbs"][0]) if m.get("thumbs") else None,
           "poster": media_url(d / m["thumbs"][len(m["thumbs"]) // 2]) if m.get("thumbs") else None,
           "video_cams": m.get("video_cams"), "has_video": bool(m.get("video") and Path(m["video"]).is_file())}
    if full:
        out["frame_urls"] = [media_url(d / f) for f in uniq]
        out["thumb_urls"] = [media_url(d / f) for f in list(dict.fromkeys(m.get("thumbs", [])))]
        out["frame_steps"] = m.get("frame_steps", [])[:len(uniq)]
        out["grasp_attempts"] = m.get("grasp_attempts")
        out["determinism"] = det
        out["camera_track"] = m.get("camera_track")
        out["bytes"] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    return out


def renders(req):
    out = []
    if SIMWORK.is_dir():
        for d in SIMWORK.iterdir():
            if d.is_dir() and not d.name.startswith("_") and not d.name.endswith(".part"):
                m = _load_meta(d)
                if m:
                    out.append(summary(d, m))
    out.sort(key=lambda r: r.get("created") or "", reverse=True)
    with _LOCK:
        running = {k: v["job"] for k, v in _RUNNING.items()}
    return {"renders": out, "running": running, "dir": str(SIMWORK)}


def render_one(req):
    d = _safe_key(req.q("id", ""))
    m = _load_meta(d)
    if not m:
        raise HTTPError(404, "no such render (or not finished)")
    return summary(d, m, full=True)


def delete(req):
    key = str(req.body.get("id", ""))
    d = _safe_key(key)
    with _LOCK:
        if key in _RUNNING:
            raise HTTPError(409, "that render is running")
    if not d.is_dir():
        return {"deleted": False}
    shutil.rmtree(d)
    return {"deleted": True}


# ── the subprocess ────────────────────────────────────────────────────────────────────────────────────────────────
def _sim_env() -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP", "MUJOCO_EGL_DEVICE_ID")}
    env.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_CORETYPE="Zen", LP_NUM_THREADS="8", MUJOCO_GL="egl",
               LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe", PYTHONUNBUFFERED="1",
               ROBOEVAL_SOLUTION=str(RES))
    return env


def _run_sim(progress, args: list, key: str | None, label: str) -> dict:
    """Run sim_render.py with `args`, mapping its "@@ {json}" lines onto the job's progress."""
    if not SIM_PY.is_file():
        raise RuntimeError(f"no simulator venv at {SIM_PY}")
    cmd = [str(SIM_PY), "-u", str(SCRIPT), *args, "--roboeval-solution", str(RES)]
    proc = subprocess.Popen(cmd, cwd=str(RES), env=_sim_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, start_new_session=True)
    if key:
        with _LOCK:
            if key in _RUNNING:
                _RUNNING[key]["proc"] = proc
    tail: collections.deque = collections.deque(maxlen=40)
    done, err, t0, t_render = None, None, time.time(), None
    progress(0.01, f"{label}: starting the simulator")
    for line in proc.stdout:
        line = line.rstrip("\n")
        if not line.startswith("@@ "):
            if line.strip() and "libEGL warning" not in line:
                tail.append(line)
            continue
        try:
            ev = json.loads(line[3:])
        except ValueError:
            continue
        kind = ev.get("ev")
        if kind == "stage":
            frac = {"build": 0.02, "scout": 0.06, "render": 0.08}.get(ev.get("stage"), 0.05)
            if ev.get("stage") == "render":
                t_render = time.time()
            progress(frac, f"{label}: {ev.get('msg', '')}")
        elif kind == "progress":
            n, k = max(1, int(ev.get("total", 1))), int(ev.get("done", 0))
            eta = ""
            if t_render and k:
                rem = (time.time() - t_render) / k * (n - k)
                eta = f", ~{rem:.0f} s left" if rem >= 1 else ""
            progress(0.08 + 0.9 * k / n, f"{label}: frame {k}/{n} (step {ev.get('step')}, "
                                         f"{ev.get('ms', 0):.0f} ms/frame{eta})")
        elif kind == "done":
            done = ev
        elif kind == "error":
            err = ev.get("msg")
    rc = proc.wait()
    if rc != 0 or done is None:
        if rc in (-signal.SIGTERM, -signal.SIGKILL):
            raise RuntimeError("cancelled")
        raise RuntimeError(err or ("simulator exited with code %s: %s" % (rc, " | ".join(list(tail)[-6:]))))
    done["wall_s"] = round(time.time() - t0, 1)
    return done


def _sim_args(p: dict, out: Path, only: str = "") -> list:
    a = ["--run", p["run"], "--task", p["task"], "--episode", str(p["episode"]), "--camera", p["camera"],
         "--size", p["size"], "--stride", str(p["stride"]), "--look", p["look"], "--out", str(out),
         "--paths" if p["paths"] else "--no-paths", "--trail" if p["trail"] else "--no-trail"]
    return a + (["--only", only] if only else [])


def render_job(progress, key: str, p: dict) -> dict:
    try:
        _run_sim(progress, _sim_args(p, SIMWORK / key), key, "render")
        d = SIMWORK / key
        return {"render": summary(d, None, full=True)}
    except Exception:
        shutil.rmtree(SIMWORK / f"{key}.part", ignore_errors=True)  # a failed / cancelled render's frames
        raise
    finally:
        with _LOCK:
            _RUNNING.pop(key, None)


def render(req):
    p = _params(req.body)
    key = cache_key(p)
    d = SIMWORK / key
    with _LOCK:
        if key in _RUNNING:
            return {"job": _RUNNING[key]["job"], "key": key, "running": True}
        if not req.body.get("force") and _load_meta(d):
            return {"cached": summary(d, None, full=True), "key": key}
        _RUNNING[key] = {"job": None, "proc": None}
    SIMWORK.mkdir(parents=True, exist_ok=True)
    title = f"Sim render {p['task']} ep {p['episode']} ({p['camera']}, {p['size']})"
    jid = JOBS.submit(render_job, key, p, title=title)
    with _LOCK:
        if key in _RUNNING:
            _RUNNING[key]["job"] = jid
    return {"job": jid, "key": key}


def stills_job(progress, p: dict) -> dict:
    out = STILLS / cache_key(p)
    _run_sim(progress, _sim_args(p, out, only="0,grasp,end"), None, "stills")
    m = _load_meta(out) or {}
    return {"stills": [media_url(out / f) for f in dict.fromkeys(m.get("frames", []))],
            "steps": m.get("frame_steps"), "verdict": (m.get("determinism") or {}).get("verdict"),
            "timing": m.get("timing"), "outcome": m.get("outcome")}


def stills(req):
    p = _params(req.body)
    STILLS.mkdir(parents=True, exist_ok=True)
    return {"job": JOBS.submit(stills_job, p, title=f"Sim stills {p['task']} ep {p['episode']} ({p['camera']})")}


def cancel(req):
    key = str(req.body.get("key", ""))
    with _LOCK:
        r = _RUNNING.get(key)
        proc = r and r.get("proc")
    if not proc or proc.poll() is not None:
        return {"cancelled": False}
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        proc.terminate()
    return {"cancelled": True}


# ── export ────────────────────────────────────────────────────────────────────────────────────────────────────────
TILE_LABEL = {"head": "head", "front": "front", "left_wrist": "left wrist", "right_wrist": "right wrist"}
TILE_TOP_CROP = 30  # px of a 256 px tile: the eval video's own camera-name label (vla/export_rollouts.py) sits there


def _tiles_for(meta: dict, side: str) -> tuple[list, list] | tuple[None, None]:
    """The eval's own camera images (its exported video: the record cameras side by side under a caption bar)."""
    vid = meta.get("video")
    if side == "none" or not vid or not Path(vid).is_file():
        return None, None
    cams = list(meta.get("video_cams") or ["head", "front", "left_wrist", "right_wrist"])
    want = ["left_wrist", "right_wrist"] if side == "wrists" else ["head", "left_wrist", "right_wrist"]
    want = [c for c in want if c in cams]
    frames = common.read_video(Path(vid))
    if not frames or not want:
        return None, None
    h, w = frames[0].shape[:2]
    tile = w // len(cams)
    bar = h - tile
    top = bar + int(round(TILE_TOP_CROP * tile / 256))
    return [[f[top:bar + tile, cams.index(c) * tile:(cams.index(c) + 1) * tile] for c in want] for f in frames], want


def _compose(img: Image.Image, tiles: list, names: list, theme: str) -> Image.Image:
    """The render on the left, the eval's camera tiles stacked in a column on the right (labelled)."""
    c = common.THEMES[theme]
    W, H = img.size
    gap = max(4, H // 120)
    n = len(tiles)
    th = (H - gap * (n - 1)) // n
    tw = int(round(th * tiles[0].shape[1] / tiles[0].shape[0]))
    out = Image.new("RGB", (W + gap + tw, H), hex_rgb(c["bg"]))
    out.paste(img, (0, 0))
    f = font(max(12, th // 16), bold=True)
    for i, (t, name) in enumerate(zip(tiles, names)):
        y = i * (th + gap)
        out.paste(Image.fromarray(t).resize((tw, th), Image.LANCZOS), (W + gap, y))
        d = ImageDraw.Draw(out, "RGBA")
        label = TILE_LABEL.get(name, name)
        pad = max(4, th // 40)
        lw = f.getlength(label)
        x0, y0 = W + gap + pad, y + th - pad - f.size - 2 * pad
        d.rounded_rectangle((x0, y0, x0 + lw + 2 * pad, y0 + f.size + 2 * pad), radius=pad, fill=(0, 0, 0, 150))
        d.text((x0 + pad, y0 + pad), label, font=f, fill=(255, 255, 255, 235))
    return out


def export_job(progress, key: str, o: dict) -> dict:
    d = _safe_key(key)
    meta = _load_meta(d)
    if not meta:
        raise RuntimeError("render not found")
    files = list(dict.fromkeys(meta["frames"]))
    steps = meta.get("frame_steps", [])[:len(files)]
    n = len(files)
    a = max(0, min(n - 1, int(o.get("start", 0) or 0)))
    b = n if o.get("end") in (None, "", -1) else max(a + 1, min(n, int(o["end"]) + 1))
    files, steps = files[a:b], steps[a:b]
    fps = max(1.0, min(60.0, float(o.get("fps") or meta.get("fps_realtime") or 20)))
    fmts = [f for f in (o.get("fmt") or ["gif"]) if f in ("gif", "mp4")] or ["gif"]
    decor = Decor.from_json(o.get("decor"))
    side = o.get("side", "none") if o.get("side") in ("none", "wrists", "policy") else "none"
    tiles, names = _tiles_for(meta, side)
    badge = meta.get("outcome") if o.get("badge", True) else ""
    badge_color = "ok" if meta.get("outcome") == "SUCCESS" else "bad"
    if tiles is None:  # Decor puts the badge on the content's corner
        decor.badge, decor.badge_color = badge or "", badge_color
    progress(0.03, f"framing {len(files)} frames")
    frames = []
    for i, (f, t) in enumerate(zip(files, steps)):
        img = Image.open(d / f).convert("RGB")
        if tiles is not None:
            if badge:  # on the render, not the tile column; sized as Decor would size it
                tl = tiles[0]
                gap = max(4, img.height // 120)
                cw = img.width + gap + round((img.height - gap * (len(names) - 1)) // len(names)
                                             * tl[0].shape[1] / tl[0].shape[0])
                L = decor._layout(cw, img.height)
                draw_badge(img, badge, badge_color, theme=decor.theme, scale=L["u"] * cw / L["sw"])
            img = _compose(img, tiles[min(int(t), len(tiles) - 1)], names, decor.theme)
        frames.append(decor.apply(img))
        if i % 10 == 0:
            progress(0.03 + 0.5 * i / len(files), f"framing frame {i + 1}/{len(files)}")
    hold = int(round(max(0.0, min(10.0, float(o.get("hold_s", 1.0) or 0))) * fps))
    frames += [frames[-1]] * hold
    slug = f"sim-{meta['task']}-e{meta['episode']}-{meta['camera'].replace(':', '-')}"
    rec_meta = {"tab": "sim", "source": key, "caption": decor.caption, "title": decor.title,
                "params": {"run": meta["run"], "task": meta["task"], "episode": meta["episode"], "seed": meta["seed"],
                           "camera": meta["camera"], "size": meta["size"], "paths": meta["paths"],
                           "stride": meta["stride"], "look": meta.get("look"), "side": side, "fps": fps,
                           "hold_s": o.get("hold_s"), "trim": [a, b - 1]},
                "outcome": meta.get("outcome"), "determinism": (meta.get("determinism") or {}).get("verdict")}
    recs = []
    for k in fmts:
        if k == "gif":
            mb = float(o.get("max_mb", 5) or 0)
            colors = max(16, min(256, int(o.get("colors", 256) or 256)))
            progress(0.6, "encoding GIF")
            recs.append(common.save_gif_fit(frames, fps, slug, rec_meta, max_mb=mb or None, colors=colors,
                                            dither=bool(o.get("dither", True)), progress=progress))
        else:
            progress(0.9, "encoding MP4")
            recs.append(common.save_export(frames, "mp4", slug, rec_meta, fps=fps, crf=int(o.get("crf", 18))))
    return {"exports": recs}


def export(req):
    key = str(req.body.get("id", ""))
    d = _safe_key(key)
    if not _load_meta(d):
        raise HTTPError(404, "render not found (render it first)")
    return {"job": JOBS.submit(export_job, key, dict(req.body), title=f"Sim export {key[:60]}")}


ROUTES = {("GET", "catalog"): catalog, ("GET", "renders"): renders, ("GET", "render"): render_one,
          ("POST", "render"): render, ("POST", "stills"): stills, ("POST", "export"): export,
          ("POST", "delete"): delete, ("POST", "cancel"): cancel}
