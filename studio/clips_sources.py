"""Sources for the Clips tab: the recorded simulator videos it can cut, found on disk (no database).

  eval    ~/data/learnrl/vla_eval/<run>/videos/<Task>/<Task>_seed<seed>_<success|fail>.mp4, listed in videos/index.csv.
          vla/export_rollouts.py drew them: a 56 px white caption strip (task, seed, outcome, step) above one 256 px
          tile per camera (run_info.json record_cameras; default head, front, left_wrist, right_wrist), 20 fps = real
          time, the last frame held for 1 s (index.csv "frames" counts the frames before the hold). Every tile carries
          its camera name on a black chip at its top-left corner.
  play    ~/data/learnrl/vla_play/<stamp>_<task>_s<seed>/policy_cameras.mp4 + meta.json: play.py's policy-camera view,
          a 28 px black caption over one tile per policy camera, one frame per policy call (2.5 fps). It is MPEG-4
          Part 2, which browsers do not decode, so the player gets an H.264 proxy (proxy_file).
  frames  ~/data/learnrl/vla_play/headless/<stamp>[_replay_<run>_<Task>_s<seed>]/NNN_t<step>[_tag].png: snapshots of
          headless play at irregular steps, shown as a slideshow at FRAMES_FPS.

A source id is its path relative to DATA. Routes accept only ids that are in the catalog, so a request can never name
an arbitrary file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image

from studio import common

EVAL = common.DATA / "vla_eval"
PLAY = common.DATA / "vla_play"
CACHE = common.WORK / "clips"
for _d in ("posters", "proxies", "previews"):
    (CACHE / _d).mkdir(parents=True, exist_ok=True)

TASK_ORDER = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
              "PickSingleBookFromTable", "RotateValve")  # vla/export_rollouts.py, vla/viewer/browse.py
EVAL_CAMS = ("head", "front", "left_wrist", "right_wrist")  # export_rollouts.py DEFAULT_CAMS, left to right
EVAL_HEADER = 56   # export_rollouts.py Captioner.BAR
EVAL_FPS = 20.0
FRAMES_FPS = 2.0   # headless snapshots: seconds per snapshot = 1 / FRAMES_FPS
TERMINATION = {"budget": "out of time", "success": "success"}


@dataclass
class Source:
    id: str                      # path relative to DATA
    kind: str                    # eval | play | frames
    path: str                    # the video file, or the frames directory
    run: str                     # eval run name | "play" | "headless"
    run_label: str               # "3M samples", "live play", ...
    task: str
    seed: int | None
    success: bool | None         # None: no outcome (live play, snapshots)
    termination: str | None
    steps: int | None
    frames: int                  # content frames (an eval video's 1 s hold excluded)
    fps: float
    w: int
    h: int
    header: int                  # px of caption strip on top (0 = none)
    cams: list[str]
    tile: tuple[int, int]        # (w, h) of one camera tile
    policy: str = ""             # what drove the robot, for the catalog
    untrained: bool = False      # stub / random-init policy: not a real result
    chips: bool = False          # tiles carry baked camera-name chips (eval)
    stamp: str = ""              # date-time of a play session
    files: list[str] = field(default_factory=list)  # frames: the PNGs in order

    @property
    def duration_s(self) -> float:
        return round(self.frames / self.fps, 2)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("files")
        d["duration_s"] = self.duration_s
        d["url"] = (common.media_url(self.path) if self.kind == "eval"
                    else "/api/clips/proxy?src=" + _q(self.id))
        d["poster"] = "/api/clips/poster?src=" + _q(self.id)
        d["outcome"] = None if self.success is None else ("SUCCESS" if self.success else "FAIL")
        return d


def _q(s: str) -> str:
    from urllib.parse import quote
    return quote(s, safe="")


def run_label(name: str) -> str:
    """nano_bc1_3M -> "3M samples"; anything else: the name with spaces."""
    m = re.search(r"(?:^|_)(\d+(?:\.\d+)?[KMB])$", name)
    return f"{m[1]} samples" if m else name.replace("_", " ")


def _task_key(task: str) -> tuple:
    return (TASK_ORDER.index(task) if task in TASK_ORDER else len(TASK_ORDER), task)


def _read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


# ── scanning ──────────────────────────────────────────────────────────────────
def _eval_runs() -> list[dict]:
    runs = []
    if not EVAL.is_dir():
        return runs
    for d in sorted(EVAL.iterdir()):
        idx = d / "videos" / "index.csv"
        if not idx.is_file():
            continue
        info = _read_json(d / "run_info.json", {}) or {}
        server = _read_json(d / "server_metadata.json", {}) or {}
        pol = server.get("policy") or {}
        cams = list(info.get("record_cameras") or EVAL_CAMS)
        name = pol.get("name") or server.get("config") or ""
        untrained = name in ("stub", "random_init") or server.get("config") == "stub"
        runs.append(dict(dir=d, name=d.name, cams=cams, policy=("stub policy" if name == "stub" else name),
                         untrained=untrained, samples=pol.get("samples")))
    return runs


def _scan_eval(run: dict) -> list[Source]:
    d = run["dir"]
    with open(d / "videos" / "index.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    out, geom = [], None
    for r in rows:
        fam = r.get("family") or ""
        vid = d / "videos" / fam / Path(r.get("video") or "").name
        if not r.get("video") or not vid.is_file():
            continue
        if geom is None:
            vi = common.video_info(vid)
            n = len(run["cams"])
            tw = vi["w"] // n
            # tiles are square, so the header is whatever is left above them (EVAL_HEADER for export_rollouts.py)
            geom = dict(w=vi["w"], h=vi["h"], fps=vi["fps"] or EVAL_FPS, header=max(0, vi["h"] - tw), tile=(tw, tw))
        ok = str(r.get("success")).strip().lower() == "true"
        frames = int(float(r.get("frames") or 0))
        out.append(Source(
            id=str(vid.relative_to(common.DATA)), kind="eval", path=str(vid), run=run["name"],
            run_label=run_label(run["name"]), task=fam, seed=int(r["seed"]), success=ok,
            termination=r.get("termination") or None, steps=int(float(r.get("steps") or 0)) or None,
            frames=frames, fps=geom["fps"], w=geom["w"], h=geom["h"], header=geom["header"], cams=list(run["cams"]),
            tile=geom["tile"], policy=run["policy"], untrained=run["untrained"], chips=True))
    return out


def _stamp(name: str) -> str:
    m = re.match(r"^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})", name)
    return f"{m[1]}-{m[2]}-{m[3]} {m[4]}:{m[5]}:{m[6]}" if m else ""


def _scan_play() -> list[Source]:
    out = []
    if not PLAY.is_dir():
        return out
    for d in sorted(PLAY.iterdir()):
        vid = d / "policy_cameras.mp4"
        if not vid.is_file():
            continue
        meta = _read_json(d / "meta.json", {}) or {}
        pol = meta.get("policy") or {}
        inner = pol.get("policy") or {}
        cams = list(pol.get("cameras") or inner.get("cameras") or ["head", "left_wrist", "right_wrist"])
        vi = common.video_info(vid)
        if not vi["frames"] or not vi["w"]:
            continue
        n = max(1, len(cams))
        tw = vi["w"] // n
        if tw <= 0 or vi["h"] < tw:
            continue
        name = inner.get("name") or pol.get("config") or "?"
        kind = inner.get("kind")
        policy = f"{name}: {kind}" if kind else name
        untrained = name in ("stub", "random_init") or pol.get("config") in ("stub", "random_init")
        m = re.search(r"_s(\d+)$", d.name)
        out.append(Source(
            id=str(vid.relative_to(common.DATA)), kind="play", path=str(vid), run="play", run_label="live play",
            task=meta.get("family") or "", seed=meta.get("seed", int(m[1]) if m else None), success=None,
            termination=meta.get("termination"), steps=meta.get("steps"), frames=vi["frames"], fps=vi["fps"] or 2.5,
            w=vi["w"], h=vi["h"], header=vi["h"] - tw, cams=cams, tile=(tw, tw), policy=policy,
            untrained=untrained, stamp=_stamp(d.name)))
    return out


def _scan_frames() -> list[Source]:
    out = []
    base = PLAY / "headless"
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir()):
        pngs = sorted(p for p in d.glob("*.png") if p.is_file()) if d.is_dir() else []
        if len(pngs) < 2:  # a single snapshot is a still, not a clip
            continue
        try:
            w, h = Image.open(pngs[0]).size
        except OSError:
            continue
        m = re.search(r"_replay_(?P<run>.+)_(?P<task>[A-Za-z]+)_s(?P<seed>\d+)$", d.name)
        task, seed, policy = "", None, "headless play"
        if m:
            task, seed, policy = m["task"], int(m["seed"]), f"replay of {m['run']}"
        out.append(Source(
            id=str(d.relative_to(common.DATA)), kind="frames", path=str(d), run="headless", run_label="headless",
            task=task, seed=seed, success=None, termination=None, steps=None, frames=len(pngs), fps=FRAMES_FPS,
            w=w, h=h, header=0, cams=["view"], tile=(w, h), policy=policy, stamp=_stamp(d.name),
            files=[str(p) for p in pngs]))
    return out


# ── the catalog (rescanned when the files change) ─────────────────────────────
_lock = threading.Lock()
_cache: dict = {"sig": None, "sources": {}, "runs": []}


def _signature() -> tuple:
    sig = []
    for p in [EVAL, PLAY, PLAY / "headless"]:
        try:
            sig.append((str(p), p.stat().st_mtime_ns))
        except OSError:
            sig.append((str(p), 0))
    if EVAL.is_dir():
        for d in EVAL.iterdir():
            f = d / "videos" / "index.csv"
            try:
                sig.append((str(f), f.stat().st_mtime_ns))
            except OSError:
                pass
    if (PLAY / "headless").is_dir():
        for d in (PLAY / "headless").iterdir():
            try:
                sig.append((str(d), d.stat().st_mtime_ns))
            except OSError:
                pass
    return tuple(sorted(sig))


def catalog() -> dict:
    """{"sources": {id: Source}, "runs": [run descriptors]}; cached until a source file changes."""
    sig = _signature()
    with _lock:
        if _cache["sig"] == sig:
            return _cache
        sources: list[Source] = []
        runs = []
        for r in _eval_runs():
            ss = _scan_eval(r)
            sources += ss
            tasks = {}
            for s in ss:
                t = tasks.setdefault(s.task, {"task": s.task, "n": 0, "k": 0})
                t["n"] += 1
                t["k"] += bool(s.success)
            contact = {t: common.media_url(r["dir"] / "videos" / f"contact_{t}.png") for t in tasks
                       if (r["dir"] / "videos" / f"contact_{t}.png").is_file()}
            runs.append(dict(id=r["name"], label=run_label(r["name"]), kind="eval", policy=r["policy"],
                             untrained=r["untrained"], samples=r["samples"], n=len(ss), k=sum(bool(s.success) for s in ss),
                             tasks=sorted(tasks.values(), key=lambda t: _task_key(t["task"])), contact=contact))
        play = _scan_play()
        if play:
            sources += play
            runs.append(dict(id="play", label="live play", kind="play", n=len(play), k=None, tasks=[], contact={}))
        frames = _scan_frames()
        if frames:
            sources += frames
            runs.append(dict(id="headless", label="headless snapshots", kind="frames", n=len(frames), k=None,
                             tasks=[], contact={}))
        sources.sort(key=lambda s: (s.kind != "eval", s.run, _task_key(s.task), s.seed or 0, s.stamp))
        _cache.update(sig=sig, sources={s.id: s for s in sources}, runs=runs)
        return _cache


def get(src_id: str) -> Source:
    s = catalog()["sources"].get(str(src_id or ""))
    if s is None:
        raise common.HTTPError(404, f"unknown source {src_id!r}")
    return s


# ── player proxies (H.264 for what browsers cannot play) ──────────────────────
_proxy_lock = threading.Lock()


def _key(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def proxy_file(s: Source) -> Path:
    """An H.264 MP4 the <video> element can play: the eval file itself, else a cached transcode."""
    if s.kind == "eval":
        return Path(s.path)
    mt = Path(s.path).stat().st_mtime_ns
    out = CACHE / "proxies" / f"{_key(s.id, mt, 'v1')}.mp4"
    with _proxy_lock:
        if out.is_file() and out.stat().st_size > 0:
            return out
        tmp = out.with_suffix(".tmp.mp4")
        if s.kind == "play":
            exe = common.ffmpeg_exe()
            if not exe:
                raise common.HTTPError(500, "no ffmpeg for the proxy")
            cmd = [exe, "-y", "-loglevel", "error", "-i", s.path, "-an", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "20", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                   "-movflags", "+faststart", str(tmp)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise common.HTTPError(500, f"proxy transcode failed: {r.stderr[-300:]}")
        else:
            frames = [Image.open(f).convert("RGB") for f in s.files]
            frames = [f if f.size == frames[0].size else f.resize(frames[0].size) for f in frames]
            common.write_mp4(frames, s.fps, tmp, crf=20)
        tmp.replace(out)
    return out
