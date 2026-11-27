"""Replay and inspect simulator evaluation episodes of a VLA policy in the browser (CPU only, stdlib + numpy).

Evaluation runs (anyscale/jobs/eval_vla.sh) upload to $ROBORL_S3/vla/eval/<run>/: summary.json, episodes.jsonl,
args.json, run_info.json, server_metadata.json, status.json, logs/, videos/<Task>/*.mp4, videos/index.csv and
stores/w<k>/ (rbe_store_v1 per-frame arrays; the format is RoboEvalSolution's src/roboeval_solution/data/store.py).

    python vla/viewer/browse.py sync <run> [<run> ...]      download runs to ~/data/learnrl/vla_eval/<run>/
    python vla/viewer/browse.py sync --all                  every run under $ROBORL_S3/vla/eval/
    python vla/viewer/browse.py list                        runs on S3 and which are local
    python vla/viewer/browse.py serve [--port 8790] [--root ~/data/learnrl/vla_eval]
                                                            then open http://localhost:8790/ (WSL2 forwards it)

sync uses the AWS CLI (`aws --profile <ROBORL_AWS_PROFILE or ml> s3 sync`), skips files already present and
unchanged, and never downloads store camera images (stores/*/images/). ROBORL_S3 comes from the environment or the
repo's .env. The server binds 127.0.0.1, serves the MP4s with HTTP Range support (206) so the player can seek, and
builds JSON from the stores (parsed runs are cached and reloaded when their files change):

    /api/names                      local run names
    /api/runs                       every run's overview (status, per-task success counts)
    /api/run/<run>                  a run's overview + every episode (outcome, stage progress, metrics, video, π0.5)
    /api/episode/<run>/<task>/<seed>[?repeat=r]   one episode + its per-frame series
    /files/<run>/<path>             raw files of a run (videos, contact sheets, logs, json)

Store layout this relies on (RoboEvalSolution scripts/rollout.py, Slot.step/_finish): one row per env step of a
recorded episode; episodes.json gives each episode's [start, start + length) rows; row i holds the observation
before action i (state, state_gripper, state_ee), action i (actions, grippers binarised), and the running metrics /
stage flags after it (m_run, stage_flags, sc). The episode video has one frame per row, plus 1 s (20 frames) holding
the last one (vla/export_rollouts.py), so video frame i <-> row i.

The π0.5 reference (the released solution's evaluation on the same seeds) is read from
~/code/learnrl/runs/l0_eval/episodes.jsonl, or --reference.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
TASK_ORDER = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
              "PickSingleBookFromTable", "RotateValve")
VIDEO_CAMS = ("head", "front", "left_wrist", "right_wrist")  # export_rollouts.py tiles these, left to right
FPS = 20
RUN_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# Sub-goals ("stages") of each task, in flag order, as the RoboEval envs define them (RoboEval/roboeval/envs/*.py,
# self._metric_stage(j)). Task progress tp = stages reached / stage count.
STAGES = {
    "LiftPot": ["left hand grasps pot", "right hand grasps pot", "pot lifted", "pot lifted level, both hands on"],
    "LiftTray": ["left hand grasps tray", "right hand grasps tray", "tray held, no collision", "tray lifted 5 cm"],
    "StackTwoBlocks": ["a block grasped", "the other block grasped", "blocks stacked"],
    "StackSingleBookShelf": ["book grasped", "book lifted", "book touches shelf", "book placed and released"],
    "CubeHandover": ["cube grasped", "cube in the other hand", "handed over in the air"],
    "PackBox": ["left flap grasped", "right flap grasped", "right flap closed", "left flap closed", "box closed"],
    "PickSingleBookFromTable": ["book grasped", "book lifted clear of table"],
    "RotateValve": ["valve 1 grasped", "valve 1 turned", "valve 2 grasped", "valve 2 turned"],
}
METRIC13 = ("success", "tp", "cpl", "jpl", "opl", "ct", "scc", "ecc", "sc", "mjj", "mcj", "bavd", "bgvd")


# ── configuration ─────────────────────────────────────────────────────────────
def load_env() -> dict:
    """KEY=VALUE lines of the repo's .env (not committed), overridden by ROBORL_* environment variables."""
    env = {}
    path = REPO / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    env.update({k: v for k, v in os.environ.items() if k.startswith("ROBORL_")})
    return env


def default_root(env: dict) -> Path:
    return Path(env.get("ROBORL_DATA", Path.home() / "data/learnrl")).expanduser() / "vla_eval"


# ── sync ──────────────────────────────────────────────────────────────────────
def _aws(env: dict) -> list[str]:
    exe = shutil.which("aws")
    if not exe:
        sys.exit("the AWS CLI (aws) is not on PATH")
    return [exe, "--profile", env.get("ROBORL_AWS_PROFILE") or "ml"]


def _eval_prefix(env: dict) -> str:
    s3 = env.get("ROBORL_S3")
    if not s3:
        sys.exit("ROBORL_S3 is not set (environment or the repo's .env)")
    return s3.rstrip("/") + "/vla/eval/"


def remote_runs(env: dict) -> list[str]:
    out = subprocess.run([*_aws(env), "s3", "ls", _eval_prefix(env)], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"aws s3 ls failed: {out.stderr.strip()[-400:]}")
    return sorted(line.split()[-1].rstrip("/") for line in out.stdout.splitlines() if line.strip().startswith("PRE "))


def sync(runs: list[str], root: Path, env: dict) -> None:
    for run in runs:
        if not RUN_RE.match(run):
            sys.exit(f"bad run name {run!r}")
        dest = root / run
        dest.mkdir(parents=True, exist_ok=True)
        print(f"== {run} -> {dest}", flush=True)
        # aws s3 sync skips a file present with the same size and a timestamp no older than the S3 object's (it stamps
        # downloads with the object's time), so re-syncing fetches only new or changed files
        cmd = [*_aws(env), "s3", "sync", _eval_prefix(env) + run + "/", str(dest), "--no-progress",
               "--exclude", "stores/*/images/*", "--exclude", "*/images/*.bin", "--exclude", "*/images/*.offsets.npy"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        n = sum(line.startswith("download:") for line in r.stdout.splitlines())
        if r.returncode != 0:
            sys.exit(f"aws s3 sync failed for {run}: {r.stderr.strip()[-400:]}")
        st = _read_json(dest / "status.json", {}).get("status", "no status.json")
        print(f"   {n} file(s) downloaded; status: {st}", flush=True)


# ── reading runs ──────────────────────────────────────────────────────────────
def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:  # a line cut short by an upload in progress
                pass
    return rows


def _num(x):
    """JSON-safe float (NaN/inf -> None)."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _key(family: str, seed, repeat=0) -> tuple:
    return family, int(seed), int(repeat or 0)


def _order(family: str) -> int:
    return TASK_ORDER.index(family) if family in TASK_ORDER else len(TASK_ORDER)


def _short_uri(uri) -> str | None:
    """The last two path parts of a checkpoint URI (the bucket and prefix stay out of the page)."""
    if not uri or not isinstance(uri, str):
        return None
    parts = [p for p in uri.split("/") if p]
    return "/".join(parts[-2:]) if uri.startswith("s3://") else uri


class Reference:
    """The released π0.5 solution's episodes (metrics only), by (family, seed)."""

    def __init__(self, path: Path | None):
        self.path = path
        self.by_seed: dict[tuple, dict] = {}
        if path and path.exists():
            for r in _read_jsonl(path):
                k = (r["family"], int(r["seed"]))
                if int(r.get("repeat", 0) or 0) == 0 or k not in self.by_seed:
                    self.by_seed[k] = r

    def get(self, family: str, seed) -> dict | None:
        r = self.by_seed.get((family, int(seed)))
        if r is None:
            return None
        m = r.get("metrics") or {}
        return {"success": bool(r.get("success")), "termination": r.get("termination"), "steps": r.get("steps"),
                "tp": _num(m.get("tp")), "metrics": {k: _num(v) for k, v in m.items()},
                "score_ep": {k: _num(v) for k, v in (r.get("score_ep") or {}).items()},
                "score": _num((r.get("score_ep") or {}).get("score")), "policy_calls": r.get("policy_calls")}


class StoreArrays:
    """One rbe_store_v1 store (stores/w<k>/): episodes.json + memory-mapped per-frame arrays (no images)."""

    def __init__(self, root: Path):
        self.root = root
        self.meta = _read_json(root / "meta.json", {})
        if self.meta.get("format") != "rbe_store_v1":
            raise ValueError(f"{root}: not an rbe_store_v1 store")
        self.episodes = _read_json(root / "episodes.json", [])
        self.num_frames = int(self.meta.get("num_frames", 0))
        self._arr: dict[str, np.ndarray] = {}

    def array(self, name: str) -> np.ndarray | None:
        if name not in self._arr:
            p = self.root / "arrays" / f"{name}.npy"
            if not p.exists():
                return None
            self._arr[name] = np.load(p, mmap_mode="r")[: self.num_frames]
        return self._arr[name]

    def names(self) -> list[str]:
        return sorted(self.meta.get("arrays", {}))


class Run:
    """A synced evaluation run: its files, episodes (official episodes.jsonl rows joined with recorded store
    episodes) and stores."""

    def __init__(self, root: Path, reference: Reference):
        self.root, self.name = root, root.name
        self.mtime = self._stamp()
        self.status = _read_json(root / "status.json", {}) or {}
        self.run_info = _read_json(root / "run_info.json", {}) or {}
        self.args = _read_json(root / "args.json", {}) or {}
        self.server = _read_json(root / "server_metadata.json", {}) or self.run_info.get("server") or {}
        self.replan = self._replan()
        self.stores: list[StoreArrays] = []
        for meta in sorted((root / "stores").glob("*/meta.json")):
            try:
                self.stores.append(StoreArrays(meta.parent))
            except ValueError:
                pass
        official = {_key(r["family"], r["seed"], r.get("repeat")): r for r in _read_jsonl(root / "episodes.jsonl")}
        recorded = {}
        for si, s in enumerate(self.stores):
            for ep in s.episodes:
                recorded[_key(ep["family"], ep["seed"], ep.get("repeat"))] = (si, ep)
        videos = self._videos()
        self.episodes: list[dict] = []
        for k in sorted(set(official) | set(recorded), key=lambda k: (_order(k[0]), k[0], k[1], k[2])):
            off = official.get(k)
            si, rec = recorded.get(k, (None, None))
            src = off or rec
            m = src.get("metrics") or {}
            fam = k[0]
            J = int(src.get("stage_count") or (rec or {}).get("stage_count") or len(STAGES.get(fam, [])) or 1)
            client = src.get("client") or (rec or {}).get("client_params") or {}
            replan = int(client.get("replan") or self.replan or 0) or None
            speed = _num(client.get("exec_speed", self.args.get("exec_speed", 1.0))) or 1.0
            e = {
                "family": fam, "seed": k[1], "repeat": k[2], "variation": src.get("variation"),
                "success": bool(src.get("success")), "termination": src.get("termination"),
                "steps": src.get("steps"), "tp": _num(m.get("tp", src.get("tp"))), "stage_count": J,
                "metrics": {kk: _num(v) for kk, v in m.items()},
                "score": _num((src.get("score_ep") or {}).get("score")),
                "score_ep": {kk: _num(v) for kk, v in (src.get("score_ep") or {}).items()},
                "policy_calls": src.get("policy_calls"), "infer_ms_mean": _num(src.get("infer_ms_mean")),
                # env steps executed per policy call (rollout.py: round(replan / exec_speed))
                "replan": replan, "n_exec": max(1, round(replan / speed)) if replan else None,
                "official": off is not None, "recorded": rec is not None,
                "frames": int(rec["length"]) if rec else None, "t0": int((rec or {}).get("t0") or 0),
                "budget_steps": (rec or src).get("budget_steps"), "recording_ok": (rec or src).get("recording_ok"),
                "video": videos.get(k), "ref": reference.get(fam, k[1]),
            }
            if e["tp"] is None and rec is not None:  # no official row yet: stage progress from the last stage flags
                sf = self.stores[si].array("stage_flags")
                if sf is not None and int(rec["length"]) > 0:
                    e["tp"] = float(np.asarray(sf[int(rec["start"]) + int(rec["length"]) - 1][:J]).sum() / J)
            e["_store"], e["_rec"] = si, rec
            self.episodes.append(e)

    def _stamp(self) -> float:
        paths = [self.root / n for n in ("episodes.jsonl", "status.json", "run_info.json")]
        paths += list((self.root / "stores").glob("*/meta.json"))
        paths += [self.root / "videos" / "index.csv"]
        return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)

    def _replan(self) -> int | None:
        for src in (self.args, self.run_info):
            try:
                return int(src["replan"])
            except (KeyError, TypeError, ValueError):
                pass
        return None

    def _videos(self) -> dict[tuple, str]:
        out = {}
        for p in (self.root / "videos").glob("*/*.mp4"):
            m = re.match(r"^(?P<fam>[A-Za-z]+)_seed(?P<seed>\d+)(?:_r(?P<rep>\d+))?_(?:success|fail)$", p.stem)
            if m:
                out[_key(m["fam"], m["seed"], m["rep"] or 0)] = p.relative_to(self.root).as_posix()
        return out

    def find(self, family: str, seed: int, repeat: int = 0) -> dict | None:
        return next((e for e in self.episodes
                     if e["family"] == family and e["seed"] == seed and e["repeat"] == repeat), None)

    @staticmethod
    def public(e: dict) -> dict:
        return {k: v for k, v in e.items() if not k.startswith("_")}

    def overview(self) -> dict:
        tasks = []
        for fam in sorted({e["family"] for e in self.episodes}, key=lambda f: (_order(f), f)):
            eps = [e for e in self.episodes if e["family"] == fam]
            refs = [e["ref"] for e in eps if e["ref"] is not None]
            tps = [e["tp"] for e in eps if e["tp"] is not None]
            tasks.append({"family": fam, "n": len(eps), "k": sum(e["success"] for e in eps),
                          "mean_tp": sum(tps) / len(tps) if tps else None,
                          "ref_n": len(refs), "ref_k": sum(r["success"] for r in refs),
                          "stages": STAGES.get(fam, []),
                          "contact_sheet": f"videos/contact_{fam}.png"
                          if (self.root / "videos" / f"contact_{fam}.png").exists() else None})
        overall = self.run_info.get("overall") or {}
        logs = sorted(p.name for p in (self.root / "logs").glob("*") if p.is_file() and p.stat().st_size > 0)
        return {"name": self.name, "status": self.status, "replan": self.replan,
                "n": len(self.episodes), "k": sum(e["success"] for e in self.episodes), "tasks": tasks,
                "ckpt": _short_uri(self.run_info.get("checkpoint_uri")),
                "policy": (self.server.get("policy") or {}).get("name") or self.server.get("config"),
                "server_cameras": self.server.get("cameras"),
                "score": _num(overall.get("score")), "overall": {k: _num(v) for k, v in overall.items()},
                "partial": self.run_info.get("partial"), "logs": logs,
                "recorded": sum(e["recorded"] for e in self.episodes),
                "videos": sum(e["video"] is not None for e in self.episodes)}

    def series(self, e: dict) -> dict:
        """Per-frame arrays of one recorded episode as JSON-ready lists; row i = env step t0 + i (see module doc)."""
        rec = e["_rec"]
        if rec is None:
            return {"frames": 0}
        s = self.stores[e["_store"]]
        a, n = int(rec["start"]), int(rec["length"])
        out = {"frames": n, "t0": e["t0"], "arrays": s.names(),
               "video_cameras": [c for c in VIDEO_CAMS if c in s.meta.get("cameras", [])] or s.meta.get("cameras")}

        def get(name):
            arr = s.array(name)
            return None if arr is None else np.asarray(arr[a:a + n], np.float64)

        def col(x, nd=5):
            return [round(float(v), nd) if math.isfinite(v) else None for v in x]

        act, sg, see = get("actions"), get("state_gripper"), get("state_ee")
        if act is not None and act.ndim == 2 and act.shape[1] >= 14:
            # [L dpos(3), L drotvec(3), R dpos(3), R drotvec(3), L grip, R grip] (0 = open, 1 = close)
            out["grip_cmd"] = [col(act[:, 12]), col(act[:, 13])]
            out["act_trans"] = [col(np.linalg.norm(act[:, p:p + 3], axis=1)) for p in (0, 6)]  # m per step
            out["act_rot"] = [col(np.linalg.norm(act[:, p:p + 3], axis=1)) for p in (3, 9)]  # rad per step
        if sg is not None and sg.ndim == 2:
            out["grip_state"] = [col(sg[:, j]) for j in range(sg.shape[1])]  # finger opening: 1 = open, 0 = shut
        if see is not None and see.ndim == 2 and see.shape[1] >= 12:
            out["ee_pos"] = [[col(see[:, 6 * arm + j]) for j in range(3)] for arm in range(2)]  # world m, per arm
        sf = get("stage_flags")
        if sf is not None and sf.ndim == 2:
            J = min(e["stage_count"], sf.shape[1])
            out["stage_flags"] = [col(sf[:, j], 0) for j in range(J)]
            out["stage_first"] = [int(h[0]) if len(h) else None for h in (np.flatnonzero(sf[:, j] > 0.5)
                                                                          for j in range(J))]
        mr = get("m_run")
        if mr is not None and mr.ndim == 2 and mr.shape[1] == len(METRIC13):
            out["events"] = {k: col(mr[:, METRIC13.index(k)], 3) for k in ("scc", "ecc", "sc")}
        for name in ("pred_success", "pred_completion"):
            p = get(name)
            if p is not None and np.isfinite(p).any():
                out[name] = col(p.reshape(len(p), -1)[:, 0], 4)
        p = get("pred_stage")
        if p is not None and p.ndim == 2 and np.isfinite(p).any():
            out["pred_stage"] = [col(p[:, j], 4) for j in range(min(e["stage_count"], p.shape[1]))]
        return out


class Cache:
    """Parsed runs under `root`, reloaded when a run's files change."""

    def __init__(self, root: Path, reference: Reference):
        self.root, self.reference = root, reference
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()

    def names(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir()
                      if p.is_dir() and RUN_RE.match(p.name)
                      and any((p / f).exists() for f in ("episodes.jsonl", "stores", "status.json")))

    def get(self, name: str) -> Run | None:
        if not RUN_RE.match(name) or not (self.root / name).is_dir():
            return None
        with self._lock:
            r = self._runs.get(name)
            if r is None or r._stamp() != r.mtime:
                r = self._runs[name] = Run(self.root / name, self.reference)
            return r


# ── HTTP ──────────────────────────────────────────────────────────────────────
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".json": "application/json", ".jsonl": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8",
        ".err": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8",
        ".mp4": "video/mp4", ".gif": "image/gif", ".png": "image/png", ".svg": "image/svg+xml"}
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class Handler(BaseHTTPRequestHandler):
    server_version = "rbe-viewer/1"
    protocol_version = "HTTP/1.1"  # keep-alive: the video element issues many range requests
    cache: Cache  # set in serve()

    def log_message(self, fmt, *args):  # errors only
        if len(args) > 1 and str(args[1]).startswith(("4", "5")) and str(args[1]) != "416":
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def _send(self, status, ctype: str, body: bytes, headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status=200):
        body = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
        self._send(status, "application/json", body, {"Cache-Control": "no-store"})

    def _error(self, status, msg):
        self._json({"error": msg}, status)

    def _file(self, path: Path):
        """A file, with single-range requests answered 206 (the video element seeks with them)."""
        try:
            st = path.stat()
        except OSError:
            return self._error(404, "not found")
        size = st.st_size
        ctype = MIME.get(path.suffix.lower(), "application/octet-stream")
        start, end, status = 0, size - 1, HTTPStatus.OK
        rng = self.headers.get("Range")
        if rng:
            m = RANGE_RE.match(rng.strip())
            if not m or not (m[1] or m[2]):  # multi-range or malformed: not supported
                return self._range_error(size)
            if m[1]:
                start = int(m[1])
                end = min(int(m[2]), size - 1) if m[2] else size - 1
            else:  # suffix range: the last N bytes
                start = max(0, size - int(m[2]))
            if start >= size or start > end or (not m[1] and int(m[2]) == 0):
                return self._range_error(size)
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Last-Modified", self.date_time_string(int(st.st_mtime)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _range_error(self, size):
        self._send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "text/plain", b"", {"Content-Range": f"bytes */{size}"})

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        parts = [urllib.parse.unquote(p) for p in url.path.split("/") if p]
        q = urllib.parse.parse_qs(url.query)
        try:
            if not parts or parts == ["index.html"] or parts[0] in ("episode", "compare"):
                return self._file(STATIC / "index.html")
            if parts[0] == "static" and len(parts) == 2 and re.match(r"^[\w-]+\.(js|css|html|svg)$", parts[1]):
                return self._file(STATIC / parts[1])
            if parts[0] == "files" and len(parts) >= 3:
                run = self.cache.get(parts[1])
                if run is None:
                    return self._error(404, "no such run")
                base = run.root.resolve()
                path = (base / "/".join(parts[2:])).resolve()
                if base not in path.parents or not path.is_file():
                    return self._error(404, "not found")
                return self._file(path)
            if parts[0] == "api":
                return self._api(parts[1:], q)
            if parts == ["favicon.ico"]:
                self.send_response(HTTPStatus.NO_CONTENT)
                return self.end_headers()
            return self._error(404, "not found")
        except (BrokenPipeError, ConnectionResetError):  # the browser dropped a range it no longer needs
            self.close_connection = True

    def _api(self, parts, q):
        c = self.cache
        if parts == ["names"]:
            return self._json({"runs": c.names()})
        if parts == ["runs"]:
            runs = [r.overview() for r in map(c.get, c.names()) if r is not None]
            return self._json({"root": str(c.root), "runs": runs, "tasks": list(TASK_ORDER), "stages": STAGES,
                               "reference": str(c.reference.path) if c.reference.path else None,
                               "reference_n": len(c.reference.by_seed)})
        if len(parts) == 2 and parts[0] == "run":
            r = c.get(parts[1])
            if r is None:
                return self._error(404, "no such run")
            return self._json({**r.overview(), "episodes": [r.public(e) for e in r.episodes]})
        if len(parts) == 4 and parts[0] == "episode":
            r = c.get(parts[1])
            if r is None:
                return self._error(404, f"no run {parts[1]!r}")
            try:
                seed, rep = int(parts[3]), int((q.get("repeat") or ["0"])[0])
            except ValueError:
                return self._error(400, "bad seed")
            e = r.find(parts[2], seed, rep)
            if e is None:
                return self._error(404, f"run {r.name} has no {parts[2]} seed {seed}")
            i = r.episodes.index(e)
            nb = {"prev": r.episodes[i - 1] if i > 0 else None,
                  "next": r.episodes[i + 1] if i + 1 < len(r.episodes) else None}
            return self._json({"run": r.name, "episode": r.public(e), "stages": STAGES.get(e["family"], []),
                               "server_cameras": r.server.get("cameras"),
                               "neighbours": {k: v and {"family": v["family"], "seed": v["seed"], "repeat": v["repeat"]}
                                              for k, v in nb.items()},
                               "series": r.series(e)})
        return self._error(404, "unknown api")


def serve(root: Path, port: int, reference: Reference) -> None:
    Handler.cache = Cache(root, reference)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    names = Handler.cache.names()
    print(f"serving {len(names)} run(s) from {root}: {', '.join(names) or '(none; run `sync` first)'}", flush=True)
    print(f"π0.5 reference: {reference.path} ({len(reference.by_seed)} episodes)", flush=True)
    print(f"open http://localhost:{port}/", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main():
    env = load_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync", help="download runs from S3 (no store camera images)")
    s.add_argument("runs", nargs="*")
    s.add_argument("--all", action="store_true", help="every run under $ROBORL_S3/vla/eval/")
    s.add_argument("--root", type=Path, default=default_root(env))
    ls = sub.add_parser("list", help="runs on S3 and which are local")
    ls.add_argument("--root", type=Path, default=default_root(env))
    v = sub.add_parser("serve", help="serve the viewer on 127.0.0.1")
    v.add_argument("--port", type=int, default=8790)
    v.add_argument("--root", type=Path, default=default_root(env))
    v.add_argument("--reference", type=Path, default=REPO.parent / "runs/l0_eval/episodes.jsonl",
                   help="π0.5 reference episodes.jsonl (default: ~/code/learnrl/runs/l0_eval/episodes.jsonl)")
    a = p.parse_args()
    root = a.root.expanduser()
    if a.cmd == "sync":
        runs = remote_runs(env) if a.all else a.runs
        if a.all:
            print(f"{len(runs)} run(s) on S3: {', '.join(runs)}", flush=True)
        if not runs:
            sys.exit("name one or more runs, or --all")
        sync(runs, root, env)
    elif a.cmd == "list":
        local = set(Cache(root, Reference(None)).names())
        for r in remote_runs(env):
            print(f"{'local' if r in local else '     '}  {r}")
    else:
        serve(root, a.port, Reference(a.reference.expanduser()))


if __name__ == "__main__":
    main()
