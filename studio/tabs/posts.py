"""Posts: a library of draft social posts, stored in ~/data/learnrl/studio/posts.json (common.POSTS_FILE).

    GET  /api/posts/list                 {"posts": [...], "file": path}; ?status=draft|posted filters
    POST /api/posts/save   {"post": {...}}            create (no id) or update one post; returns it
    POST /api/posts/new    {"kind": "single"}         a blank draft
    POST /api/posts/duplicate {"id"}                  a copy, as a draft
    POST /api/posts/delete {"id"}
    POST /api/posts/mark   {"id", "status": "posted"|"draft", "posted_on": "YYYY-MM-DD"?}   records the date
    POST /api/posts/split  {"text", "limit": 280}     thread chunks, each ≤ limit incl. the " i/n" suffix
    POST /api/posts/count  {"text"}                   characters per platform (X, Bluesky, Threads, LinkedIn)
    POST /api/posts/reseed                            add back any seed draft whose id is missing

A post: {id, title, text, kind: single|thread|long, media: [export ids], suggested_visual, status: draft|posted,
posted_on, created, updated, source: [notebook files the facts came from]}. In a thread, a line of --- forces a break.

The file is written atomically (temp file + fsync + rename) under a lock, with the previous version kept as .bak. On
first run, if the file does not exist, it is seeded from studio/posts_seed.json (in git).
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

from studio import posts_text
from studio.common import POSTS_FILE, HTTPError, Request

TAB = {"id": "posts", "title": "Posts", "order": 50,
       "blurb": "Draft posts: per-platform counters, thread splitter, media from the Library"}

SEED_FILE = Path(__file__).resolve().parents[1] / "posts_seed.json"
KINDS = ("single", "thread", "long")
STATUSES = ("draft", "posted")
_LOCK = threading.RLock()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _clean(d: dict, base: dict | None = None) -> dict:
    """Normalise one post (types, allowed values); fields missing from d keep base's values."""
    b = dict(base or {})
    p = {
        "id": str(d.get("id") or b.get("id") or f"p-{uuid.uuid4().hex[:8]}"),
        "title": str(d.get("title", b.get("title", "")))[:300],
        "text": str(d.get("text", b.get("text", ""))),
        "kind": d.get("kind", b.get("kind", "single")),
        "media": d.get("media", b.get("media", [])),
        "suggested_visual": str(d.get("suggested_visual", b.get("suggested_visual", "")) or ""),
        "status": d.get("status", b.get("status", "draft")),
        "posted_on": d.get("posted_on", b.get("posted_on")),
        "created": b.get("created") or d.get("created") or _now(),
        "updated": d.get("updated") or b.get("updated") or _now(),
        "source": d.get("source", b.get("source", [])),
    }
    if p["kind"] not in KINDS:
        p["kind"] = "single"
    if p["status"] not in STATUSES:
        p["status"] = "draft"
    if isinstance(p["source"], str):
        p["source"] = [s.strip() for s in p["source"].splitlines() if s.strip()]
    p["source"] = [str(s) for s in (p["source"] or []) if str(s).strip()]
    p["media"] = [str(m) for m in (p["media"] or []) if isinstance(m, str) and m and "/" not in m]
    if p["status"] == "draft":
        p["posted_on"] = None
    elif not p["posted_on"]:
        p["posted_on"] = time.strftime("%Y-%m-%d")
    return p


def _seed() -> list[dict]:
    try:
        data = json.loads(SEED_FILE.read_text())
    except (OSError, ValueError):
        return []
    posts = data.get("posts", data) if isinstance(data, dict) else data
    return [_clean(p) for p in posts if isinstance(p, dict)]


def _write(posts: list[dict]) -> None:
    POSTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = POSTS_FILE.with_name(f".{POSTS_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    body = json.dumps({"version": 1, "updated": _now(), "posts": posts}, indent=1, ensure_ascii=False)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    if POSTS_FILE.exists():
        shutil.copy2(POSTS_FILE, POSTS_FILE.with_name(POSTS_FILE.name + ".bak"))
    os.replace(tmp, POSTS_FILE)


def _read() -> list[dict]:
    with _LOCK:
        if not POSTS_FILE.exists():
            posts = _seed()
            _write(posts)
            return posts
        try:
            data = json.loads(POSTS_FILE.read_text(encoding="utf-8"))
        except ValueError as e:
            raise HTTPError(500, f"{POSTS_FILE} is not valid JSON ({e}); the previous version is {POSTS_FILE}.bak")
        posts = data.get("posts", []) if isinstance(data, dict) else data
        return [_clean(p, p) for p in posts if isinstance(p, dict)]


def _find(posts: list[dict], pid) -> int:
    for i, p in enumerate(posts):
        if p["id"] == str(pid):
            return i
    raise HTTPError(404, f"no post {pid!r}")


def list_posts(req: Request):
    posts = _read()
    st = req.q("status")
    if st in STATUSES:
        posts = [p for p in posts if p["status"] == st]
    return {"posts": posts, "file": str(POSTS_FILE)}


def save(req: Request):
    d = req.body.get("post")
    if not isinstance(d, dict):
        raise HTTPError(400, 'body: {"post": {...}}')
    with _LOCK:
        posts = _read()
        d = {k: v for k, v in d.items() if k not in ("created", "updated")}
        if d.get("id") and any(p["id"] == str(d["id"]) for p in posts):
            i = _find(posts, d["id"])
            posts[i] = _clean({**d, "updated": _now()}, posts[i])
            out = posts[i]
        else:
            out = _clean({**d, "updated": _now()})
            posts.insert(0, out)
        _write(posts)
    return out


def new(req: Request):
    kind = req.body.get("kind") if req.body.get("kind") in KINDS else "single"
    with _LOCK:
        posts = _read()
        p = _clean({"title": "Untitled draft", "kind": kind})
        posts.insert(0, p)
        _write(posts)
    return p


def duplicate(req: Request):
    with _LOCK:
        posts = _read()
        src = posts[_find(posts, req.body.get("id"))]
        p = _clean({**src, "id": None, "title": (src["title"] + " (copy)").strip(), "status": "draft",
                    "posted_on": None, "created": None, "updated": None})
        p["created"] = p["updated"] = _now()
        posts.insert(posts.index(src), p)
        _write(posts)
    return p


def delete(req: Request):
    with _LOCK:
        posts = _read()
        i = _find(posts, req.body.get("id"))
        gone = posts.pop(i)
        _write(posts)
    return {"deleted": gone["id"]}


def mark(req: Request):
    status = req.body.get("status", "posted")
    if status not in STATUSES:
        raise HTTPError(400, "status: posted | draft")
    with _LOCK:
        posts = _read()
        i = _find(posts, req.body.get("id"))
        on = (req.body.get("posted_on") or time.strftime("%Y-%m-%d")) if status == "posted" else None
        posts[i] = _clean({"status": status, "posted_on": on, "updated": _now()}, posts[i])
        _write(posts)
    return posts[i]


def split(req: Request):
    text = str(req.body.get("text", ""))
    limit = max(50, min(10000, int(req.body.get("limit") or 280)))
    chunks = posts_text.split_thread(text, limit)
    return {"chunks": [{"text": c, "x": posts_text.x_len(c)} for c in chunks], "limit": limit,
            "single": len(chunks) == 1 and not posts_text.BREAK_RE.search(text)}


def count(req: Request):
    return posts_text.counts(str(req.body.get("text", "")))


def reseed(req: Request):
    with _LOCK:
        posts = _read()
        have = {p["id"] for p in posts}
        added = []
        prev = None  # put each restored draft right after the seed draft that precedes it
        for p in _seed():
            if p["id"] in have:
                prev = p["id"]
                continue
            at = next((i + 1 for i, q in enumerate(posts) if q["id"] == prev), len(posts)) if prev else \
                next((i for i, q in enumerate(posts) if q["id"].startswith("seed-")), len(posts))
            posts.insert(at, p)
            added.append(p)
            prev = p["id"]
        _write(posts)
    return {"added": [p["id"] for p in added]}


ROUTES = {
    ("GET", "list"): list_posts,
    ("POST", "save"): save,
    ("POST", "new"): new,
    ("POST", "duplicate"): duplicate,
    ("POST", "delete"): delete,
    ("POST", "mark"): mark,
    ("POST", "split"): split,
    ("POST", "count"): count,
    ("POST", "reseed"): reseed,
}
