"""Learn-in-public studio: a local web app that turns the project's work into postable visuals and short text.

    cd ~/code/learnrl/roborl && studio/studio.sh            # = studio/.venv/bin/python -m studio.server --port 8791
    then open http://localhost:8791/  (WSL2 forwards localhost to Windows)

Tabs are plug-ins. Each tab is a Python module studio/tabs/<id>.py plus a script studio/static/tabs/<id>.js:

    # studio/tabs/<id>.py
    TAB = {"id": "<id>", "title": "Clips", "order": 10, "blurb": "one line for the header tooltip"}
    ROUTES = {("GET", "catalog"): catalog, ("POST", "render"): render}   # /api/<id>/catalog, /api/<id>/render
    def catalog(req: Request) -> dict | list | FileResponse: ...     # JSON-serialisable result, or a file
    def render(req: Request): return {"job": JOBS.submit(fn, ..., title="...")}   # long work -> a job

    // studio/static/tabs/<id>.js
    Studio.registerTab({id: "<id>", mount(el, ctx) { ... }});

Core endpoints (this file):
    GET  /                          the app shell (static/index.html)
    GET  /static/<path>             app assets, tab scripts under static/tabs/
    GET  /media?path=<abs path>     any file under ~/data/learnrl or ~/code/learnrl/runs (videos seek: HTTP Range)
    GET  /exports/<name>            a finished export
    GET  /api/tabs                  the registered tabs (id, title, order, blurb)
    GET  /api/settings              handle, footer text, default theme;  POST /api/settings to change them
    GET  /api/jobs                  recent jobs;  GET /api/jobs/<id>: one job (state, progress, message, result)
    GET  /api/exports               the export library, newest first;  POST /api/exports/delete {"id": name}

The server binds 127.0.0.1 only. A tab module that fails to import is skipped with its error shown in /api/tabs, so one
broken tab never takes the app down.
"""
from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import re
import sys
import traceback
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__ in (None, ""):  # `python studio/server.py`: make `studio` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "studio"

from studio import common  # noqa: E402
from studio.common import EXPORTS, JOBS, STATIC, FileResponse, HTTPError, Request  # noqa: E402

MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".json": "application/json", ".jsonl": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8",
        ".txt": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8", ".mp4": "video/mp4",
        ".gif": "image/gif", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
        ".webp": "image/webp", ".webm": "video/webm"}
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def load_tabs() -> tuple[dict, list]:
    """Import every studio/tabs/*.py; returns ({id: module}, [tab descriptors incl. import errors])."""
    import studio.tabs as pkg
    mods, desc = {}, []
    for info in pkgutil.iter_modules(pkg.__path__):
        if info.name.startswith("_"):
            continue
        try:
            m = importlib.import_module(f"studio.tabs.{info.name}")
            t = dict(getattr(m, "TAB", {}))
            t.setdefault("id", info.name)
            t.setdefault("title", info.name.title())
            t.setdefault("order", 50)
            mods[t["id"]] = m
            desc.append({**t, "js": (STATIC / "tabs" / f"{t['id']}.js").is_file()})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            desc.append({"id": info.name, "title": info.name, "order": 999, "error": f"{type(e).__name__}: {e}"})
    desc.sort(key=lambda t: (t["order"], t["id"]))
    return mods, desc


class Handler(BaseHTTPRequestHandler):
    server_version = "roborl-studio/1"
    protocol_version = "HTTP/1.1"
    tabs: dict = {}
    tab_desc: list = []

    def log_message(self, fmt, *args):
        if len(args) > 1 and str(args[1]).startswith(("4", "5")) and str(args[1]) != "416":
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # responses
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
        body = json.dumps(obj, separators=(",", ":"), default=str).encode()
        self._send(status, "application/json", body, {"Cache-Control": "no-store"})

    def _error(self, status, msg):
        self._json({"error": msg}, status)

    def _file(self, path: Path, ctype: str | None = None, download: str | None = None):
        try:
            st = path.stat()
        except OSError:
            return self._error(404, "not found")
        size = st.st_size
        ctype = ctype or MIME.get(path.suffix.lower(), "application/octet-stream")
        start, end, status = 0, size - 1, HTTPStatus.OK
        rng = self.headers.get("Range")
        if rng:
            m = RANGE_RE.match(rng.strip())
            if not m or not (m[1] or m[2]):
                return self._send(416, "text/plain", b"", {"Content-Range": f"bytes */{size}"})
            if m[1]:
                start = int(m[1])
                end = min(int(m[2]), size - 1) if m[2] else size - 1
            else:
                start = max(0, size - int(m[2]))
            if start >= size or start > end:
                return self._send(416, "text/plain", b"", {"Content-Range": f"bytes */{size}"})
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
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

    # routing
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _route(self, method: str):
        url = urllib.parse.urlsplit(self.path)
        parts = [urllib.parse.unquote(p) for p in url.path.split("/") if p]
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if method == "GET" and (not parts or parts == ["index.html"]):
                return self._file(STATIC / "index.html")
            if method == "GET" and parts[0] == "static" and len(parts) >= 2:
                path = (STATIC / "/".join(parts[1:])).resolve()
                if STATIC.resolve() not in path.parents or not path.is_file():
                    return self._error(404, "not found")
                return self._file(path)
            if method == "GET" and parts == ["media"]:
                path = Path(q.get("path", ""))
                if not path.is_absolute() or not common.media_allowed(path):
                    return self._error(404, "not found or not under a media root")
                return self._file(path.resolve(), download=path.name if q.get("download") else None)
            if method == "GET" and parts[0] == "exports" and len(parts) == 2:
                if "/" in parts[1] or parts[1].startswith("."):
                    return self._error(404, "not found")
                return self._file(EXPORTS / parts[1], download=parts[1] if q.get("download") else None)
            if parts == ["favicon.ico"]:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                return self.end_headers()
            if parts and parts[0] == "api":
                body = {}
                if method == "POST":
                    n = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(n) if n else b""
                    body = json.loads(raw) if raw.strip() else {}
                return self._api(method, parts[1:], q, body)
            return self._error(404, "not found")
        except HTTPError as e:
            return self._error(e.code, e.msg)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._error(500, f"{type(e).__name__}: {e}")

    def _api(self, method, parts, q, body):
        if not parts:
            raise HTTPError(404, "unknown api")
        head = parts[0]
        if head == "tabs" and method == "GET":
            return self._json({"tabs": self.tab_desc})
        if head == "settings":
            if method == "POST":
                return self._json(common.save_settings(body))
            return self._json(common.settings())
        if head == "jobs":
            if len(parts) == 1:
                return self._json({"jobs": JOBS.recent()})
            j = JOBS.get(parts[1])
            if j is None:
                raise HTTPError(404, "no such job")
            return self._json(j)
        if head == "exports":
            if method == "POST" and parts[1:] == ["delete"]:
                return self._json({"deleted": common.delete_export(str(body.get("id", "")))})
            return self._json({"exports": common.list_exports(), "dir": str(EXPORTS)})
        mod = self.tabs.get(head)
        if mod is None:
            raise HTTPError(404, f"no tab {head!r}")
        route = parts[1] if len(parts) > 1 else ""
        fn = getattr(mod, "ROUTES", {}).get((method, route))
        if fn is None:
            raise HTTPError(404, f"tab {head!r} has no {method} {route!r}")
        res = fn(Request(method=method, parts=parts[2:], query=q, body=body))
        if isinstance(res, FileResponse):
            return self._file(Path(res.path), res.ctype)
        return self._json(res)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8791)
    a = p.parse_args()
    Handler.tabs, Handler.tab_desc = load_tabs()
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    httpd.daemon_threads = True
    ok = [t["id"] for t in Handler.tab_desc if "error" not in t]
    bad = [f"{t['id']} ({t['error']})" for t in Handler.tab_desc if "error" in t]
    print(f"studio: tabs {', '.join(ok) or '(none)'}" + (f"; FAILED {', '.join(bad)}" if bad else ""), flush=True)
    print(f"exports go to {EXPORTS}", flush=True)
    print(f"open http://localhost:{a.port}/", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
