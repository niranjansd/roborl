"""File a report tab with cache-proof figure links (system python3 -I).

    python3 -I publish_tab.py <report.md> "<tab name>" [--project learnrl]

The Command Center serves figures from /api/file?path=... with `Cache-Control: max-age=3600`, so a figure that a
script overwrites at the same path keeps showing its old version for up to an hour. This copies every referenced
figure to <dir>/_v/<stem>.<content hash><ext> and files the tab with those links: a changed figure gets a new URL, an
unchanged one keeps its URL (and its cache). The source markdown keeps the plain paths that the figure scripts write,
and older copies of each figure in _v/ are removed.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path

LINK = re.compile(r"(/api/file\?path=)([^)\s\"]+)")


def versioned(path: Path) -> Path:
    h = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    vdir = path.parent / "_v"
    vdir.mkdir(exist_ok=True)
    dest = vdir / f"{path.stem}.{h}{path.suffix}"
    if not dest.exists():
        shutil.copy2(path, dest)
    for old in vdir.glob(f"{path.stem}.*{path.suffix}"):  # earlier versions of this figure
        if old != dest and re.fullmatch(rf"{re.escape(path.stem)}\.[0-9a-f]{{10}}{re.escape(path.suffix)}", old.name):
            old.unlink()
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("md")
    ap.add_argument("name")
    ap.add_argument("--project", default="learnrl")
    a = ap.parse_args()
    text = Path(a.md).read_text()
    changed = []

    def sub(m):
        p = Path(urllib.parse.unquote(m.group(2)))
        if not p.is_file():
            sys.exit(f"missing figure: {p}")
        v = versioned(p)
        changed.append((p.name, v.name))
        return m.group(1) + str(v)

    out = LINK.sub(sub, text)
    cc = os.path.expanduser("~/.commandcenter/bin/cc-note")
    r = subprocess.run([cc, "--project", a.project, "--to", "report", "--name", a.name, "--set", "-"], input=out,
                       text=True, capture_output=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    for src, dst in changed:
        print(f"  {src} -> _v/{dst}")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
