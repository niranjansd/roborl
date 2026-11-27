#!/usr/bin/env bash
# Start the learn-in-public studio on http://localhost:8791/ (studio/server.py). Creates its venv on first use.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROBORL=$(dirname "$HERE")
PY=$HERE/.venv/bin/python
if [ ! -x "$PY" ]; then
  echo "studio: creating $HERE/.venv" >&2
  uv venv "$HERE/.venv" --python 3.12 -q
  VIRTUAL_ENV=$HERE/.venv uv pip install -q numpy pillow matplotlib opencv-python-headless imageio-ffmpeg
fi
cd "$ROBORL"
exec "$PY" -m studio.server "$@"
