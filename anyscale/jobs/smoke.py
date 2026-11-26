"""Anyscale smoke test: what the node has, whether MuJoCo renders on its GPU (EGL) or only on the CPU (OSMesa), and
whether the job can write to the project's S3 prefix. The result is printed and written to $ROBORL_S3/smoke/<utc>.json.

Why: on the home PC MuJoCo renders on the CPU (WSL llvmpipe), which caps RL data collection at ~140-400 episodes/h
(tab "RoboEval 10"). A cloud GPU that renders through EGL would lift that cap.
"""
import datetime as dt
import glob
import json
import os
import platform
import subprocess
import sys

XML = """<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 .1" rgba=".8 .8 .8 1"/>
<body pos="0 0 .2"><freejoint/><geom type="box" size=".05 .05 .05" rgba="1 .4 .2 1"/></body>
<camera name="c" pos="0 -1 .6" xyaxes="1 0 0 0 .5 1"/></worldbody></mujoco>"""

BENCH = """
import json, os, sys, time
import mujoco
m = mujoco.MjModel.from_xml_string(sys.argv[1]); d = mujoco.MjData(m); res, n = int(sys.argv[2]), 300
r = mujoco.Renderer(m, res, res)
try:
    from OpenGL import GL
    gl = GL.glGetString(GL.GL_RENDERER).decode()
except Exception as e:
    gl = f"unknown ({type(e).__name__})"
for _ in range(10):
    mujoco.mj_step(m, d); r.update_scene(d, "c"); r.render()
t = time.perf_counter()
for _ in range(n):
    mujoco.mj_step(m, d); r.update_scene(d, "c"); img = r.render()
print(json.dumps({"fps": round(n / (time.perf_counter() - t), 1), "gl_renderer": gl, "mean_pixel": float(img.mean())}))
"""


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({type(e).__name__})"


def render(backend: str, res: int) -> dict:
    try:
        p = subprocess.run([sys.executable, "-c", BENCH, XML, str(res)], capture_output=True, text=True, timeout=300,
                           env={**os.environ, "MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend})
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return {"error": f"exit {p.returncode}", "stdout": p.stdout[-300:], "stderr": p.stderr[-600:]}


out = {
    "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ"),
    "python": platform.python_version(),
    "cpus": os.cpu_count(),
    "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
    "nvidia_driver_capabilities": os.environ.get("NVIDIA_DRIVER_CAPABILITIES"),
    "egl_vendor_files": sorted(glob.glob("/usr/share/glvnd/egl_vendor.d/*")),
    "libegl_nvidia": sorted(glob.glob("/usr/lib/x86_64-linux-gnu/libEGL_nvidia*")),
    "git_commit": os.environ.get("GIT_COMMIT"),
}
out["render"] = {f"{b}_{r}px": render(b, r) for b, r in [("egl", 128), ("egl", 256), ("osmesa", 128)]}

s3 = os.environ.get("ROBORL_S3", "")
if s3.startswith("s3://"):
    import boto3

    bucket, _, prefix = s3[5:].partition("/")
    key = f"{prefix.rstrip('/')}/smoke/{out['utc']}.json"
    try:
        boto3.client("s3").put_object(Bucket=bucket, Key=key, Body=json.dumps(out, indent=1).encode())
        out["s3_write"] = f"ok: s3://{bucket}/{key}"
    except Exception as e:  # noqa: BLE001
        out["s3_write"] = f"failed: {type(e).__name__}: {e}"[:300]
print("SMOKE_RESULT " + json.dumps(out))
