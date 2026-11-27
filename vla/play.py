"""Watch the VLA drive a RoboEval bimanual task live in a MuJoCo viewer, and poke at it. CPU only.

Usually started by vla/play.sh, which also starts the policy server (vla/serve.py) on a free port:

    vla/play.sh <ckpt dir | s3://.../<run>/<ckpt>/ | <run>/<ckpt> | stub | random> [task] [seed] [play.py flags]

By hand (two terminals; the server in the torch venv, this viewer in RoboEvalSolution's simulator venv):

    cd ~/code/learnrl/roborl && CUDA_VISIBLE_DEVICES= ../.venv-vla/bin/python -I vla/serve.py --ckpt <dir> --device cpu \\
        --host 127.0.0.1 --port 8765
    cd ~/code/learnrl/RoboEvalSolution && CUDA_VISIBLE_DEVICES= DISPLAY=:0 .venv-sim/bin/python \\
        ../roborl/vla/play.py --server ws://127.0.0.1:8765 --task LiftPot --seed 3

What you see
  * The scene of one task at one seed, built exactly like the evaluation (rollout.py: make_interface + the official
    make_env, ee-delta actions at 20 Hz, head + wrist cameras at 256 px; replan 8, keep 0, grippers binarised at 0.5).
  * The predicted 30-step action chunk, drawn as the path each gripper's fingertip centre is commanded to follow
    (the chunk moves the wrist flange, which sits inside the hand: each step's predicted flange pose, position and
    rotation, is applied to the fixed flange->fingertip offset of 0.1034 m; see EEKin / Plan.path):
      cyan = LEFT arm, orange = RIGHT arm. Thick and bright = the first `replan` steps (the ones that will run);
      faint = the tail the policy throws away when it replans. Yellow ball = the replan point. Waypoint balls are
      white where the chunk commands the gripper open and red where it commands it closed.
      Thin lines in the same colours = the K-1 alternative chunks from other flow-matching noise (one shared VLM
      pass): their spread is the model's uncertainty; separate bundles are separate modes.
      White line = where the fingertip actually went during this chunk (measured). The drawn path is exact for the
      commanded pose (forward kinematics of the joint targets: verified to 0.04 mm); the real fingers trail it by
      ~1 cm (PD tracking lag and gravity sag), the "path err" overlay row.
  * The overlay: task, instruction (and the override), env step / budget, chunk, replan, inference time,
    "thinking..." while the policy runs, the task's sub-goal flags, progress, success, and how far the realised
    motion was from the drawn path. Bottom right (F10): the three 256 px images the policy saw at its last call.
  * Under software GL the viewer casts no shadows (3x faster frames; --viewer-shadows); the policy's cameras keep the
    model's lighting (they render in their own process from their own copy of the model).

Controls. MuJoCo's viewer binds nearly every letter (render / visual flags: R reflection, S shadow, T transparency,
I inertia, K skybox, ...), [ ] (cycle cameras), 0-5 (geom groups) and Backspace (its Reset), so the play keys are
ones it leaves free (Space, N, arrows, Enter, = and -, F9-F12 do nothing in a passive viewer):
  Space        run / pause                    N            next chunk: run to the next replan point, then pause
  Backspace    reset (same seed)              Left/Right   previous / next seed
  Up/Down      next / previous task           Enter        cycle the instruction override (task B's words, A's scene)
  + (=) / -    replan interval up / down      F9           show / hide the K alternative chunks
  F10          camera inset on / off          F12          save the episode (mp4 + npz) to ~/data/learnrl/vla_play/
  Mouse: left-drag orbit, right-drag pan, scroll zoom; double-click an object to select it, then Ctrl+right-drag to
  pull it (Ctrl+left-drag to twist). The pull acts while the episode runs: the physics is frozen while the policy
  thinks, exactly as in the evaluation. Tab shows MuJoCo's own panel (its letter keys toggle render flags).

Seeds: a seed below 100000 is an evaluation episode index: seed = 100000 * (1 + task index) + i, exactly what
anyscale/jobs/eval_vla.sh rolls out (rollout.py --seed-start 100000 --tasks all), so a failure in an eval's
episodes.jsonl can be replayed here. A seed >= 100000 is used as is. The scene (initial state) is then identical;
the actions are not, because the flow's noise differs. Here the noise is seeded per (seed, call), so a reset replays
the same episode, and an instruction swap keeps the noise (only the words change).

--headless --steps N: the same loop without a window: renders a free camera with the paths offscreen to PNGs under
~/data/learnrl/vla_play/headless/ and prints timings and the path-vs-realised tracking errors.

GPU rule: the local GPU drives the Windows display. Nothing here touches it: CUDA is hidden, and the viewer and the
policy cameras render with Mesa's llvmpipe (software GL) unless --gpu-render. The cameras render through EGL as in
rollout.py; with the window open they render in a child process (camera rendering next to the viewer's GLX thread
hangs Mesa in one process), which gets the sim state per policy call. llvmpipe uses LP_NUM_THREADS=8 by default.
PLAY_PROFILE=1 prints where the viewer loop's time goes; kill -USR1 <pid> dumps every thread's stack.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # the sim is single-threaded numpy (as in rollout.py); before numpy loads
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # roborl
OUT_DIR = Path.home() / "data" / "learnrl" / "vla_play"
VARIATION = "PositionAndOrientation"
EVAL_SEED_START = 100_000  # anyscale/jobs/eval_vla.sh SEED_START; seed = start + task_index * 100000 + i
HZ = 20
HORIZON_DEFAULT = 30
INSET_CAMS = ("head", "left_wrist", "right_wrist")

# GLFW key codes (what the viewer's key_callback receives)
K_SPACE, K_N, K_ENTER, K_KP_ENTER, K_BACKSPACE = 32, 78, 257, 335, 259
K_RIGHT, K_LEFT, K_DOWN, K_UP = 262, 263, 264, 265
K_EQUAL, K_MINUS, K_KP_ADD, K_KP_SUB = 61, 45, 334, 333
K_F9, K_F10, K_F12 = 298, 299, 301

KEYS_HELP = (
    ("Space", "run / pause"), ("N", "next chunk, then pause"), ("Backspace", "reset (same seed)"),
    ("Left/Right", "previous / next seed"), ("Up/Down", "next / previous task"),
    ("Enter", "cycle instruction override"), ("+ / -", "replan interval"), ("F9", "alternative chunks on/off"),
    ("F10", "policy cameras on/off"), ("F12", "save episode"),
    ("dbl-click", "select object; Ctrl+right-drag pulls it"),
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="ws://127.0.0.1:8765", help="policy server (vla/serve.py)")
    p.add_argument("--task", default="LiftPot", help="task family")
    p.add_argument("--seed", type=int, default=0,
                   help="< 100000: evaluation episode index (seed = 100000 * (1 + task index) + i); else a raw seed")
    p.add_argument("--replan", type=int, default=8, help="actions executed per policy call (eval: 8; 30 = open loop)")
    p.add_argument("--samples", type=int, default=5, help="K chunks per call (1 executed + K-1 alternatives)")
    p.add_argument("--gripper-threshold", type=float, default=0.5)
    p.add_argument("--noise", default="auto",
                   help="flow noise: 'auto' = seeded per (seed, call) (a reset replays the episode), 'random' = the "
                        "server's RNG (as in the eval), or an int base seed")
    p.add_argument("--paused", action="store_true", help="start paused (the first chunk is still computed and drawn)")
    p.add_argument("--fast", action="store_true", help="do not pace execution at real time (20 Hz)")
    p.add_argument("--gpu-render", action="store_true",
                   help="let the viewer (and EGL) use the GPU instead of software GL. Off by default: the local GPU "
                        "drives the Windows display")
    p.add_argument("--viewer-shadows", action="store_true",
                   help="cast shadows in the viewer under software GL (about 3x slower frames; off by default). "
                        "The policy cameras always render the model's own lighting, in their own process")
    p.add_argument("--viewer-shadow", type=int, default=1024,
                   help="shadow map size for the viewer / headless PNGs under software GL (the model's 4096 costs "
                        "llvmpipe much more; the policy cameras keep the model's value)")
    p.add_argument("--no-inset", action="store_true", help="start with the policy-camera inset hidden")
    p.add_argument("--headless", action="store_true", help="no window: PNGs of a free camera + timings")
    p.add_argument("--steps", type=int, default=48, help="--headless: env steps to run")
    p.add_argument("--png-size", default="960x720", help="--headless: WxH of the PNGs")
    p.add_argument("--out", default=str(OUT_DIR), help="where F12 saves episodes (headless PNGs go to <out>/headless)")
    p.add_argument("--roboeval-solution", default=None, help="RoboEvalSolution checkout (default ../RoboEvalSolution)")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for the policy server")
    a = p.parse_args(argv)
    if not 1 <= a.replan <= HORIZON_DEFAULT:
        p.error("--replan must be 1..30")
    if not 1 <= a.samples <= 64:
        p.error("--samples must be 1..64")
    return a


def setup_process_env(gpu_render: bool, headless: bool) -> None:
    """Before mujoco / GL load: no CUDA; software GL (Mesa llvmpipe) for the viewer and the policy cameras.

    The policy cameras render through EGL as in rollout.py: in this process headless, in a child process (CamWorker)
    when the viewer is open, because in one process any camera rendering next to the viewer's GLX render thread hangs
    Mesa (reproduced with EGL and with GLX cameras)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = "egl"  # policy cameras: in-process headless, in a child process with the viewer
    os.environ.setdefault("DISPLAY", ":0")  # WSLg's X server (/tmp/.X11-unix/X0)
    if not gpu_render:
        os.environ.setdefault("LP_NUM_THREADS", "8")  # llvmpipe: 8 threads ~15% slower than 24, a third of the CPU
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        os.environ["GALLIUM_DRIVER"] = "llvmpipe"  # not WSL's d3d12 (GPU) gallium driver


def import_sim(res: str | None):
    """RoboEvalSolution's rollout.py helpers (the evaluation's env construction) and roborl's action_repr."""
    cands = [res, os.environ.get("ROBOEVAL_SOLUTION"), ROOT.parent / "RoboEvalSolution"]
    for c in cands:
        if c and (Path(c) / "scripts" / "rollout.py").is_file():
            base = Path(c).resolve()
            break
    else:
        raise SystemExit("RoboEvalSolution checkout not found: pass --roboeval-solution")
    for sub in ("src", "scripts", "openpi/packages/openpi-client/src"):
        if str(base / sub) not in sys.path:
            sys.path.insert(0, str(base / sub))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import rollout  # noqa: F401  (RoboEvalSolution/scripts/rollout.py)
    from roboeval_solution.data import tasks

    from vla import action_repr

    assert tuple(tasks.TASK_FAMILIES) == tuple(action_repr.TASK_FAMILIES), "task order differs"
    return base, rollout, tasks


def rollout_base(rollout) -> Path:
    """The RoboEvalSolution checkout a loaded rollout module came from."""
    return Path(rollout.__file__).resolve().parents[1]


def load_instructions() -> dict:
    """vla/common.py INSTRUCTIONS (the words the model reads per task id), without importing torch."""
    tree = ast.parse((ROOT / "vla" / "common.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "INSTRUCTIONS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("INSTRUCTIONS not found in vla/common.py")


def eval_seed(task_index: int, i: int) -> int:
    return EVAL_SEED_START + task_index * 100_000 + i


# ── policy client: one websocket, requests in a background thread ──────────────────────────────────────────────────
class PolicyWorker:
    def __init__(self, url: str, timeout: float):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        self._packer, self._unpack = msgpack_numpy.Packer(), msgpack_numpy.unpackb
        deadline = time.time() + timeout
        while True:
            try:
                self._ws = connect(url, compression=None, max_size=None, open_timeout=10)
                break
            except Exception:  # noqa: BLE001 - not up yet
                if time.time() > deadline:
                    raise SystemExit(f"no policy server at {url} after {timeout:.0f} s")
                time.sleep(1.0)
        self.metadata = self._call({"type": "ping"})["metadata"]
        self.inbox: queue.Queue = queue.Queue()
        self.outbox: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, daemon=True, name="policy").start()

    def _call(self, msg: dict) -> dict:
        self._ws.send(self._packer.pack(msg))
        return self._unpack(self._ws.recv())

    def _loop(self):
        while True:
            tag, req, prepare = self.inbox.get()
            if tag is None:
                return
            extra = {}
            try:
                if prepare is not None:  # e.g. render the cameras (CamWorker); fills req["images"]
                    t = time.perf_counter()
                    extra = prepare(req)
                    extra["cam_ms"] = (time.perf_counter() - t) * 1000.0
                t = time.perf_counter()
                resp = self._call(req)
            except Exception as e:  # noqa: BLE001 - connection lost / camera worker died
                resp = {"error": repr(e)}
            self.outbox.put((tag, resp, (time.perf_counter() - t) * 1000.0, extra))

    def submit(self, tag, req: dict, prepare=None) -> None:
        """Send req in the background; prepare(req) -> dict runs first, in the same thread."""
        self.inbox.put((tag, req, prepare))

    def poll(self) -> list:
        out = []
        while True:
            try:
                out.append(self.outbox.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        self.inbox.put((None, None, None))
        with contextlib.suppress(Exception):
            self._ws.close()


# ── policy cameras in a child process (windowed mode) ─────────────────────────────────────────────────────────────
# Camera state copied per request: the physics state, plus model fields a reset or a task may change.
_CAM_DATA = ("qpos", "qvel", "act", "mocap_pos", "mocap_quat")
_CAM_MODEL = ("body_pos", "body_quat", "geom_rgba", "mat_rgba")


def cam_worker_main(conn, res: str, cams: list, resolution: int, gpu_render: bool):
    """Child process: the evaluation's camera interface on its own copy of the env (reset with the same seed, so any
    per-seed model randomisation matches), EGL on llvmpipe as in rollout.py. Per request it takes the parent's state
    and renders. Why a process: in one process, camera rendering (EGL or GLX) next to the viewer's GLX render thread
    hangs Mesa (reproduced both ways)."""
    setup_process_env(gpu_render, headless=True)
    _, rollout, _ = import_sim(res)
    import mujoco
    from roboeval_solution.sim import speedups

    speedups.install()
    speedups.install_lazy_render()
    iface = rollout.make_interface(list(cams), resolution)
    envs, env = {}, None
    while True:
        msg = conn.recv()
        try:
            if msg[0] == "quit":
                break
            if msg[0] == "setup":
                fam, seed = msg[1], msg[2]
                env = envs.get(fam)
                if env is None:
                    while len(envs) >= 2:
                        envs.pop(next(iter(envs))).close()
                    env = envs[fam] = rollout.make_env_any(fam, VARIATION, iface)
                speedups.set_render(env, False)
                env.reset(seed=seed)
                gl = ""
                with contextlib.suppress(Exception):
                    from OpenGL import GL

                    next(iter(env.obs_renderers.values()))._gl_context.make_current()
                    gl = GL.glGetString(GL.GL_RENDERER).decode()
                conn.send(("ok", gl))
            elif msg[0] == "render":
                st = msg[1]
                ph = env._mojo.physics
                m, d = ph.model.ptr, ph.data.ptr
                for k in _CAM_MODEL:
                    getattr(m, k)[:] = st[k]
                for k in _CAM_DATA:
                    getattr(d, k)[:] = st[k]
                d.time = st["time"]
                mujoco.mj_forward(m, d)
                t = time.perf_counter()
                imgs = env._get_visual_obs()
                conn.send(("ok", imgs, (time.perf_counter() - t) * 1000.0))
        except Exception as e:  # noqa: BLE001
            conn.send(("error", repr(e)))


class CamWorker:
    def __init__(self, res: Path, cams: list, gpu_render: bool):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=cam_worker_main, args=(child, str(res), list(cams), 256, gpu_render),
                                daemon=True, name="policy-cameras")
        self.proc.start()
        self.renderer = ""
        self.lock = threading.RLock()  # main thread (setup) and policy thread (render) share the pipe

    def _recv(self, timeout: float):
        if not self.conn.poll(timeout):
            raise RuntimeError(f"camera worker silent for {timeout:.0f} s (alive: {self.proc.is_alive()})")
        r = self.conn.recv()
        if r[0] != "ok":
            raise RuntimeError(f"camera worker: {r[1]}")
        return r

    def setup_send(self, family: str, seed: int):
        self.lock.acquire()  # held until setup_wait: no render may slip in between
        self.conn.send(("setup", family, seed))

    def setup_wait(self):
        try:
            self.renderer = self._recv(300.0)[1]
        finally:
            self.lock.release()

    @staticmethod
    def snapshot(m, d) -> dict:
        st = {k: np.asarray(getattr(m, k)).copy() for k in _CAM_MODEL}
        st |= {k: np.asarray(getattr(d, k)).copy() for k in _CAM_DATA}
        st["time"] = float(d.time)
        return st

    def render(self, st: dict) -> tuple[dict, float]:
        with self.lock:
            self.conn.send(("render", st))
            _, imgs, ms = self._recv(120.0)
        return imgs, ms

    def close(self):
        with contextlib.suppress(Exception):
            self.conn.send(("quit",))
        self.proc.join(timeout=3)
        if self.proc.is_alive():
            self.proc.kill()


# ── kinematics: where the ee-delta actions live ────────────────────────────────────────────────────────────────────
TCP_FROM_FLANGE = 0.1034  # m, Franka hand: flange -> fingertip centre along the hand axis


class EEKin:
    """Where the ee-delta actions act. The env composes each action onto the pose of the IK target sites
    ('attachment_site' = the wrist flange; rollout.ee_state reads the same sites) given by forward kinematics of the
    commanded joint targets (actuator ctrl): position += dpos, R = R(drotvec) R, both in world axes.

    `commanded_pose` = that FK pose (flange position, rotation), from a scratch MjData (the simulation is never
    touched). The flange sits inside the hand mesh, so paths are drawn at the fingertip centre: the flange pose
    applied to a fixed offset `tip` (hand frame, from the model's finger bodies, 0.1034 m long). `commanded` /
    `measured` = fingertip points of the commanded / actual flange poses, [2 arms, 3]."""

    def __init__(self, env, rollout):
        import mujoco

        ph = env._mojo.physics
        self.m = m = ph.model.ptr
        self.scratch = mujoco.MjData(m)
        self.sites = rollout._rec_ids(env)
        acts = [int(ph.bind(a).element_id) for a in env._robot.limb_actuators]
        self.act = np.asarray(acts)
        self.qadr = m.jnt_qposadr[m.actuator_trnid[self.act, 0]]
        self._mj = mujoco
        self.tip = np.zeros((2, 3))  # flange -> fingertip centre, in the flange (site) frame
        s = self.scratch
        s.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, s)
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(m.nbody)]
        for arm, side in enumerate(("left", "right")):
            fingers = [i for i, n in enumerate(names) if f"hand_{side}/" in n and n.endswith("finger")]
            if len(fingers) == 2:
                mid = s.xpos[fingers].mean(0) - s.site_xpos[self.sites[arm]]
                local = s.site_xmat[self.sites[arm]].reshape(3, 3).T @ mid
                if np.linalg.norm(local) > 1e-6:
                    self.tip[arm] = local / np.linalg.norm(local) * TCP_FROM_FLANGE

    def commanded_pose(self, d) -> tuple[np.ndarray, np.ndarray]:
        s = self.scratch
        s.qpos[:] = d.qpos
        s.qpos[self.qadr] = d.ctrl[self.act]
        self._mj.mj_kinematics(self.m, s)
        return s.site_xpos[self.sites].copy(), s.site_xmat[self.sites].reshape(-1, 3, 3).copy()

    def tip_of(self, pos, rot) -> np.ndarray:
        return pos + np.einsum("aij,aj->ai", rot, self.tip)

    def commanded(self, d) -> np.ndarray:
        return self.tip_of(*self.commanded_pose(d))

    def measured(self, d) -> np.ndarray:
        return self.tip_of(np.asarray(d.site_xpos[self.sites]),
                           np.asarray(d.site_xmat[self.sites]).reshape(-1, 3, 3))


@dataclasses.dataclass
class Plan:
    model: "np.ndarray"            # [H, 14] cumulative (the executed sample)
    env: "np.ndarray"              # [H, 14] per-step env deltas
    samples: "np.ndarray | None"   # [K, H, 14] cumulative; row 0 = model
    origin_cmd: "np.ndarray"       # [2, 3] commanded fingertip point (world) when the chunk starts
    origin_meas: "np.ndarray"      # [2, 3] measured fingertip point (world) when the chunk starts
    flange_pos: "np.ndarray"       # [2, 3] commanded flange position (the actions' frame) at the chunk start
    flange_rot: "np.ndarray"       # [2, 3, 3] commanded flange rotation at the chunk start
    tip: "np.ndarray"              # [2, 3] flange -> fingertip offset (flange frame)
    t0: int
    call: int
    task_id: int
    noise_seed: "int | None"
    infer_ms: float
    rtt_ms: float
    executed: int = 0
    cmd: list = dataclasses.field(default_factory=list)   # commanded EE after each executed step
    meas: list = dataclasses.field(default_factory=list)  # measured EE after each executed step

    def path(self, arr=None) -> "np.ndarray":
        """[2 arms, H + 1, 3] world fingertip points: at the chunk start, then after steps 1..H. The flange pose after
        step k is the chunk-start commanded pose composed with cumulative action k (the model's representation):
        position + dpos_cum, rotation R(drotvec_cum) R0 (world frame); the fingertip is that pose applied to `tip`."""
        from scipy.spatial.transform import Rotation

        a = self.model if arr is None else arr
        out = np.empty((2, len(a) + 1, 3))
        for i, (p0, p1, r0, r1) in enumerate(((0, 3, 3, 6), (6, 9, 9, 12))):  # action_repr.POSE_SLICES
            out[i, 0] = self.origin_cmd[i]
            rots = Rotation.from_rotvec(a[:, r0:r1]).as_matrix() @ self.flange_rot[i]
            out[i, 1:] = self.flange_pos[i] + a[:, p0:p1] + rots @ self.tip[i]
        return out

    def errors(self) -> dict | None:
        """Path-vs-realised over the executed steps, mm (mean, max over steps and arms)."""
        k = len(self.cmd)
        if k == 0:
            return None
        pred = self.path()[:, 1:k + 1]                             # [2, k, 3]
        cmd = np.stack(self.cmd, 1)                                # [2, k, 3]
        meas = np.stack(self.meas, 1)
        e_cmd = np.linalg.norm(cmd - pred, axis=-1) * 1000
        e_meas = np.linalg.norm(meas - pred, axis=-1) * 1000
        disp = pred - self.origin_cmd[:, None]                     # predicted displacement
        e_shape = np.linalg.norm((meas - self.origin_meas[:, None]) - disp, axis=-1) * 1000
        return {"steps": k, "cmd_mean": float(e_cmd.mean()), "cmd_max": float(e_cmd.max()),
                "meas_mean": float(e_meas.mean()), "meas_max": float(e_meas.max()),
                "shape_mean": float(e_shape.mean()), "shape_max": float(e_shape.max()),
                "travel_mm": float(np.linalg.norm(disp[:, -1], axis=-1).max() * 1000)}


# ── drawing ──────────────────────────────────────────────────────────────────────────────────────────────────────
ARM_RGB = (np.array([0.10, 0.80, 1.00]), np.array([1.00, 0.50, 0.08]))  # left cyan, right orange
OPEN_RGB, CLOSE_RGB, REPLAN_RGB, TRAIL_RGB = (0.95, 0.95, 0.95), (1.0, 0.12, 0.12), (1.0, 0.92, 0.1), (1, 1, 1)


class Painter:
    """Adds path geoms to an MjvScene (the viewer's user_scn, or an offscreen renderer's scene)."""

    def __init__(self):
        import mujoco

        self.mj = mujoco
        self.eye = np.eye(3).ravel()
        self.cap, self.sph = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE

    def _geom(self, scn):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        return g

    def segment(self, scn, a, b, radius, rgba):
        g = self._geom(scn)
        if g is None:
            return
        self.mj.mjv_initGeom(g, self.cap, np.zeros(3), np.zeros(3), self.eye, np.asarray(rgba, np.float32))
        self.mj.mjv_connector(g, self.cap, radius, np.asarray(a, np.float64), np.asarray(b, np.float64))

    def ball(self, scn, p, radius, rgba):
        g = self._geom(scn)
        if g is None:
            return
        self.mj.mjv_initGeom(g, self.sph, np.array([radius, radius, radius]), np.asarray(p, np.float64), self.eye,
                             np.asarray(rgba, np.float32))

    def plan(self, scn, plan: Plan, replan: int, thr: float, show_samples: bool):
        P = plan.path()
        H = P.shape[1] - 1
        r = min(replan, H)
        if show_samples and plan.samples is not None and len(plan.samples) > 1:
            for s in plan.samples[1:]:
                Q = plan.path(s)
                for arm in range(2):
                    c = np.r_[0.55 + 0.45 * ARM_RGB[arm], 0.30]
                    for k in range(H):
                        self.segment(scn, Q[arm, k], Q[arm, k + 1], 0.0016, c)
        for arm in range(2):
            col = ARM_RGB[arm]
            self.ball(scn, P[arm, 0], 0.009, np.r_[col, 1.0])
            for k in range(H):  # segment k: pose k -> k+1 (action k)
                live = k < r
                self.segment(scn, P[arm, k], P[arm, k + 1], 0.0042 if live else 0.0024, np.r_[col, 1.0 if live else 0.35])
                closed = plan.model[k, 12 + arm] > thr
                if live:
                    self.ball(scn, P[arm, k + 1], 0.0058, np.r_[CLOSE_RGB if closed else OPEN_RGB, 1.0])
                elif closed:
                    self.ball(scn, P[arm, k + 1], 0.0035, np.r_[CLOSE_RGB, 0.45])
            self.ball(scn, P[arm, r], 0.012, np.r_[REPLAN_RGB, 0.9])
        if plan.meas:  # realised (measured) trail of this chunk
            M = np.concatenate([plan.origin_meas[:, None], np.stack(plan.meas, 1)], 1)
            for arm in range(2):
                for k in range(M.shape[1] - 1):
                    self.segment(scn, M[arm, k], M[arm, k + 1], 0.0020, np.r_[TRAIL_RGB, 0.9])


# ── the player: one episode at a time, the evaluation's loop with knobs ────────────────────────────────────────────
class Player:
    def __init__(self, a, worker: PolicyWorker, rollout, tasks, instructions: dict):
        self.a, self.worker, self.ro, self.tasks = a, worker, rollout, tasks
        self.instructions = instructions
        self.families = tuple(tasks.TASK_FAMILIES)
        meta = worker.metadata
        self.cams = list(meta["cameras"])
        self.H = int(meta.get("action_horizon", HORIZON_DEFAULT))
        self.policy_name = (meta.get("policy") or {}).get("name") or meta.get("config") or "?"
        self.checkpoint = meta.get("checkpoint", "?")
        self.replan = min(a.replan, self.H)
        self.K = a.samples
        self.thr = a.gripper_threshold
        self.show_samples = self.K > 1
        self.show_inset = not a.no_inset
        self.override: int | None = None  # task id the policy is told, if not the scene's own
        self.lock = contextlib.nullcontext  # the viewer's lock in windowed mode
        self.envs: dict = {}  # family -> env (cache: make_env takes seconds)
        cams = list(dict.fromkeys(self.cams + list(INSET_CAMS)))
        # windowed: the sim process has no cameras (no GL next to the viewer); a child renders them (CamWorker)
        self.cam = None if a.headless else CamWorker(rollout_base(rollout), cams, a.gpu_render)
        self.iface = rollout.make_interface(cams if self.cam is None else [], 256)
        self.painter = Painter()
        self.tag = 0  # request generation; replies with an older tag are dropped
        self.timing = {"step_ms": [], "cam_ms": [], "rtt_ms": [], "infer_ms": [], "png_ms": []}
        self.last_err: dict | None = None
        self.errs: list = []
        self.message = ""
        from roboeval_solution.sim import speedups

        self.speedups = speedups
        speedups.install()             # bit-exact sim speedups (as rollout.py)
        speedups.install_lazy_render()  # cameras rendered only when the policy needs them
        self.family, self.seed = None, None

    # ── episodes ──
    def get_env(self, family: str):
        env = self.envs.get(family)
        if env is None:
            while len(self.envs) >= 2:
                old = next(f for f in self.envs if f != self.family)
                self.envs.pop(old).close()
            t = time.perf_counter()
            env = self.ro.make_env_any(family, VARIATION, self.iface)
            self.message = f"built {family} env in {time.perf_counter() - t:.1f} s"
            self.envs[family] = env
        return env

    def resolve_seed(self, family: str, seed: int) -> int:
        s = eval_seed(self.families.index(family), seed) if seed < EVAL_SEED_START else seed
        if s in self.ro.OFFICIAL_SEEDS:
            raise SystemExit("refusing the official evaluation seeds 1000-1049")
        return s

    def episode_index(self) -> int | None:
        i = self.seed - eval_seed(self.families.index(self.family), 0)
        return i if 0 <= i < 100_000 else None

    def load(self, family: str, seed: int):
        """Reset `family` at raw `seed` (rollout.py Slot.start), then ask for the first chunk."""
        if self.cam is not None:
            self.cam.setup_send(family, seed)  # the camera worker builds / resets its copy meanwhile
        self.env = env = self.get_env(family)
        self.family, self.seed = family, seed
        self.task_id = self.tasks.TASK_TO_ID[family]
        self.max_steps = int(round(self.tasks.BUDGET_SECONDS[family] * HZ))
        self.m, self.d = env._mojo.physics.model.ptr, env._mojo.physics.data.ptr
        self.kin = EEKin(env, self.ro)
        self.install_perturb_hook()
        with self.lock():
            self.speedups.set_render(env, False)
            self.obs, self.info = env.reset(seed=seed)
        if self.cam is not None:
            self.cam.setup_wait()
        self.stage_flags = dict(env._evaluator._stage_flags)
        self.t, self.calls, self.done, self.termination = 0, 0, False, ""
        self.plan: Plan | None = None
        self.pending = None  # (tag, t_submit, submit_info) of the in-flight request
        self.have_images = False
        self.tag += 1
        self.last_err, self.errs = None, []
        self.inset = None
        self.log = {"steps": [], "requests": []}
        self.step_stamps = []
        self.request()

    def reset(self):
        self.load(self.family, self.seed)

    # ── perturbations: the viewer's mouse pull, applied on every physics substep ──
    def install_perturb_hook(self):
        """The passive viewer writes its pull into data.xfrc_applied at each sync, i.e. once per 50 ms env step,
        from the pose at sync time. Re-applying it before each of the env's 25 physics substeps (mojo.step) makes the
        pull a proper spring on the moving body. Without an active pull, xfrc_applied is left alone."""
        mojo = self.env._mojo
        if getattr(mojo, "_play_hooked", False):
            return
        import mujoco

        orig = mojo.step
        pulling = [False]

        def step():
            pert = self.pert
            if pert is not None and pert.active and pert.select > 0:
                d, m = mojo.physics.data.ptr, mojo.physics.model.ptr
                d.xfrc_applied[:] = 0
                mujoco.mjv_applyPerturbForce(m, d, pert)
                pulling[0] = True
            elif pulling[0]:  # the pull ended: remove the force we wrote
                mojo.physics.data.ptr.xfrc_applied[:] = 0
                pulling[0] = False
            return orig()

        mojo.step = step
        mojo._play_hooked = True

    pert = None  # the viewer's MjvPerturb (windowed mode)

    # ── policy ──
    def told_task(self) -> int:
        return self.task_id if self.override is None else self.override

    def noise_seed(self) -> int | None:
        if self.a.noise == "random":
            return None
        base = 0 if self.a.noise == "auto" else int(self.a.noise)
        return int((base * 1_000_003 + self.seed * 1009 + self.calls) % (2 ** 31 - 1))

    def render_images(self):
        """Headless: the policy cameras in this process (EGL, as rollout.py)."""
        t = time.perf_counter()
        self.obs |= self.env._get_visual_obs()
        self.timing["cam_ms"].append((time.perf_counter() - t) * 1000)
        self.have_images = True

    def request(self):
        """Ask for a chunk from the current state (renders the cameras first)."""
        if self.done:
            return
        obs = self.obs
        seed = self.noise_seed()
        req = {"proprio": np.asarray(obs["proprioception"]).copy(),
               "grippers": np.asarray(obs["proprioception_grippers"]).copy(), "images": {},
               "task_id": int(self.told_task()), "episode_step": int(self.t), "inpaint": None, "overrides": {},
               "n_samples": int(self.K)}
        if seed is not None:
            req["noise_seed"] = seed
        fpos, frot = self.kin.commanded_pose(self.d)
        info = {"t0": self.t, "call": self.calls, "task_id": int(self.told_task()), "noise_seed": seed,
                "origin_cmd": self.kin.tip_of(fpos, frot), "origin_meas": self.kin.measured(self.d),
                "flange_pos": fpos, "flange_rot": frot, "images": {}}
        prepare = None
        if self.cam is None:  # headless: render here
            if not self.have_images:
                self.render_images()
            req["images"] = {c: obs[f"rgb_{c}"] for c in self.cams}
            info["images"] = {c: np.moveaxis(obs[f"rgb_{c}"], 0, -1).copy() for c in INSET_CAMS if f"rgb_{c}" in obs}
        else:  # windowed: the policy thread has the camera worker render this state, then asks the server
            snap, cams, cam = CamWorker.snapshot(self.m, self.d), list(self.cams), self.cam

            def prepare(r, snap=snap):
                imgs, _ = cam.render(snap)
                r["images"] = {c: imgs[f"rgb_{c}"] for c in cams}
                return {"images": {c: np.moveaxis(imgs[f"rgb_{c}"], 0, -1).copy() for c in INSET_CAMS
                                   if f"rgb_{c}" in imgs}}
        self.tag += 1
        self.pending = (self.tag, time.perf_counter(), info)
        self.worker.submit(self.tag, req, prepare)

    def replan_now(self):
        """Drop the current chunk's unexecuted part and ask again from here (instruction swap)."""
        if self.done:
            return
        self.finish_chunk()
        self.request()

    def poll(self) -> bool:
        changed = False
        for tag, resp, rtt, extra in self.worker.poll():
            if self.pending is None or tag != self.pending[0]:
                continue  # stale (reset / swap since)
            info = self.pending[2]
            if extra.get("images"):
                info["images"] = extra["images"]
            if "cam_ms" in extra:
                self.timing["cam_ms"].append(extra["cam_ms"])
            self.pending = None
            changed = True
            if "error" in resp:
                self.message = f"policy error: {resp['error']}"
                self.on_error()
                continue
            am, ae = np.asarray(resp["actions_model"], np.float64), np.asarray(resp["actions_env"], np.float32)
            samples = resp.get("samples_model")
            self.plan = Plan(model=am, env=ae, samples=None if samples is None else np.asarray(samples, np.float64),
                             origin_cmd=info["origin_cmd"], origin_meas=info["origin_meas"],
                             flange_pos=info["flange_pos"], flange_rot=info["flange_rot"], tip=self.kin.tip,
                             t0=info["t0"],
                             call=info["call"], task_id=info["task_id"], noise_seed=info["noise_seed"],
                             infer_ms=float(resp.get("infer_ms", np.nan)), rtt_ms=rtt)
            self.calls += 1
            self.timing["rtt_ms"].append(rtt)
            self.timing["infer_ms"].append(self.plan.infer_ms)
            self.inset = info["images"]
            self.log["requests"].append({**{k: v for k, v in info.items() if k != "images"}, "images": info["images"],
                                         "model": am.astype(np.float32), "env": ae,
                                         "samples": None if samples is None else np.asarray(samples, np.float32),
                                         "infer_ms": self.plan.infer_ms, "rtt_ms": rtt, "replan": self.replan})
        return changed

    def on_error(self):
        pass  # windowed mode pauses (see Viewer)

    # ── stepping ──
    def can_step(self) -> bool:
        return not self.done and self.plan is not None and self.plan.executed < self.replan

    def step(self):
        """One env step of the current chunk (rollout.py Slot.step). Call inside the viewer lock."""
        plan, env = self.plan, self.env
        k = plan.executed
        action = np.asarray(plan.env[k], np.float32).copy()
        action[12:14] = (action[12:14] > self.thr).astype(np.float32)
        t = time.perf_counter()
        self.speedups.set_render(env, False)
        self.obs, _, terminated, truncated, self.info = env.step(action)
        success = env.success
        dt = time.perf_counter() - t
        self.timing["step_ms"].append(dt * 1000)
        self.step_stamps.append(time.perf_counter())
        self.have_images = False
        plan.executed += 1
        plan.cmd.append(self.kin.commanded(self.d))
        plan.meas.append(self.kin.measured(self.d))
        self.log["steps"].append({"t": self.t, "call": plan.call, "action": action, "wall": time.perf_counter(),
                                  "proprio": np.asarray(self.obs["proprioception"], np.float32),
                                  "grippers": np.asarray(self.obs["proprioception_grippers"], np.float32),
                                  "ee_state": self.ro.ee_state(env), "ee_cmd": plan.cmd[-1].astype(np.float32),
                                  "qpos": np.asarray(self.d.qpos, np.float32).copy(),
                                  "xfrc_active": bool(self.pert is not None and self.pert.active)})
        self.t += 1
        self.stage_flags = dict(self.info.get("task_stage_reached") or self.stage_flags)
        if success:
            self.termination = "success"
        elif terminated:
            self.termination = "fail"
        elif truncated:
            self.termination = "unhealthy"
        elif self.t >= self.max_steps:
            self.termination = "budget"
        if self.termination:
            self.done = True
            self.finish_chunk()

    def after_step(self):
        """Outside the lock: at the replan point, close the chunk and ask for the next (renders the cameras)."""
        if not self.done and self.plan is not None and self.plan.executed >= self.replan:
            self.finish_chunk()
            self.request()

    def finish_chunk(self):
        if self.plan is not None and self.plan.executed:
            self.last_err = self.plan.errors()
            self.errs.append(self.last_err)
        self.plan = None
        self.pending = None
        self.tag += 1
        self.step_stamps = []

    # ── knobs ──
    def set_replan(self, r: int):
        self.replan = int(np.clip(r, 1, self.H))
        self.message = f"replan {self.replan}" + (" (open loop: the whole chunk)" if self.replan == self.H else "")

    def cycle_override(self, step: int = 1):
        opts = [None] + [i for i in range(len(self.families)) if i != self.task_id]
        self.override = opts[(opts.index(self.override) + step) % len(opts)]
        self.message = ("instruction: the scene's own" if self.override is None
                        else f"instruction override: {self.families[self.override]}'s words")
        self.replan_now()  # same state, same noise seed: only the words differ

    # ── drawing / text ──
    def draw(self, scn):
        scn.ngeom = 0
        if self.plan is not None:
            self.painter.plan(scn, self.plan, self.replan, self.thr, self.show_samples)

    def status(self, running: bool) -> tuple[str, str]:
        fam = self.family
        ep = self.episode_index()
        told = self.told_task()
        instr = self.instructions[self.families[told]]
        rows = [("task", f"{fam}   seed {self.seed}" + (f"  (eval episode {ep})" if ep is not None else ""))]
        if self.override is None:
            rows.append(("instruction", wrap(instr, 60)))
        else:
            rows.append(("instruction", wrap(f"[{self.families[told]}] {instr}", 60)))
            rows.append(("", f"(scene is {fam}; Enter cycles back)"))
        rows.append(("step", f"{self.t} / {self.max_steps}   ({self.t / HZ:.2f} s of {self.max_steps / HZ:.0f} s)"))
        if self.plan is not None:
            st = self.step_stamps
            rate = f"   {(len(st) - 1) / (st[-1] - st[0]):.1f} Hz" if len(st) > 2 and st[-1] > st[0] else ""
            rows.append(("chunk", f"#{self.plan.call + 1}   executing {self.plan.executed} / {self.replan} of "
                                  f"{self.H}{rate}"))
        else:
            rows.append(("chunk", f"#{self.calls + 1}   replan {self.replan} of {self.H}"))
        if self.pending is not None:
            rows.append(("policy", f"thinking... {time.perf_counter() - self.pending[1]:.1f} s"
                                   + ("  (cameras, then the model)" if self.cam is not None else "")))
        elif self.timing["rtt_ms"]:
            rows.append(("policy", f"last call {self.timing['rtt_ms'][-1] / 1000:.2f} s "
                                   f"(model {self.timing['infer_ms'][-1] / 1000:.2f} s, cams "
                                   f"{self.timing['cam_ms'][-1] / 1000:.2f} s)  K={self.K}"))
        if self.last_err:
            e = self.last_err
            rows.append(("path err", f"last chunk: commanded {e['cmd_mean']:.1f} mm, gripper site "
                                     f"{e['meas_mean']:.1f} mm (shape {e['shape_mean']:.1f} mm)"))
        if self.done:
            state = {"success": "SUCCESS", "fail": "FAILED", "unhealthy": "UNHEALTHY (sim)",
                     "budget": "OUT OF TIME (budget)"}[self.termination] + f" at step {self.t}"
        elif self.pending is not None:
            state = "thinking..." + ("" if running else "  (paused)")
        else:
            state = "RUNNING" if running else "PAUSED  (Space run, N one chunk)"
        rows.append(("state", state))
        if self.message:
            rows.append(("", self.message))
        return columns(rows)

    def goals(self) -> tuple[str, str]:
        info = self.info or {}
        flags = self.stage_flags or {}
        rows = [("sub-goals", "  ".join(f"{k}:{'X' if v else '-'}" for k, v in sorted(flags.items())) or "-")]
        if "subtask_progress" in info:
            rows.append(("progress", f"{float(info['subtask_progress']):.2f}"))
        rows.append(("success", "YES" if float(info.get("success", info.get("task_success", 0)) or 0) else "no"))
        for k, v in list((info.get("target_distance") or {}).items())[:4]:
            rows.append((k[:28], f"{float(v):.3f} m"))
        if info:
            rows.append(("collisions", f"env {info.get('env_collision_count', 0)}  self "
                                       f"{info.get('self_collision_count', 0)}  slips {info.get('slip_count', 0)}"))
        rows.append(("policy", f"{self.policy_name}  ({Path(str(self.checkpoint)).name})"))
        return columns(rows)

    # ── saving ──
    def save(self) -> Path:
        import cv2

        out = Path(self.a.out).expanduser() / f"{time.strftime('%Y%m%d-%H%M%S')}_{self.family}_s{self.seed}"
        out.mkdir(parents=True, exist_ok=True)
        reqs, steps = self.log["requests"], self.log["steps"]
        if reqs:
            fps = max(1.0, HZ / float(np.median([r["replan"] for r in reqs])))
            frames = []
            for r in reqs:
                row = np.concatenate([r["images"][c] for c in INSET_CAMS if c in r["images"]], 1)
                bar = np.zeros((28, row.shape[1], 3), np.uint8)
                txt = f"{self.family} s{self.seed}  t={r['t0']}  told: {self.families[r['task_id']]}"
                cv2.putText(bar, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                frames.append(np.concatenate([bar, row], 0))
            vw = cv2.VideoWriter(str(out / "policy_cameras.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (frames[0].shape[1], frames[0].shape[0]))
            for f in frames:
                vw.write(f[:, :, ::-1])
            vw.release()
        arr = {}
        if steps:
            for k in ("t", "call", "wall", "action", "proprio", "grippers", "ee_state", "ee_cmd", "qpos", "xfrc_active"):
                arr[f"step_{k}"] = np.asarray([s[k] for s in steps])
        if reqs:
            for k in ("t0", "call", "task_id", "infer_ms", "rtt_ms", "replan"):
                arr[f"req_{k}"] = np.asarray([r[k] for r in reqs])
            arr["req_noise_seed"] = np.asarray([-1 if r["noise_seed"] is None else r["noise_seed"] for r in reqs])
            for k in ("origin_cmd", "origin_meas", "flange_pos", "flange_rot", "model", "env"):
                arr[f"req_{k}"] = np.stack([np.asarray(r[k], np.float32) for r in reqs])
            if all(r["samples"] is not None for r in reqs):
                arr["req_samples_model"] = np.stack([r["samples"] for r in reqs])
            for c in INSET_CAMS:
                if all(c in r["images"] for r in reqs):
                    arr[f"req_image_{c}"] = np.stack([r["images"][c] for r in reqs])
        np.savez_compressed(out / "episode.npz", **arr)
        meta = {"family": self.family, "variation": VARIATION, "seed": self.seed, "eval_episode": self.episode_index(),
                "termination": self.termination or "running", "steps": self.t, "max_steps": self.max_steps,
                "stage_flags": {str(k): bool(v) for k, v in self.stage_flags.items()},
                "gripper_threshold": self.thr, "samples": self.K, "noise": self.a.noise, "server": self.a.server,
                "policy": self.worker.metadata, "path_errors_mm": self.errs,
                "notes": "step_* = per env step (after the step); req_* = per policy call; model = cumulative chunk, "
                         "env = per-step deltas, flange_pos/rot = commanded flange pose (the actions' frame, FK of "
                         "ctrl) at the call, origin_cmd/meas = commanded/measured fingertip point at the call; ee_cmd = "
                         "commanded fingertip point after the step; ee_state = rollout.ee_state (measured flange pos + "
                         "rotvec); qpos = the full sim qpos (objects too); xfrc_active = a mouse pull was on",
                "tip_offset_flange_frame": self.kin.tip.tolist()}
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        self.message = f"saved {out}"
        return out

    def close(self):
        if self.cam is not None:
            self.cam.close()
        for env in self.envs.values():
            with contextlib.suppress(Exception):
                env.close()


def wrap(s: str, n: int) -> str:
    words, lines, cur = s.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > n:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "\n".join(lines)


def columns(rows) -> tuple[str, str]:
    """(label, value) rows -> the overlay's two text columns; a multi-line value gets blank label lines."""
    left, right = [], []
    for k, v in rows:
        vs = str(v).split("\n")
        left += [k] + [""] * (len(vs) - 1)
        right += vs
    return "\n".join(left), "\n".join(right)


def keys_text() -> tuple[str, str]:
    return "\n".join(k for k, _ in KEYS_HELP), "\n".join(v for _, v in KEYS_HELP)


def default_camera(cam, kin_pos):
    import mujoco

    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    centre = kin_pos.mean(0)
    cam.lookat[:] = [centre[0] + 0.05, centre[1], centre[2] - 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.9, 205.0, -28.0


class Profile:
    """PLAY_PROFILE=1: where the viewer loop's time goes, printed every 5 s."""

    def __init__(self, on: bool):
        self.on, self.t, self.acc, self.steps, self.t_report = on, time.perf_counter(), {}, 0, time.perf_counter()

    def tick(self, name: str, count: bool = False):
        if not self.on:
            return
        now = time.perf_counter()
        self.acc[name] = self.acc.get(name, 0.0) + now - self.t
        self.t = now
        self.steps += count

    def report(self, note: str = ""):
        if not self.on or time.perf_counter() - self.t_report < 5.0:
            return
        span = time.perf_counter() - self.t_report
        parts = "  ".join(f"{k} {100 * v / span:.0f}%" for k, v in sorted(self.acc.items(), key=lambda kv: -kv[1]))
        print(f"[profile] {self.steps / span:.1f} env steps/s | {parts} | {note}", flush=True)
        self.acc, self.steps, self.t_report = {}, 0, time.perf_counter()


# ── windowed ─────────────────────────────────────────────────────────────────────────────────────────────────────
class XKeys:
    """Key presses on the viewer window, read through our own X connection (python-xlib).

    Why not the viewer's key_callback: MuJoCo 3.3.3 calls it from its render thread with the viewer mutex held, and
    Handle.set_texts / set_images block, holding the GIL, until that thread has drawn a frame. A key press during
    such a wait deadlocks the process (reproduced). With our own X client nothing Python runs in the render thread.
    The viewer still gets the same keys (its own bindings apply as before). All X calls happen in this thread."""

    MAP = {"space": K_SPACE, "n": K_N, "Return": K_ENTER, "KP_Enter": K_KP_ENTER, "BackSpace": K_BACKSPACE,
           "Right": K_RIGHT, "Left": K_LEFT, "Up": K_UP, "Down": K_DOWN, "equal": K_EQUAL, "plus": K_EQUAL,
           "minus": K_MINUS, "KP_Add": K_KP_ADD, "KP_Subtract": K_KP_SUB, "F9": K_F9, "F10": K_F10, "F12": K_F12}

    def __init__(self, out: queue.Queue):
        from Xlib import XK, X, display

        self.X, self.out = X, out
        self.dpy = display.Display()
        self.dpy.set_error_handler(lambda *a, **k: None)  # the window can vanish under us (viewer closed)
        self.codes = {}
        for name, code in self.MAP.items():
            kc = self.dpy.keysym_to_keycode(XK.string_to_keysym(name))
            if kc:
                self.codes[kc] = code
        self.pid_atom = self.dpy.intern_atom("_NET_WM_PID")
        self.window = None
        self.attach_until = 0.0
        threading.Thread(target=self._loop, daemon=True, name="xkeys").start()

    def attach(self):
        """Find our (new) viewer window and listen to its key presses (async; retried for 15 s)."""
        self.window = None
        self.attach_until = time.time() + 15.0

    def _find(self):
        X, pid = self.X, os.getpid()
        stack = [self.dpy.screen().root]
        while stack:
            w = stack.pop()
            try:
                name = w.get_wm_name() or ""
                if "MuJoCo" in name:
                    prop = w.get_full_property(self.pid_atom, X.AnyPropertyType)
                    if prop is not None and int(prop.value[0]) == pid and w.get_attributes().map_state == X.IsViewable:
                        return w
                stack += w.query_tree().children
            except Exception:  # noqa: BLE001 - windows come and go
                pass
        return None

    def _loop(self):
        import select

        X = self.X
        while True:
            if self.window is None and time.time() < self.attach_until:
                w = self._find()
                if w is not None:
                    w.change_attributes(event_mask=X.KeyPressMask)
                    self.dpy.flush()
                    self.window = w
                else:
                    time.sleep(0.2)
            select.select([self.dpy], [], [], 0.1)
            while self.dpy.pending_events():
                ev = self.dpy.next_event()
                if ev.type == X.KeyPress and ev.detail in self.codes:
                    self.out.put(self.codes[ev.detail])


class Viewer:
    TEXT_EVERY_RUNNING = 0.5  # s between overlay updates while executing: each set_texts stalls ~1 viewer frame
    TEXT_EVERY_IDLE = 0.25

    def __init__(self, a, player: Player):
        self.a, self.p = a, player
        self.keys: queue.Queue = queue.Queue()
        self.v = None
        self.running = not a.paused
        self.stop_after_chunk = False
        self.reset_at = None
        self.dirty = True       # path geoms
        self.text_dirty = True  # overlay text
        self.inset_tag = None
        self.frame_ms = None    # last overlay wait (set_texts / set_images wait until the previous one is drawn)
        self.last_overlay, self.overlay_gap = 0.0, 0.1
        try:
            self.xkeys = XKeys(self.keys)
        except Exception as e:  # noqa: BLE001
            self.xkeys = None
            print(f"WARNING: no X key reader ({e!r}); using the viewer's key_callback, which can deadlock with the "
                  f"overlay (see XKeys)", flush=True)

    def open(self):
        import mujoco
        import mujoco.viewer

        p = self.p
        cam = None
        if self.v is not None:  # a new model (task change): keep the user's view
            c = self.v.cam
            cam = (c.type, c.lookat.copy(), c.distance, c.azimuth, c.elevation)
            self.v.close()
            time.sleep(0.3)
        q = p.m.vis.quality
        shadow = int(q.shadowsize)
        if not self.a.gpu_render:  # the viewer's GL context is made at launch: smaller shadow maps for llvmpipe
            q.shadowsize = min(shadow, self.a.viewer_shadow)
            if not self.a.viewer_shadows:  # this process renders no policy camera (CamWorker has its own model)
                p.m.light_castshadow[:] = 0
        try:
            self.v = mujoco.viewer.launch_passive(p.m, p.d, key_callback=None if self.xkeys else self.keys.put,
                                                  show_left_ui=False, show_right_ui=False)
            time.sleep(0.2)
        finally:
            q.shadowsize = shadow  # the policy cameras' contexts were made at env creation, with the model's value
        if self.xkeys:
            self.xkeys.attach()
        self.v.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = 1
        if cam is None:
            default_camera(self.v.cam, p.kin.measured(p.d))
        else:
            self.v.cam.type, self.v.cam.distance, self.v.cam.azimuth, self.v.cam.elevation = cam[0], *cam[2:]
            self.v.cam.lookat[:] = cam[1]
        p.lock = self.v.lock
        p.pert = self.v.perturb
        self.model_ptr = p.m
        self.dirty = self.text_dirty = True
        self.inset_tag = None

    # ── keys ──
    def handle_keys(self):
        p = self.p
        while True:
            try:
                k = self.keys.get_nowait()
            except queue.Empty:
                return
            self.dirty = self.text_dirty = True
            p.message = ""
            if k == K_SPACE:
                self.running = not self.running
                self.stop_after_chunk = False
            elif k == K_N:
                self.running, self.stop_after_chunk = True, True
            elif k == K_BACKSPACE:  # also MuJoCo's own Reset (mj_resetData on our data at its next sync)
                self.reset_at = time.perf_counter() + 0.15
                p.message = "resetting (same seed)..."
            elif k in (K_RIGHT, K_LEFT):
                self.switch(p.family, p.seed + (1 if k == K_RIGHT else -1))
            elif k in (K_UP, K_DOWN):
                fams = p.families
                fam = fams[(fams.index(p.family) + (1 if k == K_UP else -1)) % len(fams)]
                ep = p.episode_index()
                p.override = None
                self.switch(fam, p.resolve_seed(fam, ep if ep is not None else 0))
            elif k in (K_ENTER, K_KP_ENTER):
                p.cycle_override()
            elif k in (K_EQUAL, K_KP_ADD, K_MINUS, K_KP_SUB):
                p.set_replan(p.replan + (1 if k in (K_EQUAL, K_KP_ADD) else -1))
                if p.plan is not None and p.plan.executed >= p.replan:
                    p.after_step()
            elif k == K_F9:
                p.show_samples = not p.show_samples
                p.message = "alternative chunks " + ("shown" if p.show_samples else "hidden")
            elif k == K_F10:
                p.show_inset = not p.show_inset
                self.inset_tag = None
                if not p.show_inset:
                    self.v.clear_images()
            elif k == K_F12:
                try:
                    p.save()
                except Exception as e:  # noqa: BLE001
                    p.message = f"save failed: {e!r}"

    def switch(self, family, seed):
        p = self.p
        if seed in p.ro.OFFICIAL_SEEDS:
            p.message = "official evaluation seeds are off limits"
            return
        p.message = f"loading {family} seed {seed}..."
        self.push_text()
        self.v.sync()
        p.load(family, seed)
        p.message = p.message if p.message.startswith("built") else ""
        if p.m is not self.model_ptr:
            self.open()

    # ── overlay (each call blocks ~1 viewer frame, holding the GIL: called sparingly) ──
    def push_text(self):
        import mujoco

        p = self.p
        F, G = mujoco.mjtFontScale, mujoco.mjtGridPos
        t0 = time.perf_counter()
        self.v.set_texts([(F.mjFONTSCALE_150, G.mjGRID_TOPLEFT, *p.status(self.running)),
                          (F.mjFONTSCALE_100, G.mjGRID_TOPRIGHT, *p.goals()),
                          # mid-left (bottom-left is MuJoCo's F2 info); this grid slot shows text2 first
                          (F.mjFONTSCALE_100, G.mjGRID_LEFT, *keys_text()[::-1])])
        self._overlay_done(t0)
        self.text_dirty = False

    def _overlay_done(self, t0: float):
        """Each set_texts / set_images waits (holding the GIL) until the viewer has drawn the previous one, so the
        next is allowed only after about two of the waits we see: a slow (software GL) frame then costs no stall."""
        now = time.perf_counter()
        self.frame_ms = (now - t0) * 1000
        self.last_overlay, self.overlay_gap = now, max(0.1, 2.0 * (now - t0))

    def push_inset(self):
        """The three images of the last policy call, side by side, bottom right. One composed image: with several
        (rect, image) pairs, MuJoCo 3.3.3's set_images draws the last image into every rect. The array is kept alive
        here and handed over already flipped (what Handle.set_images does with a temporary copy)."""
        import cv2
        import mujoco

        p = self.p
        if not p.show_inset or p.inset is None or self.inset_tag is p.inset:
            return
        vp = self.v.viewport
        sim = self.v._get_sim()
        if vp is None or vp.width < 600 or sim is None:
            return
        S, gap = int(np.clip(vp.width // 7, 128, 256)), 6
        tiles = [cv2.resize(p.inset[c], (S, S), interpolation=cv2.INTER_AREA) for c in INSET_CAMS if c in p.inset]
        if not tiles:
            return
        row = np.zeros((S, len(tiles) * S + (len(tiles) - 1) * gap, 3), np.uint8)
        for i, t in enumerate(tiles):
            row[:, i * (S + gap):i * (S + gap) + S] = t
        self.inset_img = np.ascontiguousarray(row[::-1])
        rect = mujoco.MjrRect(vp.left + vp.width - row.shape[1] - gap, vp.bottom + gap, row.shape[1], S)
        t0 = time.perf_counter()
        sim.set_images([(rect, self.inset_img)])
        self._overlay_done(t0)
        self.inset_tag = p.inset

    def loop(self):
        p = self.p
        self.open()
        next_tick = time.perf_counter()
        last_text = 0.0
        prof = Profile(os.environ.get("PLAY_PROFILE") == "1")
        while self.v.is_running():
            prof.tick("other")
            self.handle_keys()
            prof.tick("keys")
            if self.reset_at is not None and time.perf_counter() >= self.reset_at:
                self.v.sync()  # let the viewer's own pending reset (Backspace) land first, then reset properly
                self.reset_at = None
                p.reset()
                p.message = f"reset: {p.family} seed {p.seed} again"
                self.dirty = self.text_dirty = True
            if p.poll():  # a new chunk (or an error)
                if p.plan is None and not p.done:  # error
                    self.running = False
                self.dirty = self.text_dirty = True
                prof.tick("new chunk")
            if self.running and p.plan is None and p.pending is None and not p.done:
                p.request()  # after a policy error: try again when the user runs
            prof.tick("poll")
            executing = self.running and p.can_step()
            if executing:
                now = time.perf_counter()
                if self.a.fast or now >= next_tick:
                    # real time on average: catch up after a stall (an overlay update), unless far behind
                    next_tick = now if self.a.fast else (next_tick + 1.0 / HZ if now - next_tick < 0.25
                                                         else now + 1.0 / HZ)
                    with self.v.lock():
                        p.step()
                    prof.tick("step", count=True)
                    self.dirty = True
                    if p.done:
                        self.running = False
                        self.text_dirty = True
                    elif p.plan.executed >= p.replan:
                        if self.stop_after_chunk:
                            self.running, self.stop_after_chunk = False, False
                        p.after_step()  # renders the cameras, sends the request (the sim waits, as in the eval)
                        prof.tick("cams+request")
                        self.text_dirty = True
                else:
                    time.sleep(min(0.005, max(0.0, next_tick - now)))
                    prof.tick("sleep")
            else:
                next_tick = time.perf_counter()
            if self.dirty:
                with self.v.lock():
                    p.draw(self.v.user_scn)
                self.dirty = False
                prof.tick("draw")
            self.v.sync()
            prof.tick("sync")
            now = time.perf_counter()
            executing = self.running and p.can_step()
            if now - self.last_overlay >= self.overlay_gap:  # one overlay call per slot, text first
                if self.text_dirty or now - last_text > (self.TEXT_EVERY_RUNNING if executing
                                                         else self.TEXT_EVERY_IDLE):
                    self.push_text()
                    last_text = time.perf_counter()
                    prof.tick("set_texts")
                elif p.show_inset and p.inset is not None and self.inset_tag is not p.inset:
                    self.push_inset()
                    prof.tick("set_images")
            if p.t > 0 and np.array_equal(p.d.qpos, p.m.qpos0) and self.reset_at is None:
                p.message = "MuJoCo reset the data: episode reloaded"  # the viewer's Reset button / Backspace
                p.reset()
            if not executing:
                time.sleep(1.0 / 60)
                prof.tick("sleep")
            prof.report(f"last overlay wait {self.frame_ms or 0:.0f} ms")

    def close(self):
        if self.v is not None:
            with contextlib.suppress(Exception):
                self.v.close()


# ── headless ─────────────────────────────────────────────────────────────────────────────────────────────────────
def run_headless(a, p: Player):
    import cv2
    import mujoco

    W, H = (int(x) for x in a.png_size.lower().split("x"))
    out = Path(a.out).expanduser() / "headless" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    renderer, r_model = None, None
    cam = mujoco.MjvCamera()
    default_camera(cam, p.kin.measured(p.d))
    n_png = 0

    def png(tag: str):
        nonlocal renderer, r_model, n_png
        if renderer is None or r_model is not p.m:
            m, r_model = p.m, p.m
            g, q = m.vis.global_, m.vis.quality
            saved = (g.offwidth, g.offheight, q.shadowsize)
            g.offwidth, g.offheight = max(g.offwidth, W), max(g.offheight, H)
            if not a.gpu_render:
                q.shadowsize = min(q.shadowsize, a.viewer_shadow)
            try:  # the policy cameras' GL contexts already exist: these model fields only shape this new one
                renderer = mujoco.Renderer(m, H, W)
            finally:
                g.offwidth, g.offheight, q.shadowsize = saved
        t = time.perf_counter()
        renderer.update_scene(p.d, camera=cam)
        scn = renderer.scene
        n0 = scn.ngeom
        if p.plan is not None:
            p.painter.plan(scn, p.plan, p.replan, p.thr, p.show_samples)
        img = renderer.render().copy()
        scn.ngeom = n0
        lines = [f"{p.family} seed {p.seed}  step {p.t}/{p.max_steps}  replan {p.replan}  K {p.K}  "
                 f"told: {p.families[p.told_task()]}  {tag}"]
        if p.last_err:
            e = p.last_err
            lines.append(f"last chunk path err: cmd {e['cmd_mean']:.1f} mm  site {e['meas_mean']:.1f} mm  "
                         f"shape {e['shape_mean']:.1f} mm")
        for i, s in enumerate(lines):
            cv2.putText(img, s, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        path = out / f"{n_png:03d}_t{p.t:04d}_{tag}.png"
        cv2.imwrite(str(path), img[:, :, ::-1])
        p.timing["png_ms"].append((time.perf_counter() - t) * 1000)
        n_png += 1
        return path

    t_start = time.perf_counter()
    wait_s = 0.0
    while p.t < a.steps and not p.done:
        t = time.perf_counter()
        while p.plan is None and not p.done:
            if p.pending is None:
                p.request()
            p.poll()
            if p.plan is None:
                if p.pending is None and p.message.startswith("policy error"):
                    raise SystemExit(p.message)
                time.sleep(0.005)
        wait_s += time.perf_counter() - t
        if p.done:
            break
        png("plan")
        while p.can_step() and p.t < a.steps:
            p.step()
        png("done")
        p.after_step()
    wall = time.perf_counter() - t_start
    T = {k: np.asarray(v) for k, v in p.timing.items()}

    def fmt(x):
        return f"{x.mean():7.1f} ms (n={len(x)}, min {x.min():.1f}, max {x.max():.1f})" if len(x) else "-"

    print(f"\nheadless: {p.family} seed {p.seed}, {p.t} env steps, {p.calls} policy calls, replan {p.replan}, "
          f"K {p.K}, termination {p.termination or 'running'}; wall {wall:.1f} s")
    print(f"  env.step (no camera render)  {fmt(T['step_ms'])}")
    print(f"  3 policy cameras (llvmpipe)  {fmt(T['cam_ms'])}")
    print(f"  policy round trip            {fmt(T['rtt_ms'])}")
    print(f"  server infer_ms              {fmt(T['infer_ms'])}")
    print(f"  PNG render ({W}x{H})        {fmt(T['png_ms'])}")
    sim_rate = 1000.0 / T["step_ms"].mean() if len(T["step_ms"]) else float("nan")
    print(f"  step rate while executing    {sim_rate:.0f} Hz possible (paced to {HZ} Hz in the viewer); "
          f"overall incl. thinking {p.t / wall:.1f} steps/s")
    for i, e in enumerate(p.errs):
        if e:
            print(f"  chunk {i + 1}: {e['steps']} steps, travel {e['travel_mm']:.0f} mm | path vs commanded "
                  f"{e['cmd_mean']:.2f} (max {e['cmd_max']:.2f}) mm | vs gripper site {e['meas_mean']:.1f} "
                  f"(max {e['meas_max']:.1f}) mm | shape {e['shape_mean']:.1f} (max {e['shape_max']:.1f}) mm")
    print(f"  PNGs: {out}/ ({n_png})")
    if renderer is not None:
        renderer.close()
    return out


def main(argv=None):
    a = parse_args(argv)
    setup_process_env(a.gpu_render, a.headless)
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid>: dump every thread's stack
    import logging

    logging.getLogger("absl").setLevel(logging.ERROR)  # dm_control's per-iteration IK warnings
    res, rollout, tasks = import_sim(a.roboeval_solution)
    if a.task not in tasks.TASK_TO_ID:
        raise SystemExit(f"unknown task {a.task}; one of {', '.join(tasks.TASK_FAMILIES)}")
    print(f"policy server {a.server} ...", flush=True)
    worker = PolicyWorker(a.server, a.timeout)
    meta = worker.metadata
    print(f"policy: {json.dumps({k: meta.get(k) for k in ('config', 'checkpoint', 'cameras', 'action_horizon')})}",
          flush=True)
    p = Player(a, worker, rollout, tasks, load_instructions())
    seed = p.resolve_seed(a.task, a.seed)
    print(f"building {a.task} ({VARIATION}), seed {seed} ...", flush=True)
    p.load(a.task, seed)
    if p.cam is not None:
        print(f"policy cameras: EGL in a child process, renderer {p.cam.renderer or '?'}", flush=True)
    else:
        try:
            from OpenGL import GL

            next(iter(p.env.obs_renderers.values()))._gl_context.make_current()
            print(f"policy cameras: EGL, renderer {GL.glGetString(GL.GL_RENDERER).decode()}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"(could not read the camera renderer string: {e!r})")
    try:
        if a.headless:
            run_headless(a, p)
        else:
            v = Viewer(a, p)
            try:
                v.loop()
            finally:
                v.close()
    except KeyboardInterrupt:
        pass
    finally:
        p.close()
        worker.close()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # skip the interpreter's GL teardown (EGL contexts freed after their display: noisy, harmless)


if __name__ == "__main__":
    main()
