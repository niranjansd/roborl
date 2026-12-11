"""E3 (the noise-to-action map), simulator side: put the env in exact recorded states of an evaluation, then run the
frozen policy's chunks from MANY chosen starting noises out of each state, as branches. CPU only, $0.

The question: is DSRL (RL that picks the flow's starting noise, policy frozen) limited by exploration (good behaviour
exists in the generator but is hard to find) or by expressivity / controllability (it is not reachable)?
Plan: reports/followups/PLAN.md "E3"; analysis and figures: reports/followups/e3/.

Two processes, as vla/play.py: this file in RoboEvalSolution's simulator venv (no torch), vla/noise_probe_server.py in
the torch venv. Typical run (server first, then):

    cd ~/code/learnrl/RoboEvalSolution && .venv-sim/bin/python -I ../roborl/vla/noise_probe.py states
    cd ~/code/learnrl/RoboEvalSolution && .venv-sim/bin/python -I ../roborl/vla/noise_probe.py probe --server ws://127.0.0.1:8790
    cd ~/code/learnrl/RoboEvalSolution && .venv-sim/bin/python -I ../roborl/vla/noise_probe.py continue --server ...

states    which episodes and decision states (written to <out>/states.json). Decisions fall every `replan` (8) env steps.
          Per episode: start (t = 0); pre-grasp = the decision whose chunk issues the first gripper close command (either
          arm) = 8 * floor(first close / 8); pre-lift = the decision during which the lift sub-goal (flag 4: tray >= 5 cm
          up) is first reached = 8 * floor(first lift step / 8), or the last decision of the episode if it never lifts.
probe     per state and checkpoint: the fixed seeded noise set (N + the zero noise, the same for every state and
          checkpoint), decoded by the server and each chunk executed open loop from the exact state (H steps, default
          30; the first `replan` of them are what one decision executes): fingertip paths (commanded = the chunk applied
          to the commanded flange pose, as play.py draws it; measured), sub-goal flags per step, tray pose, finger-tray
          gaps, termination. At the sensitivity stages also: base noises x random unit directions x eps (w + eps |w| d)
          and linear interpolations between a noise whose chunk reaches the next sub-goal and one that does not.
continue  per pre-grasp / pre-lift state, checkpoint and a subset of the noises: execute the first `replan` actions of
          that noise's chunk (from the probe), then run the episode closed loop to its end with the same checkpoint and
          seeded N(0, I) noise (replan 8, temperature 1, grippers at 0.5, the evaluation's budget) -> success, progress.

How states are reached and branched. The env is built and reset as the evaluation did (rollout.make_interface +
official make_env, seed, the bit-exact speedups) and the recorded env actions are applied (play.py's replay): every
step is checked against the recording (hand poses before the step, sub-goal flags after it). A branch is os.fork() of
the process at the state: the child gets an exact copy of everything (MuJoCo data, the evaluator's Python state,
numpy's RNG, the IK's caches) and the parent never moves until all branches of a state have forked. Each state also
gets a check branch that re-applies the recorded actions and must reproduce the recording bit for bit. Children that
render (continue) need Mesa llvmpipe without worker threads (LP_NUM_THREADS=0, set here): a fork keeps only the
calling thread. OpenBLAS runs the eval node's Zen kernels (play.py's note: otherwise replays drift).
Images: rendered here with llvmpipe (the eval rendered on its GPU): the policy sees nearly but not exactly the eval's
pixels, and runs fp32 on the CPU; both are the same for every checkpoint and noise.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pickle
import select
import sys
import threading
import time
import traceback
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Zen")  # before numpy: the eval node's kernels (bit-exact replays)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MUJOCO_GL"] = "egl"
os.environ["LP_NUM_THREADS"] = "0"  # llvmpipe renders in the calling thread: fork-safe, one CPU thread per process
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["GALLIUM_DRIVER"] = "llvmpipe"  # never the GPU (it drives the Windows display)
import numpy as np  # noqa: E402

CODE_ROOT = Path(os.environ.get("E3_CODE_ROOT", Path.home() / "code" / "learnrl" / "roborl_base"))
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))  # the frozen snapshot's vla/ (play.py's replay helpers, action_repr)

OUT_DEFAULT = Path.home() / "data" / "learnrl" / "reports" / "followups" / "e3"
RUN_DEFAULT = "nano_12M_cos_eval40"
FAMILY = "LiftTray"
# 6 successes (lengths 90-182 steps, both synchronous and one-arm-first grasps) and 6 failures (never grasped after
# closing; one arm only; both held but never lifted x2; lifted but not a success; late single grasp)
EPISODES_DEFAULT = (200002, 200004, 200009, 200012, 200022, 200036, 200007, 200008, 200003, 200010, 200019, 200033)
STAGES = ("start", "pregrasp", "prelift")
STAGE_ID = {s: i for i, s in enumerate(STAGES)}
NOISE_SEED = 20261211
HZ = 20


# ── shared helpers ────────────────────────────────────────────────────────────────────────────────────────────────
def ckpt_tag(name: str) -> str:
    return name.replace("/", "__")


def noise_set(H: int, n: int, seed: int = NOISE_SEED) -> np.ndarray:
    """The fixed noise set: n draws of N(0, I) [H, 14] (normalised action space) + the zero noise (row n)."""
    w = np.random.default_rng([seed, H, 0]).standard_normal((n, H, 14)).astype(np.float32)
    return np.concatenate([w, np.zeros((1, H, 14), np.float32)])


def sens_directions(H: int, bases: int, dirs: int, seed: int = NOISE_SEED) -> np.ndarray:
    """Unit-norm random directions [bases, dirs, H, 14] (fixed per H)."""
    d = np.random.default_rng([seed, H, 1]).standard_normal((bases, dirs, H, 14))
    return (d / np.linalg.norm(d.reshape(bases, dirs, -1), axis=-1)[..., None, None]).astype(np.float32)


def sens_noises(W: np.ndarray, bases: int, dirs: int, eps: list) -> np.ndarray:
    """[bases, len(eps), dirs, H, 14]: w_b + eps * |w_b| * d_bk (base noises = the first `bases` of the set)."""
    H = W.shape[1]
    D = sens_directions(H, bases, dirs)
    nrm = np.linalg.norm(W[:bases].reshape(bases, -1), axis=-1)
    out = W[:bases, None, None] + np.asarray(eps, np.float32)[None, :, None, None, None] * \
        nrm[:, None, None, None, None] * D[:, None]
    return out.astype(np.float32)


def dir_lookup(dirs: dict, ckpt: str, seed: int, stage: str):
    """The unit direction [H, 14] fitted for this state x checkpoint (reports/followups/e3/analyze_e3.py --dirs)."""
    k = f"{ckpt_tag(ckpt)}|{seed}|{stage}"
    return np.asarray(dirs[k], np.float32) if k in dirs else None


def dir_noises(H: int, u: np.ndarray, n: int, deltas: list) -> np.ndarray:
    """[len(deltas), n, H, 14]: FRESH N(0, I) noises (not the probe's set, on which u was fitted) moved by
    delta * sqrt(H * 14) * u, i.e. delta = the shift's RMS per coordinate (DSRL v3 bounds its noise's RMS to 0.5)."""
    v = np.random.default_rng([NOISE_SEED, H, 5]).standard_normal((n, H, 14)).astype(np.float32)
    return np.stack([v + np.float32(d * np.sqrt(H * 14)) * u[None] for d in deltas]).astype(np.float32)


def scale_noises(W: np.ndarray, n: int, scales: list) -> np.ndarray:
    """[n, len(scales), H, 14]: s * w for the first n noises of the set (DSRL v3 bounds its noise's RMS to 0.5)."""
    return (np.asarray(scales, np.float32)[None, :, None, None] * W[:n, None]).astype(np.float32)


def cont_noise(H: int, cont_seed: int, ep_seed: int, stage: str, i: int, call: int) -> np.ndarray:
    """Seeded N(0, I) for closed-loop continuation call `call` (independent of the checkpoint: paired across them)."""
    return np.random.default_rng([NOISE_SEED, 7, cont_seed, ep_seed, STAGE_ID[stage], i, call]).standard_normal(
        (1, H, 14)).astype(np.float32)


def import_sim():
    from vla import play

    _, rollout, tasks = play.import_sim(None)
    from roboeval_solution.sim import speedups
    from roboeval_solution.sim.metric_recorder import stage_row

    speedups.install()
    speedups.install_lazy_render()
    return play, rollout, tasks, speedups, stage_row


class Client:
    """One websocket to vla/noise_probe_server.py."""

    def __init__(self, url: str, timeout: float = 900.0):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        self._pack, self._unpack = msgpack_numpy.Packer(), msgpack_numpy.unpackb
        deadline = time.time() + timeout
        while True:
            try:
                self.ws = connect(url, compression=None, max_size=None, open_timeout=30, close_timeout=5)
                break
            except Exception:  # noqa: BLE001 - not up yet
                if time.time() > deadline:
                    raise
                time.sleep(2.0)
        self.meta = self.call({"type": "ping"})["metadata"]

    def call(self, msg: dict) -> dict:
        self.ws.send(self._pack.pack(msg))
        r = self._unpack(self.ws.recv())
        if "error" in r:
            raise RuntimeError(f"server: {r['error']}")
        return r

    def close(self):
        with contextlib.suppress(Exception):
            self.ws.close()


class ForkPool:
    """Run fn() in forked children of this process (at most n at once); results come back pickled through pipes."""

    def __init__(self, n: int):
        self.n, self.running, self.results = max(1, n), {}, []

    def submit(self, tag, fn):
        while len(self.running) >= self.n:
            self._reap()
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:  # child
            os.close(r)
            code = 0
            try:
                sys.stdout = open(os.devnull, "w")  # RoboEval prints "[WARN] IK did not converge" per step
                res = ("ok", fn())
            except BaseException:  # noqa: BLE001
                res = ("err", traceback.format_exc())
                code = 1
            try:
                with os.fdopen(w, "wb") as f:
                    f.write(pickle.dumps(res, protocol=pickle.HIGHEST_PROTOCOL))
            finally:
                os._exit(code)
        os.close(w)
        self.running[r] = (pid, tag, [])

    def _reap(self):
        ready, _, _ = select.select(list(self.running), [], [])
        for fd in ready:
            pid, tag, buf = self.running[fd]
            chunk = os.read(fd, 1 << 20)
            if chunk:
                buf.append(chunk)
                continue
            os.close(fd)
            os.waitpid(pid, 0)
            del self.running[fd]
            status, res = pickle.loads(b"".join(buf)) if buf else ("err", "child died without a result")
            if status != "ok":
                raise RuntimeError(f"branch {tag} failed:\n{res}")
            self.results.append((tag, res))

    def drain(self) -> list:
        while self.running:
            self._reap()
        out, self.results = self.results, []
        return out


class Episode:
    """One recorded evaluation episode, replayed in an env built and reset as the eval did, step by step against the
    recording (play.py's ReplayPlayer check, without the viewer)."""

    def __init__(self, rec, ep: dict, sim, cams: list):
        play, rollout, tasks, speedups, stage_row = sim
        self.play, self.ro, self.sp, self.stage_row = play, rollout, speedups, stage_row
        self.ep, self.family, self.seed = ep, ep["family"], int(ep["seed"])
        R = rec.arrays(ep)
        self.A = np.asarray(R["actions"], np.float32)
        self.rec_ee, self.rec_grip, self.rec_flags = (np.asarray(R[k]) for k in ("state_ee", "state_gripper",
                                                                                   "stage_flags"))
        self.N = len(self.A)
        self.max_steps = int(round(tasks.BUDGET_SECONDS[self.family] * HZ))
        self.task_id = int(tasks.TASK_TO_ID[self.family])
        self.iface = rollout.make_interface(list(cams), 256)
        self.env = rollout.make_env_any(self.family, play.VARIATION, self.iface)
        self.sp.set_render(self.env, False)
        self.obs, self.info = self.env.reset(seed=self.seed)
        ph = self.env._mojo.physics
        self.m, self.d = ph.model.ptr, ph.data.ptr
        self.kin = play.EEKin(self.env, rollout)
        self.gap = play.GapProbe.make(self.env, self.family)
        self.obj = getattr(self.env, "breakfast_tray", None)
        self.t = 0
        self.dev_mm, self.grip_dev, self.flag_bad, self.first_bad = 0.0, 0.0, 0, None

    # ── state readouts ──
    def flags_now(self) -> np.ndarray:
        return self.stage_row({"task_stage_reached": dict(self.env._evaluator._stage_flags)})

    def obj_pose(self) -> np.ndarray:
        if self.obj is None:
            return np.full(7, np.nan, np.float32)
        b = self.obj.body
        return np.concatenate([b.get_position(), b.get_quaternion()]).astype(np.float32)

    def gaps(self) -> np.ndarray:
        if self.gap is None:
            return np.full(2, np.nan, np.float32)
        return np.array([g for g, _ in self.gap(self.m, self.d)], np.float32)

    def hand_dev(self, t: int) -> tuple:
        ee = self.ro.ee_state(self.env).reshape(2, 6).astype(np.float64)
        pos = float(np.linalg.norm(ee[:, :3] - self.rec_ee[t].reshape(2, 6)[:, :3], axis=1).max() * 1000)
        grip = float(np.abs(np.asarray(self.obs["proprioception_grippers"], np.float32) - self.rec_grip[t]).max())
        return pos, grip

    def step(self, action: np.ndarray):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.obs, _, term, trunc, self.info = self.env.step(np.asarray(action, np.float32))
        return bool(self.env.success), bool(term), bool(trunc)

    # ── the recorded episode ──
    def replay_to(self, t_target: int):
        """Apply recorded actions up to (not including) step t_target, checking each step against the recording."""
        while self.t < t_target:
            t = self.t
            pos, grip = self.hand_dev(t)
            self.dev_mm, self.grip_dev = max(self.dev_mm, pos), max(self.grip_dev, grip)
            succ, term, trunc = self.step(self.A[t])
            if not np.array_equal(self.stage_row(self.info), self.rec_flags[t]):
                self.flag_bad += 1
                self.first_bad = t if self.first_bad is None else self.first_bad
            self.t += 1
            if (succ or term or trunc) and self.t < self.N:
                raise RuntimeError(f"{self.seed}: replay ended at step {self.t} (recording has {self.N})")
        return self.check()

    def check(self) -> dict:
        return {"t": self.t, "max_hand_dev_mm": self.dev_mm, "max_grip_dev": self.grip_dev,
                "flag_mismatch_steps": self.flag_bad, "first_flag_mismatch": self.first_bad,
                "exact": self.dev_mm == 0.0 and self.grip_dev == 0.0 and self.flag_bad == 0}

    def replay_to_end(self) -> dict:
        """The rest of the recording; the termination must be the recorded one at the recorded step."""
        term = ""
        while self.t < self.N:
            t = self.t
            pos, grip = self.hand_dev(t)
            self.dev_mm, self.grip_dev = max(self.dev_mm, pos), max(self.grip_dev, grip)
            succ, te, tr = self.step(self.A[t])
            if not np.array_equal(self.stage_row(self.info), self.rec_flags[t]):
                self.flag_bad += 1
                self.first_bad = t if self.first_bad is None else self.first_bad
            self.t += 1
            term = "success" if succ else "fail" if te else "unhealthy" if tr else (
                "budget" if self.t >= self.max_steps else "")
            if term:
                break
        out = self.check()
        out.update(termination=term or "running", steps=self.t, rec_termination=self.ep["termination"],
                   rec_steps=int(self.ep["steps"]))
        out["outcome_same"] = (out["termination"] == out["rec_termination"] and self.t == out["rec_steps"])
        out["exact"] = out["exact"] and out["outcome_same"]
        return out

    # ── branches (run in a forked child) ──
    def verify_branch(self, steps: int) -> dict:
        """Re-apply the recorded actions from this state (in a child): must reproduce the recording exactly."""
        t0 = self.t
        dev, gdev, bad = 0.0, 0.0, 0
        n = min(steps, self.N - t0)
        for k in range(n):
            pos, grip = self.hand_dev(t0 + k)
            dev, gdev = max(dev, pos), max(gdev, grip)
            succ, te, tr = self.step(self.A[t0 + k])
            bad += int(not np.array_equal(self.stage_row(self.info), self.rec_flags[t0 + k]))
            if succ or te or tr:
                n = k + 1
                break
        return {"t0": t0, "steps": n, "max_hand_dev_mm": dev, "max_grip_dev": gdev, "flag_mismatch_steps": bad,
                "exact": dev == 0.0 and gdev == 0.0 and bad == 0}

    def run_chunk(self, actions_env: np.ndarray, S: int, k_dec: int, thr: float = 0.5) -> dict:
        """Execute S env actions open loop (grippers binarised at thr, as rollout.py) from this state (in a child).
        Arrays index 0 = at the state, k = after step k; after a termination the last values repeat."""
        tip_m = np.zeros((S + 1, 2, 3), np.float32)
        tip_c = np.zeros((S + 1, 2, 3), np.float32)
        obj = np.zeros((S + 1, 7), np.float32)
        grip = np.zeros((S + 1, 2), np.float32)
        flags = np.zeros((S + 1, 5), np.uint8)
        tip_m[0], tip_c[0] = self.kin.measured(self.d), self.kin.commanded(self.d)
        obj[0], grip[0] = self.obj_pose(), np.asarray(self.obs["proprioception_grippers"], np.float32)
        flags[0] = self.flags_now()
        gaps = {0: self.gaps()}
        code, end = 0, S
        for k in range(S):
            a = np.asarray(actions_env[k], np.float32).copy()
            a[12:14] = (a[12:14] > thr).astype(np.float32)
            succ, te, tr = self.step(a)
            i = k + 1
            tip_m[i], tip_c[i] = self.kin.measured(self.d), self.kin.commanded(self.d)
            obj[i], grip[i] = self.obj_pose(), np.asarray(self.obs["proprioception_grippers"], np.float32)
            flags[i] = self.stage_row(self.info)
            if i == k_dec:
                gaps[k_dec] = self.gaps()
            if succ or te or tr:
                code, end = (1 if succ else 2 if te else 3), i
                for arr in (tip_m, tip_c, obj, grip, flags):
                    arr[i + 1:] = arr[i]
                break
        gaps["end"] = self.gaps()
        g8 = gaps.get(k_dec, gaps["end"])
        return {"tip_meas": tip_m, "tip_cmd": tip_c, "obj": obj, "grip": grip, "flags": flags, "code": code,
                "end": end, "gap0": gaps[0], "gap_dec": g8, "gap_end": gaps["end"]}

    def render(self) -> dict:
        """The policy cameras at this state (EGL / llvmpipe in this process), as rollout.py sends them."""
        return self.env._get_visual_obs()

    def request(self, images: dict, cams: list) -> dict:
        return {"images": {c: images[f"rgb_{c}"] for c in cams},
                "proprio": np.asarray(self.obs["proprioception"], np.float32),
                "grippers": np.asarray(self.obs["proprioception_grippers"], np.float32), "task_id": self.task_id}

    def commanded_paths(self, chunks: np.ndarray) -> np.ndarray:
        """[K, H + 1, 2, 3] commanded fingertip points of cumulative chunks [K, H, 14] from this state (play.Plan.path
        vectorised): flange pose after step k = commanded pose now composed with cumulative action k."""
        from scipy.spatial.transform import Rotation

        fpos, frot = self.kin.commanded_pose(self.d)
        K, H = chunks.shape[:2]
        out = np.empty((K, H + 1, 2, 3), np.float32)
        for arm, (p0, p1, r0, r1) in enumerate(((0, 3, 3, 6), (6, 9, 9, 12))):
            out[:, 0, arm] = self.kin.tip_of(fpos, frot)[arm]
            rots = Rotation.from_rotvec(chunks[:, :, r0:r1].reshape(-1, 3).astype(np.float64)).as_matrix() @ frot[arm]
            out[:, 1:, arm] = (fpos[arm] + chunks[:, :, p0:p1].reshape(-1, 3) + rots @ self.kin.tip[arm]).reshape(
                K, H, 3)
        return out


# ── states ────────────────────────────────────────────────────────────────────────────────────────────────────────
def define_states(rec, seeds, replan: int) -> list:
    out = []
    for seed in seeds:
        ep = rec.get(FAMILY, seed)
        why = rec.problem(FAMILY, seed)
        if why:
            raise SystemExit(why)
        R = rec.arrays(ep)
        A, F = np.asarray(R["actions"]), np.asarray(R["stage_flags"])
        N = len(A)
        close = A[:, 12:14] > 0.5
        c0 = int(np.flatnonzero(close.any(1))[0]) if close.any() else None
        lift = F[:, 3] > 0
        l0 = int(np.flatnonzero(lift)[0]) if lift.any() else None
        st = {"start": 0}
        if c0 is not None:
            st["pregrasp"] = replan * (c0 // replan)
        st["prelift"] = replan * ((l0 if l0 is not None else N - 1) // replan)
        first = {f"flag{j + 1}": (int(np.flatnonzero(F[:, j])[0]) if F[:, j].any() else None) for j in range(4)}
        out.append({"family": FAMILY, "seed": int(seed), "eval_index": int(seed) - 200000, "success": bool(ep["success"]),
                    "termination": ep["termination"], "steps": N, "tp": ep["metrics"]["tp"], "first_close": c0,
                    "first_lift": l0, "first_flags": first, "states": st,
                    "flags_at": {s: (F[t - 1].tolist() if t > 0 else [0] * 5) for s, t in st.items()}})
    return out


def cmd_states(a):
    sim_play = __import__("vla.play", fromlist=["play"])
    rec = sim_play.Recording(sim_play.resolve_run(a.run))
    seeds = [int(s) for s in a.episodes.split(",")] if a.episodes else list(EPISODES_DEFAULT)
    states = define_states(rec, seeds, a.replan)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "states.json").write_text(json.dumps({"run": a.run, "replan": a.replan, "episodes": states}, indent=1))
    for s in states:
        print(f"{s['seed']} {s['termination']:8s} {s['steps']:4d} steps, close {s['first_close']}, lift "
              f"{s['first_lift']}: {s['states']}")
    print(f"-> {out / 'states.json'}")


# ── probe ─────────────────────────────────────────────────────────────────────────────────────────────────────────
class Decoder(threading.Thread):
    """Background decodes on their own connection, so the server works while children run the previous chunks."""

    def __init__(self, url: str):
        super().__init__(daemon=True)
        import queue

        self.cl = Client(url)
        self.q_in, self.q_out = queue.Queue(), queue.Queue()

    def run(self):
        while True:
            job = self.q_in.get()
            if job is None:
                return
            tag, req = job
            try:
                self.q_out.put((tag, self.cl.call(req), None))
            except Exception as e:  # noqa: BLE001
                self.q_out.put((tag, None, repr(e)))


def run_set(E: Episode, pool: ForkPool, am: np.ndarray, ae: np.ndarray, S: int, k_dec: int) -> dict:
    """Execute every chunk of a set from the current state in forked children; stack the results."""
    K = len(am)
    for i in range(K):
        pool.submit(i, lambda i=i: E.run_chunk(ae[i], S, k_dec))
    res = dict(pool.drain())
    keys = res[0].keys()
    out = {k: np.stack([res[i][k] for i in range(K)]) for k in keys}
    out["chunk"] = am.astype(np.float32)
    out["chunk_env"] = ae.astype(np.float32)  # what was executed (the server's to_env, as in the evaluation)
    out["cmd_path"] = E.commanded_paths(am.astype(np.float64))
    return out


def gained(flags: np.ndarray, k: int) -> np.ndarray:
    """[K] any sub-goal flag newly set within the first k steps (flags [K, S + 1, 5], index 0 = at the state)."""
    return ((flags[:, min(k, flags.shape[1] - 1)] > flags[:, 0]).any(-1))


def cmd_probe(a):
    sim = import_sim()
    play = sim[0]
    out = Path(a.out).expanduser()
    meta_states = json.loads((out / "states.json").read_text())
    rec = play.Recording(play.resolve_run(meta_states["run"]))
    eps = meta_states["episodes"]
    if a.episodes:  # this subset, in this order
        by_seed = {e["seed"]: e for e in eps}
        eps = [by_seed[int(s)] for s in a.episodes.split(",")]
    main_cl = Client(a.server)
    ck_meta = main_cl.meta["ckpts"]
    ckpts = [c for c in (a.ckpts.split(",") if a.ckpts else list(ck_meta))]
    cams = main_cl.meta["cameras"]
    eps_list = [float(x) for x in a.eps.split(",")]
    stages = a.stages.split(",")
    sens_stages = set(a.sens_stages.split(",")) if a.sens_stages else set()
    dirs_file = dict(np.load(Path(a.dir_file).expanduser())) if a.dir_file else None
    dec = Decoder(a.server)
    dec.start()
    pool = ForkPool(a.forks)
    print(f"probe: {len(eps)} episodes x {stages} x {ckpts}; N={a.n}; OpenBLAS {play.openblas_core()}", flush=True)
    for e in eps:
        ep = rec.get(FAMILY, e["seed"])
        t_ep = time.time()
        E = Episode(rec, ep, sim, cams)
        checks = {}
        todo = sorted((t, s) for s, t in e["states"].items() if s in stages)
        for t_s, stage in todo:
            pre = E.replay_to(t_s)
            ver = None
            pool.submit("verify", lambda: E.verify_branch(a.verify_steps))
            ver = dict(pool.drain())["verify"]
            print(f"[{e['seed']} {stage} t={t_s}] replay {pre}; branch check {ver}", flush=True)
            checks[stage] = {"replay": pre, "branch": ver}
            sfx = "" if "base" in a.sets.split(",") else "_extra"
            if a.skip_done and all((out / "probe" / ckpt_tag(c) / f"{FAMILY}_s{e['seed']}_{stage}{sfx}.npz").is_file()
                                   for c in ckpts):
                print(f"[{e['seed']} {stage} t={t_s}] already probed: skipped", flush=True)
                continue
            t0 = time.time()
            imgs = E.render()
            req = E.request(imgs, cams)
            key = f"{FAMILY}_{e['seed']}_{t_s}"
            main_cl.call({"type": "encode", "key": key, **req})
            state_info = {"family": FAMILY, "seed": e["seed"], "stage": stage, "t": t_s, "flags": E.flags_now(),
                          "obj": E.obj_pose(), "gaps": E.gaps(), "tip_cmd": E.kin.commanded(E.d),
                          "tip_meas": E.kin.measured(E.d), "budget_left": E.max_steps - t_s,
                          "proprio": req["proprio"], "grippers": req["grippers"]}
            jobs = []
            sets = a.sets.split(",")
            for c in ckpts:
                H = int(ck_meta[c]["horizon"])
                W = noise_set(H, a.n)
                if "base" in sets:
                    dec.q_in.put(((c, "base"), {"type": "decode", "key": key, "ckpt": c, "noise": W}))
                    jobs.append((c, "base"))
                if "dir" in sets and stage in sens_stages and dirs_file is not None:
                    u = dir_lookup(dirs_file, c, e["seed"], stage)
                    if u is not None:  # fresh noises, shifted along the state's fitted "success direction"
                        dn = dir_noises(H, u, a.dir_n, [float(x) for x in a.dir_deltas.split(",")])
                        dec.q_in.put(((c, "dir"), {"type": "decode", "key": key, "ckpt": c,
                                                   "noise": dn.reshape(-1, H, 14)}))
                        jobs.append((c, "dir"))
                if "scale" in sets and stage in sens_stages:  # the first scale_n noises shrunk toward zero
                    sc = scale_noises(W, a.scale_n, [float(x) for x in a.scales.split(",")])
                    dec.q_in.put(((c, "scale"), {"type": "decode", "key": key, "ckpt": c,
                                                 "noise": sc.reshape(-1, H, 14)}))
                    jobs.append((c, "scale"))
            if stage in sens_stages and "sens" in sets:
                for c in ckpts:
                    H = int(ck_meta[c]["horizon"])
                    W = noise_set(H, a.n)
                    sn = sens_noises(W, a.sens_bases, a.sens_dirs, eps_list)
                    dec.q_in.put(((c, "sens"), {"type": "decode", "key": key, "ckpt": c,
                                                "noise": sn.reshape(-1, H, 14)}))
                    jobs.append((c, "sens"))
            results = {c: {} for c in ckpts}
            pending = len(jobs)
            while pending:
                (c, kind), resp, err = dec.q_out.get()
                pending -= 1
                if err:
                    raise RuntimeError(f"decode {c} {kind}: {err}")
                H = int(ck_meta[c]["horizon"])
                S = min(a.exec_steps, H) if a.exec_steps else H
                k_dec = min(a.replan, H)
                am, ae = np.asarray(resp["actions_model"]), np.asarray(resp["actions_env"])
                r = run_set(E, pool, am, ae, S, k_dec)
                results[c][kind] = r
                if kind == "base" and stage in sens_stages and a.interp_pairs and "interp" in sets:
                    # label: the next sub-goal reached within one decision (k_dec steps); if every noise or none does,
                    # within the whole chunk (S steps)
                    lab = gained(r["flags"][:a.n], k_dec)
                    lab_steps = k_dec
                    if lab.all() or not lab.any():
                        lab, lab_steps = gained(r["flags"][:a.n], S), S
                    pos, neg = np.flatnonzero(lab), np.flatnonzero(~lab)
                    if len(pos) and len(neg):
                        rng = np.random.default_rng([NOISE_SEED, 3, e["seed"], STAGE_ID[stage]])
                        P = min(a.interp_pairs, len(pos), len(neg))
                        pairs = np.stack([rng.choice(pos, P, replace=False), rng.choice(neg, P, replace=False)], 1)
                        W = noise_set(H, a.n)
                        al = np.linspace(0, 1, a.interp_points, dtype=np.float32)
                        # alpha 0 = the unsuccessful noise, 1 = the successful one
                        nz = np.stack([(1 - al)[:, None, None] * W[q] + al[:, None, None] * W[p] for p, q in pairs])
                        dec.q_in.put(((c, "interp"), {"type": "decode", "key": key, "ckpt": c,
                                                      "noise": nz.reshape(-1, H, 14)}))
                        results[c]["interp_pairs"] = pairs
                        results[c]["interp_alpha"] = al
                        results[c]["interp_label_steps"] = np.int64(lab_steps)
                        pending += 1
                print(f"[{e['seed']} {stage} t={t_s}] {c} {kind}: K={len(am)} decode {resp['ms'] / 1000:.1f} s; "
                      f"gain@{k_dec} {gained(r['flags'], k_dec).mean():.3f} gain@{S} {gained(r['flags'], S).mean():.3f}"
                      f"; {time.time() - t0:.0f} s since state", flush=True)
            main_cl.call({"type": "forget", "key": key})
            for c in ckpts:
                d = out / "probe" / ckpt_tag(c)
                d.mkdir(parents=True, exist_ok=True)
                arrays = {}
                for kind, r in results[c].items():
                    if isinstance(r, dict):
                        arrays.update({f"{kind}_{k}": v for k, v in r.items()})
                    else:
                        arrays[kind] = r
                arrays.update({f"state_{k}": np.asarray(v) for k, v in state_info.items() if k not in
                               ("family", "stage")})
                arrays["images"] = np.stack([np.asarray(imgs[f"rgb_{cm}"]) for cm in cams])
                if not results[c]:
                    continue
                suffix = "" if "base" in sets else "_extra"  # an add-on pass never overwrites the main probe
                np.savez_compressed(d / f"{FAMILY}_s{e['seed']}_{stage}{suffix}.npz", **arrays,
                                    meta=json.dumps({"ckpt": c, "ckpt_meta": ck_meta[c], "n": a.n, "eps": eps_list,
                                                     "sets": sets, "scales": a.scales, "scale_n": a.scale_n,
                                                     "dir_deltas": a.dir_deltas, "dir_n": a.dir_n,
                                                     "sens_bases": a.sens_bases, "sens_dirs": a.sens_dirs,
                                                     "replan": a.replan, "stage": stage, "t": t_s,
                                                     "seed": e["seed"], "check": checks[stage],
                                                     "noise_seed": NOISE_SEED}))
        fin = E.replay_to_end()
        checks["episode"] = fin
        print(f"[{e['seed']}] whole replay: {fin}; {time.time() - t_ep:.0f} s", flush=True)
        (out / "checks").mkdir(parents=True, exist_ok=True)
        sfx = "" if "base" in a.sets.split(",") else "_extra"
        (out / "checks" / f"{FAMILY}_s{e['seed']}{sfx}.json").write_text(json.dumps(checks, indent=1, default=float))
        E.env.close()
    dec.q_in.put(None)


# ── closed-loop continuation ──────────────────────────────────────────────────────────────────────────────────────
def continuation(E: Episode, url: str, ckpt: str, H: int, first_env: np.ndarray, replan: int, cams: list,
                 cont_seed: int, stage: str, i: int) -> dict:
    """In a forked child: the first `replan` actions of the probed chunk, then the episode closed loop to its end."""
    t_s = E.t
    cl = None
    calls, prog = 0, []
    term = ""
    plan = np.asarray(first_env, np.float32)
    t = t_s
    while True:
        for k in range(min(replan, H)):
            a = plan[k].copy()
            a[12:14] = (a[12:14] > 0.5).astype(np.float32)
            succ, te, tr = E.step(a)
            t += 1
            term = "success" if succ else "fail" if te else "unhealthy" if tr else (
                "budget" if t >= E.max_steps else "")
            if term:
                break
        prog.append((t, E.flags_now()[:4].tolist()))
        if term:
            break
        if cl is None:
            cl = Client(url)
        imgs = E.render()
        r = cl.call({"type": "act", "ckpt": ckpt, **E.request(imgs, cams),
                     "noise": cont_noise(H, cont_seed, E.seed, stage, i, calls)})
        plan = np.asarray(r["actions_env"], np.float32)
        calls += 1
    if cl is not None:
        cl.close()
    f = E.flags_now()
    return {"success": term == "success", "termination": term, "t_end": t, "calls": calls,
            "flags": f.tolist(), "progress": float(f[:4].mean()), "trace": prog}


def safe_continuation(*args) -> dict:
    try:
        return continuation(*args)
    except Exception:  # noqa: BLE001 - one lost continuation must not end the run; it is recorded and skipped
        return {"error": traceback.format_exc(limit=4), "success": None}


def cmd_continue(a):
    sim = import_sim()
    play = sim[0]
    out = Path(a.out).expanduser()
    meta_states = json.loads((out / "states.json").read_text())
    rec = play.Recording(play.resolve_run(meta_states["run"]))
    eps = meta_states["episodes"]
    if a.episodes:  # this subset, in this order
        by_seed = {e["seed"]: e for e in eps}
        eps = [by_seed[int(s)] for s in a.episodes.split(",")]
    cl = Client(a.server)
    ck_meta, cams = cl.meta["ckpts"], cl.meta["cameras"]
    cl.close()
    ckpts = a.ckpts.split(",") if a.ckpts else list(ck_meta)
    stages = a.stages.split(",")
    idx = list(range(a.n_cont))
    seeds = [int(s) for s in a.cont_seeds.split(",")]
    pool = ForkPool(a.forks)
    print(f"continue: {len(eps)} episodes x {stages} x {ckpts}; noises {idx[0]}..{idx[-1]} x seeds {seeds}", flush=True)
    files: dict = {}  # (ckpt, seed, stage) -> (path, results so far)
    t_run = time.time()

    def collect():
        """Save what finished children returned (the parent never waits at a state: children run on after it moves)."""
        got = pool.results
        pool.results = []
        touched = set()
        for (fk, k), r in got:
            files[fk][1][k] = r
            touched.add(fk)
        for fk in touched:
            f_out, done = files[fk]
            f_out.parent.mkdir(parents=True, exist_ok=True)
            f_out.write_text(json.dumps(done))
        if touched:
            n = sum(len(d) for _, d in files.values())
            print(f"  {n} continuations saved ({time.time() - t_run:.0f} s)", flush=True)

    for e in eps:
        need = [out / "probe" / ckpt_tag(c) / f"{FAMILY}_s{e['seed']}_{st}.npz" for c in ckpts for st in stages
                if st in e["states"]]
        while a.wait and not all(f.is_file() for f in need):  # the probe of this episode is still running
            if pool.running:
                pool._reap()
                collect()
            else:
                time.sleep(20)
        ep = rec.get(FAMILY, e["seed"])
        E = Episode(rec, ep, sim, cams)
        for t_s, stage in sorted((t, s) for s, t in e["states"].items() if s in stages):
            pre = E.replay_to(t_s)
            if not pre["exact"]:
                print(f"WARNING {e['seed']} {stage}: replay not exact: {pre}", flush=True)
            n_new = 0
            for j in seeds:
                for c in ckpts:
                    fk = (c, e["seed"], stage)
                    if fk not in files:
                        f_out = out / "continue" / ckpt_tag(c) / f"{FAMILY}_s{e['seed']}_{stage}.json"
                        files[fk] = (f_out, json.loads(f_out.read_text()) if f_out.is_file() else {})
                    done = files[fk][1]
                    pz = np.load(out / "probe" / ckpt_tag(c) / f"{FAMILY}_s{e['seed']}_{stage}.npz")
                    if int(pz["state_t"]) != t_s:
                        raise SystemExit(f"probe state t {int(pz['state_t'])} != {t_s}")
                    first = np.asarray(pz["base_chunk_env"])  # the env deltas the probe executed
                    H = first.shape[1]
                    for i in idx:
                        k = f"{i}_{j}"
                        if k in done:
                            continue
                        fe = first[i]
                        pool.submit((fk, k), lambda fe=fe, i=i, j=j, c=c, H=H: safe_continuation(
                            E, a.server, c, H, fe, a.replan, cams, j, stage, i))
                        n_new += 1
                        collect()
            print(f"[{e['seed']} {stage} t={t_s}] {n_new} continuations forked", flush=True)
        E.env.close()
    while pool.running:
        pool._reap()
        collect()
    for (c, sd, st), (f_out, done) in sorted(files.items()):
        ok = [v["success"] for v in done.values() if v.get("success") is not None]
        print(f"{c} {sd} {st}: success {np.mean(ok) if ok else float('nan'):.3f} over {len(ok)} "
              f"({len(done) - len(ok)} errors)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("states", "probe", "continue"):
        q = sub.add_parser(name)
        q.add_argument("--out", default=str(OUT_DEFAULT))
        q.add_argument("--episodes", default="", help="comma list of LiftTray seeds (default: states.json's)")
        q.add_argument("--replan", type=int, default=8, help="actions executed per decision (min(8, H) for short H)")
        if name == "states":
            q.add_argument("--run", default=RUN_DEFAULT, help="eval run (episodes.jsonl + stores/)")
        else:
            q.add_argument("--server", default="ws://127.0.0.1:8790")
            q.add_argument("--ckpts", default="", help="comma list of server checkpoint names (default: all)")
            q.add_argument("--forks", type=int, default=3, help="concurrent branch processes (1 CPU thread each)")
        if name == "probe":
            q.add_argument("--n", type=int, default=256, help="noise set size (+ the zero noise)")
            q.add_argument("--stages", default=",".join(STAGES))
            q.add_argument("--exec-steps", type=int, default=0, help="open-loop steps per chunk (default: H)")
            q.add_argument("--verify-steps", type=int, default=30)
            q.add_argument("--sens-stages", default="pregrasp,prelift")
            q.add_argument("--sens-bases", type=int, default=16)
            q.add_argument("--sens-dirs", type=int, default=4)
            q.add_argument("--eps", default="0.01,0.03,0.1,0.3,1.0")
            q.add_argument("--interp-pairs", type=int, default=2)
            q.add_argument("--interp-points", type=int, default=21)
            q.add_argument("--skip-done", type=int, default=1, help="skip states whose outputs exist (resume)")
            q.add_argument("--sets", default="base,sens,interp",
                           help="base, sens, interp, scale; without base the outputs are <state>_extra.npz")
            q.add_argument("--dir-file", default="", help="dir set: npz of fitted unit directions (analyze_e3.py)")
            q.add_argument("--dir-n", type=int, default=32, help="dir set: fresh noises per shift")
            q.add_argument("--dir-deltas", default="0,0.25,0.5,1.0", help="dir set: shift RMS per coordinate")
            q.add_argument("--scale-n", type=int, default=64, help="scale set: the first n noises of the set ...")
            q.add_argument("--scales", default="0.25,0.5,0.75", help="... multiplied by each of these")
        if name == "continue":
            q.add_argument("--stages", default="pregrasp,prelift")
            q.add_argument("--n-cont", type=int, default=16, help="noises 0 .. n-1 of the set")
            q.add_argument("--cont-seeds", default="0", help="continuation noise seeds per first noise")
            q.add_argument("--wait", action="store_true", help="wait for each episode's probe outputs (run beside it)")
    a = p.parse_args()
    {"states": cmd_states, "probe": cmd_probe, "continue": cmd_continue}[a.cmd](a)


if __name__ == "__main__":
    main()
