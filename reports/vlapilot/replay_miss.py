"""How far were the fingers from the object when the policy closed a gripper? Replays recorded eval episodes on the
CPU and measures the finger-to-object gap at every grasp attempt. CPU only, no rendering.

    # measure: runs in RoboEvalSolution's simulator venv (re-executes itself there if started with another python)
    ~/code/learnrl/RoboEvalSolution/.venv-sim/bin/python reports/vlapilot/replay_miss.py measure \\
        ~/data/learnrl/vla_eval/nano_bc1_1M [--workers 12] [--limit N] [--force]
    # figure: needs matplotlib (re-executes itself with the system `python3 -I` if this python lacks it)
    python3 -I reports/vlapilot/replay_miss.py plot nano_bc1_1M [nano_bc1_3M ...]

Replay. Each episode of an eval run (anyscale/jobs/eval_vla.sh -> RoboEvalSolution's rollout.py) is rebuilt exactly
as rollout.py / vla/play.py build it (play.import_sim, rollout.make_env_any with the PositionAndOrientation variation,
the bit-exact sim speedups, env.reset(seed=<recorded seed>)), with no cameras (rendering does not touch the physics).
The recorded `actions` row t is the exact env action of env step t (ee deltas per step, grippers already binarised
at 0.5, 1 = close; columns 12/13 = left/right), recorded before the step together with that step's observation
(state_ee[t] = rollout.ee_state before step t, stage_flags[t] = the flags after it). Replaying the rows through
env.step reproduces the episode. Bit-exactness needs one thing: the IK inside env.step (RoboEval robot.py:
np.linalg.svd per iteration) goes through OpenBLAS, whose CPU-specific kernels round differently. The eval node is an
AMD EPYC (g6.xlarge), where numpy's OpenBLAS picks its "Zen" kernels; it does not recognise this Intel CPU (Core Ultra
9 285K) and falls back to its generic "Prescott" (SSE3) kernels, and replays drift from the first non-trivial IK solve
(5 cm by the end of an episode, stage flags off). "Haswell" kernels (which Zen reuses) were also exact on the two
episodes tried. This module therefore sets OPENBLAS_CORETYPE=Zen when it is loaded before numpy (an existing value
wins), Replayer warns if the active kernels are neither Zen nor Haswell (blas_core()), and every replayed episode is checked
against its recording: max deviation of the measured hand positions (state_ee) and of the gripper states, number of
steps whose stage flags differ, and the outcome. A check phase replays one episode per task first and stops (unless
--force) if anything deviates by more than 1 mm or any stage flag differs.

Grasp attempt = a step t where an arm's gripper command goes open -> closed (the command before step 0 counts as
open; the grippers start open). At each attempt, in the state the close command is applied to (frame t, fingers
still open):
  * target: the task's object(s), from the env (LiftPot kitchenpot, LiftTray breakfast_tray, StackTwoBlocks either
    block, StackSingleBookShelf / PickSingleBookFromTable books[0], CubeHandover the cube (a Rod), PackBox either flap
    geom (packing_box.flap_1 / flap_2), RotateValve either valve handle geom (valves[i].valve)). With two candidates
    the one nearest to that arm's fingers at frame t is the attempt's target.
  * gap_mm: the true surface gap, min over the arm's two finger pads (left_finger / right_finger bodies, their
    collidable geoms: the finger mesh and the fingertip pad box) and the target's collider geoms of
    mujoco.mj_geomDistance, or, for a pair in contact, MuJoCo's own contact distance (signed: < 0 = penetration;
    mj_geomDistance in MuJoCo 3.3.3 returns wrong positive values for penetrating box-box pairs, and matches an
    independent distance to 0.014 mm for separated ones). Meshes count as their convex hulls, as in MuJoCo's own
    collision detection (so the gap is the one the contacts, hence the holding check, see).
  * gap_far_mm: the same for the farther of the two pads (both pads must touch for the env to call it a hold).
  * gap_min_pre_mm: min of gap_mm over frames t-10..t (the closest approach just before closing).
  * cmd_steps: how many steps the close command lasted. The fingers need ~5 steps (0.25 s) to close fully on air
    (recorded state_gripper, median over sustained closes: 1.0, 0.6, 0.4, 0.2, 0.1, 0.1, 0); on an object they stop
    at ~0.4 after ~3 steps.
  * became_hold: the env's own check robot.is_gripper_holding_object(target, side) (= both pad bodies in contact
    with the target; the stage flags are built from it) is true at some frame t+1..t+min(20, cmd_steps), i.e. after
    one of the steps this close command lasted (at most 20 = 1 s; a hold that only comes with a later re-close is
    that attempt's). hold_after = steps until the first such frame. post_frames = the window's length.
  * gap_after_mm: min of gap_far_mm over the same frames: <= 0 iff both pads touched at once; for a miss, by how much
    the worse finger still missed once the gripper had closed.
  * held_at_cmd / held_prev: the env already counted the gripper as holding the target at frame t / at some frame
    t-10..t-1 (a re-close with the target in hand, e.g. after a one-step open blip).
  Summary and figure count only committed attempts on a target not already in hand: held_at_cmd = held_prev = 0 and
  cmd_steps >= 5 (shorter closes are blips whose fingers never close). Everything is in the CSV.

Outputs (in ~/data/learnrl/reports/vlapilot/): miss_<run>.csv (one row per attempt, plus the episode's replay
deviation), a per-task summary on stdout, and fig_pilot_miss.png (plot: per task, one sub-row per run (first run
hollow, later filled); left, gap_mm at the counted attempts, became a hold vs missed; right, gap_after_mm of the
misses). With several runs, plot also prints, per task, whether the hold-share change against the first run comes
from closing nearer (counterfactual: the new run's gap mix x the first run's hold rate per gap bin) or from converting
better at the same gap, and the far-finger gap. measure takes a run dir or a run name under ~/data/learnrl/vla_eval/.

Importable (simulator venv; import this module before numpy, or export OPENBLAS_CORETYPE=Zen yourself):
load_episode(run_dir, family, seed) -> {"meta", actions, state, state_gripper, state_ee, stage_flags, sc, frame_index}
(seed raw or an eval episode index), Replayer().reset(family, seed) / .step(actions[t]) / .ee_state(),
check_replay(run_dir, family, seed) -> deviations from the recording, blas_core() -> the active OpenBLAS kernels.
The determinism result and the exact action-application recipe: ~/data/learnrl/reports/vlapilot/replay_determinism.txt.

Caveats: the gap is a closest-surface distance, not the env's target_distance metric (that one is a body-origin
distance, e.g. lift_pot.py distance(gripper.body, pot.body), and is never ~0). Convex hulls make the gap to a concave
mesh (the pot) a lower bound on the true mesh distance. "Holding" needs both pads in contact in the same frame, so a
finger resting on the object with the other in the air is a miss. Frames are 50 ms apart (20 Hz).
"""
from __future__ import annotations

import os
import sys

if "numpy" not in sys.modules:  # OpenBLAS reads these when numpy loads (if numpy came first: export them yourself)
    os.environ.setdefault("OPENBLAS_CORETYPE", "Zen")  # = the eval node's kernels: bit-exact replay (see above)
    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_k, "1")  # the sim is single-threaded numpy, as in rollout.py
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never the GPU

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # roborl
SIM_PY = ROOT.parent / "RoboEvalSolution" / ".venv-sim" / "bin" / "python"
EVAL_DIR = Path.home() / "data" / "learnrl" / "vla_eval"
OUT = Path.home() / "data" / "learnrl" / "reports" / "vlapilot"
FAMILIES = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
            "PickSingleBookFromTable", "RotateValve")  # roboeval_solution.data.tasks.TASK_FAMILIES order
PRE, POST = 10, 20  # frames before / after an attempt
MIN_CMD = 5  # steps a close command must last to count as a committed attempt (fingers close fully in ~5 steps)
DISTMAX = 1.0  # m, mj_geomDistance cap
CHECK_TOL_M = 1e-3  # check phase: stop if a replay deviates more than this (or any stage flag differs)
ARMS = ("left", "right")  # action columns 12 / 13; env.robot.grippers order (asserted)

# family -> env -> [(name, object for robot.is_gripper_holding_object)]
TARGETS = {
    "LiftPot": lambda e: [("pot", e.kitchenpot)],
    "LiftTray": lambda e: [("tray", e.breakfast_tray)],
    "StackTwoBlocks": lambda e: [("block0", e.blocks[0]), ("block1", e.blocks[1])],
    "StackSingleBookShelf": lambda e: [("book", e.books[0])],
    "CubeHandover": lambda e: [("cube", e.cube)],
    "PackBox": lambda e: [("flap1", e.packing_box.flap_1), ("flap2", e.packing_box.flap_2)],
    "PickSingleBookFromTable": lambda e: [("book", e.books[0])],
    "RotateValve": lambda e: [("valve0", e.valves[0].valve), ("valve1", e.valves[1].valve)],
}

CSV_FIELDS = ("run", "family", "seed", "episode_success", "termination", "steps", "arm", "step", "t_s", "target",
              "gap_mm", "gap_far_mm", "gap_min_pre_mm", "became_hold", "hold_after", "gap_after_mm", "held_at_cmd",
              "held_prev", "cmd_steps", "opening", "post_frames", "replay_ee_dev_mm", "replay_flag_diff")


# ── recordings and replay (importable; the replay part needs the simulator venv) ─────────────────────────────────
REC_KEYS = ("actions", "state", "state_gripper", "state_ee", "stage_flags", "sc", "frame_index")


def blas_core() -> str:
    """The kernel set numpy's bundled OpenBLAS runs in this process ("Zen" = the eval node's, needed for bit-exact
    replays; set OPENBLAS_CORETYPE=Zen before numpy is first imported). "" if it cannot be queried."""
    import ctypes

    for lib in sorted((Path(np.__file__).resolve().parent.parent / "numpy.libs").glob("libopenblas*")):
        try:
            so = ctypes.CDLL(str(lib))
        except OSError:
            continue
        for name in ("openblas_get_corename64_", "openblas_get_corename"):
            f = getattr(so, name, None)
            if f is not None:
                f.restype = ctypes.c_char_p
                return f().decode()
    return ""


def eval_seed(family: str, seed: int) -> int:
    """A seed < 100000 is an eval episode index i: seed = 100000 * (1 + task index) + i (eval_vla.sh / play.py)."""
    return 100_000 * (1 + FAMILIES.index(family)) + seed if seed < 100_000 else seed


def read_rows(store: Path, k: int, keys=REC_KEYS) -> dict:
    """Per-frame arrays of episode k (= index into the store's episodes.json) of one store (stores/w*)."""
    store = Path(store)
    idx = np.flatnonzero(np.asarray(np.load(store / "arrays" / "episode_index.npy", mmap_mode="r")) == k)
    return {key: np.asarray(np.load(store / "arrays" / f"{key}.npy", mmap_mode="r")[idx]) for key in keys}


def load_episode(run_dir, family: str, seed: int) -> dict:
    """One recorded eval episode: {"meta": its episodes.jsonl record (+ "store_dir", the local store), **arrays}.

    seed: the raw seed or an eval episode index (< 100000). Arrays (rows = env steps 0..steps-1): actions [N,14] = the
    exact env action of step t (per-step ee deltas, grippers binarised, 1 = close; [l dpos, l drot, r dpos, r drot,
    l grip, r grip]); state [N,36], state_gripper [N,2], state_ee [N,12] (rollout.ee_state) = observation BEFORE step
    t; stage_flags [N,5], sc [N] = AFTER step t; frame_index [N]."""
    run = Path(run_dir).expanduser()
    seed = eval_seed(family, int(seed))
    for line in open(run / "episodes.jsonl"):
        e = json.loads(line) if line.strip() else {}
        if e.get("family") == family and int(e.get("seed", -1)) == seed:
            break
    else:
        raise KeyError(f"{family} seed {seed} not in {run / 'episodes.jsonl'}")
    if e.get("store") is None:
        raise KeyError(f"{family} seed {seed}: no recording")
    st = run / "stores" / Path(e["store"]).name
    arr = read_rows(st, int(e["store_episode_index"]))
    assert len(arr["actions"]) == e["steps"] and np.array_equal(arr["frame_index"], np.arange(e["steps"]))
    return {"meta": {**e, "store_dir": str(st)}, **arr}


class Replayer:
    """Rebuilds eval episodes exactly as rollout.py / vla/play.py build them (play.import_sim, rollout.make_env_any
    with the PositionAndOrientation variation, the bit-exact speedups), without cameras. One env at a time, rebuilt
    when the family changes (reuse across episodes stays bit-exact).

        r = Replayer()
        obs, info = r.reset("LiftPot", 100012)
        for a in ep["actions"]: obs, rew, term, trunc, info = r.step(a)

    Needs OPENBLAS_CORETYPE=Zen in the environment before numpy loads (warns otherwise)."""

    def __init__(self, cameras=(), resolution: int = 256):
        import warnings

        if blas_core() not in ("Zen", "Haswell"):
            warnings.warn(f"OpenBLAS runs '{blas_core()}' kernels, the eval node ran 'Zen': replays will drift from "
                          f"the recording (export OPENBLAS_CORETYPE=Zen before numpy is imported)", stacklevel=2)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from vla import play

        play.setup_process_env(gpu_render=False, headless=True)  # no CUDA; software GL if anything ever renders
        _, self.ro, _ = play.import_sim(None)
        import mujoco
        from roboeval.const import HandSide
        from roboeval.utils.physics_utils import get_colliders
        from roboeval_solution.sim import speedups
        from roboeval_solution.sim.metric_recorder import stage_row

        speedups.install()  # bit-exact, as in rollout.py
        speedups.install_lazy_render()
        with contextlib.suppress(ImportError):  # dm_control's "Failed to converge after 39 steps" (reset-time IK)
            from absl import logging as absl_logging

            absl_logging.set_verbosity(absl_logging.ERROR)
        self.mj, self.sides, self.get_colliders = mujoco, (HandSide.LEFT, HandSide.RIGHT), get_colliders
        self.speedups, self.stage_row, self.play = speedups, stage_row, play
        self.iface = self.ro.make_interface(list(cameras), resolution)  # rendering never touches the physics
        self.render = bool(cameras)
        self.family = self.env = None

    def get_env(self, family: str):
        if family != self.family:
            if self.env is not None:
                self.env.close()
            self.env = env = self.ro.make_env_any(family, self.play.VARIATION, self.iface)
            self.family = family
            assert tuple(env.robot.grippers) == self.sides, f"gripper order {tuple(env.robot.grippers)}"
            ph = env._mojo.physics
            self.m, self.d = ph.model.ptr, ph.data.ptr
            # per arm: per pad body, its collidable geom ids (Gripper.is_holding_object's pads)
            self.pads = [[[int(ph.bind(g.mjcf).element_id) for g in body.geoms if g.is_collidable()]
                          for body in env.robot.grippers[s]._pad_bodies] for s in self.sides]
            self.targets = []
            for name, obj in TARGETS[family](env):
                col = self.get_colliders(obj)
                col = [col] if not isinstance(col, (list, tuple)) else list(col)
                self.targets.append((name, obj, [int(ph.bind(g.mjcf).element_id) for g in col]))
        return self.env

    def reset(self, family: str, seed: int):
        """env.reset(seed) of the episode (raw seed or eval episode index). Seeds numpy's global RNG, as in the eval:
        do not draw from np.random between this and the end of the replay."""
        env = self.get_env(family)
        self.speedups.set_render(env, self.render)
        return env.reset(seed=eval_seed(family, int(seed)))

    def step(self, action):
        """One env step with a recorded actions row (applied as is: it is the exact env action)."""
        return self.env.step(np.asarray(action, np.float32))

    def ee_state(self) -> np.ndarray:
        """[12] = what state_ee records (flange position + rotvec per arm)."""
        return self.ro.ee_state(self.env)

    def measure(self):
        """Per arm, per target: (nearest-pad gap, farther-pad gap) in m and the env's holding check."""
        gd, m, d = self.mj.mj_geomDistance, self.m, self.d
        # pairs in contact: MuJoCo's own contact distance (what the holding check sees). mj_geomDistance (MuJoCo
        # 3.3.3) is wrong for penetrating box-box pairs (finger pad box vs block/cube: +7.7 mm where the contact
        # says -0.6 mm, same state); for separated pairs it matched an independent box/mesh distance to 0.014 mm.
        con: dict = {}
        if d.ncon:
            for g1, g2, dist in zip(d.contact.geom1.tolist(), d.contact.geom2.tolist(), d.contact.dist.tolist()):
                k = (g1, g2) if g1 < g2 else (g2, g1)
                con[k] = min(con.get(k, math.inf), dist)

        def gap(g, h):
            k = (g, h) if g < h else (h, g)
            return con[k] if k in con else gd(m, d, g, h, DISTMAX, None)

        near = np.empty((2, len(self.targets)))
        far = np.empty_like(near)
        hold = np.zeros(near.shape, bool)
        for a, side in enumerate(self.sides):
            for c, (_, obj, tids) in enumerate(self.targets):
                per_pad = [min(gap(g, h) for g in pad for h in tids) for pad in self.pads[a]]
                near[a, c], far[a, c] = min(per_pad), max(per_pad)
                hold[a, c] = self.env.robot.is_gripper_holding_object(obj, side)
        return near, far, hold

    def run(self, family: str, seed: int, rec: dict, need=()) -> tuple[dict, dict]:
        """Replay a recording (load_episode / read_rows arrays) from reset; compare with it every step. Returns the
        deviations {ee_dev_mm, grip_dev, flag_diff, success_replay, steps} and measure() at the frames in `need`
        (frame t = the state before step t; frame N = after the last step)."""
        A = rec["actions"].astype(np.float32)
        N = len(A)
        obs, info = self.reset(family, seed)
        meas, ee_dev, grip_dev, flag_diff, success = {}, 0.0, 0.0, 0, False
        for t in range(N):
            if t in need:
                meas[t] = self.measure()
            ee = self.ee_state().reshape(2, 6)[:, :3]
            ee_dev = max(ee_dev, float(np.abs(ee - rec["state_ee"][t].reshape(2, 6)[:, :3]).max()))
            grip_dev = max(grip_dev, float(np.abs(np.asarray(obs["proprioception_grippers"]) - rec["state_gripper"][t]).max()))
            obs, _, terminated, truncated, info = self.step(A[t])
            success = bool(self.env.success)
            flag_diff += int(not np.array_equal(self.stage_row(info), rec["stage_flags"][t]))
        if N in need:
            meas[N] = self.measure()
        return {"steps": N, "ee_dev_mm": ee_dev * 1e3, "grip_dev": grip_dev, "flag_diff": flag_diff,
                "success_replay": success}, meas

    def replay(self, ep: dict) -> tuple[dict, list]:
        """One episode of load_episodes(): deviations from the recording + one row per grasp attempt."""
        rec = read_rows(Path(ep["store"]), ep["k"], ("actions", "state_ee", "state_gripper", "stage_flags", "frame_index"))
        N = len(rec["actions"])
        assert N == ep["steps"] and np.array_equal(rec["frame_index"], np.arange(N)), (ep["family"], ep["seed"])
        grip = rec["actions"][:, 12:14] > 0.5
        attempts = [(a, t) for a in range(2) for t in range(N) if grip[t, a] and not (t > 0 and grip[t - 1, a])]
        need = set()
        for _, t in attempts:
            need.update(range(max(0, t - PRE), min(N, t + POST) + 1))
        dev, meas = self.run(ep["family"], ep["seed"], rec, need)
        epr = {"family": ep["family"], "seed": ep["seed"], **dev, "success_rec": bool(ep["success"]),
               "n_attempts": len(attempts)}
        ee_dev, flag_diff = dev["ee_dev_mm"] / 1e3, dev["flag_diff"]
        rows = []
        for a, t in attempts:
            near, far, hold = meas[t]
            c = int(np.argmin(near[a]))
            pre = range(max(0, t - PRE), t)
            n_cmd = int(np.argmin(grip[t:, a])) if not grip[t:, a].all() else N - t
            post = range(t + 1, t + min(POST, n_cmd) + 1)  # after the steps this close command lasted (<= 20)
            hold_frames = [f for f in post if meas[f][2][a, c]]
            rows.append({
                "run": ep["run"], "family": ep["family"], "seed": ep["seed"], "episode_success": int(ep["success"]),
                "termination": ep["termination"], "steps": N, "arm": ARMS[a], "step": t, "t_s": round(t / 20, 2),
                "target": self.targets[c][0],
                "gap_mm": round(near[a, c] * 1e3, 2), "gap_far_mm": round(far[a, c] * 1e3, 2),
                "gap_min_pre_mm": round(min(meas[f][0][a, c] for f in [*pre, t]) * 1e3, 2),
                "became_hold": int(bool(hold_frames)),
                "hold_after": hold_frames[0] - t if hold_frames else "",
                "gap_after_mm": round(min(meas[f][1][a, c] for f in post) * 1e3, 2) if len(post) else "",
                "held_at_cmd": int(hold[a, c]), "held_prev": int(any(meas[f][2][a, c] for f in pre)),
                "cmd_steps": n_cmd, "opening": round(float(rec["state_gripper"][t, a]), 3), "post_frames": len(post),
                "replay_ee_dev_mm": round(ee_dev * 1e3, 4), "replay_flag_diff": flag_diff,
            })
        return epr, rows


def check_replay(run_dir, family: str, seed: int, replayer: Replayer | None = None) -> dict:
    """Replay one recorded episode and report its deviation from the recording (all zero = bit-exact)."""
    ep = load_episode(run_dir, family, seed)
    r = replayer or Replayer()
    dev, _ = r.run(family, ep["meta"]["seed"], ep)
    return {**dev, "success_rec": bool(ep["meta"]["success"]), "blas_core": blas_core()}


_REPLAYER = None


def _work(chunk: list) -> list:
    global _REPLAYER
    if _REPLAYER is None:
        _REPLAYER = Replayer()
    out = []
    for ep in chunk:
        t0 = time.perf_counter()
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):  # RoboEval's "[WARN] IK did not converge"
            epr, rows = _REPLAYER.replay(ep)
        epr["wall_s"] = time.perf_counter() - t0
        out.append((epr, rows))
    return out


def load_episodes(run: Path) -> list[dict]:
    """All recorded episodes of a run (lightweight records, for measure)."""
    eps = []
    for line in open(run / "episodes.jsonl"):
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("store") is None or e.get("store_episode_index") is None:
            print(f"skip (no recording): {e['family']} seed {e['seed']}")
            continue
        eps.append({"run": run.name, "family": e["family"], "seed": int(e["seed"]), "success": bool(e["success"]),
                    "termination": e["termination"], "steps": int(e["steps"]),
                    "store": str(run / "stores" / Path(e["store"]).name), "k": int(e["store_episode_index"])})
    return sorted(eps, key=lambda e: (FAMILIES.index(e["family"]), e["seed"]))


def run_pool(chunks: list, workers: int, ctx):
    with ctx.Pool(min(workers, len(chunks))) as pool:
        for res in pool.imap_unordered(_work, chunks):
            yield from res


def deviation_line(eprs: list) -> str:
    return (f"{len(eprs)} episodes: max |state_ee| deviation {max(e['ee_dev_mm'] for e in eprs):.4f} mm, max gripper "
            f"state deviation {max(e['grip_dev'] for e in eprs):.2g}, steps with different stage flags "
            f"{sum(e['flag_diff'] for e in eprs)}, outcome differs in "
            f"{sum(e['success_rec'] != e['success_replay'] for e in eprs)}")


def measure(a) -> None:
    import multiprocessing as mp

    run = Path(a.run).expanduser()
    run = (run if (run / "episodes.jsonl").is_file() else EVAL_DIR / a.run).resolve()
    eps = load_episodes(run)
    if a.limit:
        per = defaultdict(list)
        for e in eps:
            per[e["family"]].append(e)
        eps = [e for f in FAMILIES for e in per[f][: a.limit]]
    print(f"{run.name}: {len(eps)} episodes, {a.workers} workers, OPENBLAS_CORETYPE={os.environ.get('OPENBLAS_CORETYPE')}",
          flush=True)
    ctx = mp.get_context("spawn")
    t0 = time.time()
    # check phase: one episode per task, against its recording
    first = {}
    for e in eps:
        first.setdefault(e["family"], e)
    check = list(first.values())
    results = list(run_pool([[e] for e in check], a.workers, ctx))
    eprs = [r[0] for r in results]
    print("determinism check:", deviation_line(eprs), flush=True)
    for e in sorted(eprs, key=lambda e: FAMILIES.index(e["family"])):
        print(f"  {e['family']:24s} seed {e['seed']}  {e['steps']:3d} steps  ee dev {e['ee_dev_mm']:.4f} mm  "
              f"flag diffs {e['flag_diff']}  success rec/replay {e['success_rec']}/{e['success_replay']}")
    bad = [e for e in eprs if e["ee_dev_mm"] > CHECK_TOL_M * 1e3 or e["flag_diff"] or e["success_rec"] != e["success_replay"]]
    if bad and not a.force:
        raise SystemExit("replay diverges from the recording: the gap measurement would be meaningless. Stopping "
                         "(check OPENBLAS_CORETYPE against the eval node's CPU; --force to run anyway)")
    rest = [e for e in eps if e not in check]
    by_fam = defaultdict(list)
    for e in rest:
        by_fam[e["family"]].append(e)
    chunks = [v[i:i + a.chunk] for v in by_fam.values() for i in range(0, len(v), a.chunk)]
    done = len(results)
    for r in run_pool(chunks, a.workers, ctx) if chunks else []:
        results.append(r)
        done += 1
        if done % 20 == 0:
            print(f"  {done}/{len(eps)} episodes, {time.time() - t0:.0f} s", flush=True)
    eprs = [r[0] for r in results]
    rows = [row for r in results for row in r[1]]
    rows.sort(key=lambda r: (FAMILIES.index(r["family"]), r["seed"], r["step"], r["arm"]))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"miss_{run.name}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nall replays: {deviation_line(eprs)}")
    drift = [e for e in eprs if e["ee_dev_mm"] > 0 or e["flag_diff"]]
    if drift:
        print(f"  {len(drift)} episodes not bit-exact, worst: "
              + ", ".join(f"{e['family']} {e['seed']} ({e['ee_dev_mm']:.3f} mm, {e['flag_diff']} flag diffs)"
                          for e in sorted(drift, key=lambda e: -e["ee_dev_mm"])[:5]))
    print(f"wrote {out} ({len(rows)} attempts) in {time.time() - t0:.0f} s "
          f"(replay CPU {sum(e['wall_s'] for e in eprs):.0f} s)\n")
    summarize(read_csv(out), run.name)


# ── summary / figure (any python with numpy; the figure needs matplotlib) ───────────────────────────────────────
def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("gap_mm", "gap_far_mm", "gap_min_pre_mm", "gap_after_mm"):
            r[k] = float(r[k]) if r[k] != "" else math.nan
        for k in ("became_hold", "held_at_cmd", "held_prev", "cmd_steps", "episode_success", "step"):
            r[k] = int(r[k])
    return rows


def in_hand(r: dict) -> bool:
    """The target was already held at the close command or in the 10 frames before it."""
    return bool(r["held_at_cmd"] or r["held_prev"])


def counted(r: dict) -> bool:
    """A committed attempt (close held >= MIN_CMD steps) on a target not already in hand."""
    return not in_hand(r) and r["cmd_steps"] >= MIN_CMD


def summarize(rows: list, run: str) -> None:
    def med(v):
        return f"{np.median(v):.1f}" if len(v) else "-"

    print(f"{run}: grasp attempts = gripper command open -> closed. Counted = committed (close held >= {MIN_CMD} steps) "
          f"and target not already in hand.\nGaps in mm: 'gap' = nearest finger pad to the target surface at the close "
          f"command; 'after' = the worse finger's gap once closed (misses).")
    hdr = (f"{'task':24s} {'attempts':>8s} {'in hand':>7s} {'blips':>5s} {'counted':>7s} {'hold':>4s} {'share':>5s} "
           f"{'gap hold':>8s} {'gap miss':>8s} {'miss<10':>7s} {'after':>6s}")
    print(hdr)
    tot = defaultdict(int)
    for fam in FAMILIES:
        rs = [r for r in rows if r["family"] == fam]
        if not rs:
            continue
        ih = sum(in_hand(r) for r in rs)
        cr = [r for r in rs if counted(r)]
        h = [r["gap_mm"] for r in cr if r["became_hold"]]
        m = [r["gap_mm"] for r in cr if not r["became_hold"]]
        ma = [r["gap_after_mm"] for r in cr if not r["became_hold"] and not math.isnan(r["gap_after_mm"])]
        share = f"{len(h) / len(cr):5.0%}" if cr else "    -"
        near = f"{np.mean(np.array(m) < 10):7.0%}" if m else "      -"
        print(f"{fam:24s} {len(rs):8d} {ih:7d} {len(rs) - ih - len(cr):5d} {len(cr):7d} {len(h):4d} {share} "
              f"{med(h):>8s} {med(m):>8s} {near} {med(ma):>6s}")
        for k, v in (("attempts", len(rs)), ("in hand", ih), ("counted", len(cr)), ("hold", len(h))):
            tot[k] += v
    print(f"{'all':24s} {tot['attempts']:8d} {tot['in hand']:7d} {tot['attempts'] - tot['in hand'] - tot['counted']:5d} "
          f"{tot['counted']:7d} {tot['hold']:4d} {tot['hold'] / max(1, tot['counted']):5.0%}")
    print("('miss<10' = share of missed attempts whose nearest finger was within 10 mm of the target at the command)")


GAP_BINS = ((-math.inf, 1.0, "<=1"), (1.0, 10.0, "1-10"), (10.0, 50.0, "10-50"), (50.0, math.inf, ">50"))  # mm


def decompose(base: list, new: list, base_name: str, new_name: str) -> None:
    """Did the hold-share change come from closing nearer (gap mix) or from converting better at the same gap?
    Counterfactual = the new run's gap mix (nearest finger at the command, binned) x the base run's hold rate per bin."""
    def bin_of(r):
        return next(i for i, (lo, hi, _) in enumerate(GAP_BINS) if lo < r["gap_mm"] <= hi)

    def per_bin(rows):
        n, h = np.zeros(len(GAP_BINS)), np.zeros(len(GAP_BINS))
        for r in rows:
            n[bin_of(r)] += 1
            h[bin_of(r)] += r["became_hold"]
        return n, h

    print(f"{base_name} -> {new_name}: hold share of counted attempts, and the counterfactual 'new gap mix, old hold "
          f"rate per gap bin' (bins of the nearest-finger gap at the command: {', '.join(b[2] for b in GAP_BINS)} mm)."
          f"\n'from gaps' = the part of the change the gap shift alone explains. far-finger = median gap of the farther"
          f" pad at the command, attempts whose nearest pad was within 50 mm (smaller = object better between the fingers).")
    print(f"{'task':24s} {'hold':>5s} {'-> hold':>7s} {'cf':>5s} {'from gaps':>9s} {'far-finger':>15s}")
    for fam in [*FAMILIES, "all"]:
        b = [r for r in base if counted(r) and fam in ("all", r["family"])]
        w = [r for r in new if counted(r) and fam in ("all", r["family"])]
        if not b or not w:
            continue
        nb, hb = per_bin(b)
        nw, hw = per_bin(w)
        rate = np.where(nb > 0, hb / np.maximum(nb, 1), hb.sum() / nb.sum())  # empty base bin: base overall rate
        s0, s1, cf = hb.sum() / nb.sum(), hw.sum() / nw.sum(), float((nw / nw.sum() * rate).sum())
        share = f"{(cf - s0) / (s1 - s0):9.0%}" if abs(s1 - s0) >= 0.05 else "        -"
        fb = [r["gap_far_mm"] for r in b if r["gap_mm"] <= 50]
        fw = [r["gap_far_mm"] for r in w if r["gap_mm"] <= 50]
        far = f"{np.median(fb):.0f} -> {np.median(fw):.0f}" if fb and fw else "-"
        print(f"{fam:24s} {s0:5.0%} {s1:7.0%} {cf:5.0%} {share} {far:>15s}")


def short_names(runs: list) -> list:
    """Run labels without their common prefix (nano_bc1_1M, nano_bc1_3M -> 1M, 3M)."""
    if len(runs) < 2:
        return list(runs)
    k = len(os.path.commonprefix(runs))
    return [r[k:] or r for r in runs]


def plot(a) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = [Path(r).name for r in a.runs]
    data = {r: read_csv(OUT / f"miss_{r}.csv") for r in runs}
    for r in runs:
        summarize(data[r], r)
        print()
    for r in runs[1:]:
        decompose(data[runs[0]], data[r], runs[0], r)
        print()
    INK, MUTED, GRID, BAND, SEP = "#1f2328", "#59636e", "#d0d7de", "#eef1f4", "#e4e8ec"
    HOLD, MISS = "#2e9e5b", "#d9822b"
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": MUTED, "figure.facecolor": "white", "axes.facecolor": "white"})
    fams = [f for f in FAMILIES if any(r["family"] == f and counted(r) for d in data.values() for r in d)]
    names = short_names(runs)
    R = len(runs)
    lo, hi = 1.0, 1000.0  # mm, log axis; gaps <= 1 mm (touching / penetrating) sit on the left edge
    ticks = [1, 3, 10, 30, 100, 300, 1000]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 6 + 1.6 * (R - 1)), dpi=130, sharey=True,
                                 gridspec_kw={"width_ratios": [1.45, 1]})
    rng = np.random.default_rng(0)
    pitch = 0.8 / R  # height of one run's sub-row inside a task row
    # runs: the first hollow, later ones filled (older -> newer)
    style = [dict(facecolors="none", linewidths=1.1, alpha=0.85) if i == 0 and R > 1 else dict(lw=0, alpha=0.6)
             for i in range(R)]

    def strip(axis, y, g, col, i, half):
        if not len(g):
            return
        x = np.clip(g, lo, hi)
        st = style[i]
        kw = dict(edgecolors=col, **st) if st.get("facecolors") == "none" else dict(color=col, **st)
        axis.scatter(x, y + rng.uniform(-half, half, len(x)), s=16, zorder=3, **kw)
        mx = float(np.clip(np.median(g), lo, hi))
        axis.plot([mx, mx], [y - half - 0.03, y + half + 0.03], color=INK, lw=2.4, zorder=4, solid_capstyle="butt")

    for y, fam in enumerate(fams):
        for i, run in enumerate(runs):
            yc = y + (i - (R - 1) / 2) * pitch
            rs = [r for r in data[run] if r["family"] == fam and counted(r)]
            q = pitch / 4  # holds above, misses below the sub-row centre
            strip(ax, yc - q, np.array([r["gap_mm"] for r in rs if r["became_hold"]]), HOLD, i, q * 0.8)
            strip(ax, yc + q, np.array([r["gap_mm"] for r in rs if not r["became_hold"]]), MISS, i, q * 0.8)
            strip(bx, yc, np.array([r["gap_after_mm"] for r in rs if not r["became_hold"]
                                    and not math.isnan(r["gap_after_mm"])]), MISS, i, pitch * 0.38)
            nh = sum(r["became_hold"] for r in rs)
            lab = f"{names[i]}  {nh}/{len(rs)}" if R > 1 else f"{nh}/{len(rs)}"
            ax.text(1.01, yc, lab, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=11,
                    color=INK if i == R - 1 else MUTED)
        if y:
            for axis in (ax, bx):
                axis.axhline(y - 0.5, color=SEP, lw=1.0, zorder=1)
    ax.text(1.01, -0.56, "holds / n", transform=ax.get_yaxis_transform(), va="bottom", ha="left", fontsize=11,
            color=MUTED)
    for axis, xlabel, title in (
            (ax, "nearest finger to object when the close is commanded (mm)",
             "Gap at the close command" + ("" if R > 1 else f" · {runs[0]}")),
            (bx, "worse finger to object once closed (mm)", "Missed attempts: how far off once closed")):
        axis.set_xscale("log")
        axis.set_xlim(lo * 0.75, hi * 1.1)
        axis.set_xticks(ticks)
        axis.set_xticklabels(["≤1"] + [str(t) for t in ticks[1:]])
        axis.minorticks_off()
        axis.axvspan(lo * 0.75, 10, color=BAND, zorder=0)
        axis.grid(axis="x", color=GRID, lw=0.8, zorder=1)
        axis.set_xlabel(xlabel)
        axis.set_title(title, fontsize=13, loc="left", color=INK)
    ax.set_ylim(len(fams) - 0.5, -0.5)
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels(fams)
    bx.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ls="", color=HOLD, ms=7, label="became a hold"),
               Line2D([], [], marker="o", ls="", color=MISS, ms=7, label="missed"),
               Line2D([], [], color=INK, lw=2.4, label="median"),
               plt.Rectangle((0, 0), 1, 1, color=BAND, label="within 1 cm")]
    if R > 1:
        handles += [Line2D([], [], marker="o", ls="", mfc="none", mec=MUTED, ms=7, label=f"{names[0]} (upper)"),
                    Line2D([], [], marker="o", ls="", color=MUTED, ms=7,
                           label=", ".join(names[1:]) + (" (lower)" if R == 2 else ""))]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.5, columnspacing=1.2)
    fig.text(0.0, 0.0, f"Attempt = close held ≥ {MIN_CMD} steps (0.25 s), target not already in hand. Hold = env check"
             " (both finger pads on the object). Surface gaps (MuJoCo); ≤1 includes touching.",
             ha="left", va="bottom", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = OUT / "fig_pilot_miss.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("wrote", out)


def reexec(python: str, *flags: str) -> None:
    os.execv(python, [python, *flags, str(Path(__file__).resolve()), *sys.argv[1:]])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="replay a run's episodes and write miss_<run>.csv")
    m.add_argument("run", help="eval run dir (episodes.jsonl + stores/), e.g. ~/data/learnrl/vla_eval/nano_bc1_1M")
    m.add_argument("--workers", type=int, default=12, help="processes (each holds one env, ~1 GB)")
    m.add_argument("--chunk", type=int, default=4, help="episodes of one task per job")
    m.add_argument("--limit", type=int, default=0, help="only the first N episodes per task (0 = all)")
    m.add_argument("--force", action="store_true", help="carry on even if the determinism check fails")
    q = sub.add_parser("plot", help="figure from one or more runs' miss_<run>.csv")
    q.add_argument("runs", nargs="+", help="run names (or dirs)")
    a = p.parse_args(argv)
    if a.cmd == "measure":
        try:
            import mujoco  # noqa: F401
        except ImportError:
            reexec(str(SIM_PY))
        measure(a)
    else:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            reexec("/usr/bin/python3", "-I")
        plot(a)


if __name__ == "__main__":
    main()
