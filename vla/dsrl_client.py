"""DSRL env workers: RoboEval episodes driven by the DSRL learner server (vla/dsrl.py), with the evaluation's exact
semantics. Runs in RoboEvalSolution's simulator venv (python 3.10, no torch); anyscale/jobs/dsrl.sh starts it.

    cd <RoboEvalSolution checkout> && MUJOCO_GL=egl .venv-sim/bin/python <roborl>/vla/dsrl_client.py \
        --server ws://127.0.0.1:8765 --workers 3 --envs-per-worker 3 --gpus 0

Nothing about the episode is re-implemented here. The env, the observation, the action execution and the termination
are RoboEvalSolution's scripts/rollout.py (pinned commit 05b530d), the code anyscale/jobs/eval_vla.sh evaluates with:
  * env      rollout.make_interface(policy cameras, 256 px) + the official roboeval.challenge.submission.make_env, reused
             across episodes (rollout.EnvPool); reset(seed=job seed); the sim speedups (bit-exact) as rollout.py installs
  * episode  rollout.Slot, unchanged: per policy call it sends {proprio 36, grippers 2, images head / left_wrist /
             right_wrist uint8 256 px, task_id, episode_step}, executes actions_env[:replan] (replan = the server's
             metadata "replan", 8 by default and for servers that do not send it; keep 0, exec_speed 1: the model's
             actions exactly), grippers binarised at 0.5; ends on success, then fail (terminated), then
             unhealthy (truncated), then the budget (BUDGET_SECONDS x 20 = 200 steps for LiftTray); the official
             per-episode metrics (roboeval.challenge.results / scoring) at the end
  * flags    the sub-goal flags are read from the env's own evaluator (env._evaluator._stage_flags, what rollout.py
             records); progress = flags reached / number of flags (= the official subtask_progress, "tp")
What is added: a thin wrapper around each slot's websocket (Proxy) that attaches {"ep", "k", "progress"} to each policy
request, an end-of-episode message {"type": "dsrl_end", progress, success, termination, metrics} and job requests
{"type": "dsrl_job"}. The server decides which episode runs next (training seed or an evaluation seed, and which
noise), turns progress into rewards and stores the transitions.

Protocol (one websocket per slot, one request in flight, replies in order):
  {"type": "ping"}                       -> {"metadata": {...}}              (rollout.PolicyClient's handshake)
  {"type": "dsrl_job"}                   -> {"job": {...}} | {"wait": s} | {"stop": true}
  policy request + "dsrl": {ep, k, progress}  -> serve.py's reply (actions_model, actions_env, infer_ms, ...)
  {"type": "dsrl_end", ep, progress, success, termination, steps, error, summary} -> like "dsrl_job" (the next job)
A job: {"family", "variation", "seed", "job_id", "mode", "max_steps", ...}; the client refuses the official seeds.
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # roborl
log = logging.getLogger("dsrl_client")


def import_rollout(res: str | None):
    """RoboEvalSolution's scripts/rollout.py (it puts its src/ on sys.path itself)."""
    for c in (res, os.environ.get("ROBOEVAL_SOLUTION"), Path.cwd(), ROOT.parent / "RoboEvalSolution"):
        if c and (Path(c) / "scripts" / "rollout.py").is_file():
            base = Path(c).resolve()
            break
    else:
        raise SystemExit("RoboEvalSolution checkout not found: pass --roboeval-solution")
    for sub in ("scripts", "openpi/packages/openpi-client/src"):
        if str(base / sub) not in sys.path:
            sys.path.insert(0, str(base / sub))
    import rollout

    return rollout


class Proxy:
    """A rollout.PolicyClient as the Slot sees it, attaching the DSRL fields to every policy request it sends."""

    def __init__(self, client):
        self.client, self.slot = client, None
        self.metadata = client.metadata

    def send(self, msg: dict) -> None:
        if "proprio" in msg:  # a policy request (Slot._request)
            msg["dsrl"] = self.slot.dsrl_fields()
        self.client.send(msg)


def make_slot_class(rollout):
    class DsrlSlot(rollout.Slot):
        """rollout.Slot plus: the decision counter, stage progress, and the job / end messages."""

        def __init__(self, sid, args, proxy):
            super().__init__(sid, args, proxy, record_cams=[])
            proxy.slot = self
            self.state = "idle"  # idle -> job (asked) -> run (stepping / waiting for actions) -> idle; or stopped
            self.wake_at = 0.0
            self.k = 0
            self.env = None

        def progress(self) -> float:
            """Share of the task's sub-goal flags reached (the official subtask_progress); flags only ever latch on."""
            flags = self.env._evaluator._stage_flags
            return sum(bool(v) for v in flags.values()) / max(flags) if flags else 0.0

        def dsrl_fields(self) -> dict:
            f = {"ep": int(self.job["job_id"]), "k": self.k, "progress": self.progress()}
            self.k += 1
            return f

        def begin(self, job, env, t_make):
            self.k = 0
            self.flag_steps = {}
            self.state = "run"
            self.start(job, env, t_make)  # resets with the job's seed and sends the first policy request
            self.note_flags()  # flags already latched at reset count as step 0
            if job.get("max_steps"):  # the server's episode budget (= the evaluation's unless a smoke test shrinks it)
                self.max_steps = int(job["max_steps"])

        def note_flags(self):
            """The env step at which each sub-goal flag first latched ({"flag<i>": step}; flags only latch on).
            Reported in the end message as "flag_steps"; servers that do not read it are unaffected."""
            for f, v in self.env._evaluator._stage_flags.items():
                if v and f"flag{f}" not in self.flag_steps:
                    self.flag_steps[f"flag{f}"] = int(self.t)

        def step(self):
            out = super().step()  # one env step (rollout.Slot, unchanged)
            self.note_flags()
            return out

        def end_message(self, ep: dict | None, error: str | None) -> dict:
            msg = {"type": "dsrl_end", "ep": int(self.job["job_id"]), "error": error, "steps": int(self.t),
                   "decisions": self.k, "flag_steps": dict(getattr(self, "flag_steps", {}))}
            if ep is not None:
                m = ep.get("metrics") or {}
                msg.update(progress=self.progress(), success=bool(ep["success"]), termination=ep["termination"],
                           summary={"tp": m.get("tp"), "metrics": m, "score_ep": ep.get("score_ep"),
                                    "policy_calls": ep.get("policy_calls"), "infer_ms_mean": ep.get("infer_ms_mean"),
                                    "wall_s": ep.get("wall_s"), "timing_s": ep.get("timing_s")})
            return msg

    return DsrlSlot


def resolve_replan(meta: dict, cli: int | None) -> int:
    """Actions executed per decision: the server's (its rewards, transitions and decision count assume it); --replan
    only for servers that do not say, or to check it; 8 (the evaluation's) when neither does."""
    server = meta.get("replan")
    if server is not None and cli is not None and int(cli) != int(server):
        raise SystemExit(f"--replan {cli} but the DSRL server runs replan {server}")
    replan = int(server if server is not None else (cli if cli is not None else 8))
    horizon = meta.get("action_horizon")
    if not 1 <= replan <= int(horizon or replan):
        raise SystemExit(f"replan {replan} outside [1, the chunk length {horizon}]")
    return replan


def worker_main(wid: int, args) -> None:
    rollout = import_rollout(args.roboeval_solution)
    rollout.die_with_parent()
    gpus = [g for g in (args.gpus or "").split(",") if g != ""]
    if gpus:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = gpus[wid % len(gpus)]
    os.environ.setdefault("MUJOCO_GL", "egl")
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s w{wid} %(message)s", force=True)
    from roboeval_solution.sim import speedups

    speedups.install_shared_gl()
    speedups.install()
    speedups.install_lazy_render()
    DsrlSlot = make_slot_class(rollout)
    inbox: queue.Queue = queue.Queue()
    proxies = [Proxy(rollout.PolicyClient(args.server, inbox=inbox, tag=s)) for s in range(args.envs_per_worker)]
    meta = proxies[0].metadata
    replan = resolve_replan(meta, args.replan)
    if wid == 0:
        log.info("executing %d of each %s-step chunk per decision", replan, meta.get("action_horizon", "?"))
    # the Slot reads these (rollout.py's CLI): replan (the server's), keep 0, exec_speed 1.0, gripper threshold 0.5,
    # no recording
    rargs = argparse.Namespace(record=False, replan=replan, keep=0, exec_speed=1.0,
                               gripper_threshold=args.gripper_threshold, scripted="", _score_weights=None,
                               store_success_only=False)
    iface = rollout.make_interface(meta["cameras"], args.resolution)
    pool = rollout.EnvPool(iface, capacity=args.envs_per_worker)
    slots = [DsrlSlot(s, rargs, proxies[s]) for s in range(args.envs_per_worker)]
    n_eps = 0

    def ask_job(slot):
        slot.state = "job"
        proxies[slot.sid].client.send({"type": "dsrl_job"})

    def finish(slot, ep, error):
        """Episode over (or failed): the env back to the pool (or closed), the end message (its reply: the next job)."""
        nonlocal n_eps
        msg = slot.end_message(ep, error)
        if slot.env is not None:
            if error is None:
                pool.put((slot.job["family"], slot.job["variation"]), slot.env)
            else:
                pool.discard(slot.env)
        slot.env, slot.job, slot.waiting = None, None, False
        slot.state = "job"
        n_eps += 1
        proxies[slot.sid].client.send(msg)

    def on_job(slot, resp):
        if resp.get("stop"):
            slot.state = "stopped"
            return
        if resp.get("job") is None:  # nothing to do yet (e.g. the server waits for training episodes to finish)
            slot.state, slot.wake_at = "idle", time.monotonic() + float(resp.get("wait", 2.0))
            return
        job = resp["job"]
        if int(job["seed"]) in rollout.OFFICIAL_SEEDS:
            raise SystemExit("refusing to roll out on official evaluation seeds")
        key = (job["family"], job["variation"])
        slot.job, slot.t, slot.info = job, 0, {}
        try:
            env, t_make = pool.get(key)
            slot.env = env
            slot.begin(job, env, t_make)
        except Exception:  # noqa: BLE001 - this episode fails, the slot goes on
            tb = traceback.format_exc(limit=6)
            log.warning("episode start failed (seed %s):\n%s", job.get("seed"), tb)
            finish(slot, None, tb)

    for s in slots:
        ask_job(s)
    while not all(s.state == "stopped" for s in slots):
        progressed = False
        while True:  # deliver replies that arrived
            try:
                sid, resp = inbox.get_nowait()
            except queue.Empty:
                break
            progressed = True
            slot = slots[sid]
            if "connection lost" in str(resp.get("error", "")):
                log.error("slot %d: %s", sid, resp["error"])
                slot.state = "stopped"
                continue
            if slot.state == "job":
                on_job(slot, resp)
                continue
            try:
                slot.on_response(resp)
            except Exception:  # noqa: BLE001
                finish(slot, None, traceback.format_exc(limit=6))
        for slot in slots:
            if slot.state == "idle" and time.monotonic() >= slot.wake_at:
                ask_job(slot)
                progressed = True
            elif slot.state == "run" and not slot.waiting:
                try:
                    out = slot.step()
                except Exception:  # noqa: BLE001
                    finish(slot, None, traceback.format_exc(limit=6))
                    progressed = True
                    continue
                if out is not None:
                    finish(slot, out[0], None)
                progressed = True
        if not progressed:
            try:
                sid, resp = inbox.get(timeout=0.5)
            except queue.Empty:
                continue
            inbox.put((sid, resp))  # handled at the top of the loop, in order
    pool.close()
    for p in proxies:
        p.client.close()
    log.info("worker %d done: %d episodes", wid, n_eps)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="ws://127.0.0.1:8765")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--envs-per-worker", type=int, default=3)
    p.add_argument("--gpus", default="0", help="EGL render devices, round-robin over workers ('' = default device)")
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--replan", type=int, default=None,
                   help="actions executed per policy call (default: the server's metadata, else the evaluation's 8)")
    p.add_argument("--gripper-threshold", type=float, default=0.5)
    p.add_argument("--roboeval-solution", default=None, help="RoboEvalSolution checkout (default: the cwd)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import_rollout(a.roboeval_solution)  # fail here, not in the workers
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker_main, args=(w, a), daemon=False) for w in range(a.workers)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    bad = [(w, pr.exitcode) for w, pr in enumerate(procs) if pr.exitcode != 0]
    if bad:
        log.error("workers exited non-zero: %s", bad)
        sys.exit(1)
    log.info("all %d workers done", a.workers)


if __name__ == "__main__":
    main()
