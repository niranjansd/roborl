"""I2, the matched-scene evaluator (roadmap Stage B #1 matched states, #2 controller swap, #7 noise robustness).

Eval only, nothing learns. One process serves ONE frozen generator (a BC checkpoint) and any number of frozen DSRL
actors (actor_rNN.pt from any run), and runs an explicit list of episodes: (seed, arm, actor, repeat, eps). The env
side is vla/dsrl_client.py unchanged (the evaluation's exact episode semantics; it also reports the env step at which
each sub-goal flag first latched), so episodes here are the same episodes a DSRL test round runs.

    # build a plan (JSON; checked into roadmap/plans/), then serve it (the job script roadmap/jobs/i2_eval.sh does both
    # halves on Anyscale; the env workers are vla/dsrl_client.py in RoboEvalSolution's .venv-sim)
    python -I roadmap/i2_eval.py plan --preset b12 --generator 2M --out roadmap/plans/b12_2M.json
    python -I roadmap/i2_eval.py serve --plan roadmap/plans/b12_2M.json --ckpt <generator dir> --actor-dir <dir> \
        --out <dir> [--device cuda] [--resume]
    python -I roadmap/i2_eval.py summary <out dir>        # summary.json from episodes.jsonl (also written at the end)

Arms (the noise w [H, 14] fed to the frozen flow at each decision k of an episode):
  base       w ~ N(0, I), unclipped (exactly what evaluations and DSRL's base arm run), drawn from a generator seeded
             by (7, rep, seed, k): repeat r uses DSRL's key for test round r, so on E2's 40 seeds repeat 0 re-draws
             the noise of DSRL's round-0 base test and repeat 6 that of its final base test (same noise, so any
             difference in outcome is the simulator's run-to-run noise).
  zero       w = 0.
  actor      w = b * tanh(mu(s)): the actor's deterministic mean, as DSRL's test arm (b = 1.5). Repeats differ only by
             the simulator's run-to-run noise.
  actor_eps  the actor's w plus eps * xi, xi ~ N(0, I) seeded by (13, rep, seed, k, round(1e4 eps)); eps in units of
             the prior's std (1 = a full N(0, I) draw added); not clipped (the flow takes any noise).
The actor's input is DSRL's (make_obs): pooled frozen image tokens, the robot state normalised by the GENERATOR's
state stats, and the clock. For the 2M / 6M / 12M snapshots of nano_12M_cos these stats are bit-identical
(max |diff| = 0, checked 2026-12-13) and the image tokens come from the shared frozen VLM, so a swapped actor sees
exactly the input it was trained on. serve refuses a swap whose actor was trained on a generator with other stats
unless the plan entry carries that actor's own "state_stats" (checked by a fingerprint of the stats in the plan).

Outputs under --out: plan.json (the plan served), episodes.jsonl (one line per episode: block, arm, generator, actor,
actor_run, actor_round, rep, eps, seed, success, termination, steps, decisions, progress, tp, flag_steps {"flag1":
step, ...} (LiftTray: 1 left grasp, 2 right grasp, 3 holding the tray without collisions, 4 lifted >= 5 cm; step =
env steps executed when the flag was first seen latched, 0 = at reset), w_rms (mean over decisions of the noise's RMS),
metrics (official), wall_s), errors.jsonl (failed attempts; each is retried up to twice), status.json (every minute),
summary.json (per block: n, successes, rate, 95% Wilson interval; per block and repeat), config.json.
Resume (--resume): episodes already in episodes.jsonl are skipped; the job order is repeat-major (all blocks' repeat
0 over all seeds, then repeat 1, ...) so a run cut short has whole repeats of every block, the few-repeat blocks
(actors, swaps) first.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import itertools
import json
import logging
import math
import os
import queue
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("roadmap.i2")

# ── plans ────────────────────────────────────────────────────────────────────
# Paths are under $ROBORL_S3 (the bucket stays out of the repo).
GENERATORS = {"2M": "vla/runs/nano_12M_cos/ckpt_002000k", "6M": "vla/runs/nano_12M_cos/ckpt_006000k",
              "12M": "vla/runs/nano_12M_cos/ckpt_012000k"}
ACTOR_RUNS = {"2M": "dsrl4_2M", "6M": "dsrl4_6M", "12M": "dsrl4_12M"}  # E2's DSRL v4 runs on those snapshots
FINAL_ROUND = 6
# E2's 40 LiftTray test seeds, and 80 new ones. The new ones avoid every seed in our records: 200000-200049 (E2 /
# the benchmark's LiftTray seeds 200000-039; L0's 50 per task reach 200049), 200040-200079 (a SEED_START 100040
# re-score would use them), DSRL training seeds 2,000,000+, the official 1000-1049.
SEEDS_E2 = list(range(200_000, 200_040))
SEEDS_NEW = list(range(200_200, 200_280))


LOCAL_CKPTS = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "vla_ckpt"


def stats_sha(state_mean, state_std) -> str:
    """Fingerprint of a generator's state normalisation (the part of the actor's input that depends on it)."""
    import hashlib

    import numpy as np

    h = hashlib.sha256()
    for t in (state_mean, state_std):
        h.update(np.asarray(t.detach().cpu() if hasattr(t, "detach") else t, np.float32).tobytes())
    return h.hexdigest()[:16]


def local_stats_sha(g: str) -> str:
    import torch

    sd = torch.load(LOCAL_CKPTS / GENERATORS[g].removeprefix("vla/runs/") / "expert.pt", map_location="cpu")
    return stats_sha(sd["state_mean"], sd["state_std"])


def actor_entry(g: str, rnd: int = FINAL_ROUND) -> dict:
    """A final DSRL actor, with the fingerprint of the state stats it was trained with (its generator's)."""
    run = ACTOR_RUNS[g]
    return {"run": run, "round": rnd, "trained_on": g, "s3": f"vla/dsrl/{run}/ckpt/actor_r{rnd:02d}.pt",
            "file": f"{run}_actor_r{rnd:02d}.pt", "state_stats_sha": local_stats_sha(g)}


def make_plan(preset: str, gen: str, max_steps: int = 200) -> dict:
    if gen not in GENERATORS:
        raise SystemExit(f"--generator: one of {sorted(GENERATORS)}")
    seeds = {"e2": SEEDS_E2, "new": SEEDS_NEW}
    others = [g for g in GENERATORS if g != gen]
    if preset == "b12":
        # B#1 (matched states): 120 seeds; BC 10 draws, zero once, the generator's own final actor 3 times.
        # B#2 (swap): the other two final actors on E2's 40 seeds x 2; the own cell of the 3 x 3 is b1_actor's
        # repeats 0-1 on those seeds (same job, same conditions; not run twice).
        actors = {g: actor_entry(g) for g in GENERATORS}
        blocks = [{"name": "b1_base", "arm": "base", "seeds": ["e2", "new"], "reps": 10},
                  {"name": "b1_zero", "arm": "zero", "seeds": ["e2", "new"], "reps": 1},
                  {"name": "b1_actor", "arm": "actor", "actor": gen, "seeds": ["e2", "new"], "reps": 3}]
        blocks += [{"name": f"b2_actor_{g}", "arm": "actor", "actor": g, "seeds": ["e2"], "reps": 2} for g in others]
    elif preset == "b7":
        # B#7 (noise robustness): the own final actor + eps xi, 40 seeds x 2 per level (eps 0 = b1_actor).
        actors = {gen: actor_entry(gen)}
        blocks = [{"name": f"b7_eps{e:g}", "arm": "actor_eps", "actor": gen, "eps": e, "seeds": ["e2"], "reps": 2}
                  for e in (0.1, 0.25, 0.5, 1.0)]
    elif preset == "smoke":
        # local CPU smoke test: 2 seeds, every arm once, the 2M generator with the 6M actor, a short episode budget
        actors = {"6M": actor_entry("6M")}
        seeds = {"smoke": SEEDS_E2[:2]}
        blocks = [{"name": "s_base", "arm": "base", "seeds": ["smoke"], "reps": 1},
                  {"name": "s_zero", "arm": "zero", "seeds": ["smoke"], "reps": 1},
                  {"name": "s_actor_6M", "arm": "actor", "actor": "6M", "seeds": ["smoke"], "reps": 1},
                  {"name": "s_actor_6M_eps0.25", "arm": "actor_eps", "actor": "6M", "eps": 0.25, "seeds": ["smoke"],
                   "reps": 1}]
    else:
        raise SystemExit("--preset: b12, b7 or smoke")
    return {"preset": preset, "task": "LiftTray", "variation": "PositionAndOrientation", "max_steps": max_steps,
            "generator": {"name": gen, "s3": GENERATORS[gen], "state_stats_sha": local_stats_sha(gen)},
            "actors": actors, "seed_sets": seeds, "blocks": blocks}


def plan_jobs(plan: dict) -> list[dict]:
    """Every episode of the plan, repeat-major (rep 0 of every block over every seed, then rep 1, ...)."""
    out = []
    reps = max(b["reps"] for b in plan["blocks"])
    for rep in range(reps):
        for b in plan["blocks"]:
            if rep >= b["reps"]:
                continue
            for name in b["seeds"]:
                for seed in plan["seed_sets"][name]:
                    out.append({"block": b["name"], "arm": b["arm"], "actor": b.get("actor"),
                                "eps": float(b.get("eps", 0.0)), "rep": rep, "seed": int(seed)})
    keys = [(j["block"], j["seed"], j["rep"]) for j in out]
    assert len(keys) == len(set(keys)), "duplicate (block, seed, rep) in the plan"
    return out


def job_key(j: dict) -> tuple:
    return (j["block"], int(j["seed"]), int(j["rep"]))


# ── the coordinator (DSRL's server protocol; no learner) ────────────────────
@dataclasses.dataclass
class Ep:
    job: dict
    conn: int
    k: int = 0
    w_rms: list = dataclasses.field(default_factory=list)
    t_start: float = dataclasses.field(default_factory=time.time)


class Coordinator:
    """vla.dsrl.serve() drives it like DSRL's Learner: every message goes through self.q, one thread, no locks."""

    def __init__(self, cfg, policy, actors: dict, plan: dict, out: Path, device: str, max_batch: int, resume: bool,
                 own_stats: dict, clock_steps: int):
        import torch

        self.torch = torch
        self.cfg, self.policy, self.actors, self.plan = cfg, policy, actors, plan
        self.own_stats = own_stats      # actor -> (mean, std) when its generator's state stats differ (none here)
        self.clock_steps = clock_steps  # the actors' episode budget in training: their clock input is step / this
        self.out, self.device, self.max_batch = out, device, max_batch
        self.gen_name = plan["generator"]["name"]
        jobs = plan_jobs(plan)
        done = set()
        if resume and (out / "episodes.jsonl").exists():
            for line in open(out / "episodes.jsonl"):
                try:
                    done.add(job_key(json.loads(line)))
                except (json.JSONDecodeError, KeyError):
                    continue
        self.n_total = len(jobs)
        self.todo = collections.deque(j for j in jobs if job_key(j) not in done)
        self.n_skipped = self.n_total - len(self.todo)
        if self.n_skipped:
            log.info("resume: %d of %d episodes already done", self.n_skipped, self.n_total)
        self.q: queue.Queue = queue.Queue()
        self.done = threading.Event()
        self.stop_requested = False
        self.phase = "run"
        self.job_ids = itertools.count()
        self.active: dict[int, dict] = {}
        self.episodes: dict[int, Ep] = {}
        self.conn_job: dict[int, int] = {}
        self.retries: collections.Counter = collections.Counter()
        self.stats = collections.Counter()
        self.n_done = 0
        self.t0 = time.time()
        self.last_status = 0.0
        self.f_eps = open(out / "episodes.jsonl", "a")
        self.f_err = open(out / "errors.jsonl", "a")

    # ── jobs ──
    def dispatch(self, conn: int) -> dict:
        if self.phase != "run":
            return {"stop": True}
        if self.todo:
            j = self.todo.popleft()
            c = self.cfg
            job = {"family": c.task, "variation": c.variation, "seed": j["seed"], "job_id": next(self.job_ids),
                   "mode": "eval", "max_steps": c.max_steps, **{k: j[k] for k in ("block", "arm", "actor", "eps", "rep")}}
            self.active[job["job_id"]] = job
            self.conn_job[conn] = job["job_id"]
            return {"job": job}
        if not self.active:
            self.finish("done")
            return {"stop": True}
        return {"job": None, "wait": 2.0}

    def requeue(self, job: dict):
        self.todo.appendleft({k: job[k] for k in ("block", "arm", "actor", "eps", "rep", "seed")})

    def handle_control(self, conn: int, req: dict, fut: Future | None):
        typ = req.get("type")
        if typ == "dsrl_job":
            fut.set_result(self.dispatch(conn))
        elif typ == "dsrl_end":
            self.on_end(conn, req)
            fut.set_result(self.dispatch(conn))
        elif typ == "_disconnect":
            jid = self.conn_job.pop(conn, None)
            if jid is not None and jid in self.active:
                job = self.active.pop(jid)
                self.episodes.pop(jid, None)
                log.warning("connection %d closed during seed %s (%s): requeued", conn, job["seed"], job["block"])
                if self.phase == "run":
                    self.requeue(job)
        else:
            fut.set_exception(ValueError(f"unknown message type {typ!r}"))

    def on_end(self, conn: int, req: dict):
        c = self.cfg
        jid = int(req["ep"])
        if jid not in self.active:
            raise KeyError(f"end of an unknown episode {jid}")
        job = self.active.pop(jid)
        ep = self.episodes.pop(jid, None) or Ep(job=job, conn=conn)
        self.conn_job.pop(conn, None)
        err = req.get("error")
        key = job_key(job)
        if err is not None and self.retries[key] < 2 and self.phase == "run":
            self.retries[key] += 1
            self.f_err.write(json.dumps({"key": list(key), "attempt": self.retries[key], "error": err,
                                         "utc": time.strftime("%FT%TZ", time.gmtime())}) + "\n")
            self.f_err.flush()
            log.warning("seed %s (%s rep %d) failed: retry %d", job["seed"], job["block"], job["rep"], self.retries[key])
            self.requeue(job)
            return
        if err is None and req.get("steps") and ep.k != math.ceil(int(req["steps"]) / c.replan):
            self.stats["decision_mismatch"] += 1
            log.warning("seed %s: %d decisions for %s steps at replan %d", job["seed"], ep.k, req["steps"], c.replan)
        summ = req.get("summary") or {}
        a = self.plan["actors"].get(job["actor"]) if job["actor"] else None
        line = {"block": job["block"], "arm": job["arm"], "generator": self.gen_name, "actor": job["actor"],
                "actor_run": a["run"] if a else None, "actor_round": a["round"] if a else None, "rep": job["rep"],
                "eps": job["eps"], "seed": job["seed"], "job_id": jid,
                "success": bool(req.get("success")) if err is None else False,
                "termination": req.get("termination", "error"), "steps": req.get("steps"), "decisions": ep.k,
                "progress": req.get("progress"), "tp": summ.get("tp"), "flag_steps": req.get("flag_steps"),
                "w_rms": round(float(sum(ep.w_rms) / len(ep.w_rms)), 4) if ep.w_rms else None,
                "wall_s": round(time.time() - ep.t_start, 2), "t": round(time.time() - self.t0, 1),
                "metrics": summ.get("metrics"), "error": err}
        self.f_eps.write(json.dumps(line) + "\n")
        self.f_eps.flush()
        self.n_done += 1
        self.stats["errors"] += err is not None

    def finish(self, phase: str):
        if self.done.is_set():
            return
        self.phase = phase
        self.f_eps.flush()
        self.write_status()
        try:
            summarise(self.out)
        except Exception:  # noqa: BLE001 - the episodes are on disk; the summary can be rebuilt
            log.exception("summary failed")
        log.info("%s: %d episodes this run (%d skipped as done)", phase, self.n_done, self.n_skipped)
        self.done.set()

    # ── policy requests ──
    def act_batch(self, items: list):
        import numpy as np

        from vla.action_repr import ACTION_DIM, TASK_TO_ID, to_env
        from vla.dsrl import expand_latent, make_obs, seeded_normal
        from vla.serve import GRIPPER_DIM, PROPRIO_DIM, as_hwc

        torch, c = self.torch, self.cfg
        ok = []
        for conn, req, fut in items:
            try:
                images = req["images"]
                imgs = {cam: as_hwc(images[cam], cam) for cam in self.policy.cameras}
                proprio = np.asarray(req["proprio"], np.float32).reshape(PROPRIO_DIM)
                grippers = np.asarray(req["grippers"], np.float32).reshape(GRIPPER_DIM)
                d = req["dsrl"]
                jid = int(d["ep"])
                ep = self.episodes.get(jid)
                if ep is None:
                    if jid not in self.active:
                        raise KeyError(f"unknown episode id {jid}")
                    ep = self.episodes[jid] = Ep(job=self.active[jid], conn=conn)
                if int(d["k"]) != ep.k:
                    raise ValueError(f"episode {jid}: decision {d['k']} out of order (expected {ep.k})")
                ok.append((conn, req, fut, imgs, proprio, grippers, ep))
            except Exception as e:  # noqa: BLE001 - this request fails alone
                log.warning("bad request: %r", e)
                fut.set_exception(e)
        if not ok:
            return
        t_a = time.monotonic()
        B = len(ok)
        enc = self.policy.encode({cam: np.stack([x[3][cam] for x in ok]) for cam in self.policy.cameras},
                                 np.stack([x[4] for x in ok]), np.stack([x[5] for x in ok]),
                                 np.full(B, TASK_TO_ID[c.task], np.int64))
        t_frac = torch.tensor([float(x[1]["episode_step"]) / self.clock_steps for x in ok])
        noise = torch.zeros(B, c.horizon, ACTION_DIM, device=self.device)
        by_actor = collections.defaultdict(list)
        with torch.no_grad():
            for i, x in enumerate(ok):
                job = x[6].job
                if job["arm"] == "base":  # unclipped N(0, I); repeat r = DSRL test round r's key
                    noise[i] = seeded_normal((c.horizon, ACTION_DIM), 7, job["rep"], job["seed"], x[6].k)
                elif job["arm"] in ("actor", "actor_eps"):
                    by_actor[job["actor"]].append(i)
                elif job["arm"] != "zero":
                    raise ValueError(f"unknown arm {job['arm']}")
            if by_actor:
                obs_all = make_obs(self.policy, enc, t_frac)  # generator's state stats (= the actor's; see above)
                for name, idx in by_actor.items():
                    obs = obs_all[idx]
                    if name in self.own_stats:  # an actor trained on a generator with other state stats
                        obs = obs.clone()
                        mean, std = self.own_stats[name]
                        st = enc["state"].float()[idx]
                        obs[:, -31:-1] = (st - mean) / std
                    noise[idx] = expand_latent(c, c.b_w * self.actors[name].mode(obs))
            for i, x in enumerate(ok):
                job = x[6].job
                if job["arm"] == "actor_eps" and job["eps"] > 0:
                    xi = seeded_normal((c.horizon, ACTION_DIM), 13, job["rep"], job["seed"], x[6].k,
                                       int(round(1e4 * job["eps"])))
                    noise[i] += job["eps"] * xi.to(noise.device)
        actions = self.policy.decode(enc, noise)
        if not np.isfinite(actions).all():
            raise RuntimeError("the flow returned non-finite actions")
        env = [to_env(a) for a in actions]
        dt = time.monotonic() - t_a
        rms = noise.pow(2).mean(dim=(1, 2)).sqrt().tolist()
        for i, (conn, req, fut, _, _, _, ep) in enumerate(ok):
            fut.set_result({"actions_model": actions[i], "actions_env": np.asarray(env[i], np.float32), "values": {},
                            "infer_ms": dt * 1000.0, "batch": B})
            ep.k += 1
            ep.w_rms.append(rms[i])
        self.stats["batches"] += 1
        self.stats["decisions"] += B
        self.stats["infer_s"] += dt

    # ── outputs ──
    def write_status(self) -> dict:
        el = time.time() - self.t0
        rate = self.n_done / max(1.0, el)
        st = {"phase": self.phase, "t": round(el), "done": self.n_done + self.n_skipped, "total": self.n_total,
              "this_run": self.n_done, "skipped": self.n_skipped, "todo": len(self.todo), "active": len(self.active),
              "episodes_per_h": round(3600 * rate, 1),
              "eta_h": round(len(self.todo) / rate / 3600, 2) if self.n_done else None,
              "decisions_per_s": round(self.stats["decisions"] / max(1.0, el), 3),
              "mean_batch": round(self.stats["decisions"] / max(1, self.stats["batches"]), 2),
              "infer_ms_per_batch": round(1000 * self.stats["infer_s"] / max(1, self.stats["batches"]), 1),
              "errors": self.stats["errors"], "retries": sum(self.retries.values()),
              "decision_mismatch": self.stats["decision_mismatch"], "utc": time.strftime("%FT%TZ", time.gmtime())}
        (self.out / "status.json").write_text(json.dumps(st, indent=1))
        return st

    def run(self):
        while True:
            if self.stop_requested and not self.done.is_set():
                log.warning("stop requested (signal): writing the summary and stopping")
                self.finish("stopped")
            try:
                items = [self.q.get(timeout=1.0)]
            except queue.Empty:
                items = []
            while True:
                try:
                    items.append(self.q.get_nowait())
                except queue.Empty:
                    break
            acts = []
            for conn, req, fut in items:
                if req.get("type") in ("dsrl_job", "dsrl_end", "_disconnect"):
                    try:
                        self.handle_control(conn, req, fut)
                    except Exception as e:  # noqa: BLE001
                        log.exception("control message failed")
                        if fut is not None and not fut.done():
                            fut.set_exception(e)
                else:
                    acts.append((conn, req, fut))
            for i in range(0, len(acts), self.max_batch):
                chunk = acts[i:i + self.max_batch]
                try:
                    self.act_batch(chunk)
                except Exception as e:  # noqa: BLE001 - fail this batch, keep serving
                    log.exception("batch of %d failed", len(chunk))
                    for _, _, fut in chunk:
                        if not fut.done():
                            fut.set_exception(e)
            if time.time() - self.last_status > 60:
                self.last_status = time.time()
                st = self.write_status()
                log.info("status %s", json.dumps(st))


# ── summary ──────────────────────────────────────────────────────────────────
def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [0.0, 1.0]
    p, den = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def summarise(out: Path) -> dict:
    rows = [json.loads(l) for l in open(out / "episodes.jsonl") if l.strip()]
    by = collections.defaultdict(list)
    by_rep = collections.defaultdict(list)
    for r in rows:
        by[r["block"]].append(r)
        by_rep[(r["block"], r["rep"])].append(r)
    blocks = {}
    for b, rs in sorted(by.items()):
        k, n = sum(r["success"] for r in rs), len(rs)
        blocks[b] = {"arm": rs[0]["arm"], "actor": rs[0]["actor"], "eps": rs[0]["eps"], "n": n, "successes": k,
                     "rate": round(k / n, 4), "ci95": wilson(k, n), "errors": sum(r["error"] is not None for r in rs),
                     "seeds": len({r["seed"] for r in rs}),
                     "per_rep": {str(rep): round(sum(x["success"] for x in xs) / len(xs), 4)
                                 for (bb, rep), xs in sorted(by_rep.items()) if bb == b},
                     "decisions_mean": round(sum(r["decisions"] for r in rs) / n, 2)}
    s = {"episodes": len(rows), "generator": rows[0]["generator"] if rows else None, "blocks": blocks,
         "utc": time.strftime("%FT%TZ", time.gmtime())}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    for b, v in blocks.items():
        log.info("%-14s %-9s actor %-4s eps %-4g: %4d / %4d = %.3f %s", b, v["arm"], v["actor"] or "-", v["eps"],
                 v["successes"], v["n"], v["rate"], v["ci95"])
    return s


# ── main ─────────────────────────────────────────────────────────────────────
def cmd_serve(a):
    import torch

    import vla.dsrl as D
    from vla.serve import import_msgpack_numpy

    plan = json.loads(Path(a.plan).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = D.Cfg(task=plan["task"], variation=plan["variation"], max_steps=int(plan["max_steps"]),
                horizon=D.ckpt_horizon(a.ckpt))
    gen_cfg = json.loads((Path(a.ckpt) / "config.json").read_text())
    policy = D.load(argparse.Namespace(ckpt=a.ckpt, device=a.device))
    D.check_horizon(policy, cfg)
    e = policy.model.expert
    gen_sha = stats_sha(e.state_mean, e.state_std)
    if plan["generator"].get("state_stats_sha") not in (None, gen_sha):
        raise SystemExit(f"the generator's state stats {gen_sha} are not the plan's {plan['generator']['state_stats_sha']}")
    actors, own_stats, clocks = {}, {}, set()
    for name, ent in plan["actors"].items():
        sd = torch.load(Path(a.actor_dir) / ent["file"], map_location="cpu", weights_only=False)
        acfg = sd["cfg"]
        if int(acfg["horizon"]) != cfg.horizon or acfg["latent"] != "full" or float(acfg["b_w"]) != cfg.b_w:
            raise SystemExit(f"actor {name}: horizon / latent / b_w differ from this generator's DSRL setting")
        if int(sd["obs_dim"]) != D.OBS_DIM or int(acfg["replan"]) != cfg.replan:
            raise SystemExit(f"actor {name}: obs_dim {sd['obs_dim']} / replan {acfg['replan']} differ")
        if int(sd.get("round", -1)) != int(ent["round"]):
            raise SystemExit(f"actor {name}: file is round {sd.get('round')}, the plan says {ent['round']}")
        act = D.Actor(D.OBS_DIM, cfg.d, int(acfg["hidden"]), int(acfg["layers"]))
        act.load_state_dict(sd["actor"])
        actors[name] = act.to(a.device).eval().requires_grad_(False)
        clocks.add(int(acfg["max_steps"]))
        if ent.get("state_stats_sha") != gen_sha:  # the actor was trained on inputs normalised with other stats
            if not ent.get("state_stats"):
                raise SystemExit(f"actor {name}: trained with state stats {ent.get('state_stats_sha')}, this generator "
                                 f"has {gen_sha}; give the plan entry its own 'state_stats' (mean, std)")
            own_stats[name] = tuple(torch.tensor(ent["state_stats"][k], device=a.device) for k in ("mean", "std"))
            log.warning("actor %s: its own state stats (not the generator's)", name)
    if len(clocks) > 1:
        raise SystemExit(f"actors trained with different episode budgets {clocks}: one clock input per batch")
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    mp = import_msgpack_numpy(a.roboeval_solution)
    meta = {"server": "roborl/roadmap/i2_eval.py", "config": "i2_eval", "action_horizon": cfg.horizon,
            "replan": cfg.replan, "action_repr": "cumulative", "cameras": list(policy.cameras),
            "checkpoint": str(Path(a.ckpt).resolve()), "policy_id": str(Path(a.ckpt).resolve()),
            "policy": json.loads(json.dumps(policy.metadata(), default=str)), "max_candidates": 1, "defaults": {}}
    (out / "config.json").write_text(json.dumps({"plan": a.plan, "ckpt": a.ckpt, "generator_run": gen_cfg.get("name"),
                                                 "device": a.device, "max_batch": a.max_batch, "server": meta,
                                                 "commit": os.environ.get("GIT_COMMIT"), "argv": sys.argv,
                                                 "actors": {k: {kk: v for kk, v in ent.items()}
                                                            for k, ent in plan["actors"].items()}}, indent=1))
    co = Coordinator(cfg, policy, actors, plan, out, a.device, a.max_batch, a.resume, own_stats,
                     clocks.pop() if clocks else cfg.max_steps)
    log.info("plan %s on %s: %d episodes (%d to run), actors %s", plan["preset"], plan["generator"]["name"],
             co.n_total, len(co.todo), {k: f"{v['run']}:r{v['round']:02d}" for k, v in plan["actors"].items()})
    th = threading.Thread(target=co.run, daemon=True, name="coordinator")
    th.start()
    asyncio.run(D.serve(co, meta, a.host, a.port, mp))
    log.info("final status %s", json.dumps(co.write_status()))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--preset", required=True, help="b12 (B#1 + B#2), b7 (noise robustness) or smoke")
    q.add_argument("--generator", required=True, help="2M, 6M or 12M (snapshots of nano_12M_cos)")
    q.add_argument("--max-steps", type=int, default=200, help="episode budget (200 = the evaluation's; less in smoke)")
    q.add_argument("--out", required=True)
    q = sub.add_parser("serve")
    q.add_argument("--plan", required=True)
    q.add_argument("--ckpt", required=True, help="the generator's checkpoint dir (config.json + expert.pt)")
    q.add_argument("--actor-dir", required=True, help="dir holding the plan's actor files")
    q.add_argument("--out", required=True)
    q.add_argument("--device", default="cuda")
    q.add_argument("--host", default="127.0.0.1")
    q.add_argument("--port", type=int, default=8765)
    q.add_argument("--max-batch", type=int, default=32)
    q.add_argument("--resume", action="store_true", help="skip episodes already in <out>/episodes.jsonl")
    q.add_argument("--roboeval-solution", default=None)
    q = sub.add_parser("summary")
    q.add_argument("out")
    a = p.parse_args()
    if a.cmd == "plan":
        plan = make_plan(a.preset, a.generator, a.max_steps)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(plan, indent=1))
        jobs = plan_jobs(plan)
        print(f"{a.out}: {len(jobs)} episodes; blocks " + ", ".join(
            f"{b['name']} {sum(len(plan['seed_sets'][s]) for s in b['seeds']) * b['reps']}" for b in plan["blocks"]))
    elif a.cmd == "serve":
        cmd_serve(a)
    else:
        print(json.dumps(summarise(Path(a.out)), indent=1))


if __name__ == "__main__":
    main()
