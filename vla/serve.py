"""Websocket policy server for RoboEval rollouts with our PyTorch VLA (vla/policy.py).

It speaks the protocol of RoboEvalSolution's scripts/serve_policy.py, so that repo's scripts/rollout.py (sim workers,
official scorer, --record stores) drives it unchanged. Run from the roborl root:

    # stub policy: no GPU, no checkpoint; zero motion, grippers open. Tests the harness end to end.
    CUDA_VISIBLE_DEVICES= python -I vla/serve.py --stub --port 8765
    # a checkpoint dir (VLAPolicy.load). Real evaluations run on Anyscale; on the home PC only a smoke test,
    # and GPU memory is then capped at 25% (ROBORL_ON_ANYSCALE unset).
    python -I vla/serve.py --ckpt /path/to/ckpt_dir --port 8765
    # is a server up? Prints its metadata; --probe also sends one fake observation and checks the reply.
    python -I vla/serve.py --ping ws://127.0.0.1:8765 --timeout 600 --probe

Then, in the RoboEvalSolution checkout (simulator venv, python 3.10):

    MUJOCO_GL=egl .venv-sim/bin/python scripts/rollout.py --server ws://127.0.0.1:8765 --out <run dir> \
        --tasks all --episodes-per-task 20 --seed-start 100000 --replan 10 --keep 0 --exec-speed 1.0 \
        --gripper-threshold 0.5 --record --record-cameras head front left_wrist right_wrist

The full cloud evaluation (clone + sim venv + checkpoint from S3 + this server + rollout.py + videos -> S3) is
anyscale/jobs/eval_vla.sh. Submit it from the roborl root (dry run without --submit):

    .venv/bin/python anyscale/submit.py vla-eval --instance g6.xlarge --hours 2 \
        --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
        -- bash anyscale/jobs/eval_vla.sh <s3 ckpt uri> <run name> <episodes per task>

Protocol (openpi_client msgpack_numpy frames, one request -> one response, in order per connection):
  {"type": "ping"}  -> {"ok": true, "metadata": {"cameras", "action_horizon", "checkpoint", "policy_id", ...}}
                       action_horizon = the checkpoint's chunk length H (config.json "expert"."horizon", 30 if absent)
  request  {"proprio": f32[36], "grippers": f32[2], "images": {cam: u8[3,H,W] or [H,W,3]}, "task_id": int,
            "episode_step": int, "inpaint": ..., "overrides": ...}
  response {"actions_model": f32[horizon,14] (cumulative repr), "actions_env": f32[horizon,14] (per-step env deltas,
            action_repr.to_env), "values": {}, "infer_ms": float (wall time of the batch), "batch": int}
  An error is answered with {"error": "..."}; rollout.py then counts that episode as an error (a failure).

  Optional request fields (vla/play.py uses them; rollout.py never sends them, and a request without them is served
  exactly as before, batched with the others):
    "n_samples": int K (1..64) -> K chunks from different starting noise sharing one VLM pass. The reply adds
                 "samples_model" f32[K,horizon,14] and "samples_env" f32[K,horizon,14]; actions_model / actions_env
                 are sample 0 (the one to execute).
    "noise_seed": int -> the flow's starting noise comes from torch.Generator().manual_seed(noise_seed), so the same
                 request gives the same chunk(s). The reply echoes "noise_seed".
  A request carrying either field runs as its own batch of one ("batch": 1, "infer_ms" = its own wall time).

What the rollout client does with the reply (scripts/rollout.py, Slot.on_response / step):
  * executes actions_env[:replan], resampled to round(replan / exec_speed) env steps (exec_speed 1.0 = exact), with
    the gripper columns binarised at --gripper-threshold (env grippers are absolute: 0 = open, 1 = close);
  * with --keep > 0 it sends the previous actions_model back as "inpaint" for the server to continue the chunk
    smoothly. This server ignores "inpaint" and "overrides" (plain action chunking), so run rollout.py with --keep 0
    and without --best (its tuned params are the released pi0.5 policy's; stall_boost stays off);
  * stores "values" heads in recordings as NaN when absent, and needs "infer_ms" (float). --replan must be <= H (it
    executes actions_env[:replan]; a shorter chunk would fail mid-episode), which eval_vla.sh checks.

Batching: every connection's requests go into one queue; a single inference thread takes whatever is queued (up to
--max-batch, after an optional --batch-wait-ms), runs one predict() and replies to each.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import queue
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # roborl root: `vla` is importable from here (python -I drops the cwd)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vla.action_repr import ACTION_DIM, TASK_FAMILIES, to_env  # noqa: E402

log = logging.getLogger("vla.serve")
PROPRIO_DIM, GRIPPER_DIM, IMAGE_HW = 36, 2, 256
MAX_SAMPLES = 64  # "n_samples" cap per request


def import_msgpack_numpy(repo: str | None):
    """openpi_client.msgpack_numpy: installed, or from a RoboEvalSolution checkout (--roboeval-solution, env
    ROBOEVAL_SOLUTION, or ../RoboEvalSolution next to roborl). It needs only msgpack + numpy."""
    try:
        from openpi_client import msgpack_numpy
        return msgpack_numpy
    except ImportError:
        pass
    for base in (repo, os.environ.get("ROBOEVAL_SOLUTION"), ROOT.parent / "RoboEvalSolution"):
        src = Path(base) / "openpi" / "packages" / "openpi-client" / "src" if base else None
        if src is not None and (src / "openpi_client" / "msgpack_numpy.py").is_file():
            sys.path.insert(0, str(src))
            from openpi_client import msgpack_numpy
            return msgpack_numpy
    raise SystemExit("openpi_client not found: install openpi-client or point --roboeval-solution / "
                     "ROBOEVAL_SOLUTION at a RoboEvalSolution checkout")


class StubPolicy:
    """VLAPolicy's interface with a trivial policy: every chunk is zero motion with both grippers open (cumulative
    repr all zeros = hold the commanded pose; gripper 0 = open)."""

    def __init__(self, cameras=("head", "left_wrist", "right_wrist"), horizon: int = 30):
        self.cameras, self.horizon = tuple(cameras), int(horizon)

    def metadata(self) -> dict:
        return {"name": "stub", "kind": "zero motion, grippers open", "cameras": list(self.cameras),
                "horizon": self.horizon}

    def predict(self, images, proprio, grippers, task_id, generator=None, n: int = 1) -> np.ndarray:
        """VLAPolicy.predict's shapes: [B, H, 14], or [B, n, H, 14] when n > 1 (all zeros; `generator` unused)."""
        shape = (len(proprio), self.horizon, ACTION_DIM) if n == 1 else (len(proprio), n, self.horizon, ACTION_DIM)
        return np.zeros(shape, np.float32)


def as_hwc(img, cam: str) -> np.ndarray:
    """A request image (the sim sends CHW) as uint8 [H, W, 3] of the expected size."""
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
        img = np.transpose(img, (1, 2, 0))
    if img.shape != (IMAGE_HW, IMAGE_HW, 3) or img.dtype != np.uint8:
        raise ValueError(f"camera {cam}: got {img.dtype}{list(img.shape)}, need uint8[{IMAGE_HW},{IMAGE_HW},3] "
                         f"(run rollout.py with --resolution {IMAGE_HW})")
    return img


class Batcher:
    def __init__(self, policy, max_batch: int, wait_ms: float, torch_mod=None):
        self.policy, self.max_batch, self.wait_s = policy, max(1, max_batch), max(0.0, wait_ms) / 1000.0
        self.cameras, self.H = tuple(policy.cameras), int(policy.horizon)
        self.torch = torch_mod
        self.q: queue.Queue = queue.Queue()
        self.clients = 0
        self.stats = {"requests": 0, "batches": 0, "errors": 0, "busy_s": 0.0}
        self._warned_inpaint = False

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="batcher").start()

    async def infer(self, req: dict) -> dict:
        fut: Future = Future()
        self.q.put((req, fut))
        return await asyncio.wrap_future(fut)

    def _inputs(self, req: dict):
        inp = req.get("inpaint")
        if inp is not None and int(inp.get("keep", 0) or 0) > 0 and not self._warned_inpaint:
            self._warned_inpaint = True
            log.warning("requests carry inpaint keep=%s: ignored (plain chunking); run rollout.py with --keep 0",
                        inp.get("keep"))
        images = req["images"]
        missing = [c for c in self.cameras if c not in images]
        if missing:
            raise ValueError(f"request lacks cameras {missing} (has {sorted(images)})")
        proprio = np.asarray(req["proprio"], np.float32).reshape(-1)
        grippers = np.asarray(req["grippers"], np.float32).reshape(-1)
        if proprio.shape != (PROPRIO_DIM,) or grippers.shape != (GRIPPER_DIM,):
            raise ValueError(f"proprio {proprio.shape} / grippers {grippers.shape}: need ({PROPRIO_DIM},) / "
                             f"({GRIPPER_DIM},)")
        task_id = int(req["task_id"])
        if not 0 <= task_id < len(TASK_FAMILIES):
            raise ValueError(f"task_id {task_id} out of range")
        return {c: as_hwc(images[c], c) for c in self.cameras}, proprio, grippers, task_id

    def _collect(self) -> list:
        items = [self.q.get()]
        deadline = time.monotonic() + self.wait_s
        while len(items) < self.max_batch:
            left = deadline - time.monotonic()
            try:
                items.append(self.q.get(timeout=left) if left > 0 else self.q.get_nowait())
            except queue.Empty:
                break
        return items

    def predict(self, images, proprio, grippers, task_id) -> np.ndarray:
        if self.torch is None:
            out = self.policy.predict(images, proprio, grippers, task_id)
        else:
            with self.torch.inference_mode():
                out = self.policy.predict(images, proprio, grippers, task_id)
        out = np.asarray(out, np.float32)
        if out.shape != (len(proprio), self.H, ACTION_DIM):
            raise ValueError(f"predict returned {out.shape}, need ({len(proprio)}, {self.H}, {ACTION_DIM})")
        if not np.isfinite(out).all():
            raise ValueError("predict returned non-finite actions")
        return out

    @staticmethod
    def _extended(req: dict) -> bool:
        """A request with the optional "n_samples" / "noise_seed" fields (vla/play.py); anything else is plain."""
        return req.get("n_samples") is not None or req.get("noise_seed") is not None

    def run(self, items: list) -> None:
        plain = [it for it in items if not self._extended(it[0])]
        if plain:
            self._run_plain(plain)
        for req, fut in items:
            if self._extended(req):
                self._run_extended(req, fut)

    def _run_extended(self, req: dict, fut: Future) -> None:
        """One request with "n_samples" and/or "noise_seed", alone: K chunks from one VLM pass, seeded noise."""
        t0 = time.monotonic()
        try:
            images, proprio, grippers, task_id = self._inputs(req)
            n = 1 if req.get("n_samples") is None else int(req["n_samples"])
            if not 1 <= n <= MAX_SAMPLES:
                raise ValueError(f"n_samples {n} out of range 1..{MAX_SAMPLES}")
            seed = req.get("noise_seed")
            gen = None
            if seed is not None and self.torch is not None:
                gen = self.torch.Generator(device=getattr(self.policy, "device", "cpu")).manual_seed(int(seed))
            kw = {"generator": gen, "n": n}
            args = ({c: images[c][None] for c in self.cameras}, proprio[None], grippers[None],
                    np.asarray([task_id], np.int64))
            if self.torch is None:
                out = self.policy.predict(*args, **kw)
            else:
                with self.torch.inference_mode():
                    out = self.policy.predict(*args, **kw)
            out = np.asarray(out, np.float32)
            want = (1, self.H, ACTION_DIM) if n == 1 else (1, n, self.H, ACTION_DIM)
            if out.shape != want:
                raise ValueError(f"predict(n={n}) returned {out.shape}, need {want}")
            if not np.isfinite(out).all():
                raise ValueError("predict returned non-finite actions")
            out = out.reshape(n, self.H, ACTION_DIM)
            env = np.stack([to_env(a) for a in out]).astype(np.float32)
        except Exception as e:  # noqa: BLE001 - fail this request alone
            log.warning("extended request failed: %r", e)
            self.stats["errors"] += 1
            fut.set_exception(e)
            return
        dt = time.monotonic() - t0
        self.stats["requests"] += 1
        self.stats["batches"] += 1
        self.stats["busy_s"] += dt
        resp = {"actions_model": out[0], "actions_env": env[0], "values": {}, "infer_ms": dt * 1000.0, "batch": 1}
        if req.get("n_samples") is not None:
            resp["samples_model"], resp["samples_env"] = out, env
        if seed is not None:
            resp["noise_seed"] = int(seed)
        fut.set_result(resp)

    def _run_plain(self, items: list) -> None:
        t0 = time.monotonic()
        ok = []
        for req, fut in items:
            try:
                ok.append((self._inputs(req), fut))
            except Exception as e:  # a malformed request fails alone
                log.warning("bad request: %r", e)
                self.stats["errors"] += 1
                fut.set_exception(e)
        if not ok:
            return
        images = {c: np.stack([x[0][c] for x, _ in ok]) for c in self.cameras}
        proprio = np.stack([x[1] for x, _ in ok])
        grippers = np.stack([x[2] for x, _ in ok])
        task_id = np.asarray([x[3] for x, _ in ok], np.int64)
        try:
            out = self.predict(images, proprio, grippers, task_id)
            env = [to_env(a) for a in out]
        except Exception as e:  # never kill the loop; fail this batch's requests instead
            log.exception("batch of %d failed", len(ok))
            self.stats["errors"] += len(ok)
            for _, fut in ok:
                fut.set_exception(e)
            return
        dt = time.monotonic() - t0
        self.stats["requests"] += len(ok)
        self.stats["batches"] += 1
        self.stats["busy_s"] += dt
        for (_, fut), a_model, a_env in zip(ok, out, env):
            fut.set_result({"actions_model": a_model, "actions_env": np.asarray(a_env, np.float32), "values": {},
                            "infer_ms": dt * 1000.0, "batch": len(ok)})

    def _loop(self):
        while True:
            items = self._collect()
            try:
                self.run(items)
            except BaseException as e:  # noqa: BLE001 - keep serving
                log.exception("batcher")
                for _, fut in items:
                    if not fut.done():
                        fut.set_exception(e)

    def warmup(self, sizes=(1, 2)) -> None:
        """Run fake batches before serving: CUDA init / first-call costs, and a broken policy fails here, loudly."""
        for b in sizes:
            imgs = {c: np.zeros((b, IMAGE_HW, IMAGE_HW, 3), np.uint8) for c in self.cameras}
            t = time.monotonic()
            out = self.predict(imgs, np.zeros((b, PROPRIO_DIM), np.float32), np.zeros((b, GRIPPER_DIM), np.float32),
                               np.zeros(b, np.int64))
            to_env(out[0])
            log.info("warmup batch %d: %.0f ms", b, 1000 * (time.monotonic() - t))


async def serve(batcher: Batcher, metadata: dict, host: str, port: int, mp, stats_interval: float):
    import websockets.asyncio.server as ws_server

    packer = mp.Packer()

    async def handler(ws):
        batcher.clients += 1
        try:
            async for msg in ws:
                req = mp.unpackb(msg)
                if req.get("type") == "ping":
                    await ws.send(packer.pack({"ok": True, "metadata": metadata}))
                    continue
                try:
                    resp = await batcher.infer(req)
                except Exception as e:  # noqa: BLE001
                    resp = {"error": repr(e)}
                await ws.send(packer.pack(resp))
        finally:
            batcher.clients -= 1

    async with ws_server.serve(handler, host, port, compression=None, max_size=None, ping_interval=None):
        log.info("serving on %s:%d (cameras %s, horizon %d, max batch %d)", host, port, list(batcher.cameras),
                 batcher.H, batcher.max_batch)
        last, t_last = dict(batcher.stats), time.monotonic()
        while True:
            await asyncio.sleep(stats_interval)
            s, now = dict(batcher.stats), time.monotonic()
            dr, db = s["requests"] - last["requests"], s["batches"] - last["batches"]
            if db:
                log.info("clients %d | total requests %d errors %d | last %.0fs: %.2f req/s, mean batch %.1f, "
                         "mean batch time %.0f ms, busy %.0f%%", batcher.clients, s["requests"], s["errors"],
                         now - t_last, dr / (now - t_last), dr / db, 1000 * (s["busy_s"] - last["busy_s"]) / db,
                         100 * (s["busy_s"] - last["busy_s"]) / (now - t_last))
            last, t_last = s, now


def ping(url: str, timeout: float, probe: bool, mp) -> int:
    """Wait up to `timeout` s for the server; print its metadata as JSON. --probe: also send one fake observation (all
    zeros, task 0) and check the reply's shapes. Exit status 0 = up (and the probe passed)."""
    from websockets.sync.client import connect

    packer, deadline, err = mp.Packer(), time.time() + timeout, None
    while True:
        try:
            with connect(url, compression=None, max_size=None, open_timeout=10) as ws:
                ws.send(packer.pack({"type": "ping"}))
                meta = mp.unpackb(ws.recv(timeout=60))["metadata"]
                if probe:
                    H = int(meta["action_horizon"])
                    req = {"proprio": np.zeros(PROPRIO_DIM, np.float32), "grippers": np.zeros(GRIPPER_DIM, np.float32),
                           "images": {c: np.zeros((3, IMAGE_HW, IMAGE_HW), np.uint8) for c in meta["cameras"]},
                           "task_id": 0, "episode_step": 0, "inpaint": None, "overrides": {}}
                    ws.send(packer.pack(req))
                    resp = mp.unpackb(ws.recv(timeout=600))
                    if "error" in resp:
                        print(f"probe failed: server error {resp['error']}", file=sys.stderr)
                        return 1
                    shapes = {k: tuple(np.shape(resp[k])) for k in ("actions_model", "actions_env")}
                    if any(s != (H, ACTION_DIM) for s in shapes.values()) or not isinstance(resp["infer_ms"], float):
                        print(f"probe failed: reply shapes {shapes}, infer_ms {resp.get('infer_ms')!r}",
                              file=sys.stderr)
                        return 1
                    meta = {**meta, "probe": {"infer_ms": resp["infer_ms"], **{k: list(v) for k, v in shapes.items()}}}
                print(json.dumps(meta))
                return 0
        except Exception as e:  # noqa: BLE001 - not up yet
            err = e
        if time.time() > deadline:
            print(f"no server at {url} after {timeout:.0f} s: {err!r}", file=sys.stderr)
            return 1
        time.sleep(2.0)


def load_policy(a):
    """(policy, torch module or None, metadata)."""
    if a.stub:
        policy = StubPolicy(cameras=a.stub_cameras.split(","), horizon=a.stub_horizon)
        pm, ckpt, torch_mod = policy.metadata(), "stub", None
    else:
        import torch

        if a.device.startswith("cuda") and os.environ.get("ROBORL_ON_ANYSCALE") != "1":
            # the home PC's GPU drives the display and crashed Windows when filled: smoke tests only, capped
            torch.cuda.set_per_process_memory_fraction(a.local_gpu_fraction, torch.device(a.device).index or 0)
            log.warning("not on Anyscale: GPU memory capped at %.0f%% (smoke tests only)", 100 * a.local_gpu_fraction)
        from vla.policy import VLAPolicy

        t = time.monotonic()
        policy = VLAPolicy.load(a.ckpt, device=a.device, steps=a.flow_steps, temp=a.noise_temp, cfg_scale=a.cfg_scale)
        pm, ckpt, torch_mod = dict(policy.metadata()), str(Path(a.ckpt).resolve()), torch
        log.info("loaded %s in %.1f s: %s", ckpt, time.monotonic() - t, json.dumps(pm, default=str)[:500])
    for attr in ("cameras", "horizon", "predict"):
        if not hasattr(policy, attr):
            raise SystemExit(f"policy has no {attr!r}")
    meta = {
        "server": "roborl/vla/serve.py",
        "config": str(pm.get("name", "vla")),
        "action_horizon": int(policy.horizon),
        "action_repr": "cumulative",
        "cameras": list(policy.cameras),
        "checkpoint": ckpt,
        "policy_id": str(pm.get("policy_id") or ckpt),
        "policy": json.loads(json.dumps(pm, default=str)),  # VLAPolicy.metadata(), JSON-clean
        "ignored_request_fields": ["inpaint", "overrides"],
        "per_request_overrides": [],
        "max_candidates": 1,
        "defaults": {},
    }
    return policy, torch_mod, meta


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="local checkpoint dir for VLAPolicy.load")
    p.add_argument("--flow-steps", type=int, default=10, help="Euler steps from noise to chunk (lever study: 5 / 20)")
    p.add_argument("--cfg-scale", type=float, default=None,
                   help="checkpoints trained with the advantage token (vla/train_rl.py) only, and required for them: "
                        "0 unconditional, 1 conditional, > 1 classifier-free guidance")
    p.add_argument("--noise-temp", type=float, default=1.0,
                   help="scale on the flow's N(0, I) starting noise (lever study: 0.3; the 1st place uses 0.1-0.4)")
    g.add_argument("--stub", action="store_true", help="serve a zero-motion, grippers-open policy (no GPU)")
    g.add_argument("--ping", metavar="URL", help="client mode: wait for a server, print its metadata, exit 0/1")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--batch-wait-ms", type=float, default=0.0,
                   help="after the first queued request, wait this long for more before running the batch")
    p.add_argument("--stats-interval", type=float, default=30.0)
    p.add_argument("--stub-cameras", default="head,left_wrist,right_wrist")
    p.add_argument("--stub-horizon", type=int, default=30)
    p.add_argument("--local-gpu-fraction", type=float, default=0.25,
                   help="GPU memory cap when ROBORL_ON_ANYSCALE is unset (home PC: smoke tests only)")
    p.add_argument("--roboeval-solution", default=None, help="RoboEvalSolution checkout (for openpi_client)")
    p.add_argument("--timeout", type=float, default=600.0, help="--ping: seconds to wait for the server")
    p.add_argument("--probe", action="store_true", help="--ping: also send one fake observation and check the reply")
    a = p.parse_args()
    mp = import_msgpack_numpy(a.roboeval_solution)
    if a.ping:
        sys.exit(ping(a.ping, a.timeout, a.probe, mp))
    policy, torch_mod, meta = load_policy(a)
    batcher = Batcher(policy, a.max_batch, a.batch_wait_ms, torch_mod)
    batcher.warmup()
    batcher.start()
    log.info("metadata %s", json.dumps(meta))
    asyncio.run(serve(batcher, meta, a.host, a.port, mp, a.stats_interval))


if __name__ == "__main__":
    main()
