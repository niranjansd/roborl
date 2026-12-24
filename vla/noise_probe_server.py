"""E3 (the noise-to-action map), policy side: the frozen flow decoded from EXPLICIT starting noise, for several checkpoints
at once, on the CPU. The simulator side is vla/noise_probe.py (RoboEvalSolution's .venv-sim); reports/followups/e3/ has
the analysis.

    cd ~/code/learnrl/roborl && CUDA_VISIBLE_DEVICES= ../.venv-vla/bin/python -I vla/noise_probe_server.py \\
        --ckpt ~/data/learnrl/vla_ckpt/nano_12M_cos/ckpt_002000k --ckpt .../ckpt_006000k --ckpt .../ckpt_012000k \\
        --port 8790 --threads 7

What it serves (one websocket, openpi_client msgpack_numpy frames, one request -> one reply, in order):
  {"type": "ping"}   -> {"metadata": {"ckpts": {name: {horizon, samples, step, path}}, "cameras", "flow_steps", ...}}
  {"type": "encode", "key", "images": {cam: uint8 [3,256,256] or [256,256,3]}, "proprio" f32[36], "grippers" f32[2],
   "task_id"}       -> caches VLAPolicy.encode()'s output under `key` (image tokens + state + task; the frozen VLM is
                       shared by every checkpoint of one run, so one encode serves all of them) -> {"ok", "ms"}
  {"type": "decode", "key", "ckpt", "noise" f32[K,H,14]} -> {"actions_model" f32[K,H,14] (cumulative repr),
                       "actions_env" f32[K,H,14] (per-step env deltas, action_repr.to_env), "ms"}
                       = the flow (10 Euler steps, model.sample) carried from each given noise; the LM prefix is
                       computed once per batch and shared (model.sample's n), so K chunks cost ~K x 0.12 s on 7 threads
  {"type": "act", "ckpt", "images", "proprio", "grippers", "task_id", "noise" f32[1,H,14]} -> {"actions_model" [H,14],
                       "actions_env" [H,14], "ms"}: encode + decode for one observation (closed-loop continuations)
  {"type": "forget", "key"} -> drops a cached encoding
Explicit noise only: noise temperature does not apply (the caller draws N(0, I) * temp itself, 1 by default).

Checkpoints: each --ckpt dir holds expert.pt + config.json (vla/train.py). The chunk length H comes from the checkpoint
(config["expert"]["horizon"], else config["horizon"], else 30). Every checkpoint must use the same frozen VLM: the same
backbone variant (config["variant"], nano when absent) and revision.
The vla modules are imported from --code-root (default: the frozen snapshot ~/code/learnrl/roborl_base, so parallel
edits of vla/ cannot change a run); checkpoints with H != 30 need a code root whose vla/model.py knows the horizon (E5),
and micro16 checkpoints one whose vla/common.py knows backbone variants (BACKBONES).
CPU only, fp32 (the cloud evals ran bf16 autocast on a GPU: the same noise gives a slightly different chunk there).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never the local GPU (it drives the display)
DEFAULT_CODE_ROOT = Path.home() / "code" / "learnrl" / "roborl_base"
log = logging.getLogger("noise_probe_server")


def ckpt_horizon(config: dict) -> int:
    return int(config.get("expert", {}).get("horizon", config.get("horizon", 30)))


def ckpt_variant(config: dict) -> str:
    return config.get("variant", "nano")  # = vla.common.config_variant (read here so that old code roots work)


def ckpt_expert_type(config: dict) -> str:
    return config.get("expert", {}).get("type", "adaln")  # = vla.model.expert_type (read here for old code roots)


def ckpt_name(path: Path) -> str:
    """'<run>/<ckpt>' (e.g. nano_12M_cos/ckpt_012000k)."""
    return f"{path.parent.name}/{path.name}"


class Experts:
    """The frozen VLM once + one action expert per checkpoint (VLA.expert is swapped per request, under the lock)."""

    def __init__(self, ckpts: list, steps: int):
        import torch

        import vla.common
        import vla.model
        from vla.policy import VLAPolicy

        self.torch, self.steps = torch, steps
        self.lock = threading.Lock()  # one computation at a time
        self.urgent = 0  # "act" requests waiting: decodes yield to them between batches
        self.urgent_lock = threading.Lock()
        self.experts, self.meta = {}, {}
        first = None
        for p in ckpts:
            p = Path(p).expanduser().resolve()
            cfg = json.loads((p / "config.json").read_text())
            name = ckpt_name(p)
            if first is None:
                if ckpt_variant(cfg) != "nano" and not hasattr(vla.common, "BACKBONES"):
                    raise SystemExit(f"{p} is a {ckpt_variant(cfg)} checkpoint, but the code root's vla/common.py "
                                     f"({vla.common.__file__}) predates backbone variants: pass a newer --code-root")
                if ckpt_expert_type(cfg) != "adaln" and not hasattr(vla.model, "make_expert"):
                    raise SystemExit(f"{p} has a {ckpt_expert_type(cfg)} expert, but the code root's vla/model.py "
                                     f"({vla.model.__file__}) predates expert types: pass a newer --code-root")
                self.policy = first = VLAPolicy.load(str(p), device="cpu", steps=steps)
                self.vlm_rev, self.variant = cfg.get("vlm_revision", "main"), ckpt_variant(cfg)
                self.expert_type = ckpt_expert_type(cfg)
                expert = first.model.expert
            else:
                if cfg.get("vlm_revision", "main") != self.vlm_rev:
                    raise SystemExit(f"{p}: VLM revision {cfg.get('vlm_revision')} != {self.vlm_rev}")
                if ckpt_variant(cfg) != self.variant:
                    raise SystemExit(f"{p}: backbone {ckpt_variant(cfg)} != {self.variant}")
                if ckpt_expert_type(cfg) != self.expert_type:  # the model class around the expert differs by type
                    raise SystemExit(f"{p}: expert type {ckpt_expert_type(cfg)} != {self.expert_type}")
                if hasattr(vla.model, "make_expert"):
                    expert = vla.model.make_expert(cfg["expert"])
                else:  # an old code root: adaLN experts only
                    expert = vla.model.Expert(vla.model.ExpertCfg(**cfg["expert"]))
                expert.load_state_dict(torch.load(p / "expert.pt", map_location="cpu"))
                expert.eval()
            self.experts[name] = expert
            self.meta[name] = {"horizon": ckpt_horizon(cfg), "samples": cfg.get("samples"), "step": cfg.get("step"),
                               "run": cfg.get("name"), "path": str(p)}
            log.info("loaded %s (H=%d, %s samples)", name, self.meta[name]["horizon"], cfg.get("samples"))
        self.cache: dict = {}

    def encode(self, images, proprio, grippers, task_id) -> dict:
        """images: camera -> uint8 [3, 256, 256] (as the simulator sends them) or [256, 256, 3]."""
        import numpy as np

        from vla.serve import as_hwc

        return self.policy.encode({c: as_hwc(images[c], c)[None] for c in self.policy.cameras},
                                  np.asarray(proprio, np.float32)[None], np.asarray(grippers, np.float32)[None],
                                  np.array([int(task_id)]))

    def decode(self, enc: dict, ckpt: str, noise, batch: int = 32, locked: bool = False):
        """Batches of `batch` noises; unless `locked`, the lock is taken per batch and waiting "act" requests (an
        episode in closed loop) go first, so a long decode never stalls them by more than one batch."""
        import numpy as np

        from vla import action_repr as ar

        torch = self.torch
        H = self.meta[ckpt]["horizon"]
        noise = torch.as_tensor(np.asarray(noise, np.float32))
        if noise.ndim != 3 or tuple(noise.shape[1:]) != (H, 14):
            raise ValueError(f"noise {tuple(noise.shape)}: need [K, {H}, 14] for {ckpt}")
        model = self.policy.model
        out = []
        with torch.inference_mode():
            for i in range(0, len(noise), batch):
                nz = noise[i:i + batch]
                if not locked:
                    while self.urgent > 0:
                        time.sleep(0.005)
                    self.lock.acquire()
                try:
                    model.expert = self.experts[ckpt]
                    out.append(model.sample(enc["feats"], enc["task"], enc["state"], steps=self.steps, n=len(nz),
                                            noise=nz).float().numpy())
                finally:
                    if not locked:
                        self.lock.release()
        am = np.concatenate(out, 0).astype(np.float32)
        ae = np.stack([ar.to_env(a) for a in am]).astype(np.float32)
        return am, ae


def handle(E: Experts, req: dict) -> dict:
    t = time.perf_counter()
    kind = req.get("type")
    if kind == "ping":
        return {"metadata": {"ckpts": E.meta, "cameras": list(E.policy.cameras), "flow_steps": E.steps,
                             "vlm_revision": E.vlm_rev, "variant": E.variant,
                             "server": "roborl/vla/noise_probe_server.py", "torch_threads": E.torch.get_num_threads()}}
    if kind == "forget":
        E.cache.pop(req["key"], None)
        return {"ok": True}
    if kind == "encode":
        with E.lock:
            E.cache[req["key"]] = E.encode(req["images"], req["proprio"], req["grippers"], req["task_id"])
        return {"ok": True, "ms": (time.perf_counter() - t) * 1000}
    if kind == "decode":  # long: yields to "act" between batches
        enc = E.cache.get(req["key"])
        if enc is None:
            raise KeyError(f"no encoding cached under {req['key']!r}")
        am, ae = E.decode(enc, req["ckpt"], req["noise"])
        return {"actions_model": am, "actions_env": ae, "ms": (time.perf_counter() - t) * 1000}
    if kind == "act":  # short and latency-bound (an episode waits on it): priority
        with E.urgent_lock:
            E.urgent += 1
        try:
            with E.lock:
                with E.urgent_lock:
                    E.urgent -= 1
                enc = E.encode(req["images"], req["proprio"], req["grippers"], req["task_id"])
                am, ae = E.decode(enc, req["ckpt"], req["noise"], locked=True)
        except BaseException:
            raise
        return {"actions_model": am[0], "actions_env": ae[0], "ms": (time.perf_counter() - t) * 1000}
    raise ValueError(f"unknown request type {kind!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", action="append", required=True, help="checkpoint dir (repeat for several)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--threads", type=int, default=7, help="torch intra-op threads")
    p.add_argument("--steps", type=int, default=10, help="flow Euler steps (the evaluation's 10)")
    p.add_argument("--code-root", default=str(DEFAULT_CODE_ROOT),
                   help="roborl checkout whose vla/ is imported (default: the frozen snapshot roborl_base)")
    p.add_argument("--roboeval-solution", default=None, help="for openpi_client.msgpack_numpy")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.path.insert(0, str(Path(a.code_root).expanduser().resolve()))
    import torch

    torch.set_num_threads(a.threads)
    from vla.serve import import_msgpack_numpy  # read-only reuse of serve.py's helper

    mp = import_msgpack_numpy(a.roboeval_solution)
    E = Experts(a.ckpt, a.steps)
    packer = mp.Packer()
    stats = {"requests": 0, "busy_s": 0.0}

    from websockets.sync.server import serve

    def handler(ws):
        for raw in ws:
            t = time.perf_counter()
            try:
                req = mp.unpackb(raw)
                resp = handle(E, req)
            except Exception as e:  # noqa: BLE001 - reported to the caller
                log.exception("request failed")
                resp = {"error": repr(e)}
            ws.send(packer.pack(resp))
            stats["requests"] += 1
            stats["busy_s"] += time.perf_counter() - t
            if stats["requests"] % 200 == 0:
                log.info("%d requests, %.0f s busy", stats["requests"], stats["busy_s"])

    log.info("serving %s on ws://%s:%d (%d torch threads, code %s)", list(E.meta), a.host, a.port,
             torch.get_num_threads(), a.code_root)
    with serve(handler, a.host, a.port, compression=None, max_size=None, ping_interval=None) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
