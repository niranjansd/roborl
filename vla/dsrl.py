"""DSRL on the nano VLA: reinforcement learning over the starting noise of the frozen flow policy, on one task.

Wagenmaker et al. 2025, "Steering Your Diffusion Policy with Latent Space Reinforcement Learning" (arXiv 2506.15799).
The behaviour-cloned VLA (vla/model.py + vla/policy.py) is frozen. It turns an observation and a starting noise
w [H, 14] into an action chunk by 10 Euler steps of its flow (H = the checkpoint's chunk length,
config["expert"]["horizon"], 30 when absent; every number below is for H = 30). Here an RL actor pi(w | s) chooses w
instead of drawing it from N(0, I), and soft actor-critic learns that actor in the noise space (DSRL-SAC): the flow is
part of the environment, the "action" is w. The robot only ever executes chunks the BC model produces, from a
different noise.

Process layout (and why). Two processes, as in our evaluation (anyscale/jobs/eval_vla.sh):
  * this server (torch venv, GPU): the frozen VLA, the DSRL actor and critics, the replay buffer, the SAC learner, and
    the coordinator that hands out episodes (training seeds, evaluation rounds) and writes every log and checkpoint;
  * vla/dsrl_client.py (RoboEvalSolution's simulator venv, no torch): env workers that run RoboEvalSolution's
    scripts/rollout.py Slot unchanged and add the stage progress to each policy request.
  Why not torch inside the simulator venv in one process: (1) the actor must act between the two halves of the policy's
  forward pass (image features -> actor -> noise -> flow), so actor and policy belong in one process with the GPU, and
  the replay buffer and learner then sit next to them with no feature traffic between processes; (2) the simulator
  venv stays byte-for-byte the evaluation's (torch's wheels would bring their own numpy / libs into the env that the
  scores come from); (3) MuJoCo is single-threaded Python, so several env processes are needed anyway, which is
  exactly rollout.py's worker / slot design; (4) the same two venvs run the local CPU smoke test.

Episode semantics = the evaluation's (see vla/dsrl_client.py): official make_env, LiftTray / PositionAndOrientation,
head + left_wrist + right_wrist RGB at 256 px, 36-dim proprioception + 2 gripper values, the reply's actions_env[:8]
executed (cumulative chunk -> per-step deltas by action_repr.to_env, as serve.py), grippers binarised at 0.5, termination
success > fail > unhealthy > budget (200 steps = 10 s at 20 Hz), the official metrics; the sub-goal flags from the env's
evaluator. One "decision" = one policy call = --replan env steps (8, <= H; the client takes it from the server's
metadata); an episode has at most ceil(200 / replan) = 25.

Every choice, and why (the defaults of Cfg below; each is a --flag):
  latent space   w in [-b, b]^420: the whole 30 x 14 chunk's starting noise in the policy's normalised action space,
                 as the owner specified and as the paper does for its chunked diffusion policies (Robomimic, Gym: the
                 noise of the whole chunk is the action). --latent repeat is the paper's pi0 variant (one 14-dim noise
                 repeated over the 30 steps; 1600 -> 32 dims there), kept as an option, not the default.
  bound b_w      1.5, by tanh squashing: w = b * tanh(u), u ~ N(mu(s), sigma(s)) (the DSRL code's SB3 SAC with a
                 Box[-b, b] action space). 1.5 = the paper's Robomimic / Gym value for whole-chunk noise and the middle
                 of its recommended [1, 3] for online RL; it clips 13% of the coordinates of a N(0, I) draw.
  reward         per decision: (stage progress after it - before it) + 7/3 if the episode succeeded during it. Progress =
                 LiftTray's 4 sub-goal flags reached / 4 (the official subtask_progress; flags only latch on, so the
                 reward is >= 0). Bonus 7/3: an episode's undiscounted return is then tp + 7/3 * success = (official
                 outcome score 0.7 * success + 0.3 * tp) / 0.3, so the RL objective weighs success and progress as the
                 challenge's outcome term does.
  discount       0.99 per decision (25 decisions at most: 0.99^25 = 0.78, a mild preference for finishing sooner;
                 effective horizon 100 decisions > an episode, i.e. near-undiscounted within one).
  terminals      every episode end is terminal (no bootstrap): success, fail and unhealthy end the task, and the budget
                 end is terminal because the time left is in the state (t / 200 below), so the MDP is Markov.
  state (actor and critic input, 1759 dims; micro16: 2911) = what the policy already computes, no extra vision cost:
                 per camera the mean over its 64 frozen image tokens (SigLIP + connector, 576 wide, micro16 960; the
                 features the BC expert attends to) with a parameter-free LayerNorm per camera (3 x 576), the policy's
                 30-dim robot state (14 arm joints, 2 gripper openings, 14 joint velocities) normalised by the BC
                 model's own state mean / std, and the episode clock t / 200. No task id (one task).
  actor          MLP 1759 -> 1024 -> 1024 -> 1024, each Linear -> LayerNorm -> Tanh, then two heads: mean and log std
                 (420 each; log std clamped to [-20, 2] as SB3). Paper: 3 layers, tanh, layer norm on all but the last
                 layer (Table 3); width 1024 = its pi0-DROID setting, the one whose inputs are VLM features (Table 11).
  critics        2 Q networks of the same shape on [state, w / b], clipped double Q (min) in the target and in the actor
                 loss (SB3 SAC, the DSRL code's critic_backup_combine_type "min"); Polyak tau 0.005 every step.
  SAC            batch 256; Adam, actor lr 1e-4, critic lr 3e-4 (paper Table 11, pi0); temperature lr 3e-4 (SB3 uses
                 the policy lr; the DSRL code's 3e-4); temperature learned from alpha_0 = 1 / d (= 1/420), not SB3's
                 1.0: SB3's default is blind to the action dimension, and with 420 dims the initial entropy bonus
                 -alpha log pi ~ 420 x 0.5 nats = 210 per decision (measured in the selftest: soft-Q targets ~190)
                 would swamp rewards of 0.25 per sub-goal and 7/3 per success until alpha decays (~15k gradient steps
                 at lr 3e-4 in log space); 1 / d makes the initial bonus ~0.5 per decision whatever the latent size.
                 Target entropy 0 in total (Table 3 and pi0-DROID; measured, as SB3, on tanh(u) in [-1, 1]^d: 0 nats
                 per dim ~ a pre-tanh std of 0.24, i.e. w std ~0.36 around the mean vs 1 for the base noise).
  update-to-data 10 gradient steps per stored transition (the DSRL code runs 20 per step of 4 envs = 5 per transition
                 in simulation, 20-30 per transition on real robots; 10 is between, and costs ~30-50 ms of GPU per
                 transition next to ~70 ms of policy inference per decision). Updates run only after the warm-up.
  buffer         200,000 transitions, never evicted in a run (~75k expected), on the GPU.
  warm-up        the first 100 training episodes (~2,000 decisions, ~65 successes at the BC policy's rate) act with
                 w ~ N(0, I) clipped to [-b, b] (the DSRL code's collect_rollouts for DSRL-SAC) and fill the buffer;
                 learning, and acting with the actor, start when the 100th has ended. Episodes in flight then switch to
                 the actor at their next decision (off-policy data either way).
  envs           9 in parallel: 3 simulator processes x 3 slots (g6.xlarge: 4 vCPUs). The policy server is the
                 bottleneck (one Python thread launching ~15k small kernels per call; the BC eval measured ~550 ms per
                 batch of 3), so more slots mean larger, cheaper-per-decision batches; 3 processes leave a core for the
                 server. See anyscale/jobs/dsrl.sh for the throughput estimate.
  length         3,000 training episodes or a wall-clock cap (--train-minutes, set by dsrl.sh from the job's hours),
                 whichever comes first; then the final evaluation.
  evaluation     the 40 eval seeds 200000-200039 (LiftTray's seeds in our studies; rollout.py refuses the official
                 ones). Round 0, before training: the base policy (w ~ N(0, I), unclipped: exactly what evaluations run)
                 and zero noise (w = 0, what an untrained deterministic actor is close to). Every 500 training
                 episodes: the deterministic actor (w = b * tanh(mean)), from a frozen snapshot taken when the round
                 starts (training continues meanwhile). Final round: the actor and the base policy again (a second base
                 draw per seed). Paired seed by seed: per round, both-success / actor-only / base-only counts and an
                 exact McNemar p. Base and training noise is seeded (torch.Generator per round, seed, decision).
  seeds          training episodes use seeds 2,000,000 + i (disjoint from every eval seed); evaluation episodes are
                 never stored in the buffer.
  DSRL-NA        not used: its Q^A(s, a) distillation runs the flow policy on replayed states in every critic step,
                 i.e. the VLM prefix (~225 tokens x 30 LM layers) plus 10 expert steps for 256 samples per gradient step,
                 and needs the image tokens of every stored state (~220 kB each, ~16 GB). The paper used DSRL-SAC for
                 all its pi0 (VLA) experiments too.
  chunk length   H from the checkpoint (E5's models predict H = 20 ... 1); latent d = H x 14 ("full"); --replan of the
                 H actions run per decision. H = 30 with replan 8 is bit-identical to the code before H was read.

v3 (experiment E2; flags --q-clip --n-critics 10 --target-subset 2 --actor-pessimism 1 --shift-rms 0.5 --utd 5; every
default above stays v1, so v1 still reproduces). v1 (dsrl_lifttray1) failed by exploiting its own critic: its Q on
replayed transitions rose to 57 and ended at 45.6, while the most an episode can earn is 1 + 7/3 = 3.33 and the stored
transitions had earned 0.36 on average (~125x too high, despite the min of two critics), and test success fell from
52.5-60% to 0-32.5%; its actor's noise stayed as large as a N(0, I) draw (mean |w| ~0.9) but structured. Each change
cuts one link of that failure. (1) --q-clip clips every TD target to [0, R_max], R_max = 1 + success_bonus, the largest
undiscounted return an episode can earn (rewards are >= 0: flags only latch on), so the bootstrap, whose targets are
built from the critic's own predictions, can no longer feed an inflated value back into itself; learner.jsonl logs the
share of raw targets above / below the range (y_hi, y_lo; logged with the flag off too, i.e. what v1 would have
clipped). (2) An ensemble of 10 critics, batched as one network (stacked weights, one bmm per layer): the TD target is
the min over a random pair of the 10 target critics, drawn per batch (REDQ, Chen et al. 2021: the pair's min removes
the overestimation, the random pair keeps it from being as pessimistic as the min of 10), and the actor maximises the
ensemble mean minus --actor-pessimism (1) standard deviations, so noise the critics disagree on, i.e. noise far from
the data where v1's actor found its errors, scores lower (v1's min of two is the same idea with a two-sample spread).
(3) A budget on how far the actor moves the noise: the deterministic noise w_det = b tanh(mu) must have
mean over dims of w_det^2 <= rho^2 (rho = --shift-rms 0.5, half the RMS of a N(0, I) draw), in expectation over the
batch, enforced like SAC's temperature by a learned Lagrange multiplier lambda = exp(log lambda) (Adam, lr 3e-4,
from 1): the actor loss gains lambda (mean w_det^2 - rho^2), and lambda grows while the budget is violated and shrinks
while it is slack, down to a floor (--shift-lambda-min 0.01): in log space it would otherwise fall without bound over a
long slack spell (e-fold per ~3.3k updates) and then need as many updates to climb back once the actor pushes out
(from the floor, ~14k updates to reach 0.7). Why a budget: lesson 8, the frozen flow tolerates noise shrunk toward zero
(zero noise: 55% success) but not structured noise of full size (v2's repeated noise: 0%), so the actor is held in the
shrunk region the generator handles (while lambda is still ~1 the penalty also pulls the noise toward zero, which is
safe for the same reason); the training noise adds the actor's exploration spread on top. lambda and the measured RMS
(w_det_rms; also for v1) are logged. (4) --utd 5 (the DSRL code's simulation setting) instead of 10: it pays for 5x the critics, and
halves the gradient steps the actor takes against each new critic error.

v4 (flags --critic-target mc --n-critics 10 --actor-pessimism 1 --shift-rms 0.5 --utd 5; --target-subset 2 is
harmless and unused by a pure MC target). v3 still overestimated: ~1 h in, the critics' Q on the stored noise was
3.15-3.19 for all three base checkpoints, pinned under r_max 3.33 (9-30% of raw targets clipped at the top), while those
transitions had earned 0.79 (2M, 29% training success) to 1.54 (12M, 61%) of discounted return; the 10 members agreed
everywhere (spread 0.03), so the pessimism term did nothing; the clip had turned v1's divergence into a flat plateau
with no signal. The bootstrap is the culprit: each target is built from the critic's own value of the actor's noise,
which the actor has just pushed up. --critic-target mc replaces it with what actually happened: the critic regresses
the episode's observed discounted return-to-go g_t = sum_k gamma^k r_{t+k} (every episode end is terminal) on
(state, stored noise), with no bootstrap, no actor and no entropy term in the target. That is plain supervised
regression of observed outcomes, so it cannot run away (g lies in [0, r_max] by construction, so q_clip is a no-op and
v4 drops it), and its target noise differs per sample, so the ensemble's disagreement now measures something. The
critic then estimates Q of the policies that collected the data (warm-up noise and earlier actors), and the actor does
one step of policy improvement over them (Brandfonbrener et al. 2021, "Offline RL without off-policy evaluation"),
repeated as its own episodes arrive. To know g, an episode's transitions are held until it ends and stored then, with
g (td stores them at once, as before; an episode that breaks off is dropped, status.json mc_dropped). --mc-mix beta
< 1 mixes y = beta g + (1 - beta) TD. The calibration diagnostic, for every mode: per learner.jsonl window, q_data (the
critics' mean Q of the sampled transitions' noise) against g_data (the return those transitions earned; td fills g in
when each episode ends, without training on it), q_bias = q_data - g_data and g_known (the share of the batch whose g
is known; NaN when none); also in status.json's learner_last.

Outputs under --out (anyscale/jobs/dsrl.sh uploads them to $ROBORL_S3/vla/dsrl/<run>/ every few minutes):
  config.json, episodes.jsonl (every episode: mode, arm, round, seed, success, termination, steps, progress, return,
  rewards, decisions by the actor, official metrics, timings), evals.jsonl (per round and arm: per-seed results, means,
  the pairing with the base policy), learner.jsonl (SAC statistics every 500 updates), status.json (every minute),
  curve.png (training success / progress and the evaluation rounds; every 50 training episodes and per round),
  ckpt/actor_r<k>.pt (the evaluated actor of each round), ckpt/learner.pt (actor, critics, targets, temperature,
  optimisers; at each round and at the end).

Run (from the roborl root; the client in RoboEvalSolution's simulator venv, see vla/dsrl_client.py):
    python -I vla/dsrl.py --ckpt <ckpt dir> --out <dir> [--port 8765] [--device cuda] [Cfg flags]
    python -I vla/dsrl.py --ckpt <ckpt dir> --selftest --device cpu     # unit checks, no simulator
The whole cloud job (and the local CPU smoke) is anyscale/jobs/dsrl.sh.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import copy
import dataclasses
import itertools
import json
import logging
import math
import os
import queue
import signal
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from vla.action_repr import ACTION_DIM, TASK_TO_ID, to_env  # noqa: E402
from vla.serve import GRIPPER_DIM, PROPRIO_DIM, as_hwc, import_msgpack_numpy  # noqa: E402

log = logging.getLogger("vla.dsrl")
HORIZON = 30  # the chunk length of checkpoints whose config has no expert.horizon (everything before E5)
N_CAMS, CAM_TOKENS, VLM_WIDTH, STATE_DIM = 3, 64, 576, 30  # VLM_WIDTH: nano's; a run's own is Cfg.vlm_width
OBS_DIM = N_CAMS * VLM_WIDTH + STATE_DIM + 1  # pooled image features, robot state, clock (nano's; Cfg.obs_dim)
LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0  # SB3's SAC actor


@dataclasses.dataclass
class Cfg:
    task: str = "LiftTray"
    variation: str = "PositionAndOrientation"
    max_steps: int = 200            # the episode budget (BUDGET_SECONDS 10 s x 20 Hz); smaller only in smoke tests
    latent: str = "full"            # "full": w = the 30 x 14 chunk noise; "repeat": one 14-dim noise for all 30 steps
    b_w: float = 1.5
    success_bonus: float = 7 / 3
    gamma: float = 0.99
    hidden: int = 1024
    layers: int = 3
    n_critics: int = 2
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    init_alpha_x_d: float = 1.0     # initial temperature = this / latent dims
    target_entropy: float = 0.0     # in total over the latent dims (SB3 / DSRL convention)
    tau: float = 0.005
    batch: int = 256
    utd: float = 10.0               # gradient steps per stored transition
    buffer: int = 200_000
    warmup_episodes: int = 100
    train_episodes: int = 3000
    train_minutes: float = 0.0      # wall-clock cap on starting training episodes (0 = none), from server start
    eval_every: int = 500           # training episodes between evaluation rounds
    eval_seed_start: int = 200_000
    eval_seeds: int = 40
    round0_arms: str = "base,zero"
    final_arms: str = "actor,base"
    train_seed_start: int = 2_000_000
    seed: int = 0
    log_every: int = 500            # updates between learner.jsonl lines
    curve_every: int = 50           # training episodes between curve.png redraws
    replan: int = 8                 # chunk actions executed per decision (<= horizon); the client reads it from us
    # v3 (all off by default = v1; see the docstring)
    q_clip: bool = False            # clip TD targets to [0, 1 + success_bonus]
    target_subset: int = 0          # TD target = min over a random subset of this many target critics (REDQ); 0 = all
    actor_pessimism: float = -1.0   # actor maximises mean - k * std over the critics; < 0: min over them (v1)
    shift_rms: float = 0.0          # budget rho: mean over dims of (b tanh(mu))^2 <= rho^2 (Lagrangian); 0 = off
    shift_lambda0: float = 1.0      # initial Lagrange multiplier of the budget
    shift_lambda_min: float = 0.01  # its floor: in log space it would decay without bound while the budget is slack
    lr_lambda: float = 3e-4         # Adam on log lambda (as the temperature)
    # v4 (td = v1 / v3; see the docstring)
    critic_target: str = "td"       # td: the bootstrapped target; mc: the episode's observed discounted return-to-go
    mc_mix: float = 1.0             # with critic_target mc: y = beta g + (1 - beta) TD target, beta = this (1 = pure MC)
    horizon: int = HORIZON          # the chunk length H: set from the checkpoint (config["expert"]["horizon"]), no flag
    vlm_width: int = VLM_WIDTH      # image token width: set from the checkpoint's backbone (config["variant"]), no flag

    @property
    def d(self) -> int:
        return self.horizon * ACTION_DIM if self.latent == "full" else ACTION_DIM

    @property
    def obs_dim(self) -> int:
        """The actor's / critics' input: pooled image features per camera, robot state, clock (make_obs)."""
        return N_CAMS * self.vlm_width + STATE_DIM + 1

    @property
    def beta(self) -> float:
        """Weight of the Monte-Carlo return in the critic's target (0: pure TD, v1 / v3)."""
        return self.mc_mix if self.critic_target == "mc" else 0.0

    @property
    def r_max(self) -> float:
        """The largest undiscounted return of an episode: all stage progress (1) plus the success bonus."""
        return 1.0 + self.success_bonus

    @property
    def max_decisions(self) -> int:
        return math.ceil(self.max_steps / self.replan)


NOT_FLAGS = ("horizon", "vlm_width")  # Cfg fields that come from the checkpoint, not the command line


def ckpt_horizon(ckpt) -> int:
    """The chunk length H of a BC checkpoint (config.json's expert.horizon; checkpoints before E5 have none: 30)."""
    config = json.loads((Path(ckpt) / "config.json").read_text())
    return int((config.get("expert") or {}).get("horizon", HORIZON))  # = vla.common.config_horizon


def ckpt_vlm_width(ckpt) -> int:
    """The image token width of a BC checkpoint's backbone (config.json's variant; absent = nano, 576)."""
    from vla.common import BACKBONES, config_variant

    return BACKBONES[config_variant(json.loads((Path(ckpt) / "config.json").read_text()))].width


def check_horizon(policy, cfg: Cfg) -> None:
    """The loaded policy generates the chunk length the config says (VLAPolicy.horizon; 30 before E5's code), and its
    image tokens are as wide as the config expects (Cfg.vlm_width, so the actor's input is Cfg.obs_dim wide)."""
    h = int(getattr(policy, "horizon", HORIZON))
    if h != cfg.horizon:
        raise SystemExit(f"the policy generates {h}-step chunks but its config.json says {cfg.horizon}")
    w = int(getattr(getattr(policy, "model", None), "width", VLM_WIDTH))
    if w != cfg.vlm_width:
        raise SystemExit(f"the policy's image tokens are {w} wide but the DSRL config expects {cfg.vlm_width}")


# ── networks ─────────────────────────────────────────────────────────────────
class Actor(nn.Module):
    """Squashed Gaussian policy over the latent: u ~ N(mu(s), sigma(s)), a = tanh(u) in [-1, 1]^d, w = b * a."""

    def __init__(self, obs_dim: int, d: int, hidden: int, layers: int):
        super().__init__()
        mods, k = [], obs_dim
        for _ in range(layers):
            mods += [nn.Linear(k, hidden), nn.LayerNorm(hidden), nn.Tanh()]
            k = hidden
        self.trunk = nn.Sequential(*mods)
        self.mu, self.log_std = nn.Linear(hidden, d), nn.Linear(hidden, d)

    def forward(self, obs):
        h = self.trunk(obs)
        return self.mu(h), self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs, generator=None, return_mu: bool = False):
        """-> (a = tanh(u) [B, d], log pi(a | s) [B]) with the tanh change of variables (as SB3, without the b scale);
        with return_mu also the pre-tanh mean mu [B, d] of the same forward pass (deterministic noise: b tanh(mu))."""
        mu, ls = self(obs)
        eps = torch.randn(mu.shape, device=mu.device, generator=generator)
        u = mu + ls.exp() * eps
        logp = (-0.5 * eps.pow(2) - ls - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)  # log(1 - tanh(u)^2), stable
        return (torch.tanh(u), logp, mu) if return_mu else (torch.tanh(u), logp)

    def mode(self, obs):
        return torch.tanh(self(obs)[0])


class EnsembleLinear(nn.Module):
    """E independent Linear layers applied as one batched matmul ([E, B, i] -> [E, B, o]); nn.Linear's init.
    idx (a LongTensor of members) runs only those members, with their own weights ([len(idx), B, i] in)."""

    def __init__(self, E: int, i: int, o: int):
        super().__init__()
        bound = 1 / math.sqrt(i)
        self.w = nn.Parameter(torch.empty(E, i, o).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(E, 1, o).uniform_(-bound, bound))

    def forward(self, x, idx=None):
        if idx is None:
            return torch.baddbmm(self.b, x, self.w)
        return torch.baddbmm(self.b[idx], x, self.w[idx])


class EnsembleLayerNorm(nn.Module):
    def __init__(self, E: int, h: int):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(E, 1, h)), nn.Parameter(torch.zeros(E, 1, h))

    def forward(self, x, idx=None):
        if idx is None:
            return F.layer_norm(x, x.shape[-1:]) * self.weight + self.bias
        return F.layer_norm(x, x.shape[-1:]) * self.weight[idx] + self.bias[idx]


class Critics(nn.Module):
    """E Q networks Q_e(s, a), a = w / b in [-1, 1]^d -> [E, B], batched: every layer is one bmm over stacked weights
    (no Python loop over members). idx -> only those members, [len(idx), B] (REDQ's target subset)."""

    def __init__(self, E: int, obs_dim: int, d: int, hidden: int, layers: int):
        super().__init__()
        mods, k = [], obs_dim + d
        for _ in range(layers):
            mods += [EnsembleLinear(E, k, hidden), EnsembleLayerNorm(E, hidden), nn.Tanh()]
            k = hidden
        mods.append(EnsembleLinear(E, k, 1))
        self.E, self.net = E, nn.Sequential(*mods)

    def forward(self, obs, a, idx=None):
        x = torch.cat([obs, a], -1)
        if idx is None:
            return self.net(x.unsqueeze(0).expand(self.E, *x.shape)).squeeze(-1)
        h = x.unsqueeze(0).expand(len(idx), *x.shape)
        for m in self.net:
            h = m(h) if isinstance(m, nn.Tanh) else m(h, idx)
        return h.squeeze(-1)


class Replay:
    """Transitions (s, a, r, s', done, g) in preallocated tensors on the learner's device; a = w / b; g = the discounted
    return-to-go from the transition to its episode's end, NaN until known (td stores a transition as it happens and
    fills g in at the episode's end; mc stores the whole episode at its end, with g)."""

    def __init__(self, cap: int, obs_dim: int, d: int, device):
        z = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        self.s, self.s2, self.a, self.r, self.done = z(cap, obs_dim), z(cap, obs_dim), z(cap, d), z(cap), z(cap)
        self.g = torch.full((cap,), math.nan, device=device)
        self.cap, self.n, self.i, self.total = cap, 0, 0, 0

    def add(self, s, a, r: float, s2, done: bool, g: float = math.nan) -> int:
        """-> the transition's position in the stream (for set_g)."""
        i = self.i
        self.s[i], self.a[i], self.s2[i] = s, a, s2
        self.r[i], self.done[i], self.g[i] = float(r), float(done), float(g)
        self.i, self.n = (i + 1) % self.cap, min(self.n + 1, self.cap)
        self.total += 1
        return self.total - 1

    def set_g(self, positions: list, values: list) -> None:
        """Fill in the returns of transitions stored earlier (those already overwritten are skipped)."""
        keep = [(p % self.cap, v) for p, v in zip(positions, values) if p >= self.total - self.cap]
        if keep:
            self.g[torch.tensor([k for k, _ in keep], device=self.g.device)] = torch.tensor(
                [v for _, v in keep], dtype=self.g.dtype, device=self.g.device)

    def sample(self, B: int, generator=None):
        idx = torch.randint(0, self.n, (B,), device=self.s.device, generator=generator)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.done[idx], self.g[idx]


def returns_to_go(rewards: list, gamma: float) -> list:
    """g_t = sum_k gamma^k r_{t+k} to the episode's end (every end is terminal), in double precision."""
    g, out = 0.0, []
    for r in reversed(rewards):
        g = float(r) + gamma * g
        out.append(g)
    return out[::-1]


class SAC:
    def __init__(self, cfg: Cfg, device):
        self.cfg, self.device, d = cfg, device, cfg.d
        self.actor = Actor(cfg.obs_dim, d, cfg.hidden, cfg.layers).to(device)
        self.critic = Critics(cfg.n_critics, cfg.obs_dim, d, cfg.hidden, cfg.layers).to(device)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha_x_d / d), device=device, requires_grad=True)
        fused = {"fused": True} if str(device).startswith("cuda") else {}
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor, **fused)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic, **fused)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
        # v3's noise budget: Lagrange multiplier lambda = exp(log_lam), learned like the temperature
        self.log_lam = self.opt_lam = None
        if cfg.shift_rms > 0:
            self.log_lam = torch.tensor(math.log(cfg.shift_lambda0), device=device, requires_grad=True)
            self.opt_lam = torch.optim.Adam([self.log_lam], lr=cfg.lr_lambda)
        self.subset_gen = torch.Generator().manual_seed(cfg.seed + 2)  # REDQ's target subsets (CPU; v1 never draws)
        self.updates = 0
        self._stats = None

    STAT_KEYS = ("critic_loss", "actor_loss", "alpha", "entropy_per_dim", "q", "q_target", "abs_a_pi",  # v1's
                 "q_std", "q_pi", "q_pi_std", "q_pi_obj", "q_target_raw", "y_hi", "y_lo", "w_det_rms", "w_over",
                 "lam", "_qk", "_gk", "_nk")  # _: sums over the batch's transitions with a known return (calibration)

    def target_subset(self):
        """REDQ: the target critics of this batch, a random subset of target_subset members (None = all of them)."""
        c = self.cfg
        if 0 < c.target_subset < c.n_critics:
            return torch.randperm(c.n_critics, generator=self.subset_gen)[:c.target_subset].to(self.device)
        return None

    def td_target(self, r, s2, done, alpha, g=None):
        """-> (y the regression target [B], y before clipping [B]). td: y = r + gamma (1 - done) (min_e Q'_e(s2, a2)
        - alpha log pi(a2 | s2)), a2 ~ pi(s2), the min over all target critics or REDQ's random subset. mc: y = g, the
        observed discounted return-to-go (no bootstrap, no actor, no entropy), or beta g + (1 - beta) TD with mc_mix
        beta < 1. With q_clip, y is clipped to [0, r_max]: no return outside that range is achievable (g never is)."""
        c = self.cfg
        beta = c.beta
        with torch.no_grad():
            if beta >= 1.0:
                y_raw = g.clone()
            else:
                a2, logp2 = self.actor.sample(s2)
                q_next = self.critic_t(s2, a2, self.target_subset()).min(0).values - alpha * logp2
                y_raw = r + (1 - done) * c.gamma * q_next
                if beta > 0:
                    y_raw = beta * g + (1 - beta) * y_raw
            return (y_raw.clamp(0.0, c.r_max) if c.q_clip else y_raw), y_raw

    def actor_q(self, q_all):
        """What the actor maximises, from the critics' Q of its own noise [E, B] -> [B]: the min over the critics (v1)
        or, with actor_pessimism k >= 0, the ensemble mean - k * std (unbiased std over the E members)."""
        k = self.cfg.actor_pessimism
        return q_all.min(0).values if k < 0 else q_all.mean(0) - k * q_all.std(0)

    def update(self, batch) -> None:
        """One SAC gradient step in SB3's order: temperature, critics, actor (+ the budget's multiplier), targets."""
        c = self.cfg
        s, a, r, s2, done = batch[:5]
        g = batch[5] if len(batch) > 5 else torch.full_like(r, math.nan)  # the observed return (NaN: not known yet)
        a_pi, logp, mu = self.actor.sample(s, return_mu=True)
        alpha_loss = -(self.log_alpha * (logp.detach() + c.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()
        alpha = self.log_alpha.detach().exp()
        y, y_raw = self.td_target(r, s2, done, alpha, g)
        q = self.critic(s, a)
        critic_loss = 0.5 * (q - y).pow(2).mean(1).sum()
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.opt_critic.step()
        self.critic.requires_grad_(False)  # the actor loss needs dQ/da only
        q_all = self.critic(s, a_pi)
        q_pi = self.actor_q(q_all)
        self.critic.requires_grad_(True)
        actor_loss = (alpha * logp - q_pi).mean()
        w_ms = (c.b_w * torch.tanh(mu)).pow(2).mean(1)  # per state: mean over dims of the deterministic noise^2
        loss, lam, viol = actor_loss, None, None
        if self.log_lam is not None:  # Lagrangian of E[mean w_det^2] <= rho^2
            lam = self.log_lam.detach().exp()
            viol = w_ms.mean() - c.shift_rms ** 2
            loss = actor_loss + lam * viol
        self.opt_actor.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_actor.step()
        if self.log_lam is not None:  # gradient descent on -log_lam * violation: up while violated, down while slack
            lam_loss = -(self.log_lam * viol.detach())
            self.opt_lam.zero_grad(set_to_none=True)
            lam_loss.backward()
            self.opt_lam.step()
            if c.shift_lambda_min > 0:
                with torch.no_grad():
                    self.log_lam.clamp_(min=math.log(c.shift_lambda_min))
        with torch.no_grad():
            tp, sp = list(self.critic_t.parameters()), list(self.critic.parameters())
            torch._foreach_lerp_(tp, sp, c.tau)
            zero = torch.zeros((), device=q.device)
            known = torch.isfinite(g)  # calibration: the critics' Q against the observed return, same transitions
            st = torch.stack([critic_loss, actor_loss, alpha, -logp.mean() / c.d, q.mean(), y.mean(),
                              a_pi.abs().mean(),
                              q.std(0).mean(), q_all.mean(), q_all.std(0).mean(), q_pi.mean(), y_raw.mean(),
                              (y_raw > c.r_max).float().mean(), (y_raw < 0).float().mean(), w_ms.mean().sqrt(),
                              (w_ms > c.shift_rms ** 2).float().mean() if c.shift_rms > 0 else zero,
                              lam if lam is not None else zero,
                              torch.where(known, q.mean(0), 0.0).sum(), torch.where(known, g, 0.0).sum(),
                              known.float().sum()])
            self._stats = st if self._stats is None else self._stats + st
        self.updates += 1

    def pop_stats(self, n: int) -> dict:
        """Means of the last n updates' statistics (one GPU sync). v1's keys first; then q_std (spread of the critics
        on replayed noise), q_pi / q_pi_std (their mean / spread on the actor's noise), q_pi_obj (what the actor
        maximises), q_target_raw (the target before clipping), y_hi / y_lo (share of raw targets above r_max / below 0,
        i.e. where q_clip binds), w_det_rms (RMS of the deterministic noise b tanh(mu)), w_over (share of states over
        the budget), lam (the budget's multiplier; 0 = off); calibration on the sampled transitions whose return is
        known: q_data (the critics' mean Q of the stored noise), g_data (the discounted return-to-go those transitions
        actually earned), q_bias = q_data - g_data, g_known (their share of the batch; NaN when none is known)."""
        if self._stats is None or n == 0:
            return {}
        v = dict(zip(self.STAT_KEYS, (self._stats / n).tolist()))
        self._stats = None
        qk, gk, nk = v.pop("_qk"), v.pop("_gk"), v.pop("_nk")
        v["q_data"], v["g_data"] = (qk / nk, gk / nk) if nk > 0 else (math.nan, math.nan)
        v["q_bias"], v["g_known"] = v["q_data"] - v["g_data"], nk / self.cfg.batch
        return v

    def state_dict(self) -> dict:
        sd = {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
              "critic_target": self.critic_t.state_dict(), "log_alpha": self.log_alpha.detach().cpu(),
              "opt_actor": self.opt_actor.state_dict(), "opt_critic": self.opt_critic.state_dict(),
              "opt_alpha": self.opt_alpha.state_dict(), "updates": self.updates,
              "subset_gen": self.subset_gen.get_state()}
        if self.log_lam is not None:
            sd.update(log_lam=self.log_lam.detach().cpu(), opt_lam=self.opt_lam.state_dict())
        return sd

    def load_state_dict(self, sd: dict) -> None:
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.critic_t.load_state_dict(sd["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(sd["log_alpha"].to(self.device))
        self.opt_actor.load_state_dict(sd["opt_actor"])
        self.opt_critic.load_state_dict(sd["opt_critic"])
        self.opt_alpha.load_state_dict(sd["opt_alpha"])
        self.updates = int(sd["updates"])
        if "subset_gen" in sd:
            self.subset_gen.set_state(sd["subset_gen"])
        if self.log_lam is not None and "log_lam" in sd:
            with torch.no_grad():
                self.log_lam.copy_(sd["log_lam"].to(self.device))
            self.opt_lam.load_state_dict(sd["opt_lam"])


def make_obs(policy, enc: dict, t_frac: torch.Tensor) -> torch.Tensor:
    """The actor's / critics' input [B, obs_dim] (1759 nano, 2911 micro16) from encode()'s output (no extra vision):
    per-camera mean of the 64 image tokens with a parameter-free LayerNorm, the robot state normalised by the BC model's
    stats, and the clock."""
    feats = enc["feats"].float()
    B = feats.shape[0]
    W = feats.shape[-1]  # the backbone's width (Cfg.vlm_width)
    img = F.layer_norm(feats.view(B, N_CAMS, CAM_TOKENS, W).mean(2), (W,)).flatten(1)
    e = policy.model.expert
    state = (enc["state"].float() - e.state_mean) / e.state_std
    return torch.cat([img, state, t_frac.to(img.device, torch.float32)[:, None]], 1)


def expand_latent(cfg: Cfg, w: torch.Tensor) -> torch.Tensor:
    """Latent [B, d] -> the flow's starting noise [B, H, 14]."""
    if cfg.latent == "full":
        return w.view(-1, cfg.horizon, ACTION_DIM)
    return w[:, None, :].expand(-1, cfg.horizon, ACTION_DIM)


def seeded_normal(shape, *keys) -> torch.Tensor:
    """N(0, I) on the CPU from a generator seeded by the keys (the same keys give the same draw on any device)."""
    s = 0
    for k in keys:
        s = (s * 1_000_003 + int(k)) % (2 ** 63 - 1)
    return torch.randn(*shape, generator=torch.Generator().manual_seed(s))


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant pairs (b, c): binomial(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


# ── the learner / coordinator ────────────────────────────────────────────────
@dataclasses.dataclass
class Episode:
    job: dict
    conn: int
    k: int = 0                      # decisions served
    last_progress: float = 0.0
    pending: tuple | None = None    # (obs, a) of the last decision, waiting for its reward and next state
    rewards: list = dataclasses.field(default_factory=list)
    stored: list = dataclasses.field(default_factory=list)   # td: (buffer position, reward) of its transitions
    held: list = dataclasses.field(default_factory=list)     # mc: its transitions (s, a, r, s2, done) until the end
    actor_decisions: int = 0
    t_start: float = dataclasses.field(default_factory=time.time)


@dataclasses.dataclass
class Round:
    r: int
    train_done: int
    arms: list
    jobs: dict = dataclasses.field(default_factory=dict)        # job_id -> job (outstanding)
    results: dict = dataclasses.field(default_factory=dict)     # arm -> {seed: episode line}
    actor: Actor | None = None
    t0: float = dataclasses.field(default_factory=time.time)


class Learner:
    """Owns all state; runs in one thread. Every message (job request, policy request, episode end, disconnect) goes
    through self.q, so there are no locks: control messages are handled at once, policy requests in batches (one
    encode + one actor pass + one flow pass for the whole batch), and after each batch the gradient steps owed
    (utd x new transitions) run before the next batch."""

    def __init__(self, cfg: Cfg, policy, device: str, out: Path, max_batch: int):
        self.cfg, self.policy, self.device, self.out, self.max_batch = cfg, policy, device, out, max_batch
        torch.manual_seed(cfg.seed)
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed + 1)  # training noise / replay sampling
        self.sac = SAC(cfg, device)
        self.buf = Replay(cfg.buffer, cfg.obs_dim, cfg.d, device)
        self.q: queue.Queue = queue.Queue()
        self.episodes: dict[int, Episode] = {}  # job id -> episode, from its first policy request to its end
        self.active: dict[int, dict] = {}       # job id -> job, from dispatch to its end message
        self.conn_job: dict[int, int] = {}      # connection -> the job it runs
        self.job_ids = itertools.count()
        self.train_dispatched = self.train_done = self.train_inflight = 0
        self.learning = False
        self.owed = 0.0
        self.transitions = 0
        self.eval_queue: collections.deque = collections.deque()
        self.rounds: list[Round] = []
        self.next_round_at = cfg.eval_every
        self.phase = "train"  # -> "drain" (no new training episodes) -> "final" (final round running) -> "done"
        self.t0 = time.time()
        self.done = threading.Event()
        self.stop_requested = False
        self.stats = collections.Counter()
        self.train_hist: list[dict] = []  # per training episode: success, progress, return (for the curve)
        self.learner_hist: list[dict] = []
        self.last_status = 0.0
        self.last_log_updates = 0
        (out / "ckpt").mkdir(parents=True, exist_ok=True)
        self.f_eps = open(out / "episodes.jsonl", "a")
        self.f_learn = open(out / "learner.jsonl", "a")
        self.f_evals = open(out / "evals.jsonl", "a")
        self.start_round(self.cfg.round0_arms.split(","), actor=None)

    # ── jobs ──
    def _job(self, mode: str, seed: int, **kw) -> dict:
        c = self.cfg
        return {"family": c.task, "variation": c.variation, "seed": int(seed), "job_id": next(self.job_ids),
                "mode": mode, "max_steps": c.max_steps, **kw}

    def start_round(self, arms: list, actor: Actor | None):
        c = self.cfg
        rnd = Round(r=len(self.rounds), train_done=self.train_done, arms=[a for a in arms if a])
        if "actor" in rnd.arms:
            rnd.actor = copy.deepcopy(actor if actor is not None else self.sac.actor).eval().requires_grad_(False)
            self.save_ckpt(rnd)
        for arm in rnd.arms:
            rnd.results[arm] = {}
            for i in range(c.eval_seeds):
                job = self._job("eval", c.eval_seed_start + i, arm=arm, round=rnd.r)
                rnd.jobs[job["job_id"]] = job
                self.eval_queue.append(job)
        self.rounds.append(rnd)
        log.info("evaluation round %d (after %d training episodes): arms %s x %d seeds", rnd.r, self.train_done,
                 rnd.arms, c.eval_seeds)

    def dispatch(self, conn: int) -> dict:
        """The reply to a job request: the next job for this connection, a wait, or stop."""
        r = self.next_job()
        job = r.get("job")
        if job is not None:
            self.active[job["job_id"]] = job
            self.conn_job[conn] = job["job_id"]
        return r

    def next_job(self) -> dict:
        c = self.cfg
        if self.phase == "done":
            return {"stop": True}
        if self.eval_queue:
            return {"job": self.eval_queue.popleft()}
        if self.phase == "train":
            over = (c.train_minutes > 0 and time.time() - self.t0 > 60 * c.train_minutes)
            if self.train_dispatched >= c.train_episodes or over:
                self.phase = "drain"
                log.info("training stops: %d episodes dispatched (%s)", self.train_dispatched,
                         "wall-clock cap" if over else "episode budget")
            else:
                job = self._job("train", c.train_seed_start + self.train_dispatched, index=self.train_dispatched)
                self.train_dispatched += 1
                self.train_inflight += 1
                return {"job": job}
        if self.phase == "drain" and self.train_inflight == 0:
            self.phase = "final"
            self.start_round(self.cfg.final_arms.split(","), actor=None)
            return {"job": self.eval_queue.popleft()} if self.eval_queue else {"job": None, "wait": 2.0}
        return {"job": None, "wait": 2.0}

    # ── messages ──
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
                job = self.active[jid]
                log.warning("connection %d closed during a %s episode (seed %s)", conn, job["mode"], job["seed"])
                self.lose(jid)
        else:
            fut.set_exception(ValueError(f"unknown message type {typ!r}"))

    def lose(self, jid: int):
        """A job whose client vanished: a training episode is dropped (its stored transitions stay), an evaluation job
        goes back to the front of the queue under a new id."""
        job = self.active.pop(jid)
        ep = self.episodes.pop(jid, None)
        if job["mode"] == "train":
            self.train_inflight -= 1
            self.stats["train_lost"] += 1
            self.stats["mc_dropped"] += len(ep.held) if ep is not None else 0  # mc: no return, never stored
        else:
            new = {**job, "job_id": next(self.job_ids)}
            rnd = self.rounds[job["round"]]
            rnd.jobs.pop(jid, None)
            rnd.jobs[new["job_id"]] = new
            self.eval_queue.appendleft(new)

    def episode_for(self, conn: int, jid: int) -> Episode:
        ep = self.episodes.get(jid)
        if ep is None:
            if jid not in self.active:
                raise KeyError(f"unknown episode id {jid}")
            ep = self.episodes[jid] = Episode(job=self.active[jid], conn=conn)
        return ep

    def on_end(self, conn: int, req: dict):
        c = self.cfg
        jid = int(req["ep"])
        if jid not in self.active:
            raise KeyError(f"end of an unknown episode {jid}")
        ep = self.episodes.pop(jid, None) or Episode(job=self.active[jid], conn=conn)  # None: failed before its 1st call
        self.active.pop(jid)
        self.conn_job.pop(conn, None)
        job, err = ep.job, req.get("error")
        if err is None and req.get("steps") and ep.k != math.ceil(int(req["steps"]) / c.replan):
            # one decision per `replan` env steps from step 0: a mismatch means the client executes another length
            self.stats["decision_mismatch"] += 1
            log.warning("seed %s: %d decisions for %s steps at replan %d", job["seed"], ep.k, req["steps"], c.replan)
        if err is None:
            r = float(req["progress"]) - ep.last_progress + (c.success_bonus if req.get("success") else 0.0)
            ep.rewards.append(r)
            if job["mode"] == "train" and ep.pending is not None:
                s, a = ep.pending
                self.store(ep, s, a, r, torch.zeros_like(s), True)
        if job["mode"] == "train":
            if err is None:
                self.end_returns(ep)
            else:  # mc: an episode that broke off has no return; its held transitions are never stored
                self.stats["mc_dropped"] += len(ep.held)
        summ = req.get("summary") or {}
        line = {
            "mode": job["mode"], "arm": job.get("arm"), "round": job.get("round"), "index": job.get("index"),
            "seed": job["seed"], "job_id": jid, "success": bool(req.get("success")) if err is None else False,
            "termination": req.get("termination", "error"), "steps": req.get("steps"), "decisions": ep.k,
            "actor_decisions": ep.actor_decisions, "progress": req.get("progress"), "tp": summ.get("tp"),
            "return": float(sum(ep.rewards)), "rewards": [round(x, 4) for x in ep.rewards],
            "train_done": self.train_done, "updates": self.sac.updates, "transitions": self.transitions,
            "wall_s": round(time.time() - ep.t_start, 2), "t": round(time.time() - self.t0, 1),
            "timing_s": summ.get("timing_s"), "metrics": summ.get("metrics"), "error": err,
        }
        if err is None and summ.get("tp") is not None and abs(float(summ["tp"]) - float(req["progress"])) > 1e-6:
            log.warning("seed %s: progress %.3f != official tp %.3f", job["seed"], req["progress"], summ["tp"])
        self.f_eps.write(json.dumps(line) + "\n")
        self.f_eps.flush()
        if job["mode"] == "train":
            self.train_inflight -= 1
            self.train_done += 1
            self.train_hist.append({k: line[k] for k in ("success", "progress", "return", "actor_decisions")})
            if not self.learning and self.train_done >= c.warmup_episodes:
                self.learning = True
                log.info("warm-up done (%d episodes, %d transitions): learning starts", self.train_done, self.buf.n)
            if self.train_done % c.curve_every == 0:
                self.plot()
            if (self.phase == "train" and self.train_done >= self.next_round_at
                    and self.train_done < c.train_episodes):
                self.next_round_at += c.eval_every
                self.start_round(["actor"], actor=None)
        else:
            self.on_eval_result(job, line)

    def on_eval_result(self, job: dict, line: dict):
        rnd = self.rounds[job["round"]]
        rnd.jobs.pop(line["job_id"], None)
        rnd.results[job["arm"]][job["seed"]] = line
        if rnd.jobs:
            return
        self.summarise_round(rnd)
        if self.phase == "final" and not any(r.jobs for r in self.rounds):
            self.phase = "done"
            self.save_ckpt(None)
            self.plot()
            self.write_status()
            log.info("final round done: stopping")
            self.done.set()

    def summarise_round(self, rnd: Round):
        c = self.cfg
        seeds = list(range(c.eval_seed_start, c.eval_seed_start + c.eval_seeds))
        base_ref = self.rounds[0].results.get("base", {})
        for arm in rnd.arms:
            res = rnd.results[arm]
            succ = [int(res[s]["success"]) for s in seeds if s in res]
            k, n = sum(succ), len(succ)
            row = {"round": rnd.r, "arm": arm, "train_done": rnd.train_done, "n": n, "success": k / max(1, n),
                   "success_ci95": wilson(k, n), "progress": float(np.mean([res[s]["progress"] or 0 for s in res])),
                   "return": float(np.mean([res[s]["return"] for s in res])),
                   "errors": sum(res[s]["error"] is not None for s in res),
                   "per_seed": {str(s): [int(res[s]["success"]), res[s]["progress"]] for s in seeds if s in res},
                   "wall_s": round(time.time() - rnd.t0, 1), "updates": self.sac.updates}
            refs = {"base_r0": base_ref}
            if "base" in rnd.results and rnd.r > 0:
                refs["base_same_round"] = rnd.results["base"]
            for name, ref in refs.items():
                if arm == "base" and ref is res:
                    continue
                common = [s for s in seeds if s in res and s in ref]
                both = sum(res[s]["success"] and ref[s]["success"] for s in common)
                only = sum(res[s]["success"] and not ref[s]["success"] for s in common)
                ronly = sum(ref[s]["success"] and not res[s]["success"] for s in common)
                row[f"vs_{name}"] = {"n": len(common), "both": both, "arm_only": only, "ref_only": ronly,
                                     "neither": len(common) - both - only - ronly,
                                     "diff": (only - ronly) / max(1, len(common)), "mcnemar_p": mcnemar_p(only, ronly)}
            self.f_evals.write(json.dumps(row) + "\n")
            self.f_evals.flush()
            vs = row.get("vs_base_r0", {})
            log.info("EVAL round %d %-5s after %4d train eps: success %.3f (%d/%d) progress %.3f | vs base r0: "
                     "+%s -%s p=%.3g", rnd.r, arm, rnd.train_done, row["success"], k, n, row["progress"],
                     vs.get("arm_only", "-"), vs.get("ref_only", "-"), vs.get("mcnemar_p", float("nan")))
        self.plot()

    # ── policy requests ──
    def act_batch(self, items: list):
        c, cfgd = self.cfg, self.cfg.d
        ok = []
        for conn, req, fut in items:
            try:
                images = req["images"]
                imgs = {cam: as_hwc(images[cam], cam) for cam in self.policy.cameras}
                proprio = np.asarray(req["proprio"], np.float32).reshape(PROPRIO_DIM)
                grippers = np.asarray(req["grippers"], np.float32).reshape(GRIPPER_DIM)
                d = req["dsrl"]
                ep = self.episode_for(conn, int(d["ep"]))
                if int(d["k"]) != ep.k:
                    raise ValueError(f"episode {d['ep']}: decision {d['k']} out of order (expected {ep.k})")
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
        t_frac = torch.tensor([float(x[1]["episode_step"]) / c.max_steps for x in ok])
        obs = make_obs(self.policy, enc, t_frac)
        # the latent of each request (a = w / b in [-1, 1]^d for the actor's space; base / zero arms set w directly)
        a_unit = torch.zeros(B, cfgd, device=self.device)
        noise = torch.zeros(B, c.horizon, ACTION_DIM, device=self.device)
        use_actor, eval_actor = [], collections.defaultdict(list)
        with torch.no_grad():
            for i, (conn, req, fut, _, _, _, ep) in enumerate(ok):
                job = ep.job
                if job["mode"] == "train":
                    if self.learning:
                        use_actor.append(i)
                    else:  # warm-up: N(0, I) clipped to the actor's box (DSRL-SAC's collect_rollouts)
                        a_unit[i] = (torch.randn(cfgd, device=self.device, generator=self.gen)
                                     .clamp(-c.b_w, c.b_w) / c.b_w)
                elif job["arm"] == "actor":  # the round's frozen snapshot, deterministic: w = b * tanh(mean)
                    eval_actor[job["round"]].append(i)
                elif job["arm"] == "base":  # the base policy exactly: unclipped N(0, I) over the full chunk
                    noise[i] = seeded_normal((c.horizon, ACTION_DIM), 7, job["round"], job["seed"], ep.k)
                elif job["arm"] != "zero":
                    raise ValueError(f"unknown arm {job['arm']}")
            if use_actor:
                a_s, _ = self.sac.actor.sample(obs[use_actor], generator=self.gen)
                a_unit[use_actor] = a_s
            for r, idx in eval_actor.items():
                a_unit[idx] = self.rounds[r].actor.mode(obs[idx])
            from_latent = [i for i, x in enumerate(ok) if x[6].job["mode"] == "train" or x[6].job["arm"] == "actor"]
            if from_latent:
                noise[from_latent] = expand_latent(c, c.b_w * a_unit[from_latent])
        actions = self.policy.decode(enc, noise)
        if not np.isfinite(actions).all():
            raise RuntimeError("the flow returned non-finite actions")
        if actions.shape[1] != c.horizon:
            raise RuntimeError(f"the flow returned chunks of {actions.shape[1]} steps, the checkpoint says {c.horizon}")
        env = [to_env(a) for a in actions]
        dt = time.monotonic() - t_a
        for i, (conn, req, fut, _, _, _, ep) in enumerate(ok):
            fut.set_result({"actions_model": actions[i], "actions_env": np.asarray(env[i], np.float32), "values": {},
                            "infer_ms": dt * 1000.0, "batch": B})
        # bookkeeping after replying: reward of the previous decision, its transition, the new pending decision
        for i, (conn, req, fut, _, _, _, ep) in enumerate(ok):
            prog = float(req["dsrl"]["progress"])
            if ep.k > 0:
                r = prog - ep.last_progress
                ep.rewards.append(r)
                if ep.job["mode"] == "train" and ep.pending is not None:
                    s, a = ep.pending
                    self.store(ep, s, a, r, obs[i], False)
            ep.last_progress = prog
            ep.k += 1
            if ep.job["mode"] == "train":
                ep.pending = (obs[i].clone(), a_unit[i].clone())
                ep.actor_decisions += int(i in use_actor)
        self.stats["batches"] += 1
        self.stats["decisions"] += B
        self.stats["infer_s"] += dt

    def store(self, ep: Episode, s, a, r: float, s2, done: bool):
        """A training transition: into the buffer at once (td: v1 / v3, unchanged), or held until its episode ends (mc:
        the target, the episode's return-to-go, is known only then)."""
        if self.cfg.critic_target == "mc":
            ep.held.append((s, a, r, s2.clone(), done))
            return
        ep.stored.append((self.buf.add(s, a, r, s2, done), r))
        self.new_transition()

    def end_returns(self, ep: Episode):
        """A training episode has ended: g_t = sum_k gamma^k r_{t+k} of its transitions. mc: they enter the buffer now,
        with g (their gradient steps are owed from now); td: g is filled in for the calibration diagnostic only."""
        c = self.cfg
        if c.critic_target == "mc":
            for (s, a, r, s2, done), g in zip(ep.held, returns_to_go([x[2] for x in ep.held], c.gamma)):
                self.buf.add(s, a, r, s2, done, g=g)
                self.new_transition()
            ep.held = []
        elif ep.stored:
            self.buf.set_g([pos for pos, _ in ep.stored], returns_to_go([r for _, r in ep.stored], c.gamma))

    def new_transition(self):
        self.transitions += 1
        if self.learning:
            self.owed += self.cfg.utd

    def train_owed(self):
        c = self.cfg
        n = int(self.owed)
        if n <= 0 or self.buf.n < c.batch:
            return
        t = time.monotonic()
        for _ in range(n):
            self.sac.update(self.buf.sample(c.batch, generator=self.gen))
            if self.sac.updates % c.log_every == 0:
                st = self.sac.pop_stats(self.sac.updates - self.last_log_updates)
                self.last_log_updates = self.sac.updates
                st.update(updates=self.sac.updates, transitions=self.transitions, buffer=self.buf.n,
                          train_done=self.train_done, t=round(time.time() - self.t0, 1))
                self.learner_hist.append(st)
                self.f_learn.write(json.dumps(st) + "\n")
                self.f_learn.flush()
        self.owed -= n
        self.stats["update_s"] += time.monotonic() - t

    # ── outputs ──
    def save_ckpt(self, rnd: Round | None):
        meta = {"cfg": dataclasses.asdict(self.cfg), "obs_dim": self.cfg.obs_dim, "train_done": self.train_done,
                "transitions": self.transitions, "updates": self.sac.updates, "utc": time.strftime("%FT%TZ", time.gmtime())}
        saves = [("learner.pt", {**meta, "sac": self.sac.state_dict()})]
        if rnd is not None and rnd.actor is not None:
            saves.append((f"actor_r{rnd.r:02d}.pt", {**meta, "round": rnd.r, "actor": rnd.actor.state_dict()}))
        for name, obj in saves:  # write then rename: the uploader never sees half a file
            tmp = self.out / "ckpt" / (name + ".part")
            torch.save(obj, tmp)
            tmp.replace(self.out / "ckpt" / name)

    def write_status(self):
        el = time.time() - self.t0
        recent = self.train_hist[-100:]
        st = {"phase": self.phase, "t": round(el), "train_dispatched": self.train_dispatched,
              "train_done": self.train_done, "train_inflight": self.train_inflight, "learning": self.learning,
              "transitions": self.transitions, "buffer": self.buf.n, "updates": self.sac.updates,
              "rounds": len(self.rounds), "eval_queue": len(self.eval_queue),
              "train_success_last100": float(np.mean([h["success"] for h in recent])) if recent else None,
              "train_eps_per_h": 3600 * self.train_done / max(1.0, el),
              "decisions_per_s": self.stats["decisions"] / max(1.0, el),
              "mean_batch": self.stats["decisions"] / max(1, self.stats["batches"]),
              "infer_ms_per_batch": 1000 * self.stats["infer_s"] / max(1, self.stats["batches"]),
              "update_ms": 1000 * self.stats["update_s"] / max(1, self.sac.updates),
              "infer_share": self.stats["infer_s"] / max(1.0, el), "update_share": self.stats["update_s"] / max(1.0, el),
              "train_lost": self.stats["train_lost"], "decision_mismatch": self.stats["decision_mismatch"],
              "mc_dropped": self.stats["mc_dropped"],
              "utc": time.strftime("%FT%TZ", time.gmtime())}
        if self.learner_hist:  # the last learner.jsonl line's headline numbers (critic level, clipping, budget)
            st["learner_last"] = {k: round(v, 5) for k, v in self.learner_hist[-1].items() if k in (
                "updates", "q", "q_std", "q_pi", "q_pi_std", "q_target_raw", "y_hi", "y_lo", "alpha", "w_det_rms",
                "lam", "q_data", "g_data", "q_bias", "g_known")}
        (self.out / "status.json").write_text(json.dumps(st, indent=1))
        return st

    def plot(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return
        try:
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
            ax = axes[0]
            h = self.train_hist
            if h:
                x = np.arange(1, len(h) + 1)
                w = min(100, len(h))
                kern = np.ones(w) / w
                for key, col in (("success", "C0"), ("progress", "C1")):
                    v = np.asarray([float(e[key] or 0) for e in h])
                    ax.plot(x[w - 1:], np.convolve(v, kern, "valid"), col, label=f"train {key} (mean of {w})")
            ax.axvline(self.cfg.warmup_episodes, color="grey", ls=":", lw=1, label="warm-up end")
            seeds = range(self.cfg.eval_seed_start, self.cfg.eval_seed_start + self.cfg.eval_seeds)
            for rnd in self.rounds:
                for arm, res in rnd.results.items():
                    if len(res) < len(seeds):
                        continue
                    k = sum(int(res[s]["success"]) for s in seeds)
                    lo, hi = wilson(k, len(seeds))
                    p = k / len(seeds)
                    style = {"actor": ("C3", "o"), "base": ("k", "s"), "zero": ("C2", "^")}[arm]
                    ax.errorbar([rnd.train_done], [p], yerr=[[p - lo], [hi - p]], color=style[0], marker=style[1],
                                capsize=3, ls="none", label=f"eval {arm}" if rnd.r <= 1 or arm == "actor" else None)
            hd, lb = ax.get_legend_handles_labels()
            uniq = dict(zip(lb, hd))
            ax.legend(uniq.values(), uniq.keys(), fontsize=8, loc="lower right")
            ax.set_xlabel("training episodes")
            ax.set_ylabel("success / progress")
            ax.set_ylim(0, 1.02)
            ax.set_title(f"DSRL {self.cfg.task}: eval on {len(seeds)} seeds (95% Wilson)")
            ax = axes[1]
            if self.learner_hist:
                u = [s["updates"] for s in self.learner_hist]
                keys = ["alpha", "entropy_per_dim", "q", "g_data", "critic_loss", "w_det_rms"]
                keys += ["lam"] if self.cfg.shift_rms > 0 else []
                keys += ["q_std"] if self.cfg.n_critics > 2 else []
                for key in keys:
                    ax.plot(u, [s[key] for s in self.learner_hist], label=key)
                if self.cfg.q_clip:
                    ax.axhline(self.cfg.r_max, color="grey", ls="--", lw=1, label="r_max (q clip)")
                ax.set_yscale("symlog", linthresh=1e-4)  # alpha starts at 1/420
                ax.legend(fontsize=8)
            ax.set_xlabel("gradient steps")
            ax.set_title("SAC")
            fig.tight_layout()
            tmp = self.out / "curve.png.part"
            fig.savefig(tmp, dpi=110, format="png")
            plt.close(fig)
            tmp.replace(self.out / "curve.png")
        except Exception:  # noqa: BLE001 - a plot never stops training
            log.exception("plot failed")

    # ── loop ──
    def run(self):
        """Until the process exits (after done, every job request is answered with stop)."""
        while True:
            if self.stop_requested and not self.done.is_set():
                log.warning("stop requested (signal): saving the learner and stopping")
                self.phase = "done"
                self.save_ckpt(None)
                self.plot()
                self.write_status()
                self.done.set()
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
            if not self.done.is_set():
                self.train_owed()
            if time.time() - self.last_status > 60:
                self.last_status = time.time()
                st = self.write_status()
                log.info("status %s", json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                  for k, v in st.items()}))


# ── server ───────────────────────────────────────────────────────────────────
async def serve(learner: Learner, metadata: dict, host: str, port: int, mp):
    import websockets.asyncio.server as ws_server

    packer = mp.Packer()
    conns = itertools.count()
    live = set()

    async def handler(ws):
        conn = next(conns)
        live.add(conn)
        try:
            async for msg in ws:
                req = mp.unpackb(msg)
                if req.get("type") == "ping":
                    await ws.send(packer.pack({"ok": True, "metadata": metadata}))
                    continue
                fut: Future = Future()
                learner.q.put((conn, req, fut))
                try:
                    resp = await asyncio.wrap_future(fut)
                except Exception as e:  # noqa: BLE001
                    resp = {"error": repr(e)}
                await ws.send(packer.pack(resp))
        except Exception as e:  # noqa: BLE001 - a dropped client
            log.warning("connection %d: %r", conn, e)
        finally:
            live.discard(conn)
            learner.q.put((conn, {"type": "_disconnect"}, None))

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, lambda: setattr(learner, "stop_requested", True))
    async with ws_server.serve(handler, host, port, compression=None, max_size=None, ping_interval=None):
        log.info("DSRL server on %s:%d", host, port)
        while not learner.done.is_set():
            await asyncio.sleep(1.0)
        t = time.time()
        while live and time.time() - t < 60:  # let the clients take their "stop" and hang up
            await asyncio.sleep(1.0)
    log.info("server done")


def load(a):
    from vla.policy import VLAPolicy

    if a.device.startswith("cuda") and os.environ.get("ROBORL_ON_ANYSCALE") != "1":
        # the home PC's GPU drives the display: smoke tests only, capped (as vla/serve.py)
        torch.cuda.set_per_process_memory_fraction(0.25, torch.device(a.device).index or 0)
        log.warning("not on Anyscale: GPU memory capped at 25%")
    t = time.monotonic()
    policy = VLAPolicy.load(a.ckpt, device=a.device)
    for p in policy.model.parameters():
        p.requires_grad_(False)
    log.info("loaded %s in %.1f s", a.ckpt, time.monotonic() - t)
    return policy


def selftest(a, cfg: Cfg):
    """Checks without the simulator: encode + decode == predict for the same noise; SAC updates run and are finite;
    a checkpoint round-trips; the curve draws."""
    import tempfile

    policy = load(a)
    check_horizon(policy, cfg)
    rng = np.random.default_rng(0)
    B = 2
    imgs = {c: rng.integers(0, 255, (B, 256, 256, 3), dtype=np.uint8) for c in policy.cameras}
    prop, grip = rng.normal(size=(B, 36)).astype(np.float32), rng.uniform(size=(B, 2)).astype(np.float32)
    task = np.full(B, TASK_TO_ID[cfg.task])
    ref = policy.predict(imgs, prop, grip, task, generator=torch.Generator(device=a.device).manual_seed(5))
    enc = policy.encode(imgs, prop, grip, task)
    noise = torch.randn(B, cfg.horizon, ACTION_DIM, device=a.device,
                        generator=torch.Generator(device=a.device).manual_seed(5))
    got = policy.decode(enc, noise)
    err = float(np.abs(ref - got).max())
    print(f"selftest: chunk length {cfg.horizon} (checkpoint), replan {cfg.replan}; encode+decode vs predict, same "
          f"noise: max |diff| {err:.2e}")
    assert got.shape == (B, cfg.horizon, ACTION_DIM), got.shape
    assert err < 1e-5, err
    other = policy.decode(enc, torch.zeros_like(noise))
    print(f"selftest: zero noise vs N(0, I) noise: mean |diff| {float(np.abs(other - got).mean()):.3f} (should be > 0)")
    obs = make_obs(policy, enc, torch.tensor([0.0, 0.5]))
    assert obs.shape == (B, cfg.obs_dim) and torch.isfinite(obs).all(), obs.shape
    ni = N_CAMS * cfg.vlm_width
    print(f"selftest: obs {tuple(obs.shape)}, image part mean {obs[:, :ni].mean():.3f} std {obs[:, :ni].std():.3f}")
    with tempfile.TemporaryDirectory() as td:
        small = dataclasses.replace(cfg, buffer=512, batch=32, hidden=64, warmup_episodes=0, log_every=2)
        L = Learner(small, policy, a.device, Path(td), max_batch=8)
        for i in range(64):
            L.buf.add(obs[i % B] + 0.01 * i, torch.rand(small.d) * 2 - 1, float(i % 3 == 0), obs[(i + 1) % B], i % 7 == 0,
                      g=float(i % 3 == 0))
        L.learning = True
        L.owed = 6
        t = time.monotonic()
        L.train_owed()
        print(f"selftest: 6 SAC updates in {time.monotonic() - t:.2f} s; stats {L.learner_hist[-1]}")
        assert all(math.isfinite(v) for v in L.learner_hist[-1].values())
        a_det = L.sac.actor.mode(obs)
        assert a_det.shape == (B, small.d) and a_det.abs().max() <= 1
        w = expand_latent(small, small.b_w * a_det)
        assert w.shape == (B, small.horizon, ACTION_DIM)
        L.start_round(["actor"], actor=None)
        sd = torch.load(Path(td) / "ckpt" / "learner.pt", map_location="cpu", weights_only=False)
        L2 = SAC(small, a.device)
        L2.load_state_dict(sd["sac"])
        assert torch.equal(L2.actor.mode(obs), L.sac.actor.mode(obs))
        if L.sac.log_lam is not None:
            assert torch.equal(L2.log_lam, L.sac.log_lam)
        L.train_hist = [{"success": i % 2, "progress": 0.5, "return": 1.0, "actor_decisions": 0} for i in range(120)]
        L.plot()
        print(f"selftest: checkpoint round-trip ok; curve.png {'written' if (Path(td) / 'curve.png').exists() else 'skipped (no matplotlib)'}")
    print(f"selftest: McNemar p(3, 10) = {mcnemar_p(3, 10):.4f} (exact: 0.0923)")
    assert abs(mcnemar_p(3, 10) - 0.0923) < 1e-3
    selftest_v3(a.device)
    selftest_v4(a, cfg, policy, {c: v[0] for c, v in imgs.items()}, prop[0], grip[0])
    print("selftest OK")


def selftest_v4(a, cfg: Cfg, policy, img: dict, prop, grip):
    """v4: the Monte-Carlo target and its buffering, end to end through act_batch / on_end with the real policy; the
    calibration statistics."""
    import tempfile

    device, gamma = a.device, cfg.gamma
    # (1) the return-to-go of a toy episode, by hand
    rw = [0.25, 0.0, 0.5, 0.25 + 7 / 3]
    hand = [sum(gamma ** k * rw[t + k] for k in range(len(rw) - t)) for t in range(len(rw))]
    assert np.allclose(returns_to_go(rw, gamma), hand, rtol=0, atol=1e-12)
    # (2) the target: y = g exactly (no actor, no entropy, no bootstrap); a mix; q_clip a no-op on g
    torch.manual_seed(0)
    v4 = Cfg(hidden=32, batch=6, n_critics=10, target_subset=2, actor_pessimism=1.0, shift_rms=0.5,
             critic_target="mc", horizon=cfg.horizon, vlm_width=cfg.vlm_width)
    s2 = torch.randn(6, v4.obs_dim, device=device)
    r = torch.tensor(rw + [0.0, 1.0], device=device)
    done, g = (torch.arange(6, device=device) % 2).float(), torch.tensor(hand + [0.0, 3.0], device=device)
    sac = SAC(v4, device)
    alpha = sac.log_alpha.detach().exp()
    rng = torch.get_rng_state()
    y, _ = sac.td_target(r, s2, done, alpha, g)
    assert torch.equal(y, g) and torch.equal(torch.get_rng_state(), rng)  # nothing sampled: no actor in the target
    yc, _ = SAC(dataclasses.replace(v4, q_clip=True), device).td_target(r, s2, done, alpha, g)
    assert torch.equal(yc, g)  # g is in [0, r_max] by construction
    mix = SAC(dataclasses.replace(v4, mc_mix=0.25), device)
    td_only = SAC(dataclasses.replace(v4, critic_target="td"), device)
    td_only.load_state_dict(mix.state_dict())
    g_state, rng = mix.subset_gen.get_state(), torch.get_rng_state()
    ym, _ = mix.td_target(r, s2, done, alpha, g)
    td_only.subset_gen.set_state(g_state)
    torch.set_rng_state(rng)
    yt, _ = td_only.td_target(r, s2, done, alpha, g)
    assert torch.allclose(ym, 0.25 * g + 0.75 * yt, atol=1e-6)
    print(f"selftest v4: return-to-go of a toy episode = the hand sum ({', '.join(f'{x:.4f}' for x in hand)}); "
          f"mc target = g exactly (no sampling); mc-mix 0.25 = 0.25 g + 0.75 TD; q_clip leaves g unchanged")
    # (3) calibration: the critics' Q against g on the transitions whose g is known; NaN when none is
    s, act = torch.randn(6, v4.obs_dim, device=device), torch.rand(6, v4.d, device=device) * 2 - 1
    gh = g.clone()
    gh[::2] = math.nan
    known = torch.isfinite(gh)
    sac.update((s, act, r, s2, done, g))  # an mc step: every stored transition has its g
    st_mc = sac.pop_stats(1)
    assert st_mc["g_known"] == 1 and all(math.isfinite(v) for v in st_mc.values()), st_mc
    td_s = SAC(dataclasses.replace(v4, critic_target="td"), device)
    with torch.no_grad():
        q0 = td_s.critic(s, act).mean(0)
    td_s.update((s, act, r, s2, done, gh))
    st = td_s.pop_stats(1)
    assert abs(st["q_data"] - float(q0[known].mean())) < 1e-5 and abs(st["g_data"] - float(gh[known].mean())) < 1e-6
    assert abs(st["q_bias"] - (st["q_data"] - st["g_data"])) < 1e-9 and abs(st["g_known"] - 0.5) < 1e-9
    td_s.update((s, act, r, s2, done, torch.full_like(g, math.nan)))
    st0 = td_s.pop_stats(1)
    assert math.isnan(st0["q_data"]) and math.isnan(st0["q_bias"]) and st0["g_known"] == 0
    print(f"selftest v4: calibration on the 3 of 6 sampled transitions with a known return: q_data {st['q_data']:.4f} "
          f"g_data {st['g_data']:.4f} q_bias {st['q_bias']:+.4f}; none known -> NaN")
    # (4) end to end: one training episode of 4 decisions through act_batch and its end message, td vs mc
    prog = [0.0, 0.25, 0.25, 0.75]  # stage progress the client reports at decisions 0..3; it ends at 1.0, success
    rewards = [0.25, 0.0, 0.5, 0.25 + cfg.success_bonus]
    want_g = returns_to_go(rewards, gamma)
    bufs = {}
    for mode in ("td", "mc"):
        c = dataclasses.replace(cfg, critic_target=mode, mc_mix=1.0, hidden=32, batch=4, buffer=64, warmup_episodes=5,
                                log_every=1000)
        with tempfile.TemporaryDirectory() as td:
            L = Learner(c, policy, device, Path(td), max_batch=8)
            L.plot = lambda: None
            job = L.dispatch(0)["job"]
            while job["mode"] != "train":  # skip round 0's evaluation jobs
                L.eval_queue.clear()
                L.rounds[0].jobs.clear()
                L.active.pop(job["job_id"])
                job = L.dispatch(0)["job"]
            n_seen = []
            for k, pr in enumerate(prog):
                fut = Future()
                L.act_batch([(0, {"images": img, "proprio": prop, "grippers": grip, "episode_step": c.replan * k,
                                  "dsrl": {"ep": job["job_id"], "k": k, "progress": pr}}, fut)])
                assert fut.result()["actions_env"].shape == (c.horizon, ACTION_DIM)
                n_seen.append(L.buf.n)
            fut = Future()
            L.handle_control(0, {"type": "dsrl_end", "ep": job["job_id"], "progress": 1.0, "success": True,
                                 "termination": "success", "steps": 3 * c.replan + min(2, c.replan), "error": None,
                                 "summary": {"tp": 1.0}}, fut)
            assert L.buf.n == 4 and L.transitions == 4 and L.stats["decision_mismatch"] == 0
            if mode == "td":  # stored as they happen (the k-th request stores decision k-1's transition)
                assert n_seen == [0, 1, 2, 3], n_seen
            else:  # held until the episode's end
                assert n_seen == [0, 0, 0, 0], n_seen
            assert np.allclose(L.buf.r[:4].cpu().numpy(), rewards, atol=1e-6)
            assert np.allclose(L.buf.g[:4].cpu().numpy(), want_g, atol=1e-5), L.buf.g[:4]
            assert L.buf.done[:4].tolist() == [0.0, 0.0, 0.0, 1.0]
            assert torch.equal(L.buf.s2[:3], L.buf.s[1:4]) and not L.buf.s2[3].any()
            bufs[mode] = {k: getattr(L.buf, k)[:4].clone() for k in ("s", "a", "r", "s2", "done", "g")}
            print(f"selftest v4 ({mode}): buffer size after each of 4 decisions {n_seen}, 4 after the end message; "
                  f"rewards {[round(x, 4) for x in rewards]}; g {[round(x, 4) for x in L.buf.g[:4].tolist()]}")
    assert all(torch.equal(bufs["td"][k], bufs["mc"][k]) for k in bufs["td"])  # the same transitions, stored later
    print("selftest v4: td and mc store identical transitions (s, a, r, s2, done, g); mc only at the episode's end")


def selftest_v3(device):
    """v3's mechanisms and the chunk length on synthetic data (no policy): the ensemble and REDQ's subset, the clipped
    target, the pessimistic actor objective, the budget's multiplier, latent sizes for other H."""
    torch.manual_seed(0)
    v3 = Cfg(hidden=32, batch=64, n_critics=10, target_subset=2, actor_pessimism=1.0, q_clip=True, shift_rms=0.5)
    B, d = v3.batch, v3.d
    s, s2 = torch.randn(B, v3.obs_dim, device=device), torch.randn(B, v3.obs_dim, device=device)
    act = torch.rand(B, d, device=device) * 2 - 1
    # (1) ensemble: one batched network of 10 independent members; a subset runs exactly those members
    sac = SAC(v3, device)
    q_all = sac.critic(s, act)
    sub = torch.tensor([7, 2], device=device)
    q_sub = sac.critic(s, act, sub)
    assert q_all.shape == (10, B) and q_sub.shape == (2, B), (q_all.shape, q_sub.shape)
    assert torch.allclose(q_sub, q_all[sub], atol=1e-5), (q_sub - q_all[sub]).abs().max()
    assert float(q_all.detach().std(0).mean()) > 1e-3  # independently initialised members disagree
    picks = [tuple(sorted(sac.target_subset().tolist())) for _ in range(500)]
    assert all(len(set(p)) == 2 for p in picks) and set(itertools.chain(*picks)) == set(range(10))
    print(f"selftest v3: critics {tuple(q_all.shape)}, subset {tuple(q_sub.shape)} = those members exactly; "
          f"500 REDQ draws: {len(set(picks))} of 45 distinct pairs, all 10 members used")
    # (2) the TD target: min over the drawn pair of target critics, then clipped to [0, r_max]
    r = torch.tensor([10.0, -10.0, 0.3], device=device).repeat_interleave(B // 3 + 1)[:B]  # above, below, inside
    done = (torch.arange(B, device=device) % 3 == 0).float()
    alpha = sac.log_alpha.detach().exp()
    cuda = str(device).startswith("cuda")
    g_state, rng = sac.subset_gen.get_state(), torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(device) if cuda else None
    y, y_raw = sac.td_target(r, s2, done, alpha)
    sac.subset_gen.set_state(g_state)  # replay the same draws by hand
    torch.set_rng_state(rng)
    if cuda:
        torch.cuda.set_rng_state(rng_cuda, device)
    with torch.no_grad():
        a2, logp2 = sac.actor.sample(s2)
        pair = sac.target_subset()
        want = r + (1 - done) * v3.gamma * (sac.critic_t(s2, a2)[pair].min(0).values - alpha * logp2)
    assert torch.allclose(y_raw, want, atol=1e-5), (y_raw - want).abs().max()
    assert float(y.min()) >= 0 and float(y.max()) <= v3.r_max and (y_raw > v3.r_max).any() and (y_raw < 0).any()
    inside = (y_raw >= 0) & (y_raw <= v3.r_max)
    assert torch.equal(y[inside], y_raw[inside])
    y1, _ = SAC(dataclasses.replace(v3, q_clip=False), device).td_target(r, s2, done, alpha)
    assert float(y1.max()) > v3.r_max  # off: no clipping (v1)
    print(f"selftest v3: TD target = min of target critics {pair.tolist()}; clipped to [0, {v3.r_max:.3f}] "
          f"(raw {float(y_raw.min()):.2f} .. {float(y_raw.max()):.2f}; {float((~inside).float().mean()):.0%} clipped)")
    # (3) the actor's objective: mean - k std over the members (k = 1), the min when k < 0 (v1)
    qa = torch.tensor([[1.0, 0.0, 2.0, 3.0], [1.0, 2.0, 2.0, 1.0], [1.0, 1.0, 2.0, 2.0]])
    want = torch.tensor([1.0, 0.0, 2.0, 1.0])  # means 1, 1, 2, 2; unbiased stds 0, 1, 0, 1
    assert torch.allclose(sac.actor_q(qa), want), sac.actor_q(qa)
    assert torch.equal(SAC(dataclasses.replace(v3, actor_pessimism=-1.0), device).actor_q(qa), qa.min(0).values)
    assert torch.allclose(SAC(dataclasses.replace(v3, actor_pessimism=2.0), device).actor_q(qa),
                          torch.tensor([1.0, -1.0, 2.0, 0.0]))
    print("selftest v3: actor objective = ensemble mean - 1 std (same mean, more disagreement -> lower); "
          "min when pessimism < 0")
    # (4) the budget's multiplier: up while violated, down while slack; and the actor feels it
    buf = Replay(512, v3.obs_dim, d, device)
    for i in range(256):
        buf.add(torch.randn(v3.obs_dim), torch.rand(d) * 2 - 1, float(i % 4 == 0), torch.randn(v3.obs_dim), i % 9 == 0)
    gen = torch.Generator(device=device).manual_seed(3)
    for rho, way in ((0.05, "violated"), (1.45, "slack")):
        torch.manual_seed(0)
        sl = SAC(dataclasses.replace(v3, shift_rms=rho), device)
        rms0 = float((v3.b_w * torch.tanh(sl.actor(s)[0])).pow(2).mean().sqrt())
        lam = [float(sl.log_lam.exp())]
        for _ in range(40):
            sl.update(buf.sample(v3.batch, generator=gen))
            lam.append(float(sl.log_lam.exp()))
        st = sl.pop_stats(40)
        rms1 = float((v3.b_w * torch.tanh(sl.actor(s)[0])).pow(2).mean().sqrt())
        steps = np.diff(lam)
        print(f"selftest v3: budget rho {rho} ({way}; w_det RMS {rms0:.3f} -> {rms1:.3f}): lambda "
              f"{lam[0]:.4f} -> {lam[-1]:.4f} over 40 updates; y_hi {st['y_hi']:.2f} w_over {st['w_over']:.2f}")
        if way == "violated":
            assert (steps > 0).all() and st["w_over"] == 1.0, (lam, st)
        else:
            assert (steps < 0).all() and st["w_over"] == 0.0, (lam, st)
            assert rms1 < rho
    fl = SAC(dataclasses.replace(v3, shift_rms=1.45, shift_lambda0=0.0101, shift_lambda_min=0.01), device)
    for _ in range(40):
        fl.update(buf.sample(v3.batch, generator=gen))
    assert abs(float(fl.log_lam.exp()) - 0.01) < 1e-6, float(fl.log_lam.exp())
    print(f"selftest v3: slack budget from lambda 0.0101 stops at the floor: {float(fl.log_lam.exp()):.4f}")
    off = SAC(Cfg(hidden=32), device)
    assert off.log_lam is None and off.pop_stats(0) == {}
    # (5) other chunk lengths (E5): the latent, the noise shape and the decision count follow H and replan
    for H, rp in ((30, 8), (10, 5), (5, 2), (1, 1)):
        c = Cfg(horizon=H, replan=rp)
        w = expand_latent(c, torch.zeros(2, c.d))
        assert c.d == 14 * H and w.shape == (2, H, ACTION_DIM)
        assert expand_latent(dataclasses.replace(c, latent="repeat"), torch.zeros(2, ACTION_DIM)).shape == (2, H, 14)
        print(f"selftest: H {H:2d}, replan {rp}: latent {c.d} dims, <= {c.max_decisions} decisions per episode")
    assert Cfg().max_decisions == 25 and Cfg().d == 420


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="BC checkpoint dir (config.json + expert.pt) for VLAPolicy.load")
    p.add_argument("--out", default="", help="output dir (logs, curves, checkpoints)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--roboeval-solution", default=None, help="RoboEvalSolution checkout (for openpi_client)")
    p.add_argument("--selftest", action="store_true")
    flags = [f for f in dataclasses.fields(Cfg) if f.name not in NOT_FLAGS]
    for f in flags:
        if isinstance(f.default, bool):  # --q-clip / --no-q-clip
            p.add_argument("--" + f.name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=f.default,
                           help=f"Cfg.{f.name} (default {f.default})")
        else:
            p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default,
                           help=f"Cfg.{f.name} (default {f.default})")
    a = p.parse_args()
    cfg = Cfg(**{f.name: getattr(a, f.name) for f in flags}, horizon=ckpt_horizon(a.ckpt),
              vlm_width=ckpt_vlm_width(a.ckpt))
    if cfg.latent not in ("full", "repeat"):
        p.error("--latent: full or repeat")
    if not 1 <= cfg.replan <= cfg.horizon:
        p.error(f"--replan {cfg.replan}: must be in [1, the checkpoint's chunk length {cfg.horizon}]")
    if cfg.n_critics < 2 or not 0 <= cfg.target_subset <= cfg.n_critics:
        p.error("--n-critics >= 2 and 0 <= --target-subset <= --n-critics")
    if not (0 <= cfg.shift_rms < cfg.b_w and 0 <= cfg.shift_lambda_min <= cfg.shift_lambda0 and cfg.shift_lambda0 > 0):
        p.error("--shift-rms in [0, b_w) (|w| < b_w always), 0 <= --shift-lambda-min <= --shift-lambda0, "
                "--shift-lambda0 > 0")
    if cfg.critic_target not in ("td", "mc") or not 0 <= cfg.mc_mix <= 1:
        p.error("--critic-target td or mc; --mc-mix in [0, 1]")
    if cfg.critic_target == "td" and cfg.mc_mix != 1.0:
        p.error("--mc-mix mixes the TD target into the Monte-Carlo one: it needs --critic-target mc")
    train_seeds = range(cfg.train_seed_start, cfg.train_seed_start + cfg.train_episodes)
    eval_seeds = range(cfg.eval_seed_start, cfg.eval_seed_start + cfg.eval_seeds)
    if set(train_seeds) & set(eval_seeds) or set(train_seeds) & set(range(1000, 1050)):
        p.error("training seeds overlap the evaluation seeds or the official seeds")
    if a.selftest:
        selftest(a, cfg)
        return
    if not a.out:
        p.error("--out is required")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mp = import_msgpack_numpy(a.roboeval_solution)
    policy = load(a)
    check_horizon(policy, cfg)
    meta = {"server": "roborl/vla/dsrl.py", "config": "dsrl", "action_horizon": cfg.horizon, "replan": cfg.replan,
            "action_repr": "cumulative", "cameras": list(policy.cameras), "checkpoint": str(Path(a.ckpt).resolve()),
            "policy_id": str(Path(a.ckpt).resolve()), "policy": json.loads(json.dumps(policy.metadata(), default=str)),
            "ignored_request_fields": ["inpaint", "overrides"], "per_request_overrides": [], "max_candidates": 1,
            "defaults": {}}
    log.info("chunk length %d (checkpoint), %d executed per decision, <= %d decisions per episode, latent %d dims; "
             "critic target %s; v3: q_clip %s (r_max %.3f), %d critics, target subset %s, actor %s, noise budget %s, "
             "utd %g", cfg.horizon, cfg.replan, cfg.max_decisions, cfg.d,
             {0.0: "td (bootstrapped)", 1.0: "mc (episode return-to-go, stored at the episode's end)"}.get(
                 cfg.beta, f"{cfg.beta:g} mc + {1 - cfg.beta:g} td"), cfg.q_clip, cfg.r_max, cfg.n_critics,
             cfg.target_subset or "all", "min" if cfg.actor_pessimism < 0 else f"mean - {cfg.actor_pessimism:g} std",
             f"rms <= {cfg.shift_rms:g}" if cfg.shift_rms > 0 else "off", cfg.utd)
    (out / "config.json").write_text(json.dumps({"cfg": dataclasses.asdict(cfg), "latent_dim": cfg.d,
                                                 "obs_dim": cfg.obs_dim, "max_decisions": cfg.max_decisions,
                                                 "r_max": cfg.r_max, "device": a.device, "max_batch": a.max_batch,
                                                 "server": meta, "commit": os.environ.get("GIT_COMMIT"),
                                                 "argv": sys.argv}, indent=1))
    learner = Learner(cfg, policy, a.device, out, a.max_batch)
    th = threading.Thread(target=learner.run, daemon=True, name="learner")
    th.start()
    asyncio.run(serve(learner, meta, a.host, a.port, mp))  # returns once the final round is done (or a signal)
    st = learner.write_status()  # the learner thread (a daemon) has saved everything before signalling done
    log.info("final status %s", json.dumps(st))


if __name__ == "__main__":
    main()
