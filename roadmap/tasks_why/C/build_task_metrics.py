#!/usr/bin/env python3
"""Per-task metric table for "why do tasks differ under RL?" (tasks_why, part C). CPU only, read-only on every input.

    python3 -I build_task_metrics.py            # writes task_metrics.csv, task_metric_tests.csv, task_model_detail.csv,
                                                # null_calibration.csv and fig_task_metrics.png to OUT
                                                # (~/data/learnrl/reports/roadmap/tasks_why/C)

Rows: the 8 RoboEval task families (eval layout = PositionAndOrientation). Columns, in four groups:
  task   facts read from the task code (RoboEval/roboeval/envs/*.py, challenge/spec.py); hard-coded below with the
         file:line they come from (no simulator was run)
  data   the public demo set: counts (e2e/data_by_*.csv, RoboEval/docs/scaled_dataset.md), the replay of every
         eval-layout demo under the challenge rules (RoboEval/roboeval/challenge/human_reference_episodes.json),
         and statistics computed here from the cached demo action chunks (e2e/cache_actions, e2e/cache_small,
         e2e/reward) and E1's 4,096 demo frames with robot state (followups/e1/frames/frames.npz)
  model  BC and probe results of the five RL-tested checkpoints (tasks_rl.csv, results/eval/*/episodes.jsonl,
         roadmap/i1/modes/*.json) and BC learning speed along the 12M run (results/eval, 6 snapshots)
  outcome DSRL rl_max per task x model (tasks_rl.csv): mean over the 5 models, and the OLS slope of rl_max against
         log2(BC samples) with samples 2, 2.4, 6, 6, 12 M (points per doubling); budget-matched variant for LiftTray
Tests (n = 8 tasks, exploratory): Spearman of every predictor with the slope and with the mean level, exact
permutation p over all 8! orderings, leave-one-task-out range, AUC of FALLING vs the other 4 tasks, and a null
calibration: how many predictors reach |rho| >= 0.7 when the outcome is shuffled over tasks (all 40,320 orders).
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HOME = Path.home()
OUT = HOME / "data/learnrl/reports/roadmap/tasks_why/C"
RE_ROOT = HOME / "code/learnrl/RoboEvalSolution/RoboEval"
ROBORL = HOME / "code/learnrl/roborl"
E2E = HOME / "data/learnrl/reports/e2e"
VOCAB = HOME / "data/learnrl/reports/roadmap/vocab"
I1 = HOME / "data/learnrl/reports/roadmap/i1"
EVAL = ROBORL / "results/eval"
DSRL = HOME / "data/learnrl/dsrl"
E1_FRAMES = HOME / "data/learnrl/reports/followups/e1/frames/frames.npz"

sys.path.insert(0, str(ROBORL / "roadmap/vocab"))
import grid  # noqa: E402  (E1's 53-move reference grid: the same binning as the E1.1 analysis)

TASKS = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve")  # = analyze.TASKS; frames.npz `task` indexes this
SHORT = {"LiftPot": "LiftPot", "LiftTray": "LiftTray", "StackTwoBlocks": "StackTwoBlocks",
         "StackSingleBookShelf": "BookShelf", "CubeHandover": "CubeHandover", "PackBox": "PackBox",
         "PickSingleBookFromTable": "PickBook", "RotateValve": "RotateValve"}
GROUP = {"LiftTray": "falling", "PackBox": "falling", "LiftPot": "falling", "PickSingleBookFromTable": "falling",
         "RotateValve": "flat", "CubeHandover": "flat", "StackSingleBookShelf": "flat", "StackTwoBlocks": "rising"}
MODELS = ("2M", "cool2M", "6M", "fin6M", "12M")
SAMPLES_M = {"2M": 2.0, "cool2M": 2.4, "6M": 6.0, "fin6M": 6.0, "12M": 12.0}
EVAL40 = {"2M": "nano_12M_cos_ckpt2M_eval40", "cool2M": "nano_eb_cool2M_eval40", "6M": "nano_12M_cos_ckpt6M_eval40",
          "fin6M": "nano_eb_6M_cos_eval40", "12M": "nano_12M_cos_eval40"}
I1_GEN = {"2M": "nano_12M_cos__ckpt_002000k", "cool2M": "nano_eb_cool2M__ckpt_000400k",
          "6M": "nano_12M_cos__ckpt_006000k", "fin6M": "nano_eb_6M_cos__ckpt_006000k",
          "12M": "nano_12M_cos__ckpt_012000k"}
RUN12 = {2: "nano_12M_cos_ckpt2M_eval40", 4: "nano_12M_cos_ckpt4M_eval40", 6: "nano_12M_cos_ckpt6M_eval40",
         8: "nano_12M_cos_ckpt8M_eval40", 10: "nano_12M_cos_ckpt10M_eval40", 12: "nano_12M_cos_eval40"}
STEPS_PER_DECISION = 8  # DSRL executes 8 of the 30 predicted actions per decision (0.4 s)
HZ = 20

# ----------------------------------------------------------------------------------------------- task side (code)
# All from RoboEval/roboeval/envs/<file>.py, eval variation <Task>PositionAndOrientation; budgets from
# challenge/spec.py (budget_seconds x 20 Hz). Position spread: RMS distance of the spawn point from its mean, from
# the grid spawner env_utils.get_random_points_on_plane (cells = int(2*extent // step) per axis, spacing `step`,
# uniform jitter +-bounds) or, for LiftPot, the uniform spawn box (presets/lift_pot.yaml workspace half-sizes
# 0.21 x 0.40 m after the -90 deg yaw) minus the pot's footprint (0.38 x 0.50 m: the "boundary" site of
# partnet/kitchenpot/mobility.xml, half-sizes 0.19 x 0.25; the mesh vertices give 0.383 x 0.51).
TASK = {
    #                      budget stages hold2 objs dropfail rot_nom rot_eff  cells_x,cells_y,step,jit_x,jit_y
    "LiftPot":              (200, 4, 1, 1, 1, 60, 60, None),
    "LiftTray":             (200, 4, 1, 1, 0, 60, 60, (1, 3, 0.15, 0.005, 0.005)),
    "StackTwoBlocks":       (400, 3, 0, 2, 1, 360, 90, (1, 3, 0.15, 0.05, 0.05)),
    "StackSingleBookShelf": (800, 4, 0, 1, 1, 60, 60, (1, 3, 0.15, 0.02, 0.02)),
    "CubeHandover":         (400, 3, 1, 1, 1, 360, 180, (1, 3, 0.15, 0.0, 0.05)),
    "PackBox":              (400, 5, 0, 2, 0, 60, 60, (10, 14, 0.02, 0.001, 0.001)),
    "PickSingleBookFromTable": (300, 2, 0, 1, 1, 360, 180, (1, 3, 0.15, 0.01, 0.01)),
    "RotateValve":          (400, 4, 0, 2, 1, 60, 60, (1, 1, 0.6, 0.07, 0.13)),  # both cells always filled by the
}                                                                                  # 2 identical valves: jitter only
SUCCESS_TEXT = {
    "LiftPot": "pot z >= +10 cm, tilt <= 20 deg, not touching either cabinet (no grasp required by the check; "
               "stage 4 = both hands holding + lifted + level) [lift_pot.py:15-16,65-82]",
    "LiftTray": "BOTH grippers holding the tray, tray off the table, body z - (rest z - 2.694 cm) >= 5 cm, i.e. "
                "about 2.3 cm of actual lift [lift_tray.py:19,133-145]",
    "StackTwoBlocks": "lower cube on table, upper cube on lower cube and off the table, neither gripper holding a "
                      "cube [manipulation.py:91-106]",
    "StackSingleBookShelf": "book touching the lower or upper shelf, no gripper holding it [stack_books.py:93-102]",
    "CubeHandover": "the gripper that grasped first has let go, the other gripper holds the rod, rod off the table "
                    "[manipulation.py:286-308]",
    "PackBox": "both flap joints within 0.1 (normalised) of closed: about 8-10 deg of a 150-160 deg sweep "
               "[pack_objects.py:29,72-74; physics_utils.py:64; packaging_box.xml:83,87]",
    "PickSingleBookFromTable": "book centre z >= 0.77 m (spawned at 0.72 m: about 5 cm of lift), off the counter "
                               "and floor, held by at least one gripper [stack_books.py:294-298]",
    "RotateValve": "each of the 2 valves turned past 0.10 of its 270 deg range (27 deg) [rotate_utility_objects.py:"
                   "86-90; handwheel_valve.xml:38]",
}
FAIL_TEXT = {t: ("object on the floor ends the episode" if TASK[t][4] else "no object-drop failure (only the robot "
                 "leaving the scene)") for t in TASKS}
RAND_TEXT = {
    "LiftPot": "continuous uniform: ~0.04 m (x) x 0.30 m (y); yaw +-30 deg [lift_pot.py:22,142-151; "
               "presets/lift_pot.yaml]",
    "LiftTray": "3 cells 0.15 m apart along y, jitter +-5 mm; yaw +-30 deg [lift_tray.py:79-83,220-236]",
    "StackTwoBlocks": "2 of 3 cells (0.15 m apart) + jitter +-5 cm per cube; yaw +-180 deg per cube "
                      "[manipulation.py:22-26,195-219]",
    "StackSingleBookShelf": "3 cells 0.15 m apart, jitter +-2 cm; yaw +-30 deg around 0 (the base layout uses 90 deg)"
                            " [stack_books.py:28-32,186-205]",
    "CubeHandover": "3 cells 0.15 m apart, jitter +-5 cm in y only; yaw +-180 deg [manipulation.py:442-486]",
    "PackBox": "10 x 14 cells 2 cm apart (0.18 x 0.26 m), jitter +-1 mm; yaw +-30 deg [pack_objects.py:22-27,"
               "113-133]",
    "PickSingleBookFromTable": "3 cells 0.15 m apart, jitter +-1 cm; yaw +-180 deg [stack_books.py:234-239,409-431]",
    "RotateValve": "2 valves always in the same 2 cells 0.6 m apart, jitter +-7 cm (x) x +-13 cm (y) each; yaw "
                   "+-30 deg each [rotate_utility_objects.py:146-168]",
}


def pos_rms(spec) -> float:
    """RMS distance (m) of the spawn point from its mean: grid-cell variance + uniform-jitter variance."""
    if spec is None:  # LiftPot: uniform box minus the pot footprint
        sx, sy = 0.42 - 0.38, 0.80 - 0.50
        return float(np.sqrt(sx ** 2 / 12 + sy ** 2 / 12))
    nx, ny, step, jx, jy = spec
    var = step ** 2 * (nx ** 2 - 1) / 12 + step ** 2 * (ny ** 2 - 1) / 12 + jx ** 2 / 3 + jy ** 2 / 3
    return float(np.sqrt(var))


def task_rows() -> pd.DataFrame:
    rows = []
    for t in TASKS:
        b, st, hold2, objs, dropf, rn, reff, spec = TASK[t]
        rows.append(dict(task=t, budget_steps=b, budget_decisions=b / STEPS_PER_DECISION, n_stages=st,
                         two_hands_at_once=hold2, n_parts=objs, drop_fail=dropf, rot_range_deg=rn,
                         rot_range_eff_deg=reff, pos_rms_cm=100 * pos_rms(spec), success_check=SUCCESS_TEXT[t],
                         failure_termination=FAIL_TEXT[t], randomisation=RAND_TEXT[t]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- data side
def recorded_counts() -> dict:
    """Recorded VR demos and kept episodes per variation, from the dataset card's table."""
    txt = (RE_ROOT / "docs/scaled_dataset.md").read_text()
    out = {}
    for m in re.finditer(r"^\| `(\w+)` \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \|", txt, re.M):
        out[m.group(1)] = (int(m.group(2).replace(",", "")), int(m.group(3).replace(",", "")))
    return out


def replay_rows() -> pd.DataFrame:
    """Every eval-layout demo replayed under the challenge rules (official human reference)."""
    h = json.loads((RE_ROOT / "roboeval/challenge/human_reference_episodes.json").read_text())
    rows = []
    for t in TASKS:
        eps = h[t]
        s = np.array([e["success"] for e in eps])
        tp = np.array([e["metrics"]["tp"] for e in eps])
        st = np.array([e["steps"] for e in eps])
        rows.append(dict(task=t, replay_fail_share=1 - s.mean(), replay_full_stage_share=float(np.mean(s & (tp > 0.999))),
                         demo_tp_median=float(np.median(tp[s])),
                         demo_steps_to_success=float(np.median(st[s])),
                         demo_time_used=float(np.median(st[s])) / TASK[t][0]))
    return pd.DataFrame(rows)


def entropy_eff(counts: np.ndarray) -> float:
    c = np.asarray(counts, float)
    p = c / c.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def cache_rows() -> pd.DataFrame:
    """Statistics of the cached demo action chunks, eval layout (PositionAndOrientation) unless noted.
    actions[row, k, :] = the demonstrator's next 30 actions from that frame: per arm cumulative hand position (m) and
    rotation vector from the chunk start, then the two gripper commands (0 open / 1 closed)."""
    rows = []
    for t in TASKS:
        var_po = f"{t}PositionAndOrientation"
        r = dict(task=t)
        # --- vocabulary of first moves (E1 grid), eval layout and all layouts
        for scope, variations in (("po", [var_po]),
                                  ("all", sorted(p.name for p in (E2E / "cache_actions").iterdir()
                                                 if p.name.startswith(t)))):
            c05 = np.zeros(grid.K + 1)
            c04 = np.zeros(grid.K + 1)
            hold = n05 = 0
            for v in variations:
                a = np.load(E2E / f"cache_actions/{v}/actions.npy", mmap_mode="r")
                pad = np.load(E2E / f"cache_small/{v}/pad.npy")
                first = np.asarray(a[:, 0, :], dtype=np.float64)
                s8 = np.asarray(a[:, 7, :], dtype=np.float64)
                keep8 = ~pad[:, 7]
                for lo, hi in grid.ARMS_POS:
                    b = grid.assign(1000 * first[:, lo:hi], "0.05s")
                    c05 += np.bincount(b, minlength=grid.K + 1)
                    hold += int((b == grid.HOLD_BIN).sum())
                    n05 += len(b)
                    c04 += np.bincount(grid.assign(1000 * s8[keep8, lo:hi], "0.4s"), minlength=grid.K + 1)
            r[f"vocab_eff_005_{scope}"] = entropy_eff(c05[:grid.K])
            r[f"vocab_eff_04_{scope}"] = entropy_eff(c04[:grid.K])
            if scope == "po":
                r["still_share"] = hold / n05
        # --- per-episode statistics, eval layout
        a = np.load(E2E / f"cache_actions/{var_po}/actions.npy", mmap_mode="r")
        ep = np.load(E2E / f"cache_small/{var_po}/episode.npy")
        pad = np.load(E2E / f"cache_small/{var_po}/pad.npy")
        rew = np.load(E2E / f"reward/{var_po}.npz")
        assert (rew["episode"] == ep).all()
        first = np.asarray(a[:, 0, :], dtype=np.float64)
        s8 = np.asarray(a[:, 7, :], dtype=np.float64)
        m8 = 1000 * np.stack([np.linalg.norm(s8[:, 0:3], axis=1), np.linalg.norm(s8[:, 6:9], axis=1)], 1)
        act = (m8 >= 8.0) & ~pad[:, 7:8]  # an arm "acts" if its hand moves >= 8 mm in the next 0.4 s (E1 hold cut)
        anyact = act.any(1)
        r["both_arms_active"] = float(act.all(1)[anyact].mean())
        lens, bal, keys, closes, post = [], [], [], [], []
        for e in np.unique(ep):
            m = ep == e
            lens.append(int(m.sum()))
            pl = np.linalg.norm(first[m, 0:3], axis=1).sum()
            pr = np.linalg.norm(first[m, 6:9], axis=1).sum()
            bal.append(min(pl, pr) / max(pl, pr))
            g = first[m, 12:14] > 0.5
            ev = []  # (row, arm) of every open -> closed switch, plus a gripper that starts closed
            for arm in (0, 1):
                on = np.flatnonzero(np.diff(np.r_[0, g[:, arm].astype(int)]) == 1)
                ev += [(i, arm) for i in on]
            ev.sort()
            closes.append(len(ev))
            seen = []
            for _, arm in ev:
                if arm not in seen:
                    seen.append(arm)
            keys.append("".join("AB"[x] for x in seen) or "-")
            rr = rew["reward"][m]
            if (rr > 0).any():
                post.append((len(rr) - int(np.argmax(rr > 0))) / len(rr))
        lens = np.array(lens)
        kc = pd.Series(keys).value_counts(normalize=True)
        r.update(demo_len_cv=float(lens.std() / lens.mean()), arm_balance=float(np.median(bal)),
                 grip_closes_median=float(np.median(closes)), grip_strategy_modal=float(kc.iloc[0]),
                 grip_strategy_key=kc.index[0], both_grippers_close=float(np.mean([len(k) == 2 for k in keys])),
                 post_success_share=float(np.median(post)))
        rows.append(r)
    return pd.DataFrame(rows)


def ambiguity_rows(k_nn: int = 5) -> pd.DataFrame:
    """Demo ambiguity given the robot's own state (E1's 4,096 demo frames, all layouts; 384-728 per task): for each
    frame, the mean distance between its next-0.4 s two-hand move and the moves of its k nearest frames by robot state
    (z-scored per task, other episodes only), divided by the mean distance to all other-episode frames of the task.
    1 = the robot state says nothing about what the demonstrator does next; 0 = it determines it."""
    z = np.load(E1_FRAMES)
    rows = []
    for ti, t in enumerate(TASKS):
        m = (z["task"] == ti) & ~z["pad"][:, 7]
        X = z["state"][m].astype(np.float64)
        sd = X.std(0)
        X = (X[:, sd > 1e-6] - X[:, sd > 1e-6].mean(0)) / sd[sd > 1e-6]
        Y = 1000 * np.concatenate([z["actions"][m, 7, 0:3], z["actions"][m, 7, 6:9]], 1).astype(np.float64)
        E = z["episode"][m]
        dx = np.linalg.norm(X[:, None] - X[None], axis=-1)
        dy = np.linalg.norm(Y[:, None] - Y[None], axis=-1)
        other = E[:, None] != E[None]
        dx = np.where(other, dx, np.inf)
        nn = np.argsort(dx, axis=1)[:, :k_nn]
        cond = np.take_along_axis(dy, nn, 1).mean(1)
        unc = np.where(other, dy, np.nan)
        unc = np.nanmean(unc, 1)
        rows.append(dict(task=t, demo_ambiguity=float(np.median(cond / unc)), n_ambiguity_frames=int(m.sum())))
    return pd.DataFrame(rows)


def data_rows() -> pd.DataFrame:
    fam = pd.read_csv(E2E / "data_by_family.csv").set_index("family")
    var = pd.read_csv(E2E / "data_by_variation.csv")
    rec = recorded_counts()
    rows = []
    for t in TASKS:
        po = var[(var.family == t) & (var.layout == "PositionAndOrientation")].iloc[0]
        vs = [v for v in rec if v.startswith(t)]
        rows.append(dict(task=t, demo_episodes=int(fam.loc[t, "episodes"]), demo_frames=int(fam.loc[t, "frames"]),
                         demos_per_variation=fam.loc[t, "episodes"] / fam.loc[t, "variations"],
                         eval_layout_episodes=int(po.episodes), eval_layout_frame_share=fam.loc[t, "pr_share_within_family"],
                         training_share=fam.loc[t, "share_of_training"], demo_len_median_s=float(po.median_episode_s),
                         retention_all=sum(rec[v][1] for v in vs) / sum(rec[v][0] for v in vs),
                         retention_eval=rec[f"{t}PositionAndOrientation"][1] / rec[f"{t}PositionAndOrientation"][0],
                         scripted_share=0.0))
    d = pd.DataFrame(rows)
    return d.merge(replay_rows(), on="task").merge(cache_rows(), on="task").merge(ambiguity_rows(), on="task")


# ----------------------------------------------------------------------------------------------- model side
def slope_log2(x_m: list, y: list) -> float:
    x = np.log2(np.asarray(x_m, float))
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    return float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() >= 3 else np.nan


def eval_episodes(run: str) -> pd.DataFrame:
    rows = [json.loads(l) for l in (EVAL / run / "episodes.jsonl").read_text().splitlines() if l.strip()]
    return pd.DataFrame([dict(task=r["family"], success=float(r["success"]), tp=float(r["metrics"]["tp"]),
                              term=r["termination"], steps=r["steps"]) for r in rows])


def lifttray_budget_matched() -> dict:
    """LiftTray's runs went to 3,000 attempts with 6 tests; the other tasks stop at <= 1,500 with 3 tests. Best test
    within 1,500 attempts (tests at 500, 1,000, 1,500), the same budget as the other tasks."""
    out = {}
    for m in MODELS:
        ev = [json.loads(l) for l in (DSRL / f"dsrl4_{m}/evals.jsonl").read_text().splitlines() if l.strip()]
        a = [e["success"] for e in ev if e.get("arm") == "actor" and e["n"] >= 40 and e["train_done"] <= 1500]
        out[m] = max(a)
    return out


def model_rows(demo_tp: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    trl = pd.read_csv(VOCAB / "tasks_rl/tasks_rl.csv")
    det = trl[["task", "model", "bc_bench", "base", "reach05", "eff", "rl1000", "rl", "rl_max", "rl_max_tests",
               "rl_max_budget"]].copy()
    # BC episodes on the 40-scene benchmark: stage progress, failure terminations, how far failures get
    ex = []
    for m in MODELS:
        e = eval_episodes(EVAL40[m])
        for t in TASKS:
            g = e[e.task == t]
            f = g[g.success < 0.5]
            n_st = TASK[t][1]
            ex.append(dict(task=t, model=m, bc_tp=g.tp.mean(), bc_fail_term=(g.term == "fail").mean(),
                           bc_fail_tp_rel=(f.tp.mean() / demo_tp[t]) if len(f) else np.nan,
                           bc_near_miss=float((f.tp >= (n_st - 1) / n_st - 1e-6).mean()) if len(f) else np.nan))
    det = det.merge(pd.DataFrame(ex), on=["task", "model"])
    # I1 probe on the 6 demo frames of each task: mode count and sample spread (mm, hand positions after 0.4 s)
    i1 = []
    for m in MODELS:
        js = json.loads((I1 / f"modes/{I1_GEN[m]}.json").read_text())
        fr = pd.DataFrame(js["rows"])
        for t in TASKS:
            g = fr[fr.task == t]
            i1.append(dict(task=t, model=m, i1_modes=g.modes_gmm.mean(), i1_spread=g.spread.mean()))
    det = det.merge(pd.DataFrame(i1), on=["task", "model"])
    ltm = lifttray_budget_matched()
    det["rl_max_1500"] = [ltm[m] if t == "LiftTray" else v for t, m, v in zip(det.task, det.model, det.rl_max)]
    det["samples_M"] = det.model.map(SAMPLES_M)
    # BC learning speed along one run (12M cosine run, 6 snapshots, 40 scenes per task each)
    sn = {s: eval_episodes(r).groupby("task").success.mean() for s, r in RUN12.items()}
    rows = []
    for t in TASKS:
        g = det[det.task == t].set_index("model").reindex(list(MODELS))
        x = [SAMPLES_M[m] for m in MODELS]
        rows.append(dict(
            task=t,
            bc_mean=g.bc_bench.mean(),
            bc_slope_rl5=slope_log2(x, g.bc_bench.tolist()),
            bc_slope_12Mrun=slope_log2(list(sn), [sn[s][t] for s in sn]),
            bc_harness_mean=g.base.mean(),
            bc_tp_mean=g.bc_tp.mean(), bc_fail_term_mean=g.bc_fail_term.mean(),
            bc_fail_tp_rel_mean=g.bc_fail_tp_rel.mean(), bc_near_miss_mean=g.bc_near_miss.mean(),
            reach05_mean=g.reach05.mean(),
            reach05_slope=slope_log2(x, g.reach05.tolist()),
            e11_eff_mean=g.eff.mean(), i1_modes_mean=g.i1_modes.mean(), i1_spread_mean=g.i1_spread.mean(),
            # outcomes
            rl_max_mean=g.rl_max.mean(), rl_slope=slope_log2(x, g.rl_max.tolist()),
            rl_max_1500_mean=g.rl_max_1500.mean(), rl_1500_slope=slope_log2(x, g.rl_max_1500.tolist()),
            rl1000_mean=g.rl1000.mean(), rl_gain_mean=(g.rl_max - g.base).mean(),
            rl_max_tests=int(g.rl_max_tests.iloc[0]), rl_attempts_max=int(g.rl_max_budget.max()),
            **{f"rl_max_{m}": g.rl_max[m] for m in MODELS}, **{f"bc_{m}": g.bc_bench[m] for m in MODELS},
            **{f"reach05_{m}": g.reach05[m] for m in MODELS}))
    return pd.DataFrame(rows), det


# ----------------------------------------------------------------------------------------------- metric registry
# name: (side, label for the figure, format, definition)
META = {
    "budget_steps": ("task", "time budget (steps)", "{:.0f}", "episode budget in 20 Hz steps (challenge/spec.py)"),
    "budget_decisions": ("task", "decisions per episode", "{:.0f}", "budget / 8 executed steps per DSRL decision"),
    "n_stages": ("task", "sub-goal flags", "{:.0f}", "number of stage flags the env latches (reward shaping: "
                 "+1/n per flag)"),
    "two_hands_at_once": ("task", "both hands on one object", "{:.0f}", "1 if success or the last stage needs both "
                          "grippers on the object at the same moment (LiftTray: success check; LiftPot: stage 4; "
                          "CubeHandover: the transfer)"),
    "n_parts": ("task", "objects/parts to move", "{:.0f}", "objects or articulated parts the check depends on "
                "(cubes, valves, flaps count separately)"),
    "drop_fail": ("task", "drop ends episode", "{:.0f}", "1 if an object touching the floor terminates the episode"),
    "rot_range_deg": ("task", "yaw range (deg)", "{:.0f}", "full width of the object's yaw randomisation"),
    "rot_range_eff_deg": ("task", "yaw range / symmetry", "{:.0f}", "yaw range after the object's own symmetry "
                          "(cube 4-fold, rod and book 2-fold assumed); approximate"),
    "pos_rms_cm": ("task", "position spread (cm)", "{:.1f}", "RMS distance of the spawn point from its mean"),
    "demo_episodes": ("data", "demos, all layouts", "{:.0f}", "kept demo episodes, 4 (or 3) layouts"),
    "demo_frames": ("data", "demo frames (k)", "{:.0f}", "kept demo frames, all layouts", 1e-3),
    "demos_per_variation": ("data", "demos per layout", "{:.0f}", "episodes / number of layouts"),
    "eval_layout_episodes": ("data", "eval-layout demos", "{:.0f}", "kept episodes of the scored layout"),
    "eval_layout_frame_share": ("data", "eval-layout share", "{:.2f}", "eval-layout share of the task's frames"),
    "training_share": ("data", "share of all training", "{:.3f}", "task's share of all training frames"),
    "demo_len_median_s": ("data", "median demo length (s)", "{:.1f}", "eval layout, whole recorded episode"),
    "demo_steps_to_success": ("data", "demo steps to success", "{:.0f}", "median steps to success of the "
                              "successful eval-layout demos replayed under the challenge rules"),
    "demo_time_used": ("data", "demo time / budget", "{:.2f}", "demo steps to success / budget steps"),
    "retention_all": ("data", "kept of recorded, all", "{:.2f}", "episodes kept by the dataset's 20 Hz replay "
                      "filter / VR demos recorded (dataset card)"),
    "retention_eval": ("data", "kept of recorded, eval", "{:.2f}", "same, eval layout only"),
    "replay_fail_share": ("data", "demos failing replay", "{:.2f}", "share of kept eval-layout demos that fail "
                          "the current success check on replay (official human reference)"),
    "replay_full_stage_share": ("data", "demos reaching all stages", "{:.2f}", "share that succeed AND reach "
                                "every stage flag"),
    "demo_tp_median": ("data", "demo stage progress", "{:.2f}", "median stage progress of successful demos "
                       "(< 1: the demos skip stages the reward counts)"),
    "scripted_share": ("data", "scripted demos", "{:.0f}", "share of scripted demos: 0, all demos are human VR "
                       "teleoperation"),
    "vocab_eff_005_po": ("data", "demo move variety 0.05 s", "{:.1f}", "effective number (exp entropy) of the 53 "
                         "E1 first-move bins over all eval-layout demo frames, both arms pooled"),
    "vocab_eff_04_po": ("data", "demo move variety 0.4 s", "{:.1f}", "same for the 0.4 s move"),
    "vocab_eff_005_all": ("data", "demo move variety, all layouts", "{:.1f}", "0.05 s, all layouts"),
    "vocab_eff_04_all": ("data", "demo move variety 0.4 s, all", "{:.1f}", "0.4 s, all layouts"),
    "still_share": ("data", "still first moves", "{:.2f}", "share of arm first moves under 1 mm (E1 hold bin)"),
    "both_arms_active": ("data", "both arms moving", "{:.2f}", "of eval-layout frames where a hand moves >= 8 mm "
                         "in the next 0.4 s, the share where both do"),
    "arm_balance": ("data", "arm balance", "{:.2f}", "median over episodes of min/max of the two hands' path "
                    "lengths"),
    "grip_closes_median": ("data", "gripper closes per demo", "{:.0f}", "median number of open-to-closed "
                           "commands per eval-layout demo, both arms"),
    "grip_strategy_modal": ("data", "modal grasp order share", "{:.2f}", "share of eval-layout demos with the most "
                            "common order of first gripper closes (A, B, AB, BA)"),
    "both_grippers_close": ("data", "demos closing both grippers", "{:.2f}", "share of eval-layout demos in which "
                            "both grippers close at least once"),
    "demo_len_cv": ("data", "demo length CV", "{:.2f}", "std / mean of eval-layout episode length"),
    "post_success_share": ("data", "frames after success", "{:.2f}", "median share of a demo's frames after the "
                           "dataset's reward column first marks success"),
    "demo_ambiguity": ("data", "demo ambiguity given state", "{:.2f}", "kNN (k=5) next-0.4 s move distance / "
                       "unconditional distance, E1 frames (1 = state says nothing)"),
    "bc_mean": ("model", "BC success, mean of 5", "{:.2f}", "40-scene BC benchmark, mean of the 5 RL models"),
    "bc_2M": ("model", "BC success, 2M", "{:.2f}", "40-scene BC benchmark, 2M snapshot"),
    "bc_12M": ("model", "BC success, 12M", "{:.2f}", "40-scene BC benchmark, 12M"),
    "bc_slope_rl5": ("model", "BC gain per doubling (5 RL models)", "{:+.2f}", "OLS slope of BC success vs "
                     "log2(samples) over the 5 RL models"),
    "bc_slope_12Mrun": ("model", "BC gain per doubling (12M run)", "{:+.2f}", "same along the 12M run's 6 "
                        "snapshots (2-12M)"),
    "bc_harness_mean": ("model", "BC start in RL harness", "{:.2f}", "BC with random noise on the RL test scenes "
                        "(71 tries), mean of 5"),
    "bc_tp_mean": ("model", "BC stage progress", "{:.2f}", "mean stage progress, 40-scene benchmark, mean of 5"),
    "bc_fail_term_mean": ("model", "BC drops (fail ends)", "{:.2f}", "share of BC episodes ended by a drop"),
    "bc_fail_tp_rel_mean": ("model", "BC failure progress / demo", "{:.2f}", "mean stage progress of failed BC "
                            "episodes / median stage progress of successful demos"),
    "bc_near_miss_mean": ("model", "BC failures 1 stage short", "{:.2f}", "share of failed BC episodes that "
                          "reached all stage flags but at most one (LiftTray: both hands on, tray clear, lift too "
                          "low); low by construction where demos skip stages (PackBox, StackTwoBlocks)"),
    "reach05_mean": ("model", "reach in RL box, mean", "{:.2f}", "E1.2 reach within RMS 0.5, mean of 5 models"),
    "reach05_2M": ("model", "reach in RL box, 2M", "{:.2f}", "E1.2 reach, 2M"),
    "reach05_12M": ("model", "reach in RL box, 12M", "{:.2f}", "E1.2 reach, 12M"),
    "reach05_slope": ("model", "reach change per doubling", "{:+.2f}", "OLS slope of reach vs log2(samples)"),
    "e11_eff_mean": ("model", "model move variety (E1.1)", "{:.1f}", "per-state effective moves at sigma 1, "
                     "mean of 5"),
    "i1_modes_mean": ("model", "model modes per state (I1)", "{:.2f}", "GMM/BIC chunk modes, 6 frames, mean of 5"),
    "i1_spread_mean": ("model", "model sample spread mm (I1)", "{:.0f}", "mean pairwise hand distance after 0.4 s"),
    "rl_max_mean": ("outcome", "RL best, mean of 5", "{:.2f}", "rl_max (best 40-try test within the run's budget), "
                    "mean over the 5 models"),
    "rl_slope": ("outcome", "RL best per doubling", "{:+.2f}", "OLS slope of rl_max vs log2(BC samples)"),
    "rl_max_1500_mean": ("outcome", "RL best, <= 1,500 attempts", "{:.2f}", "rl_max with LiftTray cut to its "
                         "first 1,500 attempts (3 tests, as the other tasks)"),
    "rl_1500_slope": ("outcome", "RL best <= 1,500, per doubling", "{:+.2f}", "slope of the budget-matched value"),
    "rl1000_mean": ("outcome", "RL test at 1,000 attempts", "{:.2f}", "single test after 1,000 attempts, mean of 5"),
    "rl_gain_mean": ("outcome", "RL gain over BC start", "{:+.2f}", "rl_max - BC start in the harness, mean of 5"),
}
OUTCOMES = [k for k, v in META.items() if v[0] == "outcome"]
# not tested: scripted_share is 0 for every task; budget_steps has the same ranks as budget_decisions
PREDICTORS = [k for k, v in META.items() if v[0] != "outcome" and k not in ("scripted_share", "budget_steps")]


# ----------------------------------------------------------------------------------------------- statistics
PERMS = np.array(list(itertools.permutations(range(8))))  # all 40,320 orderings of 8 tasks
_B = np.arange(8) - 3.5
_RP = (_B[PERMS] @ _B) / (_B @ _B)  # null Spearman rho of two untied 8-vectors
P_SINGLE = {thr: float(np.mean(np.abs(_RP) >= thr - 1e-9)) for thr in (0.7, 0.8)}  # chance per metric


def ranks(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x)


def rho_perm(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman rho and its exact two-sided permutation p over all 8! orderings (ties: average ranks)."""
    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    if rx.std() == 0:
        return np.nan, np.nan
    r_obs = float(rx @ ry / np.sqrt((rx @ rx) * (ry @ ry)))
    rp = ry[PERMS] @ rx / np.sqrt((rx @ rx) * (ry @ ry))
    return r_obs, float(np.mean(np.abs(rp) >= abs(r_obs) - 1e-9))


def loo(x: np.ndarray, y: np.ndarray, names: list) -> tuple[float, float, str, int]:
    rs = []
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        rs.append(stats.spearmanr(x[m], y[m]).statistic if np.std(x[m]) > 0 else np.nan)
    rs = np.array(rs)
    full = stats.spearmanr(x, y).statistic
    flips = int(np.sum(np.sign(rs) != np.sign(full)))
    i_weak = int(np.nanargmin(np.abs(rs))) if np.isfinite(rs).any() else 0
    return float(np.nanmin(rs)), float(np.nanmax(rs)), names[i_weak], flips


def auc_falling(x: np.ndarray, fall: np.ndarray) -> tuple[float, float]:
    """AUC of 'falling' (4 tasks) vs the other 4, and the exact two-sided p over the 70 ways to pick 4 of 8."""
    def auc(mask):
        a, b = x[mask], x[~mask]
        return float(np.mean([(ai > bj) + 0.5 * (ai == bj) for ai in a for bj in b]))
    obs = auc(fall)
    null = [auc(np.isin(np.arange(8), c)) for c in itertools.combinations(range(8), 4)]
    return obs, float(np.mean(np.abs(np.array(null) - 0.5) >= abs(obs - 0.5) - 1e-9))


def tests(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = d.task.tolist()
    fall = np.array([GROUP[t] == "falling" for t in names])
    lt = names.index("LiftTray")
    rows = []
    for k in PREDICTORS:
        x = d[k].to_numpy(float)
        r = dict(metric=k, side=META[k][0], q2a_eligible=META[k][0] in ("task", "data"))
        for oc, tag in (("rl_slope", "slope"), ("rl_max_mean", "level"), ("rl_1500_slope", "slope1500"),
                        ("rl_max_1500_mean", "level1500")):
            y = d[oc].to_numpy(float)
            rho, p = rho_perm(x, y)
            r[f"rho_{tag}"], r[f"p_{tag}"] = rho, p
            if tag in ("slope", "level"):
                lo, hi, weak, flips = loo(x, y, names)
                r[f"loo_min_{tag}"], r[f"loo_max_{tag}"], r[f"loo_flips_{tag}"] = lo, hi, flips
                r[f"rho_{tag}_noLiftTray"] = stats.spearmanr(np.delete(x, lt), np.delete(y, lt)).statistic
        r["auc_falling"], r["p_auc_falling"] = auc_falling(x, fall)
        others = np.delete(x, lt)
        rk = ranks(x)[lt]
        sd = others.std(ddof=1)
        r["lifttray_rank"] = rk  # 1 = lowest of 8
        r["lifttray_z"] = (x[lt] - others.mean()) / sd if sd > 0 else np.nan
        # LiftTray alone at one end (no tie) and >= 2 SD of the other 7 tasks away from their mean
        r["singles_out_lifttray"] = bool(rk in (1.0, 8.0) and np.isfinite(r["lifttray_z"])
                                         and abs(r["lifttray_z"]) >= 2)
        rows.append(r)
    T = pd.DataFrame(rows)
    # null calibration: shuffle the outcome over tasks (all 8! orders), count predictors with |rho| >= 0.7 / 0.8
    R = np.stack([ranks(d[k].to_numpy(float)) for k in PREDICTORS])
    R = R - R.mean(1, keepdims=True)
    ok = R.std(1) > 0
    R = R[ok] / np.linalg.norm(R[ok], axis=1, keepdims=True)
    cal = []
    for oc in ("rl_slope", "rl_max_mean"):
        ry = ranks(d[oc].to_numpy(float))
        ry = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
        rp = R @ ry[PERMS].T  # [metrics, perms]
        for thr in (0.7, 0.8):
            cnt = (np.abs(rp) >= thr - 1e-9).sum(0)
            obs = int((np.abs(R @ ry) >= thr - 1e-9).sum())
            cal.append(dict(outcome=oc, threshold=thr, n_metrics=int(ok.sum()), observed=obs,
                            null_mean=float(cnt.mean()), null_q95=float(np.quantile(cnt, 0.95)),
                            p_null_ge_observed=float(np.mean(cnt >= obs)),
                            p_single_metric=P_SINGLE[thr]))
    # perfect falling-vs-rest separations expected by chance: 2 of 70 splits per metric
    return T, pd.DataFrame(cal)


# ----------------------------------------------------------------------------------------------- figure
FIG_ROWS = ["rl_max_mean", "rl_max_1500_mean", "rl_slope",
            "budget_decisions", "n_stages", "two_hands_at_once", "drop_fail", "n_parts", "rot_range_eff_deg",
            "pos_rms_cm",
            "eval_layout_episodes", "eval_layout_frame_share", "retention_eval", "replay_fail_share",
            "replay_full_stage_share", "demo_time_used", "vocab_eff_04_po", "both_arms_active", "grip_strategy_modal",
            "demo_ambiguity",
            "bc_mean", "bc_slope_12Mrun", "bc_harness_mean", "bc_near_miss_mean", "reach05_mean", "reach05_slope",
            "i1_modes_mean"]


def figure(d: pd.DataFrame, T: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans"})
    order = d.sort_values("rl_slope").task.tolist()
    D = d.set_index("task").loc[order]
    Tm = T.set_index("metric")
    nr, nc = len(FIG_ROWS), len(order)
    Z = np.zeros((nr, nc))
    for i, k in enumerate(FIG_ROWS):
        v = D[k].to_numpy(float)
        sd = v.std(ddof=0)
        Z[i] = (v - v.mean()) / sd if sd > 0 else 0
    fig = plt.figure(figsize=(13, 8.4), dpi=130)
    ax = fig.add_axes([0.235, 0.03, 0.60, 0.765])
    ax.imshow(np.clip(Z, -2.2, 2.2), cmap="RdBu_r", norm=TwoSlopeNorm(0, -2.2, 2.2), aspect="auto")
    for i, k in enumerate(FIG_ROWS):
        fmt = META[k][2]
        scale = META[k][4] if len(META[k]) > 4 else 1
        for j, t in enumerate(order):
            v = D.loc[t, k] * scale
            s = fmt.format(v) if np.isfinite(v) else "–"
            s = s.replace("+0.", "+.").replace("-0.", "−.").replace("0.", ".") if abs(v) < 1 and "." in s else s
            ax.text(j, i, s, ha="center", va="center", fontsize=12, color="white" if abs(Z[i, j]) > 1.5 else "#1a1a1a")
    side_col = {"outcome": "#000000", "task": "#7a4a00", "data": "#0b5d3b", "model": "#3c3c8c"}
    ax.set_yticks(range(nr))
    ax.set_yticklabels([META[k][1] for k in FIG_ROWS], fontsize=12)
    for lab, k in zip(ax.get_yticklabels(), FIG_ROWS):
        lab.set_color(side_col[META[k][0]])
    ax.set_xticks(range(nc))
    wrap = {"RotateValve": "Rotate\nValve", "CubeHandover": "Cube\nHandover", "StackTwoBlocks": "Stack\nTwoBlocks",
            "PickSingleBookFromTable": "Pick\nBook", "StackSingleBookShelf": "Book\nShelf", "PackBox": "Pack\nBox",
            "LiftPot": "Lift\nPot", "LiftTray": "Lift\nTray"}
    ax.set_xticklabels([f"{wrap[t]}\n{GROUP[t]}\n{D.loc[t, 'rl_slope'] * 100:+.0f} pts" for t in order], fontsize=12)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    bounds = [2.5, 9.5, 19.5]
    for b in bounds:
        ax.axhline(b, color="white", lw=3)
    for j in range(1, nc):
        ax.axvline(j - 0.5, color="white", lw=1)
    # right margin: rho with the slope and with the level, AUC falling vs rest
    for i, k in enumerate(FIG_ROWS):
        if k in Tm.index:
            r = Tm.loc[k]
            txt = f"{r.rho_slope:+.2f}  {r.rho_level:+.2f}  {r.auc_falling:.2f}".replace("-", "−")
        else:
            txt = ""
        ax.text(nc - 0.5 + 0.12, i, txt, ha="left", va="center", fontsize=12, family="DejaVu Sans Mono",
                clip_on=False)
    ax.text(nc - 0.5 + 0.12, -0.6, "  ρ      ρ     AUC\nslope  level  fall", ha="left", va="bottom", fontsize=12,
            family="DejaVu Sans Mono", clip_on=False)
    fig.text(0.01, 0.985, "Which task or demo property lines up with how RL's best changes with BC training?",
             fontsize=14, fontweight="bold", va="top")
    fig.text(0.01, 0.955, "Tasks ordered by the slope of RL's best (rl_max) vs log2(BC samples), points per doubling. "
             "Colour: z-score within each row; numbers: raw values.\nRow labels: black = outcome, brown = task code, "
             "green = demo data, purple = BC model.  Right: Spearman ρ with the slope and with the mean level,\n"
             "AUC of falling (4) vs the other 4 tasks.  n = 8: about 1 metric in 17 reaches |ρ| ≥ 0.7 by chance; "
             "a perfect split (AUC 1.00 or 0.00) happens 2 times in 70.", fontsize=11.5, va="top", color="#333333")
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def main():
    tdf = task_rows()
    ddf = data_rows()
    demo_tp = dict(zip(ddf.task, ddf.demo_tp_median))
    mdf, det = model_rows(demo_tp)
    d = tdf.merge(ddf, on="task").merge(mdf, on="task")
    d.insert(1, "group", d.task.map(GROUP))
    d = d.sort_values("rl_slope").reset_index(drop=True)
    T, cal = tests(d)
    d.to_csv(OUT / "task_metrics.csv", index=False, float_format="%.4g")
    det.to_csv(OUT / "task_model_detail.csv", index=False, float_format="%.4g")
    T.to_csv(OUT / "task_metric_tests.csv", index=False, float_format="%.4g")
    cal.to_csv(OUT / "null_calibration.csv", index=False, float_format="%.4g")
    defs = pd.DataFrame([dict(metric=k, side=v[0], label=v[1], definition=v[3]) for k, v in META.items()])
    defs.to_csv(OUT / "metric_definitions.csv", index=False)
    figure(d, T, OUT / "fig_task_metrics.png")
    pd.set_option("display.width", 250)
    print(d[["task", "group", "rl_max_mean", "rl_slope", "rl_max_1500_mean", "rl_1500_slope"]].round(3).to_string())
    show = T.sort_values("rho_slope", key=np.abs, ascending=False)
    print(show[["metric", "side", "rho_slope", "p_slope", "loo_min_slope", "loo_max_slope", "rho_level", "p_level",
                "auc_falling", "p_auc_falling", "lifttray_rank", "lifttray_z"]].round(3).to_string())
    print(cal.round(3).to_string())


if __name__ == "__main__":
    main()
