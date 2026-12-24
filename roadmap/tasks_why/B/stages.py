"""Analysis B: where along each task's sub-goal ladder do attempts stop, under BC and after RL?

Read-only over the DSRL v4 run folders (~/data/learnrl/dsrl/<run>/episodes.jsonl, evals.jsonl) and the RL table
(~/data/learnrl/reports/roadmap/vocab/tasks_rl/tasks_rl.csv). CPU only. Run with `python3 -I stages.py`.

What one episode tells us
  rewards[i] = increase of the task's progress (share of sub-goal flags latched) during decision i (8 env steps),
               plus a success bonus of 7/3 on the decision where the task succeeds (the episode then ends).
  So the number of latched flags after each decision is known exactly, but not WHICH flag latched (all flags weigh
  the same). Stage k of the ladder below therefore means "at least k flags latched" (or success; see LADDER).

Stage ladder per task (from the env code in RoboEval/roboeval/envs, flags in code order)
  Some tasks can succeed without every flag (LiftPot needs height + upright, not the grasp flags; PackBox needs both
  flaps shut, not the flap-grasp flags; RotateValve needs both valves turned, not the grasp flags; StackTwoBlocks never
  needs its 'both cubes held at once' flag). A success therefore counts as having reached every stage
  ("success-closed" ladder): reached(k) = (flags >= k) or success. Stages that success does not need and that
  failures almost never reach are folded into the last stage (n_eff < n flags): PackBox 5 -> 3, StackTwoBlocks 3 -> 2,
  StackSingleBookShelf 4 -> 3 (its 4th flag, released on the shelf, is the success condition itself).

Episode groups per run (task x model)
  bc_test  = BC model with random noise on the 40 test scenes (arm 'base', rounds 0 and final), minus the first
             episode of each fresh env slot (same rule as tasks_rl.py: 71 of 80 kept)
  bc_warm  = training warm-up: index < 100 and actor_decisions == 0 (pure BC with random noise, ~100 distinct scenes)
  bc       = bc_test + bc_warm
  rl_best  = the trained controller's test (40 tries) at the run's best round (tasks_rl.csv rl_max_at)
  rl_pool  = all of the controller's tests after >= 1,000 training attempts (80 tries; LiftTray 200)
  rl_last  = the last 300 training attempts (controller with exploration noise)

Writes to ~/data/learnrl/reports/roadmap/tasks_why/B/:
  stages_per_cell.csv  one row per task x model x group x stage (reached, ended there, P(next | this) with 95% CI)
  cells.csv            one row per task x model: bottlenecks, warm-up signal density, timing, RL table columns
  stage_trends.csv     per task x group x transition: rate per model, late (fin6M+12M) minus early (2M+cool2M),
                       and that transition's share of the change in log success
  timing.csv           per task x model x group x flag count k: how many reach k, median decision it latches
  patterns.csv         per task: most common sequences of per-decision flag increments, success vs failure
  summary.json         headline numbers quoted in RESULTS.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DSRL = Path.home() / "data/learnrl/dsrl"
TABLE = Path.home() / "data/learnrl/reports/roadmap/vocab/tasks_rl/tasks_rl.csv"
OUT = Path.home() / "data/learnrl/reports/roadmap/tasks_why/B"
MODELS = ["2M", "cool2M", "6M", "fin6M", "12M"]
EARLY, LATE = ["2M", "cool2M"], ["fin6M", "12M"]
BONUS = 7 / 3
RL_POOL_FROM = 1000
LAST_TRAIN = 300

SHORT = {"LiftPot": "lpot", "PickSingleBookFromTable": "pick", "CubeHandover": "cube", "PackBox": "pack",
         "RotateValve": "valve", "StackTwoBlocks": "stack2", "StackSingleBookShelf": "shelf"}
TREND = {"LiftTray": "falling", "PackBox": "falling", "LiftPot": "falling", "PickSingleBookFromTable": "falling",
         "RotateValve": "flat", "CubeHandover": "flat", "StackSingleBookShelf": "flat", "StackTwoBlocks": "rising"}

# task -> flags in env-code order, stage names for the success-closed count ladder (stage k = k flags), budget steps
TASKS = {
    "LiftTray": dict(
        flags=["left hand grasps tray", "right hand grasps tray", "both hold it, tray off table/floor",
               "tray lifted >= 5 cm"],
        stages=["one hand on tray", "both hands on tray", "held clear of the table", "lifted 5 cm"],
        success="all four at the same moment", budget=200),
    "LiftPot": dict(
        flags=["left hand grasps pot", "right hand grasps pot", "pot above success height",
               "above height, upright, both hands"],
        stages=["one hand on pot", "two flags (both hands, or one hand + lifted)", "pot lifted",
                "lifted upright in both hands"],
        success="pot above height, upright, not touching cabinets (grasp not required)", budget=200),
    "PickSingleBookFromTable": dict(
        flags=["book grasped", "grasped, book off counter/floor"],
        stages=["book grasped", "held off the counter"],
        success="held off the counter and raised to z >= 0.77 m", budget=300),
    "CubeHandover": dict(
        flags=["cube grasped", "other hand holds cube", "other hand holds it, cube off table"],
        stages=["cube grasped", "other hand holds it", "other hand holds it in the air"],
        success="first hand let go, cube in the air in the other hand", budget=400),
    "PackBox": dict(
        flags=["left flap grasped", "right flap grasped", "right flap shut", "left flap shut", "both flaps shut"],
        stages=["one flag (usually first flap shut)", "two flags (second flap shut or a flap grip)",
                "three+ flags"],
        success="both flaps shut at the same moment (= flag 5; flap grips not required)", budget=400),
    "RotateValve": dict(
        flags=["valve 1 grasped", "valve 1 turned >= 0.1", "valve 2 grasped", "valve 2 turned >= 0.1"],
        stages=["one valve grasped", "one valve turned", "other valve grasped", "other valve turned"],
        success="both valves turned >= 0.1 at the same moment (grasps not required)", budget=400),
    "StackTwoBlocks": dict(
        flags=["a cube grasped", "both cubes held at once", "cube stacked, top cube off table"],
        stages=["a cube grasped", "two flags (stacked, rarely: both cubes held)"],
        success="stacked and released (no hand holds a cube)", budget=400),
    "StackSingleBookShelf": dict(
        flags=["book grasped", "book lifted", "book touches shelf", "on shelf and released"],
        stages=["book grasped", "book lifted", "book on the shelf (still held)"],
        success="on the shelf and released (= flag 4)", budget=800),
}
NFLAGS = {t: len(v["flags"]) for t, v in TASKS.items()}
NEFF = {t: len(v["stages"]) for t, v in TASKS.items()}
GROUPS = ["bc_test", "bc_warm", "bc", "rl_best", "rl_pool", "rl_last"]


def run_name(task: str, m: str) -> str:
    return f"dsrl4_{m}" if task == "LiftTray" else f"dsrl4t_{SHORT[task]}_{m}"


def jsonl(p: Path) -> list[dict]:
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fresh_slot(e: dict) -> bool:
    return (e.get("timing_s") or {}).get("make_env", 0) > 0


def episode_record(e: dict, n: int) -> dict:
    """Flag count per decision from the rewards; latch decision (1-based) of the k-th flag."""
    r = np.asarray(e["rewards"], float)
    succ = bool(e["success"])
    if succ:
        r[-1] -= BONUS
    inc = np.rint(np.clip(r, 0, None) * n).astype(int)
    cum = np.cumsum(inc)
    count = int(cum[-1]) if len(cum) else 0
    assert abs(count - e["progress"] * n) < 0.02, (e["progress"], count)
    latch = {k: int(np.argmax(cum >= k)) + 1 for k in range(1, count + 1)}
    return dict(success=succ, count=count, decisions=len(r), latch=latch,
                incs=tuple(int(v) for v in inc if v > 0), multi=int(np.sum(inc >= 2)), n_inc=int(np.sum(inc > 0)))


def load_groups(task: str, m: str, rl_max_at: int) -> dict[str, list[dict]]:
    run = run_name(task, m)
    eps = jsonl(DSRL / run / "episodes.jsonl")
    ev = pd.DataFrame(jsonl(DSRL / run / "evals.jsonl"))
    act = ev[(ev.arm == "actor") & (ev.n >= 40)]
    best_round = int(act[act.train_done == rl_max_at]["round"].iloc[0])
    pool_rounds = set(act[act.train_done >= RL_POOL_FROM]["round"].astype(int))
    n = NFLAGS[task]
    g = {k: [] for k in GROUPS}
    train = sorted([e for e in eps if e["mode"] == "train"], key=lambda e: e["index"])
    for e in eps:
        if e["mode"] == "eval" and e["arm"] == "base" and not fresh_slot(e):
            g["bc_test"].append(episode_record(e, n))
        if e["mode"] == "eval" and e["arm"] == "actor":
            if e["round"] == best_round:
                g["rl_best"].append(episode_record(e, n))
            if e["round"] in pool_rounds:
                g["rl_pool"].append(episode_record(e, n))
        if e["mode"] == "train" and e["index"] is not None and e["index"] < 100 and e["actor_decisions"] == 0:
            g["bc_warm"].append(episode_record(e, n))
    g["bc"] = g["bc_test"] + g["bc_warm"]
    g["rl_last"] = [episode_record(e, n) for e in train[-LAST_TRAIN:]]
    g["_train"] = [episode_record(e, n) for e in train]
    return g


def ladder(recs: list[dict], task: str) -> list[dict]:
    """Rows for stage 0 (start) .. n_eff and S: reached, ended there, P(next | this)."""
    ne = NEFF[task]
    N = len(recs)
    succ = np.array([r["success"] for r in recs], bool)
    cnt = np.array([r["count"] for r in recs], int)
    reached = [np.ones(N, bool)] + [(cnt >= k) | succ for k in range(1, ne + 1)] + [succ]
    final = np.where(succ, ne + 1, np.minimum(cnt, ne))
    names = ["start"] + TASKS[task]["stages"] + ["success"]
    rows = []
    for k in range(ne + 2):
        nr = int(reached[k].sum())
        row = dict(stage=k, stage_name=names[k], n=N, n_reached=nr, share_reached=nr / N if N else np.nan,
                   n_end=int((final == k).sum()), share_end=float((final == k).mean()) if N else np.nan)
        if k <= ne:
            npass = int(reached[k + 1].sum())
            lo, hi = wilson(npass, nr)
            row.update(next_name=names[k + 1], n_pass=npass, pass_rate=npass / nr if nr else np.nan,
                       pass_lo=lo, pass_hi=hi)
        rows.append(row)
    return rows


def transitions(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([r for r in rows if "pass_rate" in r])


def bottleneck(rows: list[dict]) -> tuple[int, str, float]:
    t = transitions(rows)
    t = t[t.n_reached >= 5]
    j = t.pass_rate.idxmin()
    return int(t.loc[j, "stage"]), f"{t.loc[j, 'stage_name']} -> {t.loc[j, 'next_name']}", float(t.loc[j, "pass_rate"])


def two_prop(k1, n1, k2, n2):
    if min(n1, n2) == 0:
        return np.nan
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return float(2 * stats.norm.sf(abs(k1 / n1 - k2 / n2) / se))


def rho_order(v: list[float]) -> float:
    """Spearman correlation of a stage's rate with the models' BC-training order (NaN if the rate is constant)."""
    v = np.asarray(v, float)
    if np.nanstd(v) == 0:
        return np.nan
    return float(stats.spearmanr(np.arange(len(v)), v).statistic)


def main():
    tab = pd.read_csv(TABLE)
    stage_rows, cell_rows, timing_rows, trend_rows, pat_rows = [], [], [], [], []
    store = {}
    for task in TASKS:
        for m in MODELS:
            t = tab[(tab.task == task) & (tab.model == m)].iloc[0]
            g = load_groups(task, m, int(t.rl_max_at))
            store[(task, m)] = g
            cell = dict(task=task, model=m, run=run_name(task, m), trend=TREND[task], base=t.base, rl=t.rl,
                        rl_max=t.rl_max, rl_max_at=int(t.rl_max_at), gain_max=t.rl_max - t.base, reach05=t.reach05)
            for grp in GROUPS:
                recs = g[grp]
                rows = ladder(recs, task)
                for r in rows:
                    stage_rows.append(dict(task=task, model=m, group=grp, **r))
                if grp in ("bc", "rl_pool", "rl_best", "bc_warm"):
                    k, name, rate = bottleneck(rows)
                    cell.update({f"{grp}_n": len(recs), f"{grp}_success": np.mean([r["success"] for r in recs]),
                                 f"{grp}_bottleneck": name, f"{grp}_bottleneck_stage": k,
                                 f"{grp}_bottleneck_rate": rate})
                    ends = pd.Series([r["share_end"] for r in rows[:-1]], index=[r["stage"] for r in rows[:-1]])
                    cell[f"{grp}_modal_fail_stage"] = int(ends.idxmax())
                # timing
                for k in range(1, NFLAGS[task] + 1):
                    lat = [r["latch"][k] for r in recs if r["count"] >= k]
                    timing_rows.append(dict(task=task, model=m, group=grp, k=k, n=len(recs), n_reached=len(lat),
                                            latch_median=float(np.median(lat)) if lat else np.nan,
                                            latch_q25=float(np.percentile(lat, 25)) if lat else np.nan,
                                            latch_q75=float(np.percentile(lat, 75)) if lat else np.nan))
                sd = [r["decisions"] for r in recs if r["success"]]
                timing_rows.append(dict(task=task, model=m, group=grp, k="success", n=len(recs), n_reached=len(sd),
                                        latch_median=float(np.median(sd)) if sd else np.nan,
                                        latch_q25=float(np.percentile(sd, 25)) if sd else np.nan,
                                        latch_q75=float(np.percentile(sd, 75)) if sd else np.nan,
                                        decisions_mean=float(np.mean([r["decisions"] for r in recs]))))
            # warm-up signal density
            w = g["bc_warm"]
            ne = NEFF[task]
            cell["warm_n"] = len(w)
            cell["warm_success_n"] = int(sum(r["success"] for r in w))
            cell["warm_success"] = cell["warm_success_n"] / len(w)
            for k in range(1, ne + 1):
                cell[f"warm_reach{k}"] = float(np.mean([(r["count"] >= k) or r["success"] for r in w]))
            cell["warm_any_flag"] = float(np.mean([r["count"] >= 1 for r in w]))
            cell["warm_mean_progress"] = float(np.mean([r["count"] / NFLAGS[task] for r in w]))
            tr = g["_train"]
            cell["train_first500_success"] = float(np.mean([r["success"] for r in tr[:500]]))
            cell["train_first500_success_n"] = int(sum(r["success"] for r in tr[:500]))
            # reach of the RL bottleneck's 'next' stage in warm-up
            kb = cell["rl_pool_bottleneck_stage"]
            cell["warm_pass_rl_bottleneck"] = float(np.mean(
                [r["success"] if kb + 1 > ne else ((r["count"] >= kb + 1) or r["success"]) for r in w]))
            # multi-flag increments
            for grp in ("bc", "rl_pool"):
                ni = sum(r["n_inc"] for r in g[grp])
                cell[f"{grp}_multi_flag_share"] = sum(r["multi"] for r in g[grp]) / ni if ni else np.nan
                cell[f"{grp}_decisions_mean"] = float(np.mean([r["decisions"] for r in g[grp]]))
            cell_rows.append(cell)
        # increment patterns (all episodes of the 5 runs' eval + train), success vs failure
        pats = {}
        for m in MODELS:
            for grp in ("bc", "rl_pool"):
                for r in store[(task, m)][grp]:
                    key = (grp, " ".join(map(str, r["incs"])) or "-", r["success"])
                    pats[key] = pats.get(key, 0) + 1
        for (grp, p, s), c in pats.items():
            pat_rows.append(dict(task=task, group=grp, increments=p, success=s, n=c))

    st = pd.DataFrame(stage_rows)
    cells = pd.DataFrame(cell_rows)
    tim = pd.DataFrame(timing_rows)
    pats = pd.DataFrame(pat_rows)
    tot = pats.groupby(["task", "group"]).n.transform("sum")
    pats["share"] = pats.n / tot
    pats = pats.sort_values(["task", "group", "n"], ascending=[True, True, False])

    # stage trends across models: per transition, rate per model, late minus early, share of log-success change
    for task in TASKS:
        for grp in ("bc", "rl_pool", "rl_best"):
            s = st[(st.task == task) & (st.group == grp) & st.pass_rate.notna()]
            pooled = {}
            for lab, ms in (("early", EARLY), ("late", LATE)):
                q = s[s.model.isin(ms)].groupby("stage")[["n_reached", "n_pass"]].sum()
                pooled[lab] = q
            ds = {}
            for lab in ("early", "late"):
                q = pooled[lab]
                ds[lab] = float(np.log(max(q.n_pass.iloc[-1], 0.5) / q.n_reached.iloc[0]))
            dlog_total = ds["late"] - ds["early"]
            for k in sorted(s.stage.unique()):
                row = dict(task=task, trend=TREND[task], group=grp, stage=int(k),
                           transition=f"{s[s.stage == k].stage_name.iloc[0]} -> {s[s.stage == k].next_name.iloc[0]}")
                for m in MODELS:
                    q = s[(s.model == m) & (s.stage == k)].iloc[0]
                    row[f"rate_{m}"] = q.pass_rate
                    row[f"n_{m}"] = int(q.n_reached)
                e, l = pooled["early"].loc[k], pooled["late"].loc[k]
                re_, rl_ = e.n_pass / e.n_reached if e.n_reached else np.nan, l.n_pass / l.n_reached if l.n_reached else np.nan
                row.update(rate_early=re_, rate_late=rl_, late_minus_early=rl_ - re_,
                           p_late_vs_early=two_prop(l.n_pass, l.n_reached, e.n_pass, e.n_reached),
                           dlog=float(np.log(max(rl_, 1e-3)) - np.log(max(re_, 1e-3))),
                           dlog_success_total=dlog_total,
                           rho_model_order=rho_order([row[f"rate_{m}"] for m in MODELS]))
                trend_rows.append(row)
    tr = pd.DataFrame(trend_rows)
    tr["share_of_dlog"] = tr.dlog / tr.dlog_success_total

    # timing pooled over the 5 models (BC = bc, RL = rl_pool), decision index (1-based) at which the k-th flag latched
    tp_rows, order_rows = [], []
    for task in TASKS:
        budget_dec = math.ceil(TASKS[task]["budget"] / 8)
        for grp in ("bc", "rl_pool"):
            recs = [r for m in MODELS for r in store[(task, m)][grp]]
            row = dict(task=task, group=grp, n=len(recs), budget_decisions=budget_dec,
                       decisions_mean=float(np.mean([r["decisions"] for r in recs])),
                       decisions_mean_fail=float(np.mean([r["decisions"] for r in recs if not r["success"]] or [np.nan])),
                       success_decision_median=float(np.median([r["decisions"] for r in recs if r["success"]] or [np.nan])))
            for k in range(1, NFLAGS[task] + 1):
                lat = [r["latch"][k] for r in recs if r["count"] >= k]
                row[f"flag{k}_n"] = len(lat)
                row[f"flag{k}_median"] = float(np.median(lat)) if lat else np.nan
            ni = sum(r["n_inc"] for r in recs)
            row["multi_flag_increment_share"] = sum(r["multi"] for r in recs) / ni if ni else np.nan
            tp_rows.append(row)
            # flag order / sequentiality evidence
            n = NFLAGS[task]
            succ = [r for r in recs if r["success"]]
            allf = [r for r in recs if r["count"] == n]
            order_rows.append(dict(
                task=task, group=grp, n_flags=n, n_eff=NEFF[task], n=len(recs), n_success=len(succ),
                success_with_all_flags=np.mean([r["count"] == n for r in succ]) if succ else np.nan,
                success_flag_count_min=min(r["count"] for r in succ) if succ else np.nan,
                n_all_flags=len(allf), p_success_given_all_flags=np.mean([r["success"] for r in allf]) if allf else np.nan,
                success_latch_same_decision=np.mean([r["latch"].get(r["count"], 0) == r["decisions"] for r in succ
                                                     if r["count"] > 0]) if succ else np.nan,
                multi_flag_increment_share=row["multi_flag_increment_share"]))
    pd.DataFrame(tp_rows).to_csv(OUT / "timing_pooled.csv", index=False)
    pd.DataFrame(order_rows).to_csv(OUT / "flag_order.csv", index=False)

    cells["headroom_closed"] = cells.gain_max / (1 - cells.base)
    st.to_csv(OUT / "stages_per_cell.csv", index=False)
    cells.to_csv(OUT / "cells.csv", index=False)
    tim.to_csv(OUT / "timing.csv", index=False)
    tr.to_csv(OUT / "stage_trends.csv", index=False)
    pats.to_csv(OUT / "patterns.csv", index=False)

    # headline numbers
    summ = {}
    for x in ("warm_success", "warm_mean_progress", "train_first500_success", "warm_pass_rl_bottleneck", "base"):
        for y in ("gain_max", "headroom_closed", "rl_max"):
            ok = cells[[x, y]].dropna()
            summ[f"spearman_{y}_vs_{x}"] = float(stats.spearmanr(ok[x], ok[y]).statistic)
            summ[f"spearman_{y}_vs_{x}_p"] = float(stats.spearmanr(ok[x], ok[y]).pvalue)
            dm = cells.assign(xd=cells[x] - cells.groupby("task")[x].transform("mean"),
                              yd=cells[y] - cells.groupby("task")[y].transform("mean"))
            summ[f"within_task_pearson_{y}_vs_{x}"] = float(stats.pearsonr(dm.xd, dm.yd).statistic)
    # warm-up vs test: same BC model, different scenes
    summ["warm_minus_test_success_mean"] = float((cells.bc_warm_success - (cells.base)).mean())
    summ["cells_warm_success_le_5pct"] = cells[cells.warm_success <= 0.05][
        ["task", "model", "warm_success_n", "warm_n", "base", "rl_max", "gain_max"]].to_dict("records")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: v for k, v in summ.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
