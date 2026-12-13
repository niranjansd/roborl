"""E5 RL phase and controls: DSRL v4 on the 1M-sample models of each chunk length, and the executed-length controls.

    python3 -I reports/followups/e5/plots_e5_rl.py      # from the roborl folder (system python: matplotlib + pandas)

Reads
  ~/data/learnrl/dsrl/dsrl5_h<H>/{episodes,evals}.jsonl     DSRL v4 (Monte-Carlo critic) on LiftTray, 3,000 attempts,
      synced from $ROBORL_S3/vla/dsrl/dsrl5_h<H>/ without ckpt/. The discount per decision is 0.99^(k/8): the same
      per-second discount as E2 (0.78 at the 200-step budget for every chunk length).
  ~/data/learnrl/vla_eval/<run>_eval40_k<k>/summary.json     the 320-scene scores, including the controls (k = 2 for
      every predicted length; H = 2 at k = 1)
Writes PNGs (13 x 5.5 in at 130 dpi) to ~/data/learnrl/reports/followups/e5/ and results/e5_rl_summary.csv,
results/e5_controls.csv. Runs still in progress are plotted as far as they got; titles are computed from the data.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RES = HERE / "results"
DSRL = Path.home() / "data/learnrl/dsrl"
FIG = Path.home() / "data/learnrl/reports/followups/e5"
EVAL_DIRS = (REPO / "results/eval", Path.home() / "data/learnrl/vla_eval")
HZ = 20
TASKS = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve")
RL = [(30, 8, "dsrl5_h30"), (20, 10, "dsrl5_h20"), (10, 5, "dsrl5_h10"), (5, 2, "dsrl5_h5")]  # (H, k, run)
RUN = {30: "nano_ea_1M_cos", 20: "nano_h20_1M", 10: "nano_h10_1M", 5: "nano_h5_1M", 2: "nano_h2_1M", 1: "nano_h1_1M"}
COLOR = {30: "#0e3d7e", 20: "#257de0", 10: "#84b9f3", 5: "#f47230"}
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
WINDOW = 200  # training attempts per point of the rolling success

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.dpi": 130, "lines.linewidth": 2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
})


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def title(fig, line1: str, line2: str = ""):
    fig.text(0.01, 0.985, line1, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    if line2:
        fig.text(0.01, 0.925, line2, ha="left", va="top", fontsize=14.5, color=INK2)


def finish(fig, name: str, top: float = 0.84):
    fig.tight_layout(rect=(0, 0, 1, top))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    print("wrote", FIG / name)


def sec(h: int) -> str:
    return f"{h / HZ:g} s"


def label(h: int, k: int) -> str:
    return f"{sec(h)} chunk (H = {h}, runs {k})"


def jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut by a mid-run sync
            pass
    return out


def spread_labels(ax, items, gap=8.0):
    """Direct labels at line ends, pushed apart vertically (gap in data units) so they never overlap."""
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _, y, _, _ in items:
        ys.append(y if not ys else max(y, ys[-1] + gap))
    for (x, y, text, c), yl in zip(items, ys):
        ax.annotate(text, (x, y), xytext=(x, yl), textcoords="data", xycoords="data", va="center", ha="left",
                    color=c, fontsize=13, fontweight="bold", annotation_clip=False)


def load_run(name: str) -> dict | None:
    eps = jsonl(DSRL / name / "episodes.jsonl")
    if not eps:
        return None
    ev = pd.DataFrame([e for e in eps if e["mode"] == "eval"])
    tr = pd.DataFrame([e for e in eps if e["mode"] == "train"])
    if len(tr):
        tr = tr.sort_values("train_done").reset_index(drop=True)
    st, cf = DSRL / name / "status.json", DSRL / name / "config.json"
    every = int((json.loads(cf.read_text()).get("cfg") or {}).get("eval_every", 500)) if cf.exists() else 500
    return dict(eval=ev, train=tr, status=json.loads(st.read_text()) if st.exists() else {}, every=every)


def rounds(ev: pd.DataFrame) -> pd.DataFrame:
    """Success per evaluation round and arm; round 0's 'base' is the BC policy alone (random noise)."""
    if not len(ev):
        return pd.DataFrame(columns=["round", "arm", "success", "n", "train_done"])
    return ev.groupby(["round", "arm"]).agg(success=("success", "mean"), n=("success", "size"),
                                            train_done=("train_done", "max")).reset_index()


def at_round(ev: pd.DataFrame, rnd: int) -> float:
    """Actor test success in evaluation round rnd (taken after rnd x eval_every training attempts; 0: BC alone)."""
    g = rounds(ev)
    a = g[(g.arm == "actor") & (g["round"] == rnd)] if rnd else g[(g["round"] == 0) & (g.arm == "base")]
    return float(a.success.iloc[0]) if len(a) else np.nan


def attempts_to(tr: pd.DataFrame, level: float) -> float:
    """Training attempts until the rolling success of the last WINDOW attempts first reaches level (nan: never)."""
    if len(tr) < WINDOW:
        return np.nan
    s = tr.success.astype(float).rolling(WINDOW, min_periods=WINDOW).mean().to_numpy()
    hit = np.flatnonzero(s >= level)
    return float(tr.train_done.iloc[hit[0]]) if len(hit) else np.nan


def read_eval(name: str) -> dict | None:
    for root in EVAL_DIRS:
        p = root / name / "summary.json"
        if p.exists():
            fam = json.loads(p.read_text()).get("per_family", {})
            if all(t in fam for t in TASKS):
                return dict(success=float(np.mean([fam[t]["success"] for t in TASKS])), n=40 * len(TASKS),
                            **{t: float(fam[t]["success"]) for t in TASKS})
    return None


# ------------------------------------------------------------------------------------------------------------- 1
def fig_curves(runs: dict) -> list[dict]:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5))
    rows, ends = [], []
    for H, k, name in RL:
        r = runs.get(name)
        if r is None:
            continue
        c = COLOR[H]
        g = rounds(r["eval"])
        base = g[(g["round"] == 0) & (g.arm == "base")]
        if not len(base):
            continue
        act = g[g.arm == "actor"].sort_values("round")
        tr = r["train"]
        # a test runs after round x eval_every attempts, or after the last attempt if training stopped short of that
        xs = np.r_[0, np.minimum(act["round"].to_numpy() * r["every"], len(tr) if len(tr) else np.inf)]
        ys = 100 * np.r_[base.success.iloc[0], act.success.to_numpy()]
        ax.plot(xs, ys, "-o", color=c, ms=7, zorder=3)
        ends.append((xs[-1], ys[-1], sec(H), c))
        if len(tr) >= WINDOW:
            bx.plot(tr.train_done, 100 * tr.success.astype(float).rolling(WINDOW, min_periods=WINDOW).mean(), color=c)
        bc = r["eval"][r["eval"].arm == "base"]  # BC alone, tested before (round 0) and after (last round)
        tail = act.tail(2)
        dec = tr.decisions.to_numpy() if len(tr) and "decisions" in tr else np.array([np.nan])
        rows.append(dict(H=H, k=k, run=name, attempts=int(xs[-1]), n_train=int(len(tr)), every=r["every"],
                         last_round=int(act["round"].max()) if len(act) else 0, bc_success=float(bc.success.mean()),
                         bc_n=int(len(bc)), rl_success=float(tail.success.mean()) if len(tail) else np.nan,
                         rl_n=int(tail.n.sum()) if len(tail) else 0, attempts_to_80=attempts_to(tr, 0.8),
                         decisions_first200=float(np.mean(dec[:200])), decisions_last200=float(np.mean(dec[-200:])),
                         phase=r["status"].get("phase"), decisions_per_s=r["status"].get("decisions_per_s")))
    if ends:
        spread_labels(ax, [(max(e[0] for e in ends) + 120, y, t, c) for _, y, t, c in ends])
    ax.set_xlim(-150, 3900)
    ax.set_ylim(0, 105)
    ax.set_xlabel("training attempts (episodes)")
    ax.set_ylabel("success on the 40 test scenes (%)")
    ax.set_title("Tests every 500 attempts, 40 scenes each (±15 pts)", fontsize=14, color=INK2)
    bx.set_ylim(0, 105)
    bx.set_xlim(-150, 3300)
    bx.set_xlabel("training attempts (episodes)")
    bx.set_ylabel(f"success, last {WINDOW} attempts (%)")
    bx.set_title("Training attempts (with exploration)", fontsize=14, color=INK2)
    tested = [r for r in rows if np.isfinite(r["rl_success"])]
    rnd = min((r["last_round"] for r in tested), default=0)  # the last test every tested run has reached
    common = rnd * (tested[0]["every"] if tested else 500)
    at = {r["H"]: at_round(runs[r["run"]]["eval"], rnd) for r in tested}
    for r in rows:
        r[f"success_at_common"] = at.get(r["H"], np.nan)
        r["common_attempts"] = common
    finished = all(r["phase"] == "done" for r in rows) and len(rows) == len(RL)
    done = [r for r in rows if r["phase"] == "done"]
    running = [r for r in rows if r["phase"] != "done"]
    if done:
        short = [r for r in done if r["attempts"] < 3000]
        line1 = ("After RL, LiftTray tests end at "
                 + ", ".join(f"{100 * r['rl_success']:.0f}% ({sec(r['H'])})" for r in done))
        line2 = ("Mean of the last two tests (80 episodes); BC alone "
                 + ", ".join(f"{100 * r['bc_success']:.0f}%" for r in rows)
                 + "".join(f"; the {sec(r['H'])} run stopped at {r['attempts']:,} attempts" for r in short)
                 + ("; " + ", ".join(f"{sec(r['H'])} still training ({r['n_train']:,} of 3,000 attempts)"
                                     for r in running) if running else ""))
    elif tested:
        line1 = (("After" if finished else "So far: after") + f" {common:,} attempts, RL lifts LiftTray to "
                 + ", ".join(f"{100 * at[r['H']]:.0f}% ({sec(r['H'])})" for r in tested))
        untested = [r for r in rows if not np.isfinite(r["rl_success"])]
        line2 = "From BC alone: " + ", ".join(f"{100 * r['bc_success']:.0f}% ({sec(r['H'])})" for r in rows) + (
            "; " + ", ".join(f"the {sec(r['H'])} run has no test yet ({r['n_train']:,} attempts)" for r in untested)
            if untested else "")
    else:
        line1, line2 = "DSRL by chunk length (runs in progress)", "LiftTray, DSRL v4, same discount per second"
    title(fig, line1, line2)
    finish(fig, "fig_e5_rl_curves.png")
    return rows


# ------------------------------------------------------------------------------------------------------------- 2
def fig_summary(rows: list[dict]):
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("H", ascending=False).reset_index(drop=True)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
    x = np.arange(len(df))
    for col, n_col, lab, c, m, dx in (("bc_success", "bc_n", "BC alone", GREY, "s", -0.08),
                                      ("rl_success", "rl_n", "BC + DSRL (last two tests)", "#257de0", "o", 0.08)):
        ok = (df.phase == "done") | (col == "bc_success")
        for xi, (p, n, keep) in enumerate(zip(df[col], df[n_col], ok)):
            if np.isfinite(p) and n and keep:
                lo, hi = wilson(p, int(n))
                ax.errorbar(xi + dx, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt=m, color=c, ms=11,
                            mec="white", mew=1.5, elinewidth=1.4, capsize=0, zorder=3)
        ax.plot((x + dx)[ok.to_numpy()], 100 * df[col][ok], "-", color=c, alpha=0.5, zorder=2)
        last = df[col][ok].last_valid_index()
        if last is not None:
            ax.annotate(lab, (x[last] + dx + 0.1, 100 * df[col][last]), va="center", ha="left", color=c, fontsize=13,
                        fontweight="bold", annotation_clip=False)
    ax.set_xticks(x, [sec(h) for h in df.H])
    ax.set_xlim(-0.4, len(df) + 0.9)
    ax.set_ylim(0, 105)
    ax.set_xlabel("predicted chunk")
    ax.set_ylabel("LiftTray success (%), 95% intervals")
    w = 0.38
    bx.bar(x - w / 2, df.decisions_first200, w, color=GREY, label="first 200 attempts")
    bx.bar(x + w / 2, df.decisions_last200, w, color="#257de0", label="last 200 attempts")
    for xi, (a, b) in enumerate(zip(df.decisions_first200, df.decisions_last200)):
        for xx, v in ((xi - w / 2, a), (xi + w / 2, b)):
            if np.isfinite(v):
                bx.annotate(f"{v:.0f}", (xx, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=12)
    bx.set_xticks(x, [sec(h) for h in df.H])
    bx.set_xlabel("predicted chunk")
    bx.set_ylabel("decisions per attempt")
    bx.legend(frameon=False, loc="upper left")
    bx.set_title("What RL must assign credit across", fontsize=14, color=INK2)
    gains = [(r.H, r.rl_success - r.bc_success) for r in df.itertuples() if np.isfinite(r.rl_success)]
    for r in df[df.phase != "done"].itertuples():
        xi = int(np.where(df.H == r.H)[0][0])
        ax.annotate(f"RL still\ntraining\n({r.n_train:,} of\n3,000)", (xi, 60), ha="center", va="center", fontsize=12,
                    color=INK2)
    if not all(df.phase == "done") or len(df) < len(RL):
        done = df[df.phase == "done"]
        title(fig, "RL ends at " + ", ".join(f"{100 * r.rl_success:.0f}% ({sec(r.H)})" for r in done.itertuples())
              + "; shorter chunks mean more decisions",
              "Left: BC alone (rounds 0 and 6) and BC + DSRL (last two tests), 80 episodes each; "
              + ", ".join(f"{sec(r.H)} still training" for r in df[df.phase != 'done'].itertuples()))
    elif gains:
        sh = df.loc[df.H.idxmin()]  # the shortest chunk, against the rest
        rest = df[df.H != sh.H]
        r_lo, r_hi = sh.decisions_last200 / rest.decisions_last200.max(), sh.decisions_last200 / rest.decisions_last200.min()
        cut = "".join(f" ({sec(r.H)}: {r.attempts:,})" for r in df.itertuples() if r.attempts < 3000)
        cut_bc = "".join(f" ({sec(r.H)}: {r.bc_n})" for r in df.itertuples() if r.bc_n != 80)
        title(fig, f"RL lifts {rest.H.min() / HZ:g}–{sec(rest.H.max())} chunks to {100 * rest.rl_success.min():.0f}–"
              f"{100 * rest.rl_success.max():.0f}%; {sec(sh.H)} chunks, with {r_lo:.0f}–{r_hi:.0f}× more decisions, "
              f"end at {100 * sh.rl_success:.0f}%",
              f"LiftTray, DSRL v4, 3,000 attempts{cut}; BC + DSRL: last two tests, 80 episodes; BC alone: 80{cut_bc}")
    finish(fig, "fig_e5_rl_summary.png")


# ------------------------------------------------------------------------------------------------------------- 3
def fig_controls() -> pd.DataFrame:
    rows = []
    for H in (30, 20, 10, 5, 2, 1):
        half = {30: 8, 20: 10, 10: 5, 5: 2, 2: 2, 1: 1}[H]
        for k in sorted({half, 2, 1}):
            if k > H:
                continue
            name = f"{RUN[H]}_eval40" if (H, k) == (30, 8) else f"{RUN[H]}_eval40_k{k}"
            e = read_eval(name)
            if e:
                rows.append(dict(H=H, k=k, eval=name, design="half the chunk" if k == half else "control", **e))
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    fig, ax = plt.subplots(figsize=(13, 5.5))
    order = [30, 20, 10, 5, 2, 1]
    xpos = {h: i for i, h in enumerate(order)}
    series = [("runs half its chunk (E5 as designed)", df[df.design == "half the chunk"], GREY, "s", 0.0),
              ("runs 2 steps (0.1 s), every length", df[df.k == 2], "#257de0", "o", -0.06),
              ("runs 1 step (0.05 s)", df[df.k == 1], "#f47230", "D", 0.06)]
    ends = []
    for lab, d, c, m, dx in series:
        d = d.sort_values("H", ascending=False)
        if not len(d):
            continue
        xs = np.array([xpos[h] for h in d.H]) + dx
        ax.plot(xs, 100 * d.success, "-", color=c, alpha=0.5, zorder=2)
        for xi, p, n in zip(xs, d.success, d.n):
            lo, hi = wilson(p, int(n))
            ax.errorbar(xi, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt=m, color=c, ms=10, mec="white",
                        mew=1.5, elinewidth=1.2, capsize=0, zorder=3)
        ax.plot([], [], m + "-", color=c, ms=10, mec="white", label=lab)
    ax.legend(frameon=False, loc="upper right", fontsize=13.5)
    ax.set_xticks(range(len(order)), [sec(h) if h > 1 else "one action" for h in order])
    ax.set_xlim(-0.3, len(order) - 0.4)
    ax.set_ylim(0, max(35, 100 * df.success.max() + 8))
    ax.set_xlabel("predicted chunk (all trained on the same 1M samples)")
    ax.set_ylabel("success, 8 tasks × 40 scenes (%)")
    k2 = df[df.k == 2].set_index("H").success
    have = set(zip(df.H, df.k))
    pending = [f"{sec(h)} at k = {k}" for h, k in ((20, 2), (10, 2), (2, 1)) if (h, k) not in have]
    if not pending and 2 in k2:
        des = df[df.design == "half the chunk"].set_index("H").success
        ctl = {h: (df[(df.H == h) & (df.k == (1 if h == 2 else 2))].success.iloc[0] - des[h])
               for h in (30, 20, 10, 2) if h in des and len(df[(df.H == h) & (df.k == (1 if h == 2 else 2))])}
        best = k2[[h for h in k2.index if h >= 10]]
        title(fig, f"At the same replanning rate, 0.5–1.5 s chunks score {100 * best.min():.0f}–{100 * best.max():.0f}%; "
              f"0.1 s chunks {100 * k2[2]:.0f}%",
              (f"Blue: all replan every 0.1 s. Replanning more often than designed: "
               f"{100 * min(ctl.values()):+.0f} to {100 * max(ctl.values()):+.0f} points per model (paired noise ±6.6)").replace("-", "−"))
    elif 30 in k2 and 2 in k2:
        title(fig, f"At the same 0.1 s between decisions, predicting 1.5 s ahead scores {100 * k2[30]:.0f}% "
              f"and 0.1 s ahead {100 * k2[2]:.0f}%",
              "Executed-length controls: what predicting further buys, with how often the policy replans held fixed"
              + (f" ({', '.join(pending)} still running)" if pending else ""))
    else:
        title(fig, "Executed-length controls (in progress)", "each model at k = 2 and the designed k")
    finish(fig, "fig_e5_controls.png")
    return df


def main():
    runs = {name: load_run(name) for _, _, name in RL}
    runs = {k: v for k, v in runs.items() if v is not None}
    print("runs:", ", ".join(f"{k} ({len(v['train'])} attempts, {v['status'].get('phase')})" for k, v in runs.items()))
    rows = fig_curves(runs)
    fig_summary(rows)
    ctl = fig_controls()
    RES.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(RES / "e5_rl_summary.csv", index=False, float_format="%.4f")
        print(pd.DataFrame(rows).to_string())
    if len(ctl):
        ctl.to_csv(RES / "e5_controls.csv", index=False, float_format="%.4f")
        print(ctl[["H", "k", "eval", "design", "success"]].to_string())


if __name__ == "__main__":
    main()
