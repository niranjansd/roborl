"""E2 figures: DSRL on frozen BC checkpoints of the 12M run (2M early, 6M middle, 12M late), LiftTray.

    python3 -I reports/followups/e2/plots_e2.py      # from the roborl folder (system python: matplotlib + pandas)

Reads ~/data/learnrl/dsrl/<run>/{episodes,learner}.jsonl (synced from $ROBORL_S3/vla/dsrl/<run>/ without ckpt/) for
  dsrl4_<ck>  DSRL v4: Monte-Carlo critic targets (regression on the observed discounted return-to-go)
  dsrl3_<ck>  DSRL v3: TD targets clipped to [0, r_max], 10-critic REDQ, mean - 1 std actor, noise budget
and the 320-scene BC scores of the same checkpoints from results/eval or ~/data/learnrl/vla_eval (E1).
Writes PNGs (13 x 5.5 in at 130 dpi) to ~/data/learnrl/reports/followups/e2/ and results/e2_summary.csv. Runs still
in progress are plotted as far as they got; titles are computed from the data.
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
FIG = Path.home() / "data/learnrl/reports/followups/e2"
EVAL_DIRS = (REPO / "results/eval", Path.home() / "data/learnrl/vla_eval")
CKPTS = ("2M", "6M", "12M")
BC_EVAL = {"2M": "nano_12M_cos_ckpt2M_eval40", "6M": "nano_12M_cos_ckpt6M_eval40", "12M": "nano_12M_cos_eval40"}
CK_LABEL = {"2M": "2M samples (early)", "6M": "6M (middle)", "12M": "12M (late, best BC)"}
CK_COLOR = {"2M": "#84b9f3", "6M": "#257de0", "12M": "#0e3d7e"}
ORANGE, GREY, INK, INK2 = "#f47230", "#9c9c9c", "#191919", "#666666"
GAMMA = 0.99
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


def jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def load_run(name: str) -> dict | None:
    eps = jsonl(DSRL / name / "episodes.jsonl")
    if not eps:
        return None
    ev = pd.DataFrame([e for e in eps if e["mode"] == "eval"])
    tr = pd.DataFrame([e for e in eps if e["mode"] == "train"]).sort_values("train_done").reset_index(drop=True)
    return dict(eval=ev, train=tr, learner=pd.DataFrame(jsonl(DSRL / name / "learner.jsonl")))


def eval_rounds(ev: pd.DataFrame) -> pd.DataFrame:
    """Success per evaluation round of the actor; round 0 is the BC policy (random noise = 'base', zero noise)."""
    g = ev.groupby(["round", "arm"]).agg(success=("success", "mean"), n=("success", "size"),
                                          train_done=("train_done", "max")).reset_index()
    return g


def bc_success(ck: str) -> tuple[float, float] | None:
    """(all 8 tasks, LiftTray) success of the BC checkpoint on the 320-scene benchmark."""
    for root in EVAL_DIRS:
        p = root / BC_EVAL[ck] / "summary.json"
        if p.exists():
            fam = json.loads(p.read_text()).get("per_family", {})
            if fam:
                return float(np.mean([v["success"] for v in fam.values()])), float(fam["LiftTray"]["success"])
    return None


def returns_to_go(rewards: list[float]) -> list[float]:
    g, out = 0.0, []
    for r in reversed(rewards):
        g = r + GAMMA * g
        out.append(g)
    return out[::-1]


def observed_value(tr: pd.DataFrame, t_edges: np.ndarray) -> np.ndarray:
    """Mean discounted return-to-go of the training transitions collected up to each learner time (the target an
    unbiased critic would match on replayed data)."""
    rows = [(e.t, g) for e in tr.itertuples() for g in returns_to_go(e.rewards)]
    ts = np.array([r[0] for r in rows])
    gs = np.array([r[1] for r in rows])
    return np.array([gs[ts <= t].mean() if (ts <= t).any() else np.nan for t in t_edges])


def spread_labels(ax, items, gap=8.0):
    """Direct labels at line ends, pushed apart vertically (gap in data units) so they never overlap."""
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _, y, _, _ in items:
        ys.append(y if not ys else max(y, ys[-1] + gap))
    for (x, y, text, c), yl in zip(items, ys):
        ax.annotate(text, (x, y), xytext=(x, yl), textcoords="data", xycoords="data", va="center", ha="left",
                    color=c, fontsize=13, fontweight="bold", annotation_clip=False)


# ------------------------------------------------------------------------------------------------------------- 1
def fig_curves(runs: dict):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1, 1]))
    finals, ends = {}, []
    for ck in CKPTS:
        r = runs.get(f"dsrl4_{ck}")
        if r is None:
            continue
        c = CK_COLOR[ck]
        g = eval_rounds(r["eval"])
        base = g[(g["round"] == 0) & (g.arm == "base")].iloc[0]
        act = g[g.arm == "actor"].sort_values("round")
        xs = np.r_[0, act.train_done.to_numpy()]
        ys = 100 * np.r_[base.success, act.success.to_numpy()]
        ax.plot(xs, ys, "-o", color=c, ms=7, zorder=3)
        ends.append((xs[-1], ys[-1], CK_LABEL[ck], c))
        base_all = float(r["eval"][r["eval"].arm == "base"].success.mean())  # BC alone: tested before and after
        finals[ck] = (base_all, act.success.tail(2).mean(), int(act.n.tail(2).sum()), int(xs[-1]))
        tr = r["train"]
        s = tr.success.astype(float).rolling(WINDOW, min_periods=WINDOW).mean()
        bx.plot(tr.train_done, 100 * s, color=c)
    xr = max(e[0] for e in ends) + 150 if ends else 0
    spread_labels(ax, [(xr, y, t, c) for _, y, t, c in ends])
    lo, hi = wilson(0.5, 40)
    ax.errorbar([4000], [25], yerr=[[100 * (0.5 - lo)], [100 * (hi - 0.5)]], fmt="none", ecolor=GREY, elinewidth=2,
                capsize=4)
    ax.annotate("95% interval of\none test (40 scenes)", (4000, 25), xytext=(-10, 0), textcoords="offset points",
                ha="right", va="center", fontsize=12, color=INK2)
    ax.set_xlim(-150, 4300)
    ax.set_ylim(0, 105)
    ax.set_xlabel("training attempts (episodes)")
    ax.set_ylabel("success on the 40 test scenes (%)")
    ax.set_title("Tests every 500 attempts (0 = the BC policy alone)", fontsize=14, color=INK2)
    bx.set_ylim(0, 105)
    bx.set_xlabel("training attempts (episodes)")
    bx.set_ylabel(f"success, last {WINDOW} training attempts (%)")
    bx.set_title("Training attempts (with exploration noise)", fontsize=14, color=INK2)
    if finals:
        best = max(finals, key=lambda k: finals[k][1])
        line2 = "; ".join(f"{k}: {100 * b:.0f}% → {100 * f:.0f}%" for k, (b, f, _, _) in finals.items())
        lo_f, hi_f = min(v[1] for v in finals.values()), max(v[1] for v in finals.values())
        title(fig, f"DSRL lifts all three checkpoints to {100 * lo_f:.0f}–{100 * hi_f:.0f}% on LiftTray; the late one "
              "ends lowest" if best != "12M" else "DSRL lifts all three checkpoints; the late one ends highest",
              f"BC alone (tested before and after, 80) → last two tests (80), v4 critic. {line2}")
    finish(fig, "fig_e2_curves.png")
    return finals


# ------------------------------------------------------------------------------------------------------------- 2
def fig_bc_vs_rl(finals: dict):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(CKPTS))
    rows, ends = [], []
    allt, lift = [], []
    for ck in CKPTS:
        b = bc_success(ck)
        allt.append(np.nan if b is None else b[0])
        lift.append(np.nan if b is None else b[1])
    series = [
        ("BC alone, all 8 tasks (320 scenes)", np.array(allt), GREY, "s", 320),
        ("BC alone, LiftTray (benchmark's 40 scenes)", np.array(lift), ORANGE, "D", 40),
        ("BC alone, LiftTray (DSRL's 40 test scenes, 2 tests)",
         np.array([finals.get(ck, (np.nan,))[0] for ck in CKPTS]), "#8e5cd9", "^", 80),
        ("BC + DSRL, LiftTray (last 2 tests, 80)", np.array([finals.get(ck, (np.nan, np.nan))[1] for ck in CKPTS]),
         "#257de0", "o", 80),
    ]
    for lab, ys, c, m, n in series:
        ax.plot(x, 100 * ys, "-", color=c, alpha=0.5, zorder=2)
        for xi, y in zip(x, ys):
            if np.isfinite(y):
                lo, hi = wilson(y, n)
                ax.errorbar(xi, 100 * y, yerr=[[100 * (y - lo)], [100 * (hi - y)]], fmt=m, color=c, ms=11,
                            mec="white", mew=1.5, elinewidth=1.2, capsize=0, zorder=3)
        ends.append((x[-1] + 0.04, 100 * ys[-1], lab, c))
    for ck, a, l in zip(CKPTS, allt, lift):
        rows.append(dict(ckpt=ck, bc_all=a, bc_lifttray=l, rl_base_round0=finals.get(ck, (np.nan,) * 4)[0],
                         rl_final=finals.get(ck, (np.nan,) * 4)[1], rl_final_n=finals.get(ck, (0, 0, 0, 0))[2],
                         attempts=finals.get(ck, (0, 0, 0, 0))[3]))
    spread_labels(ax, ends, gap=7)
    ax.set_xticks(x, [CK_LABEL[c] for c in CKPTS])
    ax.set_xlim(-0.3, 3.2)
    ax.set_ylim(0, 105)
    ax.set_ylabel("success (%), 95% intervals")
    title(fig, "The best imitation checkpoint is not the best base for RL",
          "BC success rises with training length; success after DSRL does not (v4 critic, LiftTray only)")
    finish(fig, "fig_e2_bc_vs_rl.png")
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "e2_summary.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).to_string())


# ------------------------------------------------------------------------------------------------------------- 3
def fig_v3_vs_v4(runs: dict):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5))
    msg = []
    for ver, ls in (("dsrl3", "--"), ("dsrl4", "-")):
        for ck in CKPTS:
            r = runs.get(f"{ver}_{ck}")
            if r is None:
                continue
            c = CK_COLOR[ck]
            g = eval_rounds(r["eval"])
            base = g[(g["round"] == 0) & (g.arm == "base")].iloc[0]
            act = g[g.arm == "actor"].sort_values("round")
            ax.plot(np.r_[0, act.train_done], 100 * np.r_[base.success, act.success], ls, marker="o", ms=5,
                    color=c, alpha=0.95 if ver == "dsrl4" else 0.8)
            le = r["learner"]
            if len(le):
                obs = observed_value(r["train"], le.t.to_numpy())
                bx.plot(le.train_done, le.q / obs, ls, color=c)
                if ver == "dsrl3":
                    msg.append(float(np.nanmedian((le.q / obs).to_numpy()[len(le) // 2:])))
    ax.plot([], [], "k-", label="v4: Monte-Carlo targets")
    ax.plot([], [], "k--", label="v3: bootstrapped (TD) targets, clipped")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=13)
    ax.set_ylim(0, 105)
    ax.set_xlabel("training attempts")
    ax.set_ylabel("success on the 40 test scenes (%)")
    ax.set_title("Same checkpoints, same budget", fontsize=14, color=INK2)
    bx.axhline(1, color=GREY, lw=1)
    bx.set_xlabel("training attempts")
    bx.set_ylabel("critic's value of replayed data ÷\nreturn those attempts earned")
    bx.set_title("1 = calibrated (colours: 2M light → 12M dark)", fontsize=14, color=INK2)
    title(fig, "Regressing the critic on observed returns is what made DSRL work here",
          f"v3's critic values its own data at {min(msg):.0f}–{max(msg):.0f}× the return it earned (median, second "
          f"half) and its actor degrades; v4's sits at 1" if msg else "")
    finish(fig, "fig_e2_v3_vs_v4.png", top=0.86)


def main():
    runs = {f"{v}_{ck}": load_run(f"{v}_{ck}") for v in ("dsrl3", "dsrl4") for ck in CKPTS}
    runs = {k: v for k, v in runs.items() if v is not None}
    print("runs:", ", ".join(f"{k} ({len(v['train'])} attempts)" for k, v in runs.items()))
    finals = fig_curves(runs)
    fig_bc_vs_rl(finals)
    fig_v3_vs_v4(runs)


if __name__ == "__main__":
    main()
