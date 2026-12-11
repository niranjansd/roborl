"""E5 x E3: the noise-to-action probe on the chunk-length models (what one RL decision can change). CPU only, $0.

    python3 -I reports/followups/e5/probe_e5.py      # from the roborl folder (system python: numpy, scipy, matplotlib)

Reads vla/noise_probe.py's outputs for the same 36 LiftTray states (12 recorded episodes of the 12M run x start,
pre-grasp, pre-lift) and the same seeded noise set (128 noises + zero):
  ~/data/learnrl/reports/followups/e3_e5/      the five E5 models (H = 20, 10, 5, 2, 1; 1M samples each)
  ~/data/learnrl/reports/followups/e3_e5_ref/  E(a): H = 30, the same recipe and 1M samples (the reference)
Each model is read at its own executed length k (what one decision runs before the policy looks again; the eval's
replan: 8, 10, 5, 2, 2, 1). Per state and model:
  reach@k   mean pairwise distance (mm) between the 128 commanded fingertip points after k steps, both hands averaged:
            how far apart one decision can put the hands
  reach@1   the same after one step (0.05 s), for every model: diversity per unit time
  gain@k    share of the 128 noises whose k executed steps newly reach a sub-goal (one decision's success rate)
  first-decision effect (continuations): 4 first noises x 2 continuation seeds per pre-grasp / pre-lift state of 6
            episodes; the first noise's chunk runs k steps, then the episode closes the loop with seeded noise.
            between = variance over first noises of their success (mean of the 2 seeds), within = mean variance over
            seeds; effect = between - within / 2 (the part of the outcome the first decision sets), pooled over states
Writes PNGs to ~/data/learnrl/reports/followups/e5/ and results/e5_probe.csv.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
D = Path.home() / "data/learnrl/reports/followups"
FIG = D / "e5"
MODELS = [  # (tag, data dir, H, k)
    ("nano_ea_1M_cos__ckpt_001000k", D / "e3_e5_ref", 30, 8),
    ("nano_h20_1M__ckpt_001000k", D / "e3_e5", 20, 10),
    ("nano_h10_1M__ckpt_001000k", D / "e3_e5", 10, 5),
    ("nano_h5_1M__ckpt_001000k", D / "e3_e5", 5, 2),
    ("nano_h2_1M__ckpt_001000k", D / "e3_e5", 2, 2),
    ("nano_h1_1M__ckpt_001000k", D / "e3_e5", 1, 1),
]
STAGES = ("start", "pregrasp", "prelift")
STAGE_LABEL = {"start": "start", "pregrasp": "pre-grasp", "prelift": "pre-lift"}
STAGE_COL = {"start": "#9c9c9c", "pregrasp": "#257de0", "prelift": "#f47230"}
N = 128
INK, INK2, GREY = "#191919", "#666666", "#9c9c9c"

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.dpi": 130, "lines.linewidth": 2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
})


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


def reach(tip: np.ndarray, k: int) -> float:
    """tip [K, S + 1, 2, 3] (m): mean pairwise distance after step k, hands averaged, mm."""
    k = min(k, tip.shape[1] - 1)
    return 1000 * float(np.mean([pdist(tip[:, k, a]).mean() for a in range(2)]))


def gained(flags: np.ndarray, k: int) -> np.ndarray:
    k = min(k, flags.shape[1] - 1)
    return (flags[:, k, :4] > flags[:, 0, :4]).any(-1)


def probe_rows() -> list[dict]:
    rows = []
    for tag, data, H, k in MODELS:
        for f in sorted((data / "probe" / tag).glob("LiftTray_s*_*.npz")):
            seed, stage = re.fullmatch(r"LiftTray_s(\d+)_(\w+)", f.stem).groups()
            if stage not in STAGES:
                continue
            z = np.load(f)
            tip, fl = z["base_tip_cmd"].astype(np.float64), z["base_flags"]
            rows.append(dict(tag=tag, H=H, k=k, seed=int(seed), stage=stage, reach_k=reach(tip[:N], k),
                             reach_1=reach(tip[:N], 1), gain_k=float(gained(fl[:N], k).mean()),
                             gain_zero=float(gained(fl[N:N + 1], k)[0])))
    return rows


def cont_rows() -> list[dict]:
    rows = []
    for tag, data, H, k in MODELS:
        for f in sorted((data / "continue" / tag).glob("LiftTray_s*_*.json")):
            seed, stage = re.fullmatch(r"LiftTray_s(\d+)_(\w+)", f.stem).groups()
            d = json.loads(f.read_text())
            M = {}
            for key, v in d.items():
                if v.get("success") is None:
                    continue
                i, s = (int(x) for x in key.split("_"))
                M.setdefault(i, {})[s] = (float(v["success"]), v.get("calls", np.nan))
            full = [m for m in M.values() if len(m) >= 2]
            if len(full) < 2:
                continue
            S = np.array([[m[s][0] for s in sorted(m)][:2] for m in full])  # [noises, 2 seeds]
            calls = np.mean([c for m in full for _, c in m.values()])
            rows.append(dict(tag=tag, H=H, k=k, seed=int(seed), stage=stage, success=float(S.mean()),
                             between=float(S.mean(1).var(ddof=1)), within=float(S.var(1, ddof=1).mean()),
                             calls=float(calls), n=int(S.size)))
    return rows


def agg(rows, key, by=("H", "stage")):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[b] for b in by), []).append(r[key])
    return {g: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, len(v))
            for g, v in out.items()}


def fig_reach(rows):
    if not rows:
        return
    Hs = [m[2] for m in MODELS if any(r["H"] == m[2] for r in rows)]
    kmap = {m[2]: m[3] for m in MODELS}
    x = np.arange(len(Hs))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5))
    for st in STAGES:
        a = agg([r for r in rows if r["stage"] == st], "reach_k")
        g = agg([r for r in rows if r["stage"] == st], "gain_k")
        ys = [a.get((h, st), (np.nan, 0, 0)) for h in Hs]
        ax.errorbar(x, [y[0] for y in ys], yerr=[y[1] for y in ys], fmt="-o", color=STAGE_COL[st], ms=7, capsize=0,
                    label=STAGE_LABEL[st])
        if st != "start":
            gs = [g.get((h, st), (np.nan, 0, 0)) for h in Hs]
            bx.errorbar(x, [100 * y[0] for y in gs], yerr=[100 * y[1] for y in gs], fmt="-o", color=STAGE_COL[st],
                        ms=7, capsize=0, label=STAGE_LABEL[st])
    labels = [f"{h / 20:g} s\nruns {kmap[h]}" for h in Hs]
    for axx in (ax, bx):
        axx.set_xticks(x, labels, fontsize=12.5)
        axx.set_xlabel("predicted chunk (runs k = steps per decision)")
    ax.set_ylabel("spread of hand positions after\none decision (mm, 128 noises)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=13, loc="upper right")
    ax.set_title("How far apart one decision can put the hands", fontsize=14, color=INK2)
    bx.set_ylabel("noises whose one decision reaches\nthe next sub-goal (%)")
    bx.legend(frameon=False, fontsize=13, loc="upper right")
    bx.set_title("One decision's chance of a sub-goal", fontsize=14, color=INK2)
    r30 = agg([r for r in rows if r["stage"] == "pregrasp"], "reach_k")
    msg = ""
    if (30, "pregrasp") in r30 and (1, "pregrasp") in r30:
        msg = (f"pre-grasp: {r30[(30, 'pregrasp')][0]:.0f} mm after one decision of the 1.5 s chunk vs "
               f"{r30[(1, 'pregrasp')][0]:.0f} mm for one action; 12 states per stage, 128 noises, ±1 s.e.")
    title(fig, "Shorter chunks shrink what one RL decision can change", msg)
    finish(fig, "fig_e5_probe_reach.png")


def fig_cont(crows):
    if not crows:
        return
    Hs = [m[2] for m in MODELS if any(r["H"] == m[2] for r in crows)]
    kmap = {m[2]: m[3] for m in MODELS}
    x = np.arange(len(Hs))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5))
    suc, calls = [], []
    for h in Hs:
        rr = [r for r in crows if r["H"] == h]
        v = np.array([r["success"] for r in rr])
        suc.append((100 * v.mean(), 100 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0))
        calls.append(np.mean([r["calls"] for r in rr]))
    ax.bar(x, [m for m, _ in suc], yerr=[e for _, e in suc], color="#257de0", width=0.6,
           error_kw=dict(ecolor=INK2, lw=1.5))
    for xi, (m, e) in zip(x, suc):
        ax.annotate(f"{m:.0f}%", (xi, m + e), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=12.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("task success when the model\ntakes over (%)")
    ax.set_title("Finishing from the same mid-task states", fontsize=14, color=INK2)
    bx.bar(x, calls, color=GREY, width=0.6)
    for xi, c in zip(x, calls):
        bx.annotate(f"{c:.0f}", (xi, c), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=12.5)
    bx.set_ylabel("decisions taken to finish")
    bx.set_title("Decisions an RL agent would have to credit", fontsize=14, color=INK2)
    for axx in (ax, bx):
        axx.set_xticks(x, [f"{h / 20:g} s\nruns {kmap[h]}" for h in Hs], fontsize=12.5)
    n_states = len({(r['seed'], r['stage']) for r in crows})
    ratio = calls[-1] / calls[0]
    title(fig, f"From the same mid-task states, short chunks finish as often, but take up to {ratio:.0f}× more decisions",
          f"{n_states} LiftTray states (pre-grasp and pre-lift), 8 runs each (4 first noises × 2 seeds); ±1 s.e. over states")
    finish(fig, "fig_e5_probe_outcome.png")


def main():
    rows, crows = probe_rows(), cont_rows()
    RES.mkdir(parents=True, exist_ok=True)
    keys = ("H", "k", "stage")
    with open(RES / "e5_probe.csv", "w") as f:
        f.write("H,k,stage,states,reach_k_mm,reach_1_mm,gain_k,gain_zero,cont_states,cont_success,first_effect,calls\n")
        for tag, _, H, k in MODELS:
            for st in STAGES:
                pr = [r for r in rows if r["H"] == H and r["stage"] == st]
                cr = [r for r in crows if r["H"] == H and r["stage"] == st]
                if not pr:
                    continue
                m = lambda xs: float(np.mean(xs)) if xs else float("nan")  # noqa: E731
                line = [H, k, st, len(pr), m([r["reach_k"] for r in pr]), m([r["reach_1"] for r in pr]),
                        m([r["gain_k"] for r in pr]), m([r["gain_zero"] for r in pr]), len(cr),
                        m([r["success"] for r in cr]), m([r["between"] - r["within"] / 2 for r in cr]),
                        m([r["calls"] for r in cr])]
                f.write(",".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in line) + "\n")
    print((RES / "e5_probe.csv").read_text())
    fig_reach(rows)
    fig_cont(crows)


if __name__ == "__main__":
    main()
