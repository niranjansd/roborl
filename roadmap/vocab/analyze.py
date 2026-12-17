"""E1.1 + E1.2 analysis: how a frozen action generator divides its noise space among the possible elementary actions
(E1.1, by sampling), and whether the actions it rarely or never samples can still be reached by searching the noise
(E1.2, noise inversion). Roadmap brainstorm 2026-12-12, Phase 1. System python (numpy, scipy, pandas, matplotlib),
CPU, under a minute:

    python3 -I roadmap/vocab/analyze.py --runs <dir>[,<dir>...] --out <dir> [--example FRAME,ARM] [--conv <dir>]

Inputs
  --runs     folders holding probe.py's outputs (its docstring defines them): e11_<run>__<ckpt>.npz (sampling) and/or
             e12_<run>__<ckpt>.npz (inversion), any mix of generators. A generator found in several folders is merged
             frame by frame. Frames whose `done` flag is false are left out everywhere; *.part.npz files are ignored.
  --bundle   frames48.npz (bundle.py): each frame's task and held-out flag; the 4,096 demo first and step-8 actions.
  --metrics  I1's table (roadmap/i1): group, samples seen, BC success on 320 scenes, sample spread; rows with H = 30.
  --rl       E2's DSRL endpoints on LiftTray (80 tries) for the five RL-tested models (reports/followups/e2).

Terms. A situation is one of the bundle's 48 demo frames (8 tasks x 3 held-out + 3 training). An action is one arm's
end-effector move over the chunk's first action (0.05 s), sorted into one of grid.py's 53 reference bins (26
directions x slow/fast, plus hold) or "over" (beyond the demos' range). Secondary horizon: the 0.4 s move at step 8
(one RL decision). The share of the generator's noise that decodes into a bin is that action's probability, estimated
from the n random noises per situation (n = 1,024 in the real run; the same noises for every generator and frame).
Sigma 1 is the generator's own noise distribution (primary); sigma 0.5 is the region DSRL's actor steers in.

E1.1 metrics, per situation x arm, then averaged over frames x arms (all, held-out, training; per task separately):
  D          normalised entropy over the 53 reference bins ("over" excluded): 1 = noise spread evenly, 0 = one action
  eff        effective number of actions, exp(entropy): how many equally likely actions would give the same entropy
  top1/top3  share of all n draws that land in the most likely 1 / 3 reference bins
  bins_hit   reference bins hit by at least one draw; unseen = 53 - bins_hit (probability below about 3/n)
  bins_1pct  reference bins holding at least 1% of the draws
  over       share of draws beyond the reference (|move| >= 60 mm at 0.05 s, >= 350 mm at 0.4 s)
  *_pooled   the same for the draws of all situations pooled per arm: the generator's whole vocabulary, the
             counterpart of the demo vocabulary
  dof_*      per degree of freedom (0.05 s only): normalised entropy of each of the 12 continuous dims over 8 bins of
             equal demo mass (grid.edges_per_dof; the pooled demos score 1 by construction), and of each gripper's
             open/closed command (> 0.5) over 2. dof_pos / dof_rot / dof_grip average the matching dims.
Entropies are plug-in estimates from n draws (biased low by about (bins used - 1) / 2n nats: 0.02 at n = 1,024).
Demo vocabulary: the 4,096 demo first moves (and step-8 moves, padded ones left out) pooled per arm and binned the
same way: bins the demos use at all, bins with >= 1%, D and eff (all demos, held-out demos, training demos).

E1.2 metrics, per noise budget (RMS of the 420 noise numbers <= 0.5: what DSRL can use; unconstrained; any other
budget the probe ran), over situations x arms x the 53 reference targets. The probe first decodes the frame's own E1.1
draws in the budget (sigma 1 for unconstrained, sigma 0.5 kept inside the ball for RMS 0.5); a target one of them
lands on is reached with no search; for every other target Adam searches the noise from the nearest draw.
  coverage         share of targets reached (only fp32-confirmed landings count); also by speed (slow, fast, hold)
                   and held-out / training frames
  coverage_sampled share of targets some candidate draw already lands on (no search needed)
  search_reach     share reached among the targets no draw lands on (n_searched of them): how much of what sampling
                   never shows is improbable rather than absent
  coverage_it25/50 coverage with a quarter / half of the Adam steps: still rising at the end means the misses may be
                   the optimiser's step budget, not absence
  neg_reach        the same for the 6 negative controls at 150 mm (outside the reference: should be about 0). Their
                   bin is "over", which any move >= 60 mm lands in whatever its direction: neg_reach_dir also asks for
                   the control's direction; neg_sampled = controls some draw lands on; neg_max_mm = median longest
                   move found
  it_median / it_q90 / share_it_last   Adam step of the hits the search found (90th percentile; share in the last
                   tenth of the steps)
  coverage_typical reached with noise of ordinary size: found by a draw, or a search hit at RMS <= 1.1
  rms_q10/50/90    RMS of the noise of those hits; share_rms_gt_1_1 = hits needing RMS > 1.1, which a random draw
                   has with probability 0.002 (chi-square, 420 dims)
  err0_mm_unreached / err_mm_unreached / relerr_unreached   over unreached targets: median distance (mm) of the
                   warm start and of the closest move found, and the relative error sqrt(best loss) (the
                   brainstorm's "minimum reconstruction error")
Consistency check: at the unconstrained budget the probe's candidates are exactly E1.1's sigma-1 draws, so its
`sampled` counts must match E1.1's bin counts (up to fp16 storage of E1.1 and batch numerics); at RMS 0.5 they are
the sigma-0.5 draws shrunk onto the ball, so close but not equal.
Joint: each situation x arm x target bin gets the probability class of its sampled share at sigma 1 (never seen in
n draws, < 1%, 1-5%, >= 5%; also at sigma 0.5) and the share reached is reported per class and budget. Where the
class's sigma matches the budget's candidates, every class but "never seen" is reached by construction (a draw
already lands there), so the informative cells are "never seen" and the cross pairs (sigma 1 classes at RMS 0.5).
Sanity check: targets with >= 5% at sigma 1 are reached ~100% at the unconstrained budget (printed, summary.json).
Change along training (the brainstorm's four-way table): for pairs of generators (the 12M run's 2M -> 6M -> 12M,
snapshot vs finished schedule), the change in eff (sigma 1, 0.05 s) and in coverage per budget on their common
situations, with a 95% bootstrap interval over situations. A change counts when the interval excludes 0 and its size
reaches DIV_TOL (relative, eff) or COV_TOL (absolute, coverage); otherwise it is "flat".
Outcomes: Spearman rank correlation of eff and coverage with BC success (320 scenes), with RL success on LiftTray
(five models: descriptive only) and with sample spread; partial Spearman controlling for spread (n >= 6), as in
roadmap/i1/analyze.py.

Outputs in --out: vocab_e11.csv (generator x sigma x horizon), vocab_e11_by_task.csv, vocab_e11_frames.csv (situation
x arm rows), vocab_e12.csv (generator x budget), vocab_joint.csv (generator x sigma x budget x probability class x
split), vocab_demo.csv and vocab_demo_bins.csv, vocab_change.csv, vocab_vs_outcomes.csv, summary.json, and the figures
fig_vocab_occupancy.png (+ fig_vocab_occupancy_more.png: 0.4 s and sigma 0.5), fig_vocab_reach.png,
fig_vocab_example.png, fig_vocab_vs_outcomes.png. Inputs carrying a true `synthetic` key are stamped SYNTHETIC on
every figure and in summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BUNDLE = Path.home() / "data/learnrl/reports/roadmap/vocab/frames48.npz"
METRICS = Path.home() / "data/learnrl/reports/roadmap/i1/i1_metrics.csv"
RL_CSV = REPO / "reports/followups/e2/results/cooldown_rl.csv"
TASKS = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve")  # = roadmap/i1/i1lib.TASKS (bundle `task` indexes this)

K = grid.K  # 53 reference bins
NB = K + 1  # + "over"
HORIZONS = ("0.05s", "0.4s")
SIG_MAIN, SIG_DSRL = 1.0, 0.5
CLASSES = ("never seen", "< 1%", "1-5%", ">= 5%")  # sampled probability of a target bin in n draws
METRIC_COLS = ("D", "eff", "top1", "top3", "bins_hit", "bins_1pct", "unseen", "over")
DOF_NAMES = [f"a{a}_{d}" for a in (0, 1) for d in ("x", "y", "z", "rx", "ry", "rz")] + ["a0_grip", "a1_grip"]
DOF_GROUPS = {"pos": [0, 1, 2, 6, 7, 8], "rot": [3, 4, 5, 9, 10, 11], "grip": [12, 13]}
DIV_TOL, COV_TOL = 0.05, 0.02  # smallest change that counts: 5% of eff (relative), 2 points of coverage (absolute)
N_BOOT = 2000
RMS_RANDOM_MAX = 1.1  # P(RMS of a 420-dim standard normal draw > 1.1) = chi2.sf(420 * 1.21, 420) = 0.002
P_RMS_GT = float(stats.chi2.sf(420 * RMS_RANDOM_MAX ** 2, 420))

# the five RL-tested models (cooldown_rl.csv `model`) -> generator
RL_GEN = {"2M snapshot": "nano_12M_cos/ckpt_002000k", "2.4M cooldown": "nano_eb_cool2M/ckpt_000400k",
          "6M snapshot": "nano_12M_cos/ckpt_006000k", "6M finished": "nano_eb_6M_cos/ckpt_006000k",
          "12M finished": "nano_12M_cos/ckpt_012000k"}
# pairs for the four-way table: (from, to, plain label)
PAIRS = [("nano_12M_cos/ckpt_002000k", "nano_12M_cos/ckpt_006000k", "12M run: 2M -> 6M"),
         ("nano_12M_cos/ckpt_006000k", "nano_12M_cos/ckpt_012000k", "12M run: 6M -> 12M"),
         ("nano_12M_cos/ckpt_002000k", "nano_12M_cos/ckpt_012000k", "12M run: 2M -> 12M"),
         ("nano_12M_cos/ckpt_002000k", "nano_eb_cool2M/ckpt_000400k", "2M snapshot -> 2.4M cool-down (RL pair)"),
         ("nano_12M_cos/ckpt_006000k", "nano_eb_6M_cos/ckpt_006000k", "6M snapshot -> 6M finished (RL pair)"),
         ("nano_eb_6M_cos/ckpt_002000k", "nano_eb_cool2M/ckpt_000400k", "6M run at 2M -> its 2.4M cool-down"),
         ("nano_eb_6M_cos/ckpt_004000k", "nano_eb_cool4M/ckpt_000800k", "6M run at 4M -> its 4.8M cool-down")]
VERDICT = {("up", "up"): "expanding action capability", ("down", "flat"): "probability concentration",
           ("down", "down"): "possible practical capability collapse",
           ("up", "flat"): "more equitable access to existing actions"}
PICKS = (2_000_000, 6_000_000, 12_000_000)  # the 12M run's models quoted in titles (the three RL was tested on)
PICKS_GEN = ("nano_12M_cos/ckpt_002000k", "nano_12M_cos/ckpt_006000k", "nano_12M_cos/ckpt_012000k")

# ---------------------------------------------------------------- style (as roadmap/i1/analyze.py and e2/plots_e2.py)
INK, INK2, GREY = "#191919", "#666666", "#9c9c9c"
COL = {"12M-run": "#257de0", "6M-run": "#f47230", "finished": "#2a9d5c", "cool-down": "#8a5cc2", "other": GREY}
FAM = {"12M-run": "12M run (a model every 2M)", "6M-run": "6M run (a model every 1M)",
       "finished": "separate 1M and 3M runs", "cool-down": "6M run, cooled down early", "other": "other"}
FAM_ORDER = ("12M-run", "6M-run", "finished", "cool-down", "other")
SPEED_COL = {"slow": "#84b9f3", "fast": "#0e3d7e", "hold": GREY}
plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.dpi": 130, "lines.linewidth": 2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.parse_math": False,
})


def num(x: float) -> str:
    """Signed 2-decimal number with a true minus sign; a value that rounds to zero prints as 0.00."""
    s = f"{x:+.2f}"
    return "0.00" if s in ("+0.00", "-0.00") else s.replace("-", "−")


def pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:.0f}%"


def title(fig, line1: str, line2: str = "", synthetic: bool = False) -> float:
    """Bold message line, then a grey subtitle (may hold '\\n'), stacked from the top; a line's font shrinks (not
    below 13.5 / 13 pt) until it fits the width. Synthetic inputs add a red first line and a watermark. Returns the
    figure fraction left below the header."""
    lines = [(line1, 17, 13.5, dict(fontweight="bold", color=INK)), (line2, 14.5, 13, dict(color=INK2))]
    if synthetic:
        lines.insert(0, ("SYNTHETIC DATA: a test of the analysis code, not a result", 14.5, 13,
                         dict(fontweight="bold", color="#d62728")))
        fig.text(0.5, 0.45, "SYNTHETIC", ha="center", va="center", fontsize=90, color="#d62728", alpha=0.08,
                 rotation=18, zorder=0, fontweight="bold")
    w, h = fig.get_size_inches()
    r = fig.canvas.get_renderer()
    y = 1 - 0.1 / h
    for txt, size, low, kw in lines:
        if not txt:
            continue
        t = fig.text(0.01, y, txt, ha="left", va="top", fontsize=size, **kw)
        while t.get_window_extent(r).width > 0.98 * w * fig.dpi and size > low:
            size -= 0.5
            t.set_fontsize(size)
        if t.get_window_extent(r).width > 0.98 * w * fig.dpi:
            print("WARNING: header line too wide:", txt[:80])
        y -= t.get_window_extent(r).height / (h * fig.dpi) + 0.08 / h
    return y - 0.05 / h


def finish(fig, out: Path, name: str, top: float, bottom: float = 0.0):
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    print("wrote", out / name)


def budget_label(b: float) -> str:
    return "unconstrained" if not np.isfinite(b) else f"RMS ≤ {b:g}"


BUDGET_WHY = {0.5: "what DSRL can use", 1.0: "a random draw's size"}


# ---------------------------------------------------------------- loading
PER_FRAME = {"e11": ("first", "step8"), "e12": ("hit", "it_hit", "rms_hit", "best_loss", "d_end", "d_start", "rms_end")}


def merge(a: dict, b: dict, kind: str) -> dict:
    """Same generator in two folders: frames done only in b are copied into a (layouts must match)."""
    same = (a["first"].shape == b["first"].shape) if kind == "e11" else np.array_equal(a["problems"], b["problems"])
    if not same:
        print(f"WARNING: {b['source']} and {a['source']} differ in layout; keeping the one with more frames done")
        return a if a["done"].sum() >= b["done"].sum() else b
    new = b["done"] & ~a["done"]
    for k in PER_FRAME[kind]:
        a[k] = a[k].copy()
        a[k][new] = b[k][new]
    a["done"] = a["done"] | b["done"]
    a["source"] += " + " + b["source"]
    return a


def load_runs(dirs: list[str]) -> dict:
    """{'e11': {generator: arrays}, 'e12': {...}} from every folder."""
    out = {"e11": {}, "e12": {}}
    for d in dirs:
        for kind in out:
            for p in sorted(Path(d).expanduser().glob(f"{kind}_*.npz")):
                if p.name.endswith(".part.npz"):  # the probe's in-progress write
                    continue
                z = dict(np.load(p, allow_pickle=False))
                g = str(z["generator"]) if "generator" in z else p.stem[len(kind) + 1:].replace("__", "/")
                z["source"] = str(p)
                z["synthetic"] = bool(z.get("synthetic", False))
                z["done"] = z["done"].astype(bool)
                out[kind][g] = merge(out[kind][g], z, kind) if g in out[kind] else z
    for kind, gens in out.items():
        for g, z in list(gens.items()):
            if not z["done"].any():
                print(f"note: {kind} {g} has no finished frame; left out")
                del gens[g]
    return out


def ckpt_samples(g: str) -> float:
    """ckpt_002000k -> 2,000,000 (fallback for generators not in the I1 table)."""
    try:
        return float(g.split("ckpt_")[1].rstrip("k")) * 1000
    except (IndexError, ValueError):
        return np.nan


def load_meta(gens: list[str], metrics_path: Path, rl_path: Path) -> pd.DataFrame:
    """One row per generator: group, family, samples seen, BC success (320 scenes), sample spread (E1, mm), held-out
    flow loss; RL and BC success on LiftTray (80 tries each) for the five RL-tested models; a short plain label."""
    m = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame(columns=["generator", "H"])
    m = m[m.H == 30]
    rl = pd.read_csv(rl_path) if rl_path.exists() else pd.DataFrame(columns=["model"])
    rows = []
    for g in gens:
        r = m[m.generator == g]
        row = dict(generator=g, group="other", family="other", samples=ckpt_samples(g), success=np.nan,
                   success_lifttray=np.nan, spread_e1=np.nan, loss=np.nan)
        if len(r):
            row.update({k: r.iloc[0][k] for k in ("group", "family", "samples", "success", "success_lifttray",
                                                  "spread_e1", "loss")})
        hit = rl[rl.model.map(RL_GEN) == g]
        row.update(rl_model=hit.model.iloc[0] if len(hit) else "", rl=float(hit.rl.iloc[0]) if len(hit) else np.nan,
                   rl_lo=float(hit.rl_lo.iloc[0]) if len(hit) else np.nan,
                   rl_hi=float(hit.rl_hi.iloc[0]) if len(hit) else np.nan,
                   bc_lifttray80=float(hit.bc.iloc[0]) if len(hit) else np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["label"] = [short_label(r) for r in df.itertuples()]
    df["fam_rank"] = df.family.map({f: i for i, f in enumerate(FAM_ORDER)}).fillna(len(FAM_ORDER))
    return df.sort_values(["fam_rank", "samples"]).reset_index(drop=True)


def short_label(r) -> str:
    s = f"{r.samples / 1e6:g}M" if np.isfinite(r.samples) else "?"
    return {"12M-run snapshot": f"12M run at {s}", "12M-run (finished)": "12M run, finished",
            "6M-run snapshot": f"6M run at {s}", "6M-run (finished)": "6M run, finished",
            "cool-down": f"{s} cool-down", "finished": f"{s} run, finished"}.get(r.group, r.generator)


# ---------------------------------------------------------------- E1.1
def moves_mm(z: dict, si: int, h: str) -> np.ndarray:
    """Both arms' moves in mm [F, 2, n, 3] at sigma index si: the first action (0.05 s) or step 8 (0.4 s)."""
    if h == "0.05s":
        x = z["first"][:, si].astype(np.float64)  # [F, n, 14] raw, metres
        return 1000 * np.stack([x[..., 0:3], x[..., 6:9]], 1)
    x = z["step8"][:, si].astype(np.float64)  # [F, n, 6]: arm 0 then arm 1, metres
    return 1000 * np.stack([x[..., 0:3], x[..., 3:6]], 1)


def e11_counts(z: dict) -> dict:
    """{(sigma, horizon): bin counts [F, 2, 54]}; draws with a non-finite value are left out (counted nowhere)."""
    out = {}
    for si, s in enumerate(float(v) for v in z["sigmas"]):
        for h in HORIZONS:
            mv = moves_mm(z, si, h)
            ok = np.isfinite(mv).all(-1)
            b = np.where(ok, grid.assign(np.where(ok[..., None], mv, 0.0), h), NB)
            out[(s, h)] = np.stack([(b == k).sum(-1) for k in range(NB)], -1)
    return out


def occupancy(c: np.ndarray) -> dict:
    """Occupancy metrics from bin counts c [..., 54] (last = over); definitions in the module docstring."""
    c = np.asarray(c, dtype=np.float64)
    n = c.sum(-1)
    ref = c[..., :K]
    nref = ref.sum(-1)
    H = grid.entropy(ref)  # nats, over the reference bins only
    top = -np.sort(-ref, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(D=np.where(nref > 0, H / np.log(K), np.nan), eff=np.where(nref > 0, np.exp(H), np.nan),
                    top1=top[..., 0] / n, top3=top[..., :3].sum(-1) / n, bins_hit=(ref > 0).sum(-1),
                    bins_1pct=(ref >= 0.01 * n[..., None]).sum(-1), unseen=K - (ref > 0).sum(-1), over=c[..., K] / n)


def dof_entropy(first: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Raw first actions [F, n, 14] -> normalised entropy per dim [F, 14]: dims 0-11 over 8 equal-demo-mass bins
    (/ log 8), grippers 12-13 over open/closed (> 0.5, / log 2)."""
    out = np.zeros((first.shape[0], 14))
    for j in range(12):
        x = first[..., j]
        b = np.where(np.isfinite(x), np.searchsorted(edges[j], np.nan_to_num(x), side="right"), -1)
        out[:, j] = grid.entropy(np.stack([(b == k).sum(-1) for k in range(grid.N_DOF_BINS)], -1)) / np.log(
            grid.N_DOF_BINS)
    for j in (12, 13):
        q = (first[..., j] > 0.5).mean(-1)
        out[:, j] = grid.entropy(np.stack([q, 1 - q], -1)) / np.log(2)
    return out


def e11_tables(E11: dict, B: dict, edges: np.ndarray, meta: pd.DataFrame):
    """-> (frame table: one row per generator x sigma x horizon x situation x arm, generator table, task table,
    counts {g: {(sigma, horizon): [F, 2, 54]}})."""
    rows, counts, dof = [], {}, {}
    for g, z in E11.items():
        fidx = np.flatnonzero(z["done"])
        counts[g] = cnt = e11_counts(z)
        for (s, h), c in cnt.items():
            o = occupancy(c[fidx])  # each [nf, 2]
            for i, f in enumerate(fidx):
                for arm in range(2):
                    rows.append(dict(generator=g, sigma=s, horizon=h, frame=int(f), task=TASKS[int(B["task"][f])],
                                     is_val=bool(B["is_val"][f]), arm=arm, n_draws=int(c[f, arm].sum()),
                                     **{k: float(v[i, arm]) for k, v in o.items()}))
        for si, s in enumerate(float(v) for v in z["sigmas"]):
            dof[(g, s)] = dof_entropy(z["first"][fidx, si].astype(np.float64), edges)
    fr = pd.DataFrame(rows)
    gen_rows, task_rows = [], []
    for (g, s, h), d in fr.groupby(["generator", "sigma", "horizon"], sort=False):
        frames = np.sort(d.frame.unique())
        r = dict(generator=g, sigma=s, horizon=h, n_draws=int(d.n_draws.median()), n_frames=len(frames),
                 n_frames_val=int(d[d.is_val].frame.nunique()), n_frames_train=int(d[~d.is_val].frame.nunique()))
        for m in METRIC_COLS:  # mean over situations x arms; held-out and training frames separately
            r[m], r[m + "_val"], r[m + "_train"] = d[m].mean(), d[d.is_val][m].mean(), d[~d.is_val][m].mean()
        per_frame = d.groupby("frame")[["eff", "top1"]].mean()  # both arms of a situation are one unit
        r["eff_se"] = per_frame.eff.std(ddof=1) / np.sqrt(len(per_frame)) if len(per_frame) > 1 else np.nan
        r["top1_se"] = per_frame.top1.std(ddof=1) / np.sqrt(len(per_frame)) if len(per_frame) > 1 else np.nan
        po = occupancy(counts[g][(s, h)][frames].sum(0))  # pooled over situations, per arm [2]
        r.update(D_pooled=po["D"].mean(), eff_pooled=po["eff"].mean(), bins_hit_pooled=po["bins_hit"].mean(),
                 top1_pooled=po["top1"].mean())
        if h == "0.05s":
            de = dof[(g, s)].mean(0)
            r.update({f"dof_{n}": de[j] for j, n in enumerate(DOF_NAMES)})
            r.update({f"dof_{k}": de[ix].mean() for k, ix in DOF_GROUPS.items()})
        gen_rows.append(r)
        for t, dt in d.groupby("task", sort=False):
            task_rows.append(dict(generator=g, sigma=s, horizon=h, task=t, n_frames=dt.frame.nunique(),
                                  **{m: dt[m].mean() for m in METRIC_COLS}))
    info = meta[["generator", "label", "group", "family", "samples"]]
    gt = info.merge(pd.DataFrame(gen_rows), on="generator")
    tt = info.merge(pd.DataFrame(task_rows), on="generator")
    return fr, gt, tt, counts


def demo_vocab(B: dict):
    """The demos' vocabulary: 4,096 demo moves pooled per arm -> (metrics per horizon x split x arm, per-bin counts)."""
    rows, bins = [], []
    names = grid.bin_names()
    for h, key in (("0.05s", "demo_first"), ("0.4s", "demo_step8")):
        x = B[key].astype(np.float64)
        keep = np.ones(len(x), bool) if h == "0.05s" else ~B["demo_pad8"].astype(bool)  # padded = past the episode end
        val = B["demo_is_val"].astype(bool)
        for split, m in (("all", keep), ("held-out", keep & val), ("training", keep & ~val)):
            for arm, (lo, hi) in enumerate(grid.ARMS_POS):
                c = np.bincount(grid.assign(1000 * x[m, lo:hi], h), minlength=NB)
                o = occupancy(c)
                rows.append(dict(horizon=h, split=split, arm=arm, n_demo_frames=int(m.sum()),
                                 bins_used=int(o["bins_hit"]), bins_1pct=int(o["bins_1pct"]), D=float(o["D"]),
                                 eff=float(o["eff"]), top1=float(o["top1"]), top3=float(o["top3"]),
                                 hold=c[grid.HOLD_BIN] / c.sum(), over=float(o["over"])))
                bins += [dict(horizon=h, split=split, arm=arm, bin=k, name=names[k], count=int(c[k]),
                              share=c[k] / c.sum()) for k in range(NB)]
    return pd.DataFrame(rows), pd.DataFrame(bins)


# ---------------------------------------------------------------- E1.2
def e12_cells(z: dict) -> dict:
    """Per (frame, budget, arm, target) [F, B, 2, T], nan where the frame is not done or no problem was run:
      reached      a kept noise lands the arm's move in the target's bin (any restart; fp32-confirmed)
      reached_dir  the same, and for a negative control also in the control's direction ("over" takes any)
      sampled      how many of the frame's own candidate noises in this budget (the E1.1 draws) already land there
                   (probe field `sampled`; nan for files written before it existed)
      it           Adam step of the hit (0 = already landed at the start); fastest restart
      rms          RMS of the noise that hit; smallest restart
      err / err0   distance (mm) from the target of the move reached / of the warm start's move; closest restart
      relerr       sqrt(best loss): distance relative to max(|target|, 1 mm)
      max_mm       length of the move reached (mm); longest restart"""
    P = z["problems"]
    F, nb, T = len(z["done"]), len(z["budgets"]), len(z["target_bins"])
    keys = ("reached", "reached_dir", "sampled", "it", "rms", "err", "err0", "relerr", "max_mm")
    out = {k: np.full((F, nb, 2, T), np.nan) for k in keys}
    tp = z["target_pts"][P[:, 2]][None]
    d_end = z["d_end"].astype(np.float64)  # [F, nP, 3] mm: the move of the kept noise
    dist = np.linalg.norm(d_end - tp, axis=-1)  # [F, nP]
    dist0 = np.linalg.norm(z["d_start"].astype(np.float64) - tp, axis=-1)
    norm = np.linalg.norm(d_end, axis=-1)
    d_dir = np.argmax(np.nan_to_num(d_end) @ grid.DIRS.T, axis=-1)  # nearest of the 26 directions
    t_dir = np.argmax(z["target_pts"] @ grid.DIRS.T, axis=-1)
    sampled = z["sampled"].astype(np.float64) if "sampled" in z else np.full(z["hit"].shape, np.nan)

    def pick(v, cols, how):  # over a target's restarts, ignoring non-finite values
        v = v[:, cols].astype(np.float64)
        fill = np.inf if how == "min" else -np.inf
        r = (np.min if how == "min" else np.max)(np.where(np.isfinite(v), v, fill), 1)
        return np.where(np.isfinite(r), r, np.nan)

    for bi, arm, ti in np.unique(P[:, :3], axis=0):
        cols = np.flatnonzero((P[:, 0] == bi) & (P[:, 1] == arm) & (P[:, 2] == ti))
        h = z["hit"][:, cols].astype(bool)
        at = (slice(None), bi, arm, ti)
        out["reached"][at] = h.any(1)
        hd = h & (d_dir[:, cols] == t_dir[ti]) if z["target_bins"][ti] == grid.OVER_BIN else h
        out["reached_dir"][at] = hd.any(1)
        out["sampled"][at] = pick(sampled, cols, "max")
        out["it"][at] = pick(np.where(h, z["it_hit"][:, cols], np.nan), np.arange(len(cols)), "min")
        out["rms"][at] = pick(np.where(h, z["rms_hit"][:, cols], np.nan), np.arange(len(cols)), "min")
        out["err"][at] = pick(dist, cols, "min")
        out["err0"][at] = pick(dist0, cols, "min")
        out["relerr"][at] = np.sqrt(pick(z["best_loss"], cols, "min"))
        out["max_mm"][at] = pick(norm, cols, "max")
    for k in out:
        out[k][~z["done"]] = np.nan
    return out


def row_means(x: np.ndarray) -> np.ndarray:
    """Mean of the finite values of each row [R, ...] -> [R]; nan for a row without any."""
    x = x.reshape(len(x), -1)
    ok = np.isfinite(x)
    with np.errstate(invalid="ignore"):
        return np.where(ok, x, 0).sum(1) / ok.sum(1)


def e12_table(E12: dict, cells: dict, B: dict, meta: pd.DataFrame) -> pd.DataFrame:
    """One row per generator x budget (definitions in the module docstring)."""
    rows = []
    val = B["is_val"].astype(bool)

    def mean(x):
        return np.nanmean(x) if np.isfinite(x).any() else np.nan

    def q(x, v):
        return np.quantile(x, v) if len(x) else np.nan

    for g, z in E12.items():
        c = cells[g]
        tb = z["target_bins"]
        ref, neg = tb < K, tb == grid.OVER_BIN
        iters = int(z["iters"])
        for bi, b in enumerate(z["budgets"]):
            def sel(k, m=ref):
                return c[k][:, bi][:, :, m]  # [F, 2, targets]
            Rr, S = sel("reached"), sel("sampled")
            hit, miss = Rr == 1, Rr == 0
            searched = (S == 0) & np.isfinite(Rr)  # no candidate draw landed there: the search had to find it
            sh = hit & (S == 0)  # hits the search found
            it, rms = sel("it")[sh], sel("rms")[sh]
            pf = row_means(Rr)  # per-situation coverage
            pf = pf[np.isfinite(pf)]
            spd = {"slow": tb < grid.N_DIR, "fast": (tb >= grid.N_DIR) & (tb < grid.HOLD_BIN),
                   "hold": tb == grid.HOLD_BIN}
            rows.append(dict(
                generator=g, budget=float(b), budget_label=budget_label(b), n_frames=int(z["done"].sum()),
                n_frames_val=int((z["done"] & val).sum()), n_frames_train=int((z["done"] & ~val).sum()),
                restarts=int(z["restarts"]), iters=iters, n_cand=int(z["n_cand"]) if "n_cand" in z else np.nan,
                n_ref_targets=int(np.isfinite(Rr[z["done"]]).any((0, 1)).sum()),
                coverage=mean(Rr), coverage_se=pf.std(ddof=1) / np.sqrt(len(pf)) if len(pf) > 1 else np.nan,
                coverage_val=mean(Rr[val]), coverage_train=mean(Rr[~val]),
                **{f"coverage_{k}": mean(sel("reached", m)) for k, m in spd.items()},
                coverage_sampled=mean(np.where(np.isfinite(S) & np.isfinite(Rr), S > 0, np.nan)),
                search_reach=Rr[searched].mean() if searched.any() else np.nan,
                # reached with noise of ordinary size: a draw landed there, or the search's hit needed RMS <= 1.1
                coverage_typical=mean(np.where(np.isfinite(Rr), (hit & ((S > 0) | (sel("rms") <= RMS_RANDOM_MAX)))
                                               .astype(float), np.nan)),
                n_searched=int(searched.sum()),
                **{f"coverage_it{int(100 * f)}": (hit & (sel("it") <= f * iters)).sum() / max(1, np.isfinite(Rr).sum())
                   for f in (0.25, 0.5)},
                neg_reach=mean(sel("reached", neg)), neg_reach_dir=mean(sel("reached_dir", neg)),
                neg_typical_dir=mean(np.where(np.isfinite(sel("reached_dir", neg)),
                                              (sel("reached_dir", neg) == 1) & (sel("rms", neg) <= RMS_RANDOM_MAX), np.nan)),
                neg_sampled=mean(np.where(np.isfinite(sel("sampled", neg)), sel("sampled", neg) > 0, np.nan)),
                neg_max_mm=np.nanmedian(sel("max_mm", neg)) if np.isfinite(sel("max_mm", neg)).any() else np.nan,
                it_median=np.median(it) if len(it) else np.nan, it_q90=q(it, 0.9),
                share_it_last=np.mean(it >= 0.9 * iters) if len(it) else np.nan,
                rms_q10=q(rms, 0.1), rms_median=q(rms, 0.5), rms_q90=q(rms, 0.9),
                share_rms_gt_1_1=np.mean(rms > RMS_RANDOM_MAX) if len(rms) else np.nan,
                err0_mm_unreached=np.median(sel("err0")[miss]) if miss.any() else np.nan,
                err_mm_unreached=np.median(sel("err")[miss]) if miss.any() else np.nan,
                relerr_unreached=np.median(sel("relerr")[miss]) if miss.any() else np.nan,
                n_hits=int(hit.sum()), n_search_hits=int(sh.sum()), n_cells=int(np.isfinite(Rr).sum())))
    info = meta[["generator", "label", "group", "family", "samples"]]
    return info.merge(pd.DataFrame(rows), on="generator") if rows else pd.DataFrame()


def conv_table(conv_dir: Path, meta: pd.DataFrame) -> pd.DataFrame:
    """The longer-search check (probe --iters 150 on a few frames): per generator x frame x budget, the share of the
    53 reference targets reached by step k (from it_hit), and reached with noise of ordinary size (draw or RMS <= 1.1)."""
    rows = []
    labels = dict(zip(meta.generator, meta.label))
    for f in sorted(Path(conv_dir).glob("e12_*.npz")):
        if f.name.endswith(".part.npz"):
            continue
        z = np.load(f)
        g = f.stem[4:].replace("__", "/")
        P = z["problems"]
        ref = P[:, 2] < K
        for i in np.flatnonzero(z["done"]):
            for b, bud in enumerate(z["budgets"]):
                s = (P[:, 0] == b) & ref
                h, it, rms = z["hit"][i, s].astype(bool), z["it_hit"][i, s], z["rms_hit"][i, s]
                typ = h & ((z["sampled"][i, s] > 0) | (rms <= RMS_RANDOM_MAX))
                for k in (10, 20, 40, 80, int(z["iters"])):
                    rows.append(dict(generator=g, label=labels.get(g, g), frame=int(i), budget=float(bud),
                                     budget_label=budget_label(bud), steps=k, reached=float((h & (it <= k)).mean()),
                                     reached_typical=float((typ & (it <= k)).mean())))
    return pd.DataFrame(rows)


def prob_class(cnt: np.ndarray) -> np.ndarray:
    """Counts [..., 54] -> probability class of each reference bin [..., 53]: 0 never seen in n draws, 1 below 1%,
    2 from 1% to 5%, 3 at least 5% (shares of all n draws)."""
    c = cnt[..., :K].astype(np.float64)
    p = c / cnt.sum(-1, keepdims=True)
    return np.select([c == 0, p < 0.01, p < 0.05], [0, 1, 2], 3)


def joint_table(E11: dict, E12: dict, counts: dict, cells: dict, B: dict) -> pd.DataFrame:
    """Share reached per generator x sigma x budget x probability class x split, on situations done in both."""
    rows = []
    val = B["is_val"].astype(bool)
    for g in sorted(set(E11) & set(E12)):
        z = E12[g]
        both = E11[g]["done"] & z["done"]
        tix = np.array([np.flatnonzero(z["target_bins"] == k)[0] for k in range(K)])  # target index of each ref bin
        for s in sorted({k[0] for k in counts[g]}, reverse=True):
            cls = prob_class(counts[g][(s, "0.05s")])  # [F, 2, 53]
            for bi, b in enumerate(z["budgets"]):
                R = cells[g]["reached"][:, bi][:, :, tix]  # [F, 2, 53]
                rms, it = cells[g]["rms"][:, bi][:, :, tix], cells[g]["it"][:, bi][:, :, tix]
                for split, fm in (("all", both), ("held-out", both & val), ("training", both & ~val)):
                    for ci, cname in enumerate(CLASSES):
                        m = (cls == ci) & fm[:, None, None] & np.isfinite(R)
                        h = m & (R == 1)  # reached cells of this class: the effort they needed
                        rows.append(dict(generator=g, sigma=s, budget=float(b), budget_label=budget_label(b),
                                         prob_class=cname, split=split, n_frames=int(fm.sum()), n_cells=int(m.sum()),
                                         share_of_cells=m.sum() / max(1, (fm[:, None, None] & np.isfinite(R)).sum()),
                                         reached=R[m].mean() if m.any() else np.nan,
                                         it_median=np.median(it[h]) if h.any() else np.nan,
                                         rms_median=np.median(rms[h]) if h.any() else np.nan,
                                         share_rms_gt_1_1=np.mean(rms[h] > RMS_RANDOM_MAX) if h.any() else np.nan))
    return pd.DataFrame(rows)


def consistency(E11: dict, E12: dict, counts: dict, cells: dict) -> pd.DataFrame:
    """The probe's E1.2 `sampled` counts against E1.1's bin counts of the same seed-0 draws, per generator x budget:
    share of (situation, arm, bin) cells where both agree on 'some draw lands here', and the largest count gap."""
    rows = []
    for g in sorted(set(E11) & set(E12)):
        z = E12[g]
        both = E11[g]["done"] & z["done"]
        tix = np.array([np.flatnonzero(z["target_bins"] == k)[0] for k in range(K)])
        for bi, b in enumerate(z["budgets"]):
            s = SIG_MAIN if not np.isfinite(b) else SIG_DSRL
            if (s, "0.05s") not in counts[g]:
                continue
            S = cells[g]["sampled"][both, bi][:, :, tix]  # [f, 2, 53]
            C = counts[g][(s, "0.05s")][both][:, :, :K].astype(np.float64)
            ok = np.isfinite(S)
            if not ok.any():
                continue
            rows.append(dict(generator=g, budget=float(b), budget_label=budget_label(b), sigma=s,
                             n_cells=int(ok.sum()), agree_seen=np.mean((S[ok] > 0) == (C[ok] > 0)),
                             max_abs_gap=float(np.max(np.abs(S[ok] - C[ok]))),
                             share_gap_gt_2=np.mean(np.abs(S[ok] - C[ok]) > 2), exact=not np.isfinite(b)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- change along training (four-way table)
def boot_ci(x: np.ndarray, rng) -> tuple[float, float, float]:
    """Mean and 95% bootstrap interval of per-situation values x (situations resampled)."""
    x = x[np.isfinite(x)]
    if len(x) < 5:  # too few situations for an interval
        return (float(x.mean()) if len(x) else np.nan), np.nan, np.nan
    m = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def direction(d: float, lo: float, hi: float, tol: float) -> str:
    """up / down when the 95% interval excludes 0 and the change reaches tol; flat otherwise."""
    if not (np.isfinite(d) and np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    if np.isfinite(lo) and lo > 0 and d >= tol:
        return "up"
    if np.isfinite(hi) and hi < 0 and d <= -tol:
        return "down"
    return "flat"


def change_table(E11: dict, E12: dict, fr: pd.DataFrame, cells: dict, meta: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    labels = dict(zip(meta.generator, meta.label))
    eff = fr[(fr.sigma == SIG_MAIN) & (fr.horizon == "0.05s")].groupby(["generator", "frame"]).eff.mean()
    rows = []
    for a, b, lab in PAIRS:
        if a not in E11 or b not in E11:
            continue
        common = np.flatnonzero(E11[a]["done"] & E11[b]["done"])
        ea, eb = eff[a].reindex(common).to_numpy(), eff[b].reindex(common).to_numpy()
        d, lo, hi = boot_ci(eb - ea, rng)
        base = np.nanmean(ea)
        ddir = direction(d / base, lo / base, hi / base, DIV_TOL)
        r0 = dict(pair=lab, a=a, b=b, a_label=labels.get(a, a), b_label=labels.get(b, b), eff_a=base,
                  eff_b=np.nanmean(eb), d_eff=d, d_eff_lo=lo, d_eff_hi=hi, n_frames_eff=len(common), div_dir=ddir)
        if a in E12 and b in E12 and np.array_equal(E12[a]["problems"], E12[b]["problems"]):
            ref = E12[a]["target_bins"] < K
            cf = np.flatnonzero(E12[a]["done"] & E12[b]["done"])
            for bi, bud in enumerate(E12[a]["budgets"]):
                ra, rb = (cells[g]["reached"][cf, bi][:, :, ref] for g in (a, b))
                ok = np.isfinite(ra) & np.isfinite(rb)
                with np.errstate(invalid="ignore"):
                    pa = np.where(ok, ra, 0).sum((1, 2)) / ok.sum((1, 2))  # per-situation coverage
                    pb = np.where(ok, rb, 0).sum((1, 2)) / ok.sum((1, 2))
                dc, clo, chi = boot_ci(pb - pa, rng)
                cdir = direction(dc, clo, chi, COV_TOL)
                other = f"outside the table (diversity {ddir}, coverage {cdir})"
                rows.append(dict(r0, budget=float(bud), budget_label=budget_label(bud), cov_a=np.nanmean(pa),
                                 cov_b=np.nanmean(pb), d_cov=dc, d_cov_lo=clo, d_cov_hi=chi, n_frames_cov=len(cf),
                                 cov_dir=cdir, verdict=VERDICT.get((ddir, cdir), other)))
        else:
            rows.append(dict(r0, budget=np.nan, budget_label="no E1.2 for both", cov_dir="n/a",
                             verdict=f"diversity {ddir}; coverage not measured for both"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- outcomes
def partial_spearman(y, x, z):
    """Spearman partial correlation of y and x controlling for z (ranks, then Pearson partial); p from t, n-3 df.
    Same as roadmap/i1/analyze.py."""
    ry, rx, rz = (stats.rankdata(v) for v in (y, x, z))
    r_yx, r_yz, r_xz = (np.corrcoef(a, b)[0, 1] for a, b in ((ry, rx), (ry, rz), (rx, rz)))
    with np.errstate(invalid="ignore", divide="ignore"):  # nan when x or y is a perfect rank copy of z
        r = (r_yx - r_yz * r_xz) / np.sqrt((1 - r_yz ** 2) * (1 - r_xz ** 2))
    n = len(y)
    t = r * np.sqrt((n - 3) / max(1e-12, 1 - r ** 2))
    return float(r), float(2 * stats.t.sf(abs(t), n - 3))


def generator_table(meta, e11, e12, joint) -> pd.DataFrame:
    """One row per generator: metadata + the headline vocabulary numbers (for outcomes and the summary)."""
    G = meta.copy()
    for (s, h, tag) in ((SIG_MAIN, "0.05s", ""), (SIG_MAIN, "0.4s", "_04s"), (SIG_DSRL, "0.05s", "_sig05")):
        if len(e11):
            d = e11[(e11.sigma == s) & (e11.horizon == h)].set_index("generator")
            for c in ("eff", "D", "top1", "unseen", "over", "eff_pooled"):
                G[c + tag] = G.generator.map(d[c]) if c in d else np.nan
            G["n_frames_e11" + tag] = G.generator.map(d["n_frames"])
    if len(e12):
        for b in sorted(e12.budget.unique()):
            d = e12[e12.budget == b].set_index("generator")
            tag = "inf" if not np.isfinite(b) else f"{b:g}"
            G[f"cov_{tag}"] = G.generator.map(d.coverage)
            G[f"neg_{tag}"] = G.generator.map(d.neg_reach)
            if not np.isfinite(b) and "coverage_typical" in d:  # unconstrained hits at ordinary noise size
                G["cov_typ"] = G.generator.map(d.coverage_typical)
            if len(joint):
                j = joint[(joint.sigma == SIG_MAIN) & (joint.budget == b) & (joint.split == "all") &
                          (joint.prob_class == CLASSES[0])].set_index("generator")
                G[f"cov_never_{tag}"] = G.generator.map(j.reached)
    return G


OUTCOME_METRICS = ("eff", "top1", "D", "eff_04s", "eff_sig05", "eff_pooled", "cov_inf", "cov_typ", "cov_1", "cov_0.5",
                   "cov_never_inf", "cov_never_0.5")
OUTCOMES = ("success", "rl", "spread_e1", "success_lifttray")


def outcome_tests(G: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m in OUTCOME_METRICS:
        for y in OUTCOMES:
            if m not in G or y not in G:
                continue
            d = G[list(dict.fromkeys([m, y, "spread_e1"]))].dropna()
            n = len(d)
            if n < 3 or d[m].nunique() < 2 or d[y].nunique() < 2:
                continue
            rho, p = stats.spearmanr(d[m], d[y])
            r = dict(metric=m, outcome=y, n=n, rho=rho, p=p)
            if y != "spread_e1" and n >= 6 and d.spread_e1.nunique() > 1:
                r["rho_spread_outcome"] = stats.spearmanr(d.spread_e1, d[y])[0]
                r["partial_rho"], r["partial_p"] = partial_spearman(d[y].values, d[m].values, d.spread_e1.values)
                crit = stats.t.ppf(0.975, n - 3)
                r["detectable_abs_r"] = crit / np.sqrt(n - 3 + crit ** 2)
            out.append(r)
    return pd.DataFrame(out, columns=["metric", "outcome", "n", "rho", "p", "rho_spread_outcome", "partial_rho",
                                      "partial_p", "detectable_abs_r"])


# ---------------------------------------------------------------- figures
def picks(d: pd.DataFrame, col: str) -> pd.Series:
    """The 12M run's 2M, 6M, 12M values of col (those present), indexed by samples."""
    s = d[d.family == "12M-run"].set_index("samples")[col]
    return s[[m for m in PICKS if m in s.index]]


def seq(s: pd.Series, fmt) -> str:
    return " → ".join(fmt(v) for v in s.values)


def seq_names(s: pd.Series) -> str:
    return " → ".join(f"{m / 1e6:g}M" for m in s.index)


def tiny(g: str, meta: pd.DataFrame) -> str:
    """Shortest unambiguous name: '2M' for the 12M run's models, else the plain label."""
    r = meta[meta.generator == g].iloc[0]
    return f"{r.samples / 1e6:g}M" if r.family == "12M-run" else r.label


def family_lines(ax, d: pd.DataFrame, col: str, scale: float = 1.0, dashed: bool = False):
    """Runs as lines (12M run, 6M run); finished-schedule models as diamonds. dashed: open markers, dashed line."""
    for fam in FAM_ORDER:
        s = d[d.family == fam].sort_values("samples")
        if not len(s) or col not in s:
            continue
        c = COL[fam]
        x, y = s.samples.to_numpy() / 1e6, scale * s[col].to_numpy()
        fin = s.group.str.contains("finished").to_numpy() | (fam in ("finished", "cool-down"))
        if fam in ("12M-run", "6M-run") and len(s) > 1:
            ax.plot(x, y, "--" if dashed else "-", color=c, lw=1.6 if dashed else 2, zorder=2)
        mfc = "white" if dashed else c
        ax.plot(x[~fin], y[~fin], "o", color=c, mfc=mfc, ms=7 if dashed else 8, mew=1.6, zorder=3)
        ax.plot(x[fin], y[fin], "D", color=c, mfc=mfc, ms=8 if dashed else 9, mec=c if dashed else INK, mew=1.4,
                zorder=4)


def label_picks(ax, d, col, fmt, scale=1.0, dy=12):
    """Write the 12M run's 2M, 6M and 12M values next to their points."""
    for m, v in picks(d, col).items():
        ax.annotate(fmt(scale * v), (m / 1e6, scale * v), xytext=(0, dy), textcoords="offset points", ha="center",
                    va="bottom" if dy > 0 else "top", fontsize=13, fontweight="bold", color=INK, zorder=6)


def family_legend(fig, fams, extra=(), ncol=3):
    h = [Line2D([], [], color=COL[f], marker="o", ms=8, lw=2 if f in ("12M-run", "6M-run") else 0, label=FAM[f])
         for f in FAM_ORDER if f in fams and f not in ("finished", "cool-down")]
    h += [Line2D([], [], color=COL[f], marker="D", ms=8, lw=0, mec=INK, label=FAM[f]) for f in ("finished", "cool-down")
          if f in fams]
    h.append(Line2D([], [], color=INK2, marker="D", ms=8, lw=0, mfc="white", mec=INK,
                    label="diamond: schedule finished"))
    fig.legend(handles=h + list(extra), loc="lower center", ncol=ncol, frameon=False, fontsize=13, columnspacing=1.4,
               handletextpad=0.4)


def frames_note(d: pd.DataFrame, col: str = "n_frames") -> str:
    """'48 situations', '48 situations (4.8M cool-down: 30, unfinished)' or '48 situations (3 models unfinished:
    20-30)'."""
    d = d.dropna(subset=[col]).drop_duplicates("generator")
    if not len(d):
        return ""
    n = d[col].astype(int)
    mode = int(n.max())
    odd = d[n != mode]
    if len(odd) == 1:
        return f"{mode} situations ({odd.label.iloc[0]}: {int(odd[col].iloc[0])}, unfinished)"  # mode > 1 here
    if len(odd) > 1:
        return f"{mode} situations ({len(odd)} models unfinished: {int(odd[col].min())}-{int(odd[col].max())})"
    return f"{mode} situation" + ("s" if mode != 1 else "")


def val_train_note(d: pd.DataFrame, col: str, fmt) -> str:
    """'held-out vs training situations: a vs b at 2M, c vs d at 12M' for the 12M run's first and last pick."""
    pv, pt = picks(d, col + "_val"), picks(d, col + "_train")
    if not len(pv):
        return ""
    ms = list(dict.fromkeys([pv.index[0], pv.index[-1]]))
    return "Held-out vs training situations: " + ", ".join(f"{fmt(pv[m])} vs {fmt(pt[m])} at {m / 1e6:g}M" for m in ms)


def fig_occupancy(e11: pd.DataFrame, demo: pd.DataFrame, out: Path, synth: bool, name: str, conds: list,
                  main: bool) -> str:
    """Two panels of occupancy vs samples seen. conds: per panel (sigma, horizon, column, y label, panel title).
    main: the headline figure (0.05 s, sigma 1); else the companion (other conditions)."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.6))
    fams = set(e11.family)
    for ax, (s, h, col, ylab, ptitle) in zip(axs, conds):
        d = e11[(e11.sigma == s) & (e11.horizon == h)]
        ax.set_title(ptitle, fontsize=14)
        if not len(d):
            ax.text(0.5, 0.5, f"no E1.1 at sigma {s:g}, {h}", transform=ax.transAxes, ha="center", fontsize=13)
            continue
        scale = 100 if col.startswith("top") else 1
        family_lines(ax, d, col, scale)
        label_picks(ax, d, col, (lambda v: f"{v:.0f}%") if scale == 100 else (lambda v: f"{v:.1f}"), scale)
        if col == "eff":  # the vocabulary pooled over the situations, and the demos' as a reference
            family_lines(ax, d, "eff_pooled", dashed=True)
            dm = demo[(demo.horizon == h) & (demo.split == "all")]
            dv = dm.eff.mean()
            ax.axhline(dv, color=INK2, ls=":", lw=2.2, zorder=1)
            ax.set_ylim(0, max(10, 1.6 * max(dv, np.nanmax(d.eff_pooled))))  # headroom for the style legend
            ax.legend(handles=[
                Line2D([], [], color=INK2, marker="o", ms=7, label="in one situation (mean)"),
                Line2D([], [], color=INK2, ls="--", marker="o", mfc="white", ms=7, label="all situations pooled"),
                Line2D([], [], color=INK2, ls=":", lw=2.2,
                       label=f"demos, {int(dm.n_demo_frames.iloc[0]):,} situations pooled: {dv:.0f}")],
                loc="upper left", fontsize=12.5, frameon=True, framealpha=0.9, edgecolor="none", handlelength=2.4)
        else:
            top = np.nanmax(scale * d[col])
            ax.set_ylim(0, min(100, 1.25 * top) if np.isfinite(top) else 100)
        ax.set_xlim(0, 13)
        ax.set_xlabel("training examples seen (millions)")
        ax.set_ylabel(ylab)
    family_legend(fig, fams)
    s0, h0 = conds[0][0], conds[0][1]
    d0 = e11[(e11.sigma == s0) & (e11.horizon == h0)]
    pk = picks(d0, "eff")
    one = lambda v: f"{v:.1f}"  # noqa: E731
    if main and len(pk) >= 2:
        a, b = pk.iloc[0], pk.iloc[-1]
        verb = "narrows" if b < a * (1 - DIV_TOL) else "widens" if b > a * (1 + DIV_TOL) else "barely changes"
        line1 = f"Training {verb} each situation's actions: {seq(pk, one)} of 53"
        p1 = picks(d0, "top1")
        if len(p1) >= 2:
            line1 += f"; top action {seq(p1, lambda v: f'{100 * v:.0f}%')}"
    elif len(pk) >= 2:
        parts = []
        for s, h, col, _, _ in conds:
            p = picks(e11[(e11.sigma == s) & (e11.horizon == h)], col)
            parts.append(f"{'at 0.4 s' if h == '0.4s' else f'at sigma {s:g}'}, {seq(p, one)}")
        line1 = f"Actions per situation {parts[0]}; {parts[1]} ({seq_names(pk)})"
    else:
        line1 = "Actions per situation: " + ", ".join(f"{r.label} {r.eff:.1f}" for r in d0.itertuples())
    n = int(e11.n_draws.median())
    vt = val_train_note(d0, "eff", one)
    line2 = ("Effective number of actions: how many equally likely actions would spread the noise as evenly, of the "
             "53 possible\nmoves of one arm (26 directions × slow/fast, plus hold). "
             f"{n:,} random noises per situation, both arms averaged.\n" +
             (f"Numbers: the 12M run's {seq_names(pk)} models, the three RL was tested on. " if len(pk) else "") +
             f"Demos of 8 tasks.\n{frames_note(d0)}" + (f". {vt}." if vt else "."))
    top = title(fig, line1, line2.rstrip("\n"), synth)
    finish(fig, out, name, top, bottom=0.11)
    return line1


def gen_colors(gens: list[str], meta: pd.DataFrame) -> dict:
    """Family colour; within a family lighter for fewer samples, darker for more."""
    from matplotlib.colors import to_rgb
    out = {}
    m = meta[meta.generator.isin(gens)]
    for fam, grp in m.groupby("family"):
        base = np.array(to_rgb(COL.get(fam, GREY)))
        s = grp.sort_values("samples").generator.tolist()
        for i, g in enumerate(s):
            t = 0.45 - 0.8 * i / (len(s) - 1) if len(s) > 1 else 0.0  # +0.45 lighter ... -0.35 darker
            out[g] = tuple(base + (1 - base) * t) if t > 0 else tuple(base * (1 + t))
    return out


def pick_pair(gens: list[str], meta: pd.DataFrame) -> list[str]:
    """2M vs 12M of the 12M run if present, else the earliest and latest of the 12M run, else of all generators."""
    want = [g for g in ("nano_12M_cos/ckpt_002000k", "nano_12M_cos/ckpt_012000k") if g in gens]
    if len(want) == 2:
        return want
    m = meta[meta.generator.isin(gens)].sort_values("samples")
    m12 = m[m.family == "12M-run"]
    m = m12 if len(m12) >= 2 else m
    return list(dict.fromkeys([m.generator.iloc[0], m.generator.iloc[-1]])) if len(m) else []


def jget(joint: pd.DataFrame, g: str, b: float, cls: str, col: str = "reached") -> float:
    """One value of the joint table (sigma 1, all situations)."""
    if not len(joint):
        return np.nan
    j = joint[(joint.generator == g) & (joint.budget == b) & (joint.sigma == SIG_MAIN) & (joint.split == "all") &
              (joint.prob_class == cls)]
    return float(j[col].iloc[0]) if len(j) else np.nan


def fig_reach(e12: pd.DataFrame, meta: pd.DataFrame, out: Path, synth: bool) -> str:
    """For each generator, the share of the 53 actions some random draw already shows, the share the noise search adds,
    and the share not reached; three panels: within RMS 0.5 (what DSRL can use), with noise of ordinary size (the
    unconstrained search's hits at RMS <= 1.1, plus draws) and with noise of any size."""
    smp = dict(zip(meta.generator, meta.samples))
    gens = sorted([g for g in meta.generator if g in set(e12.generator)], key=lambda g: smp.get(g, np.inf))  # stable
    bud = list(e12.budget.unique())
    budgets = sorted(b for b in bud if np.isfinite(b)) + [b for b in bud if not np.isfinite(b)]
    inf = [b for b in budgets if not np.isfinite(b)]
    panels = [(b, "all") for b in budgets if np.isfinite(b)] + ([(inf[0], "typical"), (inf[0], "all")] if inf else [])
    cols = gen_colors(gens, meta)
    labels = dict(zip(meta.generator, meta.label))
    has_s = e12.coverage_sampled.notna().any()
    fig, axs = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.9 + 0.43 * len(gens)), sharey=True,
                            squeeze=False)
    axs = axs[0]
    y = np.arange(len(gens))[::-1]
    for ax, (b, mode) in zip(axs, panels):
        d = e12[e12.budget == b].set_index("generator")
        for yi, g in zip(y, gens):
            if g not in d.index:
                ax.text(1, yi, "not run", va="center", fontsize=12, color=INK2)
                continue
            r = d.loc[g]
            cov = 100 * (r.coverage_typical if mode == "typical" else r.coverage)
            sam = 100 * r.coverage_sampled if has_s else np.nan
            ax.barh(yi, 100, 0.72, color="#efefef", zorder=2)
            if np.isfinite(sam):
                ax.barh(yi, sam, 0.72, color=cols[g], zorder=3)
                ax.barh(yi, cov - sam, 0.72, left=sam, color=cols[g], alpha=0.38, zorder=3, hatch="///",
                        edgecolor="white", lw=0)
            else:
                ax.barh(yi, cov, 0.72, color=cols[g], zorder=3)
            txt = f"{cov:.0f}%"
            inside = cov > 80
            box = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
            ax.text(cov - 1 if inside else cov + 1, yi, txt, va="center", ha="right" if inside else "left",
                    fontsize=13, color=INK, zorder=4, bbox=box if inside else None)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("% of the 53 actions reached")
        negd = (d.neg_typical_dir if mode == "typical" else d.neg_reach_dir).max()
        ctl = f"150 mm controls reached: ≤ {pct(negd)}" if np.isfinite(negd) else ""
        head = {"all": f"noise {budget_label(b)}" + (" (what RL can use)" if np.isfinite(b) else ""),
                "typical": f"noise of ordinary size (RMS ≤ {RMS_RANDOM_MAX:g})"}[mode]
        ax.set_title(f"{head}\n{ctl}", fontsize=14)
    axs[0].set_yticks(y, [labels[g] for g in gens], fontsize=13, color=INK)  # text in ink, not the series colour
    hand = [Patch(color=INK2, label="a random draw already lands there" if has_s else "reached")]
    if has_s:
        hand += [Patch(facecolor=INK2, alpha=0.38, hatch="///", edgecolor="white", label="found by noise search")]
    hand += [Patch(color="#efefef", label="not reached")]
    fig.legend(handles=hand, loc="lower center", ncol=3, frameon=False, fontsize=13, columnspacing=1.6)
    pair = [g for g in PICKS_GEN if g in gens] or pick_pair(gens, meta)
    first = e12[e12.budget == budgets[0]].set_index("generator")
    line1 = (f"Moves still reachable within {budget_label(budgets[0])}: "
             + " → ".join(pct(first.loc[g].coverage) for g in pair) + " ("
             + " → ".join(tiny(g, meta) for g in pair) + ")")
    r0 = e12.iloc[0]
    st = f"{int(r0.restarts)} start" + ("s" if int(r0.restarts) != 1 else "")
    sub = [f"Solid: one of E1.1's 1,024 random draws per situation already lands that arm's 0.05 s move in the "
           f"move's bin.\nHatched: found by Adam search on the noise ({int(r0.iters)} steps, {st}, from the nearest "
           f"draw; fp32-checked).\nMiddle: the right panel's hits that used noise no larger than random draws have "
           f"(RMS ≤ {RMS_RANDOM_MAX:g}; a draw exceeds it with p = {P_RMS_GT:.3f}).\n"
           f"Controls: 150 mm moves, 2.5× the largest demo move, counted only in their own direction.\n",
           f"{frames_note(e12)} × 2 arms. More search steps reach more for the late models: the bars are lower "
           f"bounds."]
    top = title(fig, line1, "".join(sub), synth)
    finish(fig, out, "fig_vocab_reach.png", top, bottom=0.75 / fig.get_size_inches()[1])
    return line1


def fig_example(E11, E12, counts, cells, fr, meta, B, out: Path, synth: bool, example=None) -> str:
    gens = pick_pair(list(E11), meta)
    if not gens:
        return ""
    done = np.logical_and.reduce([E11[g]["done"] for g in gens])
    with_e12 = [g for g in gens if g in E12]
    if with_e12 and (done & np.logical_and.reduce([E12[g]["done"] for g in with_e12])).any():
        done = done & np.logical_and.reduce([E12[g]["done"] for g in with_e12])
    if example is not None:
        f, arm = example
        how = "chosen by hand"
    else:  # the situation x arm whose change in eff is closest to the median change: a typical case
        d = fr[(fr.sigma == SIG_MAIN) & (fr.horizon == "0.05s") & fr.frame.isin(np.flatnonzero(done))]
        p = d.pivot_table(index=["frame", "arm"], columns="generator", values="eff")
        delta = p[gens[-1]] - p[gens[0]] if len(gens) > 1 else p[gens[0]]
        f, arm = (delta - delta.median()).abs().idxmin()
        how = "the median case of the change between the models" if len(gens) > 1 else "the median case"
    f, arm = int(f), int(arm)
    names = grid.bin_names()
    speed = np.array(["slow"] * grid.N_DIR + ["fast"] * grid.N_DIR + ["hold"])
    fig = plt.figure(figsize=(13, 7.4))
    gs = fig.add_gridspec(2, len(gens), height_ratios=[3.2, 1.0], hspace=0.32, wspace=0.08)
    facts = []
    for col, g in enumerate(gens):
        ax = fig.add_subplot(gs[0, col])
        sx = fig.add_subplot(gs[1, col], sharex=ax)
        c = counts[g][(SIG_MAIN, "0.05s")][f, arm]
        n = int(c.sum())
        share = c[:K] / n
        order = np.lexsort((np.arange(K), -share))  # most likely first
        nz = int((share > 0).sum())
        ax.bar(np.arange(K), np.where(share[order] > 0, 100 * share[order], np.nan), 0.85,
               color=[SPEED_COL[speed[k]] for k in order], zorder=3)
        floor = 100 * 0.12 / n  # room below the one-draw line for the never-sampled note
        if nz < K:
            ax.axvspan(nz - 0.5, K - 0.5, color="#f1f1f1", zorder=0)
            ax.text(K - 1, 100 * 0.8 / n, f"never sampled: {K - nz} of 53", ha="right", va="top", fontsize=13,
                    color=INK2, zorder=4, bbox=dict(boxstyle="round,pad=0.2", fc="#f1f1f1", ec="none", alpha=0.9))
        ax.axhline(100 / n, color=INK2, ls=":", lw=1.2)
        ax.text(K - 0.6, 100 / n * 1.15, f"1 draw in {n:,}", ha="right", va="bottom", fontsize=12, color=INK2)
        top3 = "\n".join(f"{i + 1}. {names[k]}: {100 * share[k]:.0f}%" for i, k in enumerate(order[:min(3, nz)]))
        ax.text(0.98, 0.97, "most likely\n" + top3, transform=ax.transAxes, ha="right", va="top", fontsize=12.5,
                color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9), zorder=6)
        ax.set_yscale("log")
        ax.set_ylim(floor, 100)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        eff = np.exp(grid.entropy(c[:K]))
        ax.set_title(f"{meta[meta.generator == g].label.iloc[0]}: {eff:.1f} effective actions", fontsize=14)
        if col == 0:
            ax.set_ylabel("share of the noise (log)")
        else:
            ax.tick_params(labelleft=False, which="both")
        ax.tick_params(labelbottom=False)
        ax.grid(axis="x", visible=False)
        fact = dict(g=g, never=K - nz, eff=eff)
        if g in E12 and E12[g]["done"][f]:  # reach strip: one row per budget, a square per action, same order
            z = E12[g]
            tix = np.array([np.flatnonzero(z["target_bins"] == k)[0] for k in range(K)])
            bs = list(z["budgets"])
            xs = np.arange(K)
            for bi, b in enumerate(bs):
                R = cells[g]["reached"][f, bi, arm, tix][order]
                y = len(bs) - 1 - bi
                sx.scatter(xs[R == 1], np.full((R == 1).sum(), y), marker="s", s=30, color=INK, zorder=3)
                sx.scatter(xs[R == 0], np.full((R == 0).sum(), y), marker="s", s=30, facecolors="white",
                           edgecolors=GREY, zorder=3)
                fact[float(b)] = int(np.sum(R[nz:] == 1))
            sx.set_yticks(range(len(bs)), [budget_label(b) for b in bs[::-1]], fontsize=12.5)
            if col:
                sx.tick_params(labelleft=False)
            sx.set_ylim(-0.6, len(bs) - 0.4)
            if nz < K:
                sx.axvspan(nz - 0.5, K - 0.5, color="#f1f1f1", zorder=0)
        else:
            sx.text(0.5, 0.5, "no E1.2 for this model", transform=sx.transAxes, ha="center", va="center",
                    fontsize=13, color=INK2)
            sx.set_yticks([])
        sx.grid(False)
        sx.set_xlim(-0.8, K - 0.2)
        sx.set_xlabel("the 53 actions, most likely first")
        sx.set_title("reached by noise search: ■ yes  □ no", fontsize=12.5, color=INK2)
        facts.append(fact)
    fig.legend(handles=[Patch(color=SPEED_COL["fast"], label="fast move (8-60 mm in 0.05 s)"),
                        Patch(color=SPEED_COL["slow"], label="slow (1-8 mm)"),
                        Patch(color=SPEED_COL["hold"], label="hold (< 1 mm)")], loc="lower center", ncol=3,
               frameon=False, fontsize=13)
    task, split = TASKS[int(B["task"][f])], "held-out" if B["is_val"][f] else "training"
    line1 = f"One {task} situation, arm {arm}: " + ", ".join(
        f"{fc['eff']:.1f} effective actions at {tiny(fc['g'], meta)}" for fc in facts)
    reach = []
    for key, word in ((np.inf, "with any noise"), (0.5, "within RMS 0.5")):
        got = [fc for fc in facts if key in fc]
        if got:
            reach.append(f"{word} " + " and ".join(f"{fc[key]} of {fc['never']}" for fc in got))
    nd = int(counts[gens[0]][(SIG_MAIN, '0.05s')][f, arm].sum())
    line2 = (f"Bars: share of {nd:,} random noises (sigma 1) whose "
             f"0.05 s move of this arm lands in each action; no bar = never sampled.\n" +
             (f"Never-sampled actions still reached ({' vs '.join(tiny(fc['g'], meta) for fc in facts)}): "
              + "; ".join(reach) + ".\n" if reach else "") +
             f"Situation {f} ({split} demo frame), {how}.")
    top = title(fig, line1, line2, synth)
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.15, top=top - 0.06)
    fig.savefig(out / "fig_vocab_example.png", dpi=130)
    plt.close(fig)
    print("wrote", out / "fig_vocab_example.png")
    return line1


def place_labels(ax, xs, ys, texts, others=()):
    """Direct labels next to points: try near spots, then farther ones with a leader line. A spot costs: touching
    another label or point (1000 each), sitting almost as close to another point as to its own (500, near spots:
    leader lines make the link explicit), and pixels outside the panel. The cheapest spot wins. others: more
    points [(x, y)] to keep clear of (unlabelled markers in the same panel)."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    r = ax.figure.canvas.get_renderer()
    pts = ax.transData.transform(np.r_[np.c_[xs, ys], np.reshape(others, (-1, 2))])  # labelled points first
    box = ax.get_window_extent(r)
    placed = []
    near = [(7, 3, "left", "bottom"), (7, -3, "left", "top"), (-7, 3, "right", "bottom"), (-7, -3, "right", "top"),
            (0, 10, "center", "bottom"), (0, -10, "center", "top")]
    far = [(dx * 4, dy * 5, ha, va) for dx, dy, ha, va in near[:4]] + [(0, 32, "center", "bottom"),
                                                                      (0, -32, "center", "top")]

    def dist(bb, px, py):
        return np.hypot(max(bb.x0 - px, 0, px - bb.x1), max(bb.y0 - py, 0, py - bb.y1))

    def cost(bb, i, leader):
        pad = Bbox.from_extents(bb.x0 - 3, bb.y0 - 3, bb.x1 + 3, bb.y1 + 3)
        out = max(0, box.x0 - pad.x0) + max(0, pad.x1 - box.x1) + max(0, box.y0 - pad.y0) + max(0, pad.y1 - box.y1)
        hit = sum(1 for q in placed if pad.overlaps(q)) + sum(1 for px, py in pts if pad.contains(px, py))
        own = dist(bb, *pts[i])
        amb = not leader and any(dist(bb, *p) < 1.6 * own for j, p in enumerate(pts) if j != i)
        return 1000 * hit + 500 * amb + out

    for i, (x, y, t) in enumerate(zip(xs, ys, texts)):
        best = None
        for spot in near + far:
            dx, dy, ha, va = spot
            lead = dict(arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8, shrinkA=0, shrinkB=4)) \
                if spot in far else {}
            a = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=12,
                            color=INK2, zorder=5, **lead)
            a.update_positions(r)
            bb = Text.get_window_extent(a, r)  # the text alone (an annotation's own box includes its leader line)
            c = cost(bb, i, spot in far)
            if best is None or c < best[0]:
                if best is not None:
                    best[1].remove()
                best = (c, a, bb)
            else:
                a.remove()
            if c == 0:
                break
        placed.append(best[2])


RL_SHORT = {"2M snapshot": "2M", "2.4M cooldown": "2.4M cool-down", "6M snapshot": "6M",
            "6M finished": "6M finished", "12M finished": "12M"}


def fig_outcomes(G: pd.DataFrame, T: pd.DataFrame, out: Path, synth: bool) -> str:
    """Rows: effective number, coverage (RMS 0.5 open, ordinary-size noise filled). Columns: BC success, RL success
    (LiftTray), sample spread. On the RL panels the first series of a row carries the model names."""
    rows = []
    if "eff" in G and G.eff.notna().any():
        rows.append(("effective number of actions\n(one situation, 0.05 s)", [("eff", True, "")]))
    cov_lab = {"cov_0.5": "RMS ≤ 0.5", "cov_typ": "ordinary size", "cov_inf": "any noise"}
    covs = [c for c in ("cov_0.5", "cov_typ") if c in G and G[c].notna().any()]
    if covs:
        rows.append(("% of the 53 actions reached", [(c, c != "cov_0.5", cov_lab[c]) for c in covs]))
    ycols = [("success", "BC success, 320 scenes (%)", 100), ("rl", "RL success, LiftTray (%)", 100),
             ("spread_e1", "sample spread at 0.4 s (mm)", 1)]
    fig, axs = plt.subplots(len(rows), 3, figsize=(13, 4.4 * len(rows) + 2.0), squeeze=False)
    todo = []  # RL point labels, placed after the layout is final
    for ri, (xlab, series) in enumerate(rows):
        for ci, (y, ylab, ys) in enumerate(ycols):
            ax = axs[ri, ci]
            txt = []
            for m, filled, lab in series:
                scale = 100 if m.startswith("cov") else 1
                d = G[[m, y, "family", "rl_model"]].dropna(subset=[m, y])
                for fam in FAM_ORDER:
                    s = d[d.family == fam]
                    if len(s):
                        ax.scatter(scale * s[m], ys * s[y], s=70, marker="o" if filled else "s", zorder=3,
                                   color=COL[fam] if filled else "white", edgecolors=COL[fam], linewidths=1.8)
                if y == "rl":
                    xy = (scale * d[m].to_numpy(), ys * d[y].to_numpy(), [RL_SHORT.get(v, v) for v in d.rl_model])
                    if m == series[0][0]:  # label the row's first series; the others are obstacles
                        todo.append([ax, *xy, []])
                    elif todo and todo[-1][0] is ax:
                        todo[-1][4] = np.c_[xy[0], xy[1]]
                t = T[(T.metric == m) & (T.outcome == y)]
                pre = f"{lab}: " if lab else ""
                if len(t):
                    t = t.iloc[0]
                    s = f"{pre}ρ = {num(t.rho)} (n = {int(t.n)})"
                    if np.isfinite(t.partial_rho):
                        s += f", beyond spread {num(t.partial_rho)}"
                    elif y == "rl":
                        s += ", descriptive"
                    txt.append(s)
                else:
                    txt.append(f"{pre}too few models")
            ax.text(0.02, 0.98, "\n".join(txt), transform=ax.transAxes, ha="left", va="top", fontsize=12,
                    color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85), zorder=6)
            ax.set_xlabel(xlab, fontsize=14)
            ax.set_ylabel(ylab, fontsize=14)
            ax.margins(x=0.25 if y == "rl" else 0.12)  # RL panels: room for the point labels
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + (0.22 + 0.1 * len(series)) * (hi - lo))  # room for the statistics box
    fams = set(G.dropna(subset=[c for c in ["eff", *covs] if c in G], how="all").family)  # every plotted model
    extra = [Line2D([], [], color=INK2, marker="o", lw=0, ms=8, label="filled: noise of ordinary size"),
             Line2D([], [], color=INK2, marker="s", lw=0, ms=8, mfc="white", label="open: RMS ≤ 0.5")] if covs else []
    h = [Line2D([], [], color=COL[f], marker="o", lw=0, ms=8, label=FAM[f]) for f in FAM_ORDER if f in fams]
    fig.legend(handles=h + extra, loc="lower center", ncol=3, frameon=False, fontsize=13, columnspacing=1.4,
               handletextpad=0.3)
    crit, line1 = "", "Vocabulary measures against outcomes (too few models to test beyond spread)"
    for m, word in (("eff", "Effective number"), ("cov_0.5", "Coverage within RMS 0.5")):  # first testable one
        t = T[(T.metric == m) & (T.outcome == "success")]
        if len(t) and np.isfinite(t.iloc[0].partial_rho):
            t = t.iloc[0]
            adds = abs(t.partial_rho) >= t.detectable_abs_r
            line1 = (f"{word} ranks BC success at {num(t.rho)}, and "
                     + (f"adds {num(t.partial_rho)} beyond sample spread" if adds else
                        f"adds nothing clear beyond sample spread ({num(t.partial_rho)})"))
            crit = f" (±{t.detectable_abs_r:.2f} needed for p < 0.05 with {int(t.n)} models)"
            break
    ts = T[(T.metric == "eff") & (T.outcome == "spread_e1")]
    line2 = ("Each dot is one model with 1.5 s chunks. ρ: Spearman rank correlation. Beyond spread: partial rank "
             "correlation controlling\nfor sample spread" + crit + ". RL: DSRL on LiftTray, 80 tries, five models "
             "(descriptive).\nSpread: E1's sample spread after 0.4 s." +
             (f" Effective number vs spread: ρ = {num(ts.iloc[0].rho)}." if len(ts) else ""))
    top = title(fig, line1, line2, synth)
    fig.tight_layout(rect=(0, 0.8 / fig.get_size_inches()[1], 1, top))  # 0.8 in at the bottom for the legend
    for ax, xs, ys, tx, oth in todo:
        place_labels(ax, xs, ys, tx, oth)
    fig.savefig(out / "fig_vocab_vs_outcomes.png", dpi=130)
    plt.close(fig)
    print("wrote", out / "fig_vocab_vs_outcomes.png")
    return line1


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", required=True, help="comma-separated folders with e11_*.npz / e12_*.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--bundle", default=str(BUNDLE))
    p.add_argument("--metrics", default=str(METRICS))
    p.add_argument("--rl", default=str(RL_CSV))
    p.add_argument("--example", default="", help="FRAME,ARM for fig_vocab_example (default: the median case)")
    p.add_argument("--conv", default="", help="folder of a longer-search probe run (--iters 150): conv_steps.csv")
    a = p.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    runs = load_runs([d for d in a.runs.split(",") if d])
    E11, E12 = runs["e11"], runs["e12"]
    if not E11 and not E12:
        sys.exit(f"no e11_*.npz or e12_*.npz with a finished frame under {a.runs}")
    synth = any(z["synthetic"] for k in runs for z in runs[k].values())
    bz = np.load(Path(a.bundle).expanduser())
    B = {k: bz[k] for k in ("task", "is_val", "demo_first", "demo_step8", "demo_pad8", "demo_task", "demo_is_val")}
    for kind in runs:
        for g, z in runs[kind].items():
            assert len(z["done"]) == len(B["task"]), f"{g}: {len(z['done'])} frames, bundle has {len(B['task'])}"
    meta = load_meta(sorted(set(E11) | set(E12)), Path(a.metrics).expanduser(), Path(a.rl).expanduser())
    print(f"generators: {len(E11)} with E1.1, {len(E12)} with E1.2" + ("  [SYNTHETIC INPUTS]" if synth else ""))

    # demo vocabulary
    demo, demo_bins = demo_vocab(B)
    demo.to_csv(out / "vocab_demo.csv", index=False)
    demo_bins.to_csv(out / "vocab_demo_bins.csv", index=False)
    print(demo[demo.split == "all"].round(3).to_string(index=False))

    # E1.1
    fr = e11 = tt = pd.DataFrame()
    counts = {}
    if E11:
        edges = grid.edges_per_dof(B["demo_first"].astype(np.float64))
        fr, e11, tt, counts = e11_tables(E11, B, edges, meta)
        fr.to_csv(out / "vocab_e11_frames.csv", index=False)
        e11.to_csv(out / "vocab_e11.csv", index=False)
        tt.to_csv(out / "vocab_e11_by_task.csv", index=False)
        print(e11[["label", "sigma", "horizon", "n_draws", "n_frames", "D", "eff", "eff_val", "eff_train", "top1",
                   "top3", "bins_hit", "bins_1pct", "unseen", "over", "eff_pooled"]].round(3).to_string(index=False))

    # E1.2 and the joint table
    cells = {g: e12_cells(z) for g, z in E12.items()}
    e12 = e12_table(E12, cells, B, meta) if E12 else pd.DataFrame()
    joint = joint_table(E11, E12, counts, cells, B) if (E11 and E12) else pd.DataFrame()
    checks = []
    if len(e12):
        e12.to_csv(out / "vocab_e12.csv", index=False)
        print(e12[["label", "budget", "n_frames", "coverage", "coverage_sampled", "search_reach", "coverage_it25",
                   "coverage_it50", "coverage_val", "coverage_train", "neg_reach", "neg_reach_dir", "it_median",
                   "share_it_last", "rms_median", "share_rms_gt_1_1", "err0_mm_unreached", "err_mm_unreached"]]
              .round(3).to_string(index=False))
        for r in e12.itertuples():
            if np.isfinite(r.neg_reach) and r.neg_reach > 0.05:
                checks.append(f"WARNING {r.label}, {r.budget_label}: negative controls reached {pct(r.neg_reach)}")
    if len(joint):
        joint.to_csv(out / "vocab_joint.csv", index=False)
        j = joint[(joint.sigma == SIG_MAIN) & (joint.split == "all")]
        print(j.pivot_table(index=["generator", "budget"], columns="prob_class", values="reached", dropna=False)
              .reindex(columns=list(CLASSES)).round(3).to_string())
        cons = consistency(E11, E12, counts, cells)
        if len(cons):
            cons.to_csv(out / "vocab_consistency.csv", index=False)
            for r in cons.itertuples():
                need = 0.99 if r.exact else 0.9  # unconstrained: the very same draws; RMS 0.5: shrunk onto the ball
                flag = "ok" if r.agree_seen >= need else "WARNING"
                checks.append(f"{flag}: {r.generator}, {r.budget_label}: probe's "
                              f"sampled counts vs E1.1 sigma {r.sigma:g} agree on {pct(r.agree_seen)} of cells "
                              f"(largest gap {r.max_abs_gap:.0f} draws)")
        for r in j[(j.prob_class == CLASSES[-1]) & (j.budget >= 1)].itertuples():  # sanity: common actions reachable
            ok = not np.isfinite(r.reached) or r.reached >= 0.95
            checks.append(f"{'ok' if ok else 'WARNING'}: {r.generator}, {r.budget_label}: targets sampled >= 5% "
                          f"reached {pct(r.reached)} (n = {r.n_cells}{', too few to judge' if r.n_cells < 20 else ''})")
    for c in checks:
        print("check:", c)

    if a.conv:  # the longer-search check: how much a 40-step search misses
        cv = conv_table(Path(a.conv).expanduser(), meta)
        cv.to_csv(out / "conv_steps.csv", index=False)
        print(cv.pivot_table(index=["label", "frame", "budget_label"], columns="steps", values="reached").round(2)
              .to_string())

    # change along training, outcomes
    ch = change_table(E11, E12, fr, cells, meta) if E11 else pd.DataFrame()
    if len(ch):
        ch.to_csv(out / "vocab_change.csv", index=False)
        print(ch.reindex(columns=["pair", "budget_label", "eff_a", "eff_b", "d_eff", "div_dir", "cov_a", "cov_b",
                                  "d_cov", "cov_dir", "verdict"]).round(3).to_string(index=False))
    G = generator_table(meta, e11, e12, joint)
    T = outcome_tests(G)
    if len(T):
        T.to_csv(out / "vocab_vs_outcomes.csv", index=False)
        print(T.round(3).to_string(index=False))

    # figures
    heads = {}
    if len(e11):
        d11 = e11.merge(meta[["generator"]], on="generator")
        heads["fig_vocab_occupancy"] = fig_occupancy(
            d11, demo, out, synth, "fig_vocab_occupancy.png",
            [(SIG_MAIN, "0.05s", "eff", "effective number of actions",
              "How many actions share the noise (0.05 s, sigma 1)"),
             (SIG_MAIN, "0.05s", "top1", "share of the noise (%)", "The most likely action's share (0.05 s, sigma 1)")],
            main=True)
        heads["fig_vocab_occupancy_more"] = fig_occupancy(
            d11, demo, out, synth, "fig_vocab_occupancy_more.png",
            [(SIG_MAIN, "0.4s", "eff", "effective number of actions", "0.4 s move (one RL decision), sigma 1"),
             (SIG_DSRL, "0.05s", "eff", "effective number of actions", "0.05 s move, sigma 0.5 (DSRL's region)")],
            main=False)
        ex = tuple(int(v) for v in a.example.split(",")) if a.example else None
        heads["fig_vocab_example"] = fig_example(E11, E12, counts, cells, fr, meta, B, out, synth, ex)
    if len(e12):
        heads["fig_vocab_reach"] = fig_reach(e12, meta, out, synth)
    if len(G) and ("eff" in G or "cov_inf" in G):
        heads["fig_vocab_vs_outcomes"] = fig_outcomes(G, T, out, synth)

    # summary
    def rec(df):
        return json.loads(df.replace([np.inf, -np.inf], np.nan).to_json(orient="records")) if len(df) else []
    dsum = demo[demo.split == "all"].groupby("horizon")[["bins_used", "bins_1pct", "D", "eff"]].mean()
    summary = dict(
        synthetic=synth, runs=a.runs,
        inputs={k: {g: dict(source=z["source"], frames_done=int(z["done"].sum()),
                            **({"n": int(z["n"])} if k == "e11" else {"restarts": int(z["restarts"]),
                                                                      "iters": int(z["iters"])}))
                    for g, z in runs[k].items()} for k in runs},
        demo_vocabulary=json.loads(dsum.to_json(orient="index")),
        generators=rec(G.drop(columns=["fam_rank"])), checks=checks, change=rec(ch), outcomes=rec(T), headlines=heads,
        notes=dict(rms_random_gt_1_1=P_RMS_GT, div_tol=DIV_TOL, cov_tol=COV_TOL, n_boot=N_BOOT))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
