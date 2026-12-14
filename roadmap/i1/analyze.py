"""I1 analysis: combine the per-generator metrics, test whether mode count and coverage add anything beyond sample
spread in ranking BC success, and draw the figures. System python (numpy, scipy, pandas, matplotlib):

    python3 -I roadmap/i1/analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

OUT = Path.home() / "data/learnrl/reports/roadmap/i1"
E1 = Path(__file__).resolve().parents[2] / "reports/followups/e1/results/success_join.csv"
E5 = Path(__file__).resolve().parents[2] / "reports/followups/e5/results/e5_summary.csv"
INK, INK2, GREY = "#191919", "#666666", "#9c9c9c"
COL = {"12M-run": "#257de0", "6M-run": "#f47230", "finished": "#2a9d5c", "cool-down": "#8a5cc2", "E5": GREY}
plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.dpi": 130, "lines.linewidth": 2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.parse_math": False,
})


# Plain names for the model groups (figure legends)
FAM = {"12M-run": "12M run (a model every 2M)", "6M-run": "6M run (a model every 1M)",
       "finished": "separate 1M and 3M runs", "cool-down": "6M run, cooled down early"}


def num(x: float) -> str:
    """Signed 2-decimal number with a true minus sign; a value that rounds to zero prints as 0.00."""
    s = f"{x:+.2f}"
    return "0.00" if s in ("+0.00", "-0.00") else s.replace("-", "−")


def title(fig, line1: str, line2: str = "") -> float:
    """Bold message line, then a grey subtitle (may hold '\\n'), stacked from the top. A line's font shrinks until
    it fits the width. Returns the figure fraction left below the header (tight_layout's rect top)."""
    w, h = fig.get_size_inches()
    r = fig.canvas.get_renderer()
    y = 1 - 0.1 / h
    for txt, size, low, kw in ((line1, 17, 14, dict(fontweight="bold", color=INK)), (line2, 14.5, 13, dict(color=INK2))):
        if not txt:
            continue
        t = fig.text(0.01, y, txt, ha="left", va="top", fontsize=size, **kw)
        while t.get_window_extent(r).width > 0.98 * w * fig.dpi and size > low:
            size -= 0.5
            t.set_fontsize(size)
        if t.get_window_extent(r).width > 0.98 * w * fig.dpi:
            print("WARNING: header line too wide:", txt[:70])
        y -= t.get_window_extent(r).height / (h * fig.dpi) + 0.08 / h
    return y - 0.05 / h


def finish(fig, name: str, top: float = 0.84, bottom: float = 0.0):
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("wrote", OUT / name)


def load(sub: str) -> dict:
    return {json.loads(p.read_text())["generator"]: json.loads(p.read_text()) for p in sorted((OUT / sub).glob("*.json"))}


def family(name: str, group: str) -> str:
    if group.startswith("12M-run"):
        return "12M-run"
    if group.startswith("6M-run"):
        return "6M-run"
    if group == "E5 chunk length":
        return "E5"
    return group


def table() -> pd.DataFrame:
    modes, cov, selfc = load("modes"), load("coverage"), load("coverage_self")
    e1 = pd.read_csv(E1)
    e5 = pd.read_csv(E5)
    rows = []
    for g, m in modes.items():
        run, ckpt = g.split("/")
        r = dict(generator=g, group=m["group"], family=family(g, m["group"]), samples=m["samples"], H=m["H"],
                 modes=m["modes_gmm_all"], multimodal=m["multimodal_frac_all"], modes_agg=m["modes_agg_all"],
                 spread_own=m["spread_val"], spread_own_all=m["spread_all"])
        hit = e1[(e1.run == run) & (e1.ckpt == ckpt)]
        if len(hit):
            r.update(success=float(hit.success.iloc[0]), spread_e1=float(hit.spread_s8.iloc[0]),
                     loss=float(hit.loss.iloc[0]), success_lifttray=float(hit.success_LiftTray.iloc[0]))
        elif m["H"] != 30:
            h = e5[(e5.H == m["H"]) & (e5.kind == "E5")]
            r.update(success=float(h.success.iloc[0]), success_lifttray=float(h.LiftTray.iloc[0]))
        c = cov.get(g)
        if c:
            r.update(coverage=c["coverage_all"], coverage_val=c["coverage_val"], coverage_train=c["coverage_train"],
                     coverage_nontrivial=c["coverage_nontrivial_all"], zero_coverage=c["zero_coverage_all"],
                     best_pos=c["best_pos_median_all"], zero_pos=c["zero_pos_median_all"],
                     rms_needed=c["rms_needed_median"], cov_seconds=c["seconds"],
                     uncov_best_pos=float(np.median([x["best_pos"] for x in c["rows"] if x["steps"] is None
                                                     or x["steps"] < 0] or [np.nan])))
        sc = selfc.get(g)
        if sc:
            r.update(self_coverage=sc["coverage_all"])
        rows.append(r)
    df = pd.DataFrame(rows).sort_values(["family", "samples"]).reset_index(drop=True)
    df.to_csv(OUT / "i1_metrics.csv", index=False)
    return df


def partial_spearman(y, x, z):
    """Spearman partial correlation of y and x controlling for z (ranks, then Pearson partial); p from t, n-3 df."""
    ry, rx, rz = (stats.rankdata(v) for v in (y, x, z))
    r_yx, r_yz, r_xz = (np.corrcoef(a, b)[0, 1] for a, b in ((ry, rx), (ry, rz), (rx, rz)))
    r = (r_yx - r_yz * r_xz) / np.sqrt((1 - r_yz ** 2) * (1 - r_xz ** 2))
    n = len(y)
    t = r * np.sqrt((n - 3) / max(1e-12, 1 - r ** 2))
    return float(r), float(2 * stats.t.sf(abs(t), n - 3))


def tests(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for label, sub, base in (("16 H=30 checkpoints, spread = E1's", df[df.H == 30], "spread_e1"),
                             ("16 H=30 checkpoints, spread = this run's", df[df.H == 30], "spread_own"),
                             ("all 21 (incl. E5 chunk lengths), spread = this run's", df, "spread_own")):
        for m in ("modes", "multimodal", "modes_agg", "coverage", "coverage_val", "coverage_train",
                  "coverage_nontrivial", "zero_pos"):
            if m not in sub or base not in sub:
                continue
            d = sub[["success", base, m]].dropna()
            if len(d) < 6:
                continue
            rho, p = stats.spearmanr(d.success, d[m])
            rho_b, _ = stats.spearmanr(d.success, d[base])
            pr, pp = partial_spearman(d.success.values, d[m].values, d[base].values)
            crit = stats.t.ppf(0.975, len(d) - 3)
            out.append(dict(set=label, metric=m, n=len(d), rho_success=rho, p=p, rho_spread_success=rho_b,
                            partial_rho=pr, partial_p=pp, detectable_abs_r=crit / np.sqrt(len(d) - 3 + crit ** 2)))
    t = pd.DataFrame(out)
    t.to_csv(OUT / "i1_beyond_spread.csv", index=False)
    return t


def covered_vec(name: str, split: str = "all") -> np.ndarray:
    c = json.loads((OUT / "coverage" / (name.replace("/", "__") + ".json")).read_text())
    rows = [x for x in c["rows"] if split == "all" or x["val"] == (split == "val")]
    return np.array([x["steps"] is not None and x["steps"] >= 0 for x in rows])


def paired() -> pd.DataFrame:
    """Exact McNemar tests on the same 24 frames: is coverage different between two checkpoints?"""
    pairs = [("nano_12M_cos/ckpt_002000k", "nano_12M_cos/ckpt_006000k"),
             ("nano_12M_cos/ckpt_006000k", "nano_12M_cos/ckpt_012000k"),
             ("nano_12M_cos/ckpt_002000k", "nano_12M_cos/ckpt_012000k"),
             ("nano_eb_6M_cos/ckpt_001000k", "nano_eb_6M_cos/ckpt_006000k"),
             ("nano_ea_1M_cos/ckpt_001000k", "nano_12M_cos/ckpt_012000k")]
    out = []
    for a, b in pairs:
        for split in ("all", "val", "train"):
            try:
                va, vb = covered_vec(a, split), covered_vec(b, split)
            except FileNotFoundError:
                continue
            only_a, only_b = int((va & ~vb).sum()), int((vb & ~va).sum())
            p = stats.binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
            out.append(dict(a=a, b=b, split=split, n=len(va), cov_a=va.mean(), cov_b=vb.mean(), only_a=only_a,
                            only_b=only_b, mcnemar_p=p))
    t = pd.DataFrame(out)
    t.to_csv(OUT / "i1_paired_coverage.csv", index=False)
    return t


def _lines(ax, d, col, scale=1.0, fams=("12M-run", "6M-run", "finished", "cool-down"), label=True, ls="-",
           mfc=None, suffix=""):
    for fam in fams:
        s = d[d.family == fam].sort_values("samples")
        if not len(s):
            continue
        style = ls + "o" if fam in ("12M-run", "6M-run") else "D"
        ax.plot(s.samples / 1e6, scale * s[col], style, color=COL[fam], ms=8, mfc=mfc or COL[fam],
                label=(FAM[fam] + suffix) if label else None)


RL_MODELS = (2_000_000, 6_000_000, 12_000_000)  # the 12M run's models that RL was tested on (E2)
RING_LABEL = "the 3 models RL was tested on"


def ring_rl(ax, s12: pd.DataFrame, col: str, fmt, spots, scale: float = 1.0, label: bool = True):
    """Ring the 12M run's 2M, 6M and 12M models and label each with its value. spots: per model, the label's
    (dx, dy) offset in points and its (ha, va) alignment."""
    x = np.array(RL_MODELS) / 1e6
    y = [scale * s12[col][m] for m in RL_MODELS]
    ax.scatter(x, y, s=340, facecolors="none", edgecolors=INK, linewidths=1.8, zorder=4,
               label=RING_LABEL if label else None)
    for m, xi, yi, (dx, dy, ha, va) in zip(RL_MODELS, x, y, spots):
        ax.annotate(f"{m // 1_000_000}M: {fmt(yi)}", (xi, yi), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=13, fontweight="bold", color=INK, zorder=5)


def seq(s12: pd.DataFrame, col: str, fmt, scale: float = 1.0) -> str:
    """'a → b → c' for the 2M, 6M and 12M models."""
    return " → ".join(fmt(scale * s12[col][m]) for m in RL_MODELS)


def fig_training(df: pd.DataFrame):
    d = df[df.H == 30]
    s12 = d[d.family == "12M-run"].set_index("samples")
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.8))
    _lines(axs[0], d, "spread_own")
    ring_rl(axs[0], s12, "spread_own", lambda v: f"{v:.1f} mm",
            ((10, 10, "left", "bottom"), (10, 10, "left", "bottom"), (8, 14, "right", "bottom")))
    axs[0].set_title("Spread: how far apart random movements end up after 0.4 s", fontsize=14)
    axs[0].set_ylabel("spread (mm)")
    axs[0].set_ylim(0, 42)
    _lines(axs[1], d, "modes", label=False)
    ring_rl(axs[1], s12, "modes", lambda v: f"{v:.2f}",
            ((0, 14, "center", "bottom"), (0, 14, "center", "bottom"), (8, 14, "right", "bottom")), label=False)
    axs[1].set_title("Clearly different movements proposed for one situation", fontsize=14)
    axs[1].set_ylabel("distinct movements per situation")
    axs[1].set_ylim(1.0, 1.6)
    for ax in axs:
        ax.set_xlabel("training examples seen (millions)")
    axs[0].legend(frameon=False, loc="lower left")
    top = title(fig, f"Training cuts the spread {seq(s12, 'spread_own', lambda v: f'{v:.0f}')} mm, but distinct "
                     f"movements only {seq(s12, 'modes', lambda v: f'{v:.2f}')} per situation",
                "Numbers: the 12M run's 2M, 6M and 12M models (ringed), the three RL was tested on. "
                "48 situations from demos of 8 tasks.\n"
                "Spread as measured here: 32 random movements per situation, on the 24 unseen-demo situations.\n"
                "Distinct movements: groups of 0.4 s hand paths that are clearly apart, each with at least 5% of "
                "32 random movements.")
    finish(fig, "fig_i1_vs_training.png", top)


def fig_coverage(df: pd.DataFrame, pt: pd.DataFrame):
    from matplotlib.lines import Line2D
    d = df[df.H == 30]
    s12 = d[d.family == "12M-run"].set_index("samples")
    fig, ax = plt.subplots(figsize=(13, 6.8))
    for fam in ("12M-run", "6M-run"):
        s = d[d.family == fam].sort_values("samples")
        ax.plot(s.samples / 1e6, 100 * s.coverage_train, "-o", color=COL[fam], ms=8, label=FAM[fam])
        ax.plot(s.samples / 1e6, 100 * s.coverage_val, "--o", color=COL[fam], ms=8, mfc="white")
    for fam in ("finished", "cool-down"):
        s = d[d.family == fam]
        ax.plot(s.samples / 1e6, 100 * s.coverage_train, "D", color=COL[fam], ms=8, label=FAM[fam])
        ax.plot(s.samples / 1e6, 100 * s.coverage_val, "D", color=COL[fam], ms=8, mfc="white")
    pct = lambda v: f"{v:.0f}%"  # noqa: E731
    ring_rl(ax, s12, "coverage_train", pct, ((-8, 10, "right", "bottom"), (0, 14, "center", "bottom"),
                                             (-10, 10, "right", "bottom")), scale=100)
    ring_rl(ax, s12, "coverage_val", pct, ((0, -14, "center", "top"), (0, 14, "center", "bottom"),
                                           (-8, -12, "right", "top")), scale=100, label=False)
    # direct labels on stretches where only the 12M run is drawn
    ax.annotate("training demos", (9, 100 * s12.coverage_train[8_000_000]), xytext=(0, 10),
                textcoords="offset points", ha="center", va="bottom", fontsize=13, color=INK2)
    ax.annotate("unseen demos", (7, 50 * (s12.coverage_val[6_000_000] + s12.coverage_val[8_000_000])),
                xytext=(0, -12), textcoords="offset points", ha="center", va="top", fontsize=13, color=INK2)
    ax.set_ylim(0, 113)
    ax.set_xlabel("training examples seen (millions)")
    ax.set_ylabel("% of demo movements reachable")
    models = ax.get_legend_handles_labels()
    styles = [Line2D([], [], color=INK2, ls="-", marker="o", ms=8, label="training demos"),
              Line2D([], [], color=INK2, ls="--", marker="o", ms=8, mfc="white", label="unseen demos")]
    # the wider legend must be ax.legend_ (tight_layout ignores legends added with add_artist)
    ax.add_artist(ax.legend(handles=styles, frameon=False, loc="lower left", bbox_to_anchor=(1.0, 0.0),
                            fontsize=12.5, title="Situations from", title_fontsize=13, alignment="left"))
    ax.legend(*models, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=12.5, title="Models",
              title_fontsize=13, alignment="left")
    r = pt[(pt.a == "nano_12M_cos/ckpt_006000k") & (pt.b == "nano_12M_cos/ckpt_012000k") & (pt.split == "val")]
    top = title(fig, f"Unseen demos stay reachable to 6M, then drop ({seq(s12, 'coverage_val', pct, 100)}); "
                     f"training demos rise ({seq(s12, 'coverage_train', pct, 100)})",
                "Reachable: some noise within the RL controller's limit makes the model reproduce the demo's 0.4 s "
                "movement to within 5 mm and 3°.\nNumbers: the 12M run's 2M, 6M and 12M models (ringed), the three "
                "RL was tested on. 16 unseen-demo, 8 training-demo situations.\n"
                f"From 6M to 12M, {int(r.only_a.iloc[0])} unseen demos became unreachable and {int(r.only_b.iloc[0])} "
                f"became reachable (p = {r.mcnemar_p.iloc[0]:.2f}): suggestive only. Demos of 8 tasks.")
    finish(fig, "fig_i1_coverage.png", top)


def fig_beyond(df: pd.DataFrame, t: pd.DataFrame):
    d = df[df.H == 30].dropna(subset=["success"])
    fig, axs = plt.subplots(1, 3, figsize=(13, 6.6))
    tt = t[t.set.str.startswith("16 H=30 checkpoints, spread = E1")].set_index("metric")
    for ax, col, lab in ((axs[0], "spread_e1", "spread after 0.4 s (mm)"),
                         (axs[1], "modes", "distinct movements per situation"),
                         (axs[2], "coverage", "% of demo movements reachable")):
        for fam in ("12M-run", "6M-run", "finished", "cool-down"):
            s = d[d.family == fam]
            if col not in s:
                continue
            x = 100 * s[col] if col == "coverage" else s[col]
            ax.scatter(x, 100 * s.success, color=COL[fam], s=70, label=FAM[fam] if ax is axs[0] else None, zorder=3)
        ax.set_xlabel(lab)
        if col == "spread_e1":
            rho = stats.spearmanr(d.success, d.spread_e1)[0]
            ax.set_title(f"ranks BC success: {num(rho)}\n(spread is the baseline)", fontsize=14)
        elif col in tt.index:
            r = tt.loc[col]
            ax.set_title(f"ranks BC success: {num(r.rho_success)}\nextra beyond spread: {num(r.partial_rho)}",
                         fontsize=14)
    axs[0].set_ylabel("BC success (%)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=13, columnspacing=1.5, handletextpad=0.3)
    crit = tt.detectable_abs_r.iloc[0] if len(tt) else np.nan
    pm = tt.partial_rho.get("modes", np.nan)
    pc = tt.partial_rho.get("coverage", np.nan)
    line1 = ("Distinct movements or reachability predicts BC success better than spread alone"
             if max(abs(pm), abs(pc)) >= crit else
             "Neither distinct movements nor reachability predicts BC success better than spread alone")
    top = title(fig, line1,
                "Each dot is one of 16 models with 1.5 s movements. BC (random noise) success on 320 scenes of 8 tasks.\n"
                "Spread: 4 random movements, unseen demos. Ranks BC success: rank correlation with BC success (−1 to 1).\n"
                "Extra beyond spread: extra predictive value after accounting for spread (near 0 = adds nothing; "
                f"±{crit:.2f} needed for p < 0.05).")
    finish(fig, "fig_i1_beyond_spread.png", top, bottom=0.06)


def main():
    df = table()
    t = tests(df)
    pd.set_option("display.width", 220)
    print(df[["generator", "family", "samples", "H", "success", "spread_e1", "spread_own", "modes", "multimodal",
              "modes_agg"] + [c for c in ("coverage", "coverage_val", "coverage_train", "coverage_nontrivial",
                                          "zero_coverage", "uncov_best_pos", "zero_pos", "rms_needed", "self_coverage")
                              if c in df]].round(3).to_string())
    print(t.round(3).to_string())
    pt = paired()
    print(pt.round(3).to_string())
    fig_training(df)
    fig_coverage(df, pt)
    fig_beyond(df, t)


if __name__ == "__main__":
    main()
