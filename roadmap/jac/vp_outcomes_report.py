"""Tables and figures for vp_outcomes.py's output (run that first). System python3 -I (numpy, scipy, pandas, mpl).

Writes to ~/data/learnrl/reports/roadmap/jac/: summary_outcomes.csv, summary_vp.csv, summary_vp_curve.csv,
fig_outcome_vs_spread.png, fig_vp.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path.home() / "data/learnrl/reports/roadmap/jac"
CKS = ("2M", "6M", "12M")
STAGES = ("pregrasp", "prelift")
STAGE_LABEL = {"pregrasp": "just before the grasp", "prelift": "just before the lift"}
INK, INK2, GRID = "#1a1a1a", "#5f5f5f", "#e6e6e6"
# E2 (follow-ups report): LiftTray success after DSRL v4, last two tests (80 episodes), and BC alone (80 episodes)
RL = {"2M": 74 / 80, "6M": 74 / 80, "12M": 59 / 80}
BC = {"2M": 32 / 80, "6M": 51 / 80, "12M": 47 / 80}
# E1 (reports/followups/e1/results/per_task.csv): LiftTray held-out frames, mean pairwise distance of 4 sampled chunks
E1_SPREAD8 = {"2M": 42.878, "6M": 26.446, "12M": 13.965}
B = 2000


def setup():
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 13,
                         "ytick.labelsize": 13, "legend.fontsize": 12.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9a9a9a", "axes.grid": True,
                         "grid.color": GRID, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.parse_math": False})


def title(fig, a, b) -> float:
    """Bold message line, then a grey subtitle (may hold '\n'), stacked from the top. A line's font shrinks until
    it fits the width. Returns the figure fraction left below the header (tight_layout's rect top)."""
    w, h = fig.get_size_inches()
    r = fig.canvas.get_renderer()
    y = 1 - 0.1 / h
    for txt, size, low, kw in ((a, 17, 14, dict(fontweight="bold", color=INK)), (b, 14, 13, dict(color=INK2))):
        t = fig.text(0.012, y, txt, ha="left", va="top", fontsize=size, **kw)
        while t.get_window_extent(r).width > 0.976 * w * fig.dpi and size > low:
            size -= 0.5
            t.set_fontsize(size)
        if t.get_window_extent(r).width > 0.976 * w * fig.dpi:
            print("WARNING: header line too wide:", txt[:70])
        y -= t.get_window_extent(r).height / (h * fig.dpi) + 0.08 / h
    return y - 0.05 / h


def arrows(vals, fmt) -> str:
    """'a → b → c' for the 2M, 6M and 12M models."""
    return " → ".join(fmt(v) for v in vals)


def boot_means(x, rng):
    """x [states, 3 ckpts] -> bootstrap means over states [B, 3] (paired: one resample serves all checkpoints)."""
    idx = rng.integers(0, len(x), (B, len(x)))
    return x[idx].mean(1)


def main():
    setup()
    d = json.loads((OUT / "vp_outcomes_raw.json").read_text())
    st = pd.DataFrame(d["states"])
    au = pd.DataFrame(d["auc_units"])
    st["mixed8"] = ((st.gain8 * 256 >= 5) & ((1 - st.gain8) * 256 >= 5)).astype(float)  # the noise decides the outcome
    rng = np.random.default_rng(0)

    # ---- (b) outcome diversity and spread per stage x checkpoint, paired bootstrap over the 12 states
    metrics = ("spread8_mm", "spreadH_mm", "H8_bits", "HS_bits", "ncat8", "ncatS", "gain8", "gainS", "any8", "mixed8")
    rows, idx_rows = [], []
    for stage in STAGES + ("start",):
        q = st[st.stage == stage]
        for m in metrics:
            x = q.pivot(index="seed", columns="ck", values=m)[list(CKS)].astype(float).to_numpy()
            bm = boot_means(x, rng)
            for j, ck in enumerate(CKS):
                r = {"stage": stage, "metric": m, "ck": ck, "mean": x[:, j].mean(), "states": len(x),
                     "lo": np.percentile(bm[:, j], 2.5), "hi": np.percentile(bm[:, j], 97.5)}
                if j:
                    dd = bm[:, j] - bm[:, j - 1]
                    r["diff_prev_lo"], r["diff_prev_hi"] = np.percentile(dd, [2.5, 97.5])
                rows.append(r)
            if stage in STAGES and m in ("spread8_mm", "H8_bits", "mixed8"):
                base = np.where(bm[:, 0] > 0, bm[:, 0], np.nan)
                for j, ck in enumerate(CKS):
                    ratio = 100 * bm[:, j] / base
                    idx_rows.append({"stage": stage, "metric": m, "ck": ck,
                                     "idx": 100 * x[:, j].mean() / x[:, 0].mean(),
                                     "lo": np.nanpercentile(ratio, 2.5), "hi": np.nanpercentile(ratio, 97.5)})
    so = pd.DataFrame(rows)
    so.round(4).to_csv(OUT / "summary_outcomes.csv", index=False)
    ix = pd.DataFrame(idx_rows)

    # ---- (a) value predictability: pooled within-state AUC, bootstrap over states
    vp_rows = []
    for (lab, stage, model, n, ck), q in au.groupby(["label", "stage", "model", "n", "ck"]):
        u, p = q.u.to_numpy(), q.pairs.to_numpy(float)
        bs = [u[i].sum() / p[i].sum() for i in rng.integers(0, len(q), (B, len(q)))] if len(q) > 1 else [np.nan]
        vp_rows.append({"label": lab, "stage": stage, "model": model, "n": n, "ck": ck, "auc": u.sum() / p.sum(),
                        "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5), "states": len(q),
                        "auc_mean_per_state": float((q.u / q.pairs).mean())})
    vp = pd.DataFrame(vp_rows)
    full = vp[vp.n == 256]
    rel = []
    for (lab, stage, ck), q in full.groupby(["label", "stage", "ck"]):
        a = dict(zip(q.model, q.auc))
        if "noise_lr" in a and "chunk_lr" in a:
            rel.append({"label": lab, "stage": stage, "ck": ck, "vp_rel": (a["noise_lr"] - 0.5) / (a["chunk_lr"] - 0.5)})
    vp = vp.merge(pd.DataFrame(rel), on=["label", "stage", "ck"], how="left")
    vp.round(4).to_csv(OUT / "summary_vp.csv", index=False)
    # learning curve on the units that qualify at every n (same states, same checkpoints)
    lc = au[(au.label == "gain8") & (au.model == "noise_lr")].copy()
    lc["key"] = lc.ck + "|" + lc.seed.astype(str)
    curve = []
    for stage in STAGES:
        x = lc[lc.stage == stage]
        keys = set.intersection(*[set(x[x.n == n].key) for n in (64, 128, 256)])
        x = x[x.key.isin(keys)]
        for n in (64, 128, 256):
            y = x[x.n == n].sort_values("key")
            u, p = y.u.to_numpy(), y.pairs.to_numpy(float)
            bs = [u[i].sum() / p[i].sum() for i in rng.integers(0, len(y), (B, len(y)))]
            curve.append({"stage": stage, "n": n, "units": len(y), "auc": u.sum() / p.sum(),
                          "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    cv = pd.DataFrame(curve)
    cv.round(4).to_csv(OUT / "summary_vp_curve.csv", index=False)

    # ---- figure 1: outcome diversity against sample spread, indexed to 2M
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.4), sharey=True)
    series = (("spread8_mm", "Spread: how far apart random movements end up after 0.4 s", "#2a6fdb", "o"),
              ("H8_bits", "How varied the outcomes are after 0.4 s", "#e8833a", "s"),
              ("mixed8", "Situations where the choice of noise decides the outcome", "#3a9a5b", "D"))
    x = np.arange(3)
    rl_txt = arrows([100 * RL[c] for c in CKS], lambda v: f"{v:.1f}%")
    for ax, stage in zip(axes, STAGES):
        rl = [100 * RL[c] / RL["2M"] for c in CKS]
        ax.plot(x, rl, "--", color="#7a7a7a", lw=2, zorder=1,
                label=f"RL's final success on the lifting task ({rl_txt})")
        ax.annotate("RL's final\nsuccess", (2.16, rl[-1]), va="center", ha="left", color="#7a7a7a", fontsize=12.5,
                    annotation_clip=False)
        for k, (m, lab, c, mk) in enumerate(series):
            q = ix[(ix.stage == stage) & (ix.metric == m)].set_index("ck").loc[list(CKS)]
            off = (k - 1) * 0.06
            ax.errorbar(x + off, q.idx, yerr=[q.idx - q.lo, q.hi - q.idx], fmt=mk + "-", color=c, ms=9, lw=2,
                        elinewidth=1.3, capsize=0, mec="white", mew=1.2, label=lab, zorder=3)
        raw = so[(so.stage == stage)].set_index(["metric", "ck"])
        n_dec = [int(round(raw.loc[("mixed8", c), "mean"] * raw.loc[("mixed8", c), "states"])) for c in CKS]
        ax.set_title(f"{STAGE_LABEL[stage][0].upper() + STAGE_LABEL[stage][1:]} (12 situations)\n"
                     "spread " + arrows([raw.loc[("spread8_mm", c), "mean"] for c in CKS], lambda v: f"{v:.0f}")
                     + " mm; noise decides in " + arrows(n_dec, str),
                     fontsize=13, color=INK, loc="left")
        ax.set_xlabel("how varied the outcomes are (entropy, bits): "
                      + arrows([raw.loc[("H8_bits", c), "mean"] for c in CKS], lambda v: f"{v:.2f}"),
                      fontsize=12, color=INK2)
        ax.set_xticks(x, [f"{c} model" for c in CKS])
        ax.set_xlim(-0.3, 2.85)
        ax.axhline(100, color="#bdbdbd", lw=1, zorder=0)
    axes[0].set_ylabel("% of the 2M model's value\n(bars: 95% intervals)")
    axes[0].set_ylim(0, 185)
    h, lab = axes[0].get_legend_handles_labels()
    order = [1, 2, 3, 0]  # the three measures, then RL
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=2, frameon=False,
               fontsize=12.5, columnspacing=2.0)
    pl = so[so.stage == "prelift"].set_index(["metric", "ck"])
    n_pl = [int(round(pl.loc[("mixed8", c), "mean"] * pl.loc[("mixed8", c), "states"])) for c in CKS]
    top = title(fig, f"Just before the lift, outcome variety holds to 6M, then drops, like RL's success ({rl_txt})",
                "Spread falls steadily (" + arrows([pl.loc[("spread8_mm", c), "mean"] for c in CKS],
                                                   lambda v: f"{v:.0f}")
                + f" mm just before the lift); there the noise decides the outcome in {n_pl[0]}, {n_pl[1]} and "
                f"{n_pl[2]} of 12 situations.\n"
                "Each line: % of its value for the 2M model. 12 LiftTray situations per stage, 256 random noises "
                "each; bars: 95% intervals over situations.\n"
                "Outcome: which sub-goals are reached after 0.4 s. Noise decides: at least 5 of the 256 noises reach "
                "a new sub-goal and at least 5 do not.")
    fig.tight_layout(rect=[0, 0.09, 1, top])
    fig.savefig(OUT / "fig_outcome_vs_spread.png", dpi=130)
    plt.close(fig)

    # ---- figure 2: value predictability from noise vs chunk, and its learning curve
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 7.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    models = (("chunk_lr", "from the movement it produces", "#7a7a7a", "s"),
              ("noise_lr", "from the noise (linear model)", "#2a6fdb", "o"),
              ("noise_knn", "from the noise (15 nearest neighbours)", "#e8833a", "D"))
    pos = {(s, c): i + 4 * si for si, s in enumerate(STAGES) for i, c in enumerate(CKS)}
    for k, (m, lab, c, mk) in enumerate(models):
        q = full[(full.label == "gain8") & (full.model == m)]
        xs = [pos[(r.stage, r.ck)] + (k - 1) * 0.18 for r in q.itertuples()]
        ax.errorbar(xs, q.auc, yerr=[q.auc - q.lo, q.hi - q.auc], fmt=mk, color=c, ms=9, mec="white", mew=1.2,
                    elinewidth=1.3, capsize=0, label=lab, zorder=3)
    for r in full[(full.label == "gain8") & (full.model == "chunk_lr")].itertuples():
        ax.annotate(f"{r.states}", (pos[(r.stage, r.ck)], 0.405), ha="center", fontsize=12.5, color=INK2)
    ax.annotate("situations\nused", (3, 0.405), ha="center", va="baseline", fontsize=12, color=INK2,
                linespacing=1.0)
    ax.set_xticks([pos[(s, c)] for s in STAGES for c in CKS],
                  [f"{c}\n{STAGE_LABEL[s]}" if c == "6M" else c for s in STAGES for c in CKS])
    ax.axhline(0.5, color="#bdbdbd", lw=1)
    ax.set_ylim(0.38, 1.02)
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylabel("how well success is predicted\n(0.5 = coin flip, 1 = perfect)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=12.5, handletextpad=0.2,
              title="Success predicted:", title_fontsize=12.5, alignment="left")
    for s, c, mk in (("pregrasp", "#2a6fdb", "o"), ("prelift", "#d1495b", "s")):
        q = cv[cv.stage == s]
        bx.errorbar(q.n, q.auc, yerr=[q.auc - q.lo, q.hi - q.auc], fmt=mk + "-", color=c, ms=9, lw=2, mec="white",
                    mew=1.2, elinewidth=1.3, capsize=0, zorder=3,
                    label=f"{STAGE_LABEL[s]}: " + arrows(q.auc, lambda v: f"{v:.2f}")
                    + f"\n({int(q.units.iloc[0])} situation–model pairs)")
    bx.set_xscale("log", base=2)
    bx.set_xticks([64, 128, 256], ["64", "128", "256"])
    bx.set_xlim(50, 330)
    bx.set_ylim(0.45, 0.85)
    bx.axhline(0.5, color="#bdbdbd", lw=1)
    bx.set_xlabel("noises per situation used to fit")
    bx.set_ylabel("predicted from the noise\n(linear model)")
    bx.legend(loc="upper left", frameon=False, fontsize=12, handletextpad=0.4)
    bx.set_title("More noises per situation,\nbetter prediction from the noise", fontsize=13, color=INK, loc="left")
    lo = full[(full.label == "gain8") & full.model.isin(["noise_lr", "noise_knn"])].auc
    hi = full[(full.label == "gain8") & (full.model == "chunk_lr")].auc
    nl = full[(full.label == "gain8") & (full.model == "noise_lr")].set_index(["stage", "ck"]).auc
    top = title(fig, f"Success is only weakly predictable from the noise ({lo.min():.2f}–{lo.max():.2f}), "
                     "and the estimate is limited by sample size",
                "From the noise (linear model), 2M → 6M → 12M: "
                + arrows([nl[("pregrasp", c)] for c in CKS], lambda v: f"{v:.2f}") + " just before the grasp, "
                + arrows([nl[("prelift", c)] for c in CKS], lambda v: f"{v:.2f}") + " just before the lift.\n"
                f"From the movement it produces: {hi.min():.2f}–{hi.max():.2f}. Per situation, 256 random noises; "
                "success = a new LiftTray sub-goal reached within 0.4 s.\n"
                "Only situations where at least 5 noises succeed and 5 fail. Scored on noises not used to fit; bars: "
                "95% intervals over situations.")
    fig.tight_layout(rect=[0, 0, 1, top])
    fig.savefig(OUT / "fig_vp.png", dpi=130)
    plt.close(fig)
    print(so[so.stage.isin(STAGES)].pivot_table(index=["stage", "metric"], columns="ck", values="mean")[list(CKS)].round(3))
    print(full[full.label == "gain8"].pivot_table(index=["stage", "model"], columns="ck", values=["auc", "states"]).round(3))
    print(cv.round(3))


if __name__ == "__main__":
    main()
