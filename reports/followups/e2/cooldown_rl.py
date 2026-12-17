"""Does finishing the learning-rate schedule change what RL can do? DSRL v4 on snapshot vs finished BC models, LiftTray.

    python3 -I reports/followups/e2/cooldown_rl.py      # from the roborl folder (system python: matplotlib + pandas)

E2 ran DSRL v4 on snapshots of the 12M run taken at 2M and 6M samples, where the cosine learning rate had not decayed
(only the 12M model finished its schedule). This compares them with BC models that did finish a schedule, at about
the same number of samples and the same spread:
  dsrl4_2M      12M run at 2M samples (snapshot: learning rate still near its peak)
  dsrl4_cool2M  2.4M cooldown: the 6M run's 2M checkpoint + 0.4M samples with the rate annealed to its minimum
  dsrl4_6M      12M run at 6M samples (snapshot: rate about half its peak)
  dsrl4_fin6M   the separate 6M run, schedule finished
  dsrl4_12M     12M run, finished (reference)
All five use the same DSRL v4 flags, 3,000 training attempts and the same 40 test scenes (seeds 200000-200039).
BC on LiftTray = the 'base' arm (random noise), tested before and after training (80 tries); RL = the last two tests
of the trained controller (80 tries), as in plots_e2.py. Spread = E1's sample spread at 0.4 s (mm).

Reads ~/data/learnrl/dsrl/<run>/episodes.jsonl (synced from $ROBORL_S3/vla/dsrl/<run>/ without ckpt/) and
reports/followups/e1/results/ckpt_summary.csv. Writes fig_cooldown_rl.png to ~/data/learnrl/reports/followups/e2/
and results/cooldown_rl.csv. Runs still in progress are shown as far as they got.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plots_e2 as E  # noqa: E402  (style, wilson, title, finish, load_run, eval_rounds)

plt = E.plt
SPREAD_CSV = E.REPO / "reports/followups/e1/results/ckpt_summary.csv"
# run -> (label, samples, schedule state, E1 checkpoint key, colour, finished?)
MODELS = [
    ("dsrl4_2M", "2M snapshot", 2.0, "rate near peak", ("nano_12M_cos", "ckpt_002000k"), "#84b9f3", False),
    ("dsrl4_cool2M", "2.4M cooldown", 2.4, "finished", ("nano_eb_cool2M", "ckpt_000400k"), "#84b9f3", True),
    ("dsrl4_6M", "6M snapshot", 6.0, "rate at half", ("nano_12M_cos", "ckpt_006000k"), "#257de0", False),
    ("dsrl4_fin6M", "6M finished", 6.0, "finished", ("nano_eb_6M_cos", "ckpt_006000k"), "#257de0", True),
    ("dsrl4_12M", "12M finished", 12.0, "finished", ("nano_12M_cos", "ckpt_012000k"), "#0e3d7e", True),
]
XPOS = [0, 1.25, 3.0, 4.25, 6.0]


def pct(x: float) -> str:
    return f"{100 * x:.1f}".removesuffix(".0") + "%"


def spreads() -> dict:
    return {(r["run"], r["ckpt"]): float(r["spread_s8"]) for r in csv.DictReader(SPREAD_CSV.open())}


def summarize() -> pd.DataFrame:
    sp = spreads()
    rows = []
    for run, label, samples, sched, key, _, fin in MODELS:
        r = E.load_run(run)
        row = dict(run=run, model=label, samples_M=samples, schedule=sched, spread_mm=sp.get(key, np.nan),
                   bc_k=np.nan, bc_n=0, rl_k=np.nan, rl_n=0, attempts=0, tests=0)
        if r is not None and len(r["eval"]):
            ev = r["eval"]
            g = E.eval_rounds(ev)
            base = ev[ev.arm == "base"]
            row.update(bc_k=int(base.success.sum()), bc_n=int(len(base)))
            act = g[g.arm == "actor"].sort_values("round")
            if len(act):
                last = act.tail(2)
                row.update(rl_k=int(round(float((last.success * last.n).sum()))), rl_n=int(last.n.sum()),
                           tests=int(len(act)))
            row["attempts"] = int(r["train"].train_done.max()) if len(r["train"]) else 0
        rows.append(row)
    df = pd.DataFrame(rows)
    for a in ("bc", "rl"):
        df[f"{a}"] = df[f"{a}_k"] / df[f"{a}_n"].replace(0, np.nan)
        lohi = [E.wilson(p, n) if n else (np.nan, np.nan) for p, n in zip(df[a].fillna(0), df[f"{a}_n"])]
        df[f"{a}_lo"], df[f"{a}_hi"] = [x[0] for x in lohi], [x[1] for x in lohi]
    df["gain"] = df.rl - df.bc
    return df


def curves(ax):
    ends = []
    for run, label, _, _, _, c, fin in MODELS:
        r = E.load_run(run)
        if r is None or not len(r["eval"]):
            continue
        g = E.eval_rounds(r["eval"])
        base = g[(g["round"] == 0) & (g.arm == "base")]
        act = g[g.arm == "actor"].sort_values("round")
        xs = np.r_[0, act.train_done.to_numpy()] if len(base) else act.train_done.to_numpy()
        ys = 100 * (np.r_[base.success.iloc[0], act.success.to_numpy()] if len(base) else act.success.to_numpy())
        ax.plot(xs, ys, "-" if fin else "--", marker="o" if fin else "s", color=c, ms=7,
                mfc=c if fin else "white", mew=2, zorder=3, label=label)
        ends.append(label)
    if ends:
        # five lines end within 20 points of each other, so a legend in the empty lower right reads better than end labels
        ax.legend(loc="lower right", fontsize=13, frameon=False, handlelength=2.6, borderaxespad=0.3)
    ax.set_xlim(-100, 3150)
    ax.set_ylim(0, 104)
    ax.set_xlabel("RL training attempts")
    ax.set_ylabel("success on the 40 test scenes (%)")
    ax.set_title("Each RL test, 40 tries (0 = BC alone)", fontsize=15, color=E.INK2)


def dumbbells(ax, df):
    for x, (_, m) in zip(XPOS, df.iterrows()):
        c = [mm[5] for mm in MODELS if mm[0] == m.run][0]
        fin = [mm[6] for mm in MODELS if mm[0] == m.run][0]
        if m.bc_n:
            ax.errorbar(x, 100 * m.bc, yerr=[[100 * (m.bc - m.bc_lo)], [100 * (m.bc_hi - m.bc)]], fmt="o", ms=10,
                        mfc="white", mec=c, mew=2.2, ecolor=c, elinewidth=1.5, capsize=0, zorder=3)
            ax.text(x + 0.12, 100 * m.bc, pct(m.bc), va="center", ha="left", fontsize=13, color=E.INK2)
        if m.rl_n:
            ax.annotate("", xy=(x, 100 * m.rl - 2.5), xytext=(x, 100 * m.bc + 2.5),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=0, shrinkB=0), zorder=2)
            ax.errorbar(x, 100 * m.rl, yerr=[[100 * (m.rl - m.rl_lo)], [100 * (m.rl_hi - m.rl)]], fmt="o", ms=11,
                        mfc=c, mec=c, ecolor=c, elinewidth=1.5, capsize=0, zorder=4)
            ax.text(x + 0.12, 100 * m.rl + 1, pct(m.rl), va="bottom", ha="left", fontsize=14,
                    fontweight="bold", color=E.INK)
        elif m.bc_n:
            ax.text(x, 100 * m.bc + 8, "RL\nrunning", ha="center", fontsize=12, color=E.INK2)
        else:
            ax.text(x, 50, "not yet", ha="center", fontsize=12, color=E.INK2)
        ax.text(x, -4, m.model.replace(" ", "\n") + f"\n{m.spread_mm:.0f} mm", ha="center", va="top", fontsize=13,
                color=E.INK if fin else E.INK2, fontweight="bold" if fin else "normal")
    ax.set_xlim(-0.6, XPOS[-1] + 0.9)
    ax.set_ylim(0, 104)
    ax.set_xticks([])
    ax.set_ylabel("LiftTray success (%)")
    ax.set_title("○ BC alone  →  ● after RL", fontsize=15, color=E.INK2)


def main():
    df = summarize()
    E.RES.mkdir(parents=True, exist_ok=True)
    cols = ["run", "model", "samples_M", "schedule", "spread_mm", "bc", "bc_lo", "bc_hi", "bc_n", "rl", "rl_lo", "rl_hi",
            "rl_n", "gain", "attempts", "tests"]
    df[cols].round(4).to_csv(E.RES / "cooldown_rl.csv", index=False)
    print(df[["model", "spread_mm", "bc", "bc_n", "rl", "rl_lo", "rl_hi", "rl_n", "attempts"]].round(3).to_string())

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    dumbbells(ax, df)
    curves(bx)
    d = df.set_index("run")

    def pair(a, b):
        if d.loc[a].rl_n and d.loc[b].rl_n:
            return f"{pct(d.loc[a].rl)} vs {pct(d.loc[b].rl)}"
        return "pending"
    line1 = (f"After RL, snapshot vs finished schedule: {pair('dsrl4_2M', 'dsrl4_cool2M')} at 2M, "
             f"{pair('dsrl4_6M', 'dsrl4_fin6M')} at 6M")
    E.title(fig, line1, "Open / dashed = snapshot (learning rate not yet decayed); filled / solid = finished schedule. "
            "mm = sample spread at 0.4 s.\nSame RL method, 3,000 attempts, same 40 test scenes; 80 tries per dot, "
            "95% intervals.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.82))
    fig.savefig(E.FIG / "fig_cooldown_rl.png", dpi=130)
    print("wrote", E.FIG / "fig_cooldown_rl.png")


if __name__ == "__main__":
    main()
