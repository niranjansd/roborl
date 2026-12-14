"""B#1 (matched states) and B#2 (controller swap) from the three roadmap-b12 jobs. Private (roadmap/ is git-excluded).

    python3 -I roadmap/b12/analyze_b12.py [--data ~/data/learnrl/roadmap_eval] [--out ~/data/learnrl/reports/roadmap/b1]

Inputs: <data>/b12_<G>/episodes.jsonl for G in 2M, 6M, 12M (records of roadmap/i2_eval.py), and E2's DSRL records
~/data/learnrl/dsrl/dsrl4_<G>/episodes.jsonl for the rerun check.

B#1, per generator, 120 LiftTray seeds (E2's 40 + 80 new):
  BC     = random noise N(0, I), 10 draws per seed (block b1_base)
  RL     = the generator's own final DSRL actor (round 6), deterministic, 3 repeats per seed (b1_actor)
  zero   = the zero noise, once (b1_zero)
  -> per-seed BC rate (never 0/10, sometimes 1-9/10, always 10/10) against RL's rate; where RL's gain comes from;
     robot pass@k (unbiased estimator from the 10 draws) against RL's pass@1; the stage at which episodes fail.
B#2, per generator, E2's 40 seeds x 2 repeats: each of the three final actors (own = b1_actor reps 0-1 on E2's seeds).
  transfer ratio = (swapped - target's BC) / (own - target's BC), target = the generator served.
Rerun check: base repeat r re-draws DSRL's round-r test noise, so reps 0 and 6 on E2's seeds repeat E2's base tests.
"""
from __future__ import annotations

import argparse
import json
from math import comb, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

GENS = ("2M", "6M", "12M")
COLOR = {"2M": "#86b6f6", "6M": "#257de0", "12M": "#0b3d91"}
GREY, INK, INK2 = "#8c8c8c", "#1a1a1a", "#5f5f5f"
CATS = ("never", "sometimes", "always")
E2_SEEDS = set(range(200000, 200040))
# LiftTray's latched sub-goal flags (vla/noise_probe.py's reading of the evaluator): 1-2 one hand on its handle,
# 3 both hands holding, 4 tray lifted >= 5 cm; success needs the lift held.
STAGE_NAMES = ("never touched the tray", "one hand on it", "both hands on it", "holding it, not lifted",
               "lifted, then failed")
plt.rcParams.update({"font.size": 14, "axes.titlesize": 14, "axes.labelsize": 15, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "legend.fontsize": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "text.parse_math": False})


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def title(fig, line1: str, line2: str = ""):
    fig.text(0.012, 0.975, line1, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    if line2:
        fig.text(0.012, 0.905, line2, ha="left", va="top", fontsize=13.5, color=INK2)


def finish(fig, out: Path, name: str):
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    print("wrote", out / name)


def load(data: Path) -> pd.DataFrame:
    rows = []
    for g in GENS:
        f = data / f"b12_{g}" / "episodes.jsonl"
        if f.exists():
            rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    if not len(df):
        raise SystemExit(f"no records under {data}")
    df = df[df.error.isna()] if "error" in df else df
    df["success"] = df.success.astype(bool)
    df["stage"] = df.apply(last_stage, axis=1)
    return df


def last_stage(r) -> int:
    """0 no grasp, 1 one hand, 2 both hands, 3 both holding, 4 lifted (5 = success)."""
    if r.success:
        return 5
    f = r.flag_steps if isinstance(r.flag_steps, dict) else {}
    if "flag4" in f:
        return 4
    if "flag3" in f:
        return 3
    return int(("flag1" in f) + ("flag2" in f))


def pass_at_k(c: int, n: int, k: int) -> float:
    """Unbiased pass@k from c successes in n draws (Chen et al. 2021)."""
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def per_seed(df: pd.DataFrame, g: str) -> pd.DataFrame:
    d = df[df.generator == g]
    bc = d[d.block == "b1_base"].groupby("seed").success.agg(bc_c="sum", bc_n="size")
    rl = d[d.block == "b1_actor"].groupby("seed").success.agg(rl_c="sum", rl_n="size")
    z = d[d.block == "b1_zero"].groupby("seed").success.agg(zero="mean")
    s = bc.join(rl, how="outer").join(z, how="left").reset_index()
    s["bc"] = s.bc_c / s.bc_n
    s["rl"] = s.rl_c / s.rl_n
    s["cat"] = np.where(s.bc_c == 0, "never", np.where(s.bc_c == s.bc_n, "always", "sometimes"))
    s["e2"] = s.seed.isin(E2_SEEDS)
    s["generator"] = g
    return s


def swap_matrix(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for g in GENS:
        d = df[(df.generator == g) & df.seed.isin(E2_SEEDS)]
        if not len(d):
            continue
        bc = d[d.block == "b1_base"].success
        for a in GENS:
            if a == g:
                cell = d[(d.block == "b1_actor") & (d.rep < 2)]
            else:
                cell = d[d.block == f"b2_actor_{a}"]
            if not len(cell):
                continue
            out.append(dict(generator=g, actor=a, k=int(cell.success.sum()), n=int(len(cell)),
                            success=float(cell.success.mean()), bc=float(bc.mean()), bc_n=int(len(bc))))
    m = pd.DataFrame(out)
    if len(m):
        own = m[m.generator == m.actor].set_index("generator").success
        m["own"] = m.generator.map(own)
        m["transfer"] = (m.success - m.bc) / (m.own - m.bc)
    return m


def paired_p(df: pd.DataFrame, g: str, a: str) -> float:
    """Sign test, seed by seed (mean over repeats), swapped actor a vs own actor on generator g, E2 seeds."""
    d = df[(df.generator == g) & df.seed.isin(E2_SEEDS)]
    own = d[(d.block == "b1_actor") & (d.rep < 2)].groupby("seed").success.mean()
    sw = d[d.block == f"b2_actor_{a}"].groupby("seed").success.mean()
    j = pd.concat([own, sw], axis=1, keys=["own", "sw"]).dropna()
    up, down = int((j.sw > j.own).sum()), int((j.sw < j.own).sum())
    return float(binomtest(up, up + down).pvalue) if up + down else 1.0


def rerun_check(df: pd.DataFrame, dsrl: Path) -> pd.DataFrame:
    out = []
    for g in GENS:
        f = dsrl / f"dsrl4_{g}" / "episodes.jsonl"
        if not f.exists():
            continue
        e2 = pd.DataFrame([json.loads(l) for l in f.read_text().splitlines() if l.strip()])
        e2 = e2[(e2["mode"] == "eval") & (e2.arm == "base")]
        d = df[(df.generator == g) & (df.block == "b1_base") & df.seed.isin(E2_SEEDS)]
        for rnd in (0, 6):
            a = e2[e2["round"] == rnd].set_index("seed").success.astype(bool)
            b = d[d.rep == rnd].set_index("seed").success.astype(bool)
            # the seed's BC rate from the other reps: what agreement would be if the rerun were a fresh draw
            p_other = d[d.rep != rnd].groupby("seed").success.mean()
            j = pd.concat([a, b, p_other], axis=1, keys=["e2", "now", "p"]).dropna()
            if len(j):
                e2b = j.e2.astype(bool)
                indep = np.where(e2b, j.p, 1 - j.p).mean()
                out.append(dict(generator=g, arm="base", round=rnd, n=len(j),
                                agree=float((e2b == j.now.astype(bool)).mean()),
                                indep=float(indep), e2_success=float(e2b.mean()),
                                now_success=float(j.now.astype(bool).mean())))
        # zero noise: the input is certainly identical, so any disagreement is the rollout's own non-determinism
        z_all = df[(df.generator == g) & (df.block == "b1_zero") & df.seed.isin(E2_SEEDS)].set_index("seed")
        e2z = pd.DataFrame([json.loads(l) for l in f.read_text().splitlines() if l.strip()])
        e2z = e2z[(e2z["mode"] == "eval") & (e2z.arm == "zero")]
        for rnd in sorted(e2z["round"].unique()):
            a = e2z[e2z["round"] == rnd].set_index("seed")[["success", "steps"]]
            j = a.join(z_all[["success", "steps"]], rsuffix="_now", how="inner")
            if len(j):
                out.append(dict(generator=g, arm="zero", round=int(rnd), n=len(j),
                                agree=float((j.success.astype(bool) == j.success_now.astype(bool)).mean()),
                                indep=np.nan, same_steps=float((j.steps == j.steps_now).mean()),
                                e2_success=float(j.success.astype(bool).mean()),
                                now_success=float(j.success_now.astype(bool).mean())))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------------- figures
def fig_sources(S: pd.DataFrame, out: Path) -> dict:
    """Where RL's gain comes from, by the seed's BC category."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1, 1.35]))
    gens = [g for g in GENS if g in set(S.generator)]
    share = {}
    for i, g in enumerate(gens):
        s = S[S.generator == g]
        n = len(s)
        gain = (s.rl - s.bc)
        tot = gain.sum()
        share[g] = {c: float(gain[s.cat == c].sum() / tot) if tot else np.nan for c in CATS}
        share[g]["n"] = {c: int((s.cat == c).sum()) for c in CATS}
        left = 0
        for c, col in zip(CATS, ("#d9d9d9", "#a6a6a6", "#595959")):
            w = (s.cat == c).sum() / n
            ax.barh(i, w * 100, left=left * 100, color=col, edgecolor="white", height=0.6,
                    label=f"BC {c}" if i == 0 else None)
            if w > 0.06:
                ax.text((left + w / 2) * 100, i, f"{(s.cat == c).sum()}", ha="center", va="center", fontsize=13,
                        color="white" if c == "always" else INK)
            left += w
    ax.set_yticks(range(len(gens)), [f"{g} model" for g in gens])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the 120 scenes (%)")
    ax.set_title("How often BC solves each scene, out of 10 tries", fontsize=14, color=INK2)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=12)
    w = 0.26
    for i, g in enumerate(gens):
        s = S[S.generator == g]
        for j, c in enumerate(CATS):
            sc = s[s.cat == c]
            if not len(sc):
                continue
            x = j + (i - 1) * w
            bx.bar(x, 100 * sc.rl.mean(), w * 0.92, color=COLOR[g], label=f"RL, {g} model" if j == 0 else None)
            bx.plot([x - w * 0.42, x + w * 0.42], [100 * sc.bc.mean()] * 2, color=INK, lw=2.5,
                    label="BC, same scenes" if (i == 0 and j == 0) else None)
            bx.annotate(f"n={len(sc)}", (x, 2), ha="center", va="bottom", rotation=90, fontsize=11,
                        color="white" if g != "2M" else INK)
    bx.set_xticks(range(3), [f"BC {c}" for c in CATS])
    bx.set_ylim(0, 105)
    bx.set_ylabel("success on those scenes (%)")
    bx.set_title("The RL controller's success on those scenes (3 tries each)", fontsize=14, color=INK2)
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=12)
    nv = {g: S[(S.generator == g) & (S.cat == "never")] for g in gens}
    nv_rate = {g: float(nv[g].rl.mean()) for g in gens if len(nv[g])}
    if nv_rate and min(nv_rate.values()) > 0.5:
        l1 = ("RL solves most scenes that BC never solved in 10 tries: "
              + ", ".join(f"{100 * v:.0f}% ({g})" for g, v in nv_rate.items()))
    elif nv_rate and max(nv_rate.values()) < 0.2:
        l1 = "The RL controller rarely solves scenes that BC never solved in 10 tries: " \
             + ", ".join(f"{100 * v:.0f}% ({g})" for g, v in nv_rate.items())
    else:
        l1 = "The RL controller's success on scenes BC never solved in 10 tries: " \
             + ", ".join(f"{100 * v:.0f}% ({g})" for g, v in nv_rate.items())
    title(fig, l1,
          "Lifting task, 120 scenes; BC = random noise. Scenes BC never solved: " + ", ".join(f"{len(nv[g])} ({g})" for g in gens)
          + "; nearly all others are 'sometimes'")
    finish(fig, out, "fig_b1_sources.png")
    return share


def fig_passk(S: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    fig, ax = plt.subplots(figsize=(13, 5.5))
    gens = [g for g in GENS if g in set(S.generator)]
    for g in gens:
        s = S[S.generator == g].dropna(subset=["bc_c"])
        ks = np.arange(1, int(s.bc_n.min()) + 1)
        pk = np.array([np.mean([pass_at_k(int(c), int(n), k) for c, n in zip(s.bc_c, s.bc_n)]) for k in ks])
        rl1 = float(s.rl.mean())
        rl_any = float((s.rl_c > 0).mean())
        cross = next((int(k) for k, v in zip(ks, pk) if v >= rl1), None)
        rows.append(dict(generator=g, rl_pass1=rl1, rl_pass3=rl_any, bc_pass1=float(pk[0]), bc_pass10=float(pk[-1]),
                         k_cross=cross))
        ax.plot(ks, 100 * pk, "-o", color=COLOR[g], lw=2.2, ms=6, label=f"BC, best of k tries, {g} model")
        ax.hlines(100 * rl1, 0.6, 10.1, color=COLOR[g], ls="--", lw=1.8)
    ys = sorted(((100 * r["rl_pass1"], r["generator"]) for r in rows))
    placed = []
    for y, g in ys:  # keep RL labels at least 4.5 points apart
        y2 = max(y, placed[-1] + 4.5) if placed else y
        placed.append(y2)
        ax.annotate(f"RL, {g}: {y:.0f}%", (10.25, y2), va="center", fontsize=12.5, color=COLOR[g],
                    fontweight="bold", annotation_clip=False)
    ax.set_xlim(0.6, 11.9)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 105)
    ax.set_xlabel("k = number of BC tries per scene (solved if any of them succeeds)")
    ax.set_ylabel("scenes solved (%), of 120")
    ax.legend(frameon=False, loc="lower right")
    R = pd.DataFrame(rows)
    over = R[R.bc_pass10 >= R.rl_pass1]
    if len(over) == len(R):
        l1 = "BC's best of 10 tries matches or beats the RL controller on every model"
    elif not len(over):
        l1 = "The RL controller's single try beats BC's best of 10 on every model"
    else:
        caught = ", ".join(f"{int(r.k_cross)} on {r.generator}" for r in sorted(R.itertuples(), key=lambda r: r.k_cross if pd.notna(r.k_cross) else 99) if pd.notna(r.k_cross))
        missed = "; ".join(f"not even 10 on {r.generator}"
                           for r in R.itertuples() if pd.isna(r.k_cross))
        l1 = f"Taking BC's best of k tries matches RL with k = {caught}, and {missed}"
    title(fig, l1, "Lifting task, 120 scenes; solid: BC (random noise), solved if any of k tries succeeds; "
                   "dashed: the RL controller, one try")
    finish(fig, out, "fig_b1_passk.png")
    return R


def fig_stages(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    gens = [g for g in GENS if g in set(df.generator)]
    for g in gens:
        for arm, blk in (("BC", "b1_base"), ("RL", "b1_actor")):
            d = df[(df.generator == g) & (df.block == blk)]
            f = d[~d.success]
            for st in range(5):
                rows.append(dict(generator=g, arm=arm, stage=STAGE_NAMES[st], n=int((f.stage == st).sum()),
                                 share_of_failures=float((f.stage == st).mean()) if len(f) else np.nan,
                                 share_of_episodes=float((d.stage == st).mean()) if len(d) else np.nan))
    T = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    cols = ("#f4d3b5", "#eaa36a", "#d9712c", "#9e4510", "#5c2506")
    labels = [f"{a}, {g}" for g in gens for a in ("BC", "RL")]
    for i, (g, a) in enumerate([(g, a) for g in gens for a in ("BC", "RL")]):
        t = T[(T.generator == g) & (T.arm == a)]
        left = 0
        for st, col in zip(STAGE_NAMES, cols):
            v = 100 * float(t[t.stage == st].share_of_episodes.iloc[0])
            ax.barh(i, v, left=left, color=col, edgecolor="white", height=0.65, label=st if i == 0 else None)
            if v >= 4:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=11.5,
                        color="white" if st in STAGE_NAMES[2:] else INK)
            left += v
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("share of all tries that fail at this step (%); the rest succeed")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=12)
    hold = T[T.stage == STAGE_NAMES[3]].set_index(["generator", "arm"]).share_of_episodes
    rl_hold = {g: float(hold[(g, "RL")]) for g in gens}
    worst = max(rl_hold, key=rl_hold.get)
    others = [g for g in gens if g != worst]
    pairs = ", ".join(f"{100 * hold[(g, 'BC')]:.0f} → {100 * hold[(g, 'RL')]:.0f}% ({g})" for g in gens)
    if others and rl_hold[worst] >= 2 * max(rl_hold[g] for g in others):
        l1 = f"RL fixes 'holding the tray but not lifting it' on the {' and '.join(others)} models, not on {worst}"
    else:
        l1 = "RL fixes 'holding the tray but not lifting it' on every model"
    title(fig, l1,
          f"Lifting task, 120 scenes. Holding, not lifted, BC → RL: {pairs}")
    fig.tight_layout(rect=[0, 0.02, 1, 0.85])
    fig.savefig(out / "fig_b1_stages.png", dpi=130)
    plt.close(fig)
    print("wrote", out / "fig_b1_stages.png")
    return T


def transfer_directions(M: pd.DataFrame) -> tuple[float, float]:
    """Mean transfer ratio forward (actor from an earlier snapshot, served on a later one) and backward."""
    off = M[M.actor != M.generator]
    ia, ig = off.actor.map(GENS.index), off.generator.map(GENS.index)
    return float(off[ia < ig].transfer.mean()), float(off[ia > ig].transfer.mean())


def fig_swap(M: pd.DataFrame, df: pd.DataFrame, out: Path):
    gens = [g for g in GENS if g in set(M.generator)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1, 1.1]))
    A = np.full((3, len(gens)), np.nan)
    for i, a in enumerate(GENS):
        for j, g in enumerate(gens):
            c = M[(M.actor == a) & (M.generator == g)]
            if len(c):
                A[i, j] = 100 * c.success.iloc[0]
    ax.imshow(A, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, a in enumerate(GENS):
        for j, g in enumerate(gens):
            c = M[(M.actor == a) & (M.generator == g)]
            if len(c):
                r = c.iloc[0]
                lo, hi = wilson(r.k, r.n)
                ax.text(j, i - 0.1, f"{100 * r.success:.0f}%", ha="center", va="center", fontsize=16,
                        fontweight="bold", color="white" if r.success > 0.6 else INK)
                ax.text(j, i + 0.22, f"[{100 * lo:.0f}, {100 * hi:.0f}]" + (" own" if a == g else ""), ha="center",
                        va="center", fontsize=11.5, color="white" if r.success > 0.6 else INK2)
    ax.set_xticks(range(len(gens)), [f"{g}" for g in gens])
    ax.set_yticks(range(3), [f"controller\nfrom {a}" for a in GENS])
    ax.set_xlabel("model it controls")
    ax.grid(False)
    ax.set_title("Success (%), 80 tries per cell; [95% interval]", fontsize=14, color=INK2)
    w = 0.26
    for i, a in enumerate(GENS):
        for j, g in enumerate(gens):
            c = M[(M.actor == a) & (M.generator == g)]
            if len(c) and a != g:
                x = j + (i - 1) * w
                bx.bar(x, 100 * c.transfer.iloc[0], w * 0.9, color=COLOR[a], label=f"controller from {a}")
                p = paired_p(df, g, a)
                bx.annotate(f"{100 * c.transfer.iloc[0]:.0f}%" + ("*" if p < 0.05 else ""), (x, 100 * c.transfer.iloc[0]),
                            xytext=(0, 3 if c.transfer.iloc[0] >= 0 else -14), textcoords="offset points",
                            ha="center", fontsize=12)
    h, l = bx.get_legend_handles_labels()
    seen = dict(zip(l, h))
    bx.legend(seen.values(), seen.keys(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3,
              fontsize=12)
    lo_t = float(np.nanmin(M.transfer)) if len(M) else 0
    bx.set_ylim(100 * min(-0.1, lo_t - 0.15), 100 * max(1.25, float(np.nanmax(M.transfer)) + 0.15))
    bx.axhline(100, color=INK, lw=1, ls="--")
    bx.axhline(0, color=GREY, lw=1)
    bx.set_xticks(range(len(gens)), [f"on the {g} model" for g in gens])
    bx.tick_params(axis="x", pad=2)
    bx.set_ylabel("share of RL's gain kept (%)")
    bx.set_title("100% = as good as the model's own controller; 0% = no better than BC", fontsize=13, color=INK2)
    fwd, bwd = transfer_directions(M)
    if fwd - bwd > 0.3:
        head = "A controller trained on a less-trained model works on a more-trained one, not the reverse"
    elif bwd - fwd > 0.3:
        head = "A controller trained on a more-trained model works on a less-trained one, not the reverse"
    else:
        head = f"An RL controller keeps {100 * (fwd + bwd) / 2:.0f}% of its gain on another model, in either direction"
    title(fig, head,
          f"Lifting task, 40 scenes; gain kept on average: {100 * fwd:.0f}% going to more-trained models, "
          f"{100 * bwd:.0f}% going back; * = clearly worse than own")
    finish(fig, out, "fig_b2_swap.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "data/learnrl/roadmap_eval"))
    ap.add_argument("--dsrl", default=str(Path.home() / "data/learnrl/dsrl"))
    ap.add_argument("--out", default=str(Path.home() / "data/learnrl/reports/roadmap/b1"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(Path(a.data))
    print(df.groupby(["generator", "block"]).agg(n=("success", "size"), success=("success", "mean")).round(3))
    S = pd.concat([per_seed(df, g) for g in GENS if g in set(df.generator)], ignore_index=True)
    S.to_csv(out / "b1_per_seed.csv", index=False)
    two = S.groupby(["generator", "cat"]).agg(seeds=("seed", "size"), bc=("bc", "mean"), rl=("rl", "mean"),
                                              zero=("zero", "mean")).reset_index()
    two.to_csv(out / "b1_by_category.csv", index=False)
    print(two.round(3).to_string())
    share = fig_sources(S, out)
    R = fig_passk(S, out)
    R.to_csv(out / "b1_passk.csv", index=False)
    print(R.round(3).to_string())
    T = fig_stages(df, out)
    T.to_csv(out / "b1_stages.csv", index=False)
    M = swap_matrix(df)
    if len(M):
        M["p_vs_own"] = [paired_p(df, r.generator, r.actor) if r.actor != r.generator else np.nan
                         for r in M.itertuples()]
        M.to_csv(out / "b2_swap.csv", index=False)
        print(M.round(3).to_string())
        if M.groupby("generator").size().min() == 3:
            fig_swap(M, df, out)
    C = rerun_check(df, Path(a.dsrl))
    C.to_csv(out / "b1_rerun_check.csv", index=False)
    print(C.round(3).to_string())
    fb = transfer_directions(M) if len(M) and M.groupby("generator").size().min() == 3 else (np.nan, np.nan)
    summary = dict(gain_share=share, passk=R.to_dict("records"), swap=M.to_dict("records") if len(M) else [],
                   transfer_forward=fb[0], transfer_backward=fb[1],
                   rerun=C.to_dict("records"),
                   totals=df.groupby(["generator", "block"]).success.agg(["size", "mean"]).reset_index()
                   .to_dict("records"))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
