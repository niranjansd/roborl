"""Winner's recipe at small scale (25 Dec on): scripted demos in BC, and advantage-conditioned RL rounds, each scored
scene by scene against PT 6M (smolvla_pt_6M_cos_eval40) on the same 320 scenes. Predictions in predictions.md
(written before any result). Run after sync_winner.sh:
    python3 -I score_winner.py  -> score_winner.json, fig_winner.png (here)
Paired comparisons as score_B.py / score_fresh.py (McNemar's exact test, normal interval on the paired difference)."""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path.home() / "data/learnrl/reports/roadmap/winner_small"
EVAL = Path.home() / "data/learnrl/vla_eval"
RUNS_DIR = Path.home() / "data/learnrl/vla_runs"
BASE = "smolvla_pt_6M_cos_eval40"
SCRIPTED = "smolvla_pt_6M_cos_scripted_eval40"
RL = re.compile(r"^smolvla_pt_6M_rl_r(\d+)_cfg(\d+)(_t03)?_eval40$")
WEAK = ["PackBox", "RotateValve", "StackSingleBookShelf"]
PT, SCR, RLC, INK, INK2, GRID = "#00b894", "#e17055", "#0984e3", "#191919", "#5c5c5c", "#e6e6e6"
fmt = lambda v: "0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "−")  # noqa: E731
plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 16, "axes.titlelocation": "left"})


PARTS = ("outcome", "safety", "efficiency", "coordination", "score")


def eps(run):
    p = EVAL / run / "episodes.jsonl"
    if not p.exists():
        return None
    d = pd.DataFrame([json.loads(x) for x in p.open()])
    for c in PARTS:  # the challenge score's parts, per episode (score_ep)
        d[c] = d.score_ep.apply(lambda s: s[c])
    return d.assign(success=d.success.astype(int))


def parts(a, b, seed=0):
    """b minus a, per challenge-score part: paired mean difference over scenes with a 95% bootstrap interval; and
    episode length on the scenes both solved (Wilcoxon)."""
    key = ["family", "variation", "seed", "repeat"]
    j = a.merge(b, on=key, suffixes=("_a", "_b"))
    rng = np.random.default_rng(seed)
    out = {}
    for c in PARTS:
        diff = (j[c + "_b"] - j[c + "_a"]).to_numpy()
        bs = np.percentile([rng.choice(diff, len(diff)).mean() for _ in range(5000)], [2.5, 97.5])
        out[c] = dict(a=round(j[c + "_a"].mean(), 4), b=round(j[c + "_b"].mean(), 4), diff=round(diff.mean(), 4),
                      lo=round(bs[0], 4), hi=round(bs[1], 4))
    both = (j.success_a == 1) & (j.success_b == 1)
    ds = (j.steps_b - j.steps_a)[both]
    out["steps_both_solved"] = dict(n=int(both.sum()), a=round(j.steps_a[both].mean(), 1), b=round(j.steps_b[both].mean(), 1),
                                    p=round(float(stats.wilcoxon(ds).pvalue), 4) if (ds != 0).any() else 1.0)
    return out


def paired(a, b):
    key = ["family", "variation", "seed", "repeat"]
    j = a[key + ["success"]].merge(b[key + ["success"]], on=key, suffixes=("_a", "_b"))
    nb = int(((j.success_a == 0) & (j.success_b == 1)).sum())
    na = int(((j.success_a == 1) & (j.success_b == 0)).sum())
    diff = j.success_b.mean() - j.success_a.mean()
    se = np.sqrt(nb + na - (nb - na) ** 2 / len(j)) / len(j)
    p = stats.binomtest(nb, nb + na).pvalue if nb + na else 1.0
    return dict(scenes=len(j), a=round(100 * j.success_a.mean(), 2), b=round(100 * j.success_b.mean(), 2),
                diff=round(100 * diff, 2), lo=round(100 * (diff - 1.96 * se), 2), hi=round(100 * (diff + 1.96 * se), 2),
                p=round(float(p), 4), only_b=nb, only_a=na)


def level(d):
    n, k = len(d), int(d.success.sum())
    ci = stats.binomtest(k, n).proportion_ci(method="wilson")
    return dict(n=n, pct=round(100 * k / n, 2), lo=round(100 * ci.low, 2), hi=round(100 * ci.high, 2))


def challenge_score(run):
    p = EVAL / run / "summary.json"
    return round(json.loads(p.read_text())["score"]["overall"]["score"], 4) if p.exists() else None


def arms():
    """label -> run name, in plot order: scripted BC, then RL rounds by round and guidance strength."""
    out = {"scripted": SCRIPTED}
    rl = sorted((int(m.group(1)), int(m.group(2)), bool(m.group(3)), p.name)
                for p in EVAL.iterdir() if (m := RL.match(p.name)))
    for k, w, t03, name in rl:
        cfg = w / 10 if w >= 10 else w  # "cfg25" -> 2.5, "cfg1" -> 1
        out[f"r{k}_cfg{cfg:g}" + ("_t03" if t03 else "")] = name
    return out


def rl_records():
    """Each round's training diagnostics: advantages summary and the token-on minus token-off held-out losses."""
    rec = {}
    for d in sorted(RUNS_DIR.glob("smolvla_pt_6M_rl_r*")):
        r = {}
        for f in d.glob("advantages_round_*.json"):
            r["advantages"] = json.loads(f.read_text())
        if (d / "rl_info.json").exists():
            r["rl_info"] = json.loads((d / "rl_info.json").read_text())
        m = d / "metrics.jsonl"
        if m.exists():
            rows = [json.loads(x) for x in m.open()]
            keep = [x for x in rows if "rl_val_pos_gap" in x]
            if keep:
                r["val_gaps_last"] = {k: keep[-1][k] for k in keep[-1] if k.startswith("rl_val") or k == "samples"}
        rec[d.name] = r
    return rec


def main():
    base = eps(BASE)
    A = arms()
    d = {k: eps(r) for k, r in A.items()}
    out = {"base": BASE, "arms": A, "missing_or_partial": [A[k] for k, v in d.items() if v is None or len(v) < 320]}
    out["levels"] = {"pt6M": level(base)} | {k: level(v) for k, v in d.items() if v is not None}
    for k, r in [("pt6M", BASE)] + list(A.items()):
        if k in out["levels"]:
            out["levels"][k]["challenge_score"] = challenge_score(r)
    out["vs_pt6M"] = {k: paired(base, v) for k, v in d.items() if v is not None and len(v) >= 320}
    out["parts_vs_pt6M"] = {k: parts(base, v) for k, v in d.items() if v is not None and len(v) >= 320}
    per = {"pt6M": {f: round(100 * g.success.mean(), 1) for f, g in base.groupby("family")}}
    for k, v in d.items():
        if v is not None:
            per[k] = {f: round(100 * g.success.mean(), 1) for f, g in v.groupby("family")}
    out["per_task"] = per
    # guidance: CFG 2.5 vs CFG 1 within a round
    cfgv = {}
    for k in out["vs_pt6M"]:
        if (m := re.match(r"r(\d+)_cfg2\.5$", k)) and f"r{m.group(1)}_cfg1" in out["vs_pt6M"]:
            cfgv[f"r{m.group(1)}"] = paired(d[f"r{m.group(1)}_cfg1"], d[k])
    out["cfg25_vs_cfg1"] = cfgv
    out["rl_records"] = rl_records()
    # verdicts against predictions.md
    v, C = {}, out["vs_pt6M"]
    if "scripted" in C:
        g = C["scripted"]
        v["W1"] = ("held" if g["diff"] > 0 else "missed") + f" (scripted minus PT 6M {g['diff']:+.1f}, " \
            f"interval {g['lo']:+.1f} to {g['hi']:+.1f}, p {g['p']}; " \
            f"{'inside' if -2 <= g['diff'] <= 10 else 'outside'} the 80% range -2 to +10)"
        gain = {f: per["scripted"][f] - per["pt6M"][f] for f in per["pt6M"]}
        weak = np.mean([gain[f] for f in WEAK])
        rest = np.mean([x for f, x in gain.items() if f not in WEAK])
        v["W1b"] = ("held" if weak >= rest else "missed") + f" (weak three {weak:+.1f}, other five {rest:+.1f})"
    if "r1_cfg1" in C:
        g = C["r1_cfg1"]
        v["W2"] = ("held" if g["diff"] > 0 else "missed") + f" (round 1 CFG 1 minus PT 6M {g['diff']:+.1f}, " \
            f"interval {g['lo']:+.1f} to {g['hi']:+.1f}, p {g['p']})"
    if "r1" in cfgv:
        g = cfgv["r1"]
        v["W3"] = ("held" if g["diff"] > 0 else "missed") + f" (CFG 2.5 minus CFG 1 {g['diff']:+.1f}, " \
            f"interval {g['lo']:+.1f} to {g['hi']:+.1f}, p {g['p']})"
    rl_t10 = {k: g for k, g in C.items() if k.startswith("r") and not k.endswith("_t03")}
    if rl_t10:
        best = max(rl_t10, key=lambda k: rl_t10[k]["diff"])
        v["W4"] = f"best RL arm {best}: {rl_t10[best]['diff']:+.1f} " \
            f"(interval {rl_t10[best]['lo']:+.1f} to {rl_t10[best]['hi']:+.1f}, p {rl_t10[best]['p']}); " \
            "the best of several arms is biased upward"
        c1 = {k: g["diff"] for k, g in rl_t10.items() if k.endswith("_cfg1")}
        if c1:
            v["W5"] = ("held" if min(c1.values()) > -5 else "missed") + f" (CFG 1 arms: {c1})"
    out["verdicts"] = v
    (HERE / "score_winner.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("missing_or_partial", "levels", "vs_pt6M", "cfg25_vs_cfg1", "verdicts")},
                     indent=1))
    if "--fig" in sys.argv:
        figure(out)


def figure(out):
    """Levels with 95% intervals; the paired gap to PT 6M above each arm."""
    L, C = out["levels"], out["vs_pt6M"]
    order = ["pt6M"] + [k for k in out["arms"] if k in C]
    lab = {"pt6M": "PT 6M\n(reference)", "scripted": "+ scripted\ndemos (BC)"}
    for k in order:
        if (m := re.match(r"r(\d+)_cfg([\d.]+)(_t03)?$", k)):
            lab[k] = f"RL round {m.group(1)}\nCFG {m.group(2)}" + ("\ntemp 0.3" if m.group(3) else "")
    col = {k: PT if k == "pt6M" else SCR if k == "scripted" else RLC for k in order}
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=130)
    for x, k in enumerate(order):
        lv = L[k]
        ax.bar(x, lv["pct"], 0.7, color=col[k], edgecolor="white", linewidth=2)
        ax.errorbar(x, lv["pct"], [[lv["pct"] - lv["lo"]], [lv["hi"] - lv["pct"]]], color=INK, capsize=5, lw=1.5)
        ax.text(x, 4, f"{lv['pct']:.1f}%", ha="center", va="bottom", color="white", fontweight="bold")
        if k in C:
            g = C[k]
            ax.text(x, lv["hi"] + 1.5, f"{fmt(g['diff'])}\n[{fmt(g['lo'])}, {fmt(g['hi'])}]", ha="center",
                    va="bottom", color=INK, fontsize=13, bbox=dict(fc="white", ec="none", pad=1))
    ax.axhline(L["pt6M"]["pct"], color=PT, lw=1.5, ls="--", zorder=0)
    ax.set_xticks(range(len(order)), [lab[k] for k in order], fontsize=13)
    ax.set_ylim(0, 100)
    ax.set_ylabel("success, % of 320 scenes")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    title = sys.argv[sys.argv.index("--title") + 1] if "--title" in sys.argv else \
        "Success on the same 320 scenes; above each bar its gap to PT 6M, paired by scene (95% interval)"
    ax.set_title(title, fontsize=15, loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "fig_winner.png")
    print("wrote", HERE / "fig_winner.png")


if __name__ == "__main__":
    main()
