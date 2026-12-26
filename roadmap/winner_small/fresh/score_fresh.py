"""Fresh-scene check (25 Dec): option B's 6M models re-scored on 320 never-used scenes, and noise temperature 0.3.
Predictions in predictions.md (written before the results). Run after sync_fresh.sh:
    python3 -I score_fresh.py  -> score_fresh.json, fig_fresh.png (here)
Paired comparisons are scene by scene (McNemar), as score_B.py."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path.home() / "data/learnrl/reports/roadmap/winner_small/fresh"
EVAL = Path.home() / "data/learnrl/vla_eval"
PT, SC, T03 = "#00b894", "#6a4ce2", "#0b7d63"
INK, INK2, GRID = "#191919", "#5c5c5c", "#e6e6e6"
RUNS = {"pt_orig": "smolvla_pt_6M_cos_eval40", "sc_orig": "smolvla_sc_6M_cos_eval40",
        "pt_fresh": "smolvla_pt_6M_cos_fresh_eval40", "sc_fresh": "smolvla_sc_6M_cos_fresh_eval40",
        "pt_t03_fresh": "smolvla_pt_6M_cos_fresh_t03_eval40"}
fmt = lambda v: "0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "−")  # noqa: E731
plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 16, "axes.titlelocation": "left"})


def eps(run):
    p = EVAL / run / "episodes.jsonl"
    if not p.exists():
        return None
    d = pd.DataFrame([json.loads(x) for x in p.open()])
    return d.assign(success=d.success.astype(int))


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
                p=round(float(p), 4))


def level(d):
    n, k = len(d), int(d.success.sum())
    ci = stats.binomtest(k, n).proportion_ci(method="wilson")
    return dict(n=n, pct=round(100 * k / n, 2), lo=round(100 * ci.low, 2), hi=round(100 * ci.high, 2))


def main():
    d = {k: eps(r) for k, r in RUNS.items()}
    missing = [RUNS[k] for k, v in d.items() if v is None or len(v) < 320]
    out = {"missing_or_partial": missing}
    out["levels"] = {k: level(v) for k, v in d.items() if v is not None}
    for k, v in d.items():
        if v is not None:
            out["levels"][k]["seeds"] = [int(v.seed.min()), int(v.seed.max())]
    res = {}
    if d["pt_fresh"] is not None and d["sc_fresh"] is not None:
        res["F1_fresh_pt_minus_sc"] = paired(d["sc_fresh"], d["pt_fresh"])
        both_pt = pd.concat([d["pt_orig"], d["pt_fresh"]])
        both_sc = pd.concat([d["sc_orig"], d["sc_fresh"]])
        res["F1_pooled640_pt_minus_sc"] = paired(both_sc, both_pt)
    if d["pt_t03_fresh"] is not None and d["pt_fresh"] is not None:
        res["F3_t03_minus_t10_fresh"] = paired(d["pt_fresh"], d["pt_t03_fresh"])
    out["comparisons"] = res
    # per task on the fresh scenes
    per = {}
    for k in ("pt_fresh", "sc_fresh", "pt_t03_fresh", "pt_orig", "sc_orig"):
        if d[k] is not None:
            per[k] = {f: round(100 * g.success.mean(), 1) for f, g in d[k].groupby("family")}
    out["per_task"] = per
    # verdicts
    v = {}
    if "F1_fresh_pt_minus_sc" in res:
        g = res["F1_fresh_pt_minus_sc"]
        v["F1"] = ("held" if g["diff"] < 5.94 and g["lo"] <= 0 <= g["hi"] else "missed") + \
            f" (fresh gap {g['diff']:+.1f}, interval {g['lo']:+.1f} to {g['hi']:+.1f}; pooled " \
            f"{res['F1_pooled640_pt_minus_sc']['diff']:+.1f})"
    L = out["levels"]
    if "pt_fresh" in L and "sc_fresh" in L:
        ok = abs(L["pt_fresh"]["pct"] - L["pt_orig"]["pct"]) <= 6 and abs(L["sc_fresh"]["pct"] - L["sc_orig"]["pct"]) <= 6
        v["F2"] = ("held" if ok else "missed") + f" (PT {L['pt_orig']['pct']} -> {L['pt_fresh']['pct']}, " \
            f"SC {L['sc_orig']['pct']} -> {L['sc_fresh']['pct']})"
    if "F3_t03_minus_t10_fresh" in res:
        g = res["F3_t03_minus_t10_fresh"]
        v["F3"] = ("held" if 3 <= g["diff"] <= 8 else "missed") + f" (0.3 minus 1.0: {g['diff']:+.1f}, " \
            f"interval {g['lo']:+.1f} to {g['hi']:+.1f}, p {g['p']})"
    out["verdicts"] = v
    (HERE / "score_fresh.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if missing:
        print("missing/partial:", missing, file=sys.stderr)
        return
    # figure: levels, original vs fresh scenes, with 95% intervals; one message: does the ranking hold on new scenes?
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=130)
    bars = [(0, "pt_orig", PT, 0.45, "PT\noriginal scenes"), (1, "pt_fresh", PT, 1.0, "PT\nfresh scenes"),
            (2, "pt_t03_fresh", T03, 1.0, "PT, temperature 0.3\nfresh scenes"),
            (3.6, "sc_orig", SC, 0.45, "SC\noriginal scenes"), (4.6, "sc_fresh", SC, 1.0, "SC\nfresh scenes")]
    for x, k, col, al, lab in bars:
        lv = L[k]
        ax.bar(x, lv["pct"], 0.8, color=col, alpha=al, edgecolor="white", linewidth=2)
        ax.errorbar(x, lv["pct"], [[lv["pct"] - lv["lo"]], [lv["hi"] - lv["pct"]]], color=INK, capsize=5, lw=1.5)
        ax.text(x, lv["hi"] + 1.5, f"{lv['pct']:.1f}%", ha="center", va="bottom", color=INK, fontweight="bold")
    ax.set_xticks([b[0] for b in bars], [b[4] for b in bars], fontsize=13)
    ax.set_ylim(0, 100)
    ax.set_ylabel("success, % of 320 scenes")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    g = res["F1_fresh_pt_minus_sc"]
    t = res["F3_t03_minus_t10_fresh"]
    ax.set_title(f"On fresh scenes the pretrained expert's lead shrinks to {fmt(g['diff'])} (95% interval "
                 f"{fmt(g['lo'])} to {fmt(g['hi'])});\nnoise temperature 0.3 adds {fmt(t['diff'])} "
                 f"({fmt(t['lo'])} to {fmt(t['hi'])}) on the same scenes. Bars: 95% intervals.", fontsize=15)
    fig.tight_layout()
    fig.savefig(HERE / "fig_fresh.png")
    print("wrote", HERE / "fig_fresh.png")


if __name__ == "__main__":
    main()
