"""Option B, scored exactly as frozen in preregistration_B.md (24 Dec 09:24 UTC), plus its figure for tab
"Next size: micro16 five-checkpoint RL test".

Arms: smolvla_pt_6M_cos (SmolVLA's expert from lerobot/smolvla_base) and smolvla_sc_6M_cos (same expert, random init),
both on micro16's backbone and recipe. Reference: micro16_6M_cos (micro16 with its own expert, the same 6M recipe).
  BC   320-scene evals at 1M, 2M (snapshot evals) and 6M (the run's end), paired scene by scene (McNemar)
  val  validation loss / 8-step position error from each run's metrics.jsonl
Predictions:
  Q1  PT - SC in [+3, +10] at 1M and at 2M; PT's val loss below SC's at 0.5M and 1M. Refuted if SC >= PT + 5 at 1M or 2M.
  Q2  |PT - SC| <= 5 at 6M. Refuted if >= 7.
  Q3  |SC - micro16_6M_cos| <= 5 at 6M. Refuted if >= 7.
  Rule: propose B+ if PT - SC > 5 at 1M, 2M or 6M; otherwise drop.
Run: python3 -I score_B.py   (after jobs/sync_B.sh) -> score_B.json, fig_B.png (here). Missing evals are reported, not
guessed. Env B_STANDIN=1 maps the arms onto existing micro16 runs, only to test this script before the data exist.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path.home() / "data/learnrl/reports/roadmap/next_size/pretrained"  # data and figures stay out of git
EVAL = Path.home() / "data/learnrl/vla_eval"
PT, SC, REF = "#00b894", "#6a4ce2", "#f47230"  # validated trio; REF = micro16's own expert (orange in the whole tab)
INK, INK2, GRID = "#191919", "#5c5c5c", "#e6e6e6"
CK = ["1M", "2M", "6M"]
RUN = {"pt": "smolvla_pt_6M_cos", "sc": "smolvla_sc_6M_cos", "ref": "micro16_6M_cos"}
EV = {arm: {"1M": f"{r}_ckpt1M_eval40", "2M": f"{r}_ckpt2M_eval40", "6M": f"{r}_eval40"} for arm, r in RUN.items()}
if os.environ.get("B_STANDIN"):  # script test only: existing micro16 evals stand in for the arms
    EV["pt"] = {"1M": "micro16_12M_cos_ckpt2M_eval40", "2M": "micro16_cool2M_eval40", "6M": "micro16_12M_cos_ckpt6M_eval40"}
    EV["sc"] = {"1M": "nano_12M_cos_ckpt2M_eval40", "2M": "nano_eb_cool2M_eval40", "6M": "nano_eb_6M_cos_eval40"}
    RUN["pt"], RUN["sc"] = "micro16_12M_cos", "micro16_cool2M"
fmt = lambda v: "0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "−")  # noqa: E731
plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 16, "axes.titlelocation": "left"})


def eps(run: str) -> pd.DataFrame | None:
    p = EVAL / run / "episodes.jsonl"
    if not p.exists():
        return None
    d = pd.DataFrame([json.loads(x) for x in p.open()])
    return d.assign(success=d.success.astype(int))


def paired(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """b - a, paired by scene: difference in points, 95% interval (paired SE), exact McNemar p."""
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


def metrics(run: str) -> pd.DataFrame | None:
    p = EVAL / f"{run}_metrics.jsonl"
    if not p.exists():
        return None
    d = pd.DataFrame([json.loads(x) for x in p.open()])
    return d[d.val_loss.notna()].sort_values("samples") if "val_loss" in d else None


def val_at(m: pd.DataFrame | None, samples: float, col: str = "val_loss"):
    if m is None or not len(m):
        return None
    i = (m.samples - samples).abs().idxmin()
    return None if abs(m.samples[i] - samples) > 0.05 * samples else round(float(m[col][i]), 4)


res = dict(missing=[], bc={}, val={})
E = {arm: {c: eps(EV[arm][c]) for c in CK} for arm in ("pt", "sc")}
E["ref"] = {"6M": eps(EV["ref"]["6M"])}
for arm in E:
    for c, d in E[arm].items():
        if d is None:
            res["missing"].append(EV[arm][c])
for c in CK:
    if E["pt"][c] is not None and E["sc"][c] is not None:
        res["bc"][f"pt_minus_sc_{c}"] = paired(E["sc"][c], E["pt"][c])
if E["sc"]["6M"] is not None and E["ref"]["6M"] is not None:
    res["bc"]["sc_minus_micro16_6M"] = paired(E["ref"]["6M"], E["sc"]["6M"])
M = {arm: metrics(RUN[arm]) for arm in ("pt", "sc", "ref")}
for arm in M:
    res["val"][arm] = {s: val_at(M[arm], float(s)) for s in ("5e5", "1e6", "2e6", "6e6")}

# ---- verdicts, only where the data exist
v = {}
g1, g2 = res["bc"].get("pt_minus_sc_1M"), res["bc"].get("pt_minus_sc_2M")
if g1 and g2:
    refuted = g1["diff"] <= -5 or g2["diff"] <= -5
    held = all(3 <= g["diff"] <= 10 for g in (g1, g2))
    vl = [res["val"]["pt"][s] is not None and res["val"]["sc"][s] is not None and res["val"]["pt"][s] < res["val"]["sc"][s]
          for s in ("5e5", "1e6")]
    v["Q1"] = dict(gap_1M=g1["diff"], gap_2M=g2["diff"], val_loss_pt_lower_at_0p5M_1M=vl,
                   verdict="refuted" if refuted else ("holds" if held and all(vl) else "missed (not refuted)"))
g6 = res["bc"].get("pt_minus_sc_6M")
if g6:
    v["Q2"] = dict(gap_6M=g6["diff"], verdict="holds" if abs(g6["diff"]) <= 5 else
                   ("refuted" if abs(g6["diff"]) >= 7 else "missed (not refuted)"))
g3 = res["bc"].get("sc_minus_micro16_6M")
if g3:
    v["Q3"] = dict(gap=g3["diff"], verdict="holds" if abs(g3["diff"]) <= 5 else
                   ("refuted" if abs(g3["diff"]) >= 7 else "missed (not refuted)"))
gaps = [res["bc"][f"pt_minus_sc_{c}"]["diff"] for c in CK if f"pt_minus_sc_{c}" in res["bc"]]
if len(gaps) == 3:
    v["rule"] = "propose B+ (RL on PT and SC)" if max(gaps) > 5 else "drop: pretraining does not carry over here"
res["verdicts"] = v
(HERE / ("score_B_standin.json" if os.environ.get("B_STANDIN") else "score_B.json")).write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("missing", "verdicts")}, indent=1))
for k, x in res["bc"].items():
    print(k, x)
print("val:", res["val"])

# ---- figure: success at 1M / 2M / 6M (left), validation loss vs samples (right)
fig, (ax, axv) = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
w = 0.36
for i, c in enumerate(CK):
    a, b = E["pt"][c], E["sc"][c]
    va = None if a is None else 100 * a.success.mean()
    vb = None if b is None else 100 * b.success.mean()
    if va is not None:
        ax.bar(i - w / 2 - 0.01, va, w, color=PT, label="SmolVLA expert, pretrained" if i == 0 else None)
    if vb is not None:
        ax.bar(i + w / 2 + 0.01, vb, w, color=SC, label="SmolVLA expert, from scratch" if i == 0 else None)
    if va is not None and vb is not None:
        top = max(va, vb, (100 * E["ref"]["6M"].success.mean()) if c == "6M" and E["ref"]["6M"] is not None else 0)
        g = res["bc"][f"pt_minus_sc_{c}"]
        ax.text(i, top + 8.5, fmt(va - vb), ha="center", va="bottom", fontweight="bold", color=INK)
        ax.text(i, top + 2.5, f"{fmt(g['lo'])} to {fmt(g['hi'])}", ha="center", va="bottom", color=INK2, fontsize=13)
    if va is None and vb is None:
        ax.text(i, 3, "not yet", ha="center", color=INK2, fontsize=14)
if E["ref"]["6M"] is not None:
    r6 = 100 * E["ref"]["6M"].success.mean()
    ax.plot([2 - 0.45, 2 + 0.45], [r6, r6], color=REF, lw=2.5, ls="--")
    ax.text(2 + 0.47, r6, f"micro16,\nown expert\n{r6:.1f}%", color=INK, fontsize=13, va="center", ha="left")
ax.set_xticks(range(3), ["1M samples", "2M", "6M (end)"])
ax.set_xlim(-0.6, 2.95)
ax.set_ylim(0, 100)
ax.set_ylabel("success (%), 320 test scenes")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
ax.legend(loc="upper left", frameon=False, fontsize=14)
ax.set_title("Success before RL\n(bold: pretrained − scratch; grey: its 95% interval)", pad=10, color=INK)
ends, lo, hi = [], [], []
for arm, col, lab in (("pt", PT, "pretrained"), ("sc", SC, "scratch"), ("ref", REF, "micro16,\nown expert")):
    m = M[arm]
    if m is None or not len(m):
        continue
    m = m[(m.samples >= 0.2e6) & (m.samples <= 6.05e6)]  # skip step 0 (untrained, ~2.3) so the scale shows the runs
    if not len(m):
        continue
    axv.plot(m.samples / 1e6, m.val_loss, color=col, lw=2.2, ls="--" if arm == "ref" else "-")
    ends.append([float(m.val_loss.iloc[-1]), lab, float(m.samples.iloc[-1]) / 1e6])
    lo.append(float(m.val_loss.min())); hi.append(float(m.val_loss.max()))
if ends:  # end labels, nudged apart so they never overlap
    span = max(hi) - min(lo)
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.09 * span)
    for y, lab, x in ends:
        axv.text(x + 0.12, y, lab, color=INK, fontsize=13, va="center")
    axv.set_ylim(min(lo) - 0.05 * span, max(hi) + 0.12 * span)
axv.set_xlabel("training samples (millions)")
axv.set_ylabel("validation loss (held-out demos)")
axv.set_xlim(0, 7.9)
axv.yaxis.grid(True, color=GRID)
axv.set_title("Validation loss during training", pad=10, color=INK)
fig.tight_layout()
fig.savefig(HERE / ("fig_B_standin.png" if os.environ.get("B_STANDIN") else "fig_B.png"), dpi=130)
print("figure written")
