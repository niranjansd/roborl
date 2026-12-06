"""Nano experiment lessons: one picture of every lever we measured, against what our test can resolve (CPU, python3 -I).

    cd roborl/reports/lessons && python3 -I lessons.py      # after levers/ledger.py and levers/testtime.py have run

Reads the lever study's CSVs (~/data/learnrl/reports/levers/ledger.csv, testtime.csv) and recomputes one comparison
from the episodes: the weight average (EMA) against the same run's last weights. Each row is a paired change on the
same 320 test scenes: the model or recipe with the change minus the same model or recipe without it. Three groups,
each with its own reference, named in the figure:
  - changes to training, against E(a) (1M samples, schedule finished, 24.4%), the lever study's baseline;
  - the weight average, against that run's own last weights (the question is about one run's two sets of weights);
  - run-time settings, against E(b) at its default settings (the question is about one checkpoint run two ways).
The shaded band is +-6.6 points: the 95% half-width of a paired change on 320 scenes when 36% of scenes flip, which is
what scoring one checkpoint twice produced.

Writes to ~/data/learnrl/reports/lessons/:
  lessons_scoreboard.csv   one row per change: group, label, change, 95% interval, McNemar p
  fig_lessons_scoreboard.png
"""
import csv
import sys
from math import sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "levers"))
from ledger import BIG, GREY, INK, _plt, compare, load, write_csv  # noqa: E402

LEVERS = Path.home() / "data/learnrl/reports/levers"
OUT = Path.home() / "data/learnrl/reports/lessons"
NOISE = 100 * 1.96 * sqrt(0.36 / 320)  # 6.6 points

GROUPS = [
    ("Changes to training, each against E(a): 1M samples, learning rate decayed to its end, 24.4%", "ledger", [
        ("12M, 12x the passes", "Train 12x longer: 12M samples, decayed to its end"),
        ("E(b) 6M, 6x the passes", "Train 6x longer: 6M samples, decayed to its end"),
        ("1M, schedule not finished", "Same 1M samples, learning rate left at 78% of peak"),
        ("Peak lr 3e-5", "Peak learning rate 3e-5 (3.3x lower)"),
        ("Peak lr 3e-4", "Peak learning rate 3e-4 (3x higher)"),
        ("Weight decay 0.5", "Weight decay 0.5 (default 0)"),
        ("E(c) 1st-place sampler", "1st-place data mix, first run"),
        ("E(c) again, new seed", "1st-place data mix, second run"),
        ("E(a) again, new seed", "NOTHING CHANGED: retrained, new seed"),
        ("E(a) again, same seed", "NOTHING CHANGED: retrained, same seed"),
    ]),
    ("Weight averaging, against the same run's last weights (21.6%)", "ema", [
        ("EMA", "Running average of the weights (EMA 0.999)"),
    ]),
    ("Run-time settings on E(b), each against its defaults: 6M samples, 44.7%", "testtime", [
        ("Noise temperature 0.3 (default 1.0)", "Noise temperature 0.3 (default 1.0)"),
        ("Gripper closes above 0.7 (default 0.5)", "Gripper closes above 0.7 (default 0.5)"),
        ("5 flow steps (default 10)", "5 flow steps (default 10)"),
        ("Replan every 4 actions (default 8)", "Replan every 4 actions (default 8)"),
        ("Actions played 1.3x faster (default 1.0x)", "Actions played 1.3x faster (default 1.0x)"),
        ("Replan every 16 actions (default 8)", "Replan every 16 actions (default 8)"),
        ("20 flow steps (default 10)", "20 flow steps (default 10)"),
    ]),
]


def rows():
    ledger = {r["arm"]: r for r in csv.DictReader(open(LEVERS / "ledger.csv"))}
    testtime = {r["setting"]: r for r in csv.DictReader(open(LEVERS / "testtime.csv"))}
    ema = compare(load("nano_ema_1M_eval40"), load("nano_ema_1M_ema_eval40"))
    out = []
    for head, src, items in GROUPS:
        for key, label in items:
            r = ema if src == "ema" else (ledger if src == "ledger" else testtime)[key]
            out.append(dict(group=head, label=label, control=label.startswith("NOTHING"),
                            d=100 * float(r["d_success"]), lo=100 * float(r["d_lo"]), hi=100 * float(r["d_hi"]),
                            p=float(r["mcnemar_p"]), n=int(r["n_common"])))
    return out


def fig(rs):
    plt = _plt()
    plt.rcParams.update(BIG)
    lines = []  # (kind, payload) top to bottom
    for head, _, _ in GROUPS:
        lines.append(("head", head))
        lines += [("row", r) for r in rs if r["group"] == head]
    f, ax = plt.subplots(figsize=(13, 0.52 * len(lines) + 2.2), dpi=130)
    y = len(lines)
    ticks, labels, span = [], [], []
    for kind, p in lines + [("head", None)]:
        y -= 1
        if kind == "head":
            if span:  # band and zero line only behind this group's rows, not through the headings
                lo_y, hi_y = min(span) - 0.45, max(span) + 0.45
                ax.fill_betweenx([lo_y, hi_y], -NOISE, NOISE, color=GREY, alpha=0.13, lw=0, zorder=0)
                ax.plot([0, 0], [lo_y, hi_y], color=INK, lw=1.4, ls=(0, (5, 4)), zorder=1)
                span = []
            if p:
                ax.text(-16.5, y - 0.05, p, fontsize=14.5, fontweight="bold", color=INK, va="center", ha="left")
            continue
        span.append(y)
        clears = p["lo"] > 0 or p["hi"] < 0
        unconfirmed = clears and p["p"] > 0.05  # clears zero by the bootstrap, not by the exact test: best of seven
        c = INK if clears else GREY
        ax.plot([p["lo"], p["hi"]], [y, y], color=c, lw=2.4 if clears else 2.0, zorder=2,
                ls=(0, (4, 2)) if unconfirmed else "-")
        ax.plot(p["d"], y, "D" if unconfirmed else "o", ms=10 if unconfirmed else 10,
                mfc="white" if (p["control"] or unconfirmed) else c, mec=c, mew=2.2, zorder=3)
        tag = "  only just; unconfirmed" if unconfirmed else ("  clears scoring noise" if clears else "")
        ax.text(38.5, y, f"{p['d']:+.1f} [{p['lo']:+.1f}, {p['hi']:+.1f}]" + tag,
                va="center", ha="left", fontsize=14, color=INK, fontweight="bold" if clears and not unconfirmed else "normal")
        ticks.append(y)
        labels.append(p["label"])
    ax.set_yticks(ticks, labels)
    ax.set_ylim(-0.7, len(lines) - 0.3)
    ax.set_xlim(-16.5, 37)
    ax.set_xticks(range(-15, 36, 5))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GREY, alpha=0.25)
    ax.set_xlabel("Change in task success (percentage points: with the change minus without it, same 320 scenes)")
    f.suptitle("Training length, finishing the learning-rate decay and the peak learning rate moved success; "
               "little else did", x=0.01, ha="left", fontsize=17, fontweight="bold", y=1.0)
    f.text(0.01, 0.965, "Dot and line: the change and its 95% interval (scenes resampled within each task). Dark: the "
           "interval excludes zero, so the change is larger\nthan scoring noise; training noise is not in the interval. "
           "Hollow circles: retraining with no change at all. Grey band: "
           f"±{NOISE:.1f} points, how far\nscoring one checkpoint twice can move a change. Diamond, dashed: noise "
           "temperature 0.3 clears zero by 0.6 points (McNemar p = 0.053) as\nthe best of seven settings, so it waits "
           "for new scenes. E(a) is the best of its recipe's three runs (mean 21.8%), so rows against it read ~2.6 low.",
           fontsize=13.5, color=INK, va="top")
    f.subplots_adjust(left=0.36, right=0.80, top=0.90, bottom=0.07)
    f.savefig(OUT / "fig_lessons_scoreboard.png", bbox_inches="tight")
    plt.close(f)
    print("wrote", OUT / "fig_lessons_scoreboard.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rs = rows()
    write_csv(OUT / "lessons_scoreboard.csv", rs)
    for r in rs:
        print(f"{r['label'][:55]:55s} {r['d']:+6.1f} [{r['lo']:+6.1f}, {r['hi']:+6.1f}] p={r['p']:.3f} n={r['n']}")
    fig(rs)


if __name__ == "__main__":
    main()
