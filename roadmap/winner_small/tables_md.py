"""Markdown for the results tables of tab "Winner's recipe at small scale", from score_winner.json.

    python3 -I tables_md.py      -> prints the success table and the score-part table (arms as rows)
"""
import json
import re
from pathlib import Path

HERE = Path.home() / "data/learnrl/reports/roadmap/winner_small"
D = json.loads((HERE / "score_winner.json").read_text())
PARTS = ["outcome", "safety", "efficiency", "coordination"]


def name(k):
    if k == "pt6M":
        return "PT 6M (start)"
    if k == "scripted":
        return "BC + scripted demos"
    m = re.match(r"r(\d+)_cfg([\d.]+)$", k)
    return f"round {m.group(1)}, " + ("label on (CFG 1)" if m.group(2) == "1" else f"guidance {m.group(2)}")


def sgn(x, nd=1):
    s = f"{x:+.{nd}f}".replace("-", "−")
    return "0" if abs(x) < 0.5 * 10 ** -nd else s


def main():
    L, C, P = D["levels"], D["vs_pt6M"], D["parts_vs_pt6M"]
    rl = [k for k in D["arms"] if k.startswith("r") and k in C]
    print("| model | success | gap to PT 6M (95% interval, p) | challenge score |")
    print("|---|---|---|---|")
    print(f"| {name('pt6M')} | {L['pt6M']['pct']:.1f}% | | {L['pt6M']['challenge_score']:.3f} |")
    for k in rl:
        g = C[k]
        print(f"| {name(k)} | {L[k]['pct']:.1f}% | {sgn(g['diff'])} ({sgn(g['lo'])} to {sgn(g['hi'])}, "
              f"p {g['p']:.2g}) | {L[k]['challenge_score']:.3f} |")
    print()
    print("| model | " + " | ".join(PARTS) + " | steps on scenes both solved |")
    print("|---|" + "---|" * (len(PARTS) + 1))
    for k in rl:
        cells = []
        for part in PARTS:
            q = P[k][part]
            v = f"{sgn(q['diff'], 3)} ({sgn(q['lo'], 3)} to {sgn(q['hi'], 3)})"
            cells.append(f"**{v}**" if q["lo"] > 0 or q["hi"] < 0 else v)
        s = P[k]["steps_both_solved"]
        st = f"{s['b']:.0f} vs {s['a']:.0f} (n {s['n']}, p {s['p']:.2g})"
        cells.append(f"**{st}**" if s["p"] < 0.05 else st)
        print(f"| {name(k)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
