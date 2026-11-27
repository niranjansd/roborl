"""Where each eval episode stopped making progress, from the recorded per-frame arrays (CPU only).

    python3 -I failure_modes.py <eval run dir> [--csv out.csv]

Per episode: outcome, termination, sub-goals reached (and when), the last sub-goal reached, gripper command flips
per arm (open<->close changes of the binarised command), time spent nearly still (hand moving < 1 mm/step), and
slips. Per task: termination counts, the distribution of the last sub-goal reached, median flips and stillness.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
rows = []
for st in sorted((run / "stores").glob("w*")):
    eps = json.loads((st / "episodes.json").read_text())
    arr = {k: np.load(st / "arrays" / f"{k}.npy", mmap_mode="r") for k in
           ("actions", "stage_flags", "state_ee", "episode_index", "sc")}
    ei = np.asarray(arr["episode_index"])
    for k, e in enumerate(eps):
        idx = np.flatnonzero(ei == k)
        if len(idx) == 0:
            continue
        a = np.asarray(arr["actions"][idx])
        flags = np.asarray(arr["stage_flags"][idx])[:, : e["stage_count"]] > 0.5
        first = [int(np.argmax(flags[:, j])) if flags[:, j].any() else None for j in range(flags.shape[1])]
        reached = sum(f is not None for f in first)
        grip = a[:, 12:14] > 0.5
        flips = (grip[1:] != grip[:-1]).sum(0)
        speed = np.linalg.norm(a[:, [0, 1, 2]], axis=1), np.linalg.norm(a[:, [6, 7, 8]], axis=1)
        still = float(np.mean((speed[0] < 1e-3) & (speed[1] < 1e-3)))
        rows.append(dict(family=e["family"], seed=e["seed"], success=e["success"], termination=e["termination"],
                         steps=e["steps"], budget=e.get("budget_steps"), stages=e["stage_count"], reached=reached,
                         first_s=";".join("-" if f is None else f"{f / 20:.1f}" for f in first),
                         flips_left=int(flips[0]), flips_right=int(flips[1]), still_frac=round(still, 3),
                         slips=int(np.asarray(arr["sc"][idx])[-1])))
by = defaultdict(list)
for r in rows:
    by[r["family"]].append(r)
print(f"{len(rows)} episodes")
for fam, rs in by.items():
    term = Counter(r["termination"] for r in rs)
    fails = [r for r in rs if not r["success"]]
    last = Counter(f'{r["reached"]}/{r["stages"]}' for r in fails)
    fl = np.median([r["flips_left"] + r["flips_right"] for r in rs])
    print(f"{fam:24s} n={len(rs):2d} {dict(term)}  failures stopped at {dict(sorted(last.items()))}  "
          f"median grip flips {fl:.0f}  still {np.median([r['still_frac'] for r in rs]):.2f}  "
          f"slips {sum(r['slips'] for r in rs)}")
if "--csv" in sys.argv:
    out = sys.argv[sys.argv.index("--csv") + 1]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
