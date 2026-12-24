"""Cost of rerunning the five-checkpoint BC + per-task DSRL test with micro16, from the measured nano jobs (ledger)
and the L4 speed benchmark (tab "Small-VLA benchmark"). L4 g6.xlarge at $1.01/h."""
import json
from pathlib import Path

import pandas as pd

W = Path.home() / "data/learnrl/reports/roadmap/next_size"
L = pd.read_csv(Path.home() / "data/learnrl/anyscale_ledger.csv")
M = pd.read_csv(Path.home() / "data/learnrl/anyscale_measured.csv")
d = L.merge(M[["job_id", "usd"]], on="job_id")
usd = lambda pat: float(d[d.name.str.fullmatch(pat)].usd.sum())  # noqa: E731
train_speed = 150.51 / 164.56  # micro16 / nano, cached vision + frozen LM + trained expert, samples/s on an L4
nano = {
    "feature cache": usd("vla-cache"),
    "BC 12M run (gives the 2M and 6M snapshots)": usd("vla-arm-12M"),
    "BC 6M run (finished 6M)": usd("vla-arm-eb"),
    "BC 2.4M cooldown": usd("vla-arm-cool2"),
}
task_runs = d[d.name.str.match(r"vla-dsrl4t_[a-z0-9]+_(2M|6M|12M|cool2M|fin6M)$")]
lift = d[d.name.str.fullmatch(r"vla-dsrl4-(2M|6M|12M|cool2M|fin6M)")]
task_runs = task_runs.assign(task=task_runs.name.str.extract(r"vla-dsrl4t_([a-z0-9]+)_")[0],
                             model=task_runs.name.str.extract(r"_(2M|6M|12M|cool2M|fin6M)$")[0])
lift = lift.assign(task="lifttray", model=lift.name.str.extract(r"-(2M|6M|12M|cool2M|fin6M)$")[0])
rl = pd.concat([task_runs, lift])[["task", "model", "usd"]]
per_task = rl.groupby("task").usd.mean()
m16 = {k: v / train_speed if k.startswith("BC") else v for k, v in nano.items()}
m16["BC evals, 320 scenes per checkpoint (5)"] = 5 * 1.0
trend_tasks = ["lifttray", "pick", "pack", "stack2"]
res = dict(
    nano_measured={**nano, "DSRL 40 runs": round(rl.usd.sum(), 2)},
    rl_per_task_mean=per_task.round(2).to_dict(),
    micro16_full=round(sum(m16.values()) + rl.usd.sum(), 1),
    stage1_bc=round(m16["feature cache"] + m16["BC 12M run (gives the 2M and 6M snapshots)"] + 3 * 1.0, 1),
    stage2_rl_3ckpt_4tasks=round(3 * per_task[trend_tasks].sum(), 1),
    stage2_rl_3ckpt_8tasks=round(3 * per_task.sum(), 1),
    stage3_rest=round(m16["BC 6M run (finished 6M)"] + m16["BC 2.4M cooldown"] + 2 * 1.0 + 2 * per_task.sum(), 1),
    bc12M_hours=round(m16["BC 12M run (gives the 2M and 6M snapshots)"] / 1.01, 1),
)
print(json.dumps(res, indent=1))
json.dump(res, open(W / "costs.json", "w"), indent=1)
