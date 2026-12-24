# roborl

Learning code for RL and robotics: reproducing state-of-the-art results from papers and open-source code, and
understanding each one in depth. The written notes (the "lab notebook") live outside this repo; this repo holds the
code that produces their numbers and figures.

This is a personal repo. It holds no company code, data or credentials. Company infrastructure names (the Anyscale
cloud, the S3 bucket) live only in `.env`, which is not committed.

## Layout

| Path | What |
|---|---|
| `exercises/` | Runnable notebooks that go with the RL primer: A (score → reward → GAE) is ready; B and C are planned |
| `reports/<topic>/` | Scripts that regenerate each report's figures and benchmarks. They read and write `$ROBORL_DATA/reports/<topic>/` (default `~/data/learnrl`), so figures and data stay out of git |
| [`results/`](results/README.md) | Text records of the small-VLA experiments: training configs and metrics, eval summaries and episodes, DSRL logs, job stdout logs, and the experiment write-ups with figures (`results/README.md`). Regenerate with `reports/results/export.py`; no checkpoints or datasets |
| `roadmap/` | The research roadmap on the small VLAs: why longer imitation training leaves RL less to gain (do-first round, E1.1/E1.2), how RL differs by task, whether a bigger model helps (micro16 vs nano, before and after RL), and whether a robot-pretrained action expert helps (option B). Code per topic, tables in `roadmap/results/`; write-ups in [`results/reports/`](results/README.md#write-ups), starting with [`roadmap-do-first.md`](results/reports/roadmap-do-first.md) and, most recent, [`roadmap-next-size.md`](results/reports/roadmap-next-size.md) |
| `reports/tutor/` | Nano Lessons Tutor: a Socratic tutor page on the nano-VLA lessons (`build.py bank.json <out_dir>`) |
| `anyscale/submit.py` | Submits a one-node Anyscale job with cost guards (below) |
| `anyscale/jobs/` | Job entrypoints; `smoke.sh` checks the node, MuJoCo rendering and S3 access |
| `vla/` | The small VLAs: nano (frozen SmolVLM2-256M + a flow-matching action expert), micro16 (SmolVLM2-500M cut to 16 layers, `--variant micro16`) and SmolVLA's action expert on micro16 (`--expert smolvla`, `vla/smolvla.py`); model, feature cache, BC trainer, policy server, eval video export, episode viewer, live/replay playground, DSRL (RL over the flow's starting noise: `dsrl.py` learner server + `dsrl_client.py` env workers) |
| `patches/` | Local fixes to third-party code: `openpi_newer_jax.patch` lets the RoboEvalSolution openpi submodule load the released checkpoint on newer JAX / orbax / jaxtyping (L0 eval) |
| `studio/` | Learn-in-public app: postable GIFs/MP4s of sim episodes, architecture and loss graphics, reframed figures, draft posts (`studio/studio.sh`, see `studio/README.md`) |

The first project, Ilia Larchenko's RoboEval solution, is not vendored: it is cloned next to this repo at
`../RoboEvalSolution` (upstream `github.com/IliaLarchenko/RoboEvalSolution`), and the scripts read it from there.

## Setup

```bash
cp .env.example .env                      # then fill it in
uv venv .venv --python 3.12 && VIRTUAL_ENV=.venv uv pip install anyscale
```

Exercises have their own environment; see `exercises/README.md`.

## Where GPU work runs

The home PC's GPU is for **small smoke tests only** (the owner's rule). Training, benchmarks and sweeps run on
Anyscale. That GPU also drives the Windows display: on 2026-11-25 a benchmark that filled it to ~30 of 32 GB crashed
Windows (bugcheck 0x116 VIDEO_TDR_FAILURE). GPU scripts check `ROBORL_ON_ANYSCALE` (set by `submit.py`) and refuse
full runs without it; locally they offer a `--smoke` mode that uses well under a quarter of the card.

## Running on Anyscale, cheaply

The total budget for this project is tens to a couple of hundred dollars, so `anyscale/submit.py` enforces:

- **Dry run by default.** Nothing is submitted without `--submit`.
- **One node, no retries, a hard timeout** (`--hours`).
- **A worst-case price** = (AWS + Anyscale $/h) × (timeout + 0.1 h). A job over `ROBORL_MAX_JOB_USD` ($25), or one that
  would take the ledger past `ROBORL_BUDGET_USD` (the total cap, set in `.env`), is refused unless `--approved "<who, when>"` records the
  owner's OK.
- **A ledger** of every submission at `$ROBORL_DATA/anyscale_ledger.csv` (`submit.py --ledger` prints it).

```bash
.venv/bin/python anyscale/submit.py smoke --instance g6.xlarge --hours 0.5 \
    --pip mujoco,PyOpenGL,boto3 -- bash anyscale/jobs/smoke.sh          # dry run: prints the plan and worst case
# add --submit to run it; then: .venv/bin/anyscale job wait --id <id>; .venv/bin/anyscale job logs --id <id>
```

| Instance | GPU | $/h incl. Anyscale |
|---|---|---|
| `m5.xlarge` | none, 4 vCPU | 0.24 |
| `g6.xlarge` | 1× L4 24 GB | 1.01 |
| `g5.xlarge` / `g5.2xlarge` | 1× A10G 24 GB | 1.26 / 1.52 |
| `g6e.xlarge` | 1× L40S 48 GB | 2.33 |

Outputs that must outlive a job go to `$ROBORL_S3` (the job gets it as an environment variable).
