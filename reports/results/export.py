"""Export the nano-VLA experiments' training and eval records into results/ (committed), scrubbed of infra names.

    .venv/bin/python reports/results/export.py            # or python3 -I; needs the AWS CLI for the run configs

What goes in (small text records, no checkpoints, videos or rollout stores):
  results/training/<run>/config.json    the final checkpoint's config: training args, model shape, data split
  results/training/<run>/metrics.jsonl  held-out loss / position error / gripper accuracy logged during training
  results/eval/<eval>/summary.json      per-task success and score of one eval sweep
  results/eval/<eval>/episodes.jsonl    one line per episode (task, seed, success, steps, metrics)
  results/eval/<eval>/status.json       whether the sweep finished
  results/eval/roadmap_<run>/           the roadmap's cloud evaluations: plan, summary, episodes, job logs
  results/dsrl/<run>/...                the RL (DSRL) runs: config, learner/eval/episode logs, server/client/job logs
  results/levers/*.csv                  the lever study's computed tables (ledger, length curve, test-time settings)
  results/logs/jobs/<date>_<job>.log    stdout of each training / eval job (no smoke/infra jobs)
  results/logs/l0/                      the L0 eval of the released checkpoint
  results/README.md                     index with one row per eval and per training run

Infra names (bucket, prefix, cloud) are read from .env and replaced by placeholders, as are cluster/job/org ids, Ray
session paths and private IPs; a final pass refuses to write if anything that looks like them survives.
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results"


def load_env():
    env = dict(os.environ)
    p = REPO / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


ENV = load_env()
DATA = Path(os.path.expanduser(ENV.get("ROBORL_DATA") or "~/data/learnrl"))
S3 = (ENV.get("ROBORL_S3") or "").rstrip("/")
PROFILE = ENV.get("ROBORL_AWS_PROFILE") or ""
CLOUD = ENV.get("ROBORL_ANYSCALE_CLOUD") or ""


def _literal_rules():
    rules = []
    if S3.startswith("s3://"):
        bucket, _, prefix = S3[5:].partition("/")
        rules.append((S3, "s3://<bucket>/<prefix>"))
        if prefix:
            rules.append((f"{bucket}/{prefix}", "<bucket>/<prefix>"))
        rules.append((bucket, "<bucket>"))
    if CLOUD:
        rules.append((CLOUD, "<cloud>"))
    rules.append((str(Path.home()), "~"))
    return rules


LITERALS = _literal_rules()
PATTERNS = [
    (re.compile(r"/tmp/ray/session_[^\"'\s,]*?/working_dir_files/[^/\"'\s,]+"), "<job working dir>"),
    (re.compile(r"/tmp/ray/session_[0-9_\-]+"), "<ray session>"),
    (re.compile(r"\bs3_[A-Za-z0-9_\-]*(?:cld|org)_[A-Za-z0-9_\-]+"), "<runtime env package>"),
    (re.compile(r"(cld|org|prodjob|ses|apt|cluster|expmt)_(?=[a-z0-9]*\d)[a-z0-9]{10,}"), r"<\1 id>"),
    (re.compile(r"\bip-\d{1,3}-\d{1,3}-\d{1,3}-\d{1,3}\b"), "<host>"),
    (re.compile(r"\bi-0[0-9a-f]{8,}\b"), "<instance>"),
    (re.compile(r"https?://[^\s\"']*anyscale[^\s\"']*"), "<console url>"),
    (re.compile(r"\barn:aws:[^\s\"']+"), "<arn>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>"),
    (re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"), "<private ip>"),
    (re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"), "<private ip>"),
    (re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"), "<private ip>"),
]
# Anything matching these after scrubbing aborts the export. Private words (employer, internal names) come from
# ROBORL_PRIVATE_WORDS in .env, so they are never spelled out in this public file.
_PRIVATE = [w.strip() for w in (ENV.get("ROBORL_PRIVATE_WORDS") or "").split(",") if w.strip()]
_PRIVATE += [old for old, _ in LITERALS if old != str(Path.home())]
LEAK = re.compile("|".join([re.escape(w) for w in _PRIVATE] + [
    r"s3://(?!<bucket>)[a-z0-9]", r"(?:cld|org|prodjob)_(?=[a-z0-9]*\d)[a-z0-9]{10}", r"\bip-10-", r"arn:aws",
    r"AKIA[0-9A-Z]{16}", r"BEGIN [A-Z ]*PRIVATE KEY"]), re.I)


def scrub(text):
    for old, new in LITERALS:
        text = text.replace(old, new)
    for pat, new in PATTERNS:
        text = pat.sub(new, text)
    return text


def put_text(src_text, dest):
    text = scrub(src_text)
    m = LEAK.search(text)
    if m:
        sys.exit(f"refusing to write {dest}: '{m.group(0)}' survived scrubbing")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)


def put_file(src, dest):
    if src.suffix in (".png", ".jpg", ".gif"):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    else:
        put_text(src.read_text(), dest)


def aws(*args):
    cmd = ["aws", *args] + (["--profile", PROFILE] if PROFILE else [])
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def training_runs():
    """Final-checkpoint config + training metrics for every run under $ROBORL_S3/vla/runs/, and for RL rounds their
    data-mix record (rl_info.json) and advantages (advantages_round_<k>.json). Smoke tests (smoke*) are skipped."""
    rows = []
    runs = [ln.split()[-1].rstrip("/") for ln in aws("s3", "ls", f"{S3}/vla/runs/").splitlines() if ln.strip().endswith("/")]
    for run in runs:
        if run.startswith("smoke"):
            continue
        listing = aws("s3", "ls", f"{S3}/vla/runs/{run}/").splitlines()
        ckpts = sorted(ln.split()[-1].rstrip("/") for ln in listing if ln.strip().startswith("PRE ckpt_"))
        d = OUT / "training" / run
        for name in (ln.split()[-1] for ln in listing if not ln.strip().startswith("PRE ")):
            if name == "rl_info.json" or (name.startswith("advantages_round_") and name.endswith(".json")):
                put_text(aws("s3", "cp", "--quiet", f"{S3}/vla/runs/{run}/{name}", "-"), d / name)
        cfg = json.loads(aws("s3", "cp", "--quiet", f"{S3}/vla/runs/{run}/{ckpts[-1]}/config.json", "-")) if ckpts else {}
        if cfg:
            put_text(json.dumps(cfg, indent=1), d / "config.json")
        metrics = aws("s3", "cp", "--quiet", f"{S3}/vla/runs/{run}/metrics.jsonl", "-")
        put_text(metrics, d / "metrics.jsonl")
        vals = [json.loads(ln) for ln in metrics.splitlines() if ln.strip()]
        vl = [v["val_loss"] for v in vals if v.get("val_loss") is not None]
        args = cfg.get("args") or {}
        if isinstance(args, str):
            args = {}
        rows.append(dict(run=run, samples=cfg.get("samples"), checkpoints=len(ckpts), batch=args.get("batch"),
                         lr=args.get("lr"), final_val_loss=vl[-1] if vl else None, min_val_loss=min(vl) if vl else None))
        print(f"training {run}: {len(ckpts)} checkpoints, {len(vals)} metric rows")
    return rows


def evals():
    rows = []
    for d in sorted((DATA / "vla_eval").iterdir()):
        if not d.is_dir() or d.name.startswith(("harness_check", "dsrl_")) or not (d / "summary.json").exists():
            continue
        for f in ("summary.json", "status.json", "episodes.jsonl"):
            if (d / f).exists():
                put_file(d / f, OUT / "eval" / d.name / f)
        s = json.loads((d / "summary.json").read_text())
        fam = s.get("per_family") or {}
        n = sum(c.get("episodes", 0) for c in (s.get("counts") or {}).values())
        succ = sum(v["success"] for v in fam.values()) / len(fam) if fam else None
        rows.append(dict(eval=d.name, tasks=len(fam), episodes=n, success=succ,
                         score=((s.get("score") or {}).get("overall") or {}).get("score")))
        print(f"eval {d.name}: {n} episodes")
    return rows


def roadmap_evals():
    """Per-episode records of the roadmap's cloud evaluations ($ROBORL_DATA/roadmap_eval/<run>/, from
    roadmap/jobs/i2_eval.sh) as results/eval/roadmap_<run>/: plan, summary, one line per episode, and the job's logs."""
    src = DATA / "roadmap_eval"
    names = ("summary.json", "status.json", "episodes.jsonl", "errors.jsonl", "plan.json", "config.json",
             "server_metadata.json", "job_status.json", "stages.txt")
    for d in sorted(src.iterdir()) if src.exists() else []:
        if not d.is_dir() or not (d / "summary.json").exists():
            continue
        for f in [*(d / n for n in names), *sorted((d / "logs").glob("*.log"))]:
            if f.exists():
                put_file(f, OUT / "eval" / f"roadmap_{d.name}" / f.relative_to(d))
        print(f"roadmap eval {d.name}: {json.loads((d / 'summary.json').read_text()).get('episodes')} episodes")


def dsrl():
    """Every text file of each DSRL (RL) run from $ROBORL_S3/vla/dsrl/<run>/, never ckpt/: config, learner (per-update
    critic/actor losses, entropy temperature, Q), eval rounds, episodes, curve, and logs/ (the learner server's log,
    the env workers' log, the job log). Files over 5 MB are gzipped after scrubbing."""
    import gzip
    runs = [ln.split()[-1].rstrip("/") for ln in aws("s3", "ls", f"{S3}/vla/dsrl/").splitlines() if ln.strip().endswith("/")]
    for run in runs:
        keys = [ln.split(None, 3)[3] for ln in aws("s3", "ls", "--recursive", f"{S3}/vla/dsrl/{run}/").splitlines()
                if len(ln.split(None, 3)) == 4]
        prefix = keys[0][:keys[0].index(f"/{run}/") + len(run) + 2] if keys else ""
        n = 0
        for key in keys:
            rel = key[len(prefix):]
            if rel.startswith("ckpt/") or rel.endswith((".pt", ".err")):
                continue
            dest = OUT / "dsrl" / run / rel
            uri = f"{S3}/vla/dsrl/{run}/{rel}"
            if rel.endswith(".png"):
                dest.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["aws", "s3", "cp", "--quiet", uri, str(dest)] + (["--profile", PROFILE] if PROFILE else []),
                               check=True)
            else:
                put_text(aws("s3", "cp", "--quiet", uri, "-"), dest)
                if dest.stat().st_size > 5_000_000:
                    with dest.open("rb") as f, gzip.open(str(dest) + ".gz", "wb", compresslevel=9) as g:
                        g.write(f.read())
                    dest.unlink()
            n += 1
        print(f"dsrl {run}: {n} files")


def levers():
    src = DATA / "reports" / "levers"
    for name in ("ledger.csv", "ledger_by_task.csv", "length_curve.csv", "length_12M_by_task.csv", "testtime.csv",
                 "testtime_by_task.csv", "dsrl_v1v2.csv"):
        if (src / name).exists():
            put_file(src / name, OUT / "levers" / name)


def logs():
    """Text logs: stdout of every training/eval job (named <date>_<job name>, not by job id) and the L0 eval logs.
    Smoke jobs (node/storage checks) are infrastructure, not experiments, and are left out."""
    ledger = DATA / "anyscale_ledger.csv"
    seen = {}
    if ledger.exists():
        for row in csv.DictReader(ledger.open()):
            name, jid = row["name"], row["job_id"]
            src = DATA / "anyscale_logs" / f"{name}_{jid}.log"
            if name == "smoke" or not src.exists() or src.stat().st_size == 0:
                continue
            stem = f"{row['utc'][:10]}_{name}"
            seen[stem] = seen.get(stem, 0) + 1
            put_file(src, OUT / "logs" / "jobs" / (stem + (f"_{seen[stem]}" if seen[stem] > 1 else "") + ".log"))
    l0 = [*sorted((REPO.parent / "logs").glob("l0_*.log")), *sorted((DATA / "l0").glob("*.log"))]
    for f in l0:
        put_file(f, OUT / "logs" / "l0" / f.name)
    for run in ("l0_eval", "l0_smoke"):
        for f in sorted((REPO.parent / "runs" / run).rglob("*")):
            if f.is_file() and f.suffix in (".json", ".jsonl", ".txt", ".log", ".csv"):
                put_file(f, OUT / "logs" / "l0" / run / f.relative_to(REPO.parent / "runs" / run))
    print(f"logs: {sum(seen.values())} job logs, {len(l0)} L0 logs")


def fmt(x, nd=3):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


# The intro of results/README.md (everything above the eval table). Module-level so the index can be refreshed alone.
INTRO = [
    "# Results: training, evaluation and RL records of the small VLAs",
    "",
    "Text records of every training run, eval sweep and RL run of our small VLAs, trained by behaviour cloning (BC) on "
    "the RoboEval demos: **nano** (frozen SmolVLM2-256M + a 99.3M flow-matching action expert; runs `nano_*`), "
    "**micro16** (SmolVLM2-500M cut to its first 16 layers + a 148M expert of nano's design; runs `micro16_*`) and "
    "micro16 with **SmolVLA's action expert**, pretrained or from scratch (runs `smolvla_pt_*` / `smolvla_sc_*`). "
    "Checkpoints, rollout videos and stores are not here.",
    "Regenerate with `reports/results/export.py`; infra names are replaced by placeholders such as `<bucket>`.",
    "",
    "## Write-ups",
    "",
    "Exported from the lab notebook, with their figures in `reports/fig/`:",
    "",
    "- [Small-VLA pilot](reports/small-vla-pilot.md), [nano VLA end to end](reports/nano-vla-end-to-end.md), "
    "[nano lever study](reports/nano-lever-study.md), [learning-rate schedules](reports/learning-rate-schedules.md), "
    "[nano experiment lessons](reports/nano-experiment-lessons.md), [follow-ups E1–E5](reports/nano-followups-e1-e5.md);",
    "- the research roadmap: [do-first round](reports/roadmap-do-first.md), "
    "[E1.1/E1.2 noise share and reach of moves](reports/roadmap-vocab.md), "
    "[reach vs RL per task](reports/roadmap-tasks-rl.md), [why RL differs by task](reports/roadmap-tasks-why.md), "
    "[next size: micro16 vs nano, before and after RL](reports/roadmap-next-size.md), "
    "[pretrained action expert (option B)](reports/roadmap-option-b.md), "
    "[winning recipe vs ours: missing steps](reports/roboeval-gap.md), "
    "[the winner's recipe at small scale: scripted demos and advantage-conditioned RL](reports/roadmap-winner-small.md).",
    "",
    "## What is here",
    "",
    "- `training/<run>/`: final-checkpoint `config.json` (training args, model shape, data split) and `metrics.jsonl` "
    "(held-out flow loss, position/rotation error, gripper accuracy, logged during training). "
    "`smolvla_pt_6M_cos_scripted` adds the winner's scripted demos to BC; `smolvla_pt_6M_rl_r<k>` are "
    "advantage-conditioned RL rounds, with `rl_info.json` (data mix, label share) and `advantages_round_<k>.json` "
    "(value-model folds, per-task advantage settings) (`reports/roadmap-winner-small.md`).",
    "- `eval/<eval>/`: `summary.json` (per-task success and challenge score), `episodes.jsonl` (one line per episode), "
    "`status.json`. `*_eval40` sweeps are the 320 test scenes (8 tasks x 40 seeds) used since the lever study; "
    "`nano_bc1_1M` / `nano_bc1_3M` are the pilot's 160 scenes. `*_fresh_eval40` are 320 fresh scenes (the next 40 seeds of each task; `_t03`: noise temperature 0.3); "
    "`smolvla_pt_6M_rl_r<k>_cfg<w>_eval40` evaluate RL round k at guidance w (25 = 2.5); "
    "`smolvla_pt_6M_rl_r<k>_collect80` are the RL rounds' own rollouts on 640 training scenes.",
    "- `eval/roadmap_b12_<model>/`: the roadmap's do-first round (BC, zero noise and RL controllers, including "
    "swapped ones, on 120 LiftTray scenes per model; `plan.json` lists every episode). Write-up: "
    "`reports/roadmap-do-first.md`; analysis code and tables: `../roadmap/`.",
    "- `dsrl/<run>/`: the RL training runs. DSRL = RL over the flow's starting noise (SAC-style actor/critic on the "
    "frozen BC policy). `learner.jsonl` (every 500 updates: critic/actor loss, entropy temperature, Q vs target, "
    "transitions), `evals.jsonl` (evaluation rounds per arm with 95% intervals), `episodes.jsonl`, `curve.png`, "
    "`config.json`, and `logs/`: `server.log` (the learner's log), `client.log[.gz]` (env workers), `dsrl_job.log`. "
    "The first runs (`dsrl_lifttray*`) failed to beat the base policy (`reports/nano-lever-study.md`); `dsrl4_*` and "
    "`dsrl4t_<task>_<BC model>` are the per-task runs of the fourth configuration, on nano, and on micro16 when the "
    "name has `_m16_` (`reports/roadmap-tasks-rl.md`, `reports/roadmap-next-size.md`).",
    "- `levers/`: the lever study's computed tables (paired changes with intervals, length curve, test-time settings).",
    "- `reports/`: the write-ups above.",
    "- `logs/jobs/`: stdout of each training / eval / RL job, `<date>_<job name>.log` (training steps with loss, lr, "
    "throughput; eval progress and per-task tables). Jobs that never got a machine have no log. "
    "`logs/l0/`: evaluating the released 1st-place checkpoint (L0).",
    "",
]


def readme(train_rows, eval_rows):
    lines = INTRO + [
        "## Eval sweeps",
        "",
        "Success = mean over tasks of the episode success rate; score = the challenge's combined score (outcome, safety, "
        "efficiency, coordination).",
        "",
        "| eval | tasks | episodes | success | score |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in eval_rows:
        succ = "" if r["success"] is None else "%.1f%%" % (100 * r["success"])
        lines.append(f"| `{r['eval']}` | {r['tasks']} | {r['episodes']} | {succ} | {fmt(r['score'])} |")
    lines += ["", "## Training runs", "", "| run | samples | checkpoints | batch | lr | min held-out loss | final held-out loss |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in train_rows:
        samples = r["samples"]
        s = f"{samples / 1e6:g}M" if isinstance(samples, (int, float)) else fmt(samples)
        lines.append(f"| `{r['run']}` | {s} | {r['checkpoints']} | {fmt(r['batch'])} | {fmt(r['lr'], 6)} | "
                     f"{fmt(r['min_val_loss'])} | {fmt(r['final_val_loss'])} |")
    put_text("\n".join(lines) + "\n", OUT / "README.md")


def main():
    if not S3.startswith("s3://"):
        sys.exit("ROBORL_S3 is not set (see .env.example)")
    for sub in ("training", "eval", "dsrl", "levers", "logs"):
        shutil.rmtree(OUT / sub, ignore_errors=True)
    train_rows = training_runs()
    eval_rows = evals()
    roadmap_evals()
    dsrl()
    levers()
    logs()
    readme(train_rows, eval_rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
