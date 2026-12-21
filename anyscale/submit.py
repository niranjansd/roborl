#!/usr/bin/env python3
"""Submit a roborl job to Anyscale with hard cost guards. Nothing is submitted without --submit.

    .venv/bin/python anyscale/submit.py smoke --pip mujoco,PyOpenGL,boto3 -- python anyscale/jobs/smoke.py
    .venv/bin/python anyscale/submit.py smoke --instance g6.xlarge --hours 0.5 --submit -- python anyscale/jobs/smoke.py
    .venv/bin/python anyscale/submit.py --ledger            # what has been submitted, and its worst-case total

The project budget is tens to a couple of hundred dollars in total, so every job:
- runs on one node (the head node runs the job; no autoscaling workers) with no retries;
- has a hard timeout (--hours);
- is priced at its worst case, (AWS + Anyscale $/h) x (hours + 0.1 h start-up). A job above ROBORL_MAX_JOB_USD
  (default 25), or one that takes the ledger's total past ROBORL_BUDGET_USD (default 200), is refused
  unless --approved "<who, when>" records the owner's OK;
- is appended to $ROBORL_DATA/anyscale_ledger.csv.

The ledger's total counts a finished job at its measured cost, (ended_at - created_at) x the same $/h, read once from
Anyscale and kept in $ROBORL_DATA/anyscale_measured.csv; a job still running (or never read) counts at its worst case.
created_at is before the node starts, so the measured cost is an upper bound on the bill too.

Company infrastructure names (the Anyscale cloud, the S3 prefix) come from .env, which is not committed; see
.env.example.
"""
import argparse
import csv
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "anyscale/ray:2.51.1-slim-py312-cu128"
# Anyscale job names start with this; the owner asked that they never say "robot" (2026-12-19)
JOB_PREFIX = "learnrl"
ANYSCALE_FEE = 0.25  # Anyscale's charge as a fraction of the AWS instance price
STARTUP_H = 0.1
# Public AWS on-demand prices, us-east-1, $/h. GPUs: g6 = 1x L4 24 GB, g5 = 1x A10G 24 GB, g6e = 1x L40S 48 GB.
AWS_RATES = {
    "m5.xlarge": 0.192, "m5.2xlarge": 0.384, "c5.4xlarge": 0.680, "m5.4xlarge": 0.768,
    "g6.xlarge": 0.805, "g5.xlarge": 1.006, "g5.2xlarge": 1.212, "g5.4xlarge": 1.624, "g6e.xlarge": 1.861,
}
EXCLUDES = [".git", ".venv", "exercises/.venv", "__pycache__", ".env", "*.pt", "*.ckpt", "*.npz"]
LEDGER_FIELDS = ["utc", "job_id", "name", "instance", "hours", "worst_usd", "approved", "commit", "entrypoint"]
MEASURED_FIELDS = ["job_id", "state", "created_utc", "ended_utc", "hours", "usd"]
ENDED = {"SUCCEEDED", "FAILED", "TERMINATED", "ERRORED", "BROKEN", "OUT_OF_RETRIES"}


def load_env() -> dict:
    env = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    env.update({k: v for k, v in os.environ.items() if k.startswith("ROBORL_")})
    return env


def ledger_path(env: dict) -> Path:
    return Path(env.get("ROBORL_DATA", Path.home() / "data/learnrl")).expanduser() / "anyscale_ledger.csv"


def ledger_rows(env: dict) -> list[dict]:
    path = ledger_path(env)
    return list(csv.DictReader(path.open())) if path.exists() else []


def measured_path(env: dict) -> Path:
    return ledger_path(env).with_name("anyscale_measured.csv")


def sdk_times(job_id: str) -> dict:
    """created_at and ended_at of an ended job from the Anyscale SDK; {} if it cannot be read.
    Same values the CLI printed before it dropped them (checked on two jobs to 0.0001 h)."""
    try:
        from anyscale.sdk.anyscale_client.sdk import AnyscaleSDK
        j = AnyscaleSDK().get_production_job(job_id).result
        return dict(created_at=str(j.created_at), ended_at=str(j.state.state_transitioned_at))
    except Exception:
        return {}


def settle(env: dict, rows: list[dict]) -> dict:
    """Measured cost of every ledger job that has ended: read from Anyscale once, then cached."""
    path = measured_path(env)
    done = {r["job_id"]: r for r in csv.DictReader(path.open())} if path.exists() else {}
    cli = Path(sys.executable).with_name("anyscale")
    new = []
    for r in rows:
        if r["job_id"] in done:
            continue
        out = subprocess.run([str(cli) if cli.exists() else "anyscale", "job", "status", "--id", r["job_id"], "-v"],
                             capture_output=True, text=True, timeout=120).stdout
        f = {}
        for line in out.splitlines():
            k, _, v = line.partition(":")
            if k in ("state", "created_at", "ended_at") and v.strip() and k not in f:
                f[k] = v.strip()
        if f.get("state") in ENDED and not (f.get("ended_at") and f.get("created_at")):
            f.update(sdk_times(r["job_id"]))  # newer CLIs print no times (seen 2026-12-20)
        if f.get("state") not in ENDED or not f.get("ended_at") or not f.get("created_at"):
            continue
        t0, t1 = (dt.datetime.fromisoformat(f[k]) for k in ("created_at", "ended_at"))
        hours = (t1 - t0).total_seconds() / 3600
        usd = hours * AWS_RATES[r["instance"]] * (1 + ANYSCALE_FEE)
        done[r["job_id"]] = m = dict(job_id=r["job_id"], state=f["state"], created_utc=f["created_at"],
                                     ended_utc=f["ended_at"], hours=f"{hours:.4f}", usd=f"{usd:.2f}")
        new.append(m)
    if new:
        first = not path.exists()
        with path.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MEASURED_FIELDS)
            if first:
                w.writeheader()
            w.writerows(new)
    return done


def commit() -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=ROOT, capture_output=True, text=True).stdout
    return (head or "nogit") + ("-dirty" if dirty.strip() else "")


def main() -> None:
    argv = sys.argv[1:]
    cmd = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?", help="short job name; the Anyscale job is learnrl-<name>-<commit>")
    p.add_argument("--instance", default="g6.xlarge", choices=sorted(AWS_RATES, key=AWS_RATES.get))
    p.add_argument("--hours", type=float, default=1.0, help="hard timeout")
    p.add_argument("--pip", default="", help="comma-separated pip packages installed before the entrypoint")
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE passed to the job (repeatable)")
    p.add_argument("--approved", default="", help="the owner's OK for a job over the per-job or total cap")
    p.add_argument("--submit", action="store_true", help="actually submit (default: dry run)")
    p.add_argument("--ledger", action="store_true", help="print the submission ledger and exit")
    a = p.parse_args(argv)
    env = load_env()

    rows = ledger_rows(env)
    measured = settle(env, rows)
    cost = {r["job_id"]: float(measured[r["job_id"]]["usd"]) if r["job_id"] in measured else float(r["worst_usd"])
            for r in rows}
    spent = sum(cost.values())
    worst_total = sum(float(r["worst_usd"]) for r in rows)
    if a.ledger:
        for r in rows:
            m = measured.get(r["job_id"])
            print(f'{r["utc"]}  {r["job_id"]:32s} {r["instance"]:11s} {float(r["hours"]):5.2f} h  '
                  f'worst ${float(r["worst_usd"]):7.2f}  '
                  + (f'measured ${float(m["usd"]):6.2f} ({m["state"].lower()})' if m else 'running (counted at worst)')
                  + f'  {r["name"]}')
        print(f"{len(rows)} jobs: ${spent:,.2f} counted (measured for {len(measured)} ended jobs, worst case for the "
              f"rest); worst case for all ${worst_total:,.2f}")
        return
    if not a.name or not cmd:
        p.error("need a job name and an entrypoint after --")

    cloud, s3 = env.get("ROBORL_ANYSCALE_CLOUD"), env.get("ROBORL_S3")
    if not cloud or not s3:
        sys.exit("set ROBORL_ANYSCALE_CLOUD and ROBORL_S3 in .env (see .env.example)")
    max_job, budget = float(env.get("ROBORL_MAX_JOB_USD", 25)), float(env.get("ROBORL_BUDGET_USD", 200))
    rate = AWS_RATES[a.instance] * (1 + ANYSCALE_FEE)
    worst = rate * (a.hours + STARTUP_H)
    sha = commit()
    entrypoint = " ".join(cmd)
    print(f"job        {JOB_PREFIX}-{a.name}-{sha[:8]}\ninstance   {a.instance} (${rate:.2f}/h incl. Anyscale)\n"
          f"timeout    {a.hours:g} h\nworst case ${worst:.2f}   (per-job cap ${max_job:g}; ledger so far "
          f"${spent:.2f} of ${budget:g})\nentrypoint {entrypoint}\npip        {a.pip or '-'}")
    over = [why for why, bad in [(f"over the ${max_job:g} per-job cap", worst > max_job),
                                 (f"past the ${budget:g} total budget", spent + worst > budget)] if bad]
    if over and not a.approved:
        sys.exit(f"REFUSED: {' and '.join(over)}. Ask the owner, then rerun with --approved '<who, when>'.")
    if not a.submit:
        print("DRY RUN: nothing submitted (add --submit)")
        return

    import anyscale
    from anyscale.compute_config.models import ComputeConfig, HeadNodeConfig
    from anyscale.job.models import JobConfig

    # ROBORL_ON_ANYSCALE lets GPU scripts tell a cloud node from the home PC, whose GPU is for smoke tests only
    env_vars = {"PYTHONUNBUFFERED": "1", "GIT_COMMIT": sha, "ROBORL_S3": s3, "ROBORL_ON_ANYSCALE": "1"}
    env_vars.update(dict(kv.split("=", 1) for kv in a.env))
    config = JobConfig(
        name=f"{JOB_PREFIX}-{a.name}-{sha[:8]}",
        image_uri=IMAGE,
        compute_config=ComputeConfig(cloud=cloud, head_node=HeadNodeConfig(instance_type=a.instance), worker_nodes=[]),
        working_dir=str(ROOT),
        excludes=EXCLUDES,
        requirements=[x for x in a.pip.split(",") if x] or None,
        entrypoint=entrypoint,
        env_vars=env_vars,
        timeout_s=int(a.hours * 3600),
        max_retries=0,
    )
    job_id = anyscale.job.submit(config=config)
    path = ledger_path(env)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), job_id=job_id,
                        name=a.name, instance=a.instance, hours=a.hours, worst_usd=f"{worst:.2f}",
                        approved=a.approved, commit=sha, entrypoint=entrypoint))
    print(f"submitted {job_id}\n  wait: anyscale job wait --id {job_id}\n  logs: anyscale job logs --id {job_id}")


if __name__ == "__main__":
    main()
