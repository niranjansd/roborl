"""Export the winner's-recipe work (fresh-scene check, scripted demos in BC, advantage-conditioned RL rounds) and the
gap analysis that proposed it.

    python3 -I roadmap/export_results.py winner_small     (system python3, from the roborl folder)

The working copies live outside git, in $ROBORL_DATA/reports/roadmap/winner_small/ and .../roboeval/gap/. This copies,
through reports/results/export.py's scrubber (it aborts if an infra name survives):
- the scorers, sync and job scripts to roadmap/winner_small/ (they read and write the data folder by absolute path);
- the scored tables and the local check outputs to roadmap/results/winner_small/;
- tab "Winner's recipe at small scale" to results/reports/roadmap-winner-small.md and tab "Winning recipe vs ours:
  missing steps" to results/reports/roboeval-gap.md, with figures in results/reports/fig/roadmap/winner_small/.
The predictions written before the results (predictions.md, fresh/predictions.md), the build notes, the submit logs
and the job ids stay private. The code itself (vla/cache_stores.py, vla/rl_prep.py, vla/value.py, vla/advantages.py,
vla/train_rl.py, anyscale/jobs/scripted_gen.sh, anyscale/jobs/rl_round.sh) is already in the repo.
"""
import importlib.util
import re
import shutil
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "reports" / "results"))
import export as X  # noqa: E402  (scrub, put_text, put_file, DATA)

SRC = X.DATA / "reports" / "roadmap" / "winner_small"
GAP = X.DATA / "reports" / "roboeval" / "gap" / "missing_steps.md"
CODE = REPO / "roadmap" / "winner_small"
TABLES = REPO / "roadmap" / "results" / "winner_small"
REPORTS = REPO / "results" / "reports"
FIGS = REPORTS / "fig" / "roadmap" / "winner_small"

SCRIPTS = ["score_winner.py", "tables_md.py", "fig_token.py", "sync_winner.sh", "fresh/score_fresh.py", "fresh/sync_fresh.sh",
           "checks/check_conventions.py", "checks/gripper_start.py"]
JOB_SCRIPTS = ["submit_fresh.sh", "submit_scripted_gen.sh", "check_scripted_gen.sh", "submit_scripted_bc.sh",
               "submit_collect.sh", "submit_rl_round.sh", "submit_rl_eval.sh", "ended.sh", "any_ended.sh"]
TABLE_FILES = ["score_winner.json", "fresh/score_fresh.json", "checks/conventions_local.txt", "checks/token_size_r1.txt",
               "checks/train_extra_identity.txt", "checks/gripper_start.txt"]

# the next-size exporter's tab -> file map, plus this topic's two tabs
_spec = importlib.util.spec_from_file_location("next_size_export", REPO / "roadmap" / "next_size" / "export.py")
_ns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ns)
TAB_FILES = dict(_ns.TAB_FILES, **{"Winner's recipe at small scale": "roadmap-winner-small.md",
                                   "Winning recipe vs ours: missing steps": "roboeval-gap.md"})


def link_tabs(text):
    def sub(m):
        name = m.group(2)
        return f"[{name}]({TAB_FILES[name]})" if name in TAB_FILES else m.group(0)
    return re.sub(r'([Tt]ab) "([^"]+)"', sub, text)


def figures(text):
    def sub(m):
        p = Path(m.group(1))
        X.put_file(p, FIGS / p.name)
        return f"fig/roadmap/winner_small/{p.name}"
    return _ns.LINK.sub(sub, text)


def code():
    shutil.rmtree(CODE / "jobs", ignore_errors=True)
    n = 0
    for f in SCRIPTS:
        if (SRC / f).exists():
            X.put_text((SRC / f).read_text(), CODE / f)
            n += 1
    for f in JOB_SCRIPTS:
        if (SRC / "jobs" / f).exists():
            text = (SRC / "jobs" / f).read_text()
            if X.PROFILE:  # the AWS CLI profile name comes from .env, like the bucket
                text = text.replace(f"--profile {X.PROFILE}", '--profile "$ROBORL_AWS_PROFILE"')
            X.put_text(text, CODE / "jobs" / f)
            n += 1
    print(f"code: {n} files in {CODE}")


def tables():
    shutil.rmtree(TABLES, ignore_errors=True)
    n = 0
    for f in TABLE_FILES:
        if (SRC / f).exists():
            X.put_text((SRC / f).read_text(), TABLES / f)
            n += 1
    print(f"tables: {n} files in {TABLES}")


def check(text):
    left = text.replace("/api/file?path=/home/", "")
    assert "predictions.md" not in left and "preregistration" not in left and "/home/" not in left, "private path left"


def gap():
    text = GAP.read_text()
    if "## Decisions for you" in text:
        text = _ns.cut(text, "## Decisions for you", "## Notes")
    check(text)
    text = link_tabs(figures(text))
    head = (f'<!-- Exported from the lab notebook tab "Winning recipe vs ours: missing steps" ({date.today()}). The '
            "winning solution is RoboEvalSolution at commit 05b530d; the follow-up is roadmap-winner-small.md. -->\n\n")
    X.put_text(head + text, REPORTS / "roboeval-gap.md")
    print(f"wrote {REPORTS / 'roboeval-gap.md'}")


def report():
    src = SRC / "winner_report.md"
    if not src.exists():
        print(f"report: {src.name} not written yet, skipped")
        return
    text = src.read_text()
    check(text)
    text = link_tabs(figures(text))
    head = (f'<!-- Exported from the lab notebook tab "Winner\'s recipe at small scale" ({date.today()}). Figures are '
            "in fig/roadmap/winner_small/; the scorers and job scripts in ../../roadmap/winner_small/, the tables in "
            "../../roadmap/results/winner_small/. -->\n\n")
    X.put_text(head + text, REPORTS / "roadmap-winner-small.md")
    print(f"wrote {REPORTS / 'roadmap-winner-small.md'}")


def run():
    shutil.rmtree(FIGS, ignore_errors=True)
    FIGS.mkdir(parents=True)
    code()
    tables()
    gap()
    report()


if __name__ == "__main__":
    run()
