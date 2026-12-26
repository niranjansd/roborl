"""Export the roadmap's results to the repo (system python3 -I, from the roborl folder).

    python3 -I roadmap/export_results.py [tables] [report] [vocab] [tasks_rl] [tasks_why] [next_size] [winner_small]  (default: all)

- results/reports/roadmap-do-first.md: the lab-notebook tab "RoboRL roadmap · do-first results", with figure links
  rewritten to fig/roadmap/<name>.png (the figures are copied there), the file list pointed at this repo, and the
  open "remaining steps" table left out;
- roadmap/results/{b12,i1,jac,i2}/: the analysis tables and notes behind the report (text only: sampled chunks (.npz)
  and RL-controller weights (.pt) stay local);
- vocab (E1.1/E1.2): roadmap/results/vocab/ and results/reports/roadmap-vocab.md with fig/roadmap/vocab/;
- tasks_rl (RL from the five BC models per task vs reach): roadmap/results/tasks_rl/ and
  results/reports/roadmap-tasks-rl.md with fig/roadmap/tasks_rl/;
- tasks_why (why RL reaches different heights on different tasks): roadmap/tasks_why/export.py;
- next_size (micro16 vs nano, and option B: pretrained vs scratch action expert): roadmap/next_size/export.py;
- winner_small (the winning recipe's steps at small scale, and the gap analysis behind them):
  roadmap/winner_small/export.py.

The per-episode records of the three cloud jobs are exported by reports/results/export.py (results/eval/roadmap_b12_*).
All text goes through that file's scrubber, which aborts if an infra name survives.
"""
import re
import shutil
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "reports" / "results"))
import export as X  # noqa: E402  (scrub, put_text, put_file, DATA)

SRC = X.DATA / "reports" / "roadmap"
REPORT = REPO / "results" / "reports" / "roadmap-do-first.md"
FIGDIR = REPO / "results" / "reports" / "fig" / "roadmap"
TABLES = REPO / "roadmap" / "results"
LINK = re.compile(r"/api/file\?path=([^)\s\"]+)")

FILES = """## Files

- **Code:** `roadmap/` in this repo:
  - `i2_eval.py`, `jobs/i2_eval.sh`, `plans/`: the 120-scene evaluator, its cloud job and the episode lists;
  - `b12/analyze_b12.py`: H3 test B, H5, H6 and the other findings;
  - `i1/`: H1 and H2;
  - `jac/`: H3 test A and H4;
  - `report/overview.py`: the overview figure.
- **Tables:** `roadmap/results/` (`b12/`, `i1/`, `jac/`, and `i2/` for the evaluator's notes).
- **Raw tries:** `results/eval/roadmap_b12_{2M,6M,12M}/` (one line per episode, plus the plan of every episode) and
  the job logs in `results/logs/jobs/`.
"""

# (source folder, destination folder, files or globs); text only
TABLE_SETS = [
    ("b1", "b12", ["*.csv", "summary.json"]),
    ("i1", "i1", ["*.csv", "RESULTS.md", "coverage/*.json", "coverage_self/*.json", "modes/*.json"]),
    ("jac", "jac", ["*.csv", "RESULTS.md", "vp_outcomes_raw.json"]),
    ("i2", "i2", ["RESULTS.md"]),
]


def tables():
    for _, dest, _ in TABLE_SETS:  # only the folders written here (vocab() owns roadmap/results/vocab)
        shutil.rmtree(TABLES / dest, ignore_errors=True)
    n = 0
    for src, dest, globs in TABLE_SETS:
        for g in globs:
            for f in sorted((SRC / src).glob(g)):
                text = f.read_text().replace(" (private, git-excluded)", "").replace(" (private)", "")
                X.put_text(text, TABLES / dest / f.relative_to(SRC / src))
                n += 1
    print(f"tables: {n} files in {TABLES}")


def report():
    text = (SRC / "do_first_report.md").read_text()
    a, b = text.index("## Remaining steps, for discussion"), text.index("## Files")
    text = text[:a] + FILES
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for f in FIGDIR.glob("*.png"):  # only this report's figures (vocab() owns fig/roadmap/vocab/)
        f.unlink()

    def sub(m):
        p = Path(m.group(1))
        X.put_file(p, FIGDIR / p.name)
        return f"fig/roadmap/{p.name}"

    text = LINK.sub(sub, text)
    head = (f'<!-- Exported from the lab notebook tab "RoboRL roadmap · do-first results" ({date.today()}). Figures are '
            "in fig/roadmap/; the per-episode records in ../eval/roadmap_b12_*/; the analysis code and tables in "
            "../../roadmap/. -->\n\n")
    X.put_text(head + text, REPORT)
    assert b > a
    print(f"wrote {REPORT} and {len(list(FIGDIR.glob('*.png')))} figures in {FIGDIR}")


VOCAB_FILES = """## Files

- **Code:** `roadmap/vocab/` in this repo:
  - `grid.py`: the 53 moves;
  - `bundle.py`: the 48 states;
  - `probe.py`: sampling and noise search;
  - `job.sh`: the cloud job;
  - `analyze.py`: tables and figures.
- **Tables:** `roadmap/results/vocab/`:
  - `vocab_e11.csv`, `vocab_e12.csv`, `vocab_joint.csv`;
  - `vocab_change.csv`, the four-way table with intervals;
  - `vocab_vs_outcomes.csv`;
  - `conv_steps.csv`, the 150-step check.
- **Raw probe outputs** (sampled moves and searched noises, .npz) stay local.
"""


def vocab():
    """E1.1/E1.2 (roadmap/vocab): tables to roadmap/results/vocab/, the report to results/reports/roadmap-vocab.md with
    its figures in fig/roadmap/vocab/. Leaves the do-first export alone."""
    src, dest = SRC / "vocab", TABLES / "vocab"
    shutil.rmtree(dest, ignore_errors=True)
    files = sorted((src / "analysis").glob("*.csv")) + [src / "analysis" / "summary.json"]
    for f in files:
        X.put_text(f.read_text(), dest / f.name)
    text = (src / "vocab_report.md").read_text()
    text = text[:text.index("## Files")] + VOCAB_FILES
    text = text.replace("**The question (yours):**", "**The question:**")
    figdir = FIGDIR / "vocab"
    shutil.rmtree(figdir, ignore_errors=True)
    figdir.mkdir(parents=True)

    def sub(m):
        p = Path(m.group(1))
        X.put_file(p, figdir / p.name)
        return f"fig/roadmap/vocab/{p.name}"

    text = LINK.sub(sub, text)
    head = (f'<!-- Exported from the lab notebook tab "E1.1/E1.2: noise share and reach of moves" ({date.today()}). '
            "Figures are in fig/roadmap/vocab/; the code in ../../roadmap/vocab/, the tables in "
            "../../roadmap/results/vocab/. -->\n\n")
    out = REPO / "results" / "reports" / "roadmap-vocab.md"
    X.put_text(head + text, out)
    print(f"vocab: {len(files)} tables in {dest}; wrote {out} and {len(list(figdir.glob('*.png')))} figures")


TASKS_RL_FILES = """## Files

- **Code:** `roadmap/vocab/tasks_rl.py` in this repo (tables and figures). The RL runs used `vla/dsrl.py` through
  `anyscale/jobs/dsrl.sh`; the reach numbers come from `roadmap/vocab/probe.py` on all 6 demo states per task.
- **Tables:** `roadmap/results/tasks_rl/`:
  - `tasks_rl.csv`: one row per task x model (reach, BC and RL success with counts, tests after 1,000 attempts and at
    the end, attempts done, and `rl_max*`: the run's best test within its budget, which the figures plot);
  - `tasks_rl_summary.json`: the across-task fits.
- **RL runs:** `results/dsrl/dsrl4t_<task>_<model>/` (config, eval rounds, every episode, learner log, job logs); the
  LiftTray runs are `results/dsrl/dsrl4_*`, and the PackBox 2M and 6M repeats to 3,000 attempts are
  `results/dsrl/dsrl4t_pack_{2M,6M}_3k/`.
"""


def tasks_rl():
    """RL from the five BC models on each task vs per-task reach (roadmap/vocab/tasks_rl.py): tables to
    roadmap/results/tasks_rl/, the report to results/reports/roadmap-tasks-rl.md with figures in fig/roadmap/tasks_rl/.
    The method notes and predictions written before the results stay private."""
    src, dest = SRC / "vocab" / "tasks_rl", TABLES / "tasks_rl"
    shutil.rmtree(dest, ignore_errors=True)
    files = [src / "tasks_rl.csv", src / "tasks_rl_summary.json"]
    for f in files:
        X.put_text(f.read_text(), dest / f.name)
    text = (src / "tasks_rl_report.md").read_text()
    text = text[:text.index("## Method")] + text[text.index("## Method"):].replace(
        "roborl/roadmap/vocab/tasks_rl.py", "roadmap/vocab/tasks_rl.py")
    text = text.replace("**The question (yours):**", "**The question:**") + "\n" + TASKS_RL_FILES
    figdir = FIGDIR / "tasks_rl"
    shutil.rmtree(figdir, ignore_errors=True)
    figdir.mkdir(parents=True)

    def sub(m):
        p = Path(m.group(1))
        X.put_file(p, figdir / p.name)
        return f"fig/roadmap/tasks_rl/{p.name}"

    text = LINK.sub(sub, text)
    head = (f'<!-- Exported from the lab notebook tab "Reach vs RL per task" ({date.today()}). Figures are in '
            "fig/roadmap/tasks_rl/; the code in ../../roadmap/vocab/tasks_rl.py, the tables in "
            "../../roadmap/results/tasks_rl/, the RL runs in ../dsrl/dsrl4t_*/. -->\n\n")
    out = REPO / "results" / "reports" / "roadmap-tasks-rl.md"
    X.put_text(head + text, out)
    print(f"tasks_rl: {len(files)} tables in {dest}; wrote {out} and {len(list(figdir.glob('*.png')))} figures")


def _topic(folder):
    """A topic that keeps its own exporter in roadmap/<folder>/export.py (loaded by path: the name `export` is taken
    by reports/results/export.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"{folder}_export", REPO / "roadmap" / folder / "export.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run


PARTS = {"tables": tables, "report": report, "vocab": vocab, "tasks_rl": tasks_rl,
         "tasks_why": lambda: _topic("tasks_why")(), "next_size": lambda: _topic("next_size")(),
         "winner_small": lambda: _topic("winner_small")()}

if __name__ == "__main__":
    for part in sys.argv[1:] or list(PARTS):  # e.g. `vocab` alone re-exports only E1.1/E1.2
        PARTS[part]()
