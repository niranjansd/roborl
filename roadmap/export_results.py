"""Export the roadmap's do-first round to the repo (system python3 -I, from the roborl folder).

    python3 -I roadmap/export_results.py

- results/reports/roadmap-do-first.md: the lab-notebook tab "RoboRL roadmap · do-first results", with figure links
  rewritten to fig/roadmap/<name>.png (the figures are copied there), the file list pointed at this repo, and the
  open "remaining steps" table left out;
- roadmap/results/{b12,i1,jac,i2}/: the analysis tables and notes behind the report (text only: sampled chunks (.npz)
  and RL-controller weights (.pt) stay local).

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
    shutil.rmtree(TABLES, ignore_errors=True)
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
    shutil.rmtree(FIGDIR, ignore_errors=True)
    FIGDIR.mkdir(parents=True)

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


if __name__ == "__main__":
    tables()
    report()
