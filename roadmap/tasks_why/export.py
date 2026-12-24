"""Export the lab-notebook tab "Why RL differs by task" to the repo (system python3 -I, from the roborl folder).

    python3 -I roadmap/tasks_why/export.py

- roadmap/results/tasks_why/<A|B|C|deadhorse|synth|toy>/: the analyses' text tables (*.csv, *.json, RESULTS.md and C's
  run_log.txt). Arrays (.npy) stay local. Figure links in the RESULTS.md files point at the exported figures.
- results/reports/roadmap-tasks-why.md: the tab, with figure links rewritten to fig/roadmap/tasks_why/<name>.png (all
  figures of the six analyses are copied there), the open plans and the questions put to the owner left out (report()
  says which), and a file list pointing at this repo.

The code is in this folder: copies of the analysis scripts, which read and write ~/data/learnrl/reports/roadmap/tasks_why.
The literature notes and the draft research program stay private. All text goes through reports/results/export.py's
scrubber, which aborts if an infra name survives. Rewrites only its own outputs (the two folders and the report).
"""
import re
import shutil
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "reports" / "results"))
import export as X  # noqa: E402  (scrub, put_text, put_file, DATA)

SRC = X.DATA / "reports" / "roadmap" / "tasks_why"
SUBS = ["A", "B", "C", "deadhorse", "synth", "toy"]
TABLE_GLOBS = ["*.csv", "*.json", "RESULTS.md", "run_log.txt"]
TABLES = REPO / "roadmap" / "results" / "tasks_why"
FIGDIR = REPO / "results" / "reports" / "fig" / "roadmap" / "tasks_why"
REPORT = REPO / "results" / "reports" / "roadmap-tasks-why.md"
LINK = re.compile(r"/api/file\?path=([^)\s\"]+)")
# "All in `<private folder>/A/`:" and "All files are in <private folder>/B/." at the end of the RESULTS.md files
_SRC_FORMS = [re.escape(str(SRC)), re.escape("~/" + str(SRC.relative_to(Path.home())))]
FILES_LINE = re.compile(r"All (?:files are )?in `?(?:" + "|".join(_SRC_FORMS) + r")/(\w+)/`?([:.])")

FILES = """## Files

- **Code:** `roadmap/tasks_why/` in this repo, one folder per analysis. The scripts read the RL runs, the per-task
  table and (C) the demo caches from `~/data/learnrl/`, and write their tables and figures to
  `~/data/learnrl/reports/roadmap/tasks_why/<folder>/`:
  - `A/`: per-scene coverage, BC pass@k against RL's best (`coverage.py`, `posthoc.py`, `figures.py`);
  - `B/`: where along each task's stages the attempts stop, under BC and after RL (`stages.py`, `figures.py`);
  - `C/`: the 52 task, demo and model metrics against the trends (`build_task_metrics.py`);
  - `deadhorse/`: signal against noise, and what doubling the RL attempts did (`signal_noise.py`, `budget.py`,
    `fig_deadhorse.py`);
  - `synth/`: the trend tests, test-retest reliability (printed only), the noise-budget multiplier and the headline
    figure (`trend_tests.py`, `reliability.py`, `budget_pressure.py`, `fig_capture.py`);
  - `toy/`: the steerable-margin toy (`toy.py`);
  - `export.py`: this export.
- **Tables:** `roadmap/results/tasks_why/<folder>/`: each analysis's CSV and JSON tables and its notes (`RESULTS.md`;
  `C/run_log.txt` is the metric screen's printout).
- **RL runs analysed:** the 40 runs of the report "Reach vs RL per task" ([roadmap-tasks-rl.md](roadmap-tasks-rl.md),
  table `roadmap/results/tasks_rl/tasks_rl.csv`): `results/dsrl/dsrl4t_<task>_<model>/` for 7 tasks and
  `results/dsrl/dsrl4_*/` for LiftTray. The PackBox 2M and 6M repeats to 3,000 attempts are
  `results/dsrl/dsrl4t_pack_{2M,6M}_3k/`.
"""


def rep(text, old, new):
    assert text.count(old) == 1, f"expected once: {old!r}"
    return text.replace(old, new)


def cut(text, start, end, new=""):
    """Replace everything from the anchor `start` up to (not including) the anchor `end` by `new`."""
    assert text.count(start) == 1 and text.count(end) == 1, f"expected once: {start!r} / {end!r}"
    a, b = text.index(start), text.index(end)
    assert a < b, (start, end)
    return text[:a] + new + text[b:]


def figures():
    """Every figure of the six analyses (top level of each folder; _v/ holds the notebook's hashed copies)."""
    figs = {p.name: p for sub in SUBS for p in sorted((SRC / sub).glob("*.png"))}
    assert len(figs) == sum(len(list((SRC / s).glob("*.png"))) for s in SUBS), "figure names collide"
    shutil.rmtree(FIGDIR, ignore_errors=True)
    for name, p in figs.items():
        X.put_file(p, FIGDIR / name)
    return figs


def link_sub(figs, prefix):
    def sub(m):
        p = Path(m.group(1))
        assert figs.get(p.name) == p, f"link to a figure outside tasks_why: {p}"
        return prefix + p.name
    return sub


def tables(figs):
    shutil.rmtree(TABLES, ignore_errors=True)
    n = 0
    for sub in SUBS:
        for g in TABLE_GLOBS:
            for f in sorted((SRC / sub).glob(g)):
                text = f.read_text()
                if f.name == "RESULTS.md":
                    up = "../../../../results/reports/fig/roadmap/tasks_why/"
                    text = LINK.sub(link_sub(figs, up), text)
                    # links by bare name to a figure next to the notes, e.g. (fig_task_metrics.png)
                    text = re.sub(r"\]\((fig_\w+\.png)\)", lambda m: f"]({up}{m.group(1)})"
                                  if m.group(1) in figs else m.group(0), text)
                    text, k = FILES_LINE.subn(
                        r"Code in `roadmap/tasks_why/\1/`, tables in `roadmap/results/tasks_why/\1/`, figures in "
                        r"`results/reports/fig/roadmap/tasks_why/` (paths from the repo root)\2", text)
                    assert k == 1, f"{f}: file-list line not found"
                X.put_text(text, TABLES / sub / f.name)
                n += 1
    return n


def report(figs):
    text = (SRC / "why_report.md").read_text()
    # The open follow-ups and the proposed metric (an unpublished idea) are dropped, so the title promises neither.
    text = rep(text, ", a candidate metric, and how to settle it (", " (")
    text = rep(text, "- **The candidate metric: in-box capture.**", "- **The toy's account: a steerable margin.**")
    text = rep(text, "  - The metric to measure is therefore **success when the best of K noises inside the box is "
                     "used** at each decision, with two cheaper proxies.\n", "")
    text = rep(text, "**Your questions:**", "**The questions:**")
    text = rep(text, "**Your question:**", "**The question:**")
    # Evening section: keep the verdict, drop the publishing decision put to the owner and the to-do list.
    text = cut(text, "On this evidence, the paper as framed in section 9", "\n\n**A bigger model?**",
               "On this evidence, the paper is a dead horse.")
    text = cut(text, "**What I would do, in order:**", "*Numbers: ")
    text = rep(text, "*Numbers: `tasks_why/deadhorse/` (signal_noise.py, budget.py, fig_deadhorse.py).*",
               "*Numbers: `roadmap/tasks_why/deadhorse/` (signal_noise.py, budget.py, fig_deadhorse.py); tables in "
               "`roadmap/results/tasks_why/deadhorse/`.*")
    # 14:45 update: drop the two remarks that re-plan the (unexported) program.
    text = cut(text, "The paper has to separate", "In the toy, a slower climb")
    text = rep(text, ", which strengthens the case for replicate seeds (P6a).", ".")
    # Answer in short: drop "How to settle it" (the costed program and a budget request).
    text = cut(text, "\n- **How to settle it.**", "\n\n![BC training buys coverage")
    # Notebook tabs are reports in this repo.
    text = rep(text, '(details in tab "Reach vs RL per task")',
               '(details in the report "Reach vs RL per task", [roadmap-tasks-rl.md](roadmap-tasks-rl.md))')
    text = rep(text, 'from the earlier tab "Reach vs RL per task"',
               'from the earlier report "Reach vs RL per task" ([roadmap-tasks-rl.md](roadmap-tasks-rl.md))')
    # Sections 7 (the proposed metric), 8 (the research program) and 9 (the paper plan), then "Decisions for you"
    # and the private file note.
    text = cut(text, "\n## 7. ", "\n## Caveats")
    a = text.index("\n## Decisions for you")
    assert text[a:].count("\n## ") == 1, "unexpected section after 'Decisions for you'"
    text = text[:a].rstrip("\n") + "\n\n" + FILES
    for gone in ("section 8", "section 9", "Phase I", "P4e", "P6", "left under the", "your OK", "LIT.md", "lit/",
                 "program_draft", "you want to publish", "nothing is committed", "C_K", "candidate metric",
                 "proposed metric", "metric to measure"):
        assert gone not in text, f"left in the report: {gone!r}"

    text = LINK.sub(link_sub(figs, "fig/roadmap/tasks_why/"), text)
    assert str(Path.home()) not in text and "~/data/learnrl/reports" not in text.split("## Files")[0]
    head = (f'<!-- Exported from the lab notebook tab "Why RL differs by task" ({date.today()}). Figures are in '
            "fig/roadmap/tasks_why/; the code in ../../roadmap/tasks_why/, the tables in "
            "../../roadmap/results/tasks_why/, the RL runs in ../dsrl/dsrl4t_*/ and ../dsrl/dsrl4_*/. -->\n\n")
    X.put_text(head + text, REPORT)


def run():
    figs = figures()
    n = tables(figs)
    report(figs)
    print(f"tasks_why: {n} tables in {TABLES}; wrote {REPORT} and {len(list(FIGDIR.glob('*.png')))} figures in "
          f"{FIGDIR}")


if __name__ == "__main__":
    run()
