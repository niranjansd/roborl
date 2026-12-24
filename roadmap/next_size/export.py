"""Export the next-size test (micro16 vs nano) and option B (pretrained vs scratch action expert) to the repo.

    python3 -I roadmap/next_size/export.py          (system python3, from the roborl folder)

The working copies live outside git, in $ROBORL_DATA/reports/roadmap/next_size/ (scripts, tables, figures, reports).
This copies, through reports/results/export.py's scrubber (it aborts if an infra name survives):
- the scripts to roadmap/next_size/ (they read and write the data folder by absolute path, never the repo);
- the tables to roadmap/results/next_size/ (and .../pretrained/ once option B is scored);
- tab "Next size: micro16 five-checkpoint RL test" to results/reports/roadmap-next-size.md, and tab
  "Pretrained action expert (option B)" to results/reports/roadmap-option-b.md, with their figures in
  results/reports/fig/roadmap/next_size/ and .../option_b/.
The predictions written before the runs (preregistration*.md) stay private, as do the job id lists and submit logs.
"""
import re
import shutil
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "reports" / "results"))
import export as X  # noqa: E402  (scrub, put_text, put_file, DATA)

SRC = X.DATA / "reports" / "roadmap" / "next_size"
CODE = REPO / "roadmap" / "next_size"
TABLES = REPO / "roadmap" / "results" / "next_size"
REPORTS = REPO / "results" / "reports"
LINK = re.compile(r"/api/file\?path=([^)\s\"]+)")

SCRIPTS = ["compare.py", "analysis_full.py", "fig_report.py", "costs.py", "pretrained/score_B.py"]
JOB_SCRIPTS = ["submit_2a.sh", "submit_rl.sh", "submit_eval.sh", "submit_cool.sh", "submit_B.sh", "submit_B_eval.sh",
               "sync_m16.sh", "sync_B.sh", "due.sh", "all_ended.sh", "check_ckpt.sh", "check_started.sh"]
TABLE_FILES = ["compare.json", "compare_cells.csv", "analysis_full.json", "curves.csv", "costs.json",
               "pretrained/score_B.json"]

# lab-notebook tab names -> the exported write-up in results/reports/
TAB_FILES = {
    "Next size: micro16 five-checkpoint RL test": "roadmap-next-size.md",
    "Pretrained action expert (option B)": "roadmap-option-b.md",
    "Why RL differs by task": "roadmap-tasks-why.md",
    "Reach vs RL per task": "roadmap-tasks-rl.md",
    "Nano lever study": "nano-lever-study.md",
    "Nano experiment lessons": "nano-experiment-lessons.md",
    "Small-VLA pilot": "small-vla-pilot.md",
}

NEXT_SIZE_FILES = """- **Files:**
  - the scorer, `roadmap/next_size/compare.py`, which also reproduces the earlier write-ups' nano numbers exactly;
  - this write-up's extra analyses, `roadmap/next_size/analysis_full.py`;
  - the figures, `roadmap/next_size/fig_report.py`;
  - the job scripts, `roadmap/next_size/jobs/` (`submit_*.sh` submit the BC and RL jobs, `due.sh` decided what was
    due as checkpoints landed, `sync_*.sh` copy results back);
  - the tables, `roadmap/results/next_size/` (`compare_cells.csv`: one row per task × BC model × size;
    `curves.csv`: success against RL attempts; `compare.json`, `analysis_full.json`: the scored predictions and tests);
  - the raw records: BC training in `results/training/micro16_*/`, BC evaluations in `results/eval/micro16_*/`, RL
    runs in `results/dsrl/dsrl4t_*_m16_*/` (micro16) and `results/dsrl/dsrl4t_*/`, `results/dsrl/dsrl4_*/` (nano);
  - the predictions were written before any run and are kept private.
"""

OPTION_B_FILES = """
## Files

- **Code:** the SmolVLA expert port is `vla/smolvla.py` (`--expert smolvla --expert-init smolvla_base|scratch`);
  the scorer and figure, `roadmap/next_size/pretrained/score_B.py`; the jobs, `roadmap/next_size/jobs/submit_B.sh`
  and `submit_B_eval.sh`.
- **Records:** BC training in `results/training/smolvla_{pt,sc}_6M_cos/`, evaluations in
  `results/eval/smolvla_*_eval40/` once they land; the scored tables in `roadmap/results/next_size/pretrained/`.
"""


def link_tabs(text):
    """tab "Name" -> a link to the exported write-up; tabs not exported keep their names."""
    def sub(m):
        name = m.group(2)
        return f"[{name}]({TAB_FILES[name]})" if name in TAB_FILES else m.group(0)
    return re.sub(r'(tab) "([^"]+)"', sub, text)


def figures(text, figdir, rel):
    shutil.rmtree(figdir, ignore_errors=True)
    figdir.mkdir(parents=True)

    def sub(m):
        p = Path(m.group(1))
        X.put_file(p, figdir / p.name)
        return f"{rel}/{p.name}"
    return LINK.sub(sub, text)


def code():
    n = 0
    for f in SCRIPTS:
        X.put_text((SRC / f).read_text(), CODE / f)
        n += 1
    shutil.rmtree(CODE / "jobs", ignore_errors=True)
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


def cut(text, start, end):
    """Drop text from the line starting `start` up to (not including) the line starting `end`."""
    a = text.index(start)
    b = text.index(end, a)
    return text[:a] + text[b:]


def next_size():
    text = (SRC / "next_size_report.md").read_text()
    text = text.replace("The predictions were written privately on 20 Dec, before any micro16 run "
                        "(`next_size/preregistration.md`).",
                        "The predictions were written on 20 Dec, before any micro16 run (that file is kept private).")
    text = cut(text, "## Decisions for you", "---\n\n## Appendix A")
    a = text.index("- **Files (private)")
    b = text.index("## Appendix C")
    text = text[:a] + NEXT_SIZE_FILES + "\n" + text[b:]
    assert "preregistration" not in text and "/home/" not in text.replace("/api/file?path=/home/", ""), "private path left"
    text = link_tabs(figures(text, REPORTS / "fig" / "roadmap" / "next_size", "fig/roadmap/next_size"))
    head = (f'<!-- Exported from the lab notebook tab "Next size: micro16 five-checkpoint RL test" ({date.today()}). '
            "Figures are in fig/roadmap/next_size/; the code in ../../roadmap/next_size/, the tables in "
            "../../roadmap/results/next_size/, the RL runs in ../dsrl/dsrl4t_*/. -->\n\n")
    X.put_text(head + text, REPORTS / "roadmap-next-size.md")
    print(f"wrote {REPORTS / 'roadmap-next-size.md'}")


def option_b():
    text = (SRC / "pretrained" / "option_B_report.md").read_text()
    text = text.replace("The predictions file is `next_size/pretrained/preregistration_B.md` (private).",
                        "The predictions file itself is kept private; the table below gives each prediction in full.")
    assert "preregistration" not in text and "/home/" not in text.replace("/api/file?path=/home/", ""), "private path left"
    text = link_tabs(figures(text, REPORTS / "fig" / "roadmap" / "option_b", "fig/roadmap/option_b")) + OPTION_B_FILES
    head = (f'<!-- Exported from the lab notebook tab "Pretrained action expert (option B)" ({date.today()}). '
            "Figures are in fig/roadmap/option_b/; the code in ../../vla/smolvla.py and "
            "../../roadmap/next_size/pretrained/. -->\n\n")
    X.put_text(head + text, REPORTS / "roadmap-option-b.md")
    print(f"wrote {REPORTS / 'roadmap-option-b.md'}")


def run():
    code()
    tables()
    next_size()
    option_b()


if __name__ == "__main__":
    run()
