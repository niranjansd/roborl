"""Copy the follow-ups report into results/reports/ with its figures (system python3 -I, from the roborl folder).

    python3 -I reports/followups/export_report.py

reports/followups/followups.md links figures as /api/file?path=<abs path> (the lab notebook's file server); the
committed copy, results/reports/nano-followups-e1-e5.md, links fig/followups/<name>.png, and the figures are copied
there (results/**/*.png is committed).
"""
import re
import shutil
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "reports/followups/followups.md"
DEST = REPO / "results/reports/nano-followups-e1-e5.md"
FIGDIR = REPO / "results/reports/fig/followups"
LINK = re.compile(r"/api/file\?path=([^)\s\"]+)")


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    text = SRC.read_text()

    def sub(m):
        p = Path(m.group(1))
        shutil.copy2(p, FIGDIR / p.name)
        return f"fig/followups/{p.name}"

    out = LINK.sub(sub, text)
    head = (f'<!-- Exported from the lab notebook tab "Follow-ups E1–E5" (last edited {date.today()}). Figures are in '
            'fig/followups/; the records behind them are in ../eval, ../dsrl and ../training, and the analysis code and '
            'tables in ../../reports/followups/. -->\n\n')
    DEST.write_text(head + out)
    print(f"wrote {DEST} and {len(list(FIGDIR.glob('*.png')))} figures in {FIGDIR}")


if __name__ == "__main__":
    main()
