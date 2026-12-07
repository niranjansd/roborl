"""Build the Nano Lessons Tutor page (python3 -I build.py <bank.json> <out_dir>).

Injects the question bank and fact sheet into template.html and copies the figures the bank names into
<out_dir>/fig/<id>.png, so the page and its figures can be published together as one artifact.
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path.home() / "data/learnrl/reports"
FIGS = {
    "scoreboard": DATA / "lessons/fig_lessons_scoreboard.png",
    "length_curve": DATA / "levers/fig_length_curve.png",
    "selection": DATA / "levers/fig_selection.png",
    "heldout_12M": DATA / "levers/fig_heldout_12M.png",
    "testtime": DATA / "levers/fig_testtime.png",
    "dsrl_critic": DATA / "levers/fig_dsrl_dsrl_lifttray1_critic.png",
    "dsrl_v1v2": DATA / "levers/fig_dsrl_v1v2.png",
}


def main(bank_path, out_dir):
    bank = json.loads(Path(bank_path).read_text())
    ids = {s["id"] for s in bank["subskills"]}
    assert len(ids) == 8, ids
    for q in bank["questions"]:
        assert q["subskill"] in ids, q["id"]
        assert q.get("figure") in (None, *FIGS), (q["id"], q.get("figure"))
    assert set(bank["figures"]) <= set(FIGS), set(bank["figures"]) - set(FIGS)
    assert set(bank.get("captions", {})) == set(bank["figures"]), "every figure needs an axes-only caption for the page"
    out = Path(out_dir)
    (out / "fig").mkdir(parents=True, exist_ok=True)
    for k in bank["figures"]:
        shutil.copyfile(FIGS[k], out / "fig" / f"{k}.png")
    blob = json.dumps(bank, ensure_ascii=False).replace("<", "\\u003c")
    html = (HERE / "template.html").read_text().replace("/*BANK*/", blob)
    (out / "tutor.html").write_text(html)
    print(f"wrote {out / 'tutor.html'} ({len(html) // 1024} KB), {len(bank['questions'])} questions, {len(bank['figures'])} figures")


if __name__ == "__main__":
    main(*sys.argv[1:3])
