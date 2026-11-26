"""Executes exercise_A.ipynb twice: as shipped (every check must report "not implemented", nothing may crash), and with
the TODO cells replaced by the reference solutions (every check must pass). Writes the solved copy, with its outputs,
to _solutions/exercise_A_solved.ipynb.

    ../.venv/bin/python verify.py
"""
import copy
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent


def run(nb):
    NotebookClient(nb, timeout=900, kernel_name="learnrl", resources={"metadata": {"path": str(HERE)}}).execute()
    return "\n".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
                     if o.get("output_type") == "stream")


nb = nbf.read(HERE / "exercise_A.ipynb", as_version=4)

stub_out = run(copy.deepcopy(nb))
n_fail = stub_out.count("✗")
ok_stub = n_fail == 0 and "0/" in stub_out and "Traceback" not in stub_out
print(f"stubs: {stub_out.count('·')} 'not implemented' lines, {n_fail} failures -> {'OK' if ok_stub else 'PROBLEM'}")

solved = copy.deepcopy(nb)
for c in solved.cells:
    if "todo" in c.metadata.get("tags", []):
        c.source = f"from _solutions.solution_A import {', '.join(c.metadata['solution_names'])}"
sol_out = run(solved)
ok_sol = "ALL CHECKS PASS" in sol_out
print(sol_out[sol_out.rfind("Final ·"):] if "Final ·" in sol_out else sol_out[-3000:])
nbf.write(solved, HERE / "_solutions" / "exercise_A_solved.ipynb")
sys.exit(0 if ok_stub and ok_sol else 1)
