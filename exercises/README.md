# learnrl exercises

Runnable notebooks that go with the "RL primer" tabs. Each one has `TODO` cells you fill in and check cells that
compare your code with the RoboEval repo, the official scorer, Monte Carlo estimates or known properties.

| Exercise | Week | Topic | Status |
|---|---|---|---|
| A · `A_reward_gae/exercise_A.ipynb` | 2 | score → reward → GAE advantage → token label | ready |
| B | 3 | a trained 2-D flow policy with the advantage token and CFG (PyTorch) | next |
| C | 5 | Thompson-sampling tuner (`param_search`) on a synthetic 4-parameter problem | later |

## Run

```bash
cd ~/code/learnrl/exercises
.venv/bin/jupyter lab            # then open A_reward_gae/exercise_A.ipynb, kernel "learnrl (exercises)"
```

The `learnrl (exercises)` kernel is this folder's `.venv` (Python 3.12: numpy, scipy, matplotlib, pytest). It reads
the repo at `~/code/learnrl/RoboEvalSolution` but never changes it.

Recreate the environment:

```bash
uv venv .venv --python 3.12 && VIRTUAL_ENV=.venv uv pip install numpy scipy matplotlib jupyterlab ipykernel pytest nbclient nbformat
.venv/bin/python -m ipykernel install --user --name learnrl --display-name "learnrl (exercises)"
```

## Files in each exercise

- `exercise_X.ipynb`: the notebook you work in.
- `helpers.py`: paths, data generators and plots (no need to edit).
- `checks.py`: the checks. It contains reference computations, so reading it first is like reading the answer key.
- `_solutions/`: the reference solution, and a solved copy of the notebook with outputs. Compare once your checks pass.
- `build_notebook.py`, `verify.py`: regenerate the notebook; check that it runs with stubs (nothing crashes) and with
  the solutions (every check passes).

## Exercise A, Part 8

Part 8 runs your pipeline on one episode recorded by the released policy. It needs a recorded run under
`~/code/learnrl/runs/*/stores`: the L0 step `l0_record` makes one.
