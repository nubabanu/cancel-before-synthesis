# Working on this repository

How to set it up, run the checks and make a change. Why each tool and setting is there:
[DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12
pip install --require-hashes -r requirements.lock  # every version, with hashes
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit
pytest -q
coverage run -m pytest -q && coverage report         # with coverage, as in CI
mypy && vulture                                      # types, dead code
python scripts/make_tables.py --check                # the README matches results/
pre-commit run --all-files                           # every hook, as CI runs them
```

## Layout

- `presynth/`: `rules.py`, the gate families and when they commute or collapse; `cancel.py`, the pass;
  `workloads.py`, the MQT Bench loader and the compute-use-uncompute programs; `run.py`, the command line
  that compiles every case with every pipeline, checks it and writes `results/`.
- `configs/`: `full.json`, the published run, and `smoke.json`, the run in CI.
- `results/`: one file per suite, and `environment.json`.
- `scripts/make_tables.py`: writes the answer and the tables of the README.
- `tests/`: the rules against matrices, the pass on hand-written and random circuits, the programs, the
  facts the README states about Qiskit, and the committed results.

## Rules for every change

- Every number in the README comes from `results/` through `scripts/make_tables.py`; never type one by hand.
- Result files are written by the code. Never edit one by hand; run the code again.
- A change to the pass needs a test that fails without it.
- No dead code: no unused functions, arguments, settings or commented-out code.
- Comments say why, not what: no section banners, no emoji, no docstrings that repeat the signature.
- A new dependency, tool, limit or threshold gets a short entry in DECISIONS.md: why, and which
  alternative was rejected. After a change to `requirements*.txt`, rebuild the lock with the command at
  the top of `requirements.lock`, and run the benchmark again.
- A change to `.pre-commit-config.yaml` pins each hook to a commit SHA with its tag as a comment
  (`pre-commit autoupdate --freeze`).
- Commits are authored as `Zuhal Karadavut <94466074+zuhalsicim@users.noreply.github.com>`; a message says
  what changed and why, with no trailers.
