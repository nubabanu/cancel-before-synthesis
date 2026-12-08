# Decisions

Each entry: what was chosen, why, and what was rejected.

## The pass

### One pass, before synthesis, at the end of the `pre_init` stage of Qiskit's own pipeline

A multi-controlled gate is one node before synthesis and dozens after it, so a pair that undoes itself is
one comparison before and a search through many gates after. The stock `pre_init` stage only checks
for control flow; the pass is appended to it, so it runs before Qiskit changes any gate and everything
else is stock Qiskit; the comparison changes one thing. Rejected: a pass after synthesis, which is what levels 2 and 3 already do; a pipeline of my own,
which would compare two pipelines instead of one pass.

### Qiskit, not pytket or CUDA-Q

RHYME compiles to Qiskit and to CUDA-Q (docs.rhymeq.com). Qiskit gives a Python pass interface on its DAG
and a stock baseline at every optimisation level with the pass dropped into one slot. Rejected: pytket,
which would mean converting circuits between two stacks and comparing two decompositions of the same
multi-controlled gate; CUDA-Q, whose optimisation passes are C++ passes on its MLIR dialect, a different
kind of work from studying one rule.

### Exact rules for two families, not matrices

Flips (X with any controls, any control states) and phases (e^(i angle) on a bit pattern) cover what
compute-use-uncompute code is made of, and for them commutation and cancellation follow from the bits
alone: a check reads the controls once. A matrix check grows with 4^n for an n-qubit gate, which is why
`CommutativeInverseCancellation` stops at four qubits by default (`max_qubits=4`). Rejected: Qiskit's
commutation checker (capped the same way); matrices (exponential); more families, such as Clifford rules,
which no benchmark here needs.

### A gate the rules cannot place is not moved

`commute` returning False means "not shown", and the look-back stops there. A missing rule can only cost a
saving; it cannot make the output wrong. Rejected: a fallback to Qiskit's checker for small gates, a second
source of truth for the same question.

### Look back along the gate's own qubits, one sweep

Each gate looks back through earlier gates that share a qubit with it, latest first, in per-qubit lists
merged with `heapq.merge`; gates on other qubits cannot block it and cannot be its partner. When a pair
cancels, removed gates are dropped from the ends of those lists, where the next look-back starts, so a
long run of cancelling pairs costs time in proportion to its length. One sweep reaches the end state: a
blocker stays as long as the gate it stopped stays, because a partner that removed it would have to move
back past that gate, and a gate and its partner commute with the same gates. `test_one_sweep_is_enough`
runs the pass twice on random circuits. Rejected: walking back through every earlier gate, also those on
other qubits (what `CommutativeInverseCancellation` does); repeating sweeps until nothing changes, a loop
whose second sweep would never change anything.

### Merge phases on the same pattern; drop them at a multiple of 2 pi

All phases are diagonal, so they commute with each other, and two on the same pattern add exactly. The sum
is reduced with `math.remainder(angle, 2 pi)`; if it is within 1e-10 of zero, both gates go. 1e-10 is the
tolerance Qiskit uses to compare gate parameters (`_CUTOFF_PRECISION`). Rejected: only cancelling exact
inverses, which misses z after z or s after s after z; a merge rule for `rz`, `crz` and `rzz`, which are not
one phase on one pattern (rz gives its two basis states opposite phases), would need a rule of its own,
and Qiskit's single-qubit passes after synthesis merge `rz` anyway.

### Other gates: only the exact inverse, on the same qubits in the same order

Qiskit's own `inverse()` and gate equality decide; nothing else is compared. It is always right and costs
one comparison. Unbound parameters are fine here: rz(theta) and rz(-theta) cancel symbolically, but a
parameterised phase is not merged. A symbol is still diagonal (`rz`, `crz`, `rzz`, and a phase), so the
same flip on either side of it still cancels. `ControlledGate.is_parameterized` misses that angle: it
reads the wrapper, while the angle lives on the base gate, and `float` of a symbol raises. The check
reads the base gate.
A controlled gate whose argument count is not controls plus target
(Qiskit's deprecated `MCXVChain`, which carries ancillas) is treated as other, since its last argument is
not the target. Rejected: comparing matrices up to phase, which costs a matrix per pair and needs global
phase bookkeeping.

## The benchmark

### MQT Bench, every benchmark, at the algorithm level, 3 to 10 qubits

MQT Bench is a standard suite with a Python package, and its algorithm level keeps multi-controlled gates
whole; at the target-independent level the multi-controlled gates of most benchmarks are already split.
Every benchmark is tried; those left out are listed in the README with the reason. Ten qubits is where
the checks stay fast: a state vector check takes well under a second there, a full operator up to minutes
for the larger circuits. Rejected:
QASMBench, a collection of files to download rather than circuits generated by a pinned package; a
hand-picked subset.

### The same expanded circuit for every pipeline

Composite gates (MQT Bench's `Q`, `MAJ`, `Oracle`, ...) are expanded until each gate is a flip, a phase or a
standard Qiskit gate, and barriers and final measurements are removed. Every pipeline gets this circuit,
so level 1's own early cancellation sees the same gates the pass sees. Gates without a definition
(`permutation`) are left for Qiskit's synthesis plugins in every pipeline. Rejected: giving the pass the
expanded circuit and Qiskit the original, which would mix two inputs.

### Basis cz, rz, sx, x, all-to-all, one seed

This is IBM Heron's basis; IQM's two-qubit gate is cz as well. The two-qubit count is what the hardware
pays for. All-to-all connectivity keeps layout and routing heuristics out of the numbers, so a difference
comes from the pass. Transpiler seed 2026, MQT Bench seed 10 (its own default), state seed 2026, all in
`configs/full.json`. Rejected for these tables: a device coupling map, which would add the router's SWAP
counts to every number. A separate subset is in `results/routed.json`.

### Routed counts for a subset, on the heavy-hex map Qiskit ships

The limits used to say that routed counts were not measured. They are measured for every
compute-use-uncompute shape at 4 bits (the smallest width in the published run) and for a few MQT Bench
circuits that transpile in well under a second: `bv` and `ghz` at 3 qubits, `qft` and `randomcircuit` at 4,
and `hrs_cumulative_multiplier` at 5. The map is `CouplingMap.from_heavy_hex(3)`. In Qiskit 2.6.2 that
constructor is the heavy-hex graph the library ships, and its distance has to be an odd positive integer;
the qubit count it produces is written into the result file from `CouplingMap.size()`, not typed in. A
7-qubit map cannot hold the 4-bit programs, which are 8 qubits, and this Qiskit package has no 27-qubit
device graph. The same basis and transpiler seed as the published run are used, and the pass is still
appended to `pre_init` of level 3. `two_qubit` is the two-qubit count after the whole pipeline: SWAP is
not in the basis, so translation turns each routed SWAP into cz gates and that count includes them. `swap`
is the SWAP-gate count after routing and before that translation, from a second run of the same seeded
pipeline. One of those circuits, `randomcircuit` at 4 qubits, is transpiled again in `tests/test_routed.py`
and matched to its committed row. Rejected: routing the whole published run, which would fold the router
into every table and, on a map larger than the circuit, would also let synthesis use idle qubits as clean
ancillas; rejected: leaving SWAP in the basis so that it counted as one gate, which would no longer be the
two-qubit cost the other results report.

### Qiskit's `CommutativeInverseCancellation` as a fifth pipeline

It is the closest pass Qiskit has: cancellation of inverse pairs across commuting gates, not in any level.
Running it in the same slot shows what this pass adds on top of what Qiskit already offers. Rejected: comparing with levels 1 to 3
only, which would credit the pass for an idea Qiskit already ships.

### Compute-use-uncompute programs as a model of the paper

Varga et al. (2024), Section 3, describe how `if` on a quantum value is lowered: condition into an ancilla,
body controlled by it, ancilla uncomputed. The programs follow that and nothing else. The oracles come from
Qiskit's `BitFlipOracleGate` (its own ESOP synthesis), not from code here; the predicates are the ones in
RHYME's tutorials 8 and 9. `u` starts with a Hadamard on every qubit (`quint.all`), so the check from
|0...0> runs every input value at once. The one ancilla is reused after each uncompute, the smallest
qubit count. Three statements, because 6 bits of `u`, the ancilla and one output bit per statement make the
ten qubits the checks allow. The `alternating` shape is there to show where the pass finds nothing.
Rejected: random programs, whose results would depend on the knobs of the generator.

## The checks

### The pass: random states, global phase included; full operators in the tests

The pass promises an exact operator, so its output is compared on two random states without ignoring
global phase. Two different operators give the same output on a random state with probability zero, and
the operator itself takes minutes at ten qubits. The tests compare full operators on thousands of random
circuits of four and five qubits (Hypothesis) and on every hand-written case. Rejected: operators for every
benchmark circuit, minutes each for the larger ones.

### Compiled circuits: from |0...0>, up to global phase

Qiskit compiles for circuits that start in |0...0> (`qubits_initially_zero=True`): its synthesis borrows
qubits that no gate has touched yet as clean ancillas. Checked on random states, compiled programs differ
from their input, as the first run of this benchmark showed, and still do what they are for. A global phase
cannot be measured. Rejected: switching `qubits_initially_zero` off, which would measure a pipeline nobody
runs.

### Hypothesis for the property tests

It draws gates from every family on random qubits, and when a test fails it shrinks the circuit to a
small one that still fails. Rejected: a hand-written random loop, which reports a large circuit and no seed.

### Facts about Qiskit are tests

What the README says about Qiskit 2.6.2 (stage order, level 1's list, the four-qubit limit) is checked in
`tests/test_stock_qiskit.py`, so a Qiskit update that changes it fails CI instead of leaving a wrong
sentence. Rejected: citing the source only.

### README written from the result files

`scripts/make_tables.py` writes the answer and the tables between markers in the README, and CI runs it
with `--check`. Where the answer gives a reason ("no gate acts on more than 4 qubits", "Qiskit's own pass
finds the same"), the script stops if the results no longer show it. Rejected: typing numbers by hand.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally
before each commit and in CI (job `pre-commit`), so a check cannot pass in one place and fail in the other.
Hooks: basic file checks, ruff (lint and format), typos (report only; the German summary is let through in
`pyproject.toml`), actionlint, zizmor (workflow security), gitleaks (before each commit, and over the whole
history in CI). Rejected: a Makefile, which runs only when someone remembers it; pre-commit.ci, which needs
a GitHub App with write access.

### ruff with the full rule set, mypy --strict, vulture, import-linter

ruff covers lint, import order, formatting, modern syntax, complexity (at most 10 per function) and dead
commented-out code in one tool. mypy runs in strict mode across `presynth`, `scripts`, and `tests`
(`presynth/py.typed` marks the package as typed); Qiskit ships no type information, so its names
are `Any`, and the one `type: ignore[misc]` is for subclassing Qiskit's untyped `TransformationPass`.
vulture finds unused code at 80 % confidence. `import-linter` enforces the three-layer architecture
(`run -> cancel | workloads -> rules`) and mutual independence between `presynth.cancel` and
`presynth.workloads`. mypy, vulture, and `import-linter` need the installed packages, so they run in
the test job. Rejected: flake8, isort and black, three tools for what ruff does alone; pyright, a second
type checker with its own Node runtime.

### Coverage with a floor

`coverage run -m pytest` with branch coverage, the table in the run summary, `fail_under = 75` in
`pyproject.toml`: the measured value on 30 Nov 2026, rounded down to the multiple of 5 at least one point
below. The command line and the MQT Bench loader run in the smoke step instead. Rejected: Codecov, a
third-party app with a token.

### Pinned versions and a lock file with hashes

`requirements.txt` and `requirements-dev.txt` pin the packages the code and the checks use directly.
`requirements.lock`, compiled from them with `uv pip compile --universal --generate-hashes`, pins every
package down to the dependencies of the dependencies, for Linux and Windows, with hashes; CI and the
audit install from it with `--require-hashes`, so a changed or replaced file on PyPI stops the install.
It holds the versions of the published run, which `results/environment.json` lists as installed.
Rejected: pins of direct packages only, which let CI pick up new versions of rustworkx, scipy or mqt-core
without a change here; `uv.lock` with a uv project, which would make uv a requirement for running the
tests.

### pip-audit, Dependabot, CodeQL

pip-audit checks every installed package against the Python advisory database on pull requests, on pushes
to `main` and every Monday. Dependabot proposes one grouped update per ecosystem a week, for releases at
least seven days old; a bump of a pinned package is merged only together with a new run of the benchmark,
since it can change the numbers. CodeQL scans the Python code. Rejected: Dependabot alerts alone, which see
only the packages named in the requirement files.

### Actions and hooks pinned to commit SHAs, least privilege

A tag can be moved to other code; a commit SHA cannot. Every action in the workflows and every hook in
`.pre-commit-config.yaml` is pinned to a commit, with the tag as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, since no job pushes, and every job may only
read the repository; only CodeQL may also write its findings (`security-events: write`).

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file
GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README,
where nobody looks for them before a change.
