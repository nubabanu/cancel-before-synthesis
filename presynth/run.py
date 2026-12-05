# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""Compile every case with every pipeline, check each output, write the result files.

python -m presynth.run --config configs/full.json --results results
"""

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import distributions, version
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import PermutationGate
from qiskit.quantum_info import Statevector, random_statevector
from qiskit.transpiler import PassManager, StagedPassManager
from qiskit.transpiler.passes import CommutativeInverseCancellation
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from presynth.cancel import CancelBeforeSynthesis
from presynth.rules import ANGLE_ATOL
from presynth.workloads import Case, lowered, mqt_bench

# Optimisation level, and the pass added to the end of Qiskit's pre_init stage, after its
# own control-flow check.
PIPELINES: dict[str, tuple[int, type[CancelBeforeSynthesis] | type[CommutativeInverseCancellation] | None]] = {
    "level1": (1, None),
    "level2": (2, None),
    "level3": (3, None),
    "qiskit-cic+level3": (3, CommutativeInverseCancellation),
    "pass+level3": (3, CancelBeforeSynthesis),
}


def pipeline(name: str, basis_gates: list[str], seed: int) -> StagedPassManager:
    level, first = PIPELINES[name]
    manager = generate_preset_pass_manager(optimization_level=level, basis_gates=basis_gates, seed_transpiler=seed)
    if first is not None:
        manager.pre_init.append(first())
    return manager


def counts(circuit: QuantumCircuit) -> dict[str, int]:
    return {"gates": circuit.size(), "widest": max((i.operation.num_qubits for i in circuit.data), default=0)}


def in_virtual_order(compiled: QuantumCircuit) -> QuantumCircuit:
    """`compiled` followed by the permutation that undoes the relabelling of its qubits.

    Level 2 and 3 remove swap gates by relabelling qubits (ElidePermutations) and record
    where each input qubit ends up in the final layout.
    """
    if compiled.layout is None:
        return compiled
    ordered = compiled.copy()
    ordered.append(PermutationGate(compiled.layout.final_index_layout()), ordered.qubits)
    return ordered


def same_operator(reference: QuantumCircuit, candidate: QuantumCircuit, states: list[Statevector]) -> bool:
    """Equal output on every one of `states`, global phase included.

    Random states stand in for the full operator, which takes up to minutes to build at ten
    qubits: two different operators give the same output on a random state with probability zero.
    """
    return all(
        np.allclose(s.evolve(reference).data, s.evolve(candidate).data, rtol=1e-12, atol=ANGLE_ATOL) for s in states
    )


def same_from_zero(logical: QuantumCircuit, compiled: QuantumCircuit) -> bool:
    """Equal output, up to global phase, from the all-zero state.

    That is what Qiskit promises: its synthesis borrows qubits no gate has touched yet as
    clean ancillas (qubits_initially_zero), so from another input the outputs may differ.
    """
    zero = Statevector.from_int(0, 2**logical.num_qubits)
    return bool(zero.evolve(logical).equiv(zero.evolve(in_virtual_order(compiled))))


def evaluate(case: Case, config: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    logical = case.circuit
    states = [random_statevector(2**logical.num_qubits, seed=rng) for _ in range(config["random_states"])]
    reduced = PassManager([CancelBeforeSynthesis()]).run(logical)
    row: dict[str, Any] = {
        "suite": case.suite,
        "name": case.name,
        "qubits": logical.num_qubits,
        "logical": counts(logical),
        "after_pass": counts(reduced),
        "pass_exact": same_operator(logical, reduced, states),
        "pipelines": {},
    }
    for name in config["pipelines"]:
        manager = pipeline(name, config["basis_gates"], config["transpiler_seed"])
        start = time.perf_counter()
        compiled = manager.run(logical)
        seconds = time.perf_counter() - start
        row["pipelines"][name] = {
            "two_qubit": compiled.num_nonlocal_gates(),
            "depth": compiled.depth(),
            # After translation to the basis every gate on more than one qubit is a cz.
            "two_qubit_depth": compiled.depth(lambda i: i.operation.num_qubits > 1),
            "seconds": round(seconds, 4),
            "equal_from_zero": same_from_zero(logical, compiled),
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.results.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["state_seed"])

    low, high = config["qubits"]
    mqt_cases, left_out = mqt_bench(range(low, high + 1), config["mqt_seed"])
    suites = {
        "mqt_bench": (mqt_cases, {"left_out": left_out}),
        "lowered": (list(lowered(config["lowered_bits"], config["statements"])), {}),
    }
    for suite, (cases, extra) in suites.items():
        rows = [evaluate(case, config, rng) for case in cases]
        _write(args.results / f"{suite}.json", {"config": config, **extra, "cases": rows})

    environment = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {name: version(name) for name in ("qiskit", "mqt.bench", "numpy")},
        "installed": sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()),
    }
    _write(args.results / "environment.json", environment)


def _write(path: Path, document: dict[str, Any]) -> None:
    # LF on every system, so that a run on Windows and one on Linux write the same bytes.
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
