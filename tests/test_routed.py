# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The committed routed counts: the tiny circuit is transpiled again, checked for state, and matched to its row."""

import json
from pathlib import Path
from typing import Any

from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from presynth.run import ROUTED_PIPELINES, pipeline, routed_counts, same_from_zero
from presynth.workloads import to_logical

ROOT = Path(__file__).resolve().parent.parent


def test_the_tiny_routed_row_matches_a_fresh_run() -> None:
    document = json.loads((ROOT / "results" / "routed.json").read_text(encoding="utf-8"))
    config: dict[str, Any] = document["config"]
    tiny: dict[str, Any] = config["tiny"]
    assert tiny["suite"] == "mqt"
    row = next(
        case
        for case in document["cases"]
        if case["suite"] == tiny["suite"] and case["name"] == tiny["name"] and case["qubits"] == tiny["qubits"]
    )
    circuit = to_logical(get_benchmark(tiny["name"], BenchmarkLevel.ALG, tiny["qubits"], seed=config["mqt_seed"]))
    coupling_map = CouplingMap.from_heavy_hex(config["heavy_hex_distance"])
    fresh = routed_counts(circuit, coupling_map, config["basis_gates"], config["transpiler_seed"])
    assert fresh == row["pipelines"]
    for name in ROUTED_PIPELINES:
        compiled = pipeline(name, config["basis_gates"], config["transpiler_seed"], coupling_map).run(circuit)
        assert same_from_zero(circuit, compiled), f"{name} changed the routed output state"


def test_routed_state_check_catches_wrong_output_and_dirty_ancilla() -> None:
    logical = QuantumCircuit(2)
    logical.x(0)
    logical.cx(0, 1)
    coupling_map = CouplingMap([[0, 1], [1, 2], [1, 0], [2, 1]])
    compiled = pipeline("level3", ["cz", "rz", "sx", "x"], 2026, coupling_map).run(logical)
    assert compiled.layout is not None
    assert same_from_zero(logical, compiled)

    final_logical = compiled.layout.final_index_layout(filter_ancillas=True)
    extra_qubit = next(q for q in range(compiled.num_qubits) if q not in final_logical)

    dirty_ancilla = compiled.copy()
    dirty_ancilla.x(extra_qubit)
    assert not same_from_zero(logical, dirty_ancilla)

    wrong_logical = compiled.copy()
    wrong_logical.x(final_logical[0])
    assert not same_from_zero(logical, wrong_logical)
