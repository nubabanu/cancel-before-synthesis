# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The committed routed counts: the tiny circuit is transpiled again and matched to its row."""

import json
from pathlib import Path
from typing import Any

from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit.transpiler import CouplingMap

from presynth.run import routed_counts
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
