# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Write results/routed.json from a small subset transpiled on Qiskit's heavy-hex map.

The published tables stay all-to-all. This run is every 4-bit compute-use-uncompute program and a few
small MQT Bench circuits. python -m scripts.measure_routed
"""

import json
import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit.transpiler import CouplingMap

ROOT = Path(__file__).resolve().parent.parent
# Allow direct invocation (`python scripts/measure_routed.py`) as well as `python -m scripts.measure_routed`.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from presynth.run import routed_counts  # noqa: E402
from presynth.workloads import Case, lowered, to_logical  # noqa: E402

BASIS = ["cz", "rz", "sx", "x"]
SEED = 2026
MQT_SEED = 10
DISTANCE = 3
BITS = 4
STATEMENTS = 3
# Asked of MQT Bench at the algorithm level. The tiny row is the one the test transpiles again.
MQT = (("bv", 3), ("ghz", 3), ("hrs_cumulative_multiplier", 5), ("qft", 4), ("randomcircuit", 4))
TINY = {"suite": "mqt", "name": "randomcircuit", "qubits": 4}


def _write(path: Path, document: dict[str, Any]) -> None:
    # LF on every system, so that a run on Windows and one on Linux write the same bytes.
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n")


def _mqt(name: str, qubits: int) -> Case:
    circuit = to_logical(get_benchmark(name, BenchmarkLevel.ALG, qubits, seed=MQT_SEED))
    if circuit.num_qubits != qubits:
        raise SystemExit(f"{name} at {qubits} qubits came out as {circuit.num_qubits}")
    return Case("mqt", name, circuit)


def _row(case: Case, coupling_map: CouplingMap) -> dict[str, Any]:
    return {
        "suite": case.suite,
        "name": case.name,
        "qubits": case.circuit.num_qubits,
        "pipelines": routed_counts(case.circuit, coupling_map, BASIS, SEED),
    }


def main() -> None:
    coupling_map = CouplingMap.from_heavy_hex(DISTANCE)
    cases = [*lowered([BITS], STATEMENTS), *(_mqt(name, qubits) for name, qubits in MQT)]
    rows = [_row(case, coupling_map) for case in cases]
    tiny_present = any(
        row["suite"] == TINY["suite"] and row["name"] == TINY["name"] and row["qubits"] == TINY["qubits"]
        for row in rows
    )
    if not tiny_present:
        raise SystemExit("the tiny circuit is not in the subset")
    document = {
        "config": {
            "basis_gates": BASIS,
            "coupling_map": "heavy-hex",
            "heavy_hex_distance": DISTANCE,
            "physical_qubits": coupling_map.size(),
            "optimization_level": 3,
            "pipelines": ["level3", "pass+level3"],
            "transpiler_seed": SEED,
            "mqt_seed": MQT_SEED,
            "lowered_bits": BITS,
            "statements": STATEMENTS,
            "qiskit": version("qiskit"),
            "tiny": TINY,
            "counting": {
                "two_qubit": (
                    "two-qubit gates after the full pipeline; SWAP is not a basis gate, "
                    "so each routed SWAP is translated and included"
                ),
                "swap": "SwapGate count after routing, before that translation",
            },
        },
        "measured": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "cases": rows,
    }
    _write(ROOT / "results" / "routed.json", document)


if __name__ == "__main__":
    main()
