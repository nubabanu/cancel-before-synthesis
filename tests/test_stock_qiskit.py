# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""What the README says about Qiskit 2.6.2. These fail if a Qiskit update changes it."""

from collections.abc import Iterator
from typing import Any

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import C3XGate, CCXGate, MCXGate
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import (
    CommutativeCancellation,
    CommutativeInverseCancellation,
    HighLevelSynthesis,
    InverseCancellation,
)
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

BASIS = ["cz", "rz", "sx", "x"]


def _pair(gate: Gate) -> QuantumCircuit:
    circuit = QuantumCircuit(gate.num_qubits + 1)
    circuit.append(gate, range(gate.num_qubits))
    circuit.append(gate, range(gate.num_qubits))
    return circuit


def _names(task: Any) -> Iterator[str]:
    """The pass names inside a pass manager stage or flow controller, in order."""
    yield type(task).__name__
    for inner in getattr(task, "tasks", ()):
        yield from _names(inner)


def _level(level: int, **options: Any) -> Any:
    return generate_preset_pass_manager(optimization_level=level, basis_gates=BASIS, seed_transpiler=1, **options)


@pytest.mark.parametrize("level", [2, 3])
def test_levels_two_and_three_synthesise_before_they_cancel(level: int) -> None:
    passes = list(_names(_level(level).init.to_flow_controller()))
    synthesis = passes.index(HighLevelSynthesis.__name__)
    assert synthesis < passes.index(InverseCancellation.__name__)
    assert synthesis < passes.index(CommutativeCancellation.__name__)


def test_level_one_cancels_neighbours_first_but_only_from_its_list() -> None:
    level1 = _level(1)
    assert level1.run(_pair(CCXGate())).num_nonlocal_gates() == 0
    assert level1.run(_pair(C3XGate())).num_nonlocal_gates() == 0
    assert level1.run(_pair(CCXGate(ctrl_state=2))).num_nonlocal_gates() > 0
    assert level1.run(_pair(MCXGate(4))).num_nonlocal_gates() > 0


def test_level_one_cancels_only_neighbours() -> None:
    circuit = QuantumCircuit(3)
    circuit.ccx(0, 1, 2)
    circuit.t(0)
    circuit.ccx(0, 1, 2)
    assert _level(1).run(circuit).num_nonlocal_gates() > 0


def test_level_one_with_a_coupling_map_synthesises_first() -> None:
    level1 = _level(1, coupling_map=CouplingMap.from_line(4))
    assert level1.run(_pair(CCXGate())).num_nonlocal_gates() > 0


def test_six_controls_cost_dozens_of_two_qubit_gates() -> None:
    circuit = QuantumCircuit(8)
    circuit.mcx(list(range(6)), 6)
    assert _level(3).run(circuit).num_nonlocal_gates() >= 24


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_commutative_inverse_cancellation_is_in_no_level(level: int) -> None:
    assert CommutativeInverseCancellation.__name__ not in set(_names(_level(level).to_flow_controller()))


def test_commutative_inverse_cancellation_stops_at_four_qubits() -> None:
    for controls, cancelled in ((3, True), (4, False)):
        circuit = QuantumCircuit(controls + 2)
        circuit.mcx(list(range(controls)), controls)
        circuit.t(0)
        circuit.mcx(list(range(controls)), controls)
        out = PassManager([CommutativeInverseCancellation()]).run(circuit)
        assert ("mcx" not in out.count_ops()) is cancelled
