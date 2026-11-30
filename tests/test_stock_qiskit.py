"""What the README says about Qiskit 2.6.2. These fail if a Qiskit update changes it."""

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import C3XGate, CCXGate, MCXGate
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import CommutativeInverseCancellation, HighLevelSynthesis, InverseCancellation
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

BASIS = ["cz", "rz", "sx", "x"]


def _pair(gate: Gate) -> QuantumCircuit:
    circuit = QuantumCircuit(gate.num_qubits + 1)
    circuit.append(gate, range(gate.num_qubits))
    circuit.append(gate, range(gate.num_qubits))
    return circuit


def _init_passes(level: int) -> list[str]:
    stage = generate_preset_pass_manager(optimization_level=level, basis_gates=BASIS).init
    return [type(task).__name__ for task in stage.to_flow_controller().iter_tasks(None)]


@pytest.mark.parametrize("level", [2, 3])
def test_levels_two_and_three_synthesise_before_they_cancel(level):
    passes = _init_passes(level)
    assert passes.index(HighLevelSynthesis.__name__) < passes.index(InverseCancellation.__name__)


def test_level_one_cancels_neighbours_first_but_only_from_its_list():
    level1 = generate_preset_pass_manager(optimization_level=1, basis_gates=BASIS, seed_transpiler=1)
    assert level1.run(_pair(CCXGate())).num_nonlocal_gates() == 0
    assert level1.run(_pair(C3XGate())).num_nonlocal_gates() == 0
    assert level1.run(_pair(CCXGate(ctrl_state=2))).num_nonlocal_gates() > 0
    assert level1.run(_pair(MCXGate(4))).num_nonlocal_gates() > 0


def test_level_one_with_a_coupling_map_synthesises_first():
    level1 = generate_preset_pass_manager(
        optimization_level=1, basis_gates=BASIS, coupling_map=CouplingMap.from_line(4), seed_transpiler=1
    )
    assert level1.run(_pair(CCXGate())).num_nonlocal_gates() > 0


def test_six_controls_cost_dozens_of_two_qubit_gates():
    circuit = QuantumCircuit(8)
    circuit.mcx(list(range(6)), 6)
    level3 = generate_preset_pass_manager(optimization_level=3, basis_gates=BASIS, seed_transpiler=1)
    assert level3.run(circuit).num_nonlocal_gates() >= 24


def test_commutative_inverse_cancellation_stops_at_four_qubits():
    for controls, cancelled in ((3, True), (4, False)):
        circuit = QuantumCircuit(controls + 2)
        circuit.mcx(list(range(controls)), controls)
        circuit.t(0)
        circuit.mcx(list(range(controls)), controls)
        out = PassManager([CommutativeInverseCancellation()]).run(circuit)
        assert ("mcx" not in out.count_ops()) is cancelled
