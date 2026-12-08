# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import PassManager

from presynth.cancel import CancelBeforeSynthesis
from presynth.workloads import PREDICATES, NotUnitaryError, conditionals, oracle, to_logical, true_values


def test_the_predicates_mark_the_values_the_tutorials_list() -> None:
    assert true_values("fibonacci", 4) == [2, 3, 5, 8, 13]
    assert true_values("cantor", 5) == [0, 2, 6, 8, 18, 20, 24, 26]


@pytest.mark.parametrize("predicate", PREDICATES)
@pytest.mark.parametrize("bits", [4, 5])
def test_the_oracle_computes_the_predicate(predicate: str, bits: int) -> None:
    gate = oracle(predicate, bits)
    marked = set(true_values(predicate, bits))
    for x in range(2**bits):
        out = Statevector.from_int(x, 2 ** (bits + 1)).evolve(gate)
        assert out.equiv(Statevector.from_int(x + (2**bits if x in marked else 0), 2 ** (bits + 1)))


def test_each_statement_flips_its_own_output_bit_and_frees_the_ancilla() -> None:
    bits, statements = 4, 3
    program = conditionals(["fibonacci"] * statements, bits, phase_between=False)
    marked = true_values("fibonacci", bits)
    expected = np.zeros(2**program.num_qubits)
    for x in range(2**bits):
        outputs = sum(2 ** (bits + 1 + s) for s in range(statements)) if x in marked else 0
        expected[x + outputs] = 2 ** (-bits / 2)
    assert Statevector.from_int(0, 2**program.num_qubits).evolve(program).equiv(Statevector(expected))


@pytest.mark.parametrize("bits", [4, 5, 6])
def test_alternating_conditions_remove_no_two_qubit_gate(bits: int) -> None:
    """Gates on two or more qubits are what synthesis counts as two-qubit gates.

    The two predicates share no term at these widths, so that count stays put.
    """
    predicates = [PREDICATES[statement % len(PREDICATES)] for statement in range(3)]
    program = conditionals(predicates, bits, phase_between=False)
    reduced = PassManager([CancelBeforeSynthesis()]).run(program)
    assert program.num_nonlocal_gates() > 0
    assert reduced.num_nonlocal_gates() == program.num_nonlocal_gates()


@pytest.mark.parametrize("phase_between", [False, True])
def test_the_pass_keeps_exactly_one_compute_and_one_uncompute(phase_between: bool) -> None:
    bits, statements = 5, 3
    program = conditionals(["cantor"] * statements, bits, phase_between=phase_between)
    terms = len(oracle("cantor", bits).definition.data)
    reduced = PassManager([CancelBeforeSynthesis()]).run(program)
    flips = sum(1 for i in reduced.data if i.operation.num_qubits > 2)
    assert flips == 2 * terms
    assert reduced.count_ops()["cx"] == statements
    if phase_between:
        assert reduced.count_ops()["p"] == bits


def test_composite_gates_are_expanded_and_multi_controlled_gates_stay_whole() -> None:
    circuit = QuantumCircuit(5, 5)
    circuit.append(QFTGate(3), [0, 1, 2])
    circuit.mcx([0, 1, 2, 3], 4)
    circuit.barrier()
    circuit.measure(range(5), range(5))
    logical = to_logical(circuit)
    assert "mcx" in logical.count_ops()
    assert "qft" not in logical.count_ops()
    assert Operator(logical) == Operator(circuit.remove_final_measurements(inplace=False).decompose(["qft"]))


def test_a_measurement_inside_the_circuit_is_refused() -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    circuit.x(0)
    with pytest.raises(NotUnitaryError):
        to_logical(circuit)
