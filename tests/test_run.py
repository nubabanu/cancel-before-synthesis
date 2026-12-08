# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from presynth.run import in_virtual_order, pipeline


def test_relabelled_qubits_are_put_back_in_order() -> None:
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.t(1)
    circuit.cx(0, 2)
    circuit.swap(0, 1)
    circuit.swap(1, 2)
    compiled = pipeline("level3", ["cz", "rz", "sx", "x"], seed=1).run(circuit)
    assert compiled.layout.final_index_layout() != [0, 1, 2]
    assert Operator(in_virtual_order(compiled)).equiv(Operator(circuit))
