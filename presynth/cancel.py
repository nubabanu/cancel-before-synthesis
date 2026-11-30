"""The pass: cancel and merge gates across the gates they commute with, before synthesis."""

import heapq
from collections import defaultdict
from collections.abc import Iterator

from qiskit.circuit import Gate
from qiskit.circuit.library import CPhaseGate, MCPhaseGate, PhaseGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass

from presynth.rules import Kind, Phase, classify, collapse, commute


class CancelBeforeSynthesis(TransformationPass):  # type: ignore[misc]  # Qiskit ships no type information
    """Removes gate pairs whose product is the identity and merges phases on the same pattern.

    In circuit order, every gate looks back along its qubits, past each gate it commutes
    with, for a partner, and stops at the first gate it is not shown to commute with. Every
    rule is exact, so the output equals the input as an operator, global phase included.

    One sweep is enough. A gate that stopped a look-back could only be removed later by a
    partner that moves back past the gate it stopped; but a gate and its partner commute
    with the same gates, so that partner cannot pass either.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        nodes = list(dag.topological_op_nodes())
        qargs = [tuple(dag.find_bit(q).index for q in node.qargs) for node in nodes]
        kinds: list[Kind] = [classify(node.op, args) for node, args in zip(nodes, qargs, strict=True)]
        removed: set[int] = set()
        merged: dict[int, Phase] = {}
        earlier_on: defaultdict[int, list[int]] = defaultdict(list)

        for i, kind in enumerate(kinds):
            match _partner(kind, kinds, removed, earlier_on):
                case None:
                    for q in kind.qubits:
                        earlier_on[q].append(i)
                case j, ():
                    removed.update((i, j))
                    merged.pop(j, None)
                case j, (phase,):
                    removed.add(i)
                    merged[j] = kinds[j] = phase

        for i in removed:
            dag.remove_op_node(nodes[i])
        for j, phase in merged.items():
            dag.substitute_node(nodes[j], phase_gate(phase, qargs[j]))
        return dag


def _partner(
    kind: Kind, kinds: list[Kind], removed: set[int], earlier_on: defaultdict[int, list[int]]
) -> tuple[int, tuple[Phase, ...]] | None:
    """The earlier gate that `kind` collapses with after moving back past the gates it
    commutes with, and what the two collapse to."""
    for j in _latest_first(kind.qubits, earlier_on):
        if j in removed:
            continue
        if (product := collapse(kinds[j], kind)) is not None:
            return j, product
        if not commute(kinds[j], kind):
            return None
    return None


def _latest_first(qubits: frozenset[int], earlier_on: defaultdict[int, list[int]]) -> Iterator[int]:
    """Indices of the earlier gates on any of `qubits`, latest first, each once."""
    previous = -1
    for j in heapq.merge(*(reversed(earlier_on[q]) for q in qubits), reverse=True):
        if j != previous:
            yield j
        previous = j


def phase_gate(phase: Phase, qargs: tuple[int, ...]) -> Gate:
    """A Qiskit gate for `phase` on `qargs`, the arguments of a phase gate with the same pattern."""
    bits = dict(phase.pattern)
    controls = qargs[:-1]
    ctrl_state = sum(bits[q] << i for i, q in enumerate(controls))
    if not controls:
        return PhaseGate(phase.angle)
    if len(controls) == 1:
        return CPhaseGate(phase.angle, ctrl_state=ctrl_state)
    return MCPhaseGate(phase.angle, len(controls), ctrl_state=ctrl_state)
