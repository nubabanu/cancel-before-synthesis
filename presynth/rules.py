# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""Which gates commute, and which pairs collapse to fewer gates.

Two gate families have exact rules that cost the same whatever the number of controls:

- flips: X with any number of controls, each control on 1 or on 0 (x, cx, ccx, mcx);
- phases: e^(i angle) on the basis states that match a bit pattern (z, s, t, p, cz, ccz,
  cp, mcphase, with any control states).

rz, crz and rzz are diagonal, so they commute like phases, but none of them is one phase on
one pattern (rz gives its two basis states opposite phases), so they are never merged. A
symbolic angle is still diagonal, so the same flip on either side of it still cancels; there
is no number to add, so it is not merged. Every other instruction commutes only with gates on
other qubits, and collapses only with its exact inverse on the same qubits in the same order.
"""

import math
from dataclasses import dataclass
from typing import ClassVar

from qiskit.circuit import CircuitError, ControlledGate, Gate, Instruction
from qiskit.circuit.library import (
    PhaseGate,
    RZGate,
    RZZGate,
    SdgGate,
    SGate,
    TdgGate,
    TGate,
    U1Gate,
    XGate,
    ZGate,
)

# A merged phase whose angle is this close to a multiple of 2 pi is dropped. It is the
# tolerance Qiskit itself uses when it compares gate parameters
# (qiskit.circuit.instruction._CUTOFF_PRECISION).
ANGLE_ATOL = 1e-10

_FIXED_PHASES: tuple[tuple[type[Gate], float], ...] = (
    (ZGate, math.pi),
    (SGate, math.pi / 2),
    (SdgGate, -math.pi / 2),
    (TGate, math.pi / 4),
    (TdgGate, -math.pi / 4),
)

type Pattern = frozenset[tuple[int, int]]
"""Pairs (qubit, bit): the basis states in which every listed qubit holds its bit."""


@dataclass(frozen=True, slots=True)
class Flip:
    """X on `target` in the basis states that match `controls`."""

    target: int
    controls: Pattern
    diagonal: ClassVar[bool] = False

    @property
    def control_qubits(self) -> frozenset[int]:
        return frozenset(q for q, _ in self.controls)

    @property
    def qubits(self) -> frozenset[int]:
        return self.control_qubits | {self.target}


@dataclass(frozen=True, slots=True)
class Phase:
    """e^(i angle) on the basis states that match `pattern`."""

    pattern: Pattern
    angle: float
    diagonal: ClassVar[bool] = True

    @property
    def qubits(self) -> frozenset[int]:
        return frozenset(q for q, _ in self.pattern)


@dataclass(frozen=True, slots=True)
class Other:
    """Any other instruction, kept as it is."""

    op: Instruction
    qargs: tuple[int, ...]
    diagonal: bool

    @property
    def qubits(self) -> frozenset[int]:
        return frozenset(self.qargs)


type Kind = Flip | Phase | Other


def _symbolic(op: Instruction) -> bool:
    """True if `op` or a gate it controls still has an unbound angle.

    ``ControlledGate.is_parameterized`` reads the wrapper, whose own parameter list is empty.
    The angle lives on the base gate, and ``float`` of that symbol raises.
    """
    if op.is_parameterized():
        return True
    base = getattr(op, "base_gate", None)
    return isinstance(base, Instruction) and base is not op and _symbolic(base)


def _diagonal_family(op: Gate) -> bool:
    """rz, crz, rzz, or one phase on one pattern, whether or not the angle is a symbol."""
    base = op
    if isinstance(op, ControlledGate):
        # Ancilla arguments after the target (MCXVChain) are not this family's controls.
        if op.base_gate is None or op.num_qubits != op.num_ctrl_qubits + op.base_gate.num_qubits:
            return False
        base = op.base_gate
    return isinstance(base, RZGate | RZZGate | PhaseGate | U1Gate)


def classify(op: Instruction, qargs: tuple[int, ...]) -> Kind:
    """The family of `op` acting on the circuit qubits `qargs`, in Qiskit's argument order."""
    if not isinstance(op, Gate):
        return Other(op, qargs, diagonal=False)
    if _symbolic(op):
        # No number to add, so this is not a Phase. It still commutes when it is diagonal.
        return Other(op, qargs, diagonal=_diagonal_family(op))
    base: Gate = op
    controls: Pattern = frozenset()
    if isinstance(op, ControlledGate):
        base = op.base_gate
        # Gates such as Qiskit's old MCXVChain carry ancilla qubits after the target, so
        # the last argument is not the target. They stay opaque.
        if op.num_qubits != op.num_ctrl_qubits + base.num_qubits:
            return Other(op, qargs, diagonal=False)
        controls = frozenset((q, (op.ctrl_state >> i) & 1) for i, q in enumerate(qargs[: op.num_ctrl_qubits]))
    if isinstance(base, XGate):
        return Flip(qargs[-1], controls)
    if (angle := _phase_angle(base)) is not None:
        return Phase(controls | {(qargs[-1], 1)}, angle)
    return Other(op, qargs, diagonal=isinstance(base, RZGate | RZZGate))


def _phase_angle(gate: Gate) -> float | None:
    if isinstance(gate, PhaseGate | U1Gate):
        return float(gate.params[0])
    for cls, angle in _FIXED_PHASES:
        if isinstance(gate, cls):
            return angle
    return None


def commute(a: Kind, b: Kind) -> bool:
    """True if a b = b a is certain from the rules. False means "not shown", not "they do not"."""
    if a.qubits.isdisjoint(b.qubits):
        return True
    match a, b:
        case Flip(), Flip():
            # Neither flips a qubit the other reads.
            return a.target not in b.control_qubits and b.target not in a.control_qubits
        case Flip(), _ if b.diagonal:
            return a.target not in b.qubits
        case _, Flip() if a.diagonal:
            return b.target not in a.qubits
    return a.diagonal and b.diagonal


def collapse(first: Kind, second: Kind) -> tuple[Phase, ...] | None:
    """The gates equal to `first` followed by `second`, if the two collapse to fewer gates.

    An empty tuple means they cancel; one phase means they merge; None means neither.
    """
    match first, second:
        case Flip(), Flip() if first == second:
            return ()
        case Phase(), Phase() if first.pattern == second.pattern:
            angle = math.remainder(first.angle + second.angle, math.tau)
            return () if abs(angle) < ANGLE_ATOL else (Phase(first.pattern, angle),)
        case Other(op=Gate() as a), Other(op=Gate() as b) if first.qargs == second.qargs and _inverse(a) == b:
            return ()
    return None


def _inverse(gate: Gate) -> Gate | None:
    try:
        return gate.inverse()
    except CircuitError:  # an opaque gate without a definition has no known inverse
        return None
