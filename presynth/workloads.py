# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The circuits the pass is measured on: MQT Bench, and compute-use-uncompute programs."""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from mqt.bench import BenchmarkLevel, get_benchmark
from mqt.bench.benchmarks import get_available_benchmark_names
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library import BitFlipOracleGate, get_standard_gate_name_mapping

from presynth.rules import Other, classify

_STANDARD_GATES = frozenset(get_standard_gate_name_mapping())

PREDICATES = ("fibonacci", "cantor")


class NotUnitaryError(ValueError):
    """The circuit measures, resets or branches before its end."""


@dataclass(frozen=True, slots=True)
class Case:
    suite: str
    name: str
    circuit: QuantumCircuit


def to_logical(circuit: QuantumCircuit) -> QuantumCircuit:
    """`circuit` without final measurements and barriers, composite gates expanded.

    Expansion stops at flips, phases and Qiskit's standard gates, so multi-controlled gates
    stay whole. Every pipeline in the benchmark starts from this same circuit.
    """
    unmeasured = circuit.remove_final_measurements(inplace=False)
    logical = QuantumCircuit(unmeasured.num_qubits, global_phase=unmeasured.global_phase)
    _expand(unmeasured, list(range(unmeasured.num_qubits)), logical)
    return logical


def _expand(circuit: QuantumCircuit, wires: list[int], into: QuantumCircuit) -> None:
    for instruction in circuit.data:
        op = instruction.operation
        if op.name == "barrier":
            continue
        if not isinstance(op, Gate):
            raise NotUnitaryError(op.name)
        args = [wires[circuit.find_bit(q).index] for q in instruction.qubits]
        # A gate without a definition (a permutation) is synthesised by a Qiskit plugin in
        # every pipeline, so it is kept as it is.
        if op.name in _STANDARD_GATES or op.definition is None or not isinstance(classify(op, tuple(args)), Other):
            into.append(op, args)
        else:
            into.global_phase += op.definition.global_phase
            _expand(op.definition, args, into)


def mqt_bench(qubits: range, seed: int) -> tuple[list[Case], dict[str, str]]:
    """Every MQT Bench circuit at the algorithm level whose qubit count is in `qubits`.

    Returns the cases and, for each benchmark left out, the reason.
    """
    cases: list[Case] = []
    left_out: dict[str, str] = {}
    for name in get_available_benchmark_names():
        try:
            found = list(_instances(name, qubits, seed))
        except NotUnitaryError as error:
            left_out[name] = f"not unitary ({error} before the end)"
            continue
        if not found:
            left_out[name] = f"no instance with {qubits.start} to {qubits.stop - 1} qubits"
        cases.extend(found)
    return cases, left_out


def _instances(name: str, qubits: range, seed: int) -> Iterator[Case]:
    seen: set[int] = set()
    for size in qubits:
        try:
            raw = get_benchmark(name, BenchmarkLevel.ALG, size, seed=seed)
        except ValueError:  # MQT Bench has no instance of this benchmark at this size
            continue
        logical = to_logical(raw)
        # Some benchmarks add qubits to the size asked for, so two sizes can give one circuit.
        if logical.num_qubits in qubits and logical.num_qubits not in seen:
            seen.add(logical.num_qubits)
            yield Case("mqt", name, logical)


def is_fibonacci(x: int) -> bool:
    """`is_fib` from RHYME's tutorial 9: 2, 3, 5, 8, 13, ... (0 and 1 are not counted)."""
    a, b = 2, 3
    while a <= x:
        if a == x:
            return True
        a, b = b, a + b
    return False


def is_cantor(x: int, n: int) -> bool:
    """`is_cantor` from RHYME's tutorial 8: below 3^n, and no ternary digit is 1."""
    if x >= 3**n:
        return False
    for _ in range(n):
        if x % 3 == 1:
            return False
        x //= 3
    return True


def true_values(predicate: str, bits: int) -> list[int]:
    """The values of `bits` bits for which `predicate` holds."""
    match predicate:
        case "fibonacci":
            return [x for x in range(2**bits) if is_fibonacci(x)]
        case "cantor":
            # As many ternary digits as fit in the register: 3 for 5 bits, as in tutorial 8.
            digits = 0
            while 3 ** (digits + 1) <= 2**bits:
                digits += 1
            return [x for x in range(2**bits) if is_cantor(x, digits)]
    raise ValueError(predicate)


def oracle(predicate: str, bits: int) -> BitFlipOracleGate:
    """|x>|y> -> |x>|y xor p(x)>, synthesised by Qiskit from the truth table of p."""
    terms = [
        "(" + " & ".join(f"x{i}" if (value >> i) & 1 else f"~x{i}" for i in range(bits)) + ")"
        for value in true_values(predicate, bits)
    ]
    return BitFlipOracleGate(" | ".join(terms), var_order=[f"x{i}" for i in range(bits)])


# Between two statements: u.add_phase(lambda x: pi * x / 2**bits), one P gate per bit of u,
# like a step of a quantum Fourier transform. The largest angle is pi / 2, so no gate is the identity.
_RAMP = math.pi


def conditionals(predicates: Sequence[str], bits: int, *, phase_between: bool) -> QuantumCircuit:
    """`if p(u): v[s] ^= 1` for each predicate p in turn, on every value of u at once.

    Each statement is lowered on its own, as Varga et al. (2024), Section 3, describe `if`:
    the condition is computed into an ancilla, the body runs controlled by it, and the
    ancilla is uncomputed. It is a model of that description, not output of RhymeQ's
    compiler, which is not public.
    """
    u = QuantumRegister(bits, "u")
    ancilla = QuantumRegister(1, "a")
    v = QuantumRegister(len(predicates), "v")
    program = QuantumCircuit(u, ancilla, v)
    program.h(u)  # u = quint.all(size=bits): every value at once, as in the tutorials
    for statement, predicate in enumerate(predicates):
        if statement and phase_between:
            for i, qubit in enumerate(u):
                program.p(_RAMP * 2**i / 2**bits, qubit)
        compute = oracle(predicate, bits)
        program.append(compute, [*u, ancilla[0]])
        program.cx(ancilla[0], v[statement])
        program.append(compute, [*u, ancilla[0]])
    return to_logical(program)


def lowered(bits: Sequence[int], statements: int) -> Iterator[Case]:
    """Three program shapes per register size.

    "repeated" and "phase-between" test one condition several times, the case the pass is
    built for; "alternating" switches between the two predicates, so only the terms the two
    oracles share can cancel.
    """
    for n in bits:
        for predicate in PREDICATES:
            same = [predicate] * statements
            yield Case("lowered", f"{predicate}-repeated", conditionals(same, n, phase_between=False))
            yield Case("lowered", f"{predicate}-phase-between", conditionals(same, n, phase_between=True))
        alternating = [PREDICATES[s % len(PREDICATES)] for s in range(statements)]
        yield Case("lowered", "alternating", conditionals(alternating, n, phase_between=False))
