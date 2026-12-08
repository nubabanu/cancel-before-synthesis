# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Write the answer and the result tables of README.md from results/.

python scripts/make_tables.py           rewrites the README between its markers
python scripts/make_tables.py --check   fails if the README and results/ disagree
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
STOCK = ("level1", "level2", "level3", "qiskit-cic+level3")
PASS = "pass+level3"
HEADERS = ("level 1", "level 2", "level 3", "CIC, level 3", "pass, level 3")
SHAPES = {"repeated", "phase-between"}

type Row = dict[str, Any]


def load(name: str) -> dict[str, Any]:
    return dict(json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8")))


def cz(row: Row, pipeline: str) -> int:
    return int(row["pipelines"][pipeline]["two_qubit"])


def best_stock(row: Row) -> int:
    return min(cz(row, p) for p in STOCK)


def saving(row: Row) -> float:
    return 100 * (best_stock(row) - cz(row, PASS)) / best_stock(row)


def depth_saving(row: Row) -> float:
    before, after = int(row["pipelines"]["level3"]["depth"]), int(row["pipelines"][PASS]["depth"])
    return 100 * (before - after) / before


def removed(row: Row) -> int:
    return int(row["logical"]["gates"] - row["after_pass"]["gates"])


def shape(row: Row) -> str:
    return str(row["name"]).split("-", 1)[-1]


def checks(rows: list[Row]) -> tuple[int, int]:
    exact = sum(row["pass_exact"] for row in rows)
    compiled = sum(p["equal_from_zero"] for row in rows for p in row["pipelines"].values())
    return exact, compiled


def _stop_unless(condition: bool) -> None:
    # The answer states reasons; stop rather than print one the results no longer show.
    if not condition:
        raise SystemExit("the results no longer match the sentences of the answer: rewrite answer()")


def answer(mqt: dict[str, Any], lowered: dict[str, Any]) -> str:
    low, high = mqt["config"]["qubits"]
    statements = lowered["config"]["statements"]
    benchmark, programs = mqt["cases"], lowered["cases"]
    helped = [row for row in benchmark if cz(row, PASS) < cz(row, "level3")]
    worse = [row for row in benchmark if cz(row, PASS) > cz(row, "level3")]
    total = sum(cz(row, "level3") for row in benchmark)
    fewer = sum(cz(row, "level3") - cz(row, PASS) for row in benchmark)
    target = [row for row in programs if shape(row) in SHAPES]
    wins = [row for row in target if cz(row, PASS) < best_stock(row)]
    ties = [row for row in target if cz(row, PASS) == best_stock(row)]
    other = [row for row in programs if shape(row) not in SHAPES]
    _stop_unless(100 * fewer / total < 1 and bool(wins) and len(wins) + len(ties) == len(target))
    _stop_unless(all(cz(row, "qiskit-cic+level3") == cz(row, PASS) for row in ties))
    exact, compiled = checks(benchmark + programs)
    pipelines = sum(len(row["pipelines"]) for row in benchmark + programs)
    more = "None came out with more." if not worse else f"{len(worse)} came out with more."
    elsewhere = sum(removed(row) for row in other)
    removed_elsewhere = "nothing" if elsewhere == 0 else f"{elsewhere} gates"
    gates = min(map(saving, wins)), max(map(saving, wins))
    depth = min(map(depth_saving, wins)), max(map(depth_saving, wins))
    tied = (
        f"In the other {len(ties)}, no gate acts on more than {max(r['logical']['widest'] for r in ties)} qubits,"
        " and Qiskit's own CommutativeInverseCancellation finds the same.\n"
        if ties
        else ""
    )
    copies, redundant, states = 2 * statements, 2 * (statements - 1), mqt["config"]["random_states"]
    return f"""Does an exact cancellation pass save two-qubit gates if it runs before Qiskit splits
multi-controlled gates into one- and two-qubit gates? On standard benchmark circuits almost never.
Of {len(benchmark)} MQT Bench circuits with {low} to {high} qubits, it removed gates from
{sum(removed(row) > 0 for row in benchmark)}, but after Qiskit's level 3 only {len(helped)} came out with fewer
two-qubit gates: {fewer} fewer in all, {100 * fewer / total:.2f} % of {total:,}. {more} On compute-use-uncompute
code that tests one condition in {statements} statements, the way a compiler lowers `if` one statement at a
time, it used {gates[0]:.1f} to {gates[1]:.1f} % fewer two-qubit gates than the best of {len(STOCK)} stock Qiskit
pipelines in {len(wins)} of {len(target)} programs, with {depth[0]:.1f} to {depth[1]:.1f} % less depth than level 3.
{tied}Those programs hold {copies} copies of their oracle, {redundant} of them redundant by construction, so
the saving shows what the stock pipelines leave in; it is not a discovery of the pass. Where the
statements test different conditions ({len(other)} programs), it removed {removed_elsewhere}. The output of the
pass equals its input on {states} random states, global phase included, for {exact} of
{len(benchmark) + len(programs)} circuits, and {compiled} of {pipelines} compiled circuits give the same state as
their input from |0...0>."""


def lowered_table(rows: list[Row]) -> str:
    lines = [
        "| program | qubits | "
        + " | ".join(HEADERS)
        + " | fewer than best stock | depth, level 3 / pass | two-qubit depth, level 3 / pass |",
        "|---|---:|" + "---:|" * len(HEADERS) + "---:|---|---|",
    ]
    for row in rows:
        counts = " | ".join(str(cz(row, p)) for p in (*STOCK, PASS))
        level3, ours = row["pipelines"]["level3"], row["pipelines"][PASS]
        depths = f"{level3['depth']} / {ours['depth']} | {level3['two_qubit_depth']} / {ours['two_qubit_depth']}"
        lines.append(f"| `{row['name']}` | {row['qubits']} | {counts} | {saving(row):.1f} % | {depths} |")
    return "\n".join(lines)


def mqt_section(document: dict[str, Any]) -> str:
    rows: list[Row] = document["cases"]
    benchmarks = Counter(row["name"] for row in rows)
    touched = Counter(row["name"] for row in rows if removed(row) > 0)
    changed = [row for row in rows if cz(row, PASS) != cz(row, "level3")]
    left_out = "; ".join(f"`{name}`, {reason}" for name, reason in document["left_out"].items())
    lines = [
        f"{len(rows)} circuits from {len(benchmarks)} benchmarks. Left out: {left_out}.",
        "",
        f"The pass removed gates before synthesis from {sum(touched.values())} circuits: "
        + ", ".join(f"`{name}` ({count})" for name, count in sorted(touched.items()))
        + ".",
        "",
        "Circuits where the pass changes the two-qubit count of level 3:",
        "",
        "| benchmark | qubits | removed | " + " | ".join(HEADERS) + " | depth, level 3 / pass |",
        "|---|---:|---:|" + "---:|" * len(HEADERS) + "---|",
    ]
    for row in changed:
        counts = " | ".join(str(cz(row, p)) for p in (*STOCK, PASS))
        depths = f"{row['pipelines']['level3']['depth']} / {row['pipelines'][PASS]['depth']}"
        lines.append(f"| `{row['name']}` | {row['qubits']} | {removed(row)} | {counts} | {depths} |")
    lines += [
        "",
        "All circuits together:",
        "",
        "| | " + " | ".join(HEADERS) + " |",
        "|---|" + "---:|" * len(HEADERS),
        "| two-qubit gates | " + " | ".join(f"{sum(cz(r, p) for r in rows):,}" for p in (*STOCK, PASS)) + " |",
        "| depth | " + " | ".join(f"{sum(r['pipelines'][p]['depth'] for r in rows):,}" for p in (*STOCK, PASS)) + " |",
        "| compile time, s | "
        + " | ".join(f"{sum(r['pipelines'][p]['seconds'] for r in rows):.1f}" for p in (*STOCK, PASS))
        + " |",
    ]
    return "\n".join(lines)


def results(mqt: dict[str, Any], lowered: dict[str, Any], environment: dict[str, Any]) -> str:
    exact, compiled = checks(mqt["cases"] + lowered["cases"])
    every = len(mqt["cases"]) + len(lowered["cases"])
    pipelines = sum(len(row["pipelines"]) for row in mqt["cases"] + lowered["cases"])
    packages = ", ".join(f"{name} {v}" for name, v in environment["packages"].items())
    return "\n".join(
        [
            "### Compute-use-uncompute programs",
            "",
            "Two-qubit (cz) gates after each pipeline. Best stock is the fewest of the four stock pipelines.",
            "",
            lowered_table(lowered["cases"]),
            "",
            "### MQT Bench",
            "",
            mqt_section(mqt),
            "",
            "### Checks",
            "",
            f"- Output of the pass equal to its input on {mqt['config']['random_states']} random states,"
            f" global phase included: {exact} of {every}.",
            f"- Compiled circuit equal to its input from |0...0>, up to global phase: {compiled} of {pipelines}.",
            "",
            f"Run on {environment['date'][:10]}: Python {environment['python']}, {packages}, "
            f"{environment['platform']}. Compile times are from that machine, one process.",
        ]
    )


def replace(text: str, marker: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- {marker}:begin -->\n).*?(<!-- {marker}:end -->)", re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(f"README.md has no {marker} markers")
    return pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if README.md is out of date")
    args = parser.parse_args()
    mqt, lowered, environment = load("mqt_bench"), load("lowered"), load("environment")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    updated = replace(text, "answer", answer(mqt, lowered))
    updated = replace(updated, "results", results(mqt, lowered, environment))
    if args.check:
        if updated != text:
            print("README.md differs from results/: run python scripts/make_tables.py")
            sys.exit(1)
        return
    readme.write_text(updated, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
