# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The committed results: made with the committed config, and every check in them passed."""

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SUITES = ["mqt_bench", "lowered"]


def _load(name: str) -> dict[str, Any]:
    return dict(json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("suite", SUITES)
def test_the_results_come_from_the_committed_config(suite: str) -> None:
    config = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))
    assert _load(suite)["config"] == config


@pytest.mark.parametrize("suite", SUITES)
def test_every_check_in_the_results_passed(suite: str) -> None:
    for row in _load(suite)["cases"]:
        assert row["pass_exact"], row["name"]
        assert all(p["equal_from_zero"] for p in row["pipelines"].values()), row["name"]
