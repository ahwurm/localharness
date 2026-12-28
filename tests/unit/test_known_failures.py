"""tests/known_failures lists what fails on Windows and macOS today, and may only shrink.

A listed test that passes, or a line that names no test of its file, fails the run by itself (tests/conftest.py).
These hold the rest: a listed file still cannot be imported, and no line of either list names a file that is gone,
which every system checks, as macOS does not run on a pull request.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from tests.conftest import KNOWN_FAILURES

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("path", sorted(line for line in KNOWN_FAILURES if "::" not in line))
def test_a_listed_file_still_cannot_be_imported(path):
    try:
        importlib.import_module(path.removesuffix(".py").replace("/", "."))
    except (ImportError, AttributeError, OSError, ValueError):
        return
    pytest.fail(f"tests/known_failures/{sys.platform}.txt line {KNOWN_FAILURES[path]}: this file imports now, delete that line.")


@pytest.mark.parametrize("system", ["win32", "darwin"])
def test_every_listed_test_is_in_a_file_that_exists(system):
    lines = (ROOT / "tests" / "known_failures" / f"{system}.txt").read_text(encoding="utf-8").splitlines()
    named = {line.partition("::")[0] for line in lines if line and not line.startswith("#")}
    assert sorted(path for path in named if not (ROOT / path).is_file()) == []
