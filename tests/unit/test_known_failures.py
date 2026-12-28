"""tests/known_failures is the inventory of what failed when testing on Windows and macOS began. It only shrinks.

A listed test that passes, or a line that names no test of its file, fails the run by itself (tests/conftest.py).
These hold the rest: a listed file still cannot be imported, no line of either list names a file that is gone
(checked on every system, as macOS does not run on a pull request), and no pull request adds an entry.
"""
from __future__ import annotations

import importlib
import os
import subprocess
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


def _entries(text: str) -> set[str]:
    return {line for line in text.splitlines() if line and not line.startswith("#")}


def new_entries(base: dict[str, str] | None, head: dict[str, str]) -> dict[str, list[str]]:
    """Per list file, the entries `head` has and `base` lacks. With no list folder at the base, the first inventory adds none."""
    if base is None:
        return {}
    added = {name: sorted(_entries(text) - _entries(base.get(name, ""))) for name, text in head.items()}
    return {name: entries for name, entries in added.items() if entries}


def _lists_at(rev: str) -> dict[str, str] | None:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    names = git("ls-tree", "--name-only", f"{rev}:tests/known_failures")
    if names.returncode:
        return None
    return {name: git("show", f"{rev}:tests/known_failures/{name}").stdout for name in names.stdout.split()}


def test_an_added_entry_is_named_and_a_reordered_list_or_the_first_inventory_adds_none():
    base = {"win32.txt": "# header\ntests/a.py::t\ntests/b.py\n"}
    assert new_entries(base, {"win32.txt": "# new header\n\ntests/b.py\ntests/a.py::t\n"}) == {}
    assert new_entries(base, {"win32.txt": "tests/b.py\n"}) == {}
    assert new_entries(base, {"win32.txt": "tests/a.py::t\ntests/c.py::u\n", "linux.txt": "tests/d.py::v\n"}) == {
        "win32.txt": ["tests/c.py::u"], "linux.txt": ["tests/d.py::v"]}
    assert new_entries(None, {"win32.txt": "tests/c.py::u\n"}) == {}


@pytest.mark.skipif(os.environ.get("GITHUB_EVENT_NAME") != "pull_request", reason="compares a pull request's merge commit with its base")
def test_a_pull_request_adds_no_entry_to_a_list():
    parents = subprocess.run(["git", "rev-list", "--parents", "-n", "1", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if len(parents) != 3:
        pytest.skip("HEAD is not a merge commit with both parents fetched (the checkout needs fetch-depth: 2)")
    added = new_entries(_lists_at("HEAD^1"), _lists_at("HEAD") or {})
    named = "; ".join(f"{name}: {', '.join(entry[:200] for entry in entries)}" for name, entries in added.items())
    assert not added, (f"new entries in tests/known_failures: {named}. The lists only shrink: fix the test or the product, "
                       "and if a test cannot run on this system, mark it in its own file with a reason.")
