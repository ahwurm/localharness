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


@pytest.mark.parametrize("system", ["win32", "darwin"])
def test_no_line_of_a_list_is_longer_than_300_characters(system):
    lines = (ROOT / "tests" / "known_failures" / f"{system}.txt").read_text(encoding="utf-8").splitlines()
    assert [f"line {n}: {line[:120]}..." for n, line in enumerate(lines, 1) if len(line) > 300] == [], "give that case a short id"


def _entries(text: str) -> set[str]:
    return {line for line in text.splitlines() if line and not line.startswith("#")}


def new_entries(base: dict[str, str] | None, head: dict[str, str]) -> dict[str, list[str]]:
    """Per list file, the entries `head` has and `base` lacks. With no list folder at the base, the first inventory adds none."""
    if base is None:
        return {}
    added = {name: sorted(_entries(text) - _entries(base.get(name, ""))) for name, text in head.items()}
    return {name: entries for name, entries in added.items() if entries}


def compared_here(event: str | None, system: str, parents: int) -> tuple[str, str] | None:
    """None where the lists are compared with their base, else ("skip" or "fail", why).

    Only the Ubuntu job of a pull request compares (its checkout fetches the merge commit's base); there, a HEAD
    without both parents fails, so the check never passes by not running.
    """
    if event != "pull_request" or system != "linux":
        return "skip", "only the Ubuntu job of a pull request compares the lists with the base"
    if parents != 2:
        return "fail", f"HEAD has {parents} parents here, not a merge commit's two: the Ubuntu checkout needs fetch-depth: 2"
    return None


def _lists_at(rev: str) -> dict[str, str] | None:
    """The list files at `rev`; None only when git shows `rev` has no tests/known_failures. Raises if git cannot read it."""
    def git(*args):
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise LookupError(f"git {' '.join(args)}: {done.stderr.strip()}")
        return done.stdout
    if not git("ls-tree", rev, "tests/known_failures").strip():
        return None
    return {name: git("show", f"{rev}:tests/known_failures/{name}") for name in git("ls-tree", "--name-only", f"{rev}:tests/known_failures").split()}


def test_an_added_entry_is_named_and_a_reordered_list_or_the_first_inventory_adds_none():
    base = {"win32.txt": "# header\ntests/a.py::t\ntests/b.py\n"}
    assert new_entries(base, {"win32.txt": "# new header\n\ntests/b.py\ntests/a.py::t\n"}) == {}
    assert new_entries(base, {"win32.txt": "tests/b.py\n"}) == {}
    assert new_entries(base, {"win32.txt": "tests/a.py::t\ntests/c.py::u\n", "linux.txt": "tests/d.py::v\n"}) == {
        "win32.txt": ["tests/c.py::u"], "linux.txt": ["tests/d.py::v"]}
    assert new_entries(None, {"win32.txt": "tests/c.py::u\n"}) == {}


def test_the_check_runs_only_on_a_pull_requests_ubuntu_job_and_fails_there_when_it_cannot_compare():
    assert compared_here("pull_request", "linux", 2) is None
    assert compared_here("pull_request", "linux", 0)[0] == "fail"
    assert compared_here("pull_request", "linux", 1)[0] == "fail"
    assert compared_here("pull_request", "win32", 0)[0] == "skip"
    assert compared_here("push", "linux", 1)[0] == "skip"
    assert compared_here(None, "linux", 2)[0] == "skip"
    assert _lists_at("4b825dc642cb6eb9a060e54bf8d69288fbee4904") is None  # git's empty tree: positively no folder
    with pytest.raises(LookupError):
        _lists_at("0" * 40)  # a base git cannot read is not taken for a missing folder


def test_a_pull_request_adds_no_entry_to_a_list():
    parents = len(subprocess.run(["git", "rev-list", "--parents", "-n", "1", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.split()) - 1
    if (verdict := compared_here(os.environ.get("GITHUB_EVENT_NAME"), sys.platform, parents)) is not None:
        (pytest.skip if verdict[0] == "skip" else pytest.fail)(verdict[1])
    try:
        added = new_entries(_lists_at("HEAD^1"), _lists_at("HEAD") or {})
    except LookupError as e:
        pytest.fail(f"cannot compare the lists with the base: {e}")
    named = "; ".join(f"{name}: {', '.join(entry[:200] for entry in entries)}" for name, entries in added.items())
    assert not added, (f"new entries in tests/known_failures: {named}. The lists only shrink: fix the test or the product, "
                       "and if a test cannot run on this system, mark it in its own file with a reason.")
