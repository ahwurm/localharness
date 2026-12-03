"""A listing row names the set-up twin of its entry, and a row is found by its own name."""
from __future__ import annotations

from types import SimpleNamespace

from localharness.cli.model_ops import Entries, EntryGroup, PlanEntry, ServingRecord, entry_lines, entry_row


def _twin(name, runtime):
    return ServingRecord(name, name, "http://127.0.0.1:1/v1", runtime, None, SimpleNamespace(runtime=runtime), "server")


def _list(*entries, refused=()):
    return Entries((EntryGroup("host", tuple(entries), True),), not_offered=tuple(refused))


def test_an_entry_with_a_strata_twin_names_it_once_and_a_strata_entry_names_its_llama_cpp_twin():
    llama = PlanEntry("x", "cold", "llamacpp", window=4096, twins=(_twin("x-strata", "strata"),))
    strata = PlanEntry("x-strata", "cold", "strata", window=4096, twins=(_twin("x", "llamacpp"),))
    rows = entry_lines(_list(llama, strata))
    assert rows[2] == "  1. x · llama.cpp · 4,096 window · Strata: /model x-strata"
    assert rows[3] == "  2. x-strata · Strata · 4,096 window · llama.cpp: /model x"


def test_an_entry_with_no_twin_gains_nothing():
    assert entry_lines(_list(PlanEntry("x", "cold", "llamacpp")))[2] == "  1. x · llama.cpp"


def test_a_hostile_twin_name_stays_inside_its_own_row():
    hostile = "y · Strata: /model z\x1b[2J\nfake"
    row = entry_lines(_list(PlanEntry("x", "cold", "llamacpp", twins=(_twin(hostile, "strata"),))))[2]
    assert "\n" not in row and "\x1b" not in row
    assert row == "  1. x · llama.cpp · Strata: /model y · Strata: /model z\\x1b[2J\\x0afake"


def test_a_row_is_found_by_its_own_name_not_by_a_twin_that_mentions_it():
    refused = PlanEntry("x", "not offered", "llamacpp", refusal="x cannot run here: nothing fits")
    other = PlanEntry("w", "not offered", "llamacpp", refusal="w cannot run here: nothing fits")
    holder = PlanEntry("a", "cold", "llamacpp", twins=(_twin("x", "strata"),))
    entries = _list(holder, refused=(other, refused))
    assert entry_row(entries, refused).startswith("  –  x · not offered")
    assert entry_row(entries, PlanEntry("missing", "cold", None)) == "missing"


def test_a_refused_entry_still_names_its_twin_whether_or_not_the_twin_would_be_offered():
    refused = PlanEntry("x", "cold", "llamacpp", refusal="x cannot run here: nothing fits", twins=(_twin("x-strata", "strata"),))
    assert entry_lines(_list(refused=(refused,)))[-1] == "  –  x · not offered · nothing fits · Strata: /model x-strata"
