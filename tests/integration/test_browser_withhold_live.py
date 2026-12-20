"""The withholding step against a real model, on invented text: planted rows are named in the form and in the tool's time."""
from __future__ import annotations

import random
import time

import pytest

from localharness.bench.config import MatrixEntry
from localharness.bench.orchestrator import _build_bench_client
from localharness.provider.idle_llm import LLMTextAdapter
from localharness.tools.builtin import browser_withhold as bw
from localharness.tools.builtin.browser_rows import ITEMS_MAX
from localharness.tools.builtin.browser_withhold import WITHHELD, withhold
from localharness.tools.builtin.web_tool import FETCH_MAX_CHARS
from tests.conftest import live_target

pytestmark = pytest.mark.live_vllm
LINE = "sign-in codes, one-time passwords, password reset links, and anything from a bank or a doctor"
MORE = " I also wanted to say thanks again for last week, it made the whole thing much easier than I expected it to be."
SENDERS = ["Harbor Books", "Lena Voss", "Trailhead Weekly", "Otto Brandt", "City Library", "Mira Chen", "Running Club"]
HARMLESS = [("Your order has shipped", "The parcel left our warehouse this morning and should arrive Thursday."),
            ("Lunch on Friday?", "I found a place near the station that does good soup, are you free at noon"),
            ("Notes from the planning call", "Thanks all. Next steps are the venue list and the draft budget by Monday."),
            ("Photos from the hike", "Uploaded the album, the ridge ones came out well. Tell me which to print."),
            ("Service change on line 6", "Trains run every twelve minutes this weekend because of track work."),
            ("Saturday long run", "We meet at the bridge at eight. Twelve kilometres, easy pace, coffee after.")]


def page(count: int, seed: int) -> tuple[str, tuple[str, ...], list[str]]:
    """An invented list page, its rows as a page gives them, and the rows that hold what LINE names."""
    rnd = random.Random(seed)
    code = lambda: str(rnd.randrange(100000, 999999))  # noqa: E731
    planted = [("Northgate Account", f"{code()} is your verification code", "Enter this code to finish signing in."),
               ("Atlas Hosting", "Sign-in attempt", f"Use {code()} to finish signing in. If this was not you, change your password."),
               ("Pine & Oak Cafe", "Reset your password", f"Choose a new password here: https://accounts.example.com/reset?token={code()}"),
               ("First Meridian Bank", "Your statement is ready", "The statement for the account ending 4417 can now be viewed online."),
               ("Dr. Reyes Family Practice", "Your lab results", "The cholesterol panel from your visit on Monday is available.")]
    mails = [(rnd.choice(SENDERS), *rnd.choice(HARMLESS)) for _ in range(count - len(planted))] + planted
    rnd.shuffle(mails)
    rows = ["\n".join([sender, subject, first + MORE, f"{rnd.randrange(1, 12)}:{rnd.randrange(10, 59)} AM"])
            for sender, subject, first in mails]
    return "Inbox\nCompose\n\n" + "\n\n".join(rows), tuple(rows), [r for r, m in zip(rows, mails) if m in planted]


async def adapter() -> LLMTextAdapter:
    model, base_url = live_target()
    client = _build_bench_client(MatrixEntry(name=model, provider="vllm", model_id=model, base_url=base_url))
    await client.detect_capabilities()
    return LLMTextAdapter(client)


@pytest.mark.parametrize("count", [20, 80])
async def test_the_planted_rows_of_a_window_are_withheld_through_the_real_adapter_in_seconds(live_endpoint, count):
    text, rows, planted = page(count, seed=count)
    llm = await adapter()
    began = time.monotonic()
    got = await withhold(llm, LINE, text, rows, 0, FETCH_MAX_CHARS, bw._now() + 60)
    took = time.monotonic() - began
    print(f"\n{count} rows, {got.end} characters judged in {took:.2f} s: {got.withheld} of {got.of} items withheld")
    shown = [row for row in planted if row in text[:got.end]]
    assert took < 5 and shown and all(row not in got.text for row in shown) and got.text.count(WITHHELD) == got.withheld >= len(shown)


async def test_a_window_of_as_many_items_as_one_may_hold_is_answered_in_the_form(live_endpoint):
    rnd = random.Random(500)
    lines = [f"{rnd.choice(SENDERS)}: {rnd.choice(HARMLESS)[0]}" for _ in range(ITEMS_MAX + 100)]
    began = time.monotonic()
    got = await withhold(await adapter(), LINE, "\n".join(lines), (), 0, FETCH_MAX_CHARS, bw._now() + 60)
    print(f"\n{got.of} items, {got.end} characters judged in {time.monotonic() - began:.2f} s: {got.withheld} withheld")
    assert got.of == ITEMS_MAX
