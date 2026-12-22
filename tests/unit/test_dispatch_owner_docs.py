"""The changelog and the security notes say what a Discord session may send its owner."""

from __future__ import annotations

import re
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _text(name: str) -> str:
    return (_REPO / name).read_text(encoding="utf-8")


def test_changelog_says_a_late_line_goes_to_the_owner_with_the_cap_and_the_warning():
    unreleased = re.search(r"^## \[0\.30\.0\].*?(?=^## \[\d|\Z)", _text("CHANGELOG.md"), re.M | re.S).group(0)
    bullet = next(b for b in unreleased.split("\n- ") if "a line sent after its turn has ended" in b)
    for needle in ("owner's direct messages", "dropped and logged", "four messages a turn", "cut at <n> characters", "logged once a session"):
        assert needle in bullet


def test_security_notes_say_the_owner_is_machine_level_and_a_question_is_never_sent_first():
    text = _text("SECURITY.md")
    assert "The bot can message one account first, the owner." in text
    assert "The owner is set in machine-level config." in text
    assert "A question that holds a turn is never sent first." in text
    assert "\n- `dispatch.discord.owner`\n" in text and text.count("`dispatch.discord.owner`") >= 2


def test_the_dispatch_page_names_pairing_the_permissions_and_the_invite_number():
    from localharness.dispatch.adapters.discord import INVITE_PERMISSIONS

    page = _text("docs/plugins/dispatch.md")
    assert "localharness plugins pair dispatch" in page and f"permissions={INVITE_PERMISSIONS}" in page
    for permission in ("View Channel", "Send Messages", "Add Reactions", "Attach Files", "Read Message History"):
        assert permission in page


def test_the_dispatch_page_says_a_cut_code_block_is_closed_and_opened_again():
    assert ("replies in pieces of at most 2000 characters (when a piece ends inside a code block, the block is closed there "
            "and opened again, with its language, at the start of the next)") in _text("docs/plugins/dispatch.md")


def test_the_dispatch_page_states_the_quiet_entry_its_trade_and_its_residual():
    page = _text("docs/plugins/dispatch.md")
    for needle in (
        "    quiet: nothing\n",
        "If there is nothing the owner needs to be told, reply with exactly: nothing and nothing else.",
        "`Nothing.` and `\"nothing\"` match; `nothing to report` and a two-line reply do not",
        "The trade: you are not told every time, and you are not told when the model judges wrongly.",
        "A steered run is the residual.", "can make the calls the mode allows without a question",
        "every permission question, every refusal, every error", "The calls a mode allows are not announced.",
        "`last run: stayed quiet` or `last run: was sent to you`", "also covers an error and a failed run", "the last one decides the line",
        "scheduled run stayed quiet: cron=", "journalctl --user -u localharness-session-discord.service",
        "first line of the first reply that is sent", "A late run that ends in an error goes out without it.",
        "An older release refuses an agent file that holds `quiet`.",
    ):
        assert needle in page, needle


def test_security_notes_say_a_quiet_run_can_end_unseen():
    assert "A `quiet` entry's run can end unseen; `status` and the log show it ran." in _text("SECURITY.md")
