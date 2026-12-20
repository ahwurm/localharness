"""`localharness plugins pair dispatch`: the owner offered first, the one-time code second, the write, the refusals.

Direct tests drive `pairing.run` with a recording stand-in for discord.py; the command's own tests run the
verb through the CLI with a scripted answer. Nothing here reaches Discord."""
from __future__ import annotations

import asyncio
import io
import os
import re
import sys
from types import SimpleNamespace

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from localharness.channels.errors import ChannelStartError
from localharness.cli import interview, plugins_cmd
from localharness.cli.app import app
from localharness.core.bus import EventBus
from localharness.core.filelock import LockHeld, try_lock
from localharness.dispatch import pairing
from localharness.dispatch.adapters import discord as adapter
from localharness.dispatch.adapters.discord import INVITE_PERMISSIONS, DiscordAdapter
from localharness.dispatch.channel import LOCK_HELD_LINE
from localharness.dispatch.plugin import NOT_CONFIGURED_HINT, OWNER_LESS_LINE, PAIR_STEP
from localharness.plugins import discovery, resolve
from tests.dispatch_support import (BOT_USER_ID, build_dispatch_discord, install_fake_discord,
                                    isolate_discord_env)

runner = CliRunner()
TOKEN = "SENTINEL-pair-token-0123456789"
CODE_LINE = re.compile(r"as a direct message: ([A-Z0-9]{8})$")
CONFIG = {"version": "1", "provider": {"provider_type": "vllm", "base_url": "http://127.0.0.1:9/v1",
                                       "default_model": "test-model", "available_models": ["test-model"]}}
OWNER = "777"


@pytest.fixture
def world(tmp_path, monkeypatch):
    isolate_discord_env(monkeypatch, tmp_path)
    fake = install_fake_discord(monkeypatch)
    g = tmp_path / "g"
    g.mkdir()
    (g / "config.yaml").write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda e: True)
    monkeypatch.setattr(discovery, "discover", lambda global_config_dir: [])
    monkeypatch.setattr(pairing, "WINDOW_S", 0.3)
    monkeypatch.setattr(adapter, "APP_INFO_TIMEOUT_S", 0.2)
    return SimpleNamespace(fake=fake, g=g, tmp=tmp_path, project=project, monkeypatch=monkeypatch,
                           answers=[], asked=[], on_ask=None)


@pytest.fixture
def person(world):
    world.monkeypatch.setattr(plugins_cmd, "local_operator", lambda no_input: True)

    async def confirm(text, *, console, default, tail=""):
        world.asked.append((text, default))
        if world.on_ask is not None:
            world.on_ask()
        return world.answers.pop(0)

    world.monkeypatch.setattr(plugins_cmd, "confirm_line", confirm)
    return world


def overlay(world) -> dict:
    return yaml.safe_load((world.g / "overrides.yaml").read_text(encoding="utf-8"))


def allow_of(world) -> list[str]:
    stored = overlay(world)["dispatch"]["discord"]["allow"]
    return stored.split(",") if isinstance(stored, str) else stored


def put(world, *, token=TOKEN, allow=(), owner="", enabled=True) -> None:
    discord = {k: v for k, v in {"token": token, "allow": list(allow), "owner": owner}.items() if v}
    (world.g / "overrides.yaml").write_text(yaml.safe_dump({"dispatch": {"enabled": enabled, "discord": discord}}),
                                            encoding="utf-8")


def pair(world, *answers, args=("dispatch",)):
    world.answers[:] = answers
    return runner.invoke(app, ["plugins", "pair", *args, "--config-dir", str(world.g)])


def the_code(said) -> str | None:
    return next((m.group(1) for line in said if (m := CODE_LINE.search(line))), None)


async def drive(world, *, allowed=(), answers=(), deliver=None, enabled=True, configured_owner="",
                token=TOKEN, save=None, confirm=None, config_dir=None):
    """Run the flow to its end; `deliver(code)` is awaited once the code is on screen."""
    said, asked, saves, answers = [], [], [], list(answers)

    async def ask(text, default):
        asked.append((text, default))
        said.append("<asked>")
        return answers.pop(0)

    def store(new_id):
        saves.append(new_id)
        return pairing.Saved(world.tmp / "overrides.yaml", [*allowed, new_id])

    task = asyncio.ensure_future(pairing.run(
        token, list(allowed), configured_owner, enabled, config_dir or world.g, save or store,
        confirm or ask, said.append))
    while deliver is not None and not task.done() and the_code(said) is None:
        await asyncio.sleep(0.01)
    if deliver is not None and not task.done():
        await deliver(the_code(said))
    code = await asyncio.wait_for(task, 10)
    return SimpleNamespace(code=code, said=said, asked=asked, saves=saves, text="\n".join(said))


def team(world) -> None:
    world.fake.app_team = SimpleNamespace(id=1)


def sends(fake) -> list:
    return [r for r in fake.log if r[0] in ("send", "reply", "react", "edit")]


# ---- the code ------------------------------------------------------------------------------------

def test_code_alphabet_and_length():
    codes = {pairing.make_code() for _ in range(200)}
    assert len(pairing.ALPHABET) == 31 and not set("0O1IL") & set(pairing.ALPHABET)
    assert all(len(c) == 8 and set(c) <= set(pairing.ALPHABET) for c in codes) and len(codes) > 190
    accept = pairing.accepts("ABCD2345")
    assert accept("ABCD2345") and accept(" abcd2345\n") and not accept("ABCD2346") and not accept("ABCD234")
    assert not accept("ABCD23456") and not accept("hello abcd2345")


def test_a_non_ascii_message_is_not_a_code():
    accept = pairing.accepts("SSSSSSSS")
    assert accept("SSSSSSSS") and not accept("ſſſſſſſſ") and not accept("ßßßß")


# ---- the command and what it refuses -----------------------------------------------------

def test_pair_only_for_dispatch(person):
    put(person)
    result = pair(person, args=("memory",))
    assert result.exit_code == 2
    assert "Only dispatch can be paired: localharness plugins pair dispatch" in result.output
    command = plugins_cmd.plugins_pair
    assert command.__doc__.splitlines()[0].startswith("Add your Discord account to the allow list")
    import typer
    pair_command = typer.main.get_command(app).commands["plugins"].commands["pair"]
    assert {p.name for p in pair_command.params} == {"name", "config_dir"}


def test_pair_refused_without_a_terminal(world):
    put(world)
    result = pair(world)
    assert result.exit_code == 2
    assert "Pairing needs you at a terminal: run localharness plugins pair dispatch yourself." in result.output
    assert world.fake.client is None
    assert not (world.g / "dispatch").exists()
    assert overlay(world)["dispatch"]["discord"] == {"token": TOKEN}


def test_pair_refused_with_the_agent_marker(world, monkeypatch):
    from localharness.cli import workspace

    put(world)
    monkeypatch.setattr(workspace, "_stdin_is_a_terminal", lambda: True)
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: True)
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    result = pair(world)
    assert result.exit_code == 2
    assert "Pairing needs you at a terminal" in result.output
    assert world.fake.client is None and not (world.g / "dispatch").exists()
    monkeypatch.delenv("LOCALHARNESS_COMMIT")
    monkeypatch.setattr(plugins_cmd, "confirm_line", lambda *a, **k: asyncio.sleep(0, True))
    assert pair(world).exit_code == 0


def test_pair_needs_the_token(person):
    put(person, token="")
    result = pair(person)
    assert result.exit_code == 2
    assert "No bot token yet. Set it first: localharness plugins enable dispatch" in result.output
    assert person.fake.client is None


def test_pair_refuses_unreadable_settings_and_does_not_say_no_token(person):
    (person.g / "overrides.yaml").write_text(yaml.safe_dump({"dispatch": {"discord": {"nonsense": 1}}}),
                                             encoding="utf-8")
    result = pair(person)
    assert result.exit_code == 2
    assert "invalid settings" in result.output and "No bot token yet" not in result.output
    assert person.fake.client is None


def test_pair_names_the_extra_when_discord_py_is_missing(person, monkeypatch):
    put(person)
    monkeypatch.setitem(sys.modules, "discord", None)
    result = pair(person)
    assert result.exit_code == 2
    assert "uv sync --extra dispatch" in result.output


@pytest.mark.parametrize("path", ["success", "timeout", "login", "decline"])
def test_token_never_in_any_output(person, caplog, path):
    put(person)
    answers = [True] if path == "success" else [False]
    if path == "login":
        person.fake.login_error = RuntimeError(f"rejected {TOKEN} for good")
    if path == "timeout":
        team(person)
    caplog.set_level("DEBUG")
    result = pair(person, *answers)
    assert result.exit_code == {"success": 0, "timeout": 1, "login": 2, "decline": 1}[path], result.output
    everything = result.output + result.stderr_bytes.decode() + caplog.text + repr(person.fake.log)
    assert TOKEN not in everything


# ---- one client on one token --------------------------------------------------------------------

async def test_pair_refused_while_the_lock_is_held(world):
    held = try_lock(world.g / "dispatch" / "discord.lock")
    try:
        out = await drive(world)
    finally:
        held.close()
    assert out.code == 2 and world.fake.client is None
    assert out.said[0] == LOCK_HELD_LINE.format(channel="discord", pid=str(os.getpid()))
    assert "--autostart off" in out.said[0] and out.said[1] == pairing.WAY_BACK


async def test_an_unlockable_file_prints_its_line_and_no_way_back_line(world):
    (world.g / "dispatch" / "discord.lock").mkdir(parents=True)
    out = await drive(world)
    assert out.code == 2 and len(out.said) == 1
    assert "discord: cannot lock" in out.said[0] and pairing.WAY_BACK not in out.text


def test_the_lock_is_taken_in_the_config_dir_the_verb_was_given(person):
    put(person)
    held = []

    def probe():
        with pytest.raises(LockHeld):
            try_lock(person.g / "dispatch" / "discord.lock")
        held.append(True)

    person.on_ask = probe
    assert pair(person, True).exit_code == 0 and held
    try_lock(person.g / "dispatch" / "discord.lock").close()


@pytest.mark.parametrize("how", ["success", "decline", "timeout", "login", "interrupt", "cancelled"])
async def test_the_client_is_closed_and_the_lock_released_on_every_exit(world, how):
    async def stop(text, default):
        raise KeyboardInterrupt if how == "interrupt" else asyncio.CancelledError

    if how == "timeout":
        team(world)
    if how == "login":
        world.fake.login_error = RuntimeError("no")
    kw = {"answers": [True]} if how == "success" else {"answers": [False]}
    if how in ("interrupt", "cancelled"):
        kw = {"confirm": stop}
    out = await drive(world, **kw)
    assert out.code == {"success": 0, "decline": 1, "timeout": 1, "login": 2, "interrupt": 1, "cancelled": 1}[how]
    assert ("close", "client", "") in world.fake.log
    try_lock(world.g / "dispatch" / "discord.lock").close()
    if how in ("interrupt", "cancelled"):
        assert out.said[-1] == "Stopped. Nothing was written."


# ---- the owner first, then the code, and the window ---------------------------------------------

async def test_the_bots_owner_is_offered_first_and_no_code_is_shown(world):
    out = await drive(world, answers=[True])
    assert out.code == 0 and out.saves == [OWNER]
    assert the_code(out.said) is None and "send the bot this code" not in out.text
    assert not any(r[0] == "message" for r in world.fake.log) and sends(world.fake) == []
    assert out.said[0] == "Logged in as harnessbot#0."


async def test_a_no_to_the_owner_goes_on_to_the_code(world):
    async def deliver(code):
        await world.fake.deliver_dm(5, code, name="bee")

    out = await drive(world, answers=[False, True], deliver=deliver)
    assert out.code == 0 and out.saves == ["5"]
    assert out.asked[0][0] == "Allow @alex?" and out.asked[1][0] == "Allow @bee?"


async def test_a_no_to_the_owner_adds_no_line(world):
    async def deliver(code):
        pass

    out = await drive(world, answers=[False], deliver=deliver)
    before_code = out.said[:out.said.index(next(l for l in out.said if CODE_LINE.search(l)))]
    assert before_code[-1] == "<asked>" and out.code == 1


async def test_a_team_owned_app_goes_to_the_code(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(5, code)

    out = await drive(world, answers=[True], deliver=deliver)
    assert out.code == 0 and out.saves == ["5"] and len(out.asked) == 1


async def test_a_team_owned_app_says_why_there_is_a_code(world):
    team(world)
    out = await drive(world)
    assert pairing.TEAM_LINE in out.said
    assert out.said.index(pairing.TEAM_LINE) < out.said.index(next(l for l in out.said if CODE_LINE.search(l)))


@pytest.mark.parametrize("error, name", [(RuntimeError(TOKEN), "RuntimeError"), (KeyError("owner"), "KeyError"),
                                          (None, "TimeoutError")])
async def test_a_failed_application_info_goes_to_the_code(world, error, name):
    world.fake.app_info_error, world.fake.app_info_hangs = error, error is None
    out = await drive(world)
    assert out.code == 1 and f"Could not read the bot's owner from Discord ({name})." in out.said
    assert TOKEN not in out.text and out.asked == []


async def test_an_owner_already_allowed_is_not_asked_and_the_code_follows(world):
    async def deliver(code):
        await world.fake.deliver_dm(5, code, name="bee")

    out = await drive(world, allowed=[OWNER], answers=[True], deliver=deliver)
    assert "The bot's owner @alex is already allowed." in out.said
    assert any(l.startswith("To add another account, send the bot this code from it") for l in out.said)
    assert out.asked == [("Allow @bee?", False)] and out.saves == ["5"]


async def test_a_code_sender_already_allowed_is_not_asked(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(5, code, name="bee")

    out = await drive(world, allowed=["5"], deliver=deliver)
    assert out.code == 0 and out.asked == [] and out.saves == []
    assert "@bee (id 5) is already allowed. Nothing was written." in out.said


async def test_code_in_a_dm_selects_the_sender(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(5, code, name="bee", global_name="Bee")

    out = await drive(world, answers=[True], deliver=deliver)
    assert out.code == 0 and out.saves == ["5"]
    assert "Allowed @bee (id 5), in " in out.text


async def test_the_code_in_lower_case_selects_the_sender(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(5, f"  {code.lower()}\n", name="bee")

    assert (await drive(world, answers=[True], deliver=deliver)).saves == ["5"]


async def test_pair_client_requests_the_message_content_intent(world):
    await drive(world, answers=[True])
    assert ("connect", "client", "message_content=True") in world.fake.log


async def test_the_wait_starts_after_the_owner_step_and_a_missing_application_id_leaves_out_the_link(world):
    world.fake.application_id, world.fake.guilds[:] = None, []

    questions = []

    async def slow(text, default):
        questions.append(text)
        await asyncio.sleep(0.5)
        return len(questions) == 2

    async def deliver(code):
        await world.fake.deliver_dm(5, code, name="bee")

    out = await drive(world, confirm=slow, deliver=deliver, answers=[])
    assert "client_id" not in out.text and "None" not in out.text and "no server yet" not in out.text
    assert len(questions) == 2 and out.code == 0 and "send the bot this code" in out.text
    assert out.saves == ["5"]


async def test_the_code_in_a_server_channel_is_ignored(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver(world.fake.message(5, 123, code, name="bee"))

    out = await drive(world, deliver=deliver)
    assert out.code == 1 and out.asked == [] and out.saves == []


async def test_another_dm_gets_no_reply_and_is_not_shown(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(6, "my secret hello", name="mallory", global_name="Mal")

    out = await drive(world, deliver=deliver)
    assert sends(world.fake) == []
    assert "my secret hello" not in out.text and "mallory" not in out.text and "Mal" not in out.text
    assert out.code == 1


async def test_a_bot_author_and_the_bot_itself_are_ignored(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(5, code, bot=True)
        await world.fake.deliver_dm(BOT_USER_ID, code)

    out = await drive(world, deliver=deliver)
    assert out.code == 1 and out.asked == []


async def test_a_wrong_code_is_ignored(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(5, "ABCD" + ("2345" if code[4:] != "2345" else "6789"))

    out = await drive(world, deliver=deliver)
    assert out.code == 1 and out.asked == [] and sends(world.fake) == []


async def test_the_code_is_never_in_the_log_or_an_event(world, caplog):
    caplog.set_level("DEBUG")

    async def deliver(code):
        world.code = code
        await world.fake.deliver_dm(5, code)

    out = await drive(world, answers=[False, False], deliver=deliver)
    assert world.code not in caplog.text and world.code not in repr(world.fake.log)
    assert world.code not in repr(out.saves) and sum(world.code in l for l in out.said) == 1


async def test_the_code_is_new_each_run(world):
    team(world)
    codes = []
    for _ in range(2):
        codes.append(the_code((await drive(world)).said))
    assert codes[0] and codes[1] and codes[0] != codes[1]


async def test_window_end_writes_nothing(world):
    team(world)
    out = await drive(world)
    assert out.code == 1 and out.saves == [] and out.asked == []
    assert out.said[-1] == pairing.TIMED_OUT_IN_A_SERVER


async def test_a_suspend_ends_the_window(world, monkeypatch):
    team(world)
    clock = SimpleNamespace(wall=1000.0)
    monkeypatch.setattr(adapter, "time", SimpleNamespace(monotonic=lambda: 5.0, time=lambda: clock.wall))

    async def deliver(code):
        clock.wall += 1000
        await world.fake.deliver_dm(5, code, name="bee")

    out = await drive(world, answers=[True], deliver=deliver)
    assert out.code == 1 and out.saves == [] and out.asked == []


async def test_the_invite_prints_only_for_a_bot_in_no_server(world):
    team(world)
    in_one = await drive(world)
    world.fake.guilds[:] = []
    in_none = await drive(world)
    assert "client_id" not in in_one.text
    link = f"https://discord.com/oauth2/authorize?client_id=4242&scope=bot&permissions={INVITE_PERMISSIONS}"
    assert link in in_none.text and "permissions=101440" in in_none.text


async def test_the_timeout_line_names_the_invite_only_for_a_bot_in_no_server(world):
    team(world)
    world.fake.guilds[:] = []
    assert (await drive(world)).said[-1] == pairing.TIMED_OUT_NO_SERVER

    async def join(code):
        world.fake.guilds.append(object())

    assert (await drive(world, deliver=join)).said[-1] == pairing.TIMED_OUT_IN_A_SERVER


def test_invite_permissions_are_the_five_named_bits():
    view, send, react, attach, history = 1 << 10, 1 << 11, 1 << 6, 1 << 15, 1 << 16
    assert INVITE_PERMISSIONS == view | send | react | attach | history == 101440


# ---- what the person is shown -----------------------------------------------------------------

async def test_the_owner_is_shown_as_the_owner_and_not_as_having_sent_the_code(world):
    out = await drive(world, answers=[True])
    assert pairing.OWNER_NOTE in out.said and pairing.CODE_NOTE not in out.said


async def test_sender_is_shown_with_handle_id_and_name_in_that_order(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(5, code, name="bee", global_name="Bee")

    out = await drive(world, answers=[False], deliver=deliver)
    assert '@bee   id 5   shown as "Bee"' in out.said and pairing.CODE_NOTE in out.said
    assert pairing.OWNER_NOTE not in out.said


async def test_what_allowing_means_is_said_before_the_question(world):
    out = await drive(world, answers=[False])
    assert out.said.index(pairing.MEANING) < out.said.index("<asked>")
    assert "lets it drive the agent as you can at this terminal" in pairing.MEANING


async def test_the_first_account_with_the_code_is_the_one_shown(world):
    team(world)

    async def deliver(code):
        await world.fake.deliver_dm(5, code, name="first")
        await world.fake.deliver_dm(6, code, name="second")

    out = await drive(world, answers=[False], deliver=deliver)
    assert out.asked == [("Allow @first?", False)] and "second" not in out.text


async def test_decline_writes_nothing(world):
    out = await drive(world, answers=[False])
    assert out.code == 1 and out.saves == []


async def test_default_is_no(world):
    out = await drive(world, answers=[False])
    assert out.asked[0][1] is False


async def test_an_unknown_answer_asks_again(monkeypatch):
    lines = iter(["maybe", "perhaps", "n"])

    async def typed(text, *, console, default="", secret=False):
        return next(lines)

    monkeypatch.setattr(interview, "prompt_line", typed)
    assert await interview.confirm_line("Allow @a?", console=None, default=False) is False
    assert next(lines, "done") == "done"


@pytest.mark.parametrize("answer", [None, "interrupt"])
async def test_end_of_input_and_ctrl_c_write_nothing(world, answer):
    async def ask(text, default):
        if answer == "interrupt":
            raise KeyboardInterrupt
        return None

    out = await drive(world, confirm=ask, answers=[])
    assert out.saves == [] and out.code == 1 and the_code(out.said) is None


async def test_a_name_with_control_characters_or_markup_is_printed_clean(world):
    world.fake.bot_name = "bot [link=x]\n[/x]\x1b[2J"
    world.fake.app_owner = SimpleNamespace(id=777, name="[/x]\nfake: line", global_name="[conceal]\x07Al\nex",
                                           display_name="x")
    out = await drive(world, answers=[False])
    page = io.StringIO()
    console = Console(file=page, width=300, force_terminal=False)
    for line in out.said:
        assert "\n" not in line and "\x1b" not in line and "\x07" not in line
        console.print(line, soft_wrap=True)
    assert "[/x]" in page.getvalue() and "[conceal]" in page.getvalue()
    assert all("\n" not in text for text, _ in out.asked)
    assert "Logged in as bot [link=x] [/x]" in page.getvalue()


# ---- the write ---------------------------------------------------------------------------------

def test_yes_appends_to_the_machine_overlay(person):
    put(person, allow=["10"])
    result = pair(person, True)
    assert result.exit_code == 0, result.output
    assert allow_of(person) == ["10", OWNER]
    assert f"Allowed @alex (id {OWNER}), in {person.g / 'overrides.yaml'}." in result.output
    assert "Next: localharness start --channel discord" in result.output


def test_existing_entries_are_kept_and_an_id_is_not_added_twice(person):
    put(person, allow=["10"], owner="10")
    assert pair(person, True).exit_code == 0
    again = pair(person)
    assert allow_of(person) == ["10", OWNER]
    assert "The bot's owner @alex is already allowed." in again.output and again.exit_code == 1


def test_only_allow_changes(person):
    put(person, allow=["10"], owner="10")
    before = overlay(person)
    pair(person, True)
    after = overlay(person)
    assert after["dispatch"]["discord"].pop("allow") == f"10,{OWNER}"
    del before["dispatch"]["discord"]["allow"]
    assert after == before


def test_a_project_overlay_is_never_written(person):
    (person.project / ".localharness").mkdir()
    put(person)
    assert pair(person, True).exit_code == 0
    assert list(person.project.rglob("overrides.yaml")) == []


def test_second_pairing_appends_and_keeps_the_owner(person):
    put(person, allow=["10"], owner="10")
    result = pair(person, True)
    assert overlay(person)["dispatch"]["discord"]["owner"] == "10"
    assert OWNER_LESS_LINE not in result.output


def test_two_ids_without_an_owner_print_the_owner_line(person):
    put(person, allow=["10", "11"])
    owner_less = pair(person, True)
    assert "several accounts are allowed and none is the owner" in owner_less.output


def test_pair_works_while_the_plugin_is_off_and_says_so(person):
    put(person, enabled=False)
    result = pair(person, True)
    assert result.exit_code == 0
    assert pairing.OFF_LINE in result.output.replace("\n", " ") or "dispatch is off." in result.output
    assert "Next: localharness plugins enable dispatch" in result.output
    assert overlay(person)["dispatch"]["enabled"] is False


def test_the_list_is_read_again_after_the_yes(person):
    put(person, allow=["10", "11"])

    def remove_during_the_wait():
        data = overlay(person)
        data["dispatch"]["discord"]["allow"] = ["11"]
        (person.g / "overrides.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

    person.on_ask = remove_during_the_wait
    assert pair(person, True).exit_code == 0
    assert allow_of(person) == ["11", OWNER]


def test_an_id_added_during_the_wait_is_reported_as_already_allowed(person):
    put(person, allow=["10"])

    def add_during_the_wait():
        data = overlay(person)
        data["dispatch"]["discord"]["allow"] = ["10", OWNER]
        (person.g / "overrides.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

    person.on_ask = add_during_the_wait
    result = pair(person, True)
    assert result.exit_code == 0 and "is already allowed. Nothing was written." in result.output
    assert allow_of(person) == ["10", OWNER]


async def test_a_refused_write_exits_2_with_its_text(world):
    def refuse(new_id):
        raise pairing.Refused("Validation failed for dispatch: nope")

    out = await drive(world, answers=[True], save=refuse)
    assert out.code == 2 and out.said[-1] == "Validation failed for dispatch: nope"


# ---- exit codes and a failed login --------------------------------------------------------------

async def test_exit_codes(world):
    assert (await drive(world, answers=[True])).code == 0
    assert (await drive(world, answers=[False])).code == 1
    world.fake.login_error = RuntimeError("down")
    assert (await drive(world)).code == 2


@pytest.mark.parametrize("kind, line", [
    ("LoginFailure", "Login failed: the token was rejected. Set it again: localharness plugins enable dispatch"),
    ("PrivilegedIntentsRequired", "Login failed: the Message Content intent is off. Turn it on in the Discord "
                                  "Developer Portal, Bot page. (`start` needs it.)"),
    (None, "Login failed: RuntimeError: gateway down **********"),
])
async def test_login_failure_lines(world, kind, line):
    world.fake.login_error = (getattr(sys.modules["discord"], kind)(TOKEN) if kind
                              else RuntimeError(f"gateway down {TOKEN}"))
    out = await drive(world)
    assert out.code == 2 and out.said == [line] and TOKEN not in out.text


@pytest.mark.parametrize("kind, permanent", [("LoginFailure", True), ("PrivilegedIntentsRequired", True),
                                              (None, False)])
async def test_connect_keeps_its_login_wording(world, kind, permanent):
    world.fake.login_error = getattr(sys.modules["discord"], kind)(f"x {TOKEN}") if kind else RuntimeError(TOKEN)
    with pytest.raises(ChannelStartError) as err:
        await DiscordAdapter(token=TOKEN).connect(lambda m: None, lambda *a: None)
    assert str(err.value).startswith("Discord login failed — ") and TOKEN not in str(err.value)
    assert err.value.permanent is permanent


# ---- the start refusal is unchanged but for its words -----------------------------------------

async def test_start_still_refuses_an_empty_allowlist_and_drops_strangers(world):
    ch = build_dispatch_discord(EventBus(), allow=(), channels=(), ack="✅")
    with pytest.raises(ChannelStartError) as err:
        await ch.start()
    assert err.value.permanent and PAIR_STEP in str(err.value) and "refusing to listen to everyone" in str(err.value)
    ch = build_dispatch_discord(EventBus(), allow=["42"], channels=(), ack="✅")
    await ch.start()
    try:
        await world.fake.deliver(world.fake.message(99, 5, "hi", dm=True))
        await world.fake.deliver(world.fake.message(99, 5, "hi"))
        assert sends(world.fake) == []
    finally:
        await ch.stop()


# ---- the gate and the docs --------------------------------------------------------------------------

def test_security_names_pairing():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "SECURITY.md").read_text(encoding="utf-8")
    assert "`plugins pair dispatch` adds one account at a terminal" in text


def test_the_not_configured_hint_names_no_user_id():
    assert "user id" not in NOT_CONFIGURED_HINT
