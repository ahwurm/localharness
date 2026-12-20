"""52-03: the plugin setup step — the one `plugins enable NAME` runs on a terminal, and (in-session
mode) the one `/plugins enable NAME` runs between the two halves of a session's restart (52-06).

After the questions and the one write: the plugin's setup action (asked first when its manifest
sets a question), the doctor check whenever it declares questions or an action, then setup_help
and the coding-agent prompt — filled with the real values — only when that check is not clean,
and next_steps on every outcome. Without a terminal nothing is asked and nothing runs; the next
step names what to run on one.

Stubs are bundled-shaped plugins swapped into BUILTIN_PLUGINS; every run passes an explicit
--config-dir; gpu_name is patched in every test, so no test runs nvidia-smi. Plain `def` tests:
the step calls asyncio.run, and the suite's asyncio_mode would put an `async def` test inside a
running loop."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
import yaml
from pydantic import BaseModel, Field, field_validator
from rich.console import Console
from typer.testing import CliRunner

from localharness.cli import plugins_cmd
from localharness.cli.plugins_cmd import CONSENT, INSTALL_SKIPPED
from localharness.cli.app import app
from localharness.plugins import builtin, discovery, lifecycle, resolve, setup
from localharness.plugins.api import GLOBAL_ONLY, Check, Plugin, PluginManifest, SetupField
from localharness.plugins.setup import AGENT_PROMPT_LEAD
from tests.plugin_prompts import fake_prompts
from tests.unit.test_doctor_layer_report import _layout
from tests.unit.test_plugin_sections import _INFO_KEYS
from tests.unit.test_extra_install import SPEC, dist  # noqa: F401
from tests.unit.test_plugins_enable_setup import _CONFIG
from tests.unit.test_plugins_pass import CALLS as MOB_CALLS
from tests.unit.test_plugins_pass import DOWNLOAD, Mob, mobile  # noqa: F401

runner = CliRunner()
_REAL_BUILTINS = builtin.BUILTIN_PLUGINS
CALLS: list[str] = []          # every setup action that ran, by plugin name
ACT_READY = [False]            # act's thing is already there, as if fetched before this run
ACT_QUESTION = "Fetch the thing now (about 1 MB)?"


class UrlConfig(BaseModel):
    url: str = Field("", json_schema_extra=GLOBAL_ONLY)


class Act(Plugin):
    """fetches the thing"""

    manifest = PluginManifest(name="act", version="0.1.0", kind="tools", enabled_by_default=False,
                              setup_action=ACT_QUESTION, next_steps="Then: run the thing.",
                              agent_prompt="Set up the thing under {config_dir}.")

    def setup_action(self, ctx):
        CALLS.append("act")
        return [Check(name="act", status="pass", detail="fetched")]

    def doctor(self, ctx):  # passes once the thing is there: fetched now, or before this run
        return [Check(name="act", status="pass", detail="ready") if ACT_READY[0] or "act" in CALLS
                else Check(name="act", status="fail", detail="not fetched")]


class Quiet(Plugin):
    """sets itself up without asking"""

    manifest = PluginManifest(name="quiet", version="0.1.0", kind="tools", enabled_by_default=False)

    async def setup_action(self, ctx):
        CALLS.append("quiet")
        return [Check(name="quiet", status="pass", detail="done quietly")]

    def doctor(self, ctx):  # an action runs only while the check says it is needed
        return [Check(name="quiet", status="pass" if "quiet" in CALLS else "fail", detail="set up")]


class Boom(Plugin):
    """breaks while it sets up"""

    manifest = PluginManifest(name="boom", version="0.1.0", kind="tools", enabled_by_default=False)

    def setup_action(self, ctx):
        raise RuntimeError("boom")

    def doctor(self, ctx):
        return [Check(name="boom", status="fail", detail="not set up")]


class Pro(Plugin):
    """answers at an address"""

    manifest = PluginManifest(
        name="pro", version="0.1.0", kind="tools", enabled_by_default=False,
        setup=(SetupField(key="url", prompt="Server address", default="http://127.0.0.1:1"),),
        setup_help="PRO-HELP", agent_prompt="Run it at {url}. {machine} Done when it answers.")
    ConfigModel = UrlConfig

    async def configure(self, ctx):
        return "ready" if ctx.config.url else ("unconfigured", "pro.url")

    def doctor(self, ctx):
        url = ctx.config.url
        if url == "http://ok":
            return [Check(name="pro", status="pass", detail=f"answers at {url}")]
        return [Check(name="pro", status="fail", detail=f"no answer at {url}")]


class QuotingConfig(UrlConfig):
    @field_validator("url")
    @classmethod
    def _not_refused(cls, value: str) -> str:
        if "refuse" in value:
            raise ValueError(f"cannot reach {value!r}")
        return value


class Quote(Plugin):
    """refuses an address and quotes it back"""

    manifest = PluginManifest(
        name="quote", version="0.1.0", kind="tools", enabled_by_default=False,
        setup=(SetupField(key="url", prompt="Quote address", default="http://127.0.0.1:5"),))
    ConfigModel = QuotingConfig

    async def configure(self, ctx):
        return "ready" if ctx.config.url else ("unconfigured", "quote.url")


class Needx(Plugin):
    """needs an install extra nobody has"""

    manifest = PluginManifest(
        name="needx", version="0.1.0", kind="tools", enabled_by_default=False,
        requires_extra="nosuchextra", next_steps="NEEDX-NEXT",
        setup=(SetupField(key="url", prompt="Needx address", default="http://127.0.0.1:2"),))
    ConfigModel = UrlConfig


class Secty(Plugin):
    """sets two core settings under the section it claims"""

    manifest = PluginManifest(
        name="secty", version="0.1.0", kind="dev", sections=("proposer",), setup_help="SECTY-HELP",
        setup=(SetupField(key="proposer.base_url", prompt="Proposer address"),
               SetupField(key="proposer.model", prompt="Proposer model")))

    def doctor(self, ctx):
        return [Check(name="secty", status="skip", detail="not checked")]


class Kit(Plugin):
    """asks an address, then warms up"""

    manifest = PluginManifest(
        name="kit", version="0.1.0", kind="tools", enabled_by_default=False,
        setup=(SetupField(key="url", prompt="Kit address", default="http://127.0.0.1:3"),),
        setup_action="Warm it up now?")
    ConfigModel = UrlConfig

    def setup_action(self, ctx):
        CALLS.append("kit")
        return [Check(name="kit", status="pass", detail="warm")]

    def doctor(self, ctx):
        return [Check(name="kit", status="pass" if ctx.config.url == "http://ok" else "fail",
                      detail=f"at {ctx.config.url}")]


class Plain(Plugin):
    """has nothing to set up"""

    manifest = PluginManifest(name="plain", version="0.1.0", kind="tools", enabled_by_default=False)


class Reach(Plugin):
    """asks an address, looks at the far end while it sets up; its doctor stays offline (the
    shape of autoresearch: a proposer GET in the action, a configuration-only doctor)"""

    manifest = PluginManifest(
        name="reach", version="0.1.0", kind="tools", enabled_by_default=False,
        setup=(SetupField(key="url", prompt="Far address", default="http://127.0.0.1:4"),),
        setup_help="REACH-HELP", agent_prompt="Make {url} answer.")
    ConfigModel = UrlConfig

    async def configure(self, ctx):
        return "ready" if ctx.config.url else ("unconfigured", "reach.url")

    def setup_action(self, ctx):
        CALLS.append("reach")
        return [Check(name="reach-far", status="fail", detail=f"no answer from {ctx.config.url}")]

    def doctor(self, ctx):
        return [Check(name="reach", status="pass", detail=f"configured: {ctx.config.url}")]


OPT_ROWS: list[Check] = []     # what opt's check finds; empty = its one skipped row
OPT_ACTION: list[Check] = []   # what opt's setup action returns; empty = nothing to do yet


class Opt(Plugin):
    """asks an optional address; its check is skipped until something else has run first (the
    shape of web, "not enrolled yet" until `localharness mobile` first runs, and of autoresearch with
    no proposer, whose action then has nothing to look at)"""

    manifest = PluginManifest(
        name="opt", version="0.1.0", kind="tools", enabled_by_default=False,
        setup=(SetupField(key="url", prompt="Optional address"),),
        next_steps="OPT-NEXT", agent_prompt="Pair it under {config_dir}.")
    ConfigModel = UrlConfig

    def setup_action(self, ctx):
        return list(OPT_ACTION)

    def doctor(self, ctx):
        return list(OPT_ROWS) or [Check(name="opt", status="skip", detail="not paired yet")]


@pytest.fixture(autouse=True)
def bundled(monkeypatch):
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", (Act, Quiet, Boom, Pro, Needx, Secty, Kit, Plain, Opt, Quote))
    monkeypatch.setattr(discovery, "discover", lambda global_config_dir: [])
    monkeypatch.setenv("COLUMNS", "400")
    monkeypatch.setattr(plugins_cmd, "console", Console(width=400))
    monkeypatch.setattr(setup, "gpu_name", lambda: "NVIDIA GB10")
    CALLS.clear()
    ACT_READY[0] = False
    OPT_ROWS.clear()
    OPT_ACTION.clear()


@pytest.fixture
def g(tmp_path: Path) -> Path:
    g = tmp_path / "g"
    g.mkdir()
    (g / "config.yaml").write_text(yaml.safe_dump(_CONFIG), encoding="utf-8")
    return g


@pytest.fixture
def term(monkeypatch):
    """A terminal: `answers` are typed and `yes` given in order; every question is recorded. A
    question nobody scripted fails the test (pop from an empty list)."""
    t = SimpleNamespace(asked=[], confirmed=[], answers=[], yes=[])

    def prompt(text, default=None, **kw):
        t.asked.append((text, default))
        return t.answers.pop(0)

    def confirm(text, default=None, **kw):
        t.confirmed.append((text, default))
        return t.yes.pop(0)

    monkeypatch.setattr(plugins_cmd, "_stdin_is_a_terminal", lambda: True)
    fake_prompts(monkeypatch, prompt=prompt, confirm=confirm)
    return t


@pytest.fixture
def no_term(monkeypatch):
    def asked(*a, **kw):
        raise AssertionError("asked")
    monkeypatch.setattr(plugins_cmd, "_stdin_is_a_terminal", lambda: False)
    fake_prompts(monkeypatch, prompt=asked, confirm=asked)


def _enable(g: Path, *args: str):
    return runner.invoke(app, ["plugins", "enable", *args, "--config-dir", str(g)])


def _info(g: Path, *args: str):
    return runner.invoke(app, ["plugins", "info", *args, "--config-dir", str(g)])


def _in_order(output: str, *texts: str) -> None:
    at = [output.find(t) for t in texts]
    assert -1 not in at, [t for t, i in zip(texts, at) if i == -1]
    assert at == sorted(at), list(zip(texts, at))


# --- the setup action ------------------------------------------------------------------------------


def test_the_action_is_asked_first_then_runs_then_the_check(g, term) -> None:
    term.yes[:] = [True]
    result = _enable(g, "act")

    assert result.exit_code == 0, result.output
    assert term.confirmed == [(ACT_QUESTION, True)] and CALLS == ["act"]
    _in_order(result.output, "✓ act: fetched", "Checking it now:", "✓ act: ready", "  Then: run the thing.")


def test_no_to_its_question_skips_the_action_and_still_checks(g, term) -> None:
    term.yes[:] = [False]
    result = _enable(g, "act")

    assert result.exit_code == 0, result.output
    assert CALLS == [] and "✓ act: fetched" not in result.output
    _in_order(result.output, "Checking it now:", "✗ act: not fetched")


def test_an_action_without_a_question_runs_without_asking(g, term) -> None:
    result = _enable(g, "quiet")

    assert result.exit_code == 0, result.output
    assert term.confirmed == [] and CALLS == ["quiet"]
    _in_order(result.output, "✓ quiet: done quietly", "Checking it now:")  # rule e: an action, no fields


def test_an_action_that_raises_is_one_failing_row(g, term) -> None:
    result = _enable(g, "boom")

    assert result.exit_code == 0, result.output
    assert "✗ boom: its setup action raised RuntimeError: boom" in result.output


def test_without_a_terminal_no_action_runs_and_the_next_step_names_its_question(g, no_term) -> None:
    result = _enable(g, "act")

    assert result.exit_code == 0, result.output
    assert CALLS == [] and "Checking it now" not in result.output
    assert ("next step — run `localharness plugins enable act` on a terminal to answer: "
            f"{ACT_QUESTION}") in result.output
    assert "  Then: run the thing." in result.output


def test_a_plugin_with_nothing_to_set_up_gets_no_check_and_no_next_step(g, term) -> None:
    result = _enable(g, "plain")

    assert result.exit_code == 0, result.output
    assert "next step" not in result.output and "Checking it now" not in result.output


# --- the check, setup_help and the coding-agent prompt ----------------------------------------------


PROMPT_BAD = "Run it at http://bad. This machine reports NVIDIA GB10. Done when it answers."


def test_a_failing_check_prints_the_row_the_help_then_the_filled_prompt(g, term) -> None:
    term.answers[:] = ["http://bad"]
    result = _enable(g, "pro")

    assert result.exit_code == 0, result.output
    _in_order(result.output, "✗ pro: no answer at http://bad", "PRO-HELP", AGENT_PROMPT_LEAD, PROMPT_BAD)


def test_a_failing_action_row_counts_as_a_failing_check(g, term, monkeypatch) -> None:
    """Deferred item 4 (found by 52-05): a setup-action row that does not pass is a failing check,
    as a doctor row is — setup_help and the filled prompt print — even when the offline doctor check
    passes (autoresearch: the proposer does not answer, its configuration does)."""
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", (*builtin.BUILTIN_PLUGINS, Reach))
    term.answers[:] = ["http://far"]
    result = _enable(g, "reach")

    assert result.exit_code == 0, result.output
    assert CALLS == ["reach"]
    _in_order(result.output, "✗ reach-far: no answer from http://far", "Checking it now:",
              "✓ reach: configured: http://far", "REACH-HELP", AGENT_PROMPT_LEAD, "Make http://far answer.")


def test_a_passing_check_prints_no_help_and_no_prompt(g, term) -> None:
    term.answers[:] = ["http://ok"]
    result = _enable(g, "pro")

    assert result.exit_code == 0, result.output
    assert "✓ pro: answers at http://ok" in result.output
    assert "PRO-HELP" not in result.output and AGENT_PROMPT_LEAD not in result.output


def test_with_no_gpu_reported_the_prompt_has_no_machine_sentence(g, term, monkeypatch) -> None:
    monkeypatch.setattr(setup, "gpu_name", lambda: None)
    term.answers[:] = ["http://bad"]
    result = _enable(g, "pro")

    assert result.exit_code == 0, result.output
    assert "Run it at http://bad. Done when it answers." in result.output
    assert "This machine reports" not in result.output


def test_setup_help_prints_once_on_a_failing_check(g, term) -> None:
    term.answers[:] = ["http://bad"]
    result = _enable(g, "pro")

    assert result.output.count("PRO-HELP") == 1, result.output


def test_the_check_reads_what_was_just_written(g, term) -> None:
    """Its questions count as answered only when read through a NEW loader after the write:
    ConfigLoader caches its harness and raw sources, so the pre-write one still sees no proposer."""
    term.answers[:] = ["http://p/v1", "p-model"]
    result = _enable(g, "secty")

    assert result.exit_code == 0, result.output
    assert "Checking it now:" in result.output and "not checked" in result.output
    assert "SECTY-HELP" not in result.output


def test_a_prompt_without_machine_never_runs_gpu_name(g, term, monkeypatch) -> None:
    def ran():
        raise AssertionError("ran")
    monkeypatch.setattr(setup, "gpu_name", ran)
    wanted = f"Set up the thing under {g}."

    info = _info(g, "act")
    assert info.exit_code == 0, info.output
    assert wanted in info.output

    term.yes[:] = [False]
    result = _enable(g, "act")
    assert result.exit_code == 0, result.output
    _in_order(result.output, "✗ act: not fetched", AGENT_PROMPT_LEAD, wanted)


# --- next steps, on every outcome --------------------------------------------------------------------


def test_next_steps_print_after_a_passing_check(g, term) -> None:
    term.yes[:] = [True]
    assert "  Then: run the thing." in _enable(g, "act").output


def test_next_steps_print_after_a_failing_check(g, term) -> None:
    term.yes[:] = [False]
    result = _enable(g, "act")
    _in_order(result.output, "✗ act: not fetched", "  Then: run the thing.")


def test_next_steps_print_when_the_install_extra_is_missing(g, term) -> None:
    result = _enable(g, "needx")

    assert result.exit_code == 0, result.output
    assert term.asked == [] and "Checking it now" not in result.output
    _in_order(result.output, "needx is missing its install extra", "  NEEDX-NEXT")


def test_next_steps_print_without_a_terminal(g, no_term) -> None:
    assert "  Then: run the thing." in _enable(g, "act").output


# --- plugins info ----------------------------------------------------------------------------------


def test_info_ends_with_the_prompt_filled_with_the_stored_value_else_the_default(g, no_term) -> None:
    lines = _info(g, "pro").output.rstrip().splitlines()
    assert lines[-3:] == [AGENT_PROMPT_LEAD, "",
                          "  Run it at http://127.0.0.1:1. This machine reports NVIDIA GB10. Done when it answers."]

    assert _enable(g, "pro", "--set", "url=http://saved").exit_code == 0
    assert "  Run it at http://saved. This machine reports" in _info(g, "pro").output
    data = json.loads(_info(g, "pro", "--json").stdout)
    assert set(data) == _INFO_KEYS | {"sections"}


def test_a_filled_value_keeps_its_own_spaces(tmp_path, no_term) -> None:
    """The renderer squeezes the spaces a placeholder that renders empty leaves, never a value's
    own: a config folder whose name holds two spaces is printed as it is."""
    g = tmp_path / "My  Home"
    g.mkdir()
    (g / "config.yaml").write_text(yaml.safe_dump(_CONFIG), encoding="utf-8")
    assert f"Set up the thing under {g}." in _info(g, "act").output


# --- step_pending: does the step still have work? ---------------------------------------------------


def _write(g: Path, overrides: dict) -> None:
    (g / "overrides.yaml").write_text(yaml.safe_dump(overrides), encoding="utf-8")


def _pending(g: Path, name: str) -> bool:
    from localharness.config.loader import ConfigLoader
    from localharness.plugins.resolve import resolve

    loader = ConfigLoader(config_dir=g)
    resolution = resolve(loader)
    return asyncio.run(plugins_cmd.step_pending(resolution, loader, resolution.plan.entry(name),
                                                plugins_cmd._paths(loader, None)))


@pytest.mark.parametrize("name, overrides, ready, pending", [
    ("plain", {}, False, False),                                   # declares no step
    ("pro", {}, False, True),                                      # configure(): unconfigured
    ("pro", {"pro": {"url": "http://bad"}}, False, True),          # a failing check
    ("pro", {"pro": {"url": "http://ok"}}, False, False),          # a passing check
    ("secty", {}, False, True),                                    # skipped, a question unanswered
    ("secty", {"proposer": {"base_url": "http://p/v1", "model": "p-model"}}, False, False),  # all answered
    ("act", {}, False, True),                                      # an action, its check failing
    ("act", {}, True, False),                                      # an action, its check passing
], ids=["no-step", "unconfigured", "failing", "passing", "skip-unanswered", "skip-answered",
        "action-failing", "action-passing"])
def test_step_pending(g, name, overrides, ready, pending) -> None:
    _write(g, overrides)
    ACT_READY[0] = ready
    assert _pending(g, name) is pending


def test_step_pending_for_settings_that_do_not_validate_is_true(g) -> None:
    """Its settings are refused at load, so it has no settings to build a check from: not set up."""
    _write(g, {"pro": {"url": 3}})
    assert _pending(g, "pro") is True


# --- in-session mode (the /plugins restart, 52-06) ---------------------------------------------------


def _in_session(g: Path, name: str, on: bool = True):
    return plugins_cmd._switch(name, on, [], False, str(g), ask=True, in_session=True)


def test_in_session_a_configured_plugin_is_not_asked_again(g, term, capsys) -> None:
    _write(g, {"pro": {"url": "http://ok"}})
    outcome = _in_session(g, "pro")
    out = capsys.readouterr().out

    assert term.asked == [] and term.confirmed == []
    assert yaml.safe_load((g / "overrides.yaml").read_text()) == {"pro": {"url": "http://ok", "enabled": True}}
    assert f"✓ pro enabled in {g / 'overrides.yaml'}" in out.splitlines()
    assert "takes effect on the next" not in out
    _in_order(out, "Checking it now:", "✓ pro: answers at http://ok")
    assert outcome == plugins_cmd.StepOutcome(name="pro", on=True, failed_check="", stopped=False)


def test_in_session_an_unconfigured_plugin_is_asked_as_the_shell_asks(g, term, capsys) -> None:
    term.answers[:] = ["http://ok"]
    outcome = _in_session(g, "pro")

    assert term.asked == [("Server address", "http://127.0.0.1:1")]
    assert yaml.safe_load((g / "overrides.yaml").read_text()) == {"pro": {"enabled": True, "url": "http://ok"}}
    assert outcome.failed_check == "" and not outcome.stopped


def test_in_session_a_failing_check_is_returned(g, term, capsys) -> None:
    term.answers[:] = ["http://bad"]
    outcome = _in_session(g, "pro")

    assert outcome == plugins_cmd.StepOutcome(name="pro", on=True, failed_check="no answer at http://bad")
    assert AGENT_PROMPT_LEAD in capsys.readouterr().out


def test_in_session_a_configured_action_is_not_asked_or_run(g, term, capsys) -> None:
    ACT_READY[0] = True
    outcome = _in_session(g, "act")

    assert term.confirmed == [] and CALLS == []
    assert outcome.failed_check == ""


def test_the_shell_still_asks_every_question_with_the_stored_value(g, term) -> None:
    _write(g, {"pro": {"url": "http://ok"}})
    term.answers[:] = ["http://ok"]
    result = _enable(g, "pro")

    assert result.exit_code == 0, result.output
    assert term.asked == [("Server address", "http://ok")]
    assert "— takes effect on the next `localharness start`" in result.output


def test_the_shell_runs_no_action_for_a_configured_plugin_with_nothing_typed(g, term) -> None:
    ACT_READY[0] = True
    result = _enable(g, "act")

    assert result.exit_code == 0, result.output
    assert term.confirmed == [] and CALLS == []
    _in_order(result.output, "Checking it now:", "✓ act: ready")


def test_answers_written_this_run_run_the_action_of_a_configured_plugin(g, term) -> None:
    _write(g, {"kit": {"url": "http://ok"}})
    term.answers[:] = ["http://ok"]
    term.yes[:] = [True]
    result = _enable(g, "kit")

    assert result.exit_code == 0, result.output
    assert term.confirmed == [("Warm it up now?", True)] and CALLS == ["kit"]


def test_in_session_a_configured_plugin_with_questions_and_an_action_does_neither(g, term, capsys) -> None:
    _write(g, {"kit": {"url": "http://ok"}})
    outcome = _in_session(g, "kit")

    assert term.asked == [] and term.confirmed == [] and CALLS == []
    assert outcome.failed_check == ""


SKIPPED = Check(name="opt", status="skip", detail="not paired yet")


@pytest.mark.parametrize("rows, action, failed, skipped", [
    ([], [], "", "not paired yet"),
    ([SKIPPED, Check(name="opt-file", status="fail", detail="mode 644")], [], "mode 644", ""),
    ([], [Check(name="opt-far", status="fail", detail="no answer")], "no answer", ""),
    ([Check(name="opt-old", status="warn", detail="old"), SKIPPED], [], "", "not paired yet"),
], ids=["skipped", "a-failing-row-wins-after-a-skipped-one", "a-failing-action-row-wins",
        "a-warning-is-never-counted"])
def test_in_session_a_skipped_check_is_not_set_up_yet_and_only_a_failing_row_is_a_failed_check(
        g, term, capsys, rows, action, failed, skipped) -> None:
    """Deferred #23: a skipped row with its question left unanswered is a plugin that is not set up
    yet, not a failure. `skipped_check` carries it when no row failed; `failed_check` is the first
    row that failed, the doctor check's or the setup action's. The step itself prints as before:
    the coding-agent prompt on a check that is not clean, the next step on every outcome."""
    OPT_ROWS[:], OPT_ACTION[:] = rows, action
    term.answers[:] = [""]  # Enter at the optional question: nothing is written
    outcome = _in_session(g, "opt")

    assert outcome == plugins_cmd.StepOutcome("opt", True, failed_check=failed, skipped_check=skipped)
    assert yaml.safe_load((g / "overrides.yaml").read_text()) == {"opt": {"enabled": True}}
    _in_order(capsys.readouterr().out, "Checking it now:", AGENT_PROMPT_LEAD, "OPT-NEXT")


# --- session_step: never raises out of the restart ---------------------------------------------------


def test_session_step_ctrl_c_at_a_question_stops_the_step(g, monkeypatch, capsys) -> None:
    def prompt(*a, **kw):
        raise click.exceptions.Abort()
    monkeypatch.setattr(plugins_cmd, "_stdin_is_a_terminal", lambda: True)
    fake_prompts(monkeypatch, prompt=prompt)
    outcome = plugins_cmd.session_step(("enable", "pro"), str(g))

    assert "Stopped. Your conversation continues." in capsys.readouterr().out
    assert outcome == plugins_cmd.StepOutcome(name="pro", on=True, stopped=True)
    assert not (g / "overrides.yaml").exists()


def test_session_step_a_refusal_stops_the_step(g, term, capsys) -> None:
    term.answers[:] = ["http://p/v1", ""]  # half a proposer: refused, exit 2
    outcome = plugins_cmd.session_step(("enable", "secty"), str(g))

    captured = capsys.readouterr()
    assert "proposer.model: Field required" in " ".join(captured.err.split())
    assert "Stopped. Your conversation continues." in captured.out
    assert outcome == plugins_cmd.StepOutcome(name="secty", on=True, stopped=True)


def test_session_step_an_error_after_the_teardown_is_one_line(g, term, monkeypatch, capsys) -> None:
    _write(g, {"pro": {"url": "http://ok"}})

    def disk_full(path, data):
        raise OSError("disk full")
    monkeypatch.setattr(plugins_cmd, "atomic_write_overlay", disk_full)
    outcome = plugins_cmd.session_step(("enable", "pro"), str(g))

    assert "pro's setup hit an error: OSError: disk full. Your conversation continues." in capsys.readouterr().out
    assert outcome == plugins_cmd.StepOutcome(name="pro", on=True, stopped=True)


def test_session_step_an_error_line_shows_no_url_credential_and_no_escape(g, term, monkeypatch, capsys) -> None:
    _write(g, {"pro": {"url": "http://ok"}})

    def boom(path, data):
        raise OSError("down https://user:pw@h.test/x \x1b[31mred")
    monkeypatch.setattr(plugins_cmd, "atomic_write_overlay", boom)
    plugins_cmd.session_step(("enable", "pro"), str(g))
    out = capsys.readouterr().out

    assert "pro's setup hit an error: OSError: down https://h.test/x" in out
    assert "pw" not in out and "\x1b" not in out


def test_session_step_disable_writes_the_switch_off(g, term, capsys) -> None:
    _write(g, {"pro": {"url": "http://ok", "enabled": True}})
    outcome = plugins_cmd.session_step(("disable", "pro"), str(g))

    assert yaml.safe_load((g / "overrides.yaml").read_text())["pro"]["enabled"] is False
    assert outcome == plugins_cmd.StepOutcome(name="pro", on=False)
    assert term.asked == [] and term.confirmed == []


def test_session_step_an_enable_a_project_overrides_prints_the_line_and_writes_nothing(
        tmp_path, monkeypatch, fake_home, term, capsys) -> None:
    layout = _layout(tmp_path, monkeypatch, fake_home)
    (layout.ws_dir / "config.yaml").write_text("plain: {enabled: false}\n", encoding="utf-8")
    overlay = layout.global_dir / "overrides.yaml"
    overlay.write_text("act: {enabled: false}\n", encoding="utf-8")
    before = overlay.read_bytes()

    outcome = plugins_cmd.session_step(("enable", "plain"), None)

    assert (f"  note: this project turns it off ({layout.ws_dir / 'config.yaml'}) and that still wins — "
            "localharness plugins enable plain --workspace changes it") in capsys.readouterr().out.splitlines()
    assert overlay.read_bytes() == before
    assert term.asked == [] and term.confirmed == []
    assert outcome == plugins_cmd.StepOutcome(name="plain", on=True, stopped=True)


def _doctor_raises(monkeypatch, g: Path) -> None:
    real = lifecycle._doctor_row

    async def doctor_row(*a, **kw):
        if (g / "overrides.yaml").exists():
            raise RuntimeError("boom")
        return await real(*a, **kw)
    monkeypatch.setattr(lifecycle, "_doctor_row", doctor_row)


def test_session_step_a_probe_that_raises_is_a_failed_check_with_the_help(g, term, monkeypatch, capsys) -> None:
    _doctor_raises(monkeypatch, g)
    term.answers[:] = ["http://ok"]
    outcome = plugins_cmd.session_step(("enable", "pro"), str(g))

    assert outcome == plugins_cmd.StepOutcome(
        name="pro", on=True, failed_check="could not check it now: RuntimeError: boom")
    _in_order(capsys.readouterr().out, "Checking it now:", "✗ pro: could not check it now: RuntimeError: boom",
              "PRO-HELP", AGENT_PROMPT_LEAD)


def test_session_step_a_resolve_that_raises_after_the_write_is_the_same_failed_check(
        g, term, monkeypatch, capsys) -> None:
    real, calls = resolve.resolve, []

    def resolve_twice(*a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(*a, **kw)
    monkeypatch.setattr(resolve, "resolve", resolve_twice)
    term.answers[:] = ["http://ok"]
    outcome = plugins_cmd.session_step(("enable", "pro"), str(g))

    assert outcome == plugins_cmd.StepOutcome(
        name="pro", on=True, failed_check="could not check it now: RuntimeError: boom")
    _in_order(capsys.readouterr().out, "Checking it now:", "✗ pro: could not check it now: RuntimeError: boom",
              "PRO-HELP", AGENT_PROMPT_LEAD)
    assert yaml.safe_load((g / "overrides.yaml").read_text()) == {"pro": {"enabled": True, "url": "http://ok"}}


def test_session_step_a_refusal_quoting_a_credentialed_url_prints_it_stripped(g, term, capsys) -> None:
    term.answers[:] = ["https://user:pw@refuse.test"]
    outcome = plugins_cmd.session_step(("enable", "quote"), str(g))

    captured = capsys.readouterr()
    assert "https://refuse.test" in captured.err and "user:pw" not in captured.err + captured.out
    assert captured.out == "Stopped. Your conversation continues.\n"
    assert outcome == plugins_cmd.StepOutcome(name="quote", on=True, stopped=True)
    assert not (g / "overrides.yaml").exists()


# --- dispatch's step: the real bundled plugins ------------------------------------------------------

SENTINEL = "SENTINEL-DISPATCH-52"
DISPATCH_NEXT = "  Then start the Discord session: localharness start --channel discord"


@pytest.fixture
def real(monkeypatch, tmp_path):
    """The real bundled plugins; Discord's env sources and token file isolated; its extra present."""
    from localharness.plugins import resolve
    from tests.dispatch_support import isolate_discord_env

    isolate_discord_env(monkeypatch, tmp_path)
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", _REAL_BUILTINS)
    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda e: True)


@pytest.fixture
def typed(monkeypatch):
    """A terminal whose person types `answers`; each question is recorded with its keywords."""
    calls: list[tuple] = []
    answers: list[str] = []

    def prompt(text, default=None, **kw):
        calls.append((text, default, kw))
        return answers.pop(0)

    def confirm(*a, **kw):
        raise AssertionError("dispatch has no setup action to confirm")

    monkeypatch.setattr(plugins_cmd, "_stdin_is_a_terminal", lambda: True)
    fake_prompts(monkeypatch, prompt=prompt, confirm=confirm)
    return calls, answers


def _token_free(result) -> None:
    for where in (result.stdout, result.stderr, repr(result.exception)):
        assert SENTINEL not in where, where


def _dispatch_settings(g: Path):
    from localharness.config.loader import ConfigLoader
    from localharness.plugins.resolve import resolve
    return resolve(ConfigLoader(config_dir=g)).settings["dispatch"].config.discord


TOKEN_QUESTION = ("Discord bot token", "", {"hide_input": True, "show_default": False})
# Asked with a token stored: the question says Enter keeps it and how to clear it; nothing shows it.
STORED_TOKEN_QUESTION = ("Discord bot token [stored key kept — type none to clear, or paste a new one]",
                         "", {"hide_input": True, "show_default": False})


def test_dispatch_on_a_terminal_hides_the_token_and_passes_its_check(g, real, typed) -> None:
    calls, answers = typed
    answers[:] = [SENTINEL]
    typed_token = _enable(g, "dispatch")

    assert typed_token.exit_code == 0, typed_token.output
    _token_free(typed_token)
    assert calls == [TOKEN_QUESTION]
    assert yaml.safe_load((g / "overrides.yaml").read_text())["dispatch"]["discord"]["token"] == SENTINEL
    result = _enable(g, "dispatch", "--set", "discord.allow=123")

    assert result.exit_code == 0, result.output
    _token_free(result)
    assert _dispatch_settings(g).allow == ["123"]
    assert AGENT_PROMPT_LEAD not in result.output
    assert DISPATCH_NEXT in result.output


def test_a_token_typed_at_the_prompt_prints_no_help_block_and_names_pair(g, real, typed) -> None:
    from localharness.dispatch.plugin import DispatchPlugin, PAIR_STEP

    calls, answers = typed
    answers[:] = [SENTINEL]
    result = _enable(g, "dispatch")

    assert result.exit_code == 0, result.output
    _token_free(result)
    assert calls == [TOKEN_QUESTION]
    _in_order(result.output, "dispatch: Discord has no allowed account yet", PAIR_STEP, DISPATCH_NEXT)
    assert result.output.count(PAIR_STEP) == 1
    assert AGENT_PROMPT_LEAD not in result.output
    assert not any(line in result.output for line in DispatchPlugin.manifest.setup_help.splitlines())


def test_a_stored_secret_counts_as_answered(g, real) -> None:
    from localharness.plugins.api import SetupField

    assert _enable(g, "dispatch", "--set", f"discord.token={SENTINEL}").exit_code == 0
    resolution, loader, _ = plugins_cmd._resolve(str(g), json_output=False)
    entry = resolution.plan.entry("dispatch")
    secret, empty_secret, plain, empty_plain = (SetupField(key=k, prompt="q", secret=s) for k, s in (
        ("discord.token", True), ("discord.owner", True), ("discord.ack", False), ("discord.owner", False)))

    assert plugins_cmd._answered(resolution, loader, entry, secret)
    assert not plugins_cmd._answered(resolution, loader, entry, empty_secret)
    assert plugins_cmd._answered(resolution, loader, entry, plain)
    assert not plugins_cmd._answered(resolution, loader, entry, empty_plain)


def test_step_pending_is_false_for_a_stored_token_and_an_empty_list(g, real) -> None:
    assert _enable(g, "dispatch", "--set", f"discord.token={SENTINEL}").exit_code == 0

    said = asyncio.run(plugins_cmd.switch_decision("dispatch", True, frozenset({"dispatch"}), g, None))

    assert said == "dispatch is already on."


def test_dispatch_with_nothing_typed_prints_its_help_and_its_prompt(g, real, typed) -> None:
    from localharness.dispatch.plugin import DispatchPlugin

    _, answers = typed
    answers[:] = [""]
    result = _enable(g, "dispatch")

    assert result.exit_code == 0, result.output
    assert yaml.safe_load((g / "overrides.yaml").read_text()) == {"dispatch": {"enabled": True}}
    for line in DispatchPlugin.manifest.setup_help.splitlines():
        assert line in result.output, line
    _in_order(result.output, "dispatch: Discord not configured", AGENT_PROMPT_LEAD, "never print the token",
              DISPATCH_NEXT)


def test_a_stored_token_and_no_allow_asks_nothing_more_and_prints_no_help(g, real, typed) -> None:
    calls, answers = typed
    stored = _enable(g, "dispatch", "--set", f"discord.token={SENTINEL}")
    assert stored.exit_code == 0, stored.output
    _token_free(stored)
    answers[:] = [""]  # Enter: the stored token is kept, and nothing shows it
    result = _enable(g, "dispatch")

    assert result.exit_code == 0, result.output
    _token_free(result)
    assert calls == [STORED_TOKEN_QUESTION]
    assert yaml.safe_load((g / "overrides.yaml").read_text())["dispatch"]["discord"]["token"] == SENTINEL
    _in_order(result.output, "Discord has no allowed account yet", "localharness plugins pair dispatch", DISPATCH_NEXT)
    assert AGENT_PROMPT_LEAD not in result.output


def test_dispatch_without_its_extra_asks_nothing(g, real, term, monkeypatch) -> None:
    from localharness.plugins import resolve

    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda e: False)
    result = _enable(g, "dispatch")

    assert result.exit_code == 0, result.output
    assert term.asked == [] and "Checking it now" not in result.output
    _in_order(result.output, "dispatch is missing its install extra — install `localharness[dispatch]` to use it",
              DISPATCH_NEXT)


# --- session_step installs a missing extra after one consent, on a terminal only ----------------------


@pytest.fixture
def mob(monkeypatch, mobile, dist):  # noqa: F811
    """mob needs the mobile extra, which this distribution provides and the venv lacks until a faked install exits 0."""
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", (Mob,))
    MOB_CALLS.clear()
    return mobile


def _overlay(g: Path) -> dict:
    return yaml.safe_load((g / "overrides.yaml").read_text(encoding="utf-8"))


def test_session_step_installs_a_missing_extra_after_one_consent(g, term, mob, capsys) -> None:
    term.yes[:] = [True]
    term.answers[:] = ["http://box"]
    outcome = plugins_cmd.session_step(("enable", "mob"), str(g))
    out = capsys.readouterr().out

    assert term.confirmed == [("", True)] and term.asked == [("Address", "http://127.0.0.1:1")]
    assert len(mob.spawns) == 1 and mob.spawns[0][0][-1] == SPEC
    _in_order(out, CONSENT[0].format(names="mob"), "installing localharness[", "✓ mob enabled", "Checking it now:")
    assert out.count(DOWNLOAD) == 1 and MOB_CALLS == ["download"]
    assert _overlay(g) == {"mob": {"enabled": True, "url": "http://box"}}
    assert outcome == plugins_cmd.StepOutcome(name="mob", on=True)


def test_session_step_a_no_at_the_consent_writes_the_enable_and_stops(g, term, mob, capsys) -> None:
    term.yes[:] = [False]
    outcome = plugins_cmd.session_step(("enable", "mob"), str(g))
    out = capsys.readouterr().out

    assert out.count(INSTALL_SKIPPED[0].format(names="mob", why="")) == 1
    _in_order(out, INSTALL_SKIPPED[0].format(names="mob", why=""), "✓ mob enabled", "MOB-NEXT")
    assert mob.spawns == [] and term.asked == [] and MOB_CALLS == []
    assert _overlay(g) == {"mob": {"enabled": True}}
    assert outcome == plugins_cmd.StepOutcome(name="mob", on=True, stopped=True)


def test_session_step_ctrl_c_at_the_install_consent_writes_nothing(g, term, mob, capsys) -> None:
    term.yes[:] = [None]
    outcome = plugins_cmd.session_step(("enable", "mob"), str(g))

    assert "Stopped. Your conversation continues." in capsys.readouterr().out
    assert mob.spawns == [] and term.asked == [] and not (g / "overrides.yaml").exists()
    assert outcome == plugins_cmd.StepOutcome(name="mob", on=True, stopped=True)


def test_session_step_a_failed_install_writes_the_enable_and_stops(g, term, mob, capsys) -> None:
    mob.proc.code = 1
    term.yes[:] = [True]
    outcome = plugins_cmd.session_step(("enable", "mob"), str(g))

    assert "the install failed (exit 1" in capsys.readouterr().out
    assert term.asked == [] and _overlay(g) == {"mob": {"enabled": True}}
    assert outcome == plugins_cmd.StepOutcome(name="mob", on=True, stopped=True)


def test_session_step_without_a_terminal_spawns_nothing_and_asks_nothing(g, no_term, mob, capsys) -> None:
    outcome = plugins_cmd.session_step(("enable", "mob"), str(g))

    assert "mob is missing its install extra" in capsys.readouterr().out
    assert mob.spawns == [] and _overlay(g) == {"mob": {"enabled": True}}
    assert outcome == plugins_cmd.StepOutcome(name="mob", on=True)


def test_session_step_a_plugin_whose_extra_is_present_installs_nothing(g, term, mob, capsys) -> None:
    mob.installed = True
    term.answers[:] = ["http://box"]
    term.yes[:] = [True]
    outcome = plugins_cmd.session_step(("enable", "mob"), str(g))

    assert mob.spawns == [] and CONSENT[0].format(names="mob") not in capsys.readouterr().out
    assert term.confirmed == [(DOWNLOAD, True)] and not outcome.stopped
