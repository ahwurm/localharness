"""A background Discord session runs its agent's schedule through the real start over the stand-in."""
from __future__ import annotations

import asyncio
import re
import types
from datetime import UTC, datetime, timedelta

import yaml

from localharness.agent.loop import _ACT_GUARD_NUDGE
from localharness.cli.schedule import CHANGED_LINE, UNAPPROVED_LINE, Keeper, Record, approval_digest, late_line, read_records, record_key, write_approvals, write_records
from localharness.config.loader import ConfigLoader
from tests.conftest import FakeLLMResponse
from tests.dispatch_support import at_a_terminal, install_fake_discord, isolate_discord_env
from tests.integration.test_dispatch_background_start_e2e import SETTINGS, START_LINES_TO_OWNER, _wait_for
from tests.integration.test_guardrails_from_global_dir_e2e import _let_the_stub_tokenizer_run_a_turn
from tests.integration.test_workspace_cli_surface_e2e import _DISCARD_URL, _offline_provider
from tests.unit.test_start_cmd import _capture_start_console, _stub_start_boundaries

CRON, TASK = "0 0 1 1 *", "Say what day it is"
REPLY = "It is Thursday."
SCHEDULE = {"cron": CRON, "timezone": "UTC", "task": TASK}
NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
THIS_YEAR = datetime(NOW.year, 1, 1, tzinfo=UTC)


def _only(cfg, name="orchestrator"):
    return next(iter(read_records(cfg, name).values()), None)


def _agent(cfg, name, schedule=None):
    (cfg / "agents").mkdir(exist_ok=True)
    data = {"name": name, "role": "General-purpose assistant", "model": "inherit", **({"schedule": schedule} if schedule else {})}
    (cfg / "agents" / f"{name}.yaml").write_text(yaml.dump(data))


def _approve(cfg, name="orchestrator", *, record=False):
    write_approvals(cfg, name, [approval_digest(ConfigLoader(config_dir=cfg, local_config_dir=None).load_agent(name).schedule[0])])
    if record:
        write_records(cfg, name, [Record(record_key(CRON, "UTC"), NOW - timedelta(days=400), None, None)])


def _arrange(tmp_path, monkeypatch, *, terminal=False, fail_on=None):
    """The stand-in, the stubbed boundaries and the model; `w.script` is what feeds each start."""
    isolate_discord_env(monkeypatch, tmp_path)
    monkeypatch.setitem(Keeper.__init__.__kwdefaults__, "now", lambda: NOW)
    monkeypatch.setattr("localharness.cli.repl.late_line", lambda due, now: late_line(due, NOW))
    w = types.SimpleNamespace(fake=install_fake_discord(monkeypatch), cfg=tmp_path, script=None, repl=None,
                              user=[], dues=[], probes=[])
    if terminal:
        at_a_terminal(monkeypatch)
    from localharness.cli.repl import OrchestratorREPL
    from localharness.plugins import resolve

    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda e: True)
    real_run = OrchestratorREPL.run

    async def feeder(repl):
        await _wait_for(lambda: w.fake.client is not None and "on_message" in w.fake.client.events,
                        "the channel to register its gateway handlers")
        await w.script(repl)

    async def run(self):
        w.repl = self
        feed = asyncio.ensure_future(feeder(self))
        try:
            await real_run(self)
        finally:
            feed.cancel()

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=run)
    _offline_provider(tmp_path)
    with (tmp_path / "config.yaml").open("a", encoding="utf-8") as f:
        f.write(SETTINGS)
    _let_the_stub_tokenizer_run_a_turn(monkeypatch)
    _capture_start_console(monkeypatch)

    async def model(self, messages, tools=None, on_token=None, **_):
        text = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        if text == _ACT_GUARD_NUDGE:
            return FakeLLMResponse(content="CONFIRMED"), None
        w.user.append(text)
        w.dues.append(w.repl._channel._due)
        if w.user[-1] == fail_on:
            from localharness.provider.client import ProviderError
            raise ProviderError("the model server dropped the connection")
        return FakeLLMResponse(content=REPLY), None

    async def wait_ready(*args, **kwargs):
        w.probes.append((args, kwargs))
        return []

    monkeypatch.setattr("localharness.provider.client.LLMClient.stream_complete", model)
    monkeypatch.setattr("localharness.provider.server.wait_ready", wait_ready)
    return w


async def _start(tmp_path):
    from localharness.cli.start_cmd import _start_async
    await asyncio.wait_for(_start_async(None, False, False, str(tmp_path), channel_mode="discord"), 60)


def _owner(w):
    return [r[2] for r in w.fake.log if r[:2] == ("send", "c10042")]


async def test_a_background_session_runs_a_missed_due_once_and_a_restart_runs_none(tmp_path, monkeypatch):
    w = _arrange(tmp_path, monkeypatch)
    _agent(tmp_path, "orchestrator", SCHEDULE)
    _approve(tmp_path, record=True)
    seeded = _only(tmp_path)

    async def first(repl):
        w.keeper = repl._keeper
        await _wait_for(lambda: ("send", "c10042", REPLY) in w.fake.log, "the scheduled reply to reach the owner")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = first
    await _start(tmp_path)
    assert isinstance(w.keeper, Keeper)
    assert w.user == [TASK] and w.dues == [THIS_YEAR] and str(w.dues[0].tzinfo) == "UTC"
    record = _only(tmp_path)
    assert record.last_due == THIS_YEAR and record.fired_at is not None and record.armed_at == seeded.armed_at
    (args, kwargs), = w.probes
    assert args == (_DISCARD_URL,) and (kwargs["timeout_seconds"], kwargs["poll_seconds"], kwargs["liveness"]) == (5, 1.0, True)
    assert not [r for r in w.fake.log if r[:2] == ("send", "c7")]
    owner = _owner(w)
    assert owner[owner.index(REPLY) - 1] == "Scheduled for 2026-01-01 00:00, ran 2026-12-03 12:00 (UTC)."

    w.keeper._lock.close()
    w.repl._channel._lock.close()
    hello = w.fake.message(42, 7, "hello")

    async def second(repl):
        w.keeper = repl._keeper
        await w.fake.deliver(hello)
        await _wait_for(lambda: ("send", "c7", REPLY) in w.fake.log, "the reply to hello")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = second
    await _start(tmp_path)
    assert w.keeper._lock is not None
    assert w.user == [TASK, "hello"] and len(w.probes) == 1
    assert _only(tmp_path) == record
    w.keeper._lock.close()


async def test_a_session_a_person_started_keeps_no_schedule(tmp_path, monkeypatch):
    w = _arrange(tmp_path, monkeypatch, terminal=True)
    _agent(tmp_path, "orchestrator", SCHEDULE)
    _approve(tmp_path)
    hello = w.fake.message(42, 7, "hello")

    async def script(repl):
        w.keeper = repl._keeper
        await w.fake.deliver(hello)
        await _wait_for(lambda: ("send", "c7", REPLY) in w.fake.log, "the reply to hello")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = script
    await _start(tmp_path)
    assert w.keeper is None and w.user == ["hello"] and w.probes == []
    assert sorted(p.name for p in (tmp_path / "schedule").iterdir()) == ["orchestrator.approved"]
    ack = ("react", f"m{hello.id}", "✅")
    assert [r for r in w.fake.log[:w.fake.log.index(ack)] if r[1] == "c10042"] == []


async def test_a_schedule_on_another_agent_file_keeps_none(tmp_path, monkeypatch):
    w = _arrange(tmp_path, monkeypatch)
    _agent(tmp_path, "orchestrator")
    _agent(tmp_path, "helper", SCHEDULE)
    _approve(tmp_path, "helper")
    hello = w.fake.message(42, 7, "hello")

    async def script(repl):
        w.keeper = repl._keeper
        await w.fake.deliver(hello)
        await _wait_for(lambda: ("send", "c7", REPLY) in w.fake.log, "the reply to hello")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = script
    await _start(tmp_path)
    assert w.keeper is None and w.user == ["hello"] and w.probes == []
    assert sorted(p.name for p in (tmp_path / "schedule").iterdir()) == ["helper.approved"]
    ack = ("react", f"m{hello.id}", "✅")
    assert [r for r in w.fake.log[:w.fake.log.index(ack)] if r[1] == "c10042"] == START_LINES_TO_OWNER


async def test_a_schedule_not_approved_as_it_stands_is_said_to_the_owner_at_the_first_tick(tmp_path, monkeypatch):
    w = _arrange(tmp_path, monkeypatch)
    _agent(tmp_path, "orchestrator", SCHEDULE)

    async def script(repl):
        await _wait_for(lambda: CHANGED_LINE in _owner(w), "the schedule-changed line to reach the owner")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = script
    await _start(tmp_path)
    assert w.user == [] and w.probes == [] and not [r for r in w.fake.log if r[:2] == ("send", "c7")]
    assert _only(tmp_path) is None


async def test_a_failed_scheduled_run_reaches_the_owner_and_is_not_retried(tmp_path, monkeypatch):
    from localharness.cli.repl import OrchestratorREPL

    w = _arrange(tmp_path, monkeypatch, fail_on=TASK)
    _agent(tmp_path, "orchestrator", SCHEDULE)
    _approve(tmp_path, record=True)
    started, real = [], OrchestratorREPL._start_user_turn

    async def spy(self, text, *args, **kwargs):
        started.append(text)
        return await real(self, text, *args, **kwargs)

    monkeypatch.setattr(OrchestratorREPL, "_start_user_turn", spy)

    async def script(repl):
        w.keeper = repl._keeper
        await _wait_for(lambda: any(line.startswith("❌") for line in _owner(w)), "the error to reach the owner")
        await w.fake.deliver(w.fake.message(42, 7, "hello"))
        await _wait_for(lambda: ("send", "c7", REPLY) in w.fake.log, "the reply to hello")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = script
    await _start(tmp_path)
    owner = _owner(w)
    assert re.fullmatch(r"Scheduled for \d{4}-01-01 00:00, ran .*", owner[1]) and owner[2].startswith("❌") and len(owner) == 3
    assert "the model server dropped the connection" in owner[2]
    assert started == [TASK, "hello"] and w.user == [TASK, "hello"]
    assert _only(tmp_path).last_due == THIS_YEAR
    w.keeper._lock.close()


MORNING = {"cron": "0 0 1 1 *", "timezone": "UTC", "task": "Give the morning brief."}
EVENING = {"cron": "0 6 1 1 *", "timezone": "UTC", "task": "Wrap up the day's mail."}


def _approve_entries(cfg, approved, seeded, name="orchestrator"):
    from localharness.config.models import ScheduleConfig

    write_approvals(cfg, name, [approval_digest(ScheduleConfig(**e)) for e in approved])
    write_records(cfg, name, [Record(record_key(e["cron"], "UTC"), NOW - timedelta(days=400), None, None) for e in seeded])


async def test_two_entries_missed_run_in_order_and_a_restart_runs_none(tmp_path, monkeypatch):
    w = _arrange(tmp_path, monkeypatch)
    _agent(tmp_path, "orchestrator", [MORNING, EVENING])
    _approve_entries(tmp_path, [MORNING, EVENING], [MORNING, EVENING])

    async def first(repl):
        w.keeper = repl._keeper
        await _wait_for(lambda: _owner(w).count(REPLY) == 2, "both scheduled replies to reach the owner")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = first
    await _start(tmp_path)
    assert w.user == [MORNING["task"], EVENING["task"]]
    assert [d.isoformat() for d in w.dues] == ["2026-01-01T00:00:00+00:00", "2026-01-01T06:00:00+00:00"]
    table = read_records(tmp_path, "orchestrator")
    assert sorted(r.last_due.hour for r in table.values()) == [0, 6]

    w.keeper._lock.close()
    w.repl._channel._lock.close()

    async def second(repl):
        w.keeper = repl._keeper
        await w.fake.deliver(w.fake.message(42, 7, "hello"))
        await _wait_for(lambda: ("send", "c7", REPLY) in w.fake.log, "the reply to hello")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = second
    await _start(tmp_path)
    assert w.user == [MORNING["task"], EVENING["task"], "hello"]
    w.keeper._lock.close()


async def test_a_changed_second_entry_waits_and_the_first_still_runs(tmp_path, monkeypatch):
    w = _arrange(tmp_path, monkeypatch)
    moved = {**EVENING, "cron": "0 12 1 1 *"}
    _agent(tmp_path, "orchestrator", [MORNING, moved])
    _approve_entries(tmp_path, [MORNING, EVENING], [MORNING, EVENING])

    async def script(repl):
        w.keeper = repl._keeper
        await _wait_for(lambda: REPLY in _owner(w) and UNAPPROVED_LINE.format(cron="0 12 1 1 *", zone="UTC") in _owner(w),
                        "the first run and the changed line to reach the owner")
        await w.fake.deliver(w.fake.message(42, 7, "/quit"))

    w.script = script
    await _start(tmp_path)
    assert w.user == [MORNING["task"]] and EVENING["task"] not in w.user
    assert _owner(w).count(UNAPPROVED_LINE.format(cron="0 12 1 1 *", zone="UTC")) == 1
    w.keeper._lock.close()
