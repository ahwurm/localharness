"""Drives the real `_start_async` offline with a scripted model, for the tests of one-task runs."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from localharness.cli.repl import Once, OrchestratorREPL
from tests.conftest import FakeLLMResponse
from tests.integration.test_guardrails_from_global_dir_e2e import _let_the_stub_tokenizer_run_a_turn
from tests.integration.test_workspace_cli_surface_e2e import _offline_provider
from tests.unit.test_start_cmd import _capture_start_console, _stub_start_boundaries


@dataclass
class Drive:
    config_dir: Path
    ends: list = field(default_factory=list)
    events: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    buses: list = field(default_factory=list)

    @property
    def bus(self) -> Any:
        return self.buses[0]


def offline_session(tmp_path, monkeypatch, script: tuple = ("done",), *, config: str = "",
                    fail_fast: bool = False) -> Drive:
    """Stub every boundary of `_start_async` under `tmp_path`; `script` items are a reply string, a FakeLLMResponse,
    an exception to raise, or an async function called with the Drive and returning one of those or None.
    `fail_fast` makes a scripted connection failure end the turn at once instead of waiting for the server."""
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir(exist_ok=True)
    project.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_DIR", str(tmp_path))
    monkeypatch.chdir(project)
    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=OrchestratorREPL.run)
    _offline_provider(tmp_path)
    if config:
        with (tmp_path / "config.yaml").open("a", encoding="utf-8") as f:
            f.write(config)
    if fail_fast:
        path = tmp_path / "config.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg["provider"]["reconnect_wait_seconds"] = 0
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        monkeypatch.setattr("localharness.provider.client._QUEUE_VISIBILITY_SECONDS", 0)
    _let_the_stub_tokenizer_run_a_turn(monkeypatch)
    _capture_start_console(monkeypatch)

    out = Drive(tmp_path)
    items = list(script)

    async def model(self, messages, tools=None, on_token=None, **_):
        out.calls.append(messages)
        item = items.pop(0) if len(items) > 1 else items[0]
        if callable(item):
            item = await item(out)
        if isinstance(item, BaseException):
            raise item
        if item is None:
            item = "done"
        return (FakeLLMResponse(content=item) if isinstance(item, str) else item), None

    monkeypatch.setattr("localharness.provider.client.LLMClient.stream_complete", model)

    from localharness.core.bus import EventBus
    real_publish = EventBus.publish

    async def publish(self, event):
        if self not in out.buses:
            out.buses.append(self)
        out.events.append(event)
        return await real_publish(self, event)

    monkeypatch.setattr(EventBus, "publish", publish)
    monkeypatch.setattr("localharness.cli.run_cmd.pin_logging_to_stderr", lambda: None)
    return out


async def drive_once(tmp_path, monkeypatch, task: str, script: tuple = ("done",), *, config: str = "",
                     start: dict | None = None) -> Drive:
    """Run `_start_async(once=Once(task, ...))` over `offline_session`."""
    out = offline_session(tmp_path, monkeypatch, script, config=config)
    from localharness.cli.start_cmd import _start_async
    once = Once(task=task, on_end=lambda event, reply: out.ends.append((event, reply)))
    await asyncio.wait_for(
        _start_async(None, False, False, str(tmp_path), once=once, no_input=True, **(start or {})), 60)
    return out


def invoke_run(tmp_path, monkeypatch, argv: list[str], script: tuple = ("done",), *, config: str = "",
               fail_fast: bool = False, **invoke):
    """`localharness run <argv> --config-dir <tmp_path>` through the CLI over `offline_session`."""
    from typer.testing import CliRunner

    from localharness.cli.app import app
    offline_session(tmp_path, monkeypatch, script, config=config, fail_fast=fail_fast)
    return CliRunner().invoke(app, ["run", *argv, "--config-dir", str(tmp_path)], **invoke)
