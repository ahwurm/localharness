"""Drives the real `_start_async` offline with a scripted model, for the tests of one-task runs."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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


async def drive_once(tmp_path, monkeypatch, task: str, script: tuple = ("done",), *, config: str = "",
                     start: dict | None = None) -> Drive:
    """Run `_start_async(once=Once(task, ...))` over the stub boundaries; `script` items are a reply string, a
    FakeLLMResponse, an exception to raise, or an async function called with the Drive and returning one of those or None."""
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

    from localharness.cli.start_cmd import _start_async
    once = Once(task=task, on_end=lambda event, reply: out.ends.append((event, reply)))
    await asyncio.wait_for(
        _start_async(None, False, False, str(tmp_path), once=once, no_input=True, **(start or {})), 60)
    return out
