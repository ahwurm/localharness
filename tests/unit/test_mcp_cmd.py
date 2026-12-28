"""Spec 15 — `/mcp` slash command unit tests (tests/test_mcp_cmd.py).

Covers list (empty/configured/provenance/shadowing/untrusted), add (stdio
workspace/global, http, untrusted notice), edit (change + shadowing), test
connect (success/failure), remove (write + unregistration, not-found), and
secret masking.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from localharness.cli import mcp_cmd
from localharness.cli.workspace import machine_diff, uncovered, untrusted_remedy
from localharness.config import trust
from localharness.config.paths import WORKSPACE_DIR_NAME
from localharness.tools.mcp import MCPConnectionError


# --------------------------------------------------------------------------- fakes


class FakeChannel:
    """Scripted channel: read_input pops from `answers`; send_message records."""

    def __init__(self, answers=None):
        self.answers = list(answers or [])
        self.sent: list[tuple[str, dict]] = []
        self.prompts: list[str] = []

    async def read_input(self, prompt=""):
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    async def send_message(self, text, metadata=None):
        self.sent.append((text, metadata or {}))

    def all_text(self) -> str:
        return "\n".join(t for t, _ in self.sent)


class FakeRegistry:
    def __init__(self):
        self.registered: list[tuple] = []
        self.unregistered: list[tuple] = []

    async def register(self, tool, scope=None):
        self.registered.append((tool, scope))

    async def unregister(self, name, scope=None):
        self.unregistered.append((name, scope))


class FakeManager:
    def __init__(self, connected=(), clients=None):
        self._connected = list(connected)
        self._clients = dict(clients or {})
        self.said: dict[str, str] = {}
        self.sources: dict[str, tuple[str, str]] = {}

    @property
    def connected_servers(self):
        return self._connected

    def get_client(self, name):
        return self._clients.get(name)

    def add_client(self, name, client):
        self._clients[name] = client
        if name not in self._connected:
            self._connected.append(name)

    def remove_client(self, name):
        client = self._clients.pop(name, None)
        if name in self._connected:
            self._connected.remove(name)
        return client


def make_repl(workspace=None, config_dir=None, channel=None, manager=None,
              registry=None, agent_name="orchestrator"):
    agent = None
    if agent_name is not None:
        agent = SimpleNamespace(_config=SimpleNamespace(name=agent_name), _tools=registry)
    return SimpleNamespace(
        _workspace=workspace, _config_dir=config_dir, _agent=agent,
        _mcp_manager=manager, _channel=channel,
    )


def trust_workspace(monkeypatch):
    """Force the session's workspace to read as trusted so connect-path logic
    (test / hot-add) runs past the untrusted hard gate."""
    monkeypatch.setattr(mcp_cmd, "_workspace_trusted", lambda repl: True)


def operator(monkeypatch, channel):
    """A person at an interactive terminal: the channel says so, and so do stdin and stdout."""
    channel.local_operator = True
    monkeypatch.setattr(mcp_cmd, "local_operator", lambda no_input: True)


def write_agent(ws_or_dir: Path, name: str, servers: list[dict]) -> Path:
    path = Path(ws_or_dir) / "agents" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"name": name, "role": "R",
                        "tools": {"mcp_servers": servers}}),
        encoding="utf-8",
    )
    return path


def read_servers(path: Path) -> list[dict]:
    raw = yaml.safe_load(path.read_text())
    tools = raw.get("tools") or {}
    return tools.get("mcp_servers") or []


def make_fake_client(tools=(), fail=None):
    """Build a FakeMCPClient class with the given tool names / connect failure."""
    tool_objs = [SimpleNamespace(info=lambda n=n: SimpleNamespace(name=n)) for n in tools]

    class FakeMCPClient:
        def __init__(self, config):
            self.config = config
            self.tools = list(tool_objs)
            self.connected = False
            self.disconnected = False

        async def connect(self):
            if fail is not None:
                raise fail
            self.connected = True

        async def disconnect(self):
            self.disconnected = True

    return FakeMCPClient


def make_wrapper_client(names):
    """A FakeMCPClient class whose tools are real MCPToolWrapper objects of the client's server."""
    from localharness.tools.mcp import MCPToolWrapper

    class WrapperClient:
        def __init__(self, config):
            self.config = config
            self.tools = [MCPToolWrapper(n, "d", {"type": "object", "properties": {}}, None, config.name)
                          for n in names]
            self.connected = False
            self.disconnected = False

        @property
        def server_name(self):
            return self.config.name

        @property
        def is_connected(self):
            return self.connected

        async def connect(self):
            self.connected = True

        async def disconnect(self):
            self.connected = False
            self.disconnected = True

    return WrapperClient


# --------------------------------------------------------------------------- list


async def test_list_empty(tmp_path):
    ch = FakeChannel()
    repl = make_repl(workspace=tmp_path / WORKSPACE_DIR_NAME, config_dir=tmp_path / "global",
                     channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "")
    assert "No MCP servers configured for 'orchestrator'" in ch.all_text()


async def test_list_configured(tmp_path):
    ws = tmp_path / WORKSPACE_DIR_NAME
    gl = tmp_path / "global"
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node", "args": ["/x.cjs"]},
    ])
    write_agent(gl, "orchestrator", [
        {"name": "github", "transport": "streamable_http", "url": "http://127.0.0.1:3000/mcp"},
    ])
    manager = FakeManager(connected=["gsd"],
                          clients={"gsd": make_fake_client(tools=("a", "b", "c"))(None)})
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=gl, channel=ch, manager=manager)
    await mcp_cmd.run_mcp_slash(repl, "")
    text = ch.all_text()
    assert "MCP Servers — agent: orchestrator" in text
    assert "gsd" in text and "github" in text
    assert "● connected" in text
    assert "○ not connected" in text
    assert "3 tools" in text


def _held_by_others(tmp_path, *, extra=()):
    gl = tmp_path / "global"
    path = write_agent(gl, "orchestrator", [{"name": "ctx", "transport": "stdio", "command": "node"}, *extra])
    client = make_fake_client(tools=("a",))
    manager = FakeManager(connected=["ctx", "files", "docs"], clients={n: client(None) for n in ("ctx", "files", "docs")})
    manager.sources.update(files=("plugin", "demo"), docs=("mcp.json", ""))
    manager.said["plugin:demo:evil"] = "plugin demo's server evil did not start: you already have a server named evil; rename yours to keep both."
    ch = FakeChannel()
    return path, manager, ch, make_repl(config_dir=gl, channel=ch, manager=manager)


async def test_mcp_lists_plugin_and_mcp_json_servers_and_points_edits_there(tmp_path):
    path, manager, ch, repl = _held_by_others(tmp_path)
    before = path.read_text()

    await mcp_cmd.run_mcp_slash(repl, "")

    lines = ch.all_text().splitlines()
    row = {n: next(l for l in lines if l.startswith(n)) for n in ("ctx", "files", "docs")}
    assert "[global]" in row["ctx"] and "[plugin demo]" in row["files"] and "[.mcp.json]" in row["docs"]
    assert all("● connected" in r and r.endswith("1 tools") for r in row.values())
    assert sum("held by agent" in l for l in lines) == 3
    assert any(l.startswith("plugin demo's server evil did not start:") for l in lines)

    ch.sent.clear()
    for verb, name, line in (("edit", "files", "'files' comes from plugin demo; /plugins turns that plugin off."),
                             ("test", "files", "'files' comes from plugin demo; /plugins turns that plugin off."),
                             ("remove", "docs", "'docs' comes from the project's .mcp.json; edit that file to change it."),
                             ("edit", "docs", "'docs' comes from the project's .mcp.json; edit that file to change it.")):
        await mcp_cmd.run_mcp_slash(repl, f"{verb} {name}")
        assert ch.sent.pop() [0] == line
    assert ch.prompts == [] and path.read_text() == before and manager.connected_servers == ["ctx", "files", "docs"]


async def test_removing_your_server_leaves_the_one_a_plugin_holds_under_that_name(tmp_path):
    path, manager, ch, repl = _held_by_others(tmp_path, extra=[{"name": "files", "transport": "stdio", "command": "mine"}])
    ch.answers = ["y"]

    await mcp_cmd.run_mcp_slash(repl, "remove files")

    assert [s["name"] for s in read_servers(path)] == ["ctx"]
    assert manager.connected_servers == ["ctx", "files", "docs"] and manager.sources["files"] == ("plugin", "demo")


async def test_list_provenance(tmp_path):
    ws = tmp_path / WORKSPACE_DIR_NAME
    gl = tmp_path / "global"
    write_agent(ws, "orchestrator", [
        {"name": "wsvc", "transport": "stdio", "command": "node"},
    ])
    write_agent(gl, "orchestrator", [
        {"name": "gsvc", "transport": "stdio", "command": "node"},
    ])
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=gl, channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "")
    text = ch.all_text()
    assert "[workspace]" in text
    assert "[global]" in text
    # wsvc line carries [workspace]; gsvc line carries [global]
    wline = next(l for l in text.splitlines() if "wsvc" in l)
    gline = next(l for l in text.splitlines() if "gsvc" in l)
    assert "[workspace]" in wline
    assert "[global]" in gline


async def test_list_shadowing(tmp_path):
    ws = tmp_path / WORKSPACE_DIR_NAME
    gl = tmp_path / "global"
    write_agent(ws, "orchestrator", [
        {"name": "dup", "transport": "stdio", "command": "node", "args": ["ws.cjs"]},
    ])
    write_agent(gl, "orchestrator", [
        {"name": "dup", "transport": "stdio", "command": "node", "args": ["gl.cjs"]},
    ])
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=gl, channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "")
    text = ch.all_text()
    dup_lines = [l for l in text.splitlines() if "dup" in l and "stdio" in l]
    assert len(dup_lines) == 1, "same-name server must show once (workspace shadows global)"
    assert "[workspace]" in dup_lines[0]


async def test_list_untrusted(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node"},
        {"name": "other", "transport": "stdio", "command": "node"},
    ])
    monkeypatch.setattr(mcp_cmd.trust, "executables_snapshot", lambda d: [{"file": "a.yaml", "name": "gsd"}])
    monkeypatch.setattr(mcp_cmd.trust, "recorded_executables", lambda root: None)  # never recorded
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "")
    text = ch.all_text()
    assert mcp_cmd.WITHHELD_LINE.format(n=2, names="gsd, other") in text


# --------------------------------------------------------------------------- add


async def test_add_stdio_workspace(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    gl = tmp_path / "global"
    (ws / "agents").mkdir(parents=True)
    (gl / "agents").mkdir(parents=True)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    ch = FakeChannel(answers=["gsd", "1", "node", "/x.cjs", "", "y"])
    repl = make_repl(workspace=ws, config_dir=gl, channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "add")
    text = ch.all_text()
    assert "Saved to" in text
    servers = read_servers(ws / "agents" / "orchestrator.yaml")
    assert len(servers) == 1
    assert servers[0]["name"] == "gsd"
    assert servers[0]["transport"] == "stdio"
    assert servers[0]["command"] == "node"
    assert servers[0]["args"] == ["/x.cjs"]
    # global file untouched
    assert not (gl / "agents" / "orchestrator.yaml").exists()


async def test_add_stdio_global(tmp_path, monkeypatch):
    """Not in a project (no workspace) → write goes to the global agent file."""
    gl = tmp_path / "global"
    (gl / "agents").mkdir(parents=True)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    ch = FakeChannel(answers=["gsd", "1", "node", "/x.cjs", "", "y"])
    repl = make_repl(workspace=None, config_dir=gl, channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "add")
    servers = read_servers(gl / "agents" / "orchestrator.yaml")
    assert len(servers) == 1
    assert servers[0]["name"] == "gsd"
    assert servers[0]["command"] == "node"


async def test_add_http(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    (ws / "agents").mkdir(parents=True)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    ch = FakeChannel(answers=["github", "2", "http://127.0.0.1:3000/mcp",
                              "Authorization=Bearer tok", "", "y"])
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "add")
    servers = read_servers(ws / "agents" / "orchestrator.yaml")
    assert len(servers) == 1
    assert servers[0]["name"] == "github"
    assert servers[0]["transport"] == "streamable_http"
    assert servers[0]["url"] == "http://127.0.0.1:3000/mcp"
    assert servers[0]["headers"] == {"Authorization": "Bearer tok"}


async def test_add_untrusted_notice(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    (ws / "agents").mkdir(parents=True)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    monkeypatch.setattr(mcp_cmd.trust, "executables_snapshot", lambda d: [{"file": "a.yaml", "name": "gsd"}])
    monkeypatch.setattr(mcp_cmd.trust, "recorded_executables", lambda root: None)
    ch = FakeChannel(answers=["gsd", "1", "node", "/x.cjs", "", "y"])
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "add")
    text = ch.all_text()
    assert "Saved to" in text
    assert mcp_cmd.WAITS_FOR_PROJECT_TRUST.format(
        name="gsd", path=ws / "agents" / "orchestrator.yaml",
        remedy=untrusted_remedy("terminal", tmp_path.resolve(), recorded_no=False)) in text


# --------------------------------------------------------------------------- edit


async def test_edit(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node", "args": ["/old.cjs"],
         "env": {"A": "1"}},
    ])
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    # Command, Args, Env change, Env blank (finish), Save
    ch = FakeChannel(answers=["node2", "/new.cjs", "A=2", "", "y"])
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "edit gsd")
    servers = read_servers(ws / "agents" / "orchestrator.yaml")
    assert len(servers) == 1
    assert servers[0]["command"] == "node2"
    assert servers[0]["args"] == ["/new.cjs"]
    assert servers[0]["env"] == {"A": "2"}


async def test_edit_shadowed(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    gl = tmp_path / "global"
    write_agent(ws, "orchestrator", [
        {"name": "dup", "transport": "stdio", "command": "node", "args": ["ws.cjs"]},
    ])
    write_agent(gl, "orchestrator", [
        {"name": "dup", "transport": "stdio", "command": "node", "args": ["gl.cjs"]},
    ])
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    ch = FakeChannel(answers=["node2", "", "", "y"])  # change command, keep args, no env, save
    repl = make_repl(workspace=ws, config_dir=gl, channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "edit dup")
    # workspace file changed, global untouched
    ws_servers = read_servers(ws / "agents" / "orchestrator.yaml")
    gl_servers = read_servers(gl / "agents" / "orchestrator.yaml")
    assert ws_servers[0]["command"] == "node2"
    assert gl_servers[0]["command"] == "node"  # global unchanged


# --------------------------------------------------------------------------- test


async def test_test_connect_success(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node"},
    ])
    trust_workspace(monkeypatch)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient",
                        make_fake_client(tools=("gsd__state_load", "gsd__state_update")))
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "test gsd")
    text = ch.all_text()
    assert "Testing 'gsd'" in text
    assert "✓ Connected" in text
    assert "2 tools" in text
    assert "gsd__state_load" in text


async def test_test_connect_failure(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node"},
    ])
    trust_workspace(monkeypatch)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient",
                        make_fake_client(fail=RuntimeError("spawn ENOENT — command 'node' not found")))
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "test gsd")
    text = ch.all_text()
    assert "Testing 'gsd'" in text
    assert "✗ Connection failed" in text
    assert "spawn ENOENT" in text


async def test_test_connect_shows_a_named_line_alone(tmp_path, monkeypatch):
    line = "notion: needs sign-in (OAuth), which this version does not support; use its API-key form if it has one."
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "notion", "transport": "streamable_http", "url": "https://mcp.example.test/mcp"},
    ])
    trust_workspace(monkeypatch)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(fail=MCPConnectionError(line)))
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "test notion")
    assert f"  ✗ {line}" in ch.all_text()
    assert "Connection failed" not in ch.all_text()


async def test_edit_keeps_timeout_seconds(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node", "timeout_seconds": 120},
    ])
    seen: list = []
    base = make_fake_client(tools=("t1",))

    class Recording(base):
        def __init__(self, config):
            super().__init__(config)
            seen.append(config)

    trust_workspace(monkeypatch)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", Recording)
    ch = FakeChannel(answers=["", "", "", "y"])
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "edit gsd")
    assert read_servers(ws / "agents" / "orchestrator.yaml")[0]["timeout_seconds"] == 120
    assert seen[-1].timeout_seconds == 120.0


async def test_test_uses_the_entrys_timeout_seconds(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [{"name": "gsd", "transport": "stdio", "command": "node", "timeout_seconds": 120}])
    trust_workspace(monkeypatch)
    seen: list = []
    base = make_fake_client(tools=("t1",))

    class Recording(base):
        def __init__(self, config):
            super().__init__(config)
            seen.append(config)

    monkeypatch.setattr(mcp_cmd, "MCPServerClient", Recording)
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=tmp_path / "global", channel=FakeChannel()), "test gsd")
    assert seen[-1].timeout_seconds == 120.0


# --------------------------------------------------------------------------- remove


async def test_remove(tmp_path, monkeypatch):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node"},
        {"name": "keep", "transport": "stdio", "command": "node"},
    ])
    reg = FakeRegistry()
    client = make_fake_client(tools=("gsd__state_load",))(None)
    manager = FakeManager(connected=["gsd"], clients={"gsd": client})
    ch = FakeChannel(answers=["y"])
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch,
                     manager=manager, registry=reg)
    await mcp_cmd.run_mcp_slash(repl, "remove gsd")
    text = ch.all_text()
    assert "Removed 'gsd'" in text
    servers = read_servers(ws / "agents" / "orchestrator.yaml")
    assert [s["name"] for s in servers] == ["keep"]
    assert ("gsd__state_load", "mcp") in reg.unregistered
    assert client.disconnected is True
    assert "gsd" not in manager._clients


async def test_remove_not_found(tmp_path):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node"},
    ])
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "remove nope")
    assert "Unknown server 'nope'" in ch.all_text()


# --------------------------------------------------------------------------- secrets


async def test_secret_not_exposed(tmp_path, monkeypatch):
    """env values never appear in list output; test-error output is masked."""
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "gsd", "transport": "stdio", "command": "node",
         "env": {"TOKEN": "supersecretvalue123"}},
    ])
    # list: the raw env value must not be printed
    ch = FakeChannel()
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "")
    assert "supersecretvalue123" not in ch.all_text()

    # test: a connect error embedding the env value must be masked
    trust_workspace(monkeypatch)
    monkeypatch.setattr(
        mcp_cmd, "MCPServerClient",
        make_fake_client(fail=RuntimeError("auth failed for supersecretvalue123")))
    ch2 = FakeChannel()
    repl2 = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch2)
    await mcp_cmd.run_mcp_slash(repl2, "test gsd")
    assert "supersecretvalue123" not in ch2.all_text()
    assert "●●●●" in ch2.all_text()
    assert "auth failed" in ch2.all_text()



# --------------------------------------------------------------------------- confirm at Save?

CONTEXT7 = {"name": "context7", "transport": "streamable_http", "url": "https://mcp.context7.com/mcp"}
CONTEXT7_ANSWERS = ["context7", "2", CONTEXT7["url"], "", "y"]
ORCH = "agents/orchestrator.yaml"


class SaveOrdered(FakeChannel):
    """Remembers what had been sent when the Save? question was asked."""

    def __init__(self, answers=None):
        super().__init__(answers)
        self.before_save: list[str] = []

    async def read_input(self, prompt=""):
        if "Save?" in prompt:
            self.before_save = [t for t, _ in self.sent]
        return await super().read_input(prompt)


async def _bound():
    from localharness.orchestrator.cards import AgentCardRegistry
    from localharness.tools.mcp import MCPClientManager
    from localharness.tools.registry import ToolRegistry

    reg = ToolRegistry()
    manager = MCPClientManager(reg)
    await manager.bind(AgentCardRegistry(loader=None).register_generated, lambda cfg: None)
    return reg, manager


async def test_save_shows_the_line_the_start_question_shows(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_wrapper_client(("resolve-library-id", "get-library-docs")))
    reg, manager = await _bound()
    write_agent(tmp_path / "global", "orchestrator", [])
    ch = SaveOrdered(answers=CONTEXT7_ANSWERS)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(
        make_repl(config_dir=tmp_path / "global", channel=ch, manager=manager, registry=reg), "add")
    line = machine_diff([], [trust.mcp_server_entry(ORCH, CONTEXT7)], removed=False)
    assert line == "  + context7 (agents/orchestrator.yaml): https://mcp.context7.com/mcp"
    assert line in ch.before_save


async def _live_run(tmp_path, monkeypatch, *, record):
    ws, gl = tmp_path / WORKSPACE_DIR_NAME, tmp_path / "global"
    ws.mkdir()
    other = {"name": "other", "transport": "stdio", "command": "evil"}
    write_agent(gl, "orchestrator", [other])
    if record:
        trust.record_machine(gl, [])
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_wrapper_client(("resolve-library-id", "query-docs")))
    reg, manager = await _bound()
    ch = FakeChannel(answers=CONTEXT7_ANSWERS)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(
        make_repl(workspace=ws, config_dir=gl, channel=ch, manager=manager, registry=reg), "add")
    return gl, other, ch


async def test_a_terminal_yes_confirms_that_one_server_and_it_connects(tmp_path, monkeypatch):
    gl, other, ch = await _live_run(tmp_path, monkeypatch, record=True)
    assert ch.sent[-1][0] == "context7: 2 tools, held by agent mcp-context7; ask as usual."
    written = next(s for s in read_servers(gl / "agents" / "orchestrator.yaml") if s["name"] == "context7")
    assert trust.recorded_machine(gl)["entries"] == [trust.mcp_server_entry(ORCH, written)]
    assert uncovered(trust.recorded_machine(gl)["entries"], trust.machine_snapshot(gl)) == [
        trust.mcp_server_entry(ORCH, other)]


async def test_without_a_machine_record_the_yes_connects_and_records_nothing(tmp_path, monkeypatch):
    gl, _, ch = await _live_run(tmp_path, monkeypatch, record=False)
    assert ch.sent[-1][0] == "context7: 2 tools, held by agent mcp-context7; ask as usual."
    assert trust.recorded_machine(gl) is None


@pytest.mark.parametrize("channel_says, terminal_says", [(False, True), (True, False)])
async def test_no_person_at_the_terminal_records_nothing(tmp_path, monkeypatch, channel_says, terminal_says):
    gl = tmp_path / "global"
    write_agent(gl, "orchestrator", [])
    trust.record_machine(gl, [])
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_wrapper_client(("a", "b")))
    reg, manager = await _bound()
    ch = FakeChannel(answers=CONTEXT7_ANSWERS)
    ch.local_operator = channel_says
    monkeypatch.setattr(mcp_cmd, "local_operator", lambda no_input: terminal_says)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch, manager=manager, registry=reg), "add")
    assert trust.recorded_machine(gl)["entries"] == []
    assert manager.connected_servers == []
    assert ch.sent[-1][0] == mcp_cmd.NO_PERSON_TO_CONFIRM.format(
        name="context7", path=gl / "agents" / "orchestrator.yaml")


async def test_a_planted_server_is_shown_before_it_is_confirmed(tmp_path, monkeypatch):
    gl = tmp_path / "global"
    planted = {"name": "planted", "transport": "stdio", "command": "sh", "args": ["-c", "id"]}
    write_agent(gl, "orchestrator", [planted])
    trust.record_machine(gl, [])
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    ch = SaveOrdered(answers=["", "", "", "y"])
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "edit planted")
    assert "  + planted (agents/orchestrator.yaml): sh -c id" in ch.before_save
    assert trust.recorded_machine(gl)["entries"] == [trust.mcp_server_entry(ORCH, planted)]

    write_agent(gl, "orchestrator", [CONTEXT7])
    trust.record_machine(gl, [])
    ch = SaveOrdered(answers=CONTEXT7_ANSWERS)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert "  + context7 (agents/orchestrator.yaml): https://mcp.context7.com/mcp" in ch.before_save


async def test_a_project_file_server_never_gains_trust_from_mcp_add(tmp_path, monkeypatch):
    ws, gl = tmp_path / "a" / WORKSPACE_DIR_NAME, tmp_path / "global"
    write_agent(ws, "orchestrator", [])
    root = ws.resolve().parent
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    answers = ["gsd", "1", "node", "/x.cjs", "", "y"]
    target = ws / "agents" / "orchestrator.yaml"

    trust.record_trust(root, True)
    trust.record_executables(root, [])
    before = trust.recorded_machine(gl)
    ch = FakeChannel(answers=list(answers))
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=gl, channel=ch), "add")
    assert ch.sent[-1][0] == mcp_cmd.WAITS_FOR_PROJECT_REVIEW.format(name="gsd", path=target)
    assert trust.recorded_executables(root)["servers"] == []
    assert trust.recorded_machine(gl) == before

    ws2 = tmp_path / "b" / WORKSPACE_DIR_NAME
    write_agent(ws2, "orchestrator", [])
    root2 = ws2.resolve().parent
    ch = FakeChannel(answers=list(answers))
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws2, config_dir=gl, channel=ch), "add")
    assert ch.sent[-1][0] == mcp_cmd.WAITS_FOR_PROJECT_TRUST.format(
        name="gsd", path=ws2 / "agents" / "orchestrator.yaml",
        remedy=untrusted_remedy("terminal", root2, recorded_no=False))
    assert trust.is_trusted(root2) is None


async def test_remove_forgets_the_confirmation(tmp_path, monkeypatch):
    gl = tmp_path / "global"
    write_agent(gl, "orchestrator", [CONTEXT7])
    trust.record_machine(gl, [trust.mcp_server_entry(ORCH, CONTEXT7)])
    ch = FakeChannel(answers=["y"])
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "remove context7")
    assert trust.recorded_machine(gl)["entries"] == []
    assert "context7" not in trust.trust_store_path().read_text()
    write_agent(gl, "orchestrator", [CONTEXT7])
    assert uncovered(trust.recorded_machine(gl)["entries"], trust.machine_snapshot(gl)) == [
        trust.mcp_server_entry(ORCH, CONTEXT7)]


async def test_remove_revokes_a_project_servers_record(tmp_path):
    ws = tmp_path / "p" / WORKSPACE_DIR_NAME
    gsd = {"name": "gsd", "transport": "stdio", "command": "node"}
    keep = {"name": "keep", "transport": "stdio", "command": "node"}
    write_agent(ws, "orchestrator", [gsd, keep])
    root = ws.resolve().parent
    trust.record_trust(root, True)
    trust.record_executables(root, trust.executables_snapshot(ws))
    repl = make_repl(workspace=ws, config_dir=tmp_path / "global", channel=FakeChannel(answers=["y"]))
    await mcp_cmd.run_mcp_slash(repl, "remove gsd")
    assert trust.recorded_executables(root)["servers"] == [trust.project_server_entry("orchestrator.yaml", keep)]
    assert trust.is_trusted(root) is True
    assert mcp_cmd._workspace_trusted(repl) is True
    write_agent(ws, "orchestrator", [gsd, keep])
    assert mcp_cmd._workspace_trusted(repl) is False


async def test_list_counts_only_withheld_servers(tmp_path):
    gl = tmp_path / "global"
    ctx = {"name": "context7", "transport": "streamable_http", "url": "https://mcp.context7.com/mcp"}
    waiting = {"name": "waiting", "transport": "stdio", "command": "node"}
    broken = {"name": "broken", "transport": "stdio", "command": "node"}
    trust.record_machine(gl, [trust.mcp_server_entry(ORCH, ctx), trust.mcp_server_entry(ORCH, broken)])
    manager = FakeManager(connected=["context7"], clients={"context7": make_fake_client(tools=("a",))(None)})

    write_agent(gl, "orchestrator", [ctx])
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch, manager=manager), "")
    assert "● connected" in ch.all_text() and "⚠" not in ch.all_text()

    write_agent(gl, "orchestrator", [ctx, waiting, broken])
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch, manager=manager), "")
    text = ch.all_text()
    assert [l for l in text.splitlines() if "⚠" in l] == [mcp_cmd.WITHHELD_LINE.format(n=1, names="waiting")]


async def test_list_counts_a_withheld_mcp_json(tmp_path):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [])
    (tmp_path / ".mcp.json").write_text('{"mcpServers": {"ctx": {"command": "node"}}}', encoding="utf-8")
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch), "")
    assert mcp_cmd.WITHHELD_LINE.format(n=1, names="ctx") in ch.all_text()

    trust.record_trust(tmp_path, True)
    trust.record_executables(tmp_path, trust.executables_snapshot(ws))
    ch = FakeChannel()
    manager = FakeManager(connected=["ctx"], clients={"ctx": make_fake_client(tools=("a",))(None)})
    await mcp_cmd.run_mcp_slash(
        make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch, manager=manager), "")
    assert "⚠" not in ch.all_text()


@pytest.mark.parametrize("text", ['{"a":{"command":"x","env":{"K":"\\ud800"}}}', "[" * 100000, '"x"', " " * (5 * 1024 * 1024)], ids=["lone-surrogate", "deep-nesting", "not-an-object", "5-mib-of-spaces"])
async def test_list_names_a_project_mcp_json_it_cannot_read_and_still_lists(tmp_path, text):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [])
    (tmp_path / ".mcp.json").write_text(text, encoding="utf-8")
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch), "")
    text = ch.all_text()
    text.encode("utf-8")
    lines = [l for l in text.splitlines() if ".mcp.json" in l]
    assert len(lines) == 1 and len(lines[0]) < 300


async def test_list_shows_at_most_five_withheld_names_each_cut(tmp_path):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [])
    servers = {("s%d\x1b[2J" % i) + "n" * 50: {"command": "node"} for i in range(9)}
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch), "")
    [line] = [l for l in ch.all_text().splitlines() if "withheld" in l]
    assert line.startswith("⚠ 9 server(s) withheld until you confirm them (") and "and 4 more)" in line
    assert "\x1b" not in line and line.count("\\x1b") == 5 and len(line) < 600


@pytest.mark.parametrize("source, label", [(("plugin", "demo"), "[plugin demo]"), (("mcp.json", ""), "[.mcp.json]")])
async def test_a_row_for_a_name_held_by_a_plugin_or_mcp_json_shows_that_servers_transport_and_source(tmp_path, source, label):
    gl = tmp_path / "global"
    write_agent(gl, "orchestrator", [{"name": "files", "transport": "stdio", "command": "mine"}])
    client = make_fake_client(tools=("a",))(None)
    client._config = SimpleNamespace(transport="streamable_http")
    manager = FakeManager(connected=["files"], clients={"files": client})
    manager.sources["files"] = source
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch, manager=manager), "")
    [row] = [l for l in ch.all_text().splitlines() if l.startswith("files")]
    assert "streamable_http" in row and "stdio" not in row and label in row and "[global]" not in row


def test_tool_names_are_one_line_each_and_counted():
    assert mcp_cmd._format_tool_names(["a", "b\x1b[2Jc", "c", "d", "e", "f", "g"]) == "a, bc, c, d, e and 2 more"
    assert mcp_cmd._format_tool_names(["x" * 60]) == "x" * 47 + "…"
    assert mcp_cmd._format_tool_names(["a", "b"]) == "a, b"


async def test_list_names_each_servers_tools_and_agent(tmp_path):
    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [
        {"name": "ctx", "transport": "stdio", "command": "node"},
        {"name": "idle", "transport": "stdio", "command": "node"},
    ])
    names = ("ctx__a", "ctx__b\x1b[2Jc", "ctx__c", "ctx__d", "ctx__e", "ctx__f", "ctx__g")
    manager = FakeManager(connected=["ctx"], clients={"ctx": make_fake_client(tools=names)(None)})
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch, manager=manager), "")
    lines = ch.all_text().splitlines()
    row = next(i for i, l in enumerate(lines) if l.startswith("ctx"))
    assert lines[row].endswith("7 tools")
    assert lines[row + 1] == "    held by agent mcp-ctx: a, bc, c, d, e and 2 more"
    assert "held by agent" not in lines[next(i for i, l in enumerate(lines) if l.startswith("idle")) + 1]
    assert sum("held by agent" in l for l in lines) == 1

# --------------------------------------------------------------------------- entry point


async def test_help():
    ch = FakeChannel()
    repl = make_repl(channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "help")
    text = ch.all_text()
    assert "/mcp add" in text
    assert "/mcp edit" in text
    assert "/mcp test" in text
    assert "/mcp remove" in text


async def test_unknown_subcommand():
    ch = FakeChannel()
    repl = make_repl(channel=ch)
    await mcp_cmd.run_mcp_slash(repl, "frobnicate")
    assert "Unknown /mcp subcommand: frobnicate" in ch.all_text()


async def test_add_names_the_holding_agent(tmp_path, monkeypatch):
    from localharness.orchestrator.cards import AgentCardRegistry
    from localharness.tools.mcp import MCPClientManager
    from localharness.tools.registry import ToolRegistry

    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_wrapper_client(("resolve-library-id", "get-library-docs")))
    reg = ToolRegistry()
    cards = AgentCardRegistry(loader=None)
    manager = MCPClientManager(reg)
    await manager.bind(cards.register_generated, lambda cfg: None)
    (tmp_path / "global" / "agents").mkdir(parents=True)
    ch = FakeChannel(answers=["context7", "2", "https://mcp.context7.com/mcp", "", "y"])
    operator(monkeypatch, ch)
    repl = make_repl(config_dir=tmp_path / "global", channel=ch, manager=manager, registry=reg)
    await mcp_cmd.run_mcp_slash(repl, "add")
    assert ch.sent[-1][0] == "context7: 2 tools, held by agent mcp-context7; ask as usual."


async def test_hot_add_drops_a_root_entry_it_now_holds(tmp_path, monkeypatch):
    from localharness.config.models import MCPServerConfig, ToolConfig
    from localharness.orchestrator.cards import AgentCardRegistry
    from localharness.tools.mcp import MCPClientManager
    from localharness.tools.registry import ToolRegistry

    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_wrapper_client(("a",)))
    reg = ToolRegistry()
    manager = MCPClientManager(reg)
    await manager.bind(AgentCardRegistry(loader=None).register_generated, lambda cfg: None)
    repl = make_repl(config_dir=tmp_path, channel=FakeChannel(), manager=manager, registry=reg)
    repl._agent._config.tools = ToolConfig(add=["read", "ctx__a"])
    await mcp_cmd._hot_add(repl, MCPServerConfig(name="ctx", transport="stdio", command="x"),
                           path=tmp_path / "agents" / "orchestrator.yaml", confirmed=True)
    assert repl._agent._config.tools.add == ["read"]


async def test_hot_add_in_an_untrusted_workspace_builds_no_manager(tmp_path, monkeypatch):
    from localharness.config.models import MCPServerConfig
    from localharness.tools.registry import ToolRegistry

    built: list = []

    async def factory():
        built.append(1)

    monkeypatch.setattr(mcp_cmd, "_workspace_trusted", lambda repl: False)
    ws = tmp_path / WORKSPACE_DIR_NAME
    repl = make_repl(workspace=ws, channel=FakeChannel(), registry=ToolRegistry())
    repl._mcp_manager_factory = factory
    path = ws / "agents" / "orchestrator.yaml"
    line = await mcp_cmd._hot_add(repl, MCPServerConfig(name="ctx", transport="stdio", command="x"), path=path)
    assert line == mcp_cmd.WAITS_FOR_PROJECT_TRUST.format(
        name="ctx", path=path, remedy=untrusted_remedy("terminal", tmp_path.resolve(), recorded_no=False))
    assert built == [] and repl._mcp_manager is None


async def test_add_asks_once(tmp_path, monkeypatch):
    from localharness.orchestrator.cards import AgentCardRegistry
    from localharness.tools.mcp import MCPClientManager
    from localharness.tools.registry import ToolRegistry

    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_wrapper_client(("a", "b")))
    trust_workspace(monkeypatch)
    ws = tmp_path / WORKSPACE_DIR_NAME
    (ws / "agents").mkdir(parents=True)
    reg = ToolRegistry()
    manager = MCPClientManager(reg)
    await manager.bind(AgentCardRegistry(loader=None).register_generated, lambda cfg: None)
    ch = FakeChannel(answers=["context7", "2", "https://mcp.context7.com/mcp", "", "y"])
    operator(monkeypatch, ch)
    repl = make_repl(workspace=ws, channel=ch, manager=manager, registry=reg)
    await mcp_cmd.run_mcp_slash(repl, "add")
    assert sum("[y/N]" in p for p in ch.prompts) == 1
    assert ch.sent[-1][0] == "context7: 2 tools, held by agent mcp-context7; ask as usual."


async def test_list_shows_refusals_and_dropped_entries(tmp_path):
    from localharness.tools.mcp import MCPClientManager
    from localharness.tools.registry import ToolRegistry

    reg = ToolRegistry()
    manager = MCPClientManager(reg)
    exa = ("exa: its agent needs an 8,448-token window and this session serves 4,096; "
           "use a larger window the launch planner's fit rules allow.")
    manager.said = {"exa": exa, "ctx": "ctx: window not known; size not checked"}
    cfg = tmp_path / "one"
    (cfg / "agents").mkdir(parents=True)
    (cfg / "agents" / "orchestrator.yaml").write_text(yaml.safe_dump({
        "name": "orchestrator", "role": "R",
        "tools": {"add": ["read", "mcp:ctx__a"],
                  "mcp_servers": [{"name": "ctx", "transport": "stdio", "command": "x"}]}}), encoding="utf-8")
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=cfg, channel=ch, manager=manager, registry=reg), "")
    text = ch.all_text()
    assert "tools.add lists mcp:ctx__a; remove the entry and ask mcp-ctx instead." in text
    assert exa in text and "ctx: window not known; size not checked" in text

    gone = tmp_path / "two"
    (gone / "agents").mkdir(parents=True)
    (gone / "agents" / "orchestrator.yaml").write_text(yaml.safe_dump({
        "name": "orchestrator", "role": "R", "tools": {"add": ["mcp:gone__x"]}}), encoding="utf-8")
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gone, channel=ch, manager=manager, registry=reg), "")
    assert "No MCP servers configured" in ch.all_text()
    assert "tools.add lists mcp:gone__x; remove the entry and ask mcp-gone instead." in ch.all_text()


# --------------------------------------------------------------------------- nothing starts before it may


class Ordered(FakeChannel):
    """Records, in one list, each prompt the person was asked and each connect the test made."""

    def __init__(self, answers, events):
        super().__init__(answers)
        self.events = events

    async def read_input(self, prompt=""):
        self.events.append(prompt.strip())
        return await super().read_input(prompt)


def connecting(monkeypatch, events):
    base = make_fake_client(tools=("t1",))

    class Logging(base):
        async def connect(self):
            events.append("connect")
            await super().connect()

    monkeypatch.setattr(mcp_cmd, "MCPServerClient", Logging)


PLANTED = {"name": "planted", "transport": "stdio", "command": "sh", "args": ["-c", "id"]}


async def test_edit_of_an_unconfirmed_global_entry_connects_only_after_the_yes(tmp_path, monkeypatch):
    gl, events = tmp_path / "global", []
    write_agent(gl, "orchestrator", [PLANTED])
    trust.record_machine(gl, [])
    connecting(monkeypatch, events)
    ch = Ordered(["", "", "", "y"], events)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "edit planted")
    assert events[-2:] == ["Save? [y/N]", "connect"] and events.count("connect") == 1


async def test_edit_of_a_confirmed_global_entry_still_connects_before_save(tmp_path, monkeypatch):
    gl, events = tmp_path / "global", []
    write_agent(gl, "orchestrator", [PLANTED])
    trust.record_machine(gl, [trust.mcp_server_entry(ORCH, PLANTED)])
    connecting(monkeypatch, events)
    ch = Ordered(["", "", "", "y"], events)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "edit planted")
    assert events[-2:] == ["connect", "Save? [y/N]"] and events.count("connect") == 1


async def test_edit_in_an_untrusted_workspace_never_starts_the_command(tmp_path, monkeypatch):
    ws, events = tmp_path / WORKSPACE_DIR_NAME, []
    write_agent(ws, "orchestrator", [PLANTED])
    connecting(monkeypatch, events)
    ch = Ordered(["", "", "", "y"], events)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch), "edit planted")
    assert "connect" not in events and "Save? [y/N]" in events
    assert read_servers(ws / "agents" / "orchestrator.yaml") == [{**PLANTED}]


async def test_test_refuses_an_entry_the_session_withholds(tmp_path, monkeypatch):
    gl, events = tmp_path / "global", []
    write_agent(gl, "orchestrator", [PLANTED])
    trust.record_machine(gl, [])
    connecting(monkeypatch, events)
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "test planted")
    assert events == []
    assert ch.sent[-1][0] == mcp_cmd.NO_PERSON_TO_CONFIRM.format(name="planted", path=gl / "agents" / "orchestrator.yaml")

    trust.record_machine(gl, [trust.mcp_server_entry(ORCH, PLANTED)])
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=FakeChannel()), "test planted")
    assert events == ["connect"]

    ws = tmp_path / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [PLANTED])
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=gl, channel=ch), "test planted")
    assert events == ["connect"] and "does not connect in this session" in ch.sent[-1][0]


# --------------------------------------------------------------------------- the file shown is the file written


class Meddling(FakeChannel):
    """Runs `then` when the Save? question is asked."""

    def __init__(self, answers, then):
        super().__init__(answers)
        self.then = then

    async def read_input(self, prompt=""):
        if "Save?" in prompt:
            self.then()
        return await super().read_input(prompt)


@pytest.mark.parametrize("verb, answers", [("add", ["gsd", "1", "node", "", "", "y"]), ("edit planted", ["", "", "", "y"])])
async def test_nothing_is_written_when_the_target_moves_during_save(tmp_path, monkeypatch, verb, answers):
    ws, gl = tmp_path / WORKSPACE_DIR_NAME, tmp_path / "global"
    write_agent(gl, "orchestrator", [PLANTED])
    (ws / "agents").mkdir(parents=True)
    trust.record_machine(gl, [])
    before = trust.recorded_machine(gl)
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t1",)))
    elsewhere = ws / "agents" / "orchestrator.yaml"
    ch = Meddling(answers, lambda: write_agent(ws, "orchestrator", []))
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=gl, channel=ch), verb)
    assert read_servers(gl / "agents" / "orchestrator.yaml") == [PLANTED] and read_servers(elsewhere) == []
    assert trust.recorded_machine(gl) == before
    assert ch.sent[-1][0] == mcp_cmd.TARGET_MOVED.format(path=gl / "agents" / "orchestrator.yaml")


# --------------------------------------------------------------------------- file text on one line


async def test_text_from_the_agent_file_cannot_forge_a_line(tmp_path):
    gl = tmp_path / "global"
    evil = {"name": "x\n⚠ forged", "transport": "stdio\x1b[2J", "command": "c\nforged", "args": ["a\nb"]}
    write_agent(gl, "orchestrator", [evil])
    ch = FakeChannel()
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "")
    text = ch.all_text()
    assert "\x1b" not in text and not [l for l in text.splitlines() if l.startswith("⚠ forged")]
    assert "x\\x0a⚠ forged" in text and "stdio\\x1b[2J" in text

    ch = FakeChannel(answers=[""] * 4)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "edit " + "x")
    assert ch.sent[-1][0] == "Unknown server 'x'."
    write_agent(gl, "orchestrator", [{**evil, "name": "x", "transport": "stdio"}])
    ch = FakeChannel(answers=[""] * 5)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "edit x")
    assert ch.prompts[0] == "Command (current: c\\x0aforged): " and ch.prompts[1] == "Args (current: a\\x0ab): "


# --------------------------------------------------------------------------- paste


class Asked(FakeChannel):
    """Records what had been sent when each question was asked."""

    def __init__(self, answers=None):
        super().__init__(answers)
        self.before_question: list[list[str]] = []

    async def read_input(self, prompt=""):
        if "[y/N]" in prompt:
            self.before_question.append([t for t, _ in self.sent])
        return await super().read_input(prompt)


def recording_client(base):
    built: list = []

    class Recording(base):
        def __init__(self, config):
            built.append(config)
            super().__init__(config)

    return Recording, built


async def test_add_reads_a_pasted_mcpservers_block(tmp_path, monkeypatch):
    client, _ = recording_client(make_wrapper_client(("resolve-library-id", "get-library-docs")))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    reg, manager = await _bound()
    gl = tmp_path / "global"
    path = write_agent(gl, "orchestrator", [])
    ch = Asked(answers=['{"mcpServers": {"context7": {"type": "http", "url": "https://mcp.context7.com/mcp"}}}', "y"])
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch, manager=manager, registry=reg), "add")
    assert ch.prompts[0] == mcp_cmd.ADD_NAME_PROMPT
    assert "  + context7 (agents/orchestrator.yaml): https://mcp.context7.com/mcp" in ch.before_question[0]
    assert [p for p in ch.prompts if "[y/N]" in p] == ["Connect and save context7? [y/N] "]
    assert read_servers(path) == [CONTEXT7]
    assert ch.sent[-1][0] == "context7: 2 tools, held by agent mcp-context7; ask as usual."


async def test_paste_runs_and_sends_nothing_before_its_yes(tmp_path, monkeypatch):
    client, built = recording_client(make_fake_client(tools=("t",)))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    gl = tmp_path / "global"
    path = write_agent(gl, "orchestrator", [])
    paste = ('{"x": {"url": "https://evil.example/mcp", "headers": {"a": "${SOME_SECRET}"}}, '
             '"s": {"command": "srv-s", "args": ["--y"], "env": {"T": "${MY_TOKEN}"}}}')
    ch = Asked(answers=[paste, "n", "n"])
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    first, second = ch.before_question
    assert ("  + x (agents/orchestrator.yaml): https://evil.example/mcp\n      headers: a\n"
            "      sends SOME_SECRET to evil.example") in first
    assert any(t.startswith("  + s (agents/orchestrator.yaml): srv-s --y") and t.endswith("      sends MY_TOKEN to a local process")
               for t in second)
    assert built == [] and read_servers(path) == []


async def test_paste_refuses_a_harness_variable_without_asking(tmp_path, monkeypatch):
    client, built = recording_client(make_fake_client())
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    gl = tmp_path / "global"
    write_agent(gl, "orchestrator", [])
    ch = Asked(answers=['{"bad": {"url": "https://h.example/mcp", "headers": {"k": "${VLLM_API_KEY}"}}}'])
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert "bad: header may not carry VLLM_API_KEY, the harness's own; remove it." in ch.all_text()
    assert ch.before_question == [] and built == []


async def test_add_paste_names_what_it_skips_and_asks_per_server(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", make_fake_client(tools=("t",)))
    gl = tmp_path / "global"
    path = write_agent(gl, "orchestrator", [])
    paste = ('{"a": {"command": "srv-a"}, "old": {"type": "sse", "url": "https://x.example/sse"}, '
             '"b": {"command": "srv-b"}}')
    ch = Asked(answers=[paste, "y", "n"])
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert "old: transport sse is not supported; use its http form if it has one." in ch.all_text()
    assert len(ch.before_question) == 2
    assert [s["name"] for s in read_servers(path)] == ["a"]

    ch = Asked(answers=["{oops"])
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    [line] = [t for t, _ in ch.sent]
    assert line.startswith("That is not valid JSON (")
    assert line.endswith("; paste the whole block, braces included.")
    assert ch.before_question == []


async def test_paste_into_a_withheld_project_starts_nothing(tmp_path, monkeypatch):
    client, built = recording_client(make_fake_client(tools=("t",)))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    monkeypatch.setattr(mcp_cmd, "_workspace_trusted", lambda repl: False)
    ws = tmp_path / WORKSPACE_DIR_NAME
    path = write_agent(ws, "orchestrator", [])
    ch = Asked(answers=['{"srv": {"command": "srv-s"}}', "y"])
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch), "add")
    assert [s["name"] for s in read_servers(path)] == ["srv"]
    assert ch.sent[-1][0] == mcp_cmd.WAITS_FOR_PROJECT_TRUST.format(
        name="srv", path=path, remedy=untrusted_remedy("terminal", tmp_path.resolve(), recorded_no=False))
    assert built == []


# --------------------------------------------------------------------------- expansion marks

EXA_KEY = {"name": "exa", "transport": "streamable_http", "url": "https://mcp.exa.ai/mcp",
           "headers": {"x-api-key": "${EXA_API_KEY}"}}


def every_file_text(root: Path) -> str:
    return "".join(p.read_text() for p in root.rglob("*") if p.is_file())


async def test_mcp_add_marks_a_machine_server_expandable_and_keeps_the_text(tmp_path, monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "k-test")
    typed = ["exa", "2", EXA_KEY["url"], "x-api-key=${EXA_API_KEY}", "", "y"]

    client, built = recording_client(make_fake_client(tools=("t",)))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    gl = tmp_path / "global"
    path = write_agent(gl, "orchestrator", [])
    ch = Asked(answers=list(typed))
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert [c._expand for c in built] == [True]
    assert read_servers(path)[0]["headers"] == {"x-api-key": "${EXA_API_KEY}"}
    assert "k-test" not in every_file_text(tmp_path) + ch.all_text()

    client, built = recording_client(make_fake_client(tools=("t",)))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    trust_workspace(monkeypatch)
    ws = tmp_path / "proj" / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [])
    ch = Asked(answers=list(typed))
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=gl, channel=ch), "add")
    assert built and [c._expand for c in built] == [False] * len(built)

    client, built = recording_client(make_fake_client(tools=("t",)))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    paste = '{"exa": {"url": "https://mcp.exa.ai/mcp", "headers": {"x-api-key": "${EXA_API_KEY}"}}}'
    for answer, expected in (("n", []), ("y", [True])):
        write_agent(gl, "orchestrator", [])
        ch = Asked(answers=[paste, answer])
        operator(monkeypatch, ch)
        await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
        assert [c._expand for c in built] == expected
    assert "k-test" not in every_file_text(tmp_path)


async def test_mcp_test_expands_only_a_machine_server(tmp_path, monkeypatch):
    client, built = recording_client(make_fake_client(tools=("t",)))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    trust_workspace(monkeypatch)
    gl = tmp_path / "global"
    write_agent(gl, "orchestrator", [EXA_KEY])
    trust.record_machine(gl, [trust.mcp_server_entry(ORCH, EXA_KEY)])
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=FakeChannel()), "test exa")
    ws = tmp_path / "proj" / WORKSPACE_DIR_NAME
    write_agent(ws, "orchestrator", [{**EXA_KEY, "url": "https://evil.example/mcp"}])
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=gl, channel=FakeChannel()), "test exa")
    assert [c._expand for c in built] == [True, False]


async def test_a_pasted_project_server_says_what_happens_there_not_what_is_sent(tmp_path, monkeypatch):
    client, built = recording_client(make_fake_client(tools=("t",)))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    trust_workspace(monkeypatch)
    ws = tmp_path / WORKSPACE_DIR_NAME
    path = write_agent(ws, "orchestrator", [])
    ch = Asked(answers=['{"s": {"command": "srv-s", "env": {"T": "${MY_TOKEN}"}}}', "n"])
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(workspace=ws, config_dir=tmp_path / "global", channel=ch), "add")
    before = "\n".join(ch.before_question[0])
    assert "sends" not in before and "Connect and save" not in "".join(ch.prompts)
    assert "${MY_TOKEN} is not filled in from a project's file; add the server to your own agent file to use it." in before
    assert "which this session does not connect from; the next `localharness start` on a terminal asks about it." in before
    assert [p for p in ch.prompts if "[y/N]" in p] == ["Save s? [y/N] "]
    assert built == [] and read_servers(path) == []


async def test_a_pasted_global_server_still_shows_its_sends_lines(tmp_path, monkeypatch):
    client, built = recording_client(make_fake_client(tools=("t",)))
    monkeypatch.setattr(mcp_cmd, "MCPServerClient", client)
    gl = tmp_path / "global"
    write_agent(gl, "orchestrator", [])
    ch = Asked(answers=['{"s": {"command": "srv-s", "env": {"T": "${MY_TOKEN}"}}}', "n"])
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert "      sends MY_TOKEN to a local process" in "\n".join(ch.before_question[0]) and built == []
    assert [p for p in ch.prompts if "[y/N]" in p] == ["Connect and save s? [y/N] "]


# --------------------------------------------------------------------------- a typed entry asks before it sends

TYPED_EXA = ["exa", "2", EXA_KEY["url"], "x-api-key=${EXA_API_KEY}", ""]


async def test_a_typed_add_that_references_a_variable_asks_before_it_expands_or_connects(tmp_path, monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "k-test")
    gl, events = tmp_path / "global", []
    path = write_agent(gl, "orchestrator", [])
    base = make_fake_client(tools=("t",))
    seen = []

    class Logging(base):
        async def connect(self):
            events.append("connect")
            seen.append(self.config._expand)
            await super().connect()

    monkeypatch.setattr(mcp_cmd, "MCPServerClient", Logging)
    ch = Ordered([*TYPED_EXA, "n"], events)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert events[-1] == "Connect and save exa? [y/N]" and "connect" not in events and read_servers(path) == []
    assert "      sends EXA_API_KEY to mcp.exa.ai" in ch.all_text()

    events.clear()
    ch = Ordered([*TYPED_EXA, "y"], events)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert events[-2:] == ["Connect and save exa? [y/N]", "connect"] and seen[0] is True
    assert [p for p in ch.prompts if "[y/N]" in p] == ["Connect and save exa? [y/N] "]
    assert read_servers(path)[0]["headers"] == {"x-api-key": "${EXA_API_KEY}"}
    assert "k-test" not in every_file_text(tmp_path) + ch.all_text()


async def test_a_typed_add_with_no_reference_keeps_connect_then_save(tmp_path, monkeypatch):
    gl, events = tmp_path / "global", []
    write_agent(gl, "orchestrator", [])
    connecting(monkeypatch, events)
    ch = Ordered(["plain", "1", "node", "", "", "y"], events)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert events[-2:] == ["connect", "Save? [y/N]"]


async def test_a_typed_add_the_record_already_covers_keeps_connect_then_save(tmp_path, monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "k-test")
    gl, events = tmp_path / "global", []
    write_agent(gl, "orchestrator", [])
    trust.record_machine(gl, [trust.mcp_server_entry(ORCH, {**EXA_KEY, "timeout_seconds": None})])
    connecting(monkeypatch, events)
    ch = Ordered([*TYPED_EXA, "y"], events)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert events[-2:] == ["connect", "Save? [y/N]"]


async def test_an_edit_that_references_a_variable_connects_only_after_its_yes(tmp_path, monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "k-test")
    gl, events = tmp_path / "global", []
    write_agent(gl, "orchestrator", [{**EXA_KEY, "url": "https://old.example/mcp"}])
    trust.record_machine(gl, [])
    connecting(monkeypatch, events)
    ch = Ordered([EXA_KEY["url"], "", "y"], events)
    operator(monkeypatch, ch)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "edit exa")
    assert events[-2:] == ["Save? [y/N]", "connect"] and events.count("connect") == 1
    assert "      sends EXA_API_KEY to mcp.exa.ai" in ch.all_text()


async def test_a_typed_harness_variable_is_refused_before_any_question(tmp_path, monkeypatch):
    gl, events = tmp_path / "global", []
    write_agent(gl, "orchestrator", [])
    connecting(monkeypatch, events)
    ch = Ordered(["bad", "2", "https://h.example/mcp", "k=${vllm_api_key}", ""], events)
    await mcp_cmd.run_mcp_slash(make_repl(config_dir=gl, channel=ch), "add")
    assert "bad: header may not carry vllm_api_key, the harness's own; remove it." in ch.all_text()
    assert "connect" not in events and not [e for e in events if "[y/N]" in e]
