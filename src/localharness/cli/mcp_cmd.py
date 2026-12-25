"""`/mcp` slash command: in-session MCP server management for the session's agent.

Spec 15. Operates on the session's agent file (workspace layer shadows global).
Reuses MCPServerClient for test/hot-connect, ToolRegistry for tool registration,
and config/trust.py for the trust gate. No new module in tools/; no new merge logic.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, NamedTuple, Optional
from urllib.parse import urlsplit

import yaml

from localharness.cli.workspace import (
    MACHINE_UNASKED, SHOWN_ENTRIES, SHOWN_NAME, executables_diff, local_operator, machine_diff, mcp_json_notes, uncovered,
    untrusted_remedy, visible_text,
)
from localharness.config import trust
from localharness.config.models import MCPServerConfig
from localharness.core.sanitize import one_line
from localharness.tools.capabilities import mcp_agent_id
from localharness.tools.mcp import (
    REFUSED_VAR, MCPConnectionError, MCPServerClient, harness_variable, mark_expandable, parse_mcp_servers, shown_text,
    var_refs,
)

# ---------------------------------------------------------------------------
# Agent-file helpers
# ---------------------------------------------------------------------------


def _agent_file_path(repl: Any, name: str) -> Optional[Path]:
    """The active agent file for `name`: workspace layer if it exists, else global."""
    workspace = getattr(repl, "_workspace", None)
    config_dir = getattr(repl, "_config_dir", None)
    if workspace is not None:
        ws_path = Path(workspace) / "agents" / f"{name}.yaml"
        if ws_path.is_file():
            return ws_path
    if config_dir is not None:
        gl_path = Path(config_dir) / "agents" / f"{name}.yaml"
        if gl_path.is_file():
            return gl_path
    return None


def _extract_mcp_servers(raw: Any) -> list[dict]:
    """Extract the `tools.mcp_servers` list from a parsed agent-file dict, or []."""
    if not isinstance(raw, dict):
        return []
    tools = raw.get("tools")
    if not isinstance(tools, dict):
        return []
    servers = tools.get("mcp_servers")
    return [s for s in servers if isinstance(s, dict)] if isinstance(servers, list) else []


def _read_agent_servers(repl: Any, name: str) -> list[dict]:
    """The `tools.mcp_servers` list from the active agent file, or []."""
    path = _agent_file_path(repl, name)
    if path is None:
        return []
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return []
    return _extract_mcp_servers(raw)


def _atomic_write_yaml(path: Path, data: dict) -> None:
    """Write YAML atomically: tempfile in same dir → fsync → os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml.dump(data, default_flow_style=False, sort_keys=False)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(yaml_text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _agent_target(repl: Any, name: str) -> Optional[Path]:
    """The agent file a write for `name` lands on, or None when the session has no config dir."""
    workspace = getattr(repl, "_workspace", None)
    config_dir = getattr(repl, "_config_dir", None)
    ws_path = Path(workspace) / "agents" / f"{name}.yaml" if workspace is not None else None
    gl_path = Path(config_dir) / "agents" / f"{name}.yaml" if config_dir is not None else None
    # §7.3: the workspace agent file shadows the global one. Write to the layer
    # that defines the agent (workspace first), else the other layer, else the
    # layer matching the session context (workspace when in a project, else global).
    if ws_path is not None and ws_path.is_file():
        target = ws_path
    elif gl_path is not None and gl_path.is_file():
        target = gl_path
    elif workspace is not None:
        target = ws_path
    elif config_dir is not None:
        target = gl_path
    else:
        return None
    return target


def _in_workspace(repl: Any, path: Path) -> bool:
    """Is `path` inside the session's project (as opposed to the machine's config dir)?"""
    workspace = getattr(repl, "_workspace", None)
    return workspace is not None and Path(path).resolve().is_relative_to(Path(workspace).resolve())


def _write_agent_servers(repl: Any, name: str, servers: list[dict]) -> Optional[Path]:
    """Write `servers` to the active agent file's `tools.mcp_servers`.

    Targeted YAML edit: read the file, modify only `tools.mcp_servers`, write back
    atomically. Never str()/json.dumps a SecretStr — the values here are plain
    strings from YAML. Returns the path written, or None if no target could be
    determined.
    """
    target = _agent_target(repl, name)
    if target is None:
        return None
    raw: dict = {}
    if target.is_file():
        try:
            loaded = yaml.safe_load(target.read_text())
            if isinstance(loaded, dict):
                raw = loaded
        except (OSError, yaml.YAMLError):
            raw = {}
    tools = raw.get("tools")
    if not isinstance(tools, dict):
        tools = {}
        raw["tools"] = tools
    tools["mcp_servers"] = servers
    _atomic_write_yaml(target, raw)
    return target


class _ProvenancedServer(NamedTuple):
    """A server entry with its source layer."""
    data: dict
    source: str  # "workspace" or "global"


def _all_servers_with_provenance(repl: Any, name: str) -> list[_ProvenancedServer]:
    """All servers for `name` with provenance: workspace shadows same-name global."""
    workspace = getattr(repl, "_workspace", None)
    config_dir = getattr(repl, "_config_dir", None)
    ws_servers: list[dict] = []
    gl_servers: list[dict] = []
    if workspace is not None:
        ws_path = Path(workspace) / "agents" / f"{name}.yaml"
        if ws_path.is_file():
            try:
                ws_servers = _extract_mcp_servers(yaml.safe_load(ws_path.read_text()))
            except (OSError, yaml.YAMLError):
                pass
    if config_dir is not None:
        gl_path = Path(config_dir) / "agents" / f"{name}.yaml"
        if gl_path.is_file():
            try:
                gl_servers = _extract_mcp_servers(yaml.safe_load(gl_path.read_text()))
            except (OSError, yaml.YAMLError):
                pass
    result: list[_ProvenancedServer] = []
    ws_names = {s.get("name") for s in ws_servers}
    for s in ws_servers:
        result.append(_ProvenancedServer(data=s, source="workspace"))
    for s in gl_servers:
        if s.get("name") not in ws_names:
            result.append(_ProvenancedServer(data=s, source="global"))
    return result


# ---------------------------------------------------------------------------
# Trust helpers
# ---------------------------------------------------------------------------


def _trust_root(ws_dir: Path) -> Path:
    """The trust root for a workspace dir (one level up, where trusted_workspaces.yaml lives)."""
    return ws_dir.resolve().parent


def _workspace_trusted(repl: Any) -> bool:
    """Is the session's workspace trusted (fingerprint matches recorded)?

    No workspace = no trust gate (True). Never-recorded = untrusted (fail-closed).
    """
    workspace = getattr(repl, "_workspace", None)
    if workspace is None:
        return True
    ws_dir = Path(workspace)
    ws_root = _trust_root(ws_dir)
    snap = trust.executables_snapshot(ws_dir)
    stored = trust.recorded_executables(ws_root)
    if stored is None:
        return False
    return stored["fingerprint"] == trust.fingerprint(snap)


WAITS_FOR_PROJECT_REVIEW = (
    "'{name}' is saved in {path}; the next `localharness start` on a terminal asks about it, "
    "so type /exit and start again to connect it.")
WAITS_FOR_PROJECT_TRUST = (
    "'{name}' is saved in {path} and does not connect in this session: {remedy}; "
    "type /exit first, since each of these applies at the next start.")
WITHHELD_LINE = "⚠ {n} server(s) withheld until you confirm them ({names}): type /exit, then " + MACHINE_UNASKED + "."
TARGET_MOVED = "The agent file to write changed while you were answering (it was {path}); nothing was saved."
NO_PERSON_TO_CONFIRM = (
    "'{name}' is saved in {path}; no person is at this session's terminal to confirm it, so it "
    "connects after you confirm it at a `localharness start` on a terminal.")


def _record_entry(repl: Any, path: Path, server: dict) -> dict:
    """The entry a trust record keeps for `server` in `path`, in the shape that record's snapshot uses."""
    if _in_workspace(repl, path):
        return trust.project_server_entry(path.name, server)
    return trust.mcp_server_entry(f"agents/{path.name}", server)


def _confirmed(repl: Any, path: Path) -> list[dict]:
    """What the record covering `path` holds today: the machine's for a global file, the project's otherwise."""
    if _in_workspace(repl, path):
        rec = trust.recorded_executables(_trust_root(Path(repl._workspace)))
        return rec["servers"] if rec else []
    rec = trust.recorded_machine(Path(repl._config_dir))
    return rec["entries"] if rec else []


def _unconfirmed(repl: Any, path: Path, server: dict) -> list[dict]:
    """The entry for `server` when the record does not cover it, judged against the record and never the file."""
    return uncovered(_confirmed(repl, path), [_record_entry(repl, path, server)])


def _save_lines(repl: Any, path: Path, server: dict) -> str:
    """What a yes to `Save?` would newly confirm, worded as `localharness start` words it."""
    diff = executables_diff if _in_workspace(repl, path) else machine_diff
    return diff(_confirmed(repl, path), _unconfirmed(repl, path, server), removed=False)


def _person_at_terminal(repl: Any) -> bool:
    """A person is at an interactive terminal: the channel's own flag, and a tty on stdin and stdout."""
    return getattr(_channel(repl), "local_operator", False) is True and local_operator(False)


def _withheld_note(repl: Any, config: MCPServerConfig, path: Path, confirmed: bool) -> str | None:
    """None when the entry may connect now, else the line saying what it waits for."""
    name, where = visible_text(config.name), visible_text(path)
    if _in_workspace(repl, path):
        if _workspace_trusted(repl):
            return None
        workspace = Path(repl._workspace)
        decision = trust.is_trusted_tree(workspace)
        if decision is True:
            return WAITS_FOR_PROJECT_REVIEW.format(name=name, path=where)
        remedy = untrusted_remedy("terminal", _trust_root(workspace), recorded_no=decision is False)
        return WAITS_FOR_PROJECT_TRUST.format(name=name, path=where, remedy=remedy)
    if confirmed:
        return None
    rec = trust.recorded_machine(Path(repl._config_dir))
    if rec is not None and _record_entry(repl, path, config.model_dump()) in rec["entries"]:
        return None
    return NO_PERSON_TO_CONFIRM.format(name=name, path=where)


# ---------------------------------------------------------------------------
# Shared builders
# ---------------------------------------------------------------------------


def _build_entry(name: str, transport: str, command: Optional[str], args: list[str],
                 url: Optional[str], env: dict[str, str], headers: dict[str, str],
                 timeout_seconds: Optional[float] = None) -> dict:
    """Build a server entry dict for the agent file."""
    entry: dict = {"name": name, "transport": transport}
    if transport == "stdio":
        entry["command"] = command
        if args:
            entry["args"] = args
        if env:
            entry["env"] = env
    else:
        entry["url"] = url
        if headers:
            entry["headers"] = headers
    if timeout_seconds is not None:
        entry["timeout_seconds"] = timeout_seconds
    return entry


def _format_tool_names(names: list[str]) -> str:
    """The first five tool names, each on one line and cut to 48 characters, and how many more there are."""
    lines = [one_line(n) for n in names[:5]]
    shown = ", ".join(n if len(n) <= 48 else n[:47] + "…" for n in lines)
    return shown + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def _config_from_dict(d: dict) -> MCPServerConfig:
    """Build an MCPServerConfig from a raw agent-file server dict."""
    return MCPServerConfig(
        name=d.get("name", ""),
        transport=str(d.get("transport") or "stdio"),
        command=d.get("command"),
        args=d.get("args", []),
        env=d.get("env", {}),
        url=d.get("url"),
        headers=d.get("headers", {}),
        **({} if d.get("timeout_seconds") is None else {"timeout_seconds": d["timeout_seconds"]}),
    )


def _find_server(servers: list[dict], name: str) -> Optional[dict]:
    """Find a server entry by name, or None."""
    return next((s for s in servers if s.get("name") == name), None)


# ---------------------------------------------------------------------------
# Test connectivity (one-shot)
# ---------------------------------------------------------------------------


async def _test_connect(config: MCPServerConfig) -> tuple[bool, str, list[str]]:
    """One-shot connect test: connect, list tools, disconnect.

    Returns (ok, message, tool_names). On failure, the message is sanitized
    so no configured url or env/header value is exposed.
    """
    client = MCPServerClient(config)
    try:
        await client.connect()
        names = [t.info().name for t in client.tools]
        return True, f"{len(names)} tools", names
    except MCPConnectionError as exc:
        return False, shown_text(str(exc), config), []
    except Exception as exc:
        return False, "Connection failed: " + shown_text(str(exc), config, 300), []
    finally:
        await client.disconnect()


async def _try_connect(repl: Any, config: MCPServerConfig) -> bool:
    """Say what a one-shot connect test of `config` found."""
    await _say(repl, f"Testing '{config.name}'…")
    ok, msg, tool_names = await _test_connect(config)
    if ok:
        await _say(repl, f"  ✓ Connected — {msg}")
        if tool_names:
            await _say(repl, f"    {_format_tool_names(tool_names)}")
    else:
        await _say(repl, f"  ✗ {msg}", style="system.error")
    return ok


# ---------------------------------------------------------------------------
# Session state accessors
# ---------------------------------------------------------------------------


def _session_agent_name(repl: Any) -> str:
    """The session's agent name (from the agentic loop's config)."""
    agent = getattr(repl, "_agent", None)
    if agent is not None:
        config = getattr(agent, "_config", None)
        if config is not None:
            name = getattr(config, "name", None)
            if name:
                return name
    return "orchestrator"


def _tool_registry(repl: Any) -> Any:
    """The live ToolRegistry, or None."""
    agent = getattr(repl, "_agent", None)
    if agent is not None:
        return getattr(agent, "_tools", None)
    return None


def _mcp_manager(repl: Any) -> Any:
    """The live MCPClientManager, or None."""
    return getattr(repl, "_mcp_manager", None)


def _channel(repl: Any) -> Any:
    """The channel (for send_message / read_input), or None."""
    return getattr(repl, "_channel", None)


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------


async def _prompt(repl: Any, text: str) -> str:
    """Read a line of input from the user. Returns '' if no channel."""
    ch = _channel(repl)
    if ch is None:
        return ""
    try:
        return (await ch.read_input(prompt=text)).strip()
    except (EOFError, KeyboardInterrupt):
        return ""


async def _confirm(repl: Any, text: str) -> bool:
    """Ask a y/N question. EOF/KeyboardInterrupt answers No."""
    answer = await _prompt(repl, f"{text} [y/N] ")
    return answer.lower() in ("y", "yes")


async def _say(repl: Any, text: str, style: str = "system.info") -> None:
    """Send a message to the channel. No-op if no channel."""
    ch = _channel(repl)
    if ch is not None:
        await ch.send_message(text, metadata={"style": style})


FROM_PLUGIN = "'{name}' comes from plugin {plugin}; /plugins turns that plugin off."
FROM_MCP_JSON = "'{name}' comes from the project's .mcp.json; edit that file to change it."


def _held_by(repl: Any, name: str) -> tuple[str, str] | None:
    """The plugin or .mcp.json this session's server of that name comes from, if either."""
    manager = _mcp_manager(repl)
    return manager.sources.get(name) if manager is not None else None


async def _unknown(repl: Any, name: str) -> None:
    """Say where a server this session holds from a plugin or .mcp.json is changed, or that the name is unknown."""
    held = _held_by(repl, name)
    shown = one_line(name)
    if held is None:
        await _say(repl, f"Unknown server '{name}'.")
    elif held[0] == "plugin":
        await _say(repl, FROM_PLUGIN.format(name=shown, plugin=one_line(held[1])))
    else:
        await _say(repl, FROM_MCP_JSON.format(name=shown))


# ---------------------------------------------------------------------------
# Hot-connect / hot-remove
# ---------------------------------------------------------------------------


async def _hot_add(repl: Any, config: MCPServerConfig, *, path: Path, confirmed: bool = False) -> str | None:
    """Hot-add a server the entry's gate allows; the line to show, or None when nothing connected."""
    if (note := _withheld_note(repl, config, path, confirmed)) is not None:
        return note
    registry = _tool_registry(repl)
    if registry is None:
        return None
    manager = _mcp_manager(repl)
    if manager is None and (factory := getattr(repl, "_mcp_manager_factory", None)) is not None:
        manager = repl._mcp_manager = await factory()
    if manager is None:
        return None
    client = MCPServerClient(config)
    try:
        await client.connect()
    except Exception:
        return None
    line = await manager.add_client(config.name, client)
    if (tools := getattr(getattr(getattr(repl, "_agent", None), "_config", None), "tools", None)) is not None:
        tools.add[:] = [e for e in tools.add if registry.mcp_server_of(e) is None]
    return line


async def _hot_remove(repl: Any, name: str) -> None:
    """Hot-remove a server: unregister tools, disconnect, drop from manager."""
    registry = _tool_registry(repl)
    manager = _mcp_manager(repl)
    if manager is None or manager.sources.get(name) is not None:
        return
    client = manager.remove_client(name)
    if client is None:
        return
    if registry is not None:
        for tool in client.tools:
            try:
                await registry.unregister(tool.info().name, scope="mcp")
            except Exception:
                pass
    await client.disconnect()


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def _dropped_lines(repl: Any, name: str) -> list[str]:
    """One line per MCP entry the agent file lists in `tools.add`, which the session dropped."""
    registry, path = _tool_registry(repl), _agent_file_path(repl, name)
    if registry is None or path is None:
        return []
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return []
    tools = raw.get("tools") if isinstance(raw, dict) else None
    add = tools.get("add") if isinstance(tools, dict) else None
    return [f"tools.add lists {visible_text(e)}; remove the entry and ask {mcp_agent_id(server)} instead."
            for e in (add if isinstance(add, list) else []) if isinstance(e, str)
            and (server := registry.mcp_server_of(e)) is not None]


def _withheld_names(repl: Any, agent: str, servers: list[_ProvenancedServer], connected: set[str]) -> list[str]:
    """The not-connected servers whose gate refuses them: a project's when it is untrusted, the machine's when unconfirmed."""
    project_open = getattr(repl, "_workspace", None) is None or _workspace_trusted(repl)
    config_dir = getattr(repl, "_config_dir", None)
    rec = trust.recorded_machine(Path(config_dir)) if config_dir is not None else None
    listed = {str(ps.data.get("name") or "") for ps in servers}
    names = [visible_text(ps.data.get("name"))[:SHOWN_NAME] for ps in servers
             if str(ps.data.get("name") or "") not in connected
             and (not project_open if ps.source == "workspace"
                  else rec is not None and trust.mcp_server_entry(f"agents/{agent}.yaml", ps.data) not in rec["entries"])]
    if not project_open:
        names += [visible_text(s["name"])[:SHOWN_NAME] for s in trust.mcp_json_servers(Path(repl._workspace))
                  if s["name"] not in listed | connected]
    return names


async def _list_servers(repl: Any) -> None:
    """List all MCP servers for the session's agent (default action)."""
    name = _session_agent_name(repl)
    servers = _all_servers_with_provenance(repl, name)
    manager = _mcp_manager(repl)
    connected = set(manager.connected_servers) if manager else set()

    workspace = getattr(repl, "_workspace", None)
    notes = [*(manager.said.values() if manager is not None else ()), *_dropped_lines(repl, name),
             *(mcp_json_notes(trust.mcp_json_read(Path(workspace))[1]) if workspace is not None else ())]
    withheld = _withheld_names(repl, name, servers, connected)
    more = [f"and {len(withheld) - SHOWN_ENTRIES} more"] if len(withheld) > SHOWN_ENTRIES else []
    withheld_line = [WITHHELD_LINE.format(n=len(withheld), names=", ".join([*withheld[:SHOWN_ENTRIES], *more]))] if withheld else []

    sources = manager.sources if manager is not None else {}
    def held_transport(n: str) -> str | None:
        return getattr(getattr(manager.get_client(n), "_config", None), "transport", None)

    rows = [(n, (held_transport(n) if n in sources else None) or ps.data.get("transport") or "", f"[{ps.source}]")
            for ps in servers for n in [str(ps.data.get("name") or "")]]
    named = {r[0] for r in rows}
    rows += [(n, held_transport(n) or "—", "") for n in sources if n not in named]
    if not rows:
        await _say(repl, "\n".join([f"No MCP servers configured for '{name}'. /mcp add to create one.", *notes, *withheld_line]))
        return

    lines = [f"MCP Servers — agent: {name}"]
    lines.append(f"{'Name':<16} {'Transport':<16} {'Status':<18} {'Source':<14} {'Tools'}")
    lines.append("─" * 80)
    for sname, transport, source in rows:
        shown_name, transport = visible_text(sname), visible_text(transport)
        kind, owner = sources.get(sname, ("", ""))
        if kind:
            source = f"[plugin {visible_text(owner)}]" if kind == "plugin" else "[.mcp.json]"
        client = None
        if sname in connected:
            status = "● connected"
            client = manager.get_client(sname) if manager else None
            tool_count = f"{len(client.tools)} tools" if client else "—"
        else:
            status = "○ not connected"
            tool_count = "—"
        lines.append(f"{shown_name:<16} {transport:<16} {status:<18} {source}{'':<7} {tool_count}")
        if sname in connected and client:
            held = _format_tool_names([t.info().name.removeprefix(f"{sname}__") for t in client.tools])
            lines.append(f"    held by agent {visible_text(mcp_agent_id(sname))}: {held}")

    if notes:
        lines += ["", *notes]

    if withheld_line:
        lines += ["", *withheld_line]

    lines.append("")
    lines.append("  /mcp add        Add a new server")
    lines.append("  /mcp edit <n>   Edit a server")
    lines.append("  /mcp test <n>   Test connectivity")
    lines.append("  /mcp remove <n> Remove a server")

    await _say(repl, "\n".join(lines))


ADD_NAME_PROMPT = "Name, or paste an mcpServers JSON block: "
PASTE_QUESTION = "Connect and save {name}?"
PROJECT_QUESTION = "Save {name}?"
PASTE_SENDS = "  sends {var} to {dest}"
PROJECT_VAR = "  ${{{var}}} is not filled in from a project's file; add the server to your own agent file to use it."
PROJECT_WAITS = "  It goes into {path}, which this session does not connect from; the next `localharness start` on a terminal asks about it."


async def _save_entry(repl: Any, agent: str, path: Path, entry: dict, shown: list[dict]) -> bool | None:
    """Write `entry` to the file the question showed and adopt `shown`; whether a person confirmed it, None when nothing was written."""
    if _agent_target(repl, agent) != path:
        await _say(repl, TARGET_MOVED.format(path=visible_text(path)), style="system.error")
        return None
    servers = [s for s in _read_agent_servers(repl, agent) if s.get("name") != entry["name"]]
    servers.append(entry)
    _write_agent_servers(repl, agent, servers)
    await _say(repl, f"Saved to {path}")

    person = _person_at_terminal(repl)
    if person and shown and not _in_workspace(repl, path):
        # only the entries this yes was shown are recorded; anything else unconfirmed stays asked about at start
        trust.adopt_entries(Path(repl._config_dir), shown)
    return person


def _destination(config: MCPServerConfig) -> str:
    """Where a configured value would be sent: the URL's host, or a local process."""
    if not config.url:
        return "a local process"
    try:
        host = urlsplit(config.url).hostname
    except ValueError:
        host = None
    return one_line(host)[:100] if host else "an address it cannot read"


async def _refuses(repl: Any, name: str, config: MCPServerConfig) -> bool:
    """Say so and return True when the definition carries a variable the harness owns."""
    if (bad := next(((where, var) for where, var in var_refs(config) if harness_variable(var)), None)) is None:
        return False
    await _say(repl, f"{name}: " + REFUSED_VAR.format(where=bad[0], var=bad[1]), style="system.error")
    return True


async def _paste_one(repl: Any, agent: str, server: dict) -> None:
    """Show one pasted server, ask once, then save and connect it."""
    name = visible_text(server["name"])
    try:
        config = MCPServerConfig(**server)
    except Exception as exc:
        await _say(repl, f"Invalid config: {one_line(str(exc))}", style="system.error")
        return
    if await _refuses(repl, name, config):
        return
    if (path := _agent_target(repl, agent)) is None:
        await _say(repl, "Could not determine agent file path.", style="system.error")
        return
    project = _in_workspace(repl, path)
    if shown := _unconfirmed(repl, path, server):
        await _say(repl, _save_lines(repl, path, server))
    waits = project and (bool(shown) or _withheld_note(repl, config, path, False) is not None)
    for _, var in var_refs(config):
        if project:
            await _say(repl, PROJECT_VAR.format(var=var))
        elif not shown:
            await _say(repl, PASTE_SENDS.format(var=var, dest=_destination(config)))
    if waits:
        await _say(repl, PROJECT_WAITS.format(path=visible_text(path)))
    if not await _confirm(repl, (PROJECT_QUESTION if waits else PASTE_QUESTION).format(name=name)):
        await _say(repl, "Not saved.")
        return
    config._expand = not project
    if (person := await _save_entry(repl, agent, path, server, shown)) is None:
        return
    if (note := _withheld_note(repl, config, path, person)) is not None:
        await _say(repl, note)
        return
    line = await _try_connect(repl, config) and await _hot_add(repl, config, path=path, confirmed=person)
    await _say(repl, line or f"'{name}' saved but not connected this session.")


async def _add(repl: Any) -> None:
    """Add a new MCP server interactively."""
    name = _session_agent_name(repl)

    server_name = await _prompt(repl, ADD_NAME_PROMPT)
    if not server_name:
        await _say(repl, "No name given.")
        return
    if server_name.startswith("{"):
        servers, skipped = parse_mcp_servers(server_name)
        for skipped_name, reason in skipped:
            await _say(repl, f"{skipped_name}: {reason}." if skipped_name
                       else f"That is {reason}; paste the whole block, braces included.")
        for server in servers:
            await _paste_one(repl, name, server)
        return

    transport_choice = await _prompt(repl, "Transport: [1] stdio  [2] streamable_http  → ")
    transport = "streamable_http" if transport_choice.strip() == "2" else "stdio"

    command: Optional[str] = None
    args: list[str] = []
    url: Optional[str] = None
    env: dict[str, str] = {}
    headers: dict[str, str] = {}

    if transport == "stdio":
        command = await _prompt(repl, "Command: ")
        if not command:
            await _say(repl, "No command given.")
            return
        args_str = await _prompt(repl, "Args (space-separated): ")
        args = args_str.split() if args_str else []
        while True:
            kv = await _prompt(repl, "Env (key=value, blank to skip): ")
            if not kv:
                break
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k.strip()] = v.strip()
    else:
        url = await _prompt(repl, "URL: ")
        if not url:
            await _say(repl, "No URL given.")
            return
        while True:
            kv = await _prompt(repl, "Headers (key=value, blank to skip): ")
            if not kv:
                break
            if "=" in kv:
                k, v = kv.split("=", 1)
                headers[k.strip()] = v.strip()

    # Validate with pydantic
    try:
        config = MCPServerConfig(
            name=server_name, transport=transport,
            command=command, args=args, env=env, url=url, headers=headers,
        )
    except Exception as exc:
        await _say(repl, f"Invalid config: {exc}", style="system.error")
        return

    path = _agent_target(repl, name)
    if path is None:
        await _say(repl, "Could not determine agent file path.", style="system.error")
        return
    if await _refuses(repl, visible_text(server_name), config):
        return
    config._expand = not _in_workspace(repl, path)
    entry = _build_entry(server_name, transport, command, args, url, env, headers)
    shown = _unconfirmed(repl, path, entry)
    ask_first = config._expand and bool(shown) and bool(var_refs(config))
    if ask_first:
        await _say(repl, _save_lines(repl, path, entry))
        if not await _confirm(repl, PASTE_QUESTION.format(name=visible_text(server_name))):
            await _say(repl, "Not saved.")
            return
    ok = await _try_connect(repl, config)
    if not ask_first:
        if shown:
            await _say(repl, _save_lines(repl, path, entry))
        if not await _confirm(repl, "Save?"):
            await _say(repl, "Not saved.")
            return

    person = await _save_entry(repl, name, path, entry, shown)
    if person is not None and ok:
        await _say(repl, await _hot_add(repl, config, path=path, confirmed=person)
                   or f"'{server_name}' saved but not connected this session.")


async def _edit(repl: Any, name: str) -> None:
    """Edit an existing MCP server. Pre-fills all fields; blank = keep current."""
    agent_name = _session_agent_name(repl)
    servers = _read_agent_servers(repl, agent_name)
    existing = _find_server(servers, name)
    if existing is None:
        await _unknown(repl, name)
        return

    transport = str(existing.get("transport") or "stdio")
    command = existing.get("command")
    args = list(existing.get("args", []))
    url = existing.get("url")
    env = dict(existing.get("env", {}))
    headers = dict(existing.get("headers", {}))
    timeout = existing.get("timeout_seconds")

    if transport == "stdio":
        new_command = await _prompt(repl, f"Command (current: {visible_text(command or '—')}): ")
        if new_command:
            command = new_command
        new_args = await _prompt(repl, f"Args (current: {visible_text(' '.join(args)) if args else '—'}): ")
        if new_args:
            args = new_args.split()
        while True:
            kv = await _prompt(repl, "Env change (key=value, 'del key', blank to skip): ")
            if not kv:
                break
            if kv.startswith("del "):
                env.pop(kv[4:].strip(), None)
            elif "=" in kv:
                k, v = kv.split("=", 1)
                env[k.strip()] = v.strip()
    else:
        # Mask the URL: show scheme+host only, never the query string (which may carry a token)
        display_url = url or "—"
        if url and "?" in url:
            display_url = url.split("?")[0] + "?●●●●"
        new_url = await _prompt(repl, f"URL (current: {visible_text(display_url)}): ")
        if new_url:
            url = new_url
        while True:
            kv = await _prompt(repl, "Header change (key=value, 'del key', blank to skip): ")
            if not kv:
                break
            if kv.startswith("del "):
                headers.pop(kv[4:].strip(), None)
            elif "=" in kv:
                k, v = kv.split("=", 1)
                headers[k.strip()] = v.strip()

    try:
        config = MCPServerConfig(
            name=name, transport=transport,
            command=command, args=args, env=env, url=url, headers=headers,
            **({} if timeout is None else {"timeout_seconds": timeout}),
        )
    except Exception as exc:
        await _say(repl, f"Invalid config: {exc}", style="system.error")
        return

    if await _refuses(repl, visible_text(name), config):
        return
    entry = _build_entry(name, transport, command, args, url, env, headers, timeout)
    path = _agent_target(repl, agent_name)
    if path is None:
        await _say(repl, "Could not determine agent file path.", style="system.error")
        return
    config._expand = not _in_workspace(repl, path)
    ok = None if _withheld_note(repl, config, path, False) else await _try_connect(repl, config)
    shown = _unconfirmed(repl, path, entry)
    if shown:
        await _say(repl, _save_lines(repl, path, entry))
    if not await _confirm(repl, "Save?"):
        await _say(repl, "Not saved.")
        return

    if _agent_target(repl, agent_name) != path:
        await _say(repl, TARGET_MOVED.format(path=visible_text(path)), style="system.error")
        return

    _write_agent_servers(repl, agent_name, [*(s for s in servers if s.get("name") != name), entry])
    await _say(repl, f"Saved to {path}")

    person = _person_at_terminal(repl)
    if person and shown and not _in_workspace(repl, path):
        # only the entries this yes was shown are recorded; anything else unconfirmed stays asked about at start
        trust.adopt_entries(Path(repl._config_dir), shown)
    await _hot_remove(repl, name)
    if ok is None and _withheld_note(repl, config, path, person) is None:
        ok = await _try_connect(repl, config)
    if ok and (line := await _hot_add(repl, config, path=path, confirmed=person)):
        await _say(repl, line)


async def _test(repl: Any, name: str) -> None:
    """Test connectivity for a named server (one-shot, no persist)."""
    agent_name = _session_agent_name(repl)
    servers = _read_agent_servers(repl, agent_name)
    existing = _find_server(servers, name)
    if existing is None:
        await _unknown(repl, name)
        return

    # If already connected in the live session, just re-list its tools
    manager = _mcp_manager(repl)
    if manager and name in manager.connected_servers:
        client = manager.get_client(name)
        if client:
            tool_names = [t.info().name for t in client.tools]
            lines = [f"Testing '{name}'…", f"  ✓ Connected — {len(tool_names)} tools:"]
            if tool_names:
                lines.append(f"    {_format_tool_names(tool_names)}")
            await _say(repl, "\n".join(lines))
            return

    try:
        config = _config_from_dict(existing)
    except Exception as exc:
        await _say(repl, f"Invalid config: {exc}", style="system.error")
        return

    # The test starts the entry's command: only an entry the session would connect may be tested
    if (path := _agent_file_path(repl, agent_name)) is not None \
            and (note := _withheld_note(repl, config, path, False)) is not None:
        await _say(repl, note, style="system.error")
        return

    mark_expandable([config], trust.machine_servers(Path(repl._config_dir)))
    await _try_connect(repl, config)


async def _remove(repl: Any, name: str) -> None:
    """Remove a named server from config and the live session."""
    agent_name = _session_agent_name(repl)
    servers = _read_agent_servers(repl, agent_name)
    existing = _find_server(servers, name)
    if existing is None:
        await _unknown(repl, name)
        return

    if not await _confirm(repl, f"Remove MCP server '{name}'?"):
        await _say(repl, "Not removed.")
        return

    servers = [s for s in servers if s.get("name") != name]
    path = _write_agent_servers(repl, agent_name, servers)
    if path is None:
        await _say(repl, "Could not determine agent file path.", style="system.error")
        return
    await _say(repl, f"Removed '{name}' from {path}")

    if _in_workspace(repl, path):
        trust.forget_project_servers(_trust_root(Path(repl._workspace)), [(path.name, name)])
    else:
        trust.forget_entries(Path(repl._config_dir), [(f"agents/{path.name}", "mcp_server", name)])

    # Hot-remove from live session
    await _hot_remove(repl, name)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def run_mcp_slash(repl: Any, args: str) -> None:
    """The `/mcp` slash command entry point.

    `repl` is the OrchestratorREPL instance; `args` is the text after `/mcp`.
    """
    args = args.strip()
    if not args:
        await _list_servers(repl)
        return
    if args == "help":
        await _say(repl,
            "/mcp — Manage MCP servers for the session's agent\n"
            "  /mcp               List all servers\n"
            "  /mcp add           Add a new server\n"
            "  /mcp edit <name>   Edit a server\n"
            "  /mcp test <name>   Test connectivity\n"
            "  /mcp remove <name> Remove a server")
        return

    words = args.split()
    verb = words[0]
    if verb == "add":
        await _add(repl)
    elif verb == "edit":
        if len(words) < 2:
            await _say(repl, "Usage: /mcp edit <name>")
        else:
            await _edit(repl, words[1])
    elif verb == "test":
        if len(words) < 2:
            await _say(repl, "Usage: /mcp test <name>")
        else:
            await _test(repl, words[1])
    elif verb == "remove":
        if len(words) < 2:
            await _say(repl, "Usage: /mcp remove <name>")
        else:
            await _remove(repl, words[1])
    else:
        await _say(repl, f"Unknown /mcp subcommand: {verb}. Try /mcp help.")
