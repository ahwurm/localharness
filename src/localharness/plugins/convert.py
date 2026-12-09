"""Reading a plugin written for another host: the Claude Code layout."""
from __future__ import annotations

import json
import math
import posixpath
import re
import shlex
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, get_args

import yaml

from localharness.config.models import AgentColor, AgentConfig
from localharness.core.sanitize import one_line

MANIFEST = ".claude-plugin/plugin.json"
HOOKS_FILE = "hooks/hooks.json"
MCP_FILE = ".mcp.json"
_BUNDLE = re.compile(r"\.(mcpb|dxt)$", re.IGNORECASE)
_DRIVE = re.compile(r"[A-Za-z]:")
PLUGIN_ROOT_VAR = "CLAUDE_PLUGIN_ROOT"  # the host's path to the installed copy: set by the host, never by the person
LEFT_OUT = ("tests", "test", "docs", ".changeset", ".github")  # folders at the installed root that a copy leaves out
_ROOT_PREFIX = "${" + PLUGIN_ROOT_VAR
_ROOT_REF = _ROOT_PREFIX + "}"
_UP_STEP = re.compile(r"(^|[/\\])\.\.([/\\]|$)")
_PART = re.compile(r"[A-Za-z0-9._-]{1,64}")
NAME_RULE = "letters, digits, '.', '_' and '-' only, up to 64 characters"


def shaped(path: str) -> bool:
    """Whether every component of a path inside a plugin is identifier-shaped, so no text a plugin chose can ride in it."""
    return all(_PART.fullmatch(part) and part not in (".", "..") for part in path.split("/") if part)
_TAILS = {"commands": " or an object", "hooks": ", an object or a list of them",
          "mcpServers": ", an object or a list of them"}


class LayoutError(ValueError):
    """The message is the whole line the person is shown."""


@dataclass(frozen=True)
class Layout:
    name: str | None
    skills: tuple[str, ...]
    commands: tuple[str, ...]
    command_map: Mapping[str, Any]
    agents: tuple[str, ...]
    hooks: tuple[Mapping[str, Any], ...]
    mcp: tuple[tuple[str, str], ...]
    unread: tuple[str, ...]


def _shown(raw: object) -> str:
    return one_line(str(raw))[:100]


def left_out_folder(rel: str) -> str | None:
    """The left-out folder a path below the plugin root starts in, or None."""
    folder = rel.partition("/")[0]
    return folder if folder in LEFT_OUT else None


def not_installed(path: str, folder: str) -> str:
    return f"{_shown(path)} is not installed ({folder}/ is left out of every install)"


def _wrong_type(field: str) -> LayoutError:
    return LayoutError(f"{field} in plugin.json must be a path, a list of paths{_TAILS.get(field, '')}; fix the manifest.")


def _is_dir(rel: str, files: Mapping[str, bytes]) -> bool:
    return rel == "" or any(name.startswith(rel + "/") for name in files)


def _resolve(field: str, raw: object, files: Mapping[str, bytes], kind: Literal["file", "dir", "any"] = "any") -> str:
    if not isinstance(raw, str):
        raise _wrong_type(field)
    shown = _shown(raw)
    if raw.startswith(("/", "\\")) or _DRIVE.match(raw):
        outside = True
    else:
        rel = posixpath.normpath(raw)
        outside = rel == ".." or rel.startswith("../")
    if outside:
        raise LayoutError(f"{field} path {shown} leads outside the plugin; a manifest path must stay inside its folder.")
    rel = "" if rel == "." else rel
    if field in ("skills", "commands") and not shaped(rel):
        raise LayoutError(f"{field} path {shown} has a name that is not {NAME_RULE}; rename it in the plugin.")
    found ={"file": rel in files, "dir": _is_dir(rel, files), "any": rel in files or _is_dir(rel, files)}[kind]
    if not found:
        if (folder := left_out_folder(rel)) and folder not in files:
            raise LayoutError(f"will not run: {not_installed(raw, folder)}.")
        raise LayoutError(f"{field} path {shown} is not in the plugin.")
    return rel


def _load(rel: str, files: Mapping[str, bytes], fix: str) -> tuple[str, Any]:
    try:
        text = files[rel].decode("utf-8-sig")
        return text, json.loads(text)
    except UnicodeDecodeError:
        raise LayoutError(f"{rel} is not valid JSON (not UTF-8 text); {fix}") from None
    except json.JSONDecodeError as exc:
        raise LayoutError(f"{rel} is not valid JSON ({exc.msg}, line {exc.lineno}); {fix}") from None


def _entries(manifest: Mapping[str, Any], field: str) -> list[Any] | None:
    if field not in manifest:
        return None
    value = manifest[field]
    return value if isinstance(value, list) else [value]


def _markdown(field: str, raw: object, files: Mapping[str, bytes], unread: list[str]) -> list[str]:
    rel = _resolve(field, raw, files)
    if rel in files:
        if rel.endswith(".md"):
            return [rel]
        unread.append(f"{field} path {_shown(raw)} is not a .md file, so it is not read.")
        return []
    prefix = rel + "/" if rel else ""
    return sorted(name for name in files if name.startswith(prefix) and name.endswith(".md"))


def _hook_events(rel: str, files: Mapping[str, bytes], fix: str, unread: list[str]) -> Mapping[str, Any] | None:
    try:
        data = _load(rel, files, fix)[1]
    except LayoutError as exc:
        unread.append(str(exc).removesuffix(f"; {fix}") + ", so its hooks are not read.")
        return None
    events = data.get("hooks") if isinstance(data, dict) else None
    if isinstance(events, dict):
        return events
    unread.append(f"{rel} has no top-level hooks key, so its hooks are not read.")
    return None


def read_layout(folder: Path, files: Mapping[str, bytes]) -> Layout:
    """The one reader of the Claude Code layout, from the bytes it is given; a second host's layout is added here."""
    manifest: Mapping[str, Any] = {}
    if MANIFEST in files:
        manifest = _load(MANIFEST, files, "fix the manifest.")[1]
        if not isinstance(manifest, dict):
            raise LayoutError(f"{MANIFEST} must hold one JSON object; fix the manifest.")
    unread: list[str] = []

    skills = ["skills"] if _is_dir("skills", files) else []
    declared = _entries(manifest, "skills")
    skills += [_resolve("skills", raw, files, "dir") for raw in declared or []]
    if not skills and declared is None and "SKILL.md" in files:
        skills = [""]

    command_map: Mapping[str, Any] = {}
    declared = _entries(manifest, "commands")
    if declared is None:
        commands = sorted(n for n in files if n.startswith("commands/") and n.endswith(".md") and n.count("/") == 1)
    elif isinstance(manifest["commands"], dict):
        command_map, commands = manifest["commands"], []
    else:
        commands = [c for raw in declared for c in _markdown("commands", raw, files, unread)]

    declared = _entries(manifest, "agents")
    if declared is None:
        agents = sorted(n for n in files if n.startswith("agents/") and n.endswith(".md"))
    else:
        agents = [a for raw in declared for a in _markdown("agents", raw, files, unread)]

    hooks: list[Mapping[str, Any]] = []
    if HOOKS_FILE in files and (events := _hook_events(HOOKS_FILE, files, "fix the file.", unread)) is not None:
        hooks.append(events)
    for raw in _entries(manifest, "hooks") or []:
        if isinstance(raw, dict):
            hooks.append(raw)
        elif (events := _hook_events(_resolve("hooks", raw, files, "file"), files, "fix the file.", unread)) is not None:
            hooks.append(events)

    mcp: list[tuple[str, str]] = []
    if MCP_FILE in files:
        mcp.append((MCP_FILE, _load(MCP_FILE, files, "fix the file.")[0]))
    for raw in _entries(manifest, "mcpServers") or []:
        if isinstance(raw, dict):
            mcp.append((MANIFEST, json.dumps(raw)))
        elif isinstance(raw, str) and (_BUNDLE.search(raw) or raw.startswith("https://")):
            unread.append(f"{_shown(raw)} is an MCP bundle (.mcpb or .dxt), which this version does not read.")
        else:
            rel = _resolve("mcpServers", raw, files, "file")
            mcp.append((rel, _load(rel, files, "fix the file.")[0]))

    name = manifest.get("name")
    return Layout(
        name=name.strip() or None if isinstance(name, str) else None,
        skills=tuple(dict.fromkeys(skills)), commands=tuple(dict.fromkeys(commands)), command_map=command_map,
        agents=tuple(dict.fromkeys(agents)), hooks=tuple(hooks), mcp=tuple(mcp), unread=tuple(unread))


def _hooks_in(groups: Any) -> Iterable[tuple[Any, Mapping[str, Any]]]:
    for group in groups if isinstance(groups, list) else ():
        hooks = group.get("hooks") if isinstance(group, Mapping) else None
        yield from ((group.get("matcher"), h) for h in hooks if isinstance(h, Mapping)) if isinstance(hooks, list) else ()


@dataclass(frozen=True)
class HookEntry:
    event: str
    command: str
    timeout: Any
    matcher: Any = None


def _word(text: str) -> str:
    """One shell word for an exec-form hook's text, a root reference left for the shell to expand."""
    return ('"' + _ROOT_REF + '"').join(shlex.quote(part) if part else "" for part in text.split(_ROOT_REF)) or "''"


def hook_entries(maps: Iterable[Mapping[str, Any]]) -> tuple[HookEntry, ...]:
    """Every command hook in the maps, in order, as the plugin wrote it."""
    found: list[HookEntry] = []
    for events in maps:
        for event, groups in events.items() if isinstance(events, Mapping) else ():
            for matcher, hook in _hooks_in(groups):
                command, args = hook.get("command"), hook.get("args")
                if hook.get("type") == "command" and isinstance(command, str):
                    exec_form = isinstance(args, list) and all(isinstance(a, str) for a in args)
                    found.append(HookEntry(str(event), " ".join(map(_word, [command, *args])) if exec_form else command, hook.get("timeout"), matcher))
    return tuple(found)


def hook_commands(maps: Iterable[Mapping[str, Any]]) -> tuple[tuple[str, str], ...]:
    """Every command hook as (event, command), read as data and never run."""
    return tuple(dict.fromkeys((e.event, e.command) for e in hook_entries(maps)))


def with_plugin_root(server: dict, root: Path) -> dict | str:
    """The server with the installed folder filled into a local server's command, args and env, or why it must not run."""
    if any(_ROOT_PREFIX in text for text in (server.get("url", ""), *server.get("headers", {}).values())):
        return f"{_ROOT_REF} is filled in only in a local server's command, args and env"
    if server.get("transport") != "stdio":
        return server
    escaping: list[str] = []
    absent: list[str] = []

    base = root.as_posix()

    def fill(text: str) -> str:
        head, ref, tail = text.partition(_ROOT_REF)
        stays = posixpath.normpath(base + tail.replace("\\", "/"))
        if ref and not ((tail == "" or tail.startswith("/")) and "${" not in tail and not head.endswith(("/", "\\"))
                        and not _UP_STEP.search(head) and (stays == base or stays.startswith(base + "/"))):
            escaping.append(text)
        elif ref and "/" in (below := tail[1:]) and (folder := left_out_folder(below)):
            absent.append(not_installed(below, folder))
        return text.replace(_ROOT_REF, str(root))

    out = dict(server, command=fill(server["command"]))
    if "args" in server:
        out["args"] = [fill(a) for a in server["args"]]
    out["env"] = {**{k: fill(v) for k, v in server.get("env", {}).items()}, PLUGIN_ROOT_VAR: str(root)}
    return f"{_shown(escaping[0])} leads outside the plugin's folder" if escaping else absent[0] if absent else out


# The one table from Claude Code's tool names to local tools; a name not here has no local tool.
CLAUDE_TOOLS = MappingProxyType({
    "Bash": "bash_exec", "Read": "read", "Write": "write", "Edit": "edit", "Grep": "grep", "Glob": "glob",
    "WebFetch": "web_fetch", "WebSearch": "web_search", "Task": "agent", "Skill": "skill"})
_BY_LOWER = {name.lower(): tool for name, tool in CLAUDE_TOOLS.items()}
_WEB = {CLAUDE_TOOLS["WebFetch"], CLAUDE_TOOLS["WebSearch"]}
_HOST = {CLAUDE_TOOLS[name] for name in ("Bash", "Write", "Edit")}
AGENT_KEYS = ("name", "description", "tools")
SKILL_DIR_VAR = "CLAUDE_SKILL_DIR"
ARGUMENTS_VAR = "ARGUMENTS"
_VARIABLE = re.compile(rf"\$\{{({PLUGIN_ROOT_VAR}|{SKILL_DIR_VAR})\}}|\${ARGUMENTS_VAR}(?![\w\[])")
_LIST_COMMA = re.compile(r",(?![^()]*\))")
_MAX_LINE = 1024


def map_tools(value: object) -> tuple[list[str], list[str]]:
    """A Claude Code tool list, text or list, as local tool names and the names with no local tool; it only narrows."""
    items = _LIST_COMMA.split(value) if isinstance(value, str) else value if isinstance(value, list) else [value]
    mapped: dict[str, None] = {}
    dropped: dict[str, None] = {}
    for item in items:
        name = str(item).strip()
        if not name:
            continue
        if tool := _BY_LOWER.get(name.lower()):
            mapped[tool] = None
        else:
            dropped[one_line(name)[:64]] = None
    return list(mapped), list(dropped)


@dataclass(frozen=True)
class PluginAgent:
    name: str
    config: dict
    ignored: tuple[str, ...]
    dropped: tuple[str, ...]
    lost_web: bool
    delegates: bool
    denied_held: tuple[str, ...] = ()


def fill(text: str, values: Mapping[str, str]) -> str:
    """The plugin's own variables replaced by their values in one pass; positional arguments and !`cmd` are left as written."""
    return _VARIABLE.sub(lambda m: values.get(m[1] or ARGUMENTS_VAR, m[0]), text)


_INCLUDE = re.compile(r"(?<![\w@])@([^\s`'\"()<>]+)")


def resolve_includes(text: str, files: Mapping[str, object], root: Path) -> str:
    """Each `@path` that ends in a file of this plugin, pointed at that file in the installed copy."""
    def placed(found: re.Match) -> str:
        path = found[1].rstrip(".,;:")
        parts = path.split("/")
        rel = next((tail for i in range(len(parts) - 1) if (tail := "/".join(parts[i:])) in files), None)
        return found[0] if rel is None else f"@{root / rel}{found[1][len(path):]}"
    return _INCLUDE.sub(placed, text)


def _frame(text: str) -> tuple[list[str] | None, list[str]]:
    lines = text.split("\n")
    close = next((i for i, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), None)
    return (None, lines) if lines[0].rstrip() != "---" or close is None else (lines[1:close], lines[close + 1:])


def _split(text: str) -> tuple[dict, str] | str:
    front, rest = _frame(text)
    if front is None:
        return {}, text
    block = "\n".join(front)
    try:
        data = yaml.safe_load(block)
        anchored = any(isinstance(t, (yaml.AnchorToken, yaml.AliasToken)) for t in yaml.scan(block))
    except Exception:
        return "its frontmatter is not valid YAML; fix the YAML between the --- lines, and quote a value that has ': ' in it"
    if anchored:
        return "its frontmatter uses YAML anchors or aliases; write each value out in full"
    if not isinstance(data, dict | None):
        return "its frontmatter is not a YAML mapping"
    return data or {}, "\n".join(rest)


def convert_agent(stem: str, text: str, values: Mapping[str, str]) -> PluginAgent | str:
    """An agents/*.md as agent-file fields, or why it cannot be one."""
    split = _split(text)
    if isinstance(split, str):
        return split
    data, body = split
    name = data["name"] if isinstance(data.get("name"), str) else stem
    try:
        AgentConfig.validate_name_format(name)
    except ValueError:
        return "its name must be lower-case letters, digits and hyphens, at most 64 characters"
    role = fill(body, values).strip()
    if not role:
        return "it has no text after its frontmatter to be its role"
    config: dict = {"name": name, "role": role}
    if isinstance(data.get("description"), str) and (purpose := one_line(data["description"])[:_MAX_LINE]):
        config["purpose"] = purpose
    colored = data.get("color") in get_args(AgentColor)
    if colored:
        config["color"] = data["color"]
    dropped: list[str] = []
    delegates = lost_web = False
    if data.get("tools") is not None:
        mapped, dropped = map_tools(data["tools"])
        delegates = CLAUDE_TOOLS["Task"] in mapped
        if lost_web := bool(_WEB & set(mapped) and _HOST & set(mapped)):
            mapped = [t for t in mapped if t not in _WEB]
        config["tools"] = {"add": mapped}
    ignored = sorted({one_line(str(key))[:64] for key in data if key not in AGENT_KEYS and not (key == "color" and colored)})
    denied = map_tools(data["disallowedTools"])[0] if data.get("disallowedTools") is not None else []
    held = tuple(t for t in denied if t in config.get("tools", {}).get("add", ()))
    return PluginAgent(name, config, tuple(ignored), tuple(dropped), lost_web, delegates, held)


class _FlowLists(yaml.SafeDumper):
    pass


_FlowLists.add_representer(list, lambda dumper, items: dumper.represent_sequence("tag:yaml.org,2002:seq", items, flow_style=True))


def with_keys(text: str, keys: Mapping[str, object]) -> str:
    """The text with each key set as its frontmatter's last line, a frontmatter added when it has none."""
    front, rest = _frame(text)
    added = [line for key, value in keys.items() for line in yaml.dump(
        {key: value}, Dumper=_FlowLists, default_flow_style=False, allow_unicode=True, sort_keys=False, width=math.inf).splitlines()]
    return "\n".join(["---", *(front or []), *added, "---", *rest])


def convert_command(stem: str, text: str, values: Mapping[str, str]) -> tuple[str, str] | str:
    """A commands/*.md as a SKILL.md, or why it cannot be one."""
    filled = fill(text, values)
    split = _split(filled)
    if isinstance(split, str):
        return split
    data, body = split
    given = data.get("description")
    description = one_line(given)[:_MAX_LINE] if isinstance(given, str) else ""
    description = description or next(
        (line for raw in body.splitlines() if (line := one_line(raw.lstrip("# ").strip())[:_MAX_LINE])), "")
    if not description:
        return "it has no description and no text"
    return stem, with_keys(filled, {"name": stem} | ({"description": description} if description != given else {}))
