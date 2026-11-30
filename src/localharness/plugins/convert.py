"""Reading a plugin written for another host: the Claude Code layout."""
from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from localharness.core.sanitize import one_line

MANIFEST = ".claude-plugin/plugin.json"
HOOKS_FILE = "hooks/hooks.json"
MCP_FILE = ".mcp.json"
_BUNDLE = re.compile(r"\.(mcpb|dxt)$", re.IGNORECASE)
_DRIVE = re.compile(r"[A-Za-z]:")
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
    found = {"file": rel in files, "dir": _is_dir(rel, files), "any": rel in files or _is_dir(rel, files)}[kind]
    if not found:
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
    data = _load(rel, files, fix)[1]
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
