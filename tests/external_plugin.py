"""Builders for a plugin written in the Claude Code layout, for tests."""
from __future__ import annotations

import json
from pathlib import Path

import yaml


def skill_md(name: str | None, description: str = "Use when testing.") -> str:
    head = [f"name: {name}"] if name is not None else []
    return "\n".join(["---", *head, f"description: {description}", "---", "", "Steps.", ""])


def make_plugin(root: Path, name: str = "demo", *, manifest: dict | None | bool = None,
                files: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    entries = dict(files or {})
    if manifest is not False:
        entries[".claude-plugin/plugin.json"] = json.dumps({"name": name} | (manifest or {}))
    for rel, text in entries.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return root


def hooks_json(*commands: str, event: str = "SessionStart") -> dict[str, str]:
    """The plugin file that declares `commands` under `event`, for `make_plugin(files=...)`."""
    return {"hooks/hooks.json": json.dumps({"hooks": {event: [{"hooks": [{"type": "command", "command": c} for c in commands]}]}})}


def enable(g: Path, name: str) -> None:
    """The overrides entry an enable writes for an installed external plugin: its flag, hash, compared set and source."""
    from localharness.plugins import external

    path = g / "overrides.yaml"
    held = (yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None) or {}
    held[name] = {"enabled": True, **external.record(external.enable_walk(g, name), external.source_of(g, name))}
    path.write_text(yaml.safe_dump(held), encoding="utf-8")
