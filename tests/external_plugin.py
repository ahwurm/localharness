"""Builders for a plugin written in the Claude Code layout, for tests."""
from __future__ import annotations

import json
from pathlib import Path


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
