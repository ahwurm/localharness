"""A plugin written for another host: its layout read, and its copy installed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from localharness.plugins.convert import LayoutError, read_layout
from tests.external_plugin import make_plugin, skill_md


def files_of(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _layout_error(tmp_path: Path, **kwargs) -> str:
    root = make_plugin(tmp_path / "p", **kwargs)
    with pytest.raises(LayoutError) as caught:
        read_layout(root, files_of(root))
    return str(caught.value)


@pytest.mark.parametrize(("manifest", "expected"), [
    ({"skills": "../escape"}, "skills path ../escape leads outside the plugin; a manifest path must stay inside its folder."),
    ({"agents": ["/etc/passwd"]}, "agents path /etc/passwd leads outside the plugin; a manifest path must stay inside its folder."),
    ({"commands": "./missing"}, "commands path ./missing is not in the plugin."),
])
def test_manifest_path_outside_plugin_refused(tmp_path, manifest, expected):
    assert _layout_error(tmp_path, manifest=manifest) == expected


def test_a_manifest_that_is_not_json_is_refused(tmp_path):
    message = _layout_error(tmp_path, manifest=False, files={".claude-plugin/plugin.json": "{nope"})

    assert message == (".claude-plugin/plugin.json is not valid JSON "
                       "(Expecting property name enclosed in double quotes, line 1); fix the manifest.")


def test_layout_reads_default_and_manifest_paths(tmp_path):
    hooks = {"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "node x.js"}]}]}}
    mcp = json.dumps({"one": {"command": "a"}})
    root = make_plugin(tmp_path / "p", manifest={
        "skills": "./extra", "commands": ["./custom/d.md"], "hooks": {"Stop": []},
        "mcpServers": [{"two": {"url": "https://h.example/mcp"}}, "./b.mcpb"]},
        files={"skills/a/SKILL.md": skill_md("a"), "extra/b/SKILL.md": skill_md("b"), "commands/c.md": "c",
               "custom/d.md": "d", "agents/r.md": "r", "hooks/hooks.json": json.dumps(hooks), ".mcp.json": mcp})

    layout = read_layout(root, files_of(root))

    assert layout.name == "demo"
    assert layout.skills == ("skills", "extra")
    assert layout.commands == ("custom/d.md",)
    assert layout.agents == ("agents/r.md",)
    assert layout.hooks == (hooks["hooks"], {"Stop": []})
    assert layout.mcp[0] == (".mcp.json", mcp)
    assert layout.mcp[1][0] == ".claude-plugin/plugin.json"
    assert json.loads(layout.mcp[1][1]) == {"two": {"url": "https://h.example/mcp"}}
    assert layout.unread == ("./b.mcpb is an MCP bundle (.mcpb or .dxt), which this version does not read.",)


def test_layout_without_a_manifest_reads_a_root_skill(tmp_path):
    root = make_plugin(tmp_path / "p", manifest=False, files={"SKILL.md": skill_md("alpha")})

    layout = read_layout(root, files_of(root))

    assert layout.name is None and layout.skills == ("",)


def test_hooks_file_without_a_hooks_key_is_unread(tmp_path):
    root = make_plugin(tmp_path / "p", files={"hooks/hooks.json": json.dumps({"Stop": []})})

    layout = read_layout(root, files_of(root))

    assert layout.hooks == ()
    assert layout.unread == ("hooks/hooks.json has no top-level hooks key, so its hooks are not read.",)
