"""Only the root of a session `_start_async` builds runs a plugin's session-start commands or is given their text."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import localharness
from localharness.agent.loop import AgentLoop

SRC = Path(localharness.__file__).parent
RUNNER = "plugins/hook_runner.py"
START = "cli/start_cmd.py"
RUNS = {"for_session", "at_start", "run"}


def _name(node: ast.expr) -> str | None:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None


def plugin_text_sites(source: str, path: str) -> list[str]:
    """Where `source` builds an AgentLoop and gives it plugin text."""
    return [f"{path}:{n.lineno}" for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.Call) and _name(n.func) == "AgentLoop" and "plugin_context" in {k.arg for k in n.keywords}]


def runner_sites(source: str, path: str) -> list[str]:
    """Where `source` names the runner's entry points: a call to `for_session` or `at_start`, `hook_runner.run`, or an import of any."""
    found = set()
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.Call) and _name(n.func) in {"for_session", "at_start"}:
            found.add(f"{path}:{n.lineno} {_name(n.func)}")
        elif isinstance(n, ast.Attribute) and n.attr in RUNS and _name(n.value) == "hook_runner":
            found.add(f"{path}:{n.lineno} {n.attr}")
        elif isinstance(n, ast.ImportFrom) and (n.module or "").endswith("hook_runner") and any(a.name in RUNS for a in n.names):
            found.add(f"{path}:{n.lineno} import")
    return sorted(found)


def sources() -> dict[str, str]:
    return {p.relative_to(SRC).as_posix(): p.read_text(encoding="utf-8") for p in SRC.rglob("*.py")}


def test_hooks_run_for_the_root_session_only():
    files = sources()

    given = [s for path, text in files.items() for s in plugin_text_sites(text, path)]
    assert [s.split(":")[0] for s in given] == [START]

    ran = [s for path, text in files.items() if path != RUNNER for s in runner_sites(text, path)]
    assert [s.split(":")[0] + s.split(" ")[1] for s in ran] == [START + "for_session"]

    start = ast.parse(files[START])
    body = next(n for n in ast.walk(start) if isinstance(n, ast.AsyncFunctionDef) and n.name == "_start_async")
    where = {name: [n.lineno for n in ast.walk(body) if isinstance(n, ast.Call) and _name(n.func) == name]
             for name in ("start_plugins", "for_session", "AgentLoop")}
    assert all(len(lines) == 1 for lines in where.values()), where
    assert where["start_plugins"][0] < where["for_session"][0] < where["AgentLoop"][0]

    assert inspect.signature(AgentLoop.__init__).parameters["plugin_context"].default == ()


def test_the_proof_bites():
    child = (SRC / "agent/subagent.py").read_text(encoding="utf-8")
    planted = child.replace("AgentLoop(\n", "AgentLoop(\n            plugin_context=(),\n", 1)

    assert plugin_text_sites(child, "agent/subagent.py") == []
    assert [s.split(":")[0] for s in plugin_text_sites(planted, "agent/subagent.py")] == ["agent/subagent.py"]

    call = "from localharness.plugins import hook_runner\nasync def f():\n    await hook_runner.at_start([], cwd=None, session_id='')\n"
    assert runner_sites(call, "orchestrator/x.py") == ["orchestrator/x.py:3 at_start"]
    assert runner_sites("from localharness.plugins.hook_runner import run\n", "bench/runner.py") == ["bench/runner.py:1 import"]
