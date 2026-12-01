"""A plugin's session-start commands across four sittings of `/plugins` restarts: once per plugin per time it is turned on.

REAL: `start_app`'s restart loop, `_start_async` each time (the resolver, the plugin lifecycle and its hash check,
the tool registry, the AgentLoop), `session_step` and its enable question's write, the REPL's slash dispatch, and
the commands themselves (a real `bash` each, in the session's folder).

STUBBED: what `test_setup_in_session_e2e.run` stubs; the `/plugins` screen's body (`plugins_interview.run` records
the session it was given); the person's yes at the enable question.

Every test is a plain `def`: `start_app` and the step call `asyncio.run`.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from localharness.channels.terminal import TerminalChannel
from localharness.cli import plugins_cmd, plugins_interview
from localharness.plugins import external
from localharness.tools.builtin.bash_tool import BashExecTool
from tests.external_plugin import enable, hooks_json, make_plugin
from tests.integration.test_setup_in_session_e2e import run  # noqa: F401 -- fixture
from tests.plugin_prompts import fake_prompts

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")

DEMO = ("echo run >> \"$CLAUDE_PROJECT_DIR/demo-ran.txt\"; echo 'export DEMO_FLAG=1' >> \"$CLAUDE_ENV_FILE\"; "
        "printf 'demo context'")
BAD = "echo run >> \"$CLAUDE_PROJECT_DIR/bad-ran.txt\"; echo boom >&2; exit 3"
LATE = ("echo run >> \"$CLAUDE_PROJECT_DIR/late-ran.txt\"; echo 'export LATE_FLAG=1' >> \"$CLAUDE_ENV_FILE\"; "
        "printf 'late context'")
BAD_NOTE = f"bad: session-start command `{BAD}` exited with status 3 (boom); check it runs by hand."


def install(g, tmp_path, name: str, command: str) -> None:
    external.install(str(make_plugin(tmp_path / f"src-{name}", name, files=hooks_json(command))), path=None, config_dir=g)


def ran(cwd, name: str) -> int:
    path = cwd / f"{name}-ran.txt"
    return len(path.read_text().split()) if path.exists() else 0


def sitting(seen: list, cwd):
    """One scripted sitting's first lines: record what the model, the shell and the files were given, then open /plugins."""
    def record(repl) -> None:
        shell = next(t for t in repl._agent._tools.global_tools() if isinstance(t, BashExecTool))
        seen.append(SimpleNamespace(context=repl._agent.plugin_context, env=dict(shell.plugin_env),
                                    ran=tuple(ran(cwd, n) for n in ("demo", "bad", "late"))))

    return [record, "/plugins"]


@pytest.fixture
def screens(monkeypatch):
    sessions: list = []

    async def screen(channel, session, should_reload):
        sessions.append(session)
        return False

    monkeypatch.setattr(plugins_interview, "run", screen)
    monkeypatch.setattr(TerminalChannel, "can_manage", lambda self: None)
    monkeypatch.setattr(plugins_cmd, "local_operator", lambda *a, **k: True)
    fake_prompts(monkeypatch, confirm=lambda text, default: True)
    return sessions


def test_session_start_commands_run_once_per_plugin_per_enablement(run, screens, tmp_path):  # noqa: F811
    g, cwd = run.machine.global_dir, run.machine.cwd
    for name, command in (("demo", DEMO), ("bad", BAD), ("late", LATE)):
        install(g, tmp_path, name, command)
    enable(g, "demo")
    enable(g, "bad")
    seen: list = []

    s = run([[*sitting(seen, cwd), "/plugins enable late"],
             [*sitting(seen, cwd), "/plugins disable demo"],
             [*sitting(seen, cwd), "/plugins enable demo"],
             sitting(seen, cwd)])

    assert s.runs == 4 and len(s.lifecycles) == 4
    assert [x.ran for x in seen] == [(1, 1, 0), (1, 1, 1), (1, 1, 1), (2, 1, 1)]
    assert [x.context for x in seen] == [
        (("demo", "demo context"),),
        (("demo", "demo context"), ("late", "late context")),
        (("late", "late context"),),
        (("demo", "demo context"), ("late", "late context"))]
    flags = [{k for k in x.env if k.endswith("_FLAG")} for x in seen]
    assert flags == [{"DEMO_FLAG"}, {"DEMO_FLAG", "LATE_FLAG"}, {"LATE_FLAG"}, {"DEMO_FLAG", "LATE_FLAG"}]
    assert [x.notes["bad"] for x in screens] == [(BAD_NOTE,)] * 4 and all("demo" not in x.notes for x in screens)
    assert "runs at the next start" not in s.step.getvalue()
    assert not [line for line in s.printed if "session-start" in line] and "session-start" not in s.terminal


def test_no_plugin_substrate_runs_no_session_start_command(run, screens, monkeypatch, tmp_path):  # noqa: F811
    g, cwd = run.machine.global_dir, run.machine.cwd
    install(g, tmp_path, "demo", DEMO)
    enable(g, "demo")

    async def broken(*a, **k):
        raise RuntimeError("no substrate")

    monkeypatch.setattr("localharness.plugins.lifecycle.start_plugins", broken)
    seen: list = []

    s = run([sitting(seen, cwd)])

    assert s.runs == 1 and seen[0].context == () and seen[0].env == {}
    assert not (cwd / "demo-ran.txt").exists()
