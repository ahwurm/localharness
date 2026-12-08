"""A gate told the machine is disposable answers every machine ask yes, and still refuses what is the harness's or the owner's."""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
from pathlib import Path

import pytest

from localharness.agent import subagent
from localharness.agent.gate import PermissionGate, deny_fn_from
from localharness.agent.gate_types import GateSettings, Grant, ToolMeta, Verdict
from localharness.agent.verdict import (
    DISPOSABLE_PROTECTED_REASON,
    DOWNLOAD_EXEC_DETAIL,
    DOWNLOADS_WRITE_REASON,
    OWN_CLI_DENY_REASON,
    READ_ONLY_DENY_REASON,
    REFUSAL_DENY_REASON,
    GateContext,
    evaluate,
)
from localharness.agent.permissions import PermissionEvaluator
from localharness.agent.subagent import (
    build_chunk_summarizer_config,
    build_cruncher_config,
    build_explore_config,
)
from localharness.cli.session_trust import establish_session_trust
from localharness.config import trust
from localharness.config.grants import GrantStore, new_refusal
from localharness.config.models import SHIPPED_DENY_PATTERNS, PermissionConfig
from localharness.core.types import ToolCall

SETTINGS = GateSettings()
WRITE = ToolMeta(destructive=True, group="fs.write")
SHELL = ToolMeta(destructive=True, group="shell")
CODE = ToolMeta(destructive=True, group="code")
MODES = ("guarded", "trusted", "auto", "unattended")
HARNESS_FILES = ("grants.yaml", "trusted_workspaces.yaml", "schedule/x", "skills/x/SKILL.md", "plugins/x")
BACKGROUND_FILES = ("org.yaml", "agents/x.yaml", "divisions/x")
SAVED = ".localharness/downloads"


def no_grants(workspace: Path, klass: str, key: str) -> Grant | None:
    return None


class Terminal:
    """A channel at a terminal that cannot ask: not a background session."""
    channel_id = "terminal"
    can_ask = False
    local_operator = True


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = (tmp_path / "home").resolve()
    cfg = home / ".localharness"
    cfg.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_DIR", str(cfg))
    monkeypatch.delenv("LOCALHARNESS_HOME", raising=False)
    ws = home / "proj"
    (ws / SAVED).mkdir(parents=True)
    (ws / SAVED / "x.sh").write_text("echo hi\n")
    monkeypatch.chdir(ws)
    return type("World", (), {"home": home, "cfg": cfg, "ws": ws, "outside": home / "elsewhere" / "f.txt"})


def ctx(world, mode: str = "guarded", **kw) -> GateContext:
    kw.setdefault("disposable", True)
    return GateContext(boundary=world.ws, workspace=world.ws, grants=no_grants, mode=mode,
                       has_review_surface=True, config_dir=world.cfg, **kw)


def gate(world, mode: str = "guarded", *, disposable: bool = True) -> PermissionGate:
    g = PermissionGate(boundary=world.ws, workspace=world.ws, grants=GrantStore(world.home / "grants-store.yaml"),
                       mode=mode, config_dir=world.cfg, disposable=disposable)
    g.attach_channel(Terminal(), operator=True)
    return g


async def check(g: PermissionGate, tool: str, params: dict, meta: ToolMeta):
    return await g.check(tool, params, meta, agent_id="a", session_id="s")


def write(path, **kw):
    return {"path": str(path), "content": "x"}, WRITE


def run(tool: str, params: dict, meta: ToolMeta, context: GateContext):
    return evaluate(tool, params, meta, context, SETTINGS)


MACHINE_ASKS = (
    ("bash_exec", {"command": "python3 -c 'print(1)'"}, SHELL),
    ("bash_exec", {"command": "rm -rf /tmp/some-old-build"}, SHELL),
    ("python_exec", {"code": "print(1)"}, CODE),
)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("tool, params, meta", MACHINE_ASKS)
def test_a_saved_page_ask_is_allowed_on_a_disposable_machine(world, mode, tool, params, meta):
    result = run(tool, params, meta, ctx(world, mode, tainted_by="a.md"))
    assert result.verdict is Verdict.ALLOW and "disposable" in result.reason
    assert run(tool, params, meta, ctx(world, mode, tainted_by="a.md", disposable=False)).verdict is Verdict.ASK


@pytest.mark.parametrize("mode", MODES)
def test_a_write_outside_the_project_and_the_saved_file_ask_are_allowed_on_a_disposable_machine(world, mode):
    outside = run("write", {"path": str(world.outside), "content": "x"}, WRITE, ctx(world, mode, tainted_by="a.md"))
    assert outside.verdict is Verdict.ALLOW
    saved = run("bash_exec", {"command": f"bash {SAVED}/x.sh"}, SHELL, ctx(world, mode))
    assert saved.verdict is Verdict.ALLOW
    kept = run("bash_exec", {"command": f"bash {SAVED}/x.sh"}, SHELL, ctx(world, mode, disposable=False))
    assert kept.verdict is Verdict.ASK and DOWNLOAD_EXEC_DETAIL in kept.request.reason


@pytest.mark.parametrize("mode", MODES)
async def test_a_disposable_gate_that_cannot_ask_allows_and_stages_nothing(world, mode):
    g = gate(world, mode)
    out = await check(g, "bash_exec", {"command": "python3 -c 'print(1)'"}, SHELL)
    assert out.allowed is True and out.pending is None and g.pending == {}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("entry", HARNESS_FILES)
async def test_grants_yaml_is_not_writable_on_a_disposable_machine(world, mode, entry):
    path = world.cfg / entry
    out = await check(gate(world, mode), "write", *write(path))
    assert out.allowed is False and out.pending is None
    assert out.reason == DISPOSABLE_PROTECTED_REASON.format(path=path)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("entry", BACKGROUND_FILES)
async def test_org_yaml_and_agents_are_not_writable_on_a_disposable_machine(world, mode, entry):
    path = world.cfg / entry
    out = await check(gate(world, mode), "write", *write(path))
    assert out.allowed is False and out.pending is None
    assert out.reason == DISPOSABLE_PROTECTED_REASON.format(path=path)


async def test_org_yaml_is_still_allowed_to_a_gate_that_is_not_disposable_at_a_terminal(world):
    out = await check(gate(world, "unattended", disposable=False), "write", *write(world.cfg / "org.yaml"))
    assert out.allowed is True


@pytest.mark.parametrize("mode", MODES)
def test_a_harness_entry_ask_bundled_with_a_machine_ask_is_denied(world, mode):
    grants = world.cfg / "grants.yaml"
    for command in (f"echo x > {world.outside}; echo y > {grants}", f"echo y > {grants}; echo x > {world.outside}"):
        result = run("bash_exec", {"command": command}, SHELL, ctx(world, mode))
        assert result.verdict is Verdict.DENY
        assert result.reason == DISPOSABLE_PROTECTED_REASON.format(path=grants)
    only_machine = run("bash_exec", {"command": f"echo x > {world.outside}"}, SHELL, ctx(world, mode))
    assert only_machine.verdict is Verdict.ALLOW


def test_the_first_harness_entry_ask_is_the_one_named(world):
    first, second = world.cfg / "grants.yaml", world.cfg / "trusted_workspaces.yaml"
    for one, two in ((first, second), (second, first)):
        result = run("bash_exec", {"command": f"echo x > {one}; echo y > {two}"}, SHELL, ctx(world, "auto"))
        assert result.verdict is Verdict.DENY and result.reason == DISPOSABLE_PROTECTED_REASON.format(path=one)


def test_a_path_with_a_newline_is_shown_on_one_line(world):
    result = run("write", {"path": str(world.cfg / "grants.yaml") + "\nfake", "content": "x"}, WRITE, ctx(world))
    assert "\n" not in result.reason


@pytest.mark.parametrize("mode", MODES)
def test_a_recorded_refusal_still_refuses(world, mode):
    refusal = new_refusal(key="python_exec", klass="code-exec", workspace=world.ws, channel="terminal", session_id="s")
    context = ctx(world, mode, refusals=lambda w, k, key: refusal if (k, key) == ("code-exec", "python_exec") else None)
    result = run("python_exec", {"code": "print(1)"}, CODE, context)
    assert result.verdict is Verdict.DENY and REFUSAL_DENY_REASON in result.reason
    assert run("python_exec", {"code": "print(1)"}, CODE, dataclasses.replace(context, refusals=None)).verdict is Verdict.ALLOW


def test_read_only_stays_read_only_on_a_disposable_machine(world):
    context = ctx(world, "read-only")
    for tool, params, meta in (
        ("write", {"path": str(world.outside), "content": "x"}, WRITE),
        ("bash_exec", {"command": "python3 -c 'print(1)'"}, SHELL),
        ("python_exec", {"code": "print(1)"}, CODE),
    ):
        result = run(tool, params, meta, context)
        assert result.verdict is Verdict.DENY and result.reason == READ_ONLY_DENY_REASON
    mcp = ToolMeta(group="mcp/x", is_mcp=True, mcp_server="x")
    assert run("x__act", {"q": 1}, mcp, ctx(world, "guarded", disposable=False)).verdict is Verdict.ASK
    assert run("x__act", {"q": 1}, mcp, context).verdict is Verdict.ASK


@pytest.mark.parametrize("mode", MODES)
async def test_the_settings_files_and_the_own_command_stay_refused_on_a_disposable_machine(world, mode):
    disposable, plain = gate(world, mode), gate(world, mode, disposable=False)
    for name in ("config.yaml", "overrides.yaml"):
        kept = await check(plain, "write", *write(world.cfg / name))
        out = await check(disposable, "write", *write(world.cfg / name))
        assert out.allowed is False and out.reason == kept.reason
    result = run("bash_exec", {"command": "localharness start"}, SHELL, ctx(world, mode))
    assert result.verdict is Verdict.DENY and result.reason == OWN_CLI_DENY_REASON


@pytest.mark.parametrize("mode", MODES)
def test_the_shell_denials_for_downloads_run_folders_and_agent_state_stay_on_a_disposable_machine(world, mode):
    other_run = world.home / "elsewhere" / ".localharness" / "run" / "aaaaaaaaaaaa" / "scratch" / "x"
    state = world.cfg / "agents" / "a"
    commands = (f"echo x > {world.ws / SAVED / 'y.sh'}", f"echo x > {other_run}",
                f"echo x > {state / 'tasks' / 't1' / 'plan.md'}", f"echo x > {state / 'sessions' / 's.md'}")
    for command in commands:
        kept = run("bash_exec", {"command": command}, SHELL, ctx(world, mode, disposable=False, state_dirs=(world.cfg,)))
        result = run("bash_exec", {"command": command}, SHELL, ctx(world, mode, state_dirs=(world.cfg,)))
        assert kept.verdict is Verdict.DENY, command
        assert result.verdict is Verdict.DENY and result.reason == kept.reason, command
    assert DOWNLOADS_WRITE_REASON == run(
        "bash_exec", {"command": commands[0]}, SHELL, ctx(world, mode)).reason


@pytest.mark.parametrize("recorded", (None, False))
async def test_no_guarded_line_on_a_disposable_machine(world, recorded):
    if recorded is not None:
        trust.record_trust(world.ws, recorded)
    before = trust.is_trusted_tree(world.ws)
    for disposable in (True, False):
        g = gate(world, "auto", disposable=disposable)
        g.asker = None
        notices: list[str] = []
        mode = await establish_session_trust(g, notices.append)
        assert (mode, notices == []) == (("auto", True) if disposable else ("guarded", False))
        assert g.mode == mode
    assert trust.is_trusted_tree(world.ws) is before


SHIPPED_COUNT = 47
SHIPPED_SHA256 = "8bf1f1489156b2d5e9afbaf5588e9f93c8b6744e806fcc637e22ea70f3d9a2d0"
SHIPPED_CALLS = (
    ToolCall(name="bash_exec", arguments={"command": "rm -rf /tmp/x"}),
    ToolCall(name="bash_exec", arguments={"command": "sudo ls"}),
    ToolCall(name="bash_exec", arguments={"command": "chmod 777 f"}),
    ToolCall(name="bash_exec", arguments={"command": "docker stop x"}),
    ToolCall(name="write", arguments={"path": "/work/proj/.env", "content": "k=v"}),
)


def policies() -> list[PermissionConfig]:
    return [
        PermissionConfig(),
        build_explore_config().permissions,
        build_cruncher_config().permissions,
        build_chunk_summarizer_config().permissions,
    ]


def test_the_default_deny_list_is_the_shipped_tuple_unchanged():
    default = PermissionConfig().deny_patterns
    assert default == list(SHIPPED_DENY_PATTERNS)
    assert len(default) == SHIPPED_COUNT
    assert hashlib.sha256("\n".join(default).encode()).hexdigest() == SHIPPED_SHA256


@pytest.mark.parametrize("call", SHIPPED_CALLS, ids=lambda c: next(iter(c.arguments.values())))
def test_shipped_patterns_are_waived_for_every_loop(call):
    plain, waiving = PermissionEvaluator(), PermissionEvaluator(waived=SHIPPED_DENY_PATTERNS)
    for permissions in policies():
        assert plain.evaluate(call, permissions).denied
        assert not waiving.evaluate(call, permissions).denied
        assert not deny_fn_from(waiving, permissions)(call.name, call.arguments).denied


def test_a_plain_evaluator_waives_nothing():
    assert PermissionEvaluator().waived == frozenset()


def test_an_owner_pattern_still_denies_on_a_disposable_machine():
    owner = PermissionConfig(
        deny_patterns=[*SHIPPED_DENY_PATTERNS, "bash_exec(*kubectl delete*)", "bash_exec(*rm -rf  *)"]
    )
    waiving = PermissionEvaluator(waived=SHIPPED_DENY_PATTERNS)
    kube = ToolCall(name="bash_exec", arguments={"command": "kubectl delete pod x"})
    variant = ToolCall(name="bash_exec", arguments={"command": "cd /w && rm -rf  build"})
    assert "kubectl delete" in waiving.evaluate(kube, owner).reason
    assert "rm -rf  " in waiving.evaluate(variant, owner).reason
    assert not waiving.evaluate(SHIPPED_CALLS[0], owner).denied


def test_every_child_loop_gets_the_parents_gate_and_evaluator():
    tree = ast.parse(inspect.getsource(subagent))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    loops = [n for n in calls if n.func.id == "AgentLoop"]
    assert loops
    for call in loops:
        assert {"permission_evaluator", "gate"} <= {k.arg for k in call.keywords}, call.lineno
    assert not [n for n in calls if n.func.id == "PermissionEvaluator"]


@pytest.mark.parametrize("kind, expected", (("disposable", True), ("ordinary", False), ("none", False), ("mock", False)))
async def test_turn_started_says_whether_the_machine_was_declared_disposable(world, mock_llm_client, bus, kind, expected):
    from unittest.mock import MagicMock

    from localharness.agent.context import ContextManager
    from localharness.agent.loop import AgentLoop
    from localharness.config.models import AgentConfig
    from localharness.core.events import TurnStarted

    gates = {"disposable": gate(world, "unattended"), "ordinary": gate(world, "unattended", disposable=False),
             "mock": MagicMock()}
    extra = {} if kind == "none" else {"gate": gates[kind]}
    loop = AgentLoop(
        config=AgentConfig(name="a", role="r", permissions=PermissionConfig(mode="unattended")),
        llm=mock_llm_client([mock_llm_client.Response(content="Done.")]), bus=bus,
        context_manager=ContextManager(), tool_registry=None, permission_evaluator=PermissionEvaluator(), **extra,
    )
    await loop.run_turn("go")
    started = bus.history(event_types=[TurnStarted])
    assert [e.disposable for e in started] == [expected]
