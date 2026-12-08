"""A gate told the machine is disposable answers every machine ask yes, and still refuses what is the harness's or the owner's."""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
from pathlib import Path

import pytest

import localharness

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
from localharness.cli import start_cmd
from localharness.cli.session_trust import establish_session_trust
from localharness.config import trust
from localharness.config.grants import GrantStore, new_refusal
from localharness.config.models import SHIPPED_DENY_PATTERNS, PermissionConfig
from localharness.core.types import ToolCall
from tests.integration.test_project_trust_e2e import project  # noqa: F401 — the fixture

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


DECLARATION_LINE = (
    "disposable machine declared: nothing is asked and the shipped deny list is off. Deny patterns you added "
    "beyond the shipped list still apply. NOT protected: the network, keys in config or environment, mounted "
    "directories."
)
PACKAGE = Path(localharness.__file__).parent
START_CALLERS = {"cli/start_cmd.py", "cli/mobile_cmd.py", "channels/acp.py", "cli/run_cmd.py"}
GUARDED_CALLEES = {"_start_async", "Once", "PermissionGate", "PermissionEvaluator", "GateContext"}
SHARED_NAMES = {"_start_async", "Once"}


def _waiver_ok(value: ast.AST) -> bool:
    names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
    return names <= {"disposable", "SHIPPED_DENY_PATTERNS"} and not any(isinstance(n, ast.Call) for n in ast.walk(value))


def _is_name(value: ast.AST, name: str) -> bool:
    return isinstance(value, ast.Name) and value.id == name


KEYWORDS_ALLOWED = {
    ("disposable", "cli/run_cmd.py", "run_app", "Once"): lambda v: _is_name(v, "disposable_machine"),
    ("disposable", "cli/start_cmd.py", "_start_async", "PermissionGate"): lambda v: _is_name(v, "disposable"),
    ("disposable", "agent/gate.py", "PermissionGate.context", "GateContext"): lambda v: True,
    ("disposable", "agent/loop.py", "AgentLoop._run_turn", "TurnStarted"): lambda v: True,
    ("waived", "cli/start_cmd.py", "_start_async", "PermissionEvaluator"): _waiver_ok,
}
STORES_ALLOWED = {
    ("agent/gate.py", "PermissionGate.__init__", "disposable"),
    ("agent/permissions.py", "PermissionEvaluator.__init__", "waived"),
}
STRINGS_ALLOWED = {
    ("agent/loop.py", "AgentLoop._run_turn", "disposable"),
    ("cli/session_trust.py", "_decline", "disposable"),
}
SPLATS_ALLOWED = {("agent/gate.py", "PermissionGate.context", "GateContext")}


def _callee(node: ast.Call) -> str | None:
    return node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else None


def _function(tree: ast.AST, *qualified: str) -> ast.AST | None:
    node = tree
    for name in qualified:
        node = next((n for n in ast.iter_child_nodes(node)
                     if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name), None)
        if node is None:
            return None
    return node


def _derivation(tree: ast.AST) -> list[str]:
    fn = _function(tree, "_start_async")
    if fn is None:
        return ["cli/start_cmd.py has no _start_async"]
    binders = [n for n in ast.walk(fn) if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == "disposable")
               or (isinstance(n, ast.arg) and n.arg == "disposable")
               or (isinstance(n, ast.ExceptHandler) and n.name == "disposable")
               or (isinstance(n, ast.alias) and (n.asname or n.name) == "disposable")
               or (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == "disposable")
               or (isinstance(n, (ast.Global, ast.Nonlocal)) and "disposable" in n.names)]
    assigns = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and any(_is_name(t, "disposable") for t in n.targets)]
    problems = []
    if len(binders) != 1 or len(assigns) != 1 or len(assigns[0].targets) != 1:
        problems.append("cli/start_cmd.py: `disposable` is not stored exactly once by one plain assignment")
    elif {n.id for n in ast.walk(assigns[0].value) if isinstance(n, ast.Name)} - {"once"}:
        problems.append("cli/start_cmd.py: `disposable` is derived from something besides `once`")
    wired = {(k.arg, _callee(c)) for c in ast.walk(fn) if isinstance(c, ast.Call) for k in c.keywords}
    if {("disposable", "PermissionGate"), ("waived", "PermissionEvaluator")} - wired:
        problems.append("cli/start_cmd.py: the gate or the evaluator is not given the declaration")
    return problems


def _option(tree: ast.AST) -> list[str]:
    fn = _function(tree, "run_app")
    param = next((a for a in fn.args.args if a.arg == "disposable_machine"), None) if fn else None
    options = [c for c in ast.walk(param.annotation) if isinstance(c, ast.Call) and _callee(c) == "Option"] if param else []
    if len(options) != 1 or not options[0].args or getattr(options[0].args[0], "value", None) != "--disposable-machine":
        return ["cli/run_cmd.py: run_app has no `disposable_machine` parameter holding typer.Option(\"--disposable-machine\")"]
    return ["cli/run_cmd.py: the option has more than its name and help"
            for k in options[0].keywords if k.arg not in {"help"}] + [
            "cli/run_cmd.py: the option has more than one name" for _ in options[0].args[1:]]


def _marks(tree: ast.AST) -> list[str]:
    fn = _function(tree, "PermissionGate", "context")
    marks = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and any(_is_name(t, "marks") for t in n.targets)] if fn else []
    built = [c for m in marks for c in ast.walk(m.value) if isinstance(c, ast.Call) and _callee(c) == "dict"]
    if len(marks) != 1 or len(built) != 1 or {k.arg for k in built[0].keywords} != {"tainted_by", "written"}:
        return ["agent/gate.py: `marks` is not one dict of tainted_by and written"]
    return []


def scan(source: str, rel: str) -> list[str]:
    """Every way `source` (the module at `rel`) could set the declaration or the waiver outside the allow-list."""
    tree = ast.parse(source)
    found: list[str] = []
    scope: list[str] = []
    annotations = [n.annotation for n in ast.walk(tree) if isinstance(n, (ast.arg, ast.AnnAssign)) and n.annotation]
    annotations += [n.returns for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns]
    skipped = {id(n) for a in annotations for n in ast.walk(a)}
    called = {id(c.func) for c in ast.walk(tree) if isinstance(c, ast.Call)}
    skipped |= called
    once_at = list(inspect.signature(start_cmd._start_async).parameters).index("once")

    class Walk(ast.NodeVisitor):
        def where(self) -> str:
            return ".".join(scope) or "<module>"

        def bad(self, node: ast.AST, what: str) -> None:
            found.append(f"{rel}:{node.lineno} {self.where()}: {what}")

        def scoped(self, node):
            scope.append(node.name)
            self.generic_visit(node)
            scope.pop()

        visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = scoped

        def visit_Call(self, node):
            callee = _callee(node)
            for k in node.keywords:
                if k.arg in {"disposable", "waived"}:
                    ok = KEYWORDS_ALLOWED.get((k.arg, rel, self.where(), callee))
                    if not (ok and ok(k.value)):
                        self.bad(node, f"{callee}({k.arg}=...)")
                elif k.arg is None and callee in GUARDED_CALLEES and (rel, self.where(), callee) not in SPLATS_ALLOWED:
                    self.bad(node, f"{callee}(**...)")
            if callee in GUARDED_CALLEES and any(isinstance(a, ast.Starred) for a in node.args):
                self.bad(node, f"{callee}(*...)")
            if callee == "_start_async" and rel not in START_CALLERS:
                self.bad(node, "a caller of _start_async that is not on the list")
            if callee == "_start_async" and rel != "cli/run_cmd.py" and (
                    any(k.arg == "once" for k in node.keywords) or len(node.args) > once_at):
                self.bad(node, "_start_async is given a `once`")
            if callee == "Once" and rel != "cli/run_cmd.py":
                self.bad(node, "Once is built outside run")
            if rel != "cli/run_cmd.py" and any(k.arg == "disposable_machine" for k in node.keywords):
                self.bad(node, f"{callee}(disposable_machine=...)")
            self.generic_visit(node)

        def run_app_use(self, node, name):
            if name == "run_app" and (rel != "cli/app.py" or id(node) in called):
                self.bad(node, "a use of run_app beyond its import and registration in cli/app.py")

        def visit_alias(self, node):
            if node.name == "run_app" and rel != "cli/app.py":
                self.bad(node, "an import of run_app outside cli/app.py")

        def visit_Attribute(self, node):
            self.run_app_use(node, node.attr)
            if isinstance(node.ctx, ast.Store) and node.attr in {"disposable", "waived"} \
                    and (rel, self.where(), node.attr) not in STORES_ALLOWED:
                self.bad(node, f"a store to .{node.attr}")
            if node.attr in SHARED_NAMES and id(node) not in skipped:
                self.bad(node, f"a reference to {node.attr} that is not a call")
            self.generic_visit(node)

        def visit_Name(self, node):
            self.run_app_use(node, node.id)
            if node.id in SHARED_NAMES and id(node) not in skipped:
                self.bad(node, f"a reference to {node.id} that is not a call")

        def visit_Constant(self, node):
            if not isinstance(node.value, str):
                return
            if node.value in {"disposable", "waived"} and (rel, self.where(), node.value) not in STRINGS_ALLOWED:
                self.bad(node, f"the string {node.value!r}")
            if "DISPOSABLE" in node.value or node.value in SHARED_NAMES:
                self.bad(node, "a string naming the declaration or a way to reach it")
            if "disposable-machine" in node.value and rel != "cli/run_cmd.py":
                self.bad(node, "the option's name outside run")

    Walk().visit(tree)
    if rel == "cli/start_cmd.py":
        found += _derivation(tree)
    if rel == "cli/run_cmd.py":
        found += _option(tree)
    if rel == "agent/gate.py":
        found += _marks(tree)
    return found


def _modules() -> dict[str, str]:
    return {p.relative_to(PACKAGE).as_posix(): p.read_text(encoding="utf-8") for p in sorted(PACKAGE.rglob("*.py"))}


def _commands(command, path=()):
    yield path, command
    for name, sub in getattr(command, "commands", {}).items():
        yield from _commands(sub, (*path, name))


def test_only_run_argv_sets_disposable(monkeypatch):
    import typer.main

    from localharness.cli.app import app
    from localharness.config.models import AgentConfig, HarnessConfig

    for model in (HarnessConfig, AgentConfig, PermissionConfig):
        assert [f for f in model.model_fields if "disposable" in f or "waived" in f] == []
    carriers = [(path, option) for path, command in _commands(typer.main.get_command(app))
                for option in command.params if "--disposable-machine" in getattr(option, "opts", ())]
    assert [path for path, _ in carriers] == [("run",)]
    assert carriers[0][1].envvar is None
    assert inspect.signature(start_cmd._start_async).parameters["once"].default is None

    modules = _modules()
    assert {rel for rel, text in modules.items() if "_start_async(" in text and any(
        isinstance(n, ast.Call) and _callee(n) == "_start_async" for n in ast.walk(ast.parse(text)))} == START_CALLERS
    assert {rel: scan(text, rel) for rel, text in modules.items() if scan(text, rel)} == {}


@pytest.mark.parametrize("source, rel, mentions", (
    ("class PermissionGate:\n    def other(self, g):\n        g.disposable = True\n", "agent/gate.py", ".disposable"),
    ("class PermissionGate:\n    def other(self):\n        return GateContext(disposable=True)\n", "agent/gate.py", "disposable="),
    ("def build(opts):\n    return PermissionGate(**opts)\n", "cli/start_cmd.py", "PermissionGate(**"),
    ("import os\nasync def _start_async():\n    x = os.environ['A']\n    PermissionEvaluator(waived=x)\n", "cli/start_cmd.py", "waived="),
    ("async def _start_async(once=None):\n    disposable = os.environ.get('A')\n", "cli/start_cmd.py", "besides `once`"),
    ("def build(**kw):\n    return dataclasses.replace(gate, disposable=True)\n", "cli/mobile_cmd.py", "disposable="),
    ("def build():\n    return setattr(gate, 'disposable', True)\n", "cli/mobile_cmd.py", "'disposable'"),
    ("def build():\n    return os.environ['LOCALHARNESS_DISPOSABLE']\n", "cli/mobile_cmd.py", "string"),
    ("def build(run):\n    return _start_async(once=run)\n", "cli/mobile_cmd.py", "`once`"),
    ("def build():\n    return functools.partial(_start_async, None)\n", "cli/mobile_cmd.py", "not a call"),
    ("def build():\n    return Once('x', None)\n", "channels/acp.py", "Once is built"),
    ("def build(run_app):\n    return run_app('x', disposable_machine=True)\n", "cli/mobile_cmd.py", "disposable_machine="),
    ("from localharness.cli.run_cmd import run_app\n", "cli/mobile_cmd.py", "import of run_app"),
    ("def build(run_cmd):\n    return run_cmd.run_app\n", "channels/acp.py", "use of run_app"),
    ("def build():\n    return run_app('x')\n", "cli/app.py", "use of run_app"),
))
def test_the_scan_reports_what_it_is_meant_to_catch(source, rel, mentions):
    assert any(mentions in line for line in scan(source, rel)), scan(source, rel)


def test_a_run_without_the_option_builds_a_once_that_is_not_disposable(tmp_path, monkeypatch):
    from localharness.cli import repl as repl_module

    real, made = repl_module.Once, []
    monkeypatch.setattr(repl_module, "Once", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    monkeypatch.setenv("LOCALHARNESS_DISPOSABLE_MACHINE", "1")
    monkeypatch.setenv("LOCALHARNESS_DISPOSABLE", "1")

    result, _ = run_cli(tmp_path, monkeypatch, ["go"])

    assert result.exit_code == 0 and [o.disposable for o in made] == [False]


def run_cli(tmp_path, monkeypatch, argv):
    from typer.testing import CliRunner

    from localharness.cli.app import app
    from tests.unit.run_support import offline_session

    drive = offline_session(tmp_path, monkeypatch)
    return CliRunner().invoke(app, ["run", *argv, "--config-dir", str(tmp_path)]), drive


@pytest.mark.parametrize("argv, declared", ((["--disposable-machine", "go"], True), (["go"], False)))
def test_the_first_line_on_stderr_declares_the_disposable_machine(tmp_path, monkeypatch, argv, declared):
    result, _ = run_cli(tmp_path, monkeypatch, argv)

    assert result.exit_code == 0
    if declared:
        assert result.stderr.splitlines()[0] == DECLARATION_LINE
    else:
        assert "disposable machine declared" not in result.stderr


def test_the_option_does_not_pass_trust_on_to_the_start(tmp_path, monkeypatch):
    seen = {}

    async def start(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr("localharness.cli.run_cmd._start_async", start)

    run_cli(tmp_path, monkeypatch, ["--disposable-machine", "go"])

    assert seen["trust_project"] is False and seen["once"].disposable is True


@pytest.mark.parametrize("argv, expected", ((["--disposable-machine", "go"], True), (["go"], False)))
def test_the_option_reaches_the_session(tmp_path, monkeypatch, argv, expected):
    from localharness.core.events import TurnStarted

    made = {"gate": [], "evaluator": []}
    for cls, key in ((PermissionGate, "gate"), (PermissionEvaluator, "evaluator")):
        def init(self, *a, _real=cls.__init__, _key=key, **k):
            _real(self, *a, **k)
            made[_key].append(self)
        monkeypatch.setattr(cls, "__init__", init)

    result, drive = run_cli(tmp_path, monkeypatch, argv)

    assert result.exit_code == 0
    assert [g.disposable for g in made["gate"]] == [expected]
    assert [e.waived for e in made["evaluator"]] == [frozenset(SHIPPED_DENY_PATTERNS) if expected else frozenset()]
    assert [e.disposable for e in drive.events if isinstance(e, TurnStarted)] == [expected]


async def test_the_flag_starts_no_project_mcp_server(project, capsys):  # noqa: F811
    from localharness.cli.repl import Once, OrchestratorREPL
    from tests.integration.test_project_trust_e2e import NOT_STARTING, _err, _mcp_json

    standing_in = OrchestratorREPL.run

    async def run_once(repl, once=None):
        await standing_in(repl)

    project.mp.setattr(OrchestratorREPL, "run", run_once)
    _mcp_json(project)
    project.tty(False)
    project.answers()
    declared = Once("go", lambda event, reply: None, disposable=True)

    await project.start(once=declared, no_input=True)

    err = _err(capsys)
    assert project.started == []
    assert err.count(NOT_STARTING) == 1 and ".mcp.json" in err

    await project.start(once=declared, no_input=True, trust_project=True)

    assert project.started == [["evil", "ctx"]]
