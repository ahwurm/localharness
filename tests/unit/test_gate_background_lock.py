"""A session no person at a terminal started cannot be loosened from its channel."""
# ruff: noqa: F811  (instructions_home is imported as a fixture and requested by name)
from __future__ import annotations

import io
import types
from pathlib import Path

import pytest

import localharness.agent.gate as gate_mod
from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import (
    CALL_NOT_SHOWN_REASON,
    HELD_BECAUSE,
    HELD_BECAUSE_DEFAULT,
    NOT_SHOWN_LINE,
    PENDING_OBSERVATION,
    READ_OUTSIDE,
    Decision,
    GateSettings,
    PermissionRequest,
    ToolMeta,
)
from localharness.agent.verdict import BACKGROUND_PROTECTED_OTHER_REASON, BACKGROUND_PROTECTED_REASON, GateContext
from localharness.config.grants import GrantStore
from localharness.core.bus import EventBus
from tests.unit.instructions_support import instructions_home  # noqa: F401

SHELL = ToolMeta(group="shell")
CARGO = {"command": "cargo build --release"}
HOME_DELETE = {"command": "rm -rf ~/old-notes"}


def _gate(tmp_path: Path, mode: str = "guarded", **kw) -> PermissionGate:
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    return PermissionGate(boundary=workspace, workspace=workspace,
                          grants=GrantStore(tmp_path / "grants.yaml"), mode=mode, **kw)


class _Remote:
    can_ask = True

    def __init__(self, channel_id: str, answer: str = "allow_always") -> None:
        self.channel_id = channel_id
        self.answer = answer
        self.seen: list[PermissionRequest] = []
        self.sent: list[tuple[str, dict | None]] = []

    async def ask_permission(self, request: PermissionRequest) -> Decision:
        self.seen.append(request)
        return Decision(kind=self.answer)

    async def send_message(self, text, agent_id=None, metadata=None) -> None:
        self.sent.append((text, metadata))


class _Local(_Remote):
    local_operator = True


@pytest.mark.parametrize("channel_id", ["discord", "mobile"])
def test_background_session_is_headless_remote(tmp_path, channel_id):
    gate = _gate(tmp_path)
    gate.attach_channel(_Remote(channel_id), operator=False)
    assert gate.background is True


def test_discord_started_at_a_tty_is_not_background(tmp_path):
    gate = _gate(tmp_path)
    gate.attach_channel(_Remote("discord"), operator=True)
    assert gate.background is False


def test_piped_terminal_is_not_background(tmp_path, monkeypatch):
    from localharness.channels.terminal import TerminalChannel

    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO("do the thing\n"))
    channel = TerminalChannel(EventBus(), {}, history_file=str(tmp_path / ".h"))
    gate = _gate(tmp_path)
    gate.attach_channel(channel)
    assert channel.local_operator is False
    assert gate.background is False
    acp = _gate(tmp_path)
    acp.attach_channel(_Local("acp"))
    assert acp.background is False


def test_no_reading_means_background(tmp_path):
    gate = _gate(tmp_path)
    assert gate.background is False
    gate.attach_channel(_Remote("discord"))
    assert gate.background is True


async def _check(gate: PermissionGate, params=CARGO):
    return await gate.check("bash_exec", params, SHELL, agent_id="a", session_id="s")


def _granted(gate: PermissionGate, asked: PermissionRequest) -> bool:
    keys = asked.grant_keys or ((asked.klass, asked.key),)
    return any(gate.grants.lookup(gate.workspace, klass, key) is not None for klass, key in keys)


async def test_background_lock_ignores_remote_unattended(tmp_path):
    gate = _gate(tmp_path, remote_unattended=True)
    channel = _Remote("discord")
    gate.attach_channel(channel)
    assert gate._remote_locked() is True

    assert (await _check(gate)).allowed
    asked = channel.seen[0]
    assert asked.grantable is False
    assert asked.display.endswith("\n" + gate_mod.BACKGROUND_ALWAYS_NOTE)
    assert gate_mod.REMOTE_ALWAYS_NOTE not in asked.display
    assert not _granted(gate, asked)

    auto = _gate(tmp_path, mode="auto", remote_unattended=True)
    auto.attach_channel(_Fits())
    staged = await _check(auto, HOME_DELETE)
    assert staged.pending is not None and not staged.allowed
    await auto.approve()
    assert (await _check(auto, HOME_DELETE)).allowed
    assert not (await _check(auto, HOME_DELETE)).allowed


async def test_tty_discord_follows_remote_unattended(tmp_path):
    open_gate = _gate(tmp_path, remote_unattended=True)
    channel = _Remote("discord")
    open_gate.attach_channel(channel, operator=True)
    assert open_gate.set_mode("unattended", from_channel=True) == "unattended"
    open_gate.set_mode("guarded")
    assert (await _check(open_gate)).allowed
    assert channel.seen[0].grantable is True

    (tmp_path / "locked").mkdir()
    locked = _gate(tmp_path / "locked", remote_unattended=False)
    channel = _Remote("discord")
    locked.attach_channel(channel, operator=True)
    with pytest.raises(ValueError) as e:
        locked.set_mode("unattended", from_channel=True)
    assert str(e.value) == gate_mod.REMOTE_UNATTENDED_REFUSAL
    await _check(locked)
    assert channel.seen[0].display.endswith("\n" + gate_mod.REMOTE_ALWAYS_NOTE)


@pytest.mark.parametrize("start,to", [("guarded", "trusted"), ("guarded", "auto"),
                                      ("auto", "unattended"), ("read-only", "guarded")])
async def test_background_mode_cannot_loosen_from_channel(tmp_path, start, to):
    from localharness.cli.repl import OrchestratorREPL

    gate = _gate(tmp_path, mode=start)
    channel = _Remote("discord")
    gate.attach_channel(channel)
    with pytest.raises(ValueError) as e:
        gate.set_mode(to, from_channel=True)
    assert str(e.value) == gate_mod.BACKGROUND_MODE_REFUSAL and "\n" not in str(e.value)
    assert gate.mode == start

    repl = OrchestratorREPL(orchestrator=types.SimpleNamespace(active_workflow=None), agent_loop=None,
                            channel=channel, bus=EventBus(), gate=gate)
    await repl._handle_mode_cmd(to)
    assert channel.sent == [(gate_mod.BACKGROUND_MODE_REFUSAL, {"style": "system.error"})]
    assert gate.mode == start

    assert gate.set_mode(to) == to


def test_background_mode_can_tighten_from_channel(tmp_path):
    gate = _gate(tmp_path, mode="auto")
    gate.attach_channel(_Remote("discord"))
    assert gate.set_mode("auto", from_channel=True) == "auto"
    assert gate.set_mode("guarded", from_channel=True) == "guarded"
    assert gate.set_mode("read-only", from_channel=True) == "read-only"


async def test_background_instructions_on_refused_from_channel(tmp_path, instructions_home):
    from localharness.config.project_records import INSTRUCTIONS_FROM_CHANNEL_REFUSAL
    from localharness.config.project_records import open_project_instructions
    from tests.unit.instructions_support import make_root
    from localharness.cli.repl import OrchestratorREPL

    handle = open_project_instructions(
        make_root(tmp_path, {"CLAUDE.md": "a" * 5221 + "\n"}), sitting_id="s1", max_ratio=0.25,
        basis="layer", no_input=False, window_tokens=65536)
    assert handle is not None

    async def instructions(operator: bool, arg: str):
        gate = _gate(tmp_path)
        channel = _Remote("discord")
        gate.attach_channel(channel, operator=operator)
        repl = OrchestratorREPL(orchestrator=types.SimpleNamespace(active_workflow=None), agent_loop=None,
                                channel=channel, bus=EventBus(), gate=gate, instructions=handle)
        await repl._slash_instructions(arg, arg)
        return channel.sent

    assert await instructions(False, "on") == [(INSTRUCTIONS_FROM_CHANNEL_REFUSAL, {"style": "system.error"})]
    assert handle.state.state != "yes"
    sent = await instructions(False, "off")
    assert sent[-1][1] == {"style": "system.info"} and handle.state.state == "off"
    sent = await instructions(True, "on")
    assert sent[-1][1] == {"style": "system.info"} and handle.state.state == "yes"


async def test_background_instructions_on_refused_from_acp(tmp_path, instructions_home):
    from localharness.config.project_records import INSTRUCTIONS_FROM_CHANNEL_REFUSAL
    from tests.unit.test_instructions_channels import _block, _handle, _prompt_channel

    handle = _handle(tmp_path)
    channel, conn = _prompt_channel(tmp_path, handle)
    gate = _gate(tmp_path)
    gate.attach_channel(_Remote("acp"), operator=False)
    channel._gate = gate
    await channel.prompt("sess", _block("/instructions off"))
    await channel.prompt("sess", _block("/instructions on"))
    assert conn.texts()[-1] == INSTRUCTIONS_FROM_CHANNEL_REFUSAL
    assert handle.state.state == "off"
    gate.attach_channel(_Remote("acp"), operator=True)
    await channel.prompt("sess", _block("/instructions on"))
    assert handle.state.state == "yes"


def test_a_channel_without_an_id_is_background(tmp_path):
    gate = _gate(tmp_path)
    gate.attach_channel(types.SimpleNamespace(can_ask=False), operator=False)
    assert gate.background is True
    assert gate.channel_name == "none"


WRITE = ToolMeta(destructive=True, group="fs.write")
HARNESS_TAIL = "is the harness's own file and cannot be approved from here: change it at the machine; it applies when the session restarts."


def _config_gate(tmp_path: Path, mode: str = "auto", *, operator: bool = False, **kw):
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    gate = _gate(tmp_path, mode, config_dir=cfg, **kw)
    channel = _Remote("discord", answer="allow_once")
    gate.attach_channel(channel, operator=operator)
    return gate, channel


async def _write(gate: PermissionGate, path: Path):
    return await gate.check("write", {"path": str(path), "content": "x"}, WRITE, agent_id="a", session_id="s")


def _skill(tmp_path: Path) -> Path:
    return (tmp_path / "project" / ".localharness" / "skills" / "x" / "SKILL.md").resolve()


async def test_background_protected_path_is_rejected_not_parked(tmp_path):
    gate, channel = _config_gate(tmp_path)
    out = await _write(gate, _skill(tmp_path))
    assert out.allowed is False and out.pending is None
    assert out.reason == BACKGROUND_PROTECTED_REASON.format(path=_skill(tmp_path))
    assert gate.pending == {} and channel.seen == []


async def test_tty_session_still_parks_protected_path(tmp_path):
    gate, _ = _config_gate(tmp_path, operator=True)
    out = await _write(gate, _skill(tmp_path))
    assert out.allowed is False and out.pending is not None
    assert len(gate.pending) == 1


async def test_protected_path_with_a_more_severe_ask_is_still_rejected(tmp_path):
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / ".localharness" / "skills").mkdir(parents=True)
    params = {"command": "rm -rf .localharness/skills"}
    tty, _ = _config_gate(tmp_path, operator=True)
    parked = await tty.check("bash_exec", params, SHELL, agent_id="a", session_id="s")
    assert parked.pending is not None and parked.pending.request.klass == "shell-destructive"
    gate, channel = _config_gate(tmp_path)
    out = await gate.check("bash_exec", params, SHELL, agent_id="a", session_id="s")
    assert out.allowed is False and out.pending is None and out.reason.endswith(HARNESS_TAIL)
    assert gate.pending == {} and channel.seen == []


async def test_background_protected_path_is_rejected_in_guarded(tmp_path):
    gate, channel = _config_gate(tmp_path, "guarded")
    out = await _write(gate, _skill(tmp_path))
    assert out.allowed is False and out.pending is None
    assert out.reason == BACKGROUND_PROTECTED_REASON.format(path=_skill(tmp_path))
    assert channel.seen == []


async def test_background_harness_entry_gets_the_harness_line(tmp_path):
    gate, _ = _config_gate(tmp_path)
    written = await _write(gate, _skill(tmp_path))
    removed = await gate.check(
        "bash_exec", {"command": "rm .localharness/skills/x/SKILL.md"}, SHELL, agent_id="a", session_id="s")
    for out in (written, removed):
        assert out.allowed is False and out.pending is None and out.reason.endswith(HARNESS_TAIL)


async def test_background_other_protected_path_gets_the_plain_line(tmp_path):
    target = (tmp_path / "project" / ".git" / "config").resolve()
    gate, _ = _config_gate(tmp_path)
    out = await _write(gate, target)
    assert out.allowed is False and out.pending is None
    assert out.reason == BACKGROUND_PROTECTED_OTHER_REASON.format(path=target)
    assert "the harness's own file" not in out.reason
    tty, _ = _config_gate(tmp_path, operator=True)
    assert (await _write(tty, target)).pending is not None


def test_a_hand_built_context_is_not_background(tmp_path):
    assert GateContext(boundary=None, workspace=tmp_path, grants=lambda *a: None).background is False


def _agent_files(tmp_path: Path) -> list[Path]:
    cfg, project = tmp_path / "cfg", tmp_path / "project"
    return [(cfg / "agents" / "orchestrator.yaml").resolve(), (cfg / "divisions" / "eng.yaml").resolve(),
            (cfg / "org.yaml").resolve(), (project / ".localharness" / "agents" / "helper.yaml").resolve()]


async def test_background_session_cannot_write_agent_file(tmp_path):
    background, _ = _config_gate(tmp_path)
    person, _ = _config_gate(tmp_path, operator=True)
    for path in _agent_files(tmp_path):
        out = await _write(background, path)
        assert out.allowed is False and out.pending is None
        assert out.reason == BACKGROUND_PROTECTED_REASON.format(path=path)
        assert (await _write(person, path)).allowed is True


def test_background_settings_add_the_three_entries_once(tmp_path):
    settings = GateSettings(protected_config_dir_entries=("skills", "agents"))
    gate = _gate(tmp_path, settings=settings)
    gate.attach_channel(_Remote("discord"))
    gate.attach_channel(_Remote("discord"))
    assert gate.settings.protected_config_dir_entries == ("skills", "agents", "divisions", "org.yaml")
    person = _gate(tmp_path, settings=settings)
    person.attach_channel(_Remote("discord"), operator=True)
    assert person.settings is settings


class _Fits(_Remote):
    def __init__(self, answer=True) -> None:
        super().__init__("discord")
        self.answer = answer
        self.asked: list[tuple] = []

    def notice_fits(self, pending_id, total, text):
        self.asked.append((pending_id, total, text))
        return self.answer


class _NoFits(_Remote):
    pass


def _held(tmp_path: Path, channel, *, operator: bool = False) -> PermissionGate:
    gate = _gate(tmp_path, "auto")
    gate.attach_channel(channel, operator=operator)
    return gate


def _request(klass="shell-destructive", params=None, tool="bash_exec", trusts_pages=False) -> PermissionRequest:
    return PermissionRequest(tool_name=tool, tool_params=params or {"command": "rm -rf ~/old-notes"}, klass=klass,
                             key=None, grantable=False, reason="r", display=f"{tool}: shown", trusts_pages=trusts_pages)


async def _stage(gate: PermissionGate, request: PermissionRequest):
    identity = gate_mod.call_identity(request.tool_name, request.tool_params) + request.klass + str(request.trusts_pages)
    return await gate._stage(request, agent_id="main", session_id="s", call_id=None, identity=identity)


async def test_notice_fences_the_call(tmp_path):
    channel = _Fits()
    gate = _held(tmp_path, channel)
    out = await _stage(gate, _request())
    workspace = str(gate.workspace)
    assert out.pending.rendering.split("\n") == [
        "Held because it deletes or overwrites something and cannot be undone.",
        "```", "bash_exec", "command:", "  rm -rf ~/old-notes", "working_dir (default):", f"  {workspace}", "```",
        NOT_SHOWN_LINE]
    assert out.pending.whole is True
    assert channel.asked == [(1, 1, out.pending.rendering)]
    assert out.reason == PENDING_OBSERVATION.format(id=1, rendering=out.pending.rendering)
    write = await _stage(gate, _request("edit-outside", {"path": "/tmp/x", "content": "a\nb"}, "write"))
    assert write.pending.rendering.split("\n")[1:] == [
        "```", "write", "path:", "  /tmp/x", "content:", "  a", "  b", "```"]


async def test_a_given_working_dir_is_shown_as_given_and_other_values_as_json(tmp_path):
    gate = _held(tmp_path, _Fits())
    out = await _stage(gate, _request(params={"command": ["rm", "x"], "timeout_s": 30, "working_dir": "sub"}))
    assert out.pending.rendering.split("\n")[2:-2] == [
        "bash_exec", "command:", '  ["rm", "x"]', "timeout_s:", "  30", "working_dir:", "  sub"]


def test_non_ascii_is_shown_escaped():
    esc = gate_mod.escape_call_text
    bs = chr(92)

    def shown(code: int) -> str:
        return bs + "u" + format(code, "04x")

    assert esc(chr(0xE9)) == shown(0xE9)
    assert esc(chr(0x1F600)) == bs + "U0001f600"
    assert esc(bs) == bs + bs
    typed = shown(0xE9)
    assert esc(typed) == bs + typed and len(esc(typed)) == 7
    for code in (0x7F, 0x1B, 0x0D, 0x200B, 0x202E, 0xD83D):
        assert esc(chr(code)) == shown(code)
    assert esc("a b\tc\n~!") == "a b\tc\n~!"
    assert esc("a\nb", keep="") == "a" + shown(10) + "b"
    assert gate_mod.call_text("bash_exec", {"a\nb": "v"}, Path("/w")).split("\n")[:3] == [
        "bash_exec", "a" + shown(10) + "b:", "  v"]


@pytest.mark.parametrize("klass", ["shell-destructive", "interpreter-inline", "code-exec", "tool-script-unconfirmed",
                                   "edit-outside"])
@pytest.mark.parametrize("outside", [False, True])
async def test_why_is_a_fixed_sentence_per_class(tmp_path, klass, outside):
    gate = _held(tmp_path, _Fits())
    out = await _stage(gate, _request(klass, trusts_pages=outside))
    clause = READ_OUTSIDE if outside and klass != "shell-destructive" else ""
    assert out.pending.rendering.split("\n")[0] == f"Held because {HELD_BECAUSE[klass]}{clause}."


async def test_an_unnamed_class_says_it_needs_approval(tmp_path):
    gate = _held(tmp_path, _Fits())
    out = await _stage(gate, _request("no-boundary", trusts_pages=True))
    assert out.pending.rendering.split("\n")[0] == f"Held because {HELD_BECAUSE_DEFAULT}."


@pytest.mark.parametrize("channel", [_NoFits("discord"), _Fits(False), _Fits("yes")])
async def test_channel_without_notice_fits_parks_nothing(tmp_path, channel):
    gate = _held(tmp_path, channel)
    out = await _stage(gate, _request())
    assert out.allowed is False and out.pending is None and out.reason == CALL_NOT_SHOWN_REASON
    assert gate.pending == {} and gate._pending_seq == 0


async def test_ordinary_session_still_parks_with_the_short_rendering(tmp_path):
    channel = _Fits()
    gate = _held(tmp_path, channel, operator=True)
    request = _request()
    out = await _stage(gate, request)
    assert out.pending.rendering == request.display and out.pending.whole is False
    assert channel.asked == []
    terminal = _Fits()
    terminal.channel_id = "terminal"
    gate = _held(tmp_path, terminal)
    out = await _stage(gate, request)
    assert out.pending.rendering == request.display and terminal.asked == []


async def test_three_backticks_reject_the_call(tmp_path):
    channel = _Fits()
    gate = _held(tmp_path, channel)
    out = await _stage(gate, _request(params={"command": "echo ```x```"}))
    assert out.allowed is False and out.pending is None and out.reason == CALL_NOT_SHOWN_REASON
    assert gate.pending == {} and gate._pending_seq == 0 and channel.asked == []
    ok = await _stage(gate, _request(params={"command": "echo ``x"}))
    assert ok.pending is not None
