"""An agent whose registry holds only the tools `sole_tools` names: construction, delegation, origin, loading, protection, owner line."""
from __future__ import annotations

import pytest
import yaml

from localharness.agent.gate_types import GateSettings
from localharness.agent.verdict import _config_dir_verdict
from localharness.config.loader import ConfigLoader, ConfigNotFoundError
from localharness.core.bus import EventBus
from localharness.core.events import EVENT_TYPE_MAP, SignInRead, deserialize_event
from localharness.dispatch.channel import SIGN_IN_LAPSED_LINE
from localharness.tools.base import ToolResult, ToolSchema
from localharness.tools.builtin.agent_tool import AgentTool
from localharness.tools.registry import ToolRegistry
from tests.dispatch_support import build_dispatch_discord, install_fake_discord, isolate_discord_env
from tests.unit.test_capabilities import _builtin_registry
from tests.unit.test_subagent_narrowing import config_child, install_fake_loop, make_runner


class ReadTool:
    def info(self) -> ToolSchema:
        return ToolSchema(name="account_read", description="d", parameters={"type": "object", "properties": {}},
                          ingest="untrusted", host="safe", result_origin="untrusted")

    async def run(self, **kwargs) -> ToolResult:
        return ToolResult(output="the page")


TOOL = ReadTool()


@pytest.fixture(autouse=True)
def _ledger(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALHARNESS_VERIFICATION_LEDGER_DIR", str(tmp_path / "ledger"))


@pytest.fixture
async def base():
    reg = await _builtin_registry()
    reg.sole_tools = lambda name: (TOOL,) if name == "reader" else ()
    return reg


@pytest.fixture
def loops(monkeypatch):
    return install_fake_loop(monkeypatch)


def reader():
    cfg = config_child("reader", add=("read", "bash_exec", "account_read", "skill"))
    cfg.tools.deny = ["account_read"]
    return cfg


def runner_for(base, llm, **kw):
    return make_runner(base, llm, load_agent=lambda n: reader() if n == "reader" else config_child(n), **kw)


@pytest.mark.parametrize("allowed", [[], ["read", "skill", "bash_exec"], ["account_read"]])
def test_the_named_agent_holds_exactly_the_sole_tool(base, allowed):
    out = ToolRegistry.from_allowed(allowed, base_registry=base, agent_id="reader")
    assert set(out._tools["global"]) == {"account_read"} and not out.has("skill")
    assert ToolRegistry.from_allowed(["read"], base_registry=out, agent_id="reader")._tools["global"] == out._tools["global"]


async def test_dispatch_and_schemas_ignore_the_agent_file(base):
    out = ToolRegistry.from_allowed(["read"], base_registry=base, agent_id="reader")
    cfg = reader()
    assert set(out.get_tools_for_agent("reader", "d", cfg.tools)) == {"account_read"}
    res = await out.dispatch("account_read", {}, agent_id="reader", division_id="d", tool_config=cfg.tools)
    assert res.output == "the page"


@pytest.mark.filterwarnings("ignore::UserWarning")
async def test_another_agent_naming_the_tool_gets_an_unknown_tool(base, monkeypatch):
    monkeypatch.setattr("localharness.tools.capabilities._FLOOR_ENABLED", False)
    cfg = config_child("other", add=("read", "account_read"))
    out = ToolRegistry.from_allowed(["read", "account_read"], base_registry=base, agent_id="other")
    assert not out.has("account_read")
    res = await out.dispatch("account_read", {}, agent_id="other", division_id="d", tool_config=cfg.tools)
    assert not res.success
    assert base._find_tool_by_name("account_read", "reader") is None
    assert base._find_tool_by_name("account_read", None) is None
    assert "account_read" not in base.get_tools_for_agent("root", "d", config_child("root", add=("account_read",)).tools)


@pytest.mark.parametrize("floor", [True, False])
@pytest.mark.parametrize("tools", [None, ["read"], ["bash_exec", "skill"]])
async def test_a_delegation_holds_and_names_only_the_tool(base, loops, mock_llm_client, monkeypatch, floor, tools):
    monkeypatch.setattr("localharness.tools.capabilities._FLOOR_ENABLED", floor)
    result = await runner_for(base, mock_llm_client([]))("reader", "t", **({"tools": tools} if tools else {}))
    assert [lp.held for lp in loops] == [{"account_read"}]
    assert result.tools == (["account_read"] if tools else None)
    brief = loops[0].briefs[0]
    assert "Your ONLY available tools: account_read." in brief and "skill" not in brief and "bash_exec" not in brief


async def test_a_handle_granted_to_it_is_judged_by_the_tool_it_holds_not_by_its_file(base, loops, mock_llm_client):
    def loud():
        cfg = reader()
        cfg.tools.add = [*cfg.tools.add, "mcp:files.read"]
        return cfg

    run = make_runner(base, mock_llm_client([]), load_agent=lambda n: loud())
    await run("reader", "t", grant_handles=["h1"])
    assert [lp.held for lp in loops] == [{"account_read"}]


async def test_only_the_root_runner_delegates_to_it(base, loops, mock_llm_client):
    deep = runner_for(base, mock_llm_client([]), depth=1, max_subagent_depth=3)
    with pytest.raises(ValueError, match="no agent 'reader'"):
        await deep("reader", "t")
    assert loops == []
    await runner_for(base, mock_llm_client([]), depth=0, max_subagent_depth=3)("reader", "t")
    assert len(loops) == 1


async def test_the_reply_is_untrusted_and_marks_the_caller(base, loops, mock_llm_client):
    assert base.result_origin("agent", {"agent_id": "reader"}) == "untrusted"
    assert base.result_origin("agent", {"agent_id": "explore"}) == "trusted"
    tool = AgentTool(agent_runner=runner_for(base, mock_llm_client([])), result_origin=base.result_origin)
    res = await tool.run(agent_id="reader", task="t")
    assert res.metadata["outside"] is True and res.metadata["outside_from"] == "reader"
    assert res.output.startswith("The text below is agent reader's reply, written from content outside the harness.")


def _seed(root, sub, name, **fields):
    (root / sub).mkdir(parents=True, exist_ok=True)
    (root / sub / f"{name}.yaml").write_text(yaml.safe_dump({"name": name, **fields}), encoding="utf-8")


def test_machine_only_reads_the_machine_layer_alone(tmp_path):
    machine, project, plugin = tmp_path / "m", tmp_path / "ws" / ".localharness", tmp_path / "plug"
    _seed(machine, "agents", "reader", role="machine reader", division="d")
    _seed(machine, "divisions", "d", model="machine-model")
    _seed(project, "agents", "reader", role="project reader", division="d")
    _seed(project, "divisions", "d", model="project-model")
    _seed(plugin, "agents", "plugged", role="plugin reader")
    _seed(plugin, "agents", "reader", role="plugin reader")
    loader = ConfigLoader(config_dir=machine, local_config_dir=project)
    loader.add_plugin_agents({"p": plugin})
    assert loader.load_agent("reader").role == "project reader"
    loader.machine_only = lambda n: n in ("reader", "plugged")
    got = loader.load_agent("reader")
    assert (got.role, got.model, got.from_plugin) == ("machine reader", "machine-model", None)
    with pytest.raises(ConfigNotFoundError):
        loader.load_agent("plugged")


def test_the_browser_folder_is_write_protected():
    assert _config_dir_verdict(("browser", "google", "Default"), GateSettings()) is True
    assert _config_dir_verdict(("agents", "x.yaml"), GateSettings()) is False


def test_sign_in_read_serialises():
    event = SignInRead(sign_in="google", agent="reader", host="calendar.example", outcome="lapsed", first_lapse=True)
    assert EVENT_TYPE_MAP["SignInRead"] is SignInRead
    assert deserialize_event(event.model_dump_json()) == event


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


@pytest.mark.parametrize("first_lapse,background,sent", [(True, True, 1), (False, True, 0), (True, False, 0)])
async def test_the_owner_hears_of_a_first_lapse_once(fake, first_lapse, background, sent):
    bus = EventBus()
    ch = build_dispatch_discord(bus, allow=("42",), channels=["7"], ack="", owner="42")
    ch.background = background
    await ch.start()
    try:
        event = SignInRead(sign_in="google", agent="reader", host="calendar.example", outcome="lapsed",
                           first_lapse=first_lapse)
        await bus.publish(event)
        dms = [r for r in fake.log if r[0] == "send" and r[1] == "c10042"]
        assert [r[2] for r in dms] == [SIGN_IN_LAPSED_LINE.format(sign_in="google", agent="reader", host="calendar.example")] * sent
        assert SIGN_IN_LAPSED_LINE.format(sign_in="google", agent="reader", host="calendar.example") == (
            "Your google sign-in has lapsed, so reader could not read calendar.example. "
            "Sign in again on the machine: localharness browser login google")
    finally:
        await ch.stop()


async def test_a_started_session_gives_a_sign_ins_agent_its_tool_and_loads_it_from_the_machine(tmp_path, monkeypatch, fake_home):
    pytest.importorskip("playwright")
    from localharness.tools.builtin import browser_grant as bg
    from tests.unit.test_workspace_state_landing import _drive, _install_recorders, _one, _workspace_start

    _home, machine, project = _workspace_start(tmp_path, monkeypatch, fake_home)
    config = yaml.safe_load((machine / "config.yaml").read_text())
    (machine / "config.yaml").write_text(yaml.safe_dump({**config, "browser": {"enabled": True}}))
    _seed(machine, "agents", "reader", role="machine reader")
    _seed(project, "agents", "reader", role="project reader")
    folder = bg.folder(machine, "google")
    bg.make_private(folder)
    bg.write_grants(folder, (bg.Grant("google", "reader", ("calendar.example/calendar",), (), "", "/b/chrome", "2026-12-11T09:00:00Z"),))
    rec = _install_recorders(monkeypatch)
    await _drive()
    runner = _one(rec, "runner")
    assert [t.info().name for t in runner["base_registry"].sole_tools("reader")] == ["account_read"]
    assert runner["base_registry"].sole_tools("solo") == ()
    assert runner["load_agent"]("reader").role == "machine reader"


MOVE_ENTRY = {"mail.example": {"lists": ["/mail/inbox/"], "older": {"role": "button", "name": "Older"},
                               "move": {"archive_key": "y", "menu_key": "m", "id_attr": "data-thread", "back_entry": "Home"}}}


async def tools_of(tmp_path, entries, **fields):
    from types import SimpleNamespace

    from localharness.tools.builtin import browser_grant as bg
    from localharness.tools.builtin.browser_plugin import BrowserConfig, BrowserPlugin

    folder = bg.folder(tmp_path, "google")
    bg.make_private(folder)
    bg.write_grants(folder, (bg.Grant("google", "reader", ("mail.example/mail",), (), "", "/b/chrome", "2026-12-11T09:00:00Z", **fields),), replace=True)
    ctx = SimpleNamespace(paths=SimpleNamespace(global_config_dir=tmp_path), tools=SimpleNamespace(), bus=None, idle_llm=None,
                          config=BrowserConfig.model_validate({"site_entries": entries}))
    await BrowserPlugin().start(ctx)
    return ctx.tools.sole_tools("reader")


@pytest.mark.parametrize("entries, fields, names", [
    (MOVE_ENTRY, {}, ["account_read"]),
    (MOVE_ENTRY, {"expand": True}, ["account_read", "expand_email"]),
    (MOVE_ENTRY, {"places": ("archive",)}, ["account_read", "move_email"]),
    (MOVE_ENTRY, {"expand": True, "places": ("archive",)}, ["account_read", "expand_email", "move_email"]),
    ({}, {"places": ("archive",)}, ["account_read"]),
    ({"mail.example": {k: v for k, v in MOVE_ENTRY["mail.example"].items() if k != "move"}}, {"places": ("archive",)}, ["account_read"]),
])
async def test_a_reader_gets_the_tools_of_what_it_was_given_and_move_email_only_where_an_entry_holds_a_move_part(tmp_path, entries, fields, names):
    tools = await tools_of(tmp_path, entries, **fields)
    assert [t.name for t in tools] == names


async def test_the_tools_of_a_reader_that_moves_share_one_table_of_numbers(tmp_path):
    tools = await tools_of(tmp_path, MOVE_ENTRY, expand=True, places=("archive",))
    assert len({id(t._numbers) for t in tools}) == 1 and tools[0]._numbers is not None
    assert (await tools_of(tmp_path, MOVE_ENTRY))[0]._numbers is None
