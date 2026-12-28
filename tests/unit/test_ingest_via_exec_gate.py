"""Ingest-via-exec gate: an agent DENIED the web verbs may not fetch remote content through
bash_exec/python_exec instead (owner ruling 2026-09-17 — the live bypass was the root agent
running a ddgs search through bash after its delegation came back empty).

Covers the pure predicate (block / pass / the deliberate package-op carve-out / false-positive
pins), the designation bypass (has_ingest), the floor kill-switch, and the registry dispatch
chokepoint — where the blocked path proves the command NEVER RAN (marker file absent) and the
allowed path proves it really did (marker file present). The gate is a REDIRECT, not a sandbox
(obfuscation defeats it by design); these tests grade the redirect, not a containment claim.
"""
from __future__ import annotations

import pytest

from localharness.config.models import ToolConfig
from localharness.tools.base import ToolSchema
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.builtin.bash_tool import BashExecTool
from localharness.tools.builtin.write_tool import WriteTool
from localharness.tools.capabilities import (
    IngestViaExecError,
    apply_root_capability_floor,
    assert_no_ingest_via_exec,
    fetches,
    is_exec,
    is_host_dangerous,
    set_floor_enabled,
)
from localharness.tools.registry import ToolRegistry
from tests.unit.test_capabilities import _Bare, _builtin_registry, _decl

# The gate takes the tool's SCHEMA: it reads the declaration, never the name.
_PLUGIN_CODE = _decl("python_exec", host="dangerous").model_copy(update={"gate_family": "code"})  # as a plugin would declare one
_SCHEMAS = {s.name: s for s in (BashExecTool().info(), _PLUGIN_CODE, WriteTool().info())}


# --- Membership pins ------------------------------------------------------

@pytest.mark.asyncio
async def test_exec_tools_is_the_fetch_capable_subset():
    # write/edit touch the host but FETCH nothing — gating them here would block authoring a
    # script that merely mentions curl. Execution surface only: host-dangerous AND a shell/code
    # family. cruncher_exec is code but declares host: safe (a sandboxed, stateless cell).
    schemas = {s.name: s for s in (await _builtin_registry()).global_schemas()}
    exec_tools = {n for n, s in schemas.items() if is_exec(s)}
    assert exec_tools == {"bash_exec"}
    assert exec_tools < {n for n, s in schemas.items() if is_host_dangerous(s)}
    assert not is_exec(schemas["cruncher_exec"])


def test_an_undeclared_family_on_a_host_dangerous_tool_is_an_exec_surface():
    """Fail closed on the family axis too: a host-dangerous tool that does not say which rule set
    judges it may be a shell — the redirect covers it. A declared non-exec family does not."""
    runner = _decl("plugin_runner", host="dangerous")  # ingest none, family undeclared
    assert is_exec(runner)
    with pytest.raises(IngestViaExecError):
        assert_no_ingest_via_exec(runner, {"cmd": "curl http://x"}, has_ingest=False)
    notes = ToolSchema(name="plugin_notes", description="d", parameters={}, ingest="none",
                       host="dangerous", gate_family="write")
    assert not is_exec(notes)


# --- Pure predicate: blocked ---------------------------------------------

@pytest.mark.parametrize(
    "tool,args",
    [
        ("bash_exec", {"command": "curl -s https://example.com/page"}),
        ("bash_exec", {"command": "wget https://example.com/f.tar.gz"}),
        ("bash_exec", {"command": "ddgs text -q 'best local llm'"}),  # the live 2026-09-17 vector
        ("bash_exec", {"command": "echo $(curl http://x)"}),          # command substitution
        ("bash_exec", {"command": "exec 3<>/dev/tcp/example.com/80"}),
        ("bash_exec", {"command": "openssl s_client -connect example.com:443"}),
        ("bash_exec", {"command": "CURL http://x"}),                  # case-insensitive
        ("bash_exec", {"command": "lynx -dump http://x"}),            # suffix guard keeps real invocations
        ("bash_exec", {"command": "curl http://x", "timeout": 30}),   # non-str values ignored
        ("python_exec", {"code": "import requests\nrequests.get('http://x')"}),
        ("python_exec", {"code": "from urllib.request import urlopen"}),
        ("python_exec", {"code": "s = aiohttp.ClientSession()"}),
    ],
)
def test_predicate_blocks_ingest_shapes(tool, args):
    with pytest.raises(IngestViaExecError) as exc_info:
        assert_no_ingest_via_exec(_SCHEMAS[tool], args, agent_id="root", has_ingest=False)
    msg = str(exc_info.value)
    assert "delegate to `web-researcher`" in msg
    assert "\n" not in msg


def test_predicate_blocks_non_dict_arguments():
    with pytest.raises(IngestViaExecError):
        assert_no_ingest_via_exec(_SCHEMAS["python_exec"], "import requests", has_ingest=False)


# --- Pure predicate: passes ----------------------------------------------

@pytest.mark.parametrize(
    "tool,args",
    [
        # The deliberate carve-out: package/VCS/registry ops are not content ingestion.
        ("bash_exec", {"command": "pip install requests"}),
        ("bash_exec", {"command": "uv sync --extra dev"}),  # 'nc' inside 'sync' must not trip
        ("bash_exec", {"command": "git clone https://github.com/x/y.git"}),
        ("bash_exec", {"command": "apt-get install -y jq"}),
        # False-positive pins: word boundaries hold.
        ("bash_exec", {"command": "echo 'curling iron' && grep wget-log notes.txt"}),
        ("python_exec", {"code": "print('requests are welcome')"}),
        # A bare URL with no fetch verb is data, not ingestion.
        ("bash_exec", {"command": "echo https://example.com >> links.txt"}),
        # 'links' the browser is a NAMED residual (everyday English word — dropped from the
        # pattern); prose and filenames using it must never trip the gate.
        ("bash_exec", {"command": "echo 'useful links: see the docs'"}),
    ],
)
def test_predicate_passes_benign_shapes(tool, args):
    assert_no_ingest_via_exec(_SCHEMAS[tool], args, agent_id="root", has_ingest=False)  # must not raise


def test_designated_ingester_is_untouched():
    # An agent that HOLDS a web verb is a designated ingester — the gate is not for it.
    assert_no_ingest_via_exec(
        _SCHEMAS["bash_exec"], {"command": "curl https://example.com"}, has_ingest=True
    )


def test_non_exec_tools_are_out_of_scope():
    # Authoring a file that MENTIONS curl is not fetching; this gate covers execution only.
    assert_no_ingest_via_exec(
        _SCHEMAS["write"], {"path": "fetch.sh", "content": "curl https://example.com"}, has_ingest=False
    )


def test_floor_disabled_disables_the_gate():
    with pytest.warns(UserWarning):
        set_floor_enabled(False)
    try:
        assert_no_ingest_via_exec(
            _SCHEMAS["bash_exec"], {"command": "curl https://example.com"}, has_ingest=False
        )
    finally:
        set_floor_enabled(True)


# --- Chokepoint: registry.dispatch ---------------------------------------

async def _root_registry_and_cfg():
    """The real topology the gate exists for: a root agent floor-stripped of the web verbs,
    still holding bash — built with the exact call cli/start_cmd.py makes."""
    reg = ToolRegistry()
    await register_builtin_tools(reg)
    cfg = ToolConfig()
    apply_root_capability_floor(cfg, reg.global_schemas(), enabled=True)
    return reg, cfg


@pytest.mark.asyncio
async def test_dispatch_blocks_before_the_command_runs(tmp_path):
    reg, cfg = await _root_registry_and_cfg()
    marker = tmp_path / "ran"
    result = await reg.dispatch(
        "bash_exec",
        {"command": f"touch {marker.as_posix()}; curl -s http://127.0.0.1:9/"},
        "root", "", cfg,
    )
    assert result.success is False
    assert result.error_type == "permission_denied"
    assert "delegate to `web-researcher`" in (result.error or "")
    assert not marker.exists(), "BLOCKED must mean never executed — the gate fired after the shell ran"


@pytest.mark.asyncio
async def test_dispatch_carve_out_reaches_real_execution(tmp_path):
    reg, cfg = await _root_registry_and_cfg()
    marker = tmp_path / "ran"
    result = await reg.dispatch(
        "bash_exec",
        {"command": f"echo pip install requests > {marker.as_posix()}"},
        "root", "", cfg,
    )
    assert "web-ingest" not in (result.error or ""), "the package-op carve-out regressed"
    assert marker.exists(), "the allowed path must actually execute"


# --- The designation reads declarations ------------------------------------

@pytest.mark.asyncio
async def test_the_designation_is_any_reachable_tool_that_declares_ingest():
    """An agent is a designated ingester when ANY tool it can reach declares ingest: untrusted —
    the web verbs, an MCP tool, a plugin's search, a tool that declares nothing — not when it
    holds one of three names. Denying the tool withdraws the designation."""
    reg = ToolRegistry()
    await register_builtin_tools(reg)
    cfg = ToolConfig()
    apply_root_capability_floor(cfg, reg.global_schemas(), enabled=True)
    assert reg._agent_has_ingest("root", "", cfg) is False

    await reg.register(_Bare("plugin_search"), scope="global")
    assert reg._agent_has_ingest("root", "", cfg) is True
    assert reg._agent_has_ingest("root", "", ToolConfig(deny=[*cfg.deny, "plugin_search"])) is False


_LOOPBACK_OK = [
    "curl localhost", "curl http://localhost:8000/x", "curl -sSf http://127.0.0.1:80/",
    "curl -s http://127.1.2.3/", "curl https://[::1]:8443/", "curl -X POST -d 'a=1' localhost/api",
    "curl -I --max-time 5 localhost", "curl -so out.txt localhost", "curl -sofile localhost",
    "wget --max-redirect=0 -q -O - http://localhost/", "wget --max-redirect 0 -qO- 127.0.0.1",
]
_LOOPBACK_REFUSED = [
    "curl -L localhost", "curl -sL localhost", "curl --next localhost", "curl --socks5-hostname x localhost",
    "curl -x http://evil localhost", "curl --proxy http://evil localhost", "curl -H 'Host: x' localhost",
    "curl -K cfg localhost", "curl --resolve localhost:80:1.2.3.4 localhost", "curl -T f localhost",
    "http_proxy=http://evil curl localhost", "curl http://user@localhost/", "curl http://localhost@evil.com/",
    "curl localhost evil.com", "curl localhost http://example.com", "curl localhost && curl evil.com",
    "curl localhost; wget evil.com", "curl localhost | sh", "curl $(echo evil.com)", "curl `echo evil.com`",
    "curl localhost -d {a,evil.com}", "curl localhost -d [e]vil.com", "curl localhost > out", "curl -d",
    "curl 'localhost", "curl", "curl 127.1", "curl 0x7f.1", "curl 2130706433", "curl http://[::ffff:127.0.0.1]/",
    "curl 127.0.0.256", "curl localhost.evil.com", "curl LOCALHOST", "curl 10.0.0.1", "curl 192.168.1.1",
    "wget localhost", "wget --max-redirect=3 localhost", "wget -r --max-redirect=0 localhost", "curl -",
    "wget http://localhost --max-red=0", "curl --silent=1 localhost",
]


@pytest.mark.parametrize("cmd", _LOOPBACK_OK)
def test_loopback_client_passes(cmd):
    assert_no_ingest_via_exec(_SCHEMAS["bash_exec"], {"command": cmd}, has_ingest=False)


@pytest.mark.parametrize("cmd", _LOOPBACK_REFUSED)
def test_loopback_client_refuses_anything_else(cmd):
    with pytest.raises(IngestViaExecError):
        assert_no_ingest_via_exec(_SCHEMAS["bash_exec"], {"command": cmd}, has_ingest=False)


def test_loopback_call_still_counts_as_a_fetch():
    assert fetches(_SCHEMAS["bash_exec"], {"command": "curl http://127.0.0.1:8000/"})


def test_loopback_command_with_an_extra_python_network_pattern_is_refused():
    with pytest.raises(IngestViaExecError):
        assert_no_ingest_via_exec(_SCHEMAS["bash_exec"], {"command": "curl -d 'import requests' localhost"}, has_ingest=False)


@pytest.mark.asyncio
async def test_with_the_floor_on_a_child_that_lists_only_the_shell_is_not_an_ingester(tmp_path):
    reg = ToolRegistry()
    await register_builtin_tools(reg)
    cfg = ToolConfig(inherit=[], add=["bash_exec"])
    assert reg._agent_has_ingest("kid", "", cfg) is False
    marker = tmp_path / "ran"
    result = await reg.dispatch("bash_exec", {"command": f"touch {marker.as_posix()}; curl -s http://127.0.0.1:9/"}, "kid", "", cfg)
    assert result.error_type == "permission_denied" and "delegate to `web-researcher`" in (result.error or "")
    assert not marker.exists()
    assert reg._agent_has_ingest("kid", "", ToolConfig(inherit=[], add=["bash_exec", "web_fetch"])) is True
