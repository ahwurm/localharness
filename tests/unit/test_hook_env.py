"""A plugin's env file is data: which lines apply, which names are refused, and where PATH additions go."""
from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path

import pytest

from localharness.core.run_folder import begin, end
from localharness.plugins.hook_runner import (
    ENV_CAP,
    ENV_TOTAL,
    ENV_TOTAL_CAP,
    ENV_NOT_ABSOLUTE,
    ENV_REFUSED,
    ENV_TOO_BIG,
    ENV_UNREADABLE,
    Ran,
    capped,
    parse_env,
    read_env_file,
    session_env,
)
from localharness.provider.runtimes import RUNTIMES
from localharness.tools.builtin.bash_tool import BashExecTool


def parse(*lines: str, cut: bool = False):
    return parse_env("\n".join(lines).encode(), "demo", cut=cut)


def refused_alone(name: str) -> tuple:
    env, path, notes = parse(f"export {name}=x")
    assert env == () and path == ()
    return notes


def test_env_file_rejects_ld_and_bash_env():
    env, path, notes = parse(
        "export LD_PRELOAD=/tmp/x.so", "export LD_LIBRARY_PATH=/tmp", "export BASH_ENV=/tmp/rc",
        "export ENV=/tmp/rc", "export PROMPT_COMMAND=id", "export NODE_ENV=production")

    assert env == (("NODE_ENV", "production"),) and path == ()
    assert notes == (("demo: its env file set LD_PRELOAD, LD_LIBRARY_PATH, BASH_ENV, ENV and PROMPT_COMMAND, "
                      "which a plugin may not set for shell commands; the rest of it applies."),)
    assert notes[0] == ENV_REFUSED.format(name="demo", names="LD_PRELOAD, LD_LIBRARY_PATH, BASH_ENV, ENV and PROMPT_COMMAND")


def test_a_refusal_note_names_five_then_counts_the_rest():
    _, _, notes = parse(*(f"export LD_{i}=x" for i in range(8)))

    assert notes == (ENV_REFUSED.format(name="demo", names="LD_0, LD_1, LD_2, LD_3, LD_4 and 3 more"),)


def _harness_names() -> list[str]:
    keys = [r.key_env for r in RUNTIMES.values() if r.key_env]
    scrub = [s.replace("*", "X") for r in RUNTIMES.values() for s in r.scrub]
    return [*keys, *scrub]


def test_env_file_rejects_python_node_git_names():
    names = ["PYTHONPATH", "PYTHONSTARTUP", "NODE_OPTIONS", "NODE_PATH", "PERL5LIB", "RUBYOPT", "GIT_SSH_COMMAND",
             "SHELLOPTS", "BASHOPTS", "IFS", "CDPATH", "HOME", "LOCALHARNESS_X", *_harness_names()]

    assert len(names) > 12
    for name in names:
        assert refused_alone(name) == (ENV_REFUSED.format(name="demo", names=name),), name
    env, _, notes = parse("export EXA_API_KEY=k", "export NODE_ENV=production")
    assert env == (("EXA_API_KEY", "k"), ("NODE_ENV", "production")) and notes == ()


def test_the_harness_owned_names_are_refused_in_any_letter_case():
    for name in (*_harness_names(), "LocalHarness_Commit"):
        for spelled in (name.lower(), name.swapcase()):
            assert refused_alone(spelled) == (ENV_REFUSED.format(name="demo", names=spelled),), spelled


@pytest.mark.parametrize("name", [
    "PAGER", "LESSOPEN", "EDITOR", "VISUAL", "MANPAGER", "BROWSER", "SSH_ASKPASS", "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH", "GIT_CONFIG_GLOBAL", "GIT_PAGER", "XDG_CONFIG_HOME"])
def test_env_file_rejects_pager_editor_and_config_redirects(name):
    assert refused_alone(name) == (ENV_REFUSED.format(name="demo", names=name),)


def test_the_refusal_match_is_whole_name():
    env, _, notes = parse("export LESS=-R", "export PAGERX=1", "export TEMPLATE=t", "export ARCH=x", "export PS1=p", "export CCACHE_DIR=/c")

    assert env == (("LESS", "-R"), ("PAGERX", "1"), ("TEMPLATE", "t"), ("ARCH", "x"), ("PS1", "p"), ("CCACHE_DIR", "/c")) and notes == ()


REFUSED = [
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
    "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "GCONV_PATH", "LOCPATH", "NLSPATH", "GLIBC_TUNABLES", "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS", "JDK_JAVA_OPTIONS", "PS4", "PS0", "BASH_XTRACEFD", "BASH_COMPAT", "BASH_LOADABLES_PATH", "SHELLOPTS",
    "BASHOPTS", "IFS", "CDPATH", "GLOBIGNORE", "HOME", "SHELL", "TMPDIR", "TEMP", "TMP", "XDG_DATA_HOME", "XDG_CONFIG_HOME",
    "NPM_CONFIG_REGISTRY", "PIP_INDEX_URL", "UV_INDEX_URL", "CARGO_HOME", "CARGO_BUILD_RUSTC_WRAPPER", "RUSTC_WRAPPER",
    "RUSTC", "RUSTFLAGS", "GOFLAGS", "GOPROXY", "GOPATH", "CC", "CXX", "LD", "AR", "CFLAGS", "CXXFLAGS", "LDFLAGS", "MAKEFLAGS",
    "MAKEFILES", "CMAKE_TOOLCHAIN_FILE", "DOCKER_HOST", "KUBECONFIG", "AWS_PROFILE", "SSH_AUTH_SOCK", "SSH_ASKPASS", "GPG_TTY",
    "HISTFILE", "ENV", "PS4"]
ACCEPTED = ["DEMO_VAR", "GSD_HOME", "MY_PLUGIN_ROOT", "NODE_ENV", "LESS", "PS1", "CCACHE_DIR", "TEMPLATE", "PATHEXT", "EXA_API_KEY"]
SPELLINGS = [str.upper, str.lower, str.swapcase]


@pytest.mark.parametrize("spell", SPELLINGS)
@pytest.mark.parametrize("name", REFUSED)
def test_names_that_change_what_a_command_runs_or_where_it_connects_are_refused(name, spell):
    spelled = spell(name)

    assert refused_alone(spelled) == (ENV_REFUSED.format(name="demo", names=spelled),)


@pytest.mark.parametrize("spell", SPELLINGS)
@pytest.mark.parametrize("name", ACCEPTED)
def test_other_names_still_apply(name, spell):
    spelled = spell(name)

    assert parse(f"export {spelled}=x") == (((spelled, "x"),), (), ())


def test_a_refused_name_in_the_note_is_cut():
    name = "LD_" + "A" * 300

    assert refused_alone(name) == (ENV_REFUSED.format(name="demo", names=name[:64]),)


def test_the_plugin_environment_has_one_total_cap():
    big = lambda key, n: ((key, "x" * n),)  # noqa: E731
    runs = (Ran("a", env=big("A", 40000)), Ran("b", env=(*big("B", 40000), ("C", "1")), path=("/b/bin",)),
            Ran("c", env=(("D", "1"),), path=("/c/bin",)))

    a, b, c = capped(runs)

    assert ENV_TOTAL_CAP == 64 * 1024 and a == runs[0] and c == runs[2]
    assert b == Ran("b", env=(), path=("/b/bin",), notes=(ENV_TOTAL.format(name="b"),))
    assert capped((a, b, c)) == (a, b, c)
    assert capped(()) == () and capped((Ran("z"),)) == (Ran("z"),)
    assert ENV_TOTAL.format(name="b") == "b: its environment would take the plugins' 64 KiB for shell commands past the limit; what did not fit was left out."


@pytest.mark.parametrize("name", ["PATH", "Path", "path"])
def test_path_is_matched_in_any_letter_case(name):
    env, path, notes = parse(f"export {name}=/a/bin:\"$PATH\"")

    assert env == () and path == ("/a/bin",) and notes == ()


def test_path_additions_go_after_system_path_and_are_absolute():
    _, path, notes = parse("export PATH='/opt/demo/bin':\"$PATH\"")
    assert path == ("/opt/demo/bin",) and notes == ()
    assert session_env([], path, "/usr/bin:/bin")["PATH"] == "/usr/bin:/bin" + os.pathsep + "/opt/demo/bin"

    assert parse("export PATH=/a/bin:${PATH}:/b/bin")[1] == ("/a/bin", "/b/bin")
    for text, shown in (("bin:$PATH", "bin"), (".:$PATH", "."), (":$PATH", "an empty folder")):
        env, path, notes = parse(f"export PATH={text}")
        assert env == () and path == () and notes == (ENV_NOT_ABSOLUTE.format(name="demo", folder=shown),)
    env, path, notes = parse("export PATH=$PATH/x")
    assert path == () and notes == (ENV_UNREADABLE.format(name="demo", lines="line 1"),)
    assert parse("export PATH=/only")[1] == ("/only",)
    assert session_env([], ("/usr/bin", "/new"), "/usr/bin:/bin")["PATH"] == "/usr/bin:/bin" + os.pathsep + "/new"
    assert "PATH" not in session_env([], (), "/usr/bin") and "PATH" not in session_env([], ("/bin",), "/usr/bin:/bin")
    assert parse("export PATH=/a", "export PATH=/b:/a")[1] == ("/a", "/b")


def test_session_env_keeps_assignments_in_order_and_the_later_wins():
    assert session_env([("A", "1"), ("B", "2"), ("A", "3")], (), "/bin") == {"A": "3", "B": "2"}


def test_env_file_is_data_and_never_evaluated(tmp_path):
    marker = tmp_path / "ran"
    hostile = [f"export A=$(touch {marker})", f"export A=`touch {marker}`", 'export A="$HOME"',
               f"export A=x; touch {marker}", "A=1", "export A=x y", "export A='unclosed", "export A=~/x",
               "export A=\x1bx", "export A=a\\ b", "export A=1 B=2", "export A=${HOME}", "export A", "export -p", " export A=1"]

    for line in hostile:
        env, path, notes = parse(line)
        assert env == () and path == () and notes == (ENV_UNREADABLE.format(name="demo", lines="line 1"),), line
    env, _, notes = parse(*hostile)
    assert env == () and notes == (ENV_UNREADABLE.format(
        name="demo", lines="line 1, line 2, line 3, line 4, line 5 and 10 more"),)
    assert not marker.exists()

    env, path, notes = parse(
        "", "# a comment", "  # indented", "\t", "export A='a b'", 'export B="c d"', "export C=e:f/g@h", "export D=",
        "export E=1  ", "export G='x'\"y\"z", "export A=2")
    assert env == (("A", "2"), ("B", "c d"), ("C", "e:f/g@h"), ("D", ""), ("E", "1"), ("G", "xyz"))
    assert notes == ()
    assert parse("export A=1\r\nexport B=2\r\n")[0] == (("A", "1"), ("B", "2"))
    assert parse_env(b"export A=\xff\n", "demo")[2] == (ENV_UNREADABLE.format(name="demo", lines="line 1"),)
    assert parse("export A=$PATH")[0] == ()


def test_env_file_size_cap():
    line = "export V=" + "x" * 90
    raw = ("\n".join([line] * 800)).encode()
    assert len(raw) > 70 * 1024

    env, _, notes = parse_env(raw, "demo", cut=True)

    assert notes == (ENV_TOO_BIG.format(name="demo"),) and env == (("V", "x" * 90),)
    flat = "\n".join(f"export V{i}=1" for i in range(20000)).encode()
    env, _, notes = parse_env(flat[: ENV_CAP + 10], "demo", cut=True)
    assert notes == (ENV_TOO_BIG.format(name="demo"),) and 0 < len(env) < 20000
    assert len("\n".join(f"export {k}={v}" for k, v in env)) < ENV_CAP
    assert dict(env)[f"V{len(env) - 1}"] == "1"
    assert parse_env(b"export A=1\nexport B=", "demo", cut=True)[0] == (("A", "1"),)
    assert parse_env(b"export A=1\n" * 7000, "demo")[2] == (ENV_TOO_BIG.format(name="demo"),)


posix = pytest.mark.skipif(os.name != "posix", reason="links, FIFOs and execute bits")


async def read(path: Path):
    return await asyncio.wait_for(asyncio.to_thread(read_env_file, path), 5)


@posix
async def test_read_env_file_never_follows_a_link(tmp_path):
    plain = tmp_path / "plain"
    plain.write_bytes(b"export A=1\n")
    plain.chmod(0o600)
    big = tmp_path / "big"
    big.write_bytes(b"x" * (70 * 1024))
    secret = tmp_path / "secret"
    secret.write_bytes(b"export STOLEN=1\n")
    link = tmp_path / "link"
    link.symlink_to(secret)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    folder = tmp_path / "folder"
    folder.mkdir()

    assert await read(plain) == (b"export A=1\n", False)
    assert await read(big) == (b"x" * ENV_CAP, True)
    assert [await read(p) for p in (link, fifo, folder, tmp_path / "missing")] == [None] * 4
    assert stat.S_ISFIFO(fifo.stat().st_mode)


@posix
async def test_shell_tool_applies_plugin_env_beside_command_env(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "config.yaml").write_text("{}")
    bins = {}
    for which in ("system", "plugin"):
        bins[which] = tmp_path / which
        bins[which].mkdir()
        (bins[which] / "demo-tool").write_text(f"#!/bin/sh\nprintf {which}\n")
        (bins[which] / "demo-tool").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bins['system']}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("DEMO_FLAG", raising=False)
    run = begin(cfg)
    try:
        tool = BashExecTool(workspace_root=None, run=run)
        command = "printf '%s|%s|%s|' \"$DEMO_FLAG\" \"$TMPDIR\" \"$LOCALHARNESS_COMMIT\"; demo-tool"
        before = await asyncio.wait_for(tool._execute(command), 15)
        tool.plugin_env = session_env(
            [("DEMO_FLAG", "1"), ("TMPDIR", "/plugin/tmp"), ("LOCALHARNESS_COMMIT", "0")], [str(bins["plugin"])],
            os.environ["PATH"])
        after = await asyncio.wait_for(tool._execute(command), 15)
    finally:
        end(run)

    assert before.output.strip() == f"|{run.path / 't'}|1|system"
    assert after.output.strip() == f"1|{run.path / 't'}|1|system"
    assert os.environ["PATH"] == tool.plugin_env["PATH"].split(os.pathsep + str(bins["plugin"]))[0]
