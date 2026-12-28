"""macOS answers what `/proc` answers on Linux, so a model server the harness started there can be stopped.

The parser runs on every system. The rest starts real processes and runs on macOS only: without `macproc`, each stop
ends in "is not a harness launch".
"""
from __future__ import annotations

import os
import signal
import struct
import subprocess
import sys
import time

import pytest

from localharness.provider import macproc, procfs, server

on_a_mac = pytest.mark.skipif(sys.platform != "darwin", reason="asks macOS about real processes")

SLEEP = "import time; time.sleep(60)"


def _told(count: int, *strings: bytes, path: bytes = b"/x/llama-server") -> bytes:
    return struct.pack("=i", count) + path + b"\0\0\0\0" + b"".join(s + b"\0" for s in strings)


def test_arguments_come_back_exactly_and_only_a_port_of_the_environment():
    raw = _told(3, b"llama-server", b"-m", b"/My Models/a b.gguf", b"SOME_API_KEY=k", b"OLLAMA_HOST=127.0.0.1:9", b"HOME=/x")
    assert macproc.parse_arguments(raw) == (("llama-server", "-m", "/My Models/a b.gguf"), {"OLLAMA_HOST": "127.0.0.1:9"})


def test_bytes_that_are_not_utf_8_survive_as_the_system_spells_them():
    assert macproc.parse_arguments(_told(2, b"x", b"\xff"))[0][1] == os.fsdecode(b"\xff")


@pytest.mark.parametrize("raw", [
    b"", b"\1\0\0", struct.pack("=i", 1) + b"no end", struct.pack("=i", 1) + b"/x\0",
    _told(0, b"x"), _told(-1, b"x"), _told(9, b"x", b"y"), _told(2**31 - 1, b"x"),
], ids=["empty", "short", "path-unended", "nothing-after", "count-0", "count-negative", "count-past-the-end", "count-huge"])
def test_an_answer_out_of_shape_is_none(raw):
    assert macproc.parse_arguments(raw) is None


# ------------------------------------------------------------------------------- real processes


@pytest.fixture
def children(monkeypatch):
    """Start Python children in sessions of their own; whatever is left is killed and reaped."""
    monkeypatch.setattr(procfs, "PROC_ROOT", "/proc")  # the suite points it elsewhere; these processes are the test's own
    started = []

    def start(code: str, *arguments: str, **env: str) -> subprocess.Popen:
        started.append(subprocess.Popen([sys.executable, "-c", code, *arguments], start_new_session=True, env={**os.environ, **env}))
        time.sleep(0.5)  # past the exec, so it is Python that is read
        return started[-1]

    yield start
    for child in started:
        child.kill()
        child.wait()


def _identity(port: int | None = 8123, port_env: str | None = None) -> procfs.LaunchIdentity:
    return procfs.LaunchIdentity(frozenset({"python*"}), port, (), port_env)


def _gone(pid: int) -> bool:
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@on_a_mac
def test_a_real_process_is_read_whole(children):
    child = children(SLEEP, "--port", "8123", "a b", SOME_API_KEY="k", OLLAMA_HOST="127.0.0.1:8123")
    record = procfs.read_process(child.pid)
    assert isinstance(record, procfs.ProcRecord), record
    assert record.argv[1:] == ("-c", SLEEP, "--port", "8123", "a b") and record.environ == {"OLLAMA_HOST": "127.0.0.1:8123"}
    assert (record.uid, record.sid) == (os.getuid(), child.pid)
    assert record.start_time == procfs.start_time_from_stat(macproc.stat_line(child.pid))
    assert abs(record.start_time / 1e6 - time.time()) < 30
    assert procfs.identity_mismatch(record, _identity()) is None
    assert "serves port 8123" in procfs.identity_mismatch(record, _identity(port=9))


@on_a_mac
def test_a_process_that_ended_unreaped_reads_as_dead(children):
    child = children("pass")
    assert server._is_zombie(child.pid) and isinstance(procfs.read_process(child.pid), procfs.ProcRefusal)
    child.wait()
    assert macproc.info(child.pid) is None and not server._is_zombie(child.pid)


@on_a_mac
def test_a_launch_stops_with_what_it_started(tmp_path, monkeypatch):
    monkeypatch.setattr(procfs, "PROC_ROOT", "/proc")
    said = tmp_path / "grandchild"
    code = f"import pathlib, subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', {SLEEP!r}]); pathlib.Path({str(said)!r}).write_text(str(p.pid)); time.sleep(60)"
    pid = server.start_server(tmp_path, [sys.executable, "-c", code, "--port", "8123"])
    while not (said.exists() and said.read_text()):
        time.sleep(0.05)
    assert server.server_pid(tmp_path) == pid and len(server.pid_path(tmp_path).read_text().split()) == 2
    started = time.monotonic()
    assert server.stop_server(tmp_path, expect=_identity(), timeout_seconds=20) is True
    assert time.monotonic() - started < 10, "the ended child was waited on as if it were alive"
    assert server.server_pid(tmp_path) is None and _gone(int(said.read_text()))
    os.waitpid(pid, os.WNOHANG)


@on_a_mac
def test_a_process_that_is_not_the_launch_is_refused_and_lives(tmp_path, children):
    child = children(SLEEP, "--port", "8123")
    start = macproc.info(child.pid)[1]
    server.write_pidfile(tmp_path, child.pid, port=None)
    with pytest.raises(RuntimeError, match="not a harness launch"):
        server.stop_server(tmp_path, expect=_identity(port=9999))
    server.pid_path(tmp_path).write_text(f"{child.pid} {start - 1}")  # the pid was reused since
    assert server.stop_server(tmp_path, expect=_identity()) is False
    assert child.poll() is None


@on_a_mac
def test_a_pidfile_from_before_this_release_still_stops_its_server(tmp_path, children):
    child = children(SLEEP, "--port", "8123")
    server.write_pidfile(tmp_path, child.pid, port=None)
    server.pid_path(tmp_path).write_text(str(child.pid))  # a Mac recorded no start time
    assert server.stop_server(tmp_path, expect=_identity(), timeout_seconds=20) is True
    assert child.wait(timeout=5) == -signal.SIGTERM


def test_every_port_variable_a_launch_can_declare_is_kept():
    import re
    from pathlib import Path

    import localharness.provider as package

    declared = set()
    for path in Path(package.__file__).parent.glob("*.py"):
        declared |= set(re.findall(r"LaunchIdentity\(.*\"([A-Z_]+)\"\)", path.read_text(encoding="utf-8")))
    assert declared and {name.encode() for name in declared} <= set(macproc.PORT_VARIABLES), declared
