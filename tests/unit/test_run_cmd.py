"""The helpers `acp` and one-shot runs share: the stdout guard and the start-failure exit."""
from __future__ import annotations

import io
import sys

from localharness.channels.errors import ChannelStartError
from localharness.cli.acp_cmd import protect_stdout
from localharness.cli.start_cmd import channel_start_exit


def _text_stream() -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(), encoding="utf-8", write_through=True)


def test_protected_stdout_writes_text_to_stderr_and_the_undo_puts_it_back(monkeypatch):
    out, err = _text_stream(), _text_stream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    undo = protect_stdout()
    print("x")

    assert err.buffer.getvalue() == b"x\n"
    assert out.buffer.getvalue() == b""
    assert sys.stdout.buffer is out.buffer
    assert sys.stdout.isatty() is False
    undo()
    assert sys.stdout is out


def test_a_permanent_start_error_exits_78_and_any_other_exits_1(capsys):
    assert channel_start_exit(ChannelStartError("m", permanent=True)).exit_code == 78
    assert channel_start_exit(ChannelStartError("m")).exit_code == 1
    assert capsys.readouterr().err == "m\nm\n"
