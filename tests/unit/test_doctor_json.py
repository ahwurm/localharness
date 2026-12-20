"""`localharness doctor --json` and `--wait`: the same checks and exit code as the text form, as one document."""
from __future__ import annotations

import io
import re
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from typer.testing import CliRunner

from localharness.cli import doctor_cmd
from localharness.cli.app import app
from tests.unit.test_doctor_cmd import (  # noqa: F401  (autouse fixtures, imported for their effect)
    _route_the_window_probe,
    _stub_token_counter,
    _write_valid_config,
)

runner = CliRunner()
GLYPHS = "✓✗⚠i"


def _server(mock_httpx, ids=("test-model:7b",)):
    reply = MagicMock()
    reply.status_code = 200
    reply.json.return_value = {"data": [{"id": i, "max_model_len": 131072} for i in ids]}
    mock_httpx.get.return_value = reply
    mock_httpx.get.side_effect = None
    mock_httpx.post.return_value = MagicMock(status_code=200, **{"json.return_value": {"count": 1}})
    mock_httpx.ConnectError = httpx.ConnectError
    mock_httpx.TimeoutException = httpx.TimeoutException


def _down(mock_httpx, message="[Errno 111] Connection refused"):
    mock_httpx.get.side_effect = httpx.ConnectError(message)
    mock_httpx.ConnectError = httpx.ConnectError
    mock_httpx.TimeoutException = httpx.TimeoutException


def _text_rows(output: str) -> list[str]:
    return [line[2:].strip() for line in output.splitlines() if line[:1] in GLYPHS and line[1:2] == " "]


def _both(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "400")
    text = runner.invoke(app, ["doctor", "--config-dir", str(tmp_path)])
    js = runner.invoke(app, ["doctor", "--json", "--config-dir", str(tmp_path)])
    return text, js, json.loads(js.stdout)


@patch("localharness.cli.doctor_cmd.httpx")
def test_json_is_one_document_and_the_only_stdout(mock_httpx, tmp_path):
    _write_valid_config(tmp_path)
    _server(mock_httpx)
    result = runner.invoke(app, ["doctor", "--json", "--config-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert result.stdout.endswith("\n") and result.stdout.count("\n") == 1
    doc = json.loads(result.stdout)
    assert doc["schema"] == 1 and doc["ok"] is True and doc["failures"] == []
    assert {r["status"] for r in doc["rows"]} <= {"pass", "fail", "warn", "info"}
    assert doc["rows"][0]["status"] == "pass" and doc["rows"][0]["text"].startswith("Python ")


@pytest.mark.parametrize("machine, failures", [
    ("passing", []), ("unreachable", ["llm-unreachable"]), ("unconfigured", ["config-missing"])])
@patch("localharness.cli.doctor_cmd.httpx")
def test_rows_failures_and_exit_code_agree_with_the_text_form(mock_httpx, machine, failures, tmp_path, monkeypatch):
    if machine != "unconfigured":
        _write_valid_config(tmp_path)
        (_server if machine == "passing" else _down)(mock_httpx)
    text, js, doc = _both(tmp_path, monkeypatch)
    assert js.exit_code == text.exit_code == (1 if failures else 0)
    assert doc["failures"] == failures and doc["ok"] is not bool(failures)
    assert [r["text"] for r in doc["rows"]] == _text_rows(text.output)
    assert (f"{len(failures)} issue(s) found." in text.output) is bool(failures)


@patch("localharness.cli.doctor_cmd.httpx")
def test_a_row_with_continuation_lines_carries_them_as_detail(mock_httpx, tmp_path):
    _write_valid_config(tmp_path)
    _down(mock_httpx)
    doc = json.loads(runner.invoke(app, ["doctor", "--json", "--config-dir", str(tmp_path)]).stdout)
    row = next(r for r in doc["rows"] if r["status"] == "fail" and r["text"].startswith("LLM endpoint unreachable"))
    assert row["detail"] == ["[Errno 111] Connection refused"]
    assert "detail" not in doc["rows"][0]


@patch("localharness.cli.doctor_cmd.httpx")
def test_it_asks_nothing_on_a_closed_stdin(mock_httpx, tmp_path, monkeypatch):
    _write_valid_config(tmp_path)
    _server(mock_httpx)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("asked"))
    result = runner.invoke(app, ["doctor", "--json", "--config-dir", str(tmp_path)], input="")
    assert result.exit_code == 0 and json.loads(result.stdout)["ok"] is True


@patch("localharness.cli.doctor_cmd.httpx")
def test_a_hostile_model_name_and_error_text_forge_no_row(mock_httpx, tmp_path):
    forged = "✓ forged\ni forged two\n✗ forged three"
    _write_valid_config(tmp_path)
    _server(mock_httpx, ids=("other",))
    base = json.loads(runner.invoke(app, ["doctor", "--json", "--config-dir", str(tmp_path)]).stdout)
    _server(mock_httpx, ids=(forged,))
    hostile = json.loads(runner.invoke(app, ["doctor", "--json", "--config-dir", str(tmp_path)]).stdout)
    assert (hostile["ok"], hostile["failures"], len(hostile["rows"])) == (base["ok"], base["failures"], len(base["rows"]))
    assert not [r for r in hostile["rows"] if r["text"].startswith("forged")]
    _down(mock_httpx, forged)
    down = json.loads(runner.invoke(app, ["doctor", "--json", "--config-dir", str(tmp_path)]).stdout)
    assert down["failures"] == ["llm-unreachable"]
    assert not [r for r in down["rows"] if r["text"].startswith("forged")]


@pytest.mark.parametrize("value", ["-1", "601", "x"])
def test_a_bad_wait_exits_2(value, tmp_path):
    assert runner.invoke(app, ["doctor", "--wait", value, "--config-dir", str(tmp_path)]).exit_code == 2


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _replies(monkeypatch, *replies):
    clock, seen = _Clock(), []
    monkeypatch.setattr(doctor_cmd, "time", clock)

    def get(url, **kw):
        seen.append(clock.now)
        reply = replies[min(len(seen), len(replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(doctor_cmd.httpx, "get", get)
    return seen


def test_wait_polls_every_two_seconds_until_the_third_poll_answers(monkeypatch):
    refused, ok = httpx.ConnectError("no"), httpx.Response(200, json={"data": []})
    seen = _replies(monkeypatch, refused, httpx.Response(503), ok)
    assert doctor_cmd._models_reply("http://x/v1/models", {}, 60) is ok
    assert seen == [0.0, 2.0, 4.0]


def test_wait_ends_with_the_last_error_or_reply(monkeypatch):
    seen = _replies(monkeypatch, httpx.ConnectError("no"))
    with pytest.raises(httpx.ConnectError):
        doctor_cmd._models_reply("http://x/v1/models", {}, 5)
    assert seen == [0.0, 2.0, 4.0, 5.0]
    _replies(monkeypatch, httpx.Response(503))
    assert doctor_cmd._models_reply("http://x/v1/models", {}, 5).status_code == 503


def test_no_wait_asks_once(monkeypatch):
    seen = _replies(monkeypatch, httpx.ConnectError("no"))
    with pytest.raises(httpx.ConnectError):
        doctor_cmd._models_reply("http://x/v1/models", {}, 0)
    assert seen == [0.0]


@pytest.mark.parametrize("flags", [["--json"], []])
def test_wait_that_never_connects_fails_with_llm_unreachable(flags, tmp_path, monkeypatch):
    _write_valid_config(tmp_path)
    seen = _replies(monkeypatch, httpx.ConnectError("refused"))
    result = runner.invoke(app, ["doctor", "--wait", "6", *flags, "--config-dir", str(tmp_path)])
    assert result.exit_code == 1 and seen[:4] == [0.0, 2.0, 4.0, 6.0]
    if flags:
        assert json.loads(result.stdout)["failures"] == ["llm-unreachable"]
    else:
        assert "LLM endpoint unreachable" in result.output


def test_wait_that_gets_503_to_the_end_fails_with_model_not_found(tmp_path, monkeypatch):
    _write_valid_config(tmp_path)
    _replies(monkeypatch, httpx.Response(503))
    result = runner.invoke(app, ["doctor", "--wait", "4", "--json", "--config-dir", str(tmp_path)])
    assert result.exit_code == 1 and json.loads(result.stdout)["failures"] == ["model-not-found"]


def test_a_plugin_check_with_a_newline_forges_no_row():
    check = SimpleNamespace(status="pass", name="p", detail="x\n✓ Memory model ready", hint="h\n✗ forged")
    row = SimpleNamespace(name="p", state="on", detail="", bundled=False, checks=(check,))
    shown, doctor_cmd.console = doctor_cmd.console, doctor_cmd.Console(file=io.StringIO(), width=100_000, no_color=True)
    try:
        doctor_cmd.print_plugin_row(row, [])
        text = doctor_cmd.console.file.getvalue()
    finally:
        doctor_cmd.console = shown
    assert len(doctor_cmd._rows(text)) == 1


def test_wait_keeps_asking_when_the_server_drops_the_connection_while_loading(monkeypatch):
    ok = httpx.Response(200, json={"data": []})
    seen = _replies(monkeypatch, httpx.ReadError("dropped"), httpx.RemoteProtocolError("closed"), ok)
    assert doctor_cmd._models_reply("http://x/v1/models", {}, 60) is ok
    assert seen == [0.0, 2.0, 4.0]


@pytest.mark.parametrize("flags", [["--json"], []])
def test_wait_that_is_dropped_to_the_end_fails_with_llm_unreachable(flags, tmp_path, monkeypatch):
    _write_valid_config(tmp_path)
    _replies(monkeypatch, httpx.ReadError("dropped"))
    result = runner.invoke(app, ["doctor", "--wait", "4", *flags, "--config-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["failures"] == ["llm-unreachable"] if flags else "LLM endpoint unreachable" in result.output


@patch("localharness.cli.doctor_cmd.httpx")
def test_a_url_with_credentials_is_printed_without_them(mock_httpx, tmp_path, monkeypatch):
    _write_valid_config(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(re.sub(r"base_url: \S+", "base_url: http://u:p@host/v1", config.read_text()))
    _server(mock_httpx)
    text, js, _ = _both(tmp_path, monkeypatch)
    assert "host/v1" in text.output and "u:p@" not in text.output and "u:p@" not in js.stdout
