"""doctor's `Strata:` row: the clone-and-setup command for a known Flash-Next file, the install's configs, and silence otherwise.

The world is `test_serve_cmd.serve_world`; the Flash-Next shards are the recorded fixture written sparse under HOME.
Doctor's httpx is a mock and no program is spawned.
"""
from __future__ import annotations

import re
import subprocess
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from localharness.agent.context import WindowProbe
from localharness.cli import doctor_cmd
from localharness.config.loader import ConfigLoader
from localharness.provider import model_library
from localharness.cli.app import app
from tests.unit.strata_fixture import CONFIG_NAME, flash_next, put_config, strata_config, strata_tree, private_group  # noqa: F401 — an autouse fixture
from tests.unit.test_doctor_cmd import (  # noqa: F401  (autouse fixtures, imported for their effect)
    _models_resp,
    _route_the_window_probe,
    _stub_token_counter,
)
from tests.unit.test_serve_cmd import llama_peer, serve_world

runner = CliRunner()
ROWS = re.compile(r"^i\s+(Strata: .*)$", re.MULTILINE)
SHARD1 = "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
COMMIT = "70ac2f24647cbd6c645de9e8916ea30435aa9f86"
COMMAND = (f"git clone https://github.com/Niko1221/Strata ~/src/Strata; cd ~/src/Strata && git checkout --detach {COMMIT} && "
           "./setup.sh --yes --no-start --family swift --model IQ3_XXS --gguf-dir {gguf_dir} --context 65536 --vision no")
ABSENT = "Strata: not installed — no git clone at ~/Strata or ~/src/Strata (autosense.strata_dir names another place). Validated at v0.2.24: "


@pytest.fixture(autouse=True)
def nothing_runs(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("doctor's Strata row ran a program")
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(doctor_cmd, "_llama_server_linked_backends", lambda binary: None)


@pytest.fixture
def mock_httpx(monkeypatch):
    mock = MagicMock()
    mock.get.return_value = _models_resp({"data": [{"id": "swift"}]})
    monkeypatch.setattr(doctor_cmd, "httpx", mock)
    return mock


def _world(tmp_path, monkeypatch, directory: str = "models/gguf/flashnext", spelled: str | None = None):
    home = tmp_path / "home"
    shard = home / directory / SHARD1
    world = serve_world(tmp_path, monkeypatch, peers=[{**llama_peer("flash", 8082), "lifecycle": {
        **llama_peer("flash", 8082)["lifecycle"], "model": spelled or str(shard)}}])
    (home / directory).mkdir(parents=True)
    flash_next(home / directory)
    world.rerecord()
    return world, home / directory


def _doctor(world):
    with patch("localharness.agent.context.probe_window", return_value=WindowProbe(None, None)):
        return runner.invoke(app, ["doctor", "--config-dir", str(world.g)])


def _rows(result) -> list[str]:
    return ROWS.findall(result.output)


def test_a_known_flash_next_file_and_no_install_prints_the_clone_and_setup_command(tmp_path, monkeypatch, mock_httpx):
    world, _ = _world(tmp_path, monkeypatch)

    result = _doctor(world)

    assert _rows(result) == [ABSENT + COMMAND.format(gguf_dir="~/models/gguf/flashnext")]
    assert "--no-browser" not in result.output
    out = result.output
    assert out.index("LLM endpoint reachable") < out.index("Strata:") < out.index("Config directory writable")


def test_a_sensed_install_names_its_directory_and_each_config_with_the_file_it_serves(tmp_path, monkeypatch, mock_httpx):
    world, models = _world(tmp_path, monkeypatch)
    strata_tree(world.home / "src", model=models / SHARD1)

    assert _rows(_doctor(world)) == [f"Strata: ~/src/Strata/terminal · {CONFIG_NAME} serves {SHARD1} — /model names the entry to pick"]


def test_a_record_that_spells_its_model_with_a_tilde_still_finds_the_install(tmp_path, monkeypatch, mock_httpx):
    world, models = _world(tmp_path, monkeypatch, spelled=f"~/models/gguf/flashnext/{SHARD1}")
    strata_tree(world.home / "src", model=models / SHARD1)

    assert _rows(_doctor(world)) == [f"Strata: ~/src/Strata/terminal · {CONFIG_NAME} serves {SHARD1} — /model names the entry to pick"]


def test_no_flash_next_file_and_no_install_prints_no_strata_row(tmp_path, monkeypatch, mock_httpx):
    world = serve_world(tmp_path, monkeypatch)

    result = _doctor(world)

    assert "Strata:" not in result.output
    assert "LLM endpoint reachable" in result.output


def test_a_model_directory_with_a_space_is_quoted(tmp_path, monkeypatch, mock_httpx):
    world, _ = _world(tmp_path, monkeypatch, "models/my models")

    assert _rows(_doctor(world)) == [
        ABSENT + COMMAND.format(gguf_dir="~/'models/my models'")]


def test_a_directory_name_cannot_inject_into_the_command(tmp_path, monkeypatch, mock_httpx):
    world, _ = _world(tmp_path, monkeypatch, "models/a;touch x")

    assert _rows(_doctor(world)) == [
        ABSENT + COMMAND.format(gguf_dir="~/'models/a;touch x'")]


def test_the_command_pins_the_validated_commit_from_the_one_constant():
    assert model_library.STRATA_COMMIT == COMMIT and len(COMMIT) == 40


def test_the_absent_row_names_the_folder_autosense_strata_dir_points_at(tmp_path, monkeypatch, mock_httpx):
    world, _ = _world(tmp_path, monkeypatch)
    harness = ConfigLoader(config_dir=world.g, local_config_dir=None).load_harness()
    harness.autosense.strata_dir = "~/elsewhere/Strata"

    row = doctor_cmd._strata_row(world.g, harness)

    assert row.startswith("Strata: not installed — no git clone at ~/elsewhere/Strata (named by autosense.strata_dir). Validated at v0.2.24: ")


def test_an_install_other_accounts_can_write_prints_the_first_sentence_and_the_count_of_the_rest(tmp_path, monkeypatch, mock_httpx):
    world, models = _world(tmp_path, monkeypatch)
    engine = strata_tree(world.home / "src", model=models / SHARD1)
    for path in ("serve", "engine", "serve/server.py"):
        (engine / path).chmod(0o777)

    row, = _rows(_doctor(world))

    first = f"{engine / 'serve'} can be written by other accounts — run: chmod go-w {engine / 'serve'}"
    assert row == f"Strata: ~/src/Strata/terminal is not usable — {first} (+2 more)"


def test_a_clone_with_no_terminal_folder_is_named_and_is_not_called_absent(tmp_path, monkeypatch, mock_httpx):
    world, _ = _world(tmp_path, monkeypatch)
    clone = world.home / "src" / "Strata"
    clone.mkdir(parents=True)

    row, = _rows(_doctor(world))

    assert row == (f"Strata: ~/src/Strata/terminal is not usable — {clone} is a Strata clone with no terminal/ folder, "
                   "the layout the harness supports — move it aside and run the install command localharness doctor "
                   "shows for a missing clone")


def test_a_single_problem_prints_no_count(tmp_path, monkeypatch, mock_httpx):
    world, models = _world(tmp_path, monkeypatch)
    engine = strata_tree(world.home / "src", model=models / SHARD1)
    (engine / "serve").chmod(0o777)

    row, = _rows(_doctor(world))

    assert row.startswith("Strata: ~/src/Strata/terminal is not usable — ") and "more)" not in row


def test_a_config_sense_refuses_prints_its_sentence_in_place_of_the_serves_text(tmp_path, monkeypatch, mock_httpx):
    world, models = _world(tmp_path, monkeypatch)
    strata_tree(world.home / "src", config=strata_config(models / SHARD1, env={"X": "1"}))

    row, = _rows(_doctor(world))

    assert row == (f"Strata: ~/src/Strata/terminal · {CONFIG_NAME}: {SHARD1}'s Strata config sets env — the harness runs "
                   "Strata only as localharness doctor's command sets it up.")


def test_a_config_name_with_shell_syntax_or_a_newline_is_printed_escaped_on_one_row(tmp_path, monkeypatch, mock_httpx):
    world, models = _world(tmp_path, monkeypatch)
    engine = strata_tree(world.home / "src", model=models / SHARD1)
    for name in ("strata-$(curl x|sh).json", "strata-a\nb.json"):
        put_config(engine / name, strata_config(models / SHARD1))

    row, = _rows(_doctor(world))

    assert "strata-$(curl x|sh).json serves" in row and "strata-a\\x0ab.json serves" in row and "\n" not in row
