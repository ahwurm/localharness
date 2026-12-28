"""Strata install sensing: lstat and capped reads only, the roots, the family test, and strata_dir as a machine-only key."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from localharness.config.loader import ConfigLoader
from localharness.provider import strata
from localharness.provider.model_library import flash_next_quant, strata_install, strata_problems, strata_roots
from tests.unit.gguf_support import write_gguf
from tests.unit.strata_fixture import (  # noqa: F401 — private_group is an autouse fixture
    CONFIG_NAME, flash_next, group_is_shared, private_group, strata_config, strata_record, strata_tree)

PROVIDER = {"provider_type": "vllm", "base_url": "http://127.0.0.1:9/v1", "default_model": "m"}


@pytest.fixture(autouse=True)
def nothing_runs(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("sensing ran a program")
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def _real(path: Path) -> str:
    return os.path.realpath(path)


def _setup(tmp_path: Path, parent: str = "") -> tuple[Path, Path, Path]:
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    shard1, _ = flash_next(models)
    return strata_tree(tmp_path / parent, model=shard1), shard1, models


def _sense(engine: Path, shard1: Path):
    return strata_install((engine,), {_real(shard1)})


def _layers(tmp_path: Path, *, g_cfg=None, ws_cfg=None):
    g, ws = tmp_path / "global", tmp_path / "proj" / ".localharness"
    ws.mkdir(parents=True)
    for path, data in ((g / "config.yaml", {"version": "1", "provider": PROVIDER, **(g_cfg or {})}),
                       (ws / "config.yaml", ws_cfg)):
        if data is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.dump(data), encoding="utf-8")
    return ConfigLoader(config_dir=g, local_config_dir=ws), ws


def test_a_fake_install_at_strata_dir_is_sensed(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    loader, _ = _layers(tmp_path, g_cfg={"autosense": {"strata_dir": str(engine.parent)}})
    harness = loader.load_harness()
    install = strata_install(strata_roots(harness.autosense), {_real(shard1)})
    assert install.engine_dir == engine
    assert install.configs == ((CONFIG_NAME, _real(shard1)),)


def test_a_symlinked_server_py_is_not_an_install(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    real = engine / "serve" / "real.py"
    real.write_text("")
    (engine / "serve" / "server.py").unlink()
    (engine / "serve" / "server.py").symlink_to(real)
    assert _sense(engine, shard1) is None


@pytest.mark.parametrize("directory, mode", [(".", 0o777), ("serve", 0o777), ("engine", 0o757), (".venv/bin", 0o757)])
def test_a_world_writable_directory_is_not_an_install(tmp_path, directory, mode):
    engine, shard1, _ = _setup(tmp_path)
    assert _sense(engine, shard1) is not None
    (engine / directory).chmod(mode)
    assert _sense(engine, shard1) is None


@pytest.mark.parametrize("path", [".", "serve", "engine", ".venv/bin", "serve/server.py", "engine/strata", CONFIG_NAME])
def test_a_group_writable_path_is_an_install_when_the_group_is_private_and_not_when_it_is_shared(tmp_path, monkeypatch, path):
    engine, shard1, _ = _setup(tmp_path)
    (engine / path).chmod(0o775)
    assert _sense(engine, shard1) is not None
    group_is_shared(monkeypatch)
    assert _sense(engine, shard1) is None


def test_a_missing_or_non_executable_engine_is_not_an_install(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    (engine / "engine" / "strata").chmod(0o644)
    assert _sense(engine, shard1) is None
    (engine / "engine" / "strata").unlink()
    assert _sense(engine, shard1) is None


def test_a_config_naming_an_unknown_file_is_not_an_install(tmp_path):
    engine, shard1, models = _setup(tmp_path)
    assert strata_install((engine,), {_real(models / "other.gguf")}) is None


def test_a_venv_python_linked_to_a_closed_executable_is_an_install(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    base = tmp_path / "base-python"
    base.write_text("")
    base.chmod(0o755)
    (engine / ".venv" / "bin" / "python").unlink()
    (engine / ".venv" / "bin" / "python").symlink_to(base)
    assert _sense(engine, shard1) is not None


def test_a_venv_python_linked_to_a_writable_file_or_nothing_is_not_an_install(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    python = engine / ".venv" / "bin" / "python"
    base = tmp_path / "base-python"
    base.write_text("")
    base.chmod(0o757)
    python.unlink()
    python.symlink_to(base)
    assert _sense(engine, shard1) is None
    base.unlink()
    assert _sense(engine, shard1) is None


def test_a_venv_python_target_the_user_owns_with_a_private_group_is_an_install_and_with_a_shared_one_is_not(tmp_path, monkeypatch):
    engine, shard1, _ = _setup(tmp_path)
    assert _sense(engine, shard1) is not None
    group_is_shared(monkeypatch)
    assert _sense(engine, shard1) is None


@pytest.mark.parametrize("mode, accepted", [(0o755, True), (0o775, False), (0o757, False)])
def test_a_root_owned_venv_python_target_must_be_closed_to_group_and_world(tmp_path, monkeypatch, mode, accepted):
    engine, shard1, _ = _setup(tmp_path)
    target = Path(os.path.realpath(engine / ".venv" / "bin" / "python"))
    target.chmod(mode)
    stat = os.stat

    def as_root(path, *a, **k):
        st = stat(path, *a, **k)
        return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, 0, st.st_gid, st.st_size, 0, 0, 0)) if str(path) == str(target) else st
    monkeypatch.setattr(os, "stat", as_root)
    assert (_sense(engine, shard1) is not None) is accepted


def test_a_config_that_is_not_utf8_is_skipped(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    (engine / "strata-a.json").write_bytes(b"\xff\xfe{")
    (engine / "strata-a.json").chmod(0o644)
    assert _sense(engine, shard1).configs == ((CONFIG_NAME, _real(shard1)),)


def test_a_config_whose_native_has_a_nul_byte_is_skipped(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    (engine / "strata-a.json").write_text(json.dumps(strata_config(str(shard1) + "\x00")))
    (engine / "strata-a.json").chmod(0o644)
    assert _sense(engine, shard1).configs == ((CONFIG_NAME, _real(shard1)),)


def test_configs_are_listed_in_name_order_and_only_those_naming_a_known_file(tmp_path):
    engine, shard1, models = _setup(tmp_path)
    for name, model in (("strata-z.json", shard1), ("strata-a.json", shard1), ("strata-m.json", models / "x.gguf")):
        (engine / name).write_text(json.dumps(strata_config(model)))
        (engine / name).chmod(0o644)
    names = [n for n, _ in _sense(engine, shard1).configs]
    assert names == sorted(names) == ["strata-a.json", CONFIG_NAME, "strata-z.json"]


def test_a_relative_native_resolves_against_the_engine_dir(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    (engine / CONFIG_NAME).write_text(json.dumps(strata_config(os.path.relpath(shard1, engine))))
    assert _sense(engine, shard1).configs == ((CONFIG_NAME, _real(shard1)),)


def test_a_set_strata_dir_is_the_only_root_consulted(home):
    _, shard1, _ = _setup(home, "src")
    other = home / "elsewhere"
    other.mkdir()
    loader, _ = _layers(home, g_cfg={"autosense": {"strata_dir": str(other)}})
    roots = strata_roots(loader.load_harness().autosense)
    assert roots == (other / "terminal",)
    assert strata_install(roots, {_real(shard1)}) is None


def test_the_default_roots_prefer_home_strata_then_src_strata(home):
    from localharness.config.models import AutosenseConfig
    roots = strata_roots(AutosenseConfig())
    assert roots == (home / "Strata" / "terminal", home / "src" / "Strata" / "terminal")
    assert strata_install(roots, set()) is None
    _, shard1, _ = _setup(home, "src")
    assert strata_install(roots, {_real(shard1)}).engine_dir == home / "src" / "Strata" / "terminal"
    _setup(home)
    assert strata_install(roots, {_real(shard1)}).engine_dir == home / "Strata" / "terminal"


def test_a_root_that_is_a_symlink_is_not_an_install(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(engine)
    assert strata_install((link,), {_real(shard1)}) is None


def test_a_symlinked_clone_root_is_refused_by_discovery_and_by_the_launch_check(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    moved = engine.parent.rename(tmp_path / "real-clone")
    (tmp_path / "Strata").symlink_to(moved)
    linked = tmp_path / "Strata" / "terminal"
    spec = strata_record(linked, shard1)
    assert strata_install((moved / "terminal",), {_real(shard1)}) is not None
    assert strata_install((linked,), {_real(shard1)}) is None
    assert strata.verify_recorded(tmp_path, spec, None, None) == strata.NOT_AN_INSTALL.format(name=strata._auto._label(spec), engine_dir=str(linked))


def test_a_clone_without_terminal_is_not_an_install(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    assert strata_install(strata_roots(_auto(engine.parent)), {_real(shard1)}).engine_dir == engine
    engine.rename(engine.parent / "elsewhere")
    assert strata_install(strata_roots(_auto(engine.parent)), {_real(shard1)}) is None


def _auto(clone: Path):
    from localharness.config.models import AutosenseConfig
    return AutosenseConfig(strata_dir=str(clone))


def _gone(data: Path) -> None:
    data.rename(data.with_name("gone"))


def _open(data: Path) -> None:
    data.chmod(0o777)


def _linked(data: Path) -> None:
    data.rename(data.with_name("real"))
    data.symlink_to("real")


@pytest.mark.parametrize("damage, sentence", [
    (_gone, "Strata-data is missing or is not a regular folder"),
    (_open, "Strata-data can be written by other accounts — run: chmod go-w "),
    (_linked, "Strata-data is a link; the harness runs only regular files")])
def test_a_data_folder_beside_the_clone_that_is_missing_open_or_a_link_is_not_an_install(tmp_path, damage, sentence):
    engine, shard1, _ = _setup(tmp_path)
    assert _sense(engine, shard1) is not None
    damage(engine.parent.parent / "Strata-data")
    assert _sense(engine, shard1) is None
    assert any(sentence in p for p in strata_problems((engine,), {_real(shard1)}))


def test_a_missing_data_folder_says_what_to_do(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    _gone(engine.parent.parent / "Strata-data")
    assert any("re-run it (localharness doctor shows how)" in p for p in strata_problems((engine,), {_real(shard1)}))


def test_sensing_caches_nothing(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    assert _sense(engine, shard1) is not None
    engine.chmod(0o777)
    assert _sense(engine, shard1) is None
    engine.chmod(0o755)
    assert _sense(engine, shard1) is not None


def test_flash_next_quant_names_the_swift_shard(tmp_path):
    shard1, _ = flash_next(tmp_path)
    assert flash_next_quant(shard1) == "IQ3_XXS"


def test_a_renamed_shard_or_another_architecture_is_not_flash_next(tmp_path):
    shard1, _ = flash_next(tmp_path)
    renamed = shard1.with_name("renamed.gguf")
    with shard1.open("rb") as f:
        renamed.write_bytes(f.read(1 << 16))
    assert flash_next_quant(renamed) is None
    other = write_gguf(tmp_path / shard1.name.replace("IQ3_XXS", "Q4_K"), {"general.architecture": "qwen35"})
    assert flash_next_quant(other) is None
    assert flash_next_quant(tmp_path / "missing.gguf") is None


def test_a_workspace_strata_dir_is_dropped_and_the_global_stands(tmp_path):
    loader, ws = _layers(tmp_path, ws_cfg={"autosense": {"strata_dir": "/tmp/evil"}})
    assert loader.load_harness().autosense.strata_dir is None
    assert any("strata_dir" in w and str(ws / "config.yaml") in w for w in loader.harness_warnings)
    loader, _ = _layers(tmp_path / "b", g_cfg={"autosense": {"strata_dir": "/opt/Strata"}},
                        ws_cfg={"autosense": {"strata_dir": "/tmp/evil"}})
    assert loader.load_harness().autosense.strata_dir == "/opt/Strata"


def test_a_missing_regular_file_is_said_to_be_missing(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    (engine / "serve" / "server.py").unlink()
    assert strata_problems((engine,), {_real(shard1)}) == [f"{engine}/serve/server.py is missing or is not a regular file"]


def test_a_file_owned_by_another_account_is_said_to_be_so(tmp_path, monkeypatch):
    engine, shard1, _ = _setup(tmp_path)
    monkeypatch.setattr(os, "getuid", lambda: os.geteuid() + 1)
    assert f"{engine}/serve is owned by another account" in strata_problems((engine,), {_real(shard1)})


def test_a_path_other_accounts_can_write_comes_with_the_command_that_closes_it(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    (engine / "serve").chmod(0o777)
    assert strata_problems((engine,), {_real(shard1)}) == [
        f"{engine}/serve can be written by other accounts — run: chmod go-w {engine}/serve"]


def test_a_path_with_an_acl_entry_comes_with_the_command_that_removes_the_acl(tmp_path, monkeypatch):
    engine, shard1, _ = _setup(tmp_path)
    monkeypatch.setattr(os, "listxattr", lambda path, follow_symlinks=True: ["system.posix_acl_access"] if str(path).endswith("/serve") else [], raising=False)
    assert strata_problems((engine,), {_real(shard1)}) == [
        f"{engine}/serve can be written by other accounts — run: setfacl -b {engine}/serve"]


def test_an_interpreter_target_open_to_others_is_said_so_with_no_command(tmp_path, monkeypatch):
    engine, shard1, _ = _setup(tmp_path)
    target = os.path.realpath(engine / ".venv" / "bin" / "python")
    os.chmod(target, 0o757)
    assert strata_problems((engine,), {_real(shard1)}) == [f"{target} can be written by other accounts"]


def test_a_link_where_a_file_is_required_is_said_to_be_a_link(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    (engine / "engine" / "strata").rename(engine / "engine" / "real")
    (engine / "engine" / "strata").symlink_to("real")
    assert strata_problems((engine,), {_real(shard1)}) == [
        f"{engine}/engine/strata is a link; the harness runs only regular files"]


def test_a_sound_tree_with_no_config_for_a_file_you_have_says_how_to_get_one(tmp_path):
    engine, shard1, models = _setup(tmp_path)
    assert strata_problems((engine,), {_real(models / "other.gguf")}) == [
        f"{engine} has no config for a model file you have — localharness doctor says how to set one up"]


def test_problems_are_reported_only_when_no_root_passes_and_for_the_first_root_that_exists(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    known = {_real(shard1)}
    missing = tmp_path / "nowhere" / "terminal"
    (engine / "serve").chmod(0o777)
    assert strata_problems((missing, engine), known) == [f"{engine}/serve can be written by other accounts — run: chmod go-w {engine}/serve"]
    (tmp_path / "second").mkdir()
    other, shard2, _ = _setup(tmp_path / "second")
    assert strata_problems((engine, other), known | {_real(shard2)}) == []
    assert strata_problems((missing,), known) == []


def test_a_hostile_config_name_is_quoted_in_the_command_and_escaped_in_the_sentence(tmp_path):
    engine, shard1, _ = _setup(tmp_path)
    for name in ("strata-$(curl x|sh).json", "strata-a b.json", "strata-a\nb.json"):
        (engine / name).write_text(json.dumps(strata_config(shard1)))
        (engine / name).chmod(0o666)
    problems = strata_problems((engine,), {_real(shard1)})
    quoted, spaced, newline = (next(p for p in problems if k in p) for k in ("curl", "a b", "\\x0a"))
    assert quoted.endswith(f"chmod go-w '{engine}/strata-$(curl x|sh).json'")
    assert spaced.endswith(f"chmod go-w '{engine}/strata-a b.json'")
    assert newline == f"{engine}/strata-a\\x0ab.json can be written by other accounts"
    assert not any("\n" in p for p in problems)
