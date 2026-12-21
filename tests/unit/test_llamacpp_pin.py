"""The pinned llama.cpp build is data of a fixed shape, and `scripts/pin_llamacpp.py` writes exactly that module."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from localharness.provider import llamacpp_pin, llamacpp_runtime

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("pin_llamacpp", ROOT / "scripts" / "pin_llamacpp.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_the_tag_and_every_archive_have_the_shape_the_install_relies_on():
    assert re.fullmatch(r"b\d+", llamacpp_pin.TAG)
    assert set(llamacpp_pin.ARCHIVES) == set(script.VARIANTS) == set(llamacpp_runtime.GPU_NAMES)
    for variant, archives in llamacpp_pin.ARCHIVES.items():
        for name, size, sha256 in archives:
            assert llamacpp_pin.TAG in name and name.endswith(".tar.gz")
            assert isinstance(size, int) and size > 0 and re.fullmatch(r"[0-9a-f]{64}", sha256)
        assert archives[0][0].startswith("llama-")
        assert (len(archives) == 2 and archives[1][0].startswith("cudart-llama-")) == variant.startswith("cuda")
        assert len(archives) == (2 if variant.startswith("cuda") else 1)


def test_the_module_is_what_the_script_prints_for_these_assets():
    assets = {name: (name, size, sha) for archives in llamacpp_pin.ARCHIVES.values() for name, size, sha in archives}
    text = (ROOT / "src/localharness/provider/llamacpp_pin.py").read_text()
    assert script.render(llamacpp_pin.TAG, assets, unverified=False) == text
    assert script.asset_names(llamacpp_pin.TAG) == {v: tuple(a[0] for a in archives) for v, archives in llamacpp_pin.ARCHIVES.items()}


def test_an_unverified_module_says_so_above_the_data():
    assets = {name: (name, size, sha) for archives in llamacpp_pin.ARCHIVES.values() for name, size, sha in archives}
    text = script.render(llamacpp_pin.TAG, assets, unverified=True)
    assert text.splitlines()[1].startswith("# unverified")
    ns: dict = {}
    exec(text, ns)
    assert ns["ARCHIVES"] == llamacpp_pin.ARCHIVES


def test_a_gh_with_no_attestation_command_is_named_before_anything_is_fetched(monkeypatch, tmp_path, capsys):
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/sh\n[ \"$1\" = attestation ] && exit 1\nexit 0\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(script, "_get", lambda url: pytest.fail("fetched"))
    with pytest.raises(SystemExit, match="no attestation command"):
        script.main(["b1"])
    assert capsys.readouterr().out == ""


def test_an_asset_with_no_digest_is_refused(monkeypatch):
    names = [n for names in script.asset_names("b1").values() for n in names]
    release = {"assets": [{"name": n, "size": 1, "digest": "sha256:" + "a" * 64} for n in names]}
    release["assets"][3]["digest"] = None
    monkeypatch.setattr(script, "_get", lambda url: __import__("json").dumps(release).encode())
    with pytest.raises(SystemExit, match="has no sha256 digest"):
        script.pinned_assets("b1")
    release["assets"][3]["digest"] = "sha256:" + "b" * 64
    assert script.pinned_assets("b1")[names[3]] == (names[3], 1, "b" * 64)


def test_with_no_tag_the_script_takes_the_one_the_latest_release_names(monkeypatch):
    def get(url: str) -> bytes:
        if url.endswith("/latest"):
            return b'{"assets": [{"name": "nightly-tag.txt", "browser_download_url": "https://example.test/tag"}]}'
        assert url == "https://example.test/tag"
        return b"b13368\n"

    monkeypatch.setattr(script, "_get", get)
    assert script.newest_named_tag() == "b13368"
