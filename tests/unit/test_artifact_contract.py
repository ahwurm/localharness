"""The artifact contract's core half: plugins choose whether they have artifacts, never where they live.

Core computes the root (`<state dir>/artifacts/<plugin>/`), mints every id in one shape, and holds every
tag to a row of one table. ArtifactRef is a typed reference, NOT an event.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

import localharness.core.artifacts as artifacts
from localharness.channels.mobile.protocol import event_schemas
from localharness.core.artifacts import (
    ARTIFACTS_DIR_NAME, artifact_root, bytes_match, mint_artifact_id, type_for, write_artifact)
from localharness.core.events import (
    ARTIFACT_ID_RE, EVENT_TYPE_MAP, TYPES, ArtifactRef, BaseEvent, deserialize_event)

PNG = b"\x89PNG\r\n\x1a\n" + bytes(16)
JPEG = b"\xff\xd8\xff" + bytes(16)
WEBP = b"RIFF" + bytes(4) + b"WEBP" + bytes(16)
ROWS = {
    "image/png": ("image", ".png"), "image/jpeg": ("image", ".jpg"), "image/webp": ("image", ".webp"),
    "text/plain": ("file", ".txt"), "text/csv": ("file", ".csv"), "text/markdown": ("file", ".md"),
}


def _ref(**overrides) -> ArtifactRef:
    fields = {"plugin": "example", "kind": "image", "id": mint_artifact_id(), "mime": "image/png"}
    return ArtifactRef(**{**fields, **overrides})


def test_ref_constructs_and_is_frozen():
    ref = _ref()
    assert (ref.plugin, ref.kind, ref.mime) == ("example", "image", "image/png")
    with pytest.raises(ValidationError):
        ref.id = mint_artifact_id()


@pytest.mark.parametrize("bad", [
    "../x", "art-1", "art-20260929-120000-ABCDEF", "{minted}.png", "{minted}\n", "*",
    "art-20260929-120000-abcdef/../x", "art-٢٠٢٦٠٩٢٩-120000-abcdef",
])
def test_ref_refuses_an_id_core_did_not_mint(bad):
    """Last case: Arabic-Indic digits, which an unflagged Python `\\d` accepts."""
    with pytest.raises(ValidationError, match="core-minted"):
        _ref(id=bad.replace("{minted}", mint_artifact_id()))


@pytest.mark.parametrize("field,value", [
    ("kind", "audio"), ("mime", "image/gif"), ("mime", "text/html"),
    ("plugin", "../x"), ("plugin", "Example"), ("plugin", ""), ("plugin", 'x"><img'),
])
def test_ref_refuses_off_contract_fields(field, value):
    """`plugin` reaches the phone's artifact URL just like `id`, so it is held to the plugin-name rule."""
    with pytest.raises(ValidationError):
        _ref(**{field: value})


def test_the_table_of_kinds_is_these_rows_and_no_other():
    assert TYPES == ROWS


@pytest.mark.parametrize("mime", ROWS)
def test_a_tag_of_each_row_validates(mime):
    ref = _ref(mime=mime, kind=ROWS[mime][0])
    assert (ref.size, ref.digest) == (None, None)


@pytest.mark.parametrize("mime,kind", [
    ("image/png", "file"), ("text/csv", "image"), ("image/gif", "image"), ("text/html", "file"),
])
def test_a_tag_is_held_to_its_row(mime, kind):
    with pytest.raises(ValidationError):
        _ref(mime=mime, kind=kind)


@pytest.mark.parametrize("given,row", [
    *((suffix, (mime, kind, suffix)) for mime, (kind, suffix) in ROWS.items()),
    (".CSV", ("text/csv", "file", ".csv")), (".Png", ("image/png", "image", ".png")),
    (".jpeg", ("image/jpeg", "image", ".jpg")), (".JPEG", ("image/jpeg", "image", ".jpg")),
    (".gif", None), (".docx", None), (".json", None), ("", None),
])
def test_a_suffix_maps_to_its_row_or_to_nothing(given, row):
    assert type_for(given) == row


@pytest.mark.parametrize("mime,data", [("image/png", PNG), ("image/jpeg", JPEG), ("image/webp", WEBP)])
def test_a_pictures_bytes_must_be_its_type(mime, data):
    assert bytes_match(mime, data)
    for wrong in (b"", b"GIF89a", b"text", *(d for d in (PNG, JPEG, WEBP) if d != data)):
        assert not bytes_match(mime, wrong)


@pytest.mark.parametrize("mime", ["text/plain", "text/csv", "text/markdown"])
def test_a_text_kinds_bytes_are_whatever_the_file_holds(mime):
    assert all(bytes_match(mime, data) for data in (b"", b"a,b\n", PNG, bytes(8)))


def test_a_logged_line_with_neither_size_nor_digest_loads():
    line = json.dumps({
        "event_type": "Observation", "agent_id": "a", "session_id": "s", "observation_type": "tool_result",
        "output": "saved", "action_id": "c1",
        "artifact": {"plugin": "example", "kind": "image", "id": mint_artifact_id(), "mime": "image/png"},
    })
    event = deserialize_event(line)
    assert (event.artifact.size, event.artifact.digest) == (None, None)
    assert event.delegation_artifacts == ()


def test_write_artifact_takes_a_text_kind_from_its_row(tmp_path):
    ref = write_artifact(tmp_path, "example", b"a,b\n", "text/csv")
    assert (ref.kind, ref.mime) == ("file", "text/csv")
    assert (tmp_path / f"{ref.id}.csv").read_bytes() == b"a,b\n"


def test_minted_ids_fit_the_one_shape():
    assert all(ARTIFACT_ID_RE.fullmatch(mint_artifact_id()) for _ in range(1000))
    assert mint_artifact_id() != mint_artifact_id()
    got = mint_artifact_id(datetime(2026, 9, 29, 12, 0, 5, tzinfo=timezone.utc))
    assert got.startswith("art-20260929-120005-") and ARTIFACT_ID_RE.fullmatch(got)


def test_artifact_root_is_core_computed():
    assert ARTIFACTS_DIR_NAME == "artifacts"
    assert artifact_root(Path("/s"), "example") == Path("/s/artifacts/example")
    for bad in ("../etc", "a/b", ""):
        with pytest.raises(ValueError):
            artifact_root(Path("/s"), bad)


@pytest.mark.parametrize("mime,suffix", [("image/png", ".png"), ("image/jpeg", ".jpg"), ("image/webp", ".webp")])
def test_write_artifact_writes_exactly_one_named_file(tmp_path, mime, suffix):
    root = tmp_path / "state" / "artifacts" / "example"
    assert not root.exists()
    ref = write_artifact(root, "example", PNG, mime)
    assert [p.name for p in root.iterdir()] == [f"{ref.id}{suffix}"]
    assert (root / f"{ref.id}{suffix}").read_bytes() == PNG
    assert (ref.plugin, ref.kind, ref.mime) == ("example", "image", mime)


@pytest.mark.parametrize("plugin,mime,match", [
    ("example", "image/gif", "image/png"),  # the error names the allowlist
    ("../x", "image/png", "plugin name"),
])
def test_write_artifact_refuses_and_writes_nothing(tmp_path, plugin, mime, match):
    root = tmp_path / "artifacts" / "example"
    with pytest.raises(ValueError, match=match):
        write_artifact(root, plugin, b"GIF89a", mime)
    assert list(tmp_path.rglob("*")) == []


def test_write_artifact_never_overwrites(tmp_path, monkeypatch):
    """A repeated id (24 random bits within one second) fails loudly rather than replacing a file
    the phone may already hold under an immutable-cache header."""
    monkeypatch.setattr(artifacts, "mint_artifact_id", lambda now=None: "art-20260929-120000-abcdef")
    write_artifact(tmp_path, "example", b"first", "image/png")
    with pytest.raises(FileExistsError):
        write_artifact(tmp_path, "example", b"second", "image/png")
    assert (tmp_path / "art-20260929-120000-abcdef.png").read_bytes() == b"first"


def test_artifact_ref_is_not_an_event():
    assert "ArtifactRef" not in EVENT_TYPE_MAP
    assert not issubclass(ArtifactRef, BaseEvent)
    # One event carries it, on two fields.
    schemas = event_schemas()
    assert [name for name, schema in schemas.items() if "ArtifactRef" in json.dumps(schema)] == ["Observation"]
    assert "ArtifactRef" in json.dumps(schemas["Observation"]["properties"]["artifact"])
    assert "ArtifactRef" in json.dumps(schemas["Observation"]["properties"]["delegation_artifacts"])
