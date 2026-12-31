"""The artifact contract's core half: plugins choose whether they have artifacts, never where they live.

Core computes the root (`<state dir>/artifacts/<plugin>/`), mints every id in one shape, and holds every
tag to a row of one table. ArtifactRef is a typed reference, NOT an event.
"""
from __future__ import annotations

import errno
import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

import localharness.core.artifacts as artifacts
from localharness.channels.mobile.protocol import event_schemas
from localharness.core.artifacts import (
    ARTIFACTS_DIR_NAME, EXPORTABLE, MAX_ARTIFACT_BYTES, artifact_root, bytes_match, content_digest, locate,
    mint_artifact_id, read, type_for, write_artifact)
from localharness.core.events import (
    ARTIFACT_ID_RE, EVENT_TYPE_MAP, TYPES, ArtifactRef, BaseEvent, deserialize_event)

PNG = b"\x89PNG\r\n\x1a\n" + bytes(16)
JPEG = b"\xff\xd8\xff" + bytes(16)
WEBP = b"RIFF" + bytes(4) + b"WEBP" + bytes(16)
ROWS = {
    "image/png": ("image", ".png"), "image/jpeg": ("image", ".jpg"), "image/webp": ("image", ".webp"),
    "text/plain": ("file", ".txt"), "text/csv": ("file", ".csv"), "text/markdown": ("file", ".md"),
}

KINDS = ".png, .jpg, .jpeg, .webp, .txt, .csv, and .md"

links = pytest.mark.skipif(os.name == "nt", reason="a symlink needs a privilege Windows withholds")
posix_only = pytest.mark.skipif(os.name != "posix",
                                reason="POSIX mode bits; Windows access control is an ACL")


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


def test_the_words_for_the_kinds_are_the_tables_suffixes():
    assert EXPORTABLE == KINDS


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


def _refusal(*args) -> str:
    with pytest.raises(ValueError) as refused:
        write_artifact(*args)
    return str(refused.value)


@pytest.mark.parametrize("plugin,size,mime,says", [
    ("example", 6, "image/gif", f"artifact type image/gif is not one core knows ({KINDS})"),
    ("example", MAX_ARTIFACT_BYTES + 1, "text/plain", "artifact is larger than 64.0 MB"),
    ("../x", 6, "image/png", "'../x' is not a plugin name"),
    ("", 6, "image/png", "'' is not a plugin name"),
    # the order: the type, the size, the name
    ("../x", MAX_ARTIFACT_BYTES + 1, "image/gif", f"artifact type image/gif is not one core knows ({KINDS})"),
    ("../x", MAX_ARTIFACT_BYTES + 1, "text/plain", "artifact is larger than 64.0 MB"),
])
def test_write_artifact_refuses_and_writes_nothing(tmp_path, plugin, size, mime, says):
    assert _refusal(tmp_path / "artifacts" / "example", plugin, bytes(size), mime) == says
    assert list(tmp_path.rglob("*")) == []


def test_the_cap_is_the_last_size_that_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "MAX_ARTIFACT_BYTES", 8)
    root = artifact_root(tmp_path, "example")
    assert write_artifact(root, "example", bytes(8), "text/plain").size == 8
    assert _refusal(root, "example", bytes(9), "text/plain") == "artifact is larger than 8 B"
    assert len(list(root.iterdir())) == 1


@links
@pytest.mark.parametrize("dangling", [False, True])
@pytest.mark.parametrize("linked", ["example", "artifacts"])
def test_write_artifact_refuses_a_linked_folder_and_writes_nothing(tmp_path, linked, dangling):
    root, elsewhere = artifact_root(tmp_path / "state", "example"), tmp_path / "elsewhere"
    link = root if linked == "example" else root.parent
    if not dangling:
        elsewhere.mkdir()
    link.parent.mkdir(parents=True)
    link.symlink_to(elsewhere, target_is_directory=True)
    before = sorted(tmp_path.rglob("*"))
    assert _refusal(root, "example", PNG, "image/png") == (
        f"{link} is a link, so nothing is written there; replace the link with a folder")
    assert sorted(tmp_path.rglob("*")) == before
    assert not elsewhere.exists() if dangling else list(elsewhere.iterdir()) == []


@links
def test_a_folder_swapped_for_a_link_after_a_store_is_refused_until_it_is_a_folder_again(tmp_path):
    root, elsewhere = artifact_root(tmp_path / "state", "example"), tmp_path / "elsewhere"
    write_artifact(root, "example", PNG, "image/png")
    root.rename(elsewhere)
    root.symlink_to(elsewhere, target_is_directory=True)
    assert "is a link" in _refusal(root, "example", PNG, "image/png")
    assert len(list(elsewhere.iterdir())) == 1
    root.unlink()
    ref = write_artifact(root, "example", PNG, "image/png")
    assert [p.name for p in root.iterdir()] == [f"{ref.id}.png"]


@links
@pytest.mark.parametrize("exists", [True, False])
def test_a_link_at_the_files_own_name_is_not_written_through(tmp_path, monkeypatch, exists):
    monkeypatch.setattr(artifacts, "mint_artifact_id", lambda now=None: "art-20260929-120000-abcdef")
    root, outside = artifact_root(tmp_path, "example"), tmp_path / "outside.png"
    root.mkdir(parents=True)
    if exists:
        outside.write_bytes(b"mine")
    (root / "art-20260929-120000-abcdef.png").symlink_to(outside)
    with pytest.raises(FileExistsError):
        write_artifact(root, "example", PNG, "image/png")
    assert outside.read_bytes() == b"mine" if exists else not outside.exists()


@links
def test_a_link_above_the_artifacts_folder_is_written_through(tmp_path):
    """A person may keep their whole config folder behind a link of their own."""
    (tmp_path / "real").mkdir()
    (tmp_path / "state").symlink_to(tmp_path / "real", target_is_directory=True)
    ref = write_artifact(artifact_root(tmp_path / "state", "example"), "example", PNG, "image/png")
    assert (tmp_path / "real" / "artifacts" / "example" / f"{ref.id}.png").read_bytes() == PNG


@pytest.mark.parametrize("mime,data", [("image/png", PNG), ("text/csv", b"a,b\n"), ("text/plain", b"")])
def test_the_tag_carries_the_size_and_digest_that_read_checks(tmp_path, mime, data):
    root = artifact_root(tmp_path, "example")
    ref = write_artifact(root, "example", data, mime)
    assert (ref.size, ref.digest) == (len(data), content_digest(data))
    assert read(locate({"example": root}, "example", ref.id), ref.digest) == data


def _modes(*paths: Path) -> list[int]:
    return [stat.S_IMODE(path.stat().st_mode) for path in paths]


@posix_only
@pytest.mark.parametrize("already", [None, 0o775])
def test_a_stored_file_is_owner_only_in_owner_only_folders(tmp_path, already):
    root = artifact_root(tmp_path, "example")
    previous = os.umask(0)
    try:
        if already:
            root.mkdir(parents=True)
            root.chmod(already)
            root.parent.chmod(already)
        ref = write_artifact(root, "example", PNG, "image/png")
    finally:
        os.umask(previous)
    assert _modes(root / f"{ref.id}.png", root, root.parent) == [0o600, 0o700, 0o700]


@posix_only
def test_the_file_is_owner_only_from_its_first_byte(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "chmod", lambda *a, **k: None)
    monkeypatch.setattr(os, "fchmod", lambda *a, **k: None)
    previous = os.umask(0)
    try:
        ref = write_artifact(artifact_root(tmp_path, "example"), "example", PNG, "image/png")
    finally:
        os.umask(previous)
    assert _modes(artifact_root(tmp_path, "example") / f"{ref.id}.png") == [0o600]


def test_write_artifact_never_overwrites(tmp_path, monkeypatch):
    """A repeated id (24 random bits within one second) fails loudly rather than replacing a file
    the phone may already hold under an immutable-cache header."""
    monkeypatch.setattr(artifacts, "mint_artifact_id", lambda now=None: "art-20260929-120000-abcdef")
    write_artifact(tmp_path, "example", b"first", "image/png")
    with pytest.raises(FileExistsError):
        write_artifact(tmp_path, "example", b"second", "image/png")
    assert (tmp_path / "art-20260929-120000-abcdef.png").read_bytes() == b"first"


def test_a_write_that_fails_half_way_leaves_no_file(tmp_path, monkeypatch):
    def full_disk(path, mode, **kwargs):
        fh = open(path, mode, **kwargs)
        write = fh.write

        def half(data):
            write(data[:3])
            raise OSError(errno.ENOSPC, "No space left on device")

        fh.write = half
        return fh

    monkeypatch.setattr(artifacts, "open", full_disk, raising=False)
    with pytest.raises(OSError, match="No space left"):
        write_artifact(tmp_path, "example", PNG, "image/png")
    assert not list(tmp_path.iterdir())


def test_artifact_ref_is_not_an_event():
    assert "ArtifactRef" not in EVENT_TYPE_MAP
    assert not issubclass(ArtifactRef, BaseEvent)
    # One event carries it, on two fields.
    schemas = event_schemas()
    assert [name for name, schema in schemas.items() if "ArtifactRef" in json.dumps(schema)] == ["Observation"]
    assert "ArtifactRef" in json.dumps(schemas["Observation"]["properties"]["artifact"])
    assert "ArtifactRef" in json.dumps(schemas["Observation"]["properties"]["delegation_artifacts"])
