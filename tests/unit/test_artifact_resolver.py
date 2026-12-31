"""The read side of the artifact store: every way a stored file can be wrong is one ArtifactRefused."""
from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path

import pytest

import localharness.core.artifacts as artifacts
from localharness.core.artifacts import (
    MAX_ARTIFACT_BYTES, ArtifactRefused, Found, artifact_root, check_entry, content_digest, core_roots,
    linked_folder, locate, read, read_bounded, stem_candidates)

PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)
AID = "art-20261231-120000-1a2b3c"
NOT_THERE = "it is not there"
LINKED = "its folder is a link"
UNREADABLE = "it could not be read"
KIND = "it is not an allowed kind"
TOO_LARGE = "it is larger than 64.0 MB"
CLAIMS = "it is not the type it claims"
COPY = "it does not match the exported copy"

links = pytest.mark.skipif(os.name == "nt", reason="a symlink needs a privilege Windows withholds")


@pytest.fixture
def roots(tmp_path):
    return core_roots(tmp_path / "state")


def _put(roots, name: str = f"{AID}.csv", data: bytes = b"a,b\n") -> Path:
    root = roots["core"]
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_bytes(data)
    return root / name


def _why(call, *args) -> str:
    with pytest.raises(ArtifactRefused) as refused:
        call(*args)
    assert str(refused.value) == refused.value.why
    return refused.value.why


def test_core_roots_is_cores_own_folder(tmp_path):
    assert core_roots(tmp_path) == {"core": artifact_root(tmp_path, "core")}


@pytest.mark.parametrize("name,data,mime,kind", [
    (f"{AID}.png", PNG, "image/png", "image"), (f"{AID}.jpeg", b"\xff\xd8\xff" + bytes(8), "image/jpeg", "image"),
    (f"{AID}.CSV", b"a,b\n", "text/csv", "file"), (f"{AID}.md", b"", "text/markdown", "file"),
])
def test_a_stored_file_is_found_with_its_row_and_size(roots, name, data, mime, kind):
    path = _put(roots, name, data)
    assert locate(roots, "core", AID) == Found(path, mime, kind, len(data))


@pytest.mark.parametrize("plugin,artifact_id", [
    ("image", AID), ("core", "art-1"), ("core", f"{AID}.csv"), ("core", "../x"),
    ("core", "art-20261231-120000-ffffff"),
])
def test_an_unknown_plugin_id_or_file_is_not_there(roots, plugin, artifact_id):
    _put(roots)
    assert _why(locate, roots, plugin, artifact_id) == NOT_THERE


def test_an_id_of_the_wrong_shape_touches_no_disk(roots, monkeypatch):
    monkeypatch.setattr(artifacts, "stem_candidates", lambda root: pytest.fail("listed a folder"))
    assert _why(locate, roots, "core", "*") == NOT_THERE


def test_a_missing_root_is_not_there(roots):
    assert _why(locate, roots, "core", AID) == NOT_THERE


def test_two_entries_for_one_stem_are_not_there(roots):
    _put(roots)
    _put(roots, f"{AID}.txt")
    assert _why(locate, roots, "core", AID) == NOT_THERE


def test_a_folder_with_the_ids_name_is_not_there(roots):
    (roots["core"] / f"{AID}.png").mkdir(parents=True)
    assert _why(locate, roots, "core", AID) == NOT_THERE


@links
@pytest.mark.parametrize("target", ["real.csv", "gone.csv"])
def test_a_link_is_not_there(roots, tmp_path, target):
    (tmp_path / "real.csv").write_bytes(b"a,b\n")
    roots["core"].mkdir(parents=True)
    (roots["core"] / f"{AID}.csv").symlink_to(tmp_path / target)
    assert _why(locate, roots, "core", AID) == NOT_THERE


@links
@pytest.mark.parametrize("linked", ["core", "artifacts"])
def test_a_linked_root_or_artifacts_folder_is_refused(tmp_path, linked):
    """A clone can ship either as a link, and a real folder under a linked one is still outside."""
    state, elsewhere = tmp_path / "state", tmp_path / "elsewhere"
    root = artifact_root(state, "core")
    link = root if linked == "core" else root.parent
    real = elsewhere if linked == "core" else elsewhere / "core"
    real.mkdir(parents=True)
    (real / f"{AID}.csv").write_bytes(b"a,b\n")
    link.parent.mkdir(parents=True)
    link.symlink_to(elsewhere, target_is_directory=True)
    assert linked_folder(root) == link
    assert _why(stem_candidates, root) == LINKED
    assert _why(locate, {"core": root}, "core", AID) == LINKED


def test_a_plain_folder_is_not_linked(roots):
    _put(roots)
    assert linked_folder(roots["core"]) is None


def test_a_kind_off_the_list_is_refused(roots):
    _put(roots, f"{AID}.gif", b"GIF89a")
    assert _why(locate, roots, "core", AID) == KIND


def test_a_picture_that_is_not_one_is_refused(roots):
    _put(roots, f"{AID}.png", b"hello, this is text")
    assert _why(locate, roots, "core", AID) == CLAIMS


def test_a_picture_rewritten_after_it_was_located_is_refused(roots):
    path = _put(roots, f"{AID}.png", PNG)
    found = locate(roots, "core", AID)
    path.write_bytes(b"text")
    assert _why(read, found) == CLAIMS


def test_a_file_over_the_cap_is_refused_from_its_size(roots):
    with _put(roots, f"{AID}.txt", b"").open("r+b") as fh:
        fh.truncate(MAX_ARTIFACT_BYTES + 1)
    assert _why(locate, roots, "core", AID) == TOO_LARGE


def test_a_file_that_grew_after_it_was_located_is_refused_at_the_read(roots):
    path = _put(roots, f"{AID}.txt", b"small")
    found = locate(roots, "core", AID)
    with path.open("r+b") as fh:
        fh.truncate(MAX_ARTIFACT_BYTES + 5)
    assert _why(read, found, content_digest(b"small")) == TOO_LARGE
    assert len(read_bounded(os.open(path, os.O_RDONLY))) == MAX_ARTIFACT_BYTES + 1


def test_a_listing_that_fails_could_not_be_read(roots, monkeypatch):
    def denied(self):
        raise PermissionError(errno.EACCES, "denied")

    _put(roots)
    monkeypatch.setattr(Path, "iterdir", denied)
    assert _why(locate, roots, "core", AID) == UNREADABLE


def test_an_open_that_fails_could_not_be_read(roots, monkeypatch):
    def denied(path, **kwargs):
        raise PermissionError(errno.EACCES, "denied")

    _put(roots, f"{AID}.png", PNG)
    found = locate(roots, "core", AID)
    monkeypatch.setattr(artifacts, "open_regular", denied)
    assert _why(locate, roots, "core", AID) == UNREADABLE
    assert _why(read, found) == UNREADABLE


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
def test_a_link_swapped_in_after_the_listing_is_not_followed(roots, tmp_path):
    path = _put(roots)
    found = locate(roots, "core", AID)
    (tmp_path / "outside.csv").write_bytes(b"a,b\n")
    path.unlink()
    path.symlink_to(tmp_path / "outside.csv")
    assert _why(read, found, content_digest(b"a,b\n")) == UNREADABLE


def test_a_file_gone_after_it_was_located_is_not_there(roots):
    path = _put(roots)
    found = locate(roots, "core", AID)
    path.unlink()
    assert _why(read, found, content_digest(b"a,b\n")) == NOT_THERE


@pytest.mark.parametrize("name,data", [(f"{AID}.png", PNG), (f"{AID}.csv", b"a,b\n")])
def test_a_matching_digest_gives_the_exact_bytes_and_a_wrong_one_none(roots, name, data):
    _put(roots, name, data)
    found = locate(roots, "core", AID)
    assert content_digest(data) == hashlib.sha256(data).hexdigest()
    assert read(found, content_digest(data)) == data
    assert _why(read, found, content_digest(data + b"x")) == COPY


def test_a_picture_is_served_without_a_digest(roots):
    _put(roots, f"{AID}.png", PNG)
    assert read(locate(roots, "core", AID)) == PNG


@pytest.mark.parametrize("digest", [None, ""])
def test_a_text_kind_without_a_digest_is_refused(roots, digest):
    _put(roots)
    assert _why(read, locate(roots, "core", AID), digest) == COPY


def test_check_entry_needs_no_root(tmp_path):
    one, two = tmp_path / f"{AID}.csv", tmp_path / f"{AID}.txt"
    one.write_bytes(b"a,b\n")
    two.write_bytes(b"")
    assert check_entry([one]) == Found(one, "text/csv", "file", 4)
    assert _why(check_entry, []) == NOT_THERE
    assert _why(check_entry, [one, two]) == NOT_THERE
    assert _why(check_entry, [tmp_path / "gone.csv"]) == NOT_THERE


def test_a_relative_state_folder_gives_an_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    roots = core_roots(Path("state"))
    path = _put(roots)
    assert locate(roots, "core", AID).path == tmp_path / path


@links
def test_a_link_above_the_artifacts_folder_stays_in_the_path(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    roots = core_roots(tmp_path / "link" / "state")
    path = _put(roots)
    assert locate(roots, "core", AID).path == path
