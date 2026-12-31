"""The generic artifact route `/api/artifacts/{plugin}/{id}` (PAPI-10's route half, criterion 5),
driven over the real ASGI wire: real routes, real auth, real files on disk.

Posture, the same the image-only route on the image branch had, now for any plugin: authenticated
like every GET; served only for a plugin whose root core computed and handed this session — any
other name 404s before any listing; only a core-minted id; only checked bytes (kind, size cap, a
picture's first bytes, the digest); a symlink is never served, so nothing leaves the root; an id
names one immutable file, so it is cached as immutable.
"""
from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path

import httpx
import pytest

from localharness.channels.mobile import auth
from localharness.channels.mobile import server as server_mod
from localharness.channels.mobile.protocol import PROTOCOL_VERSION
from localharness.core import artifacts
from localharness.core.artifacts import (
    MAX_ARTIFACT_BYTES,
    artifact_root,
    content_digest,
    core_roots,
    mint_artifact_id,
    write_artifact,
)
from tests.unit.channels.test_mobile_server import BEARER, JSON, TOKEN, _stack

pytestmark = pytest.mark.asyncio

PNG = (server_mod.PACKAGED_UI_DIR / "icon-192.png").read_bytes()  # a real PNG the server ships
GIF = (b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00"
       b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;")  # a 1x1 GIF: off the allowlist
IMMUTABLE = "private, max-age=31536000, immutable"
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"
WEBP = b"RIFF\x04\x00\x00\x00WEBP"
CSV = b"name,count\nparser,2\n"


async def test_the_status_map_has_a_row_for_each_reason_the_resolver_raises_and_no_other():
    """A reason with no row is a KeyError in the route."""
    tree = ast.parse(Path(artifacts.__file__).read_text(encoding="utf-8"))
    raised = {getattr(artifacts, call.args[0].id) for call in ast.walk(tree)
              if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "ArtifactRefused"}
    assert set(server_mod.ARTIFACT_STATUS) == raised


async def _served(tmp_path):
    """A session with the example plugin ON: its root is the one core computes for it."""
    root = artifact_root(tmp_path / "state", "example")
    _, channel, _, client = await _stack(tmp_path, artifact_roots={"example": root})
    return root, channel, client


async def test_an_unauthenticated_get_is_refused_like_every_get(tmp_path):
    root, _, client = await _served(tmp_path)
    ref = write_artifact(root, "example", PNG, "image/png")
    url = f"/api/artifacts/example/{ref.id}"
    refused = await client.get(url)
    assert refused.status_code == 401
    assert refused.json() == (await client.get("/api/health")).json()  # the refusal every GET gives
    assert (await client.get(url, headers={"Authorization": "Bearer not-the-token"})).status_code == 401
    # the enrolment cookie, derived from the token: how a same-origin <img> loads
    client.cookies.set(auth.AUTH_COOKIE, auth.get_cookie_value(TOKEN))
    got = await client.get(url)
    assert got.status_code == 200 and got.content == PNG


async def test_a_valid_id_is_served_with_its_type_and_the_immutable_cache_header(tmp_path):
    root, _, client = await _served(tmp_path)
    ref = write_artifact(root, "example", PNG, "image/png")
    got = await client.get(f"/api/artifacts/example/{ref.id}", headers=BEARER)
    assert got.status_code == 200
    assert got.headers["content-type"] == "image/png"
    assert got.headers["cache-control"] == IMMUTABLE
    assert got.headers["x-content-type-options"] == "nosniff"
    assert got.content == PNG


async def test_an_image_plugin_png_is_served_from_the_generic_route(tmp_path):
    """The image plugin needs no route of its own: its PNG rides the generic one."""
    root = artifact_root(tmp_path / "state", "image")
    ref = write_artifact(root, "image", PNG, "image/png")
    _, _, _, client = await _stack(tmp_path, artifact_roots={"image": root})
    r = await client.get(f"/api/artifacts/image/{ref.id}", headers=BEARER)
    assert r.status_code == 200 and r.content == PNG
    assert r.headers["content-type"] == "image/png"
    assert r.headers["cache-control"] == IMMUTABLE == server_mod.ARTIFACT_CACHE_CONTROL


async def test_a_plugin_that_is_not_on_is_refused_before_any_listing(tmp_path, monkeypatch):
    root, _, client = await _served(tmp_path)
    ref = write_artifact(root, "example", PNG, "image/png")
    _put(artifact_root(tmp_path / "state", "image"), f"{ref.id}.png")

    def touched(*_a, **_k):
        raise AssertionError("the route listed a folder for a plugin that is not on")

    monkeypatch.setattr("localharness.core.artifacts.stem_candidates", touched)
    monkeypatch.setattr(auth, "confine", touched)
    for plugin in ("image", "Example"):
        got = await client.get(f"/api/artifacts/{plugin}/{ref.id}", headers=BEARER)
        assert (got.status_code, got.text) == (404, _failed(ref.id, "it is not there")), plugin


def _failed(artifact_id, why):
    return f"artifact {artifact_id} could not be delivered: {why}"


async def test_a_picture_is_served_with_and_without_its_digest_and_a_wrong_one_is_409(tmp_path):
    root, _, client = await _served(tmp_path)
    ref = write_artifact(root, "example", PNG, "image/png")
    url = f"/api/artifacts/example/{ref.id}"
    for query in ("", f"?digest={content_digest(PNG)}"):
        got = await client.get(url + query, headers=BEARER)
        assert (got.status_code, got.content) == (200, PNG), query
        assert got.headers["content-type"] == "image/png" and got.headers["cache-control"] == IMMUTABLE
        assert "content-disposition" not in got.headers
    wrong = await client.get(f"{url}?digest={content_digest(b'other')}", headers=BEARER)
    assert (wrong.status_code, wrong.text) == (409, _failed(ref.id, "it does not match the exported copy"))
    assert wrong.headers["content-type"].startswith("text/plain")


async def test_a_text_kind_is_an_attachment_and_only_with_its_digest(tmp_path):
    root, _, client = await _served(tmp_path)
    ref = write_artifact(root, "example", CSV, "text/csv")
    url = f"/api/artifacts/example/{ref.id}"
    got = await client.get(f"{url}?digest={content_digest(CSV)}", headers=BEARER)
    assert (got.status_code, got.content) == (200, CSV)
    assert got.headers["content-type"] == "application/octet-stream"
    assert got.headers["content-disposition"] == f'attachment; filename="{ref.id}.csv"'
    assert got.headers["cache-control"] == IMMUTABLE
    for query in ("", "?digest="):
        refused = await client.get(url + query, headers=BEARER)
        assert (refused.status_code, refused.text) == (
            409, _failed(ref.id, "it does not match the exported copy")), query


def _linked_root(root, ref_id, tmp_path, monkeypatch):
    _put(tmp_path / "elsewhere", f"{ref_id}.png")
    root.parent.mkdir(parents=True)
    root.symlink_to(tmp_path / "elsewhere", target_is_directory=True)


def _unreadable(root, ref_id, tmp_path, monkeypatch):
    _put(root, f"{ref_id}.png")

    def refuse(*_a, **_k):
        raise PermissionError("no")

    monkeypatch.setattr("localharness.core.artifacts.open_regular", refuse)


def _over_the_cap(root, ref_id, tmp_path, monkeypatch):
    root.mkdir(parents=True)
    with (root / f"{ref_id}.png").open("wb") as fh:
        fh.truncate(MAX_ARTIFACT_BYTES + 1)


REFUSALS = [
    (404, "it is not there", lambda *_: None),
    (404, "its folder is a link", _linked_root),
    (404, "it could not be read", _unreadable),
    (415, "it is not an allowed kind", lambda root, ref_id, *_: _put(root, f"{ref_id}.gif", GIF)),
    (415, "it is not the type it claims", lambda root, ref_id, *_: _put(root, f"{ref_id}.png", b"not a picture")),
    (413, "it is larger than 64.0 MB", _over_the_cap),
]


@pytest.mark.parametrize("status,why,plant", REFUSALS, ids=[r[1] for r in REFUSALS])
async def test_a_refusal_is_its_status_and_one_sentence_with_no_path(tmp_path, monkeypatch, status, why, plant):
    root, _, client = await _served(tmp_path)
    artifact_id = mint_artifact_id()
    plant(root, artifact_id, tmp_path, monkeypatch)
    got = await client.get(f"/api/artifacts/example/{artifact_id}", headers=BEARER)
    assert (got.status_code, got.text) == (status, _failed(artifact_id, why))
    assert str(tmp_path) not in got.text


async def test_a_private_chat_is_answered_no_store(tmp_path):
    root, channel, client = await _served(tmp_path)
    ref = write_artifact(root, "example", PNG, "image/png")
    channel.private = True
    got = await client.get(f"/api/artifacts/example/{ref.id}", headers=BEARER)
    assert got.status_code == 200 and got.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("bad", ["art-1", "{id}.png", "{id}.png.png", "ART-{rest}", "{id}x"])
async def test_an_id_not_of_the_core_minted_shape_404s(tmp_path, bad):
    """Each bad id names a file that IS in the root, so only the id check can refuse it."""
    root, _, client = await _served(tmp_path)
    ref = write_artifact(root, "example", PNG, "image/png")
    bad = bad.format(id=ref.id, rest=ref.id[4:])
    (root / f"{bad}.png").write_bytes(PNG)
    got = await client.get(f"/api/artifacts/example/{bad}", headers=BEARER)
    assert (got.status_code, got.text) == (404, "not found")


async def test_a_traversal_never_reaches_a_file(tmp_path):
    root, _, client = await _served(tmp_path)
    write_artifact(root, "example", PNG, "image/png")  # the root exists; the secret sits above it
    (tmp_path / "state" / "secret.png").write_bytes(PNG)
    for path in ("/api/artifacts/example/../secret", "/api/artifacts/example/..%2F..%2Fsecret",
                 "/api/artifacts/example/%2E%2E%2Fsecret"):
        got = await client.get(path, headers=BEARER)
        assert got.status_code == 404 and got.content != PNG, path


async def test_a_type_off_the_allowlist_is_415(tmp_path):
    root, _, client = await _served(tmp_path)
    artifact_id = mint_artifact_id()
    root.mkdir(parents=True)
    (root / f"{artifact_id}.gif").write_bytes(GIF)
    got = await client.get(f"/api/artifacts/example/{artifact_id}", headers=BEARER)
    assert got.status_code == 415 and got.content != GIF


async def test_an_id_that_names_two_files_is_not_served(tmp_path):
    root, _, client = await _served(tmp_path)
    ref = write_artifact(root, "example", PNG, "image/png")
    (root / f"{ref.id}.jpg").write_bytes(PNG)
    assert (await client.get(f"/api/artifacts/example/{ref.id}", headers=BEARER)).status_code == 404


async def test_a_symlink_out_of_the_root_is_not_served(tmp_path):
    root, _, client = await _served(tmp_path)
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    artifact_id = mint_artifact_id()
    root.mkdir(parents=True)
    (root / f"{artifact_id}.png").symlink_to(outside)
    got = await client.get(f"/api/artifacts/example/{artifact_id}", headers=BEARER)
    assert got.status_code == 404 and got.content != PNG


async def test_a_missing_root_a_missing_file_and_a_directory_404(tmp_path):
    root, _, client = await _served(tmp_path)
    artifact_id = mint_artifact_id()
    url = f"/api/artifacts/example/{artifact_id}"
    assert (await client.get(url, headers=BEARER)).status_code == 404  # the plugin wrote nothing yet
    root.mkdir(parents=True)
    assert (await client.get(url, headers=BEARER)).status_code == 404
    (root / f"{artifact_id}.png").mkdir()
    assert (await client.get(url, headers=BEARER)).status_code == 404


async def test_a_reset_session_keeps_serving(tmp_path):
    root, channel, client = await _served(tmp_path)
    ref = write_artifact(root, "example", PNG, "image/png")
    url = f"/api/artifacts/example/{ref.id}"
    assert (await client.get(url, headers=BEARER)).status_code == 200
    channel.reset_session()
    assert (await client.get(url, headers=BEARER)).status_code == 200


async def _really_served(tmp_path, monkeypatch, *, replay=None):
    """The MobileServer the real `_serve` builds, only uvicorn's listen faked."""
    import uvicorn

    from localharness.cli import mobile_cmd

    built: list = []

    class _Spy(server_mod.MobileServer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            built.append(self)

    async def no_listen(self, *a, **kw):
        return None

    monkeypatch.setattr(server_mod, "MobileServer", _Spy)
    monkeypatch.setattr(uvicorn.Server, "serve", no_listen)
    monkeypatch.setattr(mobile_cmd, "_open_tty", lambda: None, raising=False)  # never the real /dev/tty
    await mobile_cmd._serve(config_dir=str(tmp_path), host="127.0.0.1", port=0, token=TOKEN, ui_dir=None,
                            replay=replay, fixtures=None, speed=1.0, verbose=False, agent=None)
    return built[0]


async def test_the_folders_pictures_are_served_before_any_session(tmp_path, monkeypatch):
    ref = write_artifact(artifact_root(tmp_path, "core"), "core", PNG, "image/png")
    server = await _really_served(tmp_path, monkeypatch)
    assert server.channel.artifact_roots == server.channel.first_roots == core_roots(tmp_path)
    assert server.channel.session_id is None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),
                                 base_url="http://web.test") as client:
        got = await client.get(f"/api/artifacts/core/{ref.id}", headers=BEARER)
    assert got.status_code == 200 and got.content == PNG


async def test_a_projects_folder_is_the_one_served_before_a_session(tmp_path, monkeypatch):
    from localharness.cli import mobile_cmd

    asked: list = []

    def layer(config_dir, **kw):
        asked.append(kw)
        return tmp_path / "project" / ".localharness"

    monkeypatch.setattr(mobile_cmd, "resolve_workspace_layer", layer)
    server = await _really_served(tmp_path, monkeypatch)
    assert server.channel.artifact_roots == core_roots(tmp_path / "project" / ".localharness")
    assert asked == [{"interactive": False, "quiet": True}]  # read without asking or saying


async def test_a_replay_has_no_roots(tmp_path, monkeypatch):
    log = tmp_path / "events.jsonl"
    log.write_text("", encoding="utf-8")
    server = await _really_served(tmp_path, monkeypatch, replay=str(log))
    assert server.channel.artifact_roots == {}


async def test_the_wire_protocol_did_not_move(tmp_path):
    """The artifact ROUTE adds no wire verb: the hello frame reports the protocol constant,
    whatever it is."""
    _, _, client = await _served(tmp_path)
    body = (await client.get("/api/protocol", headers=BEARER)).json()
    assert body["protocol_version"] == PROTOCOL_VERSION
    verb = next(v for v in body["verbs"] if v["path"] == "/api/artifacts/{plugin}/{id}")
    assert verb["method"] == "GET"


# ------------------------------------------------------------------ the gallery listing (46-05)

def _put(root, name, data=PNG):
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_bytes(data)
    return name


async def _two_roots(tmp_path, **kw):
    roots = {p: artifact_root(tmp_path / "state", p) for p in ("example", "image")}
    _, channel, server, client = await _stack(tmp_path, artifact_roots=roots, **kw)
    return roots, server, client


async def test_the_listing_merges_every_bound_root_newest_first(tmp_path):
    roots, _, client = await _two_roots(tmp_path)
    _put(roots["example"], "art-20260930-120000-aaaaaa.png")
    _put(roots["image"], "art-20260930-130000-aaaaaa.webp", WEBP)
    _put(roots["example"], "art-20260930-140000-aaaaaa.jpg", JPEG)
    got = await client.get("/api/artifacts", headers=BEARER)
    assert got.status_code == 200
    body = got.json()
    assert body["truncated"] is False
    assert body["items"] == [
        {"plugin": "example", "id": "art-20260930-140000-aaaaaa", "mime": "image/jpeg", "bytes": len(JPEG)},
        {"plugin": "image", "id": "art-20260930-130000-aaaaaa", "mime": "image/webp", "bytes": len(WEBP)},
        {"plugin": "example", "id": "art-20260930-120000-aaaaaa", "mime": "image/png", "bytes": len(PNG)},
    ]
    assert str(tmp_path) not in got.text  # ids, never a path


async def test_the_listing_pages_sixty_at_a_time(tmp_path):
    roots, _, client = await _two_roots(tmp_path)
    ids = [f"art-20260930-120000-{i:06x}" for i in range(61)]
    for artifact_id in ids:
        _put(roots["example"], f"{artifact_id}.png")
    first = (await client.get("/api/artifacts", headers=BEARER)).json()
    assert [i["id"] for i in first["items"]] == ids[:0:-1] and first["truncated"] is True
    older = (await client.get(f"/api/artifacts?before={ids[1]}", headers=BEARER)).json()
    assert [i["id"] for i in older["items"]] == [ids[0]] and older["truncated"] is False
    assert (await client.get("/api/artifacts?before=not-an-id", headers=BEARER)).status_code == 400


async def test_the_listing_skips_everything_the_artifact_route_would_not_serve(tmp_path):
    roots, _, client = await _two_roots(tmp_path)
    root = roots["example"]
    keep = _put(root, "art-20260930-120000-000000.png")
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    (root / "art-20260930-120001-000000.png").symlink_to(outside)
    (root / "art-20260930-120002-000000.png").symlink_to(tmp_path / "gone.png")  # dangling
    _put(root / "art-20260930-120003-000000", "art-20260930-120003-000001.png")  # a subfolder
    _put(root, "art-20260930-120004-bbbbbb.gif", GIF)
    upper = _put(root, "art-20260930-120005-cccccc.PNG")
    _put(root, "notes.png")
    _put(root, "art-20260930-120006-dddddd.png")
    _put(root, "art-20260930-120006-dddddd.webp")  # an ambiguous stem
    items = (await client.get("/api/artifacts", headers=BEARER)).json()["items"]
    assert [i["id"] for i in items] == [upper.removesuffix(".PNG"), keep.removesuffix(".png")]


async def test_the_listing_finds_sixty_pictures_behind_newer_text_files(tmp_path):
    roots, _, client = await _two_roots(tmp_path)
    pictures = [f"art-20260930-120000-{i:06x}" for i in range(61)]
    for artifact_id in pictures:
        _put(roots["example"], f"{artifact_id}.png")
    for i in range(70):
        _put(roots["image"], f"art-20260930-130000-{i:06x}.csv", CSV)
    _put(roots["image"], "art-20260930-140000-000000.png", b"not a picture")
    body = (await client.get("/api/artifacts", headers=BEARER)).json()
    assert [i["id"] for i in body["items"]] == pictures[:0:-1] and body["truncated"] is True


@pytest.mark.parametrize("broken", ["linked", "unreadable"])
async def test_a_root_that_cannot_be_listed_leaves_the_others_answering(tmp_path, monkeypatch, broken):
    roots, _, client = await _two_roots(tmp_path)
    name = _put(roots["example"], "art-20260930-120000-aaaaaa.png")
    other = "art-20260930-130000-aaaaaa.png"
    if broken == "linked":
        _put(tmp_path / "elsewhere", other)
        roots["image"].symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    else:
        _put(roots["image"], other)
        real = Path.iterdir

        def iterdir(self):
            if self == roots["image"]:
                raise PermissionError("no")
            return real(self)

        monkeypatch.setattr(Path, "iterdir", iterdir)
    got = await client.get("/api/artifacts", headers=BEARER)
    assert got.status_code == 200
    assert [i["id"] for i in got.json()["items"]] == [name.removesuffix(".png")]


async def test_the_listing_is_authed_and_404s_with_no_root_bound(tmp_path):
    _, _, client = await _two_roots(tmp_path)
    assert (await client.get("/api/artifacts")).status_code == 401
    _, _, _, bare = await _stack(tmp_path)
    assert (await bare.get("/api/artifacts", headers=BEARER)).status_code == 404


async def test_incognito_flips_the_cache_header_and_hides_the_listing(tmp_path):
    roots, server, client = await _two_roots(tmp_path, incognito=True)
    name = _put(roots["image"], "art-20260930-120000-aaaaaa.png")
    pic = await client.get(f"/api/artifacts/image/{name[:-4]}", headers=BEARER)
    assert pic.status_code == 200 and pic.content == PNG  # inline pictures still load
    assert pic.headers["cache-control"] == "no-store"
    assert (await client.get("/api/artifacts", headers=BEARER)).status_code == 404
    assert server._artifact_policy()[1:] == ("no-store", False)


async def test_one_decision_point_reads_the_cache_header_and_the_flag():
    import ast
    source = Path(server_mod.__file__).read_text(encoding="utf-8")
    assert source.count("ARTIFACT_CACHE_CONTROL") == 2  # its definition + _artifact_policy
    reads = [n.lineno for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Attribute)
             and n.attr == "incognito" and isinstance(n.ctx, ast.Load)
             and isinstance(n.value, ast.Name) and n.value.id == "self"]
    assert len(reads) == 2, f"self.incognito is read by _artifact_policy and _screens only; reads at lines {reads}"
    assert "channel.artifact_root(" not in source


async def test_the_drawer_switch_flips_the_policy_and_purges_on_off(tmp_path):
    roots, server, client = await _two_roots(tmp_path)
    name = _put(roots["image"], "art-20260930-120000-aaaaaa.png")
    pic = f"/api/artifacts/image/{name[:-4]}"
    on = await client.post("/api/incognito", json={"on": True}, headers=JSON)
    assert on.status_code == 200 and on.headers["clear-site-data"] == '"cache"'
    assert on.json()["on"] is True
    assert on.json()["screens"]["pictures"] is False and on.json()["screens"]["incognito"] is True
    assert (await client.get("/api/artifacts", headers=BEARER)).status_code == 404
    assert (await client.get(pic, headers=BEARER)).headers["cache-control"] == "no-store"
    off = await client.post("/api/incognito", json={"on": False}, headers=JSON)
    assert off.status_code == 200 and "clear-site-data" not in off.headers
    assert off.json() == {"on": False, "screens": {"memory": False, "pictures": True,
                                                   "incognito": False}}
    assert (await client.get("/api/artifacts", headers=BEARER)).status_code == 200
    assert (await client.get(pic, headers=BEARER)).headers["cache-control"] == IMMUTABLE


async def test_the_switch_is_a_bool_with_no_root_and_refuses_a_bad_body(tmp_path):
    _, server, _, client = await _stack(tmp_path)
    got = await client.post("/api/incognito", json={"on": True}, headers=JSON)
    assert got.headers["clear-site-data"] == '"cache"'
    assert got.json()["screens"] == {"memory": False, "pictures": False, "incognito": True}
    for body in ({"on": "yes"}, {}, {"store": True}):
        bad = await client.post("/api/incognito", json=body, headers=JSON)
        assert bad.status_code == 400 and "error" in bad.json(), body


def _invoke_web(tmp_path, monkeypatch, *args):
    """`mobile` with _serve faked; sync because mobile_cmd runs its own asyncio.run (call via a thread)."""
    from typer.testing import CliRunner

    from localharness.cli import mobile_cmd

    seen: dict = {}

    async def fake_serve(**kw):
        seen.update(kw)

    monkeypatch.setattr(mobile_cmd, "_serve", fake_serve)
    result = CliRunner().invoke(mobile_cmd.app, ["--config-dir", str(tmp_path), *args],
                                env={"COLUMNS": "200"})
    return result, seen


async def test_incognito_flag_reaches_the_server(tmp_path, monkeypatch):
    result, seen = await asyncio.to_thread(_invoke_web, tmp_path, monkeypatch, "--incognito")
    assert result.exit_code == 0, result.output
    assert seen["incognito"] is True
    result, seen = await asyncio.to_thread(_invoke_web, tmp_path, monkeypatch)
    assert result.exit_code == 0 and seen["incognito"] is False


async def test_the_real_serve_hands_incognito_to_the_server_it_builds(tmp_path, monkeypatch):
    """The real `_serve` (live path), only uvicorn's listen faked: the MobileServer it builds carries
    the flag. The CLI test above stops at `_serve`'s kwargs; this one starts there."""
    import uvicorn

    from localharness.cli import mobile_cmd

    built: list = []

    class _Spy(server_mod.MobileServer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            built.append(self)

    async def no_listen(self, *a, **kw):
        return None

    monkeypatch.setattr(server_mod, "MobileServer", _Spy)
    monkeypatch.setattr(uvicorn.Server, "serve", no_listen)
    monkeypatch.setattr(mobile_cmd, "_open_tty", lambda: None, raising=False)  # never the real /dev/tty
    for flag in (True, False):
        await mobile_cmd._serve(config_dir=str(tmp_path), host="127.0.0.1", port=0, token=TOKEN,
                             ui_dir=None, replay=None, fixtures=None, speed=1.0, verbose=False,
                             agent=None, incognito=flag)
    assert [s.incognito for s in built] == [True, False]


async def test_incognito_help_names_its_limit(tmp_path, monkeypatch):
    result, _ = await asyncio.to_thread(_invoke_web, tmp_path, monkeypatch, "--help")
    flat = re.sub(r"[\s│]+", " ", result.output)
    assert "--incognito" in flat and "still persist" in flat


# ------------------------------------------------------------------ screens presence (46-07, v5)

async def test_screens_follow_the_slot_and_the_policy(tmp_path):
    from tests.unit.channels.test_mobile_server import _fake_slot

    async def screens(**kw):
        _, _, _, client = await _stack(tmp_path, **kw)
        return (await client.get("/api/protocol", headers=BEARER)).json()["screens"]

    root = {"image": artifact_root(tmp_path / "state", "image")}
    assert await screens() == {"memory": False, "pictures": False, "incognito": False}

    def on():
        return {"runtime": {"memory_slot": _fake_slot()}, "artifact_roots": root}

    assert await screens(**on()) == {"memory": True, "pictures": True, "incognito": False}
    assert await screens(**on(), incognito=True) == {"memory": True, "pictures": False,
                                                     "incognito": True}


async def test_the_memory_button_means_a_browse_api_exists(tmp_path):
    """screens.memory and the memory routes read one fact: an occupant with no browse API shows no
    button, rather than a button whose every tap 404s."""
    from localharness.plugins.api import MemorySlotPlugin
    from localharness.plugins.slot import MemorySlot
    from tests.unit.channels.test_mobile_server import _fake_slot

    slot = MemorySlot()
    slot.seat(MemorySlotPlugin(), name="no-browse")  # the base browse() answers None
    _, _, _, client = await _stack(tmp_path, runtime={"memory_slot": slot})
    assert (await client.get("/api/protocol", headers=BEARER)).json()["screens"]["memory"] is False
    assert (await client.get("/api/memory", headers=BEARER)).status_code == 404
    _, _, _, client = await _stack(tmp_path, runtime={"memory_slot": _fake_slot()})
    assert (await client.get("/api/protocol", headers=BEARER)).json()["screens"]["memory"] is True
    assert (await client.get("/api/memory", headers=BEARER)).status_code == 200


async def test_the_listing_and_the_route_share_one_ambiguity_rule(tmp_path):
    """An id the listing shows is an id the route serves, and vice versa: a stem that names an
    off-allowlist twin or a subfolder is ambiguous for both."""
    roots, _, client = await _two_roots(tmp_path)
    root = roots["example"]
    lone = "art-20260930-120000-aaaaaa"
    txt_twin, dir_twin = "art-20260930-120001-aaaaaa", "art-20260930-120002-aaaaaa"
    for artifact_id in (lone, txt_twin, dir_twin):
        _put(root, f"{artifact_id}.png")
    _put(root, f"{txt_twin}.txt", b"notes")
    (root / dir_twin).mkdir()
    listed = [i["id"] for i in (await client.get("/api/artifacts", headers=BEARER)).json()["items"]]
    served = [a for a in (lone, txt_twin, dir_twin)
              if (await client.get(f"/api/artifacts/example/{a}", headers=BEARER)).status_code == 200]
    assert listed == served == [lone]
