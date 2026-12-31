"""G3 (Phase 49): typed artifacts go OUT as file replies; inbound attachments stay metadata only.

Outbound: an Observation carrying an ArtifactRef is posted as one file, the bytes core's resolver
checked, to the conversation being answered. A refusal or a failed upload is one line there, with
the reason and no path. Driven through the REAL DiscordAdapter on the recording fake `discord`
(tests.dispatch_support), whose channel logs a file send as `("send", c<id>, "")` followed by
`("file", c<id>, <filename>)` and keeps the `File` in `fake.files`.

Inbound: the adapter normalises uploads to `(filename, size, content_type)`; picture uploads are
read (only once the allow gate admits the author) into image parts that `take_images()` hands the
REPL, and every picture that cannot be read is named in the text. Other files stay metadata only.
"""
from __future__ import annotations

import asyncio
import time
import types

import pytest
from structlog.testing import capture_logs

from localharness.core.artifacts import artifact_root, content_digest, write_artifact
from localharness.core.bus import EventBus
from localharness.core.content import MAX_IMAGE_BYTES
from localharness.core.events import ArtifactRef, Observation
from tests.dispatch_support import (
    build_dispatch_discord, install_fake_discord, isolate_discord_env, read_turn)
from tests.unit.test_image_content import png_bytes

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


async def _answering(fake, tmp_path):
    """A started channel that is answering one allowlisted message in conversation 7."""
    sd = tmp_path / "state"
    ch = build_dispatch_discord(EventBus(), allow={"42"}, channels=set(), ack="",
                                artifact_roots={"image": artifact_root(sd, "image")})
    await ch.start()
    await fake.deliver(fake.message(42, 7, "draw me a cat"))
    assert await read_turn(ch) == "draw me a cat"
    return ch, sd


def _obs(ref=None) -> Observation:
    return Observation(agent_id="a", session_id="s", observation_type="tool_result",
                       tool_name="generate_image", output="ok", artifact=ref)


def _sends(fake) -> list:
    return [r for r in fake.log if r[0] in ("send", "file")]


async def test_a_real_artifact_is_posted_as_one_file_to_the_conversation(fake, tmp_path):
    ch, sd = await _answering(fake, tmp_path)
    ref = write_artifact(artifact_root(sd, "image"), "image", PNG, "image/png")
    await ch.on_observation(_obs(ref))
    assert _sends(fake) == [("send", "c7", ""), ("file", "c7", f"{ref.id}.png")], fake.log
    assert [f.data for f in fake.files] == [PNG]
    await ch.stop()


async def test_send_file_gets_the_conversation_the_bytes_the_name_and_the_mime(fake, tmp_path):
    ch, sd = await _answering(fake, tmp_path)
    ref = write_artifact(artifact_root(sd, "image"), "image", PNG, "image/png")
    calls = []

    async def send_file(conversation, data, name, mime):
        calls.append((conversation.id, data, name, mime))

    ch._adapter.send_file = send_file
    await ch.on_observation(_obs(ref))
    assert calls == [(7, PNG, f"{ref.id}.png", "image/png")]
    await ch.stop()


def _missing(sd):
    return ArtifactRef(plugin="image", kind="image", id="art-20261002-120000-abcdef", mime="image/png")


def _symlink(sd):
    real = write_artifact(sd / "elsewhere", "image", PNG, "image/png")
    root = artifact_root(sd, "image")
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{real.id}.png").symlink_to(sd / "elsewhere" / f"{real.id}.png")
    return real


def _directory(sd):
    """The id names a directory, not a file."""
    ref = _missing(sd)
    (artifact_root(sd, "image") / f"{ref.id}.png").mkdir(parents=True)
    return ref


def _wrong_bytes(sd):
    return write_artifact(artifact_root(sd, "image"), "image", b"<html>", "image/png")


def _wrong_digest(sd):
    ref = write_artifact(artifact_root(sd, "image"), "image", PNG, "image/png")
    return ref.model_copy(update={"digest": content_digest(b"another file")})


def _text_without_a_digest(sd):
    ref = write_artifact(artifact_root(sd, "image"), "image", b"a,b\n", "text/csv")
    return ref.model_copy(update={"digest": None})


def _no_root(sd):
    return write_artifact(artifact_root(sd, "drawing"), "drawing", PNG, "image/png")


def _failed(ref, why):
    return ("send", "c7", f"artifact {ref.id} could not be delivered: {why}")


@pytest.mark.parametrize("make, why", [
    (_missing, "it is not there"),
    (_symlink, "it is not there"),
    (_directory, "it is not there"),
    (_no_root, "it is not there"),
    (_wrong_bytes, "it is not the type it claims"),
    (_wrong_digest, "it does not match the exported copy"),
    (_text_without_a_digest, "it does not match the exported copy"),
])
async def test_a_refused_artifact_is_one_line_with_the_reason_and_no_path(fake, tmp_path, make, why):
    ch, sd = await _answering(fake, tmp_path)
    ref = make(sd)
    with capture_logs() as logs:
        await ch.on_observation(_obs(ref))
    assert _sends(fake) == [_failed(ref, why)] and fake.files == [], fake.log
    assert logs == []
    await ch._send("the turn goes on")
    assert _sends(fake)[1:] == [("send", "c7", "the turn goes on")]
    await ch.stop()


async def test_a_text_file_whose_tag_has_its_digest_is_uploaded(fake, tmp_path):
    ch, sd = await _answering(fake, tmp_path)
    ref = write_artifact(artifact_root(sd, "image"), "image", b"a,b\n", "text/csv")
    await ch.on_observation(_obs(ref.model_copy(update={"digest": content_digest(b"a,b\n")})))
    assert _sends(fake) == [("send", "c7", ""), ("file", "c7", f"{ref.id}.csv")]
    assert [f.data for f in fake.files] == [b"a,b\n"]
    await ch.stop()


async def _too_large(*_):
    raise RuntimeError("413 payload too large")


async def _never_ends(*_):
    await asyncio.sleep(60)


@pytest.mark.parametrize("send_file", [_too_large, _never_ends])
async def test_a_failed_or_slow_upload_is_one_line_with_the_size(fake, tmp_path, monkeypatch, send_file):
    monkeypatch.setattr("localharness.dispatch.channel.ARTIFACT_DEADLINE_S", 1.0)
    ch, sd = await _answering(fake, tmp_path)
    ref = write_artifact(artifact_root(sd, "image"), "image", PNG, "image/png")
    ch._adapter.send_file = send_file
    with capture_logs() as logs:
        await asyncio.wait_for(ch.on_observation(_obs(ref)), 5)
    assert _sends(fake) == [_failed(ref, "the upload of 40 B failed")]
    assert [e["event"] for e in logs] == ["discord_send_file_failed"]
    await ch._send("the turn goes on")
    assert _sends(fake)[1:] == [("send", "c7", "the turn goes on")]
    await ch.stop()


async def test_a_check_that_outlasts_the_deadline_could_not_be_read(fake, tmp_path, monkeypatch):
    monkeypatch.setattr("localharness.dispatch.channel.ARTIFACT_DEADLINE_S", 0.05)
    monkeypatch.setattr("localharness.dispatch.channel.locate_and_read", lambda *_: time.sleep(0.3))
    ch, sd = await _answering(fake, tmp_path)
    ref = _missing(sd)
    await ch.on_observation(_obs(ref))
    assert _sends(fake) == [_failed(ref, "it could not be read")]
    await ch.stop()


def _warnings(logs):
    return [(e["event"], e["artifact"], e["why"]) for e in logs if e["log_level"] == "warning"]


async def test_no_conversation_is_one_warning_and_nothing_sent(fake, tmp_path):
    sd = tmp_path / "state"
    ch = build_dispatch_discord(EventBus(), allow={"42"}, channels=set(), ack="",
                                artifact_roots={"image": artifact_root(sd, "image")})
    await ch.start()
    ref = write_artifact(artifact_root(sd, "image"), "image", PNG, "image/png")
    with capture_logs() as logs:
        await ch.on_observation(_obs(ref))
    assert _sends(fake) == [] and fake.files == []
    assert _warnings(logs) == [("discord_artifact_undelivered", ref.id, "no conversation to send it to")]
    await ch.stop()


async def test_a_sentence_that_cannot_be_sent_is_one_warning(fake, tmp_path):
    ch, sd = await _answering(fake, tmp_path)
    ch._adapter.send = _too_large
    ref = _missing(sd)
    with capture_logs() as logs:
        await ch.on_observation(_obs(ref))
    assert _sends(fake) == []
    assert _warnings(logs) == [("discord_artifact_undelivered", ref.id, "it is not there")]
    await ch.stop()


async def test_a_sentence_that_hangs_is_one_warning_before_the_bus_cancels(fake, tmp_path, monkeypatch):
    monkeypatch.setattr("localharness.dispatch.channel.ARTIFACT_DEADLINE_S", 0.5)
    ch, sd = await _answering(fake, tmp_path)
    ch._adapter.send = _never_ends
    ref = _missing(sd)
    with capture_logs() as logs:
        await asyncio.wait_for(ch.on_observation(_obs(ref)), 5)
    assert _sends(fake) == []
    assert _warnings(logs) == [("discord_artifact_undelivered", ref.id, "it is not there")]
    await ch.stop()


async def test_an_observation_without_artifact_stays_silent(fake, tmp_path):
    ch, _ = await _answering(fake, tmp_path)
    await ch.on_observation(_obs(None))
    assert _sends(fake) == []
    await ch.stop()


def _upload(name, data=b"", content_type=None, size=None):
    async def read():
        return data
    return types.SimpleNamespace(filename=name, size=len(data) if size is None else size,
                                 content_type=content_type, url=f"https://cdn.example/{name}", read=read)


async def _started(fake, **kw):
    ch = build_dispatch_discord(EventBus(), allow={"42"}, channels=set(), ack="", **kw)
    await ch.start()
    return ch


async def test_an_image_with_text_reaches_the_turn_as_a_part(fake, tmp_path):
    ch = await _started(fake)
    await fake.deliver(fake.message(42, 7, "what is this?",
                                    attachments=[_upload("shot.png", png_bytes(265, 51), "image/png")]))
    assert await asyncio.wait_for(read_turn(ch), 1) == "what is this?"
    [part] = ch.take_images()
    assert part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/png;base64,")
    assert (part["_lh"]["width"], part["_lh"]["height"], part["_lh"]["name"]) == (265, 51, "shot.png")
    assert ch.take_images() == [], "take_images is consumed once"
    await ch.stop()


async def test_an_image_only_message_is_a_turn_named_by_its_label(fake, tmp_path):
    ch = await _started(fake)
    await fake.deliver(fake.message(42, 7, "", attachments=[_upload("shot.png", png_bytes(265, 51))]))
    assert await asyncio.wait_for(read_turn(ch), 1) == "[image: 265×51 png, shot.png]"
    assert len(ch.take_images()) == 1
    await ch.stop()


async def test_a_png_name_that_is_not_an_image_is_named_in_the_text(fake, tmp_path):
    ch = await _started(fake)
    await fake.deliver(fake.message(42, 7, "look", attachments=[_upload("fake.png", b"hello", "image/png")]))
    text = await asyncio.wait_for(read_turn(ch), 1)
    assert text.startswith("look\n[attachment fake.png not read: not a PNG, JPEG, GIF or WebP"), text
    assert ch.take_images() == []
    await ch.stop()


async def test_failed_download_oversize_and_over_cap_are_each_named(fake, tmp_path):
    async def boom():
        raise OSError("404")
    broken = _upload("gone.png", content_type="image/png")
    broken.read = boom
    shots = [_upload(f"s{i}.png", png_bytes(40, 40)) for i in range(5)]
    huge = _upload("huge.png", b"x", "image/png", size=MAX_IMAGE_BYTES + 1)
    ch = await _started(fake)
    await fake.deliver(fake.message(42, 7, "", attachments=[broken, huge, *shots]))
    text = await asyncio.wait_for(read_turn(ch), 1)
    assert text.splitlines() == [
        "[attachment gone.png not read: download failed (OSError)]",
        "[attachment huge.png not read: 20.0 MiB is over the 20 MiB limit]",
        "[attachment s4.png not read: only 4 images per message]"], text
    assert [p["_lh"]["name"] for p in ch.take_images()] == ["s0.png", "s1.png", "s2.png", "s3.png"]
    await ch.stop()


async def test_non_image_attachments_stay_metadata_only(fake, tmp_path):
    ch = build_dispatch_discord(EventBus(), allow={"42"}, channels=set(), ack="")
    seen = []
    gate = ch._on_message

    async def record(msg):
        seen.append(msg)
        await gate(msg)

    ch._on_message = record  # the adapter is handed this at connect
    await ch.start()
    upload = _upload("notes.pdf", b"%PDF-1.4", "application/pdf")
    await fake.deliver(fake.message(42, 7, "", attachments=[upload]))          # attachment only
    await fake.deliver(fake.message(42, 7, "what is this?", attachments=[upload]))
    assert [m.attachments for m in seen] == [(("notes.pdf", 8, "application/pdf"),)] * 2
    assert [m.load_images for m in seen] == [None, None]
    assert ch._queue.qsize() == 1, "the attachment-only message was enqueued"
    assert await asyncio.wait_for(read_turn(ch), 1) == "what is this?"
    assert ch.take_images() == []
    await ch.stop()


async def test_a_strangers_image_is_never_downloaded(fake, tmp_path):
    reads = []
    upload = _upload("shot.png", png_bytes(40, 40))
    orig = upload.read

    async def counting():
        reads.append(1)
        return await orig()
    upload.read = counting
    ch = await _started(fake)
    await fake.deliver(fake.message(99, 7, "", attachments=[upload]))
    assert reads == [] and ch._queue.empty()
    await ch.stop()
