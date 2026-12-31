"""The HTTP surface, driven in-process over ASGI — no socket, no model, no GPU.

`httpx.ASGITransport` is the mobile channel's equivalent of the ACP test's socket pair: the point is
that every assertion here speaks the real wire — real routes, real auth, real SSE framing —
rather than calling the server's own methods and proving nothing about what a phone would see.
"""
from __future__ import annotations

import asyncio
import json
import re

import httpx
import pytest
from starlette.routing import Route
from structlog.testing import capture_logs

from localharness.channels.mobile import auth
from localharness.channels.mobile.channel import MobileChannel
from localharness.channels.mobile.protocol import PROTOCOL_VERSION
from localharness.channels.mobile.server import MobileServer
from localharness.core.bus import EventBus
from localharness.core.events import Action, ModelSwitched, Observation, TaskComplete, UserMessage

pytestmark = pytest.mark.asyncio

TOKEN = "test-token-not-a-real-one"
JSON = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
BEARER = {"Authorization": f"Bearer {TOKEN}"}


async def _stack(tmp_path, *, artifact_roots=None, **kw):
    bus = EventBus(persist_path=tmp_path / "bus-events.jsonl")
    channel = MobileChannel(bus=bus, config={})
    await channel.start()
    channel.artifact_roots = artifact_roots or {}
    channel.bind_runtime(
        session_id="s1", agent_id="orchestrator",
        session_dir=tmp_path / "sessions", **kw.pop("runtime", {}),
    )
    server = MobileServer(channel, token=TOKEN, **kw)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app), base_url="http://web.test"
    )
    return bus, channel, server, client


READ_TIMEOUT_S = 5.0
"""A hard ceiling on any single stream read in this file.

The stream is infinite BY DESIGN — that is the feature — so a test that waits for a frame which
never arrives would hang the suite rather than fail it. Bounded here so the failure mode of a
broken assertion is a red test, not a wedged run.
"""


class _Hangup(Exception):
    """Thrown into the app once the test has the frames it came for, to unwind an endless stream."""


async def _read_frames(server, n, *, path="/api/stream", headers=None):
    """Collect `n` SSE frames by driving the ASGI app directly.

    NOT through `httpx.ASGITransport`: it buffers the whole response — it awaits the application
    to completion before returning a `Response` — so an endless SSE stream hangs it forever. That
    is a limitation of the test transport, not of the server, and driving ASGI by hand is the
    better test anyway: these assertions are on the exact bytes a phone would receive, framing
    included, rather than on something a client library reassembled.
    """
    raw = bytearray()
    query = path.partition("?")[2].encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
        "path": path.partition("?")[0], "raw_path": path.partition("?")[0].encode(),
        "query_string": query, "scheme": "http", "root_path": "",
        "server": ("web.test", 80), "client": ("127.0.0.1", 1),
        "headers": [(k.lower().encode(), v.encode())
                    for k, v in (headers if headers is not None else BEARER).items()],
    }
    started: dict = {}

    async def receive():
        await asyncio.sleep(3600)          # a browser holds the request open; so do we
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            started.update(status=message["status"], headers=dict(message.get("headers", [])))
        elif message["type"] == "http.response.body":
            raw.extend(message.get("body", b""))
            if raw.count(b"\n\n") >= n:
                raise _Hangup

    try:
        await asyncio.wait_for(server.app(scope, receive, send), timeout=READ_TIMEOUT_S)
    except _Hangup:
        pass
    except asyncio.TimeoutError:
        raise AssertionError(f"wanted {n} frames from {path}; got:\n{raw.decode()}") from None

    assert started.get("status") == 200, started
    assert started["headers"][b"content-type"].startswith(b"text/event-stream")

    frames: list[tuple[str, int | None, dict]] = []
    for block in raw.decode().split("\n\n"):
        event = seq = data = None
        for line in block.split("\n"):
            if line.startswith("id: "):
                seq = int(line[4:])
            elif line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if data is not None:
            frames.append((event, seq, data))
    return frames


# ------------------------------------------------------------------ auth (WEBCH-13)

OPEN_ROUTES = frozenset({"/{path:path}", "/manifest.webmanifest"})
"""The only routes a caller with no credentials reaches: the static shell (inert without the token)
and the manifest (generic without the bearer)."""

PATH_PARAMS = {"session_id": "s1", "plugin": "example", "verb": "approve"}


def _sweep(server) -> list[tuple[str, str]]:
    """(method, concrete path) for every registered route/method pair but the two open routes,
    HEAD excluded — read from the app's own route table, so a route added later is swept too."""
    pairs = []
    for route in server.app.routes:
        assert isinstance(route, Route), route  # a Mount would hide its routes from this sweep
        if route.path in OPEN_ROUTES:
            continue
        path = re.sub(r"\{(\w+)(?::\w+)?\}", lambda m: PATH_PARAMS.get(m.group(1), "x"), route.path)
        pairs += [(method, path) for method in sorted(route.methods - {"HEAD"})]
    return pairs


def _no_credentials(method: str) -> dict:
    """A request carrying nothing but what passes the content-type check (else 415 hides 401)."""
    return {"content": b"{}", "headers": {"Content-Type": "application/json"}} if method == "POST" else {}


async def test_every_registered_route_refuses_a_caller_with_no_credentials(tmp_path):
    _, _, server, client = await _stack(tmp_path, config_dir=tmp_path)
    assert OPEN_ROUTES <= {route.path for route in server.app.routes}
    pairs = _sweep(server)
    for method, path in pairs:
        got = await client.request(method, path, **_no_credentials(method))
        assert got.status_code == 401, (method, path, got.status_code)
    assert len(pairs) >= 29, pairs
    swept = {path for _, path in pairs}
    for path in ("/api/auth/enroll", "/api/push/key", "/api/push/subscribe", "/api/tool-results/x",
                 "/api/artifacts/example/x", "/api/sessions/new"):
        assert path in swept, path
    # The two open routes really are the open ones; the bearer opens the rest.
    assert (await client.get("/")).status_code == 200
    assert (await client.get("/manifest.webmanifest")).status_code == 200
    assert (await client.get("/api/health", headers=BEARER)).status_code == 200


async def test_a_wrong_token_is_refused(tmp_path):
    _, _, _, client = await _stack(tmp_path)
    got = await client.get("/api/health", headers={"Authorization": "Bearer nearly-right"})
    assert got.status_code == 401


async def test_post_refuses_the_csrf_friendly_content_types(tmp_path):
    """§7.3: the classic bypass is a plain <form> or a text/plain fetch — a SIMPLE request that
    skips the preflight entirely. Requiring JSON is what makes the POST surface structurally
    CSRF-safe rather than leaning on the cookie's SameSite alone."""
    _, _, _, client = await _stack(tmp_path)
    for ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
        got = await client.post(
            "/api/sessions/s1/message", content=b'{"text":"hi"}',
            headers={"Content-Type": ctype, "Authorization": f"Bearer {TOKEN}"},
        )
        assert got.status_code == 415, ctype
        assert "preflight" in got.json()["error"]


async def test_enrolment_hands_back_a_derived_get_only_cookie_and_expires_the_old_one(tmp_path):
    """`EventSource` cannot send an Authorization header, and the token is never put in a URL —
    nor in a cookie: cookies ignore ports, so every service on the same host name would receive
    it. The stream's cookie is an HMAC under the token, named lh_mobile_get, scoped to /api,
    HttpOnly, SameSite=Strict and Secure. 0.16's cookie (the raw token, Path=/) is expired."""
    _, _, _, client = await _stack(tmp_path)
    got = await client.post("/api/auth/enroll", json={}, headers=JSON)
    assert got.status_code == 200
    sent = got.headers.get_list("set-cookie")
    cookies = {line.split("=", 1)[0]: line for line in sent}
    assert auth.AUTH_COOKIE == "lh_mobile_get" and auth.get_cookie_value(TOKEN) != TOKEN
    assert cookies["lh_mobile_get"].startswith(f"lh_mobile_get={auth.get_cookie_value(TOKEN)};")
    for attribute in ("httponly", "samesite=strict", "secure", "path=/api"):
        assert attribute in cookies["lh_mobile_get"].lower(), attribute
    old = cookies["lh_web"].lower()
    assert "max-age=0" in old and re.search(r"path=/(;|$)", old), old
    assert TOKEN not in " ".join(sent), "the raw token is never a cookie"


async def test_the_stream_accepts_the_cookie_the_way_eventsource_would(tmp_path):
    _, _, server, _ = await _stack(tmp_path)
    frames = await _read_frames(
        server, 1, headers={"cookie": f"{auth.AUTH_COOKIE}={auth.get_cookie_value(TOKEN)}"})
    assert frames[0][0] == "Hello"


async def test_get_routes_take_the_derived_cookie_and_nothing_else(tmp_path):
    _, _, _, client = await _stack(tmp_path)

    async def health(cookies: dict, headers: dict | None = None) -> int:
        client.cookies.clear()
        for name, value in cookies.items():
            client.cookies.set(name, value)
        return (await client.get("/api/health", headers=headers or {})).status_code

    assert await health({auth.AUTH_COOKIE: auth.get_cookie_value(TOKEN)}) == 200
    assert await health({auth.AUTH_COOKIE: TOKEN}) == 401, "the raw token is not the cookie"
    assert await health({"lh_web": TOKEN}) == 401, "0.16's cookie is accepted nowhere"
    assert await health({auth.AUTH_COOKIE: auth.get_cookie_value("another-token")}) == 401
    assert await health({}, BEARER) == 200


async def test_no_post_route_takes_a_cookie(tmp_path):
    """The cookie authenticates GETs only. Every POST needs the bearer header, which with the JSON
    content type forces a preflight no foreign origin passes."""
    _, _, server, client = await _stack(tmp_path, config_dir=tmp_path)
    client.cookies.set(auth.AUTH_COOKIE, auth.get_cookie_value(TOKEN))
    client.cookies.set("lh_web", TOKEN)
    posts = [path for method, path in _sweep(server) if method == "POST"]
    for path in posts:
        got = await client.post(path, content=b"{}", headers={"Content-Type": "application/json"})
        assert got.status_code == 401, path
    assert len(posts) >= 14 and "/api/sessions/s1/message" in posts
    got = await client.post("/api/sessions/s1/message", json={"text": "hi"}, headers=JSON)
    assert got.status_code != 401


async def test_no_get_route_trades_the_cookie_for_the_token(tmp_path):
    """The cookie is worth only what the GET routes give for it. The manifest pairs an installed
    app by carrying the token in its start_url, so it does that for the bearer alone: a caller
    holding only the cookie (a neighbouring service that was sent it) gets the generic one.
    Swept over every GET route, so a route added later cannot become the trade either."""
    _, _, server, _ = await _stack(tmp_path, config_dir=tmp_path)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app, raise_app_exceptions=False),
        base_url="http://web.test")
    client.cookies.set(auth.AUTH_COOKIE, auth.get_cookie_value(TOKEN))
    gets = [path for method, path in _sweep(server) if method == "GET" and path != "/api/stream"]
    for path in [*gets, "/manifest.webmanifest", "/"]:
        got = await client.get(path)
        assert TOKEN not in got.text, path
    assert (await client.get("/api/health")).status_code == 200, "the cookie does open the GETs"
    assert (await client.get("/manifest.webmanifest")).json()["start_url"] == "/"


async def test_a_phone_paired_before_the_upgrade_gets_the_new_cookie_on_enrolment(tmp_path):
    """A phone paired under 0.16 holds the old lh_web cookie (the raw token) and its stored
    bearer. The upgraded server refuses that cookie; the page's enrolment — on every load, and
    once when its stream is refused — trades the bearer for the new cookie. No tap, no re-scan."""
    _, _, server, _ = await _stack(tmp_path)
    phone = httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),
                              base_url="https://web.test")  # https: the cookie is Secure
    phone.cookies.set("lh_web", TOKEN)
    assert (await phone.get("/api/health")).status_code == 401, "the old cookie no longer works"

    enrolled = await phone.post("/api/auth/enroll", json={}, headers=JSON)
    assert enrolled.status_code == 200
    assert phone.cookies.get(auth.AUTH_COOKIE) == auth.get_cookie_value(TOKEN)
    assert (await phone.get("/api/health")).status_code == 200  # the jar sends it to /api/*
    frames = await _read_frames(
        server, 1, headers={"cookie": f"{auth.AUTH_COOKIE}={phone.cookies.get(auth.AUTH_COOKIE)}"})
    assert frames[0][0] == "Hello"


async def test_a_non_ascii_bearer_or_cookie_is_refused_never_a_crash(tmp_path):
    """Header bytes arrive as latin-1 text; comparing that with the token used to raise into a
    500. Any credential that is not the right one is a 401, whatever its bytes."""
    _, _, server, _ = await _stack(tmp_path)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app, raise_app_exceptions=False),
        base_url="http://web.test")
    for headers in ({"Authorization": b"Bearer \xe9\xe8\xff"},
                    {"Cookie": b"lh_mobile_get=\xe9\xe8\xff"}):
        got = await client.get("/api/health", headers=headers)
        assert got.status_code == 401, headers
    got = await client.post("/api/sessions/s1/message", content=b"{}", headers={
        "Content-Type": "application/json", "Authorization": b"Bearer \xe9"})
    assert got.status_code == 401


# ------------------------------------------------------------------ the stream

async def test_the_stream_opens_with_hello_and_stamps_the_bus_seq_as_the_sse_id(tmp_path):
    """WEBCH-03. And the Hello frame itself carries NO id, so the resume cursor always names a
    real, replayable event."""
    bus, channel, server, client = await _stack(tmp_path)

    async def _publish_soon():
        await asyncio.sleep(0.05)
        await bus.publish(Action(agent_id="a", session_id="s1", action_type="tool_call",
                                 tool_name="read", tool_params={"path": "x"},
                                 tool_call_id="c1"))

    task = asyncio.ensure_future(_publish_soon())
    frames = await _read_frames(server, 3)
    await task

    assert frames[0][0] == "Hello" and frames[0][1] is None
    # The CURRENT version, by reference: the deliberate-bump tripwire is the snapshot test's
    # job; this assertion is that Hello CARRIES whatever the version is.
    assert frames[0][2]["protocol_version"] == PROTOCOL_VERSION
    assert frames[0][2]["session_id"] == "s1"
    # bind_runtime publishes "ready", and a fresh client gets that state on arrival — as an
    # SSE-only frame it must carry NO id, so it never disturbs the resume cursor.
    state = [f for f in frames[1:] if f[0] == "BringUpStage"]
    assert all(f[1] is None for f in state)
    action = next(f for f in frames[1:] if f[0] == "Action")
    assert action[1] is not None and action[1] == action[2]["seq"]
    assert action[2]["tool_call_id"] == "c1"


async def test_reconnect_backfills_from_the_cursor_then_tails_with_no_gaps_or_duplicates(tmp_path):
    """WEBCH-06 / WEBCH-33: replay-into-stream + live tail + seq de-dup at the seam."""
    bus, channel, server, client = await _stack(tmp_path)
    published = []
    for i in range(4):
        published.append(await bus.publish(Observation(
            agent_id="a", session_id="s1", observation_type="tool_result",
            tool_name="read", tool_call_id=f"c{i}", output=f"out-{i}",
        )))

    # Reconnect from the middle: everything at or after that seq, exactly once.
    frames = await _read_frames(server, 3, path=f"/api/stream?from={published[1].seq}")
    assert frames[0][0] == "Hello"
    seqs = [f[1] for f in frames[1:]]
    assert seqs == [published[1].seq, published[2].seq]
    assert len(seqs) == len(set(seqs))
    assert [f[2]["output"] for f in frames[1:]] == ["out-1", "out-2"]


async def test_a_backfilled_model_switch_older_than_the_hello_model_is_not_replayed(tmp_path):
    bus, channel, server, _ = await _stack(tmp_path)
    switched = await bus.publish(ModelSwitched(
        agent_id="a", session_id="s1", model="old", endpoint="primary", kind="hot"))
    await bus.publish(UserMessage(agent_id="a", session_id="s1", content="hi", channel="mobile"))
    path = f"/api/stream?from={switched.seq}"

    plain = await _read_frames(server, 3, path=path)
    assert [f[0] for f in plain[:3]] == ["Hello", "ModelSwitched", "UserMessage"]

    channel.model_source = lambda: "new"
    named = await _read_frames(server, 2, path=path)
    assert [f[0] for f in named[:2]] == ["Hello", "UserMessage"] and named[0][2]["model"] == "new"
    live = asyncio.ensure_future(_read_frames(server, 4, path=path))
    await asyncio.sleep(0.05)
    await bus.publish(ModelSwitched(agent_id="a", session_id="s1", model="newer", endpoint="primary", kind="hot"))
    assert "ModelSwitched" in [f[0] for f in await live]


async def test_a_backfilled_model_switch_newer_than_the_hello_ceiling_is_still_replayed(tmp_path):
    bus, channel, server, _ = await _stack(tmp_path)
    first = await bus.publish(ModelSwitched(
        agent_id="a", session_id="s1", model="old", endpoint="primary", kind="hot"))
    channel.model_source = lambda: "new"
    real_hello = channel.hello

    async def hello_then_switch(client, cursor):
        await bus.publish(ModelSwitched(
            agent_id="a", session_id="s1", model="landed-during-hello", endpoint="primary", kind="hot"))
        return await real_hello(client, cursor)

    channel.hello = hello_then_switch
    frames = await _read_frames(server, 2, path=f"/api/stream?from={first.seq}")
    assert [f[0] for f in frames[:2]] == ["Hello", "ModelSwitched"]
    assert frames[1][2]["model"] == "landed-during-hello"


async def test_model_list_handler_reaches_for_no_session_or_probe_machinery():
    import inspect

    src = inspect.getsource(MobileServer.model_list)
    for name in ("on_first_message", "_ensure_session", "probe_model", "_maybe_prewarm", "_bringup"):
        assert name not in src


async def test_the_backfill_matches_the_session_log_byte_for_byte(tmp_path):
    """The diff-against-the-JSONL check WEBCH-06 asks for, at the wire."""
    bus, _, _, client = await _stack(tmp_path)
    events = [await bus.publish(TaskComplete(
        agent_id="a", session_id="s1", success=True, summary=f"answer {i}",
        duration_seconds=1.0, iterations=1,
    )) for i in range(3)]

    got = await client.get("/api/sessions/s1/events?from=0", headers=BEARER)
    assert got.status_code == 200
    served = [json.loads(line) for line in got.text.splitlines()]
    on_disk = [json.loads(line) for line in
               (tmp_path / "sessions" / "s1.jsonl").read_text().splitlines()]
    assert served == on_disk
    assert [row["summary"] for row in served] == [e.summary for e in events]


TORN_TEXTS = ["a\u2028b", "a\u2029b", "a\u0085b", "a\u20281\u2028b"]
"""U+2028, U+2029 and U+0085 sit raw in a logged JSON string and `str.splitlines()` ends a line at each; the last text puts a number between two, a fragment that parses as JSON but is no object."""


async def _two_rows(bus, text):
    first = await bus.publish(UserMessage(agent_id="a", session_id="s1", content="hi", channel="mobile"))
    last = await bus.publish(TaskComplete(
        agent_id="a", session_id="s1", success=True, summary=text, duration_seconds=1.0, iterations=1,
    ))
    return first, last


@pytest.mark.parametrize("text", TORN_TEXTS)
async def test_the_backfill_serves_a_line_whose_text_holds_a_unicode_line_break_whole(tmp_path, text):
    bus, _, _, client = await _stack(tmp_path)
    first, last = await _two_rows(bus, text)

    got = await client.get("/api/sessions/s1/events?from=0", headers=BEARER)
    assert got.status_code == 200
    rows = [json.loads(row) for row in got.text.split("\n")]
    assert [row["seq"] for row in rows] == [first.seq, last.seq]
    assert rows[1]["summary"] == text


@pytest.mark.parametrize("text", TORN_TEXTS)
async def test_the_log_ceiling_counts_a_line_whose_text_holds_a_unicode_line_break(tmp_path, text):
    bus, _, server, _ = await _stack(tmp_path)
    _, last = await _two_rows(bus, text)

    assert server._log_max_seq("s1") == last.seq


async def test_a_reconnect_over_a_line_holding_unicode_line_breaks_still_gets_hello_and_the_line(tmp_path):
    bus, _, server, _ = await _stack(tmp_path)
    _, last = await _two_rows(bus, TORN_TEXTS[-1])

    frames = await _read_frames(server, 3, path="/api/stream?from=0")
    assert [f[0] for f in frames[:3]] == ["Hello", "UserMessage", "TaskComplete"]
    assert (frames[2][1], frames[2][2]["summary"]) == (last.seq, TORN_TEXTS[-1])


async def test_a_logged_line_that_is_json_but_not_an_object_is_skipped_by_the_backfill(tmp_path):
    bus, _, _, client = await _stack(tmp_path)
    first = await bus.publish(UserMessage(agent_id="a", session_id="s1", content="hi", channel="mobile"))
    with (tmp_path / "sessions" / "s1.jsonl").open("a", encoding="utf-8") as log:
        log.write('1\n[]\nnull\n"x"\n')
    last = await bus.publish(TaskComplete(
        agent_id="a", session_id="s1", success=True, summary="done", duration_seconds=1.0, iterations=1,
    ))

    got = await client.get("/api/sessions/s1/events?from=0", headers=BEARER)
    assert [json.loads(row)["seq"] for row in got.text.split("\n")] == [first.seq, last.seq]


async def test_a_logged_line_that_is_json_but_not_an_object_is_skipped_by_the_log_ceiling(tmp_path):
    bus, _, server, _ = await _stack(tmp_path)
    first = await bus.publish(UserMessage(agent_id="a", session_id="s1", content="hi", channel="mobile"))
    with (tmp_path / "sessions" / "s1.jsonl").open("a", encoding="utf-8") as log:
        log.write('1\n[]\nnull\n"x"\n')

    assert server._log_max_seq("s1") == first.seq


async def test_the_history_list_is_newest_first_titled_by_the_first_user_message(tmp_path):
    """`GET /api/sessions` feeds the drawer behind the page's hamburger: every log on disk,
    newest first, the live one flagged, titled by what the human asked."""
    import os

    bus, channel, server, client = await _stack(tmp_path)
    await bus.publish(UserMessage(agent_id="a", session_id="s1",
                                  content="hello phone", channel="mobile"))
    old = tmp_path / "sessions" / "s0.jsonl"
    old.write_text(
        "not json — a torn line is skipped\n"
        + json.dumps({"seq": 1, "event_type": "UserMessage", "content": "  yesterday's ask  "})
        + "\n",
        encoding="utf-8",
    )
    os.utime(old, (1_000_000_000, 1_000_000_000))  # firmly older than the live log

    got = await client.get("/api/sessions", headers=BEARER)
    assert got.status_code == 200
    rows = got.json()["sessions"]
    assert [r["session_id"] for r in rows] == ["s1", "s0"]
    assert rows[0]["live"] is True and rows[1]["live"] is False
    assert rows[0]["title"] == "hello phone"
    assert rows[1]["title"] == "yesterday's ask"       # stripped, and the torn line skipped
    assert rows[1]["size_bytes"] == old.stat().st_size


async def test_the_history_list_skips_the_links_a_clone_names_and_still_answers(tmp_path):
    bus, _, _, client = await _stack(tmp_path)
    await bus.publish(UserMessage(agent_id="a", session_id="s1", content="hello phone", channel="mobile"))
    (tmp_path / "sessions" / "zero.jsonl").symlink_to("/dev/zero")
    (tmp_path / "sessions" / "gone.jsonl").symlink_to(tmp_path / "nowhere")
    (tmp_path / "sessions" / "copy.jsonl").symlink_to(tmp_path / "sessions" / "s1.jsonl")

    for url in ("/api/sessions", "/api/sessions?q=hello"):
        got = await client.get(url, headers=BEARER)
        assert got.status_code == 200
        assert [(r["session_id"], r["title"]) for r in got.json()["sessions"]] == [("s1", "hello phone")]


async def test_worker_session_logs_are_hidden_from_the_drawer_and_search(tmp_path):
    """A subagent's transcript is a session log too (`_ParentIdBus` stamps `parent_id` on
    every event it publishes), but it is not a chat: it never holds a `UserMessage`, so it
    wore a raw UUID in the drawer — a row nobody selects into. The first parseable event
    decides worker-ness; the log stays on disk and still replays by id."""
    bus, _, _, client = await _stack(tmp_path)
    await bus.publish(UserMessage(agent_id="a", session_id="s1",
                                  content="the real chat", channel="mobile"))
    worker = tmp_path / "sessions" / "w1.jsonl"
    worker.write_text(
        "not json — a torn first line must not blur the verdict\n"
        + json.dumps({"seq": 0, "event_type": "TurnStarted", "parent_id": "s1",
                      "task_summary": "delegated research"})
        + "\n"
        + json.dumps({"seq": 1, "event_type": "TaskComplete", "parent_id": "s1",
                      "summary": "zeppelin findings"})
        + "\n",
        encoding="utf-8",
    )

    rows = (await client.get("/api/sessions", headers=BEARER)).json()["sessions"]
    assert [r["session_id"] for r in rows] == ["s1"]
    # hidden from search too, even though its TaskComplete summary would match
    hits = (await client.get("/api/sessions?q=zeppelin", headers=BEARER)).json()["sessions"]
    assert hits == []
    # but the transcript itself stays on disk and still replays by id
    got = await client.get("/api/sessions/w1/events?from=0", headers=BEARER)
    assert got.status_code == 200 and b"zeppelin" in got.content


async def test_a_logged_line_that_is_json_but_not_an_object_does_not_break_the_drawer_listing(tmp_path):
    _, _, _, client = await _stack(tmp_path)
    log = tmp_path / "sessions" / "s0.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    kept = json.dumps({"seq": 1, "event_type": "UserMessage", "content": "kept"})
    log.write_text(f'1\n[]\nnull\n"x"\n{kept}\n', encoding="utf-8")

    for url in ("/api/sessions", "/api/sessions?q=kept"):
        got = await client.get(url, headers=BEARER)
        assert [(r["session_id"], r["title"]) for r in got.json()["sessions"]] == [("s0", "kept")]


async def test_live_events_reach_the_stream_when_the_session_bus_is_not_the_construction_bus(tmp_path):
    """THE 2026-09-15 FOUNDATIONAL BUG, wired the way PRODUCTION wires it: `localharness mobile`
    constructs the channel on a placeholder bus before any session exists, and the session
    later publishes on its OWN bus. Without bind_runtime carrying the subscriptions over,
    live events never reach a phone — while frames still do, which is exactly what made the
    app look alive while every transcript stayed frozen until a refresh. Every other test in
    this file builds channel and publisher on ONE bus, which is why none of them could see it."""
    placeholder = EventBus(persist_path=tmp_path / "placeholder.jsonl")
    channel = MobileChannel(bus=placeholder, config={})
    session_bus = EventBus(persist_path=tmp_path / "bus-events.jsonl")
    # PRODUCTION ORDER: bind first (start_cmd:1637), the session builder's start() after.
    # Both must collapse to ONE subscription set — the first after-fix repro rendered every
    # event twice because the later start() subscribed everything again.
    channel.bind_runtime(
        session_id="s1", agent_id="orchestrator",
        session_dir=tmp_path / "sessions", bus=session_bus,
    )
    await channel.start()
    server = MobileServer(channel, token=TOKEN)

    async def _publish_soon():
        await asyncio.sleep(0.05)
        await session_bus.publish(Action(
            agent_id="a", session_id="s1", action_type="tool_call",
            tool_name="read", tool_params={"path": "x"}, tool_call_id="c1"))

    task = asyncio.ensure_future(_publish_soon())
    frames = await _read_frames(server, 3)
    await task
    hits = [f for f in frames if f[0] == "Action" and f[2].get("tool_call_id") == "c1"]
    assert len(hits) == 1, (
        f"a live event on the SESSION bus must reach the stream EXACTLY once, got "
        f"{len(hits)}: {[f[0] for f in frames]}"
    )


async def test_new_chat_ends_the_session_and_begins_a_fresh_one(tmp_path):
    """POST /api/sessions/new — the + button. The runner's restart handle is called once and
    the response says the old chat survives on disk."""
    restarts = []

    async def _restart(*, private=False):
        restarts.append(1)

    _, channel, _, client = await _stack(tmp_path, on_new_session=_restart)
    got = await client.post("/api/sessions/new", json={}, headers=JSON)
    assert got.status_code == 200
    body = got.json()
    assert body["status"] == "starting" and "history" in body["note"]
    assert restarts == [1]


async def test_new_chat_is_refused_mid_turn_and_without_a_restart_handle(tmp_path):
    """Mid-turn, a new chat would discard real GPU work — the stop verb exists, use it. And a
    server with no restart handle (replay) must say so instead of pretending."""
    async def _restart(*, private=False):
        raise AssertionError("the mid-turn refusal must come before the handle is called")

    _, channel, _, client = await _stack(tmp_path, on_new_session=_restart)
    channel._turn_running = True
    got = await client.post("/api/sessions/new", json={}, headers=JSON)
    assert got.status_code == 409
    assert "stop it first" in got.json()["error"]

    _, _, _, bare = await _stack(tmp_path)   # no handle installed at all
    got = await bare.post("/api/sessions/new", json={}, headers=JSON)
    assert got.status_code == 409
    assert "cannot restart" in got.json()["error"]


async def test_reset_session_forgets_the_corpse_but_keeps_the_history_dir(tmp_path):
    """The channel half of new-chat: health answers cold, open asks die with their session,
    and the drawer's log directory survives into the gap between sessions."""
    _, channel, _, client = await _stack(tmp_path)
    assert channel.session_id == "s1"
    channel._turn_running = True
    channel.reset_session()
    assert channel.session_id is None and channel._turn_running is False
    assert channel._session_dir is not None
    got = await client.get("/api/health", headers=BEARER)
    assert got.json()["session_live"] is False


async def test_the_history_list_says_why_a_cold_box_has_none(tmp_path):
    """Before the first session binds there is no log directory to read — the endpoint says so
    instead of serving an empty list that looks like an empty history."""
    _, channel, _, client = await _stack(tmp_path)
    channel._session_dir = None
    got = await client.get("/api/sessions", headers=BEARER)
    assert got.status_code == 200
    body = got.json()
    assert body["sessions"] == []
    assert "no log directory yet" in body["note"]


async def test_a_fresh_sessions_events_pass_the_seam_even_with_a_stale_cursor(tmp_path):
    """Seq lines RESTART when a new chat swaps the bus. A client resuming with the OLD line's
    cursor must still receive the fresh session's events — only the backfilled session's own
    seqs are duplicates of the backfill. (2026-09-15, live: the pulse frames arrived while
    every event of the fresh session was eaten at this seam.)"""
    bus, channel, server, client = await _stack(tmp_path)
    published = []
    for i in range(3):
        published.append(await bus.publish(Observation(
            agent_id="a", session_id="s1", observation_type="tool_result",
            tool_name="read", tool_call_id=f"c{i}", output=f"out-{i}")))

    async def _emit_soon():
        await asyncio.sleep(0.05)
        # A true duplicate of the backfilled session: same line, seq already served — dropped.
        channel._emit("Observation", published[2].seq, json.dumps(
            {"seq": published[2].seq, "session_id": "s1", "event_type": "Observation"}))
        # A fresh session's first events reuse low seq numbers on a NEW bus — they must pass.
        channel._emit("UserMessage", 1, json.dumps(
            {"seq": 1, "session_id": "s2", "event_type": "UserMessage",
             "content": "fresh chat", "channel": "mobile"}))

    task = asyncio.ensure_future(_emit_soon())
    frames = await _read_frames(server, 5, path=f"/api/stream?from={published[1].seq}")
    await task
    names = [f[0] for f in frames]
    assert names[0] == "Hello"
    assert names.count("Observation") == 2, f"the stale-line duplicate must be dropped: {names}"
    fresh = next(f for f in frames if f[0] == "UserMessage")
    assert fresh[2]["session_id"] == "s2" and fresh[2]["content"] == "fresh chat"


async def test_the_shell_is_served_no_cache_so_a_phone_always_revalidates(tmp_path):
    """No Cache-Control at all invites HEURISTIC caching — iOS served a stale shell through a
    whole night of fixes. `no-cache` plus the ETag makes every open a cheap 304 instead."""
    _, _, _, client = await _stack(tmp_path)
    got = await client.get("/")
    assert got.status_code == 200
    assert got.headers.get("cache-control") == "no-cache"


async def test_a_persist_hole_surfaces_as_a_visible_gap(tmp_path):
    """WEBCH-33. The bus logs a persist failure and delivers anyway, so an event can be
    live-visible and permanently absent from the file a reconnecting client replays from."""
    bus, channel, server, client = await _stack(tmp_path)
    await bus.publish(TaskComplete(agent_id="a", session_id="s1", success=True, summary="kept",
                                   duration_seconds=1.0, iterations=1))
    # The channel forwarded further than the log can serve — exactly the swallowed-write shape.
    channel._forwarded_max["s1"] = 99

    frames = await _read_frames(server, 3, path="/api/stream?from=0")
    kinds = [f[0] for f in frames]
    assert "GapDetected" in kinds
    gap = next(f[2] for f in frames if f[0] == "GapDetected")
    assert gap["to_seq"] == 99 and "missing from the session log" in gap["detail"]


async def test_a_caught_up_reconnect_is_not_a_gap(tmp_path):
    """THE 2026-09-15 FALSE ALARM, wired the way production produced it: cursors are bus-wide
    and the log is per-session, so a subagent interleave leaves the client's cursor past the
    session's newest row. The backfill rightly serves nothing — and served-nothing must not be
    read as log-empty, which painted 'GAP: events 0–12' over a log that held every one of them."""
    bus, channel, server, client = await _stack(tmp_path)
    for i in range(3):                                  # s1 owns seqs 0..2, all on disk
        await bus.publish(Observation(agent_id="a", session_id="s1",
                                      observation_type="tool_result", tool_name="read",
                                      tool_call_id=f"c{i}", output=f"out-{i}"))
    for i in range(2):                                  # a subagent advances the bus to 4
        await bus.publish(Observation(agent_id="sub", session_id="s-sub",
                                      observation_type="tool_result", tool_name="fetch",
                                      tool_call_id=f"x{i}", output="sub"))

    async def _publish_soon():                          # unblocks the bounded frame read
        await asyncio.sleep(0.05)
        await bus.publish(TaskComplete(agent_id="a", session_id="s1", success=True,
                                       summary="late", duration_seconds=1.0, iterations=1))

    task = asyncio.ensure_future(_publish_soon())
    frames = await _read_frames(server, 3, path="/api/stream?from=5")
    await task
    kinds = [f[0] for f in frames]
    assert "GapDetected" not in kinds, frames
    assert "TaskComplete" in kinds                      # the read went past the gap slot


async def test_a_real_hole_still_gaps_honestly_when_the_cursor_is_past_the_log(tmp_path):
    """The check the false-alarm fix must not blunt: forwarded past what the log holds is still
    a gap — and it now names the missing rows, not the whole session back to zero."""
    bus, channel, server, client = await _stack(tmp_path)
    for i in range(3):
        await bus.publish(Observation(agent_id="a", session_id="s1",
                                      observation_type="tool_result", tool_name="read",
                                      tool_call_id=f"c{i}", output=f"out-{i}"))
    channel._forwarded_max["s1"] = 99                   # the swallowed-write shape

    frames = await _read_frames(server, 3, path="/api/stream?from=100")
    gap = next(f[2] for f in frames if f[0] == "GapDetected")
    assert (gap["from_seq"], gap["to_seq"]) == (3, 99)


async def test_search_filters_sessions_by_what_was_said(tmp_path):
    """`?q=` matches the digest's own sources — what was asked and what was answered — and
    each hit row carries a snippet centred on the hit."""
    bus, _, _, client = await _stack(tmp_path)
    await bus.publish(UserMessage(agent_id="a", session_id="s1",
                                  content="the alpha question", channel="mobile"))
    await bus.publish(TaskComplete(agent_id="a", session_id="s1", success=True,
                                   summary="a beta styled answer", duration_seconds=1.0,
                                   iterations=1))
    old = tmp_path / "sessions" / "s0.jsonl"
    old.write_text(json.dumps({"seq": 0, "event_type": "UserMessage",
                               "content": "gamma things"}) + "\n", encoding="utf-8")

    hits = (await client.get("/api/sessions?q=BETA", headers=BEARER)).json()["sessions"]
    assert [r["session_id"] for r in hits] == ["s1"] and "beta" in hits[0]["match"]
    hits = (await client.get("/api/sessions?q=gamma", headers=BEARER)).json()["sessions"]
    assert [r["session_id"] for r in hits] == ["s0"]
    assert (await client.get("/api/sessions?q=zeta", headers=BEARER)).json()["sessions"] == []
    # and no q keeps the plain listing, match-free
    plain = (await client.get("/api/sessions", headers=BEARER)).json()["sessions"]
    assert len(plain) == 2 and all("match" not in r for r in plain)


async def test_delete_moves_an_ended_chat_to_trash_and_refuses_the_live_one(tmp_path):
    """The ✕ behind the drawer row: an ended chat's log MOVES to sessions-trash/ (restorable),
    the live chat is a 409, a missing id a 404."""
    bus, _, _, client = await _stack(tmp_path)
    await bus.publish(UserMessage(agent_id="a", session_id="s1",
                                  content="live chat", channel="mobile"))
    old = tmp_path / "sessions" / "s0.jsonl"
    old.write_text(json.dumps({"seq": 0, "event_type": "UserMessage",
                               "content": "old chat"}) + "\n", encoding="utf-8")

    got = await client.post("/api/sessions/s0/delete", json={}, headers=JSON)
    assert got.status_code == 200 and got.json()["status"] == "deleted"
    assert not old.exists()
    trashed = list((tmp_path / "sessions-trash").glob("s0*.jsonl"))
    assert len(trashed) == 1 and "old chat" in trashed[0].read_text()
    ids = [r["session_id"] for r in
           (await client.get("/api/sessions", headers=BEARER)).json()["sessions"]]
    assert "s0" not in ids

    assert (await client.post("/api/sessions/s1/delete", json={},
                              headers=JSON)).status_code == 409   # the live chat
    assert (await client.post("/api/sessions/nope/delete", json={},
                              headers=JSON)).status_code == 404


async def test_delete_confines_the_id_to_the_sessions_dir(tmp_path):
    """A wire-supplied id may only ever name `sessions/{id}.jsonl` — a traversal shape must
    not be able to move the agent's bus ledger into the trash."""
    bus, _, server, client = await _stack(tmp_path)
    await bus.publish(UserMessage(agent_id="a", session_id="s1",
                                  content="anything", channel="mobile"))   # materialises both files
    outside = tmp_path / "bus-events.jsonl"
    assert outside.exists()
    # At the wire the router already refuses the slash shape (405 once %2F decodes) — and the
    # resolver itself must refuse too, so a symlink or a future routing change cannot reopen it.
    got = await client.post("/api/sessions/..%2Fbus-events/delete", json={}, headers=JSON)
    assert got.status_code in (404, 405)
    assert outside.exists()
    assert server._session_log("../bus-events") is None
    assert server._session_log("s1") == (tmp_path / "sessions" / "s1.jsonl").resolve()


async def test_memory_list_edit_history_and_forget_roundtrip(tmp_path):
    """The memory page's whole contract against a REAL store: list shows the fact, an edit
    supersedes (history kept, user_edit@…;mobile stamped, tags carried), forget retires without
    destroying — and the history endpoint still serves the retired row."""
    from localharness.channels.mobile.server import MEMORY_SNIPPET_CHARS
    from localharness.memory.browse import StoreBrowse
    from localharness.memory.sqlite import MemoryStore, USER_EDIT_PROVENANCE_PREFIX
    from localharness.plugins.slot import MemorySlot

    store = MemoryStore(agent_id="orchestrator", division_id="default", org_id="default",
                        base_dir=str(tmp_path / "mem"))
    await store.open()
    try:
        await store.store_fact(key="notes/searxng", value="original content",
                               tags=["workaround"], source="remember")
        await store.store_fact(key="notes/long", value="x" * 300, source="remember")
        from localharness.plugins.api import MemorySlotPlugin

        class _Occupant(MemorySlotPlugin):  # what the memory plugin's browse() hands the slot
            def browse(self):
                return StoreBrowse(store)

        slot = MemorySlot()
        slot.seat(_Occupant(), name="memory")
        bus, channel, server, client = await _stack(tmp_path, runtime={"memory_slot": slot})

        rows = (await client.get("/api/memory", headers=BEARER)).json()["facts"]
        assert any(r["name"] == "notes/searxng" for r in rows)
        assert next(r for r in rows if r["name"] == "notes/long")["value"] == "x" * MEMORY_SNIPPET_CHARS
        full = (await client.get("/api/memory/fact?name=notes/long", headers=BEARER)).json()
        assert full["fact"]["value"] == "x" * 300                    # the detail view is unclipped

        got = await client.post("/api/memory/edit",
                                json={"name": "notes/searxng", "content": "edited content"},
                                headers=JSON)
        assert got.status_code == 200 and got.json()["status"] == "edited"

        detail = (await client.get("/api/memory/fact?name=notes/searxng",
                                   headers=BEARER)).json()
        assert detail["fact"]["value"] == "edited content"
        assert detail["fact"]["provenance"].startswith(USER_EDIT_PROVENANCE_PREFIX)
        assert detail["fact"]["provenance"].endswith(";mobile")
        assert "workaround" in detail["fact"]["tags"]          # tags carried, not dropped
        assert len(detail["history"]) == 2                     # original kept, superseded
        assert any(f["value"] == "original content" and f["status"] == "superseded"
                   for f in detail["history"])

        # Same content again: no phantom supersede row.
        again = await client.post("/api/memory/edit",
                                  json={"name": "notes/searxng", "content": "edited content"},
                                  headers=JSON)
        assert again.json()["status"] == "unchanged"

        got = await client.post("/api/memory/forget", json={"name": "notes/searxng"},
                                headers=JSON)
        assert got.status_code == 200 and got.json()["status"] == "forgotten"
        rows = (await client.get("/api/memory", headers=BEARER)).json()["facts"]
        assert not any(r["name"] == "notes/searxng" for r in rows)   # off the hot path…
        detail = (await client.get("/api/memory/fact?name=notes/searxng",
                                   headers=BEARER)).json()
        assert detail["history"]                                     # …but never destroyed

        # Edit-only by design: a name with no active fact is a 404, not a create.
        missing = await client.post("/api/memory/edit",
                                    json={"name": "notes/nope", "content": "x"}, headers=JSON)
        assert missing.status_code == 404
    finally:
        await store.close()


async def test_memory_endpoints_answer_404_when_the_slot_is_empty(tmp_path):
    """WEBP-03: memory off (or no session bound) means an empty slot — every memory route 404s."""
    _, _, _, client = await _stack(tmp_path)   # no memory_slot in the runtime
    for got in (await client.get("/api/memory", headers=BEARER),
                await client.get("/api/memory/fact?name=a", headers=BEARER),
                await client.post("/api/memory/edit", json={"name": "a", "content": "b"}, headers=JSON),
                await client.post("/api/memory/forget", json={"name": "a"}, headers=JSON)):
        assert got.status_code == 404 and "error" in got.json()


def _fake_slot(**verbs):
    """A slot occupied by a browse whose verbs are the given coroutines."""
    from localharness.plugins.api import MemorySlotPlugin
    from localharness.plugins.slot import MemorySlot

    class _Browse:
        async def search(self, query): return []
        async def get(self, name): return None
        async def edit(self, name, content, origin=""): return {"status": "missing", "name": name}
        async def forget(self, name): return False
        async def promote(self, name): return {}

    for k, v in verbs.items():
        setattr(_Browse, k, v)

    class _Occupant(MemorySlotPlugin):
        def browse(self): return _Browse()

    slot = MemorySlot()
    slot.seat(_Occupant(), name="fake")
    return slot


async def test_memory_list_failure_is_a_500(tmp_path):
    async def search(self, query):
        raise RuntimeError("db gone")

    _, _, _, client = await _stack(tmp_path, runtime={"memory_slot": _fake_slot(search=search)})
    got = await client.get("/api/memory", headers=BEARER)
    assert got.status_code == 500 and got.json()["error"].startswith("memory query failed")


async def test_forget_superseded_first_is_409(tmp_path):
    async def get(self, name):
        return {"fact": {"name": name}, "history": []}

    _, _, _, client = await _stack(tmp_path, runtime={"memory_slot": _fake_slot(get=get)})
    got = await client.post("/api/memory/forget", json={"name": "a"}, headers=JSON)
    assert got.status_code == 409 and "superseded" in got.json()["error"]


# ------------------------------------------------------------------ the verbs

async def test_a_message_between_turns_queues_for_the_repl(tmp_path):
    _, channel, _, client = await _stack(tmp_path)
    got = await client.post("/api/sessions/s1/message", json={"text": "hello"}, headers=JSON)
    assert got.json()["status"] == "queued"
    await channel.start()
    assert await asyncio.wait_for(channel.read_input(), timeout=1) == "hello"


async def test_mid_turn_an_omitted_intent_queues_rather_than_spending_the_classifier(tmp_path):
    """§4.4.1: tier-2's budget is permit_wait + timeout = ~35s on a capacity-1 inference gate,
    and it resolves to QUEUE anyway. Paying a model call to reach the answer we would have
    chosen for free is the worst available trade — bug #92 was exactly this."""
    _, channel, _, client = await _stack(tmp_path)
    channel._turn_running = True
    got = await client.post("/api/sessions/s1/message", json={"text": "also check the logs"},
                            headers=JSON)
    assert got.json() == {"status": "queued", "intent": "queue"}
    assert await asyncio.wait_for(channel.read_input(), timeout=1) == "also check the logs"


async def test_an_explicit_nudge_reaches_the_running_turn(tmp_path):
    """WEBCH-23: the human already said which they meant, so no classifier is spent."""
    _, channel, _, client = await _stack(tmp_path)
    channel._turn_running = True
    seen: list[str] = []

    async def _nudge(text: str, intent: str) -> bool:
        seen.append(text)
        return True

    channel._nudge_resolver = _nudge
    got = await client.post("/api/sessions/s1/message",
                            json={"text": "actually stop at step 2", "intent": "nudge"},
                            headers=JSON)
    assert got.json() == {"status": "nudged", "intent": "nudge"}
    assert seen == ["actually stop at step 2"]


async def test_a_nudge_with_no_handle_says_so_rather_than_doing_nothing(tmp_path):
    """Discord's PENDING_NO_RESOLVER_LINE precedent: a button that silently does nothing is the
    defect that teaches somebody the feature is broken."""
    _, channel, _, client = await _stack(tmp_path)
    channel._turn_running = True
    got = await client.post("/api/sessions/s1/message", json={"text": "x", "intent": "nudge"},
                            headers=JSON)
    assert got.status_code == 409 and got.json()["status"] == "no_resolver"


async def test_an_unknown_intent_is_refused(tmp_path):
    _, _, _, client = await _stack(tmp_path)
    got = await client.post("/api/sessions/s1/message", json={"text": "x", "intent": "guess"},
                            headers=JSON)
    assert got.status_code == 400


async def test_a_slash_command_goes_through_the_repls_own_dispatcher(tmp_path):
    """WEBCH-19: not re-implemented here. ACP had to re-implement /pending, /approve and /deny
    because it took the self-driving shape, and that drift is what this channel avoids."""
    _, channel, _, client = await _stack(tmp_path)
    got = await client.post("/api/sessions/s1/command", json={"text": "mode guarded"}, headers=JSON)
    assert got.json() == {"status": "queued", "command": "/mode"}
    assert await asyncio.wait_for(channel.read_input(), timeout=1) == "/mode guarded"


async def test_cancel_reports_honestly_when_nothing_is_running(tmp_path):
    _, _, _, client = await _stack(tmp_path)
    got = await client.post("/api/sessions/s1/cancel", json={}, headers=JSON)
    assert got.json() == {"status": "nothing_to_cancel"}


async def test_mode_is_validated_by_the_gate_not_by_the_route(tmp_path):
    class _Gate:
        mode = "auto"

        def set_mode(self, name, *, from_channel=False):
            if name not in ("auto", "guarded"):
                raise ValueError(f"unknown mode {name!r}; choose one of: auto, guarded")
            self.mode = name
            return name

    _, channel, _, client = await _stack(tmp_path, runtime={"gate": _Gate()})
    ok = await client.post("/api/sessions/s1/mode", json={"mode": "guarded"}, headers=JSON)
    assert ok.json() == {"status": "set", "mode": "guarded"}
    bad = await client.post("/api/sessions/s1/mode", json={"mode": "yolo"}, headers=JSON)
    assert bad.status_code == 400 and "unknown mode" in bad.json()["error"]


async def test_answering_a_blocking_ask_over_the_wire_needs_two_posts_for_always(tmp_path):
    """WEBCH-10's acceptance criterion, at the wire: a SINGLE curl of `allow_always` writes no
    grant, which is what proves the confirm is not client-side decoration."""
    from localharness.agent.gate_types import PermissionRequest

    _, channel, _, client = await _stack(tmp_path)
    task = asyncio.ensure_future(channel.ask_permission(PermissionRequest(
        tool_name="bash_exec", tool_params={"command": "ls"}, klass="shell-new", key="bash:ls",
        grantable=True, reason="new command", display="bash_exec: ls",
    )))
    await asyncio.sleep(0)
    request_id = next(iter(channel._open_asks))

    first = await client.post(f"/api/permissions/{request_id}/answer",
                              json={"kind": "allow_always"}, headers=JSON)
    assert first.status_code == 409 and first.json()["status"] == "confirm_required"
    assert not task.done(), "one request must never produce a permanent global grant"

    second = await client.post(
        f"/api/permissions/{request_id}/answer",
        json={"kind": "allow_always", "confirm_token": first.json()["confirm_token"]},
        headers=JSON,
    )
    assert second.json() == {"status": "recorded", "decision": "allow_always"}
    assert (await task).kind == "allow_always"


async def test_open_questions_are_served_as_state(tmp_path):
    """WEBCH-09: the ask survives a reconnect because it is state, not a message."""
    from localharness.agent.gate_types import PermissionRequest

    _, channel, _, client = await _stack(tmp_path)
    task = asyncio.ensure_future(channel.ask_permission(PermissionRequest(
        tool_name="write", tool_params={"path": "/etc/hosts"}, klass="protected-path", key=None,
        grantable=False, reason="outside the workspace", display="write: /etc/hosts",
    )))
    await asyncio.sleep(0)
    body = (await client.get("/api/permissions", headers=BEARER)).json()
    assert len(body["blocking"]) == 1
    assert body["blocking"][0]["tool_name"] == "write"
    assert body["parked"] == []
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_the_parked_queue_is_served_beside_the_blocking_one(tmp_path):
    """Without the parked half a cold client would have to fold every PermissionStaged not yet
    matched by a PermissionResolved out of the whole session log by hand."""
    class _Pending:
        id, rendering, agent_label, session_id, created_at = 2, "bash: rm -rf x", "", "s1", 1.0
        request = type("R", (), {"tool_name": "bash_exec", "klass": "shell-destructive"})()

    class _Gate:
        mode = "auto"
        pending = {2: _Pending()}

    _, _, _, client = await _stack(tmp_path, runtime={"gate": _Gate()})
    body = (await client.get("/api/permissions", headers=BEARER)).json()
    assert [p["id"] for p in body["parked"]] == [2]
    assert body["parked"][0]["rendering"] == "bash: rm -rf x"


async def test_answering_a_parked_call_says_it_runs_when_the_model_reissues_it(tmp_path):
    """`gate.approve` records the answer and dispatches NOTHING. A UI that says "ran" is lying."""
    _, channel, _, client = await _stack(tmp_path)
    answered: list[tuple[str, int]] = []

    async def _resolve(action: str, pending_id: int) -> None:
        answered.append((action, pending_id))

    channel._pending_resolver = _resolve
    got = await client.post("/api/pending/3/approve", json={}, headers=JSON)
    assert answered == [("approve", 3)]
    assert "re-issues" in got.json()["note"]
    assert (await client.post("/api/pending/3/shrug", json={}, headers=JSON)).status_code == 404


# ------------------------------------------------------------------ the describing endpoints

async def test_protocol_serves_the_commands_and_modes_from_their_own_sources(tmp_path):
    """§8: a mode chip or command menu that duplicates those lists client-side is the same drift
    the generated schema exists to prevent."""
    from localharness.agent.gate import MODE_STRICTNESS
    from localharness.cli.slash_commands import SLASH_COMMANDS

    _, _, _, client = await _stack(tmp_path)
    body = (await client.get("/api/protocol", headers=BEARER)).json()
    assert body["protocol_version"] == PROTOCOL_VERSION
    assert [c["name"] for c in body["commands"]] == [r.name for r in SLASH_COMMANDS if not r.terminal_only]
    assert set(body["modes"]) == set(MODE_STRICTNESS)
    assert body["default_mid_turn_intent"] == "queue"
    assert set(body["collapsible_groups"]) == {"fs.read", "web", "memory"}
    dead = {e["name"] for e in body["events"] if e["never_fires"]}
    assert "DelegationRequest" in dead and "Action" not in dead
    assert "TokenDelta" in body["sse_only"] and "BlockingAsk" in body["sse_only"]
    assert any("must not be rendered" in rule.lower() for rule in body["transcript_rules"])


async def test_protocol_says_the_answer_verb_covers_the_picker_confirm_option(tmp_path):
    _, _, _, client = await _stack(tmp_path)
    verbs = (await client.get("/api/protocol", headers=BEARER)).json()["verbs"]
    note = next(v["note"] for v in verbs if v["path"] == "/api/permissions/{request_id}/answer")
    assert "the kinds that need a second POST: the _always kinds and a picker's confirm option" in note


# ------------------------------------------------------------------ the model list

MODEL_LIST = {
    "active": "qwen3:32b", "endpoint": "primary", "launching": None,
    "models": [
        {"name": "qwen3:32b", "kind": "hot", "endpoint": "primary", "active": True, "stops": None, "why": None},
        {"name": "mixtral:8x7b", "kind": "cold", "endpoint": "peer-c", "active": False,
         "stops": "qwen3:32b", "why": None},
    ],
    "footer": ["Terminal: localharness model --setup"],
}


async def _resolves():
    return MODEL_LIST


async def test_model_list_returns_the_resolvers_dict_unchanged_to_a_bearer(tmp_path):
    _, channel, _, client = await _stack(tmp_path)
    channel._model_list_resolver = _resolves
    got = await client.get("/api/model", headers=BEARER)
    assert got.status_code == 200 and got.json() == MODEL_LIST


async def test_model_list_refuses_the_cookie_and_no_credentials_but_health_keeps_the_cookie(tmp_path):
    _, channel, _, client = await _stack(tmp_path)
    channel._model_list_resolver = _resolves
    client.cookies.set(auth.AUTH_COOKIE, auth.get_cookie_value(TOKEN))
    got = await client.get("/api/model")
    assert got.status_code == 401 and "models" not in got.json()
    assert (await client.get("/api/health")).status_code == 200
    client.cookies.clear()
    got = await client.get("/api/model")
    assert got.status_code == 401 and "models" not in got.json()


async def test_model_list_says_asleep_while_the_chat_sleeps(tmp_path):
    from localharness.channels.mobile.protocol import ASLEEP_STAGE
    from localharness.channels.mobile.server import MODEL_LIST_NO_SESSION

    _, channel, _, client = await _stack(tmp_path)
    channel.set_bringup(ASLEEP_STAGE, detail="asleep")
    channel.reset_session()
    got = await client.get("/api/model", headers=BEARER)
    assert got.status_code == 503
    assert got.json() == {"error": MODEL_LIST_NO_SESSION, "asleep": True}


async def test_model_list_says_not_ready_on_a_bound_channel_with_no_resolver(tmp_path):
    from localharness.channels.mobile.server import MODEL_LIST_NOT_READY

    _, channel, _, client = await _stack(tmp_path)
    got = await client.get("/api/model", headers=BEARER)
    assert got.status_code == 503
    assert got.json() == {"error": MODEL_LIST_NOT_READY.format(state=channel.model_state()), "asleep": False}


async def test_model_list_says_cold_on_a_started_channel_that_never_bound(tmp_path):
    from localharness.channels.mobile.server import MODEL_LIST_NOT_READY

    channel = MobileChannel(bus=EventBus(), config={})
    await channel.start()
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=MobileServer(channel, token=TOKEN).app), base_url="http://web.test"
    )
    got = await client.get("/api/model", headers=BEARER)
    assert got.status_code == 503
    assert got.json() == {"error": MODEL_LIST_NOT_READY.format(state="cold"), "asleep": False}


async def test_model_list_hides_a_raising_resolvers_detail(tmp_path):
    from localharness.cli.model_switch import MODEL_UNAVAILABLE

    async def boom():
        raise RuntimeError("secret detail http://10.0.0.5:8000")

    _, channel, _, client = await _stack(tmp_path)
    channel._model_list_resolver = boom
    with capture_logs() as logs:
        got = await client.get("/api/model", headers=BEARER)
    assert got.status_code == 503
    assert got.json() == {"error": MODEL_UNAVAILABLE, "asleep": False}
    assert "secret detail" not in got.text and "10.0.0.5" not in got.text
    [line] = [e for e in logs if e["event"] == "mobile_model_list_failed"]
    assert line["log_level"] == "warning" and line["error_type"] == "RuntimeError"
    assert "secret detail" not in repr(logs) and "10.0.0.5" not in repr(logs)


async def test_model_list_never_starts_a_session_or_probes_the_endpoint(tmp_path):
    started, probed = [], []
    channel = MobileChannel(bus=EventBus(), config={})
    await channel.start()
    channel.probe_model = lambda *a, **k: probed.append(1)
    server = MobileServer(channel, token=TOKEN, on_first_message=lambda **kw: started.append(1))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://web.test")
    assert (await client.get("/api/model", headers=BEARER)).status_code == 503
    assert not started and not probed
    assert channel.session_id is None and server._bringup_started is False


async def test_model_list_is_listed_among_the_protocol_verbs(tmp_path):
    _, _, _, client = await _stack(tmp_path)
    verbs = (await client.get("/api/protocol", headers=BEARER)).json()["verbs"]
    assert {"method": "GET", "path": "/api/model",
            "note": "the models /model offers, as data, and which is active"} in verbs


async def test_schema_is_generated_from_the_models(tmp_path):
    _, _, _, client = await _stack(tmp_path)
    body = (await client.get("/api/schema", headers=BEARER)).json()
    assert body["events"]["Action"]["properties"]["has_tool_calls"]["type"] == "boolean"
    assert "description" in body["sse_only"]["TokenDelta"]["properties"]["stream_id"]


async def test_tools_serves_group_and_destructive_for_the_collapse_rule(tmp_path):
    """WEBCH-32: adding a new dangerous tool server-side must not require a client edit to keep
    it itemized."""
    class _Schema:
        name, group, destructive, description = "bash_exec", "shell", True, "run a command"

    class _Tool:
        def info(self):
            return _Schema()

    class _Registry:
        _tools = {"global": {"bash_exec": _Tool()}, "mcp": {}}

    _, _, _, client = await _stack(tmp_path, runtime={"tool_registry": _Registry()})
    body = (await client.get("/api/tools", headers=BEARER)).json()
    assert body["tools"] == [{
        "name": "bash_exec", "group": "shell", "destructive": True,
        "description": "run a command",
    }]
    assert "shell" not in body["collapsible_groups"]


async def test_health_distinguishes_cold_from_unreachable(tmp_path):
    """WEBCH-26: neither is an indefinite spinner, and they are different problems."""
    _, channel, _, client = await _stack(tmp_path)
    channel._model_reachable = False
    assert (await client.get("/api/health", headers=BEARER)).json()["model_state"] == "unreachable"
    channel._model_reachable = True
    body = (await client.get("/api/health", headers=BEARER)).json()
    assert body["model_state"] == "ready" and body["session_live"] is True


async def test_health_model_is_the_source_label_and_none_without_one(tmp_path):
    _, channel, _, client = await _stack(tmp_path)
    assert (await client.get("/api/health", headers=BEARER)).json()["model"] is None
    channel.model_source = lambda: "qwen3-27b"
    assert (await client.get("/api/health", headers=BEARER)).json()["model"] == "qwen3-27b"


async def test_grants_are_listed_read_only_and_say_they_cannot_be_revoked(tmp_path):
    """WEBCH-41 / §5.3b: a fat-thumbed tap is forever, so the least this owes is visibility."""
    _, _, _, client = await _stack(tmp_path)
    body = (await client.get("/api/grants", headers=BEARER)).json()
    assert body["revocable"] is False
    assert "no revoke command" in body["note"]
    assert isinstance(body["grants"], list)


async def test_a_missing_tool_result_says_why_rather_than_implying_it_exists(tmp_path):
    """§4.3: for a cap-truncated result, the output no longer exists ANYWHERE."""
    _, _, _, client = await _stack(tmp_path)
    got = await client.get("/api/tool-results/nope", headers=BEARER)
    assert got.status_code == 404
    assert "no longer exists anywhere" in got.json()["detail"]


# ------------------------------------------------------------------ path confinement (WEBCH-40)

async def test_the_ui_directory_is_realpath_confined(tmp_path):
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<p>hi</p>")
    secret = tmp_path / "secret.txt"
    secret.write_text("PRIVATE")
    (ui / "escape.txt").symlink_to(secret)

    _, _, _, client = await _stack(tmp_path, ui_dir=ui)
    assert (await client.get("/")).text == "<p>hi</p>"
    # A symlink out of the root resolves outside it and is refused; a string-prefix check would
    # have served it.
    assert (await client.get("/escape.txt")).status_code == 404
    assert (await client.get("/../secret.txt")).status_code in (301, 307, 404)
    assert (await client.get("/%2e%2e/secret.txt")).status_code == 404


async def test_the_packaged_reference_page_is_served_by_default(tmp_path):
    _, _, _, client = await _stack(tmp_path)
    body = (await client.get("/")).text
    assert "localharness" in body
    assert "/api/stream" in body, "the page must actually consume the wire it documents"


async def test_replay_refuses_a_path_that_is_not_a_session_log(tmp_path):
    from localharness.channels.mobile.replay import ReplayDriver

    secret = tmp_path / "secrets.env"
    secret.write_text("TOKEN=hunter2")
    with pytest.raises(ValueError):
        ReplayDriver.resolve(str(secret))
    with pytest.raises(ValueError):
        ReplayDriver.resolve(str(tmp_path / "does-not-exist.jsonl"))
    not_a_log = tmp_path / "nope.jsonl"
    not_a_log.write_text('{"hello":"world"}\n')
    with pytest.raises(ValueError):
        ReplayDriver.resolve(str(not_a_log))


# ------------------------------------------------------------------ bind + token (§7)

async def test_a_non_loopback_bind_is_refused_without_an_explicit_override():
    assert auth.check_bind("127.0.0.1") == "127.0.0.1"
    assert auth.check_bind("::1") == "::1"
    with pytest.raises(ValueError) as exc:
        auth.check_bind("0.0.0.0")
    assert "runs shell commands" in str(exc.value)
    assert auth.check_bind("0.0.0.0", allow_unsafe=True) == "0.0.0.0"


async def test_the_token_is_generated_once_stored_0600_and_rotatable(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALHARNESS_HOME", str(tmp_path))
    first, created = auth.load_or_create_token()
    assert created is True and len(first) > 30
    again, created_again = auth.load_or_create_token()
    assert again == first and created_again is False
    path = auth.token_path()
    assert (path.stat().st_mode & 0o777) == 0o600
    assert auth.rotate_token() not in (first, "")
    assert auth.load_or_create_token()[0] != first


async def test_an_event_published_during_the_backfill_is_neither_dropped_nor_duplicated(tmp_path):
    """The off-by-one race that sits next to the reconnect seam (§4.2.3), driven deliberately.

    The composition is subscribe-FIRST, then backfill, then drain with a `seq` de-dup — an order
    that can duplicate but can never drop, which is the safe side. This publishes a new event
    halfway through consuming the backfill, which is precisely the window, and asserts the seam
    serves it exactly once.
    """
    bus, channel, server, _ = await _stack(tmp_path)
    pub = [await bus.publish(Observation(
        agent_id="a", session_id="s1", observation_type="tool_result",
        tool_name="read", tool_call_id=f"c{i}", output=f"o{i}",
    )) for i in range(6)]

    client = channel.attach_client()
    seen: list[int] = []
    served: int | None = None
    injected = False
    async for _, seq, _line in server._backfill("s1", pub[2].seq):
        seen.append(seq)
        served = seq
        if not injected:
            injected = True
            pub.append(await bus.publish(Observation(
                agent_id="a", session_id="s1", observation_type="tool_result",
                tool_name="read", tool_call_id="mid", output="mid",
            )))

    while not client.queue.empty():                    # the SSE loop's own de-dup, applied here
        _, seq, _payload = client.queue.get_nowait()
        if seq is not None and served is not None and seq <= served:
            continue
        seen.append(seq)
        served = seq

    expected = {e.seq for e in pub if e.seq >= pub[2].seq}
    assert seen == sorted(set(seen)), f"duplicated or out of order: {seen}"
    assert set(seen) == expected, f"missing {expected - set(seen)}, extra {set(seen) - expected}"


async def test_connecting_does_not_start_a_cold_model_server(tmp_path):
    """§6.1's guardrail: a phone in a pocket must not be able to spin the GPU.

    A connect is a much weaker signal of intent than a message — a backgrounded page reconnects on
    its own — and bring-up starts a harness-managed model server when one is configured. So the
    connect path pre-warms only when the provider already answers, which is the normal case on a
    warm box and free there. On this machine that is not a style preference: concurrent prefills
    caused a hard system freeze.
    """
    _, channel, server, _ = await _stack(tmp_path)
    channel.session_id = None
    started: list[str] = []
    server.on_first_message = lambda **kw: started.append("bring-up")

    channel._model_reachable = False
    server.channel.probe_model = _fixed(False)        # type: ignore[method-assign]
    await server._maybe_prewarm()
    assert started == [], "a connect started bring-up against a cold model server"

    # ...but an actual message always does, because a human asked for something.
    assert server._ensure_session() is True
    assert started == ["bring-up"]


async def test_connecting_does_prewarm_a_warm_box(tmp_path):
    _, channel, server, _ = await _stack(tmp_path)
    channel.session_id = None
    started: list[str] = []
    server.on_first_message = lambda **kw: started.append("bring-up")
    server.channel.probe_model = _fixed(True)         # type: ignore[method-assign]
    await server._maybe_prewarm()
    assert started == ["bring-up"]


def _fixed(value):
    async def _probe():
        return value
    return _probe


async def test_the_collapse_rule_itemizes_the_measured_tool_mix_on_the_REAL_registry(tmp_path):
    """WEBCH-31/04 against the real thing, not a fake.

    Every other test here builds a stub registry, which proves the plumbing and nothing about the
    rule. The measured corpus says 60.8% of real tool calls MUTATE and `bash_exec` alone is 45.5%
    — so what has to hold is that the actual built-in tools land outside the collapsible
    allowlist. A fake registry cannot tell you that; a real one that grew a new dangerous tool in
    a collapsible group would fail here the day it landed.
    """
    from localharness.channels.mobile.protocol import COLLAPSIBLE_GROUPS
    from localharness.channels.mobile.server import _tool_rows
    from localharness.tools.builtin import register_builtin_tools
    from localharness.tools.registry import ToolRegistry

    registry = ToolRegistry()
    await register_builtin_tools(registry)
    rows = _tool_rows(registry)
    assert rows, "the real registry produced no tools — the walk is reading the wrong buckets"

    itemized = {r["name"] for r in rows if r["group"] not in COLLAPSIBLE_GROUPS}
    assert {"bash_exec", "edit", "write"} <= itemized, (
        f"a mutating built-in fell into a collapsible group; itemized = {sorted(itemized)}"
    )
    # Every destructive tool is itemized, whatever it is called.
    assert {r["name"] for r in rows if r["destructive"]} <= itemized
    assert {"read", "grep", "glob"} <= {r["name"] for r in rows}


async def test_last_event_id_resumes_AFTER_the_event_it_names(tmp_path):
    """The commonest reconnect there is, and it duplicated an event.

    `?from=N` is the page's own cursor and already means "from N inclusive" — it computes it as
    `last_seen + 1`. `Last-Event-ID: N` is the BROWSER's, attached automatically on
    `EventSource`'s auto-reconnect after any wifi blip with no app code involved, and names the
    last event RECEIVED. Treating both as inclusive re-delivered one event on every such
    reconnect — and the client is not idempotent about it: a repeated `Action(tool_call)`
    overwrites the call map, orphaning the first row at "waiting…" forever.

    Invisible to the cold-relaunch test, which sets `?from=`. Found by adversarial review.
    """
    bus, channel, server, _ = await _stack(tmp_path)
    pub = [await bus.publish(Observation(
        agent_id="a", session_id="s1", observation_type="tool_result",
        tool_name="read", tool_call_id=f"c{i}", output=f"o{i}",
    )) for i in range(4)]

    frames = await _read_frames(server, 2, headers={
        "Authorization": f"Bearer {TOKEN}", "Last-Event-ID": str(pub[1].seq),
    })
    seqs = [f[1] for f in frames if f[1] is not None]
    assert pub[1].seq not in seqs, "re-served the event the browser said it already had"
    assert seqs[0] == pub[2].seq

    # ...and an explicit ?from= is still INCLUSIVE, because the page already added the one.
    frames = await _read_frames(server, 2, path=f"/api/stream?from={pub[1].seq}")
    assert [f[1] for f in frames if f[1] is not None][0] == pub[1].seq


async def test_every_response_refuses_to_be_framed(tmp_path):
    """The shell is unauthenticated by design and inert without a token — but `localStorage` is
    scoped to the ORIGIN, not to the frame embedding it. Without a framing rule a malicious page
    can iframe this origin, inherit an enrolled session, and UI-redress BOTH taps of the
    `_always` confirm: defeating by clicks the one control built so a single request cannot write
    a permanent, global, unrevokable grant."""
    _, _, _, client = await _stack(tmp_path)
    for path, headers in (("/", {}), ("/api/health", BEARER), ("/api/nope", BEARER)):
        got = await client.get(path, headers=headers)
        assert got.headers["x-frame-options"] == "DENY", path
        assert "frame-ancestors 'none'" in got.headers["content-security-policy"], path
        assert got.headers["x-content-type-options"] == "nosniff", path
        assert got.headers["referrer-policy"] == "no-referrer", path


async def test_every_memory_verb_failure_is_a_json_500(tmp_path):
    """Each memory route contains its verb call the way the list does: an occupant that raises (or
    predates `origin=`) answers {"error"} 500, never a traceback."""
    async def get(self, name):
        raise RuntimeError("db gone")

    async def edit(self, name, content):  # a pre-`origin` browse: the call itself is a TypeError
        return {"status": "edited", "name": name}

    _, _, _, client = await _stack(tmp_path, runtime={"memory_slot": _fake_slot(get=get, edit=edit)})
    for got, verb in ((await client.get("/api/memory/fact?name=a", headers=BEARER), "get"),
                      (await client.post("/api/memory/edit", json={"name": "a", "content": "b"},
                                         headers=JSON), "edit"),
                      (await client.post("/api/memory/forget", json={"name": "a"}, headers=JSON),
                       "get")):
        assert got.status_code == 500
        assert got.json()["error"].startswith(f"memory {verb} failed")


async def test_a_memory_forget_failure_is_a_json_500(tmp_path):
    async def get(self, name):
        return {"fact": {"name": name}, "history": []}

    async def forget(self, name):
        raise RuntimeError("db gone")

    _, _, _, client = await _stack(tmp_path,
                                   runtime={"memory_slot": _fake_slot(get=get, forget=forget)})
    got = await client.post("/api/memory/forget", json={"name": "a"}, headers=JSON)
    assert got.status_code == 500 and got.json()["error"].startswith("memory forget failed")


# ---------------------------------------------------------------- limits

async def test_a_body_past_the_cap_is_refused_before_it_is_read_to_the_end(tmp_path):
    _, _, server, _ = await _stack(tmp_path)
    pulled: list[int] = []

    class _Request:
        async def stream(self):
            for n in range(100):
                pulled.append(n)
                yield b"x" * 1024

    with pytest.raises(ValueError, match="body too large"):
        await server._body(_Request(), max_bytes=2048)
    assert len(pulled) == 3


async def test_a_logged_line_whose_seq_is_not_a_number_is_skipped(tmp_path):
    bus, _, server, client = await _stack(tmp_path)
    first = await bus.publish(UserMessage(agent_id="a", session_id="s1", content="hi", channel="mobile"))
    with (tmp_path / "sessions" / "s1.jsonl").open("a", encoding="utf-8") as log:
        log.write('{"seq": "9", "event_type": "X"}\n{"seq": true, "event_type": "X"}\n')

    got = await client.get("/api/sessions/s1/events?from=0", headers=BEARER)

    assert [json.loads(row)["seq"] for row in got.text.split("\n")] == [first.seq]
    assert server._log_max_seq("s1") == first.seq


async def test_a_log_longer_than_one_block_is_served_whole_and_in_order(tmp_path, monkeypatch):
    from localharness.channels.mobile import server as server_mod

    monkeypatch.setattr(server_mod, "LOG_BLOCK_LINES", 2)
    bus, _, _, client = await _stack(tmp_path)
    seqs = [(await bus.publish(UserMessage(agent_id="a", session_id="s1", content=str(n),
                                           channel="mobile"))).seq for n in range(5)]

    got = await client.get("/api/sessions/s1/events?from=0", headers=BEARER)

    assert [json.loads(row)["seq"] for row in got.text.split("\n")] == seqs


async def test_the_stream_past_the_client_cap_answers_503_and_registers_nothing(tmp_path):
    from localharness.channels.mobile.channel import MAX_CLIENTS

    _, channel, _, client = await _stack(tmp_path)
    held = [channel.attach_client() for _ in range(MAX_CLIENTS)]
    assert all(h is not None for h in held)

    got = await client.get("/api/stream", headers=BEARER)

    assert got.status_code == 503 and "error" in got.json()
    assert channel.client_count == MAX_CLIENTS
    assert channel.attach_client() is None


async def test_deleting_two_chats_with_one_id_inside_one_second_keeps_all_three_logs(tmp_path, monkeypatch):
    from localharness.channels.mobile import server as server_mod

    monkeypatch.setattr(server_mod.time, "time", lambda: 1_700_000_000.0)
    bus, _, _, client = await _stack(tmp_path)
    await bus.publish(UserMessage(agent_id="a", session_id="s1", content="live", channel="mobile"))
    old = tmp_path / "sessions" / "s0.jsonl"
    for n in range(3):
        old.write_text(json.dumps({"seq": n, "event_type": "UserMessage", "content": f"chat {n}"}) + "\n",
                       encoding="utf-8")
        assert (await client.post("/api/sessions/s0/delete", json={}, headers=JSON)).status_code == 200

    kept = sorted(p.read_text() for p in (tmp_path / "sessions-trash").glob("s0*.jsonl"))
    assert [json.loads(row)["content"] for row in kept] == ["chat 0", "chat 1", "chat 2"]
