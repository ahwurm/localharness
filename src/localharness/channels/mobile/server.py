"""The ASGI app: SSE down, POST up, the static shell, and the auth that holds them.

Why SSE + POST rather than a WebSocket (§4.1, LOCKED). Three rows decided it and the third is
the one that matters:

* **Reconnect** is built into `EventSource`, with `Last-Event-ID` resume in the spec. A socket
  gives you nothing and you hand-roll it every time.
* **The replay buffer already exists on disk** — the bus persists with a monotonic `seq` BEFORE
  delivering — so the cursor is not invented here.
* **Answering a permission ask after a drop.** The answer is a POST carrying `request_id`; it
  does not care which connection delivered the question or whether it still exists. On a socket
  it is tempting to answer on the socket, which couples a human decision to a TCP connection a
  locked phone has already dropped — converting "the owner stepped away" into "the decision was
  lost". An idempotent POST removes that failure mode structurally.

iOS seals it: backgrounded sockets are closed and may not fire `onclose`/`onerror`, so the
client believes it is connected when it is not. MCP's own Streamable HTTP transport is
SSE-down/POST-up for the same reason.

Starlette + uvicorn, not aiohttp and not a hand-rolled h11 loop: the PRD names an ASGI app, ASGI
is what lets the whole surface be driven in-process by `httpx.ASGITransport` with no socket and
no model (which is how every test in `tests/unit/channels/test_web_*.py` runs), and both are
already in the tree as transitive dependencies of `mcp`. They are declared explicitly in the
`mobile` extra anyway — a transitive dependency is not a promise, and this repo has already been
bitten by treating one as though it were.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import itertools
import json
import os
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import structlog
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.responses import StreamingResponse
from starlette.routing import Route

from localharness.config import session_presence
from localharness.core.content import MAX_IMAGE_BYTES, ImageError, image_part
from localharness.core.events import ARTIFACT_ID_RE, ARTIFACT_MIMES
from localharness.core.private_files import open_regular
from localharness.tools.builtin import netguard

from . import auth, push
from .channel import MobileChannel
from .protocol import (
    COLLAPSIBLE_GROUPS,
    FINISH_REASONS_KNOWN,
    NEVER_FIRED_EVENTS,
    PROTOCOL_VERSION,
    TRANSCRIPT_RULES,
    event_schemas,
    frame_schemas,
)

log = structlog.get_logger(__name__)

JSON_CONTENT_TYPE = "application/json"

SIMPLE_CONTENT_TYPES: frozenset[str] = frozenset({
    "text/plain", "application/x-www-form-urlencoded", "multipart/form-data",
})
"""The three content types a cross-origin `<form>` or a `text/plain` `fetch` can send with NO
preflight. Refused outright on every POST — for a verb that can approve a permission or set
`unattended` mode, leaning on the cookie's `SameSite` alone is not the right posture."""

PUSH_REFUSED = "this push address was not accepted"
"""What a phone is told when its endpoint is refused; the reason, which names an address, goes to the log."""

UI_INDEX = "index.html"

PACKAGED_UI_DIR = Path(__file__).parent / "ui"
"""Where the reference page ships. Served from a DIRECTORY, live: the owner edits the file and
pulls to refresh — no server restart, no build step, no bundler (WIN-B). The worker beside it
caches nothing for the same reason, so a restyle reaches an installed phone on the next reload."""

MAX_BODY_BYTES = 1 << 20
"""1 MiB. Sourced from the measured message corpus: the longest real user message is 10,900
characters, so this is two orders of magnitude of headroom for a text verb while still refusing
to buffer something that is not a message at all."""

MAX_MESSAGE_BODY_BYTES = 24 << 20
"""24 MiB, the message route only: up to `MAX_IMAGES` pictures ride as base64 (4/3 the bytes),
so one 20 MiB image (`core.content.MAX_IMAGE_BYTES`) plus its encoding fits. Every other route
keeps `MAX_BODY_BYTES`."""

MAX_IMAGES = 4
"""Pictures per message. A phone composer attaches a handful; more is a batch upload, not a turn."""

KEEPALIVE_S = 15.0
"""Comment-only `: ping` cadence. Derived from the failure it prevents: proxies kill idle
connections at 30-60 seconds, so half of the tightest of those is the margin that still holds if
a proxy is stricter than documented."""

QUEUE_POLL_S = 1.0
"""How long the SSE loop waits on the client queue before checking whether a keepalive is due.

It is a POLL, not a cadence: it exists so a stream with nothing to say still wakes often enough
to notice the keepalive deadline, and it has to be well under `KEEPALIVE_S` or the ping drifts
late. One second is the coarsest value that keeps a 15-second ping inside its own window.
"""

INTENTS: frozenset[str] = frozenset({"auto", "nudge", "queue"})

DEFAULT_MID_TURN_INTENT = "queue"
"""An omitted `intent` on a MID-TURN send means queue, not auto (§4.4.1).

Measured from the router's own source, not assumed: tier-2's LLM fallback runs `permit_wait=30`
plus `timeout=5`, and the budget is their SUM because the classifier shares a capacity-1
inference gate with the very turn it is asking about. So on a phone a message tier-1 does not
confidently classify can spend ~35 seconds in the router and resolve to QUEUE anyway — while
somebody stands on a platform watching a composer that swallowed their message. Bug #92 was
exactly this. Paying a model call and half a minute to reach the answer we would have chosen for
free is the worst available trade. Written down so a later "simplification" back to `auto` does
not silently reintroduce the stall.
"""


SESSION_LIST_CAP = 50
"""How many logs `GET /api/sessions` returns, newest first.

The drawer it feeds is a recency surface on a phone, not an archive browser: fifty rows is
already several screens of thumb-scroll, and each row costs a title scan (below). A box that
outgrows this wants `ls sessions/`, not a longer drawer.
"""

TITLE_SCAN_LINES = 200
"""How deep into a log the title scan reads before giving up on finding a `UserMessage`.

The first user message is normally within the first handful of lines; the cap is there so one
bring-up-heavy or malformed log cannot cost a full-file read per listing row.
"""

TITLE_MAX_CHARS = 100
"""A history row's title is a recognition cue, not the message: one drawer line's worth."""

MATCH_SNIPPET_CHARS = TITLE_MAX_CHARS
"""How much of a matching line `?q=` search returns as the row's snippet.

The snippet serves the same job as the title — recognise the chat, don't read it here — so it
gets the same budget, centred on the hit rather than cut from the front."""

MEMORY_LIST_CAP = 200
"""How many facts `GET /api/memory` returns.

Same philosophy as SESSION_LIST_CAP: the page is a browse-and-edit surface, not an archive
dump — 200 rows is already deep thumb-scroll, and the search box narrows via FTS long before
the cap matters. Ranked by the store's own recency+activation order."""

MEMORY_SNIPPET_CHARS = 140
"""A list row's value preview — recognise the fact, read it on the detail view."""

MEMORY_HISTORY_CAP = 10
"""Versions the detail view returns. Superseded rows are never deleted, but a fact edited
hundreds of times is an audit question for the CLI, not a phone screen."""

MEMORY_OFF = {"error": "memory is off for this session"}
"""What every memory route answers (404) when the session's memory slot is empty (WEBP-03)."""

MEMORY_ASLEEP = {"error": "the chat is asleep — send a message to wake it, then open memory"}
"""What every memory route answers (409) while the session sleeps: the slot is empty because the
store closed with the session, which is not the same fact as memory being off."""

MODEL_LIST_NO_SESSION = "chat asleep — /model list wakes it"

MODEL_LIST_NOT_READY = "chat not ready — {state}"

NO_RESTART_HANDLE = (
    "this server cannot restart the session — a replay serves a finished log, and only the live "
    "runner installs the restart handle"
)

TRASH_DIRNAME = "sessions-trash"
"""Where a deleted chat's log MOVES (never unlinks) — beside `sessions/` in the agent dir.

A one-tap phone gesture must not be able to destroy the only transcript of a conversation;
restoring is `mv` back, emptying the trash is a human's call at a shell. Sibling of the dated
`sessions-archive-*` dirs the clear-all flow used (2026-09-14) — same philosophy, rolling name."""


TOKEN_FRAGMENT_KEY = "t"
"""The URL-FRAGMENT key the enrolment QR carries the app token in: `https://host/#t=<token>`.

§7.3 says the token is never placed in a URL, and this honours the reason that rule exists
rather than its letter. What the rule is about is the query string, which lands in server logs,
in proxy logs and in `Referer` headers. A fragment is sent to no server at all — it never leaves
the browser — and the page below strips it from the address bar the moment it has been read, so
it does not survive into history or a screenshot either. The alternative is hand-typing a
256-bit secret on a phone keyboard, which is the setup step people abandon.
"""

MANIFEST_CONTENT_TYPE = "application/manifest+json"

MANIFEST: dict[str, Any] = {
    "name": "localharness",
    "short_name": "harness",
    "description": "The agent harness on your box, from your phone.",
    "id": "/",
    "scope": "/",
    "start_url": "/",
    # `standalone`, not `browser`: WIN-A is "beats opening ChatGPT", and a thing you reach by
    # unlocking the phone, opening Safari and typing a .ts.net URL has lost that contest before
    # the model is consulted. The competitor is a home-screen icon.
    "display": "standalone",
    "orientation": "portrait",
    # Both are the reference page's ground (`--color-bg` from localharness.dev's theme, the same
    # value its `theme-color` meta carries). They are what iOS paints the splash screen and the
    # surround with BEFORE a line of the page has run, so a mismatch here is a white flash on
    # every cold launch of a dark app.
    "background_color": "#0D0F15",
    "theme_color": "#0D0F15",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
        {"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"},
    ],
}
"""The install identity. Deliberately plain, and the icon is a placeholder meant to be replaced —
drop a new `icon-192.png` / `icon-512.png` into the UI directory and it is done, no build step,
which is the same promise the reference page itself makes (WEBCH-20)."""


SECURITY_HEADERS: dict[str, str] = {
    # THE one that matters here. The shell is served without a credential and is inert without
    # one — but `localStorage` is scoped to the ORIGIN, not to the frame embedding it, so an
    # iframe of this origin inherits an enrolled session wholesale. Both headers, because
    # `frame-ancestors` is the modern rule and `X-Frame-Options` is what an older WebView obeys.
    "X-Frame-Options": "DENY",
    # `frame-ancestors` alone, NOT a `default-src`: the reference page is deliberately one file
    # with inline `<style>` and an inline module, and a `default-src 'self'` would break the very
    # page this serves. `base-uri` and `form-action` are free alongside it and close a `<base>`
    # rewrite and a cross-origin form post.
    "Content-Security-Policy": "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff",
    # The token is never put in a URL, and this keeps any future one out of a referrer anyway.
    "Referrer-Policy": "no-referrer",
}
"""Stamped on EVERY response by :class:`_SecurityHeaders`, the static shell included.

Not on the API alone: the shell is the thing an attacker wants to frame, precisely because it is
the one route that answers without a credential.
"""


class _SecurityHeaders(BaseHTTPMiddleware):
    """Add :data:`SECURITY_HEADERS` to every response, including the streaming one; `/api` is no-store while a chat is private."""

    def __init__(self, app: Any, private: Any = lambda: False) -> None:
        super().__init__(app)
        self._private = private

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        if request.url.path.startswith("/api") and self._private():
            response.headers["Cache-Control"] = ARTIFACT_NO_STORE
        return response


LOG_BLOCK_LINES = 512
"""How many log lines one worker hop reads: a long session log never sits in memory whole, and the
event loop is never held for more than one block."""


def _open_log(path: Path) -> Any:
    """A session log opened to be split on "\\n" alone, as the whole-file read used to."""
    return open(path, encoding="utf-8", errors="replace", newline="\n")


def _is_seq(seq: Any) -> bool:
    """A log line's `seq` when it is a real sequence number; a damaged line's string or bool is not."""
    return isinstance(seq, int) and not isinstance(seq, bool)


def _json(payload: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(payload, status_code=status)


def _unauthorized() -> JSONResponse:
    return _json({"error": auth.UNAUTHENTICATED_ERROR}, status=401)


_SUFFIX_MIMES: dict[str, str] = {s: m for m, s in ARTIFACT_MIMES.items()} | {".jpeg": "image/jpeg"}
"""The artifact route's suffix -> media type: core's allowlist read backwards (PAPI-10)."""
# Chosen only by MobileServer._artifact_policy — the one decision point `--incognito` flips.
ARTIFACT_CACHE_CONTROL = "private, max-age=31536000, immutable"
ARTIFACT_NO_STORE = "no-store"
ARTIFACT_PAGE = 60
LINE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _stem_candidates(root: Path) -> dict[str, list[Path]]:
    """Every entry directly under `root` — any suffix, folders and symlinks included — by stem."""
    groups: dict[str, list[Path]] = {}
    for entry in root.iterdir():
        groups.setdefault(entry.stem, []).append(entry)
    return groups


def _sole_file(entries: list[Path]) -> tuple[Path, str | None] | None:
    """The ONE ambiguity rule, shared by the artifact route and the gallery listing: a stem names an
    artifact only when it names exactly one entry and that entry is a regular file, never a symlink
    (so it cannot leave the root). Answers it with the media type its suffix names (None if off the
    allowlist)."""
    if len(entries) != 1:
        return None
    path = entries[0]
    try:
        if path.is_symlink() or not path.is_file():
            return None
    except OSError:
        return None
    return path, _SUFFIX_MIMES.get(path.suffix)


def _find_artifact(root: Path, artifact_id: str) -> tuple[Path, str | None] | None:
    """The file `<artifact_id>.<suffix>` directly under `root`, by the one ambiguity rule."""
    if not root.is_dir():
        return None
    return _sole_file(_stem_candidates(root).get(artifact_id, []))


class MobileServer:
    """Routes, auth and the SSE loop for one `localharness mobile` process."""

    def __init__(
        self,
        channel: MobileChannel,
        *,
        token: str,
        ui_dir: Optional[Path] = None,
        on_first_message: Optional[Any] = None,
        on_new_session: Optional[Any] = None,
        on_end: Optional[Any] = None,
        replay: Any = None,
        config_dir: Optional[str | Path] = None,
        incognito: bool = False,
    ) -> None:
        self.channel = channel
        self.token = token
        self._cookie_value = auth.get_cookie_value(token)
        self.ui_dir = (ui_dir or PACKAGED_UI_DIR).resolve()
        self.on_first_message = on_first_message
        self.on_new_session = on_new_session
        self.on_end = on_end
        self.replay = replay
        self.config_dir = config_dir
        self.incognito = incognito
        self._bringup_started = False
        self.app = self._build()

    # ------------------------------------------------------------------ auth

    def _authed(self, request: Request, *, post: bool, cookie: bool = True) -> Optional[JSONResponse]:
        """None when the request may proceed, otherwise the refusal.

        Two different checks for two different transports, because `EventSource` cannot send an
        `Authorization` header:

        * **POST** requires `Authorization: Bearer <token>` AND `Content-Type: application/json`.
          Either alone forces a CORS preflight this server answers for no foreign origin, so the
          POST surface is structurally CSRF-safe rather than relying on `SameSite`.
        * **GET** (the stream included) accepts the bearer header or the `SameSite=Strict`
          cookie set at enrolment — a value DERIVED from the token, never the token itself, so a
          service on the same host name that is sent the cookie gains the reads and no verb. A
          presented bearer is judged alone; a route that turns `cookie` off takes the bearer only.
          The token is never placed in a URL — a query string lands in logs and referrers.
        """
        if post:
            ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
            if ctype in SIMPLE_CONTENT_TYPES or ctype != JSON_CONTENT_TYPE:
                return _json({"error": auth.CONTENT_TYPE_ERROR}, status=415)
            ok = auth.constant_time_match(self._bearer(request), self.token)
        else:
            bearer = self._bearer(request)
            ok = (auth.constant_time_match(bearer, self.token) if bearer is not None else
                  (cookie and auth.constant_time_match(
                      request.cookies.get(auth.AUTH_COOKIE), self._cookie_value)))
        return None if ok else _unauthorized()

    @staticmethod
    def _bearer(request: Request) -> Optional[str]:
        header = request.headers.get("authorization") or ""
        scheme, _, value = header.partition(" ")
        return value.strip() if scheme.lower() == "bearer" and value.strip() else None

    async def _body(self, request: Request, max_bytes: int = MAX_BODY_BYTES) -> dict:
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("body too large")
            chunks.append(chunk)
        raw = b"".join(chunks)
        if not raw:
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("body must be a JSON object")
        return parsed

    # ------------------------------------------------------------------ routes

    def _build(self) -> Starlette:
        """Routes, plus the headers that keep the unauthenticated shell from being weaponised.

        `SECURITY_HEADERS` is not decoration. The static page is served without a credential and
        argued inert — every `/api` route refuses an unauthenticated caller — but the enrolled
        token lives in `localStorage`, which is scoped to the ORIGIN, not to whatever frames it.
        Without a framing rule, a malicious page the owner's browser happens to visit can iframe
        this origin, inherit an enrolled session, and UI-redress BOTH taps of the `_always`
        confirm — defeating by clicks the one control built specifically so a single request
        cannot write a permanent, global, unrevokable grant. Found by an adversarial review, not
        by the tests.
        """
        routes = [
            Route("/api/auth/enroll", self.enroll, methods=["POST"]),
            Route("/api/stream", self.stream, methods=["GET"]),
            Route("/api/health", self.health, methods=["GET"]),
            Route("/api/model", self.model_list, methods=["GET"]),
            Route("/api/protocol", self.protocol, methods=["GET"]),
            Route("/api/schema", self.schema, methods=["GET"]),
            Route("/api/tools", self.tools, methods=["GET"]),
            Route("/api/grants", self.grants, methods=["GET"]),
            Route("/api/permissions", self.permissions, methods=["GET"]),
            Route("/api/permissions/{request_id}/answer", self.answer, methods=["POST"]),
            Route("/api/pending/{pending_id}/{verb}", self.pending, methods=["POST"]),
            Route("/api/bringup/abort", self.abort_bringup, methods=["POST"]),
            Route("/api/push/key", self.push_key, methods=["GET"]),
            Route("/api/push/subscribe", self.push_subscribe, methods=["POST"]),
            # Before the catch-all, and a ROUTE rather than a file, because an authenticated
            # caller gets a `start_url` that pairs the installed app (see `manifest`).
            Route("/manifest.webmanifest", self.manifest, methods=["GET"]),
            Route("/api/tool-results/{eviction_id}", self.tool_result, methods=["GET"]),
            Route("/api/artifacts", self.artifact_list, methods=["GET"]),
            Route("/api/artifacts/{plugin}/{artifact_id}", self.artifact, methods=["GET"]),
            Route("/api/incognito", self.set_incognito, methods=["POST"]),
            Route("/api/sessions", self.sessions, methods=["GET"]),
            Route("/api/sessions/new", self.new_session, methods=["POST"]),
            Route("/api/sessions/end", self.end_session, methods=["POST"]),
            Route("/api/sessions/{session_id}/events", self.events, methods=["GET"]),
            Route("/api/sessions/{session_id}/delete", self.delete_session, methods=["POST"]),
            # Memory is query/body-addressed, never path-addressed: fact names carry '/'
            # ("schema/cluster/9aef296b"), which a path param cannot survive.
            Route("/api/memory", self.memory_list, methods=["GET"]),
            Route("/api/memory/fact", self.memory_fact, methods=["GET"]),
            Route("/api/memory/edit", self.memory_edit, methods=["POST"]),
            Route("/api/memory/forget", self.memory_forget, methods=["POST"]),
            Route("/api/sessions/{session_id}/message", self.message, methods=["POST"]),
            Route("/api/sessions/{session_id}/cancel", self.cancel, methods=["POST"]),
            Route("/api/sessions/{session_id}/mode", self.mode, methods=["POST"]),
            Route("/api/sessions/{session_id}/command", self.command, methods=["POST"]),
            Route("/{path:path}", self.static, methods=["GET"]),
        ]
        return Starlette(routes=routes, middleware=[Middleware(_SecurityHeaders, private=lambda: self.channel.bringup_private)])

    # ------------------------------------------------------------------ static

    async def static(self, request: Request) -> Response:
        """Serve the UI directory, realpath-confined (WEBCH-40).

        The shell itself is served without a credential and is INERT without one: every `/api`
        route below refuses an unauthenticated caller, so reaching this port still is not a
        shell. It is served openly because the alternative — a token in the URL of the page that
        bootstraps enrolment — is exactly what §7.3 refuses to do.

        Confinement is this method's own, not `StaticFiles`': both sides are resolved, so a
        symlink inside the UI directory pointing at `/etc/passwd` resolves outside the root and
        is refused where a string-prefix check would have served it.
        """
        rel = request.path_params.get("path") or ""
        if not rel or rel.endswith("/"):
            rel = f"{rel}{UI_INDEX}"
        target = auth.confine(self.ui_dir, rel)
        if target is None or not target.is_file():
            return PlainTextResponse("not found", status_code=404)
        # `no-cache` means REVALIDATE, not "don't store": with the ETag FileResponse already
        # sends, an unchanged page is a 304 and costs nothing. Without this header there is NO
        # policy at all, and iOS applies heuristic caching to the installed app's shell — which
        # is how the owner spent a night hard-refreshing to see fixes that were already live
        # (2026-09-15, "very weird spot where i have to hard refresh to see the intended ui").
        return FileResponse(target, headers={"Cache-Control": "no-cache"})

    async def enroll(self, request: Request) -> Response:
        """Trade the app token for the cookie `EventSource` can carry: `lh_mobile_get`, a GET-only
        value derived from the token, `SameSite=Strict`, `HttpOnly`, `Secure`, scoped to `/api`.

        Bearer-authenticated like every POST. The page enrols on every load and once more when its
        stream is refused, so a phone paired before the derived cookie existed sheds the old one
        (0.16's cookie, which WAS the token, cleared here) without a tap. `Secure` stays
        unconditional: behind `tailscale serve` this process cannot see the phone's scheme.
        """
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        response = _json({"status": "enrolled", "protocol_version": PROTOCOL_VERSION})
        response.set_cookie(
            auth.AUTH_COOKIE, self._cookie_value,
            httponly=True, samesite="strict", secure=True, path=auth.COOKIE_PATH,
        )
        response.delete_cookie(auth.LEGACY_AUTH_COOKIE, path="/", secure=True, httponly=True,
                               samesite="strict")
        return response

    # ------------------------------------------------------------------ the stream

    async def stream(self, request: Request) -> Response:
        """Backfill from the session log, then tail live, de-duplicating on `seq` at the seam.

        The composition, and why it is in this order (§4.2.3):

        1. **Attach the live client FIRST.** Everything published from this instant is buffered
           for it. Backfilling first would leave a window in which an event is in neither half.
        2. **Stream the per-session file** from the cursor. Read DIRECTLY, not through
           `bus.replay()` — that reads the per-AGENT `bus-events.jsonl`, every session that agent
           has ever run, and filters in Python afterwards, which on a corpus already at 12 MB
           makes every reconnect an O(agent-lifetime) scan. `replay_and_resubmit()` is worse
           still and is deliberately NOT used: it re-delivers history to EVERY current subscriber
           of that type, so catching one phone up would hand a simultaneously-attached terminal a
           pile of events it already rendered.
        3. **Drain the live buffer**, skipping anything whose `seq` the backfill already served.

        The order can duplicate but can never drop, and the `seq` de-dup removes the duplicates.
        That is the safe side of the off-by-one this seam has sitting next to it.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        cursor = self._cursor(request)
        await self._maybe_prewarm(request.query_params.get("private") == "1")
        client = self.channel.attach_client()
        if client is None:
            return _json({"error": "too many connected clients"}, status=503)
        return StreamingResponse(
            self._sse(client, cursor),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-store",
                # Nginx and friends buffer text/event-stream by default, which turns a live
                # stream into one long pause followed by everything at once.
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @staticmethod
    def _cursor(request: Request) -> Optional[int]:
        """The client's resume point, normalised to "the first seq I still want".

        Two sources, and **they do not mean the same thing** — which is the whole reason this is
        a function rather than one `int()` call:

        * `?from=N` is the client's own explicit request and already means "from N inclusive":
          the page computes it as `last_seen + 1`.
        * `Last-Event-ID: N` is the BROWSER's, attached automatically on `EventSource`'s own
          auto-reconnect, and names the last event it RECEIVED. Serving from N would re-deliver
          it — one duplicated event on every ordinary wifi blip, with no app code involved.

        So the header is advanced by one and the query parameter is not. Getting this wrong is
        invisible in the cold-relaunch test everyone writes (which sets `?from=`) and shows up
        only on the commonest reconnect there is.

        `?from=` wins when both are present: a cold relaunch is the case that matters — iOS
        reclaims the page and `EventSource`'s own resume state goes with it — so the cursor the
        client persisted to `localStorage` is the authoritative one (WEBCH-42).
        """
        raw = request.query_params.get("from")
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                pass
        header = request.headers.get("last-event-id")
        if header is not None:
            try:
                return int(header) + 1
            except (TypeError, ValueError):
                pass
        return None

    async def _sse(self, client: Any, cursor: Optional[int]) -> AsyncIterator[bytes]:
        served_upto: Optional[int] = None
        try:
            sid = self.channel.session_id
            before_hello = await asyncio.to_thread(self._log_max_seq, sid) if cursor is not None and sid else None
            hello = await self.channel.hello(client, cursor)
            if self.replay is not None:
                hello = hello.model_copy(update={"synthetic": True})
            yield _frame(hello.frame_type, None, hello.model_dump_json())

            backfill_sid = self.channel.session_id
            if cursor is not None and self.channel.session_id:
                async for name, seq, payload in self._backfill(self.channel.session_id, cursor):
                    served_upto = seq if seq is not None else served_upto
                    if name == "ModelSwitched" and hello.model and before_hello is not None and seq <= before_hello:
                        continue  # older than the model Hello just named; replaying it would put the pill back
                    yield _frame(name, seq, payload)
                # The gap check gets the LOG's ceiling, never `served_upto`: a caught-up client
                # reconnects with a cursor past the log's last row (the NORMAL case — cursors
                # are bus-wide, the log is per-session, and any subagent interleave advances
                # the bus past the session's newest row), the backfill serves nothing, and a
                # None `served_upto` read as "log empty" — a full-session GAP banner over
                # events all safely on disk (2026-09-15, live: from_seq=0 three times, every
                # one false).
                gap = self.channel.gap_against_log(
                    self.channel.session_id,
                    await asyncio.to_thread(self._log_max_seq, self.channel.session_id),
                )
                if gap is not None:
                    log.error("mobile_replay_gap", from_seq=gap.from_seq, to_seq=gap.to_seq)
                    yield _frame(gap.frame_type, None, gap.model_dump_json())

            if self.channel.bringup is not None:
                yield _frame(
                    self.channel.bringup.frame_type, None, self.channel.bringup.model_dump_json()
                )

            last_ping = time.monotonic()
            while True:
                try:
                    name, seq, payload = await asyncio.wait_for(
                        client.queue.get(), timeout=QUEUE_POLL_S
                    )
                except asyncio.TimeoutError:
                    now = time.monotonic()
                    if now - last_ping >= KEEPALIVE_S:
                        last_ping = now
                        # A comment, not a frame: it keeps proxies from killing an idle
                        # connection at 30-60s and is invisible to `EventSource`.
                        yield b": ping\n\n"
                    continue
                if seq is not None:
                    if served_upto is not None and seq <= served_upto:
                        # The de-dup guards the backfill/live seam of ONE session's seq line —
                        # and seq lines RESTART when a new chat swaps the bus (2026-09-15,
                        # live: a phone holding yesterday's cursor watched frames arrive while
                        # every event of the fresh session was eaten right here). A row from a
                        # different session than the one backfilled is not a duplicate of that
                        # backfill, whatever its seq number says. Parsing only on the drop
                        # path keeps the common case free.
                        try:
                            row_sid = json.loads(payload).get("session_id")
                        except (ValueError, TypeError):
                            row_sid = None
                        if row_sid == backfill_sid:
                            continue  # the backfill already served it — the seam's de-dup
                    served_upto = seq
                    client.last_seq = seq
                yield _frame(name, seq, payload)
        except asyncio.CancelledError:
            raise
        finally:
            self.channel.detach_client(client)

    async def _backfill(self, session_id: str, from_seq: int) -> AsyncIterator[tuple]:
        """Stream the per-session JSONL from `from_seq`, verbatim, skipping torn lines."""
        path = self._session_log(session_id)
        if path is None or not path.exists():
            return
        try:
            fh = await asyncio.to_thread(_open_log, path)
        except OSError:
            return
        try:
            while True:
                block = await asyncio.to_thread(lambda: list(itertools.islice(fh, LOG_BLOCK_LINES)))
                if not block:
                    break
                for raw in block:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a torn line is skipped, exactly as bus.replay() does
                    if not isinstance(data, dict):
                        continue
                    seq = data.get("seq")
                    if not _is_seq(seq) or seq < from_seq:
                        continue
                    yield data.get("event_type") or "Event", seq, line
        finally:
            fh.close()

    def _session_log(self, session_id: str, *, private: bool = True) -> Optional[Path]:
        if self.replay is not None:
            return self.replay.path
        if private and self.channel._private_dir is not None:
            held = auth.confine(self.channel._private_dir, f"{session_id}.jsonl")
            if held is not None and held.exists():
                return held
        base = self.channel._session_dir
        if base is None:
            return None
        # The id comes off the wire, and `{id}.jsonl` under sessions/ is the only shape it may
        # ever name — confined exactly as the static route confines its paths (WEBCH-40).
        return auth.confine(base, f"{session_id}.jsonl")

    def _log_max_seq(self, session_id: str) -> Optional[int]:
        """The highest seq the session log actually holds, cursor-independent."""
        path = self._session_log(session_id)
        if path is None or not path.exists():
            return None
        best: Optional[int] = None
        try:
            fh = _open_log(path)
        except OSError:
            return None
        with fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                seq = data.get("seq")
                if _is_seq(seq) and (best is None or seq > best):
                    best = seq
        return best

    async def _maybe_prewarm(self, private: bool = False) -> None:
        """Opening the app IS the signal — for a live session, and for a replay (LOCKED, §6.1).

        ACP cannot know a user is coming until they submit a prompt; this channel can, because it
        has a connect event the others lack. So a client connecting begins bring-up in the
        background immediately and by the time a thumb has finished typing the session is usually
        already up. The single cheapest thing that serves WIN-A.

        **But a phone in a pocket must not be able to spin the GPU.** A connect is a much weaker
        signal of intent than a message — a backgrounded page reconnects on its own — and bring-up
        will start a harness-managed model server if one is configured. So the connect path
        pre-warms ONLY when the provider already answers its probe, which is the normal case on a
        warm box and costs nothing there. A cold server waits for an actual message, where a human
        has demonstrably asked for something. `POST .../message` goes through `_ensure_session`,
        which has no such condition.

        The replay case uses the same signal for a different reason, found by driving the real
        command: starting the playback when the SERVER starts means a browser opened a few
        seconds later has already missed the opening of the session it came to watch — and "edit,
        refresh, watch it again" is the entire development loop `--replay` exists for.
        """
        if self.replay is not None:
            self.replay.start()
            return
        if self._bringup_started or self.on_first_message is None:
            return
        if self.channel.session_id is not None:
            return
        if self.channel.private is not None and self.channel.private != private:
            return
        if self.channel.asleep:
            # A sleeping thread wakes on a message, never on a connect: a backgrounded page
            # reconnects on its own, and the point of sleeping was that nobody's pocket keeps
            # the box busy.
            return
        if await self.channel.probe_model() is not True:
            log.info("mobile_prewarm_skipped", reason="provider not answering; waiting for a message")
            return
        self._bringup_started = True
        self.on_first_message(private=private)

    # ------------------------------------------------------------------ read verbs

    async def health(self, request: Request) -> Response:
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        await self.channel.probe_model()
        return _json({
            "protocol_version": PROTOCOL_VERSION,
            "model_state": self.channel.model_state(),
            "model": self.channel.model_label(),
            "session_id": self.channel.session_id,
            "agent_id": self.channel.agent_id,
            "session_live": self.channel.session_id is not None,
            "private": self.channel.bringup_private,
            "asleep_session_id": self.channel.asleep_session_id,
            "turn_in_progress": self.channel._turn_running,
            "mode": getattr(self.channel._gate, "mode", None),
            "clients": self.channel.client_count,
            "replay": self.replay is not None,
            "push_enrolled": await asyncio.to_thread(self._push_enrolled),
            # WEBCH-29. The bring-up warning is one line on the wire and therefore invisible to a
            # phone that connected afterwards; this is the same fact as state, which a client
            # arriving at any time can read.
            # Re-scanned per request, not snapshotted at bring-up: the first session would
            # otherwise report an empty list forever, however many joined it afterwards.
            "other_sessions": session_presence.summary(
                await asyncio.to_thread(self.channel.live_co_tenants)),
        })

    def _push_enrolled(self) -> int:
        """How many devices would buzz. The page uses it to tell "notifications are on" from
        "notifications are on, on some other phone"."""
        try:
            return len(push.SubscriptionStore(self.config_dir).all())
        except Exception:  # noqa: BLE001 — health must answer even when push is broken
            return 0

    async def protocol(self, request: Request) -> Response:
        """The contract, served from the same places the code reads it from.

        `commands[]` comes from the REPL's own slash table, read live (plugin rows included), and
        `modes[]` from the gate's own mode list, rather than being hardcoded here: a one-thumb mode
        chip or command menu that duplicates those lists client-side is exactly the drift the
        generated event schema exists to prevent. Terminal-only rows (`/plugins`) are left out: the
        phone cannot run them.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        from localharness.agent.gate import MODE_STRICTNESS
        from localharness.cli.slash_commands import all_rows

        return _json({
            "protocol_version": PROTOCOL_VERSION,
            "screens": self._screens(),
            "events": [
                {"name": name, "never_fires": name in NEVER_FIRED_EVENTS}
                for name in sorted(event_schemas())
            ],
            "sse_only": sorted(frame_schemas()),
            "verbs": [
                {"method": m, "path": p, "note": n} for m, p, n in _VERBS
            ],
            "commands": [{"name": r.name, "description": r.description} for r in all_rows()
                         if not r.terminal_only],
            "modes": sorted(MODE_STRICTNESS, key=lambda m: MODE_STRICTNESS[m]),
            "intents": sorted(INTENTS),
            "default_mid_turn_intent": DEFAULT_MID_TURN_INTENT,
            "collapsible_groups": list(COLLAPSIBLE_GROUPS),
            "finish_reasons_known": list(FINISH_REASONS_KNOWN),
            "transcript_rules": list(TRANSCRIPT_RULES),
        })

    async def schema(self, request: Request) -> Response:
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        return _json({
            "protocol_version": PROTOCOL_VERSION,
            "events": event_schemas(),
            "sse_only": frame_schemas(),
        })

    async def tools(self, request: Request) -> Response:
        """The live registry: name → group, destructive.

        The client keys its "never collapse this" rule off `group` — not a hardcoded tool list
        and not the dead `risk_level`, which is null on every `Action` ever recorded — so a
        newly-added dangerous tool cannot silently start collapsing.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        return _json({
            "collapsible_groups": list(COLLAPSIBLE_GROUPS),
            "tools": _tool_rows(self.channel._tool_registry),
        })

    async def grants(self, request: Request) -> Response:
        """What have I permanently allowed? (§5.3b)

        Read-only. `allow_always` writes to the global grant store keyed by workspace realpath,
        never expires, and has NO revoke command — so the least this endpoint owes is making the
        consequences visible from the phone. Revocation itself stays out of scope, named rather
        than buried in YAML.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        from localharness.config.grants import GrantStore

        try:
            store = GrantStore()
            data = store._load()
        except Exception as exc:  # noqa: BLE001
            return _json({"error": f"could not read the grant store: {exc}", "grants": []})
        rows: list[dict] = []
        for workspace, block in (data or {}).items():
            if not isinstance(block, dict):
                continue
            for kind in ("grants", "refusals"):
                for record in block.get(kind) or []:
                    if isinstance(record, dict):
                        rows.append({"workspace": workspace, "kind": kind, **record})
        return _json({
            "path": str(GrantStore().path),
            "revocable": False,
            "note": "grants are global, keyed by workspace realpath, and never expire. There is "
                    "no revoke command — edit the file to remove one.",
            "grants": rows,
        })

    async def permissions(self, request: Request) -> Response:
        """Everything awaiting a human, as STATE: `{blocking, parked}`.

        Both halves, deliberately. Without `parked`, a cold client would have to fold every
        `PermissionStaged` not yet matched by a `PermissionResolved` out of the whole session log
        by hand.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        from localharness.agent.card import parked_text

        gate = self.channel._gate
        parked = []
        for pending in list(getattr(gate, "pending", {}).values()):
            parked.append({
                "id": pending.id,
                "rendering": parked_text(pending),
                "agent_label": pending.agent_label,
                "session_id": pending.session_id,
                "created_at": pending.created_at,
                "tool_name": getattr(pending.request, "tool_name", ""),
                "klass": getattr(pending.request, "klass", ""),
            })
        return _json({"blocking": self.channel.open_asks(), "parked": parked})

    async def tool_result(self, request: Request) -> Response:
        """A ContentStore-evicted body, live session only.

        Explicitly NOT a general "tap for the full output": `Observation.output` is already
        bounded by the registry's `result_size_cap_chars`, and beyond that cap the full body is
        not on the bus AT ALL. The ContentStore is in-process, cleared on restart, and holds only
        bodies bulky enough to have been evicted for context-window reasons. So when there is
        nothing, this says why rather than implying the data exists somewhere.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        eviction_id = request.path_params["eviction_id"]
        store = getattr(getattr(self.channel._agent_loop, "_context_manager", None), "store", None)
        body = None
        if store is not None:
            try:
                body = store.get(eviction_id)
            except Exception:  # noqa: BLE001
                body = None
        if body is None:
            return _json({
                "error": "no stored body for that id",
                "detail": "the ContentStore holds only results EVICTED for context-window "
                          "reasons, in this process, since the last restart. A result truncated "
                          "at the registry's size cap no longer exists anywhere — "
                          "`original_length` records what was lost.",
            }, status=404)
        return _json({"eviction_id": eviction_id, "body": body})

    def _artifact_policy(self) -> tuple[dict[str, Path], str, bool]:
        """The roots served (only those bound this session), the artifact route's Cache-Control, and whether the gallery listing exists; incognito or a private chat turns the last two off."""
        roots, private = self.channel.artifact_roots(), self.incognito or self.channel.bringup_private
        return (roots, ARTIFACT_NO_STORE if private else ARTIFACT_CACHE_CONTROL,
                bool(roots) and not private)

    def _screens(self) -> dict[str, Any]:
        """The drawer's screens; `incognito` is the switch itself, off in a private chat unless turned on."""
        _, _, pictures = self._artifact_policy()
        return {"memory": self._browse() is not None, "pictures": pictures, "incognito": self.incognito}

    async def set_incognito(self, request: Request) -> Response:
        """The drawer's Incognito switch, for this server process (a WRITER of the flag;
        `_artifact_policy` stays its only reader). Turning it on also tells the browser to drop
        this origin's HTTP cache, so pictures already on the phone go too."""
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        try:
            body = await self._body(request)
        except (ValueError, json.JSONDecodeError) as exc:
            return _json({"error": str(exc)}, status=400)
        on = body.get("on")
        if not isinstance(on, bool):
            return _json({"error": "body needs {on: true|false}"}, status=400)
        self.incognito = on
        got = _json({"on": on, "screens": self._screens()})
        if on:
            got.headers["Clear-Site-Data"] = '"cache"'
        return got

    async def artifact(self, request: Request) -> Response:
        """One file a plugin produced (PAPI-10). Authenticated like every GET (the cookie lets a
        same-origin <img> load with no token in any URL); only for a plugin that is ON this session
        and whose root core computed and accepted — anything else 404s before any filesystem access;
        only a core-minted id; only the core media-type allowlist (else 415); realpath-confined; an
        id names one immutable file, so it is cached as immutable."""
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        roots, cache_control, _ = self._artifact_policy()
        root = roots.get(request.path_params.get("plugin") or "")
        artifact_id = request.path_params.get("artifact_id") or ""
        if root is None or not ARTIFACT_ID_RE.fullmatch(artifact_id):
            return PlainTextResponse("not found", status_code=404)
        found = _find_artifact(root, artifact_id)
        if found is None:
            return PlainTextResponse("not found", status_code=404)
        path, mime = found
        if mime not in ARTIFACT_MIMES:
            return PlainTextResponse("unsupported media type", status_code=415)
        return FileResponse(path, media_type=mime, headers={"Cache-Control": cache_control})

    async def artifact_list(self, request: Request) -> Response:
        """The gallery: artifact ids across this session's bound roots, newest first, ARTIFACT_PAGE per
        page (`?before=<id>` for older). Files directly under each root only; core-minted stem, an
        allowlisted suffix; listed exactly when the artifact route would serve it (`_sole_file`). Answers plugin, id, mime, bytes — never a path. One listing per request,
        nothing on the chat path."""
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        roots, _, listing = self._artifact_policy()
        if not listing:
            return PlainTextResponse("not found", status_code=404)
        before = request.query_params.get("before") or ""
        if before and not ARTIFACT_ID_RE.fullmatch(before):
            return _json({"error": "before must be an artifact id"}, status=400)
        found: list[tuple[str, str, Path, str]] = []
        for plugin, root in roots.items():
            try:
                groups = _stem_candidates(root) if root.is_dir() else {}
            except OSError:  # an unreadable root lists nothing, the others still answer
                continue
            for stem, entries in groups.items():
                hit = _sole_file(entries) if ARTIFACT_ID_RE.fullmatch(stem) else None
                if hit is not None and hit[1] in ARTIFACT_MIMES:
                    found.append((stem, plugin, *hit))
        found.sort(key=lambda f: (f[0], f[1]), reverse=True)
        if before:
            found = [f for f in found if f[0] < before]
        items = []
        for artifact_id, plugin, entry, mime in found[:ARTIFACT_PAGE]:
            try:
                size = entry.stat().st_size
            except OSError:
                continue
            items.append({"plugin": plugin, "id": artifact_id, "mime": mime, "bytes": size})
        return _json({"items": items, "truncated": len(found) > ARTIFACT_PAGE})

    async def sessions(self, request: Request) -> Response:
        """The history list: every top-level session log on disk, newest first (the drawer behind ☰).

        Reading is free, exactly as `events` below — no session, no GPU, no bring-up. `title`
        is the first `UserMessage` in the log, because "what did I ask" is how a human
        recognises a conversation; a log whose scan finds none gets null and the client
        falls back to the id.

        Worker (subagent) logs are hidden: `_ParentIdBus` stamps `parent_id` on every event a
        child publishes, so a log whose first parseable event carries one is a worker's
        transcript, not a chat — a row nobody would ever select into, wearing a UUID for a
        title (a worker never receives a `UserMessage`). The log itself stays on disk and
        `GET /api/sessions/{id}/events` still replays it by id.

        `?q=` filters to chats where the text matches what was SAID — `UserMessage.content`
        and `TaskComplete.summary`, the same two sources the digest renders — case-insensitive
        substring, and each hit row carries a `match` snippet centred on the hit. A search
        reads every log in full (the title scan's line cap would make it a search that lies
        about older or longer chats), still newest-first and capped at the same row count.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        q = (request.query_params.get("q") or "").strip().lower()

        def scan() -> tuple[list[dict], Optional[str]]:
            if self.replay is not None:
                files = [self.replay.path] if self.replay.path.exists() else []
            else:
                base = self.channel._session_dir
                if base is None:
                    return [], ("no log directory yet — it binds when the first session "
                                "comes up, so a cold box has no history to list")
                if not base.is_dir():
                    return [], None
                files = sorted(base.glob("*.jsonl"),
                               key=lambda p: p.lstat().st_mtime, reverse=True)
            rows: list[dict] = []
            # No files[:SESSION_LIST_CAP] pre-slice: worker logs are skipped below for the
            # cost of one parsed line each, and pre-slicing would let them eat drawer slots.
            for path in files:
                if len(rows) >= SESSION_LIST_CAP:
                    break
                title: Optional[str] = None
                match: Optional[str] = None
                worker: Optional[bool] = None  # decided by the first parseable event only
                try:
                    # a clone names these files
                    with os.fdopen(open_regular(path, nofollow=True), encoding="utf-8", errors="replace") as fh:
                        for lineno, raw in enumerate(fh):
                            if not q and lineno >= TITLE_SCAN_LINES:
                                break
                            if title is not None and (match is not None or not q):
                                break
                            try:
                                data = json.loads(raw)
                            except json.JSONDecodeError:
                                continue  # a torn line is skipped, exactly as _backfill does
                            if not isinstance(data, dict):
                                continue
                            if worker is None:
                                worker = bool(data.get("parent_id"))
                                if worker:
                                    break  # a subagent transcript, not a chat — hide it
                            kind = data.get("event_type")
                            text = ""
                            if kind == "UserMessage":
                                text = (data.get("content") or "").strip()
                                if title is None:
                                    title = text[:TITLE_MAX_CHARS] or None
                            elif q and kind == "TaskComplete":
                                text = (data.get("summary") or "").strip()
                            if q and match is None and text:
                                hit = text.lower().find(q)
                                if hit >= 0:
                                    start = max(0, hit - MATCH_SNIPPET_CHARS // 4)
                                    match = (("…" if start else "")
                                             + text[start:start + MATCH_SNIPPET_CHARS])
                    stat = path.stat()
                except OSError:
                    continue  # deleted between glob and read: a listing must not 500 over it
                if worker or (q and match is None):
                    continue
                row = {
                    "session_id": path.stem,
                    "title": title,
                    "modified_unix": stat.st_mtime,
                    "size_bytes": stat.st_size,
                    "live": path.stem == self.channel.session_id,
                }
                if match is not None:
                    row["match"] = match
                rows.append(row)
            return rows, None

        listed, note = await asyncio.to_thread(scan)
        return _json({"sessions": listed, "note": note})

    async def events(self, request: Request) -> Response:
        """Replay/backfill off disk. Reading is always free — it needs nothing live.

        Stated explicitly because the obvious implementation of "tap a chat" wires it to the
        expensive path, which would make idle curiosity cost you a running turn.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        session_id = request.path_params["session_id"]
        try:
            from_seq = int(request.query_params.get("from") or 0)
        except (TypeError, ValueError):
            from_seq = 0
        rows = [line async for _, _, line in self._backfill(session_id, from_seq)]
        return Response(
            "\n".join(rows), media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store"},
        )

    async def delete_session(self, request: Request) -> Response:
        """The drawer row's ✕. "Delete" MOVES the log to `sessions-trash/`, never unlinks.

        The LIVE chat is refused: ending it is the + button's job, and a row able to end the
        conversation it belongs to is a stray-thumb hazard (the bring-up-abort incident,
        2026-09-14, was exactly one). Refused in replay — that server serves one finished log
        read-only.
        """
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        session_id = request.path_params["session_id"]
        if self.replay is not None:
            return _json({"error": "a replay serves one finished log, read-only"}, status=409)
        if session_id == self.channel.session_id:
            return _json({"error": "this chat is live — end it with the + button first, "
                                   "then delete it"}, status=409)
        path = self._session_log(session_id, private=False)
        if path is None or not path.exists():
            return _json({"error": "no log with that id"}, status=404)
        # The sleeping chat is this log's thread, on disk beside it: deleting the chat discards
        # the thread too, or the next message would resume a conversation the drawer no longer
        # shows. Checked against the file, not the channel: the file may predate this process.
        from localharness.cli.session_resume import asleep_path, sleeping_sitting

        asleep = asleep_path(self.channel.session_dir) if self.channel.session_dir else None
        if asleep is not None and sleeping_sitting(asleep) == session_id:
            asleep.unlink(missing_ok=True)
            self.channel.clear_sleep()

        def _move() -> None:
            trash = path.parent.parent / TRASH_DIRNAME
            trash.mkdir(parents=True, exist_ok=True)
            target = trash / path.name
            stamp, n = int(time.time()), 0
            while target.exists():  # the same id deleted twice (restored between): keep every one
                target = trash / f"{path.stem}-{stamp}{f'-{n}' if n else ''}{path.suffix}"
                n += 1
            path.rename(target)

        try:
            await asyncio.to_thread(_move)
        except OSError as exc:
            return _json({"error": f"could not move the log to trash: {exc}"}, status=500)
        return _json({"status": "deleted",
                      "note": f"the log moved to {TRASH_DIRNAME}/ — restorable at a shell"})

    # ------------------------------------------------------------------ memory (owner ask
    # 2026-09-16: "make our memory easier to edit within the app"). Everything goes through the
    # session's memory slot's browse API (WEBP-03) — the session's own store behind it, the same
    # object the memory tools write through — so edits supersede with history and read-back
    # verification, and this file never imports memory code. An empty slot answers 404.

    def _browse(self) -> Any:
        """The memory screen's only path to memory: the session's slot (WEBP-03). None when the slot
        is empty or its occupant offers no browse API — the routes then answer `_memory_closed`."""
        slot = self.channel.memory_slot()
        return slot.browse() if slot.occupied else None

    def _memory_closed(self) -> JSONResponse:
        """No store behind the slot: the chat is asleep (a message wakes it) or memory is off."""
        if self.channel.asleep:
            return _json(MEMORY_ASLEEP, status=409)
        return _json(MEMORY_OFF, status=404)

    async def model_list(self, request: Request) -> Response:
        """The REPL's model list as data; bearer only, and it never starts a session."""
        refusal = self._authed(request, post=False, cookie=False)
        if refusal is not None:
            return refusal
        resolver = self.channel._model_list_resolver
        if resolver is None:
            if self.channel.asleep:
                return _json({"error": MODEL_LIST_NO_SESSION, "asleep": True}, status=503)
            state = self.channel.model_state()
            return _json({"error": MODEL_LIST_NOT_READY.format(state=state), "asleep": False}, status=503)
        from localharness.cli.model_switch import MODEL_UNAVAILABLE

        try:
            return _json(await resolver())
        except Exception as exc:
            log.warning("mobile_model_list_failed", error_type=type(exc).__name__)
            return _json({"error": MODEL_UNAVAILABLE, "asleep": False}, status=503)

    async def memory_list(self, request: Request) -> Response:
        """The memory page's list: active facts, store-ranked; `?q=` narrows via the store's FTS."""
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        b = self._browse()
        if b is None:
            return self._memory_closed()
        from localharness.plugins.api import BrowseQuery

        q = (request.query_params.get("q") or "").strip()
        try:
            rows = await b.search(BrowseQuery(text=q, min_confidence=0.0, limit=MEMORY_LIST_CAP))
        except Exception as exc:
            return _json({"error": f"memory query failed: {exc}"}, status=500)
        return _json({"facts": [{**r, "value": (r.get("value") or "")[:MEMORY_SNIPPET_CHARS]}
                                for r in rows]})

    async def memory_fact(self, request: Request) -> Response:
        """One fact in full, with its version history (`?name=` — names carry slashes)."""
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        b = self._browse()
        if b is None:
            return self._memory_closed()
        name = (request.query_params.get("name") or "").strip()
        if not name:
            return _json({"error": "pass ?name="}, status=400)
        try:
            got = await b.get(name)
        except Exception as exc:
            return _json({"error": f"memory get failed: {exc}"}, status=500)
        if got is None:
            return _json({"error": "no fact with that name"}, status=404)
        return _json({"name": name, "fact": got["fact"],
                      "history": got["history"][:MEMORY_HISTORY_CAP]})

    async def memory_edit(self, request: Request) -> Response:
        """Owner edit: supersede the fact's content — history kept, `user_edit@…;mobile` stamped.

        Edit-only by design: the row must already exist (the agent's `remember` and the memory
        subsystems create facts). Tags and node_kind carry forward — an edit that silently
        dropped them would be data loss wearing a save button.
        """
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        b = self._browse()
        if b is None:
            return self._memory_closed()
        try:
            body = await self._body(request)
        except (ValueError, json.JSONDecodeError) as exc:
            return _json({"error": str(exc)}, status=400)
        name = str(body.get("name") or "").strip()
        content = str(body.get("content") or "").strip()
        if not name or not content:
            return _json({"error": "body needs {name, content}"}, status=400)
        try:
            res = await b.edit(name, content, origin="mobile")
        except Exception as exc:
            return _json({"error": f"memory edit failed: {exc}"}, status=500)
        if res["status"] == "missing":
            return _json({"error": "no active fact with that name — edits change an existing "
                                   "fact"}, status=404)
        if res["status"] == "unchanged":
            return _json({"status": "unchanged", "name": name})
        return _json({"status": "edited", "name": name,
                      "note": "the previous version stays in history"})

    async def memory_forget(self, request: Request) -> Response:
        """Retire a fact off every hot path (recoverable, never a hard delete)."""
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        b = self._browse()
        if b is None:
            return self._memory_closed()
        try:
            body = await self._body(request)
        except (ValueError, json.JSONDecodeError) as exc:
            return _json({"error": str(exc)}, status=400)
        name = str(body.get("name") or "").strip()
        if not name:
            return _json({"error": "body needs {name}"}, status=400)
        try:
            got = await b.get(name)
        except Exception as exc:
            return _json({"error": f"memory get failed: {exc}"}, status=500)
        if got is None or got["fact"] is None:
            return _json({"error": "no active fact with that name"}, status=404)
        try:
            forgot = await b.forget(name)
        except Exception as exc:
            return _json({"error": f"memory forget failed: {exc}"}, status=500)
        if not forgot:
            return _json({"error": "a live turn superseded that fact first — reload"}, status=409)
        return _json({"status": "forgotten", "name": name,
                      "note": "retired, not destroyed — the row stays in history"})

    # ------------------------------------------------------------------ write verbs

    async def message(self, request: Request) -> Response:
        """A user turn. `intent` ∈ auto | nudge | queue.

        `nudge` and `queue` SKIP the classifier entirely — a phone can offer two buttons where a
        terminal has to guess, and a human who already said which they meant should not be made
        to pay a model call and up to ~35 seconds to be told the same thing (§4.4.1).
        """
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        try:
            body = await self._body(request, MAX_MESSAGE_BODY_BYTES)
        except (ValueError, json.JSONDecodeError) as exc:
            return _json({"error": str(exc)}, status=400)
        text = (body.get("text") or "").strip()
        try:
            parts = _image_parts(body.get("images"))
        except ImageError as exc:
            return _json({"error": str(exc)}, status=400)
        if not text and not parts:
            return _json({"error": "text is required"}, status=400)
        intent = body.get("intent") or ""
        if intent and intent not in INTENTS:
            return _json({"error": f"intent must be one of {sorted(INTENTS)}"}, status=400)
        if parts and (intent or (DEFAULT_MID_TURN_INTENT if self.channel._turn_running else "")) == "nudge":
            # The loop's steer path carries text only; a picture there would be silently lost.
            return _json({"error": "images cannot ride a nudge; send them as a new message"},
                         status=400)

        private = body.get("private") is True
        line_id = body.get("line_id")
        line_id = line_id if isinstance(line_id, str) and LINE_ID_RE.fullmatch(line_id) else None
        if (changed := await self._chat_for(private)) is not None:
            return changed
        started = self._ensure_session(private)
        if not self.channel._turn_running:
            # Between turns there is nothing to nudge: every intent is the same "run it next".
            self.channel.submit(text, parts, line_id=line_id, private=private)
            return _json({"status": "queued", "intent": "queue", "bringing_up": started})

        effective = intent or DEFAULT_MID_TURN_INTENT
        if effective == "nudge":
            if not await self.channel.nudge(text):
                return _json({
                    "status": "no_resolver",
                    "detail": "this session cannot steer a running turn yet — the REPL installs "
                              "that handle when the session comes up.",
                }, status=409)
            return _json({"status": "nudged", "intent": "nudge"})
        if effective == "auto":
            # The terminal's behaviour, kept available for a caller that wants the classifier.
            # Not the default here, and §4.4.1 says why at length.
            self.channel.submit(text, parts, line_id=line_id, private=private)
            return _json({"status": "queued", "intent": "auto"})
        self.channel.submit(text, parts, line_id=line_id, private=private)
        return _json({"status": "queued", "intent": "queue"})

    async def cancel(self, request: Request) -> Response:
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        cancelled = await self.channel.cancel_turn()
        if not cancelled:
            return _json({"status": "nothing_to_cancel"})
        return _json({"status": "cancelled"})

    async def new_session(self, request: Request) -> Response:
        """The + button: end the current session and build a fresh one (owner, 2026-09-14).

        Refused mid-turn on purpose — the stop verb exists, and killing a generating session
        under a thumb that wanted a clean topic break discards real GPU work. Refused in replay
        and wherever the runner installed no restart handle: this endpoint must never pretend.
        The old session's log stays on disk, so the drawer keeps the chat that just ended.
        """
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        if self.on_new_session is None or self.replay is not None:
            return _json({"error": NO_RESTART_HANDLE}, status=409)
        try:
            body = await self._body(request)
        except (ValueError, json.JSONDecodeError) as exc:
            return _json({"error": str(exc)}, status=400)
        if self.channel._turn_running:
            return _json({"error": "a turn is running — stop it first, then start the new "
                                   "chat"}, status=409)
        private = body.get("private") is True
        left = await self.on_new_session(private=private)
        return _json({
            "status": "starting",
            "note": "the fresh session is building; the old chat stays in the history list",
            "private": private,
            "left": left or "",
        })

    async def end_session(self, request: Request) -> Response:
        """End the open private chat, remove its run folder and say what the removal left."""
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        if self.on_end is None or self.replay is not None:
            return _json({"error": NO_RESTART_HANDLE}, status=409)
        if not self.channel.bringup_private:
            return _json({"error": "no private chat is open"}, status=409)
        if self.channel._turn_running:
            return _json({"error": "a turn is running — stop it first, then end the chat"}, status=409)
        return _json({"status": "ended", "left": await self.on_end() or ""})

    async def _chat_for(self, private: bool) -> Optional[JSONResponse]:
        """None when the request may go to the chat on screen, else the 409. An empty normal chat is replaced toward private; nothing else is."""
        current = self.channel.private
        if current is None or current == private:
            return None
        if private and not self.channel.has_turns() and self.on_new_session is not None:
            await self.on_new_session(private=True)
            return None
        return _json({"error": "the chat changed", "private": current}, status=409)

    async def answer(self, request: Request) -> Response:
        """Answer a blocking ask. Idempotent; the `_always` kinds and a picker's confirm option take a second, server-checked tap."""
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        try:
            body = await self._body(request)
        except (ValueError, json.JSONDecodeError) as exc:
            return _json({"error": str(exc)}, status=400)
        kind = body.get("kind") or ""
        result = self.channel.answer_ask(
            request.path_params["request_id"], kind, body.get("confirm_token")
        )
        status = {
            "unknown": 404, "invalid": 400, "confirm_required": 409,
        }.get(result.get("status", ""), 200)
        return _json(result, status=status)

    async def pending(self, request: Request) -> Response:
        """Answer a PARKED call. The answer closes it on every surface, via `PermissionResolved`."""
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        verb = request.path_params["verb"]
        if verb not in ("approve", "deny"):
            return _json({"error": "verb must be approve or deny"}, status=404)
        try:
            pending_id = int(request.path_params["pending_id"])
        except (TypeError, ValueError):
            return _json({"error": "pending id must be a number"}, status=400)
        try:
            ok = await self.channel.resolve_pending(verb, pending_id)
        except KeyError as exc:
            return _json({"error": str(exc)}, status=404)
        if not ok:
            return _json({
                "status": "no_resolver",
                "detail": "this session has no pending handle yet — it is installed as the "
                          "session comes up.",
            }, status=409)
        return _json({
            "status": "recorded",
            "verb": verb,
            "note": "it runs when the model re-issues the call, not now — an approval is a "
                    "one-shot pass on that exact call, and the loop is the only thing that ever "
                    "dispatches a tool.",
        })

    async def mode(self, request: Request) -> Response:
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        try:
            body = await self._body(request)
        except (ValueError, json.JSONDecodeError) as exc:
            return _json({"error": str(exc)}, status=400)
        gate = self.channel._gate
        if gate is None:
            return _json({"error": "no permission gate on this session yet"}, status=409)
        try:
            gate.set_mode(str(body.get("mode") or ""), from_channel=True)
        except ValueError as exc:
            return _json({"error": str(exc)}, status=400)
        return _json({"status": "set", "mode": gate.mode})

    async def command(self, request: Request) -> Response:
        """A slash command, routed through the REPL's OWN dispatcher.

        Not re-implemented here, deliberately: ACP had to re-implement `/pending`, `/approve` and
        `/deny` because it took the self-driving shape, and that is exactly the drift between
        surfaces this channel exists not to repeat. The command goes onto the same inbound queue
        an ordinary message does, and `_dispatch_input` claims it.
        """
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        try:
            body = await self._body(request)
        except (ValueError, json.JSONDecodeError) as exc:
            return _json({"error": str(exc)}, status=400)
        text = (body.get("text") or "").strip()
        if not text:
            return _json({"error": "text is required"}, status=400)
        if not text.startswith("/"):
            text = "/" + text
        private = body.get("private") is True
        if (changed := await self._chat_for(private)) is not None:
            return changed
        self._ensure_session(private)
        self.channel.submit(text, private=private)
        return _json({"status": "queued", "command": text.split()[0]})

    async def abort_bringup(self, request: Request) -> Response:
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        return _json({"status": "aborting" if self.channel.abort_bringup() else "not_building"})

    # ------------------------------------------------------------------ the app (A2)

    async def push_key(self, request: Request) -> Response:
        """The VAPID public key, so the page can call `pushManager.subscribe()`.

        Authenticated even though a public key is not a secret: an unauthenticated caller has no
        business learning that this box exists, let alone enough to start an enrolment.
        """
        refusal = self._authed(request, post=False)
        if refusal is not None:
            return refusal
        # to_thread: this reads (and on first use writes) a key file, and it runs on the
        # same loop that is streaming tokens to every other attached client.
        keys = await asyncio.to_thread(push.load_or_create_vapid, self.config_dir)
        return _json({"application_server_key": keys.application_server_key})

    async def push_subscribe(self, request: Request) -> Response:
        """Register a device for Web Push.

        **This is a credential-gated verb and the gate is the point.** A push subscription is a
        standing channel into the owner's lock screen, carrying deep links to the very things the
        harness wants approved; letting an unauthenticated caller register one would hand a
        stranger both the notifications and a map of what to tap. It takes the same two-part POST
        check as every other verb — bearer token AND a JSON content type — so a cross-origin
        form, which is the shape that would otherwise skip a preflight, cannot reach it.
        """
        refusal = self._authed(request, post=True)
        if refusal is not None:
            return refusal
        try:
            body = await self._body(request)
        except ValueError as exc:
            return _json({"error": str(exc)}, status=400)
        subscription = push.valid_subscription(body)
        if subscription is None:
            return _json({"error": push.SUBSCRIPTION_ERROR}, status=400)
        try:
            await netguard.check(subscription["endpoint"], allow_private=False)
        except netguard.Refused as exc:
            log.info("mobile_push_subscribe_refused", reason=str(exc))
            return _json({"error": PUSH_REFUSED}, status=400)
        store = push.SubscriptionStore(self.config_dir)
        devices = await asyncio.to_thread(_store_add, store, subscription)
        return _json({"status": "subscribed", "devices": devices})

    async def manifest(self, request: Request) -> Response:
        """The PWA manifest — and the one place the install story gets honest.

        iOS keeps a home-screen web app's storage in a DIFFERENT jar from Safari's. So a phone
        that paired in Safari by scanning the QR installs an app that knows nothing: same origin,
        empty `localStorage`, no cookie. The obvious fix — put the token in `start_url` — would
        publish it to every unauthenticated caller of this route, so instead the token-bearing
        `start_url` is served ONLY to a caller that already has the credential, which the page
        arranges by asking for the manifest with `crossorigin="use-credentials"`.

        Belt and braces, because that credentialed manifest fetch is browser behavior we cannot
        force: when it does not happen the generic manifest is served, the app installs anyway,
        and the shell shows its pairing field. The install is never blocked — only pre-paired.

        The token-bearing variant is served for the BEARER only, never for the GET cookie. Cookies
        ignore ports, so a neighbouring service on the same host name is sent that cookie; were it
        traded for the token here, the cookie would be the token. A browser's manifest fetch
        carries cookies, not the bearer — and the cookie is scoped to /api besides — so the
        installed app asks for the token once (docs/mobile.md says so).
        """
        authed = auth.constant_time_match(self._bearer(request), self.token)
        body = dict(MANIFEST)
        if authed:
            body["start_url"] = f"/#{TOKEN_FRAGMENT_KEY}={self.token}"
        response = _json(body)
        response.headers["Content-Type"] = MANIFEST_CONTENT_TYPE
        # Never let a proxy or a shared cache keep the token-bearing variant.
        response.headers["Cache-Control"] = "no-store"
        return response

    def session_over(self) -> None:
        """The session task ended with no session live — asleep, failed, or a build abandoned: the
        next message or command brings one up again (`_ensure_session`); a connect alone does not
        wake a sleeping one (`_maybe_prewarm`)."""
        self._bringup_started = False

    def _ensure_session(self, private: bool = False) -> bool:
        """Start session bring-up if it has not begun. Returns True if this call started it."""
        if self._bringup_started or self.on_first_message is None or self.replay is not None:
            return False
        if self.channel.session_id is not None:
            return False
        self._bringup_started = True
        self.on_first_message(private=private)
        return True


_VERBS: tuple[tuple[str, str, str], ...] = (
    ("POST", "/api/sessions/new",
     "end the current session, build a fresh one; the old log stays; body {private?}; reply {status, private, left}"),
    ("POST", "/api/sessions/end",
     "end the open private chat and remove its run folder; reply {status, left}, left naming what the removal left"),
    ("POST", "/api/sessions/{id}/message",
     "a user turn; body {text, intent?, images?: [{data: base64, mime, name}]}; at most 4 images, "
     "20 MiB each, 24 MiB body; type read from the bytes (PNG/JPEG/GIF/WebP), else 400; "
     "text may be empty when images ride; images on a nudge are refused (400)"),
    ("POST", "/api/sessions/{id}/cancel", "cancel the in-flight turn, then emit TurnCancelled"),
    ("POST", "/api/sessions/{id}/mode", "set the permission mode; body {mode}"),
    ("POST", "/api/sessions/{id}/command", "a slash command through the REPL's dispatcher"),
    ("POST", "/api/sessions/{id}/delete",
     "move an ENDED chat's log to sessions-trash/ (the live chat is refused)"),
    ("GET", "/api/memory", "the agent's saved facts, store-ranked; ?q= FTS filter"),
    ("GET", "/api/memory/fact", "one fact in full + version history; ?name= (names carry slashes)"),
    ("POST", "/api/memory/edit",
     "supersede a fact's content — history kept, owner-attributed; body {name, content}"),
    ("POST", "/api/memory/forget", "retire a fact (recoverable, never deleted); body {name}"),
    ("POST", "/api/incognito",
     "incognito for this process; body {on}; true also sends Clear-Site-Data: \"cache\""),
    ("POST", "/api/permissions/{request_id}/answer",
     "answer a blocking ask; idempotent; the kinds that need a second POST: the _always kinds and a picker's confirm option, with confirm_token"),
    ("POST", "/api/pending/{pending_id}/{approve|deny}", "answer a parked call"),
    ("POST", "/api/bringup/abort", "abandon a wedged session bring-up"),
    ("POST", "/api/auth/enroll", "trade the bearer token for the stream cookie"),
    ("POST", "/api/push/subscribe", "register this device for Web Push; body is a PushSubscription"),
    ("GET", "/api/push/key", "the VAPID application server key for pushManager.subscribe()"),
    ("GET", "/api/stream", "the SSE event stream; ?from={seq} resumes"),
    ("GET", "/api/sessions",
     "the top-level session logs on disk, newest first: [{session_id, title, live, …}]; "
     "worker (subagent) logs are hidden; "
     "?q= full-text filters on what was said, rows gain a `match` snippet"),
    ("GET", "/api/sessions/{id}/events", "replay off disk as NDJSON; ?from={seq}"),
    ("GET", "/api/artifacts",
     "the picture gallery: newest artifact ids across this session's plugins, 60 a page; "
     "?before=<id> for older; {items: [{plugin, id, mime, bytes}], truncated}"),
    ("GET", "/api/permissions", "everything awaiting a human: {blocking, parked}"),
    ("GET", "/api/tools", "the live registry: name -> group, destructive"),
    ("GET", "/api/health", "model reachability and session state"),
    ("GET", "/api/model", "the models /model offers, as data, and which is active"),
    ("GET", "/api/grants", "the permanent grants in force (read-only)"),
    ("GET", "/api/tool-results/{eviction_id}", "a ContentStore-evicted body, live session only"),
    ("GET", "/api/artifacts/{plugin}/{id}",
     "one file a plugin produced; core-computed root, image/png|jpeg|webp only, immutable"),
    ("GET", "/api/schema", "JSON Schema for every event and frame"),
    ("GET", "/api/protocol", "this document, as data"),
)


def _image_parts(images: Any) -> list[dict]:
    """`images: [{data, mime?, name?}]` → validated image parts. The type is read from the bytes'
    own header (`core.content.sniff`), never from `mime`; anything wrong is an `ImageError`."""
    if images is None:
        return []
    if not isinstance(images, list):
        raise ImageError("images must be a list of {data, mime, name}")
    if len(images) > MAX_IMAGES:
        raise ImageError(f"{len(images)} images; at most {MAX_IMAGES} ride one message")
    parts = []
    for i, img in enumerate(images):
        if not isinstance(img, dict) or not isinstance(img.get("data"), str):
            raise ImageError(f"images[{i}] needs a base64 string in `data`")
        name = str(img.get("name") or "upload")
        try:
            data = base64.b64decode(img["data"], validate=True)
        except (binascii.Error, ValueError):
            raise ImageError(f"{name}: `data` is not valid base64") from None
        if len(data) > MAX_IMAGE_BYTES:
            raise ImageError(f"{name} is {len(data) / 1024 / 1024:.1f} MiB; the limit is "
                             f"{MAX_IMAGE_BYTES // 1024 // 1024} MiB")
        parts.append(image_part(data, name=name))
    return parts


def _store_add(store: Any, subscription: dict) -> int:
    """Add and count in ONE worker-thread hop, rather than two round trips to the loop."""
    store.add(subscription)
    return len(store.all())


def _tool_rows(registry: Any) -> list[dict]:
    """Every live tool with the two fields a collapse rule may key off.

    Walks the registry's buckets rather than resolving one agent's toolset: the UI's question is
    "what could appear in this transcript", and a subagent's tools appear in it too.
    """
    if registry is None:
        return []
    seen: dict[str, dict] = {}

    def _add(name: str, tool: Any) -> None:
        if name in seen:
            return
        try:
            schema = tool.info()
        except Exception:  # noqa: BLE001 — one broken tool must not empty the list
            return
        seen[name] = {
            "name": getattr(schema, "name", name),
            "group": getattr(schema, "group", "other") or "other",
            "destructive": bool(getattr(schema, "destructive", False)),
            "description": (getattr(schema, "description", "") or "")[:200],
        }

    buckets = list(getattr(registry, "_tools", {}).values())
    buckets += list(getattr(registry, "_division_tools", {}).values())
    buckets += list(getattr(registry, "_agent_tools", {}).values())
    for bucket in buckets:
        if isinstance(bucket, dict):
            for name, tool in bucket.items():
                _add(name, tool)
    return sorted(seen.values(), key=lambda row: row["name"])


def _frame(event_name: str, seq: Optional[int], payload: str) -> bytes:
    """One SSE frame.

    The `id:` line is written ONLY for a real bus event. An SSE-only frame stamping its own id
    would poison `Last-Event-ID` and the cursor the client persists, because neither would then
    name something a replay can serve.
    """
    head = f"id: {seq}\n" if seq is not None else ""
    return f"{head}event: {event_name}\ndata: {payload}\n\n".encode("utf-8")
