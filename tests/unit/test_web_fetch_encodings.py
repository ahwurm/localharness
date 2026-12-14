"""web_fetch hands a reply to the standard library's gzip and deflate and to no other decoder, whatever is installed."""
from __future__ import annotations

import gzip
import zlib

import httpx
import pytest

from tests.unit.test_web_fetch_guard import _fetch, _serve, public_web

REFUSED = ("fetch failed: web_fetch decodes only gzip and deflate and asked for those; the server sent {coding}. "
           "Do not fetch this URL again; try another source.")
UNREAD = b"unread"


class _Body(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self.data, self.read = data, False

    async def __aiter__(self):
        self.read = True
        yield self.data


def _reply(coding: str | list[str], data: bytes = UNREAD) -> tuple[httpx.Response, _Body]:
    codings = [coding] if isinstance(coding, str) else coding
    body = _Body(data)
    headers = [("content-type", "text/plain"), *(("content-encoding", c) for c in codings)]
    return httpx.Response(200, headers=headers, stream=body), body


@pytest.mark.parametrize("coding, named", [
    ("br", "'br'"), ("BR", "'br'"), ("zstd", "'zstd'"), ("compress", "'compress'"),
    ("gzip, br", "'gzip, br'"), ("br, gzip", "'br, gzip'"), (["gzip", "br"], "'gzip, br'"),
    ("gzip, gzip", "'gzip, gzip'"), ("gzip, identity", "'gzip, identity'"), (["gzip", "identity"], "'gzip, identity'"),
    ("\x1b[2jbr", repr("\x1b[2jbr")), ("x" * 40, repr("x" * 20)),
])
async def test_a_reply_in_a_coding_the_standard_library_does_not_decode_is_refused_unread(monkeypatch, coding, named):
    public_web(monkeypatch)
    reply, body = _reply(coding)
    seen = _serve(monkeypatch, lambda r: reply)
    result = await _fetch("https://example.com/page")
    assert (result.success, result.error_type) == (False, "execution_error")
    assert result.error == REFUSED.format(coding=named)
    assert not body.read and len(seen) == 1


@pytest.mark.parametrize("coding, pack", [
    ("gzip", gzip.compress), (" GZIP ", gzip.compress), ("deflate", zlib.compress), ("identity", bytes), ([], bytes),
])
async def test_a_reply_in_gzip_deflate_or_no_coding_is_still_read(monkeypatch, coding, pack):
    public_web(monkeypatch)
    reply, body = _reply(coding, pack(b"hello from the page"))
    _serve(monkeypatch, lambda r: reply)
    result = await _fetch("https://example.com/page")
    assert result.success, result.error
    assert "hello from the page" in result.output and body.read


async def test_a_redirect_to_a_refused_coding_is_refused_on_that_hop_and_a_redirect_body_is_not_read(monkeypatch):
    public_web(monkeypatch)
    skipped = _Body(UNREAD)
    redirect = httpx.Response(302, headers={"location": "/next", "content-encoding": "br"}, stream=skipped)
    reply, body = _reply("br")
    seen = _serve(monkeypatch, lambda r: redirect if r.url.path == "/page" else reply)
    result = await _fetch("https://example.com/page")
    assert result.error == REFUSED.format(coding="'br'")
    assert len(seen) == 2 and not skipped.read and not body.read
