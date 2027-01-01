"""The words of a stub, which stands in the context window for an artifact, a file read, a written body, or a loaded document."""
from __future__ import annotations

import re
from collections.abc import Callable, Collection
from datetime import datetime, timezone
from pathlib import Path

from localharness.core.artifacts import stated_type
from localharness.core.events import ARTIFACT_ID_RE, ArtifactRef
from localharness.core.sanitize import one_line, sanitize_for_display, visible_text


def clean_then_mask(text: str, mask: Callable[[str], str]) -> str:
    """Masked last: removing an invisible character can join the two halves of a secret."""
    return mask(sanitize_for_display(text.replace("\r", " ")))


def peek(text: str) -> tuple[str, str]:
    """The first and the last 200 characters, each as one clean line."""
    return one_line(text[:1000])[:200], one_line(text[-1000:])[-200:]


def stub_head(ref: ArtifactRef | None = None, path: Path | None = None, *, prefix: str = "", what: str = "",
              tokens: int = 0, handle: str = "", mask: Callable[[str], str] = str) -> tuple[str, str]:
    """A stub's first line and its entry in the index: a stored artifact's, whose path goes through `mask`, an evicted body's under `prefix`, or with neither a loaded document's, which has no such line."""
    if ref is None:
        entry = f"{what and what + ' — '}~{tokens} tokens — "
        if not prefix:
            return "", f"{entry}chunk or cruncher on '{handle}'"
        entry += f"call tool_result_get('{handle}')"
        return f"{prefix} — {entry} to restore the full body]", entry
    facts = f"{ref.mime} · {ref.size} bytes"
    where = "" if path is None else f" — {'picture at ' if ref.kind == 'image' else ''}{mask(visible_text(path))}"
    return f"[artifact {ref.id} — {facts} · sha256 {(ref.digest or '')[:8]} of the file]", f"{ref.id} — {facts}{where}"


WHOLE_FILE = "the whole file"


def part_shown(cover: str) -> str:
    """The part of a file the first line names, from what the summary says it covers; empty for the whole file."""
    return "" if cover == WHOLE_FILE else cover.removesuffix(" only")


def is_picture_entry(entry: str) -> bool:
    """Whether an index entry `stub_head` made names a stored picture."""
    return re.match(rf"{ARTIFACT_ID_RE.pattern} — image/", entry) is not None


WRITTEN_STUB_PREFIX = "[written body evicted"
WRITTEN_STUB_RE = re.compile(re.escape(stub_head(prefix=WRITTEN_STUB_PREFIX, what="WHAT", tokens=0, handle="HANDLE")[0])
                             .replace("WHAT", ".*?").replace("0", r"\d+").replace("HANDLE", "[0-9a-f]{12}"))
WRITTEN_NOTE = "This text was written to the file; do not write it again."
_HANDLE_SLOT = "{handle}"


def stub_tail(path: Path, text: str | None, cover: str | None, mask: Callable[[str], str], *, of: str = "",
              lines: int | None = None, hooked: bool = False) -> list[str]:
    """The facts, the path, and the summary of `text`: cleaned and masked whole before the two lines are cut, and only with a `cover`."""
    # an editor's buffer may be ahead of the disk
    info, kind = None if hooked else path.stat(), stated_type(path)
    size = len(text.encode()) if info is None else info.st_size
    if kind.startswith("image/"):
        text = None
    facts = [] if info is None else [f"modified {datetime.fromtimestamp(info.st_mtime, timezone.utc):%Y-%m-%d %H:%M} UTC"]
    if text is not None:
        facts.insert(0, f"{len(text.splitlines()) if lines is None else lines} lines")
    if of:
        facts = [kind, f"{size} bytes", *facts, f"sha1 {_HANDLE_SLOT}{',' if hooked else ''} of the {of}"]
    tail = [" · ".join(facts), f"at {mask(visible_text(path))}"]
    if text is not None and cover is not None:
        first, last = peek(clean_then_mask(text, mask))
        tail += [f"summary (of {cover}):", f"first: {first}", f"last: {last}"]
    return tail


def with_handle(tail: list[str], handle: str, tools: Collection[str], note: str = "") -> list[str]:
    """`stub_tail`'s lines with `handle` put in the facts line, the one that holds no word of the file, then on one line `note` and, unless they are a picture's, `look_closer`."""
    facts, *rest = tail
    closer = "" if facts.startswith("image/") else look_closer(tools, handle)
    return [facts.replace(_HANDLE_SLOT, handle), *rest, *filter(None, [" ".join(filter(None, (note, closer)))])]


def look_closer(tools: Collection[str], handle: str = "") -> str:
    """How to see more of a text with the tools the agent holds, by its `handle` if it has one; empty with none."""
    readers = "/".join(name for name in ("read", "grep") if name in tools)
    crunch = f"agent('cruncher', task='<question>', grant_handles=['{handle or '<handle>'}'])" if "agent" in tools else ""
    if handle:
        parts = [f"chunk('{handle}')" if "chunk" in tools else "", crunch]
    else:
        then = " and ".join(filter(None, ("chunk" if "chunk" in tools else "", crunch)))
        parts = ["load_document(path)" + (f", then {then}" if then else "")] if "load_document" in tools else []
    ways = "; ".join(filter(None, (readers and f"{readers} that path", *parts)))
    return ways and f"Look closer: {ways}."
