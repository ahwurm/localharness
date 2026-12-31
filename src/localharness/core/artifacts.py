"""Stored artifacts: where they live, what they are called, the one writer, the one checked way to read one, and the stub that stands for one."""
from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import re
import secrets
import stat
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from localharness.core.events import ARTIFACT_ID_RE, TYPES, ArtifactRef
from localharness.core.private_files import ensure_private_dir, open_regular, private_opener
from localharness.core.sanitize import one_line, sanitize_for_display, visible_text
from localharness.plugins.api import CORE_PRODUCER, PLUGIN_NAME_RE

log = logging.getLogger(__name__)

ARTIFACTS_DIR_NAME = "artifacts"
MAX_ARTIFACT_BYTES = 64 << 20


def format_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


NOT_THERE = "it is not there"
FOLDER_IS_A_LINK = "its folder is a link"
UNREADABLE = "it could not be read"
NOT_ALLOWED = "it is not an allowed kind"
TOO_LARGE = f"it is larger than {format_size(MAX_ARTIFACT_BYTES)}"
WRONG_TYPE = "it is not the type it claims"
WRONG_COPY = "it does not match the exported copy"


class ArtifactRefused(Exception):
    """Why a stored artifact cannot be handed over; `why` is one of the reasons above."""

    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


@dataclass(frozen=True)
class Found:
    path: Path
    mime: str
    kind: str
    size: int


def artifact_root(state_dir: Path, plugin: str) -> Path:
    """`<state_dir>/artifacts/<plugin>/` — the ONLY place a plugin's artifacts may live. A plugin
    opts in with `Plugin.wants_artifacts` and never chooses this path; `plugin` must be a plugin
    name, so the root cannot leave the artifacts directory."""
    if not PLUGIN_NAME_RE.fullmatch(plugin):
        raise ValueError(f"{plugin!r} is not a plugin name")
    return Path(state_dir) / ARTIFACTS_DIR_NAME / plugin


def mint_artifact_id(now: datetime | None = None) -> str:
    """A fresh id in the one core-owned shape: `art-YYYYMMDD-HHMMSS-<6 hex>`, UTC by default."""
    return f"art-{now or datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


_ALIASES = {".jpeg": ".jpg"}
_SUFFIXES = [name for _, own in TYPES.values()
             for name in (own, *(alias for alias, of in _ALIASES.items() if of == own))]
EXPORTABLE = f"{', '.join(_SUFFIXES[:-1])}, and {_SUFFIXES[-1]}"


def type_for(suffix: str) -> tuple[str, str, str] | None:
    """The row `suffix` names, as (mime, kind, suffix): any letter case, and `.jpeg` for `.jpg`."""
    wanted = _ALIASES.get(suffix.lower(), suffix.lower())
    return next(((mime, kind, own) for mime, (kind, own) in TYPES.items() if own == wanted), None)


_TEXT_TYPE_RE = re.compile(r"text/(?!vnd\.).+|application/(x-)?(json|yaml|toml|sql)")


def stated_type(path: Path) -> str:
    """The type a stub gives the file at `path`, by its suffix alone: `file` for one that is neither stored nor text."""
    if (row := type_for(path.suffix)) is not None:
        return row[0]
    guessed = mimetypes.guess_type(f"a{path.suffix}")[0] or ""
    return guessed if _TEXT_TYPE_RE.fullmatch(guessed) else "file"


def sniff_mime(data: bytes) -> str | None:
    """The picture type the first bytes show, or None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def bytes_match(mime: str, data: bytes) -> bool:
    """Whether `data` may be stored or sent as `mime`: only a picture's bytes are checked."""
    return TYPES[mime][0] != "image" or sniff_mime(data) == mime


def content_digest(data: bytes) -> str:
    """The full lowercase hex sha256 a tag carries."""
    return hashlib.sha256(data).hexdigest()


def read_bounded(fd: int) -> bytes:
    """At most one byte past the cap from `fd`, which is closed: the cap does not rest on `stat`."""
    with os.fdopen(fd, "rb") as fh:
        return fh.read(MAX_ARTIFACT_BYTES + 1)


def linked_folder(root: Path) -> Path | None:
    """The first of `root.parent` and `root` that is a link; a clone can ship either."""
    return next((folder for folder in (root.parent, root) if os.path.islink(folder)), None)


@contextmanager
def _refusing() -> Iterator[None]:
    try:
        yield
    except FileNotFoundError:
        raise ArtifactRefused(NOT_THERE) from None
    except OSError:
        raise ArtifactRefused(UNREADABLE) from None


@_refusing()
def stem_candidates(root: Path) -> dict[str, list[Path]]:
    """Every entry directly under `root`, any suffix, folders and links included, by stem."""
    if linked_folder(root) is not None:
        raise ArtifactRefused(FOLDER_IS_A_LINK)
    groups: dict[str, list[Path]] = {}
    for entry in root.iterdir():
        groups.setdefault(entry.stem, []).append(entry)
    return groups


@_refusing()
def check_entry(entries: list[Path]) -> Found:
    """The artifact one stem's entries name: exactly one regular file of a listed kind, within the cap."""
    if len(entries) != 1:
        raise ArtifactRefused(NOT_THERE)
    [entry] = entries
    info = entry.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ArtifactRefused(NOT_THERE)
    row = type_for(entry.suffix)
    if row is None:
        raise ArtifactRefused(NOT_ALLOWED)
    mime, kind, _ = row
    if info.st_size > MAX_ARTIFACT_BYTES:
        raise ArtifactRefused(TOO_LARGE)
    if kind == "image":
        with os.fdopen(open_regular(entry, nofollow=True), "rb") as fh:
            if not bytes_match(mime, fh.read(16)):
                raise ArtifactRefused(WRONG_TYPE)
    # abspath, never resolve(): resolving would follow a linked folder
    return Found(Path(os.path.abspath(entry)), mime, kind, info.st_size)


def locate(roots: Mapping[str, Path], plugin: str, artifact_id: str) -> Found:
    """`plugin`'s artifact of that id; nothing is touched unless both are ones core knows."""
    root = roots.get(plugin)
    if root is None or not ARTIFACT_ID_RE.fullmatch(artifact_id):
        raise ArtifactRefused(NOT_THERE)
    return check_entry(stem_candidates(root).get(artifact_id, []))


@_refusing()
def read(found: Found, digest: str | None = None) -> bytes:
    """The checked bytes; a sender sends these and never opens the path again."""
    data = read_bounded(open_regular(found.path, nofollow=True))
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ArtifactRefused(TOO_LARGE)
    if not bytes_match(found.mime, data):
        raise ArtifactRefused(WRONG_TYPE)
    if (found.kind != "image" and not digest) or (digest is not None and digest != content_digest(data)):
        raise ArtifactRefused(WRONG_COPY)
    return data


def locate_and_read(roots: Mapping[str, Path], plugin: str, artifact_id: str, digest: str | None) -> tuple[Found, bytes]:
    found = locate(roots, plugin, artifact_id)
    return found, read(found, digest)


def core_roots(state_dir: Path) -> dict[str, Path]:
    """The accepted roots every session has, before the plugins' own."""
    return {CORE_PRODUCER: artifact_root(state_dir, CORE_PRODUCER)}


@dataclass
class CallRecord:
    """What one tool call stored, by absolute path, and what the calls inside it did, with no path from an untrusted one; `stub` is its stamp's."""

    producer: str = CORE_PRODUCER
    made: list[tuple[ArtifactRef, Path]] = field(default_factory=list)
    untrusted: bool = True
    handed_up: list[tuple[ArtifactRef, Path | None]] = field(default_factory=list)
    closed: bool = False
    stub: list[str] = field(default_factory=list)


_open_call: ContextVar[CallRecord | None] = ContextVar("open_call", default=None)


@contextmanager
def recording(record: CallRecord) -> Iterator[None]:
    """Open `record` for the block; `asyncio.to_thread` carries it, `run_in_executor` and a bare thread do not."""
    outer = _open_call.get()
    token = _open_call.set(record)
    try:
        yield
    finally:
        _open_call.reset(token)
        record.closed = True  # a task or thread the call left running still holds the record
        if outer is not None:
            outer.handed_up += [(ref, None if record.untrusted else path) for ref, path in record.made] + record.handed_up


def write_artifact(root: Path, plugin: str, data: bytes, mime: str) -> ArtifactRef:
    """Store `data` as one new owner-only file under `root` and return its tag; a refusal is a ValueError, before anything is written."""
    root = Path(root)
    if mime not in TYPES:
        raise ValueError(f"artifact type {mime} is not one core knows ({EXPORTABLE})")
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ValueError(f"artifact is larger than {format_size(MAX_ARTIFACT_BYTES)}")
    if not PLUGIN_NAME_RE.fullmatch(plugin):
        raise ValueError(f"{plugin!r} is not a plugin name")
    if (link := linked_folder(root)) is not None:
        raise ValueError(f"{link} is a link, so nothing is written there; replace the link with a folder")
    kind, suffix = TYPES[mime]
    ref = ArtifactRef(plugin=plugin, kind=kind, id=mint_artifact_id(), mime=mime,
                      size=len(data), digest=content_digest(data))
    for folder in (root.parent, root):
        ensure_private_dir(folder)
    path = (root / f"{ref.id}{suffix}").absolute()
    with open(path, "xb", opener=private_opener) as fh:
        fh.write(data)
    if (call := _open_call.get()) is not None and call.closed:
        call = None
    if call is not None and call.producer == plugin:
        call.made.append((ref, path))
    else:
        why = "no tool call is open" if call is None else f"it was stored as {plugin!r} in a call of {call.producer!r}"
        log.warning("artifact %s is on no call's list: %s", ref.id, why)
    return ref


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
    """The facts, the path, and the summary of `text`: cleaned and masked whole before the two lines are cut, and only with a `cover`.

    With `of`, what a body with a handle is, the facts also give the type, the size and the handle's place. `lines` is the
    file's count when `text` is a part of it or already masked. `hooked` counts `text` alone: an editor's buffer may be ahead of the disk."""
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
