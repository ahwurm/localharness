"""Secret masking: the model sees a secret's name and length, never its value."""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any
from urllib.parse import urlsplit

from localharness.config.redact import scrub

# NIST SP 800-63B §5.1.1.1 sets 8 characters as the shortest memorized secret; GitLab enforces the
# same floor for a masked CI variable. Shorter, a value is a port, a flag or a level.
MIN_VALUE_CHARS = 8

Pair = tuple[str, str]

_BEGIN = re.compile(r"-----BEGIN ([^-\n]+)-----")
_END = re.compile(r"-----END [^-\n]+-----")
_PEM_MASK = re.compile(r"\s*\[masked, \d+ lines\]\s*")
_MASK = re.compile(r"\[masked ([^\]]+), (\d+) chars\]")
_URL = re.compile(r"^[A-Za-z][\w+.\-]*://")
_URL_LINE = re.compile(r"^[ \t]*([A-Za-z][\w+.\-]*://\S+)[ \t]*$", re.M)
_ASSIGN = re.compile(
    r"""^[ \t]*(?:[#;][ \t]*)?(?:export[ \t]+)?["']?([^\s"']+?)["']?[ \t]*(?:=|:(?=\s))[ \t]*"""
    r"""(?:"((?:[^"\\]|\\.)*)"|'([^']*)'|([^\s"'][^\n]*?))(?:[ \t]*,)?(?:[ \t]+\#[^\n]*)?[ \t]*$""",
    re.M,
)


def _values(raw: str) -> list[str]:
    """A URL yields its password (or whole userinfo) and its path and query; any other text itself."""
    if not _URL.match(raw):
        return [raw]
    try:
        u = urlsplit(raw)
    except ValueError:
        return []
    userinfo = [u.username if u.password is None else u.password] if u.username is not None else []
    return [*userinfo, u.path + ("?" + u.query if u.query else "")]


def _keep(pairs: Iterable[tuple[str | None, str]]) -> list[Pair]:
    out = ((n, v) for n, raw in pairs if n for v in _values(raw))
    return [(n, v) for n, v in out if len(v) >= MIN_VALUE_CHARS]


def _json(text: str) -> list[Pair]:
    try:
        tree = json.loads(text)
    except (ValueError, RecursionError):
        return []

    def leaves(node: Any, key: str | None) -> Iterable[tuple[str | None, str]]:
        if isinstance(node, dict):
            for k, v in node.items():
                yield from leaves(v, k)
        elif isinstance(node, list):
            for v in node:
                yield from leaves(v, key)
        elif isinstance(node, str):
            yield key, node

    try:
        return _keep(leaves(tree, None))
    except RecursionError:
        return []


def _host(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def _url_lines(text: str) -> list[Pair]:
    return _keep((_host(u), u) for u in _URL_LINE.findall(text))


def _assignments(text: str) -> list[Pair]:
    return _keep((m[0], next(g for g in m[1:] if g)) for m in _ASSIGN.findall(text) if any(m[1:]))


GRAMMARS: tuple[Callable[[str], list[Pair]], ...] = (_json, _url_lines, _assignments)


def parse(text: str) -> tuple[Pair, ...]:
    """Every pair the grammars find in a secret file's text."""
    text = text.removeprefix("\ufeff").replace("\r\n", "\n")
    return tuple(dict.fromkeys(p for g in GRAMMARS for p in g(text)))


def _blocks(text: str) -> Iterator[tuple[re.Match[str], re.Match[str]]]:
    pos = 0
    while (b := _BEGIN.search(text, pos)) and (e := _END.search(text, b.end())):
        yield b, e
        pos = e.end()


def _pem_lines(text: str) -> list[Pair]:
    """Each body line of a PEM block, named by the block's label."""
    return [(b[1], s) for b, e in _blocks(text) for line in text[b.end():e.start()].splitlines()
            if len(s := line.strip()) >= MIN_VALUE_CHARS]


def _pem(text: str) -> str:
    out, pos = [], 0
    for b, e in _blocks(text):
        body = text[b.end():e.start()]
        out.append(text[pos:b.start()])
        out.append(b[0] + body + e[0] if _PEM_MASK.fullmatch(body)
                   else f"{b[0]}\n[masked, {len(body.strip(chr(10)).split(chr(10)))} lines]\n{e[0]}")
        pos = e.end()
    return "".join(out) + text[pos:]


def _replace(text: str, pairs: Iterable[Pair]) -> str:
    for name, value in sorted(set(pairs), key=lambda p: -len(p[1])):
        text = text.replace(value, f"[masked {name}, {len(value)} chars]")
    return text


def _mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


def exempt(path: str, tracked: Iterable[str], changed: Iterable[str]) -> bool:
    """A file git tracks and has not changed since HEAD holds only published text."""
    return path in set(tracked) and path not in set(changed)


UNCHECKED = "This text could not be checked for secrets, so it is withheld."

class Masker:
    def __init__(
        self,
        names: Callable[[str, dict[str, Any]], Iterable[str]] = lambda tool, arguments: (),
        secret: Callable[[str], bool] = lambda path: False,
        read: Callable[[str], str | None] = lambda path: None,
    ):
        self._files: dict[str, tuple[Pair, ...]] = {}
        self._lines: dict[str, tuple[Pair, ...]] = {}
        self._mtimes: dict[str, float] = {}
        self._secret = secret
        self._read = read
        self._config: tuple[str, ...] = ()
        self._names = names
        self._index: tuple[re.Pattern[str] | None, dict[str, tuple[str, ...]]] | None = None

    def __repr__(self) -> str:
        return f"Masker({sum(map(len, self._files.values()))} pairs)"

    def add_file(self, path: str, text: str) -> None:
        self._files[path] = parse(text)
        self._lines[path] = tuple(_pem_lines(text))
        self._mtimes[path] = _mtime(path)
        self._index = None

    def add_config(self, secrets: Iterable[str]) -> None:
        self._config = tuple(s for s in secrets if s)

    def bind(self, names: Callable[[str, dict[str, Any]], Iterable[str]]) -> None:
        self._names = names

    def holds_mask(self, arguments: Any) -> bool:
        """Whether a tool call's arguments carry the mask of a pair held here, which the model would be writing back."""
        values = self._lookup()[1]
        found = _MASK.findall(json.dumps(arguments, default=str))
        return any(len(v) == int(n) for name, n in found for v in values.get(name, ()))

    def _refresh(self, paths: Iterable[str]) -> None:
        for path in {p for p in paths if os.path.isfile(p)} - self._files.keys():
            if self._secret(path) and (text := self._read(path)) is not None:
                self.add_file(path, text)
        self.refresh()

    def refresh(self) -> None:
        """Read again each held file whose modification time moved."""
        for path, seen in list(self._mtimes.items()):
            if (now := _mtime(path)) != seen and now and (text := self._read(path)) is not None:
                self.add_file(path, text)

    def _lookup(self) -> tuple[re.Pattern[str] | None, dict[str, tuple[str, ...]]]:
        if self._index is None:
            values: dict[str, set[str]] = {}
            for pairs in (*self._files.values(), *self._lines.values()):
                for name, value in pairs:
                    values.setdefault(name, set()).add(value)
            names = sorted(values, key=len, reverse=True)
            rx = re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, names))})(?!\w)") if names else None
            self._index = (rx, {n: tuple(v) for n, v in values.items()})
        return self._index

    def _by_name(self, text: str) -> str:
        rx, values = self._lookup()
        if rx is None:
            return text
        out, pos = [], 0
        for m in rx.finditer(text):
            if m.start() < pos:
                continue
            a = text.rfind("\n", 0, m.start()) + 1
            b = text.find("\n", m.end())
            b = len(text) if b < 0 else b
            pairs = [(n, v) for n in set(rx.findall(text, a, b)) for v in values[n]]
            for _, v in pairs:
                i = text.find(v, a) if "\n" in v else -1
                if 0 <= i < b:
                    b = max(b, i + len(v))
            out += [text[pos:a], _replace(text[a:b], pairs)]
            pos = b
        return "".join(out) + text[pos:]

    def text(self, s: str, config_floor: int = 0) -> str:
        """`s` masked, config secrets shorter than `config_floor` left; a text that cannot be checked is withheld, never passed through."""
        try:
            lines = [p for ps in self._lines.values() for p in ps]
            return scrub(self._by_name(_replace(_pem(s), lines)), [c for c in self._config if len(c) >= config_floor])
        except Exception:
            return UNCHECKED

    def result(self, name: str, arguments: dict[str, Any], result: Any) -> Any:
        """`result` with every pair of each file the call names masked, and `text` applied."""
        paths = [p.rstrip("/") for p in self._names(name, arguments)]
        self._refresh(paths)
        pairs = [p for f, ps in self._files.items() if any(f == d or f.startswith(d + "/") for d in paths) for p in ps]

        def fix(s: str | None) -> str | None:
            return s if s is None else self.text(_replace(s, pairs))

        update = {"output": fix(result.output), "error": fix(result.error)}
        changed = {k: v for k, v in update.items() if v != getattr(result, k)}
        return result.model_copy(update=changed) if changed else result
