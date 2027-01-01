"""Secret files: the secret-path predicate, a safe read, and the fill that hands every secret file to the masker."""
from __future__ import annotations

import fnmatch
import logging
import os
import stat
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from localharness.agent.gate_types import GateSettings
from localharness.agent.verdict import _home_protected_bases, _within
from localharness.core.masking import Masker, exempt
from localharness.tools.builtin.grep_tool import (
    BINARY_SNIFF_BYTES,
    MAX_FILE_BYTES,
    SCAN_FILE_CAP,
    SCAN_TIME_BUDGET_S,
    _iter_candidate_files,
)
from localharness.tools.builtin.paths import folded

log = logging.getLogger(__name__)


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return Path(os.path.abspath(path))


def secret_test(settings: GateSettings, workspace: str | Path) -> Callable[[str | Path], bool]:
    """:func:`is_secret` for many paths: the listed folders are resolved, and the list folded, once."""
    bases = [b for raw in settings.secret_paths_home for b in (Path(raw).expanduser(), *_home_protected_bases(raw))]
    root = Path(workspace).expanduser()
    roots = (root, _resolved(root))
    lists = [(spell, [Path(spell(str(b))) for b in bases], [Path(spell(str(r))) for r in roots],
              tuple(map(spell, settings.secret_paths_workspace)))
             for spell in (str, folded)]  # both: a folded pattern can match less (`[!A-Z]*`)

    def secret(path: str | Path) -> bool:
        written = Path(path).expanduser()
        forms = {Path(os.path.abspath(written)), _resolved(written)}
        return any(
            any(_within(b, f) for b in homes) or any(
                _within(r, f) and any(fnmatch.fnmatch(part, pat) for part in f.relative_to(r).parts for pat in patterns)
                for r in tops)
            for spell, homes, tops, patterns in lists for f in [Path(spell(str(form))) for form in forms])

    return secret


def is_secret(path: str | Path, settings: GateSettings, workspace: str | Path) -> bool:
    """Whether `path`, as written or resolved, is on the secret-path list; the list applies in every mode."""
    return secret_test(settings, workspace)(path)


def read_secret(path: str) -> str | None:
    """The text of a regular, non-binary file within grep's size bound, or None; never blocks on a FIFO."""
    try:
        fd = os.open(os.path.realpath(path), os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))
    except (OSError, RuntimeError):
        return None
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_FILE_BYTES:
        os.close(fd)
        return None
    with os.fdopen(fd, "rb") as fh:
        data = fh.read(MAX_FILE_BYTES)
    return None if b"\x00" in data[:BINARY_SNIFF_BYTES] else data.decode("utf-8", "replace")


def _git(root: str, *args: str) -> set[str]:
    out = subprocess.run(["git", "-c", "core.fsmonitor=false", *args], cwd=root, capture_output=True,
                         timeout=10, check=True).stdout.decode("utf-8", "replace")
    return set(filter(None, out.split("\0")))


def _tracked_unchanged(root: str) -> tuple[set[str], set[str]]:
    try:
        return _git(root, "ls-files", "-z"), _git(root, "diff", "--name-only", "-z", "--relative", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return set(), set()


def _visited(settings: GateSettings, root: str) -> Iterator[tuple[str, bool]]:
    for raw in settings.secret_paths_home:
        for base in dict.fromkeys(_home_protected_bases(raw)):
            if base.is_dir():
                yield from ((f, True) for f in _iter_candidate_files(str(base), "*", True, True))
            elif base.exists():
                yield str(base), True
    yield from ((f, False) for f in _iter_candidate_files(root, "*", True, True))


def fill(masker: Masker, settings: GateSettings, root: str | Path, config_secrets: Iterable[str] = ()) -> int:
    """Read every secret file into `masker` and return how many were read; stops at grep's own bounds."""
    root = str(root)
    masker.add_config(config_secrets)
    tracked, changed = _tracked_unchanged(root)
    deadline, seen, read = time.monotonic() + SCAN_TIME_BUDGET_S, set(), 0
    secret = secret_test(settings, root)
    for n, (path, home) in enumerate(_visited(settings, root)):
        if n >= SCAN_FILE_CAP or time.monotonic() >= deadline:
            log.warning("secret files: stopped after reading %d; the rest are not masked", read)
            break
        try:
            real = os.path.realpath(path)
            if real in seen or not (home or secret(path)):
                continue
            if not home and exempt(os.path.relpath(path, root), tracked, changed):
                continue
            seen.add(real)
            if (text := read_secret(real)) is not None:
                masker.add_file(real, text)
                read += 1
        except (OSError, RuntimeError, ValueError):
            continue
    return read
