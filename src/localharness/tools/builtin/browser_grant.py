"""A browser sign-in on disk: its grant, last result, lock, and the browser it may be read with."""
from __future__ import annotations

import json
import os
import re
import stat
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from localharness.config.paths import discover_workspace_dir
from localharness.core.filelock import try_lock
from localharness.core.private_files import atomic_write_text, ensure_private_dir, read_capped_text

if TYPE_CHECKING:
    from localharness.tools.builtin.browser_pages import Site

NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_HOST = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)*")
_PATH = re.compile(r"/[A-Za-z0-9._~/-]*")
_SYSTEM_BROWSERS = ("/opt/google/chrome/chrome", "/usr/lib/chromium/chromium",
                    "/usr/lib64/chromium-browser/chromium-browser",
                    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
_MAGIC = (b"\x7fELF", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe",
          b"\xca\xfe\xba\xbe")
NO_BROWSER = ("No Chrome or Chromium that can show a window is installed (the plugin's own download is a headless shell). "
              "Install Chrome, set browser.executable_path, or run: {python} -m playwright install chromium")
MAX_REFUSED, WITHHOLD_MAX, READERS_MAX, EXPAND_CALLS, PAGE_CALLS, TURN_CLICKS = 8, 200, 8, 5, 5, 50
MOVE_CALLS, MOVES_DAY, MOVES_KEPT, RECORD_MAX, LIST_MAX, PLACE_MAX = 10, 50, 200, 128 << 10, 200, 40
IDENT = re.compile(r"[0-9a-z]{8,40}")
ATTR = re.compile(r"[A-Za-z][A-Za-z0-9-]{0,39}")
TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_LIST = re.compile(r"https://[a-z0-9.-]+/[A-Za-z0-9._~/-]*")
KEY = re.compile(r"[a-z0-9#!?/.,*=-]")


class BrowserRefused(Exception):
    """The one line that says why a browser may not open a sign-in."""


@dataclass(frozen=True)
class Grant:
    """One reader's view of a sign-in: the sign-in's name, browser and age, and that agent's own pages, hosts, signed-out place and line."""

    name: str
    agent: str
    sites: tuple[str, ...]
    contacts: tuple[str, ...]
    signed_out: str
    browser: str
    created: str
    withhold: str = ""
    expand: bool = False
    places: tuple[str, ...] = ()
    refused: tuple[str, ...] = ()
    review: bool = False

    @property
    def numbered(self) -> bool:
        return self.expand or bool(self.places)

    @property
    def hosts(self) -> frozenset[str]:
        return frozenset(split_site(s)[0] for s in self.sites) | frozenset(self.contacts)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def name_ok(value: str) -> str:
    if not NAME.fullmatch(value):
        raise ValueError(f"{value!r} is not a name: a lower-case letter or digit, then up to 31 more letters, digits or hyphens")
    return value


def agent_ok(value: str) -> str:
    """A name an agent of the person's own may have: not one the harness uses itself."""
    from localharness.tools.builtin.agent_tool import BUILTIN_AGENT_NAMES

    agent = name_ok(value)
    if agent in (*BUILTIN_AGENT_NAMES, "orchestrator", "chunk-summarizer") or agent.startswith("mcp-"):
        raise ValueError(f"{agent} is a name the harness uses itself; choose another agent name.")
    return agent


def host(value: str) -> str:
    """A host as the grant keeps it: exact, ASCII, lower-case, no trailing dot, no wildcard."""
    h = value.lower().removesuffix(".")
    if not value.isascii() or not _HOST.fullmatch(h):
        raise ValueError(f"{value!r} is not a host: exact ASCII letters, digits, hyphens and dots, no wildcard")
    return h


def plain_path(path: str) -> tuple[str, ...]:
    """The segments of a path of plain characters, one trailing slash allowed; ValueError for any other, or an empty, . or .. segment."""
    body = path[1:].removesuffix("/")
    segments = tuple(body.split("/")) if body else ()
    if not _PATH.fullmatch(path) or any(s in ("", ".", "..") for s in segments):
        raise ValueError(path)
    return segments


def site(value: str) -> str:
    """`host/path` as the grant keeps it; the path is a prefix of plain segments."""
    head, slash, path = value.partition("/")
    try:
        segments = plain_path(slash + path)
    except ValueError:
        raise ValueError(f"{value!r} is not a site: host/path, the path made of letters, digits and . _ ~ - with no "
                         "empty, . or .. part") from None
    return "/".join([host(head), *segments]) if segments else host(head) + "/"


def withhold_ok(value: str) -> str:
    """What a sign-in withholds, as the grant keeps it: one printable line, or empty for nothing."""
    line = " ".join(value.split())
    if len(line) > WITHHOLD_MAX:
        raise ValueError(f"--withhold takes at most {WITHHOLD_MAX} characters; this one has {len(line)}.")
    if not line.isprintable():
        raise ValueError("--withhold takes plain text; this one holds a character that cannot be printed.")
    return line


def place_ok(value: str) -> str:
    """A place a reader may move mails to: `archive`, or a label's name of letters, digits, spaces and . _ -."""
    if not (isinstance(value, str) and 0 < len(value) <= PLACE_MAX and value[0].isalnum() and value[-1] != " "
            and all(c.isalnum() or c in " ._-" for c in value)):
        raise ValueError(f"A place is up to {PLACE_MAX} letters, digits, spaces and . _ - ; a label with / & ( ) : ' ? or another mark cannot be a place.")
    return value


def place_refused(value: str, site: Site | None) -> str:
    """`place_ok`, and not a name the site's entry keeps for itself: its back entry or one of its `not_places`, compared without case."""
    place_ok(value)
    if site and site.move and value.casefold() in {w.casefold() for w in (site.move.back_entry, *site.move.not_places)}:
        raise ValueError(f"{value} is a place the harness never moves to; choose another name.")
    return value


def _places(value) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The places a reader's grant file holds that pass, and the names of those that do not, in which case it has none."""
    bad = []
    for p in value if isinstance(value, list) else [value] if value else []:
        try:
            place_ok(p)
        except (ValueError, TypeError):
            bad.append(str(p)[:PLACE_MAX])
    return ((), tuple(bad)) if bad else (tuple(dict.fromkeys(value)) if isinstance(value, list) else (), ())


def list_ok(url: object) -> bool:
    """Whether a move's list address is one the record keeps and counts."""
    return isinstance(url, str) and len(url) <= LIST_MAX and bool(_LIST.fullmatch(url))


def split_site(value: str) -> tuple[str, tuple[str, ...]]:
    head, _, path = value.partition("/")
    return head, tuple(s for s in path.split("/") if s)


def root(config_dir: Path) -> Path:
    return config_dir / "browser" / "sign-ins"


def folder(config_dir: Path, name: str) -> Path:
    return root(config_dir) / name


def make_private(folder: Path) -> None:
    """The sign-in's folder and the two above it, each closed to other accounts."""
    for p in (folder.parent.parent, folder.parent, folder):
        ensure_private_dir(p)


def read_grants(folder: Path) -> tuple[Grant, ...]:
    """Every reader of the folder's sign-in, each checked as `login` checks it; none when one does not pass or the file does not read."""
    try:
        d = json.loads((folder / "grant.json").read_text())
        grants = tuple(Grant(name_ok(d["name"]), agent_ok(r["agent"]), tuple(map(site, r["sites"])), tuple(map(host, r["contacts"])),
                             str(r["signed_out"]), str(d["browser"]), str(d["created"]), withhold_ok(r.get("withhold", "")),
                             r.get("expand") is True, *_places(r.get("places")), r.get("review", False) is not False)
                       for r in (d["readers"] if "readers" in d else [d]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return ()
    apart = len({g.agent for g in grants}) == len(grants)
    return grants if 0 < len(grants) <= READERS_MAX and apart and grants[0].name == folder.name and all(g.sites for g in grants) else ()


def read_grant(folder: Path, agent: str) -> Grant | None:
    return next((g for g in read_grants(folder) if g.agent == agent), None)


def write_grants(folder: Path, grants: Sequence[Grant], replace: bool = False) -> None:
    """Written once by a sign-in; replaced only to add or remove a reader or to change what one withholds."""
    if not replace and (folder / "grant.json").exists():
        raise FileExistsError(folder / "grant.json")
    readers = [{"agent": g.agent, "sites": g.sites, "contacts": g.contacts, "signed_out": g.signed_out, "withhold": g.withhold, "expand": g.expand, "places": g.places, "review": g.review}
               for g in grants]
    atomic_write_text(folder / "grant.json", json.dumps(
        {"name": grants[0].name, "browser": grants[0].browser, "created": grants[0].created, "readers": readers}, indent=1))


def owner_set(config_dir: Path) -> bool:
    """Whether the dispatch config has an owner (`dispatch.discord.owner`, or the one id on `allow`); false when the dispatch plugin, the field or the config is missing."""
    from localharness.config.loader import ConfigError, ConfigLoader
    from localharness.plugins.resolve import resolve

    try:
        return bool(resolve(ConfigLoader(config_dir=config_dir)).settings.get("dispatch").config.discord.resolved_owner())
    except (AttributeError, ConfigError, OSError, ValueError):
        return False


def ask_wait_s(config_dir: Path, agent: str) -> int:
    """The seconds a review card waits: `permissions.ask.timeout_s` of `agent`, else the default; the default when the config cannot be loaded."""
    from localharness.agent.gate_types import review_wait_s
    from localharness.config.loader import ConfigError, ConfigLoader

    try:
        return review_wait_s(ConfigLoader(config_dir=config_dir).load_agent(agent).permissions.ask.timeout_s)
    except (ConfigError, OSError, ValueError):
        return review_wait_s(None)


def grants(config_dir: Path) -> list[Grant]:
    return [g for d in sorted(root(config_dir).glob("*")) for g in read_grants(d)]


def for_agent(config_dir: Path, agent: str) -> Grant | None:
    """The reader that agent is; none when two sign-ins name it, so its tool never depends on the order of two folders."""
    found = [g for g in grants(config_dir) if g.agent == agent]
    return found[0] if len(found) == 1 else None


def read_last(folder: Path, agent: str) -> dict:
    try:
        data = json.loads((folder / f"last-{agent}.json").read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def lapsed(folder: Path) -> bool:
    """Whether a reader the sign-in has now was last decided to have lapsed."""
    return any((read_last(folder, g.agent).get("decided") or {}).get("outcome") == "lapsed" for g in read_grants(folder))


def record(folder: Path, agent: str, outcome: str, refused: tuple[str, ...] | None = None,
           judged: tuple[int, int] | str | None = None, pressed: str = "", stopped: str = "", place: str = "") -> None:
    """Keeps that reader's attempt, its decided outcome when it is ok or lapsed, and its last read's refused hosts; nothing once the sign-in is gone. `judged` is how many of how many items that read withheld, or why its page could not be checked; `pressed` the place a key was pressed for, `stopped` why a move stopped before its key."""
    if not folder.is_dir():
        return
    last, stamp = read_last(folder, agent), {"outcome": outcome, "at": now(), **({} if judged is None else {"judged": judged}),
                                             **({"pressed": pressed} if pressed else {}), **({"stopped": stopped, "place": place} if stopped else {})}
    last["attempt"] = stamp
    if outcome in ("ok", "lapsed"):
        last["decided"] = stamp
    if refused is not None:
        last["refused"] = list(refused[:MAX_REFUSED])
    atomic_write_text(folder / f"last-{agent}.json", json.dumps(last, indent=1))


def _moves(folder: Path) -> str | None:
    return read_capped_text(folder / "moves.jsonl", RECORD_MAX, effect=", so no move is listed or counted")


def lost(folder: Path) -> bool:
    """Whether the record of moves is there and cannot be read."""
    return _moves(folder) is None and os.path.lexists(folder / "moves.jsonl")


def _lines(folder: Path) -> list[dict]:
    out = list[dict]()
    for line in (_moves(folder) or "").splitlines():
        try:
            out.append(d) if isinstance(d := json.loads(line), dict) else None
        except ValueError:
            pass
    return out


def _write(folder: Path, lines: list[dict]) -> None:
    if lost(folder):
        raise OSError(f"{folder / 'moves.jsonl'} cannot be read, so the move is not recorded")
    atomic_write_text(folder / "moves.jsonl", "".join(json.dumps(d) + "\n" for d in lines))


def open_move(folder: Path, line: dict) -> int:
    """Writes `line` as the next move, `pending`, and keeps the last MOVES_KEPT; the sign-in's lock is held."""
    lines = _lines(folder)
    seq = 1 + max((d["seq"] for d in lines if type(d.get("seq")) is int), default=0)
    lines.append({"seq": seq, "at": now(), **line, "result": "pending"})
    kept = {d["seq"] for d in [d for d in lines if "place" in d][-MOVES_KEPT:] if type(d.get("seq")) is int}
    _write(folder, [d for d in lines if d.get("seq") in kept or "place" not in d and "seq" not in d])
    return seq


def close_move(folder: Path, seq: int, result: str) -> None:
    """Sets the result of move `seq`; the sign-in's lock is held."""
    _write(folder, [{**d, "result": result} if d.get("seq") == seq and "place" in d else d for d in _lines(folder)])


def back_move(folder: Path, seq: int, key: str, word: str) -> None:
    """Appends the line that says move `seq` was put back with `key` and `word`; the sign-in's lock is held."""
    _write(folder, [*_lines(folder), {"seq": seq, "back": now(), "key": key, "word": word}])


def _move_ok(d: dict) -> bool:
    str_of = lambda k, shape: isinstance(v := d.get(k), str) and bool(shape.fullmatch(v))  # noqa: E731
    try:
        return (type(d.get("seq")) is int and type(d.get("page")) is int and str_of("id", IDENT) and str_of("agent", NAME) and list_ok(d.get("list"))
                and str_of("key", KEY) and bool(place_ok(d["place"])))
    except (KeyError, ValueError, TypeError):
        return False


def read_moves(folder: Path) -> list[dict]:
    """The moves in the order made; a line whose id, place, agent, key or list is not as written is left out."""
    lines = _lines(folder)
    back = {d["seq"]: d["back"] for d in lines if "back" in d and "place" not in d and type(d.get("seq")) is int}
    return [{**d, **({"back": back[d["seq"]]} if d["seq"] in back else {})} for d in lines if _move_ok(d)]


def moved_since(folder: Path) -> list[str]:
    """The times of the moves the day's limit counts: every move of the last 24 hours, and all of the limit when the record cannot be read."""
    if lost(folder):
        return [""] * MOVES_DAY
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return [at for d in read_moves(folder) if not (TIME.fullmatch(at := str(d.get("at"))) and at < cutoff)]


def lifts(ats: Sequence[str]) -> str:
    """When the oldest of `ats` that is a time leaves the day, as `2026-12-21 09:14 UTC`; empty when none is a time."""
    times = [a for a in ats if TIME.fullmatch(a)]
    return (datetime.strptime(min(times), "%Y-%m-%dT%H:%M:%SZ") + timedelta(hours=24)).strftime("%Y-%m-%d %H:%M UTC") if times else ""


def lock(folder: Path) -> BinaryIO:
    """The sign-in's lock without waiting: LockHeld when a login, a read or a forget has it, FileNotFoundError once it is gone."""
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return try_lock(folder / "lock")


def _playwright_chromium() -> str | None:
    """Playwright's own full Chromium, newest build first; never its headless shell, which cannot show a window."""
    from localharness.tools.builtin.browser_plugin import _cache_root, _revision

    for build in sorted((d for d in _cache_root().glob("chromium-*") if d.is_dir()), key=_revision, reverse=True):
        for pattern in ("chrome-linux*/chrome", "chrome-mac*/Chromium.app/Contents/MacOS/Chromium"):
            if found := next(iter(sorted(build.glob(pattern))), None):
                return str(found)
    return None


def _only_mine(gid: int, me: int) -> bool:
    """Whether the group holds no account but `me` and root, so its write bit lets nobody else in."""
    import grp
    import pwd

    try:
        members = {pwd.getpwnam(n).pw_uid for n in grp.getgrgid(gid).gr_mem}
    except KeyError:
        return False
    return members | {u.pw_uid for u in pwd.getpwall() if u.pw_gid == gid} <= {0, me}


def _refusal(p: Path, config_dir: Path) -> str | None:
    if "/snap/" in str(p):
        return f"{p} is a snap package, which cannot open a profile outside its own folders. Install Chrome, or set browser.executable_path."
    with p.open("rb") as f:
        if f.read(4) not in _MAGIC:
            return f"{p} is not a browser binary (a wrapper script can be changed by any process of yours)."
    me, private = os.geteuid(), {}
    for q in (p, *p.parents):
        st = q.stat()
        if st.st_gid not in private:
            private[st.st_gid] = _only_mine(st.st_gid, me)
        open_to = st.st_mode & (stat.S_IWOTH if private[st.st_gid] else stat.S_IWGRP | stat.S_IWOTH)
        if st.st_uid not in (0, me) or open_to and not (q != p and st.st_mode & stat.S_ISVTX):
            return f"{q} is owned by another account or writable by one, so {p} could be replaced."
    workspace = discover_workspace_dir()
    if any(d.resolve() in (p, *p.parents) for d in (config_dir, *([workspace.parent] if workspace else []))):
        return f"{p} is inside a workspace or the config folder, which the model can write."
    return None


def trusted_browser(path: str | None, config_dir: Path) -> Path:
    """`path`, or the first installed browser that passes, as the real file a sign-in is opened with; BrowserRefused says why not."""
    if path and not Path(path).is_file():
        raise BrowserRefused(f"{path} is not a file.")
    reasons = []
    for found in (Path(c).resolve() for c in ([path] if path else [*_SYSTEM_BROWSERS, _playwright_chromium()])
                  if c and Path(c).is_file()):
        try:
            why = _refusal(found, config_dir)
        except OSError as e:
            why = f"{found} could not be checked: {e.strerror}."
        if why is None:
            return found
        reasons.append(why)
    raise BrowserRefused(reasons[0] if reasons else NO_BROWSER.format(python=sys.executable))
