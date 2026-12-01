"""Skill directories on disk: origins, validation rules as data, discovery, per-read checks and the listing budget."""
from __future__ import annotations

import errno
import os
import re
import stat
import unicodedata
from collections import Counter
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from localharness.config.paths import WORKSPACE_DIR_NAME, run_only
from localharness.core.content import MAX_REFERENCE_BYTES
from localharness.plugins.api import PLUGIN_NAME_RE

ORIGINS = (
    ("project", ".localharness/skills"),
    ("project", ".agents/skills"),
    ("machine", "skills"),
    ("bundled", "assets/skills"),
    ("plugin", "external-plugins"),  # one folder per loaded plugin, passed in by name; the rel is never read
)
PACKAGE_DIR = Path(__file__).resolve().parent.parent

MAX_ENTRIES = 256
MAX_PROJECT = 32
MAX_SKILLS = 64
MAX_PLUGIN = 400
MAX_NAME = 64
MAX_DESCRIPTION = 1024
NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")

OVER_256 = ("<origin> holds more than 256 entries; the rest are ignored", "remove or move skills you do not need")
NOT_REGULAR = ("<path> is not a regular file", "replace it with a regular file")
OUTSIDE = ("<dir> resolves outside <origin>", "replace the link with a directory")
CONTROL_PATH = ("<path> holds a control character", "rename it without control characters")
TOO_LARGE = ("<path> is over 200 KiB", "move detail into files under references/")
UNREADABLE = ("<path> is not readable UTF-8 text", "save it as UTF-8")
NO_FRONTMATTER = ("<path> has no frontmatter", "begin it with a --- line, then name and description, then a --- line")
UNPARSEABLE = ("<path> frontmatter is not valid YAML", "fix the YAML between the --- lines")
ANCHORS = ("<path> frontmatter uses YAML anchors or aliases", "write each value out in full")
NOT_MAPPING = ("<path> frontmatter is not a mapping with string values", "write name: and description: as plain text")
NO_NAME = ("<path> has no name", "add a name: line equal to the directory name")
BAD_NAME = ("<path> name <name> is not lowercase letters and digits joined by single hyphens", "rename it, for example release-notes")
LONG_NAME = ("<path> name <name> is over 64 characters", "shorten the name and the directory to 64 characters")
NAME_DIR = ("<path> name <name> differs from its directory", "make the name and the directory name equal")
BUNDLED_NAME = ("<path> name <name> is a bundled skill's name", "rename the skill and its directory")
NO_DESCRIPTION = ("<path> has no description", "add a description: line saying when to use the skill")
LONG_DESCRIPTION = ("<path> description is over 1024 characters", "shorten it to 1024 characters")
MULTILINE_DESCRIPTION = ("<path> description is more than one line", "write it on one line")
CONTROL_DESCRIPTION = ("<path> description holds a control character", "remove the control characters")
BAD_PURPOSE = ("<path> purpose is not one line of plain text", "write purpose: on one line")
BAD_TOOLS = ("<path> tools is not a list of tool names", "write tools: as a list of tool names")
BAD_REVIEW = (
    "<path> review is not critics from <critics> and checks as text",
    "write review: with critics: as a list of those names and checks: as text",
)
CAP_PROJECT = ("<dir> is past the 32 project skills kept", "remove project skills you do not need")
CAP_TOTAL = ("<dir> is past the 64 skills kept", "remove skills you do not need")
SHADOWED = ("<dir> is shadowed by <other>", "rename yours to keep both")
CAP_PLUGIN = ("<dir> is past the 400 skills kept for one plugin", "the plugin's other skills load")
NO_SOURCE = ("<dir> has no folder in the installed plugin", "reinstall the plugin")
RULES = (
    OVER_256, NOT_REGULAR, OUTSIDE, CONTROL_PATH, TOO_LARGE, UNREADABLE, NO_FRONTMATTER, UNPARSEABLE,
    ANCHORS, NOT_MAPPING, NO_NAME, BAD_NAME, LONG_NAME, NAME_DIR, BUNDLED_NAME, NO_DESCRIPTION,
    LONG_DESCRIPTION, MULTILINE_DESCRIPTION, CONTROL_DESCRIPTION, BAD_PURPOSE, BAD_TOOLS, BAD_REVIEW, CAP_PROJECT, CAP_TOTAL, SHADOWED,
)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    origin: str
    path: Path
    untrusted: bool
    purpose: str = ""
    tools: tuple[str, ...] | None = None
    critics: tuple[str, ...] | None = None
    checks: str = ""
    plugin: str | None = None
    source_dir: Path | None = None


@dataclass(frozen=True)
class Skipped:
    reason: str
    fix: str
    path: Path


def skip_line(skipped: Skipped) -> str:
    return f"skipped: {skipped.reason}. {skipped.fix}."


def _skip(pair: tuple[str, str], at: Path, /, **fields: object) -> Skipped:
    reason, fix = pair
    return Skipped(re.sub(r"<(\w+)>", lambda m: repr(str(fields[m.group(1)])), reason), fix, at)


Plugins = Mapping[str, tuple[Path, Mapping[str, Path]]]
PluginFolders = dict[Path, tuple[str, Mapping[str, Path]]]


def _origin_dirs(config_dir, project_root, folders=()) -> tuple[tuple[str, Path, Path], ...]:
    has_project = project_root is not None and (found := Path(project_root) / WORKSPACE_DIR_NAME).is_dir() and not run_only(found)
    bases = {"project": project_root if has_project else None, "machine": config_dir, "bundled": PACKAGE_DIR}
    found = []
    for label, rel in ORIGINS:
        if label == "plugin":
            for folder in folders:
                with suppress(OSError, RuntimeError, ValueError):
                    found.append((label, folder, folder.resolve()))
            continue
        if bases[label] is None:
            continue
        try:
            real_dir = Path(bases[label]).resolve() / rel
        except (OSError, RuntimeError, ValueError):
            continue
        found.append((label, Path(bases[label]) / rel, real_dir))
    return tuple(found)


def _entries(lexical_dir: Path, label: str = "") -> tuple[list[str], Skipped | None]:
    try:
        names = sorted(os.listdir(lexical_dir))
    except OSError:
        return [], None
    if label == "plugin":
        return names[:MAX_PLUGIN + 1], None
    if len(names) <= MAX_ENTRIES:
        return names, None
    return names[:MAX_ENTRIES], _skip(OVER_256, lexical_dir, origin=lexical_dir)


def _read(path: Path) -> str | tuple[str, str]:
    flags = (
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOCTTY", 0) | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        return NOT_REGULAR if exc.errno == errno.ELOOP else UNREADABLE
    chunks: list[bytes] = []
    total = 0
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return NOT_REGULAR
        if info.st_size > MAX_REFERENCE_BYTES:
            return TOO_LARGE
        while total <= MAX_REFERENCE_BYTES:
            chunk = os.read(fd, min(1 << 16, MAX_REFERENCE_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError:
        return UNREADABLE
    finally:
        os.close(fd)
    if total > MAX_REFERENCE_BYTES:
        return TOO_LARGE
    try:
        return b"".join(chunks).decode("utf-8-sig")
    except UnicodeDecodeError:
        return UNREADABLE


def _control(text: str) -> bool:
    return any(unicodedata.category(c)[0] == "C" or unicodedata.category(c) in ("Zl", "Zp") for c in text)


def _inside(directory: Path, real_dir: Path) -> bool:
    try:
        return directory.resolve().is_relative_to(real_dir)
    except (OSError, RuntimeError, ValueError):
        return False


def _load(skill_md: Path, lexical_dir: Path, real_dir: Path) -> str | Skipped:
    try:
        info = os.lstat(skill_md)
    except OSError:
        info = None
    if info is None or not stat.S_ISREG(info.st_mode):
        result = NOT_REGULAR
    elif not _inside(skill_md.parent, real_dir):
        return _skip(OUTSIDE, skill_md.parent, dir=skill_md.parent, origin=lexical_dir)
    elif _control(str(skill_md)):
        result = CONTROL_PATH
    elif info.st_size > MAX_REFERENCE_BYTES:
        result = TOO_LARGE
    else:
        result = _read(skill_md)
    return _skip(result, skill_md.parent, path=skill_md) if isinstance(result, tuple) else result


def _parse(text: str) -> dict | tuple[str, str]:
    lines = text.split("\n")
    if lines[0].rstrip() != "---":
        return NO_FRONTMATTER
    close = next((i for i, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), None)
    if close is None:
        return NO_FRONTMATTER
    front = "\n".join(lines[1:close])
    try:
        data = yaml.safe_load(front)
        # yaml.scan took 9.2 s on 40,000 open brackets where safe_load raised RecursionError on
        # 100,000 in 0.4 s (PyYAML 6.0.3, Python 3.12)
        anchored = any(isinstance(t, (yaml.AnchorToken, yaml.AliasToken)) for t in yaml.scan(front))
    except Exception:
        return UNPARSEABLE
    if anchored:
        return ANCHORS
    if not isinstance(data, dict):
        return NOT_MAPPING
    if any(data.get(key) is not None and not isinstance(data[key], str) for key in ("name", "description")):
        return NOT_MAPPING
    return data


def _check(label: str, lexical_dir: Path, real_dir: Path, entry: str, bundled: frozenset[str]) -> Skill | Skipped | None:
    skill_md = lexical_dir / entry / "SKILL.md"
    if not os.path.lexists(skill_md):
        return None
    text = _load(skill_md, lexical_dir, real_dir)
    return text if isinstance(text, Skipped) else check_text(label, entry, text, skill_md, bundled)


def check_text(label: str, entry: str, text: str, skill_md: Path, bundled: frozenset[str]) -> Skill | Skipped:
    """The checks discovery applies to a SKILL.md's text."""
    data = _parse(text)
    if isinstance(data, tuple):
        return _skip(data, skill_md.parent, path=skill_md)
    name = data.get("name")
    if name is None:
        return _skip(NO_NAME, skill_md.parent, path=skill_md)
    cut = name[:MAX_NAME]
    if not NAME.fullmatch(name):
        return _skip(BAD_NAME, skill_md.parent, path=skill_md, name=cut)
    if len(name) > MAX_NAME:
        return _skip(LONG_NAME, skill_md.parent, path=skill_md, name=cut)
    if name != entry:
        return _skip(NAME_DIR, skill_md.parent, path=skill_md, name=cut)
    if label != "bundled" and name in bundled:
        return _skip(BUNDLED_NAME, skill_md.parent, path=skill_md, name=cut)
    description = (data.get("description") or "").removesuffix("\n")
    if description.strip() == "":
        return _skip(NO_DESCRIPTION, skill_md.parent, path=skill_md)
    if len(description) > MAX_DESCRIPTION:
        return _skip(LONG_DESCRIPTION, skill_md.parent, path=skill_md)
    if description.splitlines() != [description]:
        return _skip(MULTILINE_DESCRIPTION, skill_md.parent, path=skill_md)
    if _control(description):
        return _skip(CONTROL_DESCRIPTION, skill_md.parent, path=skill_md)
    purpose = data.get("purpose")
    if purpose is not None and not (
        isinstance(purpose, str) and len(purpose) <= MAX_DESCRIPTION and not _control(purpose.removesuffix("\n"))
    ):
        return _skip(BAD_PURPOSE, skill_md.parent, path=skill_md)
    tools = data.get("tools")
    if tools is not None and not (
        isinstance(tools, list)
        and all(isinstance(t, str) and t and not any(c.isspace() for c in t) and not _control(t) for t in tools)
    ):
        return _skip(BAD_TOOLS, skill_md.parent, path=skill_md)
    from localharness.orchestrator.task_flow.panel import critic_names

    review = data.get("review")
    critics = checks = None
    valid = review is None
    if isinstance(review, dict):
        critics, checks = review.get("critics"), review.get("checks")
        names = critic_names()
        valid = (critics is None or isinstance(critics, list) and all(isinstance(c, str) and c in names for c in critics)) and (
            checks is None or isinstance(checks, str)
        )
    if not valid:
        return _skip(BAD_REVIEW, skill_md.parent, path=skill_md, critics=", ".join(sorted(critic_names())))
    return Skill(
        name, description, label, skill_md, label in ("project", "plugin"),
        (purpose or "").strip(), None if tools is None else tuple(dict.fromkeys(tools)),
        None if critics is None else tuple(dict.fromkeys(critics)), (checks or "").strip(),
    )


def read_skill(directory: Path, label: str) -> Skill | Skipped | None:
    """One skill directory read with discovery's checks, outside every discovery root."""
    return _check(label, directory.parent, directory.parent.resolve(), directory.name, frozenset())


def _own(item: Skill | Skipped | None, lexical: Path, plugins: PluginFolders) -> Skill | Skipped | None:
    """A skill read from a plugin's folder, named for its plugin and tied to its folder in the installed copy."""
    if lexical not in plugins or not isinstance(item, Skill):
        return item
    name, sources = plugins[lexical]
    source = sources.get(item.name)
    try:
        real_folder = source is not None and stat.S_ISDIR(os.lstat(source).st_mode)
    except OSError:
        real_folder = False
    if not real_folder:
        return _skip(NO_SOURCE, item.path.parent, dir=item.path.parent)
    return replace(item, plugin=name, source_dir=source)


def _scan(origins, plugins: PluginFolders = {}) -> tuple[tuple[str | None, Skill | Skipped], ...]:
    listed = [(label, lexical, real, *_entries(lexical, label)) for label, lexical, real in origins]

    def outcomes(row, bundled):
        label, lexical, real, names, _ = row
        return [(e, r) for e in names if (r := _own(_check(label, lexical, real, e, bundled), lexical, plugins)) is not None]

    done = {i: outcomes(row, frozenset()) for i, row in enumerate(listed) if row[0] == "bundled"}
    bundled = frozenset(e for found in done.values() for e, r in found if isinstance(r, Skill))
    rows: list[tuple[str | None, Skill | Skipped]] = []
    for i, row in enumerate(listed):
        rows += [(None, row[4])] if row[4] else []
        rows += done[i] if i in done else outcomes(row, bundled)
    kept: dict[str, Path] = {}
    project = 0
    per_plugin: Counter[str] = Counter()
    scanned = []
    for entry, item in rows:
        if isinstance(item, Skill):
            here = item.path.parent
            if item.plugin is not None:
                if entry in kept:
                    item = _skip(SHADOWED, here, dir=here, other=kept[entry])
                elif per_plugin[item.plugin] >= MAX_PLUGIN:
                    item = _skip(CAP_PLUGIN, here, dir=here)
                else:
                    kept[entry] = here
                    per_plugin[item.plugin] += 1
            elif item.origin == "project" and project >= MAX_PROJECT:
                item = _skip(CAP_PROJECT, here, dir=here)
            elif len(kept) >= MAX_SKILLS:
                item = _skip(CAP_TOTAL, here, dir=here)
            elif entry in kept:
                item = _skip(SHADOWED, here, dir=here, other=kept[entry])
            else:
                kept[entry] = here
                project += item.origin == "project"
        scanned.append((entry, item))
    return tuple(scanned)


def _hits(origins, name: str, plugins: PluginFolders = {}) -> list[Skill | Skipped]:
    """Outcomes for the directories called name, in origin order, validated alone."""
    named = [o for o in origins if name in _entries(o[1], o[0])[0]]
    reserved = any(o[0] == "bundled" and isinstance(_check(*o, name, frozenset()), Skill) for o in named)
    checked = ((o, _check(*o, name, frozenset({name}) if reserved else frozenset())) for o in named)
    return [r for o, item in checked if (r := _own(item, o[1], plugins)) is not None]


@dataclass
class SkillSet:
    skills: tuple[Skill, ...]
    skipped: tuple[Skipped, ...]
    origins: tuple[tuple[str, Path, Path], ...]
    loaded: list[Skill] = field(default_factory=list)
    plugins: PluginFolders = field(default_factory=dict)
    arguments: dict[str, str] = field(default_factory=dict)  # what the person typed after /name, for the turn that command starts

    @classmethod
    def discover(cls, config_dir, project_root, plugins: Plugins = {}) -> SkillSet:
        """Plugin values are (the plugin's derived skills folder, its skill folders in the installed copy)."""
        folders = {Path(folder): (name, sources) for name, (folder, sources) in plugins.items() if PLUGIN_NAME_RE.fullmatch(name)}
        origins = _origin_dirs(config_dir, project_root, tuple(folders))
        scanned = [item for _, item in _scan(origins, folders)]
        return cls(
            tuple(i for i in scanned if isinstance(i, Skill)),
            tuple(i for i in scanned if isinstance(i, Skipped)),
            origins,
            plugins=folders,
        )

    def add_plugins(self, config_dir, project_root, plugins: Plugins) -> None:
        """Re-discover with the loaded plugins' folders, keeping what was already loaded."""
        fresh = SkillSet.discover(config_dir, project_root, plugins)
        self.skills, self.skipped, self.origins, self.plugins = fresh.skills, fresh.skipped, fresh.origins, fresh.plugins

    def read_body(self, record: Skill) -> str | Skipped:
        """Return the whole SKILL.md text after repeating every discovery check."""
        here = record.path.parent
        for _, lexical, real in self.origins:
            if lexical == here.parent:
                return _load(record.path, lexical, real)
        return _skip(OUTSIDE, here, dir=here, origin=here.parent)

    def refresh(self) -> None:
        """Find every entry the start-time origins hold now, so a skill written since start joins the set."""
        for label, lexical, _real in self.origins:
            for entry in _entries(lexical, label)[0]:
                self.find(entry)

    def find(self, name) -> Skill | Skipped | None:
        """Look a typed name up, rescanning with the start-time workspace decision; the one method that grows the set."""
        if not isinstance(name, str) or len(name) > MAX_NAME or not NAME.fullmatch(name):
            return None
        live = next((s for s in self.skills if s.name == name), None)
        if live is not None:
            return live
        hits = _hits(self.origins, name, self.plugins)
        record = next((i for i in hits if isinstance(i, Skill)), None)
        if record is None:
            return hits[0] if hits else None
        here = record.path.parent
        if record.plugin is not None:
            if sum(s.plugin == record.plugin for s in self.skills) >= MAX_PLUGIN:
                return _skip(CAP_PLUGIN, here, dir=here)
        elif record.origin == "project" and sum(s.origin == "project" for s in self.skills) >= MAX_PROJECT:
            return _skip(CAP_PROJECT, here, dir=here)
        elif sum(s.plugin is None for s in self.skills) >= MAX_SKILLS:
            return _skip(CAP_TOTAL, here, dir=here)
        self.skills = self.skills + (record,)
        return record


LISTING_BUDGET_CHARS = 1_300


def shown(skills: tuple[Skill, ...]) -> tuple[tuple[str, str, str | None, int], ...]:
    """Rows of (name, label, description or None, fit_len) under the listing budget, project descriptions dropped first."""
    total = sum(len(s.description) for s in skills)
    order = sorted(range(len(skills)), key=lambda i: (skills[i].origin != "project", -len(skills[i].description), skills[i].name, i))
    dropped = set()
    for i in order:
        if total <= LISTING_BUDGET_CHARS:
            break
        dropped.add(i)
        total -= len(skills[i].description)
    slack = LISTING_BUDGET_CHARS - total
    return tuple(
        (s.name, s.origin, None, slack) if i in dropped else (s.name, s.origin, s.description, slack + len(s.description))
        for i, s in enumerate(skills)
    )
