"""The public docs say what the code does — checked against the code, not promised.

A docs change cannot be "done" because prose was edited. Each check below is a pure function
`check_*(...) -> list[str]` (one string per disagreement) that reads a document AND the code object
it describes, and every source of truth is imported, never typed out: `BUILTIN_PLUGINS`,
`global_only_paths`, `ASK_GLOBAL_ONLY_FIELDS`, `LAUNCH_KEYS`, the `ToolSchema` declaration
defaults, `plugin_summary`. Each check has a live test on the real file and
a "bites" test that feeds it one deliberate break and asserts a non-empty violation list, so no
check is vacuous.

Every live test is green: a doc found false later fails here, and the fix is to the doc (or the
code), never to the check.

These tests never invoke the CLI (Typer caches the terminal width at first import) and read plugins
from `BUILTIN_PLUGINS` only, never discovery (a dev venv may have other plugins installed).
"""
from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable

import pytest

from localharness.agent.gate_types import PROTECTED_CONFIG_DIR_ENTRIES
from localharness.channels.base import finding_item
from localharness.cli.schedule import DOWN_LINE
from localharness.cli.model_switch import LAUNCH_NO, LAUNCH_YES, ROW_LOCKED, ROW_WITHHELD
from localharness.cli.plugins_cmd import CONSENT, THIRD_PARTY_CONFIRM
from localharness.config.loader import (
    AGENT_CORE_GLOBAL_ONLY_SECTIONS, AGENT_GLOBAL_ONLY_FIELDS, ASK_GLOBAL_ONLY_FIELDS, HARNESS_GLOBAL_ONLY_FIELDS,
)
from localharness.config.models import ContextConfig, TaskFlowConfig
from localharness.config.plugin_sections import CORE_HARNESS_KEYS, global_only_paths
from localharness.config.skills import MAX_ENTRIES, ORIGINS
from localharness.config.trust import LAUNCH_KEYS, LAUNCH_MODEL_KEYS, LAUNCH_MODEL_KIND
from localharness.core.caps import Caps
from localharness.core.content import MAX_REFERENCE_BYTES
from localharness.orchestrator.task_flow.limits import FLOORS, LIMITS
from localharness.orchestrator.task_flow.verbs import GONE_VERBS
from localharness.plugins.api import Plugin, plugin_summary
from localharness.plugins import hook_runner
from localharness.plugins.builtin import BUILTIN_PLUGINS
from localharness.tools.base import ToolSchema
from tests.unit.test_release_docs import _BLOB, _REPO, _github_anchors

SRC = _REPO / "src" / "localharness"
_TREE = _BLOB.replace("/blob/", "/tree/")


# ---------------------------------------------------------------- helpers: read docs as structure

def _read(rel: str) -> str:
    return (_REPO / rel).read_text(encoding="utf-8")


def _fence(line: str) -> bool:
    return line.lstrip().startswith(("```", "~~~"))


def unfenced_lines(text: str) -> list[str]:
    """The text's lines with every fenced-code line (fences included) blanked; positions kept."""
    out, fenced = [], False
    for line in text.splitlines():
        if _fence(line):
            fenced = not fenced
            out.append("")
        else:
            out.append("" if fenced else line)
    return out


def _heading(line: str) -> tuple[int, str] | None:
    m = re.match(r"(#{1,6}) (.+)", line)
    return (len(m.group(1)), m.group(2).strip()) if m else None


def section(text: str, heading: str, *, prefix: bool = False) -> str | None:
    """The body under `heading` (a whole heading line such as "## Plugins", outside code fences)
    up to the next heading of the same or a higher level; None when the heading is absent. With
    `prefix`, the heading line need only start with `heading` (for "## 5." style numbering)."""
    raw, plain = text.splitlines(), unfenced_lines(text)
    level = len(heading) - len(heading.lstrip("#"))
    for i, line in enumerate(plain):
        if line.strip() == heading or (prefix and line.startswith(heading)):
            for j in range(i + 1, len(plain)):
                h = _heading(plain[j])
                if h and h[0] <= level:
                    return "\n".join(raw[i + 1:j])
            return "\n".join(raw[i + 1:])
    return None


def ticks(text: str) -> list[str]:
    """Every single-backtick code span outside fenced code, in order."""
    return [m.group(1) for line in unfenced_lines(text)
            for m in re.finditer(r"(?<!`)`([^`\n]+)`(?!`)", line)]


def tables(text: str) -> list[list[list[str]]]:
    """Each markdown table outside fenced code as rows of stripped cells (separator rows dropped)."""
    out: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in [*unfenced_lines(text), ""]:
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                current.append(cells)
        elif current:
            out.append(current)
            current = []
    return out


def table_rows(section_text: str) -> list[list[str]]:
    """The rows of the first table in `section_text` (header first), or []."""
    found = tables(section_text)
    return found[0] if found else []


def bullets(text: str) -> list[tuple[str, str]]:
    """(nearest heading, bullet text with its continuation lines) for every `- ` list item."""
    out: list[tuple[str, str]] = []
    heading, current = "", None
    for line in [*unfenced_lines(text), ""]:
        if (h := _heading(line)) is not None:
            heading = h[1]
        if line.startswith("- ") or (h is not None) or not line.strip() or not line.startswith(" "):
            if current is not None:
                out.append(current)
                current = None
        if line.startswith("- "):
            current = (heading, line)
        elif current is not None and line.startswith(" ") and line.strip():
            current = (current[0], current[1] + "\n" + line)
    return out


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", "\n".join(unfenced_lines(text))) if p.strip()]


# ---------------------------------------------------------------- check 3: machine-level-only list

MACHINE_ONLY_HEADING = "### Machine-level-only settings"
_DOTPATH = re.compile(r"(?:<name>|[a-z_][a-z0-9_]*)(?:(?:\.[a-z_][a-z0-9_]*)+(?:\.\*)?|\.\*)")
_FILE_SUFFIXES = (".yaml", ".yml", ".md", ".py", ".json", ".env", ".toml", ".txt")


def machine_only_code_set(plugins: Iterable[type[Plugin]] | None = None) -> frozenset[str]:
    """Every setting only the machine-level (global) config may set, computed from code: each
    bundled plugin's GLOBAL_ONLY fields, the `permissions.ask` keys a project may not set, the core
    harness keys in HARNESS_GLOBAL_ONLY_FIELDS, `<name>.enabled` for a plugin you install (an
    AgentConfigModel may not mark GLOBAL_ONLY at all — the loader refuses such a plugin), and
    AGENT_GLOBAL_ONLY_FIELDS, the agent-file keys the loader re-resolves from the global layer
    (`memory.embedding_model`, `permissions.budget.kill_file`), and `<section>.*` for each core agent
    section only the global layer may set (AGENT_CORE_GLOBAL_ONLY_SECTIONS)."""
    plugins = BUILTIN_PLUGINS if plugins is None else tuple(plugins)
    paths = {f"{P.manifest.name}.{p}" for P in plugins for p in global_only_paths(P.ConfigModel)}
    paths |= ({f"permissions.ask.{f}" for f in ASK_GLOBAL_ONLY_FIELDS} | HARNESS_GLOBAL_ONLY_FIELDS
              | AGENT_GLOBAL_ONLY_FIELDS)
    return frozenset(paths | {"<name>.enabled"} | {f"{s}.*" for s in AGENT_CORE_GLOBAL_ONLY_SECTIONS})


def check_machine_only_list(security_text: str, code_set: frozenset[str] | None = None) -> list[str]:
    """SECURITY.md's `### Machine-level-only settings` list equals the code's set, both ways. The
    list is the backticked dot-paths on the section's bullet lines (`- `), a whole core section
    such as `server` (one token, no dot), and `<section>.*`; prose in the section — e.g. the tighten-only rules no
    code set enumerates — is not compared."""
    code = machine_only_code_set() if code_set is None else code_set
    body = section(security_text, MACHINE_ONLY_HEADING)
    if body is None:
        return [f"SECURITY.md has no '{MACHINE_ONLY_HEADING}' section"]
    doc = {t for _h, b in bullets(body) for t in ticks(b)
           if (_DOTPATH.fullmatch(t) or t in CORE_HARNESS_KEYS) and not t.endswith(_FILE_SUFFIXES)}
    return ([f"machine-level only in code, not listed in SECURITY.md: {p}" for p in sorted(code - doc)]
            + [f"listed in SECURITY.md, not machine-level only in code: {p}" for p in sorted(doc - code)])


def test_machine_only_list_live():
    """SECURITY.md names every setting a project cannot set, exactly the code's set."""
    assert check_machine_only_list(_read("SECURITY.md")) == []


def test_machine_only_list_holds_the_browser_entries_in_code_and_in_security_md():
    assert "browser.site_entries" in machine_only_code_set() and "`browser.site_entries`" in _read("SECURITY.md")


def test_machine_only_list_bites():
    code = machine_only_code_set()
    good = f"{MACHINE_ONLY_HEADING}\n\nA project cannot set these.\n\n" + "".join(
        f"- `{p}`\n" for p in sorted(code))
    assert check_machine_only_list(good, code) == []
    assert check_machine_only_list(good, code | {"image.timeout_s"}) == [
        "machine-level only in code, not listed in SECURITY.md: image.timeout_s"]
    dropped = good.replace("- `image.workflow`\n", "")
    assert check_machine_only_list(dropped, code) == [
        "machine-level only in code, not listed in SECURITY.md: image.workflow"]
    assert check_machine_only_list(good.replace("- `server`\n", ""), code) == [
        "machine-level only in code, not listed in SECURITY.md: server"]
    assert check_machine_only_list(good + "- `org`\n", code) == [
        "listed in SECURITY.md, not machine-level only in code: org"]
    assert check_machine_only_list(good.replace("- `task_flow.*`\n", ""), code) == [
        "machine-level only in code, not listed in SECURITY.md: task_flow.*"]
    assert check_machine_only_list(good + "- `memory.*`\n", code) == [
        "listed in SECURITY.md, not machine-level only in code: memory.*"]
    assert check_machine_only_list("## Something else\n", code)


# ---------------------------------------------------------------- check: what a private session keeps

PRIVATE_HEADING = "# Private sessions"


def _plain(text: str) -> str:
    return " ".join(text.replace("`", "").split()).rstrip(".;,")


def _kept_row(text: str) -> tuple[str, tuple[str, ...]]:
    label, _, globs = " ".join(text.split()).partition(" (")
    return _plain(label), tuple(re.findall(r"`([^`]+)`", globs))


def _show(row: tuple[str, tuple[str, ...]]) -> str:
    return f"{row[0]} ({', '.join(row[1])})"


def check_private_kept(security_text: str, kept: Iterable[tuple[str, tuple[str, ...]]]) -> list[str]:
    """The `# Private sessions` bullets of docs/private-sessions.md are exactly the invariant test's `KEPT`, label and globs, both ways."""
    body = section(security_text, PRIVATE_HEADING)
    if body is None:
        return [f"docs/private-sessions.md has no '{PRIVATE_HEADING}' section"]
    doc = {_kept_row(b[2:]) for _h, b in bullets(body)}
    code = {(_plain(label), tuple(globs)) for label, globs in kept}
    return ([f"kept in code, not listed in SECURITY.md: {_show(x)}" for x in sorted(code - doc)]
            + [f"listed in SECURITY.md, not kept in code: {_show(x)}" for x in sorted(doc - code)])


def test_private_kept_live():
    from tests.integration.test_private_session_e2e import KEPT
    assert check_private_kept(_read("docs/private-sessions.md"), KEPT) == []


def test_private_kept_bites():
    kept = [("the model server with its state and logs", ("server", "server/*")), ("phone pairing", ("mobile/*",))]
    good = f"{PRIVATE_HEADING}\n\nWhat stays:\n\n" + "".join(
        f"- {label} ({', '.join(f'`{g}`' for g in globs)})\n" for label, globs in kept)
    assert check_private_kept(good, kept) == []
    assert check_private_kept(good, [*kept, ("the speed ledger", ("speed_stats.json",))]) == [
        "kept in code, not listed in SECURITY.md: the speed ledger (speed_stats.json)"]
    assert check_private_kept(good + "- the project's memory (`memory/*`)\n", kept) == [
        "listed in SECURITY.md, not kept in code: the project's memory (memory/*)"]
    assert check_private_kept(good.replace("- phone pairing (`mobile/*`)\n", ""), kept) == [
        "kept in code, not listed in SECURITY.md: phone pairing (mobile/*)"]
    assert check_private_kept(good, [kept[0], ("phone pairing", ("mobile/*", "audit.jsonl"))]) == [
        "kept in code, not listed in SECURITY.md: phone pairing (mobile/*, audit.jsonl)",
        "listed in SECURITY.md, not kept in code: phone pairing (mobile/*)"]
    assert check_private_kept("## Something else\n", kept)


def test_the_context_page_and_the_setting_say_when_a_file_read_again_stays_whole():
    said = "While the window is under half full, a file read again the same way stays whole."
    assert said in _read("docs/architecture/context-and-memory.md")
    assert said in ContextConfig.model_fields["tool_result_eviction"].description


def test_the_docs_name_the_projects_run_folder():
    """SECURITY.md's Scratch section, the private sessions page and the README name the project's `.localharness/run/`."""
    for text, heading in ((_read("SECURITY.md"), "## Scratch"), (_read("docs/private-sessions.md"), PRIVATE_HEADING)):
        assert ".localharness/run/" in (section(text, heading) or ""), heading
    assert ".localharness/run/" in _read("README.md")


# ---------------------------------------------------------------- check: the launch keys the record holds

LLAMA_CONFIG_INI = "/etc/llama.cpp/config.ini"


def check_launch_keys_doc(security_text: str, launch_keys: Iterable[str] | None = None,
                          model_keys: Iterable[str] | None = None) -> list[str]:
    """SECURITY.md names every key of `trust.LAUNCH_KEYS` and `trust.LAUNCH_MODEL_KEYS`, the
    `launch_model` kind, and the root-owned llama.cpp `config.ini` the record cannot cover. The
    names are the backticked tokens of the paragraphs that mention the kind, so a key that only
    appears elsewhere in the file does not count."""
    launch = tuple(LAUNCH_KEYS if launch_keys is None else launch_keys)
    model = tuple(LAUNCH_MODEL_KEYS if model_keys is None else model_keys)
    named = {t for para in paragraphs(security_text) if f"`{LAUNCH_MODEL_KIND}`" in para
             for t in ticks(para)}
    out = [f"launch key not named in SECURITY.md: {k}" for k in (*launch, *model) if k not in named]
    if LAUNCH_MODEL_KIND not in named:
        out.append("the launch_model kind is not named")
    if LLAMA_CONFIG_INI not in named:
        out.append(f"{LLAMA_CONFIG_INI} is not named")
    return out


def test_launch_keys_doc_live():
    """SECURITY.md names all thirteen launch keys, the seven model keys, the kind and the gap."""
    assert check_launch_keys_doc(_read("SECURITY.md")) == []


def test_launch_keys_doc_bites():
    keys, model = LAUNCH_KEYS, LAUNCH_MODEL_KEYS
    good = ("The record holds " + ", ".join(f"`{k}`" for k in keys) + ". The kind `launch_model` holds "
            + ", ".join(f"`{k}`" for k in model) + f". `{LLAMA_CONFIG_INI}` is outside it.\n")
    assert check_launch_keys_doc(good) == []
    assert check_launch_keys_doc(good) == check_launch_keys_doc(good), "stable across two runs"
    assert check_launch_keys_doc(good.replace("`config_ini`", "config_ini")) == [
        "launch key not named in SECURITY.md: config_ini"]
    assert check_launch_keys_doc(good.replace("`cache_ram`", "")) == [
        "launch key not named in SECURITY.md: cache_ram"]
    # without the kind no paragraph is the launch paragraph, so nothing else counts as named either
    unkinded = check_launch_keys_doc(good.replace("`launch_model`", "`launch-model`"))
    assert "the launch_model kind is not named" in unkinded
    assert {f"launch key not named in SECURITY.md: {k}" for k in (*keys, *model)} <= set(unkinded)
    assert check_launch_keys_doc(good.replace(f"`{LLAMA_CONFIG_INI}`", "the root-owned file")) == [
        f"{LLAMA_CONFIG_INI} is not named"]
    assert check_launch_keys_doc(good, [*keys, "brand_new_key"]) == [
        "launch key not named in SECURITY.md: brand_new_key"]
    # a key named only outside the paragraphs that carry the kind does not count
    assert check_launch_keys_doc(good.replace("`binary`", "binary") + "\n\nElsewhere: `binary`.\n") == [
        "launch key not named in SECURITY.md: binary"]
    assert check_launch_keys_doc("## Nothing\n") != []


_NUMBER_WORDS = dict(zip(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                          "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"), range(21)))


PROTECTED_LIST = re.compile(r"one (\w+)-entry list protects (.*?)\. ")


def check_protected_entries_doc(text: str, entries: Iterable[str] | None = None) -> list[str]:
    """SECURITY.md's `one <count>-entry list protects` sentence carries the count of
    `PROTECTED_CONFIG_DIR_ENTRIES` and names each entry once; the order is free."""
    entries = tuple(PROTECTED_CONFIG_DIR_ENTRIES if entries is None else entries)
    m = PROTECTED_LIST.search(" ".join(text.split()))
    if m is None:
        return ["the protected config-directory list is not found"]
    named = [t.removesuffix("/**") for t in re.findall(r"`([^`]+)`", m.group(2))]
    out = []
    if _NUMBER_WORDS.get(m.group(1)) != len(entries):
        out.append(f"SECURITY.md says {m.group(1)} protected entries, the code has {len(entries)}")
    out += [f"protected entry not named in SECURITY.md: {e}" for e in entries if e not in named]
    out += [f"not a protected entry: {n}" for n in dict.fromkeys(named) if n not in entries]
    out += [f"protected entry named twice: {n}" for n in dict.fromkeys(named) if named.count(n) > 1]
    return out


def test_protected_entries_doc():
    assert check_protected_entries_doc(_read("SECURITY.md")) == []


def test_protected_entries_doc_bites():
    good = _read("SECURITY.md")
    assert "nineteen-entry" in good
    assert check_protected_entries_doc(good.replace("nineteen-entry", "eighteen-entry")) == [
        f"SECURITY.md says eighteen protected entries, the code has {len(PROTECTED_CONFIG_DIR_ENTRIES)}"]
    assert len(check_protected_entries_doc(good.replace("nineteen-entry", "twenty-entry"))) == 1
    assert check_protected_entries_doc(good.replace("`overrides.yaml.lock`", "the overlay lock")) == [
        "protected entry not named in SECURITY.md: overrides.yaml.lock"]
    assert check_protected_entries_doc(good.replace("`model-library.json`", "`grants.yaml` `model-library.json`")) == [
        "protected entry named twice: grants.yaml"]
    assert check_protected_entries_doc(good.replace("`grants.yaml`,", "`grants.yaml`, `grants.yml`,", 1)) == [
        "not a protected entry: grants.yml"]
    assert check_protected_entries_doc("## Nothing\n") == ["the protected config-directory list is not found"]
    assert check_protected_entries_doc(good, [*PROTECTED_CONFIG_DIR_ENTRIES, "new.yaml"]) == [
        f"SECURITY.md says nineteen protected entries, the code has {len(PROTECTED_CONFIG_DIR_ENTRIES) + 1}",
        "protected entry not named in SECURITY.md: new.yaml"]


def check_key_file_doc(security_text: str, cap: int | None = None) -> list[str]:
    """SECURITY.md says what `start` does with `server.api_key_file`: that it opens it, the byte rule
    with the code's own `KEY_FILE_CAP`, what a refused file does, where the key may go, and that
    `doctor` still never opens it. The cap is read from the code, never typed here (IN-05)."""
    from localharness.provider.server import KEY_FILE_CAP

    cap = KEY_FILE_CAP if cap is None else cap
    text = " ".join(security_text.split())
    needles = {
        "that start opens the key file": "`server.api_key_file` is the one launch key `start` itself opens",
        "the byte rule": "one line of printable ASCII",
        "the size cap": f"at most {cap} bytes",
        "the refused-file outcome": "the session sends no key",
        "the destination rule": "an endpoint that is this machine",
        "doctor never opens it": "doctor never opens a key file",
        "the narrowing exceptions": "except `bind_all` and `require_api_key`, which are narrowed",
    }
    return [f"SECURITY.md does not say {what}" for what, needle in needles.items() if needle not in text]


def test_key_file_doc_live():
    assert check_key_file_doc(_read("SECURITY.md")) == []


def test_key_file_doc_bites():
    text = _read("SECURITY.md")
    assert check_key_file_doc(text.replace("at most 4096 bytes", "at most 1 bytes")) == [
        "SECURITY.md does not say the size cap"]
    assert check_key_file_doc(text, cap=99) == ["SECURITY.md does not say the size cap"]
    assert check_key_file_doc(text.replace("doctor never opens a key file", "doctor opens")) == [
        "SECURITY.md does not say doctor never opens it"]
    assert len(check_key_file_doc("## Nothing\n")) == 7


# ---------------------------------------------------------------- check: the launch boundary and the model route

LOCK_NEEDLES = ("cold launch or managed restart", "whatever the setting", "not an authorization boundary",
                "one tap and no question", "may be another machine")
STALE_DEFAULT = "today stops working"
MOBILE_NEEDLES = ("except `GET /api/model`, bearer only", "a model launch, whose confirm it can answer")


def _source_constant(rel: str, name: str):
    """The module-level literal `name` in the repo file `rel`, read with `ast` so no optional dependency imports."""
    return next(ast.literal_eval(n.value) for n in ast.parse(_read(rel)).body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


def _swap(text: str, phrase: str, new: str) -> str:
    return re.sub(r"\s+".join(map(re.escape, phrase.split())), lambda _: new, text)


def check_model_switch_doc(
    security_text: str, ttl: float = _source_constant("src/localharness/channels/mobile/channel.py", "CONFIRM_TOKEN_TTL_S"),
) -> list[str]:
    """SECURITY.md says the machine lock covers launches, who is refused whatever the setting, how long the confirm lives, and what the model route withholds."""
    mobile, paired = (" ".join((section(security_text, f"### {h}") or "").split())
                      for h in ("`localharness mobile`", "A paired phone or Discord account"))
    found = [f"SECURITY.md's mobile section does not say {n}" for n in (*MOBILE_NEEDLES, f"`{ROW_WITHHELD}`")
             if n not in mobile]
    found += [f"SECURITY.md's paired-phone section does not say {n}" for n in (*LOCK_NEEDLES, f"{int(ttl)} seconds")
              if n not in paired]
    return found + ([f"SECURITY.md's paired-phone section still says {STALE_DEFAULT}"] if STALE_DEFAULT in paired else [])


def test_model_switch_doc_live():
    assert check_model_switch_doc(_read("SECURITY.md")) == []


def test_model_switch_doc_bites():
    text = _read("SECURITY.md")
    for needle in LOCK_NEEDLES:
        assert check_model_switch_doc(_swap(text, needle, "x")) == [
            f"SECURITY.md's paired-phone section does not say {needle}"]
    for needle in MOBILE_NEEDLES:
        assert check_model_switch_doc(_swap(text, needle, "x")) == [f"SECURITY.md's mobile section does not say {needle}"]
    assert check_model_switch_doc(_swap(text, f"`{ROW_WITHHELD}`", "x")) == [
        f"SECURITY.md's mobile section does not say `{ROW_WITHHELD}`"]
    assert check_model_switch_doc(text, ttl=60.0) == ["SECURITY.md's paired-phone section does not say 60 seconds"]
    lock = "**What this does NOT cover.** The lock refuses"
    assert lock in text
    stale = text.replace(lock, f"It is `true` by default, so nothing you do from the phone or Discord {STALE_DEFAULT},\n\n{lock}", 1)
    assert check_model_switch_doc(stale) == [f"SECURITY.md's paired-phone section still says {STALE_DEFAULT}"]
    empty = check_model_switch_doc("## Nothing\n")
    assert len(empty) == len(MOBILE_NEEDLES) + 1 + len(LOCK_NEEDLES) + 1
    assert check_model_switch_doc("## Nothing\n") == empty


DENY_CLASS_NEEDLES = (
    "It also refuses `run/` folders (bar this session's `scratch/`) and the agent's own writes to `artifacts/` "
    "(not a script's). Nothing else there is protected.", "never asked, in every mode",
    "lands under `agents/<name>/tasks/` or `agents/<name>/sessions/`", "the delete or move of `agents/<name>` itself",
    "Nothing above those folders is refused", "not a barrier", "write forms that name no static target under those folders",
    "a non-recursive `chmod` at any target")


def check_deny_class_doc(security_text: str) -> list[str]:
    """SECURITY.md's approval-gate section states the deny class on an agent's task and session folders, what it leaves alone, and that it is not a barrier."""
    gate = " ".join((section(security_text, "## Human approval gate") or "").split())
    return [f"SECURITY.md's approval gate does not say {n}" for n in DENY_CLASS_NEEDLES if n not in gate]


def test_deny_class_doc_live():
    assert check_deny_class_doc(_read("SECURITY.md")) == []


def test_deny_class_doc_bites():
    text = _read("SECURITY.md")
    for needle in DENY_CLASS_NEEDLES:
        assert check_deny_class_doc(_swap(text, needle, "x")) == [f"SECURITY.md's approval gate does not say {needle}"]
    assert len(check_deny_class_doc("## Nothing\n")) == len(DENY_CLASS_NEEDLES)


MOBILE_DOC_NEEDLES = ("cannot be cancelled", "two requests for the server", "`active`", "`launches`")


def _page_constant(name: str) -> str:
    """The string of `const <name> = "...";` in the mobile reference page."""
    return re.search(rf'^const {name} = "([^"\n]*)";', _read("src/localharness/channels/mobile/ui/index.html"), re.M).group(1)


def check_mobile_model_doc(
    mobile_text: str, wake: str = _page_constant("MODEL_WAKE"),
    asleep: str = _source_constant("src/localharness/channels/mobile/server.py", "MODEL_LIST_NO_SESSION"),
) -> list[str]:
    """docs/mobile.md's What to expect says the launch confirm and quotes the shipped confirm, lock and asleep strings."""
    expect = " ".join((section(mobile_text, "## What to expect") or "").split())
    return [f"docs/mobile.md does not say {n}" for n in (*MOBILE_DOC_NEEDLES, *(f"`{q}`" for q in (
        LAUNCH_YES, LAUNCH_NO, ROW_LOCKED, asleep, wake))) if n not in expect]


def test_mobile_model_doc_live():
    assert check_mobile_model_doc(_read("docs/mobile.md")) == []


def test_mobile_model_doc_bites():
    text = _read("docs/mobile.md")
    wake = _page_constant("MODEL_WAKE")
    assert check_mobile_model_doc(_swap(text, f"`{wake}`", "x")) == [f"docs/mobile.md does not say `{wake}`"]
    assert check_mobile_model_doc(text, asleep="chat sleeping") == ["docs/mobile.md does not say `chat sleeping`"]
    needle = "two requests for the server"
    assert check_mobile_model_doc(_swap(text, needle, "x")) == [f"docs/mobile.md does not say {needle}"]
    empty = check_mobile_model_doc("## Nothing\n")
    assert len(empty) == len(MOBILE_DOC_NEEDLES) + 5
    assert check_mobile_model_doc("## Nothing\n") == empty


# ---------------------------------------------------------------- check: what the Plugins sentences say

CONSENT_PHRASES = ("from your package index", "runs its build steps")
TRUST_PHRASES = ("with your permissions", "in every session")
NEVER_SHOWN_ANCHORS = ("wherever a command displays it:", "It is never printed:")
INSTALL_TOKEN = "`localharness[<extras>]==<version>`"
TRUST_NEEDLES = ("`/plugins enable <name>`", "Enable in Plugins", *TRUST_PHRASES)
INSTALL_NEEDLES = (INSTALL_TOKEN, "the version you are running", "index your pip or uv configuration names",
                   "unpinned", "no hash checking", *CONSENT_PHRASES)
RESIDUAL_NEEDLES = ("prompt-injected agent", "`pip.conf`", "`uv.toml`", "`PATH`", "`?token=`")


def check_plugins_doc(security_text: str, consent: str = CONSENT[1], confirm: str = THIRD_PARTY_CONFIRM) -> list[str]:
    """The `### Plugins` bullets and paragraphs say what the trust question and the install trust and
    where a secret is never shown, and the consent and the question still say what the doc quotes."""
    whole = " ".join(security_text.split())
    body = section(security_text, "### Plugins") or ""
    flat = lambda parts: " ".join(" ".join(parts).split())
    seen = [(flat(b for _h, b in bullets(body) if "it is your trust grant" in b), TRUST_NEEDLES),
            (flat(b for _h, b in bullets(body) if INSTALL_TOKEN in b), INSTALL_NEEDLES),
            (flat(p for p in paragraphs(body) if "What this does NOT cover" in p), RESIDUAL_NEEDLES)]
    return ([f"SECURITY.md's list after {a} does not name {w}" for a in NEVER_SHOWN_ANCHORS
             for w in ("Plugins", "Configure") if w not in whole.partition(a)[2].split(". ")[0]]
            + [f"SECURITY.md does not say {n}" for text, needles in seen for n in needles if n not in text]
            + [f"the consent no longer says {p}" for p in CONSENT_PHRASES if p not in consent]
            + [f"the trust question no longer says {p}" for p in TRUST_PHRASES if p not in confirm])


def test_plugins_doc_live():
    assert check_plugins_doc(_read("SECURITY.md")) == []


def test_plugins_doc_bites():
    text = _read("SECURITY.md")
    assert check_plugins_doc(text.replace("no hash checking", "")) == ["SECURITY.md does not say no hash checking"]
    assert check_plugins_doc(text.replace("`pip.conf`", "")) == ["SECURITY.md does not say `pip.conf`"]
    assert check_plugins_doc(text.replace("Enable in Plugins", "")) == ["SECURITY.md does not say Enable in Plugins"]
    assert check_plugins_doc(text.replace("`?token=`", "")) == ["SECURITY.md does not say `?token=`"]
    moved = text.replace("Plugins and its Configure, `doctor`", "Plugins, `doctor`").replace(
        "show `**********`. The token comes only", "show `**********`. Configure too. The token comes only")
    assert check_plugins_doc(moved) == ["SECURITY.md's list after It is never printed: does not name Configure"]
    assert check_plugins_doc(text, consent=CONSENT[1].replace("from your package index", "from PyPI")) == [
        "the consent no longer says from your package index"]
    assert check_plugins_doc(text, confirm=THIRD_PARTY_CONFIRM.replace("in every session", "")) == [
        "the trust question no longer says in every session"]
    nothing = check_plugins_doc("## Nothing\n")
    assert len(nothing) == (2 * len(NEVER_SHOWN_ANCHORS) + len(TRUST_NEEDLES) + len(INSTALL_NEEDLES)
                            + len(RESIDUAL_NEEDLES))
    unnamed = text.replace("Plugins (the screen bare", "(the screen bare")
    assert check_plugins_doc(unnamed) == ["SECURITY.md's list after wherever a command displays it: does not name Plugins"]


# ---------------------------------------------------------------- check: the skills section

SKILLS_HEADING = "### Skills"
SKILLS_NEEDLES = (
    "`allowed-tools` grants nothing", "installs nothing", "](#project-instructions-files)",
    "one approval per file", "`guarded`", "`trusted`", "`auto`", "`read-only`", "`unattended`",
    f"{MAX_REFERENCE_BYTES // 1024} KiB", f"{MAX_ENTRIES} entries", "named gaps", "shows only the path",
    "`permissions.workspace_root`", "`mv staged .agents`", "`[budget: …]`", "off switch",
    "whole line", "about a second", "minutes", "covers no subcommand",
    "except the bundled one is a protected path", "the bundled set is not protected", "`bash_exec`",
)
ELSEWHERE_NEEDLES = (
    "`.agents/skills/` is protected the same way", "`permissions.ask.protected_config_dir_entries`",
    "A project skill is not that door", "the bundled `skill-creator` writes",
    "A script a skill names is the same case",
)
CLONE_NEEDLES = ("can load agent and division files and skills from it",
                 "config, agent files and skills load with no prompt")


def skills_dirs(origins: Iterable[tuple[str, str]] = ORIGINS) -> list[str]:
    """The directory each origin is named by in the doc, in precedence order."""
    return [("and " if at and label == "project" else "")
            + {"project": f"`{rel}/`", "machine": f"`~/.localharness/{rel}/`", "bundled": "the bundled set"}[label]
            for at, (label, rel) in enumerate(o for o in origins if o[0] != "plugin")]


def in_order(text: str, needles: Iterable[str]) -> list[str]:
    """Each needle that is absent from `text` or does not first appear after the previous one."""
    out, last = [], -1
    for n in needles:
        if (at := text.find(n)) <= last:
            out.append(n)
        else:
            last = at
    return out


def check_skills_doc(security_text: str) -> list[str]:
    """`### Skills` sits between Plugins and Machine-level-only settings as one prose paragraph that
    names the origins in precedence order and says what skills do and grant; the clone lists name skills."""
    body = section(security_text, SKILLS_HEADING)
    if body is None:
        return ["SECURITY.md has no ### Skills section"]
    whole, flat = (" ".join(t.split()) for t in (security_text, body))
    heads = [line.strip() for line in unfenced_lines(security_text) if _heading(line)]
    at = heads.index(SKILLS_HEADING)
    out = []
    if heads[max(at - 1, 0):at + 2] != ["### Plugins", SKILLS_HEADING, MACHINE_ONLY_HEADING]:
        out.append("### Skills is not between ### Plugins and ### Machine-level-only settings")
    if len(paragraphs(body)) != 1 or any(re.match(r"([-*+]|\d+\.) ", ln.lstrip()) for ln in body.splitlines()):
        out.append("the Skills section is not one paragraph of prose")
    listing = flat.split(" A project's skills load ")[0]
    out += [f"the Skills section does not name {d} in precedence order" for d in in_order(listing, skills_dirs())]
    out += [f"the Skills section does not say {n}" for n in SKILLS_NEEDLES if n not in flat]
    out += [f"SECURITY.md does not say {n}" for n in CLONE_NEEDLES if n not in whole]
    listed = PROTECTED_LIST.search(whole)
    after = whole[listed.end():] if listed else ""
    out += [f"SECURITY.md does not say {n} after the protected-entry list" for n in ELSEWHERE_NEEDLES[:2] if n not in after]
    out += [f"SECURITY.md does not say {n}" for n in ELSEWHERE_NEEDLES[2:] if n not in whole]
    if "tools/capabilities.py" in ticks(body):
        out.append("the Skills section names the capability-floor module in backticks")
    if "\N{SECTION SIGN}" in body:
        out.append("the Skills section carries a section sign")
    return out


def test_skills_doc_live():
    assert check_skills_doc(_read("SECURITY.md")) == []


def test_skills_doc_bites():
    text = _read("SECURITY.md")
    body = section(text, SKILLS_HEADING)
    assert check_skills_doc("## Nothing\n") == ["SECURITY.md has no ### Skills section"]
    assert check_skills_doc(text.replace(SKILLS_HEADING + "\n", "### Other\n\nText.\n\n" + SKILLS_HEADING + "\n", 1)) == [
        "### Skills is not between ### Plugins and ### Machine-level-only settings"]
    for more in ("\n- x\n", "\n\nMore.\n"):
        assert check_skills_doc(text.replace(body, body.rstrip() + more + "\n")) == [
            "the Skills section is not one paragraph of prose"]
    kib = f"{MAX_REFERENCE_BYTES // 1024} KiB"
    assert check_skills_doc(text.replace(kib, "100 KiB")) == [f"the Skills section does not say {kib}"]
    assert check_skills_doc(text.replace("`[budget: …]`", "the note")) == [
        "the Skills section does not say `[budget: …]`"]
    assert check_skills_doc(text.replace(body, body.rstrip() + " See `tools/capabilities.py`.\n")) == [
        "the Skills section names the capability-floor module in backticks"]
    assert check_skills_doc(text.replace(body, body.rstrip() + " \N{SECTION SIGN}9.\n")) == [
        "the Skills section carries a section sign"]
    assert check_skills_doc(text.replace("agent files and skills load", "agent files load")) == [
        "SECURITY.md does not say config, agent files and skills load with no prompt"]
    assert check_skills_doc(re.sub(r"is\s+protected the same way", "is protected", text)) == [
        f"SECURITY.md does not say {ELSEWHERE_NEEDLES[0]} after the protected-entry list"]
    assert check_skills_doc(text.replace("A project skill is not that door", "A skill is no door")) == [
        f"SECURITY.md does not say {ELSEWHERE_NEEDLES[2]}"]
    for gone, pattern, instead in (("except the bundled one is a protected path", r"except\s+the\s+bundled\s+one\s+is", "is"),
                                   ("the bundled set is not protected", r"the\s+bundled\s+set\s+is\s+not\s+protected", "x"),
                                   ("`bash_exec`", r"`bash_exec`", "x")):
        assert check_skills_doc(re.sub(pattern, instead, text)) == [f"the Skills section does not say {gone}"]
    inside = text.replace("`server-floor.json`", "`.agents/skills/`, `server-floor.json`", 1)
    assert check_protected_entries_doc(inside) == ["not a protected entry: .agents/skills/"]
    assert check_protected_entries_doc(text) == []
    assert skills_dirs() == [
        "`.localharness/skills/`", "and `.agents/skills/`", "`~/.localharness/skills/`", "the bundled set"]
    assert check_skills_doc(re.sub(r",\s+then\s+the\s+bundled\s+set\s+inside\s+the\s+package,\s+whose\s+names\s+no\s+other"
                                   r"\s+skill\s+can\s+take", "", text)) == [
        "the Skills section does not name the bundled set in precedence order"]
    assert check_skills_doc(re.sub(r"\s+and\s+`\.agents/skills/`\s+in\s+a\s+project", "", text)) == [
        "the Skills section does not name and `.agents/skills/` in precedence order"]
    assert in_order("`b` then `a`", ["`a`", "`b`"]) == ["`b`"]
    assert in_order("`a` then `b`", ["`a`", "`b`", "`c`"]) == ["`c`"]
    assert in_order("`a` `a`", ["`a`", "`a`"]) == ["`a`"]


# ---------------------------------------------------------------- check 4: three declaration readers

READERS = {"tools/capabilities.py": None, "agent/gate.py": "gate_family",
           "agent/context.py": "result_origin"}
DECLARATIONS = ("ingest", "host", "result_origin", "gate_family")


def declaration_defaults() -> dict[str, str]:
    """The fail-closed default of each tool declaration, from `ToolSchema` (None renders `none`)."""
    return {d: "none" if (v := ToolSchema.model_fields[d].default) is None else str(v)
            for d in DECLARATIONS}


def check_three_readers(security_text: str, defaults: dict[str, str] | None = None) -> list[str]:
    """SECURITY.md's paragraph that names `tools/capabilities.py` (the floor) also names
    `agent/gate.py` with `gate_family` and `agent/context.py` with `result_origin`; every file it
    names exists and each named identifier is read there; and it states each declaration's
    default as `<declaration>: <default>` equal to `ToolSchema`'s."""
    defaults = declaration_defaults() if defaults is None else defaults
    para = next((p for p in paragraphs(security_text) if "tools/capabilities.py" in ticks(p)), None)
    if para is None:
        return ["SECURITY.md has no paragraph naming `tools/capabilities.py`"]
    spans = ticks(para)
    out = [f"`{t}` does not exist under src/localharness" for t in spans
           if t.endswith(".py") and not (SRC / t).is_file()]
    for path, name in READERS.items():
        if path not in spans:
            out.append(f"the declarations paragraph does not name `{path}`")
        if name is not None:
            if name not in spans:
                out.append(f"the declarations paragraph does not name `{name}` (read by {path})")
            if (SRC / path).is_file() and name not in (SRC / path).read_text(encoding="utf-8"):
                out.append(f"{path} does not read `{name}`")
    stated = {m.group(1): m.group(2) for t in spans if (m := re.fullmatch(r"(\w+): (\S+)", t))}
    for d, want in defaults.items():
        if stated.get(d) != want:
            out.append(f"the declarations paragraph states `{d}: {stated.get(d)}`, "
                       f"ToolSchema's default is `{d}: {want}`")
    return out


def test_three_readers_live():
    """SECURITY.md names the floor, the gate and the context store by file, with the real defaults."""
    assert check_three_readers(_read("SECURITY.md")) == []


def _good_readers_paragraph(defaults: dict[str, str]) -> str:
    stated = ", ".join(f"`{d}: {v}`" for d, v in defaults.items())
    return ("The floor (`tools/capabilities.py`), the gate (`agent/gate.py`, `gate_family`) and the "
            f"context store (`agent/context.py`, `result_origin`) read one declaration: {stated}.\n")


def test_three_readers_bites():
    defaults = declaration_defaults()
    good = _good_readers_paragraph(defaults)
    assert check_three_readers(good) == []
    found = check_three_readers(good.replace("agent/gate.py", "agent/gates.py"))
    assert "`agent/gates.py` does not exist under src/localharness" in found, found
    assert check_three_readers(good, {**defaults, "ingest": "none"})
    assert check_three_readers("Nothing about the floor.\n")


# ---------------------------------------------------------------- check 5: the plugins table

TABLE_HEADER = ["Name", "What it does", "Default", "How to switch"]


def _norm(cell: str) -> str:
    return " ".join(cell.replace("`", "").split())


def check_plugins_table(md_text: str, heading: str = "## Plugins",
                        plugins: Iterable[type[Plugin]] | None = None) -> list[str]:
    """The table under `heading` (the one whose header is Name | What it does | Default | How to
    switch, else the first) has one row per bundled plugin in `BUILTIN_PLUGINS` order: What it
    does == `plugin_summary` (what `plugins list` prints); Default starts `on`/`off` and names
    `localharness[<extra>]` exactly when the plugin needs one; How to switch carries the command
    that changes the default state, and for a plugin off by default `--set <key>` for each of its
    setup keys."""
    plugins = BUILTIN_PLUGINS if plugins is None else tuple(plugins)
    body = section(md_text, heading)
    if body is None:
        return [f"no '{heading}' section"]
    found = tables(body)
    rows = next((t for t in found if t[0] == TABLE_HEADER), found[0] if found else [])
    if not rows:
        return [f"no table under '{heading}'"]
    out = [] if rows[0] == TABLE_HEADER else [f"header is {rows[0]}, want {TABLE_HEADER}"]
    want = [P.manifest.name for P in plugins]
    if (names := [_norm(r[0]) for r in rows[1:]]) != want:
        out.append(f"rows are {names}, want {want} (BUILTIN_PLUGINS order)")
    for P, row in zip(plugins, rows[1:]):
        m = P.manifest
        if len(row) != 4:
            out.append(f"{m.name}: {len(row)} cells, want 4")
            continue
        _name, what, default, switch = (_norm(c) for c in row)
        if what != _norm(plugin_summary(P)):
            out.append(f"{m.name}: What it does is {what!r}, plugins list says {_norm(plugin_summary(P))!r}")
        state = "on" if m.enabled_by_default else "off"
        if not default.startswith(state):
            out.append(f"{m.name}: Default is {default!r}, the plugin is {state} by default")
        extra = f"localharness[{m.requires_extra}]"
        if m.requires_extra and extra not in default:
            out.append(f"{m.name}: Default does not name {extra}")
        if not m.requires_extra and "localharness[" in default:
            out.append(f"{m.name}: Default names an extra the plugin does not need")
        verb = "disable" if m.enabled_by_default else "enable"
        if f"localharness plugins {verb} {m.name}" not in switch:
            out.append(f"{m.name}: How to switch lacks `localharness plugins {verb} {m.name}`")
        if not m.enabled_by_default:
            out += [f"{m.name}: How to switch lacks `--set {s.key}`" for s in m.setup
                    if f"--set {s.key}" not in switch]
    return out


def test_plugins_table_readme_live():
    """README's plugins table is the bundled plugin list, as `plugins list` shows it."""
    assert check_plugins_table(_read("README.md")) == []


def test_index_md_lists_the_bundled_plugins():
    """INDEX.md (internal, git-ignored) names every bundled plugin under its generated plugins section."""
    if not (_REPO / "INDEX.md").is_file():
        pytest.skip("INDEX.md is git-ignored; checked locally at close-out")
    body = section(_read("INDEX.md"), "## Bundled plugins")
    assert body is not None, "no '## Bundled plugins' section"
    rows = tables(body)[0][1:]
    assert sorted(_norm(r[0]) for r in rows) == sorted(P.manifest.name for P in BUILTIN_PLUGINS)


def _good_table() -> str:
    rows = []
    for P in BUILTIN_PLUGINS:
        m = P.manifest
        default = ("on" if m.enabled_by_default else "off") + (
            f"; needs `localharness[{m.requires_extra}]`" if m.requires_extra else "")
        verb = "disable" if m.enabled_by_default else "enable"
        sets = "".join(f" --set {s.key}=..." for s in m.setup) if not m.enabled_by_default else ""
        rows.append(f"| `{m.name}` | {plugin_summary(P)} | {default} | "
                    f"`localharness plugins {verb} {m.name}{sets}` |")
    return "## Plugins\n\n| " + " | ".join(TABLE_HEADER) + " |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"


def test_plugins_table_bites():
    good = _good_table()
    assert check_plugins_table(good) == []
    lines = good.splitlines()
    swapped = "\n".join([*lines[:4], lines[5], lines[4], *lines[6:]])
    assert check_plugins_table(swapped)
    image_row = next(line for line in lines if line.startswith("| `image`"))
    assert check_plugins_table(good.replace(image_row, image_row.replace("| off |", "| on |")))
    assert check_plugins_table(good.replace("Name | What it does", "Plugin | What it does"))


# ---------------------------------------------------------------- check 7: CHANGELOG

def changelog_slice(text: str) -> str:
    """`## [Unreleased]`, `## [0.42.0]`, `## [0.41.4]`, `## [0.41.3]`, `## [0.41.2]`, `## [0.41.1]`, `## [0.41.0]`, `## [0.40.1]`, `## [0.40.0]`, `## [0.39.0]`, `## [0.38.0]`, `## [0.37.0]`, `## [0.36.0]`, `## [0.35.0]`, `## [0.34.2]`, `## [0.34.1]`, `## [0.34.0]`, `## [0.33.0]`, `## [0.32.0]`, `## [0.31.0]`, `## [0.30.0]`, `## [0.29.2]`, `## [0.29.1]` and `## [0.29.0]`, each up to the next `## [` heading, plus `## [0.16.0]` if that heading exists."""
    lines = text.splitlines()

    def entry(title: str) -> list[str]:
        start = next((i for i, line in enumerate(lines) if line.startswith(title)), None)
        if start is None:
            return []
        end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("## [")), len(lines))
        return lines[start:end]
    return "\n".join(entry("## [Unreleased]") + entry("## [0.42.0]") + entry("## [0.41.4]") + entry("## [0.41.3]") + entry("## [0.41.2]") + entry("## [0.41.1]") + entry("## [0.41.0]") + entry("## [0.40.1]") + entry("## [0.40.0]") + entry("## [0.39.0]") + entry("## [0.38.0]") + entry("## [0.37.0]") + entry("## [0.36.0]") + entry("## [0.35.0]") + entry("## [0.34.2]") + entry("## [0.34.1]") + entry("## [0.34.0]") + entry("## [0.33.0]") + entry("## [0.32.0]") + entry("## [0.31.0]") + entry("## [0.30.0]") + entry("## [0.29.2]") + entry("## [0.29.1]") + entry("## [0.29.0]") + entry("## [0.16.0]"))


IMAGE_FIRST_RELEASE = "- **Image generation, as a plugin"
GUARDRAILS_BULLET = "- **`GUARDRAILS.md` reaches the model with memory on or off.**"


def check_changelog_items(text: str) -> list[str]:
    """The release entry names the four user-visible changes: the `localharness plugins` command
    and its verbs, the settings keys (`memory.enabled` replacing deprecated `org.memory_enabled`,
    `image.comfyui_url`, `dispatch.discord.*`), and the image plugin's first release under Added."""
    entry = changelog_slice(text)
    if not entry:
        return ["CHANGELOG has no ## [Unreleased] entry"]
    items = bullets(entry)
    out = []
    plugins_cmd = " ".join(b for _h, b in items if "localharness plugins" in b)
    out += [f"no bullet names `localharness plugins` with `{v}`" for v in ("list", "info", "enable", "disable")
            if not re.search(rf"\b{v}\b", plugins_cmd)]
    if not any("org.memory_enabled" in b and "memory.enabled" in b.replace("org.memory_enabled", "")
               and ("deprecat" in b.lower() or "deprecat" in h.lower()) for h, b in items):
        out.append("no bullet says `org.memory_enabled` is deprecated in favour of `memory.enabled`")
    out += [f"the entry does not name `{k}`" for k in ("image.comfyui_url", "dispatch.discord.") if k not in entry]
    if not any(b.startswith(IMAGE_FIRST_RELEASE) and h == "Added" for h, b in items):
        out.append("no Added bullet for the image plugin's first release")
    return out


def check_changelog_structure(text: str) -> list[str]:
    """Every line of the entry is a heading, a list item or its indented continuation, a table row,
    fenced code, or the intro paragraph above the first `###` — so a clobbered bullet head cannot
    hide as a stray line; and the `GUARDRAILS.md` bullet keeps its head."""
    entry = changelog_slice(text)
    out = []
    in_intro = True
    for raw, line in zip(entry.splitlines(), unfenced_lines(entry)):
        if line.startswith(("### ", "## [")):
            in_intro = line.startswith("## [")  # each release entry has its own intro
        if in_intro or not line.strip() or raw != line:
            continue
        if not (line.startswith(("#", "- ", "|")) or re.match(r" {2,}\S", line)):
            out.append(f"stray line in the release entry: {line!r}")
    if GUARDRAILS_BULLET not in entry:
        out.append(f"no bullet starting {GUARDRAILS_BULLET!r}")
    return out


def check_changelog(text: str) -> list[str]:
    return check_changelog_items(text) + check_changelog_structure(text)


def test_changelog_items_live():
    """The CHANGELOG names every user-visible change of the plugin release."""
    assert check_changelog_items(_read("CHANGELOG.md")) == []


def test_changelog_structure_live():
    """No CHANGELOG bullet has lost its head (the GUARDRAILS.md item renders as a bullet)."""
    assert check_changelog_structure(_read("CHANGELOG.md")) == []


def test_the_0_21_0_changelog_entry_tells_the_three_plugins_changes_in_user_terms():
    entry = re.search(r"^## \[0\.21\.0\].*?(?=^## \[|\Z)", _read("CHANGELOG.md"), re.M | re.S).group(0)
    flat = " ".join(entry.replace("**", "").split())
    assert len(re.findall(r"^- ", entry, re.M)) == 3
    for needle in ("kill -INT", "as `/quit` does", "trap '' INT", "a third time", "Turn cancelled.",
                   "/plugins on a terminal now opens Plugins", "after one consent", "your conversation is kept",
                   "`localharness plugins` still works"):
        assert needle in flat, needle


RELEASE_0_26_0_HEADER = "## [0.26.0] — 2026-10-31"
RELEASE_0_26_0_NEEDLES = (
    "### Added", "### Changed", "### Known limitations",
    "`/task new [objective]`", "`/task research`", "`/task plan [change]`", "`/task run`",
    "`/task show [doc]`", "`/task accept [doc]`", "`/task stop`", "`/task clear`",
    "`task_flow`", "`PROTOCOL_VERSION` is 11",
    "No live run", "defence in depth, not a barrier", "global files only", "quality, not safety", "half-edited",
)


def check_0_26_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.26.0 entry exists, names the eight verbs, `task_flow`, protocol 11 and the recorded limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_26_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_26_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.26.0 entry does not say {n}" for n in RELEASE_0_26_0_NEEDLES if n not in flat]


def test_the_0_26_0_changelog_entry_live():
    assert check_0_26_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_26_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_26_0_NEEDLES:
        assert check_0_26_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.26.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_26_0_HEADER} entry"]
    assert check_0_26_0_entry(_swap(good, RELEASE_0_26_0_HEADER, "## [0.26.0] — 2026-11-01")) == missing
    assert check_0_26_0_entry("## Nothing\n") == missing


RELEASE_0_27_0_HEADER = "## [0.27.0] — 2026-11-01"
RELEASE_0_27_0_NEEDLES = (
    "### Added", "### Changed", "### Known limitations",
    "`done`", ".localharness/scratchpad/<agent>/t<n>/", "whether it finished or not",
    "`blockers`", "`notes`", "`PROTOCOL_VERSION` is 12", "three rounds", "read as written",
    "the web pair", "a full turn",
    "word counts as warnings", "stuck detector's line", "`deny_patterns` list is the refusal available today",
    "`permissions.mode: read-only`", "No live run of the phone or an editor",
)


def check_0_27_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.27.0 entry exists, names `done`, the scratch folder, protocol 12, the web pair and the recorded limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_27_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_27_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.27.0 entry does not say {n}" for n in RELEASE_0_27_0_NEEDLES if n not in flat]


def test_the_0_27_0_changelog_entry_live():
    assert check_0_27_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_27_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_27_0_NEEDLES:
        assert check_0_27_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.27.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_27_0_HEADER} entry"]
    assert check_0_27_0_entry(_swap(good, RELEASE_0_27_0_HEADER, "## [0.27.0] — 2026-11-02")) == missing
    assert check_0_27_0_entry("## Nothing\n") == missing


RELEASE_0_27_2_HEADER = "## [0.27.2] — 2026-11-02"
RELEASE_0_27_2_NEEDLES = (
    "### Added", "### Changed", "### Known limitations",
    "`assets/critics/contract.md`", "to 9:", "`sessions/reply-draft.md`", "`sessions/reply-review.md`",
    "opened by the model", "`/task clear`", "The `answer` critic is gone", "`web_page_query`",
    "stuck detector", "never a gate",
)


def check_0_27_2_entry(text: str) -> list[str]:
    """CHANGELOG's 0.27.2 entry exists, names the contract, the score line, the round files, the model's open and the limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_27_2_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_27_2_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.27.2 entry does not say {n}" for n in RELEASE_0_27_2_NEEDLES if n not in flat]


def test_the_0_27_2_changelog_entry_live():
    assert check_0_27_2_entry(_read("CHANGELOG.md")) == []


def test_the_0_27_2_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_27_2_NEEDLES:
        assert check_0_27_2_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.27.2 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_27_2_HEADER} entry"]
    assert check_0_27_2_entry(_swap(good, RELEASE_0_27_2_HEADER, "## [0.27.2] — 2026-11-03")) == missing


RELEASE_0_27_4_HEADER = "## [0.27.4] — 2026-11-02"
RELEASE_0_27_4_NEEDLES = (
    "### Added", "### Changed", "### Known limitations",
    "Worth double-checking:", "tool-less turn", "warnings, not blockers", "under 5",
    "headed by its call", "reply with caveats", "unreviewed reply",
)


def check_0_27_4_entry(text: str) -> list[str]:
    """CHANGELOG's 0.27.4 entry exists, names the retelling, the warning tier, the handles, the caveat line and the limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_27_4_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_27_4_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.27.4 entry does not say {n}" for n in RELEASE_0_27_4_NEEDLES if n not in flat]


def test_the_0_27_4_changelog_entry_live():
    assert check_0_27_4_entry(_read("CHANGELOG.md")) == []


def test_the_0_27_4_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_27_4_NEEDLES:
        assert check_0_27_4_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.27.4 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_27_4_HEADER} entry"]
    assert check_0_27_4_entry(_swap(good, RELEASE_0_27_4_HEADER, "## [0.27.4] — 2026-11-03")) == missing


RELEASE_0_27_5_HEADER = "## [0.27.5] — 2026-11-02"
RELEASE_0_27_5_NEEDLES = (
    "### Added", "### Changed", "### Known limitations",
    "`/review`", "project_records.yaml", "Disputed <id>: <evidence>", "Question for you:",
    "not re-checked", "up to 10 checks", "stall rule is gone", "`task_flow.revisions.reply`",
)


def check_0_27_5_entry(text: str) -> list[str]:
    """CHANGELOG's 0.27.5 entry exists, names the command, the store, the moves, the endings and the limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_27_5_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_27_5_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.27.5 entry does not say {n}" for n in RELEASE_0_27_5_NEEDLES if n not in flat]


def test_the_0_27_5_changelog_entry_live():
    assert check_0_27_5_entry(_read("CHANGELOG.md")) == []


def test_the_0_27_5_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_27_5_NEEDLES:
        assert check_0_27_5_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.27.5 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_27_5_HEADER} entry"]
    assert check_0_27_5_entry(_swap(good, RELEASE_0_27_5_HEADER, "## [0.27.5] — 2026-11-03")) == missing


RELEASE_0_27_6_HEADER = "## [0.27.6] — 2026-11-03"
RELEASE_0_27_6_NEEDLES = (
    "### Changed", "### Fixed", "### Known limitations",
    "check and fix, twice", "check, then fix", "reply revised · N points raised", "reply ready (revised)",
    "in three sentences", "as \"you\"",
)


def check_0_27_6_entry(text: str) -> list[str]:
    """CHANGELOG's 0.27.6 entry exists, names the picker, the plain words, the form fix and the limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_27_6_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_27_6_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.27.6 entry does not say {n}" for n in RELEASE_0_27_6_NEEDLES if n not in flat]


def test_the_0_27_6_changelog_entry_live():
    assert check_0_27_6_entry(_read("CHANGELOG.md")) == []


def test_the_0_27_6_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_27_6_NEEDLES:
        assert check_0_27_6_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.27.6 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_27_6_HEADER} entry"]
    assert check_0_27_6_entry(_swap(good, RELEASE_0_27_6_HEADER, "## [0.27.6] — 2026-11-04")) == missing


RELEASE_0_27_7_HEADER = "## [0.27.7] — 2026-11-04"
RELEASE_0_27_7_NEEDLES = (
    "### Added", "### Changed", "### Fixed", "### Known limitations",
    "save_to", ".localharness/downloads/", "/clear", "review:", "critics:", "checks:", "scrolls",
)


def check_0_27_7_entry(text: str) -> list[str]:
    """CHANGELOG's 0.27.7 entry exists, names save_to, the saved-page asks, skill review, the scroll and the limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_27_7_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_27_7_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.27.7 entry does not say {n}" for n in RELEASE_0_27_7_NEEDLES if n not in flat]


def test_the_0_27_7_changelog_entry_live():
    assert check_0_27_7_entry(_read("CHANGELOG.md")) == []


def test_the_0_27_7_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_27_7_NEEDLES:
        assert check_0_27_7_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.27.7 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_27_7_HEADER} entry"]
    assert check_0_27_7_entry(_swap(good, RELEASE_0_27_7_HEADER, "## [0.27.7] — 2026-11-05")) == missing


RELEASE_0_28_0_HEADER = "## [0.28.0] — 2026-11-16"
RELEASE_0_28_0_NEEDLES = (
    "### Changed", "### Removed", "### Fixed", "### Known limitations",
    "same result as your identical call", "stopped early", "stuck_detector", "recovery_injection",
    "fetch_id", "Ctrl-C", "1,646",
)


def check_0_28_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.28.0 entry exists, names the pointer, the stop, the retired settings, the page id and the limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_28_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_28_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.28.0 entry does not say {n}" for n in RELEASE_0_28_0_NEEDLES if n not in flat]


def test_the_0_28_0_changelog_entry_live():
    assert check_0_28_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_28_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_28_0_NEEDLES:
        assert check_0_28_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.28.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_28_0_HEADER} entry"]
    assert check_0_28_0_entry(_swap(good, RELEASE_0_28_0_HEADER, "## [0.28.0] — 2026-11-17")) == missing


RELEASE_0_28_1_HEADER = "## [0.28.1] — 2026-11-17"
RELEASE_0_28_1_NEEDLES = (
    "### Added", "### Changed", "### Fixed", "### Security",
    "localharness start --private", ".localharness/run/", "Private chat", "mobile protocol 13", "LineDropped",
    "no-store", "trusts saved pages", "a follow-up is answered in its reply",
)


def check_0_28_1_entry(text: str) -> list[str]:
    """CHANGELOG's 0.28.1 entry exists, names the run folder, the private session and chat, protocol 13, the gate rows and the two fixes."""
    found = re.search(rf"^{re.escape(RELEASE_0_28_1_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_28_1_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.28.1 entry does not say {n}" for n in RELEASE_0_28_1_NEEDLES if n not in flat]


def test_the_0_28_1_changelog_entry_live():
    assert check_0_28_1_entry(_read("CHANGELOG.md")) == []


def test_the_0_28_1_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_28_1_NEEDLES:
        assert check_0_28_1_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.28.1 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_28_1_HEADER} entry"]
    assert check_0_28_1_entry(_swap(good, RELEASE_0_28_1_HEADER, "## [0.28.1] — 2026-11-16")) == missing


RELEASE_0_28_2_HEADER = "## [0.28.2] — 2026-11-17"
RELEASE_0_28_2_NEEDLES = (
    "### Changed", "### Fixed", "sdist", "nested `README.md`", "Rich's shared styles",
)


def check_0_28_2_entry(text: str) -> list[str]:
    """CHANGELOG's 0.28.2 entry exists, names the sdist's anchored include list and the color fix."""
    found = re.search(rf"^{re.escape(RELEASE_0_28_2_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_28_2_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.28.2 entry does not say {n}" for n in RELEASE_0_28_2_NEEDLES if n not in flat]


def test_the_0_28_2_changelog_entry_live():
    assert check_0_28_2_entry(_read("CHANGELOG.md")) == []


def test_the_0_28_2_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_28_2_NEEDLES:
        assert check_0_28_2_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.28.2 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_28_2_HEADER} entry"]
    assert check_0_28_2_entry(_swap(good, RELEASE_0_28_2_HEADER, "## [0.28.2] — 2026-11-16")) == missing


RELEASE_0_28_3_HEADER = "## [0.28.3] — 2026-11-18"
RELEASE_0_28_3_NEEDLES = (
    "### Changed", "### Removed", "### Known limitations", "`jtbd` alone", "`recency` and `quality` critics",
    "is no longer fact-checked", "`task_flow.panels.reply: [factual]`",
)


def check_0_28_3_entry(text: str) -> list[str]:
    """CHANGELOG's 0.28.3 entry exists, names the one-critic reply panel, the removed critics and the fact-check limitation."""
    found = re.search(rf"^{re.escape(RELEASE_0_28_3_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_28_3_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.28.3 entry does not say {n}" for n in RELEASE_0_28_3_NEEDLES if n not in flat]


def test_the_0_28_3_changelog_entry_live():
    assert check_0_28_3_entry(_read("CHANGELOG.md")) == []


def test_the_0_28_3_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_28_3_NEEDLES:
        assert check_0_28_3_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.28.3 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_28_3_HEADER} entry"]
    assert check_0_28_3_entry(_swap(good, RELEASE_0_28_3_HEADER, "## [0.28.3] — 2026-11-17")) == missing


RELEASE_0_28_4_HEADER = "## [0.28.4] — 2026-11-30"
RELEASE_0_28_4_NEEDLES = (
    "### Changed", "### Security", "### Known limitations", "agent of its own", "agent files that list MCP tools stop working",
    "does not name a server's tools", "`trusted_workspaces.yaml`",
)


def check_0_28_4_entry(text: str) -> list[str]:
    """CHANGELOG's 0.28.4 entry exists, names the per-server agent, the refused agent files and the limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_28_4_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_28_4_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.28.4 entry does not say {n}" for n in RELEASE_0_28_4_NEEDLES if n not in flat]


def test_the_0_28_4_changelog_entry_live():
    assert check_0_28_4_entry(_read("CHANGELOG.md")) == []


def test_the_0_28_4_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_28_4_NEEDLES:
        assert check_0_28_4_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.28.4 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_28_4_HEADER} entry"]
    assert check_0_28_4_entry(_swap(good, RELEASE_0_28_4_HEADER, "## [0.28.4] — 2026-11-29")) == missing


RELEASE_0_29_0_HEADER = "## [0.29.0] — 2026-12-01"
RELEASE_0_29_0_NEEDLES = (
    "### Added", "### Changed", "### Fixed", "### Security", "### Known limitations", "Claude Code layout",
    "`localharness plugins install", "`/mcp add` connects the server you just saved", "agent of its own",
    "`disallowedTools`", "`allowed-tools`", "no command that removes an installed plugin", "OAuth sign-in for MCP servers is not supported",
    "is not stopped when the command exits", "does not carry the mark an MCP answer set",
)


def check_0_29_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.29.0 entry exists, names external plugins and the connect-on-add server, and keeps its limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_29_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_29_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.29.0 entry does not say {n}" for n in RELEASE_0_29_0_NEEDLES if n not in flat]


def test_the_0_29_0_changelog_entry_live():
    assert check_0_29_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_29_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_29_0_NEEDLES:
        assert check_0_29_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.29.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_29_0_HEADER} entry"]
    assert check_0_29_0_entry(_swap(good, RELEASE_0_29_0_HEADER, "## [0.29.0] — 2026-11-30")) == missing


RELEASE_0_29_1_HEADER = "## [0.29.1] — 2026-12-03"
RELEASE_0_29_1_NEEDLES = (
    "### Fixed", "### Security", "closes its notice", "can no longer run a `localharness` command that is not read-only",
    "`localharness --version`, `--help`, `skills`, `plugins list` or `plugins info <name>`", "while the `LOCALHARNESS_COMMIT` marker survives",
    "Discord replies show no link previews", "suppress-embeds flag",
)


def check_0_29_1_entry(text: str) -> list[str]:
    """CHANGELOG's 0.29.1 entry exists, names the refused own commands, the uncovered cases and the link-preview change."""
    found = re.search(rf"^{re.escape(RELEASE_0_29_1_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_29_1_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.29.1 entry does not say {n}" for n in RELEASE_0_29_1_NEEDLES if n not in flat]


def test_the_0_29_1_changelog_entry_live():
    assert check_0_29_1_entry(_read("CHANGELOG.md")) == []


def test_the_0_29_1_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_29_1_NEEDLES:
        assert check_0_29_1_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.29.1 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_29_1_HEADER} entry"]
    assert check_0_29_1_entry(_swap(good, RELEASE_0_29_1_HEADER, "## [0.29.1] — 2026-12-02")) == missing


RELEASE_0_29_2_HEADER = "## [0.29.2] — 2026-12-03"
RELEASE_0_29_2_NEEDLES = (
    "### Security", "### Known limitations", "a value parsed from a secret file is masked",
    "`permissions.ask.secret_paths_home`", "[masked API_KEY, 20 chars]", "accident prevention, not a boundary",
    "a helper that reads the file itself", "a variable the launching shell exported", "Strata v0.2.24",
)


def check_0_29_2_entry(text: str) -> list[str]:
    """CHANGELOG's 0.29.2 entry exists, names secret masking with its limits, and the Strata re-grounding."""
    found = re.search(rf"^{re.escape(RELEASE_0_29_2_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_29_2_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.29.2 entry does not say {n}" for n in RELEASE_0_29_2_NEEDLES if n not in flat]


def test_the_0_29_2_changelog_entry_live():
    assert check_0_29_2_entry(_read("CHANGELOG.md")) == []


def test_the_0_29_2_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_29_2_NEEDLES:
        assert check_0_29_2_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.29.2 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_29_2_HEADER} entry"]
    assert check_0_29_2_entry(_swap(good, RELEASE_0_29_2_HEADER, "## [0.29.2] — 2026-12-02")) == missing


RELEASE_0_30_0_HEADER = "## [0.30.0] — 2026-12-04"
RELEASE_0_30_0_NEEDLES = (
    "### Added", "### Security", "### Known limitations", "`dispatch.discord.owner`", "`localharness start --channel discord --autostart on|off|status`",
    "`localharness-session-discord.service`", "`Approve this schedule?`", "only `--autostart on` at a terminal can approve a schedule",
    "A Discord or phone session that no person at a terminal started is locked", "Linux and systemd only", "one schedule and one task per agent",
    "a restart starts a fresh Discord conversation", "a model server that stays down is not announced", "the reboot check have not been run",
)


def check_0_30_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.30.0 entry exists, names the background session, its schedule approval, the locked mode and the known limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_30_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_30_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.30.0 entry does not say {n}" for n in RELEASE_0_30_0_NEEDLES if n not in flat]


def test_the_0_30_0_changelog_entry_live():
    assert check_0_30_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_30_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_30_0_NEEDLES:
        assert check_0_30_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.30.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_30_0_HEADER} entry"]
    assert check_0_30_0_entry(_swap(good, RELEASE_0_30_0_HEADER, "## [0.30.0] — 2026-12-03")) == missing


RELEASE_0_31_0_HEADER = "## [0.31.0] — 2026-12-08"
RELEASE_0_31_0_NEEDLES = (
    "### Added", "### Changed", "### Known limitations", "`Agent says:`", "`Held because:`", "`(gave no reason)`", "`purpose`", "`/pending N`",
    "Ctrl+G skips a pending call", "A background session parks a held call however long it is", "the agent's line is the model's claim",
    "a yes given from the three lines has not seen the whole call", "the live Discord checks have not been run",
)


def check_0_31_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.31.0 entry exists, names the card's lines, the skip key, the background change and the known limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_31_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_31_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.31.0 entry does not say {n}" for n in RELEASE_0_31_0_NEEDLES if n not in flat]


def test_the_0_31_0_changelog_entry_live():
    assert check_0_31_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_31_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_31_0_NEEDLES:
        assert check_0_31_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.31.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_31_0_HEADER} entry"]
    assert check_0_31_0_entry(_swap(good, RELEASE_0_31_0_HEADER, "## [0.31.0] — 2026-12-07")) == missing


RELEASE_0_32_0_HEADER = "## [0.32.0] — 2026-12-08"
RELEASE_0_32_0_NEEDLES = (
    "### Added", "### Changed", "### Security", "### Known limitations", "`localharness run [TASK]`", "`localharness run --disposable-machine`",
    "`server_unavailable`", "`TurnStarted.disposable`", "A session that cannot ask installs no co-author hook",
    "The line that says a project runs guarded names `--trust-project`", "Mobile protocol 14", "It is not a sandbox",
    "`--disposable-machine` has not been run on a real machine", "a model server that is down before the turn exits 1, not 69", "standard error is a plain log",
)


def check_0_32_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.32.0 entry exists and names the run command, the disposable flag, the new reason, the protocol bump and the known limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_32_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_32_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.32.0 entry does not say {n}" for n in RELEASE_0_32_0_NEEDLES if n not in flat]


def test_the_0_32_0_changelog_entry_live():
    assert check_0_32_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_32_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_32_0_NEEDLES:
        assert check_0_32_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.32.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_32_0_HEADER} entry"]
    assert check_0_32_0_entry(_swap(good, RELEASE_0_32_0_HEADER, "## [0.32.0] — 2026-12-07")) == missing


RELEASE_0_33_0_HEADER = "## [0.33.0] — 2026-12-09"
RELEASE_0_33_0_NEEDLES = (
    "### Added", "### Changed", "### Fixed", "### Known limitations", "`color:` in an agent file", "the text of a line never changes",
    "Naming a plugin starts its command", "No slash command is needed", "A step of the work is shown whole in the terminal",
    "a plugin command's `@` includes point at its installed files", "a real plugin repository now fits the plugin install caps",
    "Restart a session that was open before this upgrade", "the plugin hint goes by the word",
    "a plugin whose repository does not ship its built files", "the phone page is unchanged",
)


def check_0_33_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.33.0 entry exists and names the plugin hint, the agent colour, the step display, the two plugin fixes and the known limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_33_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_33_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.33.0 entry does not say {n}" for n in RELEASE_0_33_0_NEEDLES if n not in flat]


def test_the_0_33_0_changelog_entry_live():
    assert check_0_33_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_33_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_33_0_NEEDLES:
        assert check_0_33_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.33.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_33_0_HEADER} entry"]
    assert check_0_33_0_entry(_swap(good, RELEASE_0_33_0_HEADER, "## [0.33.0] — 2026-12-08")) == missing


RELEASE_0_34_0_HEADER = "## [0.34.0] — 2026-12-11"
RELEASE_0_34_0_NEEDLES = (
    "### Added", "### Changed", "### Fixed", "### Known limitations", "A finish grace at the time limit", "A subagent gets no grace",
    "An agent with no web tool may run `curl` or `wget` against its own machine", "`wget` needs `--max-redirect 0`",
    "A key-protected llama.cpp server no longer stops the session", "It follows no redirect",
    "the grace comes once per turn", "`~/.curlrc` and `~/.wgetrc` are still read by the clients", "Python HTTP calls to loopback stay blocked",
    "not run against a live model server",
)


def check_0_34_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.34.0 entry exists and names the finish grace, the loopback rule, the key fix and the known limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_34_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_34_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.34.0 entry does not say {n}" for n in RELEASE_0_34_0_NEEDLES if n not in flat]


def test_the_0_34_0_changelog_entry_live():
    assert check_0_34_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_34_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_34_0_NEEDLES:
        assert check_0_34_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.34.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_34_0_HEADER} entry"]
    assert check_0_34_0_entry(_swap(good, RELEASE_0_34_0_HEADER, "## [0.34.0] — 2026-12-10")) == missing


RELEASE_0_34_1_HEADER = "## [0.34.1] — 2026-12-12"
RELEASE_0_34_1_NEEDLES = (
    "### Changed", "### Fixed", "### Known limitations", "is wall-clock time", "A tool call still running at the limit is cancelled",
    "cancelled at the time limit of N min", "the time limit was reached before the review finished", "ask with thinking off",
    "when two minutes are left", "the whole reconnect wait", "A turn stops waiting after 50 outages", "is not handed to the critic",
    "A reply whose stream the model server dropped is sent again", "the limit's failure text does not say which clock applied",
    "the single-step API has no reconnect wait",
)


def check_0_34_1_entry(text: str) -> list[str]:
    """CHANGELOG's 0.34.1 entry exists and names the wall-clock limit, the cuts, the reconnect wait, the resend and the known limits."""
    found = re.search(rf"^{re.escape(RELEASE_0_34_1_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_34_1_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.34.1 entry does not say {n}" for n in RELEASE_0_34_1_NEEDLES if n not in flat]


def test_the_0_34_1_changelog_entry_live():
    assert check_0_34_1_entry(_read("CHANGELOG.md")) == []


def test_the_0_34_1_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_34_1_NEEDLES:
        assert check_0_34_1_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.34.1 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_34_1_HEADER} entry"]
    assert check_0_34_1_entry(_swap(good, RELEASE_0_34_1_HEADER, "## [0.34.1] — 2026-12-11")) == missing


RELEASE_0_34_2_HEADER = "## [0.34.2] — 2026-12-12"
RELEASE_0_34_2_NEEDLES = (
    "### Changed", "### Known limitations", "Every outage of the model server gets the whole reconnect wait",
    "before any call has gone through since the last one", "A turn stops waiting after 50 outages",
    "At the terminal a second loss in a row still ends the turn", "prints its own \"model server unreachable\" line",
    "may be started again once in each outage", "The model server was lost 50 times in this turn. Check the server, then send the task again.",
    "answers its `/models` route but drops every chat call",
)


def check_0_34_2_entry(text: str) -> list[str]:
    """CHANGELOG's 0.34.2 entry exists and names the reconnect wait for every outage, the cap, the ending text and the known limit."""
    found = re.search(rf"^{re.escape(RELEASE_0_34_2_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_34_2_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.34.2 entry does not say {n}" for n in RELEASE_0_34_2_NEEDLES if n not in flat]


def test_the_0_34_2_changelog_entry_live():
    assert check_0_34_2_entry(_read("CHANGELOG.md")) == []


def test_the_0_34_2_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_34_2_NEEDLES:
        assert check_0_34_2_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.34.2 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_34_2_HEADER} entry"]
    assert check_0_34_2_entry(_swap(good, RELEASE_0_34_2_HEADER, "## [0.34.2] — 2026-12-11")) == missing


RELEASE_0_35_0_HEADER = "## [0.35.0] — 2026-12-19"
RELEASE_0_35_0_NEEDLES = (
    "### Added", "### Removed", "### Known limitations",
    "On a long job the agent keeps one short note of what the job is and what will show it done",
    "and with it `/task new`, `research`, `plan`, `run`, `accept` and `stop`",
    "so there is nothing to do on upgrade",
    "A task is one note the agent keeps, and it rides with every request",
    "A helper the agent starts is given the task's note",
    "After a compaction with no task open, the model is told once how to set one up",
    "The `task` tool is judged as `write` is",
    "the task note has not been run against a live model",
)


def check_0_35_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.35.0 entry exists and names the task note, the removed verbs, what a helper is given, the sentence after a compaction and the known limit."""
    found = re.search(rf"^{re.escape(RELEASE_0_35_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_35_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.35.0 entry does not say {n}" for n in RELEASE_0_35_0_NEEDLES if n not in flat]


def test_the_0_35_0_changelog_entry_live():
    assert check_0_35_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_35_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_35_0_NEEDLES:
        assert check_0_35_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.35.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_35_0_HEADER} entry"]
    assert check_0_35_0_entry(_swap(good, RELEASE_0_35_0_HEADER, "## [0.35.0] — 2026-12-11")) == missing


RELEASE_0_36_0_HEADER = "## [0.36.0] — 2026-12-19"
RELEASE_0_36_0_NEEDLES = (
    "### Added", "### Security", "### Known limitations",
    "An agent that lists only some tools is now refused a call to any other, in every mode",
    "`delegates` in an agent file lists the agents its `agent` tool may call",
    "A project's file for one of your agents can only narrow its `tools` and `delegates`",
    "The `hn-monitor` example denies the shell by its real name",
    "the permission gate is not asked about a call the agent cannot make",
    "you may delegate only to …, not '<name>'",
    "none of this has been run against a live model",
)


def check_0_36_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.36.0 entry exists and names the refused call, `delegates`, the narrowing of a project's file and the known limit."""
    found = re.search(rf"^{re.escape(RELEASE_0_36_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_36_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.36.0 entry does not say {n}" for n in RELEASE_0_36_0_NEEDLES if n not in flat]


def test_the_0_36_0_changelog_entry_live():
    assert check_0_36_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_36_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_36_0_NEEDLES:
        assert check_0_36_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.36.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_36_0_HEADER} entry"]
    assert check_0_36_0_entry(_swap(good, RELEASE_0_36_0_HEADER, "## [0.36.0] — 2026-12-11")) == missing


RELEASE_0_37_0_HEADER = "## [0.37.0] — 2026-12-20"
RELEASE_0_37_0_NEEDLES = (
    "### Added",
    "`localharness browser login <name> --site <host/path> --agent <agent>` lets one agent read pages of an account as you",
    "`--withhold \"<line>\"` on a browser sign-in keeps what you name out of what its agent reads",
    "`localharness browser expand <name>` lets a browser sign-in's agent open one row of a page it read",
)


def check_0_37_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.37.0 entry exists and names the signed-in reader, the withheld line and the opened row."""
    found = re.search(rf"^{re.escape(RELEASE_0_37_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_37_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.37.0 entry does not say {n}" for n in RELEASE_0_37_0_NEEDLES if n not in flat]


def test_the_0_37_0_changelog_entry_live():
    assert check_0_37_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_37_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_37_0_NEEDLES:
        assert check_0_37_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.37.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_37_0_HEADER} entry"]
    assert check_0_37_0_entry(_swap(good, RELEASE_0_37_0_HEADER, "## [0.37.0] — 2026-12-11")) == missing


SEVERAL_SCHEDULES_NEEDLES = {
    "docs/plugins/dispatch.md": (
        "`schedule` is also a list, with up to 6 entries:",
        "A list holds up to 6 entries. Each is approved by itself: on shows every entry, marks the ones already approved, and asks once for the rest.",
        "Change the time of one and only that one waits for approval; the others keep running.",
        "A time missed while the session was down runs once for each entry, the oldest first.",
        "A later entry at the same cron and zone as an earlier one is skipped, and the owner is told.",
        "To change a time, edit the file and run on again.",
        "It asks again only when the cron, the zone or the task of an entry has changed.",
    ),
    "CHANGELOG.md": (
        "## [0.38.0] — 2026-12-20 ### Added - **An agent can have several schedules** — `schedule` is one mapping as before or a list of up to 6",
        "A missed time runs once for each entry, the oldest first, one after the other. A schedule you approved before keeps running with no new question.",
    ),
}


@pytest.mark.parametrize("rel", SEVERAL_SCHEDULES_NEEDLES)
def test_the_docs_say_an_agent_can_have_several_schedules(rel):
    for needle in SEVERAL_SCHEDULES_NEEDLES[rel]:
        assert needle in _flat(rel), needle
        assert needle not in _flat_of(_swap(_read(rel), needle, "x")), needle


def _flat_of(text: str) -> str:
    return " ".join(text.split())


RELEASE_0_38_0_HEADER = "## [0.38.0] — 2026-12-20"
RELEASE_0_38_0_NEEDLES = (
    "### Added",
    "**An agent can have several schedules**",
    "`localharness plugins pair dispatch` adds your Discord account to the allow list",
    "`localharness init --plan` prints what this machine can run and changes nothing",
    "`localharness doctor --json` prints the same checks as JSON with the same exit code",
    "`localharness runtime install llamacpp` fetches a pinned llama.cpp build that uses your GPU",
    "`localharness init --no-input --accept-offer` fetches the model of your reference row",
    "`localharness model --autostart on --yes` arms autostart with no terminal and asks nothing",
)


def check_0_38_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.38.0 entry exists and names the schedules, the pairing and the setup with nobody at the terminal."""
    found = re.search(rf"^{re.escape(RELEASE_0_38_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_38_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.38.0 entry does not say {n}" for n in RELEASE_0_38_0_NEEDLES if n not in flat]


def test_the_0_38_0_changelog_entry_live():
    assert check_0_38_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_38_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_38_0_NEEDLES:
        assert check_0_38_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.38.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_38_0_HEADER} entry"]
    assert check_0_38_0_entry(_swap(good, RELEASE_0_38_0_HEADER, "## [0.38.0] — 2026-12-11")) == missing


RELEASE_0_39_0_HEADER = "## [0.39.0] — 2026-12-20"
RELEASE_0_39_0_NEEDLES = (
    "### Added",
    "**A scheduled run that finds no model server tells you**",
    "**`localharness browser apparmor` prints the AppArmor profile your sign-in browser needs",
    "**`localharness model --status` says whether a model is served and by what**",
    "**A long reply keeps its code blocks whole**",
    "### Known limitations",
)


def check_0_39_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.39.0 entry exists and names the missing-server line, the AppArmor profile, the model status and the code blocks."""
    found = re.search(rf"^{re.escape(RELEASE_0_39_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_39_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.39.0 entry does not say {n}" for n in RELEASE_0_39_0_NEEDLES if n not in flat]


def test_the_0_39_0_changelog_entry_live():
    assert check_0_39_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_39_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_39_0_NEEDLES:
        assert check_0_39_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.39.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_39_0_HEADER} entry"]
    assert check_0_39_0_entry(_swap(good, RELEASE_0_39_0_HEADER, "## [0.39.0] — 2026-12-11")) == missing


RELEASE_0_40_0_HEADER = "## [0.40.0] — 2026-12-21"
RELEASE_0_40_0_NEEDLES = (
    "### Added",
    "**`account_read` takes `next_page` for a reader you let open rows**",
    "**`browser.site_entries`**",
    "### Fixed",
    "**`pydantic-core` is declared as a dependency**",
    "### Known limitations",
)


def check_0_40_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.40.0 entry exists and names the next page, the site entries and the declared dependency."""
    found = re.search(rf"^{re.escape(RELEASE_0_40_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_40_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.40.0 entry does not say {n}" for n in RELEASE_0_40_0_NEEDLES if n not in flat]


def test_the_0_40_0_changelog_entry_live():
    assert check_0_40_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_40_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_40_0_NEEDLES:
        assert check_0_40_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.40.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_40_0_HEADER} entry"]
    assert check_0_40_0_entry(_swap(good, RELEASE_0_40_0_HEADER, "## [0.40.0] — 2026-12-11")) == missing


RELEASE_0_40_1_HEADER = "## [0.40.1] — 2026-12-21"
RELEASE_0_40_1_NEEDLES = (
    "### Fixed",
    "**The page turn of 0.40.0 did not work on a site whose list address carries a # fragment after the list loads**",
    "### Known limitations",
)


def check_0_40_1_entry(text: str) -> list[str]:
    """CHANGELOG's 0.40.1 entry exists and names the fragment fix and the known limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_40_1_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_40_1_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.40.1 entry does not say {n}" for n in RELEASE_0_40_1_NEEDLES if n not in flat]


def test_the_0_40_1_changelog_entry_live():
    assert check_0_40_1_entry(_read("CHANGELOG.md")) == []


def test_the_0_40_1_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_40_1_NEEDLES:
        assert check_0_40_1_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.40.1 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_40_1_HEADER} entry"]
    assert check_0_40_1_entry(_swap(good, RELEASE_0_40_1_HEADER, "## [0.40.1] — 2026-12-11")) == missing


RELEASE_0_41_0_HEADER = "## [0.41.0] — 2026-12-23"
RELEASE_0_41_0_NEEDLES = (
    "### Added",
    "**Not usable yet: no site's keys are in this build",
    "**A scheduled run can stay quiet",
    "### Changed",
    "**An agent's write at or below a browser sign-in's folder is refused in every mode",
    "**No approval card is shown for a call the run will not make.**",
    "### Fixed",
    "**A sign-in or a reader that was not made says how its check read ended",
    "### Known limitations",
)


def check_0_41_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.41.0 entry exists and names the move, the quiet run, the folder rule, the card, the check read and the known limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_41_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_41_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.41.0 entry does not say {n}" for n in RELEASE_0_41_0_NEEDLES if n not in flat]


def test_the_0_41_0_changelog_entry_live():
    assert check_0_41_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_41_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_41_0_NEEDLES:
        assert check_0_41_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.41.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_41_0_HEADER} entry"]
    assert check_0_41_0_entry(_swap(good, RELEASE_0_41_0_HEADER, "## [0.41.0] — 2026-12-11")) == missing


RELEASE_0_41_1_HEADER = "## [0.41.1] — 2026-12-28"
RELEASE_0_41_1_NEEDLES = (
    "### Fixed",
    "**Every command starts on Windows again**",
    "**Cancelling a turn ends a running `cruncher_exec` cell**",
    "**A schedule can name a time zone on Windows**",
    "### Removed",
    "**`python_exec`**",
    "### Changed",
    "### Known limitations",
    "**Stopping a model server from the harness does not work on macOS yet.**",
)


def check_0_41_1_entry(text: str) -> list[str]:
    """CHANGELOG's 0.41.1 entry exists and names the Windows start, the cancelled cell, the time zones, the removed tool, the change and the known limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_41_1_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_41_1_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.41.1 entry does not say {n}" for n in RELEASE_0_41_1_NEEDLES if n not in flat]


def test_the_0_41_1_changelog_entry_live():
    assert check_0_41_1_entry(_read("CHANGELOG.md")) == []


def test_the_0_41_1_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_41_1_NEEDLES:
        assert check_0_41_1_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.41.1 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_41_1_HEADER} entry"]
    assert check_0_41_1_entry(_swap(good, RELEASE_0_41_1_HEADER, "## [0.41.1] — 2026-12-11")) == missing


RELEASE_0_41_2_HEADER = "## [0.41.2] — 2026-12-28"
RELEASE_0_41_2_NEEDLES = (
    "### Fixed",
    "**A model server the harness started on a Mac can be stopped and switched**",
    "(#199)",
    "### Known limitations",
    "**Stopping a model server on macOS was tested on GitHub's macOS runner,",
    "**`cruncher_exec` has no memory limit on Windows.**",
)


def check_0_41_2_entry(text: str) -> list[str]:
    """CHANGELOG's 0.41.2 entry exists and names the macOS fix, its pull request and the known limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_41_2_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_41_2_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.41.2 entry does not say {n}" for n in RELEASE_0_41_2_NEEDLES if n not in flat]


def test_the_0_41_2_changelog_entry_live():
    assert check_0_41_2_entry(_read("CHANGELOG.md")) == []


def test_the_0_41_2_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_41_2_NEEDLES:
        assert check_0_41_2_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.41.2 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_41_2_HEADER} entry"]
    assert check_0_41_2_entry(_swap(good, RELEASE_0_41_2_HEADER, "## [0.41.2] — 2026-12-11")) == missing



RELEASE_0_41_3_HEADER = "## [0.41.3] — 2026-12-28"
RELEASE_0_41_3_NEEDLES = (
    "### Fixed",
    "**On Windows the permission gate reads Git Bash paths as the folders they name**",
    "(#209)",
    "**On Windows a stream name or a device path no longer reaches a file the gate judged under another name**",
    "(#211)",
    "**A stop or `/model` switch on a Mac that lands while the server process is in an exec is no longer refused**",
    "(#212)",
    "### Known limitations",
    "**Other Git Bash folders are not translated:**",
    "**A command that sets `HOME` itself is not followed;**",
    "**Other programs, such as PowerShell, cmd or an interpreter, can still write through a stream name or a device path;**",
)


def check_0_41_3_entry(text: str) -> list[str]:
    """CHANGELOG's 0.41.3 entry exists and names the two Windows fixes, the macOS fix, their pull requests and the known limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_41_3_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_41_3_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.41.3 entry does not say {n}" for n in RELEASE_0_41_3_NEEDLES if n not in flat]


def test_the_0_41_3_changelog_entry_live():
    assert check_0_41_3_entry(_read("CHANGELOG.md")) == []


def test_the_0_41_3_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_41_3_NEEDLES:
        assert check_0_41_3_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.41.3 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_41_3_HEADER} entry"]
    assert check_0_41_3_entry(_swap(good, RELEASE_0_41_3_HEADER, "## [0.41.3] — 2026-12-11")) == missing



RELEASE_0_41_4_HEADER = "## [0.41.4] — 2026-12-31"
RELEASE_0_41_4_NEEDLES = (
    "### Fixed",
    "**A short model load no longer ends a turn**",
    "**The context budget is no longer fitted to a model that is still warming up**",
    "(#214, reported by @carlos1112-afk)",
    "### Known limitations",
    "**While a count waits, the terminal and the phone do not respond:**",
    "**With nobody at the machine a turn keeps asking**",
    "**A model server at a LAN address keeps the 10 seconds**",
    "**The window fix is unproven on the reporter's server.**",
)


def check_0_41_4_entry(text: str) -> list[str]:
    """CHANGELOG's 0.41.4 entry exists and names the two fixes for a model server that is loading, the issue and the known limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_41_4_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_41_4_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.41.4 entry does not say {n}" for n in RELEASE_0_41_4_NEEDLES if n not in flat]


def test_the_0_41_4_changelog_entry_live():
    assert check_0_41_4_entry(_read("CHANGELOG.md")) == []


def test_the_0_41_4_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_41_4_NEEDLES:
        assert check_0_41_4_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.41.4 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_41_4_HEADER} entry"]
    assert check_0_41_4_entry(_swap(good, RELEASE_0_41_4_HEADER, "## [0.41.4] — 2026-12-11")) == missing


RELEASE_0_42_0_HEADER = "## [0.42.0] — 2027-01-01"
RELEASE_0_42_0_NEEDLES = (
    "### Added",
    "**With the browser plugin on, search does not rest on one route**",
    "the web researcher and the search verifier also have `browser_search`",
    "### Known limitations",
    "**A default install still depends on `ddgs` alone:**",
    "**It is not offered while `LOCALHARNESS_SEARXNG_URL` is set.**",
    "**Bing never says that nothing matched**",
    "**Searches run one at a time:**",
    "**It was checked on one network on one day, on Linux:**",
    "**The known limitations of 0.41.4 stand.**",
)


def check_0_42_0_entry(text: str) -> list[str]:
    """CHANGELOG's 0.42.0 entry exists and names the browser search and its known limitations."""
    found = re.search(rf"^{re.escape(RELEASE_0_42_0_HEADER)}\n.*?(?=^## \[|\Z)", text, re.M | re.S)
    if not found:
        return [f"CHANGELOG has no {RELEASE_0_42_0_HEADER} entry"]
    flat = " ".join(found.group(0).split())
    return [f"CHANGELOG's 0.42.0 entry does not say {n}" for n in RELEASE_0_42_0_NEEDLES if n not in flat]


def test_the_0_42_0_changelog_entry_live():
    assert check_0_42_0_entry(_read("CHANGELOG.md")) == []


def test_the_0_42_0_changelog_entry_bites():
    good = _read("CHANGELOG.md")
    for needle in RELEASE_0_42_0_NEEDLES:
        assert check_0_42_0_entry(_swap(good, needle, "x")) == [f"CHANGELOG's 0.42.0 entry does not say {needle}"], needle
    missing = [f"CHANGELOG has no {RELEASE_0_42_0_HEADER} entry"]
    assert check_0_42_0_entry(_swap(good, RELEASE_0_42_0_HEADER, "## [0.42.0] — 2026-12-11")) == missing


def _good_changelog() -> str:
    return (
        "# Changelog\n\n## [Unreleased]\n\nThis release adds plugins.\n\n### Added\n"
        "- **`localharness plugins`.** `list`, `info NAME`, `enable NAME`, `disable NAME`.\n"
        "- **Image generation, as a plugin (off by default).** Settings: `image.comfyui_url`.\n"
        "### Changed\n"
        f"{GUARDRAILS_BULLET} Core reads it\n  on every turn.\n"
        "- Discord reads `dispatch.discord.*`.\n"
        "### Deprecated\n- `org.memory_enabled` — use `memory.enabled`.\n"
        "\n## [0.15.1] — 2026-10-01\n\nstray text in an older entry is not checked\n")


def test_changelog_bites():
    good = _good_changelog()
    assert check_changelog(good) == []
    broken = good.replace(GUARDRAILS_BULLET, " the model with memory on or off.**")
    assert len(check_changelog_structure(broken)) == 2, check_changelog_structure(broken)
    assert check_changelog_items(good.replace("`info NAME`, ", ""))


# ---------------------------------------------------------------- check 8: denylist

BANNED = (  # identifiers and sentences that described wiring the code no longer has
    "memory_loader", "MemoryLoader", "recall_router", "_seed_memory_store", "legacy_handles",
    "LEGACY_CHANNELS", "run_pre_hooks", "run_post_hooks", "PluginConflictError", "PluginVersionError",
    "discover_all", "config_schema", "still part of core", "Nothing calls it",
    "LOCALHARNESS_" + "COMFYUI_",  # built from parts: test_image_hygiene bans the literal in tests/
    "UNTRUSTED_INGEST", "HOST_DANGEROUS", "_MEMORY_TOOLS", "KIND_BY_GROUP",
)
INTERNAL_IDS = (  # internal phase numbers, plan ids and requirement ids
    re.compile(r"\b[Pp]hases?[ -]\(?\d"),
    re.compile(r"\b(?:4[4-9]|5[0-3])-\d{2}\b"),
    re.compile(r"\b(?:PAPI|PLUG|MEMP|ENAB|SAFE|DISP|AUTO|IMGP|WEBP|CORE|DOCS|SEC)-\d\d\b"),
    re.compile(r"\b(?:LIVE|NUDGE)-\d+\b|\bT-2\d-\d+\b"),  # live-gate and threat ids
    re.compile(r"\b2[12]-0\d\b"),  # plan ids of the browser milestone
    re.compile(r"\bSETUP-(?:0[5-9]|1[0-5])\b"),  # the setup-wizard rows; SETUP-01..04 are v1.0's
    re.compile(r"\b(?:SEAM|FLOW|PANEL|TASK|REL)-\d\d\b|\bT-4\d-\d+\b"),  # the task pipeline's requirement and threat ids
)


def public_docs() -> list[str]:
    docs = sorted(p.relative_to(_REPO).as_posix() for p in (_REPO / "docs").rglob("*.md"))
    return ["README.md", "SECURITY.md", "CHANGELOG.md", "examples/README.md", "examples/plugin-template/README.md",
            *[d for d in docs if not d.startswith("docs/competitive/")
              and d != "docs/task-intent-and-clarification-prd.md"]]


def check_denylist(rel: str, text: str) -> list[str]:
    """No public doc names removed wiring, an internal phase / plan / requirement id, a Discord
    fallback variable (the fallback was deleted in 0.17.1, so its doc lines went too), or a
    deprecated name outside its deprecation note: `org.memory_enabled` only within 200 characters
    of "deprecated" / "older", `GuardrailTracker` only where the line or its section heading says
    design / not built. The CHANGELOG is history, so it may name all of these, but never an
    internal id."""
    out = []
    lines = text.splitlines()
    heading = ""
    for no, (line, plain) in enumerate(zip(lines, unfenced_lines(text)), 1):
        where = f"{rel}:{no}"
        heading = h[1] if (h := _heading(plain)) else heading
        for rx in INTERNAL_IDS:
            if rx is INTERNAL_IDS[1] and re.search(r"20\d\d-", line):  # a date, not a plan id
                continue
            out += [f"{where}: internal id {m.group(0)!r}" for m in rx.finditer(line)]
        if rel == "CHANGELOG.md":
            continue
        out += [f"{where}: {b!r}" for b in BANNED if b in line]
        if "GuardrailTracker" in line and not re.search(r"design|not built", line + heading, re.I):
            out.append(f"{where}: 'GuardrailTracker' presented as built")
        out += [f"{where}: {env!r} names the deleted Discord env fallback"
                for env in ("LOCALHARNESS_DISCORD_", "DISCORD_BOT_TOKEN") if env in line]
    if rel != "CHANGELOG.md":
        for m in re.finditer(r"org\.memory_enabled", text):
            near = text[max(0, m.start() - 200):m.end() + 200].lower()
            if "deprecat" not in near and "older" not in near:
                out.append(f"{rel}:{text.count(chr(10), 0, m.start()) + 1}: "
                           "'org.memory_enabled' not beside its deprecation")
    return out


@pytest.mark.parametrize("rel", public_docs())
def test_denylist_live(rel):
    """No public doc carries stale wiring names or internal phase/plan/requirement ids."""
    assert check_denylist(rel, _read(rel)) == []


def test_denylist_bites():
    assert check_denylist("README.md", "Dates like 2026-10-02 and 44-17 on a 2026-10-02 line are fine.\n") == []
    for text in ("the Phase-36 model look", "in Phase 4 we", "Phase 47 shipped it", "plan 51-03 did",
                 "memory is still part of core", "MEMP-02 says", "a future phase (36/37)"):
        assert check_denylist("README.md", text + "\n"), text
    assert check_denylist("CHANGELOG.md", "- Removed `run_pre_hooks`.\n") == []
    assert check_denylist("CHANGELOG.md", "- Shipped in Phase 49.\n")
    assert check_denylist("docs/plugins/dispatch.md", "Set `LOCALHARNESS_DISCORD_TOKEN`.\n")
    assert check_denylist("docs/plugins/dispatch.md", "`LOCALHARNESS_DISCORD_TOKEN` (deprecated).\n")
    assert check_denylist("README.md", "- Set\n  `LOCALHARNESS_DISCORD_TOKEN`.\n- It is deprecated.\n")
    assert check_denylist("docs/task-context.md", "## Tracker\n`GuardrailTracker` runs.\n")
    assert check_denylist("docs/task-context.md", "## Tracker (design, not built)\n`GuardrailTracker`.\n") == []
    assert check_denylist("SECURITY.md", "Set `org.memory_enabled` to turn memory off.\n")
    assert check_denylist("README.md", "SETUP-07 says so.\n")
    assert check_denylist("README.md", "SEAM-03 says so.\n")
    for name in ("README.md", "CHANGELOG.md"):
        for text in ("TASK-01 says", "REL-02 says", "FLOW-01", "PANEL-02", "threat T-46-03"):
            assert check_denylist(name, text + "\n"), (name, text)
    assert check_denylist("CHANGELOG.md", "- Closes T-44-19.\n")
    assert check_denylist("README.md", "SEC-04 says so.\n")
    assert check_denylist("README.md", "as plan 53-02 did\n")
    assert check_denylist("README.md", "**Requirements:** SETUP-01, SETUP-04\n") == []


# ---------------------------------------------------------------- check 9: links

_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _heading_anchor_counts(markdown: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in unfenced_lines(markdown):
        for anchor in _github_anchors(line) if _heading(line) else ():
            counts[anchor] = counts.get(anchor, 0) + 1
    return counts


def check_links(rel: str, text: str, read: Callable[[str], str | None] | None = None) -> list[str]:
    """Every relative link and `#anchor` in `rel` resolves (repo blob/tree URLs count as relative):
    the file or folder exists and the heading exists in the target, exactly once (a duplicated
    heading's anchor is ambiguous on GitHub, so it fails loud)."""
    def default_read(target: str) -> str | None:
        path = _REPO / target
        return path.read_text(encoding="utf-8") if path.is_file() and path.suffix == ".md" else None
    read = read or default_read
    out = []
    body = "\n".join(re.sub(r"`[^`\n]*`", "", line) for line in unfenced_lines(text))
    for m in _LINK.finditer(body):
        url = m.group(1)
        for base in (_BLOB, _TREE):
            if url.startswith(base):
                url = url.removeprefix(base)
                target_base = _REPO
                break
        else:
            if re.match(r"[a-z]+:", url):
                continue
            target_base = (_REPO / rel).parent
        path, _, anchor = url.partition("#")
        if path:
            resolved = (target_base / path).resolve()
            if not resolved.exists():
                out.append(f"{rel}: link to missing {url!r}")
                continue
            target = resolved.relative_to(_REPO).as_posix() if resolved.is_relative_to(_REPO) else None
            content = read(target) if target and resolved.is_file() else None
        else:
            target, content = rel, text
        if anchor and content is not None and target and target.endswith(".md"):
            n = _heading_anchor_counts(content).get(anchor, 0)
            if n != 1:
                out.append(f"{rel}: #{anchor} names {'no heading' if n == 0 else f'{n} headings'} in {target}")
    return out


def test_links_live():
    """Every relative link and anchor in the public docs points at a real file and heading."""
    found = [v for rel in public_docs() for v in check_links(rel, _read(rel))]
    assert found == []


def test_links_bites():
    good = "## Here\n\n[a](#here) [b](SECURITY.md#plugins) [c](docs/plugins/) [d](https://example.com)\n"
    assert check_links("README.md", good) == []
    assert check_links("README.md", good.replace("## Here", "## There")) == [
        "README.md: #here names no heading in README.md"]
    assert check_links("README.md", "[x](docs/nope.md)\n") == ["README.md: link to missing 'docs/nope.md'"]
    assert check_links("README.md", "## A\n## A\n[l](#a)\n") == ["README.md: #a names 2 headings in README.md"]
    assert check_links("README.md", f"[s]({_BLOB}docs/plugins/memory.md#no-such-heading)\n")


TASK_FLOW_NEEDLES = (
    "held between a floor and a ceiling fixed in code", "never from org.children_budget",
    "can still raise each to its ceiling")


def check_task_flow_doc(security_text: str) -> list[str]:
    """SECURITY.md's machine-level-only list says `task_flow.*` is clamped in code, apart from `org.children_budget`, and what a writable global agent file still costs."""
    body = " ".join((section(security_text, MACHINE_ONLY_HEADING) or "").split())
    return [f"SECURITY.md's machine-level-only list does not say {n}" for n in TASK_FLOW_NEEDLES if n not in body]


def test_task_flow_doc_live():
    assert check_task_flow_doc(_read("SECURITY.md")) == []


def test_task_flow_doc_bites():
    text = _read("SECURITY.md")
    for needle in TASK_FLOW_NEEDLES:
        assert check_task_flow_doc(_swap(text, needle, "x")) == [
            f"SECURITY.md's machine-level-only list does not say {needle}"]
    assert len(check_task_flow_doc("## Nothing\n")) == len(TASK_FLOW_NEEDLES)


FILER_WALK_NEEDLES = (
    "follows no link below `agents/`", "a machine config folder or `agents/` folder that is itself a link keeps working",
    "`sessions/jtbd.md`",
    "each written through that no-follow walk and replaced atomically, never through a link")


def check_filer_walk_doc(security_text: str) -> list[str]:
    """SECURITY.md says the task and session folders are walked without following a link below `agents/`, what still works, and that the session docs are written through that walk."""
    body = " ".join(((section(security_text, "## Trust boundaries") or "") + (section(security_text, "## Files the harness writes") or "")).split())
    return [f"SECURITY.md does not say {n}" for n in FILER_WALK_NEEDLES if n not in body]


def test_filer_walk_doc_live():
    assert check_filer_walk_doc(_read("SECURITY.md")) == []


def test_filer_walk_doc_bites():
    text = _read("SECURITY.md")
    for needle in FILER_WALK_NEEDLES:
        assert check_filer_walk_doc(_swap(text, needle, "x")) == [f"SECURITY.md does not say {needle}"]
    assert len(check_filer_walk_doc("## Nothing\n")) == len(FILER_WALK_NEEDLES)


_PANEL = "src/localharness/orchestrator/task_flow/panel.py"
_ONE_TO_TEN = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
REPLY_PANEL_NEEDLES = (
    "A clean panel is a quality signal, never a security one",
    "a poisoned file can as easily make a critic answer `NONE` as object",
    f"`{_source_constant(_PANEL, 'FENCE_LABEL')}`", f"`{_source_constant(_PANEL, 'FENCE_CLOSE')}`",
    "the same class as the laundered influence above",
    "the first open point reaches a paired phone's lock screen as the push body",
    "a held reply's `◆ reply` line carries it too, on screen and in chats: a critic's words after the harness's mark",
    "cut to 60 characters and encrypted to the device",
    f"goes back to the root with its tools for as many rounds as the session's review level allows (`/review`: "
    f"{_ONE_TO_TEN[LIMITS['revisions.reply'].default]} by default, none at `off`, at most {_ONE_TO_TEN[LIMITS['revisions.reply'].ceiling]} checks at `max`)",
    "the root cannot dispute a finding, and only a check of its fix clears a blocker",
    "every fix is checked again, the last one included",
    "a reply still blocked, or a fix nobody checked, goes out with a line that says what is unproven",
    "for which the closing sentence is the only bound",
    "The first blocking finding is carried as `TaskComplete.finding`")


def check_reply_panel_doc(security_text: str) -> list[str]:
    """SECURITY.md's prompt-injection section says a clean panel is no security signal, names the fenced findings paths with the shipped fence, `TaskComplete.finding` and the rounds."""
    body = " ".join((section(security_text, "## Threat model: prompt injection") or "").split())
    return [f"SECURITY.md's prompt-injection section does not say {n}" for n in REPLY_PANEL_NEEDLES if n not in body]


def test_reply_panel_doc_live():
    assert check_reply_panel_doc(_read("SECURITY.md")) == []


def test_reply_panel_doc_bites():
    text = _read("SECURITY.md")
    for needle in REPLY_PANEL_NEEDLES:
        assert check_reply_panel_doc(_swap(text, needle, "x")) == [
            f"SECURITY.md's prompt-injection section does not say {needle}"]
    assert len(check_reply_panel_doc("## Nothing\n")) == len(REPLY_PANEL_NEEDLES)


SLEEP_FILE_NEEDLES = (
    "restamped as an ordinary request", "a wake holds no trusted subtype",
    "the agent's own write tools and the shell writes the gate can read are refused there, "
    "so only what the deny class does not cover can still reach it")


def check_sleep_file_doc(security_text: str) -> list[str]:
    """SECURITY.md says what can still reach the sleep file, and that a wake restamps human-origin messages so it holds no trusted subtype."""
    body = " ".join((section(security_text, "## Files the harness writes") or "").split())
    return [f"SECURITY.md's files section does not say {n}" for n in SLEEP_FILE_NEEDLES if n not in body]


def test_sleep_file_doc_live():
    assert check_sleep_file_doc(_read("SECURITY.md")) == []


def test_sleep_file_doc_bites():
    text = _read("SECURITY.md")
    for needle in SLEEP_FILE_NEEDLES:
        assert check_sleep_file_doc(_swap(text, needle, "x")) == [f"SECURITY.md's files section does not say {needle}"]
    assert len(check_sleep_file_doc("## Nothing\n")) == len(SLEEP_FILE_NEEDLES)


TYPED_TURN_NEEDLES = (
    "Four places mark a turn as the person's `typed` words",
    "a line typed at the terminal or sent from the phone",
    "a `localharness run` task, a due schedule",
    "an ACP prompt that is not a command",
    "a missed caller demotes a turn rather than promotes it")


def check_typed_turn_doc(security_text: str) -> list[str]:
    """SECURITY.md's prompt-injection section names the four places a turn is the person's `typed` words and says a missed caller demotes."""
    body = " ".join((section(security_text, "## Threat model: prompt injection") or "").split())
    return [f"SECURITY.md's prompt-injection section does not say {n}" for n in TYPED_TURN_NEEDLES if n not in body]


def test_typed_turn_doc_live():
    assert check_typed_turn_doc(_read("SECURITY.md")) == []


def test_typed_turn_doc_bites():
    text = _read("SECURITY.md")
    for needle in TYPED_TURN_NEEDLES:
        assert check_typed_turn_doc(_swap(text, needle, "x")) == [f"SECURITY.md's prompt-injection section does not say {needle}"]
    assert len(check_typed_turn_doc("## Nothing\n")) == len(TYPED_TURN_NEEDLES)


STOP_NEEDLES = (
    "Ctrl+C, the phone's stop and ACP's cancel end the turn at once and can leave its files half-edited",
    "nothing reverts what it wrote")


def check_stop_doc(security_text: str) -> list[str]:
    """SECURITY.md's prompt-injection section says a hard cancel ends the turn and can leave files half-edited."""
    body = " ".join((section(security_text, "## Threat model: prompt injection") or "").split())
    return [f"SECURITY.md's prompt-injection section does not say {n}" for n in STOP_NEEDLES if n not in body]


def test_stop_doc_live():
    assert check_stop_doc(_read("SECURITY.md")) == []


def test_stop_doc_bites():
    text = _read("SECURITY.md")
    for needle in STOP_NEEDLES:
        assert check_stop_doc(_swap(text, needle, "x")) == [f"SECURITY.md's prompt-injection section does not say {needle}"]
    assert len(check_stop_doc("## Nothing\n")) == len(STOP_NEEDLES)

_GIVEN_THE_NOTE = " or ".join(
    f"`{n}`" for n in _source_constant("src/localharness/tools/builtin/agent_tool.py", "BUILTIN_AGENT_NAMES")
    if n not in _source_constant("src/localharness/agent/subagent.py", "_NOT_GIVEN_THE_NOTE"))
SPINE_NEEDLES = (
    ("## Trust boundaries", "nor at a project's `.localharness`, `tasks` or spine"),
    ("## Trust boundaries", "A spine with a second link or not a regular file is not read, and a rewrite replaces a link at its name"),
    ("## Trust boundaries", "on Windows a folder is checked, then used, by path, a file rechecked once open"),
    ("## Files the harness writes",
     "if the gate's question (below) is yes, else, unasked, `agents/<name>/tasks/tN.md`, inside the deny class (agent tools only"),
    ("## Files the harness writes", "The harness reads only one it made this session, at that path"),
    ("## Files the harness writes", "a restart in process carries it in memory"),
    ("## Files the harness writes",
     "written only where the harness made `tasks/`, is a convention the model can edit and `git add -f` passes, not a control"),
    ("## Files the harness writes", "`/task clear` removes only its scratch"),
    ("## Threat model: prompt injection",
     "in a project is a file outside the deny class the model, you and any process there can change"),
    ("## Threat model: prompt injection", "(a checkout tracking `tasks/t1.md` replaces an ignored one)"),
    ("## Threat model: prompt injection",
     f"Its first {Caps.BLOCK:,} bytes ride, sanitised, fenced and labelled as the agent's own note, yielding to your words"),
    ("## Threat model: prompt injection",
     f"each reader's brief and once an {_GIVEN_THE_NOTE} or configured helper's, whatever its tools (not its helpers')"),
    ("## Threat model: prompt injection",
     "so a wrong or planted line rides while the task is open, with no trust question, marking no agent"),
    ("## Threat model: prompt injection",
     "the other controls are the header's `edited since the tool wrote it`, the line saying a task opened and `/task`"),
    ("## Threat model: prompt injection", "is host-dangerous as it writes one, family `allow`"),
    ("## Threat model: prompt injection",
     "before each project write (the model's own `write` of that path and text: yes only on allow, never without `write`) stands in for a family"),
    ("## Threat model: prompt injection", "meet the rule above by declaration, not by what a spine holds"))


def check_spine_doc(security_text: str) -> list[str]:
    """SECURITY.md says, each in its section, how a spine's links are handled, where it is kept and read, that its `.gitignore` is no control, what rides and what its controls are, and what `task`'s declaration does."""
    bodies = {h: " ".join((section(security_text, h) or "").split()) for h, _ in SPINE_NEEDLES}
    return [f"SECURITY.md's {h} section does not say {n}" for h, n in SPINE_NEEDLES if n not in bodies[h]]


def test_spine_doc_live():
    assert check_spine_doc(_read("SECURITY.md")) == []


def test_spine_doc_bites():
    text = _read("SECURITY.md")
    for heading, needle in SPINE_NEEDLES:
        assert check_spine_doc(_swap(text, needle, "x")) == [f"SECURITY.md's {heading} section does not say {needle}"]
    assert len(check_spine_doc("## Nothing\n")) == len(SPINE_NEEDLES)


_critic_tools = _source_constant(_PANEL, "CRITIC_TOOLS")
_CRITIC_TOOLS = ", ".join(f"`{t}`" for t in _critic_tools[:-1]) + f" and `{_critic_tools[-1]}`"


def _panel_assign(name: str):
    return next(n.value for n in ast.parse(_read(_PANEL)).body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


_web_pair = [e.value for e in _panel_assign("WEB_CRITIC_TOOLS").elts if isinstance(e, ast.Constant)]
_fact_critics = sorted(ast.literal_eval(_panel_assign("WEB_CRITICS").args[0]))
_WEB_PAIR = ", ".join(f"`{t}`" for t in _web_pair[:-1]) + f" and `{_web_pair[-1]}`"
_FACT_CRITICS = " and ".join(f"`{n}`" for n in _fact_critics)
TASK_RUN_NEEDLES = (
    ("## Threat model: prompt injection", "The `task` tool declares its results untrusted, a label"),
    ("## Files the harness writes", "A wake begins with no task: the sleep file carries no task record"),
    ("## Human approval gate",
     "The session's state folder, a project's `.localharness/` when it has one, is on that list from start"),
    ("## Threat model: prompt injection", f"holds {_CRITIC_TOOLS}, a read-only set fixed in code"),
    ("## Threat model: prompt injection", f"plus {_WEB_PAIR} for the {_FACT_CRITICS} critic on a reply only"),
    ("## Threat model: prompt injection",
     "its role is read from the package's own critic files, never from your config, a project or an overlay"),
    ("## Threat model: prompt injection",
     "and nothing else of the conversation: no earlier assistant message, no reasoning; on a reply it also carries the steps the turn took and each critic is granted a handle to each tool result of the turn"),
    ("## Threat model: prompt injection", "the files read and an open task's spine"),
    ("## Threat model: prompt injection", "(bar `task` and `skill`; at `open` and `check` too)"),
    ("### Settings a project may only lower", "A critic's budget comes from `task_flow.*` alone"))


def check_task_run_doc(security_text: str) -> list[str]:
    """SECURITY.md says, each in its section, the `task` label, the state folder on the gate's list, a wake with no task, what a critic holds and reads, and where a critic's budget comes from."""
    bodies = {h: " ".join((section(security_text, h) or "").split()) for h, _ in TASK_RUN_NEEDLES}
    return [f"SECURITY.md's {h} section does not say {n}" for h, n in TASK_RUN_NEEDLES if n not in bodies[h]]


def test_task_run_doc_live():
    assert check_task_run_doc(_read("SECURITY.md")) == []


def test_task_run_doc_bites():
    text = _read("SECURITY.md")
    for heading, needle in TASK_RUN_NEEDLES:
        assert check_task_run_doc(_swap(text, needle, "x")) == [f"SECURITY.md's {heading} section does not say {needle}"]
    assert len(check_task_run_doc("## Nothing\n")) == len(TASK_RUN_NEEDLES)


PHONE_TASK_NEEDLES = (
    ("### A paired phone or Discord account", "A paired phone's `/task clear` is outside the `remote_unattended` lock"),
    ("### A paired phone or Discord account", "On Discord no reader's rows or task lines are sent"),
    ("### A paired phone or Discord account", "only a blocked, not re-read or unreviewed reply gets a line"))


def check_phone_task_doc(security_text: str) -> list[str]:
    """SECURITY.md's paired-phone section says a phone's `/task clear` sits outside the `remote_unattended` lock and what Discord is sent."""
    bodies = {h: " ".join((section(security_text, h) or "").split()) for h, _ in PHONE_TASK_NEEDLES}
    return [f"SECURITY.md's {h} section does not say {n}" for h, n in PHONE_TASK_NEEDLES if n not in bodies[h]]


def test_phone_task_doc_live():
    assert check_phone_task_doc(_read("SECURITY.md")) == []


def test_phone_task_doc_bites():
    text = _read("SECURITY.md")
    for heading, needle in PHONE_TASK_NEEDLES:
        assert check_phone_task_doc(_swap(text, needle, "x")) == [f"SECURITY.md's {heading} section does not say {needle}"]
    assert len(check_phone_task_doc("## Nothing\n")) == len(PHONE_TASK_NEEDLES)


BACKGROUND_LOCK_NEEDLES = (
    ("### A paired phone or Discord account",
     "A session on a remote channel that no person at a terminal started is locked whatever this setting says"),)


def check_background_lock_doc(security_text: str) -> list[str]:
    """SECURITY.md says, in the paired-phone section, that a session no person at a terminal started is locked whatever `remote_unattended` says."""
    bodies = {h: " ".join((section(security_text, h) or "").split()) for h, _ in BACKGROUND_LOCK_NEEDLES}
    return [f"SECURITY.md's {h} section does not say {n}" for h, n in BACKGROUND_LOCK_NEEDLES if n not in bodies[h]]


def test_background_lock_doc_live():
    assert check_background_lock_doc(_read("SECURITY.md")) == []


def test_background_lock_doc_bites():
    text = _read("SECURITY.md")
    for heading, needle in BACKGROUND_LOCK_NEEDLES:
        assert check_background_lock_doc(_swap(text, needle, "x")) == [f"SECURITY.md's {heading} section does not say {needle}"]
    assert len(check_background_lock_doc("## Nothing\n")) == len(BACKGROUND_LOCK_NEEDLES)


STUCK_RULE_NEEDLES = (
    "A call repeats when it returns, byte for byte, a result it already returned this turn that the model still holds in its request",
    "A result it returned before returning a different one (a cycle) counts whatever writes came between",
    "output that never repeats is never caught: a web page, an MCP server or a plugin tool whose output varies can now keep a loop going",
    "An interactive terminal or Zed session has no default action or time limit",
    "`channels.unattended_max_actions` is the only default cap, for sessions with no local operator",
    "the same result again with nothing written since stops the turn, and a cycle only ever points",
    "it stops only an exact repeat after its pointer and does not bound a loop whose output keeps changing or cycles")
_STUCK_RULE_SECTIONS = ("## Threat model: prompt injection", "### A paired phone or Discord account")


def check_stuck_rule_doc(security_text: str) -> list[str]:
    """SECURITY.md says the stuck rule stops only exact repeats of a held result and cycles, what it cannot bound, and what does."""
    body = " ".join(" ".join(section(security_text, h) or "" for h in _STUCK_RULE_SECTIONS).split())
    return [f"SECURITY.md's stuck-rule text does not say {n}" for n in STUCK_RULE_NEEDLES if n not in body]


def test_stuck_rule_doc_live():
    assert check_stuck_rule_doc(_read("SECURITY.md")) == []


def test_stuck_rule_doc_bites():
    text = _read("SECURITY.md")
    for needle in STUCK_RULE_NEEDLES:
        assert check_stuck_rule_doc(_swap(text, needle, "x")) == [f"SECURITY.md's stuck-rule text does not say {needle}"]
    assert len(check_stuck_rule_doc("## Nothing\n")) == len(STUCK_RULE_NEEDLES)


_ROOT_PARAGRAPH = (
    "Answer ordinary questions directly, and make a single edit or lookup directly: read first, then change. "
    "When the work is bigger than that, run it through the task: write what you need to know and what you will read "
    "before you read it, plan the steps before you change anything, and let the critics judge the plan and each "
    "result, calling the task again after each result until it says done, blocked or halted. Follow the person's "
    "latest request and corrections and stop where they asked. Say plainly what is done, what the critics still "
    "flag, and what you do not know.")
_SELF_CHECK_LINE = "agent.self_check dropped from config; the critics replace it"
_GONE_SPELLINGS = ("_SELF_CHECK" + "_NUDGE", "SelfCheck" + "Config", "Answer ordinary questions directly. " + "For substantive work")


def _joined(source: str) -> str:
    return re.sub(r'"\s*\n\s*"', "", source)


def check_self_check_gone(src_tree_text: str, loop_text: str, migrate_line: str) -> list[str]:
    """No source spells the deleted self-review nudge, config class or old root paragraph; the root prompt holds the task paragraph; migrate's dropped-setting line is the spec's."""
    src = _joined(src_tree_text)
    out = [f"src/localharness still spells {s}" for s in _GONE_SPELLINGS if s in src]
    out += [] if _ROOT_PARAGRAPH in _joined(loop_text) else ["agent/loop.py does not hold the root paragraph"]
    return out + ([] if migrate_line == _SELF_CHECK_LINE else ["config/migrate.py's SELF_CHECK_DROPPED differs from the spec's line"])


def _self_check_args() -> tuple[str, str, str]:
    return ("\n".join(p.read_text(encoding="utf-8") for p in sorted(SRC.rglob("*.py"))),
            _read("src/localharness/agent/loop.py"), _source_constant("src/localharness/config/migrate.py", "SELF_CHECK_DROPPED"))


def test_self_check_gone_live():
    assert check_self_check_gone(*_self_check_args()) == []


def test_self_check_gone_bites():
    tree, loop, line = _self_check_args()
    for planted in _GONE_SPELLINGS:
        assert check_self_check_gone(tree + f'\nX = "{planted}"\n', loop, line) == [f"src/localharness still spells {planted}"]
    assert check_self_check_gone(tree, _swap(loop, "let the critics judge the plan and each result", "x"), line) == [
        "agent/loop.py does not hold the root paragraph"]
    assert check_self_check_gone(tree, loop, line + " ") == ["config/migrate.py's SELF_CHECK_DROPPED differs from the spec's line"]


_VERBS = "src/localharness/orchestrator/task_flow/verbs.py"
_TASK_TOOL = "src/localharness/tools/builtin/task_tool.py"
_RUNNER = "src/localharness/orchestrator/task_flow/runner.py"
TASK_FORMS = tuple(part.split()[1] if len(part.split()) > 1 else ""
                   for part in _source_constant(_VERBS, "USAGE").removeprefix("usage: ").split(" · "))
CRITIC_NAMES = tuple(sorted(p.stem for p in (SRC / "assets" / "critics").glob("*.yaml")))
METAHARNESS_NEEDLES = (
    "a quality signal, never a security one", "not a barrier", "global files only", "begins with no task",
    "A reply the model wrote without using a tool goes to you as written", "Each critic's findings print as they land",
    "A reply panel prints no bound", f"{_FACT_CRITICS} also holds {_WEB_PAIR}",
    "scoring under 7 is a blocker, and under 8 with the review level at `max`",
    "scores under 7 (under 8 with the review level at `max`); a `?` passes", _source_constant(_TASK_TOOL, "PURPOSE"),
    _source_constant(_RUNNER, "AFTER_COMPACTION"), _source_constant("src/localharness/config/migrate.py", "TASK_FLOW_DROPPED"))


def _budget(b) -> str:
    return f"{b.actions} actions, {b.minutes:g} minute{'s' * (b.minutes != 1)}"


def _table(page: str, heading: str) -> list[list[str]]:
    """The body rows of the tables under `heading`, each row's cells stripped."""
    rows = [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in (section(page, heading) or "").splitlines() if line.lstrip().startswith("|")]
    return [r for r in rows[2:] if not set(r[0]) <= set("-")]


def _metaharness_settings() -> dict[str, tuple[str, str, str]]:
    critic, level = LIMITS["critic"], LIMITS["revisions.reply"]
    return {
        "`panels`": ("none added", "none", f"{LIMITS['additions'].ceiling} added"),
        "`revisions`": (str(level.floor), f"`reply` {level.default}", f"`reply` {level.ceiling}"),
        "`critics`": (_budget(critic.floor), _budget(critic.default), _budget(critic.ceiling)),
        "`reply_opening`": ("none", f"`{str(TaskFlowConfig.model_fields['reply_opening'].default).lower()}`", "none"),
    }


def check_metaharness_doc(page: str) -> list[str]:
    """docs/metaharness.md keeps its honesty phrases and the tool's description; each `/task` form, critic, `task_flow` key and reader is a row of its table; its numbers are the constants'."""
    flat = " ".join(page.split())
    out = [f"docs/metaharness.md does not say {n}" for n in METAHARNESS_NEEDLES if n not in flat]
    forms = [r[0] for r in _table(page, "## The `/task` forms")]
    out += [f"docs/metaharness.md ## The `/task` forms has no row for {w or 'bare'}" for w in TASK_FORMS
            if not any(c == f"`/task{' ' + w if w else ''}`" or (w and c.startswith(f"`/task {w} ")) for c in forms)]
    cells = [r[0] for r in _table(page, "## Which critics run")]
    out += [f"docs/metaharness.md ## Which critics run has no row for {n}" for n in CRITIC_NAMES if f"`{n}`" not in cells]
    rows = {r[0]: r[2:5] for r in _table(page, "## Settings")}
    for key, want in _metaharness_settings().items():
        out += [f"docs/metaharness.md Settings row {key} does not say {w}" for w, got in zip(want, rows.get(key, ["", "", ""])) if got != w]
    readers = {r[0]: r[1] for r in _table(page, "## The readers")}
    for boundary, floor in FLOORS.items():
        out += [f"docs/metaharness.md ## The readers has no row for {boundary}"] if f"`{boundary}`" not in readers else [
            f"docs/metaharness.md ## The readers row {boundary} does not say `{c}`" for c in floor if f"`{c}`" not in readers[f"`{boundary}`"]]
    body = " ".join((section(page, "## In a normal session") or "").split())
    out += [f"docs/metaharness.md ## In a normal session does not say {w}"
            for w in (f"({_budget(LIMITS['critic'].default)})", "`checking 2/2 · factual`",
                      "`checking reply · 2 critics · Ctrl+C delivers it unchecked`") if w not in body]
    return out


def test_metaharness_doc_live():
    assert check_metaharness_doc(_read("docs/metaharness.md")) == []


def test_metaharness_doc_bites():
    page = _read("docs/metaharness.md")
    for needle in METAHARNESS_NEEDLES:
        assert check_metaharness_doc(_swap(page, needle, "x")) == [f"docs/metaharness.md does not say {needle}"]
    assert len(check_metaharness_doc("")) > len(METAHARNESS_NEEDLES) + len(TASK_FORMS) + len(CRITIC_NAMES)
    assert len(TASK_FORMS) == 3 and len(CRITIC_NAMES) == 6
    assert set(_metaharness_settings()) == {f"`{f}`" for f in TaskFlowConfig.model_fields}
    assert check_metaharness_doc(_swap(page, "## The `/task` forms", "## Forms")) == [
        f"docs/metaharness.md ## The `/task` forms has no row for {w or 'bare'}" for w in TASK_FORMS]
    assert check_metaharness_doc(_swap(page, "## Which critics run", "## Critics")) == [
        f"docs/metaharness.md ## Which critics run has no row for {n}" for n in CRITIC_NAMES]
    assert check_metaharness_doc(_swap(page, "## The readers", "## Readers")) == [
        f"docs/metaharness.md ## The readers has no row for {b}" for b in FLOORS]
    for old, new in (("| 3 added |", "| 4 added |"),
                     ("(24 actions, 10 minutes)", "(24 actions, 11 minutes)"),
                     ("| 3 actions, 1 minute | 24 actions, 10 minutes | 24 actions, 10 minutes |",
                      "| 3 actions, 1 minute | 24 actions, 11 minutes | 24 actions, 10 minutes |"),
                     ("| `reply` 1 |", "| `reply` 2 |"), ("| `reply` 10 |", "| `reply` 9 |"),
                     ("| `open` | `big-picture` |", "| `open` | `parsimony` |"),
                     ("`checking reply · 2 critics", "`checking reply · 3 critics"), ("`checking 2/2 · factual`", "`checking 2/2 · jtbd`"),
                     ("work from when your context", "work from when the context")):
        assert len(check_metaharness_doc(_swap(page, old, new))) == 1, old


_REPLY_TITLES = _source_constant("src/localharness/channels/mobile/push.py", "REPLY_TITLES")
CHANNEL_DOC_NEEDLES = (
    ("docs/zed.md", "A message that is only `/task <verb>` runs the verb as the terminal does"),
    ("docs/zed.md", "Cancel ends the running turn at once and can leave its files half-edited"),
    ("docs/mobile.md", "your own stop sends no notification"),
    ("docs/mobile.md", f"`{_REPLY_TITLES['blocked']}`"),
    ("docs/mobile.md", f"`{_REPLY_TITLES['unread']}`"),
    ("docs/mobile.md", "An open task does not come back"),
    ("docs/mobile.md", "only what the deny class does not cover can still reach it"),
    ("docs/mobile.md", "The stop button ends the running turn at once and can leave its files half-edited"),
    ("docs/mobile.md", "This private chat is not listed. It stays on this machine until you tap End or the server stops."),
    ("README.md", "stays on the machine, asleep, until you end it or `localharness mobile` stops"),
    ("SECURITY.md", "keeps its kind's title with a constant body"),
)


def check_channel_docs(texts: dict[str, str]) -> list[str]:
    """The phone and Zed docs say what `/task` and each channel's stop do, and the phone doc names both titles of a held reply; the README and SECURITY.md say what a private chat keeps."""
    flat = {rel: " ".join(text.split()) for rel, text in texts.items()}
    return [f"{rel} does not say {n}" for rel, n in CHANNEL_DOC_NEEDLES if n not in flat.get(rel, "")]


def test_channel_docs_live():
    assert check_channel_docs({rel: _read(rel) for rel in ("docs/zed.md", "docs/mobile.md", "README.md", "SECURITY.md")}) == []


def test_channel_docs_bites():
    texts = {rel: _read(rel) for rel in ("docs/zed.md", "docs/mobile.md", "README.md", "SECURITY.md")}
    for rel, needle in CHANNEL_DOC_NEEDLES:
        assert check_channel_docs({**texts, rel: _swap(texts[rel], needle, "x")}) == [f"{rel} does not say {needle}"]
    assert len(check_channel_docs({rel: "" for rel in texts})) == len(CHANNEL_DOC_NEEDLES)


RETIRED_TASK_FLOW_KEYS = ("executor", "explorer", "flow_cap_minutes")
GONE_PIPELINE_WORDS = ("executor", "explorer", "flow cap", "task pipeline", "stage pipeline", "running unit", "between units")
TASK_PAGES = ("README.md", "SECURITY.md", "docs/mobile.md", "docs/zed.md", "docs/task-context.md", "docs/plugins/dispatch.md")


def check_gone_task_words(texts: dict[str, str]) -> list[str]:
    """No page names a `/task` verb that is gone or a word of the stage pipeline that went with them."""
    out = []
    for rel, text in texts.items():
        flat = " ".join(text.split()).lower()
        out += [f"{rel} names `/task {v}`, which is gone" for v in GONE_VERBS if f"/task {v}" in flat]
        out += [f"{rel} names {w}, which is gone" for w in GONE_PIPELINE_WORDS if w in flat]
    return out


def test_gone_task_words_live():
    assert check_gone_task_words({rel: _read(rel) for rel in TASK_PAGES}) == []


def test_gone_task_words_bites():
    for verb in GONE_VERBS:
        assert check_gone_task_words({"README.md": f"Type /task {verb} to go on.\n"}) == [f"README.md names `/task {verb}`, which is gone"]
    for word in GONE_PIPELINE_WORDS:
        assert check_gone_task_words({"docs/zed.md": f"The {word.upper()} stops here.\n"}) == [f"docs/zed.md names {word}, which is gone"]
    assert check_gone_task_words({"README.md": "Type /task show to read the note.\n"}) == []


def check_changelog_removals(text: str) -> list[str]:
    """The 0.35.0 changelog entry names each `/task` verb and each `task_flow` key that is gone, says there is nothing to do, and the keys are no longer fields."""
    entry = re.search(r"^## \[0\.35\.0\].*?(?=^## \[|\Z)", text, re.M | re.S)
    flat = " ".join(entry.group(0).split()) if entry else ""
    out = [f"the 0.35.0 entry does not name the gone verb `{v}`" for v in GONE_VERBS if f"`{v}`" not in flat]
    out += [f"the 0.35.0 entry does not name `task_flow.{k}`" for k in RETIRED_TASK_FLOW_KEYS if f"`task_flow.{k}`" not in flat]
    out += [f"TaskFlowConfig still has {k}" for k in RETIRED_TASK_FLOW_KEYS if k in TaskFlowConfig.model_fields]
    return out + ([] if "so there is nothing to do" in flat else ["the 0.35.0 entry does not say there is nothing to do"])


def test_changelog_removals_live():
    assert check_changelog_removals(_read("CHANGELOG.md")) == []


def test_changelog_removals_bites():
    text = _read("CHANGELOG.md")
    for verb in GONE_VERBS:
        assert check_changelog_removals(_swap(text, f"`{verb}`", "x")) == [f"the 0.35.0 entry does not name the gone verb `{verb}`"]
    for key in RETIRED_TASK_FLOW_KEYS:
        assert check_changelog_removals(_swap(text, f"`task_flow.{key}`", "x")) == [f"the 0.35.0 entry does not name `task_flow.{key}`"]
    assert check_changelog_removals(_swap(text, "so there is nothing to do", "x")) == ["the 0.35.0 entry does not say there is nothing to do"]
    assert len(check_changelog_removals("# Changelog\n")) == len(GONE_VERBS) + len(RETIRED_TASK_FLOW_KEYS) + 1


def check_reply_line_cut(security_text: str) -> list[str]:
    """SECURITY.md says a held reply's first open point is cut to the length the code cuts it to."""
    needle = f"cut to {len(finding_item('x' * 500))} characters and encrypted to the device"
    return [] if needle in " ".join(security_text.split()) else [f"SECURITY.md does not say {needle}"]


def test_reply_line_cut_live():
    assert check_reply_line_cut(_read("SECURITY.md")) == []


def test_reply_line_cut_bites():
    text = _read("SECURITY.md")
    assert check_reply_line_cut(_swap(text, "cut to 60 characters", "cut to 80 characters")) == [
        f"SECURITY.md does not say cut to {len(finding_item('x' * 500))} characters and encrypted to the device"]


BUILD_ID = re.compile(r"\b[A-Z]{3,6}-\d\d\b|\b(?:5[4-9]|6\d)-\d\d\b")


def check_no_build_ids(texts: dict[str, str]) -> list[str]:
    """No page of this release and no line of the 0.35.0 changelog entry carries a build or requirement id."""
    return [f"{rel}: id {m.group(0)!r}" for rel, text in texts.items() for m in BUILD_ID.finditer(text)]


def _release_pages() -> dict[str, str]:
    entry = re.search(r"^## \[0\.35\.0\].*?(?=^## \[|\Z)", _read("CHANGELOG.md"), re.M | re.S)
    return {**{rel: _read(rel) for rel in (*TASK_PAGES, "docs/metaharness.md")}, "CHANGELOG.md [0.35.0]": entry.group(0) if entry else ""}


def test_no_build_ids_live():
    pages = _release_pages()
    assert pages["CHANGELOG.md [0.35.0]"] and check_no_build_ids(pages) == []


def test_no_build_ids_bites():
    for text in ("covered by ABC-12 here", "see 58-03 for it", "XYZ-07 says so"):
        assert check_no_build_ids({"README.md": text}) == [f"README.md: id {BUILD_ID.search(text).group(0)!r}"]
    assert check_no_build_ids({"README.md": "Dated 2026-12-19, UTF-8 text, range 10-20.\n"}) == []


# ---------------------------------------------------------------- check: what a plugin's session-start commands do

def missing(text: str, needles: Iterable[str]) -> list[str]:
    flat = " ".join(text.split())
    return [n for n in needles if n not in flat]


def refused_env_names() -> str:
    """The env names the code refuses, as the doc lists them."""
    return ", ".join(f"`{p.replace('.*', '*')}`" for p in hook_runner.REFUSED_ENV.pattern.split("|"))


def security_needles() -> list[str]:
    h = hook_runner
    return [
        "Hooks have a timeout, the env file is data, and the copy is hashed at enable.",
        "An external plugin's hook commands and MCP servers run as separate processes with your privileges",
        "in the folder you start localharness in", "may write outside the plugin's folder",
        "once for each time the plugin is turned on in that session",
        "run with your permissions at the start of every session, in the folder you start in",
        "session-start commands of an external plugin you turned on",
        f"at most {h.MAX_COMMANDS} session-start commands", "one at a time",
        f"at most {h.MAX_TIMEOUT_S:g} seconds and {h.DEFAULT_TIMEOUT_S:g} when it declares none",
        f"at most {h.MAX_TOTAL_S:g} seconds on them in all", f"after {h.WAIT_NOTICE_S:g} seconds",
        "the first Ctrl-C", "whole process group", "`CLAUDE_PLUGIN_ROOT`, `CLAUDE_ENV_FILE` and `CLAUDE_PROJECT_DIR`",
        f"cut at {h.TEXT_CAP:,} characters", "does not mark the session as a reader of outside content",
        f"{h.ENV_CAP // 1024} KiB", f"past {h.ENV_TOTAL_CAP // 1024} KiB in all", f"for at most {h.DRAIN_S:g} seconds after", "output that starts like JSON", "whatever the project's trust decision was", "a session of its own is not reached", "a character that shows as nothing or as a space", "a timeout too large to read", "the plugin whose name sorts last is left out",
        "turned on from a shell while a session runs elsewhere, they run the next time a session starts", refused_env_names(), "and the harness's own",
        "wakes from sleep", "every other hook event is ignored and named in the fit report", "whose `matcher` names only another source",
        "run none and see none of their text",
    ]


def changelog_needles() -> list[str]:
    h = hook_runner
    return ["Not carried over: plugins built on tool hooks", "run when the screen closes", "at the start of every session, in the folder you start in",
            f"at most {h.MAX_COMMANDS}", f"at most {h.MAX_TIMEOUT_S:g} s", f"{h.TEXT_CAP:,} characters", "never at start",
            "ignored and named in its fit report", "a hooks file that is not valid JSON", "runs it again", refused_env_names()]


def stale_hook_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;]) ", " ".join(text.split())) if re.search(r"\bhooks?\b.*\bnot run\b|\bnot run\b.*\bhooks?\b", s)]


def test_security_and_changelog_say_what_session_start_commands_do():
    security, changelog = _read("SECURITY.md"), "\n".join(changelog_slice(_read("CHANGELOG.md")).splitlines())

    assert missing(security, security_needles()) == []
    assert missing(changelog, changelog_needles()) == []
    assert stale_hook_sentences(security) == [] and stale_hook_sentences(changelog) == []

    for needle in security_needles():
        assert missing(_swap(security, needle, "x"), [needle]) == [needle]
    for needle in changelog_needles():
        assert missing(_swap(changelog, needle, "x"), [needle]) == [needle]
    assert stale_hook_sentences("Its hook commands do not run in this version; its fit report names them.") != []


def _flat(rel: str) -> str:
    return " ".join(_read(rel).split())


def test_the_docs_say_the_agent_runs_only_the_read_only_own_commands_and_no_reply_carries_a_preview():
    security, changelog = _flat("SECURITY.md"), _flat("CHANGELOG.md")
    unreleased = changelog.split("## [0.29.1]", 1)[1].split("## [0.29.0]", 1)[0]
    for needle in ("the call is refused in every mode, by the gate and by the CLI itself when it can see the agent started it",
                   "`localharness --version`, `--help`, `skills`, `plugins list`, `plugins info <name>` and "
                   "`start --channel discord --autostart status`",
                   "bot sends carries no link preview"):
        assert needle in security
    assert "Links in replies show no preview" in _flat("docs/plugins/dispatch.md")
    for needle in ("The agent can no longer run a `localharness` command that is not read-only",
                   "Discord replies show no link previews", "suppress-embeds flag"):
        assert needle in unreleased


def test_skill_creator_asks_the_person_to_run_the_config_dir_form_the_gate_refuses():
    text = _flat("src/localharness/assets/skills/skill-creator/SKILL.md")
    assert text.count("ask the person to run `localharness skills --config-dir X`") == 2


def test_the_security_notes_describe_the_discord_session_unit_and_its_folder():
    security = _flat("SECURITY.md")
    for needle in ("`localharness-session-discord.service`",
                   "It restarts without limit, 30 seconds after any exit, except 78",
                   "is known as the harness's own by its first line alone",
                   "the session loads no agent file, skill, instruction file or `.mcp.json` from that folder",
                   "When the folder's trust record is gone, the session runs `guarded`, records nothing and tells the owner"):
        assert needle in security
    assert "is not started until a person approves it at a terminal" not in security
    dispatch = _flat("docs/plugins/dispatch.md")
    for needle in ("`localharness start --channel discord --autostart on`",
                   "it loads no agent, skill, instruction file or MCP server from that folder",
                   "`localharness model --autostart on`",
                   "has not been run across a reboot",
                   DOWN_LINE):
        assert needle in dispatch


SCHEDULE_DOC_NEEDLES = {
    "SECURITY.md": ("A scheduled task is the person's standing instruction, read from machine-level config.",
                    "It runs with nobody watching, under the session's mode.", "sets a stricter machine mode"),
    "docs/plugins/dispatch.md": ("schedule:", "cron:", "task:", "--autostart on", "--autostart status"),
}


def test_the_docs_say_what_a_scheduled_task_is():
    for rel, needles in SCHEDULE_DOC_NEEDLES.items():
        text = _flat(rel)
        assert missing(text, needles) == []
        for needle in needles:
            assert missing(_swap(text, needle, "x"), [needle]) == [needle]


def test_machine_only_list_requires_the_schedule_entry():
    code = machine_only_code_set()
    assert "schedule.*" in code
    good = f"{MACHINE_ONLY_HEADING}\n\nA project cannot set these.\n\n" + "".join(
        f"- `{p}`\n" for p in sorted(code))
    assert check_machine_only_list(good.replace("- `schedule.*`\n", ""), code) == [
        "machine-level only in code, not listed in SECURITY.md: schedule.*"]


# ---------------------------------------------------------------- the run page

RUN_STATUS_LIST = re.compile(r"^\s*(?:\|\s*)?(?:69|70|78)\b", re.M)


def _fenced_blocks(text: str, lang: str) -> list[str]:
    return re.findall(rf"^```{lang}\n(.*?)^```", text, re.M | re.S)


def load_run_doc_config(text: str, config_dir) -> dict:
    """The page's first yaml block as config.yaml and its second as the agent file, read back through the real loader."""
    import yaml
    from localharness.config.loader import ConfigLoader

    block, agent = (_fenced_blocks(text, "yaml") + ["", ""])[:2]
    (config_dir / "agents").mkdir(parents=True, exist_ok=True)
    (config_dir / "config.yaml").write_text(block, encoding="utf-8")
    (config_dir / "agents" / "orchestrator.yaml").write_text(agent, encoding="utf-8")
    loader = ConfigLoader(config_dir=config_dir, local_config_dir=None)
    harness = loader.load_harness()
    return {
        "base_url": harness.provider.base_url, "model": harness.provider.default_model,
        "reconnect": harness.provider.reconnect_wait_seconds,
        "unattended": harness.channels.unattended_max_actions,
        "duration": loader.load_agent("orchestrator").permissions.budget.max_duration_minutes,
        "memory": (yaml.safe_load(block) or {}).get("memory", {}).get("enabled"),
    }


def check_run_doc(text: str, config_dir) -> list[str]:
    try:
        got = load_run_doc_config(text, config_dir)
    except Exception as exc:  # noqa: BLE001
        return [f"the config block does not load: {type(exc).__name__}"]
    out = []
    if not (got["base_url"] and got["model"]):
        out.append("the config block names no provider URL and model")
    if not got["reconnect"] < 1800:
        out.append("provider.reconnect_wait_seconds is not below its default of 1800")
    if not got["unattended"] > 100:
        out.append("channels.unattended_max_actions is not raised above 100")
    if got["duration"] is None:
        out.append("the duration bound the loader reads is unset")
    if got["memory"] is not False:
        out.append("memory.enabled is not false")
    lines = [ln for b in _fenced_blocks(text, "bash")[:1] for ln in b.splitlines() if ln.strip()]
    if len(lines) != 3 or "$?" not in lines[1]:
        out.append("the shell example is not three lines with $? on the second")
    if RUN_STATUS_LIST.search(text):
        out.append("the page copies the exit-status list")
    out += [f"the page does not name `{k}`" for k in ("localharness run --help", "--disposable-machine", "--trust-project")
            if k not in text]
    return out


@pytest.fixture
def run_doc_home(tmp_path, monkeypatch):
    for var in ("LOCALHARNESS_DIR", "LOCALHARNESS_HOME"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_run_doc_live(run_doc_home):
    text = _read("docs/run.md")
    assert check_run_doc(text, run_doc_home / "cfg") == []
    assert load_run_doc_config(text, run_doc_home / "cfg")["reconnect"] == 30.0


@pytest.mark.parametrize("old, new", [
    ("permissions:\n  budget:\n    max_duration_minutes: 25\n", ""),
    ("  reconnect_wait_seconds: 30\n", ""),
    ("memory:\n  enabled: false\n", ""),
    ("status=$?\n", ""),
    ("## Read the exit status\n", "## Read the exit status\n\n| 69 | unavailable |\n"),
])
def test_run_doc_bites(run_doc_home, old, new):
    text = _read("docs/run.md")
    assert old in text
    assert check_run_doc(text.replace(old, new), run_doc_home / "cfg")


def test_security_md_stays_short_enough_to_read_whole():
    """SECURITY.md stays under 60,000 bytes so it can be read whole."""
    assert len(_read("SECURITY.md").encode()) < 60_000


MODEL_STATUS_NEEDLES = (
    "says whether a model is served and by what, and changes nothing",
    "a `served:` line that answers the question",
    "The exit code follows your configured endpoint: 0 when it lists a model, 1 when it does not",
    "It dials this machine's default ports and your configured endpoint only, and waits up to 2 seconds for each")


def check_model_status_doc(text: str) -> list[str]:
    """docs/unattended-setup.md says what `localharness model --status` prints, how it exits and what it dials."""
    body = " ".join((section(text, "## What each command prints and exits with") or "").split())
    return [f"docs/unattended-setup.md does not say {n}" for n in MODEL_STATUS_NEEDLES if n not in body]


def test_model_status_doc_live():
    assert check_model_status_doc(_read("docs/unattended-setup.md")) == []


def test_model_status_doc_bites():
    text = _read("docs/unattended-setup.md")
    for needle in MODEL_STATUS_NEEDLES:
        assert check_model_status_doc(_swap(text, needle, "x")) == [f"docs/unattended-setup.md does not say {needle}"]
    assert len(check_model_status_doc("## Nothing\n")) == len(MODEL_STATUS_NEEDLES)


def test_the_browser_page_carries_the_move_tool_its_limits_and_every_cause():
    from localharness.tools.builtin.browser_move import CAUSES

    page = " ".join(_read("docs/plugins/browser.md").split())
    for needle in ("`account_read`", "`expand_email`", "`move_email(n, to)`", "### Moving one mail", "**The harness ships no site's entry**",
                   "10 times each time the agent is asked", "at most 50 moves are made in any 24 hours", "**The harness does not know what a key does**",
                   "a key that deletes is pressed as a key that archives is", "localharness browser moves", "the last move stopped before its key",
                   "in a fresh look at the list, the mail's id is gone and no other id is missing", "The order of the rows is not checked", "up to three",
                   "sent with `no-cache`", "`--contact=<host>`", "so this may take more than one round", "the first page of the list", "so see it once by hand"):
        assert needle in page, needle
    assert set(CAUSES) == {"address", "state", "box", "id", "menu", "entry", "record", "view"}
    for word, (phrase, check) in CAUSES.items():
        assert f"`{word}`" in page and f"`{phrase}`" in page and f"`{check}`" in page, word


def test_the_move_is_in_security_md_and_the_changelog_says_it_is_not_usable_yet():
    security, changelog = " ".join(_read("SECURITY.md").split()), _read("CHANGELOG.md")
    assert "`move_email` files a conversation under a place you listed" in security and "the keys to press" in security
    assert "bar the rows it opens and the mails it files, is." in security
    assert "**Not usable yet: no site's keys are in this build" in changelog.split("## [0.40.0]")[0]


def test_the_docs_say_where_a_made_picture_is_named():
    from localharness.agent.context import _OUT_OF_VIEW_PREFIX

    page = _read("docs/architecture/context-and-memory.md")
    for needle in (f"localharness ends the last message with one `{_OUT_OF_VIEW_PREFIX} ...]` line",
                   "pictures or files a tool made whose result has left the window", "pictures or files a helper made",
                   "localharness keeps each entry after a compaction removes its stub"):
        assert needle in page, needle
    assert "- The terminal does not display pictures; it prints where each one is stored." in _read("docs/plugins/image.md")


def test_the_export_page_names_the_kinds_the_cap_the_place_and_the_hand_deletion():
    from localharness.core.artifacts import EXPORTABLE, MAX_ARTIFACT_BYTES, artifact_root, format_size
    from localharness.plugins.api import CORE_PRODUCER

    page = " ".join(_read("docs/artifacts.md").split())
    place = artifact_root(_REPO, CORE_PRODUCER).relative_to(_REPO).as_posix()
    for needle in (EXPORTABLE, format_size(MAX_ARTIFACT_BYTES), f"`{place}/`", "you delete them by hand"):
        assert needle in page, needle


BRIDGE_POINTS = (
    'A bridge drives `localharness acp`: `initialize`, `session/new`, `session/prompt`, and the reply arrives as `agent_message_chunk` updates.',
    'Questions arrive as `session/request_permission`.',
    "An exported artifact arrives as a resource link on the call's `tool_call_update`; a bridge uploads the bytes it hashed against `_meta` `localharness.digest`, under the link's name, and never posts the URI or a result's text, which hold your home path. When core refuses, the text item `artifact {id} could not be delivered: {why}` stands in place of the link; it holds no path, so a bridge posts it.",
    "An ACP client is counted as the person at the machine unless the harness's own agent launched it.",
    'Not yet: `session/load` is not offered (resume is separate work), one process serves one folder and one conversation, and only images you send in are read.',
    'A fork that adds a chat app implements `ChatAdapter`, `send_file` included; a channel of its own reads `artifact_roots`, calls `locate` and `read`, and says `ARTIFACT_FAILED_LINE` with `ArtifactRefused.why`. Today a second chat platform shares the `dispatch.discord.*` settings.',
)


def test_the_bridge_page_says_what_core_sends():
    from localharness.channels.base import ARTIFACT_FAILED_LINE
    from localharness.dispatch.channel import ChatAdapter

    items = re.findall(r"^\d\. (.+(?:\n {3}.+)*)", _read("docs/bridges.md"), re.M)
    assert [" ".join(item.split()) for item in items] == list(BRIDGE_POINTS)
    assert f"`{ARTIFACT_FAILED_LINE}`" in BRIDGE_POINTS[2] and callable(ChatAdapter.send_file)
    for text in (_read("docs/zed.md").split("\n## ")[0], section(_read("docs/mobile.md"), "## Building your own UI")):
        assert "](bridges.md)" in text
