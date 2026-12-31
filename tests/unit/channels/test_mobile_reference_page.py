"""The reference page's checklist (WEBCH-18) and its two non-negotiable client rules.

How the page LOOKS is the owner's half and is not specified here. What it is not allowed to be is
incomplete or unsafe, so this file walks §4.2's whole event vocabulary and asserts the page
handles every frame, then checks the two rules whose violation is silent:

* every model- or tool-derived string goes in through `textContent`, never `innerHTML`;
* the final answer is rendered from `TaskComplete` and the tool-less `llm_response` is not.

A checklist test rather than a browser test, deliberately: what is being guarded is that the
worked example stays a WORKED example as the wire grows, and the failure it catches is somebody
adding a frame and forgetting the page. Rendering fidelity is the owner's half.
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path

import pytest

from localharness.channels.mobile.protocol import FRAME_TYPES, PROTOCOL_VERSION
from localharness.channels.mobile.server import MANIFEST, PACKAGED_UI_DIR
from localharness.core.bus import EventBus
from localharness.core.events import ArtifactRef, Observation, TaskComplete, UserMessage

PAGE = PACKAGED_UI_DIR / "index.html"


@pytest.fixture(scope="module")
def page() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_the_page_ships_beside_the_server(page):
    assert PAGE.is_file()
    assert Path(PACKAGED_UI_DIR).name == "ui"


def test_every_sse_only_frame_is_handled(page):
    """A frame added without the page learning it is a frame that renders as nothing."""
    missing = [f.__name__ for f in FRAME_TYPES if f'case "{f.__name__}"' not in page]
    assert not missing, f"the reference page ignores {missing}"


@pytest.mark.parametrize("event", [
    "UserMessage", "TurnStarted", "TurnCompleted", "TurnFailed", "Action", "Observation",
    "TaskComplete", "Heartbeat", "ParseFailed", "CompactionTriggered", "Escalation",
    "InputRouted", "PermissionStaged", "PermissionResolved", "PermissionAsked",
    "ConsolidationStarted", "ConsolidationFinished", "ProviderLost", "InstructionsChanged", "NarrowingNotice",
    "ModelSwitched",
])
def test_every_live_bus_event_in_the_vocabulary_is_handled(page, event):
    """§4.2's table, walked. These are the events a client must handle."""
    assert f'case "{event}"' in page, f"{event} is in the wire vocabulary but not in the page"


def test_untrusted_content_never_reaches_innerhtml(page):
    """§5.7 / WEBCH-11. A tool result that can execute script in the page is a tool result that
    can operate the permission UI — it can rewrite the very dialog asking about it."""
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in page, f"the page assigns through {sink}"
    # ...and the one helper everything goes through does use textContent.
    assert "n.textContent = text" in page


def test_the_answer_is_rendered_from_taskcomplete_and_not_from_the_action(page):
    """§4.2.1's rule, and the single most likely way a client ships with every answer twice."""
    assert re.search(r"if \(d\.has_tool_calls\)", page), "the page must branch on has_tool_calls"
    # The tool-less branch clears the provisional bubble and draws NOTHING.
    tail = page.split("if (d.has_tool_calls)")[1].split("}\n")[0]
    assert "withCode" in tail, "narration (has_tool_calls=true) is the branch that renders"
    assert "clearProvisional" in page


def test_collapse_is_keyed_off_group_and_never_off_risk_level(page):
    """WEBCH-04 / §2.2: `risk_level` is dead and null on all 5,433 Actions ever recorded."""
    assert "risk_level" not in page
    assert "S.collapsible.includes(group)" in page
    assert "/api/tools" in page, "the collapse rule must read the live registry, not a hardcode"


def test_the_cursor_is_persisted_on_every_event(page):
    """WEBCH-42: iOS reclaims the page and the app relaunches into a fresh JS context, so
    `EventSource`'s own resume state is gone. Without a persisted cursor the reopened app skips
    silently to the tail and misses the answer — the one thing WIN-A exists to deliver."""
    assert "localStorage" in page
    assert "remember(data.seq)" in page
    assert 'cursor != null && "from=" + cursor' in page
    assert 'es = new EventSource("/api/stream" + (query ? "?" + query : ""))' in page


def test_copy_reads_the_stored_string_not_the_rendered_dom(page):
    """WEBCH-36: re-extracting text from markup is how leading whitespace dies in a code block —
    the exact defect the market scan found shipped in a major vendor's Android app."""
    assert "copy code" in page and "copy message" in page
    assert "Copy from the STORED string" in page


def test_the_two_always_kinds_go_through_the_server_confirm(page):
    assert "confirm_required" in page and "confirm_token" in page


def test_cancel_has_an_undo_window(page):
    """WEBCH-12: cancel sits next to the composer where a distracted thumb lands, and on this box
    a mis-tap discards real generation."""
    assert 'el("button", "small", "undo")' in page
    assert "clearTimeout(undo)" in page


def test_the_composer_offers_explicit_nudge_and_queue(page):
    """WEBCH-23: no classifier is spent when the human already said which they meant."""
    assert 'send("nudge")' in page and 'send("queue")' in page


def test_offline_and_unreachable_are_distinct_and_neither_is_a_spinner(page):
    """WEBCH-26: they are different problems with different actions."""
    assert "offline — retrying" in page
    assert "model server unreachable" in page
    assert "cold — send to start the session" in page


def test_a_protocol_version_mismatch_is_loud(page):
    """§8: a stale client otherwise degrades silently, rendering `undefined` as a blank cell.

    By reference, not literal: a literal here pinned version 1 while the server moved to 2,
    which is how the page shipped a red banner to the phone (2026-09-28). The page<->constant
    sync itself is enforced in test_mobile_protocol.py."""
    from localharness.channels.mobile.protocol import PROTOCOL_VERSION

    assert f"d.protocol_version !== {PROTOCOL_VERSION}" in page


def test_the_page_is_one_file_with_no_build_step(page):
    """WIN-B: the owner edits a file, pulls to refresh, sees the change. No bundler, no restart."""
    external = re.findall(r'<script[^>]+src=', page) + re.findall(r'<link[^>]+stylesheet', page)
    assert not external, f"the reference page must have no external assets: {external}"
    assert '<script type="module">' in page


def test_it_is_mobile_usable_even_though_it_is_unstyled(page):
    """WEBCH-25: unstyled is allowed; unusable is not."""
    assert 'name="viewport"' in page and "width=device-width" in page
    assert "min-height:44px" in page, "tap targets must be real"
    assert "font-size:16px" in page, "iOS zooms an input below 16px, which breaks one-thumb use"
    assert "overflow-wrap:anywhere" in page, "nothing may scroll sideways"
    assert "position:fixed" in page, "the composer must be reachable without scrolling"


def test_the_page_pays_the_safe_area_inset_at_both_ends(page):
    """Owner bug, from the live install: the top of the app clipped under the Dynamic Island.

    `viewport-fit=cover` plus a translucent status bar hands the page the WHOLE screen, including
    the strips with hardware in them, so the page has to inset itself — the island at the top, the
    home indicator at the bottom. The two metas and the two insets only work as a set: translucent
    without the top inset is the clipped header, and an opaque bar whose colour does not match the
    ground is a grey stripe across a dark app.

    The colours are asserted as a RELATIONSHIP rather than a literal, so re-painting the palette
    cannot leave the status bar or the launch screen behind: whatever `--bg` is, the `theme-color`
    meta and the manifest must both already be it."""
    assert "viewport-fit=cover" in page
    assert 'content="black-translucent"' in page
    assert "env(safe-area-inset-top)" in page, "the header clips under the Dynamic Island"
    assert "env(safe-area-inset-bottom)" in page, "the composer sits under the home indicator"

    ground = re.search(r"--bg:(#[0-9A-Fa-f]{6})", page).group(1)
    assert f'name="theme-color" content="{ground}"' in page, "the status bar must be the ground"
    # The manifest's two colours are what iOS paints BEFORE any of this page runs.
    assert MANIFEST["theme_color"] == ground, "the installed app's chrome is not the page's ground"
    assert MANIFEST["background_color"] == ground, "a cold launch flashes a different colour"


def test_the_page_treats_a_subagents_turn_boundary_as_a_child_event(page):
    """45% of real sessions delegate, and a subagent publishes its OWN TurnStarted/TurnCompleted
    (stamped with the parent's session id). Treating a child's completion as the turn's end
    clears the running state — the stop button, the streaming bubble — while the root is still
    generating. The channel has the same guard; the page needs its own."""
    for case in ('case "TurnStarted"', 'case "TurnCompleted"'):
        block = page.split(case)[1].split("break;")[0]
        assert "!child" in block, f"{case} does not distinguish a subagent's turn from yours"


def test_a_stuck_build_can_be_abandoned_from_the_page(page):
    """WEBCH-43's second half. The server has had `POST /api/bringup/abort` since the surface
    landed; the page did not call it, so `docs/mobile.md`'s "offers a way out" was an overclaim.
    Cancelling a TURN is a different state machine and does not apply to a build."""
    assert "/api/bringup/abort" in page
    assert "give up on this build" in page


def test_the_page_reaches_every_read_endpoint_it_can_use(page):
    """WEBCH-18: every wire feature demonstrable from this page alone.

    `/api/tool-results/{eviction_id}` is the documented exception and is NOT here: the
    ContentStore is keyed by an eviction id that no `Observation` carries, so a transcript has no
    id to link. That is a limit of the event schema, not of the page, and faking a link would be
    worse than leaving it out.
    """
    for endpoint in ("/api/stream", "/api/health", "/api/protocol", "/api/tools",
                     "/api/grants", "/api/permissions", "/api/auth/enroll", "/api/sessions"):
        assert endpoint in page, f"the page never calls {endpoint}"
    for verb in ("/message", "/cancel", "/command", "/answer", "/mode"):
        assert verb in page, f"the page never exercises {verb}"
    # The parked queue's two verbs are built from one template, so look for the shape.
    assert "/api/pending/${p.id}/${verb}" in page
    assert '["approve", "deny"]' in page


def test_a_repeated_tool_call_id_cannot_orphan_a_row(page):
    """The client's own belt against a duplicate the server should never send.

    The cost of being wrong is silent and permanent: a second row for the same call overwrites
    the map entry, and the Observation then reaches only the second, leaving the first at
    "waiting…" for the rest of the session.
    """
    assert "if (S.calls.has(d.tool_call_id)) return;" in page


# --------------------------------------------------------------------------------------------
# Executed-page tests. Everything above matches STRINGS; these RUN the shipped reducer against a
# DOM the size of what the page actually touches. The bug that motivated them (WEBCH-37) was
# invisible to string matching: the page SAYS "the partial text above stays" in one branch and
# deletes it in another, and only driving the real frame order shows which one wins.
DOM_SHIM = """
const mk = (tag) => ({
  tagName: tag, className: "", style: {}, dataset: {}, children: [], parent: null, _text: "",
  // as in a real DOM, setting textContent replaces the children (the gallery reopen relies on it)
  get textContent() { return this._text; },
  set textContent(v) { this._text = v; this.children = []; },
  disabled: false, open: false, onclick: null,
  appendChild(n) { n.parent = this; this.children.push(n); return n; },
  replaceChildren(...ns) { this.children = []; ns.forEach((n) => this.appendChild(n)); },
  replaceWith(n) {
    const p = this.parent;
    if (p) { p.children.splice(p.children.indexOf(this), 1, n); n.parent = p; }
    this.parent = null;
  },
  remove() {
    const p = this.parent;
    if (p) p.children.splice(p.children.indexOf(this), 1);
    this.parent = null;
  },
  classList: { add() {}, remove() {}, contains: () => false },
  contains(n) { return n === this || this.children.some((c) => c.contains(n)); },
  querySelector(sel) {   // the page looks up a drawn artifact by `data-art`, and nothing else
    const id = /^\\[data-art="(.*)"\\]$/.exec(sel)[1];
    for (const c of this.children) {
      const hit = c.dataset.art === id ? c : c.querySelector(sel);
      if (hit) return hit;
    }
    return null;
  },
  close() { this.open = false; }, showModal() { this.open = true; }, focus() {},
});
const byId = new Map();
globalThis.document = {
  createElement: mk,
  getElementById: (id) => { if (!byId.has(id)) byId.set(id, mk("div")); return byId.get(id); },
  body: { offsetHeight: 0, scrollHeight: 0 },
  addEventListener() {},
};
const store = new Map(), tab = new Map();
globalThis.window = {
  localStorage: {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  },
  sessionStorage: { getItem: (k) => (tab.has(k) ? tab.get(k) : null), setItem: (k, v) => tab.set(k, String(v)) },
  innerHeight: 0, scrollY: 0, scrollTo() {}, isSecureContext: true, addEventListener() {},
};
globalThis.location = { hash: "", search: "", pathname: "/" };
globalThis.history = { replaceState() {} };
// The page checks `"serviceWorker" in navigator` at module top level (push/A2 setup), so the
// shim needs a `navigator` even though none of these tests exercise push — without it the
// module throws before the reducer under test ever runs. No serviceWorker/clipboard keys, so
// those checks read as "unsupported" (false), matching a plain non-PWA browser tab.
// defineProperty, not `globalThis.navigator = {}`: Node >=21 already exposes a real, getter-only
// `navigator` global, and a plain assignment throws "Cannot set property navigator ... which has
// only a getter" on any such Node (this shim is exercised on whatever `node` the box/CI has).
// Node defines it configurable specifically so it CAN be overridden, so redefining it is safe.
Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true, writable: true });
globalThis.rows = () => {
  const text = (n) => (n.textContent || "") + n.children.map(text).join("");
  return document.getElementById("log").children.map((r) => ({ cls: r.className, text: text(r) }));
};
globalThis.report = () => console.log(JSON.stringify(rows()));
"""

BOOT = "\n(async () => {"


def _drive(page: str, script: str, tmp_path) -> list[dict]:
    """Run the page's reducer under `DOM_SHIM`, feed it `script`, return the rendered rows.

    The boot block is sliced off — it opens an EventSource and talks to an API, neither of which
    exists here. What is under test is everything above it: the reducer, and it runs VERBATIM, so
    a change to the shipped page changes what these assert against.
    """
    import subprocess

    module = re.search(r'<script type="module">(.*?)</script>', page, re.S)
    assert module, "the reference page is one inline module; that shape changed"
    body, sep, _boot = module.group(1).partition(BOOT)
    assert sep, "the page's boot block moved; this harness slices it off by that marker"

    path = tmp_path / "driven.mjs"
    # The Hello snippets say `protocol_version: PROTOCOL_VERSION`: bound here from the Python
    # constant, so a version bump moves every driven Hello with it (no literal to forget).
    shim = f"const PROTOCOL_VERSION = {PROTOCOL_VERSION};\n" + DOM_SHIM
    path.write_text(shim + body + script, encoding="utf-8")
    result = subprocess.run(["node", str(path)], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, f"the page threw:\n{result.stderr}"
    return json.loads(result.stdout)


HELLO = """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
onEvent("TurnStarted", {seq: 1, task_summary: "a question"});
onFrame("TokenDelta", {stream_id: "x", text: "half an ", phase: "writing"});
onFrame("TokenDelta", {stream_id: "x", text: "answer"});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_cancelling_a_turn_keeps_the_text_the_model_already_wrote(page, tmp_path):
    """WEBCH-37. The row the user is watching is the ONLY copy of a cancelled turn's output.

    A cancelled turn publishes no `TurnCompleted`, so the loop persists no `llm_response` Action
    for it and the replay log has nothing either: deleting the bubble deletes the text for good.
    The page even says so in the very next row it draws — "the partial text above stays" — and
    that line was, until this test, false.
    """
    rendered = _drive(page, HELLO + """
onFrame("StreamClosed", {stream_id: "x", superseded_by_seq: null});
onFrame("TurnCancelled", {session_id: "s"});
report();
""", tmp_path)
    joined = " ".join(r["text"] for r in rendered)
    assert "half an answer" in joined, "the cancelled turn's text was deleted from the page"
    assert "turn cancelled" in joined
    assert "streaming…" not in joined, "a stopped stream still claims to be streaming"


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_turn_that_fails_mid_stream_keeps_its_text_too(page, tmp_path):
    """The same hand, dealt by the other path: `TurnFailed` closes the stream with no successor.

    Here the partial text is diagnostic — it is what the model had produced when the provider
    died, and the error row alone does not say it.
    """
    rendered = _drive(page, HELLO + """
onFrame("StreamClosed", {stream_id: "x", superseded_by_seq: null});
onEvent("TurnFailed", {seq: 2, reason: "provider_error", detail: "connection reset"});
report();
""", tmp_path)
    joined = " ".join(r["text"] for r in rendered)
    assert "half an answer" in joined, "the failed turn's partial text was deleted from the page"
    assert "turn failed — provider_error" in joined
    assert "streaming…" not in joined


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_healthy_turn_still_replaces_the_draft_exactly_once(page, tmp_path):
    """The other half of the fix, and the one with teeth: keeping the bubble MUST NOT become
    keeping it when an authoritative Action supersedes it. That prints the answer twice, which
    §4.2.1 calls the single most likely way a client ships broken.
    """
    rendered = _drive(page, HELLO + """
onFrame("StreamClosed", {stream_id: "x", superseded_by_seq: 7});
onEvent("Action", {seq: 7, action_type: "llm_response", has_tool_calls: false,
                   content: "half an answer, finished"});
onEvent("TaskComplete", {seq: 8, summary: "half an answer, finished", success: true,
                         duration_seconds: 1.0});
report();
""", tmp_path)
    joined = " ".join(r["text"] for r in rendered)
    # The draft is a PREFIX of the final answer, so one occurrence means the draft went and the
    # answer came; two means the same text is on the page twice.
    assert joined.count("half an answer") == 1, "the superseded draft was left on the page"
    assert [r for r in rendered if r["cls"].startswith("row answer")], "the answer never rendered"
    assert "streaming…" not in joined


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_running_turn_pulses_a_working_row_and_its_end_removes_it(page, tmp_path):
    """'No thinking or dots or anything after I send' (owner): while a turn runs and nothing
    streams, exactly one pulsing working row pins the transcript tail; the turn's end takes
    it down."""
    running = _drive(page, """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: true,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
report();
""", tmp_path)
    assert sum(1 for r in running if "working" in r["cls"]) == 1, running
    ended = _drive(page, """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: true,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
onFrame("TurnCancelled", {session_id: "s"});
report();
""", tmp_path)
    assert not any("working" in r["cls"] for r in ended), ended


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_answers_render_the_markdown_subset_without_leaking_markup(page, tmp_path):
    """The phone is a reading surface: headings, tables and bold render as STRUCTURE — built
    with createElement/textContent only, never parsed as HTML — and the marker characters
    (##, **, |---|) must not survive into the rendered text."""
    rendered = _drive(page, """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
onEvent("TaskComplete", {seq: 2, success: true, duration_seconds: 1.0, summary:
  "## Indexes\\n| Index | Move |\\n|---|---|\\n| S&P 500 | -0.48% |\\n- **Rate worries** hit tech\\n<script>x</script>"});
report();
""", tmp_path)
    answer = [r for r in rendered if r["cls"].startswith("row answer")][0]["text"]
    for kept in ("Indexes", "S&P 500", "-0.48%", "Rate worries", "hit tech"):
        assert kept in answer, f"{kept!r} was lost in rendering"
    for marker in ("##", "**", "|---"):
        assert marker not in answer, f"markdown marker {marker!r} leaked into the rendered text"
    # Rule 3 survives the renderer: the tag arrives as eight characters of text, not an element.
    assert "<script>x</script>" in answer


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_safe_group_calls_consolidate_into_one_counter_row_by_default(page, tmp_path):
    """The terminal's condensed view, carried over (owner, 2026-09-14): consecutive safe-group
    calls are ONE counter row (`read · grep  2/2`), a side-effecting call stays its own row,
    and an error both counts on the counter and opens the per-call truth."""
    rendered = _drive(page, """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: true,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
S.tools = {read: {group: "fs.read"}, grep: {group: "fs.read"}, bash_exec: {group: "execute"}};
S.collapsible = ["fs.read", "mobile", "memory"];
onEvent("Action", {seq: 2, action_type: "tool_call", tool_name: "read",
                   tool_call_id: "c1", tool_params: {path: "a.py"}});
onEvent("Action", {seq: 3, action_type: "tool_call", tool_name: "grep",
                   tool_call_id: "c2", tool_params: {pattern: "x"}});
onEvent("Observation", {seq: 4, tool_call_id: "c1", output: "one"});
onEvent("Observation", {seq: 5, tool_call_id: "c2", error: "denied"});
onEvent("Action", {seq: 6, action_type: "tool_call", tool_name: "bash_exec",
                   tool_call_id: "c3", tool_params: {command: "ls"}});
report();
""", tmp_path)
    tool_rows = [r for r in rendered if "tool" in r["cls"]]
    assert len(tool_rows) == 2, f"expected one counter + one itemized row, got {tool_rows}"
    counter = tool_rows[0]["text"]
    assert "read · grep" in counter and "2/2" in counter, counter
    assert "✗1" in counter, "the error never reached the counter"
    assert "a.py" in counter, "the per-call truth is not one tap away"
    assert "bash_exec" in tool_rows[1]["text"], "the side-effecting call lost its own row"


# --- v4: an image artifact renders from the generic route, and nothing else does ---------------

GOOD_ARTIFACT = {"plugin": "image", "kind": "image", "id": "art-20260930-120000-abcdef",
                 "mime": "image/png"}

# rows() reports class+text only; the picture is an <img> nested in the tool row, so walk the log.
FIND_IMAGES = """
const found = [];
const walk = (n) => { if (n.className === "genimg") found.push(n); n.children.forEach(walk); };
walk(document.getElementById("log"));
console.log(JSON.stringify(found.map((e) => ({cls: e.className, src: e.src, loading: e.loading}))));
"""


def _observe(page, tmp_path, **fields) -> list[dict]:
    obs = {"seq": 1, "tool_call_id": "t", "tool_name": "generate_image", "output": "Image saved",
           **fields}
    return _drive(page, HELLO + f"onEvent(\"Observation\", {json.dumps(obs)});" + FIND_IMAGES,
                  tmp_path)


def test_an_image_artifact_renders_from_the_generic_artifact_route(page, tmp_path):
    assert _observe(page, tmp_path, artifact=GOOD_ARTIFACT) == [
        {"cls": "genimg", "src": "/api/artifacts/image/art-20260930-120000-abcdef",
         "loading": "lazy"}]


@pytest.mark.parametrize("fields", [
    {"artifact": {**GOOD_ARTIFACT, "id": "art-2026-bad"}},
    {"artifact": {**GOOD_ARTIFACT, "plugin": "../x"}},
    {"artifact": {**GOOD_ARTIFACT, "plugin": "Image"}},
    {"artifact": {**GOOD_ARTIFACT, "mime": "text/html"}},
    {"output": "see /api/artifacts/image/art-20260930-120000-abcdef"},
    {"artifact": "art-20260930-120000-abcdef"},
], ids=["bad-id", "traversal-plugin", "uppercase-plugin", "html-mime", "path-in-output-text",
        "string-artifact"])
def test_a_malformed_or_untyped_artifact_renders_no_image(page, tmp_path, fields):
    assert _observe(page, tmp_path, **fields) == []


def test_the_page_mirrors_the_core_artifact_regexes(page):
    """The page re-checks the artifact against JS copies of core's two rules; drift fails here."""
    from localharness.core.events import ARTIFACT_ID_RE
    from localharness.plugins.api import PLUGIN_NAME_RE

    assert "/^" + ARTIFACT_ID_RE.pattern.replace("\\d", "[0-9]") + "$/" in page
    assert "/^" + PLUGIN_NAME_RE.pattern + "$/" in page


# --- v16: the digest on the address, one drawing per tag, a failure said, and replay ----------

ART = GOOD_ARTIFACT["id"]
URL = "/api/artifacts/image/" + ART
UNLOADED = f"artifact {ART} could not be delivered: it did not load"
HELPERS = {**GOOD_ARTIFACT, "id": "art-20260930-120001-abcdef", "digest": "b" * 64}
ROOTS = {**GOOD_ARTIFACT, "digest": "a" * 64}
NODE = pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")

# Every picture and failure sentence in one view, in order, and the view's top rows.
SHOWN = """
const shown = (id) => {
  const found = [];
  const walk = (n) => {
    if (n.dataset.art) found.push(n.tagName === "img" ? n.src : n.textContent);
    n.children.forEach(walk);
  };
  walk($(id));
  return found;
};
const rowsOf = (id) => $(id).children.map((r) => r.className);
"""


def _result(seq: int, **fields) -> str:
    obs = {"seq": seq, "tool_call_id": f"c{seq}", "tool_name": "generate_image", "output": "made",
           **fields}
    return f"onEvent(\"Observation\", {json.dumps(obs)});"


@NODE
@pytest.mark.parametrize("digest, query", [("a" * 64, "?digest=" + "a" * 64),
                                           ("ab&c=d", "?digest=ab%26c%3Dd"), (None, "")],
                         ids=["digest", "encoded", "none"])
def test_a_pictures_address_carries_the_tags_digest(page, tmp_path, digest, query):
    assert _observe(page, tmp_path, artifact={**GOOD_ARTIFACT, "digest": digest}) == [
        {"cls": "genimg", "src": URL + query, "loading": "lazy"}]


@NODE
def test_a_chat_picture_that_does_not_load_says_so_and_is_not_tried_again(page, tmp_path):
    got = _drive(page, HELLO + _result(2, artifact=ROOTS) + SHOWN + """
const find = (n) => n.className === "genimg" ? n : n.children.map(find).find(Boolean);
find(log).onerror();
const after = shown("log");
""" + _result(3, artifact=ROOTS) + """
console.log(JSON.stringify({after, later: shown("log")}));
""", tmp_path)
    assert got == {"after": [UNLOADED], "later": [UNLOADED]}


@NODE
def test_a_helpers_picture_is_drawn_once_live(page, tmp_path):
    """The helper's own result draws it; the delegation result carries the same tag."""
    handed = _result(3, tool_name="agent", delegation_artifacts=[HELPERS])
    both = _drive(page, HELLO + _result(2, artifact=HELPERS, parent_id="child-1") + handed
                  + SHOWN + 'console.log(JSON.stringify(shown("log")));', tmp_path)
    alone = _drive(page, HELLO + handed + SHOWN + 'console.log(JSON.stringify(shown("log")));', tmp_path)
    src = f"/api/artifacts/image/{HELPERS['id']}?digest={'b' * 64}"
    assert both == alone == [src]


def _session_log(tmp_path, *events) -> list[str]:
    """The session file `/api/sessions/{id}/events` serves, written by the real bus."""
    async def write() -> None:
        bus = EventBus(persist_path=tmp_path / "events.jsonl")
        for event in events:
            await bus.publish(event)

    asyncio.run(write())
    return (tmp_path / "sessions" / "s.jsonl").read_text(encoding="utf-8").splitlines()


def _logged(call: str, tool: str = "generate_image", **fields) -> Observation:
    return Observation(agent_id="orchestrator", session_id="s", observation_type="tool_result",
                       tool_call_id=call, tool_name=tool, output="made", **fields)


@NODE
def test_a_reloaded_finished_turn_draws_each_artifact_once_in_the_log_and_in_history(page, tmp_path):
    mine, helpers = ArtifactRef(**ROOTS), ArtifactRef(**HELPERS)
    text = ArtifactRef(plugin="core", kind="file", id="art-20260930-120002-abcdef", mime="text/csv",
                       digest="c" * 64)
    lines = _session_log(
        tmp_path,
        UserMessage(agent_id="orchestrator", session_id="s", content="draw", channel="mobile"),
        _logged("c1", artifact=mine),
        _logged("c2", artifact=helpers, parent_id="child-1"),
        _logged("c3", "agent", delegation_artifacts=(helpers, mine)),
        _logged("c4", "read"),                        # no tag: delegation_artifacts is []
        _logged("c5", "export", artifact=text),
        TaskComplete(agent_id="orchestrator", session_id="s", success=True, summary="done",
                     duration_seconds=1.0, iterations=1),
    )
    assert any('"delegation_artifacts":[]' in line for line in lines), lines
    got = _drive(page, SHOWN + f"""
const lines = {json.dumps(lines)};
renderSpine(lines, log);
renderSpine(lines, $("hist"));
console.log(JSON.stringify({{live: shown("log"), liveRows: rowsOf("log"),
                            hist: shown("hist"), histRows: rowsOf("hist")}}));
""", tmp_path)
    pictures = [f"{URL}?digest={'a' * 64}", f"/api/artifacts/image/{HELPERS['id']}?digest={'b' * 64}"]
    # the root's result draws its own, and the delegation result only what is not drawn yet
    drawn = pictures + [f"download {text.id} (text/csv)"]
    rows = ["row user", "row tool", "row tool", "row tool", "row answer"]
    assert got == {"live": drawn, "liveRows": rows, "hist": drawn, "histRows": rows}


TEXT = {"plugin": "core", "kind": "file", "id": ART, "mime": "text/csv", "digest": "c" * 64}

# Every link and picture in the log, and what the page asked the server for while drawing them.
SPY = """
globalThis.asked = [];
globalThis.fetch = (path) => { globalThis.asked.push(path); return new Promise(() => {}); };
"""
DRAWN = """
const found = [];
const walk = (n) => {
  if (n.tagName === "a" || n.tagName === "img") {
    found.push([n.tagName, n.textContent, n.href || n.src, n.target, n.rel, "download" in n]);
  }
  n.children.forEach(walk);
};
walk($("log"));
console.log(JSON.stringify({found, asked: globalThis.asked || []}));
"""


@NODE
@pytest.mark.parametrize("digest, query", [("c" * 64, "c" * 64), ("ab&c=d", "ab%26c%3Dd")],
                         ids=["digest", "encoded"])
def test_a_text_kind_is_one_download_link_and_nothing_is_asked_for(page, tmp_path, digest, query):
    got = _drive(page, HELLO + SPY + _result(2, artifact={**TEXT, "digest": digest}) + DRAWN, tmp_path)
    assert got == {"found": [["a", f"download {ART} (text/csv)",
                              f"/api/artifacts/core/{ART}?digest={query}", "_blank", "noopener", False]],
                   "asked": []}


@NODE
@pytest.mark.parametrize("change", [
    {"digest": None}, {"digest": ""}, {"plugin": "../x"}, {"plugin": "Core"}, {"id": "art-2026-bad"},
    {"mime": None},
], ids=["no-digest", "empty-digest", "traversal-plugin", "uppercase-plugin", "bad-id", "no-mime"])
def test_no_link_to_what_the_route_would_refuse_or_a_tag_of_the_wrong_shape(page, tmp_path, change):
    got = _drive(page, HELLO + _result(2, artifact={**TEXT, **change}) + DRAWN, tmp_path)
    assert got["found"] == []


@NODE
def test_a_helpers_text_file_is_linked_once_live(page, tmp_path):
    got = _drive(page, HELLO + _result(2, artifact=TEXT, parent_id="child-1")
                 + _result(3, tool_name="agent", delegation_artifacts=[TEXT]) + DRAWN, tmp_path)
    assert [f[1] for f in got["found"]] == [f"download {ART} (text/csv)"]


# --- v5: screens gate the drawer buttons; the Pictures gallery (46-07) -------------------------
# Every phone claim here is node-harness proof only: candidate, unverified on device.

BUTTONS = '\nconst btns = () => ({mem: $("memBtn").hidden, pic: $("picBtn").hidden});\n'


def _js(page, tmp_path, script):
    return _drive(page, BUTTONS + script, tmp_path)


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_screens_hide_and_show_the_drawer_buttons(page, tmp_path):
    got = _js(page, tmp_path, """
const out = [];
applyScreens({memory: false, pictures: false}); out.push(btns());
applyScreens({memory: true, pictures: true}); out.push(btns());
applyScreens(undefined); out.push(btns());   // a v4 server: no screens at all
console.log(JSON.stringify(out));
""")
    assert got == [{"mem": True, "pic": True}, {"mem": False, "pic": False},
                   {"mem": True, "pic": True}]
    # hidden in the markup too, so a memory-off session never flashes the buttons
    assert 'id="memBtn" hidden' in page and 'id="picBtn" hidden' in page


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_ready_rereads_screens(page, tmp_path):
    """A cold first load can read /api/protocol before the slot is seated; bring-up `ready`
    re-reads it so the buttons do not stay stale."""
    got = _js(page, tmp_path, """
globalThis.fetch = async (path) => ({json: async () =>
  path === "/api/protocol" ? {screens: {memory: true, pictures: true}} : {}});
applyScreens({memory: false, pictures: false});
const before = btns();
onFrame("BringUpStage", {stage: "ready"});   // an SSE-only frame: onFrame, not onEvent
await new Promise((r) => setTimeout(r, 0));
console.log(JSON.stringify([before, btns()]));
""")
    assert got == [{"mem": True, "pic": True}, {"mem": False, "pic": False}]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_opening_the_drawer_rereads_screens(page, tmp_path):
    """The memory/pictures answer can change mid-session (a plugin enabled, a slot seated): the ☰
    tap re-reads /api/protocol so the drawer never shows a stale pair of buttons."""
    got = _js(page, tmp_path, """
globalThis.fetch = async (path) => ({json: async () =>
  path === "/api/protocol" ? {screens: {memory: true, pictures: true}} : {sessions: []}});
applyScreens({memory: false, pictures: false});
const before = btns();
$("sessq").value = "";
$("menuBtn").onclick();
await new Promise((r) => setTimeout(r, 0));
console.log(JSON.stringify([before, btns()]));
""")
    assert got == [{"mem": True, "pic": True}, {"mem": False, "pic": False}]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_the_incognito_switch_shows_posts_and_applies_screens(page, tmp_path):
    """The drawer switch: hidden only when screens.incognito is absent (an older server), labelled
    from it, with its scope hint under it; a tap posts the flip and applies the screens it gets back
    — no second /api/protocol read."""
    got = _js(page, tmp_path, """
const sw = () => [$("incognitoBtn").hidden, $("incognitoBtn").textContent, $("incognitoHint").hidden];
const out = [];
applyScreens({memory: false, pictures: false}); out.push(sw());   // a server without the key
applyScreens({memory: false, pictures: false, incognito: true}); out.push(sw());
applyScreens({memory: false, pictures: true, incognito: false}); out.push(sw(), btns());
const asked = [];
globalThis.fetch = async (path, opts) => { asked.push([path, opts && opts.body]); return {json: async () =>
  path === "/api/incognito"
    ? {on: true, screens: {memory: false, pictures: false, incognito: true}} : {}}; };
await $("incognitoBtn").onclick();
out.push(sw(), btns(), asked, $("incognitoHint").textContent);
console.log(JSON.stringify(out));
""")
    assert got == [[True, got[0][1], True],
                   [False, "Incognito: on", False],
                   [False, "Incognito: off", False], {"mem": True, "pic": False},
                   [False, "Incognito: on", False], {"mem": True, "pic": True},
                   [["/api/incognito", '{"on":true}']],
                   "Pictures aren't kept on this phone. Memory and files on the box still are."]
    assert 'id="incognitoBtn" hidden' in page and "innerHTML" not in page.split('id="incognitoHint"')[1][:400]


GALLERY_FETCH = """
const A = (n) => ({plugin: "image", id: "art-20260930-1425" + String(n).padStart(2, "0") + "-abcdef",
                   mime: "image/png", bytes: 1});
const asked = [];
globalThis.fetch = async (path) => { asked.push(path); return {json: async () =>
  path === "/api/artifacts" ? {items: [A(3), A(2)], truncated: true}
  : path === "/api/artifacts?before=" + A(2).id ? {items: [A(1)], truncated: false} : {}}; };
const imgs = () => $("picgrid").children.map((e) => ({tag: e.tagName, src: e.src, loading: e.loading}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_the_gallery_renders_newest_first_and_pages(page, tmp_path):
    got = _js(page, tmp_path, GALLERY_FETCH + """
await loadPictures(false);
const first = {imgs: imgs(), more: $("picmore").hidden};
await loadPictures(true);
console.log(JSON.stringify({first, second: {imgs: imgs(), more: $("picmore").hidden}, asked}));
""")
    url = "/api/artifacts/image/art-20260930-1425{:02d}-abcdef"
    tile = lambda n: {"tag": "img", "src": url.format(n), "loading": "lazy"}  # noqa: E731
    assert got["first"] == {"imgs": [tile(3), tile(2)], "more": False}
    assert got["second"] == {"imgs": [tile(3), tile(2), tile(1)], "more": True}
    assert got["asked"] == ["/api/artifacts", "/api/artifacts?before=art-20260930-142502-abcdef"]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_gallery_picture_that_does_not_load_says_so_in_its_place(page, tmp_path):
    got = _js(page, tmp_path, GALLERY_FETCH + """
await loadPictures(false);
$("picgrid").children[0].onerror();
console.log(JSON.stringify($("picgrid").children.map((e) => [e.tagName, e.textContent, e.src || ""])));
""")
    assert got == [
        ["div", "artifact art-20260930-142503-abcdef could not be delivered: it did not load", ""],
        ["img", "", "/api/artifacts/image/art-20260930-142502-abcdef"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_an_empty_gallery_says_there_is_nothing_to_show(page, tmp_path):
    got = _js(page, tmp_path, """
globalThis.fetch = async () => ({json: async () => ({items: [], truncated: false})});
await loadPictures(false);
console.log(JSON.stringify($("picnote").textContent));
""")
    assert got == "no pictures to show"


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_second_show_older_tap_while_one_is_loading_adds_nothing(page, tmp_path):
    """Two taps before the first page lands both read the same `before`: the older page must be
    appended once, not twice (46-08's composed probe found the duplicate)."""
    got = _js(page, tmp_path, GALLERY_FETCH + """
await loadPictures(false);
await Promise.all([loadPictures(true), loadPictures(true)]);
console.log(JSON.stringify({imgs: imgs().map((i) => i.src), asked}));
""")
    assert got["imgs"] == [f"/api/artifacts/image/art-20260930-1425{n:02d}-abcdef" for n in (3, 2, 1)]
    assert got["asked"] == ["/api/artifacts", "/api/artifacts?before=art-20260930-142502-abcdef"]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_the_viewer_caption_is_only_the_time(page, tmp_path):
    got = _js(page, tmp_path, """
openViewer({plugin: "image", id: "art-20260930-142501-abcdef", mime: "image/png", bytes: 1});
console.log(JSON.stringify({src: $("picfull").src, caption: $("pictime").textContent}));
""")
    assert got == {"src": "/api/artifacts/image/art-20260930-142501-abcdef",
                   "caption": "2026-09-30 14:25:01 UTC"}
    dialogs = re.findall(r'<dialog id="(?:pics|picview)">.*?</dialog>', page, re.S)
    assert len(dialogs) == 2
    assert not re.search(r"copy|share|download", "".join(dialogs), re.I), "no harness copy/share"
    assert "grid-template-columns: repeat(3, 1fr)" in page and "object-fit: cover" in page
    assert '"/api/artifacts"' in page  # the listing route, beside the per-file one


def test_inline_pictures_still_have_no_tap_action(page):
    """45's privacy ruling: the inline chat picture opens nothing (only gallery tiles do)."""
    inline = page.split('const img = el("img", "genimg");')[1].split("row.appendChild(img);")[0]
    assert "onclick" not in inline and "addEventListener" not in inline


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_stale_show_older_page_never_lands_in_a_reopened_grid(page, tmp_path):
    """Close the gallery mid "show older" and reopen it: the superseded older page must not be
    appended after the fresh page 1, nor move the cursor."""
    got = _js(page, tmp_path, GALLERY_FETCH + """
const waiting = [];
globalThis.fetch = (path) => new Promise((res) => waiting.push({path, res}));
const answer = (i, body) => waiting[i].res({json: async () => body});
const tick = () => new Promise((r) => setTimeout(r, 0));
const opened = loadPictures(false); await tick(); answer(0, {items: [A(3), A(2)], truncated: true});
await opened;
const older = loadPictures(true); await tick();      // "show older" in flight...
const reopened = loadPictures(false); await tick();  // ...when the gallery is reopened
answer(1, {items: [A(1)], truncated: false}); await older;           // the stale page lands first
answer(2, {items: [A(3), A(2)], truncated: true}); await reopened;
console.log(JSON.stringify({imgs: imgs().map((i) => i.src), before: P.before,
                            more: $("picmore").hidden, asked: waiting.map((w) => w.path)}));
""")
    assert got["imgs"] == [f"/api/artifacts/image/art-20260930-1425{n:02d}-abcdef" for n in (3, 2)]
    assert got["before"] == "art-20260930-142502-abcdef" and got["more"] is False
    assert got["asked"] == ["/api/artifacts", "/api/artifacts?before=art-20260930-142502-abcdef",
                            "/api/artifacts"]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_asleep_keeps_the_transcript_and_changes_only_the_ribbon(page, tmp_path):
    """0.16.2: a slept session is not an ended one. The stage removes the build row, puts on the
    ribbon the words health's `asleep` puts there, draws no red row, and the next bring-up row
    replaces it as usual."""
    got = _js(page, tmp_path, """
globalThis.fetch = async () => ({json: async () => ({})});
const out = {};
onFrame("BringUpStage", {stage: "starting the session", abortable: true, elapsed: 0});
out.building = [$("state").textContent, rows().length];
onFrame("BringUpStage", {stage: "asleep", detail: "wakes on your next message", abortable: false});
out.asleep = [$("state").textContent, rows(), S.bring === null];
paint("asleep");
out.viaHealth = $("state").textContent;
onFrame("BringUpStage", {stage: "starting the session", detail: "waking the chat you left", abortable: true});
out.waking = [$("state").textContent, rows().map((r) => [r.cls, r.text])];
console.log(JSON.stringify(out));
""")
    assert got["building"] == ["starting: starting the session", 1]
    assert got["asleep"] == ["asleep — wakes on your next message", [], True]
    assert got["viaHealth"] == "asleep — wakes on your next message"
    assert got["waking"][0] == "starting: starting the session"
    ((cls, text),) = got["waking"][1]
    assert cls == "row sys" and "waking the chat you left" in text


def test_the_live_stream_listens_for_model_switched_and_knows_activity(page):
    connect = page[page.index("function connect"):]
    known = re.search(r"const known = new Set\(\[(.*?)\]\)", connect, re.S).group(1)
    bus = re.search(r"for \(const n of \[(.*?)\]\) es\.addEventListener", connect, re.S).group(1)
    assert '"Activity"' in known
    assert '"ModelSwitched"' in bus


def test_the_health_model_sets_the_pill_on_boot(page):
    assert 'if (health.model) $("model").textContent = health.model;' in page


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_hello_model_sets_the_pill_and_null_leaves_it(page, tmp_path):
    out = _drive(page, """
const hello = (model) => onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false,
  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready", model});
$("model").textContent = "settings";
hello("qwen3-27b");
const named = $("model").textContent;
$("model").textContent = "settings";
hello(null);
console.log(JSON.stringify({named, unnamed: $("model").textContent}));
""", tmp_path)
    assert out == {"named": "qwen3-27b", "unnamed": "settings"}


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_health_model_sets_the_pill_on_a_recheck_and_null_leaves_it(page, tmp_path):
    out = _drive(page, """
let answer = {model_state: "ready", model: "m2"};
globalThis.fetch = async () => ({json: async () => answer});
await $("recheck").onclick();
const first = $("model").textContent;
answer = {model_state: "ready", model: null};
await $("recheck").onclick();
console.log(JSON.stringify({first, second: $("model").textContent}));
""", tmp_path)
    assert out == {"first": "m2", "second": "m2"}


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_model_switched_sets_the_pill_as_text(page, tmp_path):
    out = _drive(page, """
onEvent("ModelSwitched", {event_type: "ModelSwitched", session_id: "s", seq: 3,
                          model: "<b>qwen3-27b</b>", endpoint: "primary", kind: "hot"});
const pill = $("model");
console.log(JSON.stringify({text: pill.textContent, kids: pill.children.length}));
""", tmp_path)
    assert out == {"text": "<b>qwen3-27b</b>", "kids": 0}


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_ProviderLost_draws_a_system_row_live_even_when_child_stamped(page, tmp_path):
    """D-09 / D-44: the dropped-server line reaches the phone as a `row sys` with the base text
    (no "Esc": a phone has no such key), whoever published it. A fractional bound is rounded up on
    both sides (Math.ceil here, math.ceil in the channels): see the test below."""
    rendered = _drive(page, """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: true,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
onEvent("ProviderLost", {event_type: "ProviderLost", agent_id: "a", session_id: "s",
                         detail: "<img src=x onerror=alert(1)>", wait_seconds: 1800,
                         parent_id: "child-1"});
report();
""", tmp_path)
    lost = [r for r in rendered if "unreachable" in r["text"]]
    assert len(lost) == 1, rendered
    assert lost[0]["cls"].startswith("row sys")
    assert lost[0]["text"] == "model server unreachable \u2014 waiting up to 1800s"
    assert "Esc" not in lost[0]["text"]
    assert "onerror" not in lost[0]["text"], "the detail must never reach the page"


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_fractional_bound_reads_the_same_number_as_every_other_surface(page, tmp_path):
    """IN-11: the page rounds the bound up, as the Python channels do (they used round(), which is
    half-to-even, against the page's half-up Math.round): 2.5 reads 3 everywhere, 0.4 never "0s"."""
    from localharness.channels.base import provider_lost_line

    rendered = _drive(page, """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: true,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
onEvent("ProviderLost", {event_type: "ProviderLost", agent_id: "a", session_id: "s",
                         detail: "", wait_seconds: 2.5});
onEvent("ProviderLost", {event_type: "ProviderLost", agent_id: "a", session_id: "s",
                         detail: "", wait_seconds: 0.4});
report();
""", tmp_path)
    lost = [r["text"] for r in rendered if "unreachable" in r["text"]]
    assert lost == [provider_lost_line(2.5), provider_lost_line(0.4)], rendered
    assert lost == ["model server unreachable \u2014 waiting up to 3s",
                    "model server unreachable \u2014 waiting up to 1s"]

    replayed = _drive(page, """
const hist = document.getElementById("hist");
renderSpine([JSON.stringify({seq: 1, event_type: "ProviderLost", wait_seconds: 2.5, detail: "x"})], hist);
const text = (n) => (n.textContent || "") + n.children.map(text).join("");
console.log(JSON.stringify(hist.children.map((r) => ({ cls: r.className, text: text(r) }))));
""", tmp_path)
    assert [r["text"] for r in replayed if "unreachable" in r["text"]] == [provider_lost_line(2.5)]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_ProviderLost_is_drawn_in_history_for_root_and_child_lines(page, tmp_path):
    """D-44: renderSpine draws a ProviderLost row before its generic parent_id skip, so a
    child-stamped line is not lost from a finished turn's replay."""
    rendered = _drive(page, """
const hist = document.getElementById("hist");
renderSpine([
  JSON.stringify({seq: 1, event_type: "UserMessage", content: "go"}),
  JSON.stringify({seq: 2, event_type: "ProviderLost", wait_seconds: 30, detail: "x"}),
  JSON.stringify({seq: 3, event_type: "ProviderLost", wait_seconds: 30, detail: "x",
                  parent_id: "child-1"}),
  JSON.stringify({seq: 4, event_type: "Heartbeat", parent_id: "child-1"}),
  JSON.stringify({seq: 5, event_type: "TaskComplete", summary: "done", success: true,
                  duration_seconds: 1.0}),
], hist);
const text = (n) => (n.textContent || "") + n.children.map(text).join("");
console.log(JSON.stringify(hist.children.map((r) => ({ cls: r.className, text: text(r) }))));
""", tmp_path)
    lost = [r for r in rendered if "unreachable" in r["text"]]
    assert [r["text"] for r in lost] == ["model server unreachable \u2014 waiting up to 30s"] * 2, rendered
    assert all(r["cls"].startswith("row sys") for r in lost)
    assert any(r["cls"].startswith("row user") for r in rendered)
    assert any(r["cls"].startswith("row answer") for r in rendered)


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_an_InstructionsChanged_draws_its_text_as_a_system_row_live_even_when_child_stamped(page, tmp_path):
    """D-46 / T-11-09: the status line reaches the phone as a `row sys` whose text is exactly
    data.text; markup characters render as text, never as elements."""
    line = "<b>CLAUDE.md</b> changed, using it"
    rendered = _drive(page, """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: true,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
onEvent("InstructionsChanged", {event_type: "InstructionsChanged", agent_id: "a", session_id: "s",
                                path: "/r/CLAUDE.md", name: "CLAUDE.md", size: 5, state: "yes",
                                cause: "adopted", parent_id: "p",
                                text: "<b>CLAUDE.md</b> changed, using it"});
report();
""", tmp_path)
    rows = [r for r in rendered if "changed, using it" in r["text"]]
    assert len(rows) == 1, rendered
    assert rows[0]["cls"].startswith("row sys")
    assert rows[0]["text"] == line


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_NarrowingNotice_draws_its_text_as_a_system_row_live(page, tmp_path):
    """D-46: the dispatch-time narrowing note is the same row shape."""
    line = "ignoring x in y: only the global config may set it \u2014 '/g/config.yaml' would accept it"
    rendered = _drive(page, """
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: true,
                  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
onEvent("NarrowingNotice", {event_type: "NarrowingNotice", agent_id: "a", session_id: "s",
                            key: "x", file: "y", accept_file: "/g/config.yaml",
                            text: "ignoring x in y: only the global config may set it \u2014 '/g/config.yaml' would accept it"});
report();
""", tmp_path)
    rows = [r for r in rendered if "would accept it" in r["text"]]
    assert len(rows) == 1, rendered
    assert rows[0]["cls"].startswith("row sys")
    assert rows[0]["text"] == line


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_both_instruction_events_are_drawn_in_history_for_root_and_child_lines(page, tmp_path):
    """D-46 / D-76: renderSpine draws each row before its generic parent_id skip, so a
    child-stamped line is not lost from a finished turn's replay."""
    rendered = _drive(page, """
const hist = document.getElementById("hist");
renderSpine([
  JSON.stringify({seq: 1, event_type: "UserMessage", content: "go"}),
  JSON.stringify({seq: 2, event_type: "InstructionsChanged", text: "CLAUDE.md changed, using it"}),
  JSON.stringify({seq: 3, event_type: "NarrowingNotice", parent_id: "child-1",
                  text: "ignoring k in f: only the global config may set it"}),
  JSON.stringify({seq: 4, event_type: "Heartbeat", parent_id: "child-1"}),
  JSON.stringify({seq: 5, event_type: "TaskComplete", summary: "done", success: true,
                  duration_seconds: 1.0}),
], hist);
const text = (n) => (n.textContent || "") + n.children.map(text).join("");
console.log(JSON.stringify(hist.children.map((r) => ({ cls: r.className, text: text(r) }))));
""", tmp_path)
    sys_rows = [r for r in rendered if r["cls"].startswith("row sys")]
    assert [r["text"] for r in sys_rows] == [
        "CLAUDE.md changed, using it",
        "ignoring k in f: only the global config may set it",
    ], rendered
    assert any(r["cls"].startswith("row user") for r in rendered)
    assert any(r["cls"].startswith("row answer") for r in rendered)


# --- D-67: a stuck root turn is announced once, live and in history -------------------------

_DETAIL = "`probe` repeated a result it already had (step 7)"
_ESC = f'{{seq: 2, agent_id: "orchestrator", reason: "stuck_detected", detail: "{_DETAIL}"}}'
_STOPPED = f"stopped — {_DETAIL}"


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_stuck_root_turn_shows_one_notice_live_and_the_reply_summary_alone(page, tmp_path):
    rendered = _drive(page, HELLO + f"""
onEvent("Escalation", {_ESC});
onEvent("TurnFailed", {{seq: 3, reason: "stuck_detected", detail: "PARTIAL WORK"}});
onEvent("Escalation", {{seq: 4, agent_id: "orchestrator", reason: "no_progress", detail: "d"}});
report();
""", tmp_path)
    assert [r["text"] for r in rendered if r["cls"] == "row err"] == [_STOPPED, "escalated — no_progress: d"], rendered
    assert not any("stuck_detected" in r["text"] for r in rendered), rendered
    assert rendered[-2] == {"cls": "row sys", "text": "PARTIAL WORK"}, rendered
    assert not any("turn failed —" in r["text"] for r in rendered), rendered


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_stuck_root_turn_with_no_summary_adds_no_empty_row_live(page, tmp_path):
    base = _drive(page, HELLO + f"""
onEvent("Escalation", {_ESC});
report();
""", tmp_path)
    rendered = _drive(page, HELLO + f"""
onEvent("Escalation", {_ESC});
onEvent("TurnFailed", {{seq: 3, reason: "stuck_detected", detail: ""}});
report();
""", tmp_path)
    assert len([r for r in rendered if r["text"] == _STOPPED]) == 1, rendered
    assert not any(r["cls"] == "row sys" and not r["text"] for r in rendered), rendered
    assert not any("turn failed —" in r["text"] for r in rendered), rendered
    assert len(rendered) == len(base), "an empty summary must add no row at all"


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_childs_escalation_draws_no_row_live(page, tmp_path):
    base = _drive(page, HELLO + "report();", tmp_path)
    rendered = _drive(page, HELLO + f"""
onEvent("Escalation", {{seq: 4, parent_id: "p", agent_id: "web-researcher", reason: "stuck_detected", detail: "{_DETAIL}"}});
report();
""", tmp_path)
    assert rendered == base, rendered


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_childs_stuck_turn_keeps_its_subagent_failed_row_live(page, tmp_path):
    rendered = _drive(page, HELLO + """
onEvent("TurnFailed", {seq: 4, parent_id: "p", reason: "stuck_detected", detail: "child partial"});
report();
""", tmp_path)
    child = [r for r in rendered if r["cls"] == "row sys child"]
    assert len(child) == 1 and child[0]["text"].startswith("subagent failed — stuck_detected")


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_a_stuck_root_turn_shows_one_notice_in_the_history_replay(page, tmp_path):
    lines = """[
  JSON.stringify({seq: 1, event_type: "UserMessage", content: "go"}),
  JSON.stringify({seq: 2, event_type: "Escalation", agent_id: "orchestrator", reason: "stuck_detected",
                  detail: "{_DETAIL}"}),
  JSON.stringify({seq: 3, event_type: "TurnFailed", reason: "stuck_detected",
                  detail: "PARTIAL WORK"}),
  JSON.stringify({seq: 4, event_type: "TurnFailed", parent_id: "c", reason: "stuck_detected",
                  detail: "child partial"}),
]""".replace("{_DETAIL}", _DETAIL)
    rendered = _drive(page, f"\nrenderSpine({lines}, log); report();", tmp_path)
    assert [r["text"] for r in rendered if r["cls"] == "row err"] == [_STOPPED], rendered
    assert not any("stuck_detected" in r["text"] for r in rendered), rendered
    assert [r["text"] for r in rendered if r["cls"] == "row sys"] == ["PARTIAL WORK"], rendered
    assert not any("turn failed — stuck_detected" in r["text"] for r in rendered), rendered
    assert not any("subagent failed" in r["text"] for r in rendered), rendered

    # other reasons render as before
    later = lines[:-1] + """  JSON.stringify({seq: 5, event_type: "UserMessage", content: "again"}),
  JSON.stringify({seq: 6, event_type: "TurnFailed", reason: "provider_error",
                  detail: "connection reset"}),
  JSON.stringify({seq: 7, event_type: "Escalation", agent_id: "orchestrator", reason: "no_progress",
                  detail: "d"}),
]"""
    rendered = _drive(page, f"\nrenderSpine({later}, log); report();", tmp_path)
    assert any("turn failed — provider_error: connection reset" in r["text"]
               for r in rendered), rendered
    assert "escalated — no_progress: d" in [r["text"] for r in rendered], rendered
    assert len([r for r in rendered if r["text"] == _STOPPED]) == 1, rendered


def test_the_stuck_branches_are_present_without_a_js_engine(page):
    live = page.split('case "TurnFailed"', 1)[1].split("break;", 1)[0]
    assert '"stuck_detected"' in live
    module = page[page.index("function renderSpine"):]
    spine = module.split("\nfunction ", 1)[0].split("\nasync function ", 1)[0]
    assert '"stuck_detected"' in spine
    assert '"Escalation"' in spine


MODEL_STRINGS = {
    "MODEL_HEADER": "Model", "MODEL_TAG_ACTIVE": "active", "MODEL_TAG_ON": "on {endpoint}",
    "MODEL_TAG_LAUNCHES": "launches", "MODEL_TAG_STOPS": "stops {stops}", "MODEL_LOADING": "loading…",
    "MODEL_TURN": "a turn is running — a tap waits for it",
    "MODEL_QUEUED": "queued — runs when this turn ends",
    "MODEL_QUEUED_ASK": "queued — asks to launch when this turn ends; keep the app open to answer",
    "MODEL_CHECKING": "checking {name}…", "MODEL_LAUNCHING": "launching {launching}…",
    "MODEL_NOT_LAUNCHED": "{launching} not switched — {notice}",
    "MODEL_NO_NOTICE": "the model is unchanged", "MODEL_WAKE": "wake chat and list",
    "MODEL_UNAVAILABLE_PAGE": "model list unavailable", "PICKER_TITLE": "Choose",
    "CONFIRM_TITLE": "Confirm",
}

MODEL_PRELUDE = """
const hello = (turn) => onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: turn,
  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
const LIST = {models: [
  {name: "qwen3:32b", label: null, kind: "hot", active: true},
  {name: "llama3.1:8b", label: null, kind: "cross", endpoint: "peer-b"},
  {name: "mixtral:8x7b", label: null, kind: "cold", stops: "qwen3:32b"},
  {name: "Qwen/Qwen3-4B", label: "Qwen3-4B", kind: "setup", why: "set up at the terminal"}],
  footer: ["Terminal: localharness model --setup"]};
const waiting = [], posts = [];
globalThis.fetch = (path, opts) => {
  if (opts && opts.method === "POST") {
    posts.push([path, JSON.parse(opts.body)]); return Promise.resolve({status: 200, json: async () => ({})});
  }
  if (path !== "/api/model") return Promise.resolve({json: async () => ({})});
  return new Promise((res, rej) => waiting.push({opts, res, rej}));
};
const ok = (body) => ({status: 200, ok: true, json: async () => body});
const tick = () => new Promise((r) => setTimeout(r, 0));
const kids = () => $("cfgModel").children.map((c) => [c.tagName, c.textContent]);
token = "tok";
"""


def _models(page, tmp_path, script):
    return _drive(page, MODEL_PRELUDE + script, tmp_path)


def test_model_list_strings_are_one_block_verbatim(page):
    lines = page.splitlines()
    at = [lines.index(f'const {k} = "{v}";') for k, v in MODEL_STRINGS.items()]
    assert at == list(range(at[0], at[0] + len(MODEL_STRINGS)))


def test_model_list_is_fetched_from_one_site_that_reads_the_status(page):
    assert page.count('"/api/model"') == 1 and 'get("/api/model"' not in page


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_model_list_renders_rows_in_payload_order_once_the_reply_lands(page, tmp_path):
    got = _models(page, tmp_path, """
hello(false);
$("modelBtn").onclick(); await tick();
const loading = [$("cfg").open, kids()];
waiting[0].res(ok(LIST)); await tick();
console.log(JSON.stringify({loading, head: $("cfgModelHead").textContent, rows: kids(),
  asked: waiting.length, auth: waiting[0].opts.headers["Authorization"]}));
""")
    assert got["loading"] == [True, [["div", "loading…"]]]
    assert got["head"] == "Model" and got["asked"] == 1 and got["auth"] == "Bearer tok"
    assert got["rows"] == [["div", "qwen3:32b · active"], ["button", "llama3.1:8b · on peer-b"],
                           ["button", "mixtral:8x7b · launches · stops qwen3:32b"],
                           ["div", "Qwen3-4B · set up at the terminal"],
                           ["div", "Terminal: localharness model --setup"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_model_list_only_the_newest_reply_renders(page, tmp_path):
    got = _models(page, tmp_path, """
hello(false);
$("modelBtn").onclick(); await tick();
$("modelBtn").onclick(); await tick();
waiting[1].res(ok({models: [{name: "only", kind: "hot", active: true}], footer: []})); await tick();
waiting[0].res(ok(LIST)); await tick();
console.log(JSON.stringify(kids()));
""")
    assert got == [["div", "only · active"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_model_list_a_tap_posts_the_model_command_and_closes_the_dialog(page, tmp_path):
    got = _models(page, tmp_path, """
hello(false);
$("modelBtn").onclick(); await tick();
waiting[0].res(ok(LIST)); await tick();
$("cfgModel").children[1].onclick(); await tick();
console.log(JSON.stringify({posts, open: $("cfg").open, rows: rows()}));
""")
    assert got["posts"] == [["/api/sessions/s/command", {"text": "/model llama3.1:8b", "private": False}]]
    assert got["open"] is False and got["rows"] == []


@pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")
def test_model_list_a_markup_label_is_text_with_no_child_element(page, tmp_path):
    got = _models(page, tmp_path, """
hello(false);
$("modelBtn").onclick(); await tick();
waiting[0].res(ok({models: [{name: "m", label: "<img src=x onerror=alert(1)>", kind: "cross", endpoint: "e"}],
  footer: []})); await tick();
const row = $("cfgModel").children[0];
console.log(JSON.stringify([row.textContent, row.children.length]));
""")
    assert got == ["<img src=x onerror=alert(1)> · on e", 0]


NODE_ONLY = pytest.mark.skipif(shutil.which("node") is None, reason="no JS engine on this box")


@NODE_ONLY
@pytest.mark.parametrize("failure", [
    "rej(new Error('down'))",
    "res({status: 500, ok: false})",
    "res({status: 200, ok: true, json: async () => { throw new Error('x'); }})",
])
def test_model_list_unavailable_keeps_the_rest_of_the_dialog(page, tmp_path, failure):
    got = _models(page, tmp_path, f"""
hello(false);
S.modes = ["auto"];
$("modelBtn").onclick(); await tick();
{{ const {{res, rej}} = waiting[0]; {failure}; }}
await tick();
console.log(JSON.stringify({{rows: kids(), modes: $("modes").children.length}}));
""")
    assert got["rows"] == [["div", "model list unavailable"]] and got["modes"] >= 1


@NODE_ONLY
def test_model_list_asleep_offers_one_wake_that_refetches_once_on_the_next_notice(page, tmp_path):
    got = _models(page, tmp_path, """
hello(false);
$("modelBtn").onclick(); await tick();
const asleep = {status: 503, ok: false, json: async () => ({error: "chat asleep — /model list wakes it", asleep: true})};
waiting[0].res(asleep); await tick();
const shown = kids();
$("cfgModel").children[1].onclick(); await tick();
onFrame("Notice", {text: "listing"}); await tick();
const afterFirst = waiting.length;
onFrame("Notice", {text: "listing"}); await tick();
console.log(JSON.stringify({shown, posts, afterFirst, afterSecond: waiting.length}));
""")
    assert got["shown"] == [["div", "chat asleep — /model list wakes it"], ["button", "wake chat and list"]]
    assert got["posts"] == [["/api/sessions/s/command", {"text": "/model list", "private": False}]]
    assert got["afterFirst"] == 2 and got["afterSecond"] == 2


@NODE_ONLY
def test_model_list_asleep_a_reopen_disarms_a_wake_tapped_before_the_close(page, tmp_path):
    got = _models(page, tmp_path, """
hello(false);
$("modelBtn").onclick(); await tick();
waiting[0].res({status: 503, ok: false, json: async () => ({error: "e", asleep: true})}); await tick();
$("cfgModel").children[1].onclick(); await tick();
$("cfg").close();
$("modelBtn").onclick(); await tick();
onFrame("Notice", {text: "listing"}); await tick();
console.log(JSON.stringify(waiting.length));
""")
    assert got == 2


@NODE_ONLY
def test_model_list_not_ready_shows_the_error_and_no_wake(page, tmp_path):
    got = _models(page, tmp_path, """
hello(false);
$("modelBtn").onclick(); await tick();
waiting[0].res({status: 503, ok: false, json: async () => ({error: "chat not ready — building", asleep: false})});
await tick();
console.log(JSON.stringify(kids()));
""")
    assert got == [["div", "chat not ready — building"]]


@NODE_ONLY
def test_model_list_typed_bare_model_opens_the_list_and_every_other_line_posts(page, tmp_path):
    got = _models(page, tmp_path, """
hello(false);
$("text").value = "/model"; await send(null); await tick();
const opened = [$("cfg").open, waiting.length, posts.length, $("text").value];
for (const t of ["/model list", "/model qwen3:32b"]) { $("text").value = t; await send(null); }
console.log(JSON.stringify({opened, posts}));
""")
    assert got["opened"] == [True, 1, 0, ""]
    assert [[path, {k: v for k, v in body.items() if k != "line_id"}] for path, body in got["posts"]] == [
        ["/api/sessions/s/message", {"text": "/model list", "private": False}],
        ["/api/sessions/s/message", {"text": "/model qwen3:32b", "private": False}]]


@NODE_ONLY
def test_model_list_queue_during_a_turn_says_the_tap_waits(page, tmp_path):
    got = _models(page, tmp_path, """
hello(true);
$("modelBtn").onclick(); await tick();
waiting[0].res(ok(LIST)); await tick();
const head = $("cfgModelHead").textContent, cold = $("cfgModel").children[2].tagName;
const sys = () => rows().filter((r) => r.cls === "row sys").map((r) => r.text);
$("cfgModel").children[2].onclick(); await tick();
$("modelBtn").onclick(); await tick();
waiting[1].res(ok(LIST)); await tick();
$("cfgModel").children[1].onclick(); await tick();
const turn = sys();
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false,
  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
$("modelBtn").onclick(); await tick();
waiting[2].res(ok(LIST)); await tick();
$("cfgModel").children[1].onclick(); await tick();
console.log(JSON.stringify({head, cold, turn, idle: sys().length, posts: posts.map((p) => p[1].text)}));
""")
    assert got["head"] == "a turn is running — a tap waits for it" and got["cold"] == "button"
    assert got["turn"] == ["queued — asks to launch when this turn ends; keep the app open to answer",
                           "queued — runs when this turn ends"]
    assert got["idle"] == 2
    assert got["posts"] == ["/model mixtral:8x7b", "/model llama3.1:8b", "/model llama3.1:8b"]


PICKER = """
const picker = (confirmable) => ({request_id: "r1", klass: "picker", tool_name: "", tool_params: {},
  reason: "Launch mixtral? This stops qwen3:32b for every client.",
  display: "Launch mixtral? This stops qwen3:32b for every client.",
  options: [{kind: "Launch", name: "Launch", confirm_required: confirmable},
            {kind: "Cancel", name: "Cancel", confirm_required: false}]});
"""


def _chip(page, tmp_path, script):
    return _models(page, tmp_path, PICKER + 'const chip = () => $("state").textContent;\nhello(false);\n' + script)


@NODE_ONLY
def test_chip_shows_the_launch_progress_over_a_poll(page, tmp_path):
    got = _chip(page, tmp_path, """
onFrame("Activity", {text: "launching qwen-gguf"});
paint("ready");
console.log(JSON.stringify(chip()));
""")
    assert got == "launching qwen-gguf"


@NODE_ONLY
def test_chip_returns_to_the_wordmark_when_the_activity_clears(page, tmp_path):
    got = _chip(page, tmp_path, """
onFrame("Activity", {text: "x"}); const during = chip();
onFrame("Activity", {text: ""});
console.log(JSON.stringify([during, chip()]));
""")
    assert got == ["x", "harness"]


@NODE_ONLY
def test_chip_a_hello_clears_the_activity_and_shows_its_own_model_state(page, tmp_path):
    got = _chip(page, tmp_path, """
onFrame("Activity", {text: "x"});
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false,
  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "cold"});
console.log(JSON.stringify([chip(), S.activity]));
""")
    assert got == ["cold — send to start the session", ""]


@NODE_ONLY
@pytest.mark.parametrize("frame, after", [
    ('onFrame("BlockingAsk", picker(true))', "harness"),
    ('onFrame("Notice", {text: "n"})', "harness"),
    ('onFrame("Activity", {text: "y"})', "y"),
])
def test_chip_a_pending_check_ends_on_the_next_word_from_the_box(page, tmp_path, frame, after):
    got = _chip(page, tmp_path, f"""
$("modelBtn").onclick(); await tick();
waiting[0].res(ok(LIST)); await tick();
$("cfgModel").children[2].onclick(); await tick();
const checking = chip();
{frame};
console.log(JSON.stringify([checking, chip()]));
""")
    assert got == ["checking mixtral:8x7b…", after]


@NODE_ONLY
@pytest.mark.parametrize("failure", [
    "Promise.reject(new Error('down'))",
    "Promise.resolve({status: 409, json: async () => ({error: 'not ready'})})",
    "Promise.resolve({status: 502, json: async () => { throw new Error('x'); }})",
])
def test_chip_a_failed_post_clears_the_pending_check(page, tmp_path, failure):
    got = _chip(page, tmp_path, """
const mock = globalThis.fetch;
globalThis.fetch = (path, opts) => opts && opts.method === "POST" ? FAILURE : mock(path, opts);
$("modelBtn").onclick(); await tick();
waiting[0].res(ok(LIST)); await tick();
$("cfgModel").children[2].onclick(); await tick();
console.log(JSON.stringify([S.checking, chip()]));
""".replace("FAILURE", failure))
    assert got == [None, "harness"]


@NODE_ONLY
def test_chip_a_hello_ends_a_pending_check(page, tmp_path):
    got = _chip(page, tmp_path, """
$("modelBtn").onclick(); await tick();
waiting[0].res(ok(LIST)); await tick();
$("cfgModel").children[2].onclick(); await tick();
const checking = chip();
hello(false);
console.log(JSON.stringify([checking, chip(), S.checking]));
""")
    assert got == ["checking mixtral:8x7b…", "harness", None]


@NODE_ONLY
def test_chip_a_tap_during_a_turn_shows_no_check(page, tmp_path):
    got = _chip(page, tmp_path, """
hello(true);
$("modelBtn").onclick(); await tick();
waiting[0].res(ok(LIST)); await tick();
$("cfgModel").children[2].onclick(); await tick();
console.log(JSON.stringify([chip(), S.checking]));
""")
    assert got == ["harness", None]


@NODE_ONLY
def test_chip_an_expired_picker_ask_closes_its_dialog_and_leaves_the_wordmark(page, tmp_path):
    got = _chip(page, tmp_path, """
onFrame("BlockingAsk", picker(true)); const open = $("ask").open;
onFrame("AskExpired", {request_id: "r1", decision: "unchanged", waited_s: 120});
console.log(JSON.stringify([open, $("ask").open, chip()]));
""")
    assert got == [True, False, "harness"]


@NODE_ONLY
@pytest.mark.parametrize("poll", ["", "unreachable"])
def test_chip_offline_wins_over_every_other_source(page, tmp_path, poll):
    got = _chip(page, tmp_path, f"""
onFrame("Activity", {{text: "x"}});
$("modelBtn").onclick(); await tick();
waiting[0].res(ok(LIST)); await tick();
$("cfgModel").children[2].onclick(); await tick();
S.offline = true; paint({poll!r} || undefined);
console.log(JSON.stringify(chip()));
""")
    assert got == "offline — retrying"


LAUNCH_PRELUDE = """
const withLaunch = (launching, activeName) => ({...LIST, launching, models: LIST.models.map((m) => ({
  ...m, active: m.name === activeName, why: m.kind === "setup" ? m.why : undefined}))});
const head = () => $("cfgModelHead").textContent;
const rowKinds = () => $("cfgModel").children.map((c) => [c.tagName, c.disabled, c.textContent]);
const answer = async (body) => { waiting.shift().res(ok(body)); await tick(); };
const openList = async (body) => { $("modelBtn").onclick(); await tick(); await answer(body); };
"""


def _launch(page, tmp_path, script):
    return _models(page, tmp_path, PICKER + LAUNCH_PRELUDE + "hello(false);\n" + script)


@NODE_ONLY
def test_launch_list_holds_the_rows_and_heads_with_the_progress_until_it_lands(page, tmp_path):
    got = _launch(page, tmp_path, """
const out = {};
await openList(withLaunch("mixtral:8x7b", "qwen3:32b"));
out.opened = [head(), rowKinds().filter((r) => r[0] === "button").map((r) => r[1])];
onFrame("Activity", {text: "launching peer-c · 12s"});
out.progress = [head(), waiting.length];
onFrame("Activity", {text: ""}); await tick();
out.still = [waiting.length]; await answer(withLaunch("mixtral:8x7b", "qwen3:32b"));
out.still.push(head(), rowKinds().filter((r) => r[0] === "button").every((r) => r[1]));
onEvent("ModelSwitched", {seq: 1, model: "mixtral:8x7b"}); await tick();
out.switched = [waiting.length]; await answer(withLaunch(null, "mixtral:8x7b"));
out.landed = [head(), rowKinds()];
console.log(JSON.stringify(out));
""")
    assert got["opened"] == ["launching mixtral:8x7b…", [True, True]]
    assert got["progress"] == ["launching peer-c · 12s", 0]
    assert got["still"] == [1, "launching mixtral:8x7b…", True]
    assert got["switched"] == [1]
    head, rows = got["landed"]
    assert head == "Model"
    assert rows[:3] == [["button", False, "qwen3:32b"], ["button", False, "llama3.1:8b · on peer-b"],
                        ["div", False, "mixtral:8x7b · active · launches · stops qwen3:32b"]]


@NODE_ONLY
@pytest.mark.parametrize("notice, said", [
    ('onFrame("Notice", {text: "the launch failed — see the log\\nsecond line"});',
     "the launch failed — see the log"),
    ("", "the model is unchanged"),
])
def test_launch_list_a_launch_that_ends_without_a_switch_says_why(page, tmp_path, notice, said):
    got = _launch(page, tmp_path, f"""
await openList(withLaunch("mixtral:8x7b", "qwen3:32b"));
{notice}
onFrame("Activity", {{text: ""}}); await tick();
await answer(withLaunch(null, "qwen3:32b"));
console.log(JSON.stringify([head(), rowKinds().filter((r) => r[0] === "div")[0], rowKinds()[1][1]]));
""")
    assert got == [f"mixtral:8x7b not switched — {said}", ["div", False, "qwen3:32b · active"], False]


@NODE_ONLY
def test_launch_list_server_text_fills_its_slot_verbatim(page, tmp_path):
    got = _launch(page, tmp_path, """
const name = "m-{notice}-$&";
await openList(withLaunch(name, "qwen3:32b"));
onFrame("Notice", {text: "failed $& $$ {launching}"});
onFrame("Activity", {text: ""}); await tick();
await answer(withLaunch(null, "qwen3:32b"));
console.log(JSON.stringify(head()));
""")
    assert got == "m-{notice}-$& not switched — failed $& $$ {launching}"


@NODE_ONLY
def test_launch_list_the_header_returns_to_model_when_the_dialog_next_opens(page, tmp_path):
    got = _launch(page, tmp_path, """
await openList(withLaunch("mixtral:8x7b", "qwen3:32b"));
onFrame("Activity", {text: ""}); await tick();
await answer(withLaunch(null, "qwen3:32b"));
const notSwitched = head();
$("cfg").close();
await openList(LIST);
console.log(JSON.stringify([notSwitched, head()]));
""")
    assert got == ["mixtral:8x7b not switched — the model is unchanged", "Model"]


@NODE_ONLY
def test_launch_list_reopen_resets_the_header_and_the_wake(page, tmp_path):
    got = _launch(page, tmp_path, """
$("modelBtn").onclick(); await tick();
waiting.shift().res({status: 503, ok: false, json: async () => ({error: "chat asleep — /model list wakes it", asleep: true})});
await tick();
$("cfgModel").children[1].onclick(); await tick();
$("cfg").close();
await openList(withLaunch("mixtral:8x7b", "qwen3:32b"));
const launching = head();
$("cfg").close();
await openList(LIST);
const reopened = head();
const before = waiting.length;
onFrame("Notice", {text: "listing"}); await tick();
const afterNotice = waiting.length;
onFrame("Activity", {text: ""}); await tick();
onEvent("ModelSwitched", {seq: 1, model: "m"}); await tick();
console.log(JSON.stringify({launching, reopened, notice: afterNotice - before, events: waiting.length - before,
  fetched: S.modelFetch}));
""")
    assert got["launching"] == "launching mixtral:8x7b…" and got["reopened"] == "Model"
    assert got["notice"] == 0 and got["events"] == 2 and got["fetched"] == 5


@NODE_ONLY
def test_launch_list_fetches_only_on_the_opener_and_the_two_events_while_open(page, tmp_path):
    got = _launch(page, tmp_path, """
const n = () => S.modelFetch, out = [];
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false, model: "m",
  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
onEvent("ModelSwitched", {seq: 1, model: "m"});
onEvent("StatusTick", {phase: "idle", silent: 0, thinking_tokens: 0, answer_tokens: 0,
  tool_call_tokens: 0, elapsed: 0, tps: null, model: "m"});
onFrame("Activity", {text: ""}); onFrame("Activity", {text: "x"}); onFrame("Notice", {text: "n"});
out.push(n());
$("modelBtn").onclick(); await tick(); out.push(n());
onFrame("Activity", {text: "x"}); out.push(n());
onFrame("Activity", {text: ""}); out.push(n());
onEvent("ModelSwitched", {seq: 2, model: "m"}); out.push(n());
onFrame("Notice", {text: "n"}); onFrame("BlockingAsk", picker(true)); out.push(n());
$("cfg").close();
onFrame("Activity", {text: ""}); out.push(n());
console.log(JSON.stringify(out));
""")
    assert got == [0, 1, 1, 2, 3, 3, 3]


@NODE_ONLY
def test_launch_list_a_hello_with_the_dialog_open_on_a_launch_refetches_and_frees_the_rows(page, tmp_path):
    got = _launch(page, tmp_path, """
const buttons = () => rowKinds().filter((r) => r[0] === "button");
const hello2 = () => onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false,
  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
await openList(LIST);
hello2(); await tick();
const idle = waiting.length;
$("cfg").close();
await openList(withLaunch("mixtral:8x7b", "qwen3:32b"));
const held = buttons().every((r) => r[1]);
$("cfg").close();
hello2(); await tick();
const closed = waiting.length;
$("modelBtn").onclick(); await tick(); await answer(withLaunch("mixtral:8x7b", "qwen3:32b"));
hello2(); await tick();
const fetched = waiting.length;
await answer(withLaunch(null, "qwen3:32b"));
console.log(JSON.stringify({idle, held, closed, fetched, free: buttons().every((r) => !r[1]),
  head: head()}));
""")
    assert got["idle"] == 0 and got["held"] is True and got["closed"] == 0
    assert got["fetched"] == 1 and got["free"] is True
    assert got["head"] == "mixtral:8x7b not switched — the model is unchanged"


@NODE_ONLY
def test_launch_list_a_hello_naming_a_new_model_counts_as_the_switch_the_stream_missed(page, tmp_path):
    got = _launch(page, tmp_path, """
$("model").textContent = "qwen3:32b";
await openList(withLaunch("mixtral:8x7b", "qwen3:32b"));
onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false, model: "mixtral:8x7b",
  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready"});
await tick(); await answer(withLaunch(null, "mixtral:8x7b"));
console.log(JSON.stringify([head(), $("model").textContent]));
""")
    assert got == ["Model", "mixtral:8x7b"]


ASK_PRELUDE = """
const answers = [{status: "confirm_required", confirm_token: "tok-1", detail: "sure?"},
                 {status: "recorded", decision: "Launch"}];
const bodies = [];
globalThis.fetch = (path, opts) => {
  bodies.push(JSON.parse(opts.body));
  return Promise.resolve({status: 200, json: async () => answers[Math.min(bodies.length - 1, 1)]});
};
const perm = {request_id: "r2", klass: "shell-new", tool_name: "bash_exec", tool_params: {command: "ls"},
  display: "run ls", options: [{kind: "allow_always", name: "Always", confirm_required: true},
                               {kind: "deny", name: "Deny", confirm_required: false}]};
const dlg = () => $("ask").children.map((c) => [c.tagName, c.textContent]);
const labels = () => $("ask").children.filter((c) => c.tagName === "button").map((c) => c.textContent);
const tap = (label) => $("ask").children.find((c) => c.textContent === label).onclick();
"""


def _ask(page, tmp_path, script):
    return _models(page, tmp_path, PICKER + ASK_PRELUDE + "hello(false);\n" + script)


@NODE_ONLY
def test_showask_a_picker_launch_is_one_tap_and_two_posts_with_no_native_confirm(page, tmp_path):
    got = _ask(page, tmp_path, """
bodies.length = 0;
onFrame("BlockingAsk", picker(true));
const shown = labels();
await tap("Launch");
console.log(JSON.stringify({bodies, shown, open: $("ask").open, confirm: typeof globalThis.confirm}));
""")
    assert got["bodies"] == [{"kind": "Launch"}, {"kind": "Launch", "confirm_token": "tok-1"}]
    assert got["shown"] == ["Launch", "Cancel"] and got["open"] is False
    assert got["confirm"] == "undefined"


@NODE_ONLY
def test_showask_a_picker_cancel_posts_once_with_no_token(page, tmp_path):
    got = _ask(page, tmp_path, """
answers[0] = {status: "recorded", decision: "Cancel"};
onFrame("BlockingAsk", picker(true));
await tap("Cancel");
console.log(JSON.stringify(bodies));
""")
    assert got == [{"kind": "Cancel"}]


@NODE_ONLY
def test_showask_titles_by_class_and_the_pre_only_with_a_tool(page, tmp_path):
    got = _ask(page, tmp_path, """
const title = (d) => { onFrame("BlockingAsk", d); return [$("ask").children[0].textContent,
  $("ask").children.filter((c) => c.tagName === "pre").length]; };
const plain = picker(false);
console.log(JSON.stringify([title(picker(true)), title(plain), title(perm),
  title({...perm, klass: "workspace-trust"})]));
""")
    assert got == [["Confirm", 0], ["Choose", 0], ["Permission", 1], ["Trust this workspace?", 1]]


@NODE_ONLY
def test_showask_an_expired_picker_ask_closes_and_leaves_the_expiry_row(page, tmp_path):
    got = _ask(page, tmp_path, """
onFrame("BlockingAsk", picker(true));
onFrame("AskExpired", {request_id: "r1", decision: "unchanged", waited_s: 120});
console.log(JSON.stringify([$("ask").open, rows().map((r) => [r.cls, r.text])]));
""")
    assert got == [False, [["row err", "that question expired after 120s and was recorded as unchanged. Nothing ran."]]]


@NODE_ONLY
def test_showask_a_permission_keeps_two_taps_and_a_native_cancel_closes_the_dialog(page, tmp_path):
    got = _ask(page, tmp_path, """
globalThis.confirm = () => false;
onFrame("BlockingAsk", perm);
const shown = labels();
await tap("Always (2 taps)");
const cancelled = [bodies.length, $("ask").open];
bodies.length = 0;
globalThis.confirm = () => true;
onFrame("BlockingAsk", perm);
await tap("Always (2 taps)");
console.log(JSON.stringify({shown, cancelled, bodies, open: $("ask").open}));
""")
    assert got["shown"] == ["Always (2 taps)", "Deny"]
    assert got["cancelled"] == [1, False]
    assert got["bodies"] == [{"kind": "allow_always"}, {"kind": "allow_always", "confirm_token": "tok-1"}]
    assert got["open"] is False


def test_showask_guards_the_params_block_and_keeps_the_server_confirm(page):
    assert 'if (d.tool_name) dlg.appendChild(el("pre", null, JSON.stringify(d.tool_params, null, 1)));' in page
    assert "confirm_required" in page and "confirm_token: r.confirm_token" in page


def test_a_second_tap_is_skipped_for_the_picker_class_alone_and_kept_for_every_other_ask(page):
    body = page.split("function showAsk(d)")[1].split("\n}\n")[0]
    assert 'const picker = d.klass === "picker";' in body
    assert '(o.confirm_required && !picker ? " (2 taps)" : "")' in body
    assert "if (!picker && !confirm(r.detail)) { dlg.close(); return; }" in body


# --------------------------------------------------------------------------------------------
# A private chat on the page. Fake timers: the 3 s undo is fired by hand, never waited for.
PRIVATE_PRELUDE = r"""
const posts = [], gets = [], reply = {}, timers = [];
const settle = async () => { for (let i = 0; i < 30; i++) await Promise.resolve(); };
globalThis.fetch = async (path, opts) => {
  if (opts && opts.method === "POST") {
    const body = JSON.parse(opts.body); posts.push([path, body]);
    const r = typeof reply[path] === "function" ? reply[path](body) : reply[path] || {};
    return {status: 200, json: async () => r};
  }
  gets.push(path);
  const text = path === "/api/sessions/asleep-1/events"
    ? '{"event_type":"UserMessage","content":"q","seq":1}\n{"event_type":"TaskComplete","summary":"the answer","seq":2}'
    : "";
  const body = path === "/api/permissions"
    ? {blocking: [{request_id: "r1", klass: "shell-new", options: [], display: "run ls"}], parked: []} : {};
  return {ok: true, status: 200, text: async () => text, json: async () => body};
};
globalThis.setTimeout = (fn, ms) => { timers.push({fn, ms, live: true}); return timers.length; };
globalThis.clearTimeout = (id) => { if (timers[id - 1]) timers[id - 1].live = false; };
const live = () => timers.filter((t) => t.live);
const fire = async () => { const t = live().pop(); t.live = false; await t.fn(); await settle(); };
reply["/api/sessions/new"] = {status: "starting", left: ""};
reply["/api/sessions/end"] = {status: "ended", left: ""};
const hello = (o) => onFrame("Hello", {session_id: "s", mode: "repl", turn_in_progress: false,
  protocol_version: PROTOCOL_VERSION, synthetic: false, model_state: "ready", session_live: true,
  private: false, ...o});
const noChat = {session_live: false, session_id: null, model_state: "cold"};
const user = (text) => onEvent("UserMessage", {seq: 1, content: text, channel: "mobile"});
const bar = () => [$("undobar").hidden, $("undobar").children.map((c) => c.textContent).join("")];
const sent = (path) => posts.filter((p) => p[0] === "/api/sessions/" + path).map((p) => p[1]);
const order = () => posts.map((p) => p[0].replace("/api/sessions/", "").replace("s/", ""));
const flag = () => window.localStorage.getItem("lh.private");
token = "tok";
"""

PRIVATE_GREETING = ("Private: no saved memory; nothing is kept when you end it; "
                    "files written into your project stay.")
PRIVATE_RESTART = ("Your private chat ended when the server stopped. Your next message starts a new "
                   "private chat; tap + for a normal one.")


def _private(page, tmp_path, script):
    return _drive(page, PRIVATE_PRELUDE + script, tmp_path)


@NODE_ONLY
def test_private_a_hello_naming_a_chat_sets_the_flag_and_the_flag_only_seeds_a_page_with_none(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
window.localStorage.setItem("lh.private", "1");
hello(noChat);
out.seeded = [S.private, S.chat, $("greetnote").textContent, $("privGreet").hidden, $("privMark").hidden];
hello({private: false});
out.stale = [S.private, S.chat, flag(), $("greetnote").textContent, $("privGreet").hidden];
$("text").value = "hi"; await send(null);
out.normalSend = [sent("s/message")[0].private, /^[A-Za-z0-9_-]{1,64}$/.test(sent("s/message")[0].line_id)];
hello({private: true});
out.named = [S.private, flag(), $("greetnote").textContent, $("privMark").hidden, $("privAct").textContent];
hello({session_live: false, session_id: null, model_state: "building", private: true});
out.building = [S.private, S.chat];
hello({...noChat, model_state: "asleep", asleep_session_id: "asleep-1", private: true});
out.asleep = [S.private, S.chat];
onFrame("BringUpStage", {stage: "ready", private: false});
out.ready = [S.private, flag()];
console.log(JSON.stringify(out));
""")
    assert got["seeded"] == [True, False, PRIVATE_RESTART, True, True]
    assert got["stale"] == [False, True, None, "", False]
    assert got["normalSend"] == [False, True]
    assert got["named"] == [True, "1", PRIVATE_GREETING, False, "End private chat"]
    assert got["building"] == [True, True] and got["asleep"] == [True, True]
    assert got["ready"] == [False, None]


@NODE_ONLY
def test_private_message_and_command_carry_the_privacy_of_the_chat_on_screen(page, tmp_path):
    got = _private(page, tmp_path, r"""
hello({private: true});
$("text").value = "secret"; await send("queue");
await command("/reasoning on");
console.log(JSON.stringify([posts[0][1], posts[1]]));
""")
    message, command = got
    assert {k: v for k, v in message.items() if k != "line_id"} == {"text": "secret", "private": True, "intent": "queue"}
    assert command == ["/api/sessions/s/command", {"text": "/reasoning on", "private": True}]


@NODE_ONLY
def test_private_a_dropped_line_goes_back_to_the_composer_and_says_so(page, tmp_path):
    got = _private(page, tmp_path, r"""
hello({private: false});
const out = {};
const lineOf = (n) => sent("s/message")[n].line_id;
$("text").value = "first"; await send(null);
out.echoPending = S.echoes.length;
onFrame("LineDropped", {line_id: lineOf(0)});
out.empty = [$("text").value, S.echoes.length, S.lines.size, rows().map((r) => r.text.replace(/^[\s\S]*you · /, "you · "))];
$("text").value = "second"; await send(null);
$("text").value = "typing";
onFrame("LineDropped", {line_id: lineOf(1)});
out.blank = $("text").value;
const before = rows().length;
onFrame("LineDropped", {line_id: "never-sent"});
out.unknown = rows().length === before;
reply["/api/sessions/s/message"] = {error: "the chat changed", private: true};
$("text").value = "third"; await send(null);
out.refused = [$("text").value, S.private, S.chat, S.echoes.length];
console.log(JSON.stringify(out));
""")
    assert got["echoPending"] == 1
    assert got["empty"][:3] == ["first", 0, 0]
    assert got["empty"][3] == ["you · NOT delivered", "not sent: the chat changed"]
    assert got["blank"] == "typing\n\nsecond"
    assert got["unknown"] is True
    assert got["refused"] == ["third", True, True, 0]


@NODE_ONLY
def test_private_chat_starts_from_a_tap_on_a_cold_box_and_on_a_chat_with_turns(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello(noChat);
await $("privGreet").onclick(); await settle();
out.cold = [sent("new"), S.private, S.chat, flag(), $("greetnote").textContent, $("privGreet").hidden];
hello({private: false}); user("hi"); posts.length = 0;
await $("privAct").onclick(); await settle();
out.fromNormal = [sent("new"), S.private, rows().length, live().length];
console.log(JSON.stringify(out));
""")
    assert got["cold"] == [[{"private": True}], True, True, "1", PRIVATE_GREETING, True]
    assert got["fromNormal"] == [[{"private": True}], True, 0, 0]


@NODE_ONLY
def test_private_chat_tapped_on_a_private_chat_with_turns_waits_for_the_countdown_and_stops_first(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello({private: true}); user("secret"); posts.length = 0;
$("privGreet").onclick();
out.armed = [bar(), posts.length, live().map((t) => t.ms)];
await fire();
out.after = [order(), sent("new"), S.private];
hello({private: true, turn_in_progress: true}); user("again"); posts.length = 0;
$("privGreet").onclick();
out.mid = bar();
await fire();
out.chain = [order(), sent("new"), rows().map((r) => r.text)];
console.log(JSON.stringify(out));
""")
    assert got["armed"] == [[False, "ending this private chat in 3s… undo"], 0, [3000]]
    assert got["after"] == [["new"], [{"private": True}], True]
    assert got["mid"] == [False, "stopping, then ending this private chat in 3s… undo"]
    assert got["chain"][:2] == [["s/cancel".replace("s/", ""), "new"], [{"private": True}]]
    assert got["chain"][2] == []


@NODE_ONLY
def test_private_end_is_at_once_when_empty_and_takes_the_undo_with_turns(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello({private: true});
$("privMark").onclick(); await settle();
out.empty = [order(), S.private, S.chat, flag(), rows().length, $("greetnote").textContent];
hello({private: true}); user("secret"); posts.length = 0;
$("privAct").onclick();
$("privMark").onclick(); $("privAct").onclick();
out.repeat = [bar(), live().length, timers.length, posts.length, rows().length];
await fire();
out.ended = [order(), S.private, S.chat, flag(), rows().length];
console.log(JSON.stringify(out));
""")
    assert got["empty"] == [["end"], False, False, None, 0, ""]
    assert got["repeat"] == [[False, "ending this private chat in 3s… undo"], 1, 1, 0, 1]
    assert got["ended"] == [["end"], False, False, None, 0]


@NODE_ONLY
def test_private_one_undo_cancels_the_whole_chain_and_a_stop_turns_into_it_with_the_stop_deadline(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello({private: true, turn_in_progress: true}); user("secret"); posts.length = 0;
$("privMark").onclick();
const undoBtn = $("undobar").children[1];
undoBtn.onclick();
out.undone = [bar()[0], live().length, posts.length];
$("cancel").onclick();
out.stop = [bar(), live().map((t) => t.ms)];
$("cancel").onclick();
$("privMark").onclick();
out.upgraded = [bar(), live().length, timers.length];
await fire();
out.sent = [order(), S.private, S.chat];
console.log(JSON.stringify(out));
""")
    assert got["undone"] == [True, 0, 0]
    assert got["stop"] == [[False, "cancelling in 3s… undo"], [3000]]
    assert got["upgraded"] == [[False, "stopping, then ending this private chat in 3s… undo"], 1, 2]
    assert got["sent"] == [["cancel", "end"], False, False]


@NODE_ONLY
def test_private_plus_and_new_normal_chat_take_the_same_path_and_clear_the_flag(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello({private: true}); posts.length = 0;
await $("newBtn").onclick(); await settle();
out.empty = [sent("new"), S.private, flag(), rows().map((r) => r.text)];
hello({private: true}); user("secret"); posts.length = 0;
$("normAct").onclick();
out.armed = [bar(), posts.length];
await fire();
out.normal = [sent("new"), S.private, S.chat, flag()];
window.localStorage.setItem("lh.private", "1"); hello(noChat); posts.length = 0;
$("newBtn").onclick();
out.restart = [posts.length, S.private, flag(), $("greetnote").textContent];
console.log(JSON.stringify(out));
""")
    assert got["empty"] == [[{"private": False}], False, None, ["the empty private chat ended"]]
    assert got["armed"] == [[False, "ending this private chat in 3s… undo"], 0]
    assert got["normal"] == [[{"private": False}], False, True, None]
    assert got["restart"] == [0, False, None, ""]


@NODE_ONLY
def test_private_what_was_left_becomes_one_row_and_a_refusal_one_error(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello({private: true});
reply["/api/sessions/end"] = {status: "ended", left: "Private session not fully removed: /run/x stays until localharness next starts"};
$("privMark").onclick(); await settle();
out.left = rows().map((r) => [r.cls, r.text]);
hello({private: true});
reply["/api/sessions/end"] = {error: "a turn is running — stop it first, then end the chat"};
$("privMark").onclick(); await settle();
out.refused = [rows().map((r) => r.text).pop(), S.private];
console.log(JSON.stringify(out));
""")
    assert got["left"] == [["row sys", "Private session not fully removed: /run/x stays until localharness next starts"]]
    assert got["refused"] == ["not ended: a turn is running — stop it first, then end the chat", True]


@NODE_ONLY
def test_private_the_countdown_and_what_stays_render_in_the_header_not_the_log(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello({private: true, kept: ["notes.md"]});
out.hello = [$("kept").textContent, $("kept").hidden];
user("secret");
onEvent("TaskComplete", {seq: 2, summary: "done", success: true, duration_seconds: 1, kept: ["a.txt", "and 2 more"]});
out.reply = $("kept").textContent;
const logged = rows().length;
$("privMark").onclick();
out.header = [bar(), rows().length === logged];
hello({private: false});
out.normal = [$("kept").textContent, $("kept").hidden];
console.log(JSON.stringify(out));
""")
    assert got["hello"] == ["stays: notes.md", False]
    assert got["reply"] == "stays: a.txt, and 2 more"
    assert got["header"] == [[False, "ending this private chat in 3s… undo"], True]
    assert got["normal"] == ["", True]
    header = page.split("<header>")[1].split("</header>")[0]
    assert 'id="undobar"' in header and 'id="kept"' in header and 'id="privMark"' in header
    assert 'id="privMark"' not in header.split('<b id="state">')[1].split("</b>")[0]


@NODE_ONLY
def test_private_chat_keeps_no_event_cursor_and_the_flag_is_the_only_new_key(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello({private: true});
onEvent("TurnStarted", {seq: 5, task_summary: "q"});
out.private = [...store.keys()];
hello({private: false});
onEvent("TurnStarted", {seq: 6, task_summary: "q"});
out.normal = [...store.keys()];
console.log(JSON.stringify(out));
""")
    assert got["private"] == ["lh.private"]
    assert got["normal"] == ["lh.seq.s"]


@NODE_ONLY
def test_private_the_stream_asks_for_privacy_and_listens_for_a_dropped_line(page, tmp_path):
    got = _private(page, tmp_path, r"""
const urls = [], names = [];
globalThis.EventSource = class { constructor(url) { urls.push(url); } addEventListener(n) { names.push(n); } close() {} };
S.private = true; connect();
S.seq = 4; connect();
S.private = false; connect();
S.seq = null; connect();
console.log(JSON.stringify({urls, dropped: names.includes("LineDropped")}));
""")
    assert got["urls"] == ["/api/stream?private=1", "/api/stream?from=5&private=1",
                           "/api/stream?from=5", "/api/stream"]
    assert got["dropped"] is True


@NODE_ONLY
def test_private_greeting_retires_on_a_user_or_answer_row_and_not_on_a_system_row(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello(noChat);
$("greet").hidden = false;
onFrame("Notice", {text: "hello"});
onFrame("BringUpStage", {stage: "weights", private: false});
onEvent("TurnStarted", {seq: 1, task_summary: "q"});
out.system = $("greet").hidden;
user("hi");
out.user = $("greet").hidden;
$("greet").hidden = false;
onEvent("TaskComplete", {seq: 2, summary: "done", success: true});
out.answer = $("greet").hidden;
console.log(JSON.stringify(out));
""")
    assert got == {"system": False, "user": True, "answer": True}


@NODE_ONLY
def test_private_a_sleeping_chat_loads_its_events_for_a_push_tap(page, tmp_path):
    got = _private(page, tmp_path, r"""
hello({...noChat, model_state: "asleep", asleep_session_id: "asleep-1", private: true});
await settle();
hello({...noChat, model_state: "asleep", asleep_session_id: "asleep-1", private: true});
await settle();
console.log(JSON.stringify([gets.filter((g) => g.includes("asleep-1")), rows().map((r) => r.text.slice(0, 10)), store.size]));
""")
    assert got[0] == ["/api/sessions/asleep-1/events"]
    assert [t[:1] for t in got[1]] == ["q", "t"] and got[2] == 1


@NODE_ONLY
def test_private_a_new_session_while_an_echo_waits_resets_in_place_and_otherwise_reloads(page, tmp_path):
    got = _private(page, tmp_path, r"""
let reloads = 0;
location.reload = () => { reloads++; };
const out = {};
hello({});
$("text").value = "pending"; await send(null);
hello({session_id: "t"});
out.pending = [reloads, S.session, S.echoes.length, rows().length];
hello({session_id: "u"});
out.idle = [reloads, rows().length];
console.log(JSON.stringify(out));
""")
    assert got["pending"] == [0, "t", 0, 0]
    assert got["idle"][0] == 1


@NODE_ONLY
def test_private_a_protocol_other_than_the_pinned_one_reloads_once_then_stays_loud(page, tmp_path):
    got = _private(page, tmp_path, r"""
let reloads = 0;
location.reload = () => { reloads++; };
hello({protocol_version: 99});
const first = [reloads, rows().length];
hello({protocol_version: 99});
console.log(JSON.stringify([first, reloads, rows().map((r) => r.cls)]));
""")
    assert got == [[1, 0], 1, ["row err"]]


def test_the_private_marker_says_it_ends_the_chat(page):
    assert '<button class="small" id="privMark" hidden>Private · End</button>' in page
    assert '$("privMark").onclick = endTap;' in page


@NODE_ONLY
def test_private_chat_reads_its_own_texts_in_the_drawer_failure_history_and_memory(page, tmp_path):
    got = _private(page, tmp_path, r"""
const out = {};
hello({private: true});
out.caption = [$("privCaption").hidden, $("privCaption").textContent];
onEvent("TurnFailed", {seq: 3, reason: "provider_error", detail: "x"});
out.failed = rows().pop().text;
await openHistory("old");
out.history = $("hist").children.pop().textContent;
$("memq").value = ""; $("memBtn").onclick(); await settle();
out.memory = $("memnote").textContent;
hello({private: false});
out.normal = [$("privCaption").hidden, $("privAct").textContent, $("normAct").hidden];
$("memBtn").onclick();
out.memoryNormal = $("memnote").textContent;
console.log(JSON.stringify(out));
""")
    assert got["caption"] == [False, "This private chat is not listed. It stays on this machine until you tap End or the server stops."]
    assert got["failed"].endswith(" · stuck? + ends this private chat and starts a normal one")
    assert got["history"] == ("an ended chat is read-only. This private chat has no saved memory, "
                              "so ask about it in a normal chat.")
    assert got["memory"] == ("Private chat: it starts with no saved memory, and what it remembers "
                             "goes when you end it.")
    assert got["normal"] == [True, "Private chat", True] and got["memoryNormal"] == ""


@NODE_ONLY
def test_private_a_push_with_no_session_lands_on_its_question_by_reading_the_permissions(page, tmp_path):
    got = _private(page, tmp_path, r"""
await followDeepLink(new URLSearchParams("ask=r1"));
console.log(JSON.stringify([gets, $("ask").open, $("ask").dataset.rid]));
""")
    assert got == [["/api/permissions"], True, "r1"]


def test_private_boot_and_a_return_to_visible_both_read_the_permissions(page):
    boot = page.split(BOOT)[1]
    assert "await syncPermissions();" in boot
    assert "syncPermissions();" in boot.split('"visibilitychange"')[1]
