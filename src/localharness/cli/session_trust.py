"""One question per new workspace: do you trust this place?

Owner ruling 2026-09-11: "default to auto mode so that it asks to trust the workspace, and
allows anything except a dangerous blacklist". ``auto`` runs almost everything without asking,
so the thing it rests on is not a per-call prompt — it is knowing that the person meant to be
working HERE. That is one question, asked once per workspace root, remembered forever.

Three ways a session gets past it, and only one of them is a prompt:

* **Recognized.** A home-rooted session whose machine store already holds sessions. Owner, same
  day: "it should recognize I've been in this environment before, used X tools etc." The record
  is written so it is explicit from now on, and one quiet line says what happened. Only the
  machine's own store counts: a project's `.localharness/agents/*/sessions/` can be committed to
  a repository, so a cloned repo would arrive "recognized" — it is asked like any new root.
* **Recorded.** Somebody answered the question here, or above here — nested folders inherit
  (:func:`~localharness.config.trust.is_trusted_tree`). A "no" is remembered too, and runs the
  session in ``guarded``.
* **Answered.** A truly new root asks, through the channel's own ask path, so the question is
  drawn where every other permission question is drawn: inline in the terminal, as a dialog in
  Zed, as a message in Discord.

A session that cannot ask and has no record runs ``guarded`` — fail closed, and record nothing,
so the next interactive session in that directory still gets its one question. Which modes ask is
:func:`_asks`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from localharness.agent.gate_types import PermissionRequest
from localharness.cli.workspace import NEXT_START_REVIEW_NOTICE, PRIVATE_TRUST_CLAUSE
from localharness.core.run_folder import is_private
from localharness.config import trust
from localharness.config.paths import WORKSPACE_DIR_NAME, global_config_dir

log = logging.getLogger(__name__)

TRUST_GATED_MODE = "auto"
"""The mode that always asks this question; :func:`_asks` says which others do."""

UNTRUSTED_MODE = "guarded"
"""Where a "no", and a session that could not ask, land.

Not ``read-only``: the person did not say "do nothing", they said "do not do it silently".
``guarded`` is the v0.14.0 default — it asks before a call crosses the workspace boundary or
looks destructive, and remembers the answer — which is exactly "run here, but tell me"."""

TRUST_QUESTION = (
    "Trust this workspace? LocalHarness will load its .localharness config and run tools here "
    "without asking, except for dangerous actions."
)
"""The one question. Both halves of trust in one sentence, because they are one decision (the
config layer and the permission mode share a record: :func:`trust.is_trusted_tree`)."""

TRUST_QUESTION_WITH_INSTRUCTIONS = (
    "Trust this workspace? LocalHarness will load its .localharness config and its {name}, and "
    "run tools here without asking, except for dangerous actions."
)
"""The same one question with one more noun, asked when the session holds a project instructions
file (``CLAUDE.md``, ``AGENTS.md`` or ``.localharness/INSTRUCTIONS.md``). Its yes creates no
``.localharness/``, so the clause rides here exactly as it rides ``OFFER_PROMPT``: a yes makes the
file usable, a no declines it for the session. Never a second question."""

TRUST_QUESTION_UNATTENDED = (
    "Trust this workspace? LocalHarness will load its .localharness config and run tools here "
    "without asking, dangerous actions included: this agent is unattended."
)
"""`TRUST_QUESTION` for an ``unattended`` agent, which has no stop for dangerous actions."""

TRUST_QUESTION_UNATTENDED_WITH_INSTRUCTIONS = (
    "Trust this workspace? LocalHarness will load its .localharness config and its {name}, and "
    "run tools here without asking, dangerous actions included: this agent is unattended."
)

TRUST_QUESTION_DETAIL = (
    "Answering yes records {root} and this is not asked here again. Answering no runs this "
    "session in guarded mode, where boundary-crossing and destructive calls ask first."
)
"""What the second line of the prompt says. A question about a permanent decision has to say
that it is permanent, and what the other answer costs — the terminal renders it under the
question and Zed renders it as the dialog body."""

TRUST_QUESTION_DETAIL_PRIVATE = (
    PRIVATE_TRUST_CLAUSE + " Answering no runs this session in guarded mode, where "
    "boundary-crossing and destructive calls ask first."
)

TRUST_OPTIONS_LEGEND = "[y]es, trust it   [n]o, ask me (guarded)"
"""The terminal's key legend for this one question.

The ordinary ungrantable legend ends "(asks every time — cannot be remembered)", which is the
opposite of true here: this answer is the one that IS remembered."""

RECOGNIZED_NOTICE = "recognized this workspace ({count} earlier session{plural})"
"""The quiet line a recognized workspace prints instead of asking."""

DECLINED_NOTICE = (
    "this workspace is not trusted, so the session runs in {mode} mode — "
    "boundary-crossing and destructive calls will ask first"
)

CANNOT_ASK_NOTICE = (
    "no trust record for this project and nobody can be asked: running guarded, which refuses what it "
    "would ask about. Pass --trust-project (it also starts the MCP servers the project names) or run "
    "localharness start here once."
)

COULD_NOT_SETTLE_NOTICE = (
    "could not settle workspace trust (the cause is in the log): running {mode}. Pass --trust-project "
    "(it also starts the MCP servers the project names) to trust this project for this run only."
)

TRUST_TOOL_NAME = "workspace"
"""What the request names itself as. Not a real tool — the channels render an ASK against a tool
name, and "workspace" is what this question is about. It carries no tool call id, so a channel
that pairs questions with calls draws this one on its own."""


def trust_root(boundary: Optional[Path]) -> Path:
    """The directory this session's trust decision is about.

    The workspace boundary when there is one, and ``$HOME`` when there is not — a session
    started in your home directory or above has no project to trust, and ``$HOME`` is the
    honest name for "everywhere you keep things" (``verdict.derive_boundary`` returns None for
    exactly that case).
    """
    return Path(boundary).resolve() if boundary is not None else Path.home().resolve()


def state_store_for(boundary: Optional[Path]) -> Path:
    """Where this root keeps its sessions.

    A project with its own ``.localharness/`` keeps them there; a session with no boundary keeps
    them in the global store. Only the second is ever counted as evidence of prior use
    (:func:`establish_session_trust`): the global store is the machine's, while a project's can
    be committed to a repository and so vouches for nothing. One old home session never vouches
    for a project directory nobody has opened either — a project's count is never taken.
    """
    if boundary is None:
        return global_config_dir()
    return Path(boundary) / WORKSPACE_DIR_NAME


def _request(root: Path, question: str = TRUST_QUESTION) -> PermissionRequest:
    """The trust question as the :class:`PermissionRequest` every channel already knows how to
    render.

    ``grantable=False`` so the channels offer the yes/no pair rather than four options: there is
    no "always" to distinguish from "once" here, because yes IS always. The terminal replaces
    the legend through ``options_legend``; a channel that does not read that field falls back to
    its own two-option rendering, which is the same question with plainer buttons.
    """
    detail = TRUST_QUESTION_DETAIL_PRIVATE if is_private() else TRUST_QUESTION_DETAIL.format(root=root)
    return PermissionRequest(
        tool_name=TRUST_TOOL_NAME,
        tool_params={"workspace": str(root)},
        klass="workspace-trust",
        key=str(root),
        grantable=False,
        reason=question,
        display=f"{question}\n{detail}",
        options_legend=TRUST_OPTIONS_LEGEND,
    )


async def establish_session_trust(
    gate: Any, notice: Any = None, *, instructions: Any = None
) -> str:
    """Settle this session's workspace trust, once, before the first turn.

    Returns the mode the session ends up in, so a caller can report it. ``notice`` is a callable
    taking one string — the console's print in a real session, a list's append in a test — and
    is optional because the decision must not depend on there being somewhere to print it.

    The order is the point: a recorded decision beats everything (it is what the person already
    said), evidence of prior use beats asking (it is what they already did — in the machine's own
    store only), and only a root with neither is worth a question. A run started with
    `--trust-project` (``gate.trusted_for_run``) skips all of it and records nothing.

    ``instructions`` is the session's ``ProjectInstructions`` handle, when the project holds an
    instructions file: the question then carries one more noun (``TRUST_QUESTION_WITH_INSTRUCTIONS``
    - still ONE question), a yes also makes the file usable (``set_state("yes")``) and a no, or a
    recorded no, declines it for the session (``decline()``). With ``instructions=None`` every path behaves
    exactly as before, and a handle that fails never fails the trust answer.
    """
    if not _asks(gate):
        return getattr(gate, "mode", TRUST_GATED_MODE)
    try:
        return await _settle(gate, notice, instructions)
    except Exception:  # noqa: BLE001 - a mode that waits for an answer cannot outlive a step that failed
        log.warning("could not settle workspace trust; running %s", UNTRUSTED_MODE, exc_info=True)
        return _decline(gate, notice, COULD_NOT_SETTLE_NOTICE)


async def _settle(gate: Any, notice: Any, instructions: Any) -> str:
    if getattr(gate, "trusted_for_run", False):
        return gate.mode  # `--trust-project`: trusted for this run, nothing recorded

    boundary = getattr(gate, "boundary", None)
    root = trust_root(boundary)
    decision = trust.is_trusted_tree(root)
    if decision is True:
        return gate.mode
    if decision is False:
        _instructions_call(instructions, "decline")
        return _decline(gate, notice, DECLINED_NOTICE)

    # A project's own `.localharness/agents/*/sessions/` can be committed to a repository, so it is
    # never evidence; only the machine's store (the home-rooted session's) is.
    count = trust.prior_session_count(state_store_for(boundary)) if boundary is None else 0
    if count > 0:
        # Recognized, and recorded so it is explicit from here on rather than re-derived from
        # whatever happens to be on disk next time. Never a server approval (R18).
        trust.record_trust(root, True, unseen_executables=True)
        _say(notice, RECOGNIZED_NOTICE.format(count=count, plural="" if count == 1 else "s"))
        return gate.mode

    if getattr(gate, "asker", None) is None or getattr(gate, "background", False):
        # Fail closed, and record NOTHING: nobody was asked, so nobody answered, and a later
        # interactive session in this directory still gets its one question.
        return _decline(gate, notice, CANNOT_ASK_NOTICE)

    plain, with_name = ((TRUST_QUESTION_UNATTENDED, TRUST_QUESTION_UNATTENDED_WITH_INSTRUCTIONS)
                        if gate.mode == "unattended" else (TRUST_QUESTION, TRUST_QUESTION_WITH_INSTRUCTIONS))
    name = getattr(getattr(instructions, "state", None), "name", None)
    question = with_name.format(name=name) if isinstance(name, str) and name else plain
    answer = await gate.asker(_request(root, question))
    if getattr(answer, "allowed", False):
        # This question never shows the server list, so its Yes approves no server (R18): they
        # are shown and asked about at the next start on a terminal.
        trust.record_trust(root, True, unseen_executables=True)
        _instructions_call(instructions, "set_state", "yes")
        try:
            if trust.executables_snapshot(root / WORKSPACE_DIR_NAME):
                _say(notice, NEXT_START_REVIEW_NOTICE)
        except Exception:  # noqa: BLE001 - the yes is recorded; a reminder that cannot be worked out is not a reason to change the mode
            log.warning("could not list what this project's config runs", exc_info=True)
        return gate.mode
    trust.record_trust(root, False)
    _instructions_call(instructions, "decline")
    return _decline(gate, notice, DECLINED_NOTICE)


def _asks(gate: Any) -> bool:
    """``trusted`` and ``unattended`` are looser than the ``guarded`` a no gives and a project can set them: ask unless your own files vouch for the mode (none given: asks)."""
    mode = getattr(gate, "mode", None)
    return mode == TRUST_GATED_MODE or (
        mode in ("trusted", "unattended") and getattr(gate, "vouched_mode", None) not in ("trusted", "unattended"))


def _instructions_call(instructions: Any, method: str, *args: Any) -> None:
    """Tell the instructions handle what the one answer decided; never fail the answer.

    The handle's own methods do not raise, but this is the one place a trust decision meets a store
    that may be unwritable, so a failure is logged and the trust answer stands (T-11-35)."""
    if instructions is None:
        return
    try:
        getattr(instructions, method)(*args)
    except Exception:  # noqa: BLE001 - the trust answer outranks the instructions record
        log.warning("could not apply the trust answer to the project instructions", exc_info=True)


def _decline(gate: Any, notice: Any, template: str) -> str:
    if getattr(gate, "disposable", False) is True:
        return gate.mode
    gate.set_mode(UNTRUSTED_MODE)
    _say(notice, template.format(mode=UNTRUSTED_MODE))
    return gate.mode


def _say(notice: Any, text: str) -> None:
    log.info("workspace trust: %s", text)
    if notice is not None:
        notice(text)
