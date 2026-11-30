"""Routing gate: how often the coding agent's first delegation names the right MCP server's agent."""

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from localharness.bench.askrate import read_events

PASS_AT = 18
BOTH = ("context7", "exa")
NOT_RUN = "not run"
DEFAULT_PROMPTS = Path("bench/routing/prompts.yaml")


@dataclass(frozen=True)
class Prompt:
    text: str
    agent: str | None


def load_prompts(path: Path) -> list[Prompt]:
    return [Prompt(p["text"], p["agent"]) for p in yaml.safe_load(path.read_text(encoding="utf-8"))["prompts"]]


def first_delegations(events: Iterable[dict]) -> dict[str, str | None]:
    """Per typed prompt, the agent the root's first `agent` call named, or None when it made none."""
    firsts: dict[str, str | None] = {}
    open_turn: str | None = None
    for event in events:
        if event.get("parent_id") is not None:
            continue
        if event.get("event_type") == "UserMessage":
            text = str(event.get("content", "")).strip()
            open_turn = None if text in firsts else text
            firsts.setdefault(text, None)
        elif (
            open_turn is not None
            and event.get("event_type") == "Action"
            and event.get("action_type") == "tool_call"
            and event.get("tool_name") == "agent"
        ):
            params = event.get("tool_params") or {}
            firsts[open_turn] = str(params.get("agent_id", "")).replace("_", "-")
            open_turn = None
    return firsts


def score(prompts: Iterable[Prompt], firsts: dict[str, str | None]) -> list[tuple[Prompt, str | None, bool]]:
    rows = []
    for p in prompts:
        got = firsts.get(p.text.strip(), NOT_RUN)
        rows.append((p, got, got == p.agent))
    return rows


def render(rows: list[tuple[Prompt, str | None, bool]], loaded: tuple[str, ...]) -> tuple[str, bool]:
    lines = [
        f"{'ok  ' if right else 'MISS'} {p.text[:70]} -> {got or 'no delegation'} (want {p.agent or 'no delegation'})"
        for p, got, right in rows
    ]
    n = sum(right for _, _, right in rows)
    both = set(loaded) == set(BOTH)
    passed = both and n >= PASS_AT
    verdict = f"routing: {n} of {len(rows)} right first try with {', '.join(loaded)} loaded: "
    if passed:
        verdict += "pass."
    elif both:
        verdict += f"below {PASS_AT}; the fix is the agent's description and delegation hint."
    else:
        verdict += "reported only; the pass needs context7 and exa loaded."
    generic = f"web-researcher first: {sum(got == 'web-researcher' for _, got, _ in rows)}"
    return "\n".join([*lines, generic, verdict]), passed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="routing", description=__doc__)
    ap.add_argument("sessions", nargs="+", type=Path, help="session JSONL files or folders")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--loaded", default=",".join(BOTH))
    args = ap.parse_args(argv)
    files = [f for s in args.sessions for f in (sorted(s.rglob("*.jsonl")) if s.is_dir() else [s])]
    firsts: dict[str, str | None] = {}
    for f in files:
        for text, agent in first_delegations(read_events(f)).items():
            firsts.setdefault(text, agent)
    text, passed = render(score(load_prompts(args.prompts), firsts), tuple(args.loaded.split(",")))
    print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
