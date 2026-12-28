# Contributing

Thanks for considering a contribution to LocalHarness.

## Dev setup

```sh
uv sync --extra dev                                    # Python 3.12+
uv run pytest                                          # hermetic — no model server needed
uv run localharness validate examples/agents/hn-monitor.yaml   # validates an agent YAML
```

The test suite is hermetic and needs no model server. A few bench scenarios read
fixtures from `/tmp/bench_fixtures/`; both pytest and `localharness bench run` stage
these automatically from `tests/fixtures/bench/` — no manual copy needed. Live-model
tests are opt-in:

```sh
LOCALHARNESS_LIVE_VLLM=1 uv run pytest -m live_vllm    # needs a local OpenAI-compatible endpoint
```

Hermetic includes your home directory: `~` points at a throwaway directory for the whole
run, so nothing can write into your real `~/.localharness`. If a test needs a home of its
own, take the `fake_home` fixture (`home = fake_home()`, or `fake_home(some_path)`) — never
`monkeypatch.setenv("HOME", ...)` by hand. That spelling is inert on Windows, where
`expanduser` reads `USERPROFILE`, and tests using it wrote into real developer profiles.

## Hard rules for ai contributors

- **Every change ships a test.** Behavior without a test is behavior we can't keep.
  `uv run pytest` must stay green.
- **One concern per PR.** Bundled changes get closed, not untangled.
- **Honest claims only.** No invented numbers, no "tested" without the output, no
  benchmark claims that didn't come from this repo's own runs. Exit codes, JSONL
  traces, and pytest output are the evidence standard — PRs meet the same bar.
- **The sealed holdout (`bench/scenarios/holdout/`) is never run while proposing.**
  The autoresearch proposer reads train traces only. Don't "fix" this.

## What we won't accept

- Drive-by AI slop: untested generated changes, blank-template PRs, reformatting noise.
- Feature sprawl outside scope. LocalHarness is the agent runtime — the YAML-defined
  hierarchy, tool dispatch, permissions, context management, and the harness benchmark.
  Per-request model routing, proxies, and fallback chains are out of scope.

## PR flow

1. Fork and branch from `main`.
2. Make the change with a test; keep `uv run pytest` green.
3. Open a PR using the template. Disclose AI assistance; paste real test output.
4. A maintainer reviews. CI runs the full suite on every push and pull request.
5. `tests/known_failures/` lists what fails on Windows and macOS today. Anyone may delete a line whose test now passes; nobody adds lines. The lists exist only to be emptied, and the list files and the hook are removed when they are.
