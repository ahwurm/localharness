"""The locked-paths workflow starts on a public repository and reads nothing it should not."""
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "locked-paths.yml"


def _load() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_triggers_on_pull_request_not_pull_request_target():
    # PyYAML reads the bare key `on` as the boolean True.
    triggers = _load()[True]
    assert "pull_request" in triggers
    assert "pull_request_target" not in triggers


def test_token_is_read_only_on_pull_requests():
    assert _load()["permissions"] == {"pull-requests": "read"}


def test_no_step_checks_out_code():
    steps = [s for job in _load()["jobs"].values() for s in job["steps"]]
    assert steps
    assert not [s for s in steps if str(s.get("uses", "")).startswith("actions/checkout")]
