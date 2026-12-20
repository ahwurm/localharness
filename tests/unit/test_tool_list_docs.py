"""The docs for the tool list, `delegates` and a project's agent file say what the code does."""
from tests.unit.test_docs_convergence import _read, _swap, section

GATE = "## Human approval gate"
SECURITY_WORDS = (
    (GATE, "A call to a tool the agent does not hold is refused before the decision function and never runs"),
    (GATE, "replaces its role, and can narrow its `tools` and `delegates` and widen neither"),
)


def _flat(text: str | None) -> str:
    return " ".join((text or "").split())


def check_security_words(text: str) -> list[str]:
    return [f"SECURITY.md under {h!r} does not say {n}" for h, n in SECURITY_WORDS
            if n not in _flat(section(text, h))]


def test_security_words_live():
    assert check_security_words(_read("SECURITY.md")) == []


def test_security_words_bites():
    text = _read("SECURITY.md")
    for heading, needle in SECURITY_WORDS:
        assert check_security_words(_swap(text, needle, "x")) == [f"SECURITY.md under {heading!r} does not say {needle}"]
    assert len(check_security_words("## Nothing\n")) == len(SECURITY_WORDS)
