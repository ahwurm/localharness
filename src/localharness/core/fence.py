"""The fence around project text: a per-process tag no file can predict, and the one rule that keeps text inside it."""
from __future__ import annotations

import secrets

# A file cannot predict the tag, and a file that learns it later (this process wrote it somewhere the
# model can read) has changed its own text, so the closing marker cannot be forged in advance.
TAG = secrets.token_hex(16)


# Kinds whose text a model server or a plugin wrote: a tag chosen after the text, every closing marker removed.
FRESH_KINDS = frozenset({"outside-content", "plugin-context"})


def fence_project_text(header: str, text: str, kind: str = "project-instructions") -> str:
    """The header, then the text between tagged markers, any line that closes the fence replaced; these kinds get a fresh tag per call and lose every occurrence of their closing marker."""
    outside = kind in FRESH_KINDS
    tag = secrets.token_hex(16) if outside else TAG
    opening = f"<{kind} {tag}>"
    closing = f"</{kind} {tag}>"
    if outside:
        text = text.replace(closing, "[closing marker removed]")
    lines = ("[closing marker removed]" if line.strip() == closing else line for line in text.splitlines())
    return "\n".join((header, opening, *lines, closing))
