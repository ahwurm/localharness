"""MEMORY.md file manager for LocalHarness agents."""
import os
from datetime import datetime, timezone
from pathlib import Path

from localharness.core.content import MAX_REFERENCE_BYTES
from localharness.core.private_files import READ_CAP, atomic_write_text, read_capped_text

VALID_WRITABLE_SECTIONS = frozenset({"working_notes", "learned_behaviors"})

_UNTOUCHED = ", so it is neither read nor rewritten"
_NOT_LOADED = ", so it is not loaded into the prompt"

_SECTION_HEADINGS = {
    "identity": "Identity",
    "persistent_facts": "Persistent Facts",
    "working_notes": "Working Notes",
    "learned_behaviors": "Learned Behaviors",
    "session_history": "Session History",
}


class MarkdownMemory:
    """
    MEMORY.md file manager.

    Parses the markdown file into named sections for selective update.
    Section boundaries are defined by ## headings.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def exists(self) -> bool:
        return self._path.exists()

    def read(self) -> str:
        """The content the prompt may inline: empty when the file is absent, refused or over `MAX_REFERENCE_BYTES`."""
        effect = _UNTOUCHED if self._path.is_symlink() else _NOT_LOADED  # a link is said in the rewriters' words, so it is said once
        return read_capped_text(self._path, MAX_REFERENCE_BYTES, effect=effect) or ""

    def _read_to_rewrite(self) -> str | None:
        """A bad byte raises, so it is never written back as U+FFFD."""
        return read_capped_text(self._path, READ_CAP, effect=_UNTOUCHED, errors="strict")

    def get_section(self, section_slug: str) -> str:
        """
        Extract content of a named section by slug.
        Returns empty string if section not found or file doesn't exist.
        """
        heading = _SECTION_HEADINGS.get(section_slug)
        if heading is None:
            return ""
        content = self.read()
        if not content:
            return ""
        return _extract_section(content, heading)

    def update_section(self, section_slug: str, content: str) -> None:
        """
        Replace content of a named section in place.

        Raises:
            ValueError: If section_slug not in VALID_WRITABLE_SECTIONS.
            FileNotFoundError: If the markdown file does not exist.
        """
        if section_slug not in VALID_WRITABLE_SECTIONS:
            raise ValueError(
                f"Section {section_slug!r} is not writable. "
                f"Valid: {sorted(VALID_WRITABLE_SECTIONS)}"
            )
        current = self._read_to_rewrite()
        if current is None:
            raise FileNotFoundError(f"MEMORY.md not found: {self._path}")
        heading = _SECTION_HEADINGS[section_slug]
        updated = _replace_section(current, heading, content)
        atomic_write_text(self._path, updated)

    def regenerate(
        self,
        agent_id: str,
        agent_name: str,
        role: str,
        facts_text: str,
        session_entry: str | None,
    ) -> None:
        """
        Rewrite the file, preserving working_notes and learned_behaviors verbatim.
        Creates the file if it does not exist.
        """
        # Preserve mutable sections from existing file
        existing = self._read_to_rewrite()
        if existing is None and os.path.lexists(self._path):
            return  # refused and said so: it mirrors the database, so what is there is not replaced
        existing = existing or ""
        existing_working_notes = _extract_section(existing, "Working Notes")
        existing_learned_behaviors = _extract_section(existing, "Learned Behaviors")
        existing_session_lines = _extract_section(existing, "Session History")

        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        working_notes = existing_working_notes or "(No working notes yet.)"
        learned_behaviors = existing_learned_behaviors or "(No learned behaviors yet.)"
        facts_body = facts_text if facts_text.strip() else "(No facts recorded yet.)"

        # Build session history: prepend new entry
        if session_entry:
            if existing_session_lines:
                session_body = session_entry + "\n" + existing_session_lines
            else:
                session_body = session_entry
        else:
            # No placeholder: an empty machine-regenerated section is honest — the injected
            # index suppresses the shelf when no real entry exists (1fbdf6b). empty=empty.
            session_body = existing_session_lines

        new_content = (
            f"# Memory: {agent_name}\n\n"
            f"Last updated: {now}\n"
            f"Agent ID: {agent_id}\n\n"
            f"## Identity\n\n"
            f"{role}\n\n"
            f"## Persistent Facts\n\n"
            f"{facts_body}\n\n"
            f"## Working Notes\n\n"
            f"{working_notes}\n\n"
            f"## Learned Behaviors\n\n"
            f"{learned_behaviors}\n\n"
            f"## Session History\n\n"
            f"{session_body}\n"
        )

        atomic_write_text(self._path, new_content)


# --- Internal helpers ---

def _extract_section(content: str, heading: str) -> str:
    """Extract text between ## heading and next ## heading (or EOF). Strip whitespace."""
    marker = f"## {heading}"
    start = content.find(marker)
    if start == -1:
        return ""
    # Find end of heading line
    body_start = content.find("\n", start)
    if body_start == -1:
        return ""
    body_start += 1  # skip newline after heading

    # Find next ## heading
    next_section = content.find("\n## ", body_start)
    if next_section == -1:
        body = content[body_start:]
    else:
        body = content[body_start:next_section]
    return body.strip()


def _replace_section(content: str, heading: str, new_body: str) -> str:
    """Replace the body of a named ## section with new_body."""
    marker = f"## {heading}"
    start = content.find(marker)
    if start == -1:
        # Section not found — append it
        return content.rstrip() + f"\n\n{marker}\n\n{new_body}\n"

    body_start = content.find("\n", start)
    if body_start == -1:
        return content + f"\n\n{new_body}\n"
    body_start += 1

    next_section = content.find("\n## ", body_start)
    if next_section == -1:
        after = ""
        before = content[:body_start]
    else:
        after = content[next_section:]
        before = content[:body_start]

    return before + new_body.strip() + "\n" + after
