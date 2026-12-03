"""The setup skill is run by other people's agents with shell access, so its bytes are pinned."""
from __future__ import annotations

import hashlib
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2] / "skills"
PINNED = {
    "localharness-setup/SKILL.md": "30d278dd8ef0b5cf1ceb93a8ec9df1b600d198f1f93fa6fc6e5950bad596c113",
}


def _files() -> dict[str, Path]:
    return {p.relative_to(SKILLS).as_posix(): p for p in SKILLS.rglob("*") if p.is_file()}


def test_nothing_sits_beside_the_pinned_files():
    found = set(_files())
    assert found == set(PINNED), f"extra: {sorted(found - set(PINNED))}; missing: {sorted(set(PINNED) - found)}"


def test_each_file_matches_its_pinned_hash():
    changed = {rel: h for rel, p in _files().items() if (h := hashlib.sha256(p.read_bytes()).hexdigest()) != PINNED.get(rel)}
    assert not changed, "re-pinning is the owner's deliberate act:\n" + "\n".join(f"{r}: {h}" for r, h in changed.items())


def test_every_character_is_printable_ascii_or_a_newline():
    for rel, path in _files().items():
        bad = [(i, b) for i, b in enumerate(path.read_bytes()) if b != 0x0A and not 0x20 <= b <= 0x7E]
        assert not bad, f"{rel}: byte offset and value {bad[:5]}"
