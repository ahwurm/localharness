"""Git Bash's spellings of a folder, for the tests of where the gate and the file tools read a path.

An importable helper module, like tests/unit/git_support.py: pytest collects nothing from it.

    from tests.unit.git_bash_support import spelled
"""
import tempfile
from pathlib import Path

import pytest


def spelled(folder: Path, spelling: str) -> str:
    """`folder` (absolute, resolved) written in `spelling`: `C:/` as Windows writes it; `/tmp/` below the temp
    folder (skips the test when the folder is not there); `~/` for the home itself, as `~`; any other spelling
    ends in its drive letter, as Git Bash writes a drive (`/c/`, `/C/`, `/proc/cygdrive/c/`, `/tmp/../c/`), and
    the folder's drive is put there in that letter's case."""
    text = folder.as_posix()
    if spelling == "/tmp/":
        try:
            return "/tmp/" + folder.relative_to(Path(tempfile.gettempdir()).resolve()).as_posix()
        except ValueError:
            pytest.skip("the test folder is not under the temp folder")
    if spelling == "~/":
        return "~"
    if spelling == "C:/":
        return text
    drive = text[0].upper() if spelling[-2].isupper() else text[0].lower()
    return f"{spelling[:-2]}{drive}{text[2:]}"
