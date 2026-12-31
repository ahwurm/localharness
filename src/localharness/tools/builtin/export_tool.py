"""ExportTool: store a copy of a project file for the person, or say in one sentence why not."""
import asyncio
import codecs
import os
from collections.abc import Callable
from pathlib import Path

from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import GateSettings
from localharness.agent.verdict import AGENTS_SKILLS, GateContext, _below_config_folder
from localharness.config.paths import WORKSPACE_DIR_NAME
from localharness.core.artifacts import (
    EXPORTABLE, MAX_ARTIFACT_BYTES, artifact_root, bytes_match, format_size, read_bounded, type_for, write_artifact)
from localharness.core.masking import MIN_VALUE_CHARS, UNCHECKED, Masker
from localharness.core.run_folder import TMP_DIR
from localharness.orchestrator.task_flow.filer import open_beneath
from localharness.plugins.api import CORE_PRODUCER
from localharness.tools.base import Tool, ToolResult, ToolSchema, UnsupportedPath
from localharness.tools.builtin.paths import resolve_user_path, user_path
from localharness.tools.secret_files import is_secret

_TELL = "tell the person, and do not copy, rename, or pack it to export it."
_MISSING = "there is no file at {}."
# UTF-32's little-endian mark starts with UTF-16's
_MARKS = ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
          (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))


class _NotExported(Exception):
    pass


def _place(path: str, full: Path, ctx: GateContext) -> Path:
    """The project folder `full` is a regular file of."""
    if not full.exists():
        raise _NotExported(_MISSING.format(full))
    if ctx.boundary is None:
        raise _NotExported(f"this session has no project folder; tell the person the path is {full} and that exporting "
                           "needs localharness started inside a project folder.")
    if not full.is_relative_to(ctx.boundary) or (
            ctx.run is not None and full.is_relative_to((ctx.run / TMP_DIR).resolve())):
        raise _NotExported(f"{full} is a temporary file or outside the project folder {ctx.boundary}; if you wrote it, "
                           "write it in the project (not in a temporary folder) and export that; otherwise tell the "
                           "person where it is.")
    if not full.is_file():
        raise _NotExported(f"{path} is a folder or not a regular file; export the files they asked for, one at a time.")
    return ctx.boundary


def _check_path(full: Path, written: Path, ctx: GateContext, settings: GateSettings) -> None:
    scratch = ctx.scratch.resolve() if ctx.scratch is not None else None
    in_scratch = scratch is not None and full.is_relative_to(scratch)
    parts = {part.casefold() for part in (full.relative_to(scratch) if in_scratch else full).parts}
    if any(is_secret(p, settings, p.anchor) for p in (full, written)):  # the secret name can be the link's own
        raise _NotExported(f"{full} is a secret file; {_TELL}")
    if ".git" in parts:
        raise _NotExported(f"{full} is in a .git folder; {_TELL}")
    if parts & {WORKSPACE_DIR_NAME, AGENTS_SKILLS[0]} or (not in_scratch and _below_config_folder(full, ctx) is not None):
        raise _NotExported(f"{full} is one of the harness's own files; if it is a stored artifact the person already "
                           "has it, so for a new version export the file it was made from; otherwise tell the person "
                           "where it is.")


def _check_text(full: Path, data: bytes, masker: Masker | None) -> None:
    text = data.decode(next((name for mark, name in _MARKS if data.startswith(mark)), "utf-8-sig"), "replace")
    text = text.replace("\r\n", "\n")  # the masker's held values have LF line ends
    try:
        masker.refresh()
        masked = masker.text(text, MIN_VALUE_CHARS)
    except Exception:  # noqa: BLE001 — no masker, or one that fails: nothing was checked
        masked = UNCHECKED
    if masked == UNCHECKED:
        raise _NotExported(f"{full} could not be checked for secrets; {_TELL}")
    if masked != text:
        raise _NotExported(f"{full} holds a value the harness masks as secret; {_TELL}")


class ExportTool(Tool):
    def __init__(self, masker: Masker | None, state_dir: Path, gate: Callable[[], PermissionGate]) -> None:
        self._masker, self._state_dir, self._gate = masker, state_dir, gate

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="export",
            group="artifact",
            gate_family=None, ingest="none", host="safe", result_origin="trusted",
            description=(
                "Export a file so the person gets its original bytes to open or download. Call it when the person "
                "asked for that file or report: a report or export they asked you to make, or a file they ask you "
                f"to send, share, or download. Do not call it for any other file. It takes {EXPORTABLE} files inside "
                "the project folder. The copy does not change when the file changes: export again after an edit."
            ),
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "The file to export."}},
                "required": ["path"],
            },
            destructive=True,
        )

    async def _execute(self, path: str) -> ToolResult:
        try:
            full = resolve_user_path(path)
        except UnsupportedPath:
            raise
        except (OSError, RuntimeError, ValueError):
            return self.err(f"Not exported: {_MISSING.format(path)}")
        written = Path(os.path.abspath(Path(user_path(path)).expanduser()))
        gate = self._gate()
        ctx = gate.context()
        try:
            boundary = _place(path, full, ctx)
            await asyncio.to_thread(self._store, full, written, boundary, ctx, gate.settings)
        except _NotExported as why:
            return self.err(f"Not exported: {why}")
        except (OSError, ValueError) as e:
            return self.err(f"Not exported: {path} could not be read or written ({e}); tell the person where it is.")
        return self.ok(f"Exported {full}. To change it, edit that file and export again.")

    def _store(self, full: Path, written: Path, boundary: Path, ctx: GateContext, settings: GateSettings) -> None:
        _check_path(full, written, ctx, settings)
        if (row := type_for(full.suffix)) is None:
            raise _NotExported(f"{full} is not a kind that can be exported ({EXPORTABLE}); tell the person where it is, "
                               "and do not rename it to export it.")
        mime = row[0]
        data = read_bounded(open_beneath(boundary, full.relative_to(boundary).parts))
        if len(data) > MAX_ARTIFACT_BYTES:
            raise _NotExported(f"{full} is larger than {format_size(MAX_ARTIFACT_BYTES)}; tell the person where it is, "
                               "and do not pack or split it to export it.")
        if not bytes_match(mime, data):
            raise _NotExported(f"{full} is named as {mime} but its bytes are not; if its real type is PNG, JPEG, or WebP "
                               "give it that suffix, else tell the person where it is.")
        _check_text(full, data, self._masker)
        write_artifact(artifact_root(self._state_dir, CORE_PRODUCER), CORE_PRODUCER, data, mime)
