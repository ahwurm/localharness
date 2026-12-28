"""CruncherExecTool: a TRUSTED, restricted, cancellable Python exec for the cruncher capability.

Distinct from PythonExecTool (a general STATEFUL REPL): this is a STATELESS, sandboxed cell run in
a cancellable subprocess (spawn — fresh interpreter, no inherited globals) with:
  - restricted builtins: eval/exec/compile/input/__import__/open removed (the reference keeps
    __import__/open — insufficient); no `import` in-cell, so the safe stdlib is PRE-SEEDED instead;
  - RLIMIT_AS so a runaway allocation can't exhaust host memory (Windows has no such limit: there only
    the time cap bounds a cell);
  - an empty environment but for the agent-command marker, so no key or token of the harness's reaches it;
  - a per-cell wall-clock cap, and a kill of the subprocess and whatever it started on every way out,
    a cancelled turn included (#183).

The STRUCTURAL injection floor is `bind_clean_origin_bodies`, which REFUSES to expose an untrusted
(web/memory) handle: only CLEAN-ORIGIN bodies are ever bound into the namespace, so injected content
is data the verbs read, never code-bound. (The sandbox is defense-in-depth + a runaway bound, not an
escape-proof jail — CPython can't promise that; the floor is origin-gating, asserted deterministically.)
"""
from __future__ import annotations

import builtins as _builtins
import contextlib
import io
import json
import multiprocessing
import os
import threading
import traceback
from typing import Any

from localharness.core.run_folder import COMMIT_MARKER, command_env, current
from localharness.tools.base import Tool, ToolResult, ToolSchema

MAX_REPLY_CHARS = 1_000_000
MAX_REPLY_BYTES = 16 * MAX_REPLY_CHARS  # JSON spells one character in at most 12 bytes

# Reference _SAFE_BUILTINS nulls eval/exec/compile/input; we ADDITIONALLY drop __import__ + open
# (+ breakpoint). No imports in-cell — the safe stdlib is pre-seeded as names (see _SAFE_MODULES).
_BLOCKED_BUILTINS = frozenset({"eval", "exec", "compile", "input", "__import__", "open", "breakpoint"})

# Pure, non-IO, non-host stdlib pre-bound so joins/aggregation/index work WITHOUT `import`.
_SAFE_MODULES = ("re", "json", "math", "statistics", "itertools", "functools", "collections", "datetime")


class UntrustedHandleError(Exception):
    """Raised when a caller tries to bind an untrusted-origin handle into the trusted exec."""


def bind_clean_origin_bodies(store: Any, handles: list[str]) -> dict[str, str]:
    """Resolve granted handles to a namespace seed {h0,h1,…: body, "handles": {handle: body}},
    REFUSING any untrusted-origin handle (the structural floor — untrusted bytes never reach exec).
    Raises UntrustedHandleError on the first untrusted/unknown-origin handle."""
    seed: dict[str, Any] = {}
    mapping: dict[str, str] = {}
    for i, h in enumerate(handles):
        origin = store.origin(h)
        if origin != "trusted":
            raise UntrustedHandleError(
                f"refusing to bind handle {h!r} of origin {origin!r} into trusted exec — "
                "untrusted (web/memory) content is data the verbs read, never code-bound"
            )
        body = store.get(h)
        if body is None:
            continue
        seed[f"h{i}"] = body
        mapping[h] = body
    seed["handles"] = mapping
    return seed


def _safe_builtins() -> dict[str, Any]:
    return {n: getattr(_builtins, n) for n in dir(_builtins) if n not in _BLOCKED_BUILTINS}


def _child(code: str, seed: dict, mem_bytes: int, conn: Any, marker: str) -> None:
    """Subprocess entrypoint: cap address space, build a restricted namespace, exec, ship stdout."""
    if hasattr(os, "setsid"):
        os.setsid()  # its own process group, so the kill reaches what the cell started
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass  # RLIMIT unavailable on some platforms; the timeout still bounds the cell
    import importlib
    ns: dict[str, Any] = dict(seed)
    ns["__builtins__"] = _safe_builtins()
    for m in _SAFE_MODULES:
        try:
            ns[m] = importlib.import_module(m)
        except Exception:
            pass
    os.environ.clear()
    os.environ[COMMIT_MARKER] = marker
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<cruncher_exec>", "exec"), ns)  # noqa: S102 — restricted ns, clean-origin data
        _reply(conn, True, buf.getvalue() or "(no output)")
    except BaseException:  # noqa: BLE001 — a cell error (incl. MemoryError) is returned for self-correction
        _reply(conn, False, (buf.getvalue() + "\n" + traceback.format_exc()).strip())
    finally:
        conn.close()


def _reply(conn: Any, ok: bool, text: str) -> None:
    if len(text) > MAX_REPLY_CHARS:
        text = f"{text[:MAX_REPLY_CHARS]}\n[output cut: {len(text)} characters in all]"
    conn.send_bytes(json.dumps([ok, text]).encode())


def _recv(conn: Any, proc: Any, over: threading.Event) -> tuple[bool, str]:
    """Wait for the child's (ok, output); EOF means it died without sending (RLIMIT_AS/OOM kill).

    `over` ends the wait when the call does. EOF alone would not: on Windows a child killed while it
    was still loading leaves its end of the pipe open in this process."""
    try:
        while not conn.poll(0.1):
            if over.is_set():
                return False, ""
        ok, out = json.loads(conn.recv_bytes(MAX_REPLY_BYTES))  # JSON, never pickle: the child ran model code
        return bool(ok), str(out)
    except (EOFError, BrokenPipeError):
        return (False, f"[cruncher_exec subprocess exited (code {proc.exitcode}) without output "
                       "— likely hit the RLIMIT_AS memory cap]")
    except (OSError, ValueError) as exc:
        return (False, f"[cruncher_exec sent an answer that could not be read: {exc}]")


class CruncherExecTool(Tool):
    """Trusted, restricted, cancellable exec over a clean-origin cruncher's granted handle bodies.

    Stateless per call (each cell is a fresh sandboxed subprocess). Seeded ONLY with clean-origin
    bodies by the caller (via bind_clean_origin_bodies) — this tool never sees untrusted content."""

    timeout_s = 300.0  # outer floor; the authoritative cap is cell_timeout_s (enforced internally)

    def __init__(self, seed: dict[str, Any], cell_timeout_s: float = 30.0, mem_limit_mb: int = 512) -> None:
        self._seed = seed
        self._cell_timeout_s = float(cell_timeout_s)
        self._mem_bytes = int(mem_limit_mb) * 1024 * 1024

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="cruncher_exec",
            group="code",
            gate_family="code", ingest="none", host="safe", result_origin="trusted",
            description=(
                "Run restricted Python over your GRANTED handle bodies (clean-origin only) for "
                "joins/aggregation/index the verbs can't express. Bodies are pre-bound as h0, h1, … "
                "and a `handles` dict; re/json/math/statistics/itertools/functools/collections/datetime "
                "are pre-imported. No `import`, no file/network/eval. print() your result. Each cell is "
                "a fresh sandboxed subprocess, time- and memory-capped."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python to run over the bound handle bodies."},
                },
                "required": ["code"],
            },
            destructive=False,
            estimated_tokens=600,
        )

    async def _execute(self, code: str) -> ToolResult:
        import asyncio

        from localharness.tools.builtin.bash_tool import _kill_tree, _WindowsJob

        ctx = multiprocessing.get_context("spawn")  # fresh interpreter; no inherited parent globals
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        marker = command_env(current())[COMMIT_MARKER]
        proc = ctx.Process(target=_child, args=(code, self._seed, self._mem_bytes, child_conn, marker), daemon=True)
        job = _WindowsJob() if os.name == "nt" else None
        over = threading.Event()
        proc.start()
        if job is not None:
            job.assign(proc.pid)  # before the cell can run: the child is still loading
        child_conn.close()  # parent drops its write-end copy so recv() EOFs if the child dies
        try:
            ok, out = await asyncio.wait_for(
                asyncio.to_thread(_recv, parent_conn, proc, over), timeout=self._cell_timeout_s
            )
        except asyncio.TimeoutError:
            return ToolResult(
                output=f"[cruncher_exec timed out after {self._cell_timeout_s:g}s — cell killed, partial discarded]",
                success=True,
                truncated=True,
            )
        finally:
            # Do not close parent_conn here: the recv-thread may still be reading it; GC closes it after.
            over.set()
            await _kill_tree(proc, job)
            proc.kill()
            proc.join(5)
            if job is not None:
                job.close()
        parent_conn.close()
        # A cell error (traceback) is success=True so the model can read it and self-correct.
        return self.ok(out) if ok else ToolResult(output=out, success=True)
