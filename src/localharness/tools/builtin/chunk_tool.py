"""ChunkTool: split a (possibly GRANTED) over-window body into smaller addressable handles.

The R7/R8 navigation verb for J3: a body too large for one window is split into contiguous,
LOSSLESS pieces ("".join(pieces) == body), each retained in the agent's ContentStore under its own
handle. Origin taint is STICKY — a chunk of an untrusted page stays untrusted (derived_from) — so a
chunk can never relaunder attacker bytes into a trusted exec. The cruncher reads each piece by handle
(tool_result_get) and processes it independently, then combines — over-window reduce without ever
holding the whole body in one window."""
from localharness.agent.context import ContentStore
from localharness.core.artifacts import clean_then_mask
from localharness.core.sanitize import one_line
from localharness.tools.base import Tool, ToolResult, ToolSchema

_DEFAULT_MAX_CHARS = 12_000


def split_lossless(body: str, max_chars: int) -> list[str]:
    """Split `body` into contiguous pieces each ≤ max_chars, cutting at the most STRUCTURAL boundary
    available so a fact is not severed from its label / column-header / row / footnote. LOSSLESS:
    "".join(split_lossless(b, n)) == b for any b, n≥1 — pieces are adjacent slices, nothing dropped or
    duplicated; only the CUT POSITION is chosen. Boundary preference inside the window, highest first:
      1) a blank line (paragraph / section / table-block boundary) — keeps a table or financial
         statement whole instead of stranding its data rows from their header;
      2) a single newline (line boundary) — never cuts mid-line;
      3) a hard char cut (only when a single block alone already exceeds max_chars).
    Plain fixed-char cutting (the prior behavior) ranks WORST for a no-missed-facts bar — it severs a
    value from its column header. Block-boundary splitting is the cheap structural fix the evidence
    favors (structural ≈ semantic on factoid QA, far cheaper than embedding clustering); it strictly
    dominates the old line-cut (same losslessness, never a worse boundary)."""
    if max_chars < 1:
        max_chars = 1
    pieces: list[str] = []
    i, n = 0, len(body)
    while i < n:
        end = min(i + max_chars, n)
        if end < n:
            # Prefer a blank-line (block) boundary within (i, end]; "\n\n" rfind returns the first
            # newline of the pair — cut AFTER it so the blank line opens the NEXT piece (still adjacent,
            # nothing dropped). Fall back to any newline, then to the hard char cut.
            para = body.rfind("\n\n", i + 1, end)
            if para != -1:
                end = para + 1
            else:
                nl = body.rfind("\n", i + 1, end)  # back up to a newline for a cleaner cut (keeps it)
                if nl != -1:
                    end = nl + 1
        pieces.append(body[i:end])
        i = end
    return pieces


class ChunkTool(Tool):
    """Split a large retained/granted body into smaller handles for over-window processing."""

    def __init__(self, store: ContentStore | None = None) -> None:
        self._store = store if store is not None else ContentStore()

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="chunk",
            group="fs.read",
            gate_family="allow", ingest="none", host="safe", result_origin="untrusted",
            description=(
                "Split a large body you hold as a handle (an eviction-stub id, a 'pg-N' page, or a "
                "granted handle) into smaller numbered pieces, each retained under its own handle. "
                "Use when a body is too big to read in one go: chunk it, then read each piece with "
                "tool_result_get('<handle>'), summarize each independently, and combine. Pieces "
                "reconstruct the original exactly; origin taint is preserved."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Handle/alias of the body to split."},
                    "max_chars": {
                        "type": "integer",
                        "description": f"Max characters per piece (default {_DEFAULT_MAX_CHARS}).",
                    },
                },
                "required": ["id"],
            },
            destructive=False,
            estimated_tokens=500,
        )

    def _begins(self, piece: str) -> str:
        """The piece's first line that is not blank, as the end of its line in the list."""
        lines = map(one_line, clean_then_mask(piece, self._store._mask or str).split("\n"))
        return next((f" begins: {line[:80]}" for line in lines if line), "")

    async def _execute(self, id: str, max_chars: int | None = None) -> ToolResult:
        body = self._store.get(id)
        if body is None:
            return self.err(
                f"No content found for handle '{id}' (not retained, not granted, or aged out).",
                error_type="not_found",
            )
        size = int(max_chars) if max_chars else _DEFAULT_MAX_CHARS
        pieces = split_lossless(body, size)
        origin = self._store.origin(id) or "trusted"
        # Retain each piece under its own handle; derived_from=id makes taint sticky (untrusted
        # source -> untrusted chunk), so a chunk can never relaunder into a trusted exec.
        handles = [self._store.put(p, derived_from=id) for p in pieces]
        lines = "\n".join(f"  piece {i}: {h}  (~{len(pieces[i])} chars){self._begins(pieces[i])}" for i, h in enumerate(handles))
        return self.ok(
            f"[chunked '{id}' into {len(handles)} piece(s) of ≤{size} chars — origin {origin}]\n"
            f"{lines}\n"
            f"Read each full piece with tool_result_get('<handle>'). Process pieces independently, "
            f"then combine your per-piece findings into the final answer.",
            chunk_handles=handles,
            origin=origin,
            paths=[src] if (src := self._store.source(id)) else [],
        )
