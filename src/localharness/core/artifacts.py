"""Where a plugin's artifacts live and what they are called — both decided by core."""
from __future__ import annotations

import secrets
from datetime import datetime, timezone
from pathlib import Path

from localharness.core.events import TYPES, ArtifactRef
from localharness.plugins.api import PLUGIN_NAME_RE

ARTIFACTS_DIR_NAME = "artifacts"


def artifact_root(state_dir: Path, plugin: str) -> Path:
    """`<state_dir>/artifacts/<plugin>/` — the ONLY place a plugin's artifacts may live. A plugin
    opts in with `Plugin.wants_artifacts` and never chooses this path; `plugin` must be a plugin
    name, so the root cannot leave the artifacts directory."""
    if not PLUGIN_NAME_RE.fullmatch(plugin):
        raise ValueError(f"{plugin!r} is not a plugin name")
    return Path(state_dir) / ARTIFACTS_DIR_NAME / plugin


def mint_artifact_id(now: datetime | None = None) -> str:
    """A fresh id in the one core-owned shape: `art-YYYYMMDD-HHMMSS-<6 hex>`, UTC by default."""
    return f"art-{now or datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def type_for(suffix: str) -> tuple[str, str, str] | None:
    """The row `suffix` names, as (mime, kind, suffix): any letter case, and `.jpeg` for `.jpg`."""
    wanted = ".jpg" if suffix.lower() == ".jpeg" else suffix.lower()
    return next(((mime, kind, own) for mime, (kind, own) in TYPES.items() if own == wanted), None)


def sniff_mime(data: bytes) -> str | None:
    """The picture type the first bytes show, or None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def bytes_match(mime: str, data: bytes) -> bool:
    """Whether `data` may be stored or sent as `mime`: only a picture's bytes are checked."""
    return TYPES[mime][0] != "image" or sniff_mime(data) == mime


def write_artifact(root: Path, plugin: str, data: bytes, mime: str) -> ArtifactRef:
    """Write `data` as one new file `<id><suffix>` under `root` (created if missing) and return its
    reference. A mime off the allowlist, or a bad plugin name, raises ValueError before anything is
    written; an existing file is never overwritten (FileExistsError)."""
    if mime not in TYPES:
        raise ValueError(f"artifact mime {mime!r} is not allowed — only {', '.join(TYPES)}")
    kind, suffix = TYPES[mime]
    ref = ArtifactRef(plugin=plugin, kind=kind, id=mint_artifact_id(), mime=mime)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{ref.id}{suffix}").open("xb") as fh:
        fh.write(data)
    return ref
