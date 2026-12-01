"""The mcpServers JSON shape as agent-file entries: the parser the trust path needs, with no MCP SDK behind it."""
import itertools
import json
import re
from typing import Any

from localharness.core.sanitize import one_line

_HTTP_TYPES = ("http", "streamable-http", "streamable_http")
MAX_SERVER_NAME = 64
MAX_SERVERS = 64


def _encodable(text: str) -> str:
    return text.encode("utf-8", "replace").decode("utf-8")


def _server_entry(name: str, entry: Any) -> dict | str:
    """One mcpServers entry as an agent-file entry, or the reason it cannot run."""
    try:
        json.dumps([name, entry], ensure_ascii=False).encode("utf-8")
    except (UnicodeEncodeError, RecursionError, ValueError):
        return "carries text that cannot be encoded; fix the entry"
    if not name or len(name) > MAX_SERVER_NAME or not re.search(r"[A-Za-z0-9]", name):
        return f"name must be 1 to {MAX_SERVER_NAME} characters with a letter or digit; rename the entry"
    if not isinstance(entry, dict):
        return "is not a JSON object; fix the entry"
    if "oauth" in entry:
        return "needs sign-in (OAuth); use its API-key form"
    if entry.get("disabled") is True:
        return "is marked disabled, so it is not started; remove disabled to use it"
    if "cwd" in entry:
        return "cwd is not supported; start it from a command that changes folder first"
    kind = entry.get("type")
    if kind is not None and kind not in (*_HTTP_TYPES, "stdio"):
        return f"transport {_encodable(one_line(str(kind)))[:32]} is not supported; use its http form if it has one"
    http = kind in _HTTP_TYPES or (kind is None and not entry.get("command") and bool(entry.get("url")))
    target = entry.get("url" if http else "command")
    if not isinstance(target, str) or not target:
        return "names no command or url; add one"
    out: dict = {"name": name, "transport": "streamable_http" if http else "stdio",
                 "url" if http else "command": target}
    args = entry.get("args")
    if not http and args is not None:
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            return "args must be a list of text; fix the entry"
        if args:
            out["args"] = args
    key = "headers" if http else "env"
    pairs = entry.get(key)
    if pairs is not None:
        if not isinstance(pairs, dict):
            return "env and headers must map names to text; fix the entry"
        if (bad := next(((k, v) for k, v in pairs.items() if not isinstance(v, str)), None)) is not None:
            return f"{'header' if http else 'env'} {one_line(str(bad[0]))[:32]} is {json.dumps(bad[1])[:20]}, not text; put its value in quotes"
        if pairs:
            out[key] = dict(pairs)
    return out


def parse_mcp_servers(text: str) -> tuple[list[dict], list[tuple[str, str]]]:
    """The mcpServers JSON shape, wrapped or flat, as agent-file entries and the (name, reason) of each entry that cannot run."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return [], [("", f"not valid JSON ({exc.msg}, line {exc.lineno})")]
    except (ValueError, RecursionError):
        return [], [("", "not valid JSON (unreadable)")]
    if not isinstance(data, dict):
        return [], [("", "not a JSON object")]
    if isinstance(data.get("mcpServers"), dict):
        data = data["mcpServers"]
    servers: list[dict] = []
    skipped: list[tuple[str, str]] = []
    for name, entry in itertools.islice(data.items(), MAX_SERVERS):
        built = _server_entry(name, entry)
        if isinstance(built, dict):
            servers.append(built)
        else:
            skipped.append((_encodable(one_line(str(name)))[:MAX_SERVER_NAME], built))
    if (more := len(data) - MAX_SERVERS) > 0:
        skipped.append((f"{more} more servers", f"not read; a file may name at most {MAX_SERVERS}"))
    return servers, skipped


VAR_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
