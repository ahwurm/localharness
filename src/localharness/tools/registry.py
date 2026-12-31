"""ToolRegistry: scope resolution, Pydantic dispatch, and hook integration."""
import difflib
import functools
import logging
import time
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ValidationError, create_model
from pydantic.fields import FieldInfo

if TYPE_CHECKING:
    from localharness.core.masking import Masker

from localharness.tools.base import GateFamily, StoreBound, StoreReleasing, Tool, ToolProtocol, ToolResult, ToolSchema, ToolVetoed
from localharness.tools.capabilities import (
    IngestViaExecError,
    MCPIsolationError,
    assert_mcp_isolation,
    assert_no_coresidence,
    assert_no_ingest_via_exec,
    floor_enabled,
    ingests_untrusted,
    is_exec,
    mcp_agent_id,
)

_MASK_REFUSAL = (
    "That text holds a masked value, which stands for a secret in the person's file. Write the name "
    "instead and read the value in the shell, for example `set -a; . ./.env` and then `$NAME`."
)


_WRITTEN_STUB_REFUSAL = (
    "That is the stub of a body already written, not the body. Do not write it again: read the file, "
    "or call tool_result_get for the body."
)


_MASK_UNCHECKED = "This result could not be checked for secrets, so it is withheld."


def _strings(node: Any) -> Iterator[str]:
    """Every string in a tool call's arguments, whatever holds it."""
    if isinstance(node, dict):
        node = [*node, *node.values()]
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _strings(item)
    else:
        yield str(node)


def _refuse_a_written_mask(masker: "Masker") -> Callable:
    """Refuse a masked value written back, and in any tool's argument the stub of a body already written."""
    from localharness.core.artifacts import WRITTEN_STUB_RE  # at module level this is a cycle

    def hook(*, name: str, arguments: dict[str, Any], **_: Any) -> None:
        if any(map(WRITTEN_STUB_RE.search, _strings(arguments))):
            raise ToolVetoed(_WRITTEN_STUB_REFUSAL)
        if name not in ("edit", "write", "bash_exec", "python_exec"):
            return
        try:
            held = masker.holds_mask(arguments)
        except Exception:
            raise ToolVetoed(_MASK_UNCHECKED) from None
        if held:
            raise ToolVetoed(_MASK_REFUSAL)

    return hook


_JSON_SCHEMA_TYPE_MAP: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _build_validator_model(tool_name: str, parameters: dict[str, Any]) -> type[BaseModel]:
    """Build a dynamic Pydantic model from a JSON Schema object."""
    properties = parameters.get("properties", {})
    required_fields = set(parameters.get("required", []))
    field_definitions: dict[str, Any] = {}

    for field_name, field_schema in properties.items():
        json_type = field_schema.get("type", "string")
        # A JSON-schema type union (["string", "integer", ...]) accepts any of them.
        py_type = _JSON_SCHEMA_TYPE_MAP.get(json_type, Any) if isinstance(json_type, str) else Any
        default = field_schema.get("default", ...)
        is_required = field_name in required_fields
        if not is_required and default is ...:
            default = None
            py_type = py_type | None  # type: ignore[operator]

        field_definitions[field_name] = (
            py_type,
            FieldInfo(default=default, description=field_schema.get("description", "")),
        )

    return create_model(f"_{tool_name}_Args", **field_definitions)


def _hold_to_limits(arguments: dict[str, Any], parameters: dict[str, Any]) -> list[str]:
    """Hold a call's arguments to the limits its schema declares, and say what moved (#185).

    A number outside `minimum`/`maximum` moves to the nearest one, because refusing it would cost a
    whole model turn. A value outside an `enum`, or NaN, has no nearest one and raises ValueError."""
    moved = []
    for name, declared in parameters.get("properties", {}).items():
        value = arguments.get(name)
        if value is None:
            continue
        if (allowed := declared.get("enum")) and value not in allowed:
            raise ValueError(f"{name}: {value!r} is not one of {', '.join(repr(a) for a in allowed)}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value != value:
            raise ValueError(f"{name}: NaN is not a number it can use")
        held = min(max(value, declared.get("minimum", value)), declared.get("maximum", value))
        if held != value:
            arguments[name] = held
            moved.append(f"[{name} moved from {value:g} to {held:g}, its limit]")
    return moved


def _bare_name(entry: str) -> str:
    """An allowed-list entry's TOOL name: `mcp:TOOL` and `plugin:PLUGIN.TOOL` strip to TOOL."""
    from localharness.bench.schema import parse_tool_name
    try:
        return parse_tool_name(entry)[1]
    except ValueError:
        return entry


PURPOSE_DESCRIPTION = "One short sentence: what this call is for. Shown to the person if the call needs their approval."


def with_purpose(schema: ToolSchema) -> ToolSchema:
    """A copy of a gated tool's schema with the optional `purpose` argument, unless the tool declares its own."""
    properties = schema.parameters.get("properties") or {}
    if schema.gate_family == "allow" or "purpose" in properties:
        return schema
    return schema.model_copy(update={"parameters": {"type": "object", **schema.parameters, "properties": {
        **properties, "purpose": {"type": "string", "description": PURPOSE_DESCRIPTION}}}})


def allowed_by_config(agent_tools: Any, name: str, scope: str) -> bool:
    """Whether `agent_tools` inherits or adds the global- or division-scope tool `name` and does not deny it."""
    inherit = agent_tools.inherit if agent_tools.inherit is not None else ["global", "division"]
    return (scope in inherit or name in (agent_tools.add or [])) and name not in (agent_tools.deny or [])


async def _maybe_await(result: Any) -> Any:
    import asyncio
    if asyncio.iscoroutine(result):
        return await result
    return result


def cut_output(text: str, cap: int, saved: str | None = None) -> str:
    """Cut to `cap` characters, marker included, so the model never mistakes a cut text for a whole one."""
    if len(text) <= cap:
        return text
    where = f"; full text in {saved}" if saved else ""
    marker = f"\n... [output cut: {len(text)} chars total — head kept{where}] ..."
    return text[:cap - len(marker)] + marker if cap > len(marker) else text[:cap]


log = logging.getLogger(__name__)


class ContributedTool:
    """A plugin-contributed tool as the registry holds it (PAPI-05, PAPI-11).

    info() is the plugin tool's own schema with `source_plugin` stamped, and any loader override
    (such as SAFE-06's gate-family clamp for a plugin you installed) applied, on EVERY call, so
    every reader sees one schema: the gate (agent/loop.py reads tool.info() per call), the
    capability floor, the context store, /api/tools. The safety readers never read source_plugin
    (CORE-04). run() turns an exception the plugin's tool raises, SystemExit included, into an
    attributed error result: a plugin never takes a turn, or the harness, down. Cancellation still
    propagates. Other attribute reads fall through to the plugin's own tool."""

    def __init__(self, inner: ToolProtocol, source_plugin: str,
                 overrides: Mapping[str, Any] | None = None) -> None:
        self._inner = inner
        self._source_plugin = source_plugin
        self._overrides = dict(overrides or {})

    def info(self) -> ToolSchema:
        return self._inner.info().model_copy(
            update={**self._overrides, "source_plugin": self._source_plugin})

    def bound_to(self, store: Any) -> ToolProtocol:
        # explicit, not left to __getattr__: a protocol check reads the class and never reaches it
        if isinstance(self._inner, StoreBound):
            return ContributedTool(self._inner.bound_to(store), self._source_plugin, self._overrides)
        return self

    async def release_store(self, store: Any) -> None:
        if isinstance(self._inner, StoreReleasing):
            await self._inner.release_store(store)

    async def run(self, **kwargs: Any) -> ToolResult:
        try:
            result = await self._inner.run(**kwargs)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 — PAPI-11: attributed, never fatal
            return self._attributed(ToolResult(output="", success=False, error_type="execution_error",
                                               error=str(exc)), type(exc).__name__, exc)
        # A Tool subclass's run() already caught what its _execute raised and marked it (tools/base.py);
        # an error the tool chose to return carries no mark and is its own words.
        raised = None if result.success else result.metadata.get("raised")
        return self._attributed(result, raised) if isinstance(raised, str) else result

    def _attributed(self, result: ToolResult, raised: str, exc: BaseException | None = None) -> ToolResult:
        name = self.info().name
        log.warning("tool %r from plugin %r raised %s; returned as a tool error",
                    name, self._source_plugin, raised, exc_info=exc)
        return result.model_copy(update={
            "error": f"tool {name!r} from plugin {self._source_plugin!r} failed: {raised}: {result.error}"})

    def __getattr__(self, attr: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(attr)
        return getattr(inner, attr)


class ToolRegistry:
    """Thread-safe tool registry with scope resolution."""

    TOOL_COUNT_WARNING_THRESHOLD: int = 15

    def __init__(
        self,
        default_timeout_s: float = 30.0,
        result_size_cap: int | Callable[[], int] = 50_000,
    ) -> None:
        self._tool_count_warned: set[str] = set()
        self._tools: dict[str, dict[str, ToolProtocol]] = {
            "global": {},
            "division": {},
            "agent": {},
            "mcp": {},
        }
        self._schemas: dict[str, ToolSchema] = {}
        self._division_tools: dict[str, dict[str, ToolProtocol]] = {}
        self._agent_tools: dict[str, dict[str, ToolProtocol]] = {}
        self._own: dict[str, str] = {}
        self._once_owned: set[str] = set()
        self.sole_tools: Callable[[str], tuple[ToolProtocol, ...]] = lambda name: ()
        self._sole = False
        self._default_timeout_s = default_timeout_s
        # The cap is a SOURCE (an int, or a callable resolved on every read), so a context
        # window that changes mid-session reaches the next dispatch; see result_size_cap_chars.
        self._result_size_cap = result_size_cap
        self._lock = __import__("asyncio").Lock()
        self._pre_hooks: list[Callable] = []
        self._post_hooks: list[Callable] = []
        self._masker: "Masker | None" = None
        self._validator_cache: dict[str, type[BaseModel]] = {}

    async def register(
        self,
        tool: ToolProtocol,
        scope: str = "global",
        division_id: str | None = None,
        agent_id: str | None = None,
        *,
        source_plugin: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        """A plugin's tool registers bare at global scope, exactly as a builtin does (PAPI-05), with
        `source_plugin` naming the plugin. It is then held as a ContributedTool, which stamps that
        provenance and the loader's `overrides` onto every info() read and contains its errors."""
        if not isinstance(tool, ToolProtocol):
            raise TypeError(
                f"{type(tool).__name__} does not satisfy ToolProtocol "
                "(must implement info() and run())"
            )
        if overrides and source_plugin is None:
            raise ValueError("schema overrides apply only to a plugin-contributed tool "
                             "(pass source_plugin)")
        if source_plugin is not None:
            tool = ContributedTool(tool, source_plugin, overrides)

        schema = tool.info()
        name = schema.name

        async with self._lock:
            if scope == "global":
                if name in self._tools["global"]:
                    raise ValueError(f"Tool '{name}' already registered at global scope")
                self._tools["global"][name] = tool
                self._schemas[name] = schema

            elif scope == "division":
                if division_id is None:
                    raise ValueError("division_id required for division-scoped tools")
                bucket = self._division_tools.setdefault(division_id, {})
                if name in bucket:
                    raise ValueError(f"Tool '{name}' already registered for division '{division_id}'")
                bucket[name] = tool
                self._schemas[f"division:{division_id}:{name}"] = schema

            elif scope == "agent":
                if agent_id is None:
                    raise ValueError("agent_id required for agent-scoped tools")
                bucket = self._agent_tools.setdefault(agent_id, {})
                if name in bucket:
                    raise ValueError(f"Tool '{name}' already registered for agent '{agent_id}'")
                bucket[name] = tool
                self._schemas[f"agent:{agent_id}:{name}"] = schema

            elif scope == "mcp":
                if name in self._tools["global"]:
                    raise ValueError(f"tool '{name}' has the name of a harness tool; rename the server")
                if (held := self._tools["mcp"].get(name)) is not None and held.info().group != schema.group:
                    raise ValueError(
                        f"tool '{name}' is already provided by MCP server '{held.info().group.removeprefix('mcp/')}'; rename a server")
                self._tools["mcp"][name] = tool
                self._schemas[f"mcp:{name}"] = schema

            else:
                raise ValueError(f"Unknown scope: '{scope}'")

    async def unregister(self, name: str, scope: str = "global", *, only: ToolProtocol | None = None, **scope_kwargs: str) -> None:
        async with self._lock:
            if scope == "global":
                self._tools["global"].pop(name, None)
                self._schemas.pop(name, None)
            elif scope == "mcp":
                if only is None or self._tools["mcp"].get(name) is only:
                    self._tools["mcp"].pop(name, None)
                    self._schemas.pop(f"mcp:{name}", None)
            elif scope == "division":
                division_id = scope_kwargs["division_id"]
                self._division_tools.get(division_id, {}).pop(name, None)
                self._schemas.pop(f"division:{division_id}:{name}", None)
            elif scope == "agent":
                agent_id = scope_kwargs["agent_id"]
                self._agent_tools.get(agent_id, {}).pop(name, None)
                self._schemas.pop(f"agent:{agent_id}:{name}", None)

    def rebind_global(self, tool: ToolProtocol) -> None:
        """Overwrite a global-scope tool IN PLACE (per-agent store binding).

        Unlike register(), this REPLACES an existing global entry instead of raising — used to bind
        store-backed verb tools (web_fetch / web_page_query / tool_result_get) to an agent's OWN
        ContentStore. No-ops if the tool isn't already present, so it never grants a capability the
        agent's toolset withheld. Synchronous direct-write (mirrors from_allowed)."""
        name = tool.info().name
        if name in self._tools["global"]:
            self._tools["global"][name] = tool
            self._schemas[name] = tool.info()

    def own(self, agent_id: str, group: str | None) -> None:
        if group is None:
            self._own.pop(agent_id, None)
        else:
            self._own[agent_id] = group
            self._once_owned.add(agent_id)

    def mcp_tools_for(self, agent_id: str | None) -> dict[str, ToolProtocol]:
        """The MCP tools of the group `agent_id` owns; selected on the group each declared at registration, then checked against its live declaration."""
        group = self._own.get(agent_id) if agent_id is not None else None
        if group is None:
            return {}
        held = {n: t for n, t in self._tools["mcp"].items() if self._schemas[f"mcp:{n}"].group == group}
        assert_mcp_isolation([t.info() for t in held.values()], group)
        return held

    def mcp_server_of(self, entry: str) -> str | None:
        """The server an MCP entry names, read off a declaration, or None when the entry names no MCP tool; resolves nothing."""
        name = _bare_name(entry)
        if tool := self._tools["mcp"].get(name):
            return tool.info().group.removeprefix("mcp/")
        if name in self._tools["global"] or not entry.startswith("mcp:"):
            return None
        return name.partition("__")[0]

    def refuse_mcp_entry(self, entry: str, agent_id: str) -> None:
        if (server := self.mcp_server_of(entry)) is not None:
            raise MCPIsolationError(
                f"agent '{agent_id}' lists MCP tool '{entry}'; remove it and ask agent {mcp_agent_id(server)}, which holds it.")

    def get_tools_for_agent(
        self,
        agent_id: str,
        division_id: str,
        tool_config: Any,  # ToolConfig from config/models.py
    ) -> dict[str, ToolSchema]:
        if self._sole:
            return {n: with_purpose(t.info()) for n, t in self._tools["global"].items()}
        find = self._finder(agent_id, division_id)
        hold = self._holder(find, tool_config)
        add = tool_config.add or []
        resolved: dict[str, ToolProtocol] = {}
        for name in dict.fromkeys([*self._tools["global"], *self._division_tools.get(division_id, {}),
                                   *self._agent_tools.get(agent_id, {}), *add]):
            tool, under_its_own_name = hold(name)
            if tool is not None and under_its_own_name:
                resolved[name] = tool

        for entry in add:
            if find(entry) is None:
                self.refuse_mcp_entry(entry, agent_id)
                import warnings
                warnings.warn(
                    f"Agent '{agent_id}' tool_config.add contains unknown tool '{entry}'",
                    stacklevel=2,
                )

        if len(resolved) > self.TOOL_COUNT_WARNING_THRESHOLD:
            import warnings
            if agent_id not in self._tool_count_warned:
                self._tool_count_warned.add(agent_id)
                warnings.warn(
                    f"Agent '{agent_id}' has {len(resolved)} tools "
                    f"(threshold: {self.TOOL_COUNT_WARNING_THRESHOLD}). "
                    "Context window degradation likely on models with <32K context.",
                )

        schemas = {name: with_purpose(tool.info()) for name, tool in resolved.items()}
        if floor_enabled():
            # Judged by what each resolved tool DECLARES, whatever scope or name it arrived under:
            # an MCP tool declares ingest in the wrapper's code, a plugin tool inherited through
            # 'global' under a bare name declares its own (or fails closed) — no residual left.
            assert_no_coresidence(schemas.values(), agent_id=agent_id)
        return schemas

    def schema_of(self, name: str) -> ToolSchema | None:
        """The live schema of a registered tool, any scope, or None. An allowed-list form
        (`mcp:TOOL`, `plugin:PLUGIN.TOOL`) resolves to its bare TOOL, as from_allowed resolves it."""
        tool = next(iter(self._bearers(name)), None)
        return tool.info() if tool is not None else None

    def global_tools(self) -> list[ToolProtocol]:
        return list(self._tools["global"].values())

    def global_schemas(self) -> list[ToolSchema]:
        """Every global-scope tool's live schema — what the root capability floor reads."""
        return [tool.info() for tool in self._tools["global"].values()]

    def result_origin(self, name: str, arguments: dict | None = None) -> Literal["untrusted", "trusted"]:
        """What the context store marks an evicted body: untrusted for a reply of an agent that holds an MCP server, else the tool's declared origin; an unknown name fails closed."""
        # an id that once held a server stays untrusted after removal: its earlier replies are still stored; "_" maps to "-" as in _sanitize_agent_name
        if name == "agent" and isinstance(arguments, dict):
            from localharness.tools.builtin.agent_tool import claude_call
            replier = str(claude_call(arguments).get("agent_id", "")).replace("_", "-")
            if replier in self._once_owned or self.sole_tools(replier):
                return "untrusted"
        schema = self.schema_of(name)
        return schema.result_origin if schema is not None else "untrusted"

    def host(self, name: str) -> Literal["dangerous", "safe"]:
        """Whether `name` can touch the host. The context manager has no agent or division to scope
        by, so a name borne by several tools (an agent- or division-scoped tool shadowing a global one)
        is "safe" only when EVERY tool bearing it declares "safe"; any dangerous bearer, or a name no
        registered tool answers to, fails closed (dangerous). Read by the context manager to decide
        whether a superseded failure may leave the request view."""
        tools = self._bearers(name)
        if not tools:
            return "dangerous"
        return "safe" if all(t.info().host == "safe" for t in tools) else "dangerous"

    def knows(self, name: str) -> bool:
        """Whether a registered tool answers to `name`, resolved as `gate_family` and `host` resolve it."""
        return bool(self._bearers(name))

    def gate_family(self, name: str) -> GateFamily | None:
        """The one family every bearer of `name` declares; None when unknown, undeclared or disagreeing."""
        families = {t.info().gate_family for t in self._bearers(name)}
        return families.pop() if len(families) == 1 else None

    def _bearers(self, name: str) -> list[ToolProtocol]:
        """The tools answering to `name`, or else to its bare TOOL form (`mcp:TOOL`, `plugin:PLUGIN.TOOL`)."""
        return self._tools_named(name) or self._tools_named(_bare_name(name))

    def _find_tool_by_name(self, name: str, agent_id: str | None) -> ToolProtocol | None:
        """The tool any scope bears under `name`, whoever holds it: tells "exists but not permitted" from "unknown"; not the rule for what an agent holds (`_finder` is)."""
        held = self.mcp_tools_for(agent_id)
        for bucket in [
            self._tools["global"],
            held,
            *self._division_tools.values(),
            *self._agent_tools.values(),
        ]:
            if name in bucket:
                return bucket[name]
        return held.get(_bare_name(name))

    def _tools_named(self, name: str) -> list[ToolProtocol]:
        """Every registered tool answering to `name`, across all scopes (no early return)."""
        return [
            bucket[name]
            for bucket in [
                self._tools["global"],
                self._tools["mcp"],
                *self._division_tools.values(),
                *self._agent_tools.values(),
            ]
            if name in bucket
        ]

    def _agent_has_ingest(self, agent_id: str, division_id: str, tool_config: Any) -> bool:
        """Does this agent reach a tool that declares ingest: untrusted — i.e. is it DESIGNATED an
        ingester?

        Resolved through the same per-agent path dispatch uses (so deny wins), over every tool in
        the global bucket, the MCP tools the agent owns, the agent's division and its own bucket, and judged by the
        DECLARATION: the web verbs, an MCP tool, a plugin's search tool and a tool that declares
        nothing all count, under whatever name they are registered.
        """
        if self._sole:
            return any(ingests_untrusted(t.info()) for t in self._tools["global"].values())
        names = {*self._tools["global"], *self.mcp_tools_for(agent_id),
                 *self._division_tools.get(division_id, {}), *self._agent_tools.get(agent_id, {})}
        hold = self._holder(self._finder(agent_id, division_id), tool_config)
        return any(
            (tool := hold(n)[0]) is not None and ingests_untrusted(tool.info())
            for n in names
        )

    def _finder(self, agent_id: str, division_id: str) -> Callable[[str], tuple[ToolProtocol, str] | None]:
        """The one finding function: `find(name)` is the tool a name finds for this agent and the scope it was found in, or None."""
        group = functools.cache(lambda: self.mcp_tools_for(agent_id))
        buckets = (("agent", self._agent_tools.get(agent_id, {})),
                   ("division", self._division_tools.get(division_id, {})),
                   ("global", self._tools["global"]))

        def find(name: str) -> tuple[ToolProtocol, str] | None:
            for scope, bucket in buckets:
                if name in bucket:
                    return bucket[name], scope
            tool = group().get(name.removeprefix("mcp:"))
            return None if tool is None else (tool, "mcp")

        return find

    def _holder(self, find: Callable[[str], tuple[ToolProtocol, str] | None], tool_config: Any) -> Callable[[str], tuple[ToolProtocol | None, bool]]:
        """`hold(name)` is the tool the agent holds and whether `name` is its own spelling, so it is shown; the `add` and `deny` entries are resolved once."""
        def naming(entries: Any) -> set[int]:
            return {id(hit[0]) for entry in entries or [] if (hit := find(entry)) is not None}

        denied, added = naming(tool_config.deny), naming(tool_config.add)

        def hold(name: str) -> tuple[ToolProtocol | None, bool]:
            hit = find(name)
            if hit is None or id(hit[0]) in denied:
                return None, False
            tool, scope = hit
            if scope == "agent" or allowed_by_config(tool_config, name, scope):
                return tool, True
            return (tool, False) if id(tool) in added else (None, False)

        return hold

    def _get_tool_for_agent(
        self,
        name: str,
        agent_id: str,
        division_id: str,
        tool_config: Any,
    ) -> ToolProtocol | None:
        if self._sole:
            return self._tools["global"].get(name)
        return self._holder(self._finder(agent_id, division_id), tool_config)(name)[0]

    # difflib's own default ratio; below it "did you mean" turns into noise.
    SUGGEST_CUTOFF: float = 0.6

    def _unknown_tool(
        self, name: str, agent_id: str, division_id: str, tool_config: Any
    ) -> ToolResult:
        """The two cases dispatch used to fold into one string, told apart: a tool that exists
        but is not this agent's is `permission_denied` (retrying will not help; a config change
        will); a name nothing answers to is `not_found` with the nearest callable names — by
        spelling (difflib) or by GROUP, since a model that wants to delegate asks for `delegate`,
        which is the group of the tool named `agent`. Measured live (2026-09-14): three
        identical retries of `delegate`, and a human reading the old message concluded the tool
        "needs to be trusted"."""
        if self._find_tool_by_name(name, agent_id) is not None:
            return ToolResult(
                output="", success=False, error_type="permission_denied",
                error=f"Tool '{name}' exists but is not permitted for agent '{agent_id}'",
            )
        visible = self.get_tools_for_agent(agent_id, division_id, tool_config)
        wanted = name.lower()
        by_group = [n for n, s in visible.items()
                    if wanted in (s.group.lower(), s.group.lower().rsplit(".", 1)[-1])]
        close = difflib.get_close_matches(name, list(visible), n=3, cutoff=self.SUGGEST_CUTOFF)
        from localharness.plugins.convert import CLAUDE_TOOLS

        local = next((tool for claude, tool in CLAUDE_TOOLS.items() if claude.lower() == wanted), None)
        near = [local] if local in visible else list(dict.fromkeys([*by_group, *close]))
        tail = (f" Did you mean: {', '.join(near)}?" if near
                else f" Callable tools: {', '.join(sorted(visible)) or 'none'}.")
        return ToolResult(
            output="", success=False, error_type="not_found",
            error=f"Unknown tool '{name}'.{tail}",
        )

    def lookup_tool(
        self,
        name: str,
        agent_id: str,
        division_id: str,
        tool_config: Any,
    ) -> ToolProtocol | None:
        """The tool `dispatch` WOULD run, without running it.

        The permission gate needs a tool's schema (its `destructive` flag and `group`) and its
        declared `timeout_s` BEFORE the call happens — same resolution order as `dispatch`, so
        the gate can never judge a different tool than the one that executes.
        """
        return self._get_tool_for_agent(name, agent_id, division_id, tool_config)

    def refusal(self, name: str, agent_id: str, division_id: str, tool_config: Any) -> ToolResult | None:
        """What `dispatch` would answer for a name the agent cannot call, without running anything; None for a tool it holds."""
        if self._get_tool_for_agent(name, agent_id, division_id, tool_config) is not None:
            return None
        return self._unknown_tool(name, agent_id, division_id, tool_config)

    async def dispatch(
        self,
        name: str,
        arguments: dict[str, Any],
        agent_id: str,
        division_id: str,
        tool_config: Any,
    ) -> ToolResult:
        start_ms = int(time.monotonic() * 1000)

        tool = self._get_tool_for_agent(name, agent_id, division_id, tool_config)
        if tool is None:
            return self._unknown_tool(name, agent_id, division_id, tool_config)

        schema = tool.info()
        validated = self._validate_arguments(name, arguments, schema)
        if isinstance(validated, ToolResult):
            return validated
        moved: list[str] = []
        if name not in self._tools["mcp"]:  # an MCP server holds its own limits
            try:
                moved = _hold_to_limits(validated, schema.parameters)
            except ValueError as exc:
                return ToolResult(
                    output="",
                    success=False,
                    error=f"Tool '{name}' argument validation failed: {exc}",
                    error_type="validation_error",
                )

        # Ingest gate (owner ruling 2026-09-17): an agent DENIED the web verbs may not fetch
        # remote content through an exec tool instead. Keyed off the agent's own DESIGNATION at
        # the one dispatch chokepoint, so EVERY agent inherits it with no per-agent config —
        # including a specialist the model writes itself at runtime. Exec-ness is DECLARED.
        if is_exec(schema):
            try:
                assert_no_ingest_via_exec(
                    schema,
                    validated,
                    agent_id=agent_id,
                    has_ingest=self._agent_has_ingest(agent_id, division_id, tool_config),
                )
            except IngestViaExecError as exc:
                log.warning("ingest-via-exec BLOCKED: agent=%s tool=%s", agent_id, name)
                return ToolResult(
                    output="",
                    success=False,
                    error=str(exc),
                    error_type="permission_denied",
                    duration_ms=int(time.monotonic() * 1000) - start_ms,
                )

        for hook in self._pre_hooks:
            try:
                await _maybe_await(hook(name=name, arguments=validated, agent_id=agent_id, division_id=division_id))
            except ToolVetoed as exc:
                return ToolResult(
                    output="",
                    success=False,
                    error=str(exc),
                    error_type="permission_denied",
                    duration_ms=int(time.monotonic() * 1000) - start_ms,
                )
            except Exception:
                pass

        result = await tool.run(**validated)
        if moved and result.success:
            result = result.model_copy(update={"output": "\n".join([*moved, result.output])})
        if self._masker is not None:
            try:
                result = self._masker.result(name, validated, result)
            except Exception:
                result = result.model_copy(update={"output": _MASK_UNCHECKED, "error": result.error and _MASK_UNCHECKED})

        cap = self.result_size_cap_chars  # resolved once per dispatch, for output and error alike
        if len(result.output) > cap:
            result = ToolResult(
                output=cut_output(result.output, cap, result.metadata.get("saved")),
                success=result.success,
                error=result.error,
                error_type=result.error_type,
                duration_ms=result.duration_ms,
                truncated=True,
                original_length=len(result.output),
                metadata=result.metadata,
            )

        if result.error and len(result.error) > cap:
            # .error was never capped here — the old event-slice bounded it by accident (#133).
            # MCP tools mirror whole server responses into .error, so cap at the choke point.
            result = result.model_copy(update={
                "error": result.error[:cap]
                + f"\n… [error truncated: {len(result.error):,} chars total]",
            })

        result = result.model_copy(update={"duration_ms": int(time.monotonic() * 1000) - start_ms})

        for hook in self._post_hooks:
            try:
                await _maybe_await(
                    hook(name=name, arguments=validated, result=result, agent_id=agent_id, division_id=division_id)
                )
            except Exception:
                pass

        return result

    def _validate_arguments(
        self, tool_name: str, arguments: dict[str, Any], schema: ToolSchema
    ) -> dict[str, Any] | ToolResult:
        if tool_name not in self._validator_cache:
            self._validator_cache[tool_name] = _build_validator_model(
                tool_name, schema.parameters
            )

        model_cls = self._validator_cache[tool_name]
        try:
            validated_model = model_cls(**arguments)
            # a server reads null as a value, not as absent
            return {k: v for k, v in validated_model.model_dump().items()
                    if v is not None or k in validated_model.model_fields_set}
        except ValidationError as exc:
            errors = "; ".join(
                f"{'.'.join(str(l) for l in e['loc'])}: {e['msg']}"
                for e in exc.errors()
            )
            return ToolResult(
                output="",
                success=False,
                error=f"Tool '{tool_name}' argument validation failed: {errors}",
                error_type="validation_error",
            )

    def register_pre_hook(self, fn: Callable) -> None:
        self._pre_hooks.append(fn)

    def register_post_hook(self, fn: Callable) -> None:
        self._post_hooks.append(fn)

    # ------------------------------------------------------------------
    # Bench-runner helpers (Plan 12-04 Task 1)
    # ------------------------------------------------------------------

    def has(self, name: str) -> bool:
        """Return True if `name` resolves to a registered tool in any scope.

        Accepts bare names (`exa_search`), MCP-prefixed names (`mcp:fetch`),
        and plugin-prefixed names (`plugin:PLUGIN.TOOL`). The prefix forms
        strip down to the bare TOOL name for resolution because plugin tools
        register at scope="global" under their bare name (see plugins/lifecycle.py).
        """
        from localharness.bench.schema import parse_tool_name
        try:
            _source, tool_name, _plugin = parse_tool_name(name)
        except ValueError:
            tool_name = name
        # Also keep the raw form so MCP/plugin lookups can find prefixed
        # registrations if any backend chose to store them prefixed.
        return (
            tool_name in self._tools["global"]
            or tool_name in self._tools["mcp"]
            or name in self._tools["global"]
            or name in self._tools["mcp"]
        )

    @property
    def result_size_cap_chars(self) -> int:
        """The bound on what one tool result may put into the conversation, in characters.
        Resolved on every read (the source may be a callable fed by the context manager), so a
        window change reaches the next dispatch."""
        cap = self._result_size_cap
        return cap() if callable(cap) else cap

    def set_result_size_cap(self, cap: int | Callable[[], int]) -> None:
        """Late-bind the result cap source. `start` builds the registry before the context
        manager and calls this once the manager exists (passing its bound `result_cap_chars`);
        a registry nobody calls it on keeps 50,000."""
        self._result_size_cap = cap

    @property
    def mask(self) -> Callable[[str], str] | None:
        return self._masker.text if self._masker is not None else None

    def set_masker(self, masker: "Masker") -> None:
        """Mask every tool result through `masker` before it is capped; children made later share it."""
        self._masker = masker
        self.register_pre_hook(_refuse_a_written_mask(masker))

    @classmethod
    def from_allowed(
        cls,
        allowed: list[str],
        base_registry: "ToolRegistry | None" = None,
        agent_id: str | None = None,
    ) -> "ToolRegistry":
        """Build a registry containing only the tools named in `allowed`.

        `allowed` entries use the source-prefix convention from
        bench.schema.parse_tool_name (`bare`, `mcp:TOOL`, `plugin:PLUGIN.TOOL`).
        For each entry the bare TOOL name is resolved against `base_registry`'s
        scope='global' (where plugins/lifecycle.py and register_builtin_tools both
        register) and re-registered under both bare and prefixed forms so
        downstream dispatch resolves whichever form the agentic loop uses.

        `base_registry` must not be None.  Passing None previously returned an
        empty registry — a silent foot-gun where a caller that forgot
        ``_get_base_registry()`` would hand the agentic loop a zero-tool registry
        and every tool dispatch would fail silently.  Pass the builtin registry
        (``await _get_base_registry()``) or an explicit empty one built with
        ``ToolRegistry()`` when you deliberately want no base tools.
        """
        if base_registry is None:
            raise ValueError(
                "from_allowed() requires an explicit base_registry; "
                "pass the builtin registry (await _get_base_registry()) or "
                "ToolRegistry() when no base tools are desired. "
                "Passing None previously silently returned a zero-tool registry."
            )
        out = cls()
        # Children follow the root's live window: inherit the cap SOURCE, never a snapshot.
        out._result_size_cap = base_registry._result_size_cap
        if base_registry._masker is not None:
            out.set_masker(base_registry._masker)
        if sole := agent_id and base_registry.sole_tools(agent_id):
            out._tools["global"] = {t.info().name: t for t in sole}
            out._schemas = {n: t.info() for n, t in out._tools["global"].items()}
            out._sole = True
            out.sole_tools = base_registry.sole_tools
            return out

        held = base_registry.mcp_tools_for(agent_id)
        unresolved_external: list[str] = []
        for entry in allowed:
            tool_name = _bare_name(entry)

            tool = (
                base_registry._tools["global"].get(tool_name)
                or held.get(tool_name)
                or base_registry._tools["global"].get(entry)
                or held.get(entry)
            )
            if tool is None:
                if agent_id is not None:
                    base_registry.refuse_mcp_entry(entry, agent_id)
                if entry.startswith(("mcp:", "plugin:")):
                    unresolved_external.append(entry)
                continue

            # Register under bare name in global scope (sync — bypass async lock
            # because from_allowed is invoked during bench-loop construction)
            if tool_name not in out._tools["global"]:
                out._tools["global"][tool_name] = tool
                out._schemas[tool_name] = tool.info()
            # Also register under the prefixed form if the entry was prefixed
            if entry != tool_name and entry not in out._tools["global"]:
                out._tools["global"][entry] = tool
                out._schemas[entry] = tool.info()

        if floor_enabled():
            # The RESOLVED tools are judged by what they declare. An mcp:/plugin: entry the base
            # registry could not resolve is judged by its declared INTENT — the MCP wrapper's
            # posture, ingest untrusted — so a config naming an external ingestion tool beside a
            # host-dangerous one is rejected whether or not that tool happens to be installed (the
            # check the floor has always made). Its host class is unknowable until it is installed.
            intents = [ToolSchema(name=entry, description="named in allowed, not installed",
                                  parameters={}, ingest="untrusted", host="safe",
                                  result_origin="untrusted") for entry in unresolved_external]
            assert_no_coresidence([*(t.info() for t in out._tools["global"].values()), *intents])

        return out
