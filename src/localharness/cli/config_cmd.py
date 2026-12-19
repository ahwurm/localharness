"""localharness config commands — post-install configuration maintenance and inspection."""
from __future__ import annotations

import json as _json
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from localharness.cli.errors import _HANDLED, report_filesystem_error
from localharness.config import migrate as _migrate
from localharness.config.defaults import CURRENT_DEFAULTS_REVISION
from localharness.config.loader import ConfigError, ConfigNotFoundError
from localharness.config.paths import resolve_config_dir
from localharness.registry.catalogue import (
    LAYER_DEFAULT,
    LAYER_GLOBAL_CONFIG,
    LAYER_GLOBAL_OVERRIDES,
    LAYER_WORKSPACE_CONFIG,
    LAYER_WORKSPACE_OVERRIDES,
    _LAYER_PRIORITY,
)
from localharness.registry.provenance import display_note, layered_catalogue

console = Console()
err_console = Console(stderr=True)

config_app = typer.Typer(
    name="config",
    help="Inspect and maintain your LocalHarness configuration.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

_NOTE = (
    "Additive only — if you deliberately removed a default, re-remove it after migrating."
)


@config_app.command("migrate")
def migrate(
    config_dir: Annotated[
        str | None,
        typer.Option(
            "--config-dir",
            envvar="LOCALHARNESS_DIR",
            show_default=False,
            help="Config directory. Default: $LOCALHARNESS_DIR, else $LOCALHARNESS_HOME, else ~/.localharness.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Report what would change; write nothing."),
    ] = False,
) -> None:
    """Additively sync the shipped default deny patterns into your config.yaml.

    This is the explicit surface for a fold-in that `localharness start` also does
    automatically on the first start after a package upgrade. `init` bakes the fully-resolved
    `org.permissions.deny_patterns` into config.yaml, so a later growth of the shipped default
    deny list never reaches an existing install (the follow-up disclosed in the v0.9.1 release
    notes). This appends any missing shipped defaults and stamps the config's defaults
    revision — additive ONLY: it never reorders your own entries, and (because it is
    revision-gated) never re-adds a default you deliberately deleted. A timestamped backup is
    written before the config is updated.

    One key is deleted rather than added: `permissions.allow_patterns`, removed in v0.14. Every
    pre-v0.14 `init` wrote it into config.yaml and every pre-v0.14 `agent create` wrote it into
    `agents/<name>.yaml`, and a file still carrying it does not load (or warns on every load), so
    this is the repair — run it after upgrading if startup complains about that key. Agent and
    division files are walked and repaired too, each with its own timestamped backup. When your
    config is already at the current defaults revision the repair is the removal ALONE: no deny
    pattern you deleted is re-added.

    Once per install it also clears three values older `init` runs wrote as if you had chosen
    them: `max_actions: 100`, `max_tool_output_chars: 32000` and
    `tool_result_evict_threshold_chars: 8000`, set to null wherever they still hold exactly that
    number, in config.yaml and in each agent/division file (a number you changed stays). It then
    records `org.permissions.init_nulls_revision` in config.yaml, which rewrites that file even
    when nothing matched (comments and key order are not kept; the backup has them). It never
    runs again after that stamp.

    It also writes `server.bind_all: true` into a vLLM server section that LocalHarness launches
    and that was written before that setting existed (earlier releases listened on every network
    interface; this one listens on this machine only unless `bind_all` is true), so a server
    another machine uses keeps answering. Set it to false to keep the server on this machine.
    """
    config_file = resolve_config_dir(config_dir) / "config.yaml"

    try:
        original, plan = _migrate.load_plan(config_file)
    except _migrate.MigrationError as exc:
        err_console.print(f"[bold red]✗[/bold red] {exc}")
        raise typer.Exit(1)

    if plan is None:
        console.print(
            f"[green]✓[/green] Deny patterns already up to date (defaults revision "
            f"{CURRENT_DEFAULTS_REVISION}). Nothing to add."
        )
        raise typer.Exit(0)

    if plan.added:
        # escape() around the path and around each pattern: both are data. A deny pattern is a
        # glob — `write(*/[old]*)` is a legal one — and rich would eat `[old]` as a style tag, so
        # this listing would print rules that are not the rules being added (39-05).
        console.print(
            f"[bold]{len(plan.added)}[/bold] shipped default deny pattern(s) missing from "
            + escape(f"{config_file} (defaults revision {plan.from_revision} → "
                     f"{plan.to_revision}):"),
            soft_wrap=True,
        )
        for p in plan.added:
            console.print("  [green]+[/green] " + escape(str(p)), soft_wrap=True)
    elif plan.from_revision < plan.to_revision:
        console.print(
            f"No new deny patterns to add — updating defaults revision "
            f"{plan.from_revision} → {plan.to_revision}."
        )

    # The removed key is announced, never silent: migrate is the ONLY place that deletes a key
    # the user wrote, and for the non-empty case the entries are shown because they were never
    # honored and are not coming back (PRD §3.3 — grants live in the global store).
    if plan.removed_allow_patterns is not None:
        console.print(
            "  [red]-[/red] " + escape(f"permissions.{_migrate.DEAD_KEY}")
            + " [dim](removed in v0.14; grants live in ~/.localharness/grants.yaml)[/dim]",
            soft_wrap=True,
        )
        for entry in plan.removed_allow_patterns:
            console.print(
                "      [red]·[/red] " + escape(str(entry))
                + " [dim]— never honored; removed[/dim]",
                soft_wrap=True,
            )

    # Agent/division files carry the same dead key (pre-v0.14 `write_agent` serialized it), and a
    # file rewritten without a word on screen is a file the user cannot audit — so each one is
    # named, with its entries, exactly like the config.yaml removal above (review finding R10).
    for sidecar in plan.sidecars:
        if sidecar.removed is None:
            continue
        console.print(
            "  [red]-[/red] " + escape(f"permissions.{_migrate.DEAD_KEY}")
            + " in " + escape(str(sidecar.path))
            + (" [dim](empty — nothing was carried)[/dim]" if not sidecar.removed else ""),
            soft_wrap=True,
        )
        for entry in sidecar.removed:
            console.print(
                "      [red]·[/red] " + escape(str(entry))
                + " [dim]— never honored; removed[/dim]",
                soft_wrap=True,
            )

    if any(sidecar.self_check is True for sidecar in plan.sidecars):
        console.print("  [red]-[/red] " + escape(_migrate.SELF_CHECK_DROPPED), soft_wrap=True)
    if any(sidecar.task_flow for sidecar in plan.sidecars):
        console.print("  [red]-[/red] " + escape(_migrate.TASK_FLOW_DROPPED), soft_wrap=True)

    # init dumped three values as if they were chosen; they are cleared once, in config.yaml and in
    # each agent/division file that carries them, so the new defaults reach this install.
    for key in plan.nulled:
        console.print(
            "  [yellow]∅[/yellow] " + escape(f"{key} → null")
            + " [dim](init's value; the default now follows the model)[/dim]",
            soft_wrap=True,
        )
    for sidecar in plan.sidecars:
        for key in sidecar.nulled:
            console.print(
                "  [yellow]∅[/yellow] " + escape(f"{key} → null in {sidecar.path}")
                + " [dim](init's value; the default now follows the model)[/dim]",
                soft_wrap=True,
            )
    if plan.init_nulls_due:
        # IN-03: the one-time step is recorded even when nothing matched, and that is a rewrite of
        # config.yaml (a backup, comments and key order lost) the person should see coming.
        console.print(
            "  [cyan]~[/cyan] " + escape(
                f"org.permissions.init_nulls_revision → {_migrate.CURRENT_INIT_NULLS_REVISION}")
            + " [dim](records the one-time step; config.yaml is rewritten)[/dim]",
            soft_wrap=True,
        )

    # A launched vLLM server written before server.bind_all existed keeps its reach (the release
    # launches on 127.0.0.1 otherwise); `localharness doctor` says how to keep it on this machine.
    for path in plan.bind_all_paths:
        console.print(
            "  [green]+[/green] "
            + escape(f"{path}.bind_all: true (keeps the model server reachable from other machines)"),
            soft_wrap=True,
        )

    console.print(f"\n[dim]{_NOTE}[/dim]")

    if dry_run:
        console.print("\n[cyan]i[/cyan] --dry-run: nothing written.")
        raise typer.Exit(0)

    try:
        backups = _migrate.apply(config_file, original, plan)
    except _migrate.PartialMigrationError as exc:
        # WR-02 / CR-20: every file that could be written was — say which, with their backups, and
        # never "Refusing to write". The stamp that would skip a failed file stayed put, so
        # re-running this command retries the rest.
        for path, backup in zip(exc.written, exc.backups):
            console.print("  Rewrote " + escape(str(path)) + " — backup: " + escape(str(backup)),
                          soft_wrap=True)
        err_console.print("[bold red]✗[/bold red] " + escape(f"Could not finish — {exc}"),
                          soft_wrap=True)
        raise typer.Exit(1)
    except Exception as exc:
        err_console.print(
            f"[bold red]✗[/bold red] Refusing to write — {exc}"
        )
        raise typer.Exit(1)

    removed_note = (
        f"; removed permissions.{_migrate.DEAD_KEY}"
        if plan.removed_allow_patterns is not None
        else ""
    )
    cleaned = sum(1 for sidecar in plan.sidecars if sidecar.removed is not None)
    if cleaned:
        removed_note += f"; cleaned {cleaned} agent/division file(s)"
    if plan.nulled:
        removed_note += _migrate.init_nulls_clauses(plan.nulled) + " (config.yaml)"
    elif plan.init_nulls_due:
        removed_note += _migrate.INIT_NULLS_STAMP_CLAUSE
    for sidecar in plan.sidecars:
        if sidecar.nulled:
            removed_note += (
                _migrate.init_nulls_clauses(sidecar.nulled)
                + " (" + escape(_migrate.sidecar_label(sidecar.path)) + ")"
            )
    if any(sidecar.self_check is True for sidecar in plan.sidecars):
        removed_note += "; " + _migrate.SELF_CHECK_DROPPED
    if any(sidecar.task_flow for sidecar in plan.sidecars):
        removed_note += "; " + _migrate.TASK_FLOW_DROPPED
    if plan.bind_all_paths:
        removed_note += "; set " + escape(", ".join(f"{p}.bind_all: true" for p in plan.bind_all_paths))
    stamp_note = (
        "config.yaml already current" if plan.config_unchanged
        else f"defaults revision {plan.to_revision} unchanged" if plan.defaults_unchanged
        else f"stamped defaults revision {plan.to_revision}"
    )
    console.print(
        f"\n[green]✓[/green] Added {len(plan.added)} pattern(s){removed_note}; {stamp_note}.",
        soft_wrap=True,
    )
    for backup in backups:
        console.print("  Backup: " + escape(str(backup)), soft_wrap=True)


# ------------------------------------------------------------------ #
# show
# ------------------------------------------------------------------ #


def _layer_files(cfg_path: Path, workspace: Optional[Path]) -> list[tuple[str, Path]]:
    """The files in play for this invocation, LOWEST priority first — merge order, as printed.

    Derived from `_LAYER_PRIORITY` reversed rather than re-typed, so a band added to the merge
    cannot fall out of this header silently; the constant is package-private in registry.catalogue
    and imported anyway for exactly that reason (provenance.py takes the same liberty with
    `_load_yaml_file`, for the same "one anchor" reason). `LAYER_EXPERIMENT` has no file of its
    own — it is the in-memory overlay a running gate applies — so it never carries a row.

    With no workspace there are two rows, not four marked absent: a user who never made a
    `.localharness/` must see no trace of the feature (LAYR-03).
    """
    files = {
        LAYER_GLOBAL_CONFIG: cfg_path / "config.yaml",
        LAYER_GLOBAL_OVERRIDES: cfg_path / "overrides.yaml",
    }
    if workspace is not None:
        files[LAYER_WORKSPACE_CONFIG] = workspace / "config.yaml"
        files[LAYER_WORKSPACE_OVERRIDES] = workspace / "overrides.yaml"
    return [(band, files[band]) for band in reversed(_LAYER_PRIORITY) if band in files]


def _print_layer_rows(header_rows: list[tuple[str, Path]]) -> None:
    """The merge-order header both `show` paths print. ONE renderer: the workspace-only path
    (D1) must not drift into a second, differently-worded version of the same four rows."""
    console.print(
        "Config layers, lowest priority first — each one wins any key the ones above it set:"
    )
    width = max(len(band) for band, _ in header_rows)
    for band, path in header_rows:
        mark = "present" if path.exists() else "missing"
        # escape() around the path, markup outside it: a folder legally named `[old] proj` printed
        # as ` proj` here would be this command reporting a path that does not exist, in the one
        # command whose whole job is saying where your config comes from (39-05's measured lesson).
        #
        # soft_wrap=True for the same reason, found by the real-binary drive and not by a test:
        # Rich hard-wraps at the console width, so a deep project path arrives with a newline
        # folded into it and the user copies half a path. Soft-wrapping hands the line to the
        # TERMINAL intact — it still looks wrapped on screen, and it is one line in the data.
        console.print(
            f"  [cyan]{band:<{width}}[/cyan]  [dim]{mark}[/dim]  {escape(str(path))}",
            soft_wrap=True,
        )


def _flatten(data: object, prefix: str = "") -> list[tuple[str, object]]:
    """Leaf `(dotted.path, value)` pairs of a raw config mapping, sorted.

    A list is a LEAF — `deny_patterns` is one value, not four keys — which is also how the
    registry catalogue treats it, so the two views name the same things.
    """
    if not isinstance(data, dict):
        return [(prefix, data)] if prefix else []
    out: list[tuple[str, object]] = []
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        out.extend(_flatten(value, path) if isinstance(value, dict) else [(path, value)])
    return sorted(out)


def _show_unconfigured(
    header_rows: list[tuple[str, Path]], workspace: Path, *, json_output: bool
) -> None:
    """`config show` for a project whose workspace layer exists but whose MACHINE does not (D1).

    No effective config can be computed — `load_harness` requires the global config.yaml, and
    `provider:` is genuinely unresolvable without it — so nothing here pretends to show one. What
    it shows is what actually exists: the layer rows with the absent files marked, and the keys
    this project's own files set, read raw and attributed to the file they came from. That is the
    honest answer to "where does my config come from" when the answer is "only from here, and the
    machine is not set up yet".
    """
    from localharness.cli.components_cmd import _serialize_value
    from localharness.config.loader import _load_yaml_file

    ws_files = [
        (LAYER_WORKSPACE_CONFIG, workspace / "config.yaml"),
        (LAYER_WORKSPACE_OVERRIDES, workspace / "overrides.yaml"),
    ]
    keys: list[tuple[str, object, str]] = []
    unreadable: list[Path] = []
    for band, path in ws_files:
        if not path.exists():
            continue
        # A file that cannot be read is reported, not raised: this function only runs when the
        # machine is ALREADY unconfigured, and dying here would replace the honest layer report
        # with a traceback in the exact state the user needs the report (E cluster).
        try:
            raw = _load_yaml_file(path)
        except Exception:
            unreadable.append(path)
            continue
        keys.extend((key, value, band) for key, value in _flatten(raw))

    if json_output:
        typer.echo(_json.dumps({
            "layers": [
                {"layer": band, "path": str(p), "exists": p.exists(),
                 "readable": p not in unreadable}
                for band, p in header_rows
            ],
            # `configured: false` is why `keys` carries no `default` or `type`: those come off the
            # registry catalogue, which needs a loadable harness config. Saying so beats emitting
            # nulls a consumer would read as real values.
            "configured": False,
            "keys": [
                {"path": key, "value": _serialize_value(value), "layer": band}
                for key, value, band in keys
            ],
        }, indent=2))
        return

    _print_layer_rows(header_rows)
    for path in unreadable:
        err_console.print(
            "[bold red]✗[/bold red] " + escape(f"unreadable, skipped: {path}"), soft_wrap=True
        )
    console.print(
        "\n[yellow]This machine is not configured[/yellow] — run 'localharness init'. "
        "No effective config can be resolved, so what follows is only what this project's own "
        "files set."
    )
    if not keys:
        console.print("This project's layer sets nothing yet.")
        return
    table = Table(title="This project's layer", show_lines=False)
    table.add_column("key", style="cyan", no_wrap=True)
    table.add_column("value", overflow="fold")
    table.add_column("set by", style="green")
    for key, value, band in keys:
        table.add_row(escape(key), escape(repr(value)), band)
    console.print(table)


@config_app.command("show")
def show(
    config_dir: Annotated[
        str | None,
        typer.Option(
            "--config-dir",
            envvar="LOCALHARNESS_DIR",
            show_default=False,
            help="Config directory. Default: $LOCALHARNESS_DIR, else $LOCALHARNESS_HOME, else ~/.localharness.",
        ),
    ] = None,
    show_all: Annotated[
        bool,
        typer.Option("--all", help="Include keys nothing has overridden (the compiled-in defaults)."),
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit JSON instead of a table.")
    ] = False,
) -> None:
    """Print the effective config and the file that set each key.

    The merge order, lowest priority first: the global config.yaml, the global overrides.yaml, this
    project's config.yaml, this project's overrides.yaml. The specific beats the general — a
    workspace's word wins wherever the two disagree, and the global layer still governs every key
    the workspace is silent about.

    By default this lists only the keys some file actually sets. `--all` adds the ~180 compiled-in
    defaults; they are the same on every machine, so they answer no question about YOUR config.
    """
    # The RAW flag value, and no prompt on a machine-output run: an explicit --config-dir is a full
    # replacement and must skip discovery entirely (LAYR-02), and a trust prompt on a payload
    # stream is 39-04's rule. Called ONCE — a second call re-prints the gate's notice.
    from localharness.cli.workspace import resolve_workspace_layer

    workspace = resolve_workspace_layer(
        config_dir, interactive=False if json_output else None
    )
    cfg_path = resolve_config_dir(config_dir)

    header_rows = _layer_files(cfg_path, workspace)

    try:
        # tool_registry=None deliberately: the tools.*.description family is documentation, not
        # config, and building a live registry (asyncio.run + every builtin tool) is real cost to
        # add to a read-only command that would list ~30 rows nothing can set.
        catalogue, _overlays = layered_catalogue(cfg_path, workspace)
    except ConfigNotFoundError as exc:
        if workspace is None:
            err_console.print(
                f"[bold red]Error:[/bold red] Failed to load config: {exc} "
                "Run 'localharness init' to create it."
            )
            raise typer.Exit(2)
        # D1: a workspace-only project. `load_harness` requires the GLOBAL config.yaml — that is
        # its contract, and `provider:` genuinely cannot be resolved without it — but going silent
        # here is this command refusing to answer the one question it exists to answer, in exactly
        # the state (scaffolded project, unconfigured machine) where the user most needs the
        # layer rows. So: the rows, the workspace's own keys, and one honest line saying no
        # effective config could be computed. Exit stays 2 — the machine really is not configured,
        # and nothing reading the exit code changes behavior.
        _show_unconfigured(header_rows, workspace, json_output=json_output)
        raise typer.Exit(2)
    except ConfigError as exc:
        err_console.print(f"[bold red]Error:[/bold red] Failed to load config: {exc}")
        raise typer.Exit(1)
    except _HANDLED as exc:
        # E cluster (b): doctor has always caught broadly around its config load; this command did
        # not, so a config.yaml that is a directory, holds non-UTF-8 bytes, or cannot be read ended
        # in a traceback — in the command whose job is telling you where your config lives.
        report_filesystem_error(
            exc, "read your configuration", console=err_console,
            paths=[p for _band, p in header_rows],
        )

    rows = sorted(catalogue.values(), key=lambda e: e.path)
    if not show_all:
        rows = [e for e in rows if e.winning_layer != LAYER_DEFAULT]

    if json_output:
        # typer.echo, never console.print: Rich wraps machine output at the terminal width and
        # eats `[...]` in the DATA as markup (dogfood F1, fixed in 43-02 and pinned here from
        # birth). One serializer for the whole CLI — components_cmd's, imported, not copied.
        from localharness.cli.components_cmd import _serialize_value

        payload = {
            "layers": [
                {"layer": band, "path": str(p), "exists": p.exists()}
                for band, p in header_rows
            ],
            "keys": [
                {
                    "path": e.path,
                    "value": _serialize_value(e.current_value),
                    "type": e.type_name,
                    "layer": e.winning_layer,
                    "default": _serialize_value(e.default_value),
                }
                for e in rows
            ],
        }
        typer.echo(_json.dumps(payload, indent=2))
        return

    _print_layer_rows(header_rows)

    if not rows:
        # Not reachable through a valid global config today — `provider:` is required, so at least
        # one catalogued leaf is always attributed to a file — and kept anyway: an empty table with
        # column headings and no rows reads like a failure. Recorded as deliberately ungraded.
        console.print(
            "\nNothing is overridden — every value is the shipped default. "
            "Run with --all to see them."
        )
        return

    table = Table(title="Effective config", show_lines=False)
    table.add_column("key", style="cyan", no_wrap=True)
    table.add_column("value", overflow="fold")
    table.add_column("set by", style="green")
    for e in rows:
        # display_note: `[]` in this column does not mean nothing is enforced (see provenance).
        table.add_row(
            e.path,
            escape(repr(e.current_value) + display_note(e.path, e.current_value)),
            e.winning_layer,
        )
    console.print(table)

    if not show_all:
        console.print(
            f"[dim]Showing the {len(rows)} key(s) some file sets, of {len(catalogue)} total. "
            f"Run with --all to include the {len(catalogue) - len(rows)} compiled-in "
            f"defaults.[/dim]"
        )
