"""LocalHarness CLI entry point."""
import os
import sys

import typer

from localharness import resolved_version

from localharness.cli.acp_cmd import acp_cmd
from localharness.cli.agent_cmd import agent_app
from localharness.cli.askrate_cmd import ask_rate
from localharness.cli.bench_cmd import bench_app
from localharness.cli.components_cmd import components_app
from localharness.cli.config_cmd import config_app
from localharness.cli.doctor_cmd import doctor
from localharness.cli.init_cmd import init_app
from localharness.cli.model_cmd import model
from localharness.cli.plugin_mount import PluginCommandGroup
from localharness.cli.plugins_cmd import plugins_app
from localharness.cli.run_cmd import RUN_HELP, run_app
from localharness.cli.runtime_cmd import runtime_app
from localharness.cli.serve_cmd import serve
from localharness.cli.skills_cmd import skills
from localharness.cli.start_cmd import start_app
from localharness.cli.update_cmd import update
from localharness.cli.validate_cmd import validate
from localharness.core.run_folder import COMMIT_MARKER

app = typer.Typer(
    name="localharness",
    help="Model-agnostic hierarchical agent harness for local LLMs.",
    add_completion=True,
    no_args_is_help=True,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
    # PAPI-06: an ON plugin's commands are listed from its manifest and imported only when run.
    cls=PluginCommandGroup,
)

app.command("init")(init_app)
app.command("start")(start_app)
app.command("run", help=RUN_HELP, short_help="Do one task and exit.")(run_app)
app.command("doctor")(doctor)
app.command("skills")(skills)
app.command("validate")(validate)
app.command("model")(model)
app.command("update")(update)
# The Zed / Agent Client Protocol server (PRD §4). Visible: it is the verb a Zed
# `agent_servers` entry runs, and a hidden command cannot be discovered from `--help`.
app.command("acp")(acp_cmd)
# Internal instrument for the permission classifier, not a marketed verb (PRD §10).
app.command("ask-rate", hidden=True)(ask_rate)
# The autostart unit's body (spec 20 §9.3): its `ExecStart` runs it, a person never does.
app.command("serve", hidden=True)(serve)
app.add_typer(agent_app, name="agent")
app.add_typer(bench_app, name="bench")
app.add_typer(components_app, name="components")
app.add_typer(config_app, name="config")
app.add_typer(plugins_app, name="plugins")
app.add_typer(runtime_app, name="runtime")


def _version_callback(value: bool) -> None:
    """`localharness --version` — a user's reflexive first command. Reports the in-source
    __version__ (source of truth); editable/live installs read stale dist metadata (#97)."""
    if value:
        typer.echo(f"localharness {resolved_version()}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Model-agnostic hierarchical agent harness for local LLMs."""


def main() -> None:
    """Entry point registered in pyproject.toml."""
    # Windows consoles commonly default to a legacy codepage even though our output (doctor's
    # checkmarks, rich's box-drawing) is UTF-8 — reconfigure so it doesn't UnicodeEncodeError.
    # Best-effort: some stream wrappers (pytest capture, certain redirects) lack reconfigure.
    try:
        for s in (sys.stdout, sys.stderr):
            if hasattr(s, "reconfigure"):
                s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    # Before app(): Click runs the eager --version and resolves a plugin's verb ahead of any callback.
    if COMMIT_MARKER in os.environ:
        from localharness.agent.verdict import OWN_CLI_DENY_REASON, own_cli_read_only

        if not own_cli_read_only(tuple(sys.argv[1:])):
            sys.exit(OWN_CLI_DENY_REASON)
    app()
