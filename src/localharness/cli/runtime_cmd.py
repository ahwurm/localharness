"""`localharness runtime install llamacpp`: fetch, check and install a llama.cpp build that uses this machine's GPU."""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import NoReturn, Optional

import typer
from rich.console import Console

from localharness.cli.workspace import local_operator, raw_settings, shown_path, visible_text, write_overlay_validated
from localharness.config import trust
from localharness.config.overlay import deep_merge
from localharness.config.paths import resolve_config_dir
from localharness.core.run_folder import agent_command
from localharness.provider import autosense, llamacpp_pin, llamacpp_runtime
from localharness.provider.llamacpp_runtime import InstallError, NoBuild
from localharness.provider.runtimes import row_of

runtime_app = typer.Typer(name="runtime", help="Install a model runtime the harness can launch.", no_args_is_help=True)
console = Console()
err_console = Console(stderr=True)

NAME_LINE = "runtime install takes llamacpp; vLLM is installed by localharness init"
BINARY_SET = "server.binary set in overrides.yaml; localharness start asks about it once"
BINARY_NO_RECORD = ("server.binary not set: this machine has no record yet, so start would adopt it unasked. "
                    "Run localharness start on a terminal, then this command again")
BINARY_MOVED = ("server.binary was {old}, now {new}; localharness start asks about it once, "
                "and a model armed at boot does not start until you answer")
COMPONENTS_SET = "to use this build: localharness components set server.binary {new}"
BINARY_KEPT = "server.binary is already {path}; " + COMPONENTS_SET
BINARY_NOT_WRITTEN = "server.binary not written; " + COMPONENTS_SET
NO_CONFIG = "init and start find it from here"
ALREADY = "llama.cpp {tag} ({variant}) is already installed: {path}"
ALREADY_NO_GPU = ("llama.cpp {tag} is installed at {path} but could not use the GPU now: {why}. "
                  "Update or repair the driver, then run this again.")


def _fail(line: str, code: int = 1) -> NoReturn:
    err_console.print(line, markup=False, soft_wrap=True)
    raise typer.Exit(code)


def _say(line: str) -> None:
    console.print(line, markup=False, soft_wrap=True)


def _write_binary(config_path: Path, path: str) -> bool:
    from localharness.registry import set_value_in_dict

    return write_overlay_validated(
        config_path, lambda d: set_value_in_dict(d, "server.binary", path), [("server.binary", None, path)],
        actor_detail="localharness runtime install: llama-server installed under the config folder")


def _point_binary(config_path: Path, new: str) -> None:
    """Say, and where it is safe write, what `server.binary` should be now that `new` is installed."""
    if not (config_path / "config.yaml").is_file():
        return _say(NO_CONFIG)
    config, overrides = raw_settings(config_path)
    server = deep_merge(*({} if not isinstance(r.get("server"), dict) else r["server"] for r in (config, overrides)))
    if not getattr(row_of(server.get("runtime")), "path_binary", None):
        return
    old, recorded = server.get("binary"), trust.recorded_machine(config_path) is not None
    if old:
        if str(old) == new:
            return
        if not (llamacpp_runtime.is_managed(old, config_path) and recorded and local_operator(False)):
            return _say(BINARY_KEPT.format(path=shown_path(old), new=shown_path(new)))
    elif not recorded:
        return _say(BINARY_NO_RECORD)
    if not _write_binary(config_path, new):
        return _say(BINARY_NOT_WRITTEN.format(new=shown_path(new)))
    _say(BINARY_MOVED.format(old=shown_path(old), new=shown_path(new)) if old else BINARY_SET)


@runtime_app.command(
    "install",
    help="Download a llama.cpp build that uses this machine's GPU into <config dir>/runtimes/, check it, and point "
         "server.binary at it. No sudo. Installs nothing where no such build exists for this machine.")
def install(
    name: str = typer.Argument(..., help="llamacpp"),
    config_dir: Optional[str] = typer.Option(None, "--config-dir", help="Config directory."),
) -> None:
    if agent_command():
        from localharness.agent.verdict import OWN_CLI_DENY_REASON

        _fail(OWN_CLI_DENY_REASON, 2)
    if name != "llamacpp":
        _fail(NAME_LINE, 2)
    config_path = resolve_config_dir(config_dir)
    build = llamacpp_runtime.choose_build(sys.platform, platform.machine(), autosense.gpu_reading())
    if isinstance(build, NoBuild):
        _fail(build.reason)
    if (folder := llamacpp_runtime.installed(config_path, build)) is not None:
        gpu, why = llamacpp_runtime.gpu_device(folder / "llama-server", llamacpp_runtime.device_env(), build.variant)
        if not gpu:
            _fail(ALREADY_NO_GPU.format(tag=llamacpp_pin.TAG, path=shown_path(folder), why=visible_text(why)))
        if os.path.realpath(llamacpp_runtime.home_of(config_path) / "current") != os.path.realpath(folder):
            llamacpp_runtime.point_current(llamacpp_runtime.home_of(config_path), folder)
        _say(ALREADY.format(tag=llamacpp_pin.TAG, variant=build.variant, path=shown_path(folder)))
        return _point_binary(config_path, llamacpp_runtime.managed(config_path) or str(folder / "llama-server"))
    try:
        folder, gpu = llamacpp_runtime.install(build, config_path, _say)
    except InstallError as exc:
        _fail(str(exc))
    binary = llamacpp_runtime.managed(config_path) or str(folder / "llama-server")
    _say(f"installed: {shown_path(folder)}")
    _say(f"GPU: {visible_text(gpu)}")
    _say(f"llama-server: {shown_path(binary)}")
    _point_binary(config_path, binary)
