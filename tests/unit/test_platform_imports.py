"""No module may need a POSIX-only module or name just to be imported (#182).

`import pwd` at the top of one CLI module made every command crash on Windows from 0.38.0 to 0.41.0. The
rule against it lived in comments. This runs on Linux too, so it fails before Windows sees the mistake.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import typer

from localharness.cli import autostart, model_cmd

_SWEEP = r"""
import importlib, os, pkgutil, signal, sys
import localharness

names = [m.name for m in pkgutil.walk_packages(localharness.__path__, "localharness.") if not m.name.endswith(".__main__")]
for name in names:  # everything outside this package loads as usual, and stays loaded
    importlib.import_module(name)
for name in [n for n in sys.modules if n == "localharness" or n.startswith("localharness.")]:
    del sys.modules[name]

for name in ("crypt", "fcntl", "grp", "pty", "pwd", "readline", "resource", "syslog", "termios", "tty"):
    sys.modules[name] = None  # `import` raises ImportError, as it does on Windows
for holder, gone in (
    (os, ("O_CLOEXEC", "O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK", "WNOHANG", "fchmod", "fork", "getegid", "geteuid", "getgid",
          "getpgid", "getpgrp", "getuid", "killpg", "mkfifo", "setsid", "statvfs", "sysconf", "tcgetpgrp", "uname")),
    (signal, ("SIGALRM", "SIGHUP", "SIGKILL", "SIGPIPE", "SIGQUIT", "SIGTSTP", "SIGUSR1", "SIGUSR2", "SIGWINCH", "setitimer")),
):
    for name in gone:
        if hasattr(holder, name):
            delattr(holder, name)

failed = []
for name in names:
    try:
        importlib.import_module(name)
    except Exception as exc:
        failed.append(f"{name}: {type(exc).__name__}: {exc}")
print(f"{len(names)} modules")
print("\n".join(failed))
sys.exit(bool(failed))
"""


def test_every_module_imports_without_posix_only_names():
    done = subprocess.run([sys.executable, "-c", _SWEEP], capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr[-2000:]


def test_autostart_yes_refuses_in_one_line_where_pwd_is_absent(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pwd", None)
    with pytest.raises(typer.Exit):
        model_cmd._own_account_only(Path("config"))
    said = capsys.readouterr()
    assert autostart.NO_MANAGER_LINE in " ".join((said.out + said.err).split())
