"""The session lock primitive, on real flock locks."""
from __future__ import annotations

import errno
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.core import filelock
from localharness.core.filelock import LockHeld, try_lock


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


needs_proc = pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="no /proc/self/fd")

HOLDER = (
    "import sys\n"
    "from pathlib import Path\n"
    "from localharness.core.filelock import try_lock\n"
    "f = try_lock(Path(sys.argv[1]))\n"
    "print('ready', flush=True)\n"
    "sys.stdin.read()\n"
)


def test_two_open_files_in_one_process_exclude_each_other_until_closed(tmp_path):
    path = tmp_path / "d" / "x.lock"
    first = try_lock(path)
    with pytest.raises(LockHeld) as held:
        try_lock(path)
    assert held.value.pid == str(os.getpid())
    first.close()
    try_lock(path).close()


def test_the_file_is_0600_in_a_0700_directory_and_holds_the_pid(tmp_path):
    path = tmp_path / "d" / "x.lock"
    with try_lock(path):
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o777 == 0o700
        assert path.read_bytes() == f"{os.getpid()}\n".encode()


def test_a_crash_never_blocks_the_next_lock(tmp_path):
    path = tmp_path / "d" / "x.lock"
    env = {k: v for k, v in os.environ.items() if k != "LOCALHARNESS_COMMIT"}
    child = subprocess.Popen([sys.executable, "-c", HOLDER, str(path)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, env=env, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        with pytest.raises(LockHeld) as held:
            try_lock(path)
        assert held.value.pid == str(child.pid)
    finally:
        child.kill()
        child.wait()
    with try_lock(path):
        assert path.read_bytes() == f"{os.getpid()}\n".encode()


def test_the_descriptor_is_closed_on_exec(tmp_path):
    with try_lock(tmp_path / "x.lock") as f:
        assert os.get_inheritable(f.fileno()) is False


@pytest.mark.parametrize("what", ["name", "directory"])
def test_a_link_is_refused_not_followed(tmp_path, what):
    outside = tmp_path / "outside"
    outside.write_text("keep")
    target = tmp_path / "target"
    target.mkdir()
    if what == "name":
        (tmp_path / "d").mkdir()
        (tmp_path / "d" / "x.lock").symlink_to(outside)
    else:
        (tmp_path / "d").symlink_to(target)
    with pytest.raises(OSError) as err:
        try_lock(tmp_path / "d" / "x.lock")
    assert not isinstance(err.value, LockHeld)
    assert outside.read_text() == "keep"
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("kind", ["directory", "fifo", "hard-link"])
def test_anything_but_a_regular_file_with_one_link_is_refused(tmp_path, kind):
    outside = tmp_path / "outside"
    outside.write_text("keep")
    path = tmp_path / "d" / "x.lock"
    path.parent.mkdir()
    if kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)
    else:
        os.link(outside, path)
    with pytest.raises(OSError) as err:
        try_lock(path)
    assert not isinstance(err.value, LockHeld)
    assert outside.read_text() == "keep"


@needs_proc
@pytest.mark.parametrize(("code", "held"), [(errno.EWOULDBLOCK, True), (errno.ENOLCK, False)])
def test_only_a_contended_errno_means_held(tmp_path, monkeypatch, code, held):
    def flock(fd, op):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(filelock.fcntl, "flock", flock)
    before = _open_fds()
    with pytest.raises(LockHeld if held else OSError) as err:
        try_lock(tmp_path / "x.lock")
    assert isinstance(err.value, LockHeld) is held
    if not held:
        assert err.value.errno == code
    assert _open_fds() == before


@needs_proc
@pytest.mark.parametrize("case", ["free", "held", "other"])
def test_without_fcntl_the_lock_is_taken_with_msvcrt(tmp_path, monkeypatch, case):
    seen = []
    failure = {"held": errno.EACCES, "other": errno.EINVAL}

    def locking(fd, mode, nbytes):
        seen.append((mode, nbytes, os.lseek(fd, 0, os.SEEK_CUR)))
        if case == "other" or (case == "held" and len(seen) > 1):
            raise OSError(failure[case], os.strerror(failure[case]))

    monkeypatch.setattr(filelock, "fcntl", None)
    monkeypatch.setattr(filelock, "msvcrt", SimpleNamespace(LK_NBLCK=2, locking=locking))
    path = tmp_path / "x.lock"
    before = _open_fds()
    if case == "free":
        with try_lock(path) as f:
            assert f.fileno() >= 0
            assert path.read_bytes() == f"{os.getpid()}\n".encode()
        assert seen == [(2, 1, filelock._PID_BYTES)]
        return
    if case == "held":
        first = try_lock(path)
        with pytest.raises(LockHeld) as held:
            try_lock(path)
        assert held.value.pid == str(os.getpid())
        first.close()
    else:
        with pytest.raises(OSError) as err:
            try_lock(path)
        assert not isinstance(err.value, LockHeld) and err.value.errno == errno.EINVAL
    assert _open_fds() == before


def test_no_lock_module_means_no_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(filelock, "fcntl", None)
    monkeypatch.setattr(filelock, "msvcrt", None)
    with pytest.raises(OSError):
        try_lock(tmp_path / "d" / "x.lock")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("written", "pid"), [
    (b"4242\x1b[31mred\n", "4242"),
    (b"\x1b[31m4242\n", "?"),
    (b"123456789012345", "1234567890"),
    (b"", "?"),
])
def test_the_holders_pid_is_read_as_digits_only(tmp_path, written, pid):
    path = tmp_path / "x.lock"
    with try_lock(path) as holder:
        holder.seek(0)
        holder.truncate()
        holder.write(written)
        with pytest.raises(LockHeld) as held:
            try_lock(path)
    assert held.value.pid == pid
