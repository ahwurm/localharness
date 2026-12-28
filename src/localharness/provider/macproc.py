"""What `/proc` tells the harness about a process, asked of macOS itself.

macOS has no `/proc`, so nothing could prove that a pidfile's process was the harness's own launch, and every
stop and `/model` switch was refused. These are the kernel's own answers, through ctypes: `ps` would join the
arguments with spaces, and a model path may hold one. An answer that is missing, cut short or out of shape is
None, and the caller refuses."""
from __future__ import annotations

import ctypes
import functools
import os
import struct

PORT_VARIABLES = (b"LLAMA_ARG_PORT", b"OLLAMA_HOST")
"""The only environment entries kept, because a launch may name its port in one. The rest, keys included, is dropped."""

ARGS_CAP = 1 << 20  # KERN_ARGMAX: macOS allows no more for arguments and environment together

_PIDTBSDINFO, _FIND_ZOMBIES, _SZOMB = 3, 1, 5
_CTL_KERN, _KERN_PROCARGS2 = 1, 49


class _BsdInfo(ctypes.Structure):
    """`struct proc_bsdinfo` of <sys/proc_info.h>."""

    _fields_ = [
        *((name, ctypes.c_uint32) for name in ("flags", "status", "xstatus", "pid", "ppid", "uid", "gid", "ruid", "rgid",
                                               "svuid", "svgid", "reserved")),
        ("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32),
        *((name, ctypes.c_uint32) for name in ("nfiles", "pgid", "pjobc", "tdev", "tpgid")),
        ("nice", ctypes.c_int32), ("start_s", ctypes.c_uint64), ("start_us", ctypes.c_uint64),
    ]


@functools.cache
def _system() -> ctypes.CDLL:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    lib.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    lib.sysctl.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                           ctypes.c_void_p, ctypes.c_size_t]
    for call in (lib.proc_pidinfo, lib.proc_pidpath, lib.sysctl):
        call.restype = ctypes.c_int
    return lib


def info(pid: int) -> tuple[int, int, bool] | None:
    """(effective uid, start time in microseconds, whether it is a zombie), or None when no such process can be read."""
    told = _BsdInfo()
    size = ctypes.sizeof(told)
    if _system().proc_pidinfo(pid, _PIDTBSDINFO, _FIND_ZOMBIES, ctypes.byref(told), size) != size or told.pid != pid:
        return None
    return told.uid, told.start_s * 1_000_000 + told.start_us, told.status == _SZOMB


def stat_line(pid: int) -> bytes | None:
    """The state, session and start time in the shape of a `/proc/<pid>/stat` line, so its one parser serves both systems."""
    told = info(pid)
    if told is None:
        return None
    _, start, zombie = told
    try:
        session = os.getsid(pid)
    except OSError:  # a zombie has none left to name
        session = 0
    return b"%d (macos) %s 0 0 %d%s %d" % (pid, b"Z" if zombie else b"S", session, b" 0" * 15, start)


def executable(pid: int) -> str | None:
    """The program the process runs. A framework build of Python runs as `Python`; every other spells it lower case."""
    buf = ctypes.create_string_buffer(4096)  # PROC_PIDPATHINFO_MAXSIZE
    length = _system().proc_pidpath(pid, buf, len(buf))
    if length <= 0:
        return None
    folder, name = os.path.split(os.fsdecode(buf.raw[:length]))
    return os.path.join(folder, "python" if name == "Python" else name)


def arguments(pid: int) -> tuple[tuple[str, ...], dict[str, str]] | None:
    """The process's exact arguments, and the `PORT_VARIABLES` of its environment."""
    buf, size = ctypes.create_string_buffer(ARGS_CAP), ctypes.c_size_t(ARGS_CAP)
    if _system().sysctl((ctypes.c_int * 3)(_CTL_KERN, _KERN_PROCARGS2, pid), 3, buf, ctypes.byref(size), None, 0) != 0:
        return None
    return parse_arguments(buf.raw[:size.value])


def parse_arguments(raw: bytes) -> tuple[tuple[str, ...], dict[str, str]] | None:
    """A KERN_PROCARGS2 answer: a count, the path given to exec, NUL padding, that many arguments, the environment.

    A process can rewrite its own, so a count that does not fit what follows is None, never a guess."""
    path_end = raw.find(b"\0", 4)
    if len(raw) < 4 or path_end < 0:
        return None
    count = struct.unpack_from("=i", raw)[0]
    strings = raw[path_end:].lstrip(b"\0").split(b"\0")
    if not 0 < count < len(strings):
        return None
    ports = {}
    for entry in strings[count:]:
        name, _, value = entry.partition(b"=")
        if name in PORT_VARIABLES:
            ports.setdefault(os.fsdecode(name), os.fsdecode(value))
    return tuple(os.fsdecode(s) for s in strings[:count]), ports
