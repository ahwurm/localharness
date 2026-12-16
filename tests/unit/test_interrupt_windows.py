"""A loop that takes no signal handlers, as every loop on Windows: the guard binds Python's own."""
from __future__ import annotations

import asyncio
import signal

from localharness.core import interrupt

TERM = signal.SIGTERM


def test_each_state_binds_its_own_handler_and_restore_puts_the_first_one_back():
    def unsupported(*args):
        raise NotImplementedError

    async def states(guard):
        loop = asyncio.get_running_loop()
        loop.add_signal_handler = loop.remove_signal_handler = unsupported
        guard.repl(asyncio.current_task())
        repl = signal.getsignal(TERM)
        guard.teardown()
        teardown = signal.getsignal(TERM)
        guard.idle()
        return repl, teardown, signal.getsignal(TERM)

    before = signal.getsignal(TERM)
    guard = interrupt.install(("SIGTERM",), lambda: None)
    try:
        repl, teardown, idle = asyncio.run(states(guard))
    finally:
        guard.restore()
    assert idle == guard._on_idle_signal and len({before, repl, teardown, idle}) == 4
    assert signal.getsignal(TERM) is before
