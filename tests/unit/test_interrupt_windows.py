
import asyncio
import signal

from localharness.core.interrupt import Guard


def test_guard_uses_python_signal_handlers_when_asyncio_does_not_support_them(
    monkeypatch,
):
    guard = Guard([signal.SIGTERM], lambda: None)
    loop = asyncio.new_event_loop()
    calls = []

    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    monkeypatch.setattr(
        loop,
        "add_signal_handler",
        lambda *args: (_ for _ in ()).throw(NotImplementedError()),
    )
    monkeypatch.setattr(
        signal,
        "signal",
        lambda signum, handler: calls.append((signum, handler)),
    )

    try:
        guard.repl(loop.create_future())
        guard.teardown()

        assert len(calls) == 2
        assert all(signum == signal.SIGTERM for signum, _ in calls)
        assert calls[0][1] != guard._on_idle_signal
        assert calls[1][1].__defaults__[0] == guard._first
    finally:
        loop.close()


def test_guard_cleanup_handles_unsupported_asyncio_signal_removal(monkeypatch):
    guard = Guard([signal.SIGTERM], lambda: None)
    loop = asyncio.new_event_loop()

    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    monkeypatch.setattr(
        loop,
        "add_signal_handler",
        lambda *args: (_ for _ in ()).throw(NotImplementedError()),
    )
    monkeypatch.setattr(
        loop,
        "remove_signal_handler",
        lambda *args: (_ for _ in ()).throw(NotImplementedError()),
    )
    monkeypatch.setattr(signal, "signal", lambda *args: None)

    try:
        guard.repl(loop.create_future())
        guard.restore()
    finally:
        loop.close()
