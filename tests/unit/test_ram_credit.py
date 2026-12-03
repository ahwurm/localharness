"""A swap prices the target against the RAM its verified incumbent returns on exit: anonymous and shared pages of the proven process tree."""
from __future__ import annotations

import pytest

from localharness.provider import autosense, lifecycle, procfs, server
from localharness.provider.autosense import FreeMemory
from tests.unit.procfs_support import fake_proc, real_uid  # noqa: F401
from tests.unit.test_plan_launch_floor import _flash as _llama_flash, _world
from tests.unit.test_strata_price import _spec as _strata_spec
from tests.unit.test_strata_activate import world  # noqa: F401
from tests.unit.test_swap_floor import (  # noqa: F401
    MEM_TOTAL, AUTO, FLOOR, GIB, INCUMBENT, Reporter, _flash, _incumbent, _smi, _swap, SMI)


@pytest.fixture
def proc(fake_proc):  # noqa: F811
    return fake_proc


KB = 1024
START = 4242


def _proc(fake, pid, *, anon=0, shmem=0, file=0, uid=None, kids=(), start=START):
    d = fake.process(pid, start_time=start)
    uid = real_uid() if uid is None else uid
    (d / "status").write_text(f"Name:\tx\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nRssAnon:\t{anon} kB\nRssFile:\t{file} kB\nRssShmem:\t{shmem} kB\n")
    (d / "task" / str(pid)).mkdir(parents=True, exist_ok=True)
    (d / "task" / str(pid) / "children").write_text(" ".join(map(str, kids)))


def test_the_reader_sums_anonymous_and_shared_memory_over_the_pid_and_its_children_and_never_the_mapped_files(proc):
    _proc(proc, 10, anon=1000, shmem=100, file=9_000_000, kids=[11, 12])
    _proc(proc, 11, anon=20, shmem=3, file=5_000_000, kids=[13])
    _proc(proc, 12, anon=5)
    _proc(proc, 13, shmem=1)
    assert procfs.held_ram(10, START) == (1000 + 100 + 20 + 3 + 5 + 1) * KB


def test_a_child_of_another_uid_is_not_counted(proc):
    _proc(proc, 10, anon=100, kids=[11, 12])
    _proc(proc, 11, anon=50, uid=real_uid() + 1, kids=[13])
    _proc(proc, 12, anon=7)
    _proc(proc, 13, anon=900)
    assert procfs.held_ram(10, START) == 107 * KB


def test_a_root_of_another_uid_credits_nothing(proc):
    _proc(proc, 10, anon=100, uid=real_uid() + 1)
    assert procfs.held_ram(10, START) == 0


def _chain(fake, length):
    for i in range(length):
        _proc(fake, 10 + i, anon=1, kids=[11 + i] if i < length - 1 else [])


def test_a_tree_four_levels_deep_counts_and_a_fifth_level_credits_nothing(proc):
    _chain(proc, 5)
    assert procfs.held_ram(10, START) == 5 * KB
    _chain(proc, 6)
    assert procfs.held_ram(10, START) == 0


def test_a_tree_of_64_processes_counts_and_a_65th_credits_nothing(proc):
    _proc(proc, 10, anon=1, kids=range(11, 74))
    for pid in range(11, 74):
        _proc(proc, pid, anon=1)
    assert procfs.held_ram(10, START) == 64 * KB
    _proc(proc, 10, anon=1, kids=range(11, 75))
    _proc(proc, 74, anon=1)
    assert procfs.held_ram(10, START) == 0


@pytest.mark.parametrize("damage", ["status", "children", "child status", "short status"])
def test_any_unreadable_file_credits_nothing_for_the_whole_incumbent(proc, damage):
    _proc(proc, 10, anon=100, kids=[11])
    _proc(proc, 11, anon=50)
    root = proc.root
    {"status": lambda: (root / "10" / "status").unlink(),
     "children": lambda: (root / "10" / "task" / "10" / "children").unlink(),
     "child status": lambda: (root / "11" / "status").unlink(),
     "short status": lambda: (root / "11" / "status").write_text("Uid:\t1\n")}[damage]()
    assert procfs.held_ram(10, START) == 0


def test_a_reused_pid_credits_nothing(proc):
    _proc(proc, 10, anon=100)
    assert procfs.held_ram(10, START + 1) == 0


def test_a_vanished_pid_credits_nothing(proc):
    assert procfs.held_ram(10, START) == 0


def _record(exe="/x/llama-server"):
    return procfs.ProcRecord(4321, 0, (exe,), exe, None, START, None, None, ())


def _credit(monkeypatch, *, rec, launch, held=3 * GIB, stopping=True):
    """`memory_after_launch` with `procfs.held_ram` answering `held`, or failing the test if asked."""
    _world(monkeypatch, available=48.0)
    _smi(monkeypatch, SMI)
    asked: list[tuple[int, int]] = []
    monkeypatch.setattr(procfs, "read_process", lambda pid: rec)
    monkeypatch.setattr(procfs, "held_ram", lambda pid, start: asked.append((pid, start)) or held)
    return lifecycle.memory_after_launch(AUTO, launch, stopping=stopping), asked


VERIFIED = procfs.Launch(4321, START, 8080, "spawned", True)


def test_a_verified_launch_credits_what_its_process_tree_holds(monkeypatch):
    got, asked = _credit(monkeypatch, rec=_record(), launch=VERIFIED)
    assert got.ram_held == 3 * GIB and asked == [(4321, START)]


def test_a_launch_with_no_recorded_start_credits_no_ram(monkeypatch):
    got, asked = _credit(monkeypatch, rec=_record(), launch=procfs.Launch(4321, None, 8080, "spawned", True))
    assert got.ram_held == 0 and asked == []


def test_the_start_asked_for_is_the_one_the_launch_proved_not_a_fresh_read(monkeypatch):
    rec = procfs.ProcRecord(4321, 0, ("x",), "/x/llama-server", None, START + 1, None, None, ())
    _, asked = _credit(monkeypatch, rec=rec, launch=VERIFIED)
    assert asked == [(4321, START)]


def test_an_inflated_credit_is_capped_once_at_the_memory_in_use_everywhere_it_is_seen(monkeypatch, tmp_path):
    got, _ = _credit(monkeypatch, rec=_record(), launch=VERIFIED, held=500 * GIB)
    in_use = MEM_TOTAL - 48 * GIB
    assert got.ram_held == in_use
    assert autosense._meminfo(got)["MemAvailable"] == MEM_TOTAL
    unified = autosense.memory_after_stop(FreeMemory(2 * GIB, 121 * GIB, "meminfo"), None, got.ram_held)
    assert unified.free_bytes == 2 * GIB + in_use


def test_the_refusal_sentence_prints_the_capped_credit(monkeypatch, tmp_path):
    _refusal(monkeypatch, tmp_path, 500 * GIB)
    monkeypatch.setattr(autosense, "_read_meminfo", lambda: {"MemTotal": 40 * GIB, "MemAvailable": 10 * GIB})
    text = lifecycle.swap_refusal(_flash(tmp_path), _incumbent(), config_dir=tmp_path, autosense=AUTO, floor=FLOOR)
    assert f"That counts the 30.0 GiB stopping {INCUMBENT} frees; {INCUMBENT} keeps serving." in text


def test_a_docker_launch_credits_no_ram(monkeypatch):
    got, asked = _credit(monkeypatch, rec=_record("/usr/bin/docker"), launch=VERIFIED)
    assert got.ram_held == 0 and asked == []


def test_a_launch_that_is_not_ours_credits_no_ram(monkeypatch):
    got, asked = _credit(monkeypatch, rec=_record(), launch=None)
    assert got.ram_held == 0 and asked == []


def test_a_launch_whose_process_cannot_be_read_credits_no_ram(monkeypatch):
    got, asked = _credit(monkeypatch, rec=procfs.ProcRefusal("is gone"), launch=VERIFIED)
    assert got.ram_held == 0 and asked == []


def test_unified_memory_adds_the_credit_to_what_is_free_and_never_passes_the_total():
    mem = FreeMemory(2 * GIB, 121 * GIB, "meminfo")
    assert autosense.memory_after_stop(mem, None, 13 * GIB) == FreeMemory(15 * GIB, 121 * GIB, "meminfo", 13 * GIB)
    assert autosense.memory_after_stop(mem, None, 500 * GIB).free_bytes == 121 * GIB
    assert autosense.memory_after_stop(mem, None) == mem


def test_the_lifted_figure_is_capped_at_the_memory_in_use(monkeypatch):
    monkeypatch.setattr(autosense, "_read_meminfo", lambda: {"MemTotal": 64 * GIB, "MemAvailable": 50 * GIB})

    def lift(held):
        return autosense._meminfo(FreeMemory(0, 0, "nvidia-smi", held))["MemAvailable"]

    assert lift(3 * GIB) == 53 * GIB
    assert lift(900 * GIB) == 64 * GIB
    assert autosense._meminfo(None)["MemAvailable"] == 50 * GIB


def _gpu(ram_held=0):
    return FreeMemory(int(30.2 * GIB), int(31.8 * GIB), "nvidia-smi", ram_held)


def _plan(spec, tmp_path, **kw):
    return lifecycle.plan_launch(spec, lifecycle.sense_launch(spec, tmp_path, AUTO, **kw),
                                 server.launch_decision(spec, False), autosense=AUTO, api_key_held=False)


@pytest.fixture(params=["strata", "llamacpp"])
def target(request, tmp_path):
    return _strata_spec(tmp_path) if request.param == "strata" else _llama_flash(tmp_path)


def test_a_credit_larger_than_the_ram_shortfall_prices_the_target_as_fit(tmp_path, monkeypatch, target):
    _world(monkeypatch, available=48.0)
    with pytest.raises(server.LaunchRefused, match="experts need 40.0 GiB of RAM"):
        _plan(target, tmp_path, memory=_gpu())
    assert _plan(target, tmp_path, memory=_gpu(3 * GIB)).report.mode == "fit"


def test_a_credit_smaller_than_the_ram_shortfall_still_refuses(tmp_path, monkeypatch, target):
    _world(monkeypatch, available=48.0)
    with pytest.raises(server.LaunchRefused, match="experts need 40.0 GiB of RAM"):
        _plan(target, tmp_path, memory=_gpu(GIB // 10))


def test_sensing_without_a_memory_reads_the_ram_as_it_is(tmp_path, monkeypatch, target):
    _world(monkeypatch, available=48.0)
    assert lifecycle.sense_launch(target, tmp_path, AUTO, memory=_gpu(3 * GIB)).meminfo["MemAvailable"] == 51 * GIB
    assert lifecycle.sense_launch(target, tmp_path, AUTO).meminfo["MemAvailable"] == 48 * GIB


def _refusal(monkeypatch, tmp_path, held):
    _world(monkeypatch, available=48.0)
    _smi(monkeypatch, SMI)
    monkeypatch.setattr(procfs, "read_launch", lambda *a, **kw: VERIFIED)
    monkeypatch.setattr(procfs, "read_process", lambda pid: _record())
    monkeypatch.setattr(procfs, "held_ram", lambda pid, start: held)
    monkeypatch.setattr(lifecycle.os, "kill", lambda *a: pytest.fail("a pid was signalled"))
    return lifecycle.swap_refusal(_flash(tmp_path), _incumbent(), config_dir=tmp_path, autosense=AUTO, floor=FLOOR)


def test_a_swap_refusal_with_a_credit_that_is_too_small_says_what_was_counted_and_names_the_incumbent_once(monkeypatch, tmp_path):
    text = _refusal(monkeypatch, tmp_path, GIB // 2)
    assert text.endswith(f"That counts the 0.5 GiB stopping {INCUMBENT} frees; {INCUMBENT} keeps serving.")
    assert text.count("keeps serving") == 1 and "cannot run here: its experts need 40.0 GiB of RAM" in text


def test_a_swap_refusal_with_no_credit_is_the_plain_sentence(monkeypatch, tmp_path):
    text = _refusal(monkeypatch, tmp_path, 0)
    assert "That counts" not in text and text.endswith(f"or pick a smaller quant. {INCUMBENT} keeps serving.")


def test_a_credit_that_covers_the_shortfall_lets_the_swap_pass(monkeypatch, tmp_path):
    assert _refusal(monkeypatch, tmp_path, 3 * GIB) is None


class Planning:
    """A strategy whose activation plans the way the real one does: against fresh memory, after the stop."""
    plans_launch = True

    def __init__(self, spec, log) -> None:
        self.spec, self.log = spec, log

    def launch_identity(self, spec):
        return None

    async def stop(self, spec, config_dir):
        self.log.append(f"stop:{spec.served_name}")

    async def activate(self, spec, config_dir, base_url, *, floor=None, **kw):
        self.log.append(f"activate:{spec.served_name}")
        if spec.served_name != INCUMBENT:
            lifecycle.plan_launch(spec, lifecycle.sense_launch(spec, config_dir, AUTO), server.launch_decision(spec, False),
                                  autosense=AUTO, api_key_held=False, floor=floor)
        return lifecycle.LiveEndpoint(base_url, ["m"], 1)


async def test_a_credit_that_the_stop_does_not_deliver_ends_with_the_incumbent_back_and_the_target_never_started(
        monkeypatch, tmp_path):
    log: list[str] = []
    monkeypatch.setattr(lifecycle, "GPU_FREE_SETTLE_SECONDS", 0.0)
    monkeypatch.setattr(lifecycle, "strategy_for", lambda spec, *, unit: Planning(spec, log))
    assert _refusal(monkeypatch, tmp_path, 3 * GIB) is None
    reporter = Reporter()
    outcome = await _swap(tmp_path, _incumbent(), _flash(tmp_path), reporter)
    target = _flash(tmp_path).spec.served_name
    assert log == [f"stop:{INCUMBENT}", f"activate:{target}", f"stop:{target}", f"activate:{INCUMBENT}"]
    assert outcome.stage == "launch" and outcome.restored == _incumbent()
    assert reporter.calls == ["freed", "restored", "line"] and "launched" not in reporter.calls
    assert "cannot run here: its experts need 40.0 GiB of RAM" in reporter.lines[0]
