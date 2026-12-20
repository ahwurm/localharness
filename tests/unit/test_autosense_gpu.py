"""`autosense.gpu_reading` and `pci_vendors`: recorded nvidia-smi answers and a fake /sys, never the real ones."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.provider import autosense
from localharness.provider.autosense import GpuReading

pytestmark = pytest.mark.real_gpu_reading

HEADER = ("| NVIDIA-SMI 570.10.01              Driver Version: 570.10.01      CUDA Version: 13.2     |\n"
          "|   0  NVIDIA GeForce RTX 5090   |\n")
GB10_HEADER = HEADER.replace("570.10.01", "580.95.05").replace("13.2", "13.0")
HANG = "hang"
MEMORY, NAME, CAP = "--query-gpu=memory.free,memory.total", "--query-gpu=name", "--query-gpu=compute_cap"


def machine(monkeypatch, tmp_path: Path, *, smi: dict | None = None, vendors=(), vram=None, platform="linux",
            arch="x86_64") -> list[list[str]]:
    """`smi` maps a call (`memory`, `header`, `name`, `cap`) to its stdout, `(code, stdout)` or HANG; None: not installed.
    `vendors` is one sysfs card each; `vram` maps a card's index to (total, used). Returns the calls made."""
    calls: list[list[str]] = []

    def run(argv, **kwargs):
        calls.append(list(argv))
        key = ("memory" if MEMORY in argv else "name" if NAME in argv else "cap" if CAP in argv else "header")
        answer = smi.get(key, (1, ""))
        if answer == HANG:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        code, out = answer if isinstance(answer, tuple) else (0, answer)
        return SimpleNamespace(returncode=code, stdout=out, stderr="")

    monkeypatch.setattr(autosense, "which_outside_cwd", lambda exe: "/usr/bin/nvidia-smi" if smi is not None else None)
    monkeypatch.setattr(autosense, "subprocess", SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired))
    drm = tmp_path / "drm"
    drm.mkdir()
    for i, vendor in enumerate(vendors):
        (drm / f"card{i}" / "device").mkdir(parents=True)
        (drm / f"card{i}" / "device" / "vendor").write_text(f"{vendor}\n")
        if (i in (vram or {})):
            total, used = vram[i]
            (drm / f"card{i}" / "device" / "mem_info_vram_total").write_text(f"{total}\n")
            (drm / f"card{i}" / "device" / "mem_info_vram_used").write_text(f"{used}\n")
    monkeypatch.setattr(autosense, "_SYSFS_DRM", drm)
    monkeypatch.setattr(autosense.sys, "platform", platform)
    monkeypatch.setattr(autosense.platform, "machine", lambda: arch)
    return calls


def test_a_5090_is_read_whole(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, vendors=["0x10de"],
            smi={"memory": "31000, 32607\n", "header": HEADER, "name": "NVIDIA GeForce RTX 5090\n", "cap": "12.0\n"})
    assert autosense.gpu_reading() == GpuReading(
        "nvidia", "ok", name="NVIDIA GeForce RTX 5090", driver="570.10.01", cuda=(13, 2), compute_cap=(12, 0),
        total=32607 * 2**20, free=31000 * 2**20)


def test_gb10_memory_that_reads_na_on_aarch64_is_unified(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, arch="aarch64",
            smi={"memory": "[N/A], [N/A]\n", "header": GB10_HEADER, "name": "NVIDIA GB10\n", "cap": "12.1\n"})
    reading = autosense.gpu_reading()
    assert (reading.kind, reading.unified, reading.free, reading.total, reading.cuda) == ("nvidia", True, None, None, (13, 0))


def test_na_memory_on_x86_is_a_discrete_card_that_cannot_be_read(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, smi={"memory": "[N/A], [N/A]\n", "header": HEADER})
    reading = autosense.gpu_reading()
    assert (reading.kind, reading.smi, reading.unified, reading.free, reading.total) == ("nvidia", "ok", False, None, None)


def test_no_gpu_at_all(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, vendors=["0x8086"])
    assert autosense.gpu_reading() == GpuReading()


def test_a_hang_costs_one_call_and_skips_the_info_calls(monkeypatch, tmp_path) -> None:
    calls = machine(monkeypatch, tmp_path, vendors=["0x10de"], smi={"memory": HANG})
    assert autosense.gpu_reading() == GpuReading("nvidia", "failed", "timed out")
    assert len(calls) == 1


def test_a_non_zero_exit_says_its_first_line(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, vendors=["0x10de"],
            smi={"memory": (9, "\nNVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\nMake sure.\n")})
    assert autosense.gpu_reading() == GpuReading(
        "nvidia", "failed", "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.")


def test_a_missing_program_with_an_nvidia_card_in_sysfs_is_not_no_gpu(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, vendors=["0x10de"])
    assert autosense.gpu_reading() == GpuReading("nvidia", "absent")


def test_a_failing_program_with_no_nvidia_card_is_no_gpu(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, smi={"memory": (9, "no devices")})
    assert autosense.gpu_reading().kind is None


def test_a_header_that_does_not_parse_leaves_driver_and_cuda_unknown(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, smi={"memory": "100, 200\n", "header": "garbage\n", "name": "X\n", "cap": "8.9\n"})
    reading = autosense.gpu_reading()
    assert (reading.driver, reading.cuda, reading.name, reading.compute_cap, reading.free) == (None, None, "X", (8, 9), 100 * 2**20)


def test_a_driver_with_no_compute_cap_field_unknowns_only_it(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, smi={"memory": "100, 200\n", "header": HEADER, "name": "X\n", "cap": (2, "Field not found")})
    reading = autosense.gpu_reading()
    assert (reading.compute_cap, reading.cuda, reading.name) == (None, (13, 2), "X")


def test_two_cards_read_the_lowest_compute_cap_the_first_name_and_the_first_memory(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, smi={"memory": "100, 200\n300, 400\n", "header": HEADER,
                                        "name": "NVIDIA GeForce RTX 5090\nNVIDIA GeForce GTX 1080\n", "cap": "12.0\n6.1\n"})
    reading = autosense.gpu_reading()
    assert (reading.compute_cap, reading.name, reading.free, reading.total) == ((6, 1), "NVIDIA GeForce RTX 5090", 100 * 2**20, 200 * 2**20)


def test_an_nvidia_and_an_amd_card_together_are_nvidia(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, vendors=["0x1002", "0x10de"], smi={"memory": "100, 200\n", "header": HEADER})
    assert autosense.gpu_reading().kind == "nvidia"


def test_amd_reads_the_larger_vram_of_two_devices(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, vendors=["0x1002", "0x1002"], vram={0: (512 * 2**20, 2**20), 1: (16 * 2**30, 2**30)})
    assert autosense.gpu_reading() == GpuReading("amd", total=16 * 2**30, free=15 * 2**30)


def test_amd_without_vram_files_has_no_memory(monkeypatch, tmp_path) -> None:
    machine(monkeypatch, tmp_path, vendors=["0x1002"])
    assert autosense.gpu_reading() == GpuReading("amd")


@pytest.mark.parametrize("arch, expected", [("arm64", GpuReading("apple", unified=True)), ("x86_64", GpuReading())])
def test_apple_silicon_is_unified_and_an_intel_mac_is_nothing(monkeypatch, tmp_path, arch, expected) -> None:
    machine(monkeypatch, tmp_path, platform="darwin", arch=arch)
    assert autosense.gpu_reading() == expected


@pytest.mark.parametrize("platform, expected", [("linux", {"0x10de"}), ("darwin", set()), ("win32", set())])
def test_pci_vendors_is_linux_only(monkeypatch, tmp_path, platform, expected) -> None:
    machine(monkeypatch, tmp_path, vendors=["0x10de"], platform=platform)
    assert autosense.pci_vendors() == expected


def test_free_memory_and_the_reading_share_one_parse(monkeypatch) -> None:
    monkeypatch.setattr(autosense, "_run_nvidia_smi", lambda: "100, 200\n")
    mem = autosense.free_memory(SimpleNamespace(unified_reserve_ratio=0.1))
    assert (mem.free_bytes, mem.total_bytes, mem.source) == (100 * 2**20, 200 * 2**20, "nvidia-smi")
    assert autosense._memory("[N/A], [N/A]") is None
