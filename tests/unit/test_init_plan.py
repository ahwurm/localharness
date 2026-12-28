"""`localharness init --plan`: what a machine can run and what is missing, read and never written.
Every machine below is a stand-in: the GPU reading, memory, platform, PATH, server probe and service manager are faked."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

import localharness.cli.init_cmd as init_cmd
from localharness.cli import library
from localharness.cli.app import app
from localharness.provider import autosense, model_library, units
from localharness.provider import server as managed_server
from localharness.provider.autosense import GpuReading
from localharness.provider.detector import DetectorResult
from localharness.provider.refarch import DGX_SPARK, RTX_4060
from tests.unit.test_init_discovery_records import _model

pytestmark = pytest.mark.real_gpu_reading
runner = CliRunner()
real_reading = autosense.gpu_reading
MIB = 2**20
RTX_5090 = GpuReading("nvidia", "ok", name="NVIDIA GeForce RTX 5090", driver="570.10.01", cuda=(13, 2),
                      compute_cap=(12, 0), total=32607 * MIB, free=31000 * MIB)
GB10 = GpuReading("nvidia", "ok", name="NVIDIA GB10", driver="580.95.05", cuda=(13, 0), compute_cap=(12, 1), unified=True)
APPLE = GpuReading("apple", unified=True)
AMD_16 = GpuReading("amd", total=16 * 2**30, free=15 * 2**30)
AMD_2 = GpuReading("amd", total=2 * 2**30, free=2**30)
NVIDIA_4 = GpuReading("nvidia", "ok", name="NVIDIA GeForce GTX 1050", driver="535.1", cuda=(12, 2), compute_cap=(6, 1),
                      total=4096 * MIB, free=4000 * MIB)
NVIDIA_8 = GpuReading("nvidia", "ok", name="NVIDIA GeForce RTX 4060", driver="570.1", cuda=(12, 8), compute_cap=(8, 9),
                      total=8192 * MIB, free=7000 * MIB)
PORTS = "8081, 8000, 11434, 1234, 8080"
SERVER_NONE = f"server: none answering on the ports localharness probes ({PORTS})"
ROW_4060 = "row: rtx-4060 — 8 GB consumer GPU — RTX 4060 class, 16 GB RAM (proposed: docs/reference-architectures/rtx-4060.md)"
MODEL_4060 = "model: empero-ai/Qwen3.8-9B-Distill-GGUF/Qwen3.8-9B-Q4_K_M.gguf · 5.8 GB"
GPU_5090 = "gpu: NVIDIA GeForce RTX 5090 · driver 570.10.01 · CUDA 13.2 · compute 12.0 · 34.2 GB"
MEMORY_5090 = "memory: 32.5 GB free of 34.2 GB, read from nvidia-smi · 29.3 GB usable after a 10% margin"
ELSEWHERE = "serve a model elsewhere: localharness init --endpoint http://host:port/v1 --model <name>"
OFF = "autostart: off · linger off — at boot too after: loginctl enable-linger tester"
UNAVAILABLE = "autostart: unavailable — no systemctl here"
LLAMA_MISSING = "missing: llama.cpp — localharness runtime install llamacpp"
MANAGED_MISSING = ("missing: the build localharness installs, the only one --yes arms — "
                   "localharness runtime install llamacpp")
BUILD_5090 = "build: llama-b13368-bin-ubuntu-cuda-12.8-x64 with its CUDA libraries · 0.84 GB"
BUILD_GB10 = "build: llama-b13368-bin-ubuntu-cuda-13.5-arm64 with its CUDA libraries · 0.78 GB"
BUILD_MAC = "build: llama-b13368-bin-macos-arm64 · 0.02 GB"
BUILD_AMD = "build: llama-b13368-bin-ubuntu-vulkan-x64 · 0.03 GB"
OLD_DRIVER = ("The NVIDIA driver here supports CUDA 12.2; the oldest published llama.cpp GPU build needs 12.8 "
              "(driver 570 or later). Update the NVIDIA driver, then run this again.")
MODEL_MISSING = "missing: the model — localharness init --no-input --accept-offer"
ANSWERING = DetectorResult(True, "llamacpp", "http://localhost:8081/v1", ["m1"], "m1", 1.0)


@dataclass
class Machine:
    reading: GpuReading = RTX_5090
    platform: str = "linux"
    arch: str = "x86_64"
    ram: tuple[float, float] = (64e9, 48e9)
    llama: bool = False
    vllm: bool = False
    detected: DetectorResult = field(default_factory=lambda: DetectorResult(False, "unknown", "", [], "", 0.0))
    config: bool = False
    gguf: bool = False
    systemctl: bool = True
    rows: tuple = (RTX_4060, DGX_SPARK)

    @property
    def smi(self) -> str | None:
        r = self.reading
        if r.kind != "nvidia" or r.smi != "ok":
            return None
        return "[N/A], [N/A]\n" if r.free is None else f"{r.free // MIB}, {r.total // MIB}\n"


@pytest.fixture
def lab(tmp_path, monkeypatch, fake_home):
    home = fake_home(tmp_path / "home")
    cfg = tmp_path / "cfg"
    detect = AsyncMock()
    monkeypatch.setattr(init_cmd, "detect_provider", detect)
    monkeypatch.setattr(units, "current_user", lambda: "tester")
    monkeypatch.setattr(units, "linger_on", lambda user=None: False)

    def run(machine: Machine, *args: str, env: dict | None = None, plan: bool = True):
        detect.return_value = machine.detected
        monkeypatch.setattr(autosense, "gpu_reading", lambda: machine.reading)
        monkeypatch.setattr(autosense, "_run_nvidia_smi", lambda: machine.smi)
        monkeypatch.setattr(autosense, "_read_meminfo",
                            lambda: {"MemTotal": int(machine.ram[0]), "MemAvailable": int(machine.ram[1])})
        monkeypatch.setattr(os.sys, "platform", machine.platform)
        monkeypatch.setattr(os, "sysconf", lambda name: int(machine.ram[0]) // 4096 if name == "SC_PHYS_PAGES" else 4096, raising=False)
        monkeypatch.setattr(library.platform, "machine", lambda: machine.arch)
        monkeypatch.setattr(library, "REF_ARCHS", machine.rows)
        monkeypatch.setattr(library, "which_outside_cwd", lambda n: "/opt/llama-server" if machine.llama else None)
        monkeypatch.setattr(managed_server, "vllm_binary", lambda _d: ("/opt/vllm", "on PATH") if machine.vllm else None)
        monkeypatch.setattr(units, "systemctl_path", lambda: "/usr/bin/systemctl" if machine.systemctl else None)
        if machine.config:
            cfg.mkdir(exist_ok=True)
            (cfg / "config.yaml").write_text("# kept\n")
        if machine.gguf:
            _model(home / "models" / "found.gguf")
        return runner.invoke(app, ["init", *(["--plan"] if plan else []), "--config-dir", str(cfg), *args], env=env)

    run.detect, run.cfg, run.home = detect, cfg, home
    return run


def lines(result) -> list[str]:
    return result.stdout.splitlines()


def tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else b"" for p in sorted(root.rglob("*"))}


def test_the_owners_machine_runs_here_with_two_steps_missing(lab) -> None:
    result = lab(Machine())
    assert (result.exit_code, lines(result)) == (0, [
        "os: linux x86_64", GPU_5090, MEMORY_5090, SERVER_NONE, ROW_4060, MODEL_4060, "runtime: llama-server not found",
        BUILD_5090, OFF, LLAMA_MISSING, MODEL_MISSING, "result: runs here — 2 steps missing"])


MACHINES = {
    "everything there": (Machine(llama=True, gguf=True), 0, [
        "os: linux x86_64", GPU_5090, MEMORY_5090, SERVER_NONE,
        "found: found — ~/models/found.gguf; init sets it up at a terminal, and --accept-offer fetches nothing here",
        ROW_4060, "runtime: llama-server at /opt/llama-server (on PATH)", BUILD_5090, OFF, MANAGED_MISSING,
        "missing: the model found here — localharness init, on a terminal", "result: runs here — 2 steps missing"]),
    "an old driver and no llama-server": (Machine(reading=replace(RTX_5090, cuda=(12, 2))), 1, [
        "os: linux x86_64", "gpu: NVIDIA GeForce RTX 5090 · driver 570.10.01 · CUDA 12.2 · compute 12.0 · 34.2 GB",
        MEMORY_5090, SERVER_NONE, ROW_4060, MODEL_4060, "runtime: llama-server not found", "build: none — " + OLD_DRIVER, OFF,
        "result: does not run here — " + OLD_DRIVER]),
    "an old driver and a llama-server on path": (Machine(reading=replace(RTX_5090, cuda=(12, 2)), llama=True), 0, [
        "os: linux x86_64", "gpu: NVIDIA GeForce RTX 5090 · driver 570.10.01 · CUDA 12.2 · compute 12.0 · 34.2 GB",
        MEMORY_5090, SERVER_NONE, ROW_4060, MODEL_4060, "runtime: llama-server at /opt/llama-server (on PATH)",
        "build: none — " + OLD_DRIVER, OFF, MODEL_MISSING, "result: runs here — 1 step missing"]),
    "a server that answers": (Machine(detected=ANSWERING), 0, [
        "os: linux x86_64", GPU_5090, MEMORY_5090, "server: answering at http://localhost:8081/v1 (llamacpp, 1 models)", OFF,
        "result: runs here — a server already answers; localharness init uses it"]),
    "a server that lists no model": (Machine(detected=replace(ANSWERING, models=[])), 1, [
        "os: linux x86_64", GPU_5090, MEMORY_5090, "server: answering at http://localhost:8081/v1 (llamacpp, 0 models)", OFF,
        "result: does not run here — a server answers at http://localhost:8081/v1 but lists no model. "
        "Load a model on it, or stop it, then run this again."]),
    "no gpu": (Machine(reading=GpuReading()), 1, [
        "os: linux x86_64", "gpu: none", SERVER_NONE, OFF,
        "result: does not run here — no GPU localharness has a build for was found. localharness runs models on the GPU. "
        "Use a machine that has one, or " + ELSEWHERE]),
    "an nvidia card with no nvidia-smi": (Machine(reading=GpuReading("nvidia", "absent")), 1, [
        "os: linux x86_64", "gpu: NVIDIA — nvidia-smi is not installed", SERVER_NONE, OFF,
        "result: does not run here — an NVIDIA GPU is present but nvidia-smi is not installed. "
        "Install or repair the NVIDIA driver, then run this again."]),
    "an nvidia card whose nvidia-smi fails": (Machine(reading=GpuReading("nvidia", "failed", "couldn't talk to the driver")), 1, [
        "os: linux x86_64", "gpu: NVIDIA — nvidia-smi failed: couldn't talk to the driver", SERVER_NONE, OFF,
        "result: does not run here — an NVIDIA GPU is present but nvidia-smi failed: couldn't talk to the driver. "
        "Install or repair the NVIDIA driver, then run this again."]),
    "a card whose memory cannot be read": (Machine(reading=replace(RTX_5090, free=None, total=None)), 1, [
        "os: linux x86_64", "gpu: NVIDIA GeForce RTX 5090 · driver 570.10.01 · CUDA 13.2 · compute 12.0",
        "memory: could not be read", SERVER_NONE, OFF,
        "result: does not run here — the GPU's memory could not be read. Check the GPU driver. Serve a model elsewhere: "
        "localharness init --endpoint http://host:port/v1 --model <name>"]),
    "an 8 GB card with only vllm installed": (Machine(reading=NVIDIA_8, vllm=True), 1, [
        "os: linux x86_64", "gpu: NVIDIA GeForce RTX 4060 · driver 570.1 · CUDA 12.8 · compute 8.9 · 8.6 GB",
        "memory: 7.3 GB free of 8.6 GB, read from nvidia-smi · 6.6 GB usable after a 10% margin", SERVER_NONE, OFF,
        "result: does not run here — 6.6 GB of usable GPU memory is less than the reference model for this machine (30.9 GB). "
        "Free the GPU or use a bigger one, or " + ELSEWHERE]),
    "a card smaller than every row": (Machine(reading=NVIDIA_4), 1, [
        "os: linux x86_64", "gpu: NVIDIA GeForce GTX 1050 · driver 535.1 · CUDA 12.2 · compute 6.1 · 4.3 GB",
        "memory: 4.2 GB free of 4.3 GB, read from nvidia-smi · 3.8 GB usable after a 10% margin", SERVER_NONE, OFF,
        "result: does not run here — 3.8 GB of usable GPU memory is less than the reference model for this machine (5.8 GB). "
        "Free the GPU or use a bigger one, or " + ELSEWHERE]),
    "windows": (Machine(platform="win32", arch="AMD64"), 1, [
        "os: win32 AMD64", GPU_5090, MEMORY_5090, SERVER_NONE, OFF,
        "result: does not run here — no reference row for win32 AMD64. Serve a model elsewhere: "
        "localharness init --endpoint http://host:port/v1 --model <name>"]),
    "an intel mac": (Machine(reading=GpuReading(), platform="darwin", systemctl=False), 1, [
        "os: darwin x86_64", "gpu: none", SERVER_NONE, UNAVAILABLE,
        "result: does not run here — no reference row for darwin x86_64. Serve a model elsewhere: "
        "localharness init --endpoint http://host:port/v1 --model <name>"]),
    "apple silicon": (Machine(reading=APPLE, platform="darwin", arch="arm64", systemctl=False, ram=(16e9, 12e9)), 0, [
        "os: darwin arm64", "gpu: Apple silicon", "memory: 13.6 GB usable of unified memory after a 15% reserve", SERVER_NONE,
        ROW_4060, MODEL_4060, "runtime: llama-server not found", BUILD_MAC, UNAVAILABLE, LLAMA_MISSING, MODEL_MISSING,
        "result: runs here — 2 steps missing"]),
    "a gb10": (Machine(reading=GB10, arch="aarch64"), 0, [
        "os: linux aarch64", "gpu: NVIDIA GB10 · driver 580.95.05 · CUDA 13.0 · compute 12.1",
        "memory: 38.4 GB usable of unified memory after a 15% reserve", SERVER_NONE, ROW_4060, MODEL_4060,
        "runtime: llama-server not found", BUILD_GB10, OFF, LLAMA_MISSING, MODEL_MISSING,
        "result: runs here — 2 steps missing"]),
    "a gb10 with vllm": (Machine(reading=GB10, arch="aarch64", vllm=True), 0, [
        "os: linux aarch64", "gpu: NVIDIA GB10 · driver 580.95.05 · CUDA 13.0 · compute 12.1",
        "memory: 38.4 GB usable of unified memory after a 15% reserve", SERVER_NONE,
        "row: dgx-spark — NVIDIA DGX Spark — GB10, 128 GB unified (tested: docs/reference-architectures/dgx-spark.md)",
        "model: Qwen/Qwen3.6-27B-FP8 · 30.9 GB", "runtime: vLLM at /opt/vllm", OFF,
        "missing: the model — localharness init, on a terminal", "result: runs here — 1 step missing"]),
    "amd with vram": (Machine(reading=AMD_16), 0, [
        "os: linux x86_64", "gpu: AMD GPU · 17.2 GB",
        "memory: 16.1 GB free of 17.2 GB, read from /sys/class/drm · 14.5 GB usable after a 10% margin", SERVER_NONE,
        ROW_4060, MODEL_4060, "runtime: llama-server not found", BUILD_AMD, OFF, LLAMA_MISSING, MODEL_MISSING,
        "result: runs here — 2 steps missing"]),
    "amd without enough vram, plenty of ram": (Machine(reading=AMD_2), 1, [
        "os: linux x86_64", "gpu: AMD GPU · 2.1 GB",
        "memory: 1.1 GB free of 2.1 GB, read from /sys/class/drm · 1.0 GB usable after a 10% margin", SERVER_NONE, OFF,
        "result: does not run here — 1.0 GB of usable GPU memory is less than the reference model for this machine (5.8 GB). "
        "Free the GPU or use a bigger one, or " + ELSEWHERE]),
    "an intel gpu": (Machine(reading=GpuReading()), 1, [
        "os: linux x86_64", "gpu: none", SERVER_NONE, OFF,
        "result: does not run here — no GPU localharness has a build for was found. localharness runs models on the GPU. "
        "Use a machine that has one, or " + ELSEWHERE]),
    "a card another process holds": (Machine(reading=replace(RTX_5090, free=4000 * MIB)), 1, [
        "os: linux x86_64", GPU_5090,
        "memory: 4.2 GB free of 34.2 GB, read from nvidia-smi · 3.8 GB usable after a 10% margin · "
        "something else holds the GPU", SERVER_NONE, OFF,
        "result: does not run here — 3.8 GB of usable GPU memory is less than the reference model for this machine (5.8 GB). "
        "Free the GPU or use a bigger one, or " + ELSEWHERE]),
}


@pytest.mark.parametrize("name", MACHINES)
def test_every_result_line_for_its_machine(lab, name) -> None:
    machine, code, expected = MACHINES[name]
    result = lab(machine)
    assert (result.exit_code, lines(result)) == (code, expected)


def test_a_kept_config_is_said(lab) -> None:
    kept = lab(Machine(config=True))
    assert (kept.exit_code, lines(kept)[3:]) == (0, [
        SERVER_NONE,
        "config: exists — init keeps it; localharness init --force --no-input --accept-offer discards the saved "
        "server and model choices and starts over",
        ROW_4060, MODEL_4060, "runtime: llama-server not found", BUILD_5090, OFF, LLAMA_MISSING,
        "missing: the model — init keeps the config and fetches nothing; the config: line says how to start over",
        "result: runs here — 2 steps missing"])
    before = tree(lab.cfg)
    found = lab(Machine(config=True, gguf=True, llama=True))
    assert (found.exit_code, lines(found)[3:]) == (0, [
        SERVER_NONE,
        "found: found — ~/models/found.gguf; the model is here, and init keeps the config and fetches nothing",
        "config: exists — init keeps it", ROW_4060, "runtime: llama-server at /opt/llama-server (on PATH)", BUILD_5090, OFF,
        MANAGED_MISSING, "result: runs here — 1 step missing"])
    served = lab(Machine(config=True, detected=ANSWERING))
    assert (served.exit_code, lines(served)[3:]) == (0, [
        "server: answering at http://localhost:8081/v1 (llamacpp, 1 models)", "config: exists — init keeps it", OFF,
        "result: runs here — a server already answers; localharness init uses it"])
    assert tree(lab.cfg) == before


def test_a_build_localharness_installed_is_said_and_needs_no_build_or_step(lab) -> None:
    folder = lab.cfg / "runtimes" / "llamacpp" / "b1-cuda-12.8-x64"
    folder.mkdir(parents=True)
    (folder / "llama-server").write_text("x")
    (lab.cfg / "runtimes" / "llamacpp" / "current").symlink_to(folder.name)
    result = lab(Machine(llama=True))
    assert f"runtime: llama-server at {folder / 'llama-server'} (installed by localharness)" in lines(result)
    assert not any(x.startswith(("build: ", "missing: llama", "missing: the build")) for x in lines(result))


def test_a_model_declined_earlier_is_found(lab) -> None:
    path = _model(lab.home / "models" / "found.gguf")
    lib = model_library.library_path(lab.cfg)
    seen = model_library.scan(["~/models"], frozenset(), lib, scope="all", rank=list, first_run=True)
    seen.library.marked(declined=[os.path.realpath(path)], dropped=()).save(lib, merge=True)
    before = tree(lab.cfg)
    result = lab(Machine())
    assert "found: found — ~/models/found.gguf; init sets it up at a terminal, and --accept-offer fetches nothing here" in result.stdout
    assert tree(lab.cfg) == before


def test_plan_refuses_the_flags_that_write(lab) -> None:
    for flag in (["--endpoint", "http://h:1/v1"], ["--model", "m"], ["--force"], ["--workspace"], ["-e", "http://h:1/v1"],
                 ["--accept-offer"]):
        result = lab(Machine(), *flag)
        assert (result.exit_code, result.stderr.strip(), result.stdout) == (
            2, "--plan changes nothing, so it takes only --config-dir", ""), flag
    assert not lab.detect.called and not lab.cfg.exists()


def test_plan_describes_a_variable(lab) -> None:
    endpoint, model = "http://u:p@host:1/v1", "my-model"
    both = lab(Machine(), env={"LOCALHARNESS_ENDPOINT": endpoint, "LOCALHARNESS_MODEL": model})
    assert (both.exit_code, lines(both)) == (0, [
        "endpoint: http://host:1/v1 — set by LOCALHARNESS_ENDPOINT; init uses it and fetches nothing",
        "model: my-model — set by LOCALHARNESS_MODEL; init uses this model name",
        "result: not computed — LOCALHARNESS_ENDPOINT and LOCALHARNESS_MODEL decides what init sets up, so there is no "
        "reference row to plan"])
    only_model = lab(Machine(), env={"LOCALHARNESS_MODEL": model})
    assert lines(only_model) == [
        "model: my-model — set by LOCALHARNESS_MODEL; init uses this model name",
        "result: not computed — LOCALHARNESS_MODEL decides what init sets up, so there is no reference row to plan"]
    assert "u:p@" not in both.output
    assert not lab.detect.called and not lab.cfg.exists()
    flagged = lab(Machine(), "--model", "x", env={"LOCALHARNESS_ENDPOINT": endpoint})
    assert flagged.exit_code == 2


def test_plan_and_the_offer_pick_the_same_row(lab) -> None:
    for name, (machine, code, expected) in MACHINES.items():
        result = lab(machine)
        row = next((x for x in lines(result) if x.startswith("row: ")), None)
        choice = library.reference_row(lab.cfg)
        assert (row is None) or row.startswith(f"row: {choice.sensed.key} — "), name


class _NvidiaOnly:
    """A subprocess.Popen that starts nvidia-smi and nothing else."""

    def __init__(self, argv, *args, **kwargs) -> None:
        assert os.path.basename(argv[0]) == "nvidia-smi", f"started {argv}"
        self.args, self.returncode = argv, 0
        self.out = "31000, 32607\n" if "--query-gpu=memory.free,memory.total" in argv else (
            "Driver Version: 570.10.01   CUDA Version: 13.2\n" if len(argv) == 1 else "NVIDIA GeForce RTX 5090\n")

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def communicate(self, input=None, timeout=None):
        return self.out, ""

    def poll(self) -> int:
        return 0

    def kill(self) -> None:
        return None

    def wait(self, timeout=None) -> int:
        return 0


def test_plan_leaves_a_home_byte_for_byte(lab, monkeypatch) -> None:
    home = lab.home
    for name, sub in {"LOCALHARNESS_DIR": "lh", "HF_HOME": "hf", "XDG_CONFIG_HOME": "xdg", "XDG_CACHE_HOME": "xdgc"}.items():
        monkeypatch.setenv(name, str(home / sub))
    machine = Machine(gguf=True, config=True)
    lab(machine)
    before = tree(home)
    monkeypatch.setattr(subprocess, "Popen", _NvidiaOnly)
    monkeypatch.setattr(autosense, "gpu_reading", real_reading)
    monkeypatch.setattr(autosense, "which_outside_cwd", lambda n: "/usr/bin/nvidia-smi" if n == "nvidia-smi" else None)
    monkeypatch.setattr(autosense, "_SYSFS_DRM", home / "no-drm")
    result = runner.invoke(app, ["init", "--plan", "--config-dir", str(lab.cfg)])
    assert result.exit_code == 0, result.output
    assert "gpu: NVIDIA GeForce RTX 5090 · driver 570.10.01 · CUDA 13.2" in result.stdout
    assert tree(home) == before
    assert not (home / "lh").exists()
