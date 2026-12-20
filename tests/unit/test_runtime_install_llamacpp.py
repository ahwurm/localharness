"""`localharness runtime install llamacpp`, from a stand-in archive: nothing is fetched, no GPU is read, no real home is touched."""
from __future__ import annotations

import hashlib
import io
import os
import sys
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from localharness.agent.verdict import OWN_CLI_DENY_REASON
from localharness.cli import library, runtime_cmd
from localharness.cli.app import app, main
from localharness.config import trust
from localharness.provider import autosense, llamacpp_pin, llamacpp_runtime
from localharness.provider.autosense import GpuReading
from localharness.provider.llamacpp_runtime import Build, NoBuild, choose_build
from tests.unit.trust_support import g, write_yaml  # noqa: F401

runner = CliRunner()
MIB = 2**20
RTX_5090 = GpuReading("nvidia", "ok", name="NVIDIA GeForce RTX 5090", driver="570.10.01", cuda=(13, 2),
                      compute_cap=(12, 0), total=32607 * MIB, free=31000 * MIB)
VARIANT = "cuda-12.8-x64"
GOOD_SERVER = '#!/bin/sh\necho "Available devices:"\necho "  CUDA0: NVIDIA GeForce RTX 5090 (32607 MiB, 31500 MiB free)"\n'
NEEDS_CUDART = ('#!/bin/sh\nhere=$(dirname "$0")\necho "Available devices:"\n'
                'if [ -f "$here/libcudart.so.12" ]; then echo "  CUDA0: NVIDIA GeForce RTX 5090 (32607 MiB, 31500 MiB free)"; '
                'else echo "  CPU: AMD Ryzen"; fi\n')
LLVMPIPE = '#!/bin/sh\necho "Available devices:"\necho "  Vulkan0: llvmpipe (LLVM 15.0.7, 256 bits) (3 MiB)"\n'
NO_DEVICES = '#!/bin/sh\necho "Available devices:"\n'
NO_LD_LIBRARY_PATH = ('#!/bin/sh\necho "Available devices:"\n[ -n "$LD_LIBRARY_PATH" ] || '
                      'echo "  CUDA0: NVIDIA GeForce RTX 5090 (32607 MiB, 31500 MiB free)"\n')
FAILS = '#!/bin/sh\necho "error while loading shared libraries: libcuda.so.1" >&2\nexit 127\n'


def archive(files: dict[str, str | bytes], top: str = "llama-b13368") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, body in files.items():
            data = body.encode() if isinstance(body, str) else body
            info = tarfile.TarInfo(f"{top}/{name}" if top else name)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def build_of(*blobs: tuple[str, bytes], variant: str = VARIANT, cuda: tuple[int, int] | None = (13, 2)) -> tuple[Build, dict[str, bytes]]:
    pinned = tuple((name, len(blob), hashlib.sha256(blob).hexdigest()) for name, blob in blobs)
    return Build(variant, pinned, cuda), dict(blobs)


class Net:
    """A downloader that serves the stand-in blobs and records what was asked."""

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self.blobs, self.asked = blobs, []

    def __call__(self, url: str, dest: Path, size: int) -> None:
        self.asked.append(url)
        dest.write_bytes(self.blobs[dest.name])


class NoNet:
    def __call__(self, *args, **kwargs):
        raise AssertionError("something was downloaded")


@pytest.fixture
def home(tmp_path, fake_home):
    return fake_home(tmp_path / "home", clear_overrides=False)


def stage(monkeypatch, build: Build, blobs: dict[str, bytes], reading: GpuReading = RTX_5090) -> Net:
    net = Net(blobs)
    monkeypatch.setattr(llamacpp_runtime, "download", net)
    monkeypatch.setattr(llamacpp_pin, "ARCHIVES", {**llamacpp_pin.ARCHIVES, build.variant: build.archives})
    monkeypatch.setattr(autosense, "gpu_reading", lambda: reading)
    monkeypatch.setattr(runtime_cmd.sys, "platform", "linux")
    monkeypatch.setattr(runtime_cmd.platform, "machine", lambda: "x86_64")
    return net


def one(script: str = GOOD_SERVER) -> tuple[Build, dict[str, bytes]]:
    return build_of((f"llama-{llamacpp_pin.TAG}-bin-{VARIANT}.tar.gz", archive({"llama-server": script, "libggml.so": "x"})))


def two(script: str = GOOD_SERVER) -> tuple[Build, dict[str, bytes]]:
    return build_of(
        (f"llama-{llamacpp_pin.TAG}-bin-{VARIANT}.tar.gz", archive({"llama-server": script, "libggml-cuda.so": "x"})),
        (f"cudart-llama-{llamacpp_pin.TAG}-bin-{VARIANT}.tar.gz", archive({"libcudart.so.12": "cudart", "libcublas.so.12": "blas"})))


def install(g, *args: str):
    return runner.invoke(app, ["runtime", "install", "llamacpp", "--config-dir", str(g), *args])


def leftovers(g: Path) -> list[str]:
    home = g / "runtimes" / "llamacpp"
    return sorted(p.name for p in home.iterdir()) if home.exists() else []


# ---------------------------------------------------------------------------------------------- which build


def reading(**kw) -> GpuReading:
    return replace(RTX_5090, **kw)


@pytest.mark.parametrize("os_name, machine, gpu, variant", [
    ("linux", "x86_64", RTX_5090, "cuda-12.8-x64"),
    ("linux", "x86_64", reading(cuda=(13, 5), compute_cap=(8, 9)), "cuda-13.5-x64"),
    ("linux", "x86_64", reading(cuda=(13, 5), compute_cap=(7, 0)), "cuda-12.8-x64"),
    ("linux", "x86_64", reading(cuda=(13, 5), compute_cap=None), "cuda-12.8-x64"),
    ("linux", "x86_64", reading(cuda=(12, 8), compute_cap=None), "cuda-12.8-x64"),
    ("linux", "aarch64", reading(cuda=(13, 0), compute_cap=(12, 1)), "cuda-13.5-arm64"),
    ("linux", "arm64", reading(cuda=(13, 0)), "cuda-13.5-arm64"),
    ("linux", "x86_64", GpuReading("amd", total=16 * 2**30, free=2**30), "vulkan-x64"),
    ("linux", "aarch64", GpuReading("amd", total=16 * 2**30, free=2**30), "vulkan-arm64"),
    ("darwin", "arm64", GpuReading("apple", unified=True), "macos-arm64"),
])
def test_the_build_that_fits_the_machine(os_name, machine, gpu, variant):
    build = choose_build(os_name, machine, gpu)
    assert isinstance(build, Build) and build.variant == variant
    assert build.archives == llamacpp_pin.ARCHIVES[variant]


@pytest.mark.parametrize("os_name, machine, gpu, says", [
    ("linux", "x86_64", GpuReading(), "no GPU localharness has a build for was found"),
    ("linux", "x86_64", reading(cuda=(12, 2)), "The NVIDIA driver here supports CUDA 12.2; the oldest published llama.cpp GPU build needs 12.8"),
    ("linux", "aarch64", reading(cuda=(12, 9)), "The NVIDIA driver here supports CUDA 12.9; the oldest published llama.cpp GPU build needs 13.0"),
    ("linux", "x86_64", reading(cuda=None), "nvidia-smi did not say which CUDA version the driver supports"),
    ("linux", "x86_64", GpuReading("amd", total=2 * 2**30, free=2**30), "The AMD GPU here has 2.1 GB of memory; the smallest reference model needs"),
    ("linux", "x86_64", GpuReading("amd"), "The AMD GPU here has memory that could not be read; the smallest reference model needs"),
    ("linux", "x86_64", GpuReading("nvidia", "absent"), "An NVIDIA GPU is present but nvidia-smi is not installed."),
    ("linux", "x86_64", GpuReading("nvidia", "failed", "no driver"), "An NVIDIA GPU is present but nvidia-smi failed: no driver."),
    ("darwin", "x86_64", GpuReading(), "No GPU build of llama.cpp is published for darwin x86_64."),
    ("win32", "AMD64", RTX_5090, "No GPU build of llama.cpp is published for win32 AMD64."),
    ("linux", "s390x", RTX_5090, "No GPU build of llama.cpp is published for linux s390x."),
])
def test_no_build_says_why(os_name, machine, gpu, says):
    result = choose_build(os_name, machine, gpu)
    assert isinstance(result, NoBuild) and says in result.reason


def test_a_missing_cuda_header_never_guesses_a_build():
    assert isinstance(choose_build("linux", "x86_64", reading(cuda=None, compute_cap=(8, 9))), NoBuild)


# ---------------------------------------------------------------------------------------------- a refusal fetches nothing


@pytest.mark.parametrize("gpu, says", [
    (GpuReading(), "no GPU localharness has a build for"),
    (reading(cuda=(12, 2)), "Update the NVIDIA driver, then run this again."),
])
def test_where_no_build_fits_nothing_is_fetched_or_written(g, home, monkeypatch, gpu, says):
    monkeypatch.setattr(autosense, "gpu_reading", lambda: gpu)
    monkeypatch.setattr(llamacpp_runtime, "download", NoNet())
    result = install(g)
    assert result.exit_code == 1 and says in result.stderr and result.stdout == ""
    assert leftovers(g) == [] and not (g / "runtimes").exists()


def test_another_runtime_name_exits_2_and_fetches_nothing(g, home, monkeypatch):
    monkeypatch.setattr(llamacpp_runtime, "download", NoNet())
    result = runner.invoke(app, ["runtime", "install", "vllm", "--config-dir", str(g)])
    assert (result.exit_code, result.stderr.strip()) == (2, "runtime install takes llamacpp; vLLM is installed by localharness init")


def test_the_agents_own_process_fetches_nothing(g, home, monkeypatch):
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    monkeypatch.setattr(llamacpp_runtime, "download", NoNet())
    monkeypatch.setattr(autosense, "gpu_reading", lambda: RTX_5090)
    result = install(g)
    assert (result.exit_code, result.stderr.strip()) == (2, OWN_CLI_DENY_REASON)
    assert not (g / "runtimes").exists()


def test_main_under_the_marker_exits_with_the_reason_and_writes_nothing(g, home, monkeypatch):
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    monkeypatch.setattr(llamacpp_runtime, "download", NoNet())
    monkeypatch.setattr(sys, "argv", ["localharness", "runtime", "install", "llamacpp", "--config-dir", str(g)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == OWN_CLI_DENY_REASON and not (g / "runtimes").exists()


# ---------------------------------------------------------------------------------------------- the install


def test_a_two_archive_install_says_each_step_and_flattens_both_into_one_folder(g, home, monkeypatch):
    (g / "config.yaml").unlink()
    build, blobs = two()
    net = stage(monkeypatch, build, blobs)
    result = install(g)
    folder = g / "runtimes" / "llamacpp" / f"{llamacpp_pin.TAG}-{VARIANT}"
    first, second = build.archives[0][0], build.archives[1][0]
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[:4] == [
        f"llama.cpp {llamacpp_pin.TAG} for this machine: {VARIANT}, 2 archives, {llamacpp_runtime.gb(build.size)}, from github.com/ggml-org/llama.cpp",
        f"downloading {first} ({llamacpp_runtime.gb(build.archives[0][1])})",
        f"downloading {second} ({llamacpp_runtime.gb(build.archives[1][1])})",
        "checked: sha256 of both archives matches this version of localharness"]
    assert result.stdout.splitlines()[4:] == [
        f"installed: {folder}", "GPU: CUDA0 NVIDIA GeForce RTX 5090 (32607 MiB)", f"llama-server: {folder / 'llama-server'}",
        "init and start find it from here"]
    assert net.asked == [f"https://github.com/ggml-org/llama.cpp/releases/download/{llamacpp_pin.TAG}/{first}",
                         f"https://github.com/ggml-org/llama.cpp/releases/download/{llamacpp_pin.TAG}/{second}"]
    assert sorted(p.name for p in folder.iterdir()) == ["libcublas.so.12", "libcudart.so.12", "libggml-cuda.so", "llama-server"]
    assert os.access(folder / "llama-server", os.X_OK) and (folder / "llama-server").stat().st_mode & 0o777 == 0o755
    assert leftovers(g) == [folder.name, "current"]
    assert llamacpp_runtime.managed(g) == str(folder / "llama-server")


@pytest.mark.parametrize("corrupt, says", [
    (lambda blob: bytes([blob[0] ^ 1]) + blob[1:], "does not match this version of localharness (sha256 differs); nothing was kept. "
                                         "Update localharness, or report it if it is already current"),
    (lambda blob: blob + b"x", "is larger than this version of localharness expects; nothing was kept"),
])
def test_an_archive_that_is_not_the_pinned_one_installs_nothing(g, home, monkeypatch, corrupt, says):
    build, blobs = one()
    name = build.archives[0][0]
    stage(monkeypatch, build, {name: corrupt(blobs[name])})
    old = g / "runtimes" / "llamacpp" / "b0-old"
    old.mkdir(parents=True)
    (old / "llama-server").write_text("old")
    (g / "runtimes" / "llamacpp" / "current").symlink_to("b0-old")
    result = install(g)
    assert result.exit_code == 1 and says in result.stderr
    assert leftovers(g) == ["b0-old", "current"] and os.readlink(g / "runtimes" / "llamacpp" / "current") == "b0-old"


def test_a_member_that_leaves_the_folder_installs_nothing(g, home, monkeypatch):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("../evil")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    build, blobs = build_of(("llama.tar.gz", buf.getvalue()))
    stage(monkeypatch, build, blobs)
    result = install(g)
    assert result.exit_code == 1 and "could not be unpacked" in result.stderr and leftovers(g) == []
    assert not (g / "runtimes" / "evil").exists() and not (g / "evil").exists()


def test_an_archive_without_llama_server_installs_nothing(g, home, monkeypatch):
    build, blobs = build_of(("llama.tar.gz", archive({"libggml.so": "x"})))
    stage(monkeypatch, build, blobs)
    result = install(g)
    assert result.exit_code == 1 and "holds no llama-server file; nothing was kept" in result.stderr and leftovers(g) == []


def test_two_archives_that_disagree_about_a_file_install_nothing(g, home, monkeypatch):
    build, blobs = build_of(("a.tar.gz", archive({"llama-server": GOOD_SERVER, "lib.so": "one"})),
                            ("b.tar.gz", archive({"lib.so": "two"})))
    stage(monkeypatch, build, blobs)
    result = install(g)
    assert result.exit_code == 1 and "lib.so is in both archives with different contents; nothing was kept" in result.stderr
    assert leftovers(g) == []


@pytest.mark.parametrize("script, why", [
    (NO_DEVICES, "it lists no device"),
    (LLVMPIPE, "Vulkan0: llvmpipe (LLVM 15.0.7, 256 bits) (3 MiB)"),
    (FAILS, "error while loading shared libraries: libcuda.so.1"),
])
def test_a_build_that_lists_no_gpu_is_removed(g, home, monkeypatch, script, why):
    build, blobs = one(script)
    stage(monkeypatch, build, blobs)
    result = install(g)
    assert result.exit_code == 1
    assert f"The installed llama-server could not use the GPU: {why}. Nothing was kept." in result.stderr
    assert "This build may need" not in result.stderr
    assert leftovers(g) == []


def test_the_first_line_a_device_listing_prints_before_its_header_is_the_reason(g, home, monkeypatch):
    build, blobs = one('#!/bin/sh\necho "CUDA error: no kernel image is available" >&2\necho "Available devices:"\n')
    stage(monkeypatch, build, blobs)
    result = install(g)
    assert result.exit_code == 1 and "could not use the GPU: CUDA error: no kernel image is available. Nothing was kept." in result.stderr


def test_the_cuda_build_without_its_libraries_fails_the_gpu_check_and_with_them_passes(g, home, monkeypatch):
    build, blobs = build_of(("llama.tar.gz", archive({"llama-server": NEEDS_CUDART})))
    stage(monkeypatch, build, blobs)
    result = install(g)
    assert result.exit_code == 1 and "could not use the GPU: CPU: AMD Ryzen. Nothing was kept." in result.stderr
    assert leftovers(g) == []
    both, blobs = build_of(("llama.tar.gz", archive({"llama-server": NEEDS_CUDART})),
                           ("cudart.tar.gz", archive({"libcudart.so.12": "x"})))
    stage(monkeypatch, both, blobs)
    assert install(g).exit_code == 0


def test_a_device_it_does_not_recognise_is_not_a_gpu(g, home, monkeypatch):
    script = '#!/bin/sh\necho "Available devices:"\necho "  SYCL0: Intel UHD Graphics (4096 MiB)"\n'
    build, blobs = one(script)
    stage(monkeypatch, build, blobs)
    assert install(g).exit_code == 1 and leftovers(g) == []


def test_the_newest_cuda_build_names_the_driver_when_the_gpu_check_fails(g, home, monkeypatch):
    build, blobs = build_of(("llama.tar.gz", archive({"llama-server": NO_DEVICES})), variant="cuda-13.5-x64", cuda=(13, 5))
    stage(monkeypatch, build, blobs, reading(cuda=(13, 5), compute_cap=(8, 9)))
    result = install(g)
    assert "This build may need a newer NVIDIA driver than CUDA 13.5." in result.stderr and leftovers(g) == []


def test_a_vulkan_build_that_lists_no_gpu_names_the_vulkan_driver(g, home, monkeypatch):
    build, blobs = build_of(("llama.tar.gz", archive({"llama-server": LLVMPIPE})), variant="vulkan-x64", cuda=None)
    stage(monkeypatch, build, blobs, GpuReading("amd", total=16 * 2**30, free=2**30))
    result = install(g)
    assert "Is your GPU's Vulkan driver installed? (Debian and Ubuntu: mesa-vulkan-drivers)" in result.stderr
    assert leftovers(g) == []


def test_the_device_list_is_read_in_the_environment_it_is_given(tmp_path, home):
    binary = tmp_path / "llama-server"
    binary.write_text(NO_LD_LIBRARY_PATH)
    binary.chmod(0o755)
    assert llamacpp_runtime.gpu_device(binary, llamacpp_runtime.device_env(), VARIANT)[0].startswith("CUDA0 NVIDIA")
    assert llamacpp_runtime.gpu_device(binary, {**llamacpp_runtime.device_env(), "LD_LIBRARY_PATH": "/x"}, VARIANT)[0] == ""


def test_the_device_check_runs_with_the_units_home_and_path_and_nothing_else(tmp_path, home, monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/leak")
    binary = tmp_path / "llama-server"
    binary.write_text('#!/bin/sh\necho "Available devices:"\necho "  CUDA0: home=$HOME path=$PATH here=$(pwd) ld=$LD_LIBRARY_PATH (1 MiB)"\n')
    binary.chmod(0o755)
    gpu, _ = llamacpp_runtime.gpu_device(binary, llamacpp_runtime.device_env(), VARIANT)
    assert gpu == f"CUDA0 home={home} path={llamacpp_runtime.UNIT_PATH} here={home} ld= (1 MiB)"


def test_a_second_install_running_stops_this_one_and_a_dead_one_is_cleared(g, home, monkeypatch):
    build, blobs = one()
    net = stage(monkeypatch, build, blobs)
    live = g / "runtimes" / "llamacpp" / ".installing-1"
    live.mkdir(parents=True)
    result = install(g)
    assert (result.exit_code, result.stderr.strip()) == (1, "another install is running") and net.asked == []
    live.rmdir()
    dead = g / "runtimes" / "llamacpp" / ".installing-999999999"
    dead.mkdir()
    assert install(g).exit_code == 0 and not dead.exists()


def test_too_little_room_stops_before_anything_is_fetched(g, home, monkeypatch):
    build, blobs = one()
    net = stage(monkeypatch, build, blobs)
    monkeypatch.setattr(llamacpp_runtime.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    result = install(g)
    assert result.exit_code == 1 and result.stderr.strip().startswith("need ") and " free in " in result.stderr
    assert "10.00 GB" not in result.stderr and net.asked == [] and not (g / "runtimes").exists()


def test_a_second_run_fetches_nothing_and_checks_the_gpu_again(g, home, monkeypatch):
    build, blobs = one()
    net = stage(monkeypatch, build, blobs)
    assert install(g).exit_code == 0
    net.asked.clear()
    monkeypatch.setattr(llamacpp_runtime, "download", NoNet())
    again = install(g)
    folder = g / "runtimes" / "llamacpp" / f"{llamacpp_pin.TAG}-{VARIANT}"
    assert (again.exit_code, again.stdout.splitlines()) == (0, [
        "already installed; nothing fetched", f"installed: {folder}", "GPU: CUDA0 NVIDIA GeForce RTX 5090 (32607 MiB)",
        f"llama-server: {folder / 'llama-server'}"])
    (folder / "llama-server").write_text(NO_DEVICES)
    stale = install(g)
    assert stale.exit_code == 1 and stale.stdout == ""
    assert stale.stderr.strip() == (f"llama.cpp {llamacpp_pin.TAG} is installed at {folder} but could not use the GPU now: "
                                    "it lists no device. Update or repair the driver, then run this again.")
    assert (folder / "llama-server").exists()


def test_a_second_run_points_current_and_the_binary_at_the_installed_build(g, home, monkeypatch):
    _config(g)
    build, blobs = one()
    stage(monkeypatch, build, blobs)
    assert install(g).stdout.splitlines()[-1].startswith("server.binary not set: this machine has no record yet")
    (g / "runtimes" / "llamacpp" / "current").unlink()
    trust.record_machine(g, trust.machine_snapshot(g))
    monkeypatch.setattr(llamacpp_runtime, "download", NoNet())
    again = install(g)
    folder = g / "runtimes" / "llamacpp" / f"{llamacpp_pin.TAG}-{VARIANT}"
    assert again.exit_code == 0 and again.stdout.splitlines()[-1] == "server.binary set in overrides.yaml; localharness start asks about it once"
    assert _overrides(g) == {"server": {"binary": str(folder / "llama-server")}}
    assert os.path.realpath(g / "runtimes" / "llamacpp" / "current") == str(folder)


def test_a_symlinked_config_folder_is_still_the_managed_one(tmp_path, g):
    real = tmp_path / "real"
    (real / "runtimes" / "llamacpp" / "b1").mkdir(parents=True)
    (real / "runtimes" / "llamacpp" / "b1" / "llama-server").write_text("x")
    link = tmp_path / "link"
    link.symlink_to(real)
    binary = os.path.realpath(real / "runtimes" / "llamacpp" / "b1" / "llama-server")
    assert llamacpp_runtime.is_managed(binary, link) and not llamacpp_runtime.is_managed("/usr/bin/llama-server", link)


# ---------------------------------------------------------------------------------------------- download


class _Hops:
    """httpx.stream stand-in over a transport: a table of url -> (status, headers, body)."""

    def __init__(self, table) -> None:
        import httpx
        self.client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(
            table[str(req.url)][0], headers=table[str(req.url)][1], content=table[str(req.url)][2])))

    def __call__(self, method, url, **kwargs):
        return self.client.stream(method, url, follow_redirects=kwargs["follow_redirects"])


def test_the_download_follows_https_redirects_only_and_stops_at_the_pinned_size(tmp_path, monkeypatch):
    url = "https://github.com/ggml-org/llama.cpp/releases/download/b1/x.tar.gz"
    table = {url: (302, {"location": "https://objects.example/x"}, b""), "https://objects.example/x": (200, {}, b"abc"),
             "https://github.com/ggml-org/llama.cpp/releases/download/b1/y": (302, {"location": "http://evil.example/y"}, b""),
             "https://github.com/ggml-org/llama.cpp/releases/download/b1/z": (404, {}, b""),
             "https://github.com/ggml-org/llama.cpp/releases/download/b1/big": (200, {}, b"abcd")}
    monkeypatch.setattr(llamacpp_runtime.httpx, "stream", _Hops(table))
    dest = tmp_path / "x.tar.gz"
    llamacpp_runtime.download(url, dest, 3)
    assert dest.read_bytes() == b"abc"
    base = "https://github.com/ggml-org/llama.cpp/releases/download/b1/"
    with pytest.raises(llamacpp_runtime.InstallError, match="redirected away from https"):
        llamacpp_runtime.download(base + "y", tmp_path / "y", 3)
    with pytest.raises(llamacpp_runtime.InstallError, match=r"z is not at github.com/ggml-org/llama.cpp any more \(404\); nothing was kept\. Update localharness"):
        llamacpp_runtime.download(base + "z", tmp_path / "z", 3)
    with pytest.raises(llamacpp_runtime.InstallError, match=r"download of x failed: .*; nothing was kept"):
        llamacpp_runtime.download(url, tmp_path / "no-such-folder" / "x", 3)
    with pytest.raises(llamacpp_runtime.InstallError, match="big is larger than this version of localharness expects"):
        llamacpp_runtime.download(base + "big", tmp_path / "big", 3)


# ---------------------------------------------------------------------------------------------- server.binary


def _config(g: Path, **server) -> None:
    write_yaml(g / "config.yaml", {"provider": {"provider_type": "llamacpp", "base_url": "http://127.0.0.1:8081/v1", "default_model": "m"},
                                   "server": {"runtime": "llamacpp", "model": "/m.gguf", "port": 8081, **server}})


def _overrides(g: Path) -> dict:
    return yaml.safe_load((g / "overrides.yaml").read_text()) if (g / "overrides.yaml").exists() else {}


def _installed(g, home, monkeypatch, **config):
    build, blobs = one()
    stage(monkeypatch, build, blobs)
    if config is not None:
        _config(g, **config)
    return install(g)


def test_a_config_with_a_llamacpp_server_and_a_record_gets_the_binary_unadopted(g, home, monkeypatch):
    _config(g)
    trust.record_machine(g, trust.machine_snapshot(g))
    before = trust.recorded_machine(g)
    build, blobs = one()
    stage(monkeypatch, build, blobs)
    result = install(g)
    folder = g / "runtimes" / "llamacpp" / f"{llamacpp_pin.TAG}-{VARIANT}"
    assert result.exit_code == 0 and result.stdout.splitlines()[-1] == "server.binary set in overrides.yaml; localharness start asks about it once"
    assert _overrides(g) == {"server": {"binary": str(folder / "llama-server")}}
    assert trust.recorded_machine(g) == before


def test_a_config_with_no_record_yet_writes_nothing_and_says_so(g, home, monkeypatch):
    _config(g)
    assert trust.recorded_machine(g) is None
    build, blobs = one()
    stage(monkeypatch, build, blobs)
    result = install(g)
    assert result.exit_code == 0 and result.stdout.splitlines()[-1] == (
        "server.binary not set: this machine has no record yet, so start would adopt it unasked. "
        "Run localharness start on a terminal, then this command again")
    assert not (g / "overrides.yaml").exists()


def test_a_config_that_serves_something_other_than_llamacpp_is_left_alone(g, home, monkeypatch):
    write_yaml(g / "config.yaml", {"provider": {"provider_type": "vllm", "base_url": "http://127.0.0.1:8000/v1", "default_model": "m"},
                                   "server": {"runtime": "vllm", "launch": "binary", "binary": "/v/vllm", "model": "m", "port": 8000}})
    build, blobs = one()
    stage(monkeypatch, build, blobs)
    result = install(g)
    assert result.exit_code == 0 and result.stdout.splitlines()[-1].startswith("llama-server: ") and not (g / "overrides.yaml").exists()


def test_a_binary_somewhere_else_is_kept_and_the_command_to_use_the_new_one_is_printed(g, home, monkeypatch):
    _config(g, binary="/opt/llama-server")
    trust.record_machine(g, trust.machine_snapshot(g))
    build, blobs = one()
    stage(monkeypatch, build, blobs)
    result = install(g)
    folder = g / "runtimes" / "llamacpp" / f"{llamacpp_pin.TAG}-{VARIANT}"
    assert result.stdout.splitlines()[-1] == (f"server.binary is already /opt/llama-server; to use this build: "
                                              f"localharness components set server.binary {folder / 'llama-server'}")
    assert not (g / "overrides.yaml").exists()


def _earlier_install(g: Path) -> str:
    old = g / "runtimes" / "llamacpp" / "b1-cuda-12.8-x64"
    old.mkdir(parents=True)
    (old / "llama-server").write_text("old")
    return os.path.realpath(old / "llama-server")


def test_an_earlier_install_is_repointed_only_with_a_record_and_a_terminal(g, home, monkeypatch):
    old = _earlier_install(g)
    _config(g, binary=old)
    trust.record_machine(g, trust.machine_snapshot(g))
    build, blobs = one()
    stage(monkeypatch, build, blobs)
    new = str(g / "runtimes" / "llamacpp" / f"{llamacpp_pin.TAG}-{VARIANT}" / "llama-server")
    no_terminal = install(g)
    assert no_terminal.stdout.splitlines()[-1] == (f"server.binary is already {old}; to use this build: "
                                                   f"localharness components set server.binary {new}")
    assert not (g / "overrides.yaml").exists()
    other = g / "runtimes" / "llamacpp" / f"{llamacpp_pin.TAG}-{VARIANT}"
    import shutil
    shutil.rmtree(other)
    monkeypatch.setattr(runtime_cmd, "local_operator", lambda no_input: True)
    again = install(g)
    assert again.stdout.splitlines()[-1] == (f"server.binary was {old}, now {new}; localharness start asks about it once, "
                                             "and a model armed at boot does not start until you answer")
    assert _overrides(g) == {"server": {"binary": new}}


def test_an_earlier_install_with_no_record_is_not_repointed_even_at_a_terminal(g, home, monkeypatch):
    old = _earlier_install(g)
    _config(g, binary=old)
    monkeypatch.setattr(runtime_cmd, "local_operator", lambda no_input: True)
    build, blobs = one()
    stage(monkeypatch, build, blobs)
    assert "to use this build: localharness components set server.binary" in install(g).stdout
    assert not (g / "overrides.yaml").exists()


# ---------------------------------------------------------------------------------------------- the terminal offer


class OfferLab:
    def __init__(self, g, monkeypatch, order) -> None:
        self.g, self.order, self.questions = g, order, []
        monkeypatch.setattr(library.interview, "ask", self.ask)
        monkeypatch.setattr(library.managed_server, "download_file", self.fetch)
        monkeypatch.setattr(library, "verify_download", lambda path, **kw: "bad")
        monkeypatch.setattr(library, "which_outside_cwd", lambda name: None)
        monkeypatch.setattr(library.sys, "platform", "linux")
        monkeypatch.setattr(library.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(autosense, "gpu_reading", lambda: RTX_5090)
        monkeypatch.setattr(autosense, "_run_nvidia_smi", lambda: "31000, 32607\n")
        monkeypatch.setattr(autosense, "_read_meminfo", lambda: {"MemTotal": 64 * 10**9, "MemAvailable": 48 * 10**9})

    def ask(self, question, options, *, default, cancel):
        self.questions.append(question)
        return library.interview.Answer(("download",), False, reached=True)

    def fetch(self, *args, **kwargs):
        self.order.append("fetch")
        return self.g / "m.gguf"


@pytest.fixture
def offer_lab(g, home, monkeypatch):
    order: list[str] = []
    build, blobs = one()
    net = stage(monkeypatch, build, blobs)
    real = llamacpp_runtime.download
    monkeypatch.setattr(llamacpp_runtime, "download", lambda *a: (order.append("install"), real(*a)))
    lab = OfferLab(g, monkeypatch, order)
    lab.build, lab.net, lab.blobs = build, net, blobs
    return lab


def test_the_offer_names_the_install_and_runs_it_before_the_model_is_fetched(offer_lab, g, capsys):
    result = library.offer(g, person=True)
    [question] = offer_lab.questions
    assert question == ("Download Qwen3.8-9B-Q4_K_M.gguf (5.8 GB of weights, 29.3 GB of free memory) and install llama.cpp "
                        f"{llamacpp_pin.TAG} ({llamacpp_runtime.gb(offer_lab.build.size)})?")
    assert offer_lab.order == ["install", "fetch"]
    assert llamacpp_runtime.managed(g) is not None
    assert type(result).__name__ == "NotNow" and library.RUN_AGAIN_LINE in capsys.readouterr().out
    assert library.INSTALL_LINES["linux"] not in capsys.readouterr().out


def test_a_failed_check_in_the_offer_fetches_no_model(offer_lab, g, monkeypatch, capsys):
    monkeypatch.setitem(llamacpp_pin.ARCHIVES, VARIANT, ((offer_lab.build.archives[0][0], offer_lab.build.archives[0][1], "0" * 64),))
    result = library.offer(g, person=True)
    out = capsys.readouterr()
    assert offer_lab.order == ["install"] and type(result).__name__ == "NotNow"
    assert "does not match this version of localharness" in out.err and library.RUN_AGAIN_LINE in out.out
    assert llamacpp_runtime.managed(g) is None


def test_the_offer_is_asked_as_before_where_llama_server_is_there(offer_lab, g, monkeypatch, capsys):
    monkeypatch.setattr(library, "which_outside_cwd", lambda name: "/usr/bin/llama-server")
    library.offer(g, person=True)
    assert offer_lab.questions == ["Download Qwen3.8-9B-Q4_K_M.gguf (5.8 GB of weights, 29.3 GB of free memory)?"]
    assert "install" not in offer_lab.order and offer_lab.order == ["fetch"]


def test_the_offer_is_asked_as_before_where_no_build_fits(offer_lab, g, monkeypatch, capsys):
    monkeypatch.setattr(autosense, "gpu_reading", lambda: reading(cuda=(12, 2)))
    library.offer(g, person=True)
    assert offer_lab.questions == ["Download Qwen3.8-9B-Q4_K_M.gguf (5.8 GB of weights, 29.3 GB of free memory)?"]
    assert library.INSTALL_LINES["linux"] in capsys.readouterr().out and offer_lab.order == ["fetch"]


def test_the_install_line_names_the_command():
    assert library.INSTALL_LINES["linux"] == "localharness runtime install llamacpp (docs/runtimes/llamacpp.md)"
    assert library.INSTALL_LINES["darwin"] == "brew install llama.cpp or localharness runtime install llamacpp"
