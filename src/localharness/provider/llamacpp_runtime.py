"""Which pinned llama.cpp build fits this machine, and fetching, checking and installing it under the config folder."""
from __future__ import annotations

import filecmp
import hashlib
import os
import re
import shutil
import subprocess
import tarfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from localharness.core.private_files import ensure_private_dir
from localharness.core.sanitize import visible_text
from localharness.provider import llamacpp_pin as pin
from localharness.provider import units
from localharness.provider.autosense import GpuReading, smi_phrase
from localharness.provider.refarch import REF_ARCHS

UNIT_PATH = "/usr/local/bin:/usr/bin:/bin"
HOST = "github.com/ggml-org/llama.cpp"
DEVICES_TIMEOUT = 30
ELSEWHERE = "localharness init --endpoint http://host:port/v1 --model <name>"
NO_GPU = ("no GPU localharness has a build for was found. localharness runs models on the GPU. "
          "Use a machine that has one, or serve a model elsewhere: " + ELSEWHERE)
ALREADY_NO_GPU = ("llama.cpp {tag} is installed at {path} but could not use the GPU now: {why}. "
                  "Update or repair the driver, then run this again.")
MISMATCH_TAIL = "nothing was kept. Update localharness, or report it if it is already current"
CUDA_FLOOR = {"x64": ((12, 8), "12.8 (driver 570 or later)"), "arm64": ((13, 0), "13.0")}
FREE_FIGURE = re.compile(r", \d+ MiB free\)")
# Per variant, the pattern a listed device's id or description must match to count as a GPU of that build.
GPU_NAMES = {
    "cuda-12.8-x64": r"^CUDA\d+$", "cuda-13.5-x64": r"^CUDA\d+$", "cuda-13.5-arm64": r"^CUDA\d+$",
    "vulkan-x64": r"AMD|Radeon", "vulkan-arm64": r"AMD|Radeon", "macos-arm64": r"^(Metal|MTL\d+)$",
}


class InstallError(Exception):
    """The line to print: nothing was installed."""


@dataclass(frozen=True)
class Build:
    variant: str
    archives: tuple[tuple[str, int, str], ...]
    cuda: tuple[int, int] | None = None

    @property
    def size(self) -> int:
        return sum(size for _, size, _ in self.archives)


@dataclass(frozen=True)
class NoBuild:
    reason: str


def gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def _arch(machine: str) -> str | None:
    return {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine.lower())


def _build(variant: str, cuda: tuple[int, int] | None = None) -> Build:
    return Build(variant, pin.ARCHIVES[variant], cuda)


def choose_build(os_name: str, machine: str, reading: GpuReading) -> Build | NoBuild:
    """The pinned build that uses this GPU, else why none does; a CPU build is never chosen."""
    arch = _arch(machine)
    system = "linux" if os_name.startswith("linux") else "darwin" if os_name.startswith("darwin") else os_name
    if arch is None or (system, arch) not in (("linux", "x64"), ("linux", "arm64"), ("darwin", "arm64")):
        return NoBuild(f"No GPU build of llama.cpp is published for {os_name} {machine}. "
                       "Build one for your GPU (docs/runtimes/llamacpp.md), then set server.binary.")
    if reading.kind is None:
        return NoBuild(NO_GPU)
    if reading.kind == "apple":
        return _build("macos-arm64")
    if reading.kind == "amd":
        need = min(row.bytes for row in REF_ARCHS)
        if reading.total is None or reading.total < need:
            has = "memory that could not be read" if reading.total is None else f"{reading.total / 1e9:.1f} GB of memory"
            return NoBuild(f"The AMD GPU here has {has}; the smallest reference model needs {need / 1e9:.1f} GB. "
                           "localharness runs models on the GPU, so it installs no build for it.")
        return _build(f"vulkan-{arch}")
    if reading.smi != "ok":
        return NoBuild(f"An NVIDIA GPU is present but nvidia-smi {smi_phrase(reading)}. Install or repair the NVIDIA driver, then run this again.")
    if reading.cuda is None:
        return NoBuild("nvidia-smi did not say which CUDA version the driver supports. Update the NVIDIA driver or run "
                       "nvidia-smi yourself to see why, then run this again.")
    floor, floor_text = CUDA_FLOOR[arch]
    if reading.cuda < floor:
        return NoBuild(f"The NVIDIA driver here supports CUDA {reading.cuda[0]}.{reading.cuda[1]}; the oldest published "
                       f"llama.cpp GPU build needs {floor_text}. Update the NVIDIA driver, then run this again.")
    if arch == "arm64":
        return _build("cuda-13.5-arm64", reading.cuda)
    newer = reading.cuda >= (13, 5) and reading.compute_cap is not None and reading.compute_cap >= (7, 5)
    return _build("cuda-13.5-x64" if newer else "cuda-12.8-x64", reading.cuda)


def home_of(config_dir: Path) -> Path:
    return Path(config_dir) / "runtimes" / "llamacpp"


def target_of(config_dir: Path, build: Build) -> Path:
    return home_of(config_dir) / f"{pin.TAG}-{build.variant}"


def variant_of(target: Path) -> str:
    return target.name.partition("-")[2]


def managed(global_dir: Path) -> str | None:
    binary = home_of(global_dir) / "current" / "llama-server"
    return os.path.realpath(binary) if binary.is_file() else None


def is_managed(binary: str | os.PathLike[str], global_dir: Path) -> bool:
    """The binary's real path lies under `<config>/runtimes/llamacpp/`, the config folder's real path."""
    root = os.path.realpath(home_of(global_dir))
    return os.path.realpath(binary).startswith(root + os.sep)


def device_env() -> dict[str, str]:
    """The environment a `--yes` unit gives the server: its `HOME` and a fixed `PATH`."""
    return {"HOME": units.harness_home(), "PATH": UNIT_PATH}


def list_devices(binary: str | os.PathLike[str], env: Mapping[str, str]) -> tuple[list[tuple[str, str]], str]:
    """`(id, description)` of each device `--list-devices` lists under `env`, and the first line of its output when it failed."""
    try:
        done = subprocess.run([str(binary), "--list-devices"], env=dict(env), cwd=units.harness_home(), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=DEVICES_TIMEOUT)
    except subprocess.TimeoutExpired:
        return [], f"timed out after {DEVICES_TIMEOUT} s"
    except OSError as exc:
        return [], exc.strerror or type(exc).__name__
    lines = [line.strip() for line in (done.stdout + done.stderr).splitlines() if line.strip()]
    if done.returncode:
        return [], lines[0] if lines else f"exit {done.returncode}"
    listed = next((i for i, line in enumerate(lines) if line.lower().startswith("available devices")), None)
    found = [m.groups() for line in lines[listed + 1:] if (m := re.match(r"^(\S+):\s+(.+)$", line))] if listed is not None else []
    return found, "" if found else next((line for line in lines if not line.lower().startswith("available devices")), "")


def gpu_device(binary: str | os.PathLike[str], env: Mapping[str, str], variant: str) -> tuple[str, str]:
    """`(the first GPU listed, "")` or `("", why)`: a software device (llvmpipe, a CPU) is not a GPU."""
    devices, why = list_devices(binary, env)
    pattern = re.compile(GPU_NAMES.get(variant, "|".join(GPU_NAMES.values())))
    for ident, description in devices:
        if pattern.search(ident) or pattern.search(description):
            return f"{ident} {FREE_FIGURE.sub(')', description)}", ""
    return "", why or (f"{devices[0][0]}: {devices[0][1]}" if devices else "it lists no device")


NOT_EXECUTABLE_LINE = "autostart on: {path} is not an executable file — localharness runtime install llamacpp, or set server.binary"
NO_MODEL_LINE = ("autostart on: the model file {path} does not exist — localharness model --download <repo> --file <file>, "
                 "or to start over: localharness init --force --no-input --accept-offer")
NO_GPU_LINE = "autostart on: {path} lists no GPU — localharness runtime install llamacpp again, or update the driver"
HIDDEN_LINE = ("autostart on: LD_LIBRARY_PATH={value} hides the libraries of {path}; "
               "unset it and run this again, or arm with --yes")


def check_serves(record, env: Mapping[str, str], resolve: Callable[[str, str], tuple[str | None, str]], global_dir: Path) -> str | None:
    """Why a llama.cpp record would not be served in `env`: no runnable binary, no model file, or a managed build listing no GPU."""
    spec = record.spec
    binary, _ = resolve(str(spec.binary or ""), env.get("PATH", ""))
    if binary is None:
        return NOT_EXECUTABLE_LINE.format(path=visible_text(spec.binary or ""))
    model = os.path.expanduser(spec.model or "")
    if not os.path.isfile(model):
        return NO_MODEL_LINE.format(path=visible_text(model))
    if not is_managed(binary, global_dir):
        return None
    real = os.path.realpath(binary)
    variant = variant_of(Path(real).parent)
    if gpu_device(real, env, variant)[0]:
        return None
    if "LD_LIBRARY_PATH" in env and gpu_device(real, {k: v for k, v in env.items() if k != "LD_LIBRARY_PATH"}, variant)[0]:
        return HIDDEN_LINE.format(value=visible_text(env["LD_LIBRARY_PATH"]), path=visible_text(real))
    return NO_GPU_LINE.format(path=visible_text(real))


def _no_gpu_line(why: str, build: Build) -> str:
    extra = ["Is your GPU's Vulkan driver installed? (Debian and Ubuntu: mesa-vulkan-drivers)"] if build.variant.startswith("vulkan") else []
    if build.variant.startswith("cuda-13.5") and build.cuda:
        extra.append(f"This build may need a newer NVIDIA driver than CUDA {build.cuda[0]}.{build.cuda[1]}.")
    return "\n".join([f"The installed llama-server could not use the GPU: {visible_text(why)}. Nothing was kept.", *extra])


def _download_error(name: str, why: str) -> InstallError:
    return InstallError(f"download of {name} failed: {why}; nothing was kept")


def _oversize(name: str) -> InstallError:
    return InstallError(f"download for {name} is larger than this version of localharness expects; nothing was kept")


def download(url: str, dest: Path, size: int) -> None:
    """Stream `url` to `dest`, https only (redirects too), stopping at `size` + 1 bytes."""
    try:
        for _ in range(6):
            with httpx.stream("GET", url, follow_redirects=False, timeout=60) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    if urlsplit(url).scheme != "https":
                        raise _download_error(dest.name, "redirected away from https")
                    continue
                if response.status_code == 404:
                    raise InstallError(f"{dest.name} is not at {HOST} any more (404); {MISMATCH_TAIL}")
                response.raise_for_status()
                count = 0
                with open(dest, "wb") as f:
                    for chunk in response.iter_bytes(1 << 20):
                        count += len(chunk)
                        if count > size:
                            raise _oversize(dest.name)
                        f.write(chunk)
                return
        raise _download_error(dest.name, "redirected too often")
    except (httpx.HTTPError, OSError) as exc:
        raise _download_error(dest.name, visible_text(exc)) from exc


def _verify(path: Path, size: int, sha256: str) -> None:
    if path.stat().st_size > size:
        raise _oversize(path.name)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if path.stat().st_size != size or digest.hexdigest() != sha256:
        raise InstallError(f"{path.name} does not match this version of localharness (sha256 differs); {MISMATCH_TAIL}")


def _same(a: Path, b: Path) -> bool:
    if a.is_symlink() or b.is_symlink():
        return a.is_symlink() and b.is_symlink() and os.readlink(a) == os.readlink(b)
    return filecmp.cmp(a, b, shallow=False)


def _merge(src: Path, dst: Path) -> None:
    dst.mkdir(exist_ok=True)
    for entry in src.iterdir():
        target = dst / entry.name
        if entry.is_dir() and not entry.is_symlink():
            _merge(entry, target)
        elif target.exists() or target.is_symlink():
            if not _same(entry, target):
                raise InstallError(f"{entry.name} is in both archives with different contents; nothing was kept")
        else:
            os.replace(entry, target)


def _unpack(archive: Path, scratch: Path, tree: Path) -> None:
    scratch.mkdir()
    try:
        with tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise InstallError(f"{archive.name} could not be unpacked: {visible_text(exc)}; nothing was kept") from exc
    top = list(scratch.iterdir())
    _merge(top[0] if len(top) == 1 and top[0].is_dir() and not top[0].is_symlink() else scratch, tree)
    shutil.rmtree(scratch)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _clear_stale(home: Path) -> None:
    """Remove the staging folders of installs that died; refuse when another is running."""
    for folder in home.glob(".installing-*"):
        pid = folder.name.rpartition("-")[2]
        if pid.isdigit() and int(pid) != os.getpid() and _alive(int(pid)):
            raise InstallError("another install is running")
        shutil.rmtree(folder, ignore_errors=True)


def _tilde(path: Path) -> str:
    return visible_text(str(path).replace(os.path.expanduser("~"), "~", 1))


def _room(home: Path, build: Build) -> None:
    existing = next(p for p in (home, *home.parents) if p.exists())
    try:
        free = shutil.disk_usage(existing).free
    except OSError:
        return
    if free < 2 * build.size:
        raise InstallError(f"need {gb(2 * build.size)} free in {_tilde(home)}, {gb(free)} is free")


def point_current(home: Path, target: Path) -> None:
    """Make `<home>/current` a link to `target`, by rename, so it never points nowhere."""
    link = home / f".current-{os.getpid()}"
    link.symlink_to(target.name)
    os.replace(link, home / "current")


def install(build: Build, config_dir: Path, say: Callable[[str], None]) -> tuple[Path, str]:
    """Fetch, check and install `build`, or find it installed, and point `current` at it; its folder and the GPU it lists, else InstallError."""
    home, target = home_of(config_dir), target_of(config_dir, build)
    if (target / "llama-server").is_file():
        gpu, why = gpu_device(target / "llama-server", device_env(), build.variant)
        if not gpu:
            raise InstallError(ALREADY_NO_GPU.format(tag=pin.TAG, path=_tilde(target), why=visible_text(why)))
        if os.path.realpath(home / "current") != os.path.realpath(target):
            point_current(home, target)
        say("already installed; nothing fetched")
        return target, gpu
    archives = len(build.archives)
    say(f"llama.cpp {pin.TAG} for this machine: {build.variant}, {archives} archive{'s' if archives > 1 else ''}, "
        f"{gb(build.size)}, from {HOST}")
    _room(home, build)
    ensure_private_dir(Path(config_dir))
    home.mkdir(parents=True, exist_ok=True)
    _clear_stale(home)
    staging = home / f".installing-{os.getpid()}"
    staging.mkdir()
    try:
        tree = staging / "tree"
        tree.mkdir()
        for name, size, sha256 in build.archives:
            say(f"downloading {name} ({gb(size)})")
            download(f"https://{HOST}/releases/download/{pin.TAG}/{name}", staging / name, size)
            _verify(staging / name, size, sha256)
        say(f"checked: sha256 of {'both archives' if archives > 1 else 'the archive'} matches this version of localharness")
        for i, (name, _, _) in enumerate(build.archives):
            _unpack(staging / name, staging / f"x{i}", tree)
        binary = tree / "llama-server"
        if binary.is_symlink() or not binary.is_file():
            raise InstallError("the archive holds no llama-server file; nothing was kept")
        binary.chmod(0o755)
        gpu, why = gpu_device(binary, device_env(), build.variant)
        if not gpu:
            raise InstallError(_no_gpu_line(why, build))
        os.replace(tree, target)
        point_current(home, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target, gpu
