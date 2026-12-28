"""A fake Strata install tree and a Strata record over the recorded Flash-Next shards; nothing here runs anything."""
from __future__ import annotations

import grp
import json
import os
import pwd
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.config import trust
from localharness.config.models import ManagedServerConfig
from tests.unit.gguf_support import load_fixture, write_recorded, write_sparse

CONFIG_NAME = "strata-swift-iq3_xxs.json"
PROJECTOR = "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf"
SHARD1 = "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"


def flash_next(directory: Path) -> tuple[Path, Path]:
    fixture = load_fixture("flash-next-iq3-xxs")
    shard1 = write_recorded(directory, fixture)[0]
    return shard1, write_sparse(directory / PROJECTOR, fixture["mmproj_bytes"])


ROOT = "$ROOT"


def strata_config(model: Path | str, **over) -> dict:
    engine, data = f"{ROOT}/Strata/terminal", f"{ROOT}/Strata-data"
    args = ["--pack", f"{data}/packs/swift-iq3_xxs", "--native", str(model), "--ple-gguf", str(model),
            "--expert-profile", f"{engine}/data/expert-profile.bin", "--expert-cache", "auto", "--prefill", "auto",
            "--spec", "4", "--spec-min-p", "0.5", "--mtp", f"{data}/mtp/rt", "--max-context", "65536",
            "--kv", "int8", "--kv-resident", "32768", "--pool-workers", "15"]
    return {"exe": f"{engine}/engine/strata", "args": args, "cwd": engine,
            "tokenizer": f"{data}/packs/swift-iq3_xxs/tokenizer", "model_name": "swift-1.5-iq3_xxs",
            "log": f"{engine}/{CONFIG_NAME.replace('.json', '.log')}",
            "lib_dirs": [f"{engine}/.venv/lib/python3.12/site-packages/nvidia/cu13/lib"], "port": 8080, "gpu": 0,
            "gpus_asked": True, "args_written": list(args), **over}


def put_config(path: Path, config: dict) -> None:
    path.write_text(json.dumps(config).replace(ROOT, json.dumps(str(path.parents[2]))[1:-1]), encoding="utf-8")
    path.chmod(0o664)


def _file(path: Path, mode: int, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)


def strata_tree(root: Path, *, config: dict | None = None, model: Path | str | None = None) -> Path:
    engine = root / "Strata" / "terminal"
    python = root / "uv" / "python" / "cpython-3.12-linux-x86_64-gnu" / "bin" / "python3.12"
    _file(python, 0o775)
    _file(engine / "serve" / "server.py", 0o664)
    _file(engine / "engine" / "strata", 0o755)
    _file(engine / "engine" / "libcudart.so.13", 0o664)
    _file(engine / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "lib" / "libcudart.so.13", 0o664)
    _file(engine / "data" / "expert-profile.bin", 0o664)
    _file(engine / CONFIG_NAME, 0o664)
    put_config(engine / CONFIG_NAME, config or strata_config(model))
    _file(engine / CONFIG_NAME.replace("strata-", "run-").replace(".json", ".sh"), 0o755)
    _file(engine / CONFIG_NAME.replace(".json", ".log"), 0o664)
    (engine / ".venv" / "bin").mkdir(parents=True, exist_ok=True)
    for name, target in (("python3.12", python), ("python", "python3.12")):
        (engine / ".venv" / "bin" / name).unlink(missing_ok=True)
        (engine / ".venv" / "bin" / name).symlink_to(target)
    _file(root / "Strata-data" / "packs" / "swift-iq3_xxs" / "tokenizer" / "vocab.json", 0o664)
    (root / "Strata-data" / "mtp" / "rt").mkdir(parents=True, exist_ok=True)
    for top in (root / "Strata", root / "Strata-data"):
        for directory in (d for d, _, _ in os.walk(top)):
            os.chmod(directory, 0o775)
    return engine


def group_is_private(monkeypatch, members: tuple[str, ...] = ()) -> None:
    me = os.geteuid()
    monkeypatch.setattr(grp, "getgrgid", lambda gid: SimpleNamespace(gr_mem=["me", *members]))
    monkeypatch.setattr(pwd, "getpwall", lambda: [SimpleNamespace(pw_name="me", pw_uid=me, pw_gid=os.getegid())])
    monkeypatch.setattr(os, "listxattr", lambda path, follow_symlinks=True: [], raising=False)


def group_is_shared(monkeypatch) -> None:
    group_is_private(monkeypatch, ("bob",))


@pytest.fixture(autouse=True)
def private_group(monkeypatch):
    group_is_private(monkeypatch)


def strata_record(engine_dir: Path, model: Path, **over) -> ManagedServerConfig:
    return ManagedServerConfig(
        runtime="strata", engine_dir=str(engine_dir), engine_config=CONFIG_NAME, model=str(model),
        served_name="swift-1.5-iq3_xxs", port=8083, gpu=True, **over)


def confirm_machine(global_dir: Path) -> None:
    trust.record_machine(global_dir, trust.machine_snapshot(global_dir))
