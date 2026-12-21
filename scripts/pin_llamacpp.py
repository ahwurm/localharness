#!/usr/bin/env python3
"""Print src/localharness/provider/llamacpp_pin.py for a llama.cpp release: `pin_llamacpp.py [tag] > the module`.

With no tag it takes the build the project's own latest release names (that release's nightly-tag.txt). Each needed
asset's sha256 is GitHub's own digest; an asset with none is refused. With `gh` on PATH each archive is also checked with
`gh attestation verify` and the module is not printed when one fails; without it the module carries an `unverified` line.
Run it at every localharness release and commit the diff: the diff is the review.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO = "ggml-org/llama.cpp"
API = f"https://api.github.com/repos/{REPO}/releases"
VARIANTS = {
    "cuda-12.8-x64": ("ubuntu-cuda-12.8-x64", True),
    "cuda-13.5-x64": ("ubuntu-cuda-13.5-x64", True),
    "cuda-13.5-arm64": ("ubuntu-cuda-13.5-arm64", True),
    "vulkan-x64": ("ubuntu-vulkan-x64", False),
    "vulkan-arm64": ("ubuntu-vulkan-arm64", False),
    "macos-arm64": ("macos-arm64", False),
}


def asset_names(tag: str) -> dict[str, tuple[str, ...]]:
    return {variant: (f"llama-{tag}-bin-{suffix}.tar.gz", *([f"cudart-llama-{tag}-bin-{suffix}.tar.gz"] if cuda else []))
            for variant, (suffix, cuda) in VARIANTS.items()}


def render(tag: str, assets: dict[str, tuple[str, int, str]], *, unverified: bool = False) -> str:
    """The module text: `assets` maps an asset name to (name, bytes, sha256)."""
    rows = "".join(
        f'    "{variant}": (\n' + "".join(f'        ("{n}", {assets[n][1]}, "{assets[n][2]}"),\n' for n in names) + "    ),\n"
        for variant, names in asset_names(tag).items())
    return ('"""The pinned llama.cpp build: its release tag and, per variant, each archive as (name, bytes, sha256)."""\n'
            + ("# unverified: no attestation was checked\n" if unverified else "")
            + f'TAG = "{tag}"\nARCHIVES = {{\n{rows}}}\n')


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 — https only
        return r.read()


def newest_named_tag() -> str:
    release = json.loads(_get(f"{API}/latest"))
    url = next(a["browser_download_url"] for a in release["assets"] if a["name"] == "nightly-tag.txt")
    return _get(url).decode().strip()


def pinned_assets(tag: str) -> dict[str, tuple[str, int, str]]:
    release = json.loads(_get(f"{API}/tags/{tag}"))
    by_name = {a["name"]: a for a in release["assets"]}
    out = {}
    for names in asset_names(tag).values():
        for name in names:
            a = by_name[name]
            if not (digest := a.get("digest") or "").startswith("sha256:"):
                sys.exit(f"{name} has no sha256 digest on GitHub; refusing")
            out[name] = (name, a["size"], digest.removeprefix("sha256:"))
    return out


def attest(tag: str, assets: dict[str, tuple[str, int, str]]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for name in assets:
            dest = Path(tmp) / name
            with urllib.request.urlopen(f"https://github.com/{REPO}/releases/download/{tag}/{name}", timeout=600) as r, open(dest, "wb") as f:  # noqa: S310
                shutil.copyfileobj(r, f)
            if subprocess.run(["gh", "attestation", "verify", str(dest), "--repo", REPO], capture_output=True).returncode:
                sys.exit(f"gh attestation verify failed for {name}; refusing to print the module")
            dest.unlink()


def main(argv: list[str]) -> None:
    have_gh = shutil.which("gh") is not None
    if have_gh and subprocess.run(["gh", "attestation", "verify", "--help"], capture_output=True).returncode:
        sys.exit("this gh has no attestation command; a newer gh is needed")
    tag = argv[0] if argv else newest_named_tag()
    assets = pinned_assets(tag)
    if have_gh:
        attest(tag, assets)
    sys.stdout.write(render(tag, assets, unverified=not have_gh))


if __name__ == "__main__":
    main(sys.argv[1:])
