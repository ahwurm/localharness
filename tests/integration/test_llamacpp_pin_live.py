"""Each pinned llama.cpp asset still exists on GitHub with the pinned size and digest. Needs the network: LOCALHARNESS_LIVE_NET=1."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from localharness.provider import llamacpp_pin

pytestmark = [
    pytest.mark.real_sockets,
    pytest.mark.skipif(os.environ.get("LOCALHARNESS_LIVE_NET") != "1", reason="set LOCALHARNESS_LIVE_NET=1 to reach github.com"),
]


def test_every_pinned_asset_is_still_there_with_its_size_and_digest():
    path = Path(__file__).resolve().parents[2] / "scripts" / "pin_llamacpp.py"
    spec = importlib.util.spec_from_file_location("pin_llamacpp", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    live = script.pinned_assets(llamacpp_pin.TAG)
    for archives in llamacpp_pin.ARCHIVES.values():
        for archive in archives:
            assert live[archive[0]] == archive
