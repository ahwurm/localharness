"""A start reaches nothing but the model server (orchestrator ruling R8).

Three things a start used to do on its own: build tiktoken's cl100k vocabulary (fetched from an
OpenAI-hosted URL on a cold cache) for an estimator most setups never use; import the whole MCP
stack (mcp, starlette, uvicorn) with no MCP server configured; and let memory's first embed fetch
a 1.2 GB model without a word. Now the vocabulary is built on the first count that needs it and a
labelled byte estimate stands in when it cannot be had; the MCP stack is imported only for a server
that is configured; a missing embedding model costs one summary line and no wait."""
from __future__ import annotations

import logging
import math
import shutil
import sys
import types
from pathlib import Path

import pytest

from localharness.agent.context import APPROX_TOKENIZE_SAFETY_FACTOR, TokenCounter
from localharness.memory.plugin import _embedding_check as _REAL_EMBEDDING_CHECK  # before conftest's stub

NOTICE = ("memory: the embedding model Qwen/Qwen3-Embedding-0.6B is not on this machine yet — it "
          "downloads once from huggingface.co (about 1.2 GB) the first time memory needs it")


def _fake_tiktoken(monkeypatch, get_encoding) -> list[str]:
    """A tiktoken whose get_encoding is `get_encoding`; returns the names it was asked for."""
    asked: list[str] = []

    def recorded(name):
        asked.append(name)
        return get_encoding(name)

    monkeypatch.setitem(sys.modules, "tiktoken", types.SimpleNamespace(get_encoding=recorded))
    return asked


def _no_gguf(monkeypatch):
    monkeypatch.setattr("localharness.agent.gguf_tokenizer.load_gguf_tokenizer", lambda model, ptype: None)


# --------------------------------------------------------------------------- the token counter


def test_without_tiktoken_a_count_is_a_labelled_byte_estimate(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "tiktoken", None)  # `import tiktoken` raises ImportError
    counter = TokenCounter()

    with caplog.at_level(logging.WARNING, logger="localharness.agent.context"):
        assert counter.count("hello world") == math.ceil(len(b"hello world") / 3)
        assert counter.count("another text") > 0

    notices = [r for r in caplog.records if "byte estimate" in r.getMessage()]
    assert len(notices) == 1, "the estimate is labelled once"


def test_a_vllm_counter_builds_no_vocabulary_at_start(monkeypatch):
    asked = _fake_tiktoken(monkeypatch, lambda name: pytest.fail("built a vocabulary"))
    monkeypatch.setattr(TokenCounter, "_remote_count", lambda self, text, until: 7)
    monkeypatch.setattr(TokenCounter, "_remote_count_messages", lambda self, messages, tools, until: 9)

    counter = TokenCounter(base_url="http://127.0.0.1:9/v1", model="m", provider_type="vllm")

    assert counter.mode == "vllm"
    assert counter.count("anything") == 7
    assert asked == []


def test_nothing_builds_a_vocabulary_at_construction(monkeypatch):
    asked = _fake_tiktoken(monkeypatch, lambda name: pytest.fail("built at construction"))
    TokenCounter()
    assert asked == []


def test_an_offline_vocabulary_falls_back_and_is_not_retried(monkeypatch):
    def offline(name):
        raise ConnectionError("openaipublic.blob.core.windows.net: no route to host")

    asked = _fake_tiktoken(monkeypatch, offline)
    counter = TokenCounter()

    assert counter.count("abcdef") == 2
    assert counter.count("ghijkl") == 2
    assert asked == ["cl100k_base"], "one attempt, never one per count"


def _local_encoding(tiktoken):
    """A real tiktoken `Encoding` built from ranks held in memory: byte-level tokens plus a few merges
    and the `<|endoftext|>` special token. `tiktoken.get_encoding("cl100k_base")` would download its
    vocabulary from an OpenAI-hosted URL wherever it is not cached (CI), and a unit test dials nothing;
    the encoding's own encode() is the reference the counter must agree with."""
    from tiktoken_ext.openai_public import r50k_pat_str

    ranks = {bytes([i]): i for i in range(256)}
    for merged in (b"th", b"the", b" t", b" th", b" the", b"qu", b"ok", b"en"):
        ranks.setdefault(merged, len(ranks))
    return tiktoken.Encoding(name="cl100k_base", pat_str=r50k_pat_str, mergeable_ranks=ranks,
                             special_tokens={"<|endoftext|>": 1000})


def test_with_tiktoken_the_first_count_builds_cl100k_once_and_counts_as_before(monkeypatch):
    tiktoken = pytest.importorskip("tiktoken")
    real = _local_encoding(tiktoken)  # stands in for cl100k_base, with no download (WR-56)
    sample = "The quick brown fox — 12345 tokens? <|endoftext|> fn(x) => x * 2"
    expected = len(real.encode(sample, disallowed_special=()))
    assert expected < len(sample.encode("utf-8"))  # the merges are applied: not a byte count
    asked = _fake_tiktoken(monkeypatch, lambda name: real)

    counter = TokenCounter()
    assert asked == []
    assert counter.count(sample) == expected
    assert counter.count("a second text") > 0
    assert asked == ["cl100k_base"]

    _no_gguf(monkeypatch)
    approximate = TokenCounter(base_url="http://127.0.0.1:9/v1", model="m", provider_type="ollama")
    assert approximate.approximate
    assert approximate.count(sample) == math.ceil(expected * APPROX_TOKENIZE_SAFETY_FACTOR)


def test_no_egress_test_turns_the_socket_guard_off():
    """WR-56: these tests prove a start reaches nothing; none of them may reach the network itself (the
    autouse `_no_real_sockets` guard stays on), whether or not tiktoken's vocabulary is cached."""
    marker = "pytest.mark." + "real_sockets"
    assert marker not in Path(__file__).read_text(encoding="utf-8")


def test_an_ollama_counter_with_no_gguf_and_no_tiktoken_still_counts(monkeypatch):
    """It used to refuse to start ("no counting source exists"); offline it now counts with the
    labelled, inflated byte estimate."""
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    _no_gguf(monkeypatch)

    counter = TokenCounter(base_url="http://127.0.0.1:9/v1", model="m", provider_type="ollama")

    assert counter.approximate
    assert counter.count("hello") == math.ceil(math.ceil(5 / 3) * APPROX_TOKENIZE_SAFETY_FACTOR)


def test_an_unknown_runtime_with_no_tokenize_and_no_tiktoken_still_counts(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    monkeypatch.setattr(TokenCounter, "_remote_count", lambda self, text, until: None)

    counter = TokenCounter(base_url="http://127.0.0.1:9/v1", model="m", provider_type="openai")

    assert counter.approximate
    assert counter.count("hello") > 0


def test_a_known_exact_runtime_still_refuses_an_approximate_fallback(monkeypatch):
    monkeypatch.setattr(TokenCounter, "_remote_count", lambda self, text, until: None)
    with pytest.raises(RuntimeError, match="Refusing an approximate fallback"):
        TokenCounter(base_url="http://127.0.0.1:9/v1", model="m", provider_type="vllm")


# --------------------------------------------------------------------------- the MCP stack


def _forget_mcp(monkeypatch) -> None:
    for name in [m for m in sys.modules if m == "mcp" or m.startswith("mcp.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delitem(sys.modules, "localharness.tools.mcp", raising=False)


async def test_a_stock_start_imports_no_mcp(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async
    from tests.unit.test_start_cmd import _stub_start_boundaries

    _stub_start_boundaries(tmp_path, monkeypatch)
    _forget_mcp(monkeypatch)

    await _start_async(None, False, False, str(tmp_path))

    assert "mcp" not in sys.modules
    assert "localharness.tools.mcp" not in sys.modules


@pytest.mark.parametrize("mcp_json", [None, '{"mcpServers": {"ctx": {"command": "node"}}}', "{not json"])
async def test_a_project_start_with_no_approved_server_imports_no_mcp(tmp_path, monkeypatch, fake_home, mcp_json):
    from localharness.cli import workspace as ws_mod
    from localharness.cli.start_cmd import _start_async
    from tests.integration.test_image_plugin_e2e import _machine

    _, cwd = _machine(tmp_path, monkeypatch, fake_home, project=True)
    (cwd / ".localharness" / "agents").mkdir(parents=True)
    if mcp_json is not None:
        (cwd / ".mcp.json").write_text(mcp_json, encoding="utf-8")
    monkeypatch.setattr(ws_mod, "_stdin_is_a_terminal", lambda: False)
    _forget_mcp(monkeypatch)

    await _start_async(None, False, False, None)

    assert "mcp" not in sys.modules
    assert "localharness.tools.mcp" not in sys.modules


async def test_a_start_with_an_mcp_server_still_starts_it(tmp_path, monkeypatch):
    import yaml

    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _start_async
    from localharness.tools.mcp import MCPClientManager
    from tests.unit.test_start_cmd import _stub_start_boundaries

    agent = _build_agent_yaml("orchestrator", "General-purpose assistant", None)
    agent.setdefault("tools", {})["mcp_servers"] = [{"name": "files", "transport": "stdio",
                                                     "command": "true"}]
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "orchestrator.yaml").write_text(yaml.safe_dump(agent), encoding="utf-8")
    _stub_start_boundaries(tmp_path, monkeypatch)
    started: list = []

    async def startup(self, configs):
        started.extend(c.name for c in configs)
        return {c.name: 1 for c in configs}

    monkeypatch.setattr(MCPClientManager, "startup", startup)
    monkeypatch.setattr(MCPClientManager, "shutdown", lambda self: _done(), raising=False)

    await _start_async(None, False, False, str(tmp_path))

    assert started == ["files"]


async def _done():
    return None


# --------------------------------------------------------------------------- the embedding model


def _record_summary(monkeypatch, loads: list[str]) -> list[tuple[str, int]]:
    """Every line start prints, with how many embedding-model loads had happened when it did."""
    import localharness.cli.start_cmd as start_cmd

    printed: list[tuple[str, int]] = []
    monkeypatch.setattr(start_cmd.console, "print",
                        lambda *a, **k: printed.append((" ".join(str(x) for x in a), len(loads))))
    return printed


def _never_load(monkeypatch) -> list[str]:
    loads: list[str] = []

    def load(self):
        loads.append(self.model_name)
        raise RuntimeError("the embedding model was loaded")

    monkeypatch.setattr("localharness.memory.resonance.ResonanceEngine._ensure_loaded", load)
    return loads


async def test_a_start_never_waits_for_the_embedding_download(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async
    from localharness.memory import plugin as memory_plugin
    from tests.unit.test_start_cmd import _stub_start_boundaries

    monkeypatch.setattr(memory_plugin, "_embedding_check", _REAL_EMBEDDING_CHECK)
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(memory_plugin, "_embedding_package_installed", lambda: True)
    monkeypatch.setattr("importlib.util.find_spec",
                        _spec_found_for("sentence_transformers"))
    _stub_start_boundaries(tmp_path, monkeypatch)
    loads = _never_load(monkeypatch)
    printed = _record_summary(monkeypatch, loads)

    await _start_async(None, False, False, str(tmp_path))

    (summary, loads_before) = next(p for p in printed if "startup)" in p[0])
    assert NOTICE in summary
    assert loads_before == 0, "the banner waited for the embedding model"


async def test_a_cached_embedding_model_says_nothing(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async
    from tests.unit.test_start_cmd import _stub_start_boundaries

    _stub_start_boundaries(tmp_path, monkeypatch)  # conftest: the model reads as cached
    printed = _record_summary(monkeypatch, _never_load(monkeypatch))

    await _start_async(None, False, False, str(tmp_path))

    summary = next(p[0] for p in printed if "startup)" in p[0])
    assert "embedding model" not in summary


def _spec_found_for(name: str):
    import importlib.util

    real = importlib.util.find_spec

    def find_spec(module, *a, **k):
        if module == name:
            return real("json")  # any real spec: "the package is importable"
        return real(module, *a, **k)

    return find_spec


@pytest.mark.parametrize("model", ["./models/not-here", "not a model id"])
def test_a_model_id_the_cache_cannot_read_is_no_notice_and_no_error(monkeypatch, model):
    """The cache lookup raises for a missing local path or a malformed id; the notice runs inside
    memory's start, so it must answer None rather than fail memory for the session."""
    from localharness.memory import plugin as memory_plugin

    monkeypatch.setattr(memory_plugin, "_embedding_check", _REAL_EMBEDDING_CHECK)
    monkeypatch.setattr(memory_plugin, "_embedding_package_installed", lambda: True)
    monkeypatch.setattr("importlib.util.find_spec", _spec_found_for("sentence_transformers"))

    assert memory_plugin._embedding_download_notice(model) is None


# --------------------------------------------------------------------------- the embedding model's load


@pytest.fixture
def no_network(monkeypatch, tmp_path):
    """Every request the Hugging Face library makes, and every other connection, recorded and
    refused. The library's requests go through a fresh client whose transport refuses them (its old
    client may be in any state, closed included), and its own fetch of an "agent harnesses" list is
    re-armed, as on a machine whose copy of that list is missing or a day old."""
    import socket

    import httpx
    import huggingface_hub
    from huggingface_hub import constants
    from huggingface_hub.utils._http import default_client_factory

    asked: list[str] = []

    class Refuse(httpx.BaseTransport):
        def handle_request(self, request):
            asked.append(f"{request.method} {request.url}")
            raise httpx.ConnectError("this test allows no network", request=request)

    real_connect = socket.socket.connect

    def connect(sock, address):
        if sock.family == getattr(socket, "AF_UNIX", None):
            return real_connect(sock, address)
        asked.append(f"connect {address}")
        raise OSError("this test allows no network")

    def getaddrinfo(host, *args, **kwargs):
        asked.append(f"resolve {host}")
        raise OSError("this test allows no network")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_TELEMETRY", False)
    monkeypatch.setattr(constants, "AGENT_HARNESSES_PATH", str(tmp_path / "no-list-yet.json"))
    try:
        from huggingface_hub.utils import _detect_agent
        monkeypatch.setattr(_detect_agent, "_registry", None)
    except ImportError:  # a hub library that fetches no such list
        pass
    huggingface_hub.set_client_factory(lambda: httpx.Client(transport=Refuse()))
    yield asked
    huggingface_hub.set_client_factory(default_client_factory)


def _tiny_model_in_the_cache(cache: Path, repo: str, work: Path) -> None:
    """A real sentence-transformers model, built from nothing and small enough for a test (one BERT
    layer of width 8 over an eight-word vocabulary, mean-pooled), placed in a Hugging Face cache
    laid out as a download leaves it: refs/main naming the snapshot folder that holds the files."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
    from transformers import BertConfig, BertModel, BertTokenizer

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "memory", "world"]
    BertTokenizer(vocab={w: i for i, w in enumerate(words)}).save_pretrained(work / "raw")
    BertModel(BertConfig(vocab_size=len(words), hidden_size=8, num_hidden_layers=1,
                         num_attention_heads=1, intermediate_size=16,
                         max_position_embeddings=16)).save_pretrained(work / "raw")
    word = Transformer(str(work / "raw"))
    SentenceTransformer(modules=[word, Pooling(8)]).save(str(work / "model"), create_model_card=False)
    commit = "0" * 40
    home = cache / f"models--{repo.replace('/', '--')}"
    (home / "refs").mkdir(parents=True)
    (home / "refs" / "main").write_text(commit)
    shutil.copytree(work / "model", home / "snapshots" / commit)


def test_a_cached_embedding_model_loads_from_the_cache_with_no_network_call(
        tmp_path, monkeypatch, no_network, caplog):
    """The verifier's finding: loaded by id, the embedding model was checked against
    huggingface.co on every load, cached or not, and with `local_files_only=True` the library
    still fetched its "agent harnesses" list. A model in the cache now loads from its folder, and
    the library is handed that folder's absolute path, never the id (R24)."""
    pytest.importorskip("sentence_transformers")
    import sentence_transformers
    from huggingface_hub import constants

    from localharness.memory.resonance import ResonanceEngine

    _tiny_model_in_the_cache(tmp_path / "hub", "lh-test/tiny", tmp_path)
    assert no_network == [], "building the test model asked the network"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    caplog.set_level(logging.DEBUG, logger="localharness.memory.resonance")
    handed: list[str] = []

    class Recording(sentence_transformers.SentenceTransformer):  # model_type is inherited
        def __init__(self, name, *args, **kwargs):
            handed.append(name)
            super().__init__(name, *args, **kwargs)

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Recording)

    vector = ResonanceEngine("lh-test/tiny").embed_query("hello memory")

    assert no_network == []
    assert handed == [str(tmp_path / "hub" / "models--lh-test--tiny" / "snapshots" / ("0" * 40))]
    assert vector.shape == (8,) and math.isclose(float(vector @ vector), 1.0, rel_tol=1e-5)
    assert "huggingface.co" not in caplog.text


class _Said(logging.Handler):
    """The warnings the engine logs, into the same list as its loads, in order."""

    def __init__(self, events: list[tuple[str, str]]) -> None:
        super().__init__(logging.WARNING)
        self.events = events

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append(("said", record.getMessage()))


@pytest.mark.parametrize("case", ["not-in-the-cache", "an-interrupted-download", "a-local-folder"])
def test_only_a_real_cache_miss_downloads_and_the_start_line_comes_first(case, tmp_path,
                                                                         monkeypatch):
    """A model not in the cache, or one whose cached copy is missing a file (an interrupted
    download), is downloaded into the cache and loaded from there by its folder, never by id (R24),
    and the start summary's line goes to memory.log first; a model given as a folder loads from it
    and is never looked up."""
    from localharness.memory.resonance import DEFAULT_EMBEDDING_MODEL, ResonanceEngine

    events: list[tuple[str, str]] = []
    snapshot, fetched = tmp_path / "snapshot", tmp_path / "fetched"

    class FakeSentenceTransformer:
        prompts: dict = {}

        def __init__(self, name, **kwargs):
            events.append(("load", name))
            if name == str(snapshot):
                raise OSError("model.safetensors is missing")

        def encode(self, texts, **kwargs):
            return [[0.5] * 4 for _ in texts]

    def lookup(repo, filename, *args, **kwargs):
        assert case != "a-local-folder", "a local folder was looked up in the hub cache"
        return str(snapshot / filename) if case == "an-interrupted-download" else None

    def snapshot_download(repo, *args, **kwargs):
        events.append(("download", repo))
        fetched.mkdir()
        return str(fetched)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer))
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lookup)
    logger = logging.getLogger("localharness.memory.resonance")
    said = _Said(events)
    monkeypatch.setattr(logger, "level", logging.DEBUG)
    logger.addHandler(said)
    model = str(tmp_path) if case == "a-local-folder" else DEFAULT_EMBEDDING_MODEL
    try:
        ResonanceEngine(model).embed_query("x")
    finally:
        logger.removeHandler(said)

    assert events == {
        "not-in-the-cache": [("said", NOTICE), ("download", model), ("load", str(fetched))],
        "an-interrupted-download": [("load", str(snapshot)), ("said", NOTICE), ("download", model),
                                    ("load", str(fetched))],
        "a-local-folder": [("load", model)],
    }[case]
