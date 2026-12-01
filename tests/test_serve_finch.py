"""Tests for scripts/serve_finch.py: measured usage counts, API-key check, host safety.

Uses a tiny untrained bigram model instead of the Finch checkpoint, so no weights are
needed and nothing about the real model is touched.
"""

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import pytest
import torch

from jackdaw.models.bigram import BigramLanguageModel

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("serve_finch", ROOT / "scripts" / "serve_finch.py")
serve_finch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve_finch)


class CountingBigram(BigramLanguageModel):
    """Counts forward passes: one per sampled token."""

    def __init__(self, vocab_size: int):
        super().__init__(vocab_size, generator=torch.Generator().manual_seed(0))
        self.calls = 0

    def forward(self, idx, targets=None):
        self.calls += 1
        return super().forward(idx, targets)


@pytest.fixture
def finch(tokenizer):
    instance = serve_finch.Finch.__new__(serve_finch.Finch)
    instance.model = CountingBigram(tokenizer.vocab_size)
    instance.tokenizer = tokenizer
    instance.parameters = sum(p.numel() for p in instance.model.parameters())
    instance.step = 0
    instance.lock = Lock()
    return instance


def run(finch, prompt, max_new_tokens=30, seed=7):
    events = list(finch.stream(prompt, max_new_tokens, temperature=1.0, top_k=None, seed=seed))
    deltas = [d for d, f in events if f is None]
    finish = events[-1][1]
    return "".join(deltas), finish


def test_finish_reports_measured_token_counts(finch, tokenizer):
    prompt = "It is a truth universally acknowledged"
    finch.model.calls = 0
    _, finish = run(finch, prompt)
    assert finish["reason"] in ("stop", "length")
    assert finish["usage"]["input_tokens"] == len(tokenizer.encode(prompt))
    assert finish["usage"]["output_tokens"] == finch.model.calls
    if finish["reason"] == "length":
        assert finish["usage"]["output_tokens"] == 30


def test_usage_does_not_change_the_generated_text(finch):
    first, _ = run(finch, "However little known", seed=11)
    second, _ = run(finch, "However little known", seed=11)
    assert first == second


@pytest.mark.parametrize(
    "host, expected",
    [("127.0.0.1", True), ("::1", True), ("localhost", True), ("0.0.0.0", False), ("192.168.1.5", False)],
)
def test_is_loopback_host(host, expected):
    assert serve_finch.is_loopback_host(host) is expected


@pytest.fixture
def server_factory(finch):
    servers = []

    def start(api_key=None):
        server = ThreadingHTTPServer(("127.0.0.1", 0), serve_finch.make_handler(finch, api_key))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def request(url, *, key=None, body=None):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def test_api_key_is_required_when_configured(server_factory):
    base = server_factory(api_key="s3cret-key")
    assert request(f"{base}/health")[0] == 401
    assert request(f"{base}/health", key="wrong")[0] == 401
    assert request(f"{base}/generate", body={"prompt": "It"})[0] == 401
    status, text = request(f"{base}/health", key="s3cret-key")
    assert status == 200 and json.loads(text)["model"] == "finch-1.0"


def test_without_a_key_the_loopback_server_stays_open(server_factory):
    base = server_factory()
    assert request(f"{base}/health")[0] == 200


def test_inference_runs_on_one_long_lived_thread(server_factory, finch):
    """Every request's model calls run on the same dedicated thread, not the request's own thread
    (per-request PyTorch threads leaked an OpenMP team each: Phase F finding C2)."""
    seen = set()
    forward = finch.model.forward

    def recording_forward(idx, targets=None):
        seen.add(threading.get_ident())
        return forward(idx, targets)

    finch.model.forward = recording_forward
    base = server_factory()
    for seed in (1, 2, 3):
        status, _ = request(f"{base}/generate", body={"prompt": "It is", "max_new_tokens": 8, "seed": seed})
        assert status == 200
    assert len(seen) == 1
    (ident,) = seen
    assert ident not in {threading.get_ident(), threading.main_thread().ident}


def test_generate_stream_ends_with_usage(server_factory):
    base = server_factory(api_key="k")
    status, text = request(f"{base}/generate", key="k", body={"prompt": "It is", "max_new_tokens": 12, "seed": 3})
    assert status == 200
    events = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert all(e["type"] == "text-delta" for e in events[:-1])
    assert events[-1]["type"] == "finish"
    assert set(events[-1]["usage"]) == {"input_tokens", "output_tokens"}
    assert 1 <= events[-1]["usage"]["output_tokens"] <= 12
