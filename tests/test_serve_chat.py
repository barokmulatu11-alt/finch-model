"""/chat and honest /health in scripts/serve_finch.py, with a tiny untrained chat-capable model.

Untrained weights produce random tokens; these tests check the protocol (serialisation,
stopping, truncation reporting, validation, model identity), not reply quality.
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

from jackdaw.chat.format import CHAT_SPECIAL_TOKENS, ChatFormat
from jackdaw.models import build_model
from jackdaw.tokenizer import BPETokenizer
from jackdaw.utils.seed import make_generator

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("serve_finch_chat", ROOT / "scripts" / "serve_finch.py")
serve_finch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve_finch)

TEXT = "Hello! How can I help you today? My name is Finch. What is 2 + 2? 2 + 2 = 4. " * 20


class EndAfter(torch.nn.Module):
    """Wraps a model; forces <|end|> after n generated tokens to test stopping."""

    def __init__(self, inner, end_id, n):
        super().__init__()
        self.inner, self.end_id, self.n, self.calls = inner, end_id, n, 0
        self.context_length = inner.context_length

    def forward(self, idx, targets=None):
        logits, loss = self.inner(idx, targets)
        self.calls += 1
        if self.calls > self.n:
            logits = logits.clone()
            logits[:, -1, :] = -1e9
            logits[:, -1, self.end_id] = 0.0
        return logits, loss


@pytest.fixture
def chat_finch():
    tok = BPETokenizer.train(TEXT, vocab_size=300, special_tokens=CHAT_SPECIAL_TOKENS)
    f = serve_finch.Finch.__new__(serve_finch.Finch)
    f.tokenizer = tok
    f.model = build_model({"type": "transformer", "d_model": 16, "n_heads": 2, "n_layers": 1, "context_length": 64},
                          tok.vocab_size, make_generator(0)).eval()
    f.parameters = sum(p.numel() for p in f.model.parameters())
    f.step, f.model_id, f.lock = 0, "finch-2.0", Lock()
    f.chat_format = ChatFormat(tok)
    return f


def collect(events):
    events = list(events)
    return "".join(d for d, f in events if f is None), events[-1][1]


MSGS = [{"role": "user", "content": "Hello!"}]


def test_chat_stops_at_end_token(chat_finch):
    chat_finch.model = EndAfter(chat_finch.model, chat_finch.chat_format.end_id, 3)
    text, finish = collect(chat_finch.stream_chat(MSGS, 30, 0.8, 40, seed=1))
    assert finish["reason"] == "stop" and finish["usage"]["output_tokens"] == 4  # 3 tokens + <|end|>
    assert "<|end|>" not in text


def test_chat_length_limit_and_usage(chat_finch):
    text, finish = collect(chat_finch.stream_chat(MSGS, 5, 0.8, 40, seed=1))
    assert finish["usage"]["output_tokens"] <= 5
    assert finish["usage"]["input_tokens"] == len(chat_finch.chat_format.build_prompt(MSGS, 59).ids)
    assert finish["truncated_turns"] == 0 and finish["truncated_latest"] is False


def test_chat_is_reproducible_with_seed(chat_finch):
    assert collect(chat_finch.stream_chat(MSGS, 12, 0.8, 40, seed=5)) == collect(chat_finch.stream_chat(MSGS, 12, 0.8, 40, seed=5))


def test_long_history_reports_dropped_turns(chat_finch):
    msgs = []
    for i in range(10):
        msgs += [{"role": "user", "content": f"What is {i} + {i}? " * 3}, {"role": "assistant", "content": f"{2 * i}. " * 3}]
    msgs.append({"role": "user", "content": "Hello!"})
    _, finish = collect(chat_finch.stream_chat(msgs, 20, 0.8, 40, seed=1))
    assert finish["truncated_turns"] > 0 and finish["usage"]["input_tokens"] <= 64 - 20


@pytest.fixture
def server(chat_finch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve_finch.make_handler(chat_finch, None))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_health_reports_real_identity_and_chat(server):
    status, text = call(f"{server}/health")
    body = json.loads(text)
    assert status == 200 and body["model"] == "finch-2.0" and body["chat"] is True and body["context_length"] == 64


def test_chat_endpoint_streams_and_finishes(server):
    status, text = call(f"{server}/chat", {"messages": [{"role": "system", "content": "You are Finch."}] + MSGS,
                                           "max_new_tokens": 8, "seed": 2})
    events = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert status == 200 and events[-1]["type"] == "finish"
    assert {"truncated_turns", "truncated_latest", "usage"} <= set(events[-1])


@pytest.mark.parametrize("body", [
    {"messages": []},
    {"messages": "hello"},
    {"messages": [{"role": "assistant", "content": "hi"}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]},
    {"messages": [{"role": "robot", "content": "x"}]},
    {"messages": [{"role": "user", "content": "   "}]},
    {"messages": MSGS, "top_p": 0},
])
def test_chat_rejects_malformed_requests(server, body):
    assert call(f"{server}/chat", body)[0] == 400


def test_continuation_model_refuses_chat_honestly(tokenizer):
    f = serve_finch.Finch.__new__(serve_finch.Finch)
    f.tokenizer, f.lock, f.step = tokenizer, Lock(), 0
    f.model = build_model({"type": "bigram"}, tokenizer.vocab_size)
    f.parameters = 1
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve_finch.make_handler(f, None))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        assert call(f"{base}/chat", {"messages": MSGS})[0] == 409
        assert json.loads(call(f"{base}/health")[1])["chat"] is False
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("cfg, expected", [
    ({"model_id": "finch-2.0", "experiment_name": "finch_2_0_chat"}, "finch-2.0"),
    ({"experiment_name": "transformer_bpe1024"}, "finch-1.0"),
    ({"experiment_name": "finch_5m_v2"}, "jackdaw-finch_5m_v2"),
])
def test_model_id_comes_from_the_checkpoint(cfg, expected):
    assert serve_finch.model_id_of({"config": cfg}) == expected
