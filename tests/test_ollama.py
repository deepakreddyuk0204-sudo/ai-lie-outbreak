"""The Ollama backend against a local HTTP stub. No real server or model is used."""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from outbreak.backends import URL_ENV, BackendError, CallFailed, OllamaBackend
from outbreak.sim import Config
from conftest import messages

OPTIONS = {**Config().options(), "seed": 7}
MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


class Stub:
    def __init__(self):
        self.mode, self.requests = "ok", []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, code, body):
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.reply(200, json.dumps({"models": [{"name": "qwen3:8b", "digest": "abc123"}]}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append((self.path, body))
                mode = stub.mode
                if mode == "timeout":
                    time.sleep(0.5)
                    return
                if mode == "500":
                    return self.reply(500, b"out of memory")
                if mode == "404":
                    return self.reply(404, b'{"error":"model not found"}')
                if mode == "badjson":
                    return self.reply(200, b"{not json")
                if mode == "nocontent":
                    return self.reply(200, b'{"done": true}')
                if mode == "one_bad" and body["messages"][0]["content"].startswith("You are Ash,"):
                    return self.reply(500, b"boom")
                self.reply(200, json.dumps({"message": {"content": "A reply."}, "prompt_eval_count": 11,
                                            "eval_count": 3}).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.server.shutdown()
    s.server.server_close()


def test_request_and_reply(stub):
    backend = OllamaBackend("qwen3:8b", stub.url)
    reply = backend.generate(MESSAGES, OPTIONS)
    assert (backend.digest, reply.text, reply.prompt_tokens, reply.output_tokens) == ("abc123", "A reply.", 11, 3)
    path, body = stub.requests[0]
    assert path == "/api/chat" and body["think"] is False and body["stream"] is False
    assert body["model"] == "qwen3:8b" and body["messages"] == MESSAGES
    assert body["options"] == {"temperature": 0.7, "top_p": 0.9, "num_ctx": 2048, "num_predict": 120, "seed": 7}


def test_url_override_and_forbidden_port(stub, monkeypatch):
    monkeypatch.setenv(URL_ENV, stub.url)
    assert OllamaBackend("qwen3:8b").url == stub.url
    with pytest.raises(BackendError, match="another project"):
        OllamaBackend("qwen3:8b", "http://localhost:11435")


def test_missing_model_and_server(stub):
    with pytest.raises(BackendError, match="ollama pull ministral-3:3b"):
        OllamaBackend("ministral-3:3b", stub.url)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(BackendError, match="cannot reach Ollama"):
        OllamaBackend("qwen3:8b", f"http://127.0.0.1:{port}", timeout=2)


@pytest.mark.parametrize("mode,match", [("500", "HTTP 500"), ("badjson", "bad JSON"),
                                        ("nocontent", "no message content"), ("timeout", "timed out")])
def test_call_failures(stub, mode, match):
    backend = OllamaBackend("qwen3:8b", stub.url, timeout=0.2)
    stub.mode = mode
    with pytest.raises(CallFailed, match=match):
        backend.generate(MESSAGES, OPTIONS)


def test_fatal_http_error(stub):
    backend = OllamaBackend("qwen3:8b", stub.url)
    stub.mode = "404"
    with pytest.raises(BackendError, match="404"):
        backend.generate(MESSAGES, OPTIONS)


def test_one_failing_agent_is_retried_then_silent_and_not_cached(stub, sim, tmp_path):
    backend = OllamaBackend("qwen3:8b", stub.url)
    stub.mode = "one_bad"
    log = sim(backend=backend, config=Config(rounds=2, parallel=5))
    ash = messages(log, name="Ash")
    assert [m["text"] for m in ash] == ["(no update)"] * 2 and all(m["retried"] for m in ash)
    assert messages(log, name="Elm")[0]["text"] == "A reply."
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 8
    assert log[0]["run_id"].startswith("qwen3-8b_c0_") and log[0]["model_digest"] == "abc123"


@pytest.mark.parametrize("mode", ["500", "badjson", "timeout"])
def test_run_stops_when_every_call_fails(stub, sim, tmp_path, mode):
    backend = OllamaBackend("qwen3:8b", stub.url, timeout=0.2)
    stub.mode = mode
    with pytest.raises(BackendError, match="every call of round 1 failed"):
        sim(backend=backend)
    assert not list((tmp_path / "runs").glob("*.jsonl"))


def test_length_cut_off_is_reported(monkeypatch):
    b = OllamaBackend.__new__(OllamaBackend)
    b.model = "m"
    monkeypatch.setattr(b, "_request", lambda path, body=None: {"message": {"content": "cut"}, "done_reason": "length"})
    assert b.generate([{"role": "user", "content": "x"}], {"think": False}).done_reason == "length"
