"""No model downloads or CUDA. Set HERMIT_UPSTREAM to exercise the real TS ports."""

import importlib.util
import json
import os
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


@pytest.fixture
def ab(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "evals"))
    spec = importlib.util.spec_from_file_location("official_ab", root / "evals/official_ab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preflight_fails_closed(ab, tmp_path):
    with pytest.raises(ValueError, match="expected Hermit"):
        ab.check_sources(ab.ROOT)
    with pytest.raises(ValueError, match="expected exactly"):
        ab.replay(tmp_path)


def test_server_teardown_even_on_exception(ab, tmp_path, monkeypatch):
    events = []

    class FakeServer:
        def __init__(self, args, **kwargs):
            kwargs["stdout"].write("CUDA0: offloaded 25/25 layers\n")
            kwargs["stdout"].flush()

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout):
            events.append("wait")

    monkeypatch.setattr(ab.subprocess, "Popen", FakeServer)
    monkeypatch.setattr(ab.bench, "wait_for_server", lambda *a, **k: None)
    monkeypatch.setattr(ab.bench, "complete_raw", lambda *a, **k: events.append("warmup"))
    with pytest.raises(RuntimeError, match="abort"):
        with ab.server("fake", "test", {}, tmp_path / "srv.log"):
            raise RuntimeError("abort")
    assert events == ["warmup"] * 5 + ["terminate", "wait"]


@pytest.mark.skipif(not os.getenv("HERMIT_UPSTREAM"), reason="requires pinned Hermit and Node 24")
def test_upstream_integration(ab, tmp_path, monkeypatch):
    """Real TS router, pick/fill, skill normalization, scorer; fake only HTTP inference."""
    events, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            message = {"content": "Hello."}
            if any(t["function"]["name"] == "remind" for t in body.get("tools", [])):
                message = {"tool_calls": [{"function": {"name": "remind", "arguments": '{"text":"call"}'}}]}
            response = json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    @contextmanager
    def fake_server(binary, model, env, log_path):
        events.append(("start", model))
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{http.server_port}", 0.0
            finally:
                http.shutdown()
                thread.join()
                events.append(("stop", model))

    monkeypatch.setattr(ab, "server", fake_server)
    monkeypatch.setattr(ab, "preflight", lambda *a: {})
    monkeypatch.setattr(sys, "argv", ["official_ab.py", "--run", "--upstream", os.environ["HERMIT_UPSTREAM"],
                                     "--official", "base.gguf", "--lora", "lora.gguf", "--out", str(tmp_path)])
    ab.main()
    assert events == [(event, Path(model)) for model in ("base.gguf", "lora.gguf") for event in ("start", "stop")]
    path, = tmp_path.glob("*.zip")
    directory = Path(str(path)[:-4])
    summary, _ = ab.replay(directory)
    for name in ab.ARMS:
        assert summary[name]["total"]["total"] == 140
        assert "es-remind-1" in summary[name]["total"]["normalization_rescues"]
    assert summary["lora"]["total"]["calls"] == 140
    assert all(r["seed"] == 7 for r in requests)
    assert all(not r["chat_template_kwargs"]["enable_thinking"] for r in requests[-140:])
    with ab.zipfile.ZipFile(path) as archive:
        assert set(archive.namelist()) == {"manifest.json", "summary.json", "comparison.md", "official.jsonl", "lora.jsonl"}
        assert json.loads(archive.read("summary.json")) == summary
    with (directory / "lora.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="trace hash"):
        ab.replay(directory)
