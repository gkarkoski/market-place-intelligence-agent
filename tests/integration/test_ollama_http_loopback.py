"""Opt-in real HTTP tests using only an ephemeral local fixture."""

import os
import socket
import socketserver
from dataclasses import asdict
from json import dumps, loads
from threading import Event, Thread
from time import perf_counter

import pytest

from marketplace_agent.application.interfaces.llm import ProviderError, ProviderStage
from marketplace_agent.infrastructure.llm import _ollama_http
from marketplace_agent.infrastructure.llm._ollama_http import HttpReply, LocalHttp
from marketplace_agent.infrastructure.llm.ollama import OllamaProvider

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LOOPBACK_HTTP_TESTS") != "1", reason="Requires an opt-in ephemeral loopback socket.",
)
_connect = socket.socket.connect
_getaddrinfo = socket.getaddrinfo


def _response(body, *, length=None, chunked=False, close=True):
    headers = [b"HTTP/1.1 200 OK"]
    if length is not None:
        headers.append(f"Content-Length: {length}".encode())
    if chunked:
        headers.append(b"Transfer-Encoding: chunked")
    if close:
        headers.append(b"Connection: close")
    return b"\r\n".join([*headers, b"", body])


def _chunks(body):
    chunks = (body[offset:offset + 32768] for offset in range(0, len(body), 32768))
    return b"".join(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n" for chunk in chunks) + b"0\r\n\r\n"


@pytest.fixture
def loopback_server(monkeypatch):
    server = worker = None
    release = Event()
    requests = []

    def start(routes, *, stall=False):
        nonlocal server, worker

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.request.settimeout(2)
                method, path, _ = self.rfile.readline().decode("ascii").split()
                headers = {}
                while line := self.rfile.readline().strip():
                    name, value = line.split(b":", 1)
                    headers[name.lower()] = value.strip()
                payload = self.rfile.read(int(headers.get(b"content-length", b"0")))
                requests.append((method, path, loads(payload) if payload else None))
                self.wfile.write(routes[(method, path)])
                if stall:
                    release.wait(2)

        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        address = server.server_address

        def allow_connect(sock, target):
            assert target == address, "Only this test's loopback fixture is allowed."
            return _connect(sock, target)

        def allow_address(host, port, family=0, type=0, proto=0, flags=0):
            assert (host, port) == address, "Only this test's loopback fixture is allowed."
            return _getaddrinfo(host, port, family, type, proto, flags | socket.AI_NUMERICHOST)

        monkeypatch.setattr(socket.socket, "connect", allow_connect)
        monkeypatch.setattr(socket, "getaddrinfo", allow_address)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        return address, requests

    yield start
    release.set()
    if server is not None:
        server.shutdown()
        server.server_close()
        worker.join(2)


@pytest.mark.parametrize("wire", [
    _response(b"{}", length=2),
    _response(b"{}", length=2, close=False),
    _response(b"{}"),
    _response(_chunks(b"{}"), chunked=True),
    _response(b"", length=0),
])
def test_standard_library_reads_complete_http_responses(loopback_server, wire):
    address, _ = loopback_server({("GET", "/api/version"): wire})
    result = LocalHttp(address)("GET", "/api/version", None, perf_counter() + 2)
    assert result == HttpReply(200, b"{}" if b"{}" in wire else b"")


@pytest.mark.parametrize("wire", [
    _response(b"private partial body", length=40),
    _response(b"20\r\nprivate partial body", chunked=True),
    _response(b"14\r\nprivate partial body\r\n", chunked=True),
])
def test_premature_close_reports_received_status(loopback_server, wire):
    address, _ = loopback_server({("GET", "/api/version"): wire})
    with pytest.raises(ProviderError, match="invalid_response") as failure:
        LocalHttp(address)("GET", "/api/version", None, perf_counter() + 2)
    diagnostic = failure.value.diagnostic(ProviderStage.METADATA_LOOKUP)
    assert diagnostic.http_status == 200 and diagnostic.http.transport_stage == "read_body"
    assert diagnostic.http.exception_type == "IncompleteRead"
    assert "private" not in dumps(asdict(diagnostic))


def test_body_timeout_retains_received_http_status(loopback_server):
    address, _ = loopback_server({("GET", "/api/version"): _response(b"", length=2)}, stall=True)
    with pytest.raises(ProviderError, match="^timeout$") as failure:
        LocalHttp(address)("GET", "/api/version", None, perf_counter() + 0.5)
    diagnostic = failure.value.diagnostic(ProviderStage.METADATA_LOOKUP)
    assert diagnostic.http_status == 200 and diagnostic.http.transport_stage == "read_body"
    assert diagnostic.http.exception_type == "TimeoutError"


def test_chunked_body_limit_remains_enforced(loopback_server, monkeypatch):
    monkeypatch.setattr(_ollama_http, "MAX_BODY_BYTES", 32)
    address, _ = loopback_server({("GET", "/api/version"): _response(_chunks(b"x" * 64), chunked=True)})
    with pytest.raises(ProviderError, match="invalid_response") as failure:
        LocalHttp(address)("GET", "/api/version", None, perf_counter() + 2)
    diagnostic = failure.value.diagnostic(ProviderStage.METADATA_LOOKUP)
    assert diagnostic.http_status == 200 and diagnostic.category == "http_body_limit"


def test_real_http_preflight_with_large_chunked_model_metadata(loopback_server):
    version = b'{"version":"0.40.21"}'
    status = b'{"cloud":{"disabled":true}}'
    model = dumps({"capabilities": ["completion", "tools"], "description": "fixture" * 24000}).encode()
    address, requests = loopback_server({
        ("GET", "/api/version"): _response(version, length=len(version)),
        ("GET", "/api/status"): _response(status, length=len(status)),
        ("POST", "/api/show"): _response(_chunks(model), chunked=True),
    })
    provider = OllamaProvider("qwen2.5:7b", base_url=f"http://127.0.0.1:{address[1]}")
    try:
        assert provider.verify_model(2).outcome == "supported"
    finally:
        provider.close()
    assert requests == [
        ("GET", "/api/version", None), ("GET", "/api/status", None),
        ("POST", "/api/show", {"model": "qwen2.5:7b", "options": {"num_ctx": 8192}}),
    ]
