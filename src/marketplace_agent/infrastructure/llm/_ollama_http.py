"""Bounded HTTP transport for the local Ollama REST API."""

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException, IncompleteRead
from json import dumps
from time import perf_counter
from urllib.parse import urlsplit

from marketplace_agent.application.interfaces.llm import HttpDiagnostic, JsonObject, ProviderError, ProviderErrorCode

MAX_BODY_BYTES = 2 * 1024 * 1024
_DIAGNOSTIC_ROUTES = {"/api/version", "/api/status", "/api/show", "/api/chat"}


@dataclass(frozen=True, slots=True)
class HttpReply:
    status: int
    body: bytes
    retry_after: str | None = None


class BodyLimitError(ValueError):
    """The complete request or response exceeded the transport byte limit."""


def loopback_address(base_url: str) -> tuple[str, int]:
    if any(ord(char) < 33 or ord(char) == 127 for char in base_url):
        raise ValueError("Expected a loopback HTTP endpoint.")
    url = urlsplit(base_url)
    host = url.hostname
    if (url.scheme != "http" or host not in {"localhost", "127.0.0.1", "::1"}
            or url.username is not None or url.password is not None or url.path not in {"", "/"}
            or url.query or url.fragment or url.port == 0):
        raise ValueError("Expected a loopback HTTP endpoint.")
    return ("127.0.0.1" if host == "localhost" else host), url.port or 11434


def remaining(deadline: float, clock: Callable[[], float]) -> float:
    seconds = deadline - clock()
    if seconds <= 0:
        raise TimeoutError("Ollama request deadline reached.")
    return seconds


def http_diagnostic(
    path: str, stage: str, elapsed_seconds: float, error: Exception | None = None,
) -> HttpDiagnostic:
    errno = getattr(error, "errno", None)
    winerror = getattr(error, "winerror", None)
    return HttpDiagnostic(
        path if path in _DIAGNOSTIC_ROUTES else None, stage, round(elapsed_seconds * 1000, 3),
        type(error).__name__ if error is not None else None,
        errno if type(errno) is int else None, winerror if type(winerror) is int else None,
    )


def http_failure(error: Exception, diagnostic: HttpDiagnostic, status: int | None) -> ProviderError:
    if isinstance(error, TimeoutError):
        code, category = ProviderErrorCode.TIMEOUT, "request_timeout"
    elif isinstance(error, ConnectionRefusedError):
        code, category = ProviderErrorCode.UNAVAILABLE, "server_unavailable"
    elif isinstance(error, OSError):
        code, category = ProviderErrorCode.UNAVAILABLE, "transport_error"
    elif isinstance(error, BodyLimitError):
        code, category = ProviderErrorCode.INVALID_RESPONSE, "http_body_limit"
    else:
        code, category = ProviderErrorCode.INVALID_RESPONSE, "invalid_http_response"
    return ProviderError(code, category=category, http_status=status, http=diagnostic)


class LocalHttp:
    def __init__(
        self, address: tuple[str, int], clock: Callable[[], float] = perf_counter,
    ) -> None:
        self._host, self._port = address
        self._clock = clock

    def __call__(
        self, method: str, path: str, payload: JsonObject | None, deadline: float,
    ) -> HttpReply:
        started = self._clock()
        stage = "encode_request"
        status = None
        try:
            body = dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") if (
                payload is not None
            ) else None
            if body is not None and len(body) > MAX_BODY_BYTES:
                raise BodyLimitError("Ollama request body is too large.")
            headers = {"Accept": "application/json", "Connection": "close"}
            if body is not None:
                headers["Content-Type"] = "application/json"

            stage = "connect"
            with closing(HTTPConnection(self._host, self._port, timeout=remaining(deadline, self._clock))) as connection:
                connection.connect()
                available = remaining(deadline, self._clock)
                sock = connection.sock
                assert sock is not None
                stage = "send_request"
                sock.settimeout(available)
                connection.request(method, path, body=body, headers=headers)
                available = remaining(deadline, self._clock)
                stage = "read_headers"
                sock.settimeout(available)
                with closing(connection.getresponse()) as response:
                    status = response.status
                    remaining(deadline, self._clock)
                    stage = "read_body"
                    content = bytearray()
                    # With Connection: close the response may own the socket. The final
                    # read can close it even when read1() returns a nonempty chunk.
                    while not response.isclosed():
                        sock.settimeout(remaining(deadline, self._clock))
                        chunk = response.read1(min(65536, MAX_BODY_BYTES + 1 - len(content)))
                        remaining(deadline, self._clock)
                        if not chunk:
                            break
                        content.extend(chunk)
                        if len(content) > MAX_BODY_BYTES:
                            raise BodyLimitError("Ollama response body is too large.")
                    if response.length:
                        raise IncompleteRead(b"", response.length)
                    return HttpReply(status, bytes(content), response.getheader("Retry-After"))
        except (OSError, ValueError, HTTPException) as error:
            failure = http_failure(error, http_diagnostic(path, stage, self._clock() - started, error), status)
        raise failure
