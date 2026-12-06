import io
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

# (method, path with query, headers, body) -> (status, content type, body)
Handler = Callable[[str, str, dict, bytes], tuple[int, str, bytes]]


def png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 100, 50)).save(buffer, format="PNG")
    return buffer.getvalue()


def json_reply(payload, status: int = 200) -> tuple[int, str, bytes]:
    return status, "application/json", json.dumps(payload).encode()


class FakeHttp:
    """An in-process HTTP server answering every GET and POST with ``handler``; it records each request."""

    def __init__(self, handler: Handler) -> None:
        self.requests: list[tuple[str, str, bytes]] = []
        fake = self

        class _Handler(BaseHTTPRequestHandler):
            def _serve(self, method: str) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.requests.append((method, self.path, body))
                status, content_type, payload = handler(method, self.path, dict(self.headers), body)
                try:
                    self.send_response(status)
                    if status in (301, 302):
                        self.send_header("Location", payload.decode())
                        payload = b""
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:
                self._serve("GET")

            def do_POST(self) -> None:
                self._serve("POST")

            def log_message(self, *args) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.host, self.port = self._server.server_address
        self.url = f"http://{self.host}:{self.port}"
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def http_factory():
    servers: list[FakeHttp] = []

    def make(handler: Handler) -> FakeHttp:
        servers.append(FakeHttp(handler))
        return servers[-1]

    yield make
    for server in servers:
        server.close()
