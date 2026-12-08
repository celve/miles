"""A stand-in for one ``sglang.multimodal_gen`` engine's ``/v1/images/generations`` and multipart ``/v1/images/edits``,
answering from a script of replies."""

import base64
import email.parser
import email.policy
import json
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def png_bytes(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + b"\x7f\x00\x00" * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


@dataclass
class ScriptedReply:
    status: int = 200
    delay_secs: float = 0.0
    size: tuple[int, int] | None = None  # None: the size the request asked for, else 16x16
    body: bytes | None = None


class MockImageEngine:
    """An SGLang Diffusion stand-in answering /health, /v1/images/generations and /v1/images/edits from a script of
    replies; an edit is recorded as its form fields, with each uploaded file as ``(filename, content type, bytes)``."""

    def __init__(self, replies: list[ScriptedReply] | None = None) -> None:
        self.requests: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._replies = list(replies or [])
        self._lock = threading.Lock()
        engine = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self._send(200 if self.path == "/health" else 404, b"{}")

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/v1/images/generations":
                    body = json.loads(raw)
                elif self.path == "/v1/images/edits":
                    body = _parse_form(self.headers.get("Content-Type", ""), raw)
                else:
                    self._send(404, b"{}")
                    return
                status, payload = engine._answer(body)
                self._send(status, payload)

            def _send(self, status: int, payload: bytes) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _answer(self, body: dict) -> tuple[int, bytes]:
        with self._lock:
            self.requests.append(body)
            reply = self._replies.pop(0) if self._replies else ScriptedReply()
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(reply.delay_secs)
            if reply.body is not None:
                return reply.status, reply.body
            if reply.status != 200:
                return reply.status, json.dumps({"detail": f"scripted {reply.status}"}).encode()
            width, height = reply.size or _requested_size(body)
            image = base64.b64encode(png_bytes(width, height)).decode()
            return 200, json.dumps({"id": "x", "data": [{"b64_json": image}]}).encode()
        finally:
            with self._lock:
                self.in_flight -= 1

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _parse_form(content_type: str, raw: bytes) -> dict:
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + raw
    )
    form = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True)
        if part.get_filename() is None:
            form[name] = payload.decode()
        else:
            form[name] = (part.get_filename(), part.get_content_type(), payload)
    return form


def _requested_size(body: dict) -> tuple[int, int]:
    if "size" in body:
        width, height = body["size"].split("x")
        return int(width), int(height)
    return body.get("width", 16), body.get("height", 16)
