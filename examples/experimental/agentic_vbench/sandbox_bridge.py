"""Carry HTTP calls out of a sandbox with no network: requests leave on stdout, replies arrive on stdin.

Runs inside the sandbox. ``session_bridge.SessionBridge`` on the host reads the requests and writes the replies.
Request bodies need a Content-Length. Each one repeats the conversation, images included, over a slow stream, so a
request leaves out the start it shares with the last one, and the host puts it back.
"""

import base64
import hashlib
import itertools
import json
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_ids = itertools.count()
_pending: dict[int, queue.Queue] = {}
_stdout_lock = threading.Lock()
_last_body_by_path: dict[str, bytes] = {}


def _shared_start(a: bytes, b: bytes) -> int:
    low, high = 0, min(len(a), len(b))
    while low < high:
        middle = (low + high + 1) // 2
        if a[low:middle] == b[low:middle]:
            low = middle
        else:
            high = middle - 1
    return low


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _relay(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        call_id = next(_ids)
        reply = _pending[call_id] = queue.Queue(1)
        call = {"id": call_id, "method": self.command, "path": self.path, "sha256": hashlib.sha256(body).hexdigest()}
        key = self.path.split("?", 1)[0]
        with _stdout_lock:
            # Separate prefix state per route keeps tool calls from resetting the Messages prefix.
            prev = _last_body_by_path.get(key, b"")
            call["keep"] = _shared_start(prev, body)
            call["body"] = base64.b64encode(body[call["keep"] :]).decode()
            print(json.dumps(call), flush=True)
            if body:
                _last_body_by_path[key] = body
        message = reply.get()
        data = base64.b64decode(message["body"])
        self.send_response(message["status"])
        self.send_header("content-type", message["content_type"])
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    do_GET = do_HEAD = do_POST = _relay


def _deliver_replies():
    for line in sys.stdin:
        message = json.loads(line)
        _pending.pop(message["id"]).put(message)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), _Handler)
    threading.Thread(target=_deliver_replies, daemon=True).start()
    print("ready", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
