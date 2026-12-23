"""Carry HTTP calls out of a sandbox with no network: requests leave on stdout, replies arrive on stdin.

Runs inside the sandbox. ``session_bridge.SessionBridge`` on the host reads the requests and writes the replies.
Request bodies need a Content-Length.
"""

import base64
import itertools
import json
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_ids = itertools.count()
_pending: dict[int, queue.Queue] = {}
_stdout_lock = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _relay(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        call_id = next(_ids)
        reply = _pending[call_id] = queue.Queue(1)
        call = {"id": call_id, "method": self.command, "path": self.path, "body": base64.b64encode(body).decode()}
        with _stdout_lock:
            print(json.dumps(call), flush=True)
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
