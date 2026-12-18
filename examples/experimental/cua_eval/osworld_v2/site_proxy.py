#!/usr/bin/env python3
"""Serve the website fleet's sites on port 80 wherever this runs, by name.

Two copies run: one on rank 0, where `/etc/hosts` points every `<site>.osw2.test` at 127.0.0.1 so the harness's
setup and evaluation reach the sites; and one inside each desktop sandbox, where the guest's `/etc/hosts` points
the same names at 20.20.20.1, QEMU's slirp gateway, which is this sandbox's loopback seen from the VM.

Both forward to the fleet sandbox through the AgentENV gateway, which routes on `E2b-Sandbox-Id` and
`E2b-Sandbox-Port` and needs the original host in `X-Forwarded-Host`, since it overwrites `Host` itself.

    LIN4053_FLEET_SANDBOX=<id> LIN4053_GATEWAY_IP=<ip> LIN4053_TRAFFIC_TOKEN=<token> \
        python3 site_proxy.py [--port 80]

The gateway answers 401 without the fleet sandbox's traffic token, which `provider.py` reads live from the
sandbox rather than storing anywhere.

Ported from LIN-2392's `scripts/osw2/site_proxy.py`.
"""

from __future__ import annotations

import argparse
import http.client
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The gateway rewrites a bare "/" to "/proxy/" and loses the original; the fleet's nginx front rewrites this back.
ROOT_MARKER = "/__osw2_root__"
FLEET_PORT = "8081"
TOKEN_HEADER = "e2b-traffic-access-token"
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
              "transfer-encoding", "upgrade", "host"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    sandbox_id = ""
    gateway = ""
    token = ""

    def _forward(self) -> None:
        host = self.headers.get("Host", "")
        path = ROOT_MARKER if self.path == "/" else self.path
        body = None
        if (length := self.headers.get("Content-Length")) is not None:
            body = self.rfile.read(int(length))
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
        headers.update({
            "E2b-Sandbox-Id": self.sandbox_id,
            "E2b-Sandbox-Port": FLEET_PORT,
            # The gateway overwrites Host and X-Forwarded-Host with its own; it leaves this one alone.
            "X-Osw2-Host": host,
        })
        if self.token:
            headers[TOKEN_HEADER] = self.token
        conn = http.client.HTTPConnection(self.gateway, timeout=600)
        try:
            conn.request(self.command, path, body=body, headers=headers)
            resp = conn.getresponse()
            payload = resp.read()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_BY_HOP and k.lower() != "content-length":
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except Exception as exc:  # noqa: BLE001  the caller should see a failed request, not a hung one
            self.send_response(502)
            message = f"site_proxy: {exc}".encode()
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)
        finally:
            conn.close()

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _forward

    def log_message(self, *args):
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=80)
    parser.add_argument("--bind", default="0.0.0.0")
    args = parser.parse_args()
    Handler.sandbox_id = os.environ["LIN4053_FLEET_SANDBOX"]
    Handler.gateway = os.environ["LIN4053_GATEWAY_IP"]
    Handler.token = os.environ.get("LIN4053_TRAFFIC_TOKEN", "")
    print(f"site_proxy on {args.bind}:{args.port} -> {Handler.sandbox_id}:{FLEET_PORT}", flush=True)
    ThreadingHTTPServer((args.bind, args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
