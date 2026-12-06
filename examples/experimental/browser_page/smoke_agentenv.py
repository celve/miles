"""C1 smoke: a browser-page sandbox on AgentENV does what the recipes need, with its latencies.

Builds the template if its alias is missing, then for each of ``--creates`` sandboxes measures a
cold create (the create call, then the wait for a healthy server), and in the first one checks a 360x800 CSS-pixel page at
DPR 3 screenshots at 1080x2400, renders the CJK fixture with no missing glyph (and flags a
character no font covers), reads page state, and restores it on reset. Prints one JSON report.

    python smoke_agentenv.py [--creates 3] [--samples 10]

Takes the endpoint variables ``template/build_template.py`` documents, and needs the tailnet.
"""

import argparse
import getpass
import json
import statistics
import struct
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent / "template"))
import build_template  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SANDBOX_FIXTURES = "/var/www/html/fixtures"
MOBILE = {"viewport": {"width": 360, "height": 800}, "device_scale_factor": 3, "is_mobile": True, "has_touch": True}
UNCOVERED = "\U00010D40"  # Garay (Unicode 16): no font in the image covers it
# resident memory of the processes this sandbox runs for a page: server, Chromium, nginx
_RSS_CMD = "ps -eo rss=,comm= | awk '{s += $1} END {print s}'; grep -E 'MemTotal|MemAvailable' /proc/meminfo"


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    return struct.unpack(">II", data[16:24])


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - start) * 1000


def _summary(samples: list[float]) -> dict:
    return {"median_ms": round(statistics.median(samples), 1), "max_ms": round(max(samples), 1), "n": len(samples)}


class _Client:
    def __init__(self, base_url: str, traffic_token: str | None):
        # AgentENV's gateway refuses a request to a sandbox port without that sandbox's traffic token
        headers = {"e2b-traffic-access-token": traffic_token} if traffic_token else {}
        self.http = httpx.Client(base_url=base_url, headers=headers, timeout=60)

    def post(self, path: str, body: dict) -> dict:
        response = self.http.post(path, json=body)
        assert response.status_code == 200, f"{path}: {response.status_code} {response.text}"
        return response.json()

    def evaluate(self, expression: str, arg=None):
        return self.post("/evaluate", {"expression": expression, "arg": arg})["result"]

    def screenshot(self) -> bytes:
        response = self.http.get("/screenshot")
        assert response.status_code == 200, response.text
        return response.content


def _create(alias: str, scheme: str):
    """A sandbox, its client, and the milliseconds the create call and then a first healthy answer took."""
    from e2b import Sandbox

    sandbox, create_ms = _timed(
        lambda: Sandbox.create(
            template=alias,
            timeout=600,
            metadata={"browser-page-smoke": getpass.getuser()},
            **build_template.api_opts(),
        )
    )
    client = _Client(f"{scheme}://{sandbox.get_host(build_template.PORT)}", sandbox.traffic_access_token)
    start = time.perf_counter()
    while True:
        try:
            status = client.http.get("/health").status_code
        except httpx.HTTPError as e:
            status = repr(e)
        if status == 200:
            return sandbox, client, {"create_ms": round(create_ms), "healthy_ms": _ms_since(start)}
        if time.perf_counter() - start > 120:
            sandbox.kill(**build_template.api_opts())
            raise TimeoutError(f"{sandbox.sandbox_id}: /health answered {status} for 120 s")
        time.sleep(0.05)


def _ms_since(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _checks(sandbox, client: _Client, samples: int) -> dict:
    for path in FIXTURES.glob("*.html"):
        sandbox.files.write(f"{SANDBOX_FIXTURES}/{path.name}", path.read_text())
    cjk = {"url": "http://127.0.0.1/fixtures/cjk.html", "locale": "zh-CN", **MOBILE}
    # the first reset in a fresh sandbox pays the renderer's and the font cache's warm-up
    first_reset_ms = _timed(lambda: client.post("/reset", cjk))[1]
    reset_ms = [_timed(lambda: client.post("/reset", cjk))[1] for _ in range(samples)]
    shots = [_timed(client.screenshot) for _ in range(samples)]
    text = client.evaluate("document.body.innerText")
    glyph_check = (FIXTURES / "glyph_check.js").read_text()

    counter = {"url": "http://127.0.0.1/fixtures/counter.html", **MOBILE}
    client.post("/reset", counter)
    for _ in range(2):
        client.post("/action", {"type": "tap", "x": 100, "y": 50})
    count_after_taps = client.evaluate("window.__ENV__.getState()")["count"]
    client.post("/reset", counter)
    count_after_reset = client.evaluate("window.__ENV__.getState()")["count"]

    rss_kb, *meminfo = sandbox.commands.run(_RSS_CMD).stdout.split("\n")
    mem = {line.split(":")[0]: int(line.split()[1]) // 1024 for line in meminfo if line}
    return {
        "screenshot_px": list(_png_size(shots[0][0])),
        "screenshot_bytes": len(shots[0][0]),
        "cjk_text": text,
        "cjk_missing_glyphs": client.evaluate(glyph_check, text),
        "control_missing_glyphs": client.evaluate(glyph_check, f"中{UNCOVERED}"),
        "count_after_two_taps": count_after_taps,
        "count_after_reset": count_after_reset,
        "first_reset_ms": round(first_reset_ms),
        "reset_latency": _summary(reset_ms),
        "screenshot_latency": _summary([ms for _, ms in shots]),
        "processes_rss_mb": int(rss_kb) // 1024,
        "vm_used_mb": mem["MemTotal"] - mem["MemAvailable"],
        "vm_total_mb": mem["MemTotal"],
        "health": client.http.get("/health").json(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--creates", type=int, default=3, help="sandboxes to create, for the cold-create latency")
    parser.add_argument("--samples", type=int, default=10, help="resets and screenshots to time")
    parser.add_argument("--scheme", default="http", help="the sandbox gateway's scheme (AgentENV's is plain HTTP)")
    args = parser.parse_args()

    alias, build_ms = _timed(build_template.ensure_template)
    report = {"template": alias, "ensure_template_ms": round(build_ms), "cold_create": []}
    for i in range(args.creates):
        sandbox, client, timing = _create(alias, args.scheme)
        try:
            report["cold_create"].append(timing)
            if i == 0:
                report["sandbox_id"] = sandbox.sandbox_id
                report.update(_checks(sandbox, client, args.samples))
        finally:
            sandbox.kill(**build_template.api_opts())

    report["passed"] = (
        report["screenshot_px"] == [1080, 2400]
        and report["cjk_missing_glyphs"] == []
        and report["control_missing_glyphs"] == [UNCOVERED]
        and report["count_after_two_taps"] == 2
        and report["count_after_reset"] == 0
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
