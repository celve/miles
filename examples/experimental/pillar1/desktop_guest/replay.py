#!/usr/bin/env python3
"""cua_synth's reset replayer (uploaded beside this file as `cua_replay.py`) with `chrome_open_tabs` done over Chrome's
DevTools HTTP endpoint instead of Playwright, which Pillar 1 never runs. Stdlib only; same usage as `cua_replay.py`."""

import json
import sys
import time
import urllib.parse
import urllib.request

import cua_replay

ATTEMPTS, RETRY_S, LOAD_S = 15, 5.0, 60.0


def _devtools(method: str, path: str):
    request = urllib.request.Request(cua_replay.CHROMIUM + path, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read()
    return json.loads(body) if body.strip().startswith((b"{", b"[")) else body


def _pages() -> list[dict]:
    return [t for t in _devtools("GET", "/json/list") if t.get("type") == "page"]


def chrome_open_tabs(params):
    """SetupController's step: open each URL in a new tab, closing the tab that was open before the first."""
    for attempt in range(ATTEMPTS):
        try:
            before = _pages()
            break
        except OSError as e:
            if attempt == ATTEMPTS - 1:
                return {"ok": False, "error": f"no Chrome DevTools at {cua_replay.CHROMIUM}: {e}"}
            time.sleep(RETRY_S)
    opened = []
    for i, url in enumerate(params["urls_to_open"]):
        opened.append(_devtools("PUT", "/json/new?" + urllib.parse.quote(url, safe=""))["id"])
        if i == 0 and before:
            _devtools("GET", f"/json/close/{before[0]['id']}")
    deadline = time.monotonic() + LOAD_S
    # The HTTP endpoint cannot see the load event; a tab counts as opened once it has left about:blank.
    while True:
        urls = {t["id"]: t.get("url", "") for t in _pages()}
        pending = [i for i in opened if urls.get(i, "") in ("", "about:blank")]
        if not pending:
            return {"ok": True, "tabs": len(opened)}
        if time.monotonic() >= deadline:
            return {"ok": False, "error": f"tabs never opened their pages in {LOAD_S:g} s: {pending}"}
        time.sleep(0.5)


cua_replay.chrome_open_tabs = chrome_open_tabs

if __name__ == "__main__":
    sys.exit(cua_replay.main())
