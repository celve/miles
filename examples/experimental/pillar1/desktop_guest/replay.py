#!/usr/bin/env python3
"""cua_synth's reset replayer (uploaded beside this file as `cua_replay.py`) with `chrome_open_tabs` done over Chrome's
DevTools HTTP endpoint instead of Playwright, which Pillar 1 never runs. Stdlib only; same usage as `cua_replay.py`.

A reset file with `"open": "gio"` (a v2 row's) runs an `open` step as `gio open` and waits at most `OPEN_S` for a
window titled with the file's name, not through the guest server's `/setup/open_file`: on the ScaleCUA template that
goes xdg-open -> exo-open, which for a .txt file opens no window, and the server then waits 1800 s for one."""

import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

import cua_replay

ATTEMPTS, RETRY_S, LOAD_S = 15, 5.0, 60.0
OPEN_S = 90.0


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


def titled(title, path):
    """Whether a window title names the file: its name, or its stem (GIMP shows `[stem]`), neither inside a longer
    name."""
    name = os.path.basename(path)
    names = {name, os.path.splitext(name)[0]} - {""}
    return any(re.search(rf"(?<![\w.-]){re.escape(n)}(?![\w.-])", title) for n in names)


def open_file(params):
    """Open the file with its default app through GIO, then raise the window that shows it."""
    path = os.path.expandvars(os.path.expanduser(params["path"]))
    if not os.path.exists(path):
        return {"ok": False, "error": f"no such file: {path}"}
    with open(cua_replay.LOG, "ab") as log:
        subprocess.Popen(["gio", "open", path], stdout=log, stderr=log, start_new_session=True)
    deadline = time.monotonic() + OPEN_S
    while True:
        for line in subprocess.run(["wmctrl", "-l"], capture_output=True, text=True).stdout.splitlines():
            parts = line.split(None, 3)
            if len(parts) == 4 and titled(parts[3], path):
                subprocess.run(["wmctrl", "-i", "-a", parts[0]])
                return {"ok": True, "window": parts[3]}
        if time.monotonic() >= deadline:
            break
        time.sleep(1.0)
    return {"ok": False, "error": f"no window titled with {os.path.basename(path)} within {OPEN_S:g} s"}


_server_step = cua_replay.server_step


def server_step(kind, params, bundle):
    if kind == "open":
        return open_file(params)
    return _server_step(kind, params, bundle)


def main():
    with open(sys.argv[1]) as f:
        if json.load(f).get("open") == "gio":
            cua_replay.server_step = server_step
    return cua_replay.main()


cua_replay.chrome_open_tabs = chrome_open_tabs

if __name__ == "__main__":
    sys.exit(main())
