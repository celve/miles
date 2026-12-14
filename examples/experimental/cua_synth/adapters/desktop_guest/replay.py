#!/usr/bin/env python3
"""Put a desktop sandbox in a task's start state: replay its OSWorld-style setup steps inside the guest.

usage: replay.py <reset.json> <bundle dir> <mode>

`mode` is `server` on the ScaleCUA template, where each step goes to the guest server on :5000 as
desktop_env's SetupController sends it, and `direct` on cuagym-desktop, which has no such server, where
steps run as LIN-3678's HybridCUA probe ran them. A download whose url is `./name` reads the bundle dir.
Prints one JSON line per step and exits 1 at the first failed step. Stdlib only, plus Playwright for
`chrome_open_tabs`; runs as `user` with the desktop's environment.
"""

import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request

SERVER = "http://127.0.0.1:5000"
CHROMIUM = "http://127.0.0.1:9222"
SCREEN = {"SCREEN_WIDTH": 1920, "SCREEN_HEIGHT": 1080}
LOG = "/tmp/cua_synth-launched.log"


def _text(value):
    return isinstance(value, str) and value.strip() != ""


def _argv(params, shipped):
    """A command whose executable is a non-blank string; the arguments after it may be any strings, empty ones too."""
    command = params.get("command")
    if isinstance(command, str) and params.get("shell", False):
        return _text(command)
    if isinstance(command, str):
        try:
            command = shlex.split(command)
        except ValueError:
            return False
    return (
        isinstance(command, list) and command != [] and _text(command[0]) and all(isinstance(a, str) for a in command)
    )


def _seconds(params, shipped):
    try:
        seconds = float(params.get("seconds"))
    except (TypeError, ValueError):
        return False
    return seconds == seconds and 0 <= seconds < float("inf")


def _files(params, shipped):
    files = params.get("files")
    return isinstance(files, list) and all(
        isinstance(f, dict) and _text(f.get("path")) and _text(f.get("url")) and (not _local(f["url"]) or
        shipped is None or os.path.basename(f["url"]) in shipped)
        for f in files
    )  # fmt: skip


def _local(url):
    return url.startswith("./") or "/" not in url


def _until(params, shipped):
    until = params.get("until", {})
    return isinstance(until, dict) and all(isinstance(until[k], str) for k in ("stdout", "stderr") if k in until)


# What each step type needs of its parameters for either mode to run it, whatever the guest holds.
STEP_CHECKS = {
    "download": {"files with a path and a url each, local ones shipped in the reset": _files},
    "chrome_open_tabs": {
        "urls_to_open, a list of strings": lambda p, _: isinstance(p.get("urls_to_open"), list)
        and all(isinstance(u, str) for u in p["urls_to_open"])
    },
    "sleep": {"seconds, a finite non-negative number": _seconds},
    "execute": {"a command with an executable": _argv, "until, an object whose stdout and stderr are strings": _until},
    "command": {"a command with an executable": _argv, "until, an object whose stdout and stderr are strings": _until},
    "launch": {"a command with an executable": _argv},
    "open": {"a non-empty path": lambda p, _: _text(p.get("path"))},
    "activate_window": {"a non-empty window_name": lambda p, _: _text(p.get("window_name"))},
    "close_window": {"a non-empty window_name": lambda p, _: _text(p.get("window_name"))},
}


def step_problem(step, shipped=None):
    """Why replay cannot run *step* whatever the guest does, or None; *shipped* names the reset's bundle files. The
    host checks every step with it too."""
    kind = step.get("type") if isinstance(step, dict) else None
    if not isinstance(kind, str) or kind not in STEP_CHECKS:
        return f"type {kind!r} is not one of {sorted(STEP_CHECKS)}"
    params = step.get("parameters", {})
    if not isinstance(params, dict):
        return "parameters are not an object"
    for need, ok in STEP_CHECKS[kind].items():
        if not ok(params, shipped):
            return f"{kind} needs {need}"
    return None


def placeholders(command):
    """SetupController's substitutions; {CLIENT_PASSWORD} is the VM user's sudo password."""
    subs = {
        "{CLIENT_PASSWORD}": "password",
        "{SCREEN_WIDTH_HALF}": str(SCREEN["SCREEN_WIDTH"] // 2),
        "{SCREEN_HEIGHT_HALF}": str(SCREEN["SCREEN_HEIGHT"] // 2),
        "{SCREEN_WIDTH}": str(SCREEN["SCREEN_WIDTH"]),
        "{SCREEN_HEIGHT}": str(SCREEN["SCREEN_HEIGHT"]),
    }

    def sub(text):
        for key, value in subs.items():
            text = text.replace(key, value)
        return text

    return sub(command) if isinstance(command, str) else [sub(c) for c in command]


def post(path, payload, timeout=1810):
    req = urllib.request.Request(
        SERVER + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode(errors="replace")
    return resp.status, body


def fetch(url, bundle):
    if url.startswith("./") or "/" not in url:
        with open(os.path.join(bundle, os.path.basename(url)), "rb") as f:
            return f.read()
    last = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=300) as resp:
                return resp.read()
        except OSError as e:
            last = e
    raise OSError(f"download of {url} failed 3 times: {last}")


def download(params, bundle):
    sha256 = {}
    for f in params["files"]:
        dest = os.path.expandvars(os.path.expanduser(f["path"]))
        if os.path.dirname(dest):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
        data = fetch(f["url"], bundle)
        with open(dest, "wb") as out:
            out.write(data)
        sha256[f["url"]] = hashlib.sha256(data).hexdigest()
    return {"ok": True, "sha256": sha256}


def chrome_open_tabs(params):
    from playwright.sync_api import sync_playwright

    for attempt in range(15):
        if attempt:
            time.sleep(5)
        with sync_playwright() as p:
            try:
                browser = p.chromium.connect_over_cdp(CHROMIUM)
            except Exception as e:  # noqa: BLE001
                if attempt == 14:
                    return {"ok": False, "error": f"no Chrome DevTools at {CHROMIUM}: {e}"}
                continue
            context = browser.contexts[0]
            for i, url in enumerate(params["urls_to_open"]):
                page = context.new_page()
                try:
                    page.goto(url, timeout=60000)
                except Exception:  # noqa: BLE001
                    pass  # SetupController only warns on a slow page
                if i == 0:
                    context.pages[0].close()
            return {"ok": True}


def server_step(kind, params, bundle):
    if kind == "download":
        return download(params, bundle)
    if kind == "chrome_open_tabs":
        return chrome_open_tabs(params)
    if kind == "sleep":
        time.sleep(float(params["seconds"]))
        return {"ok": True}
    if kind in ("execute", "command"):
        until = params.get("until") or {}
        payload = {"command": placeholders(params["command"]), "shell": params.get("shell", False)}
        for _ in range(5 if until else 1):
            status, body = post("/setup/execute", payload)
            out = json.loads(body) if status == 200 else {}
            done = not until or (
                ("returncode" in until and out.get("returncode") == until["returncode"])
                or ("stdout" in until and until["stdout"] in out.get("output", ""))
                or ("stderr" in until and until["stderr"] in out.get("error", ""))
            )
            if done:
                break
            time.sleep(0.3)
        # SetupController does not fail a step on the command's own exit code.
        return {"ok": status == 200, "returncode": out.get("returncode"), "stderr": (out.get("error") or "")[-500:]}
    endpoints = {"launch": "/setup/launch", "open": "/setup/open_file"}
    endpoints.update({k: f"/setup/{k}" for k in ("activate_window", "close_window")})
    if kind in endpoints:
        status, body = post(endpoints[kind], params)
        # SetupController raises only on a failed open; launch and window steps just log.
        return {"ok": status == 200 or kind != "open", "status": status, "body": body[-300:]}
    return {"ok": False, "error": f"unsupported step type {kind}"}


def argv(command, shell):
    if isinstance(command, str) and not shell:
        command = shlex.split(command)
    if not shell:
        command = [os.path.expanduser(a) if a.startswith("~/") else a for a in command]
    return command


def direct_step(kind, params, bundle, log):
    if kind == "download":
        return download(params, bundle)
    if kind in ("execute", "command"):
        shell = params.get("shell", False)
        p = subprocess.Popen(
            argv(placeholders(params["command"]), shell), shell=shell, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        try:
            _, err = p.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
            return {"ok": False, "error": "timeout after 120 s"}
        return {"ok": p.returncode == 0, "returncode": p.returncode, "stderr": err.decode(errors="replace")[-500:]}
    if kind == "launch":
        shell = params.get("shell", False)
        subprocess.Popen(argv(params["command"], shell), shell=shell, stdout=log, stderr=log, start_new_session=True)
        return {"ok": True}
    if kind == "open":
        path = os.path.expandvars(os.path.expanduser(params["path"]))
        if not os.path.exists(path):
            return {"ok": False, "error": f"no such file: {path}"}
        subprocess.Popen(["xdg-open", path], stdout=log, stderr=log, start_new_session=True)
        name, stem = os.path.basename(path), os.path.splitext(os.path.basename(path))[0]
        deadline = time.time() + 90
        while time.time() < deadline:
            for line in subprocess.run(["wmctrl", "-l"], capture_output=True, text=True).stdout.splitlines():
                if name in line or stem in line:
                    subprocess.run(["wmctrl", "-i", "-a", line.split()[0]])
                    return {"ok": True}
            time.sleep(1)
        return {"ok": False, "error": f"no window naming {name} within 90 s"}
    if kind in ("activate_window", "close_window"):
        flag = "-a" if kind == "activate_window" else "-c"
        subprocess.run(["wmctrl", flag, params["window_name"]])
        return {"ok": True}
    if kind == "chrome_open_tabs":
        return chrome_open_tabs(params)
    if kind == "sleep":
        time.sleep(float(params["seconds"]))
        return {"ok": True}
    return {"ok": False, "error": f"unsupported step type {kind}"}


def main() -> int:
    reset_path, bundle, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    steps = json.load(open(reset_path)).get("config", [])
    os.chdir(os.path.expanduser("~"))
    with open(LOG, "ab") as log:
        for i, s in enumerate(steps):
            problem = step_problem(s, set(os.listdir(bundle)) if os.path.isdir(bundle) else set())
            if problem is not None:
                print(json.dumps({"ok": False, "index": i, "error": problem}), flush=True)
                return 1
            started = time.time()
            params = s.get("parameters", {})
            try:
                if mode == "server":
                    result = server_step(s["type"], params, bundle)
                else:
                    result = direct_step(s["type"], params, bundle, log)
            except Exception as e:  # noqa: BLE001
                result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            result.update(index=i, type=s["type"], seconds=round(time.time() - started, 2))
            print(json.dumps(result, default=str), flush=True)
            if not result["ok"]:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
