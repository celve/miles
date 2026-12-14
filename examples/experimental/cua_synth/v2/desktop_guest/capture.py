#!/usr/bin/env python3
"""A desktop's evidence, read in the guest as the desktop's own user: the allow-listed files and settings a v2 verifier
scores, and, at an episode's end, the settle step that makes them final.

    capture.py start <out.json>     # documents, config files and the gsettings dump, as they are
    capture.py settle <out.json>    # the same after the settle step, with its report under "settle"
    capture.py answer               # click every "Don't Save" an open save prompt offers (AT-SPI); prints the names

The settle step, in order: document bytes are read first, so what was saved is kept before any app closes; every app
window is closed (WM_DELETE), and a save prompt is answered without saving: an AT-SPI button named like "Don't Save"
in an alert or dialog, or GIMP's Quit/Close dialog by its ctrl+d discard; an app still open after ``CLOSE_S`` is
terminated, which never saves either, and the host holds that episode. Then the config files and dconf must hold still for ``STILL_S``, at most
``SETTLE_S``, before configs and gsettings are read; ``settle.stable`` false means they never did. Stdlib only, plus
pyatspi when the guest has it; prints nothing but the JSON it writes to ``out``.
"""

import base64
import glob
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
DOCUMENT_ROOTS = tuple(
    f"{HOME}/{d}" for d in ("Desktop", "Documents", "Downloads", "Music", "Pictures", "Public", "Templates", "Videos")
)
CONFIGS = (
    ".config/libreoffice/4/user/registrymodifications.xcu",
    ".config/vlc/vlcrc",
    ".config/GIMP/2.10/gimprc",
    ".config/google-chrome/Default/Preferences",
    ".thunderbird/*/prefs.js",
)
# dconf is where gsettings writes land; it settles with the config files
WATCHED = (*CONFIGS, ".config/dconf/user")
MAX_FILE_BYTES = 16 << 20
CLOSE_S, SETTLE_S, STILL_S, POLL_S = 20.0, 30.0, 2.0, 0.25
ANSWER_TIMEOUT_S = 15.0
NO_SAVE = re.compile(r"don.?t save|do not save|without saving|discard", re.I)
GIMP_PROMPT = re.compile(r"^(Quit GIMP|Close .*)$")


def _env():
    env = dict(os.environ)
    env.setdefault("DISPLAY", ":0")
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{os.getuid()}/bus")
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    return env


def _run(argv, timeout=30.0):
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=_env()).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _hidden(path):
    return any(part.startswith(".") for part in os.path.relpath(path, HOME).split(os.sep))


def entry(data):
    """A file's content: its text when it is UTF-8, else base64; past ``MAX_FILE_BYTES`` only its size and sha256."""
    if len(data) > MAX_FILE_BYTES:
        return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "omitted": "size"}
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return {"base64": base64.b64encode(data).decode()}


def documents():
    """Every regular, non-hidden file under the document roots and directly in the home directory."""
    paths = [os.path.join(HOME, n) for n in os.listdir(HOME) if not n.startswith(".")]
    paths = [p for p in paths if os.path.isfile(p) and not os.path.islink(p)]
    for root in DOCUMENT_ROOTS:
        for top, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            paths += [os.path.join(top, n) for n in names if not n.startswith(".")]
    found = {}
    for path in sorted(paths):
        if _hidden(path) or os.path.islink(path) or not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as f:
                found[path] = entry(f.read())
        except OSError as e:
            found[path] = {"unreadable": str(e)}
    return found


def _expand(patterns):
    return sorted({p for pattern in patterns for p in glob.glob(os.path.join(HOME, pattern))})


def configs():
    found = {}
    for path in _expand(CONFIGS):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                found[path] = f.read()
        except OSError as e:
            found[path] = None
            sys.stderr.write(f"{path}: {e}\n")
    return found


def gsettings():
    return _run(["gsettings", "list-recursively"], timeout=60.0)


# ---- the settle step ----------------------------------------------------------------------------------------------


def app_windows():
    """``(id, pid, title)`` of each window on a workspace: the agent's apps, not the panel or the desktop (sticky)."""
    out = []
    for line in _run(["wmctrl", "-lp"]).splitlines():
        parts = line.split(None, 4)
        if len(parts) >= 4 and parts[1] != "-1":
            out.append((parts[0], int(parts[2]), parts[4] if len(parts) > 4 else ""))
    return out


def alive(pid):
    """Running and not a zombie: an app that quit lingers as one until its parent reaps it."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _command(pid):
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return ""


def answer():
    """Press each don't-save button of an open alert or dialog; the names pressed. Needs pyatspi."""
    import pyatspi

    pressed = []
    desktop = pyatspi.Registry.getDesktop(0)
    for i in range(desktop.childCount):
        app = desktop.getChildAtIndex(i)
        for j in range(app.childCount if app is not None else 0):
            window = app.getChildAtIndex(j)
            if window is None or window.getRoleName() not in ("alert", "dialog"):
                continue
            for button in _buttons(window):
                name = button.name or ""
                if NO_SAVE.search(name):
                    pressed.append(f"{app.name}: {name}")
                    button.queryAction().doAction(0)
                    break
    return pressed


def _buttons(node, depth=0):
    if depth > 12:
        return
    for i in range(node.childCount):
        child = node.getChildAtIndex(i)
        if child is None:
            continue
        if child.getRoleName() == "push button":
            yield child
        yield from _buttons(child, depth + 1)


def answer_prompts():
    """Answer the save prompts now open: AT-SPI's, then GIMP's (GTK 2, outside AT-SPI), whose ctrl+d discards."""
    pressed = []
    try:
        out = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "answer"],
            capture_output=True,
            text=True,
            timeout=ANSWER_TIMEOUT_S,
            env=_env(),
        ).stdout
        pressed += [line for line in out.splitlines() if line]
    except subprocess.TimeoutExpired:
        pressed.append("AT-SPI: no answer within the bound")
    for wid, pid, title in app_windows():
        if _command(pid).startswith("gimp") and GIMP_PROMPT.match(title):
            _run(["xdotool", "windowactivate", "--sync", wid])
            if _run(["xdotool", "getactivewindow"]).strip() == str(int(wid, 16)):
                _run(["xdotool", "key", "--clearmodifiers", "ctrl+d"])
                pressed.append(f"gimp: ctrl+d on {title}")
    return pressed


def close_apps(close_s=CLOSE_S):
    """Close every app window without saving; what was open, the prompts answered and what had to be terminated."""
    windows = app_windows()
    pids = {pid for _, pid, _ in windows if pid > 0}
    report = {"windows": [title for _, _, title in windows], "answered": [], "terminated": [], "killed": []}
    for wid, _, _ in windows:
        _run(["wmctrl", "-i", "-c", wid])
    deadline = time.monotonic() + close_s
    while time.monotonic() < deadline:
        left = app_windows()
        pids |= {pid for _, pid, _ in left if pid > 0}
        if not left and not any(alive(p) for p in pids):
            break
        if left:
            report["answered"] += answer_prompts()
            for wid, _, _ in app_windows():
                _run(["wmctrl", "-i", "-c", wid])
        time.sleep(0.5)
    for sig, key in ((signal.SIGTERM, "terminated"), (signal.SIGKILL, "killed")):
        for pid in sorted(p for p in pids if alive(p)):
            try:
                os.kill(pid, sig)
                report[key].append(_command(pid) or str(pid))
            except OSError:
                pass
        end = time.monotonic() + 5.0
        while time.monotonic() < end and any(alive(p) for p in pids):
            time.sleep(0.2)
    return report


def _marks():
    marks = {}
    for path in _expand(WATCHED):
        try:
            st = os.stat(path)
            marks[path] = (st.st_mtime_ns, st.st_size)
        except OSError:
            pass
    return marks


def hold_still(settle_s=SETTLE_S, still_s=STILL_S, clock=time.monotonic, sleep=time.sleep, marks=_marks):
    """Wait until the watched config files have not changed for ``still_s``; whether they did within ``settle_s``."""
    started = clock()
    last, since = marks(), started
    while True:
        now = clock()
        if now - since >= still_s:
            return True, round(now - started, 2)
        if now - started >= settle_s:
            return False, round(now - started, 2)
        sleep(POLL_S)
        current = marks()
        if current != last:
            last, since = current, clock()


def capture(mode):
    started = time.monotonic()
    found = {"files": documents()}
    if mode == "settle":
        report = close_apps()
        report["stable"], report["still_s"] = hold_still()
        report["seconds"] = round(time.monotonic() - started, 2)
        found["settle"] = report
    found["configs"] = configs()
    found["gsettings"] = gsettings()
    return found


def main():
    mode = sys.argv[1]
    if mode == "answer":
        print("\n".join(answer()))
        return 0
    if mode not in ("start", "settle"):
        sys.stderr.write(__doc__)
        return 2
    found = capture(mode)
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    tmp = sys.argv[2] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(found, f, ensure_ascii=False)
    os.replace(tmp, sys.argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
