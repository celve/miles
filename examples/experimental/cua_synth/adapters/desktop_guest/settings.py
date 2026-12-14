"""Settings an oracle changed that the app does not define, so the app's own UI never reads or writes them.

Run in the guest as `user`: `settings.py snapshot <state.json>` before the oracle, `settings.py check <state.json>`
after it, which prints {"problems": [...], "checked": [...]}. Keys come from the installed app itself (`vlc -H
--advanced`, `gimp-console --dump-gimprc`) and GIMP's theme values from its theme folders, as GIMP 2.10 lists them.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HOME = os.path.expanduser("~")
GIMP_DIRS = ("/usr/share/gimp/2.0", f"{HOME}/.config/GIMP/2.10")


def vlcrc_settings(text: str) -> dict[str, str]:
    """Each `key=value` line; a colon-prefixed `:key=value` line keeps its colon, so `problems` reports it."""
    found = {}
    for line in text.splitlines():
        m = re.match(r"\s*(:?[A-Za-z0-9][\w-]*)\s*=(.*)$", line)
        if m:
            found[m.group(1)] = m.group(2).strip()
    return found


def gimprc_settings(text: str) -> dict[str, str]:
    """Each top-level `(key value...)` form, its text as the value; strings may hold parentheses."""
    found, depth, start, i = {}, 0, 0, 0
    while i < len(text):
        c = text[i]
        if c == "#" and depth == 0:
            i = text.find("\n", i)
            i = len(text) if i < 0 else i
        elif c == '"':
            i += 1
            while i < len(text) and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c == "(":
            depth, start = depth + 1, i if depth == 0 else start
        elif c == ")" and depth:
            depth -= 1
            if depth == 0:
                key, *value = text[start + 1 : i].split(None, 1)
                found[key] = value[0].strip() if value else ""
        i += 1
    return found


def vlc_keys(help_text: str) -> set[str]:
    names = set(re.findall(r"^\s+(?:-\w, )?--([A-Za-z0-9][\w-]*)", help_text, re.MULTILINE))
    return names | {n.removeprefix("no-") for n in names}


def _theme_dirs(kind: str, skip: tuple[str, ...] = ()) -> set[str]:
    return {
        name
        for root in GIMP_DIRS
        if os.path.isdir(f"{root}/{kind}")
        for name in os.listdir(f"{root}/{kind}")
        if os.path.isdir(f"{root}/{kind}/{name}") and name not in skip
    }


def _run(argv: list[str]) -> str | None:
    if not shutil.which(argv[0]):
        return None
    with tempfile.TemporaryDirectory() as home:  # the dump must not touch the user's own config
        env = {**os.environ, "HOME": home, "XDG_CONFIG_HOME": f"{home}/.config"}
        return subprocess.run(argv, capture_output=True, text=True, timeout=120, env=env).stdout


def _vlc():
    out = _run(["vlc", "-H", "--advanced"])
    return (vlc_keys(out), {}) if out else None


def _gimp():
    for binary in ("gimp-console-2.10", "gimp-console", "gimp-2.10"):
        out = _run([binary, "--dump-gimprc"])
        if out:
            # GIMP 2.10 lists every icon-theme folder but hicolor (app/gui/icon-themes.c).
            values = {"icon-theme": _theme_dirs("icons", ("hicolor",)), "theme": _theme_dirs("themes")}
            return set(gimprc_settings(out)), values
    return None


CONFIGS = {
    "vlcrc": (f"{HOME}/.config/vlc/vlcrc", vlcrc_settings, _vlc),
    "gimprc": (f"{HOME}/.config/GIMP/2.10/gimprc", gimprc_settings, _gimp),
}


def problems(name: str, before: dict, after: dict, keys: set[str], values: dict[str, set[str]]) -> list[str]:
    bad = []
    for key, value in sorted(after.items()):
        if before.get(key) == value:
            continue
        if key.startswith(":"):
            bad.append(f"{name}: {key} is a colon-prefixed pseudo-key, which the app never reads")
        elif key not in keys:
            bad.append(f"{name}: {key} is not a setting the app defines")
        elif key in values and value.strip('"') not in values[key]:
            bad.append(f"{name}: {key} {value} is not one of {sorted(values[key])}")
    return bad


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def main() -> None:
    mode, state = sys.argv[1], sys.argv[2]
    if mode == "snapshot":
        with open(state, "w") as f:
            json.dump({name: _read(path) for name, (path, _, _) in CONFIGS.items()}, f)
        return
    with open(state) as f:
        before_texts = json.load(f)
    report = {"problems": [], "checked": []}
    for name, (path, parse, known) in CONFIGS.items():
        text = _read(path)
        if text == before_texts.get(name) or text is None:
            continue
        grounding = known()
        if grounding is None:
            report["problems"].append(f"{name}: changed, but the app that reads it is not installed")
            continue
        report["checked"].append(name)
        before = parse(before_texts.get(name) or "")
        report["problems"] += problems(name, before, parse(text), *grounding)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
