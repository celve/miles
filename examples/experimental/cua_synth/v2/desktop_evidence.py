"""A desktop's evidence bundle, and scoring a v2 ``python-reward`` verifier on a saved pair of them.

The guest's ``desktop_guest/capture.py`` reads the state; ``sources`` turns what it read into a desktop bundle's
sources (``bundle.FAMILY_SOURCES["desktop"]``), each keyed by a stable identity so ``diff`` reports changes by file path
and config key:

- ``files``: ``{path: content}`` for every non-hidden file under the document roots and directly in the home
  directory: the text, ``{"base64": ...}`` for bytes that are not UTF-8, ``{"size": n, "omitted": "size"}`` past 4 MiB.
- ``config``: ``{path: {key: value}}`` for each allow-listed config file present: LibreOffice's
  ``registrymodifications.xcu`` by ``oor:path/name``, ``vlcrc``, ``gimprc``, Thunderbird's ``prefs.js`` by pref, and
  Chrome's ``Preferences`` as its own JSON; a file that does not parse is ``{"<raw>": text}``.
- ``gsettings``: ``{schema: {key: value}}`` from ``gsettings list-recursively``.
- ``gate``: the typed-code gate's reason (``agent.GATE``) or None; the end bundle's ``episode`` holds the answer.

A v2 desktop verifier is a pure function of the start and end bundles. It runs as
``reward.py <start.json> <end.json>`` (``sys.argv`` is exactly those three), reads each file as a bundle's
``to_dict()``, and prints ``REWARD: x``; ``v2_verdict`` scores 1 when x is 1, else 0, live and offline alike. Live, it
runs in the guest under the generated-verifier guard; offline, ``score`` runs it in a child Python with no inherited
environment, in a scratch directory holding only the script and the two bundles.

``replay_view`` is a bundle as two runs of the same actions are compared (``desktop_parity``): what an app regenerates
on every save or from its own clock is set aside, the rest kept as captured.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.adapters.desktop import parse_reward
from examples.experimental.cua_synth.adapters.desktop_guest.settings import gimprc_settings, vlcrc_settings
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode
from examples.experimental.pillar1.records import V2_REWARD

CAPTURE = Path(__file__).with_name("desktop_guest") / "capture.py"
REWARD_TIMEOUT_S = 120
# sys.argv becomes [reward.py, start.json, end.json] inside the verifier, in the guest and offline
REWARD_CODE = (
    "import sys; sys.argv = sys.argv[1:]; "
    "exec(compile(open(sys.argv[0]).read(), 'reward.py', 'exec'), {'__name__': '__main__'})"
)
_OOR = "{http://openoffice.org/2001/registry}"
_NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
_PREF = re.compile(r'^\s*user_pref\(\s*("(?:[^"\\]|\\.)*")\s*,\s*(.*?)\s*\);\s*$', re.M)


def sources(captured: Mapping, gate: str | None = None) -> dict[str, Any]:
    """A desktop bundle's sources from ``capture.py``'s output."""
    return {
        "files": dict(captured.get("files") or {}),
        "config": {path: parse_config(path, text) for path, text in (captured.get("configs") or {}).items()},
        "gsettings": parse_gsettings(captured.get("gsettings") or ""),
        "gate": gate,
    }


def parse_config(path: str, text: str | None) -> dict:
    if text is None:
        return {"<raw>": None}
    name = path.rsplit("/", 1)[-1]
    try:
        if name == "registrymodifications.xcu":
            return xcu_settings(text)
        if name == "Preferences":
            return json.loads(text)
        if name == "prefs.js":
            return prefs_settings(text)
        if name == "vlcrc":
            return vlcrc_settings(text)
        if name == "gimprc":
            return gimprc_settings(text)
    except (ValueError, ET.ParseError):
        pass
    return {"<raw>": text}


def xcu_settings(text: str) -> dict[str, Any]:
    """Each property LibreOffice saved, keyed ``<oor:path>/<node>/.../<prop>``: its value, a list for ``<it>`` items,
    None when nil."""
    found = {}
    for item in ET.fromstring(text).iter("item"):
        _xcu_props(item, item.get(f"{_OOR}path", ""), found)
    return found


def _xcu_props(node: ET.Element, path: str, found: dict) -> None:
    for child in node:
        name = child.get(f"{_OOR}name", "")
        if child.tag == "node":
            _xcu_props(child, f"{path}/{name}", found)
        elif child.tag == "prop":
            value = child.find("value")
            if value is None or value.get(_NIL) == "true":
                found[f"{path}/{name}"] = None
            elif len(value):
                found[f"{path}/{name}"] = [it.text or "" for it in value]
            else:
                found[f"{path}/{name}"] = value.text or ""


def prefs_settings(text: str) -> dict[str, Any]:
    """Thunderbird's ``user_pref("name", value);`` lines: JSON values where they parse, else the literal text."""
    found = {}
    for name, value in _PREF.findall(text):
        try:
            found[json.loads(name)] = json.loads(value)
        except ValueError:
            found[json.loads(name)] = value
    return found


def parse_gsettings(text: str) -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3:
            found.setdefault(parts[0], {})[parts[1]] = parts[2]
    return found


def v2_verdict(verdict: Verdict) -> Verdict:
    """A v2 row's training score: 1 when the verifier's reward is 1, else 0; its own reward kept as ``raw_score``."""
    verdict.details["raw_score"], verdict.score = verdict.score, 1.0 if verdict.success else 0.0
    return verdict


def report(verdict: Verdict) -> dict:
    """What a live and an offline score are compared on."""
    return {
        "score": verdict.score,
        "success": verdict.success,
        "raw_score": verdict.details.get("raw_score"),
        "error": verdict.error,
    }


def bundle_json(bundle: Bundle, episode: Episode | None = None) -> bytes:
    """The file a verifier reads for ``bundle``, its episode replaced by ``episode`` when given."""
    if episode is not None:
        bundle = bundle.with_episode(episode)
    return json.dumps(bundle.to_dict(), ensure_ascii=False, sort_keys=True).encode()


def score(record: Mapping, start: Bundle, end: Bundle, episode: Episode | None = None) -> Verdict:
    """Score a saved desktop bundle pair with the record's ``python-reward`` verifier, as the guest scores it live."""
    verify = record["verify"]
    if verify.get("lang") != "python-reward":
        raise ValueError(f"a desktop bundle pair is scored by python-reward, not {verify.get('lang')!r}")
    with tempfile.TemporaryDirectory(prefix="cua-v2-reward-") as scratch:
        root = Path(scratch)
        (root / "reward.py").write_text(verify["source"])
        (root / "start.json").write_bytes(bundle_json(start))
        (root / "end.json").write_bytes(bundle_json(end, episode))
        argv = [sys.executable, "-I", "-c", REWARD_CODE, "reward.py", "start.json", "end.json"]
        env = {"PATH": "/usr/bin:/bin", "HOME": scratch, "LANG": "C.UTF-8"}
        try:
            run = subprocess.run(argv, cwd=scratch, env=env, capture_output=True, text=True, timeout=REWARD_TIMEOUT_S)
            verdict = parse_reward(run.stdout, run.stderr, run.returncode)
        except subprocess.TimeoutExpired:
            verdict = parse_reward("", "", 124)  # what coreutils timeout leaves in the guest
    return v2_verdict(verdict) if verify.get("reward") == V2_REWARD else verdict


# ---- comparing two runs ------------------------------------------------------------------------------------------

NOW, GUID = "<now>", "<guid>"
# a config key named for a time, whose value is the run's own clock (Unix s, ms or µs, or Chrome's µs since 1601)
CLOCK_KEY = re.compile(r"time|timestamp|date|modified", re.I)
_WEBKIT_EPOCH_S = 11_644_473_600
_DAY_S = 24 * 3600
# the members an office document rewrites on every save: its metadata, dated by the save
_METADATA_MEMBER = re.compile(r"^(docProps/.*|meta\.xml)$")
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?")
_GUID = re.compile(r"\{[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\}")


def replay_view(bundle: Bundle) -> Bundle:
    """``bundle`` with what no two runs share by construction replaced: an office document's zip as its members, its
    metadata's dates as ``<now>`` and LibreOffice's per-save field GUIDs as ``<guid>``; a PNG as its critical chunks
    (ancillary ones are metadata by the PNG spec: EXIF, XMP, tIME, the colour profile); a config value under a
    time-named key that is the run's own clock (within a day of the capture) as ``<now>``."""
    at = bundle.meta.get("at")
    sources = dict(bundle.sources)
    sources["files"] = {path: _file_view(value) for path, value in (sources.get("files") or {}).items()}
    sources["config"] = _clock_view(sources.get("config") or {}, at)
    return dataclasses.replace(bundle, sources=sources)


def _file_view(value: Any) -> Any:
    if not isinstance(value, dict) or "base64" not in value:
        return value
    data = base64.b64decode(value["base64"])
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                return {"zip": {name: _member_view(name, z.read(name)) for name in sorted(z.namelist())}}
        except zipfile.BadZipFile:
            return value
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return _png_view(data) or value
    return value


def _member_view(name: str, data: bytes) -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return {"sha256": hashlib.sha256(data).hexdigest()}
    if _METADATA_MEMBER.match(name):
        text = _ISO.sub(NOW, text)
    return _GUID.sub(GUID, text)


def _png_view(data: bytes) -> dict | None:
    critical, pixels, i = {}, b"", 8
    try:
        while i < len(data):
            (length,) = struct.unpack(">I", data[i : i + 4])
            kind, body = data[i + 4 : i + 8].decode("ascii"), data[i + 8 : i + 8 + length]
            if kind == "IDAT":
                pixels += body
            elif kind[0].isupper():
                critical[kind] = body.hex()
            i += 12 + length
        critical["IDAT"] = hashlib.sha256(zlib.decompress(pixels)).hexdigest()
    except (struct.error, UnicodeDecodeError, zlib.error):
        return None
    return {"png": critical}


def _clock_view(value: Any, at: float | None, key: str = "") -> Any:
    if isinstance(value, dict):
        return {k: _clock_view(v, at, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_clock_view(v, at, key) for v in value]
    if at is not None and CLOCK_KEY.search(key) and _is_clock(value, at):
        return NOW
    return value


def _is_clock(value: Any, at: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return False
    try:
        number = float(value)
    except ValueError:
        return False
    seconds = (number / 1e3, number / 1e6, number / 1e6 - _WEBKIT_EPOCH_S, number)
    return any(abs(s - at) < _DAY_S for s in seconds)
