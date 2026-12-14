"""A desktop's evidence bundle, and scoring a v2 ``python-reward`` verifier on a saved pair of them.

The guest's ``desktop_guest/capture.py`` reads the state; ``sources`` turns what it read into a desktop bundle's
sources (``bundle.FAMILY_SOURCES["desktop"]``), each keyed by a stable identity so ``diff`` reports changes by file path
and config key:

- ``files``: ``{path: content}`` for every non-hidden file under the document roots and directly in the home
  directory: the text, ``{"base64": ...}`` for bytes that are not UTF-8, and past the capture limit (``capture.py``'s
  ``MAX_FILE_BYTES``, 16 MiB) only ``{"size": n, "sha256": ..., "omitted": "size"}``; an episode with such a file at
  either end, unless it is the same digest at both, is held (``unscorable``).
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

``replay_view`` is a bundle as two runs of the same actions are compared (``desktop_parity``): the fields the template's
apps were seen to regenerate on every save or from their own clock are set aside, the rest kept as captured.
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
    """The file a verifier reads for ``bundle``: its state, step and episode (``episode`` when given) with an empty
    ``meta``, so what the trace notes about the capture (its time, the settle report, how the episode exited) is the
    same live and archived and never reaches a score."""
    if episode is not None:
        bundle = bundle.with_episode(episode)
    return json.dumps({**bundle.to_dict(), "meta": {}}, ensure_ascii=False, sort_keys=True).encode()


def unscorable(start: Bundle, end: Bundle) -> tuple[str, str] | None:
    """Why an end bundle cannot be scored, as an ``InfraAbort`` exit status and its detail, or None: it was not taken
    by the settle step, config files never held still, an app missed the close deadline and was signalled, or a file
    whose content the capture could not keep (past its limit, or unreadable) at either end is not the same digest at
    both."""
    settle = end.meta.get("settle") if end.kind == "end" else None
    if not settle:
        return "DesktopNotSettled", f"a {end.kind} bundle without a settle report"
    if not settle.get("stable"):
        return "DesktopSettleTimeout", json.dumps(settle)[-1500:]
    forced = [*settle.get("terminated", ()), *settle.get("killed", ())]
    if forced:
        return "DesktopCloseForced", f"apps signalled after the close deadline: {forced}"[:1500]
    before, after = start.sources.get("files") or {}, end.sources.get("files") or {}
    unknown = [p for p in sorted(set(before) | set(after)) if not _known_alike(before.get(p), after.get(p))]
    if unknown:
        return "DesktopFileNotCaptured", f"files the capture could not keep, not shown unchanged: {unknown}"[:1500]
    return None


def _known_alike(before: Any, after: Any) -> bool:
    """Whether a file's two entries are content a verifier can read, or the same digest of content it cannot."""
    if not _incomplete(before) and not _incomplete(after):
        return True
    return before == after and "sha256" in before


def _incomplete(entry: Any) -> bool:
    return isinstance(entry, dict) and bool({"omitted", "unreadable"} & set(entry))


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

# What the template's apps regenerate on every save or from their own clock, each field as observed differing between two
# runs of the same actions (LIN-3989 parity runs r1, r2); everything else is compared as captured.
REGENERATED = "<regenerated>"
_CORE_DATES = re.compile(r"(<dcterms:(?:created|modified)\b[^>]*>)[^<]*(</dcterms:(?:created|modified)>)")
_PPT_LAYOUT = re.compile(r"^ppt/(?:slideMasters|slideLayouts)/[^/]+\.xml$")
_FIELD_ID = re.compile(r'(<a:fld id=")\{[0-9A-Fa-f-]{36}\}(")')
_XMP_IDS = re.compile(
    r"\b((?:xmpMM:(?:DocumentID|InstanceID|OriginalDocumentID)|GIMP:TimeStamp|stEvt:(?:instanceID|when)))=\"[^\"]*\""
)
_TIFF_DATETIME = 0x0132  # IFD0 DateTime, the file's save time; DateTimeOriginal and DateTimeDigitized are kept
_ICC_DATE = slice(24, 36)
CHROME_PREFERENCES = "/.config/google-chrome/Default/Preferences"
# ``*`` is any site; zerosuggest's cached results are suggestions fetched from the network
CHROME_REGENERATED = (
    ("history_clusters", "all_cache", "all_timestamp"),
    ("in_product_help", "session_last_active_time"),
    ("profile", "last_engagement_time"),
    ("profile", "content_settings", "exceptions", "site_engagement", "*", "last_modified"),
    ("profile", "content_settings", "exceptions", "site_engagement", "*", "setting", "lastEngagementTime"),
    ("zerosuggest", "cachedresults"),
)


def replay_view(bundle: Bundle) -> Bundle:
    """``bundle`` as two runs of the same actions are compared: an office document as its zip members, with
    ``docProps/core.xml``'s created and modified dates and a pptx master's or layout's ``a:fld`` ids set aside; a PNG
    as its chunks, with GIMP's save time (tIME, the ICC profile's date, EXIF's IFD0 DateTime) and XMP ids and times
    set aside;
    Chrome's ``Preferences`` with the ``CHROME_REGENERATED`` fields set aside. A set-aside value reads ``REGENERATED``.
    """
    sources = dict(bundle.sources)
    sources["files"] = {path: _file_view(value) for path, value in (sources.get("files") or {}).items()}
    sources["config"] = {
        path: _chrome_view(value) if path.endswith(CHROME_PREFERENCES) else value
        for path, value in (sources.get("config") or {}).items()
    }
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
    if name == "docProps/core.xml":
        text = _CORE_DATES.sub(rf"\1{REGENERATED}\2", text)
    if _PPT_LAYOUT.match(name):
        text = _FIELD_ID.sub(rf"\1{REGENERATED}\2", text)
    return text


def _png_view(data: bytes) -> dict | None:
    chunks, pixels, i = [], b"", 8
    try:
        while i < len(data):
            (length,) = struct.unpack(">I", data[i : i + 4])
            kind, body = data[i + 4 : i + 8].decode("ascii"), data[i + 8 : i + 8 + length]
            if kind == "IDAT":
                pixels += body
            else:
                chunks.append([kind, _chunk_view(kind, body)])
            i += 12 + length
        chunks.append(["IDAT", hashlib.sha256(zlib.decompress(pixels)).hexdigest()])
    except (struct.error, UnicodeDecodeError, zlib.error, ValueError):
        return None
    return {"png": chunks}


def _chunk_view(kind: str, body: bytes) -> Any:
    if kind == "tIME":
        return REGENERATED
    if kind == "iCCP":
        name, rest = body.split(b"\0", 1)
        profile = bytearray(zlib.decompress(rest[1:]))
        profile[_ICC_DATE] = bytes(_ICC_DATE.stop - _ICC_DATE.start)
        return [name.decode("latin-1"), hashlib.sha256(profile).hexdigest()]
    if kind == "zTXt" and body.startswith(b"Raw profile type exif\0"):
        lines = zlib.decompress(body.split(b"\0", 1)[1][1:]).decode("ascii").split("\n")
        exif = _without_save_time(bytes.fromhex("".join(lines[3:])))
        return ["Raw profile type exif", hashlib.sha256(exif).hexdigest()]
    if kind == "iTXt" and body.startswith(b"XML:com.adobe.xmp\0"):
        return _XMP_IDS.sub(rf'\1="{REGENERATED}"', body.decode("utf-8"))
    return body.hex()


def _without_save_time(exif: bytes) -> bytes:
    """``exif`` with IFD0's DateTime blanked; anything that does not parse as TIFF is compared as it is."""
    if not exif.startswith(b"Exif\0\0") or exif[6:8] not in (b"II", b"MM"):
        return exif
    tiff, order = bytearray(exif[6:]), "<" if exif[6:8] == b"II" else ">"
    try:
        (ifd,) = struct.unpack_from(order + "I", tiff, 4)
        (entries,) = struct.unpack_from(order + "H", tiff, ifd)
        for at in range(ifd + 2, ifd + 2 + 12 * entries, 12):
            tag, kind, count = struct.unpack_from(order + "HHI", tiff, at)
            if tag == _TIFF_DATETIME and kind == 2:
                (where,) = struct.unpack_from(order + "I", tiff, at + 8) if count > 4 else (at + 8,)
                tiff[where : where + count] = bytes(len(tiff[where : where + count]))
    except struct.error:
        return exif
    return exif[:6] + bytes(tiff)


def _chrome_view(value: Any) -> Any:
    value = json.loads(json.dumps(value))
    for keys in CHROME_REGENERATED:
        _set_aside(value, keys)
    return value


def _set_aside(tree: Any, keys: tuple[str, ...]) -> None:
    if not isinstance(tree, dict):
        return
    first, rest = keys[0], keys[1:]
    for k in list(tree) if first == "*" else [first] if first in tree else []:
        if rest:
            _set_aside(tree[k], rest)
        else:
            tree[k] = REGENERATED
