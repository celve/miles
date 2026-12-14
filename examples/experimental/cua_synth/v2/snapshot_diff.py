"""The shared snapshot-diff evaluator: the state diff every v2 stage reads, and the checker a desktop verifier runs.

Stdlib only and Python 3.10 (the desktop guest's), because a compiled desktop verifier is this module's source with
its checks appended (``reward_source``): the checks are data the compiler wrote, never code. ``diff.diff`` wraps
``walk`` in ``diff.Change``, so the author, the judge, the masks and the verifier read one diff.

A desktop bundle's ``files`` are read through ``document``: a text file as its lines, a Word, Writer, PowerPoint or
Impress file as ``{"format": <docx|pptx|odt|odp>}`` then its paragraphs (each whitespace run one space, blank ones
dropped), a presentation's slides in the order they show, each ``{"slide": n}`` then its paragraphs led by where they
sit (``slide 1 title: Roadmap``), other bytes as ``sha256:<hex>``; a file the capture could not keep stays as captured.
A text file's lines are all text, so it never reads as an office document. A diff of paragraph lists has no row identity, so a document's
change is one change with the paragraphs it ``added`` and ``removed``, counted as a multiset.

``evaluate(checks, start, end)`` lists why an end fails the checks, which hold:

- ``assertions``: ``{"source", "keys", "op", "expected"}`` with op ``eq`` (same value, same kind), ``absent`` or
  ``sequence`` (the list at keys is exactly ``expected``, in order, and gained exactly ``added`` and lost exactly
  ``removed`` from the start's), or ``{"op": "any_of", "options": [...]}``;
- ``allowed``: ``[source, keys]`` under which any change is allowed;
- ``members``: ``{"source", "keys", "added": n, "removed": [values]}``: the list at keys may gain at most n values and
  lose only these (an absent list is empty);
- ``masks``: ``[source, [element, ...]]`` the volatile paths, an element being a key, ``{"prefix": text, "suffix": text}``
  (either may be left out) or ``{"row": field}`` (any row of a list named by that field).

Every other change of ``files``, ``config`` or ``gsettings`` fails it, and so does a start or end that is not a desktop
bundle of its kind as ``bundle.Bundle.to_dict`` writes it, with each file as the capture writes one.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

ID_FIELDS = ("id", "wxid", "mid", "uid", "bookId", "chatId", "contactId", "messageId", "key")
DESKTOP_SOURCES = ("files", "config", "gsettings")
CHECKS_SCHEMA = "cua_synth.v2.desktop_check/1"
BUNDLE_SCHEMA = "cua_synth.v2.bundle/1"
# each shape ``desktop_guest/capture.py`` writes a file as: its text, its bytes, or why it kept neither
_FILE_SHAPES = ({"base64": str}, {"size": int, "sha256": str, "omitted": str}, {"unreadable": str})

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_DRAW = "{urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}"
_PRES = "{urn:oasis:names:tc:opendocument:xmlns:presentation:1.0}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
# a placeholder's role by its PowerPoint ``type`` or Impress ``class``; a shape that is no placeholder is ``text``
_ROLES = {"ctrTitle": "title", "subTitle": "subtitle", "obj": "body", "outline": "body"}
LOCATED = re.compile(r"slide (\d+) ([a-zA-Z]+)(?: (\d+))?: ")


# ---- the diff ------------------------------------------------------------------------------------------------


def walk(keys: tuple, before, after, out: list) -> None:
    """Append ``(keys, kind, before, after, added, removed)`` for each change from ``before`` to ``after``: a dict by
    key, a list of rows by the first ``ID_FIELDS`` field every row holds with distinct values, else a list whole."""
    if isinstance(before, dict) and isinstance(after, dict):
        for k in sorted(set(before) | set(after), key=str):
            key = k if isinstance(k, tuple) else str(k)
            if k not in after:
                out.append(((*keys, key), "removed", before[k], None, (), ()))
            elif k not in before:
                out.append(((*keys, key), "added", None, after[k], (), ()))
            else:
                walk((*keys, key), before[k], after[k], out)
        return
    if isinstance(before, list) and isinstance(after, list):
        identity = identity_field(before, after)
        if identity is not None:
            # a row's key is its (field, value) selector, never a dict key
            rows_before = {(identity, str(r[identity])): r for r in before}
            rows_after = {(identity, str(r[identity])): r for r in after}
            walk(keys, rows_before, rows_after, out)
            return
        if canonical(before) != canonical(after):
            added, removed = multiset_difference(after, before), multiset_difference(before, after)
            out.append((keys, "changed", before, after, tuple(added), tuple(removed)))
        return
    if canonical(before) != canonical(after):
        out.append((keys, "changed", before, after, (), ()))


def identity_field(before: list, after: list):
    rows = before + after
    if not rows or not all(isinstance(r, dict) for r in rows):
        return None
    for name in ID_FIELDS:
        if all(name in r and isinstance(r[name], (str, int)) and not isinstance(r[name], bool) for r in rows):
            if all(len({str(r[name]) for r in side}) == len(side) for side in (before, after)):
                return name
    return None


def multiset_difference(a: list, b: list) -> list:
    remaining = [canonical(x) for x in b]
    out = []
    for item in a:
        c = canonical(item)
        if c in remaining:
            remaining.remove(c)
        else:
            out.append(item)
    return out


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


# ---- documents -----------------------------------------------------------------------------------------------


def state(sources: dict) -> dict:
    """A desktop bundle's sources as the diff reads them: ``files`` through ``document``."""
    files = sources.get("files")
    if isinstance(files, dict):
        sources = {**sources, "files": {path: document(value) for path, value in files.items()}}
    return sources


def document(value):
    """A captured file as the diff reads it: its lines or paragraphs, ``sha256:<hex>`` for other bytes, an object the
    capture wrote as is, and anything else as ``{"malformed": value}``, which no paragraph list equals."""
    if isinstance(value, str):
        return _paragraphs(value.splitlines())
    if not isinstance(value, dict):
        return {"malformed": value}  # the capture writes text or an object, never a bare list or number
    if set(value) != {"base64"} or not isinstance(value["base64"], str):
        return value
    try:
        data = base64.b64decode(value["base64"], validate=True)
    except (binascii.Error, ValueError):
        return value
    found = _office(data) if data[:4] == b"PK\x03\x04" else None
    return found if found is not None else "sha256:" + hashlib.sha256(data).hexdigest()


def _office(data: bytes):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = set(z.namelist())
            if "word/document.xml" in names:
                body = _xml_paragraphs([z.read("word/document.xml")], _W + "p", {_W + "t"}, {_W + "tab", _W + "br"})
                return [{"format": "docx"}, *body]
            if "ppt/presentation.xml" in names:
                slides = [_pptx_shapes(ET.fromstring(z.read(n))) for n in _pptx_slides(z)]
                return [{"format": "pptx"}, *_located(slides)]
            mimetype = z.read("mimetype").decode("ascii", "replace") if "mimetype" in names else ""
            if mimetype.startswith("application/vnd.oasis.opendocument.") and "content.xml" in names:
                kind = mimetype.rsplit(".", 1)[-1]
                if kind == "text":
                    return [{"format": "odt"}, *_odf_paragraphs(ET.fromstring(z.read("content.xml")))]
                if kind == "presentation":
                    pages = ET.fromstring(z.read("content.xml")).iter(_DRAW + "page")
                    return [{"format": "odp"}, *_located([_odp_shapes(page) for page in pages])]
    except (zipfile.BadZipFile, KeyError, ET.ParseError, ValueError, OSError, EOFError):
        return None
    return None


def _pptx_slides(z: zipfile.ZipFile) -> list:
    """The slide parts in the order ``presentation.xml`` lists them, which is the order they show in."""
    rels = ET.fromstring(z.read("ppt/_rels/presentation.xml.rels"))
    targets = {r.get("Id"): r.get("Target", "") for r in rels.iter(_REL + "Relationship")}
    out = []
    for slide in ET.fromstring(z.read("ppt/presentation.xml")).iter(_P + "sldId"):
        target = targets[slide.get(_R + "id")]
        out.append(target[1:] if target.startswith("/") else posixpath.normpath("ppt/" + target))
    return out


def _located(slides: list) -> list:
    """Each slide as ``{"slide": n}`` then its ``(role, paragraphs)`` shapes as ``slide <n> <role>[ <k>]: <paragraph>``,
    k counting a role's repeats on the slide, so a paragraph's place is part of what it is and a blank slide shows."""
    out = []
    for number, shapes in enumerate(slides, 1):
        out.append({"slide": number})
        seen: dict = {}
        for role, paragraphs in shapes:
            seen[role] = seen.get(role, 0) + 1
            where = f"slide {number} {role}" + (f" {seen[role]}" if seen[role] > 1 else "")
            out += [f"{where}: {p}" for p in _paragraphs(paragraphs)]
    return out


def _pptx_shapes(slide) -> list:
    """A PowerPoint slide's text shapes and tables in order, a placeholder named by its type."""
    out = []
    for shape in slide.iter():
        if shape.tag not in (_P + "sp", _P + "graphicFrame"):
            continue
        ph = shape.find(f"./{_P}nvSpPr/{_P}nvPr/{_P}ph")
        if shape.tag == _P + "graphicFrame":
            kind = "table" if shape.find(f".//{_A}tbl") is not None else "frame"
        else:
            kind = "text" if ph is None else ph.get("type", "body")
        out.append((_ROLES.get(kind, kind), _xml_paragraphs([shape], _A + "p", {_A + "t"}, {_A + "br"})))
    return out


def _odp_shapes(page) -> list:
    """An Impress page's frames and shapes in order, a placeholder named by its class, its notes as ``notes``."""
    out = []

    def visit(node, notes):
        for child in node:
            if child.tag == _PRES + "notes":
                visit(child, True)
            elif child.tag == _DRAW + "page-thumbnail":
                continue
            elif child.tag.startswith(_DRAW) and child.tag != _DRAW + "g":
                kind = "notes" if notes else child.get(_PRES + "class", "text")
                out.append((_ROLES.get(kind, kind), _odf_paragraphs(child)))
            else:
                visit(child, notes)

    visit(page, False)
    return out


def _xml_paragraphs(parts: list, paragraph: str, texts: set, spaces: set) -> list:
    """OOXML paragraphs: the text of the run-text elements inside each paragraph, tracked deletions and field codes
    left out because they are other elements."""
    out: list = []
    for part in parts:
        _ooxml_visit(
            part if isinstance(part, ET.Element) else ET.fromstring(part), (paragraph, texts, spaces), [], out
        )
    return _paragraphs(out)


def _ooxml_visit(node, tags: tuple, stack: list, out: list) -> None:
    paragraph, texts, spaces = tags
    if node.tag == paragraph:
        stack.append([])
    elif stack and node.tag in texts:
        stack[-1].append(node.text or "")
    elif stack and node.tag in spaces:
        stack[-1].append(" ")
    for child in node:
        _ooxml_visit(child, tags, stack, out)
    if node.tag == paragraph:
        out.append("".join(stack.pop()))


def _odf_paragraphs(root) -> list:
    """ODF paragraphs and headings: all their character data, nested paragraphs (a frame's) each their own."""
    out = []
    marks = {_TEXT + "p", _TEXT + "h"}
    spaces = {_TEXT + "s", _TEXT + "tab", _TEXT + "line-break"}

    def visit(node, buffer):
        own = [] if node.tag in marks else buffer
        if own is not None:
            own.append(" " if node.tag in spaces else node.text or "")
        for child in node:
            visit(child, own)
            if own is not None:
                own.append(child.tail or "")
        if node.tag in marks:
            out.append("".join(own))

    visit(root, None)
    return _paragraphs(out)


def _paragraphs(texts) -> list:
    return [t for t in (" ".join(str(x).split()) for x in texts) if t]


# ---- masks and checks ----------------------------------------------------------------------------------------


def covered(patterns, source: str, keys) -> bool:
    """Whether a change at ``keys`` lies under any ``[source, elements]`` pattern."""
    return any(p[0] == source and _under(keys, p[1]) for p in patterns)


def _under(keys, pattern) -> bool:
    if len(keys) < len(pattern):
        return False
    for key, element in zip(keys, pattern, strict=False):
        if isinstance(element, str):
            if key != element:
                return False
        elif "row" not in element:
            ends = (element.get("prefix", ""), element.get("suffix", ""))
            if not isinstance(key, str) or not (key.startswith(ends[0]) and key.endswith(ends[1])):
                return False
        elif not isinstance(key, tuple) or key[0] != element["row"] or element.get("value", key[1]) != key[1]:
            return False
    return True


class Malformed(ValueError):
    """A bundle whose shape is not a desktop bundle's: scored 0, never raised to the caller of ``main``."""


def resolve(root, keys):
    """The value at ``keys`` under ``root``, None when any step is missing."""
    for key in keys:
        if not isinstance(root, dict):
            return None
        root = root.get(key)
    return root


def holds(assertion: dict, sources: dict, start: dict) -> bool:
    if assertion["op"] == "any_of":
        return any(holds(option, sources, start) for option in assertion["options"])
    value = resolve(sources.get(assertion["source"]), assertion["keys"])
    op, expected = assertion["op"], assertion.get("expected")
    if op == "absent":
        return value is None
    if op == "eq":
        return type(value) is type(expected) and value == expected
    if not isinstance(value, list) or canonical(value) != canonical(expected):
        return False
    old = resolve(start.get(assertion["source"]), assertion["keys"])
    old = [] if old is None else old
    return isinstance(old, list) and all(
        _same_multiset(multiset_difference(a, b), assertion[name])
        for name, a, b in (("added", value, old), ("removed", old, value))
    )


def _same_multiset(a: list, b: list) -> bool:
    return sorted(map(canonical, a)) == sorted(map(canonical, b))


def changes(start: dict, end: dict) -> list:
    """Every change of the desktop state sources, ``(source, keys, kind, before, after, added, removed)``."""
    out = []
    for source in DESKTOP_SOURCES:
        found: list = []
        walk((), start.get(source), end.get(source), found)
        out += [(source, *c) for c in found]
    return out


def unexpected(checks: dict, source: str, keys, before=None, after=None) -> str | None:
    """Why a change at ``keys`` from ``before`` to ``after`` is forbidden, or None when the checks allow it."""
    if covered(checks["masks"], source, keys) or covered(checks["allowed"], source, keys):
        return None
    keys = tuple(keys)
    member = next((m for m in checks["members"] if m["source"] == source and tuple(m["keys"]) == keys), None)
    if member is None:
        return f"{source}:{list(keys)} changed"
    lists = [v if isinstance(v, list) else [] if v is None else None for v in (before, after)]
    if None in lists:
        return f"{source}:{list(keys)} is not a list"
    added, removed = multiset_difference(lists[1], lists[0]), multiset_difference(lists[0], lists[1])
    if len(added) > member["added"]:
        return f"{source}:{list(keys)} gained {len(added)} values, at most {member['added']} allowed"
    if multiset_difference(removed, member["removed"]):
        return f"{source}:{list(keys)} lost {multiset_difference(removed, member['removed'])}"
    return None


def checked(bundle, kind: str) -> dict:
    """``bundle``'s sources once it is a desktop bundle of ``kind`` as the capture writes one, else ``Malformed``."""
    if not isinstance(bundle, dict) or bundle.get("schema") != BUNDLE_SCHEMA:
        raise Malformed(f"not a {BUNDLE_SCHEMA} bundle")
    if bundle.get("family") != "desktop" or bundle.get("kind") != kind:
        raise Malformed(f"a {bundle.get('family')} {bundle.get('kind')} bundle, not a desktop {kind} one")
    sources = bundle.get("sources")
    if not isinstance(sources, dict) or set(sources) != {*DESKTOP_SOURCES, "gate"}:
        raise Malformed(f"a desktop bundle's sources are {DESKTOP_SOURCES} and gate")
    if why := envelope_fault(bundle.get("step"), bundle.get("frame")) or episode_fault(bundle.get("episode")):
        raise Malformed(why)
    files, config, gsettings, gate = (sources[s] for s in (*DESKTOP_SOURCES, "gate"))
    if not (isinstance(gate, str) or gate is None) or not all(isinstance(s, dict) for s in (files, config, gsettings)):
        raise Malformed("files, config and gsettings are objects and gate a reason or null")
    for path, value in files.items():
        if not isinstance(value, str) and not any(_shaped(value, shape) for shape in _FILE_SHAPES):
            raise Malformed(f"{path} is no file the capture writes")
        if isinstance(value, dict) and "base64" in value and not _decodes(value["base64"]):
            raise Malformed(f"{path} is not base64")
    if not all(isinstance(v, dict) for v in config.values()):
        raise Malformed("each config file is an object")
    if not all(isinstance(v, dict) and all(isinstance(x, str) for x in v.values()) for v in gsettings.values()):
        raise Malformed("each gsettings schema maps keys to text")
    return sources


def envelope_fault(step, frame) -> str | None:
    """Why a bundle's step or frame is not what ``bundle.Bundle`` holds, or None."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return f"step must be a non-negative integer, not {step!r}"
    if frame is not None and (isinstance(frame, bool) or not isinstance(frame, int)):
        return f"frame must be an integer or null, not {frame!r}"
    return None


def episode_fault(body) -> str | None:
    """Why a bundle's episode is not what ``bundle.Episode`` holds, or None; a missing one is None."""
    if body is None:
        return None
    stop_reason, steps, answer = (
        body.get(k) if isinstance(body, dict) else None for k in ("stop_reason", "steps", "answer")
    )
    if not isinstance(stop_reason, str) or isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        return f"an episode is a stop reason and a step count, not {body!r:.200}"
    if answer is not None and not isinstance(answer, str):
        return f"an episode's answer is a string or null, not {answer!r:.200}"
    return None


def _decodes(text: str) -> bool:
    try:
        base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return False
    return True


def _shaped(value, shape: dict) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == set(shape)
        and all(isinstance(value[k], t) and not isinstance(value[k], bool) for k, t in shape.items())
    )


def evaluate(checks: dict, start: dict, end: dict) -> list:
    """Why the ``end`` bundle fails ``checks`` from ``start`` (each a bundle's ``to_dict()``); empty when it passes."""
    before, after = state(checked(start, "start")), state(checked(end, "end"))
    fails = [f"assertion {a} does not hold" for a in checks["assertions"] if not holds(a, after, before)]
    for source, keys, _kind, old, new, _added, _removed in changes(before, after):
        if why := unexpected(checks, source, keys, old, new):
            fails.append(why)
    return fails


def main(checks: dict) -> None:
    """``reward.py <start.json> <end.json>``: prints ``REWARD: 1.0`` when the end passes, else 0.0 and why."""
    try:
        bundles = []
        for path in sys.argv[1:3]:
            with open(path, encoding="utf-8") as f:
                bundles.append(json.load(f))
        if len(bundles) != 2:
            raise Malformed("reward.py <start.json> <end.json>")
        fails = evaluate(checks, *bundles)
    except (Malformed, ValueError, RecursionError) as e:
        fails = [f"malformed: {e}"[:500]]
    for why in fails[:20]:
        print(why[:500], file=sys.stderr)
    print("REWARD:", 0.0 if fails else 1.0)


def reward_source(checks: dict) -> str:
    """A ``reward.py``: this module, then its checks as a JSON literal and the call."""
    with open(__file__, encoding="utf-8") as f:
        source = f.read()
    return f"{source}\n\nmain(json.loads({json.dumps(json.dumps(checks, ensure_ascii=False, sort_keys=True))}))\n"
