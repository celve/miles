"""The state fields each MobileGym app has, and the checks that keep a browser-page record to them.

``browser_page_fields.json`` holds every app's state fields from the TypeScript type of its store
(``browser_page_fields.mjs``); the catalog's warm-up state adds what a store's state adapter derives. A field is a
scalar type name, an object of fields (``*`` for any key), a one-row list of its row's fields, or ``any``.

A record is refused when its start patches or ``apps`` assertions name a field the app does not have, when an
assertion reads a draft (state the UI writes while the user is still typing, before anything is submitted), and when
its oracle or a probe adds a field the app does not have: the app never reads it, so it proves nothing.
"""

import json
import re
from pathlib import Path
from typing import Any

FIELDS = Path(__file__).resolve().parent / "browser_page_fields.json"
_SELECTOR = re.compile(r"^(?P<field>[^[]+)\[[^=]+=[^]]+\]$")
# typed into before submission: eBay's search page syncs search.current on every keystroke (apps/Ebay/pages/SearchPage.tsx)
INPUT_MIRRORS = (("ebay", "search", "current"),)
_DRAFT_SUFFIX = "Draft"


def load(catalog_apps: dict, path: Path = FIELDS) -> dict:
    """Each app's fields: its store's type merged with its warm-up state in the catalog."""
    types = json.loads(Path(path).read_text())
    return {app: _merge(types.get(app), _shape(spec["state"])) for app, spec in catalog_apps.items()} | {
        app: node for app, node in types.items() if app not in catalog_apps
    }


def _shape(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _shape(v) for k, v in value.items()}
    if isinstance(value, list):
        row = None
        for item in value:
            row = _merge(row, _shape(item))
        return None if row is None else [row]
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "string" if isinstance(value, str) else "null"


def _merge(a: Any, b: Any) -> Any:
    if a is None or a == b:
        return b
    if b is None:
        return a
    if a == "any" or b == "any":
        return "any"
    if isinstance(a, list) and isinstance(b, list):
        return [_merge(a[0], b[0])]
    if isinstance(a, dict) and isinstance(b, dict):
        return {**a, **{k: _merge(a.get(k), v) for k, v in b.items()}}
    if isinstance(a, str) and isinstance(b, str):
        return "|".join(dict.fromkeys(a.split("|") + b.split("|")))
    return b if isinstance(a, str) else a


def steps(path: str) -> list[str]:
    """``notes.notes[id=xn_3].isPrivate`` as field steps, a list row as ``[]``."""
    out = []
    for part in path.split(".") if path else []:
        selector = _SELECTOR.match(part)
        out += [selector.group("field"), "[]"] if selector else [part]
    return out


def node_at(fields: dict, path: list[str]) -> Any:
    """The field node at *path*, ``any`` beneath an open node, None when the app has no such field."""
    node: Any = fields
    for step in path:
        if node == "any":
            return "any"
        if isinstance(node, list):
            if step != "[]" and not step.isdigit():
                return None
            node = node[0]
        elif isinstance(node, dict):
            node = node[step] if step in node else node.get("*")
            if node is None:
                return None
        else:
            return None
    return node


def leaf_paths(value: Any, prefix: list[str]):
    """Every field path *value* writes or matches below *prefix*; a list's rows as ``[]``."""
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from leaf_paths(child, prefix + [str(key)])
    elif isinstance(value, list) and value:
        for item in value:
            yield from leaf_paths(item, prefix + ["[]"])
    else:
        yield prefix


def is_draft(path: list[str]) -> bool:
    return any(s.endswith(_DRAFT_SUFFIX) for s in path) or any(tuple(path[: len(m)]) == m for m in INPUT_MIRRORS)


def check_record(native: dict, fields: dict) -> None:
    """Raise ``ValueError`` when a native task's patches or assertions name a field its app lacks, or read a draft."""
    unknown = []
    for patch in native.get("patches", []):
        unknown += [p for p in leaf_paths(patch.get("apps", {}), []) if node_at(fields, p) is None]
    verifier = native.get("verifier") or {}
    for assertion in verifier.get("assertions", []) if verifier.get("kind") == "assert" else []:
        unknown += _assertion_unknown(assertion, fields)
    if unknown:
        names = sorted({".".join(p) for p in unknown})
        raise ValueError(f"the record names fields the apps do not have: {names}; see the world's state_fields")


def _assertion_unknown(assertion: dict, fields: dict) -> list[list[str]]:
    if assertion.get("op", "eq") == "any_of":
        return [p for option in assertion["expected"] for p in _assertion_unknown(option, fields)]
    if assertion.get("source", "apps") != "apps":
        return []
    path = steps(assertion.get("path", ""))
    if is_draft(path):
        raise ValueError(f"assertion path {'.'.join(path)!r} is a draft the UI writes before anything is submitted")
    node = node_at(fields, path)
    if node is None:
        return [path]
    expected = assertion.get("expected")
    if not isinstance(expected, (dict, list)) or not expected or assertion.get("op") in ("length_at_least", "approx"):
        return []
    base = path + ["[]"] if isinstance(node, list) and isinstance(expected, dict) else path
    return [p for p in leaf_paths(expected, base) if node_at(fields, p) is None]


def added_unknown(before: dict, after: dict, fields: dict) -> list[str]:
    """Field paths present in *after* and not *before* (app states) that the apps do not have."""
    old = set(map(tuple, leaf_paths(before, [])))
    return sorted({".".join(p) for p in leaf_paths(after, []) if tuple(p) not in old and node_at(fields, p) is None})
