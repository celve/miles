"""The state fields each MobileGym app has, and the checks that keep a browser-page record to them.

``browser_page_fields.json`` holds every app's state fields from the TypeScript type of its store
(``browser_page_fields.mjs``); the catalog's warm-up state adds what a store's state adapter derives. A field is a
scalar type name, an object of fields (``*`` for any key), a one-row list of its row's fields, or ``any``.

A record is refused when its start patches or ``apps`` assertions name a field the app does not have (selector and
append keys included) or an assertion path step the judge cannot read, when an assertion reads a draft (state the UI
writes while the user is still typing, before anything is submitted) or a subtree holding one, and when its oracle or a
probe writes a field the app does not have: the app never reads it, so the script tests nothing. Literal patch scripts
are checked before they run; a JavaScript script is checked by the fields it leaves, which misses a write the page drops.
"""

import json
import re
from pathlib import Path
from typing import Any

from examples.experimental.browser_page.recipes.mobilegym import mobilegym_synth

FIELDS = Path(__file__).resolve().parent / "browser_page_fields.json"
# __SIM__.setState's own patch keys (MobileGym os/OSContext.tsx): arr[field=value] updates or deletes rows, arr[] appends
_ROW_SELECT = re.compile(r"^(?P<field>\w+)\[(?P<key>\w+)=(?P<value>.+)\]$", re.ASCII)
_ROW_APPEND = re.compile(r"^(?P<field>\w+)\[\]$", re.ASCII)
# typed into before submission: eBay's search page syncs search.current on every keystroke (apps/Ebay/pages/SearchPage.tsx)
INPUT_MIRRORS = (("ebay", "search", "current"),)
_DRAFT_SUFFIX = "Draft"
# a member of a field's type union: a JSON string literal, which may hold "|", or anything up to the next "|"
_UNION_MEMBER = re.compile(r'"(?:[^"\\]|\\.)*"|[^|]+')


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


def path_fields(path: str) -> list[list[str]]:
    """The field paths an assertion path reads, in ``mobilegym_synth.resolve``'s grammar: ``notes.notes[id=n1].isPrivate``
    reads ``notes.notes.[].isPrivate`` and its selector's ``notes.notes.[].id``. A step it cannot read is a ValueError.
    """
    out, steps = [], []
    for part in path.split(".") if path else []:
        select = mobilegym_synth.SELECTOR.match(part)
        if select:
            steps = steps + [select.group("field"), "[]"]
            out.append(steps + [select.group("key")])
        elif "[" in part or "]" in part:
            raise ValueError(
                f"assertion path step {part!r} is not a key, a list index or a row selector field[key=value]"
            )
        else:
            steps = steps + [part]
    return [steps] + out


def _step(prefix: list[str], key: str) -> tuple[list[str], list[list[str]]]:
    """*prefix* extended by one key of a ``__SIM__.setState`` patch, and the selector field it names."""
    select, append = _ROW_SELECT.match(key), _ROW_APPEND.match(key)
    if select:
        rows = prefix + [select.group("field"), "[]"]
        return rows, [rows + [select.group("key")]]
    if append:
        return prefix + [append.group("field"), "[]"], []
    return prefix + [key], []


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
    """Every field path *value* matches below *prefix*; a list's rows as ``[]``."""
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from leaf_paths(child, prefix + [str(key)])
    elif isinstance(value, list) and value:
        for item in value:
            yield from leaf_paths(item, prefix + ["[]"])
    else:
        yield prefix


def patch_paths(value: Any, prefix: list[str]):
    """Every field path a ``__SIM__.setState`` deep patch writes, with its ``arr[k=v]`` and ``arr[]`` keys
    (MobileGym ``os/OSContext.tsx``): a selector names its match field, and an append writes a row or a list of rows.
    """
    if isinstance(value, dict) and value:
        for key, child in value.items():
            steps, named = _step(prefix, str(key))
            yield from named
            if _ROW_APPEND.match(str(key)) and isinstance(child, list):
                for item in child or [None]:
                    yield from patch_paths(item, steps)
            elif _ROW_SELECT.match(str(key)) and child is None:
                yield steps[:-1]
            else:
                yield from patch_paths(child, steps)
    elif isinstance(value, list) and value:
        for item in value:
            yield from patch_paths(item, prefix + ["[]"])
    else:
        yield prefix


def unknown_in_patches(patches: list, fields: dict) -> list[str]:
    """The fields that *patches* write and the apps do not have."""
    paths = (p for patch in patches if isinstance(patch, dict) for p in patch_paths(patch.get("apps", {}), []))
    return sorted({".".join(p) for p in paths if node_at(fields, p) is None})


def reads_draft(fields: dict, path: list[str]) -> bool:
    """*path* is a draft, lies under one, or holds one beneath it."""
    if any(s.endswith(_DRAFT_SUFFIX) for s in path):
        return True
    if any(tuple(path[: len(m)]) == m or tuple(m[: len(path)]) == tuple(path) for m in INPUT_MIRRORS):
        return True
    return _holds_draft(node_at(fields, path))


def _holds_draft(node: Any) -> bool:
    if isinstance(node, dict):
        return any(str(k).endswith(_DRAFT_SUFFIX) or _holds_draft(v) for k, v in node.items())
    return isinstance(node, list) and _holds_draft(node[0])


def render(node: Any, path: tuple[str, ...]) -> str:
    """*node* (the fields at *path*, an app's first) as one TypeScript-like line for the generator, drafts and input
    mirrors left out, and keys whose objects have the same fields shown once: ``{notes:{id:string,isPrivate:boolean}[],
    sort:'date'|'title',(beijing|wuhan):{aqi:string}}``."""
    if isinstance(node, dict):
        groups: dict[str, list[str]] = {}
        for k, v in node.items():
            if not k.endswith(_DRAFT_SUFFIX) and (*path, k) not in INPUT_MIRRORS:
                shown = render(v, (*path, k))
                groups.setdefault(shown if shown[-1] in "}]" else f"{k}\0{shown}", []).append(_key(k))
        return "{" + ",".join(_keys(ks) + ":" + shown.split("\0")[-1] for shown, ks in groups.items()) + "}"
    if isinstance(node, list):
        row = render(node[0], (*path, "[]"))
        return f"({row})[]" if "|" in row and not row.startswith("{") else row + "[]"
    return "|".join(_member(m.group()) for m in _UNION_MEMBER.finditer(str(node)))


def _member(member: str) -> str:
    """A union member as shown: a string literal in single quotes when that needs no escape, else in JSON's quotes."""
    if not member.startswith('"'):
        return member
    text = json.loads(member)
    return f"'{text}'" if text.isprintable() and not set(text) & {"'", "\\"} else member


def _keys(keys: list[str]) -> str:
    return keys[0] if len(keys) == 1 else "(" + "|".join(keys) + ")"


def _key(key: str) -> str:
    return key if key == "*" or re.fullmatch(r"[A-Za-z_$][\w$]*", key) else json.dumps(key, ensure_ascii=False)


def check_record(native: dict, fields: dict) -> None:
    """Raise ``ValueError`` when a native task's patches or assertions name a field its app lacks, or read a draft."""
    unknown = unknown_in_patches(native.get("patches", []), fields)
    verifier = native.get("verifier") or {}
    for assertion in verifier.get("assertions", []) if verifier.get("kind") == "assert" else []:
        unknown += [".".join(p) for p in _assertion_unknown(assertion, fields)]
    if unknown:
        raise ValueError(f"the record names fields the apps do not have: {sorted(set(unknown))}; see state_fields")


def _assertion_unknown(assertion: dict, fields: dict) -> list[list[str]]:
    if assertion.get("op", "eq") == "any_of":
        return [p for option in assertion["expected"] for p in _assertion_unknown(option, fields)]
    if assertion.get("source", "apps") != "apps":
        return []
    path, *selectors = path_fields(assertion.get("path", ""))
    node = node_at(fields, path)
    expected = assertion.get("expected")
    matched = []
    if (
        node is not None
        and isinstance(expected, (dict, list))
        and expected
        and assertion.get("op") != "length_at_least"
    ):
        base = path + ["[]"] if isinstance(node, list) and isinstance(expected, dict) else path
        matched = list(leaf_paths(expected, base))
    read = [path] + matched
    draft = next((p for p in read if reads_draft(fields, p)), None)
    if draft is not None:
        raise ValueError(
            f"assertion on {'.'.join(draft)!r} reads a draft the UI writes before anything is submitted "
            "(or a subtree holding one); assert the field the app records once the action is done"
        )
    return [p for p in [*read, *selectors] if node_at(fields, p) is None]


def added_unknown(before: dict, after: dict, fields: dict) -> list[str]:
    """Field paths present in *after* and not *before* (app states) that the apps do not have."""
    old = set(map(tuple, leaf_paths(before, [])))
    return sorted({".".join(p) for p in leaf_paths(after, []) if tuple(p) not in old and node_at(fields, p) is None})
