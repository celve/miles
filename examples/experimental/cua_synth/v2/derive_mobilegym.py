"""Derive the MobileGym coverage inventory from the app's UI, not from verifier keys (design §6).

A cell is demonstrated by one of two kinds of evidence, each read without a live run:

- **template**: one of MobileGym's own single-app `operate` or `hybrid` templates, from the probed catalog
  (`adapters/browser_page_catalog.json`), by the leading verbs of its name (`CreateFolderAndMoveNote`: create,
  organize), with `settings` for a switch whose criteria or expected changes sit under `settings`. Benchmark
  test-split templates are left out, as v1 kept them from generators; `query` and two-app templates are the deferred
  cell types, and route-only ones change nothing.
- **audit**: a reviewed reading of the app source, in `inventory/mobilegym_audit.json`, naming the line where the UI
  writes the app's state and what it writes. Keyword matches over each app's `navigation.declaration.ts` (Chinese
  words in `SCREEN_WORDS`) and `handleXxx` handlers (`NAME_WORDS`) only propose the (app, operation) pairs to audit;
  derivation stops while a proposal has no verdict, or a verdict names no proposal.

An app is in scope when the page server's state snapshot holds it (the catalog's `apps`), since S2 can diff no other;
`NOT_USER_APPS` hold no user data to change, and names about input mechanics or view controls (`MECHANICS`) propose
nothing.

    curl -fsSL https://codeload.github.com/Purewhiter/mobilegym/tar.gz/<MOBILEGYM_COMMIT> | tar -xz -C <dir>
    python -m examples.experimental.cua_synth.v2.derive_mobilegym --mobilegym-src <dir>/mobilegym-<commit>
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from examples.experimental.browser_page.recipes.mobilegym import mobilegym_template
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Cell, Evidence, Inventory

CATALOG = Path(__file__).resolve().parents[1] / "adapters" / "browser_page_catalog.json"
OUT = INVENTORY_DIR / "mobilegym.json"
AUDIT = INVENTORY_DIR / "mobilegym_audit.json"
# The benchmark's answer pad, a calculator's display and a compass's sensor readings.
NOT_USER_APPS = frozenset({"answer_sheet", "calculator2", "compass"})
MECHANICS = frozenset(
    {
        "pointer",
        "touch",
        "mouse",
        "drag",
        "scroll",
        "key",
        "keypad",
        "keyboard",
        "amount",
        "digit",
        "picker",
        "filter",
        "sort",
    }
)

# Lower-cased CamelCase words of a template or handler name -> operation.
NAME_WORDS: dict[str, str] = {
    **dict.fromkeys(["add", "create", "new", "publish", "post", "compose", "register", "upload"], "create"),
    **dict.fromkeys(["edit", "rename", "update", "modify", "change", "set"], "edit"),
    **dict.fromkeys(["delete", "remove", "clear", "clean", "trash"], "delete"),
    **dict.fromkeys(
        ["move", "pin", "stick", "favorite", "hide", "reorder", "reorganize", "restore", "archive", "mark"],
        "organize",
    ),
    **dict.fromkeys(["collect", "uncollect", "swap"], "organize"),
    **dict.fromkeys(["settings", "setting", "config", "configure", "theme"], "settings"),
    **dict.fromkeys(["send", "reply", "comment", "share", "chat", "message", "dm", "forward"], "communicate"),
    **dict.fromkeys(
        ["like", "follow", "unfollow", "subscribe", "upvote", "vote", "coin", "join", "blacklist", "block"], "social"
    ),
    # Not "transfer" (files too), "book" (also a noun) or "sort" (a view, not the items).
    **dict.fromkeys(["buy", "pay", "order", "purchase", "checkout"], "transact"),
}
# Verbs that change a setting when the template's keys sit under `settings`, and otherwise edit an item.
SETTING_VERBS = frozenset({"change", "set", "toggle", "enable", "disable", "switch", "config", "configure"})
SCREEN_WORDS: dict[str, str] = {
    **dict.fromkeys(["新建", "创建", "添加", "新增", "发布"], "create"),
    **dict.fromkeys(["编辑", "修改", "重命名", "更改"], "edit"),
    **dict.fromkeys(["删除", "移除", "清空", "清除"], "delete"),
    **dict.fromkeys(["移动", "置顶", "收藏", "隐藏", "排序", "恢复", "回收站", "归档"], "organize"),
    "设置": "settings",
    **dict.fromkeys(["发送", "回复", "评论", "分享", "私信", "聊天"], "communicate"),
    **dict.fromkeys(["点赞", "关注", "订阅", "投币", "黑名单"], "social"),
    # Not 支付 alone, which also names payment settings.
    **dict.fromkeys(["购买", "转账", "下单", "购票", "付款"], "transact"),
}

_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_HANDLER = re.compile(r"\bhandle([A-Z][A-Za-z]+)\b")
_NAV_ID = re.compile(r"\bid:\s*'([^']+)'")
_NAV_TEXT = re.compile(r"\b(?:description|label):\s*'([^']+)'")
_MANIFEST = {k: re.compile(rf"\b{k}:\s*'([^']+)'") for k in ("id", "displayName", "displayNameEn")}


def name_words(name: str) -> list[str]:
    return [w.lower() for w in _CAMEL.findall(name)]


def name_operations(name: str, *, settings_keys: bool = False) -> set[str]:
    words = name_words(name)
    if MECHANICS & set(words):
        return set()
    ops = {"settings" if w in SETTING_VERBS and settings_keys else NAME_WORDS[w] for w in words if w in NAME_WORDS}
    if settings_keys and SETTING_VERBS & set(words):
        ops.add("settings")
    if not ops and SETTING_VERBS & set(words):  # "ToggleAlarm": a switch on an item, not on the app
        ops.add("edit")
    return ops


def screen_operations(ident: str, text: str) -> set[str]:
    if MECHANICS & set(re.split(r"[^a-z]+", ident.lower())):
        return set()
    return {op for word, op in SCREEN_WORDS.items() if word in text}


def nav_entries(text: str) -> list[tuple[str, str]]:
    """(id, its descriptions and labels) for each UI state and transition: the text from one `id:` to the next."""
    starts = list(_NAV_ID.finditer(text))
    return [
        (m.group(1), " ".join(_NAV_TEXT.findall(text, m.end(), nxt.start() if nxt else len(text))))
        for m, nxt in zip(starts, [*starts[1:], None], strict=True)
    ]


def _under_settings(template: dict, app: str) -> bool:
    keys = [*(template.get("criteria") or {}), *(template.get("expected_changes") or [])]
    prefix = f"apps.{app}."
    return any((k[len(prefix) :] if k.startswith(prefix) else k).startswith("settings") for k in keys)


def template_operations(name: str, app: str, *, settings_keys: bool) -> set[str]:
    """The operations of a template name's leading verb and each verb after "And" or "Then"."""
    words = [w for w in name_words(name) if w not in (app.replace("_", ""), "task")]
    verbs = [w for i, w in enumerate(words) if i == 0 or words[i - 1] in ("and", "then")]
    ops = set()
    for v in verbs:
        if v in SETTING_VERBS:
            ops.add("settings" if settings_keys else "edit")
        elif v in NAME_WORDS:
            ops.add(NAME_WORDS[v])
    return ops


def template_evidence(catalog: dict) -> tuple[dict[tuple[str, str], set[Evidence]], dict[str, list[str]]]:
    """(app, operation) -> evidence from the catalog's templates, and the templates left out by reason."""
    found: dict[tuple[str, str], set[Evidence]] = defaultdict(set)
    left: dict[str, list[str]] = defaultdict(list)
    for world in catalog["worlds"].values():
        for t in world["templates"]:
            tid = t["task_id"]
            if t["mobilegym_split"] == "test":
                left["benchmark test split"].append(tid)
            elif t["objective"] == "query":
                left["query (deferred)"].append(tid)
            elif len(t["apps"]) != 1:
                left["cross-app (deferred)"].append(tid)
            elif set(t.get("criteria") or {}) == {"route"}:
                left["route only"].append(tid)
            else:
                app = t["apps"][0]
                ops = template_operations(tid.split(".", 1)[1], app, settings_keys=_under_settings(t, app))
                if not ops:
                    left["no operation verb"].append(tid)
                for op in ops:
                    found[(app, op)].add(Evidence(source="template", ref=tid))
    return found, {k: sorted(v) for k, v in sorted(left.items())}


def manifests(src: Path) -> dict[str, tuple[Path, str, str]]:
    """App id -> (its source dir, Chinese name, English name)."""
    apps = {}
    for path in sorted([*src.glob("apps/*/manifest.ts"), *src.glob("system/*/manifest.ts")]):
        text = path.read_text()
        got = {k: (m.group(1) if (m := rx.search(text)) else None) for k, rx in _MANIFEST.items()}
        if got["id"]:
            apps[got["id"]] = (path.parent, got["displayName"] or got["id"], got["displayNameEn"] or got["id"])
    return apps


def proposals(app_dir: Path, app: str) -> dict[str, set[str]]:
    """Operation -> the screens and handlers of one app that propose it for audit."""
    found: dict[str, set[str]] = defaultdict(set)
    nav = app_dir / "navigation.declaration.ts"
    if nav.exists():
        for ident, words in nav_entries(nav.read_text()):
            for op in screen_operations(ident, words):
                found[op].add(f"screen {app}:{ident}")
    for tsx in sorted(app_dir.rglob("*.tsx")):
        for handler in set(_HANDLER.findall(tsx.read_text())):
            for op in name_operations(handler):
                found[op].add(f"handler {tsx.relative_to(app_dir.parent.parent)}:handle{handler}")
    return found


def derive(catalog: dict, src: Path, audit: list[dict]) -> Inventory:
    in_scope = sorted(set(catalog["apps"]) - NOT_USER_APPS)
    apps = manifests(src)
    if missing := [a for a in in_scope if a not in apps]:
        raise ValueError(f"apps in the catalog with no manifest in {src}: {missing}")
    by_template, left_out = template_evidence(catalog)
    evidence: dict[tuple[str, str], set[Evidence]] = defaultdict(set)
    for (app, op), ev in by_template.items():
        if app in in_scope:
            evidence[(app, op)] |= ev
    proposed = {(app, op) for app in in_scope for op in proposals(apps[app][0], app)}
    to_audit = proposed - set(evidence)
    verdicts = {tuple(v["cell"].split("/")): v for v in audit}
    if unaudited := sorted(to_audit - set(verdicts)):
        raise ValueError(f"proposed cells with no audit verdict: {['/'.join(c) for c in unaudited]}")
    if stale := sorted(set(verdicts) - to_audit):
        raise ValueError(f"audit verdicts for cells nothing proposes: {['/'.join(c) for c in stale]}")
    for key, v in verdicts.items():
        if v["verdict"] == "keep":
            evidence[key].add(Evidence(source="audit", ref=f"{v['source']}: {v['change']}"))
    cells = []
    for (app, op), ev in sorted(evidence.items()):
        _, zh, en = apps[app]
        cells.append(
            Cell(
                substrate="mobilegym",
                family=app,
                app=app,
                app_name=en if en == zh else f"{en} ({zh})",
                operation=op,
                evidence=tuple(sorted(ev, key=lambda e: (e.source, e.ref))),
                added_in=1,
            )
        )
    derived_from = {
        "method": "examples/experimental/cua_synth/v2/derive_mobilegym.py",
        "mobilegym_commit": mobilegym_template.MOBILEGYM_COMMIT,
        "catalog": "examples/experimental/cua_synth/adapters/browser_page_catalog.json",
        "catalog_template": catalog.get("template"),
        "audit": "examples/experimental/cua_synth/v2/inventory/mobilegym_audit.json",
        "report": {
            "apps": in_scope,
            "apps_without_cells": sorted(set(in_scope) - {c.app for c in cells}),
            "templates_left_out": {k: len(v) for k, v in left_out.items()},
            "templates_without_a_verb": left_out.get("no operation verb", []),
            "audit_dropped": sorted(v["cell"] for v in audit if v["verdict"] == "drop"),
        },
    }
    return Inventory(substrate="mobilegym", version=1, derived_from=derived_from, cells=tuple(cells))


def audit_todo(catalog: dict, src: Path) -> dict[str, list[str]]:
    """The proposed cells no template demonstrates, each with what proposed it: what the audit file must cover."""
    in_scope = sorted(set(catalog["apps"]) - NOT_USER_APPS)
    apps = manifests(src)
    by_template, _ = template_evidence(catalog)
    todo = {}
    for app in in_scope:
        for op, refs in proposals(apps[app][0], app).items():
            if (app, op) not in by_template:
                todo[f"{app}/{op}"] = sorted(refs)
    return dict(sorted(todo.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mobilegym-src", type=Path, required=True, help="MobileGym source at MOBILEGYM_COMMIT")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--todo", action="store_true", help="print the cells the audit must cover, write nothing")
    args = parser.parse_args()
    if mobilegym_template.MOBILEGYM_COMMIT not in args.mobilegym_src.resolve().name:
        raise SystemExit(f"{args.mobilegym_src} is not named for MobileGym {mobilegym_template.MOBILEGYM_COMMIT}")
    catalog = json.loads(args.catalog.read_text())
    if args.todo:
        print(json.dumps(audit_todo(catalog, args.mobilegym_src), indent=1, ensure_ascii=False))
        return
    inventory = derive(catalog, args.mobilegym_src, json.loads(args.audit.read_text()))
    inventory.save(args.out)
    print(json.dumps(inventory.derived_from["report"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
