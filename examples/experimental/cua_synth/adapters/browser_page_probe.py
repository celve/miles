"""Read MobileGym's worlds inside a mobilegym sandbox: suites, templates, screens and base-data state.

Uploaded and run by ``browser_page_catalog.py`` with bench_env on the path (stdlib and MobileGym only); prints one JSON
object. Lists in the state keep their first ``MAX_ROWS`` rows and strings their first ``MAX_CHARS`` characters.
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("MOBILEGYM_ROOT", "/opt/mobilegym"))
APP_URL = os.environ.get("MOBILEGYM_APP_URL", "http://localhost/")
MAX_ROWS, MAX_CHARS, MAX_KEYS, MAX_DEPTH = 6, 120, 60, 7
_ROUTE = re.compile(r"\bpath:\s*'([^']*)'")
_UI_STATE = re.compile(r"\{\s*id:\s*'([^']+)'(?:[^{}]|\{[^{}]*\})*?description:\s*'([^']*)'")
_MANIFEST_ID = re.compile(r"\bid:\s*'([^']+)'")


def compact(value, depth: int = 0):
    if isinstance(value, str):
        return value if len(value) <= MAX_CHARS else value[:MAX_CHARS] + "…"
    if depth >= MAX_DEPTH:
        return "…" if isinstance(value, (dict, list)) else value
    if isinstance(value, list):
        return [compact(v, depth + 1) for v in value[:MAX_ROWS]]
    if isinstance(value, dict):
        return {k: compact(v, depth + 1) for k, v in list(value.items())[:MAX_KEYS]}
    return value


def screens() -> dict[str, list[dict]]:
    """Route paths and their UI states' descriptions, per app id, from each app's navigation declaration."""
    out = {}
    for decl in sorted(
        [*ROOT.glob("apps/*/navigation.declaration.ts"), *ROOT.glob("system/*/navigation.declaration.ts")]
    ):
        manifest = decl.parent / "manifest.ts"
        found = _MANIFEST_ID.search(manifest.read_text()) if manifest.exists() else None
        if not found:
            continue
        text = decl.read_text()
        starts = [(m.start(), m.group(1)) for m in _ROUTE.finditer(text)]
        routes = []
        for i, (start, path) in enumerate(starts):
            block = text[start : starts[i + 1][0] if i + 1 < len(starts) else len(text)]
            routes.append({"path": path, "states": "; ".join(d for _, d in _UI_STATE.findall(block))[:400]})
        out[found.group(1)] = routes
    return out


def _schema(spec: dict) -> dict:
    out = {}
    for key in ("type", "min", "max", "pattern", "source", "description"):
        if key in spec:
            out[key] = spec[key]
    if "values" in spec:
        values = spec["values"]
        out["values"] = values if isinstance(values, (list, dict)) else str(values)
    if "default" in spec and not callable(spec["default"]):
        out["default"] = spec["default"]
    if "sampler" in spec:
        out["sampler"] = spec["sampler"] if isinstance(spec["sampler"], str) else "custom"
    if "fields" in spec:
        out["fields"] = spec["fields"]
    return out


def _criteria(task) -> dict | None:
    """A CriteriaTask's targets; a target computed by a function shows as ``<computed>``."""
    criteria = getattr(task, "criteria", None)  # config-access-exempt: only CriteriaTask has criteria
    return {k: "<computed>" if callable(v) else v for k, v in criteria.items()} if criteria else None


def templates(flow) -> dict[str, list[dict]]:
    import mobilegym_synth

    registry = flow._state.get_task_registry()
    suites = {}
    for suite in registry.list_suites(include_generated=False):
        rows = []
        for name in registry.list_tasks(suite):
            task_id = f"{suite}.{name}"
            task = registry.create_task(task_id)
            try:
                example = task.description
            except Exception:
                example = (task.templates or [""])[0]
            rows.append(
                {
                    "task_id": task_id,
                    "templates": list(task.templates),
                    "example": example,
                    "apps": list(task.apps),
                    "difficulty": task.difficulty,
                    "objective": task.objective,
                    "parameters": {k: _schema(v) for k, v in task.parameters.items()},
                    "answer_fields": task.answer_fields,
                    "criteria": _criteria(task),
                    "expected_changes": list(task.expected_changes),
                    "oracle_kind": mobilegym_synth.oracle_kind(task),
                }
            )
        suites[suite] = rows
    return suites


async def state(flow, app_ids: list[str]) -> dict:
    from bench_env.env.mobile_gym import MobileGymEnv

    cfg = flow.get_config()
    env = MobileGymEnv(url=APP_URL, physical_size=flow.PHYSICAL_SIZE, headless=True, coord_space=cfg.coord_space)
    await env.start()
    try:
        await env.reset(app_ids=None)
        await env.warm_apps(app_ids)
        full = await env.get_state()
    finally:
        await env.close()
    return {"apps": {a: compact(s) for a, s in full.get("apps", {}).items()}, "os": compact(full.get("os", {}))}


def main() -> None:
    import mobilegym_adapter

    flow, _ = mobilegym_adapter._mobilegym()
    suites = templates(flow)
    app_ids = sorted({a for rows in suites.values() for t in rows for a in t["apps"]})
    out = {"suites": suites, "screens": screens(), "state": asyncio.run(state(flow, app_ids))}
    Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
