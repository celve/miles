"""Build ``browser_page_catalog.json`` and ``browser_page_tasks.jsonl``, the browser-page worlds the generator sees.

One mobilegym sandbox runs ``browser_page_probe.py`` beside the recipe's adapter: MobileGym's suites and templates
with their parameter schemas, each app's screens from its navigation declaration, and each app's base-data state
after warm-up. A world is a suite; its apps are the apps its templates name, and a suite naming none (``launcher``)
is left out. The task map is one line per template the generator may see (MobileGym's benchmark test split is left
out), ``{task_id, world_id, instruction, app, mobilegym_split}``, for strategies that start from MobileGym task ids.

    python -m examples.experimental.cua_synth.adapters.browser_page_catalog [--template mobilegym-<digest>]

Takes the endpoint and key variables ``browser_page/template/build_template.py`` documents.
"""

import argparse
import getpass
import json
import time
from pathlib import Path

from examples.experimental.browser_page.recipes.mobilegym import mobilegym_template
from examples.experimental.cua_synth.adapters import browser_page

HERE = Path(__file__).resolve().parent
PROBE = HERE / "browser_page_probe.py"
TASKS = HERE / "browser_page_tasks.jsonl"
RECIPE_TASKS = mobilegym_template.HERE / "tasks"
SANDBOX_DIR = "/tmp/cua_synth"
_STATE_NOTE = "Each app's base data after warm-up; lists show their first rows only."


def mobilegym_splits() -> dict[str, str]:
    splits = {}
    for split in ("train", "test"):
        for line in (RECIPE_TASKS / f"{split}.jsonl").read_text().splitlines():
            splits[json.loads(line)["task_id"]] = split
    return splits


def assemble(probe: dict, splits: dict[str, str]) -> dict:
    """The catalog from the probe's output."""
    apps = {
        app: {"state": state, "screens": probe["screens"].get(app, [])}
        for app, state in probe["state"]["apps"].items()
    }
    worlds = {}
    for suite, rows in sorted(probe["suites"].items()):
        suite_apps = sorted({a for t in rows for a in t["apps"]})
        if not suite_apps:  # launcher tasks start from the home screen and name no app state
            continue
        worlds[suite] = {
            "apps": suite_apps,
            "description": f"MobileGym suite {suite!r} over {', '.join(suite_apps)}. {_STATE_NOTE}",
            "templates": [{**t, "mobilegym_split": splits.get(t["task_id"], "none")} for t in rows],
        }
    return {"version": 1, "template": probe.get("template"), "worlds": worlds, "apps": apps}


def task_map(catalog: dict) -> list[dict]:
    """One row per template the generator may see; MobileGym's benchmark test templates are left out."""
    return [
        {
            "task_id": t["task_id"],
            "world_id": world_id,
            "instruction": t["example"],
            "app": t["apps"][0] if len(t["apps"]) == 1 else None,
            "mobilegym_split": t["mobilegym_split"],
        }
        for world_id, world in catalog["worlds"].items()
        for t in browser_page.generator_templates(world)
    ]


def run_probe(template: str) -> dict:
    from e2b import Sandbox

    build_template = mobilegym_template.build_template
    box = Sandbox.create(
        template=template, timeout=3600, metadata={"cua-synth-catalog": getpass.getuser()}, **build_template.api_opts()
    )
    try:
        box.files.write(f"{SANDBOX_DIR}/browser_page_probe.py", PROBE.read_text())
        run = (
            f"cd {SANDBOX_DIR} && PYTHONPATH={build_template.SANDBOX_ADAPTER_DIR} "
            f"MOBILEGYM_ROOT={mobilegym_template.MOBILEGYM_ROOT} python3 browser_page_probe.py out.json"
        )
        box.commands.run(run, timeout=1800)
        return json.loads(box.files.read(f"{SANDBOX_DIR}/out.json"))
    finally:
        box.kill(**build_template.api_opts())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", default=None, help="mobilegym template alias (default: the recipe's)")
    parser.add_argument("--map-only", action="store_true", help="rewrite the task map from the committed catalog")
    args = parser.parse_args()
    if args.map_only:
        rows = task_map(browser_page.load_catalog())
        TASKS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        return
    template = args.template or mobilegym_template.alias()
    start = time.monotonic()
    probe = {**run_probe(template), "template": template}
    catalog = assemble(probe, mobilegym_splits())
    rows = task_map(catalog)
    browser_page.CATALOG.write_text(json.dumps(catalog, ensure_ascii=False, indent=1) + "\n")
    TASKS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(
        json.dumps(
            {"worlds": len(catalog["worlds"]), "apps": len(catalog["apps"]), "generator_templates": len(rows)}
            | {"wall_s": round(time.monotonic() - start, 1)}
        )
    )


if __name__ == "__main__":
    main()
