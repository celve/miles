"""Record the instruction MobileGym renders for each recipe train task at its seed, on one template.

MobileGym samples a task's parameters from the simulator's state, so its prompt exists only after `/task/reset`.
This resets every train row in a sandbox of the template, twice in separate sandboxes, and writes the rendered
prompts once both agree; `runtime_catalog` reads the file and refuses one made on another template.

    python -m examples.experimental.cua_synth.mobilegym_prompts [--template mobilegym-<digest>] [--workers 8]

Takes the endpoint and key variables ``browser_page/template/build_template.py`` documents.
"""

import argparse
import asyncio
import json
from pathlib import Path

from examples.experimental.browser_page.recipes.mobilegym import mobilegym_adapter, mobilegym_template
from examples.experimental.browser_page.sandbox import SandboxSpec, open_sandbox

PROMPTS = Path(__file__).with_name("adapters") / "mobilegym_train_prompts.jsonl"
TRAIN = mobilegym_template.HERE / "tasks" / "train.jsonl"


async def _render(rows: list[dict], spec: SandboxSpec, workers: int) -> dict[str, str]:
    queue: asyncio.Queue = asyncio.Queue()
    for row in rows:
        queue.put_nowait(row)
    rendered: dict[str, str] = {}

    async def worker():
        async with open_sandbox(spec) as client:
            while not queue.empty():
                row = queue.get_nowait()
                await client.reset({"url": mobilegym_adapter.APP_URL, **mobilegym_adapter.DEVICE})
                info = await client.task_reset(mobilegym_adapter.task_record(row))
                rendered[row["task_id"]] = info["instruction"]

    await asyncio.gather(*(worker() for _ in range(workers)))
    return rendered


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--template", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", nargs="*", help="task ids to render (default: every train row)")
    p.add_argument("--out", type=Path, default=PROMPTS)
    args = p.parse_args(argv)
    template = args.template or mobilegym_template.alias()
    rows = [json.loads(line) for line in TRAIN.read_text().splitlines()]
    if args.only:
        rows = [r for r in rows if r["task_id"] in args.only]
    spec = SandboxSpec(template=template, ttl_s=1800, metadata={"recipe": "cua-synth-mobilegym-prompts"})
    first, second = (asyncio.run(_render(rows, spec, args.workers)) for _ in range(2))
    differ = sorted(t for t in first if first[t] != second.get(t))
    if differ:
        raise SystemExit(f"two resets rendered different prompts for {differ[:5]}")
    args.out.write_text(
        "".join(
            json.dumps(
                {
                    "task_id": r["task_id"],
                    "task_seed": r["task_seed"],
                    "template": template,
                    "instruction": first[r["task_id"]],
                },
                ensure_ascii=False,
            )
            + "\n"
            for r in rows
        )
    )
    print(f"{len(rows)} prompts on {template} -> {args.out}")


if __name__ == "__main__":
    main()
