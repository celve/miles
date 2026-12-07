"""Score a policy on MobileGym's test tasks through the recipe's own agent function, one AgentENV sandbox per episode.

The policy is any OpenAI-compatible chat endpoint; for a Miles checkpoint, serve it with SGLang first::

    python -m sglang.launch_server --model-path <run>/hf/iter_<n> --port 30000
    python -m examples.experimental.browser_page.recipes.mobilegym.evaluate \\
        --base-url http://127.0.0.1:30000 --out /tmp/mobilegym-test.jsonl

Sampling is MobileGym's evaluation setting (temperature 0.1, top-p 0.95). Each line of ``--out`` is one episode; the
summary prints the mean reward and success rate, an episode the infrastructure aborted counting 0 as Miles' evaluation
counts it, and per-suite and per-difficulty rows. Run from the repository root, from a host near AgentENV (us-west),
with the e2b SDK and the AgentENV endpoint variables the launcher needs.
"""

import argparse
import asyncio
import json
import multiprocessing
import os
import sys
from collections import defaultdict
from pathlib import Path

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_agent import dataset_row, run

from miles.rollout.agentic.errors import InfraAbort
from miles.rollout.agentic.rollout_limits import SCOPE_ENV_VAR
from miles.rollout.agentic.sandbox_run import RUN_ID_ENV_VAR, sweep_on_exit

TASKS_DIR = Path(__file__).resolve().parent / "tasks"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base-url", required=True, help="the endpoint's root; requests go to <base-url>/v1/chat/completions"
    )
    parser.add_argument("--model", default="default", help="the request's model name")
    parser.add_argument("--api-key-file", help="a file holding a bearer token for the endpoint")
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--limit", type=int, help="score only the first N tasks")
    parser.add_argument("--concurrency", type=_positive, default=96, help="episodes at once, over all processes")
    parser.add_argument(
        "--processes", type=_positive, default=4, help="driver processes; one saturates a core near 128 pages"
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--out", required=True, help="JSONL, one line per episode")
    return parser.parse_args(argv)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def split_concurrency(concurrency: int, processes: int, tasks: int) -> list[int]:
    """Each driver process's share of *concurrency*, summing to it, with no process given none."""
    processes = max(1, min(processes, tasks, concurrency))
    return [concurrency // processes + (i < concurrency % processes) for i in range(processes)]


def load_tasks(split: str, limit: int | None) -> list[dict]:
    with open(TASKS_DIR / f"{split}.jsonl") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return records[:limit] if limit is not None else records


async def score(record: dict, args: argparse.Namespace, headers: dict) -> dict:
    row = dataset_row(record)
    request_kwargs = {
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }
    summary = {k: record.get(k) for k in ("task_id", "task_seed", "suite", "difficulty")}
    try:
        result = await run(args.base_url, row["prompt"], request_kwargs, row["metadata"], headers=headers)
    except InfraAbort as e:
        return {**summary, "reward": 0.0, "aborted": e.exit_status, "error": str(e)[:500]}
    report = result["browser_page"]["reward_report"]
    return {
        **summary,
        "reward": result["reward"],
        "is_correct": bool(report.get("is_correct", False)),
        "exit_status": result["exit_status"],
        "stop_reason": (report.get("episode") or {}).get("stop_reason"),
        **{k: v for k, v in result["browser_page"].items() if k != "reward_report"},
        "report": report,
    }


async def score_all(records: list[dict], args: argparse.Namespace, concurrency: int) -> list[dict]:
    headers = {}
    if args.api_key_file:
        headers["Authorization"] = "Bearer " + Path(args.api_key_file).expanduser().read_text().strip()
    gate = asyncio.Semaphore(concurrency)

    async def one(record: dict) -> dict:
        async with gate:
            row = await score(record, args, headers)
            print(json.dumps({k: row.get(k) for k in ("task_id", "reward", "stop_reason", "aborted")}), flush=True)
            return row

    return await asyncio.gather(*(one(record) for record in records))


def _score_chunk(records: list[dict], args: argparse.Namespace, concurrency: int) -> list[dict]:
    return asyncio.run(score_all(records, args, concurrency))


def summarize(rows: list[dict]) -> str:
    lines = [_line("all", rows)]
    for key in ("suite", "difficulty"):
        groups = defaultdict(list)
        for row in rows:
            groups[row.get(key)].append(row)
        lines += [_line(f"{key}={name}", group) for name, group in sorted(groups.items(), key=lambda kv: str(kv[0]))]
    return "\n".join(lines)


def _line(name: str, rows: list[dict]) -> str:
    mean = sum(row["reward"] for row in rows) / len(rows)
    success = sum(bool(row.get("is_correct")) for row in rows) / len(rows)
    aborted = sum("aborted" in row for row in rows)
    refused = sum(row.get("exit_status") == "model_refused" for row in rows)
    return f"{name:<32} n={len(rows):<4} reward={mean:.4f} success={success:.4f} aborted={aborted} refused={refused}"


def main(argv=None) -> None:
    args = parse_args(argv)
    run_id = os.environ.setdefault(RUN_ID_ENV_VAR, f"mobilegym-eval-{os.getpid()}")
    # the driver processes share one create limit and one pacing slot, as a rollout's agent processes do
    os.environ[SCOPE_ENV_VAR] = f"browser-page-{run_id}"
    with sweep_on_exit(run_id):
        rows = _score(load_tasks(args.split, args.limit), args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(summarize(rows))
    sys.exit(0 if rows and not all("aborted" in row for row in rows) else 1)


def _score(records: list[dict], args: argparse.Namespace) -> list[dict]:
    shares = split_concurrency(args.concurrency, args.processes, len(records))
    processes = len(shares)
    chunks = [records[i::processes] for i in range(processes)]
    if processes == 1:
        return _score_chunk(records, args, shares[0])
    # leaving the block terminates the scoring processes, so a SIGTERM sweeps at once rather than after every chunk
    with multiprocessing.Pool(processes) as pool:
        return [
            row
            for chunk in pool.starmap(_score_chunk, zip(chunks, [args] * processes, shares, strict=True))
            for row in chunk
        ]


if __name__ == "__main__":
    main()
