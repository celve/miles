"""Measure seconds and output tokens per turn on an OpenAI-compatible endpoint, as a CUA agent loads it.

Each simulated episode is a chat that grows one screenshot and one assistant reply per turn, so prompts carry
1..N images, as OSWorld's Qwen agent sends them. `--concurrency` runs that many episodes at once; sweep it to
find where per-turn latency starts to climb.

    python bench_throughput.py --base-url http://127.0.0.1:24100/v1 --model qwen3.8-27b \
        --screenshots shots/ --turns 15 --concurrency 1 8 32 64 128 --thinking off on --out bench.jsonl
"""

import argparse
import asyncio
import base64
import json
import random
import statistics
import time
from pathlib import Path

import httpx

SYSTEM = (
    "You are a computer-use agent on an Ubuntu desktop. Reply with one short sentence of reasoning and then one "
    'action as JSON: {"action": "left_click", "coordinate": [x, y]} with coordinates in 0-999.'
)


def _image_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


async def episode(client, args, images: list[dict], thinking: bool, sink: list, episode_id: int) -> None:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [{"type": "text", "text": "Task: open the Settings app and enable dark mode."}]},
    ]
    for turn in range(args.turns):
        messages[-1]["content"].append(images[(episode_id + turn) % len(images)])
        body = {
            "model": args.model,
            "messages": messages,
            "max_tokens": args.max_tokens,
            "temperature": 1.0,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        start = time.monotonic()
        response = await client.post(f"{args.base_url}/chat/completions", json=body)
        seconds = time.monotonic() - start
        response.raise_for_status()
        payload = response.json()
        usage = payload["usage"]
        sink.append(
            {
                "thinking": thinking,
                "episode": episode_id,
                "turn": turn + 1,
                "images": turn + 1,
                "seconds": round(seconds, 3),
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "finish_reason": payload["choices"][0]["finish_reason"],
            }
        )
        reply = payload["choices"][0]["message"]["content"] or ""
        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user", "content": [{"type": "text", "text": "Next screenshot:"}]})


def summarize(rows: list[dict], wall: float) -> dict:
    def pct(values, q):
        values = sorted(values)
        return values[min(len(values) - 1, int(q * len(values)))] if values else None

    first = [r for r in rows if r["images"] == 1]
    last_images = max(r["images"] for r in rows)
    last = [r for r in rows if r["images"] == last_images]
    return {
        "turns": len(rows),
        "wall_seconds": round(wall, 1),
        "turns_per_minute": round(60 * len(rows) / wall, 1),
        "s_per_turn_p50": pct([r["seconds"] for r in rows], 0.5),
        "s_per_turn_p90": pct([r["seconds"] for r in rows], 0.9),
        "out_tokens_mean": round(statistics.mean(r["completion_tokens"] for r in rows), 1),
        "s_per_turn_1img_p50": pct([r["seconds"] for r in first], 0.5),
        "out_tokens_1img_mean": round(statistics.mean(r["completion_tokens"] for r in first), 1),
        f"s_per_turn_{last_images}img_p50": pct([r["seconds"] for r in last], 0.5),
        f"out_tokens_{last_images}img_mean": round(statistics.mean(r["completion_tokens"] for r in last), 1),
        f"prompt_tokens_{last_images}img_mean": round(statistics.mean(r["prompt_tokens"] for r in last)),
        "length_capped": sum(r["finish_reason"] == "length" for r in rows),
    }


async def run(args) -> None:
    paths = sorted(args.screenshots.glob("*.png"))
    random.Random(0).shuffle(paths)
    images = [_image_part(p) for p in paths]
    limits = httpx.Limits(max_connections=max(args.concurrency) + 8)
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        with args.out.open("a") as out:
            for thinking in args.thinking:
                for concurrency in args.concurrency:
                    rows: list[dict] = []
                    start = time.monotonic()
                    await asyncio.gather(
                        *(episode(client, args, images, thinking == "on", rows, i) for i in range(concurrency))
                    )
                    summary = {
                        "thinking": thinking,
                        "concurrency": concurrency,
                        **summarize(rows, time.monotonic() - start),
                    }
                    print(json.dumps(summary), flush=True)
                    out.write(json.dumps({"summary": summary, "turns": rows}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--screenshots", type=Path, required=True, help="directory of PNG screenshots")
    parser.add_argument("--turns", type=int, default=15)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1])
    parser.add_argument("--thinking", choices=["off", "on"], nargs="+", default=["off"])
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
