"""Replay recorded OSWorld screenshots through OSWorld's own Qwen agent against an endpoint, and check its parser.

No VM: each task's recorded screenshots (from an OSWorld result directory) are fed in step order to
`mm_agents.qwen.QwenAgent.predict`, which builds its upstream prompt, calls the endpoint and parses the reply.
The screenshots come from another agent's trajectory, so this checks prompt, transport and parsing, not task success.
Each reply is `tool_call` when upstream's parser turned a tool call into actions that compile, `fallback` when it
dispatched nothing (no call, an unknown action, or one missing its arguments) and substituted WAIT or FAIL, and
`invalid` when it returned no action or one that does not compile.

    python smoke_osworld_qwen.py run --osworld-root OSWorld --result-dir results/pyautogui/screenshot/MiniMax-M3 \
        --task chrome/121ba48f-9e17-48ce-9bc6-a4fb17a7ebba --steps 8 --thinking off \
        --base-url http://HOST:24100/v1 --model qwen3.8-27b --out smoke-off.jsonl
    python smoke_osworld_qwen.py rescore --osworld-root OSWorld smoke-off.jsonl   # reclassify stored replies
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

TERMINAL_ACTIONS = {"DONE", "FAIL", "WAIT"}
IMAGE_MAX, FOLD_SIZE = 20, 10


def _step_number(path: Path) -> int:
    return int(re.match(r"step_(\d+)_", path.name).group(1))


def recorded_screenshots(task_dir: Path) -> list[Path]:
    return sorted(task_dir.glob("step_*.png"), key=_step_number)


# Upstream actions whose dispatch itself emits a terminal token, so that token is not the empty-dispatch fallback.
TERMINAL_EMITTING = {"wait", "screenshot", "terminate", "call_user"}


def classify_reply(response: str, actions: list[str]) -> str:
    from mm_agents.qwen.parser import iter_tool_call_params

    if not actions:
        return "invalid"
    for action in actions:
        if action in TERMINAL_ACTIONS:
            continue
        try:
            compile(action, "<action>", "exec")
        except SyntaxError:
            return "invalid"
    if all(action in TERMINAL_ACTIONS for action in actions):
        called = {params.get("action") for params in iter_tool_call_params(response)}
        if not called & TERMINAL_EMITTING:
            return "fallback"
    return "tool_call"


def _count_images(messages: list[dict]) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )


def _install_request_hook(sink: list):
    import openai.resources.chat.completions as completions

    original = completions.Completions.create

    def create(self, *args, **kwargs):
        response = original(self, *args, **kwargs)
        usage = response.usage.model_dump() if response.usage else None
        sink.append({"usage": usage, "images": _count_images(kwargs["messages"])})
        return response

    completions.Completions.create = create


def make_agent(thinking: bool, args):
    from mm_agents.qwen import QwenAgent

    class EndpointQwenAgent(QwenAgent):
        # Upstream sends enable_thinking only to DashScope; SGLang reads it from chat_template_kwargs.
        def _build_payload(self, messages):
            payload = super()._build_payload(messages)
            extra_body = dict(payload.get("extra_body") or {})
            extra_body["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
            payload["extra_body"] = extra_body
            return payload

    # Defaults are scripts/python/run_multienv_qwen.py's.
    return EndpointQwenAgent(
        model=args.model,
        max_tokens=args.max_tokens,
        top_p=0.9,
        temperature=0.0,
        coordinate_type="relative",
        history_n=100,
        image_max=IMAGE_MAX,
        fold_size=FOLD_SIZE,
        enable_thinking=thinking,
        base_url=args.base_url,
        api_key="EMPTY",
    )


def run_task(task: str, args, calls: list) -> list[dict]:
    domain, example_id = task.split("/")
    config = json.loads(
        (args.osworld_root / "evaluation_examples/examples" / domain / f"{example_id}.json").read_text()
    )
    shots = recorded_screenshots(args.result_dir / domain / example_id)[: args.steps]
    if not shots:
        raise SystemExit(f"no step_*.png under {args.result_dir / domain / example_id}")
    agent = make_agent(args.thinking == "on", args)
    agent.reset()
    rows = []
    for index, shot in enumerate(shots):
        calls.clear()
        start = time.monotonic()
        response, actions = agent.predict(config["instruction"], {"screenshot": shot.read_bytes()})
        rows.append(
            {
                "task": task,
                "thinking": args.thinking,
                "step": index + 1,
                "screenshot": shot.name,
                "images_in_prompt": calls[-1]["images"] if calls else None,
                "seconds": round(time.monotonic() - start, 3),
                "usage": calls[-1]["usage"] if calls else None,
                "calls": len(calls),
                "has_think": "<think>" in response
                and bool(response.split("</think>")[0].replace("<think>", "").strip()),
                "parse": classify_reply(response, actions),
                "actions": actions,
                "response": response,
            }
        )
        print(
            json.dumps({k: rows[-1][k] for k in ("task", "thinking", "step", "seconds", "parse", "actions")}),
            flush=True,
        )
        if any(action in ("DONE", "FAIL") for action in actions):
            break
    return rows


def rescore(path: Path) -> None:
    """Reclassify stored replies and recount images with upstream's folding, for logs written before both existed."""
    from mm_agents.qwen.history import update_folding_state

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    folded = {}
    for row in rows:
        folded[row["task"]] = update_folding_state(row["step"], folded.get(row["task"], 0), IMAGE_MAX, FOLD_SIZE)
        row["images_in_prompt"] = row["step"] - folded[row["task"]]
        row["parse"] = classify_reply(row["response"], row["actions"])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--osworld-root", type=Path, required=True)
    run.add_argument("--result-dir", type=Path, required=True, help="<result_dir>/<action_space>/<obs>/<model>")
    run.add_argument("--task", action="append", required=True, help="domain/example_id; repeatable")
    run.add_argument("--steps", type=int, default=8)
    run.add_argument("--thinking", choices=["off", "on"], required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--max-tokens", type=int, default=32768)
    run.add_argument("--out", type=Path, required=True)
    again = sub.add_parser("rescore")
    again.add_argument("--osworld-root", type=Path, required=True)
    again.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()

    sys.path.insert(0, str(args.osworld_root.resolve()))
    if args.command == "rescore":
        for path in args.logs:
            rescore(path)
        return
    calls: list = []
    _install_request_hook(calls)
    with args.out.open("w") as out:
        for task in args.task:
            for row in run_task(task, args, calls):
                out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
