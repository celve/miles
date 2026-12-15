"""Replay recorded OSWorld screenshots through OSWorld's own Qwen agent against an endpoint, and check its parser.

No VM: each task's recorded screenshots (from an OSWorld result directory) are fed in step order to
`mm_agents.qwen.QwenAgent.predict`, which builds its upstream prompt, calls the endpoint and parses the reply.
The screenshots come from another agent's trajectory, so this checks prompt, transport and parsing, not task success.

    python smoke_osworld_qwen.py --osworld-root OSWorld --result-dir results/pyautogui/screenshot/MiniMax-M3 \
        --task chrome/121ba48f-9e17-48ce-9bc6-a4fb17a7ebba --steps 8 --thinking off \
        --base-url http://HOST:24100/v1 --model qwen3.8-27b --out smoke-off.jsonl
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

TERMINAL_ACTIONS = {"DONE", "FAIL", "WAIT"}


def _step_number(path: Path) -> int:
    return int(re.match(r"step_(\d+)_", path.name).group(1))


def recorded_screenshots(task_dir: Path) -> list[Path]:
    return sorted(task_dir.glob("step_*.png"), key=_step_number)


def classify_actions(actions: list[str]) -> str:
    """`ok` when every action is a terminal token or compiles as Python, `empty` when none, else `invalid`."""
    if not actions:
        return "empty"
    for action in actions:
        if action in TERMINAL_ACTIONS:
            continue
        try:
            compile(action, "<action>", "exec")
        except SyntaxError:
            return "invalid"
    return "ok"


def _install_usage_hook(sink: list):
    import openai.resources.chat.completions as completions

    original = completions.Completions.create

    def create(self, *args, **kwargs):
        response = original(self, *args, **kwargs)
        sink.append(response.usage.model_dump() if response.usage else None)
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
        image_max=20,
        fold_size=10,
        enable_thinking=thinking,
        base_url=args.base_url,
        api_key="EMPTY",
    )


def run_task(task: str, args, usage: list) -> list[dict]:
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
        usage.clear()
        start = time.monotonic()
        response, actions = agent.predict(config["instruction"], {"screenshot": shot.read_bytes()})
        rows.append(
            {
                "task": task,
                "thinking": args.thinking,
                "step": index + 1,
                "screenshot": shot.name,
                "images_in_prompt": min(index + 1, 20),
                "seconds": round(time.monotonic() - start, 3),
                "usage": usage[-1] if usage else None,
                "calls": len(usage),
                "has_think": "<think>" in response
                and bool(response.split("</think>")[0].replace("<think>", "").strip()),
                "parse": classify_actions(actions),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--osworld-root", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True, help="<result_dir>/<action_space>/<obs>/<model>")
    parser.add_argument("--task", action="append", required=True, help="domain/example_id; repeatable")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--thinking", choices=["off", "on"], required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.osworld_root.resolve()))
    usage: list = []
    _install_usage_hook(usage)
    with args.out.open("w") as out:
        for task in args.task:
            for row in run_task(task, args, usage):
                out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
