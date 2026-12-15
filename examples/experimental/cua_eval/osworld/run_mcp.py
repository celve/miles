"""Run OSWorld-MCP's own harness (``osworld/run_multienv_e2e.py``, ``OwlAgent``) on AgentENV against an OpenAI endpoint.

OSWorld-MCP ships files to merge into an upstream OSWorld tree. ``prepare`` makes that tree: a copy of an upstream
checkout with OSWorld-MCP's ``osworld/`` files laid over it, at ``<out>/osworld`` (the runner imports both
``osworld.mm_agents`` and ``mm_agents``). ``run`` then starts the runner there with these runtime additions:

1. Every ``DesktopEnv`` is an ``agentenv`` one (``provider.py``); the runner hardcodes ``provider_name="docker"``.
2. OSWorld-MCP's ``DesktopEnv`` predates upstream's ``vm_machine``, which upstream's Chrome getters call; it is added.
3. ``--thinking off|on`` reaches SGLang as ``chat_template_kwargs.enable_thinking``: ``OwlAgent`` sends a fixed
   ``extra_body`` and Qwen3.8's template defaults to thinking on.
4. Token usage per completion goes to ``usage.jsonl`` in the task's result directory, as in ``run_qwen.py``.

Use ``template.py --mcp-dir`` for the desktop; ``--action_space mcp`` runs with tools, ``pyautogui`` without.

    python -m examples.experimental.cua_eval.osworld.run_mcp prepare --osworld OSWorld --osworld-mcp OSWorld-MCP --out mcp-tree
    cd mcp-tree/osworld && python -m examples.experimental.cua_eval.osworld.run_mcp run --thinking off -- \\
        --api_url http://127.0.0.1:30000/v1 --api_key EMPTY --model qwen3.8-27b --action_space mcp \\
        --max_steps 50 --max_trajectory_length 50 --num_envs 32 --test_all_meta_path <tasks.json> --result_dir results
"""

import argparse
import os
import shutil
import sys
from pathlib import Path


def prepare(osworld: Path, osworld_mcp: Path, out: Path) -> None:
    tree = out / "osworld"
    if tree.exists():
        raise SystemExit(f"{tree} exists")
    shutil.copytree(osworld, tree, ignore=shutil.ignore_patterns(".git", "results", "logs", "cache", "docker_vm_data"))
    shutil.copytree(osworld_mcp / "osworld", tree, dirs_exist_ok=True)
    for name in ("test_all.json", "has_tool.json", "tool_list.txt", *[f"task_with_{n}_tools.json" for n in range(5)]):
        shutil.copy2(osworld_mcp / "evaluation_examples" / name, tree / "evaluation_examples" / f"mcp_{name}")
    (tree / "logs").mkdir()
    print(tree)


def _patch_env(thinking: bool) -> None:
    import desktop_env.desktop_env as de
    from openai.resources.chat.completions import Completions

    from .provider import PROVIDER_NAME, install

    install()
    init = de.DesktopEnv.__init__

    def agentenv_init(self, *args, **kwargs):
        kwargs["provider_name"] = PROVIDER_NAME
        init(self, *args, **kwargs)

    de.DesktopEnv.__init__ = agentenv_init
    if not hasattr(de.DesktopEnv, "vm_machine"):
        de.DesktopEnv.vm_machine = property(lambda self: self.controller.get_vm_machine())

    create = Completions.create

    def create_with_thinking(self, *args, **kwargs):
        extra_body = dict(kwargs.get("extra_body") or {})
        extra_body["chat_template_kwargs"] = {
            **extra_body.get("chat_template_kwargs", {}),
            "enable_thinking": thinking,
        }
        kwargs["extra_body"] = extra_body
        return create(self, *args, **kwargs)

    Completions.create = create_with_thinking


def run(thinking: bool, runner_args: list[str]) -> None:
    import multiprocessing
    import runpy

    tree = Path.cwd()
    sys.path[:0] = [str(tree), str(tree.parent)]
    # The runner builds every env in this process and forks workers that must inherit the patches.
    multiprocessing.set_start_method("fork", force=True)
    os.environ.setdefault("OSWORLD_RECORDING_UPDATE", "off")
    _patch_env(thinking)
    import lib_run_single_e2e

    from .run_qwen import record_usage

    record_usage(lib_run_single_e2e)
    sys.argv = [str(tree / "run_multienv_e2e.py"), *runner_args]
    runpy.run_path(sys.argv[0], run_name="__main__")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--osworld", type=Path, required=True)
    p.add_argument("--osworld-mcp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--thinking", choices=["off", "on"], default="off")
    r.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.osworld, args.osworld_mcp, args.out)
    else:
        rest = args.runner_args[1:] if args.runner_args[:1] == ["--"] else args.runner_args
        run(args.thinking == "on", rest)


if __name__ == "__main__":
    main()
