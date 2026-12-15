"""Run OSWorld-MCP's own harness (``osworld/run_multienv_e2e.py``, ``OwlAgent``) on AgentENV against an OpenAI endpoint.

OSWorld-MCP ships files to merge into an upstream OSWorld tree. ``prepare`` makes that tree: a copy of an upstream
checkout with OSWorld-MCP's ``osworld/`` files laid over it, at ``<out>/osworld`` (the runner imports both
``osworld.mm_agents`` and ``mm_agents``). ``run`` then starts the runner there with these runtime additions:

1. Every ``DesktopEnv`` is an ``agentenv`` one (``provider.py``); the runner hardcodes ``provider_name="docker"``.
2. OSWorld-MCP's ``DesktopEnv`` predates upstream's ``vm_machine``, which upstream's Chrome getters call; it is added.
3. ``--thinking off|on`` reaches SGLang as ``chat_template_kwargs.enable_thinking``: ``OwlAgent`` sends a fixed
   ``extra_body`` and Qwen3.8's template defaults to thinking on.
4. Token usage per completion goes to ``usage.jsonl`` in the task's result directory, as in ``run_qwen.py``.
5. With ``--action_space mcp``, an empty tool list fails the task: upstream turns a broken guest client into a
   GUI-only prompt that still scores.

``--template`` is the ``template.py --mcp-dir`` alias, for both action spaces; ``--action_space mcp`` runs with tools,
``pyautogui`` without. ``prepare`` drops the meta files' tasks that upstream has retired (``da46d875``), and ``run``
refuses a meta file naming a config the tree lacks: the runner opens configs outside its try, so one missing file
ends that worker's whole shard.

    python -m examples.experimental.cua_eval.osworld.run_mcp prepare --osworld OSWorld --osworld-mcp OSWorld-MCP --out mcp-tree
    cd mcp-tree/osworld && python -m examples.experimental.cua_eval.osworld.run_mcp run --template osworld-mcp-<digest> \\
        --thinking off -- \\
        --api_url http://127.0.0.1:30000/v1 --api_key EMPTY --model qwen3.8-27b --action_space mcp \\
        --max_steps 50 --max_trajectory_length 50 --num_envs 32 --test_all_meta_path <tasks.json> --result_dir results
"""

import argparse
import json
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
    shutil.copy2(
        osworld_mcp / "evaluation_examples" / "tool_list.txt", tree / "evaluation_examples" / "mcp_tool_list.txt"
    )
    for name in ("test_all.json", "has_tool.json", *[f"task_with_{n}_tools.json" for n in range(5)]):
        meta = json.loads((osworld_mcp / "evaluation_examples" / name).read_text())
        kept = {d: [t for t in ids if _config(tree / "evaluation_examples", d, t).exists()] for d, ids in meta.items()}
        for d, ids in meta.items():
            for t in sorted(set(ids) - set(kept[d])):
                print(f"{name}: dropped {d}/{t}, which {osworld} no longer has")
        (tree / "evaluation_examples" / f"mcp_{name}").write_text(json.dumps(kept, indent=2) + "\n")
    (tree / "logs").mkdir()
    print(tree)


def _config(base: Path, domain: str, task_id: str) -> Path:
    return base / "examples" / domain / f"{task_id}.json"


def _check_args(runner_args: list[str]) -> str:
    """Refuse a launch whose meta file the runner would trip on; return the action space."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--test_all_meta_path")
    p.add_argument("--test_config_base_dir", default="evaluation_examples")
    p.add_argument("--action_space", default="pyautogui")
    args, _ = p.parse_known_args(runner_args)
    if not args.test_all_meta_path:
        raise SystemExit("pass --test_all_meta_path: the runner's default names a file this tree lacks")
    meta = json.loads(Path(args.test_all_meta_path).read_text())
    missing = [
        f"{d}/{t}"
        for d, ids in meta.items()
        for t in ids
        if not _config(Path(args.test_config_base_dir), d, t).exists()
    ]
    if missing:
        raise SystemExit(f"{args.test_all_meta_path} names {len(missing)} missing configs: {missing[:5]}")
    return args.action_space


def _patch_env(thinking: bool, require_tools: bool) -> None:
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
    if require_tools:
        get_tools = de.DesktopEnv.get_mcp_tool_list

        def get_tools_or_fail(self, tool_name):
            tools = get_tools(self, tool_name)
            if not tools:
                raise RuntimeError(f"the guest's MCP client listed no tools for {tool_name!r}")
            return tools

        de.DesktopEnv.get_mcp_tool_list = get_tools_or_fail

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


def run(template: str, thinking: bool, runner_args: list[str]) -> None:
    import multiprocessing
    import runpy

    if not template.startswith("osworld-mcp-"):
        raise SystemExit(f"{template} is not an MCP template alias (template.py --mcp-dir prints one)")
    os.environ["OSWORLD_AGENTENV_TEMPLATE"] = template
    action_space = _check_args(runner_args)
    tree = Path.cwd()
    sys.path[:0] = [str(tree), str(tree.parent)]
    # The runner builds every env in this process and forks workers that must inherit the patches.
    multiprocessing.set_start_method("fork", force=True)
    os.environ.setdefault("OSWORLD_RECORDING_UPDATE", "off")
    _patch_env(thinking, require_tools=action_space == "mcp")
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
    r.add_argument("--template", default=os.environ.get("OSWORLD_AGENTENV_TEMPLATE"))
    r.add_argument("--thinking", choices=["off", "on"], default="off")
    r.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.osworld, args.osworld_mcp, args.out)
    else:
        rest = args.runner_args[1:] if args.runner_args[:1] == ["--"] else args.runner_args
        if not args.template:
            raise SystemExit("pass --template (or OSWORLD_AGENTENV_TEMPLATE): the MCP template's alias")
        run(args.template, args.thinking == "on", rest)


if __name__ == "__main__":
    main()
