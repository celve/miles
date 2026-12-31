"""Upstream OSWorld's QwenAgent as a Miles agent function, for GRPO on CUA-Gym and HybridCUA.

One call is one episode: it builds an AgentENV desktop for the task, runs QwenAgent
against the session URL, and returns the task's score for ``reward_func`` to read. The session
server records each model call as a training sample and a fold starts a new training root.

**Training folds at 10/5, evaluation keeps upstream's 20/10** (Linyu, 2026-12-18). Every harness
knob comes from upstream's own parser rather than a copy here -- ``_upstream_run_args`` runs
``run_multienv_qwen.py`` with a patched ``sys.argv`` and reads the ``args`` it builds at import,
so training inherits evaluation's agent defaults. Training skips recording and grades in memory.

An episode whose grader produced no score raises ``InfraAbort`` rather than scoring 0 or -1: a
broken grader is not the policy's doing, and ``cua_rl_reward``'s -1.0 sentinel fed in as a reward
would teach the model to avoid that task. See ``rl_pools.cua_rl_reward``.

Env vars, read wherever the rollout runs:
  OSWORLD_DIR              the OSWorld checkout (required)
  CUA_RL_TASKS_DIR         where ``rl_pools.materialize`` wrote ``examples/<source>/<id>.json``
  CUA_RL_MODEL             served model name (default qwen3.8-27b)
  CUA_RL_IMAGE_MAX         screenshots kept before folding (default 10)
  CUA_RL_FOLD_SIZE         screenshots folded away at a time (default 5)
  CUA_RL_MAX_STEPS         steps per episode (launcher default 50)
  CUA_RL_MAX_TOKENS        response tokens per turn (launcher default 2048)
  CUA_RL_STRUCTURED_TERMINATION  require an explicit terminal tool call (launcher sets 1, unset keeps raw scores)
  CUA_RL_MAX_DESKTOPS      episodes holding a desktop at once (16 without a launcher)
  CUA_RL_RESET_SETTLE_SECONDS  delay after task setup, before the reset screenshot
  CUA_RL_EVAL_SETTLE_SECONDS   delay after the final turn, before grading
  CUA_RL_ENABLE_THINKING   whether to pass --enable_thinking (default 1; 0/false turns thinking off)
  E2B_API_URL, E2B_SANDBOX_URL, E2B_API_KEY_FILE, OSWORLD_AGENTENV_TEMPLATE, OSWORLD_AGENTENV_LOCK
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from miles.rollout.agentic.agent_function import InfraAbort
from miles.rollout.agentic.rollout_limits import rollout_semaphore
from miles.rollout.agentic.session import openai_session_url

logger = logging.getLogger(__name__)

REWARD_KEY = "cua_reward"
UNGRADED = -1.0
_API_KEY = "EMPTY"
_DESKTOP_SLOTS = "agentenv_desktops"
_DEFAULT_MAX_DESKTOPS = 16
RESET_SETTLE_SECONDS = 5
EVAL_SETTLE_SECONDS = 3

WORKER_ENV = (
    "OSWORLD_DIR",
    "CUA_RL_TASKS_DIR",
    "CUA_RL_MODEL",
    "CUA_RL_IMAGE_MAX",
    "CUA_RL_FOLD_SIZE",
    "CUA_RL_MAX_STEPS",
    "CUA_RL_MAX_TOKENS",
    "CUA_RL_STRUCTURED_TERMINATION",
    "CUA_RL_MAX_DESKTOPS",
    "CUA_RL_RESET_SETTLE_SECONDS",
    "CUA_RL_EVAL_SETTLE_SECONDS",
    "CUA_RL_ENABLE_THINKING",
    "E2B_API_URL",
    "E2B_SANDBOX_URL",
    "E2B_API_KEY_FILE",
    "OSWORLD_AGENTENV_TEMPLATE",
    "OSWORLD_AGENTENV_LOCK",
)


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"invalid {name}={raw!r}; expected 1/0 or true/false")


def _harness_argv() -> list[str]:
    """The flags LIN-4047's screening pass ran under, plus the training fold window.

    Everything absent here keeps upstream's own default. `--image_max` and `--fold_size` are
    upstream's own flags, so 10/5 is this harness configured differently, not a second harness.
    """
    argv = [
        "--provider_name", "agentenv",
        "--headless",
        "--no-enable_proxy",
        "--model", os.environ.get("CUA_RL_MODEL", "qwen3.8-27b"),
        "--max_steps", os.environ.get("CUA_RL_MAX_STEPS", "100"),
        "--image_max", os.environ.get("CUA_RL_IMAGE_MAX", "10"),
        "--fold_size", os.environ.get("CUA_RL_FOLD_SIZE", "5"),
    ]
    if max_tokens := os.environ.get("CUA_RL_MAX_TOKENS"):
        argv.extend(["--max_tokens", max_tokens])
    argv.extend(["--top_p", "1.0"])
    if _env_flag("CUA_RL_ENABLE_THINKING", default=True):
        argv.append("--enable_thinking")
    return argv


def _max_desktops() -> int:
    raw = os.environ.get("CUA_RL_MAX_DESKTOPS", "").strip()
    return int(raw) if raw else _DEFAULT_MAX_DESKTOPS


def _osworld_dir() -> Path:
    if not (raw := os.environ.get("OSWORLD_DIR", "").strip()):
        raise InfraAbort("missing_osworld_dir", "OSWORLD_DIR is unset; it must name the OSWorld checkout")
    path = Path(raw).resolve()
    if not (path / "scripts/python/run_multienv_qwen.py").exists():
        raise InfraAbort("missing_osworld_dir", f"{path} does not look like an OSWorld checkout")
    return path


def _prepare_process() -> Path:
    """Put OSWorld on the path and register the provider and the pools' metric.

    Under ``subproc`` this runs once per episode in a child of its own, which is what makes the
    chdir and the argv patching below safe: upstream's runner expects to be the whole process.
    """
    osworld = _osworld_dir()
    if str(osworld) not in sys.path:
        sys.path.insert(0, str(osworld))
    os.chdir(osworld)
    os.environ.setdefault("OSWORLD_RECORDING_UPDATE", "off")

    from .cua_synth_pools import install as install_cua_synth_pools
    from .provider import install
    from .rl_pools import install as install_rl_pools
    from .run_qwen import allow_agentenv_choice, pin_thinking, replay_reasoning_separately

    install()
    install_rl_pools()
    install_cua_synth_pools()
    # Share the evaluation patches before applying the training contract.
    allow_agentenv_choice()
    pin_thinking()
    replay_reasoning_separately()
    if _env_flag("CUA_RL_STRUCTURED_TERMINATION", default=False):
        from mm_agents.qwen import main as qwen_main
        from mm_agents.qwen.prompts import build_internal_system_prompt

        from .run_qwen import tighten_terminal_parser

        tighten_terminal_parser()

        def training_prompt(tools_def, collapse_text):
            prompt = build_internal_system_prompt(tools_def, collapse_text)
            prompt = re.sub(
                r"For terminal steps,.*?(?=Rules:)",
                "For terminal steps, use a single <tool_call> with computer_use action terminate. "
                "Set status to success when complete or failure when infeasible.\n\n",
                prompt,
                flags=re.DOTALL,
            )
            return prompt.replace(
                "Use call_user when you need user information or confirmation.",
                "If missing credentials prevent completion, terminate with failure instead of using call_user.",
            )

        qwen_main.build_internal_system_prompt = training_prompt
    return osworld


def _upstream_run_args(osworld: Path):
    """Upstream's own parsed arguments, so every knob eval uses is inherited rather than copied."""
    import runpy

    runner = osworld / "scripts/python/run_multienv_qwen.py"
    saved = sys.argv
    sys.argv = [str(runner), *_harness_argv()]
    try:
        # run_multienv_qwen builds `args` at import, from sys.argv, and configures logging there.
        module = runpy.run_path(str(runner), run_name="_cua_rl_harness")
    except SystemExit as exc:
        raise InfraAbort("upstream_args", f"upstream's parser rejected the harness flags: {exc}") from exc
    finally:
        sys.argv = saved
    if (run_args := module.get("args")) is None:
        raise InfraAbort("upstream_args", "run_multienv_qwen did not build `args`")
    return run_args


def _agent_kwargs(run_args, session_url: str, sampling: dict[str, Any]) -> dict[str, Any]:
    """Upstream's QwenAgent arguments, with only the endpoint and the trainer's sampling changed."""
    kwargs = {
        "model": run_args.model,
        "max_tokens": run_args.max_tokens,
        "top_p": run_args.top_p,
        "temperature": run_args.temperature,
        "action_space": run_args.action_space,
        "observation_type": run_args.observation_type,
        "coordinate_type": run_args.coord,
        "add_thought_prefix": run_args.add_thought_prefix,
        "history_n": run_args.history_n,
        "image_max": run_args.image_max,
        "fold_size": run_args.fold_size,
        "enable_thinking": run_args.enable_thinking,
        "base_url": session_url,
        "api_key": _API_KEY,
    }
    # Miles owns sampling: the rollout is scored under the trainer's temperature, not the harness's.
    for key in ("temperature", "top_p"):
        if (value := sampling.get(key)) is not None:
            kwargs[key] = value
    return kwargs


def _env_kwargs(run_args) -> dict[str, Any]:
    return {
        "path_to_vm": run_args.path_to_vm,
        "action_space": run_args.action_space,
        "provider_name": run_args.provider_name,
        "region": run_args.region,
        "snapshot_name": "init_state",
        "screen_size": (run_args.screen_width, run_args.screen_height),
        "headless": run_args.headless,
        "os_type": "Ubuntu",
        "require_a11y_tree": False,
        "enable_proxy": run_args.enable_proxy,
        "client_password": run_args.client_password,
    }


def _load_example(metadata: dict[str, Any]) -> dict[str, Any]:
    if isinstance(example := metadata.get("example"), dict):
        return example
    task_id, source = metadata.get("task_id"), metadata.get("source")
    root = Path(os.environ.get("CUA_RL_TASKS_DIR", "")).resolve()
    path = root / "examples" / str(source) / f"{task_id}.json"
    if not path.exists():
        raise InfraAbort("missing_task", f"no materialized task at {path}")
    return json.loads(path.read_text())


def _structured_termination(turn: dict[str, Any]) -> bool:
    from mm_agents.qwen.parser import iter_tool_call_params

    if not turn.get("done") or turn["action"] not in ("DONE", "FAIL"):
        return False
    # Upstream ignores everything after an unclosed think tag, even a complete tool call.
    visible = re.sub(r"<think>.*?(?:</think>|\Z)", "", turn["response"], flags=re.DOTALL | re.IGNORECASE)
    prefix, opening, tail = visible.partition("<tool_call>")
    body, closing, suffix = tail.partition("</tool_call>")
    if not opening or not closing or suffix.strip() or "<tool_call>" in body:
        return False
    if any(iter_tool_call_params(prefix)):
        return False
    body = body.strip()
    if body.startswith("{"):
        try:
            json.loads(body)
        except json.JSONDecodeError:
            return False
    elif not (
        body.startswith("<function=computer_use>")
        and body.endswith("</function>")
        and body.lower().count("<function=") == body.lower().count("</function>") == 1
    ):
        return False
    calls = list(iter_tool_call_params(body))
    status = "success" if turn["action"] == "DONE" else "failure"
    return len(calls) == 1 and calls[0].get("action") == "terminate" and calls[0].get("status") == status


def _run_episode(example: dict[str, Any], run_args, session_url: str, sampling: dict[str, Any]) -> dict[str, Any]:
    from desktop_env.desktop_env import DesktopEnv
    from mm_agents.qwen import QwenAgent

    from .run_qwen import _finish_turn

    reset_delay = int(os.environ.get("CUA_RL_RESET_SETTLE_SECONDS", RESET_SETTLE_SECONDS))
    eval_delay = int(os.environ.get("CUA_RL_EVAL_SETTLE_SECONDS", EVAL_SETTLE_SECONDS))
    # Setup runs after the provider's readiness poll and before reset captures its observation.
    settle = {"type": "sleep", "parameters": {"seconds": reset_delay}}
    task = {**example, "config": [*example.get("config", []), settle]}

    env = DesktopEnv(**_env_kwargs(run_args))
    steps = 0
    last_turn = {}
    try:
        agent = QwenAgent(**_agent_kwargs(run_args, session_url, sampling))
        obs = env.reset(task_config=task)
        agent.reset(vm_ip=env.vm_ip)
        for step in range(1, run_args.max_steps + 1):
            response, actions = agent.predict(example["instruction"], obs)
            commands = _finish_turn(env, actions, run_args.sleep_after_execution)
            if not commands:
                continue
            (action,) = commands
            obs, _, done, _ = env.step(action, run_args.sleep_after_execution)
            if obs["screenshot"] is None:
                raise InfraAbort("episode_failed", f"Missing screenshot after step {step}")
            steps = step
            last_turn = {"action": action, "response": response, "done": done}
            if done:
                break
        time.sleep(eval_delay)
        return {"scores": [env.evaluate()], "steps": steps, "last_turn": last_turn}
    finally:
        try:
            env.close()
        except Exception:
            logger.warning("desktop close failed for %s", example.get("id"), exc_info=True)


async def run(
    base_url: str,
    prompt: Any = None,
    request_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, Any]:
    metadata = metadata or {}
    osworld = await asyncio.to_thread(_prepare_process)
    run_args = await asyncio.to_thread(_upstream_run_args, osworld)
    example = _load_example(metadata)
    session_url = openai_session_url(base_url)

    try:
        # AgentENV is one shared cluster and nobody has measured its ceiling, so a GRPO group's
        # rollouts queue for a desktop rather than all asking for one at once.
        async with rollout_semaphore(_DESKTOP_SLOTS, _max_desktops()):
            out = await asyncio.to_thread(_run_episode, example, run_args, session_url, request_kwargs or {})
    except InfraAbort:
        raise
    except Exception as exc:
        raise InfraAbort("episode_failed", f"{example.get('id')}: {type(exc).__name__}: {exc}") from exc

    if not out["scores"]:
        raise InfraAbort("ungraded", f"{example.get('id')}: the episode produced no score")
    score = float(out["scores"][-1])
    if score == UNGRADED:
        raise InfraAbort("ungraded", f"{example.get('id')}: the task's grader did not report a reward")

    reward = score
    if _env_flag("CUA_RL_STRUCTURED_TERMINATION", default=False) and not _structured_termination(out["last_turn"]):
        reward = 0.0
    logger.info("cua_rl episode %s: score=%.3f reward=%.3f steps=%d", example.get("id"), score, reward, out["steps"])
    return {REWARD_KEY: reward, "cua_raw_score": score, "cua_steps": out["steps"], "cua_task": example.get("id")}


def _score(sample: Any) -> float:
    value = (getattr(sample, "metadata", None) or {}).get(REWARD_KEY)
    return 0.0 if value is None else float(value)


async def reward_func(args: Any, samples: Any, **_: Any) -> float | list[float]:
    """``--custom-rm-path`` target: the score the agent function left on each sample.

    Miles awaits it as ``(args, sample)`` per sample and as ``(args, samples)`` for the list one
    episode becomes once session server v2 splits it at a fold.
    """
    if isinstance(samples, list):
        return [_score(sample) for sample in samples]
    return _score(samples)
