"""Upstream OSWorld's QwenAgent as a Miles agent function, for GRPO on CUA-Gym and HybridCUA.

One call is one episode: it builds an AgentENV desktop for the task, runs upstream's own
``lib_run_single.run_single_example`` against the session URL, and returns the task's score for
``reward_func`` to read. The model calls go to the session server, so each is recorded as a
training sample and a fold starts a new training root.

**Training folds at 10/5, evaluation keeps upstream's 20/10** (Linyu, 2026-12-18). Every harness
knob comes from upstream's own parser rather than a copy here -- ``_upstream_run_args`` runs
``run_multienv_qwen.py`` with a patched ``sys.argv`` and reads the ``args`` it builds at import,
so training inherits eval's defaults and the two can only differ where ``HARNESS_ARGV`` says.

An episode whose grader produced no score raises ``InfraAbort`` rather than scoring 0 or -1: a
broken grader is not the policy's doing, and ``cua_rl_reward``'s -1.0 sentinel fed in as a reward
would teach the model to avoid that task. See ``rl_pools.cua_rl_reward``.

Env vars, read wherever the rollout runs:
  OSWORLD_DIR              the OSWorld checkout (required)
  CUA_RL_TASKS_DIR         where ``rl_pools.materialize`` wrote ``examples/<source>/<id>.json``
  CUA_RL_MODEL             served model name (default qwen3.8-27b)
  CUA_RL_IMAGE_MAX         screenshots kept before folding (default 10)
  CUA_RL_FOLD_SIZE         screenshots folded away at a time (default 5)
  CUA_RL_MAX_STEPS         steps per episode (default 100, upstream's)
  CUA_RL_MAX_DESKTOPS      episodes holding a desktop at once (default 16)
  CUA_RL_ENABLE_THINKING   whether to pass --enable_thinking (default 1; 0/false turns thinking off)
  E2B_API_URL, E2B_SANDBOX_URL, E2B_API_KEY_FILE, OSWORLD_AGENTENV_TEMPLATE, OSWORLD_AGENTENV_LOCK
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import tempfile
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

WORKER_ENV = (
    "OSWORLD_DIR",
    "CUA_RL_TASKS_DIR",
    "CUA_RL_MODEL",
    "CUA_RL_IMAGE_MAX",
    "CUA_RL_FOLD_SIZE",
    "CUA_RL_MAX_STEPS",
    "CUA_RL_MAX_DESKTOPS",
    "CUA_RL_ENABLE_THINKING",
    "E2B_API_URL",
    "E2B_SANDBOX_URL",
    "E2B_API_KEY_FILE",
    "OSWORLD_AGENTENV_TEMPLATE",
    "OSWORLD_AGENTENV_LOCK",
)


def _enable_thinking() -> bool:
    raw = os.environ.get("CUA_RL_ENABLE_THINKING", "").strip().lower()
    if not raw or raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"invalid CUA_RL_ENABLE_THINKING={raw!r}; expected 1/0 or true/false")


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
    if _enable_thinking():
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
    # The patches evaluation runs under, from the same place, so training and evaluation cannot drift.
    allow_agentenv_choice()
    pin_thinking()
    replay_reasoning_separately()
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


def _batch_typing(actions: list[str], pause: float):
    """Keep Qwen's escaped Python literals, Enter presses and PyAutoGUI pauses intact."""
    separator = f"\ntime.sleep({pause!r})\n" if pause else "\n"
    pending = []
    size = 0
    # Reserve headroom under /execute's 120 s deadline (PyAutoGUI pauses 0.1 s per call) and Linux's 128 KiB argv limit.
    for action in actions:
        typing = action.startswith("pyautogui.typewrite(") or action == 'pyautogui.press("enter")'
        length = len(action.encode()) + len(separator)
        if pending and (not typing or size + length > 65536 or (len(pending) + 1) * (0.1 + pause) > 60):
            yield separator.join(pending)
            pending = []
            size = 0
        if typing:
            pending.append(action)
            size += length
        else:
            yield action
            if action in ("DONE", "FAIL"):
                return
    if pending:
        yield separator.join(pending)


def _finish_turn(env, actions: list[str], pause: float) -> list[str]:
    """Only the last action needs DesktopEnv.step's observation and trajectory entry."""
    commands = list(_batch_typing(actions, pause))
    for command in commands[:-1]:
        if command == "WAIT":
            time.sleep(pause)  # DesktopEnv waits twice for WAIT.
        else:
            env.controller.execute_python_command(command)
        time.sleep(pause)
    return commands[-1:]


def _run_episode(example: dict[str, Any], run_args, session_url: str, sampling: dict[str, Any]) -> dict[str, Any]:
    import lib_run_single
    from desktop_env.desktop_env import DesktopEnv
    from mm_agents.qwen import QwenAgent

    class TurnAgent(QwenAgent):
        def predict(self, instruction, obs):
            response, actions = super().predict(instruction, obs)
            return response, _finish_turn(env, actions, run_args.sleep_after_execution)

    env = DesktopEnv(**_env_kwargs(run_args))
    scores: list[float] = []
    steps = 0
    try:
        agent = TurnAgent(**_agent_kwargs(run_args, session_url, sampling))
        with tempfile.TemporaryDirectory(prefix="cua_rl_") as result_dir:
            lib_run_single.run_single_example(
                agent, env, example, run_args.max_steps, example["instruction"], run_args, result_dir, scores
            )
            traj = Path(result_dir) / "traj.jsonl"
            if traj.exists():
                steps = len({json.loads(line).get("step_num") for line in traj.open()})
    finally:
        try:
            env.close()
        except Exception:
            logger.warning("desktop close failed for %s", example.get("id"), exc_info=True)
    return {"scores": scores, "steps": steps}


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

    logger.info("cua_rl episode %s: reward=%.3f steps=%d", example.get("id"), score, out["steps"])
    return {REWARD_KEY: score, "cua_steps": out["steps"], "cua_task": example.get("id")}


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
