"""MobileGym's task reset and reward for the browser-page server, computed by MobileGym's own code.

Runs inside the ``mobilegym`` template (``template.py``), which installs MobileGym at a pinned commit
under ``$MOBILEGYM_ROOT``. ``reset_task`` runs bench_env's ``Controller.setup`` on the server's page;
``reward`` judges the final state with bench_env's ``Evaluator`` and scores it with the RL cookbook's
``mobilegym_evaluator``, under the cookbook's default ``RuntimeConfig``. A task is one record of
``tasks/*.jsonl``, or a synthesized record with the fields ``mobilegym_synth`` reads; the reward request adds the
episode's ``{"stop_reason", "steps", "answer"}``.
"""

import json
import os
import sys
import types
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from typing import Any

try:
    from . import mobilegym_synth
except ImportError:  # the sandbox imports this module by bare name from the adapters directory
    import mobilegym_synth

MOBILEGYM_ROOT = os.environ.get("MOBILEGYM_ROOT", "/opt/mobilegym")
APP_URL = os.environ.get("MOBILEGYM_APP_URL", "http://localhost/")
# The page server's POST /reset fields for MobileGymEnv.get_context_args at the pinned commit; c4/compare.py checks them.
DEVICE = {
    "viewport": {"width": 360, "height": 800},
    "device_scale_factor": 3,
    "is_mobile": True,
    "has_touch": True,
    "user_agent": (
        "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Mobile Safari/537.36"
    ),
}

# bench_env's Controller.run stop reasons; its "ERROR" is an infrastructure failure the cookbook never scores
FINISHED_STOP_REASONS = ("COMPLETE", "ABORT", "FORMAT_ERROR")
TRUNCATED_STOP_REASONS = ("MAX_STEPS", "REPETITIVE_LOOP")


@dataclass(frozen=True)
class EpisodeFacts:
    """What only the episode loop knows: how it stopped, its step count, and the last ANSWER action's text."""

    stop_reason: str
    steps: int
    answer: str | None = None

    @property
    def finished(self) -> bool:
        return self.stop_reason in FINISHED_STOP_REASONS

    @property
    def truncated(self) -> bool:
        return self.stop_reason in TRUNCATED_STOP_REASONS


def task_record(task: Any) -> dict:
    if not isinstance(task, dict) or not isinstance(task.get("task_id"), str):
        raise ValueError("a MobileGym task is a tasks/*.jsonl record with a string task_id")
    seed = task.get("task_seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"task_seed must be an integer or null, not {seed!r}")
    if mobilegym_synth.has_fields(task):
        mobilegym_synth.check_record(task)
    return task


def episode_facts(task: dict) -> EpisodeFacts:
    episode = task.get("episode")
    if not isinstance(episode, dict):
        raise ValueError('a reward request carries the episode: {"episode": {"stop_reason": ..., "steps": ...}}')
    stop_reason = episode.get("stop_reason")
    if stop_reason not in FINISHED_STOP_REASONS + TRUNCATED_STOP_REASONS:
        raise ValueError(f"stop_reason {stop_reason!r} is not one of {FINISHED_STOP_REASONS + TRUNCATED_STOP_REASONS}")
    steps = episode.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, not {steps!r}")
    answer = episode.get("answer")
    if answer is not None and not isinstance(answer, str):
        raise ValueError(f"answer must be a string or null, not {answer!r}")
    return EpisodeFacts(stop_reason=stop_reason, steps=steps, answer=answer)


def install_rllm_stub() -> None:
    """The cookbook imports five rllm names; rllm itself pulls a training stack the sandbox does not need."""
    if "rllm" in sys.modules:
        return

    @dataclass
    class Signal:
        name: str
        value: float

    @dataclass
    class EvalOutput:
        reward: float
        is_correct: bool
        signals: list = field(default_factory=list)
        metadata: dict = field(default_factory=dict)

    @dataclass
    class Task:
        data: dict
        spec: Any = None

    @dataclass
    class AgentConfig:
        base_url: str = ""
        model: str = ""
        metadata: dict = field(default_factory=dict)

    @dataclass
    class Trajectory:
        name: str = "agent"
        steps: list = field(default_factory=list)

    @dataclass
    class Episode:
        task: Any = None
        trajectories: list = field(default_factory=list)
        artifacts: dict = field(default_factory=dict)

    class Dataset:
        def __init__(self, data=None, name="", split=""):
            self.data, self.name, self.split = data, name, split

    names = {
        "rllm": {"rollout": lambda **_: lambda fn: fn, "evaluator": lambda fn: fn},
        "rllm.data": {"Dataset": Dataset},
        "rllm.experimental": {},
        "rllm.experimental.eval": {},
        "rllm.experimental.eval.types": {
            "AgentConfig": AgentConfig,
            "Task": Task,
            "EvalOutput": EvalOutput,
            "Signal": Signal,
        },
        "rllm.types": {"Episode": Episode, "Trajectory": Trajectory},
    }
    for name, attrs in names.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module


def _mobilegym():
    """MobileGym's cookbook flow and evaluator, with bench_env on the path."""
    install_rllm_stub()
    os.environ.setdefault("MOBILEGYM_ROOT", MOBILEGYM_ROOT)
    for path in (MOBILEGYM_ROOT, os.path.join(MOBILEGYM_ROOT, "mobilegym-rl")):
        if path not in sys.path:
            sys.path.insert(0, path)
    from cookbooks.mobilegym import evaluator, mobilegym_flow

    return mobilegym_flow, evaluator


@dataclass
class _Episode:
    page: Any
    env: Any
    task: Any
    record: dict
    init_obs: Any
    max_steps: int


_episode: _Episode | None = None


def _env_on(page):
    """A bench_env MobileGymEnv driving the page server's page, with the device the cookbook's pool gives it."""
    from bench_env.env.mobile_gym import MobileGymEnv

    flow, _ = _mobilegym()
    cfg = flow.get_config()
    env = MobileGymEnv(
        url=APP_URL,
        physical_size=flow.PHYSICAL_SIZE,
        headless=True,
        coord_space=cfg.coord_space,
        delay_after_action=cfg.delay_after_action,
        verbose=False,
    )
    env._page, env._context = page, page.context
    return env


async def reset_task(page, task) -> dict:
    global _episode
    flow, _ = _mobilegym()
    from bench_env.runner.base import Controller

    record = task_record(task)
    _episode = None
    await page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    env = _env_on(page)
    synth = mobilegym_synth.has_fields(record)
    bench_task = mobilegym_synth.load_task(flow, record) if synth else flow.load_task_by_id(record)
    init_obs, params = await Controller.setup(env, bench_task, eval_mode=flow.get_config().eval_mode)
    extra = {}
    if synth:
        init_obs, extra = await mobilegym_synth.after_setup(env, bench_task, record, init_obs)
    max_steps = flow._resolve_max_steps(bench_task)
    _episode = _Episode(page, env, bench_task, record, init_obs, max_steps)
    return json.loads(
        json.dumps(
            {
                "task_id": bench_task.id,
                "instruction": bench_task.description,
                "max_steps": max_steps,
                "apps": list(bench_task.apps),
                "params": params,
                **extra,
            },
            ensure_ascii=False,
            default=str,
        )
    )


async def reward(page, task) -> dict:
    record = task_record(task)
    facts = episode_facts(record)
    episode = _episode
    if episode is None or episode.page is not page or episode.record["task_id"] != record["task_id"]:
        raise RuntimeError(f"no reset of {record['task_id']} on this page: POST /task/reset first")
    flow, evaluator = _mobilegym()
    from bench_env.env.base import ActionType, Observation
    from bench_env.runner.base import EpisodeResult, Evaluator, ExecutionResult

    env, bench_task = episode.env, episode.task
    # MobileGymEnv.step reports these two as ActionType members, which on Python 3.11+ the cookbook's
    # str(stop_reason) == "ABORT" never matches, so its abort penalty never applies; keep that reward.
    stop_reason = ActionType(facts.stop_reason) if facts.stop_reason in ("COMPLETE", "ABORT") else facts.stop_reason

    exec_result = ExecutionResult(
        steps=facts.steps,
        trace=[],
        runtime_s=0.0,
        finished=facts.finished,
        truncated=facts.truncated,
        stop_reason=stop_reason,
        agent_answer=facts.answer,
    )
    # Controller.run re-fetches the final state of the task's apps for the judge
    state = await env.get_state(required_apps=list(bench_task.apps) if bench_task.apps else None)
    last_obs = Observation(route=await env.get_route() or {}, state=state)

    cfg = flow.get_config()
    judge = None
    try:
        judged = mobilegym_synth.judge_task(bench_task, episode.record)
        judge = await Evaluator(judge_mode=cfg.judge_mode, eval_mode=cfg.eval_mode).evaluate(
            judged, episode.init_obs, last_obs, exec_result
        )
    except Exception as e:  # BaseRunner.run_episode scores a judge crash as an errored episode
        exec_result = dc_replace(exec_result, error=f"judge_error: {type(e).__name__}: {e}")
    finally:
        bench_task.teardown(env)
    result = EpisodeResult(
        task_id=bench_task.id,
        task_name=bench_task.description,
        suite=bench_task.suite,
        execution=exec_result,
        judge=judge,
        apps=list(bench_task.apps),
        max_steps=episode.max_steps,
        **EpisodeResult._task_taxonomy(bench_task),
    )
    artifacts = flow._episode_from_runner_result(record, result, None).artifacts
    scored = evaluator.mobilegym_evaluator(record, types.SimpleNamespace(artifacts=artifacts))
    return json.loads(
        json.dumps(
            {
                "reward": float(scored.reward),
                "is_correct": bool(scored.is_correct),
                "signals": {signal.name: signal.value for signal in scored.signals},
                "goal_checks": artifacts["goal_checks"],
                "unexpected_changes": result.unexpected_changes,
                "error": artifacts.get("error"),
            },
            ensure_ascii=False,
            default=str,
        )
    )
