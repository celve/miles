"""MobileGym's own reward for a scripted episode: the reference side of the C4 comparison.

Runs inside a mobilegym sandbox, on its own Chromium: bench_env's ``BaseRunner.run_episode`` with a
scripted agent, then the RL cookbook's ``_episode_from_runner_result`` and ``mobilegym_evaluator``, as
the cookbook's ``mobilegym_flow`` does with a model. The agent's first act writes the case's state
through ``env.set_state``, then it ends the episode the case's way. Prints one JSON line: the reward,
the instance the task sampled, and every patch written, which ``compare.py`` replays through the
page server.

    python3 reference_episode.py case.json    # {"record": {...}, "scenario": "good", "ending": "COMPLETE"}
    python3 reference_episode.py --eligible   # task ids per scenario kind, over tasks/*.jsonl's records
"""

import asyncio
import json
import sys
from pathlib import Path

import mobilegym_adapter
from mobilegym_synth import answer_patch, criteria_patch, oracle_kind, side_effect_patch

SCENARIOS = ("none", "good", "partial", "wrong_answer", "side_effect")
ENDINGS = ("COMPLETE", "ABORT", "LOOP", "MAX_STEPS")


class ScriptedAgent:
    """A bench_env agent whose first act writes the case's state, then ends the episode the case's way."""

    name = "c4-scripted"

    def __init__(self, env, task, scenario: str, ending: str, loop):
        self.env, self.task, self.scenario, self.ending, self.loop = env, task, scenario, ending, loop
        self.patches: list[dict] = []
        self.history: list = []
        self.config = None
        self._acts = 0

    def reset(self, task: str) -> None:
        self._acts = 0

    def reset_history(self) -> None:
        self.history = []

    def add_user_comment(self, comment: str) -> None:
        pass

    async def _write(self, init_obs) -> None:
        from bench_env.env.base import Observation
        from bench_env.task.judge import JudgeInput

        task, env = self.task, self.env
        kind = oracle_kind(task)
        patches = []
        if self.scenario in ("good", "partial", "wrong_answer", "side_effect"):
            if kind == "answer":
                state = await env.get_state(required_apps=list(task.apps) or None)
                expected = task.get_expected_response(JudgeInput(init_obs, Observation(state=state)))
                expected = expected if isinstance(expected, (list, tuple)) else [expected]
                right = {
                    "wrong_answer": [False] * len(expected),
                    "partial": [i == 0 for i in range(len(expected))],
                }.get(self.scenario, [True] * len(expected))
                patches.append(answer_patch(task, list(expected), right))
            elif kind == "criteria":
                keys = list(task.criteria)
                patches.append(criteria_patch(task, keys[:1] if self.scenario == "partial" else keys))
            else:
                raise ValueError(f"{task.id}: no oracle for scenario {self.scenario}")
        for patch in patches:
            await env.set_state(patch, deep=True, reload=False)
        if self.scenario == "side_effect":
            patch = side_effect_patch(task, await env.get_state(required_apps=list(task.apps) or None))
            if patch is None:
                raise ValueError(f"{task.id}: no scalar to change for a side effect")
            await env.set_state(patch, deep=True, reload=False)
            patches.append(patch)
        self.patches = patches

    def act(self, obs):
        from bench_env.env.base import Action, ActionType

        self._acts += 1
        if self._acts == 1:
            asyncio.run_coroutine_threadsafe(self._write(obs), self.loop).result()
        if self.ending == "COMPLETE":
            return Action(ActionType.COMPLETE, {"return": "done"})
        if self.ending == "ABORT":
            return Action(ActionType.ABORT, {"value": "giving up"})
        if self.ending == "LOOP":
            return Action(ActionType.WAIT, {"value": 0})
        # alternate two actions so loop detection never fires and the step limit ends the episode
        return Action(ActionType.WAIT if self._acts % 2 else ActionType.NOOP, {"value": 0} if self._acts % 2 else {})


async def run_case(case: dict) -> dict:
    flow, evaluator = mobilegym_adapter._mobilegym()
    from bench_env.env.mobile_gym import MobileGymEnv
    from bench_env.runner.base import BaseRunner, Evaluator

    if case["scenario"] not in SCENARIOS or case["ending"] not in ENDINGS:
        raise ValueError(f"unknown scenario or ending in {case}")
    cfg = flow.get_config()
    record = case["record"]
    env = MobileGymEnv(
        url=mobilegym_adapter.APP_URL,
        physical_size=flow.PHYSICAL_SIZE,
        headless=True,
        coord_space=cfg.coord_space,
        delay_after_action=cfg.delay_after_action,
        verbose=False,
    )
    await env.start()
    try:
        task = flow.load_task_by_id(record)
        agent = ScriptedAgent(env, task, case["scenario"], case["ending"], asyncio.get_running_loop())
        max_steps = flow._resolve_max_steps(task)
        result = await BaseRunner.run_episode(
            env,
            agent,
            task,
            max_steps=max_steps,
            evaluator=Evaluator(judge_mode=cfg.judge_mode, eval_mode=cfg.eval_mode),
            loop_threshold=cfg.loop_detect,
        )
    finally:
        await env.close()
    episode = flow._episode_from_runner_result(record, result, None)
    scored = evaluator.mobilegym_evaluator(record, episode)
    execution = result.execution
    return {
        "reward": float(scored.reward),
        "signals": {signal.name: signal.value for signal in scored.signals},
        "instruction": task.description,
        "max_steps": max_steps,
        "params": json.loads(json.dumps(task.params, ensure_ascii=False, default=str)),
        "patches": agent.patches,
        "episode": {"stop_reason": execution.stop_reason, "steps": execution.steps, "answer": execution.agent_answer},
        "error": episode.artifacts.get("error"),
    }


def eligible(records_dir: Path) -> dict:
    flow, _ = mobilegym_adapter._mobilegym()
    from bench_env.env.mobile_gym import MobileGymEnv

    width, height = (round(side / 3) for side in flow.PHYSICAL_SIZE)
    kinds: dict = {"answer": [], "criteria": [], "context_args": MobileGymEnv.get_context_args(width, height, 3)}
    for path in sorted(records_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            task = flow.load_task_by_id(record)
            kind = oracle_kind(task)
            if kind:
                n = len(task._parse_answer_fields_raw()[1]) if kind == "answer" else len(task.criteria)
                kinds[kind].append({"record": record, "n": n})
    return kinds


if __name__ == "__main__":
    if sys.argv[1] == "--eligible":
        print(json.dumps(eligible(Path(sys.argv[2])), ensure_ascii=False))
    else:
        print(json.dumps(asyncio.run(run_case(json.loads(Path(sys.argv[1]).read_text()))), ensure_ascii=False))
