"""Failure-driven generation (ScaleCUA VeriGen / Trace2World style) from learner trajectories on train worlds.

`intermediate`: a failed attempt's first deviation splits what the learner reached from where it went wrong, and the
reached intermediate goal becomes its own task. `compose`: successes on two different tasks in one world and app become
one harder task needing both.
"""

import itertools
import json
import random
from collections.abc import Iterator

from examples.experimental.cua_synth.record import Candidate
from examples.experimental.cua_synth.strategies.common import PlannedRequest, cycle, plan_line
from examples.experimental.cua_synth.strategies.trajectory import Trajectory, load_trajectories
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import Substrate, World

MODES = ("intermediate", "compose")


def _norm(action: str) -> str:
    return " ".join(action.split()).lower()


def first_deviation(failed: Trajectory, successes: list[Trajectory]) -> dict | None:
    """Where the failure left the path to the goal, or None when it reached nothing worth a task.

    Step level when a success on the same task has steps and the two share at least one step; otherwise the first
    failed outcome check, provided an earlier-reached check (a passed one) exists.
    """
    for ref in successes:
        if not (failed.steps and ref.steps):
            continue
        pairs = zip(failed.steps, ref.steps, strict=False)
        k = next((i for i, (a, b) in enumerate(pairs) if _norm(a.action) != _norm(b.action)), None)
        if k is None:
            k = min(len(failed.steps), len(ref.steps))
        if k > 0:
            learner = failed.steps[k].action if k < len(failed.steps) else None
            expected = ref.steps[k].action if k < len(ref.steps) else None
            if learner is None and expected is None:
                continue
            return {"kind": "step", "step": k, "learner": learner, "reference": expected, "reference_id": ref.id}
    reached = [c.name for c in failed.checks if c.passed]
    missed = next((c for c in failed.checks if not c.passed), None)
    if not reached or missed is None:
        return None
    return {"kind": "check", "reached": reached, "failed": missed.model_dump()}


def _describe(t: Trajectory, upto: int | None = None, max_steps: int = 30) -> dict:
    out = {"task": t.instruction or t.task_id, "succeeded": t.success, "reward": t.reward}
    if t.checks:
        out["outcome_checks"] = [c.model_dump(exclude_none=True) for c in t.checks]
    if t.steps:
        steps = t.steps[: upto + 1] if upto is not None else t.steps
        out["steps"] = [s.action for s in steps[-max_steps:]]
    return out


class FailureDriven:
    name = "failure_driven"
    train_only = True

    def __init__(self, trajectories: list[str] | str, modes: list[str] | None = None, max_steps: int = 30):
        paths = [trajectories] if isinstance(trajectories, str) else list(trajectories)
        self._all = [t for t in load_trajectories(paths) if t.infra_error is None]
        self.modes = list(modes or MODES)
        unknown = set(self.modes) - set(MODES)
        if unknown:
            raise ValueError(f"unknown failure_driven modes {sorted(unknown)}")
        self.max_steps = max_steps
        self._by_id: dict[str, Trajectory] = {}

    def jobs(self, worlds: list[World]) -> list[dict]:
        """Every plan this strategy can make from the trajectories on these worlds."""
        pool = {w.id for w in worlds}
        mine = [t for t in self._all if t.world_id in pool]
        self._by_id = {t.id: t for t in mine}
        successes = [t for t in mine if t.success]
        jobs = []
        if "intermediate" in self.modes:
            for t in mine:
                if not t.success:
                    same_task = [s for s in successes if s.task_id == t.task_id]
                    dev = first_deviation(t, same_task)
                    if dev is not None:
                        jobs.append({"mode": "intermediate", "world_id": t.world_id, "source": t.id, "deviation": dev})
        if "compose" in self.modes:
            first_success = {}
            for s in successes:
                first_success.setdefault((s.world_id, s.app, s.task_id), s)
            groups = itertools.groupby(sorted(first_success, key=lambda k: (k[0], k[1] or "")), key=lambda k: k[:2])
            for (world, _app), keys in groups:
                for a, b in itertools.combinations(list(keys), 2):
                    sources = [first_success[a].id, first_success[b].id]
                    jobs.append({"mode": "compose", "world_id": world, "sources": sources})
        return jobs

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        jobs = self.jobs(worlds)
        if not jobs:
            raise ValueError("failure_driven found no usable failure or success pair on a train world")
        contexts = {}
        for plan in cycle(jobs, count, rng):
            world = plan["world_id"]
            ctx = contexts.setdefault(world, substrate.world_context(world))
            ask = self._intermediate_ask(plan) if plan["mode"] == "intermediate" else self._compose_ask(plan)
            parent = plan["source"] if plan["mode"] == "intermediate" else "+".join(plan["sources"])
            yield PlannedRequest(
                world_id=world,
                messages=candidate_prompt(ctx, ask + "\n\n" + plan_line(plan)),
                strategy=self.name,
                parent_task=parent,
                plan=plan,
            )

    def _intermediate_ask(self, plan: dict) -> str:
        t, dev = self._by_id[plan["source"]], plan["deviation"]
        upto = dev["step"] - 1 if dev["kind"] == "step" else None
        if dev["kind"] == "step":
            where = (
                f"Its first {dev['step']} steps match a successful run of the same task; at step {dev['step']} the "
                f"learner did {dev['learner']!r} where the successful run did {dev['reference']!r}."
            )
        else:
            where = f"It reached the sub-goals {dev['reached']} and first missed {json.dumps(dev['failed'])}."
        return (
            f"A learner failed this task in this world:\n{json.dumps(_describe(t, upto, self.max_steps), indent=1)}\n\n"
            f"{where} Turn the intermediate goal it did reach, before that first deviation, into its own complete "
            "task: achievable from this world's start state, not requiring the part it got wrong, and worded so an "
            "agent can finish it without seeing the original task. Make one probe the realistic slip just past that "
            "goal, where the learner's own mistake suggests one."
        )

    def _compose_ask(self, plan: dict) -> str:
        shown = [_describe(self._by_id[s], max_steps=self.max_steps) for s in plan["sources"]]
        return (
            f"A learner solved each of these tasks in this world:\n{json.dumps(shown, indent=1)}\n\n"
            "Compose one harder task that needs both outcomes, ideally with one depending on the other (the first "
            "finds or creates what the second acts on). It must be achievable from this world's start state. The "
            "verifier must check every part, and one probe, of kind partial, must complete only one part."
        )

    def screen(self, request: PlannedRequest, candidate: Candidate) -> str | None:
        if request.plan["mode"] == "compose":
            return None if any(p.kind == "partial" for p in candidate.probes) else "no_partial_probe"
        source = self._by_id[request.plan["source"]]
        if source.instruction and candidate.instruction.strip() == source.instruction.strip():
            return "unchanged_parent"
        return None
