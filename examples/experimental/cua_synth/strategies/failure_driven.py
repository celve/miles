"""Failure-driven generation (ScaleCUA VeriGen / Trace2World style) from learner trajectories on train worlds.

`intermediate`: a failed attempt's first deviation from a success on the same world and task (step traces), or the
sub-goals its end state met (outcome checks, no order claimed), give the reached intermediate goal its own task.
`compose`: successes on two different tasks in one world and app become one harder task needing both.
"""

import itertools
import json
import random
import re
from collections import Counter
from collections.abc import Iterator

from examples.experimental.cua_synth.record import Candidate
from examples.experimental.cua_synth.strategies.common import PlannedRequest, cycle, plan_line
from examples.experimental.cua_synth.strategies.trajectory import Trajectory, load_catalog, load_trajectories
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import Substrate, World

MODES = ("intermediate", "compose")
BOOKKEEPING = {"submitted", "submit", "done", "complete", "completed", "finished", "ended"}


def _norm(action: str) -> str:
    return " ".join(action.split()).lower()


def first_deviation(failed: Trajectory, successes: list[Trajectory]) -> dict | None:
    """The first step where a failure leaves a success's path on the same world and task, after a shared prefix."""
    for ref in successes:
        if (ref.world_id, ref.task_id) != (failed.world_id, failed.task_id) or not (failed.steps and ref.steps):
            continue
        pairs = zip(failed.steps, ref.steps, strict=False)
        k = next((i for i, (a, b) in enumerate(pairs) if _norm(a.action) != _norm(b.action)), None)
        if k is None:
            k = min(len(failed.steps), len(ref.steps))
        learner = failed.steps[k].action if k < len(failed.steps) else None
        expected = ref.steps[k].action if k < len(ref.steps) else None
        if k > 0 and (learner, expected) != (None, None):
            return {"kind": "step", "step": k, "learner": learner, "reference": expected, "reference_id": ref.id}
    return None


def partial_outcome(failed: Trajectory) -> dict | None:
    """The sub-goals a failure's end state met and missed; end-state checks carry no order, so no deviation point."""
    reached = [c.name for c in failed.checks if c.passed and not _bookkeeping(c.name)]
    missed = [c.model_dump(exclude_none=True) for c in failed.checks if not c.passed]
    return {"kind": "outcome", "reached": reached, "missed": missed} if reached and missed else None


def _bookkeeping(check: str) -> bool:
    """A check that the episode was submitted or ended, which says nothing about the goal it served."""
    return re.split(r"[.:/]", check.lower())[-1] in BOOKKEEPING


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

    def __init__(
        self, trajectories: list[str] | str, catalog: str, modes: list[str] | None = None, max_steps: int = 30
    ):
        """`catalog` is the adapter's train-task map; a trajectory whose task (in its world) it lacks is never used."""
        paths = [trajectories] if isinstance(trajectories, str) else list(trajectories)
        train = load_catalog(catalog)
        self._all = [
            t
            for t in load_trajectories(paths)
            if t.infra_error is None and t.task_id in train and train[t.task_id].world_id == t.world_id
        ]
        repeated = [i for i, n in Counter(t.id for t in self._all).items() if n > 1]
        if repeated:
            raise ValueError(f"trajectory ids repeat across inputs: {repeated[:5]}")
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
                    dev = first_deviation(t, successes) or partial_outcome(t)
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
            if world not in contexts:
                contexts[world] = substrate.world_context(world)
            ctx = contexts[world]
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
        if dev["kind"] == "step":
            shown = _describe(t, dev["step"] - 1, self.max_steps)
            where = (
                f"Its first {dev['step']} steps match a successful run of the same task; at step {dev['step']} the "
                f"learner did {dev['learner']!r} where the successful run did {dev['reference']!r}. Turn the "
                "intermediate goal its steps reached before that first deviation"
            )
        else:
            shown = _describe(t, max_steps=self.max_steps)
            where = (
                f"Its end state met the checks {dev['reached']} and missed {json.dumps(dev['missed'])}; these are "
                "end-state checks, so they say what held at the end, not when the learner went wrong. Turn the part "
                "it did achieve"
            )
        return (
            f"A learner failed this task in this world:\n{json.dumps(shown, indent=1)}\n\n{where} into its own "
            "complete task: achievable from this world's start state, not requiring the part it got wrong, and "
            "worded so an agent can finish it without seeing the original task. Make one probe the realistic slip "
            "just past that goal, where the learner's own mistake suggests one."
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
