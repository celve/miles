"""S5: judge every end state, repair the verifier on held-out-safe evidence, and admit or drop the candidate (design §4,
§5, Manager's pick A5).

For one candidate, a frozen spec from S3, its explorer trace and its S4 rollouts (``rollouts/<n>/{rollout.json,trace}``,
the layout agreed with S4):

1. The judge labels the explorer's end, every valid rollout's end (with key frames) and every compiled probe (diff
   only). An instruction it calls ambiguous or not visible drops the candidate; it is never rewritten.
2. Held-out evidence, reserved before any comparison: with two or more decided, eligible, reward-1, judge-completed S4
   rollouts, the first is the blind positive; the independent negative, a wrong record with the same value or a
   forbidden edit, is built on the frozen spec over the positive's end (else the explorer's).
3. ``incidental.incidental_step`` over the other judge-completed rollouts, every probe's and the negative's targets
   protected.
4. Verifier and judge are compared on state alone over every decided state but the held-out ones; while they disagree,
   at most ``rounds`` repairs, each recompiled, gated (S3.4) and re-scored. Disagreement after the cap drops it.
5. Admission: the held-out positive scores 1 and the negative 0; verifier and judge agree on every decided state; at
   most one can't-tell, and only when neither answer could change admission or the label; at least one decided
   failure with a material change; at least one eligible, reward-1, judge-completed S4 success; when the sole success
   shaped the verifier, a fresh confirming rollout; the solver when the policy has no success and none ran.

A result that needs rollouts is ``pending`` with ``needs`` (``confirm``, ``solver``); the driver runs them with S4 and
calls ``resume``, which judges and scores them against the frozen final verifier without repairing again.

    s5 = S5(spec, explorer_dir, load_rollouts(cand / "rollouts"), judge, repairer, masks, label=tries.label)
    outcome = await s5.run()
    if outcome.needs: outcome = await s5.resume(confirm=[...], solver=[...])
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.v2 import gate
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.diff import Masks, diff, material
from examples.experimental.cua_synth.v2.incidental import incidental_step
from examples.experimental.cua_synth.v2.judge import Evidence, Judge, Judgement, frame_paths
from examples.experimental.cua_synth.v2.repair import Repairer, build_packet
from examples.experimental.cua_synth.v2.spec import Spec, SpecError, compile_spec, task_record

SCHEMA = "cua_synth.v2.s5/1"
ROLLOUT_SCHEMA = "cua_synth.v2.rollout/1"
REPAIR_ROUNDS = 2
SCORED_EXITS = ("done", "max_turns")  # exits the training reward takes from the verifier (pillar1/agent.py)
NEGATIVE_KINDS = ("wrong_record", "collateral", "collateral_new_row", "forbidden")
Label = Callable[[int, int | None], str]


@dataclass(frozen=True)
class Rollout:
    """One S4 attempt, as ``rollouts/<n>/rollout.json`` and its trace hold it."""

    rollout_id: str
    actor: str
    trace_dir: Path
    trace: Trace
    exit_status: str
    reward: float
    eligible: bool
    valid: bool = True
    gate: str | None = None

    @classmethod
    def load(cls, path: Path) -> Rollout:
        body = json.loads((Path(path) / "rollout.json").read_text())
        if body.get("schema") != ROLLOUT_SCHEMA:
            raise ValueError(f"{path}: rollout schema {body.get('schema')!r} is not {ROLLOUT_SCHEMA!r}")
        trace_dir = Path(path) / "trace"
        return cls(
            rollout_id=str(body["rollout_id"]),
            actor=body["actor"],
            trace_dir=trace_dir,
            trace=Trace.load(trace_dir),
            exit_status=body["exit_status"],
            reward=float(body["reward"]),
            eligible=bool(body["eligible"]),
            valid=bool(body["valid"]),
            gate=(body.get("pillar1") or {}).get("gate"),
        )

    def reward_for(self, score: float) -> float:
        """The training reward under a re-scored state: the verifier's on ``done`` or the turn cap, else as it was."""
        if self.gate:
            return 0.0
        return score if self.exit_status in SCORED_EXITS else self.reward


def load_rollouts(folder: Path) -> list[Rollout]:
    """The valid rollouts under ``folder``, in start order; an infra failure is not an attempt."""
    paths = sorted((p for p in Path(folder).iterdir() if (p / "rollout.json").exists()), key=lambda p: int(p.name))
    return [r for p in paths if (r := _load_valid(p)) is not None]


def _load_valid(path: Path) -> Rollout | None:
    body = json.loads((path / "rollout.json").read_text())
    return Rollout.load(path) if body.get("valid") else None


@dataclass
class State:
    """One end state S5 compares: the explorer's, a rollout's, a probe or the held-out negative."""

    id: str
    kind: str  # explorer | rollout | confirm | probe | negative
    start: Bundle
    end: Bundle
    frames: tuple[Path, ...] = ()
    rollout: Rollout | None = None
    targets: tuple[str, ...] = ()
    judgement: Judgement | None = None
    score: float | None = None

    @property
    def verdict(self) -> str:
        return self.judgement.verdict

    def agrees(self) -> bool:
        return (self.score == 1.0) == (self.verdict == "completed")

    def success(self, verdict: str | None = None) -> bool:
        """An eligible, reward-1, judge-completed attempt."""
        r = self.rollout
        return (
            r is not None
            and r.valid
            and r.eligible
            and r.reward_for(self.score) == 1.0
            and (verdict or self.verdict) == "completed"
        )

    def to_dict(self) -> dict:
        out = {"id": self.id, "kind": self.kind, "score": self.score, "frames": [p.name for p in self.frames]}
        if self.rollout is not None:
            out |= {"actor": self.rollout.actor, "reward": self.rollout.reward_for(self.score)}
        return out | {"judge": None if self.judgement is None else self.judgement.to_dict()}


@dataclass
class Outcome:
    status: str  # admitted | pending | held | dropped
    reason: str = ""
    label: str | None = None
    needs: tuple[str, ...] = ()
    successes: dict = field(default_factory=dict)
    spec: Spec | None = None
    record: dict | None = None

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self) | {"needs": list(self.needs)}
        return out | {"spec": None if self.spec is None else self.spec.to_dict()}


class S5:
    def __init__(
        self,
        spec: Spec,
        explorer_dir: Path,
        rollouts: Sequence[Rollout],
        judge: Judge,
        repairer: Repairer,
        masks: Masks,
        *,
        label: Label,
        rounds: int = REPAIR_ROUNDS,
        mobilegym_root=None,
        candidate: str = "",
        out: Path | None = None,
    ):
        if repairer.family != judge.family:
            raise ValueError(f"repair runs in the judge's family {judge.family!r}, not {repairer.family!r}")
        self.frozen = self.spec = spec
        self.explorer_dir, self.explorer = Path(explorer_dir), Trace.load(explorer_dir)
        self.start, self.explorer_end = self.explorer.start, self.explorer.last
        self.rollouts = [r for r in rollouts if r.valid]
        self.judge, self.repairer, self.masks, self.label_of = judge, repairer, masks, label
        self.rounds, self.mobilegym_root, self.candidate, self.out = rounds, mobilegym_root, candidate, out
        self.record = self._record(spec)
        self.states: list[State] = []
        self.held: set[str] = set()
        self.shaped: set[str] = set()
        self.log: dict[str, Any] = {"schema": SCHEMA, "candidate": candidate, "rounds_cap": rounds, "repairs": []}

    # ---- run ------------------------------------------------------------------------------------------------

    async def run(self) -> Outcome:
        explorer = State(
            "explorer", "explorer", self.start, self.explorer_end, self._frames(self.explorer, self.explorer_dir)
        )
        self.states = [explorer, *(self._rollout_state(r, "rollout") for r in self.rollouts)]
        await self._judge(self.states)
        await self._add_probes(self.spec)
        if issue := self._instruction_issue():
            return self._finish(Outcome("dropped", issue))

        positive = self._held_out_positive()
        negative = self._negative(positive)
        self.held = {s.id for s in (positive, negative) if s is not None}
        self.log["held_out"] = {"positive": positive and positive.id, "negative": negative and negative.id,
                                "negative_base": self._negative_base}  # fmt: skip
        if negative is not None and not any(s is negative for s in self.states):
            self.states.append(negative)
            await self._judge([negative])

        await self._incidental()
        await self._score(self.states)
        disagreeing = self._disagreeing(exclude=self.held)
        used = 0
        while disagreeing and used < self.rounds:
            used += 1
            await self._repair(used, disagreeing)
            disagreeing = self._disagreeing(exclude=self.held)
        self.log["rounds_used"] = used
        if disagreeing:
            ids = [s.id for s in disagreeing]
            return self._finish(Outcome("dropped", f"verifier and judge still disagree after {used} repairs: {ids}"))
        return self._finish(self._decide())

    async def resume(self, *, confirm: Iterable[Rollout] = (), solver: Iterable[Rollout] = ()) -> Outcome:
        """Judge and score rollouts run after the freeze, then decide again; no repair follows."""
        added = [self._rollout_state(r, "confirm") for r in confirm if r.valid]
        added += [self._rollout_state(r, "rollout") for r in solver if r.valid]
        self.rollouts += [s.rollout for s in added if s.kind == "rollout"]
        self.states += added
        await self._judge(added)
        await self._score(added)
        if issue := self._instruction_issue():
            return self._finish(Outcome("dropped", issue))
        return self._finish(self._decide())

    # ---- decision -------------------------------------------------------------------------------------------

    def _decide(self) -> Outcome:
        by_id = {s.id: s for s in self.states}
        for held in sorted(self.held):
            state = by_id[held]
            want = 1.0 if state.kind == "rollout" else 0.0
            if state.score != want:
                return Outcome("held", f"held-out {state.kind} {state.id} scores {state.score} after the last repair")
        disagreeing = self._disagreeing()
        if disagreeing:
            return Outcome("held", f"verifier and judge disagree on {[s.id for s in disagreeing]} after the freeze")
        unsure = [s for s in self.states if not s.judgement.decided]
        if len(unsure) > 1:
            return Outcome("held", f"{len(unsure)} can't-tell states: {[s.id for s in unsure]}")
        if unsure:
            either = {v: self._admission({unsure[0].id: v}) for v in ("completed", "failed")}
            if _comparable(either["completed"]) != _comparable(either["failed"]):
                return Outcome("held", f"the can't-tell on {unsure[0].id} could change admission or the label")
        return self._admission({})

    def _admission(self, imputed: dict[str, str]) -> Outcome:
        """The admission rules and label with each can't-tell state answered as ``imputed`` says."""

        def verdict(s: State) -> str:
            return imputed.get(s.id, s.verdict)

        tries = [s for s in self.states if s.kind == "rollout"]
        wins = [s for s in tries if s.success(verdict(s))]
        policy = sum(s.rollout.actor == "policy" for s in wins)
        ran_solver = any(s.rollout.actor == "solver" for s in tries)
        solver = sum(s.rollout.actor == "solver" for s in wins) if ran_solver else None
        successes = {"policy": policy, "solver": solver, "ids": [s.id for s in wins]}

        def outcome(status: str, reason: str = "", label: str | None = None, needs: Sequence[str] = ()) -> Outcome:
            return Outcome(status, reason, label, tuple(needs), successes)

        needs = ["solver"] if policy == 0 and solver is None else []
        if len(wins) == 1 and wins[0].rollout.rollout_id in self.shaped:
            confirms = [s for s in self.states if s.kind == "confirm"]
            if not confirms:
                needs.append("confirm")
            elif not any(s.success(verdict(s)) for s in confirms):
                return outcome("held", "the fresh confirming rollout did not succeed")
        if needs:
            return outcome("pending", needs=needs)
        label = self.label_of(policy, solver)
        if label == "held" or not wins:
            return outcome("held", "no eligible, reward-1, judge-completed S4 success", label)
        if not any(verdict(s) == "failed" and s.score == 0.0 and self._changed(s) for s in self.states):
            return outcome("dropped", "no decided failure with a material change", label)
        return outcome("admitted", label=label)

    def _disagreeing(self, exclude: set[str] = frozenset()) -> list[State]:
        return [s for s in self.states if s.id not in exclude and s.judgement.decided and not s.agrees()]

    def _instruction_issue(self) -> str | None:
        flagged = [s for s in self.states if s.judgement.instruction != "clear"]
        if not flagged:
            return None
        s = flagged[0]
        return f"the judge called the instruction {s.judgement.instruction} on {s.id}: {s.judgement.reason}"

    # ---- held-out evidence ----------------------------------------------------------------------------------

    def _held_out_positive(self) -> State | None:
        wins = [s for s in self.states if s.kind == "rollout" and s.rollout.eligible and s.rollout.reward == 1.0
                and s.verdict == "completed"]  # fmt: skip
        return wins[0] if len(wins) >= 2 else None

    def _negative(self, positive: State | None) -> State | None:
        """A wrong record with the same value or a forbidden edit, from the frozen spec, on a state repair never sees."""
        self._negative_base = None
        for base in (positive, None) if positive is not None else (None,):
            self._negative_base = "explorer" if base is None else base.id
            start, end = (base.start, base.end) if base is not None else (self.start, self.explorer_end)
            try:
                built = gate.probes(self.frozen, start, end, mobilegym_root=self.mobilegym_root)
            except SpecError:
                continue
            for kind in NEGATIVE_KINDS:
                for probe in built:
                    if probe.bundle is not None and probe.name.split(":")[0] == kind:
                        if base is None:  # the same mutation as the explorer's probe: that state becomes the negative
                            state = next(s for s in self.states if s.id == f"probe:{probe.name}")
                            state.id, state.kind = f"negative:{probe.name}", "negative"
                            return state
                        return State(f"negative:{probe.name}", "negative", start, probe.bundle, targets=probe.targets)
        self._negative_base = None
        return None

    async def _incidental(self) -> None:
        completed = {s.rollout.rollout_id: s.end for s in self.states
                     if s.kind == "rollout" and s.verdict == "completed" and s.id not in self.held}  # fmt: skip
        protected = [t for s in self.states if s.kind in ("probe", "negative") for t in s.targets]
        args = dict(held_out=(), masks=self.masks, protected=protected)
        spec, added = incidental_step(self.spec, self.start, self.explorer_end, completed, **args)
        contributors = sorted(
            rid for rid, end in completed.items()
            if set(incidental_step(self.spec, self.start, self.explorer_end, {rid: end}, **args)[1]) & set(added)
        )  # fmt: skip
        self.log["incidental"] = {"completed": sorted(completed), "added": added, "contributors": contributors}
        if not added:
            return
        record = self._record(spec)
        report = await gate.offline_gate(
            spec, record, self.start, self.explorer_end, mobilegym_root=self.mobilegym_root
        )
        if not report.passed:
            self.log["incidental"]["gate"] = report.to_dict()
            return
        self.spec, self.record = spec, record
        self.shaped |= set(contributors)
        await self._add_probes(spec)

    # ---- repair ---------------------------------------------------------------------------------------------

    async def _repair(self, round_no: int, disagreeing: list[State]) -> None:
        entry: dict[str, Any] = {"round": round_no, "states": [s.id for s in disagreeing]}
        self.log["repairs"].append(entry)
        self.shaped |= {s.rollout.rollout_id for s in disagreeing if s.rollout is not None}
        packet = build_packet(self.spec, self.start, self.explorer_end, self.masks, disagreeing)
        context = {"candidate": self.candidate, "round": round_no}
        try:
            spec, why = await asyncio.to_thread(
                self.repairer.repair, self.frozen, self.spec, packet, self.start, self.explorer_end, context=context
            )
        except Exception as e:  # a refused reply is in the call log; the round is spent
            entry["error"] = f"{type(e).__name__}: {e}"[:500]
            return
        record = self._record(spec)
        report = await gate.offline_gate(
            spec, record, self.start, self.explorer_end, mobilegym_root=self.mobilegym_root
        )
        entry |= {"reason": why, "entries": [e.model_dump(by_alias=True, mode="json") for e in spec.entries]}
        if not report.passed:
            entry["gate"] = report.to_dict()
            return
        self.spec, self.record = spec, record
        await self._add_probes(spec)
        await self._score(self.states)

    # ---- states ---------------------------------------------------------------------------------------------

    def _rollout_state(self, rollout: Rollout, kind: str) -> State:
        frames = self._frames(rollout.trace, rollout.trace_dir)
        prefix = "confirm" if kind == "confirm" else rollout.actor
        return State(f"{prefix}:{rollout.rollout_id}", kind, rollout.trace.start, rollout.trace.last, frames, rollout)

    def _frames(self, trace: Trace, trace_dir: Path) -> tuple[Path, ...]:
        return frame_paths(trace, trace_dir, self.masks)

    async def _add_probes(self, spec: Spec) -> None:
        """Each probe of ``spec`` not already held, judged and scored."""
        seen = {_canonical(s.end.sources) for s in self.states if s.kind in ("probe", "negative")}
        new = []
        for probe in gate.probes(spec, self.start, self.explorer_end, mobilegym_root=self.mobilegym_root):
            if probe.bundle is None or _canonical(probe.bundle.sources) in seen:
                continue
            seen.add(_canonical(probe.bundle.sources))
            name = f"probe:{probe.name}"
            if any(s.id == name for s in self.states):
                name = f"probe:{probe.name}@{len(self.log['repairs'])}"
            new.append(State(name, "probe", self.start, probe.bundle, targets=probe.targets))
        self.states += new
        await self._judge(new)
        await self._score(new)

    async def _judge(self, states: Iterable[State]) -> None:
        for s in states:
            if s.judgement is None:
                evidence = Evidence(self.spec.instruction, s.start, s.end, s.frames)
                context = {"candidate": self.candidate, "state": s.id}
                s.judgement = await asyncio.to_thread(self.judge.label, evidence, self.masks, context=context)

    async def _score(self, states: Iterable[State]) -> None:
        for s in states:
            try:
                s.score = await gate.state_score(self.record, s.start, s.end, mobilegym_root=self.mobilegym_root)
            except Exception:  # a verifier that raises on a saved state fails it
                s.score = 0.0

    def _record(self, spec: Spec) -> dict:
        return task_record(spec, compile_spec(spec, self.start, self.explorer_end), self.explorer.record)

    def _changed(self, state: State) -> bool:
        return bool(material(diff(state.start, state.end), self.masks))

    def _finish(self, outcome: Outcome) -> Outcome:
        outcome.spec, outcome.record = outcome.spec or self.spec, outcome.record or self.record
        self.log |= {
            "outcome": outcome.to_dict(),
            "shaped": sorted(self.shaped),
            "states": [s.to_dict() for s in self.states],
        }
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "s5.json").write_text(json.dumps(self.log, ensure_ascii=False, indent=1, default=str))
        return outcome


def _comparable(outcome: Outcome) -> tuple:
    return outcome.status, outcome.label, outcome.needs


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
