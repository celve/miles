"""S5: judge every end state, repair the verifier on held-out-safe evidence, and admit or drop the candidate (design §4,
§5, Manager's pick A5).

For one candidate, a frozen spec from S3, its explorer trace and its S4 rollouts (``rollouts/<n>/{rollout.json,trace}``,
the layout agreed with S4):

1. The judge labels the explorer's end, every valid rollout's end (with key frames) and every compiled probe (diff
   only) but ``collateral_new_row``, whose unlisted field of a new row the judge reads as a default the app wrote: it
   stays a control the verifier must score 0 and is never the held-out negative. An instruction it calls ambiguous or not visible drops the candidate; it is never rewritten.
   Any judgement, however late, that flags the instruction drops it.
2. Held-out evidence, reserved before any verifier score: with two or more decided, eligible, judge-completed S4
   rollouts, the first whose evidence is not the explorer's is the blind positive; the negative, a wrong record with
   the same value or a forbidden edit, is built on the frozen spec over an S4-accepted success's or the explorer's end,
   independent of every state repair sees where a base allows (else it shares an S3.4 probe, logged). Evidence is what
   repair sees, the material diff as the packet renders it: any state showing held-out evidence is withheld
   from the incidental step, the loop and repair, and scored once, after the last repair. With no negative at all the
   candidate is held.
3. ``incidental.incidental_step`` over the other judge-completed rollouts, each diffed against its own reset, every
   probe's and the negative's targets protected and any field one of their resets seeded differently refused as reset
   noise, logged by rollout.
4. Verifier and judge are compared on state alone over every decided state but the held-out ones; while they disagree,
   at most ``rounds`` (0–2) repairs. A change, incidental or repaired, stands only when it compiles, passes the gate
   (S3.4) and leaves every original probe of the frozen spec at 0; then every visible state is re-scored. Disagreement
   after the cap drops the candidate.
5. Admission: no verifier error; the held-out positive scores 1 and the negative 0; verifier and judge agree on every
   decided state; at most one can't-tell, and only when neither answer, checked for agreement too, could change
   admission or the label; at least one decided failure with a material change besides held-out evidence; at least one
   eligible, reward-1, judge-completed S4 success; with no blind positive and every success having shaped the verifier, a fresh confirming
   rollout; the solver when the policy has no success and none ran.

A result that needs rollouts is ``pending`` with ``needs`` (``confirm``, ``solver``); the driver runs them with S4 on the
final record and calls ``resume``, which takes only new episodes run on the final verifier, judges and scores them, and
decides again without repairing.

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

from examples.experimental.cua_synth.generator import InvalidCandidate
from examples.experimental.cua_synth.v2 import gate
from examples.experimental.cua_synth.v2.author import describe
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.diff import Masks, diff, material
from examples.experimental.cua_synth.v2.incidental import incidental_step
from examples.experimental.cua_synth.v2.judge import Evidence, Judge, Judgement, frame_paths
from examples.experimental.cua_synth.v2.repair import Repairer, build_packet
from examples.experimental.cua_synth.v2.spec import Spec, SpecError, compile_spec, task_record
from examples.experimental.cua_synth.v2.tries import ROLLOUT_SCHEMA, SOLVER_TRIES

SCHEMA = "cua_synth.v2.s5/1"
REPAIR_ROUNDS = 2
SCORED_EXITS = ("done", "max_turns")  # exits the training reward takes from the verifier (pillar1/agent.py)
NEGATIVE_KINDS = ("wrong_record", "collateral", "forbidden")
UNJUDGED = ("collateral_new_row",)
# at temperature 0 and a frozen max_tokens, asking again repeats an unparsable reply, so it drops the candidate
UNPARSED = "judge_unparsed"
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
    values: tuple[tuple[str, Any, Any], ...] = ()  # a probe's mutations, as gate.Probe.values
    judgement: Judgement | None = None
    score: float | None = None
    error: str | None = None
    evidence: str | None = field(default=None, repr=False)

    @property
    def verdict(self) -> str:
        return self.judgement.verdict

    def agrees(self, verdict: str | None = None) -> bool:
        return (self.score == 1.0) == ((verdict or self.verdict) == "completed")

    def success(self, verdict: str | None = None) -> bool:
        """An eligible, reward-1, judge-completed attempt."""
        r = self.rollout
        return (
            r is not None
            and self.score is not None
            and r.valid
            and r.eligible
            and r.reward_for(self.score) == 1.0
            and (verdict or self.verdict) == "completed"
        )

    def to_dict(self) -> dict:
        out = {"id": self.id, "kind": self.kind, "score": self.score, "error": self.error,
               "frames": [p.name for p in self.frames]}  # fmt: skip
        if self.rollout is not None:
            r = self.rollout
            reward = None if self.score is None else r.reward_for(self.score)
            out |= {"actor": r.actor, "eligible": r.eligible, "exit_status": r.exit_status, "reward": reward}
        if self.values:
            out["mutations"] = [{"path": p, "end": before, "probe": after} for p, before, after in self.values]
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
    cause: str | None = None  # a drop the pipeline books under its own reason: UNPARSED

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self) | {"needs": list(self.needs)}
        return out | {"spec": None if self.spec is None else self.spec.to_dict()}


class _Dropped(Exception):
    """The judge called the instruction ambiguous or not visible, or a judge or repair reply held no JSON reply."""

    def __init__(self, reason: str, cause: str | None = None):
        super().__init__(reason)
        self.cause = cause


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
        if isinstance(rounds, bool) or not isinstance(rounds, int) or not 0 <= rounds <= REPAIR_ROUNDS:
            raise ValueError(f"repair rounds are 0 to {REPAIR_ROUNDS}, not {rounds!r}")
        self.frozen = self.spec = spec
        self.explorer_dir, self.explorer = Path(explorer_dir), Trace.load(explorer_dir)
        self.start, self.explorer_end = self.explorer.start, self.explorer.last
        self.rollouts = [r for r in rollouts if r.valid]
        self.judge, self.repairer, self.masks, self.label_of = judge, repairer, masks, label
        self.rounds, self.mobilegym_root, self.candidate, self.out = rounds, mobilegym_root, candidate, out
        self.record = self._record(spec)
        self.states: list[State] = []
        self.held: list[State] = []
        self.controls: list[State] = []
        self.unjudged: list[State] = []
        self.shaped: set[str] = set()
        self.asked: tuple[str, ...] = ()
        self.log: dict[str, Any] = {"schema": SCHEMA, "candidate": candidate, "rounds_cap": rounds, "repairs": []}

    # ---- run ------------------------------------------------------------------------------------------------

    async def run(self) -> Outcome:
        try:
            return self._finish(await self._run())
        except _Dropped as e:
            return self._finish(Outcome("dropped", str(e), cause=e.cause))

    async def _run(self) -> Outcome:
        explorer = State(
            "explorer", "explorer", self.start, self.explorer_end, self._frames(self.explorer, self.explorer_dir)
        )
        self.states = [explorer, *(self._rollout_state(r, "rollout") for r in self.rollouts)]
        await self._judge(self.states)
        await self._add_probes(self.frozen)

        positive = self._held_out_positive()
        negative, base, independent = self._negative(positive)
        self.log["held_out"] = {"positive": positive and positive.id, "negative": negative and negative.id,
                                "negative_base": base, "independent": independent}  # fmt: skip
        if negative is None:
            return Outcome("held", "no wrong-record, collateral or forbidden negative can be built")
        self.held = [s for s in (positive, negative) if s is not None]
        self.states.append(negative)
        await self._judge([negative])
        self.controls = [*(s for s in self.states if s.kind == "probe" and not self._withheld(s)), *self.unjudged]

        await self._incidental()
        await self._score(self._visible())
        disagreeing = self._disagreeing(withhold=True)
        used = 0
        while disagreeing and used < self.rounds:
            used += 1
            await self._repair(used, disagreeing)
            disagreeing = self._disagreeing(withhold=True)
        self.log["rounds_used"] = used
        if disagreeing:
            ids = [s.id for s in disagreeing]
            return Outcome("dropped", f"verifier and judge still disagree after {used} repairs: {ids}")
        await self._score([s for s in self.states if self._withheld(s)])
        return self._decide()

    async def resume(self, *, confirm: Iterable[Rollout] = (), solver: Iterable[Rollout] = ()) -> Outcome:
        """Judge and score new episodes run on the final verifier, then decide again; no repair follows. A batch short of
        what the last outcome asked for holds the candidate."""
        confirm, solver = [r for r in confirm if r.valid], [r for r in solver if r.valid]
        if "solver" in self.asked and len(solver) < SOLVER_TRIES:
            return self._finish(Outcome("held", f"the solver gave {len(solver)} of {SOLVER_TRIES} valid attempts"))
        if "confirm" in self.asked and not confirm:
            return self._finish(Outcome("held", "no fresh confirming rollout could be collected"))
        seen = {s.rollout.rollout_id for s in self.states if s.rollout is not None}
        for r in [*confirm, *solver]:
            if r.rollout_id in seen:
                raise ValueError(f"rollout {r.rollout_id} is already one of this candidate's episodes")
            if verifier_of(r.trace.record) != verifier_of(self.record):
                raise ValueError(f"rollout {r.rollout_id} ran another verifier than the frozen final one")
            seen.add(r.rollout_id)
        added = [self._rollout_state(r, "confirm") for r in confirm]
        added += [self._rollout_state(r, "rollout") for r in solver]
        self.rollouts += solver
        self.states += added
        try:
            await self._judge(added)
        except _Dropped as e:
            return self._finish(Outcome("dropped", str(e), cause=e.cause))
        await self._score(added)
        return self._finish(self._decide())

    # ---- decision -------------------------------------------------------------------------------------------

    def _decide(self) -> Outcome:
        errors = [s for s in self.states if s.error]
        if errors:
            return Outcome("held", f"the verifier raised on {[s.id for s in errors]}: {errors[0].error}")
        for state in self.held:
            want = 1.0 if state.kind == "rollout" else 0.0
            if state.score != want:
                return Outcome("held", f"held-out {state.kind} {state.id} scores {state.score} after the last repair")
        disagreeing = self._disagreeing()
        if disagreeing:
            return Outcome("held", f"verifier and judge disagree on {[s.id for s in disagreeing]}")
        unsure = [s for s in self.states if not s.judgement.decided]
        # states the judge was asked the same question about, such as a probe and the negative it serves as, are one
        questions: dict[str, list[str]] = {}
        for s in unsure:
            questions.setdefault(s.judgement.digest, []).append(s.id)
        if len(questions) > 1:
            return Outcome("held", f"{len(questions)} can't-tell questions: {[s.id for s in unsure]}")
        if questions:
            [ids] = questions.values()
            either = {v: self._admission(dict.fromkeys(ids, v)) for v in ("completed", "failed")}
            if _comparable(either["completed"]) != _comparable(either["failed"]):
                return Outcome("held", f"the can't-tell on {', '.join(ids)} could change admission or the label")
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

        clash = [s.id for s in self.states if s.id in imputed and not s.agrees(imputed[s.id])]
        if clash:
            return outcome("held", f"verifier and judge disagree on {clash}")
        needs = ["solver"] if policy == 0 and solver is None else []
        blind = any(h.kind == "rollout" for h in self.held)
        if wins and not blind and all(w.rollout.rollout_id in self.shaped for w in wins):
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
        failures = [s for s in self.states if verdict(s) == "failed" and s.score == 0.0 and not self._withheld(s)]
        if not any(self._changed(s) for s in failures):
            return outcome("dropped", "no decided failure with a material change", label)
        return outcome("admitted", label=label)

    def _disagreeing(self, *, withhold: bool = False) -> list[State]:
        return [
            s for s in self.states
            if s.judgement.decided and s.score is not None and not s.agrees() and not (withhold and self._withheld(s))
        ]  # fmt: skip

    def _withheld(self, state: State) -> bool:
        return self._ev(state) in {self._ev(h) for h in self.held}

    def _visible(self) -> list[State]:
        return [s for s in self.states if not self._withheld(s)]

    def _ev(self, state: State) -> str:
        """What repair sees of a state: its material change as ``repair.build_packet`` renders it."""
        if state.evidence is None:
            state.evidence = _canonical([describe(c) for c in material(diff(state.start, state.end), self.masks)])
        return state.evidence

    # ---- held-out evidence ----------------------------------------------------------------------------------

    def _held_out_positive(self) -> State | None:
        """With two or more decided, eligible, judge-completed attempts, the first whose evidence is not the explorer's,
        chosen before any verifier score."""
        pool = [s for s in self.states if s.kind == "rollout" and s.rollout.eligible and s.verdict == "completed"]
        distinct = [s for s in pool if self._ev(s) != self._ev(self.states[0])]
        return distinct[0] if len(pool) >= 2 and distinct else None

    def _negative(self, positive: State | None) -> tuple[State | None, str | None, bool]:
        """A wrong record with the same value or a forbidden edit from the frozen spec, its base, and whether its
        evidence differs from every state repair may see; the first that differs, else the first built. Never one
        rendering as the explorer's change, which every repair packet carries."""
        baseline = self._ev(self.states[0])
        hidden = self._ev(positive) if positive else None
        visible = {self._ev(s) for s in self.states if self._ev(s) != hidden}
        # a base the frozen verifier accepted in S4, so its mutation is a failure and not an undone side effect
        accepted = [
            s for s in self.states if s.kind == "rollout" and s.verdict == "completed" and s.rollout.reward == 1.0
        ]
        fallback = None
        for base in [*sorted(accepted, key=lambda s: s is not positive), self.states[0]]:
            try:
                built = gate.probes(
                    self.frozen, base.start, base.end, mobilegym_root=self.mobilegym_root, masks=self.masks
                )
            except SpecError:
                continue
            for kind in NEGATIVE_KINDS:
                for probe in built:
                    if probe.bundle is None or probe.name.split(":")[0] != kind:
                        continue
                    state = State(
                        f"negative:{probe.name}",
                        "negative",
                        base.start,
                        probe.bundle,
                        targets=probe.targets,
                        values=probe.values,
                    )
                    if self._ev(state) == baseline:
                        continue
                    if self._ev(state) not in visible:
                        return state, base.id, True
                    fallback = fallback or (state, base.id)
        return (*fallback, False) if fallback else (None, None, False)

    async def _incidental(self) -> None:
        completed = {s.rollout.rollout_id: (s.start, s.end) for s in self.states
                     if s.kind == "rollout" and s.verdict == "completed" and not self._withheld(s)}  # fmt: skip
        protected = [t for s in [*self.states, *self.unjudged] if s.kind in ("probe", "negative") for t in s.targets]
        args = dict(held_out=(), masks=self.masks, protected=protected, during=self.explorer.steps)
        spec, added, noise = incidental_step(self.spec, self.start, self.explorer_end, completed, **args)
        contributors = sorted(
            rid for rid, ends in completed.items()
            if set(incidental_step(self.spec, self.start, self.explorer_end, {rid: ends}, **args)[1]) & set(added)
        )  # fmt: skip
        self.log["incidental"] = {"completed": sorted(completed), "added": added, "contributors": contributors,
                                  "reset_noise": noise}  # fmt: skip
        if not added:
            return
        record, refused = await self._check_change(spec)
        if refused:
            self.log["incidental"] |= refused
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
                self.repairer.repair,
                self.frozen,
                self.spec,
                packet,
                self.start,
                self.explorer_end,
                context=context,
                during=self.explorer.steps,
            )
        except Exception as e:  # a refused reply is in the call log; the round is spent
            entry["error"] = f"{type(e).__name__}: {e}"[:500]
            if isinstance(e, InvalidCandidate):
                raise self._unparsed("repair", f"round {round_no}", e) from e
            return
        entry |= {"reason": why, "entries": [e.model_dump(by_alias=True, mode="json") for e in spec.entries]}
        record, refused = await self._check_change(spec)
        if refused:
            entry |= refused
            return
        self.spec, self.record = spec, record
        await self._add_probes(spec)
        await self._score(self._visible())

    async def _check_change(self, spec: Spec) -> tuple[dict, dict]:
        """The record of a changed spec, and why the change is refused: a failed gate, or an original probe that now
        passes."""
        record = self._record(spec)
        report = await gate.offline_gate(
            spec,
            record,
            self.start,
            self.explorer_end,
            mobilegym_root=self.mobilegym_root,
            during=self.explorer.steps,
            masks=self.masks,
        )
        if not report.passed:
            return record, {"gate": report.to_dict()}
        passing = []
        for s in self.controls:
            try:
                score = await gate.state_score(record, s.start, s.end, mobilegym_root=self.mobilegym_root)
            except Exception:  # a control the new verifier cannot score is not one it still rejects
                score = None
            if score != 0.0:
                passing.append(s.id)
        return record, {"controls": passing} if passing else {}

    # ---- states ---------------------------------------------------------------------------------------------

    def _rollout_state(self, rollout: Rollout, kind: str) -> State:
        frames = self._frames(rollout.trace, rollout.trace_dir)
        prefix = "confirm" if kind == "confirm" else rollout.actor
        return State(f"{prefix}:{rollout.rollout_id}", kind, rollout.trace.start, rollout.trace.last, frames, rollout)

    def _frames(self, trace: Trace, trace_dir: Path) -> tuple[Path, ...]:
        return frame_paths(trace, trace_dir, self.masks, self.judge.frame_set)

    async def _add_probes(self, spec: Spec) -> None:
        """Each probe of ``spec`` whose states no probe already holds, judged; scoring is the caller's."""
        seen = {_raw(s) for s in [*self.states, *self.unjudged] if s.kind in ("probe", "negative")}
        taken = {s.id for s in [*self.states, *self.unjudged]}
        new = []
        for probe in gate.probes(
            spec,
            self.start,
            self.explorer_end,
            mobilegym_root=self.mobilegym_root,
            during=self.explorer.steps,
            masks=self.masks,
        ):
            if probe.bundle is None:
                continue
            state = State(
                f"probe:{probe.name}", "probe", self.start, probe.bundle, targets=probe.targets, values=probe.values
            )
            if _raw(state) in seen:
                continue
            seen.add(_raw(state))
            base, n = state.id, len(self.log["repairs"])
            while state.id in taken:
                state.id, n = f"{base}@{n}", n + 1
            taken.add(state.id)
            (self.unjudged if probe.name.split(":")[0] in UNJUDGED else new).append(state)
        self.states += new
        await self._judge(new)

    async def _judge(self, states: Iterable[State]) -> None:
        """Label each state not yet labelled; a flag on the instruction drops the candidate at once."""
        for s in states:
            if s.judgement is None:
                evidence = Evidence(self.spec.instruction, s.start, s.end, s.frames)
                context = {"candidate": self.candidate, "state": s.id}
                try:
                    s.judgement = await asyncio.to_thread(self.judge.label, evidence, self.masks, context=context)
                except InvalidCandidate as e:
                    raise self._unparsed("judge", s.id, e) from e
                if s.judgement.instruction != "clear":
                    raise _Dropped(f"the judge called the instruction {s.judgement.instruction} on {s.id}: "
                                   f"{s.judgement.reason}")  # fmt: skip

    def _unparsed(self, stage: str, at: str, e: InvalidCandidate) -> _Dropped:
        self.log["unparsed"] = {"stage": stage, "at": at, "call_id": e.call_id, "finish_reason": e.finish_reason,
                                "error": str(e)[:300]}  # fmt: skip
        why = f"the {stage} reply on {at} holds no JSON reply (finish_reason {e.finish_reason}, call {e.call_id})"
        return _Dropped(why, UNPARSED)

    async def _score(self, states: Iterable[State]) -> None:
        for s in states:
            try:
                s.score = await gate.state_score(self.record, s.start, s.end, mobilegym_root=self.mobilegym_root)
                s.error = None
            except Exception as e:  # kept apart: an error is neither a pass nor a failure
                s.score, s.error = None, f"{type(e).__name__}: {e}"[:300]

    def _record(self, spec: Spec) -> dict:
        return task_record(
            spec, compile_spec(spec, self.start, self.explorer_end, self.explorer.steps), self.explorer.record
        )

    def _changed(self, state: State) -> bool:
        return bool(material(diff(state.start, state.end), self.masks))

    def _finish(self, outcome: Outcome) -> Outcome:
        outcome.spec, outcome.record = outcome.spec or self.spec, outcome.record or self.record
        self.asked = outcome.needs
        self.log |= {
            "outcome": outcome.to_dict(),
            "shaped": sorted(self.shaped),
            "states": [s.to_dict() for s in self.states],
            "unjudged": [s.to_dict() for s in self.unjudged],
        }
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "s5.json").write_text(json.dumps(self.log, ensure_ascii=False, indent=1, default=str))
        return outcome


def _comparable(outcome: Outcome) -> tuple:
    return outcome.status, outcome.label if outcome.status == "admitted" else None, outcome.needs


def _raw(state: State) -> str:
    return _canonical([state.start.sources, state.end.sources])


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def verifier_of(record) -> object:
    """A record's verifier: a MobileGym row's ``verifier``, a desktop row's ``verify``."""
    return record.get("verifier", record.get("verify"))
