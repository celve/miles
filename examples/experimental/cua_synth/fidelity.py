"""Instruction-fidelity stages around the 0/1/0 gate: near misses written by a separate adversarial call that never
sees the verifier, and a fidelity judge that reads the whole task."""

import json
import logging

from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.generator import Generator
from examples.experimental.cua_synth.record import NEAR_MISS_KINDS, Check, GateResult, Probe, TaskRecord
from examples.experimental.cua_synth.substrate import Substrate, WorldContext
from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)


class Requirement(BaseModel):
    id: str = Field(min_length=1)  # `A<n>` for the author's n-th listed requirement, `R<n>` for the adversary's own
    text: str = Field(min_length=1)
    quote: str = ""  # the instruction's own words stating it
    not_stated: bool = False  # an author-listed requirement the adversary finds the instruction does not state


class NearMisses(BaseModel):
    """The adversary's reply: the instruction's requirements and one wrong end state per requirement, plus the
    standard near misses that apply."""

    requirements: list[Requirement] = Field(min_length=1)
    near_misses: list[Probe] = Field(min_length=1)

    @field_validator("requirements", mode="before")
    @classmethod
    def _well_formed(cls, raw: list) -> list[Requirement]:
        kept = []
        for entry in raw if isinstance(raw, list) else []:
            try:
                kept.append(Requirement.model_validate(entry))
            except ValidationError:
                continue
        return kept

    @field_validator("near_misses", mode="before")
    @classmethod
    def _usable(cls, raw: list) -> list[Probe]:
        """Keeps each entry that names the requirement it breaks by id and validates as a probe, any other kind (such
        as `wrong_value`) read as `requirement`; one bad entry does not cost the others."""
        kept, names = [], set()
        for entry in raw if isinstance(raw, list) else []:
            if not isinstance(entry, dict) or not entry.get("requirement_id"):
                continue
            kind = entry.get("kind") if entry.get("kind") in NEAR_MISS_KINDS else "requirement"
            try:
                p = Probe.model_validate({**entry, "kind": kind})
            except ValidationError:
                continue
            while p.name in names:
                p.name += "_"
            names.add(p.name)
            kept.append(p)
        return kept


class FidelityVerdict(BaseModel):
    """The audit's three questions; any false rejects the candidate."""

    exact_completion_passes: bool
    wrong_completion_fails: bool
    oracle_fair: bool
    reason: str = ""

    @property
    def failed(self) -> list[str]:
        answers = self.model_dump(include={"exact_completion_passes", "wrong_completion_fails", "oracle_fair"})
        return [k for k in ("exact_completion_passes", "wrong_completion_fails", "oracle_fair") if not answers[k]]


ADVERSARY_SYSTEM = (
    "You test computer-use tasks adversarially. You never see the task's verifier. You write end states that look "
    "like a finished task but are wrong in exactly one way, to catch verifiers that check too little."
)

ADVERSARY_ASK = """1. List every requirement the instruction states for the end state, each with an `id`, its `text` in one short line, and `quote`, the words of the instruction that state it, copied exactly: each value, entity, name, date, time, place and format it asks for, and each thing it says must stay unchanged or must not be done. Return each requirement the author listed under its id (A1, A2, ...) with its text copied unchanged: give its quote, or, only if the instruction does not state it, set `not_stated` to true and leave `quote` empty; never both. `not_stated` is only for the author's requirements. Number the ones you add R1, R2, ..., each id used once. List only what the instruction states; a requirement you add whose quote is not in the instruction is discarded.
2. For each requirement write one near miss of kind "requirement": a script, in a language the script API above allows for probes, whose end state meets every other requirement and breaks that one the way a careless agent would (a neighbouring value, the wrong one of two similar records, a forbidden extra change). Usually it is the reference solution with one change. Set `requirement_id` to that requirement's id. Every requirement needs its own near miss that runs: the task is not admitted while one is untested. An author's requirement marked `not_stated` needs none.
3. Also write each of these that applies to this task, with `requirement_id` naming the one requirement it breaks:
 - edit_not_create: the task asks for a new item; edit an existing item to hold the requested content instead.
 - other_entity: write the right content for another user, account, list, contact or record than the one the instruction means.
 - contains_expected: the task asks for an answer or value; give a wrong one that contains the expected text (a longer ID, a negated phrase, extra digits).
 - forbidden_format: the instruction fixes a format (exact text, case, spacing, units, file name); give the right content in a format it forbids.
Every near miss must leave a state a careful reader of the instruction would call wrong; never a state that is also correct. Give each a snake_case name unique in the reply."""

JUDGE_SYSTEM = "You audit computer-use tasks for agreement between the instruction and the verifier that grades it."

JUDGE_ASK = """Read the verifier and the oracle exactly, as code, and answer three questions:
1. exact_completion_passes: would an agent that does exactly what the instruction says, through the apps' normal interface, score 1? False if the verifier needs something the instruction does not ask for, reads a different setting or place than the app uses, or rejects the ordinary form of a correct answer.
2. wrong_completion_fails: would every materially wrong completion score 0? False if you can name a concrete wrong end state that passes: a requirement the verifier never checks (a value, time, calendar, name, protected field, other items left unchanged), a query not scoped to the acting user or account, a substring, stripped or case-folded comparison where the instruction asks for exact text, or an edited existing item passing a check for a new one.
3. oracle_fair: does the oracle reach the end state the instruction asks for, using only information the agent can find in the world? False if it skips a deliverable the instruction asks for or writes a value the agent could not see.
In `reason`, name the concrete counterexample for each false."""


def _task_block(ctx: WorldContext, record: TaskRecord) -> str:
    return (
        f"World:\n{ctx.shown()}\n\nHow scripts reach this world:\n{ctx.script_api}\n\n"
        f"Instruction:\n{record.instruction}\n\nChanges the task makes to the world's start state (reset):\n"
        f"{json.dumps(record.reset, indent=1)}\n\n"
    )


def _schema_line(schema: type[BaseModel]) -> str:
    return (
        f"Reply with one JSON object matching this schema and nothing else:\n{json.dumps(schema.model_json_schema())}"
    )


def near_miss_prompt(ctx: WorldContext, record: TaskRecord) -> list[dict]:
    """The adversary sees the world, the instruction, the reset and the oracle, never the verifier or the probes."""
    user = (
        _task_block(ctx, record) + f"A reference solution (the oracle script):\n{record.oracle.model_dump_json()}\n\n"
    )
    if record.requirements:
        user += "The task's author lists these requirements; return each under its id with its text unchanged, and add any the instruction states that they missed:\n"
        user += "\n".join(f"- A{i}: {r}" for i, r in enumerate(record.requirements, 1)) + "\n\n"
    user += f"{ADVERSARY_ASK}\n\n{_schema_line(NearMisses)}"
    return [{"role": "system", "content": ADVERSARY_SYSTEM}, {"role": "user", "content": user}]


def judge_prompt(ctx: WorldContext, record: TaskRecord) -> list[dict]:
    """The judge sees the whole task as generated, but not the near misses, so its effect can be measured alone."""
    task = {"verifier": record.verifier, "oracle": record.oracle, "probes": record.probes}
    user = _task_block(ctx, record) + f"Task:\n{json.dumps({k: _dump(v) for k, v in task.items()}, indent=1)}\n\n"
    user += f"{JUDGE_ASK}\n\n{_schema_line(FidelityVerdict)}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def _norm(text: str | None) -> str:
    return " ".join((text or "").strip(" \"'“”‘’「」『』").split()).casefold()


def _quoted(quote: str | None, instruction: str) -> bool:
    words = _norm(quote)
    return len(words) >= 2 and words in _norm(instruction)


def _dump(value):
    return [v.model_dump() for v in value] if isinstance(value, list) else value.model_dump()


class Fidelity:
    """Runs the stages it was built with, in order: the base gate, then near misses written for and run on what it
    admitted, then the coverage check, then the judge. A failed adversary or judge call aborts the record, never
    rejects it."""

    def __init__(self, generator: Generator, *, near_misses: bool = False, judge: bool = False, attempts: int = 3):
        if not (near_misses or judge):
            raise ValueError("Fidelity needs near_misses, judge or both")
        self.generator, self.near_misses, self.judge, self.attempts = generator, near_misses, judge, attempts

    def _ask(self, messages: list[dict], schema: type[BaseModel], stage: str, record_id: str, check=None):
        for attempt in range(1, self.attempts + 1):
            try:
                context = {"record_id": record_id, "attempt": attempt}
                reply = self.generator.ask(messages, schema, stage=stage, context=context)
                return check(reply) if check is not None else reply
            except Exception:
                logger.warning("fidelity call for %s failed (attempt %d)", schema.__name__, attempt, exc_info=True)
                if attempt == self.attempts:
                    raise

    def write_near_misses(self, ctx: WorldContext, record: TaskRecord) -> NearMisses:
        """Near misses count only through the id of a requirement the instruction states. An author-listed id
        comes back with its own text and either a quote from the instruction or an explicit `not_stated`; the
        adversary's own requirements are dropped unless quoted. Any other reply is retried: a repeated id, a missing
        or rewritten author id, an author quote not in the instruction, `not_stated` with a quote or on an added id,
        or a requirement without its own near miss."""
        author = {f"A{i}": text for i, text in enumerate(record.requirements, 1)}

        def grounded(reply: NearMisses) -> NearMisses:
            ids = [r.id for r in reply.requirements]
            if repeated := sorted({i for i in ids if ids.count(i) > 1}):
                raise ValueError(f"requirement ids repeated: {', '.join(repeated)}")
            for r in reply.requirements:
                if r.not_stated and r.id not in author:
                    raise ValueError(f"requirement {r.id} is not the author's, so it cannot be not_stated")
                if r.not_stated and r.quote.strip():
                    raise ValueError(f"author requirement {r.id} is both quoted and not_stated")
            if dropped := [a for a in author if a not in ids]:
                raise ValueError(f"author requirements missing: {', '.join(dropped)}")
            stated, set_aside = {}, []
            for r in reply.requirements:
                if r.id in author:
                    if _norm(r.text) != _norm(author[r.id]):
                        raise ValueError(f"author requirement {r.id} rewritten: {r.text!r}")
                    if r.not_stated:
                        set_aside.append(r)
                    elif _quoted(r.quote, record.instruction):
                        stated[r.id] = r
                    else:
                        raise ValueError(f"author requirement {r.id} quotes words not in the instruction: {r.quote!r}")
                elif _quoted(r.quote, record.instruction):
                    stated[r.id] = r
            kept = [p.model_copy(update={"requirement": stated[p.requirement_id].text})
                    for p in reply.near_misses if p.requirement_id in stated]  # fmt: skip
            if not stated or not kept:
                raise ValueError("no requirement quotes the instruction, or no near miss names one")
            if missing := [r.text for i, r in stated.items() if not any(p.requirement_id == i for p in kept)]:
                raise ValueError(f"no near miss for: {'; '.join(missing)}")
            return reply.model_copy(update={"requirements": [*stated.values(), *set_aside], "near_misses": kept})

        return self._ask(near_miss_prompt(ctx, record), NearMisses, "near_misses", record.id, check=grounded)

    def verdict(self, ctx: WorldContext, record: TaskRecord) -> FidelityVerdict:
        return self._ask(judge_prompt(ctx, record), FidelityVerdict, "judge", record.id)

    def gate(self, substrate: Substrate, record: TaskRecord, *, attempts: int = 3) -> GateResult:
        """The 0/1/0 gate with the enabled stages; sets `record.near_misses` when it writes them."""
        ctx = substrate.world_context(record.world_id)
        record.near_misses = []
        result = run_gate(substrate, record, attempts=attempts)
        if result.status != "admitted":
            return result
        if self.near_misses:
            try:
                written = self.write_near_misses(ctx, record)
            except Exception as e:
                reason = f"infra:near_miss_writer:{type(e).__name__}: {e}"
                return result.model_copy(update={"status": "aborted", "reason": reason})
            record.near_misses = written.near_misses
            near = run_gate(substrate, record, attempts=attempts, near_misses_only=True)
            result = near.model_copy(update={"checks": result.checks + near.checks})
            if result.status == "admitted":
                result = _coverage(result, record, written.requirements)
            if result.status != "admitted":
                return result
        if not self.judge:
            return result
        try:
            verdict = self.verdict(ctx, record)
        except Exception as e:
            return result.model_copy(
                update={"status": "aborted", "reason": f"infra:fidelity_judge:{type(e).__name__}: {e}"}
            )
        result.checks.append(Check(name="fidelity", passed=not verdict.failed, details=verdict.model_dump()))
        if verdict.failed:
            result.status, result.reason = "rejected", f"fidelity:{','.join(verdict.failed)}: {verdict.reason}"
        return result


def _coverage(result: GateResult, record: TaskRecord, requirements: list[Requirement]) -> GateResult:
    """Admission needs every stated requirement to have a near miss that ran and scored 0; a skipped one (its script
    failed, or the verifier errored) is no evidence, so missing coverage is inconclusive, never a pass."""
    ran = {c.name.removeprefix("near_miss:") for c in result.checks if c.name.startswith("near_miss:") and c.passed
           and "skipped" not in c.details}  # fmt: skip
    covered = {p.requirement_id for p in record.near_misses if p.name in ran}
    untested = [r.text for r in requirements if r.id not in covered and not r.not_stated]
    details = {"requirements": [r.model_dump() for r in requirements], "untested": untested,
               "not_stated": [r.text for r in requirements if r.not_stated]}  # fmt: skip
    result.checks.append(Check(name="near_miss_coverage", passed=not untested, details=details))
    if untested:
        reason = (
            f"inconclusive:near_miss_coverage: {len(untested)} of {sum(not r.not_stated for r in requirements)} untested: {'; '.join(untested)}"
        )
        return result.model_copy(update={"status": "aborted", "reason": reason})
    return result
