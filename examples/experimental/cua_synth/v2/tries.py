"""S4 real tries (design §4): an authored candidate run by fresh agents from its instruction alone, through Pillar 1's
training entry point (``pillar1.agent.run`` on ``records.materialize``, the record's pinned template, the real reward
call), and labelled by how often the policy solves it.

The **policy** makes 4 rollouts; the **solver** makes 2 only if the policy solved none. Each is an OpenAI-compatible
endpoint given by URL, each chat request under a deadline, each pointing in its own coordinates (a pixel solver beside
a ``grid1000`` policy, as it trains); a request that loses its connection is sent again inside the episode
(``transport.STATELESS_RESENDS``; the endpoints keep no state, so a resend costs at most a second generation). An infra
failure (``InfraAbort``: sandbox, transport, a model request refused or past its deadline, verifier error, or a trace
missing its end bundle) is rerun until the phase has its valid attempts, at most 3 reruns per candidate over both
phases; past that the candidate is held, not rejected. A rollout succeeds when it is valid, eligible and rewarded 1
(A3); S5 adds judge confirmation and recomputes the label with ``label``.

| label | policy successes of 4 | solver |
| --- | --- | --- |
| ``easy`` | 4 | not run |
| ``trainable`` | 1–3 | not run |
| ``reserve`` | 0 | at least one success of 2 |
| ``held`` | 0 | none (``unsolved``); or reruns spent (``infra``), or the record cannot run (``record_error``) |

On-disk layout, read by S5 (LIN-3993) and the emit step:

    <out>/candidates/<id>/
      candidate.json            cua_synth.v2.candidate/1: {id, record, spec, explorer}, S4's input
      s4.json                   cua_synth.v2.s4/1: {candidate, label, reason, checkpoint, policy, solver, reruns}
      calls.jsonl               every chat request of every rollout (``calls.ModelCall``; stage ``s4-policy``,
                                ``s4-solver`` or ``s4-utility-policy``; context names the rollout, turn and the
                                connection errors it was retried after)
      rollouts/<n>/             n = 0, 1, … in start order, infra attempts included
        rollout.json            cua_synth.v2.rollout/1 (``ROLLOUT_FIELDS``)
        trace/                  the episode's bundle trace (``bundle.Trace``), with frames/<n>.png
      utility/<n>/              the same, for utility.py's group-of-8 sample

    python -m examples.experimental.cua_synth.v2.tries run <out> <candidate id>... --policy-url URL \\
        --policy-checkpoint ID --solver-url URL --solver-checkpoint ID [--solver-coordinates pixel] [--concurrency 4]

Needs the AgentENV variables (``E2B_API_URL``, ``E2B_SANDBOX_URL``, ``E2B_API_KEY_FILE``) and the MobileGym template the
record pins.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from examples.experimental.cua_synth.calls import CallLog, ModelCall
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2.bundle import BundleError, Trace
from examples.experimental.cua_synth.v2.export_manifest import record_digest
from examples.experimental.cua_synth.v2.spec import Spec, task_record
from examples.experimental.pillar1 import agent, records, transport
from pydantic import BaseModel, ConfigDict, Field

from miles.rollout.agentic.errors import InfraAbort

CANDIDATE_SCHEMA = "cua_synth.v2.candidate/1"
ROLLOUT_SCHEMA = "cua_synth.v2.rollout/1"
CALLS = "calls.jsonl"
S4_SCHEMA = "cua_synth.v2.s4/1"
POLICY_TRIES, SOLVER_TRIES, MAX_RERUNS = 4, 2, 3
REQUEST_TIMEOUT_S = 120.0  # P3 (LIN-3997) measured iter_39 at 22.8 s max per turn, 32 at once
# the episode owns these keys of a chat request (training's build_chat_request_kwargs reserves them too)
RESERVED_REQUEST_KEYS = frozenset({"messages"})
LABELS = ("trainable", "reserve", "easy", "held")
Role = Literal["policy", "solver"]
ROLLOUT_FIELDS = (
    "schema",
    "rollout_id",
    "candidate",
    "actor",
    "model",
    "checkpoint",
    "coordinates",
    "record_digest",
    "valid",
    "infra_error",
    "exit_status",
    "reward",
    "eligible",
    "state_success",
    "verifier_score",
    "success",
    "answer",
    "steps",
    "turns",
    "elapsed_s",
    "pillar1",
)


def label(policy: int, solver: int | None) -> str:
    """The label from success counts: ``policy`` of 4 valid attempts, ``solver`` of 2, None when it has not run."""
    if not 0 <= policy <= POLICY_TRIES or (solver is not None and not 0 <= solver <= SOLVER_TRIES):
        raise ValueError(f"success counts out of range: policy {policy}, solver {solver}")
    if policy == POLICY_TRIES:
        return "easy"
    if policy:
        return "trainable"
    if solver is None:
        raise ValueError("a policy 0/4 is labelled only once the solver has run")
    return "reserve" if solver else "held"


@dataclass(frozen=True)
class Actor:
    role: Role
    base_url: str
    checkpoint: str
    request_kwargs: dict[str, Any] = field(default_factory=dict)
    timeout_s: float = REQUEST_TIMEOUT_S
    coordinates: agent.Coordinates | None = None  # None: PILLAR1_COORDINATES, as training reads it

    def __post_init__(self):
        if reserved := sorted(RESERVED_REQUEST_KEYS & set(self.request_kwargs)):
            raise ValueError(f"the {self.role}'s request options may not set {reserved}")
        if not (math.isfinite(self.timeout_s) and self.timeout_s > 0):
            raise ValueError(f"the {self.role}'s request timeout must be finite and positive, not {self.timeout_s}")
        if self.coordinates is not None and self.coordinates not in agent.COORDINATES:
            raise ValueError(f"the {self.role}'s coordinates are one of {agent.COORDINATES}, not {self.coordinates!r}")

    @property
    def model(self) -> str:
        return str(self.request_kwargs.get("model", "default"))


class Candidate(BaseModel):
    """S4's input: the pending record, the spec it was compiled from, and the explorer's trace directory."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    candidate_schema: Literal["cua_synth.v2.candidate/1"] = Field(default=CANDIDATE_SCHEMA, alias="schema")
    id: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    record: RuntimeTaskRecord
    spec: dict[str, Any] | None = None
    explorer: str | None = None

    @classmethod
    def from_authored(
        cls, candidate_id: str, spec: Spec, verifier: dict, explorer: Path, *, split: str = "train"
    ) -> Candidate:
        """The pending v2 row for ``compile_spec``'s ``verifier``: the explorer's pinned template and native reset (its
        apps and seed patches), with the spec's instruction; a desktop one is the explorer's record with the spec's
        instruction and ``python-reward`` verifier (``spec.task_record``)."""
        trace = Trace.load(explorer)
        task = trace.record
        if trace.family == "desktop":
            row = task_record(spec, verifier, {**task, "id": f"cua_synth:{candidate_id}", "split": split})
            return cls(id=candidate_id, record=row, spec=spec.to_dict(), explorer=str(explorer))
        reset: dict[str, Any] = {"apps": list(task["apps"])}
        if task.get("patches"):
            reset["patches"] = task["patches"]
        source = {k: v for k, v in verifier.items() if k != "kind"}
        record = RuntimeTaskRecord(
            id=f"cua_synth:{candidate_id}",
            template=trace.template,
            instruction=spec.instruction,
            reset=reset,
            verify={"lang": "mobilegym-assert", "source": json.dumps(source, ensure_ascii=False), "reward": "success"},
            split=split,
            family=task["suite"],
        )
        return cls(id=candidate_id, record=record, spec=spec.to_dict(), explorer=str(explorer))

    def save(self, home: Path) -> None:
        home.mkdir(parents=True, exist_ok=True)
        (home / "candidate.json").write_text(self.model_dump_json(by_alias=True, indent=1))

    @classmethod
    def load(cls, home: Path) -> Candidate:
        return cls.model_validate_json((Path(home) / "candidate.json").read_text())


class Budget:
    """The reruns a candidate may still spend on infra failures."""

    def __init__(self, reruns: int = MAX_RERUNS):
        self.left, self.used = reruns, 0

    def take(self) -> bool:
        if self.left <= 0:
            return False
        self.left, self.used = self.left - 1, self.used + 1
        return True


class Tries:
    """Runs candidates' rollouts under ``out``, at most ``concurrency`` episodes at once."""

    def __init__(self, out: Path, policy: Actor, solver: Actor | None = None, *, concurrency: int = 4):
        if policy.role != "policy" or (solver is not None and solver.role != "solver"):
            raise ValueError("the actors are a policy and a solver")
        self.out, self.actors = Path(out), {"policy": policy, "solver": solver}
        self.gate = asyncio.Semaphore(concurrency)

    def home(self, candidate_id: str) -> Path:
        return self.out / "candidates" / candidate_id

    async def run(self, candidate: Candidate) -> dict:
        """The whole S4 for one candidate: the policy's 4, the solver's 2 on 0/4, the label; written to ``s4.json``."""
        if self.actors["solver"] is None:
            raise ValueError("S4 needs a solver endpoint for a policy 0/4")
        home = self.home(candidate.id)
        candidate.save(home)
        if problem := runnable(candidate.record):
            return self._summary(candidate, "held", "record_error", [], None, Budget(), problem)
        budget = Budget()
        policy = await self.rollouts(candidate, "policy", POLICY_TRIES, budget)
        if len(policy) < POLICY_TRIES:
            return self._summary(candidate, "held", "infra", policy, None, budget)
        wins = sum(r["success"] for r in policy)
        if wins:
            return self._summary(candidate, label(wins, None), None, policy, None, budget)
        solver = await self.rollouts(candidate, "solver", SOLVER_TRIES, budget)
        if len(solver) < SOLVER_TRIES:
            return self._summary(candidate, "held", "infra", policy, solver, budget)
        found = label(0, sum(r["success"] for r in solver))
        return self._summary(candidate, found, "unsolved" if found == "held" else None, policy, solver, budget)

    async def rollouts(
        self, candidate: Candidate, role: Role, count: int, budget: Budget | None = None, *, folder: str = "rollouts"
    ) -> list[dict]:
        """``count`` valid rollouts of ``role`` under the next free numbers in ``<home>/<folder>``, infra failures rerun
        within ``budget`` (3 by default); the valid rows, fewer than ``count`` once the budget is spent."""
        actor = self.actors[role]
        if actor is None:
            raise ValueError(f"no {role} endpoint")
        budget = budget or Budget()
        base = self.home(candidate.id) / folder
        base.mkdir(parents=True, exist_ok=True)

        async def slot() -> dict | None:
            while True:
                row = await self._rollout(candidate, actor, base)
                if row["valid"]:
                    return row
                if not budget.take():
                    return None

        return [r for r in await asyncio.gather(*(slot() for _ in range(count))) if r is not None]

    async def _rollout(self, candidate: Candidate, actor: Actor, base: Path) -> dict:
        prompt = records.prompt_row(candidate.record)
        log = CallLog(self.home(candidate.id) / CALLS)
        async with self.gate:
            dest, started = _claim(base), time.monotonic()
            coordinates = actor.coordinates or agent.Config.from_env().coordinates
            row: dict[str, Any] = dict.fromkeys(ROLLOUT_FIELDS)
            row |= {
                "schema": ROLLOUT_SCHEMA,
                "rollout_id": dest.name,
                "candidate": candidate.id,
                "actor": actor.role,
                "model": actor.model,
                "checkpoint": actor.checkpoint,
                "coordinates": coordinates,
                "record_digest": record_digest(candidate.record),
                "valid": False,
                "success": False,
            }
            try:
                result = await agent.run(
                    actor.base_url,
                    prompt["prompt"],
                    actor.request_kwargs,
                    prompt["metadata"],
                    evidence=dest / "trace",
                    request_timeout_s=actor.timeout_s,
                    on_call=_call_log(log, actor, candidate.id, dest),
                    coordinates=coordinates,
                    chat_retries=transport.STATELESS_RESENDS,
                )
            except InfraAbort as e:
                row["infra_error"] = f"{e.exit_status}: {e}"[:2000]
            else:
                row |= await scored(result)
            finally:
                log.close()
        row["elapsed_s"] = round(time.monotonic() - started, 3)
        try:
            end = Trace.load(dest / "trace").end
            if end is None or end.episode is None:
                raise BundleError("the trace has no end bundle with the episode's facts")
            row |= {"answer": end.episode.answer, "steps": end.episode.steps}
        except (OSError, ValueError) as e:
            # S5 judges the saved end state, so a rollout without one is lost evidence, rerun as infra
            if row["valid"]:
                row |= {"valid": False, "success": False, "infra_error": f"trace: {type(e).__name__}: {e}"[:2000]}
        (dest / "rollout.json").write_text(json.dumps(row, ensure_ascii=False, indent=1, default=str))
        return row

    def _summary(
        self,
        candidate: Candidate,
        found: str,
        reason: str | None,
        policy: list[dict],
        solver: list[dict] | None,
        budget: Budget,
        error: str | None = None,
    ) -> dict:
        def phase(role: Role, rows: list[dict] | None) -> dict | None:
            actor = self.actors[role]
            if rows is None or actor is None:
                return None
            ids = [int(r["rollout_id"]) for r in rows]
            return {
                "checkpoint": actor.checkpoint,
                "model": actor.model,
                "valid": len(rows),
                "successes": sum(r["success"] for r in rows),
                "rollouts": sorted(ids),
            }

        summary = {
            "schema": S4_SCHEMA,
            "candidate": candidate.id,
            "record_digest": record_digest(candidate.record),
            "label": found,
            "reason": reason,
            "error": error,
            "checkpoint": self.actors["policy"].checkpoint,
            "policy": phase("policy", policy),
            "solver": phase("solver", solver),
            "reruns": budget.used,
        }
        (self.home(candidate.id) / "s4.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        return summary


def _call_log(log: CallLog, actor: Actor, candidate_id: str, dest: Path) -> Callable[[agent.ChatCall], None]:
    """Writes each chat request of the rollout at ``dest`` as a ``ModelCall`` (#18), screenshots named by frame file."""
    turns = 0
    stage = f"s4-{actor.role}" if dest.parent.name == "rollouts" else f"s4-{dest.parent.name}-{actor.role}"

    def write(call: agent.ChatCall) -> None:
        nonlocal turns
        turns += 1
        prompt_tokens, completion_tokens = _tokens(call.response)
        context = {
            "candidate": candidate_id,
            "rollout": f"{dest.parent.name}/{dest.name}",
            "checkpoint": actor.checkpoint,
        }
        messages = image_refs(call.messages)
        # each resent attempt is a row of its own, stamped at its end as the turn's row is
        for lost in call.lost:
            log.write(
                ModelCall(
                    stage=stage,
                    model=actor.model,
                    messages=messages,
                    wall_s=lost.wall_s,
                    error=f"ModelCallFailed: chat request: {lost.error}",
                    started_at=lost.ended_at,
                    context={**context, "turn": turns, **lost.context()},
                )
            )
        log.write(
            ModelCall(
                stage=stage,
                model=actor.model,
                messages=messages,
                reply=(call.reply or {}).get("content"),
                response=call.response,
                status=call.status,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                wall_s=call.wall_s,
                error=call.error,
                context={**context, "turn": turns, "retries": list(call.retries), **call.facts},
            )
        )

    return write


def image_refs(messages: list[dict]) -> list[dict]:
    """``messages`` with each screenshot named by the frame file it is: the n-th user turn shows frame n."""
    out, turn = [], -1
    for m in messages:
        turn += m.get("role") == "user"
        if isinstance(m.get("content"), list):
            ref = {"type": "text", "text": f"<image trace/frames/{turn}.png>"}
            m = {**m, "content": [ref if p.get("type") == "image_url" else p for p in m["content"]]}
        out.append(m)
    return out


def _tokens(body: str | None) -> tuple[int, int]:
    """The prompt and completion tokens the server's ``usage`` reported, 0 for any it did not report as a count."""
    try:
        usage = json.loads(body or "{}").get("usage")
    except (ValueError, AttributeError):
        usage = None
    usage = usage if isinstance(usage, dict) else {}
    counts = [usage.get(k) for k in ("prompt_tokens", "completion_tokens")]
    return tuple(c if isinstance(c, int) and not isinstance(c, bool) and c >= 0 else 0 for c in counts)


def runnable(record: RuntimeTaskRecord) -> str | None:
    """Why ``record`` cannot run as training would run it (materialize, its verifier's check), or None."""
    try:
        agent.Config.from_env().verifier(record)
        records.materialize(record)
    except (records.RecordError, OSError, KeyError, ValueError) as e:
        return f"{type(e).__name__}: {e}"[:2000]
    return None


async def scored(result: dict) -> dict:
    """A finished episode's values (A3): the training reward as ``reward_func`` reads it, the state verdict, the
    episode's eligibility, and the verifier's own score (MobileGym's upstream reward, a desktop ``REWARD`` line)."""
    pillar1 = result["pillar1"]
    details = json.loads(pillar1.get("details") or "{}")
    reward = await agent.reward_func(None, SimpleNamespace(metadata=result))
    raw = details.get("reward" if pillar1["family"] == "mobilegym" else "raw_score")
    return {
        "valid": True,
        "exit_status": result["exit_status"],
        "reward": reward,
        "eligible": pillar1["eligible"],
        "state_success": pillar1["state_success"],
        "verifier_score": raw,
        "success": bool(pillar1["eligible"] and reward == 1.0),
        "turns": pillar1["turns"],
        "pillar1": pillar1,
    }


def _claim(base: Path) -> Path:
    """The next free rollout directory under ``base``, numbered in start order."""
    n = len([p for p in base.iterdir() if p.name.isdigit()])
    while True:
        try:
            (dest := base / str(n)).mkdir()
            return dest
        except FileExistsError:
            n += 1


def load_rollouts(home: Path, folder: str = "rollouts") -> list[dict]:
    """A candidate's saved ``rollout.json`` rows in rollout order."""
    rows = [json.loads(p.read_text()) for p in (Path(home) / folder).glob("*/rollout.json")]
    return sorted(rows, key=lambda r: int(r["rollout_id"]))


def actor_args(parser: argparse.ArgumentParser, role: Role, required: bool = True) -> None:
    parser.add_argument(f"--{role}-url", required=required, help=f"the {role}'s OpenAI-compatible endpoint")
    parser.add_argument(f"--{role}-checkpoint", required=required, help="recorded with each rollout and label")
    parser.add_argument(f"--{role}-request", default="{}", help="JSON merged into each chat request (model, sampling)")
    parser.add_argument(f"--{role}-timeout", type=float, default=REQUEST_TIMEOUT_S, help="seconds per chat request")
    parser.add_argument(
        f"--{role}-coordinates",
        choices=agent.COORDINATES,
        help="the space of its points (default PILLAR1_COORDINATES)",
    )


def actor_from(args: argparse.Namespace, role: Role) -> Actor | None:
    given = vars(args)
    if given[f"{role}_url"] is None:
        return None
    request = json.loads(given[f"{role}_request"])
    return Actor(
        role,
        given[f"{role}_url"],
        given[f"{role}_checkpoint"],
        request,
        timeout_s=given[f"{role}_timeout"],
        coordinates=given[f"{role}_coordinates"],
    )


async def _run(args: argparse.Namespace) -> list[dict]:
    tries = Tries(args.out, actor_from(args, "policy"), actor_from(args, "solver"), concurrency=args.concurrency)
    candidates = [Candidate.load(tries.home(c)) for c in args.candidate]
    return list(await asyncio.gather(*(tries.run(c) for c in candidates)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="S4 on candidates whose candidate.json is already under <out>/candidates/<id>/")
    run.add_argument("out", type=Path)
    run.add_argument("candidate", nargs="+")
    actor_args(run, "policy")
    actor_args(run, "solver")
    run.add_argument("--concurrency", type=int, default=4, help="episodes at once")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    for summary in asyncio.run(_run(args)):
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
