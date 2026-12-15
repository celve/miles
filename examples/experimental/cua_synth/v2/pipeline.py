"""The end-to-end synthesis driver (design §2, §6, §7): planner → explore → author → S3.4 → static rules (``funnel``),
then dedup → S4 → S5 → label → emit, for MobileGym or the desktop (``--inventory inventory/desktop.json
--allow-provisional``, as ``explore`` runs it), resumable from disk.

| stage | lost when | reason |
| --- | --- | --- |
| ``explore`` … ``static`` | as ``funnel`` says | as ``funnel`` says |
| ``dedup`` | its instance key is held by a pending or accepted candidate, or its signature is at its cap | ``dedup:duplicate``, ``dedup:instance_cap`` |
| ``s4`` | S4 holds it for infra or a record that cannot run | ``s4:infra``, ``s4:record_error`` |
| ``s5`` | S5 holds or drops it, or a judge or repair reply holds no JSON reply | ``s5:held``, ``s5:dropped``, ``s5:judge_unparsed`` |
| ``emit`` | the check at emit finds an accepted duplicate | ``emit:duplicate``, ``emit:instance_cap`` |

What S5 admits is accepted in the planner with its canonical signature (``dedup``) and its label: a ``trainable``
task is emitted to ``<out>/emit/train.jsonl``, a ``reserve`` one to ``<out>/emit/reserve.jsonl`` (which training import
refuses), each with its S6 manifest; an ``easy`` one is logged, not emitted. Everything else is failed in the
planner with its reason. A spec whose change shows another operation than its cell's (``dedup.operation_of``) adds that cell to the inventory.

Per try: ``tries/<slug>/`` (the explorer's and author's artifacts, ``funnel.json``), ``candidates/<id>/`` from dedup
on (S4's and S5's, ``calls.s5.jsonl`` for the judge and repair, ``result.json``), and the synthesis log
``log/<id>.jsonl``, rewritten from those whenever the try closes. ``summary.json`` is the run summary.

**Resume.** Everything lives on disk; running the same command on the same ``<out>`` first finishes every try the
planner still holds pending, from its furthest saved stage: a written ``result.json`` is booked; a saved candidate
(``pipeline.json``) reruns S4 if ``s4.json`` is missing or torn, numbering its rollouts after the interrupted run's
(a rollout directory, once claimed, keeps its number), and then S5 from the saved rollouts, reusing saved confirming or
solver rollouts only when they ran the final verifier S5 reaches again; a kept explorer trace is authored again;
anything earlier is moved aside and the same try (its seed fixed) is explored again. S5's state is in memory only, so a
crash inside S5 costs its judge and repair calls once more. Closed tries get their bookkeeping back too (``reconcile``).

    python -m examples.experimental.cua_synth.v2.pipeline run <out> --base-url URL --policy-url URL \\
        --policy-checkpoint ID --solver-url URL --solver-checkpoint ID --judge-url URL --judge-family F \\
        --author-family F [--judge-frozen frozen.json] [--candidates 50] [--concurrency 4] [--gpus MODEL=N ...]
    python -m examples.experimental.cua_synth.v2.pipeline report <out>

Every ``--*-url`` is a server root serving ``/v1/chat/completions``. Needs what ``funnel`` and ``tries`` need.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.cua_synth.calls import CallLog, ModelCall, read_calls
from examples.experimental.cua_synth.generator import ChatClient, Completion, CostLedger, Generator
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2 import admit, calibrate, dedup, explore, funnel
from examples.experimental.cua_synth.v2.bundle import Trace, write_atomic
from examples.experimental.cua_synth.v2.diff import Masks
from examples.experimental.cua_synth.v2.export_manifest import manifest_path, record_digest, write_manifest
from examples.experimental.cua_synth.v2.inventory import Cell
from examples.experimental.cua_synth.v2.judge import Judge, prompt_digest
from examples.experimental.cua_synth.v2.planner import Planner, PlannerState
from examples.experimental.cua_synth.v2.repair import Repairer
from examples.experimental.cua_synth.v2.spec import Spec, compile_spec
from examples.experimental.cua_synth.v2.tries import (
    SOLVER_TRIES,
    Candidate,
    Tries,
    actor_args,
    actor_from,
    label,
    load_rollouts,
)
from examples.experimental.pillar1 import transport

SCHEMA = "cua_synth.v2.pipeline/1"
RESULT_SCHEMA = "cua_synth.v2.result/1"
LOG_SCHEMA = "cua_synth.v2.log/1"
STAGES = (*funnel.STAGES, "dedup", "s4", "s5", "emit")
EMITTED = "emitted"
FILES = {"trainable": "train.jsonl", "reserve": "reserve.jsonl"}  # easy is logged, not emitted
S5_CALLS = "calls.s5.jsonl"
S4_ATTEMPTS = "s4_attempts.json"  # {before, rollouts}: the rollout dirs before S4's last run and after it
HELD_OUT = "held_out"


class Pipeline(funnel.Funnel):
    """The funnel's four stages, then dedup, S4, S5 and emit for each candidate that passes them."""

    def __init__(
        self,
        explorer: explore.Explorer,
        generator: Generator,
        tries: Tries,
        judge: ChatClient,
        *,
        judge_family: str,
        author_family: str,
        judge_prompt: str = "v1",
        frame_set: str = "key",
        rounds: int = admit.REPAIR_ROUNDS,
        ledger: CostLedger | None = None,
        mobilegym_root: str | None = None,
    ):
        super().__init__(explorer, generator, mobilegym_root=mobilegym_root)
        self.tries, self.judge = tries, judge
        self.judge_family, self.author_family, self.rounds = judge_family, author_family, rounds
        self.judge_prompt, self.frame_set = judge_prompt, frame_set
        self.ledger = ledger or CostLedger()
        self.out = explorer.out
        self.index = dedup.Index(_held(self.out, self.explorer.cell, self.planner))

    @property
    def planner(self):
        return self.explorer.planner

    def candidate_home(self, slug: str) -> Path:
        return self.tries.home(candidate_id(slug))

    # ---- after the static rules -------------------------------------------------------------------------------

    async def through(self, row: dict) -> dict:
        try:
            return await super().through(row)
        finally:
            write_log(self.out, explore._slug(row["try_id"]))

    async def passed(
        self, home: Path, out: dict, row: dict, *, spec, record: dict, trace: Trace, masks: Masks
    ) -> dict:
        slug, cid = home.name, candidate_id(home.name)
        cell = self.explorer.cell(row["cell_id"])
        split = self.planner.state.splits[cell.family]
        cand = Candidate.from_authored(
            cid, spec, compile_spec(spec, trace.start, trace.last, trace.steps), home / "trace", split=split
        )
        k = dedup.key(spec, cell, cand.record.reset, trace.start, trace.last)
        self.discover(row["try_id"], cell, k.operation)
        # the candidate S4 runs is kept here, written whole, since S4 rewrites its own candidate.json in place
        state = {"schema": SCHEMA, "try_id": row["try_id"], "cell_id": row["cell_id"], "row": out, "key": _key(k),
                 "candidate": cand.model_dump(mode="json", by_alias=True)}  # fmt: skip
        if verdict := self.index.check(cid, k):
            (home / "dedup.json").write_text(json.dumps({**state, "verdict": verdict}, ensure_ascii=False, indent=1))
            return self._lose(home, out, "dedup", f"dedup:{verdict}", _holders(self.index, cid, k))
        self.index.claim(cid, k)
        _write_json(self.candidate_home(slug) / "pipeline.json", state)
        return await self.finish(slug)

    async def finish(self, slug: str) -> dict:
        """S4, S5 and emit for the candidate saved under ``slug``, from what its directory already holds."""
        chome = self.candidate_home(slug)
        cand = Candidate.model_validate(json.loads((chome / "pipeline.json").read_text())["candidate"])
        s4 = _read(chome / "s4.json")
        attempts = _read(chome / S4_ATTEMPTS) or {}
        if s4 is None or s4.get("record_digest") != _digest(cand):
            # an interrupted run's rollouts stay where they are under their own numbers; S4 numbers its new ones after
            _aside(chome / "s4.json")
            attempts = {"before": _numbered(chome / "rollouts")}
            _write_json(chome / S4_ATTEMPTS, attempts)
            s4 = await self.tries.run(cand)
        if "rollouts" not in attempts:  # S5's extra episodes start only once this is written
            _write_json(
                chome / S4_ATTEMPTS, {"before": attempts.get("before", []), "rollouts": _numbered(chome / "rollouts")}
            )
        # an unsolved S4 still goes to S5, whose judge and incidental step may turn a scored-0 episode into a success
        if s4["label"] == "held" and s4["reason"] != "unsolved":
            return self.close(slug, "s4", f"s4:{s4['reason']}", s4.get("error"))
        outcome = await self.s5(slug, cand)
        if outcome.status != "admitted":
            return self.close(slug, "s5", f"s5:{outcome.cause or outcome.status}", outcome.reason)
        return self.emit(slug, cand, outcome)

    async def s5(self, slug: str, cand: Candidate) -> admit.Outcome:
        chome, explorer_dir = self.candidate_home(slug), Path(cand.explorer)
        _set_aside_torn(chome / "rollouts")
        ran, s4_dirs = s4_rollouts(chome), set(json.loads((chome / S4_ATTEMPTS).read_text())["rollouts"])
        spec, masks = Spec.model_validate(cand.spec), self.masks_of(cand)
        generator = Generator(self.judge, self.ledger, CallLog(chome / S5_CALLS), resends=transport.STATELESS_RESENDS)
        try:
            s5 = admit.S5(
                spec, explorer_dir, [r for r in admit.load_rollouts(chome / "rollouts") if r.rollout_id in ran],
                Judge(generator, family=self.judge_family, author_family=self.author_family, prompt=self.judge_prompt,
                      frame_set=self.frame_set),
                Repairer(generator, family=self.judge_family), masks,
                label=label, rounds=self.rounds, mobilegym_root=self.mobilegym_root, candidate=cand.id, out=chome,
            )  # fmt: skip
            outcome = await s5.run()
            _save_held_out(chome, s5)
            if outcome.status != "pending":
                return outcome
            trace = Trace.load(explorer_dir)
            final = Candidate.from_authored(
                cand.id, outcome.spec, compile_spec(outcome.spec, trace.start, trace.last, trace.steps), explorer_dir,
                split=cand.record.split,
            )  # fmt: skip
            final.save(chome / "final")
            want = admit.verifier_of(s5.record)
            confirm = await self._extra(final, "policy", 1, want, s4_dirs) if "confirm" in outcome.needs else []
            solver = (
                await self._extra(final, "solver", SOLVER_TRIES, want, s4_dirs) if "solver" in outcome.needs else []
            )
            outcome = await s5.resume(confirm=confirm, solver=solver)
            if outcome.status == "pending":
                return admit.Outcome("held", f"still pending after the extra rollouts: {list(outcome.needs)}")
            return outcome
        finally:
            generator.log.close()

    async def _extra(
        self, final: Candidate, role: str, count: int, verifier: dict, ran: set[str]
    ) -> list[admit.Rollout]:
        """``count`` valid rollouts of ``role`` on the final record, numbered after every S4 attempt in ``rollouts/``
        (``ran``): those an interrupted run saved on the same ``verifier`` first, then new ones."""
        path = self.candidate_home(final.id) / "rollouts"

        def saved() -> list[admit.Rollout]:
            return [r for r in admit.load_rollouts(path) if r.rollout_id not in ran and r.actor == role
                    and admit.verifier_of(r.trace.record) == verifier]  # fmt: skip

        if missing := count - len(saved()):
            await self.tries.rollouts(final, role, missing)
        return saved()[:count]

    def emit(self, slug: str, cand: Candidate, outcome: admit.Outcome) -> dict:
        state = json.loads((self.candidate_home(slug) / "pipeline.json").read_text())
        cell = self.explorer.cell(state["cell_id"])
        trace = Trace.load(Path(cand.explorer))
        k = dedup.key(outcome.spec, cell, cand.record.reset, trace.start, trace.last)
        if k.instance != state["key"]["instance"]:  # S5 changes no frozen entry; a final key that differs is a bug
            return self.close(
                slug, "emit", "emit:key_changed", {"claimed": state["key"]["instance"], "final": k.instance}
            )
        if verdict := self.index.check(candidate_id(slug), k, accepted_only=True):
            return self.close(slug, "emit", f"emit:{verdict}", _holders(self.index, candidate_id(slug), k))
        final = Candidate.from_authored(
            cand.id, outcome.spec, compile_spec(outcome.spec, trace.start, trace.last, trace.steps), Path(cand.explorer),
            split=cand.record.split,
        ).record  # fmt: skip
        sig, inst = k.short
        record = final.model_copy(update={"id": f"cua_synth:{cell.family}-{sig}-{inst}"})
        s4 = _read(self.candidate_home(slug) / "s4.json") or {}
        result = {
            "schema": RESULT_SCHEMA, "candidate": candidate_id(slug), "try_id": state["try_id"], "status": EMITTED,
            "stage": EMITTED, "reason": None, "label": outcome.label, "checkpoint": s4.get("checkpoint"),
            "successes": outcome.successes, "signature": k.signature, "instance": k.instance,
            "emitted": FILES.get(outcome.label), "record": record.model_dump(mode="json"),
        }  # fmt: skip
        _write_json(self.candidate_home(slug) / "result.json", result)
        return self.book(slug)

    def close(self, slug: str, stage: str, reason: str, detail: Any) -> dict:
        state = json.loads((self.candidate_home(slug) / "pipeline.json").read_text())
        result = {"schema": RESULT_SCHEMA, "candidate": candidate_id(slug), "try_id": state["try_id"], "status": "failed",
                  "stage": stage, "reason": reason, "detail": detail}  # fmt: skip
        _write_json(self.candidate_home(slug) / "result.json", result)
        return self.book(slug)

    def book(self, slug: str) -> dict:
        """Book a written ``result.json``: the dedup index, the emitted files, the planner and the funnel row."""
        chome = self.candidate_home(slug)
        state, result = json.loads((chome / "pipeline.json").read_text()), json.loads(
            (chome / "result.json").read_text()
        )
        home, out = self.explorer.out / "tries" / slug, state["row"]
        t = self._try(state["try_id"])
        if result["status"] != EMITTED:
            self.index.release(candidate_id(slug))
            if t.status == "pending":
                self.planner.fail(t.id, result["reason"])
            return self._write(home, {**out, "stage": result["stage"], "reason": result["reason"],
                                      "detail": result.get("detail"), "candidate": candidate_id(slug)})  # fmt: skip
        self.index.accept(candidate_id(slug))
        rebuild(self.out)
        if t.status == "pending":
            self.planner.accept(t.id, state["key"]["signature"], result["record"]["instruction"], result["label"])
        elif t.status == "accepted":  # a run from before the planner kept labels gets them on resume
            self.planner.relabel(t.id, result["label"])
        return self._write(home, {**out, "stage": EMITTED, "reason": None, "detail": None, "candidate": candidate_id(slug),
                                  "label": result["label"], "id": result["record"]["id"]})  # fmt: skip

    def discover(self, try_id: str, cell, operation: str) -> None:
        """A classified operation the try reached outside its cell joins the inventory once the try passes the
        static rules, whatever happens to it later."""
        if operation in (dedup.UNCLASSIFIED, cell.operation):
            return
        self.planner.add_operation(
            try_id=try_id, substrate=cell.substrate, family=cell.family, app=cell.app, app_name=cell.app_name,
            operation=operation, kind=cell.kind,
        )  # fmt: skip

    def masks_of(self, cand: Candidate) -> Masks:
        return self.masks(Spec.model_validate(cand.spec).app, Trace.load(Path(cand.explorer)).family)

    def _try(self, try_id: str):
        return next(t for t in self.planner.state.tries if t.id == try_id)

    # ---- resume -----------------------------------------------------------------------------------------------

    def reconcile(self) -> None:
        """Finish the bookkeeping a kill cut short: a call log's half-written last line is cut off, a half-written mask
        cache file is set aside (S1 relearns that app's masks); on tries the planner already closed, a written result is booked again, a loss whose funnel row is missing or half-written
        gets it back from the planner's reason, and every log and the emitted files are rewritten."""
        for path in [*_call_logs(self.out), *self.out.glob("tries/*/calls.jsonl")]:
            _mend_tail(path)
        for path in (self.explorer.out / "masks").glob("*.json"):  # S1 writes these in place
            if _read(path) is None:
                path.rename(path.with_name(path.name + ".torn"))
        for t in list(self.planner.state.tries):
            if t.status == "pending":
                continue
            slug = explore._slug(t.id)
            if (self.candidate_home(slug) / "result.json").exists():
                self.book(slug)
            elif _read(self.explorer.out / "tries" / slug / "funnel.json") is None:
                self._recover_row(t, slug)
            write_log(self.out, slug)
        rebuild(self.out)

    def _recover_row(self, t, slug: str) -> None:
        home = self.explorer.out / "tries" / slug
        explored = _read(home / "explore.json")
        row = {"schema": funnel.SCHEMA, "try_id": t.id, "cell_id": t.cell_id, "stage": stage_of(t.reason),
               "reason": t.reason, "detail": "recovered from the planner: the run stopped before this row was written",
               "not_run": None if explored is None else "exit_status" not in explored,
               "explore_calls": (explored or {}).get("calls"), "sandbox_s": (explored or {}).get("sandbox_s")}  # fmt: skip
        self._write(home, row)

    def unfinished(self) -> list[str]:
        return [t.id for t in self.planner.state.tries if t.status == "pending"]

    async def resume(self, try_id: str) -> dict:
        """Finish a try the planner still holds pending, from its furthest saved stage."""
        slug = explore._slug(try_id)
        home, chome = self.explorer.out / "tries" / slug, self.candidate_home(slug)
        try:
            if (chome / "result.json").exists():
                return self.book(slug)
            if _read(chome / "pipeline.json") is not None:
                return await self.finish(slug)
            row = _read(home / "explore.json")
            if row is not None and row.get("drop") is None and (home / "trace" / "trace.json").exists():
                return await super().through(row)
            _aside(home)
            _aside(chome)
            t = self._try(try_id)
            return await super().through(await self.explorer.explore(t, self.planner.brief(try_id)))
        finally:
            write_log(self.out, slug)


# ---- the run ----------------------------------------------------------------------------------------------------


async def run(pipeline: Pipeline, candidates: int, concurrency: int) -> list[dict]:
    """Every try left pending by an earlier run, then up to ``candidates`` new ones, ``concurrency`` at once."""
    pipeline.reconcile()
    left = pipeline.unfinished()
    rows: list[dict] = []
    started = 0

    async def worker():
        nonlocal started
        while left or started < candidates:
            if left:
                row = await pipeline.resume(left.pop(0))
            else:
                started += 1
                row = await pipeline.candidate()
                if row is None:
                    return
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("try_id", "stage", "reason", "label")}, ensure_ascii=False),
                  flush=True)  # fmt: skip

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return rows


def rebuild(out: Path) -> dict[str, int]:
    """The emitted files from every candidate's ``result.json``, each beside its manifest, replaced whole."""
    by_label: dict[str, list[RuntimeTaskRecord]] = {kind: [] for kind in FILES}
    for path in sorted((Path(out) / "candidates").glob("*/result.json")):
        result = json.loads(path.read_text())
        if result["status"] == EMITTED and result["label"] in FILES:
            by_label[result["label"]].append(RuntimeTaskRecord.model_validate(result["record"]))
    emit = Path(out) / "emit"
    emit.mkdir(parents=True, exist_ok=True)
    for kind, rows in by_label.items():
        jsonl = emit / FILES[kind]
        tmp = emit / f".{FILES[kind]}.tmp"
        tmp.write_text("".join(r.model_dump_json() + "\n" for r in rows))
        manifest = write_manifest(tmp, [(r, kind) for r in rows])
        os.replace(tmp, jsonl)
        os.replace(manifest, manifest_path(jsonl))
    return {kind: len(rows) for kind, rows in by_label.items()}


# ---- the synthesis log --------------------------------------------------------------------------------------------


def write_log(out: Path, slug: str) -> Path:
    """``log/<slug>.jsonl``: one event per stage the try reached, from what its directories hold."""
    out = Path(out)
    home, chome = out / "tries" / slug, out / "candidates" / candidate_id(slug)
    explored = _read(home / "explore.json") or {}
    events: list[dict] = []
    planner = _read(out / "planner.json") or {}
    t = next((x for x in planner.get("tries", []) if explore._slug(x["id"]) == slug), None)
    try_id = t and t["id"]
    if t is not None:
        events.append({"event": "try", "try_id": t["id"], "cell_id": t["cell_id"], "attempt": t["attempt"],
                       "seed": t["seed"], "inventory_version": t["inventory_version"], "status": t["status"],
                       "reason": t.get("reason"), "signature": t.get("signature")})  # fmt: skip
    if explored:
        event = {"event": "explore", "artifacts": _rel(home, out), "explore": explored}
        if (home / "trace" / "trace.json").exists():
            trace = Trace.load(home / "trace")
            event |= {"template": trace.template, "reset": trace.record.get("patches"), "apps": trace.record.get("apps"),
                      "reset_fingerprint": dedup._digest(trace.start.sources), "trace": _rel(home / "trace", out)}  # fmt: skip
        events.append(event)
    calls = _calls_of(out, try_id) if try_id else []
    if calls:
        _write_calls(home / "calls.jsonl", calls)
    for name, event in (("spec.json", "author"), ("gate.json", "gate"), ("dedup.json", "dedup")):
        if (body := _read(home / name)) is not None:
            events.append({"event": event, **({"spec": body} if event == "author" else body)})
    if (state := _read(chome / "pipeline.json")) is not None:
        events.append({"event": "dedup", "verdict": None, "key": state["key"], "candidate": _rel(chome, out)})
    _set_aside_torn(chome / "rollouts")
    rows = _rollouts(chome / "rollouts")
    attempts = _read(chome / S4_ATTEMPTS) or {}
    s4_dirs, before = set(attempts.get("rollouts", [])), set(attempts.get("before", []))
    open_ = _incomplete(chome / "rollouts")
    if (s4 := _read(chome / "s4.json")) is not None:
        events.append({"event": "s4", **s4, "attempts": [r for r in rows if r["rollout_id"] in s4_dirs - before],
                       "interrupted": [r for r in rows if r["rollout_id"] in before],
                       "incomplete": {"attempts": [n for n in open_ if n in s4_dirs - before],
                                      "interrupted": [n for n in open_ if n in before]}})  # fmt: skip
    if (s5 := _read(chome / "s5.json")) is not None:
        extra = [r for r in rows if s4_dirs and r["rollout_id"] not in s4_dirs]
        s5 = {**s5, "incomplete_extra": [n for n in open_ if s4_dirs and n not in s4_dirs]}
        events.append({"event": "s5", **s5, "extra": extra, "held_out": _read(chome / HELD_OUT / "held_out.json")})
    if (result := _read(chome / "result.json")) is not None:
        events.append({"event": "result", **result})
    elif (row := _read(home / "funnel.json")) is not None:
        events.append({"event": "result", "status": "failed", **row})
    events.append({"event": "cost", **_cost(out, slug, explored)})
    path = out / "log" / f"{candidate_id(slug)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps({"schema": LOG_SCHEMA, **e}, ensure_ascii=False, default=str) + "\n" for e in events)
    )
    return path


def _calls_of(out: Path, try_id: str) -> list[ModelCall]:
    shared = out / "calls.jsonl"
    return [c for c in read_calls(shared) if c.context.get("try_id") == try_id] if shared.exists() else []


def _write_calls(path: Path, calls: list[ModelCall]) -> None:
    path.write_text("".join(json.dumps(c.model_dump(), ensure_ascii=False) + "\n" for c in calls))


def _candidate_calls(out: Path, slug: str) -> list[ModelCall]:
    """Every call made for the try: explorer and author (copied beside its trace), S4's and S5's."""
    chome = out / "candidates" / candidate_id(slug)
    paths = [out / "tries" / slug / "calls.jsonl", chome / "calls.jsonl", chome / S5_CALLS]
    return [c for p in paths if p.exists() for c in read_calls(p)]


def _cost(out: Path, slug: str, explored: dict) -> dict:
    calls = _candidate_calls(out, slug)
    gpus = (_read(out / "pipeline.json") or {}).get("gpus", {})
    ledger = replay(calls, gpus, key=lambda c: c.stage)
    chome = out / "candidates" / candidate_id(slug)
    rollouts = _rollouts(chome / "rollouts")
    return {
        "calls": dict(Counter(c.stage for c in calls)),
        "sandbox_s": round((explored.get("sandbox_s") or 0.0) + sum(r.get("elapsed_s") or 0.0 for r in rollouts), 1),
        # this try's calls alone; the run summary shares each moment among the run's calls in flight
        "gpu_hours": round(ledger.total_gpu_hours, 6) if gpus else None,
        "ledger": ledger.to_dict(),
    }


def _logged_after_reply(call: ModelCall) -> bool:
    """The explorer and S4 log a call once its reply is in, so its `started_at` is its end; `Generator` stamps the start."""
    return call.stage == "explore" or (call.stage or "").startswith("s4-")


def replay(calls: list[ModelCall], gpus: dict[str, float], key) -> CostLedger:
    """A ledger of logged calls on their own clock: engine-busy GPU-hours of each model with a GPU count."""
    ledger = CostLedger(gpus=gpus)
    for c in calls:
        start = datetime.fromisoformat(c.started_at).timestamp()
        if _logged_after_reply(c):
            start -= c.wall_s
        if c.error is None or c.reply is not None:
            done = Completion(text=c.reply or "", prompt_tokens=c.prompt_tokens, completion_tokens=c.completion_tokens)
            ledger.add(c.model, done, c.wall_s, key=f"{c.model} {key(c)}", start=start)
        else:
            # a row that says whether it reached the engine is taken at its word; an older row knows only its status
            reached = c.context["reached"] if "reached" in c.context else c.status is not None
            ledger.add_failed(c.model, c.wall_s, reached=reached, key=f"{c.model} {key(c)}", start=start,
                              prompt_tokens=c.prompt_tokens, completion_tokens=c.completion_tokens)  # fmt: skip
    return ledger


def _rollouts(folder: Path) -> list[dict]:
    return load_rollouts(folder.parent, folder.name) if folder.is_dir() else []


# ---- the run summary ----------------------------------------------------------------------------------------------


def report(out: Path) -> dict:
    """Funnel counts by stage and reason, ``not_run`` apart; labels; calls per role, sandbox-seconds and GPU-hours,
    in all and per admitted and per trainable task; the planner's coverage."""
    out = Path(out)
    rows = [r for p in sorted((out / "tries").glob("*/funnel.json")) if (r := _read(p)) is not None]
    results = [json.loads(p.read_text()) for p in sorted((out / "candidates").glob("*/result.json"))]
    stages, remaining = {}, len(rows)
    for stage in STAGES:
        lost = [r for r in rows if r["stage"] == stage]
        reasons = Counter(r["reason"] for r in lost if not r.get("not_run"))
        stages[stage] = {"in": remaining, "lost": len(lost), "reasons": dict(reasons.most_common())}
        if stage == "explore":
            stages[stage]["not_run"] = dict(Counter(r["reason"] for r in lost if r.get("not_run")).most_common())
        remaining -= len(lost)
    emitted = [r for r in results if r["status"] == EMITTED]
    labels = Counter(r["label"] for r in emitted)
    admitted, trainable = len(emitted), labels.get("trainable", 0)
    gpus = (_read(out / "pipeline.json") or {}).get("gpus", {})
    calls = [c for p in _call_logs(out) for c in read_calls(p)]
    ledger = replay(calls, gpus, key=lambda c: c.stage)
    by_role = dict(Counter(c.stage for c in calls))
    sandbox = sum(r.get("sandbox_s") or 0.0 for r in rows) + sum(
        r.get("elapsed_s") or 0.0 for p in out.glob("candidates/*/*/*/rollout.json") for r in [_read(p) or {}]
    )
    mask_s = sum((_read(out / "masks" / "setup_s.json") or {}).values())
    gpu_hours = round(ledger.total_gpu_hours, 6) if gpus else None

    def per(n: int) -> dict | None:
        if not n:
            return None
        return {"calls": {k: round(v / n, 2) for k, v in by_role.items()},
                "sandbox_s": round((sandbox + mask_s) / n, 1),
                "gpu_hours": None if gpu_hours is None else round(gpu_hours / n, 6)}  # fmt: skip

    planner = _read(out / "planner.json")
    return {
        "candidates": len(rows),
        "not_run": sum(bool(r.get("not_run")) for r in rows),
        "stages": stages,
        "admitted": admitted,
        "labels": {"trainable": trainable, "reserve": labels.get("reserve", 0), "easy": labels.get("easy", 0)},
        "emitted": {kind: sum(r["label"] == kind for r in emitted) for kind in FILES},
        "cost": {"calls": by_role, "sandbox_s": round(sandbox, 1), "mask_setup_s": round(mask_s, 1),
                 "gpu_hours": gpu_hours, "gpus": gpus, "ledger": ledger.to_dict()},  # fmt: skip
        "per_admitted": per(admitted),
        "per_trainable": per(trainable),
        "planner": None if planner is None else _planner_report(out),
    }


def _call_logs(out: Path) -> list[Path]:
    """Every log a call was first written to: the explorer's and author's, and each candidate's S4 and S5 logs (the
    copies beside each try are left out)."""
    return [p for p in [out / "calls.jsonl", *sorted(out.glob("candidates/*/calls*.jsonl"))] if p.exists()]


def _planner_report(out: Path) -> dict:
    state = PlannerState.model_validate_json((out / "planner.json").read_text())
    body = Planner(out / "planner.json", state, explore.launchable).report()
    return {k: v for k, v in body.items() if k != "cells"}


# ---- helpers ------------------------------------------------------------------------------------------------------


def s4_rollouts(chome: Path) -> set[str]:
    """The rollouts S4 counted, as ``s4.json`` lists them; later ones in ``rollouts/`` are S5's extra episodes."""
    s4 = _read(chome / "s4.json") or {}
    return {str(n) for phase in ("policy", "solver") for n in (s4.get(phase) or {}).get("rollouts", [])}


def stage_of(reason: str | None) -> str:
    """The stage a planner failure reason names (``funnel`` and this driver prefix theirs; the explorer's are bare)."""
    prefixes = {"author:": "author", "gate:": "gate", "rule:": "static", "dedup:": "dedup", "s4:": "s4",
                "s5:": "s5", "emit:": "emit"}  # fmt: skip
    return next((stage for p, stage in prefixes.items() if (reason or "").startswith(p)), "explore")


def _numbered(folder: Path) -> list[str]:
    return sorted((p.name for p in folder.iterdir() if p.name.isdigit()), key=int) if folder.is_dir() else []


def _mend_tail(path: Path) -> None:
    """Cut a JSONL file's half-written last line (a kill mid-append) into ``<file>.torn``, so appends start clean; the
    file is only ever appended to or truncated in place, so a kill here loses no whole line."""
    data = path.read_bytes() if path.exists() else b""
    if not data or data.endswith(b"\n"):
        return
    head, _, last = data.rpartition(b"\n")
    try:
        json.loads(last)
    except ValueError:
        with path.with_name(path.name + ".torn").open("ab") as torn:
            torn.write(last + b"\n")
        os.truncate(path, len(head) + 1 if head else 0)
    else:
        with path.open("ab") as log:
            log.write(b"\n")


def _set_aside_torn(folder: Path) -> None:
    """Rename a ``rollout.json`` a kill left half-written to ``rollout.json.torn``: its directory keeps its number, so
    the call records naming it still name that attempt, and loaders skip it as an incomplete one."""
    for name in _numbered(folder):
        row = folder / name / "rollout.json"
        if row.exists() and _read(row) is None:
            row.rename(row.with_name("rollout.json.torn"))


def _incomplete(folder: Path) -> list[str]:
    """Rollouts claimed but never finished: killed mid-episode, or torn."""
    return [n for n in _numbered(folder) if not (folder / n / "rollout.json").exists()]


def _save_held_out(chome: Path, s5: admit.S5) -> None:
    """The held-out states this S5 pass built in memory, none when it stopped first (the positive is a saved rollout;
    the negative a mutated end)."""
    out = chome / HELD_OUT
    states = []
    for state in s5.held:
        entry = {"id": state.id, "kind": state.kind, "targets": list(state.targets)}
        if state.rollout is None:
            out.mkdir(parents=True, exist_ok=True)
            state.start.save(out / f"{state.kind}.start.json.gz")
            state.end.save(out / f"{state.kind}.end.json.gz")
            entry |= {"start": f"{HELD_OUT}/{state.kind}.start.json.gz", "end": f"{HELD_OUT}/{state.kind}.end.json.gz"}
        else:
            entry["rollout"] = state.rollout.rollout_id
        states.append(entry)
    _write_json(out / "held_out.json", {"held_out": s5.log.get("held_out"), "states": states})


def candidate_id(slug: str) -> str:
    """A try's slug as S4 names a candidate (``tries.Candidate.id``)."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", slug)


def _held(out: Path, cell_of: Callable[[str], Cell], planner: Planner) -> list[dedup.Held]:
    """The dedup index as the candidates' directories leave it: claimed and not failed, or emitted. A key an earlier
    ``dedup.KEY_VERSION`` saved is re-keyed from the candidate's spec and trace; an accepted try's planner signature
    is always the current key's."""
    held = []
    for path in sorted((Path(out) / "candidates").glob("*/pipeline.json")):
        state, result = json.loads(path.read_text()), _read(path.parent / "result.json")
        if result is not None and result["status"] != EMITTED:
            continue
        if state["key"].get("version") != dedup.KEY_VERSION:
            state = _rekey(path, state, cell_of(state["cell_id"]))
        if result is not None:  # every open, so a migration stopped before this line is finished here
            planner.resign(state["try_id"], state["key"]["signature"])
        status = "accepted" if result is not None else "pending"
        held.append(dedup.Held(path.parent.name, state["key"]["signature"], state["key"]["instance"], status))
    return held


def _rekey(path: Path, state: dict, cell: Cell) -> dict:
    """An emitted record keeps the id its old key gave it; only the claim moves to the current key."""
    cand = Candidate.model_validate(state["candidate"])
    trace = Trace.load(Path(cand.explorer))
    k = dedup.key(Spec.model_validate(cand.spec), cell, cand.record.reset, trace.start, trace.last)
    state = {**state, "key": _key(k), "key_was": state["key"]}
    _write_json(path, state)
    return state


def _key(k: dedup.Key) -> dict:
    return {
        "version": dedup.KEY_VERSION,
        "signature": k.signature,
        "instance": k.instance,
        "operation": k.operation,
        "body": k.body,
    }


def _holders(index: dedup.Index, cid: str, k: dedup.Key) -> list[str]:
    return sorted(c for c, h in index.held.items() if c != cid and k.signature == h.signature)


def _digest(cand: Candidate) -> str:
    return record_digest(cand.record)


def _aside(path: Path) -> None:
    """Keep an interrupted stage's files for the log, out of the way of its rerun."""
    if not path.exists():
        return
    n = 0
    while (dest := path.with_name(f"{path.name}.aside-{n}")).exists():
        n += 1
    shutil.move(str(path), dest)


def _read(path: Path) -> dict | None:
    """The JSON at ``path``; None when it is missing or a kill left it half-written."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):  # a JSON or UTF-8 decoding error alike
        return None


def _write_json(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(body, ensure_ascii=False, indent=1, default=str).encode())


def _rel(path: Path, out: Path) -> str:
    return str(Path(path).relative_to(out))


# ---- CLI ----------------------------------------------------------------------------------------------------------


def _gpus(pairs: list[str]) -> dict[str, float]:
    out = {}
    for pair in pairs:
        model, _, n = pair.rpartition("=")
        if not model:
            raise ValueError(f"--gpus takes MODEL=N, not {pair!r}")
        out[model] = float(n)
    return out


JUDGE_IDENTITY = ("prompt", "frame_set", "model", "max_tokens", "temperature", "digest")


def resumed_judge(out: Path, setup: dict) -> str | None:
    """Why ``out`` cannot be resumed under ``setup``: its recorded judge differs, so its admissions would be read as
    this judge's. None for a new run, or one recorded before the judge was."""
    path = Path(out) / "pipeline.json"
    before = json.loads(path.read_text()).get("judge") if path.exists() else None
    if not before:
        return None
    changed = {k: (before.get(k), setup[k]) for k in JUDGE_IDENTITY if before.get(k) != setup[k]}
    return f"{out} ran another judge ({changed}): use a new out directory" if changed else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    go = sub.add_parser("run", help="run (or resume) the pipeline, then write and print the summary")
    go.add_argument("out", type=Path)
    go.add_argument("--base-url", required=True, help="the explorer's server")
    go.add_argument("--model", default="default")
    go.add_argument("--temperature", type=float, default=None)
    go.add_argument("--max-tokens", type=int, default=None)
    go.add_argument("--author-base-url", default=None, help="the author's server (default: --base-url)")
    go.add_argument("--author-model", default=None)
    go.add_argument("--author-temperature", type=float, default=0.8)
    go.add_argument("--author-max-tokens", type=int, default=4096)
    actor_args(go, "policy")
    actor_args(go, "solver")
    go.add_argument("--judge-url", required=True, help="the judge's and repair's server")
    go.add_argument("--judge-model", default=None, help="default: the frozen judge's, else default")
    go.add_argument(
        "--judge-temperature", type=float, default=None, help="default 0.0; a frozen judge allows only 0.0"
    )
    go.add_argument("--judge-max-tokens", type=int, default=None, help="default: the frozen judge's, else 2048")
    go.add_argument(
        "--judge-frozen", type=Path, default=None, help="calibrate's frozen judge: its prompt, frames, budget"
    )
    go.add_argument("--judge-family", required=True, help="the judge's model family; never the author's")
    go.add_argument("--author-family", required=True)
    go.add_argument("--rounds", type=int, default=admit.REPAIR_ROUNDS, help="repair rounds, 0 to 2")
    explore.add_compound_share(go)
    go.add_argument("--candidates", type=int, default=50, help="new tries, after every unfinished one")
    go.add_argument("--concurrency", type=int, default=4, help="candidates at once")
    go.add_argument("--episodes", type=int, default=4, help="S4 episodes at once")
    go.add_argument("--run-seed", default="cua-synth-v2")
    go.add_argument("--inventory", type=Path, default=None, help="default: the MobileGym one; inventory/desktop.json")
    go.add_argument("--allow-provisional", action="store_true", help="hand out provisional cells (the desktop stub's)")
    go.add_argument("--mobilegym-root", default=None)
    go.add_argument(
        "--gpus",
        nargs="*",
        default=[],
        help="MODEL=N: the GPUs serving each model name, for GPU-hours; calls of one model name share one engine pool",
    )
    show = sub.add_parser("report", help="write and print the summary of a run")
    show.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "run":
        if args.concurrency < 1 or args.candidates < 0 or args.episodes < 1:
            parser.error("--concurrency and --episodes must be at least 1, --candidates at least 0")
        frozen = calibrate.frozen_judge(args.judge_frozen) if args.judge_frozen else {}
        frozen_temperature = {"temperature": calibrate.TEMPERATURE} if frozen else {}
        for flag, key in (
            ("judge_model", "model"),
            ("judge_max_tokens", "max_tokens"),
            ("judge_temperature", "temperature"),
        ):
            want = {**frozen, **frozen_temperature}.get(key)
            if frozen and getattr(args, flag) not in (None, want):
                parser.error(
                    f"--{flag.replace('_', '-')} {getattr(args, flag)} differs from the frozen judge's {want}"
                )
        judge_setup = {"prompt": frozen.get("judge_prompt", "v1"), "frame_set": frozen.get("frame_set", "key"),
                       "model": args.judge_model or frozen.get("model", "default"),
                       "max_tokens": args.judge_max_tokens or frozen.get("max_tokens", 2048),
                       "temperature": 0.0 if args.judge_temperature is None else args.judge_temperature,
                       "digest": prompt_digest(), "frozen": str(args.judge_frozen) if frozen else None,
                       "frozen_base_url": frozen.get("base_url"), "base_url": args.judge_url}  # fmt: skip
        if problem := resumed_judge(args.out, judge_setup):
            parser.error(problem)
        config = {"schema": SCHEMA, "gpus": _gpus(args.gpus), "judge_family": args.judge_family,
                  "author_family": args.author_family, "run_seed": args.run_seed, "judge": judge_setup}  # fmt: skip
        args.out.mkdir(parents=True, exist_ok=True)
        planner = explore.open_planner(
            args.out,
            run_seed=args.run_seed,
            inventory=args.inventory,
            allow_provisional=args.allow_provisional,
            compound_share=args.compound_share,
        )
        _write_json(args.out / "pipeline.json", config)
        kwargs = {"model": args.model, "temperature": args.temperature, "max_tokens": args.max_tokens}
        explorer = explore.Explorer(
            args.out,
            planner,
            base_url=args.base_url,
            request_kwargs={k: v for k, v in kwargs.items() if v is not None},
            spec=SandboxSpec(
                ttl_s=explore.SANDBOX_TTL_S, max_live=args.concurrency, metadata={"recipe": "cua_synth_pipeline"}
            ),
        )
        ledger = CostLedger(gpus=config["gpus"])
        author = ChatClient(
            base_url=(args.author_base_url or args.base_url).rstrip("/") + "/v1",
            model=args.author_model or args.model,
            temperature=args.author_temperature,
            max_tokens=args.author_max_tokens,
        )
        judge = ChatClient(
            base_url=args.judge_url.rstrip("/") + "/v1",
            model=judge_setup["model"],
            temperature=judge_setup["temperature"],
            max_tokens=judge_setup["max_tokens"],
        )
        tries = Tries(args.out, actor_from(args, "policy"), actor_from(args, "solver"), concurrency=args.episodes)
        pipeline = Pipeline(
            explorer, Generator(author, ledger, explorer.log, resends=transport.STATELESS_RESENDS), tries, judge, judge_family=args.judge_family,
            author_family=args.author_family, judge_prompt=judge_setup["prompt"], frame_set=judge_setup["frame_set"],
            rounds=args.rounds, ledger=ledger, mobilegym_root=args.mobilegym_root,
        )  # fmt: skip
        with contextlib.closing(explorer.log):
            asyncio.run(run(pipeline, args.candidates, args.concurrency))
    summary = report(args.out)
    _write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
