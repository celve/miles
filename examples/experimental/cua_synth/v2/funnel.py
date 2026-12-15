"""P2 funnel (design §9 P2): planner tries taken through S1 explore, S3 author, the S3.4 offline gate and the static
rules, each candidate's furthest stage and reason saved beside its try, and the funnel reported by stage.

A candidate is one try the planner hands out. It is lost at the first stage that refuses it:

| stage | lost when | reason |
| --- | --- | --- |
| ``explore`` | the explorer drops the try (``explore.DROPS``; a row with no ``exit_status`` ran no episode) | the drop |
| ``author`` | the author call fails, its reply holds no reply object, or the compiler refuses the spec | ``author:infra``, ``author:unparsed``, ``author:refused`` |
| ``gate`` | a check of ``gate.offline_gate`` fails | ``gate:<check>``, the first failed check less its index |
| ``static`` | a rule of ``gate.static_rules`` fails | the first failed rule |

A candidate that passes all four is admitted to S4 and accepted in the planner with its change signature, so later
tries in its cell are told of it; one lost after explore is failed in the planner with its reason. Each try's
``funnel.json`` holds its stage, reason and detail, beside ``spec.json`` and ``gate.json`` once written. P2 ends here:
S4 and S5 decide what is trainable.

    python -m examples.experimental.cua_synth.v2.funnel run <out> --base-url URL --candidates 50 [--concurrency 8]
    python -m examples.experimental.cua_synth.v2.funnel report <out>

Needs what ``explore`` needs (AgentENV, the MobileGym template, ``MOBILEGYM_ROOT``); the author is served at
``--author-base-url``, by default the explorer's endpoint. Desktop cells take
``--inventory examples/experimental/cua_synth/v2/inventory/desktop.json``, and its provisional cells also
``--allow-provisional``; their masks are the template's, from ``desktop_spec.masks()``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.cua_synth.calls import read_calls
from examples.experimental.cua_synth.generator import ChatClient, CostLedger, Generator, InvalidCandidate, ReplyError
from examples.experimental.cua_synth.v2 import desktop_spec, explore
from examples.experimental.cua_synth.v2 import verify as offline
from examples.experimental.cua_synth.v2.author import app_of, author
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.diff import Masks, run_signature
from examples.experimental.cua_synth.v2.frames import load_frames
from examples.experimental.cua_synth.v2.gate import offline_gate, static_rules
from examples.experimental.cua_synth.v2.planner import ChangeSignature
from examples.experimental.cua_synth.v2.spec import SpecError, compile_spec, task_record

SCHEMA = "cua_synth.v2.funnel/1"
STAGES = ("explore", "author", "gate", "static")
ADMITTED = "admitted"

# the acting user's owner fields, as each app fills them on rows its user writes (MobileGym 5fbd3f34be): a path in the
# app's start state, or a constant; an app missing here compiles only specs that need no actor
ACTORS: dict[str, dict[str, tuple[str, ...] | str]] = {
    "wechat": {"senderId": ("user", "wxid")},  # apps/Wechat/state.ts:440
    "x": {"authorId": ("user", "id"), "senderId": ("user", "id")},  # apps/X/state.ts:121,158 (currentUser)
    "redbook": {
        "userId": ("user", "id"),
        "authorId": ("user", "id"),
        "senderId": ("user", "id"),
    },  # state.ts:167,219,243
    "tencent_meeting": {"senderId": ("user", "id")},  # apps/TencentMeeting/state.ts:414
    "alipay": {"senderId": "self"},  # apps/Alipay/state.ts:470
}


def actor(app: str, start: Bundle) -> dict[str, Any]:
    """The owner fields of ``app``'s acting user at ``start``; a path the state lacks is left out."""
    state = (start.sources.get("apps") or {}).get(app)
    out = {}
    for name, where in ACTORS.get(app, {}).items():
        if isinstance(where, str):
            out[name] = where
            continue
        value = state
        for key in where:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            out[name] = value
    return out


def author_reason(e: BaseException) -> str:
    if isinstance(e, (ReplyError, httpx.HTTPError)):
        return "author:infra"
    if isinstance(e, InvalidCandidate):
        return "author:unparsed"
    if isinstance(e, desktop_spec.Inexpressible):
        return "author:inexpressible"
    if isinstance(e, (SpecError, ValueError)):  # a pydantic ValidationError of the spec is a ValueError
        return "author:refused"
    return f"author:error:{type(e).__name__}"


def first_failed(names: list[str]) -> str:
    """A failed check's name less its entry index: ``probe:wrong_value:0`` is ``probe:wrong_value``."""
    parts = names[0].split(":")
    return ":".join(p for p in parts if not p.isdigit())


def signature(trace: Trace, masks: Masks) -> ChangeSignature:
    """A hash of the run's concrete change (``diff.run_signature``): it keys an instance, so two renames to different
    titles are two signatures, not the one workflow design §6 dedups on; enough for P2, where cells see one or two tries.
    """
    body = json.dumps(run_signature(trace.start, trace.last, masks), ensure_ascii=False, sort_keys=True, default=str)
    return ChangeSignature("sha256:" + hashlib.sha256(body.encode()).hexdigest()[:16])


class Funnel:
    """Takes each try the explorer runs on through author, gate and static rules."""

    def __init__(self, explorer: explore.Explorer, generator: Generator, *, mobilegym_root: str | None = None):
        if any(c.substrate == "mobilegym" for c in explorer.planner.cells()):
            offline.load_adapter(mobilegym_root)  # a missing checkout fails here, before any sandbox opens
        self.explorer, self.generator, self.mobilegym_root = explorer, generator, mobilegym_root

    async def candidate(self) -> dict | None:
        """Run the next try through the funnel; its ``funnel.json``, or None when no cell is eligible."""
        row = await self.explorer.run_try()
        return None if row is None else await self.through(row)

    async def through(self, row: dict) -> dict:
        home = self.explorer.out / "tries" / explore._slug(row["try_id"])
        out: dict[str, Any] = {
            "schema": SCHEMA,
            "try_id": row["try_id"],
            "cell_id": row["cell_id"],
            "explore_calls": row["calls"],
            "sandbox_s": row["sandbox_s"],
            "not_run": "exit_status" not in row,  # as explore.report counts tries that ran
        }
        if row["drop"] is not None:  # the explorer booked it already
            detail = row.get("error") or row.get("infra") or None
            return self._write(home, {**out, "stage": "explore", "reason": row["drop"], "detail": detail})
        trace_dir = home / "trace"
        trace = Trace.load(trace_dir)
        app = app_of(row["cell_id"])
        masks = self.masks(app, trace.family)
        brief = self.explorer.planner.brief(row["try_id"])
        out |= {"depth": row["depth"], "changes": row["changes"], "actor": actor(app, trace.start)}
        try:
            spec = await asyncio.to_thread(author, self.generator, trace_dir, masks, brief, actor=out["actor"])
            record = task_record(spec, compile_spec(spec, trace.start, trace.last, trace.steps), trace.record)
        except Exception as e:  # every author failure is a loss with its reason; the call log keeps the reply
            return self._lose(home, out, "author", author_reason(e), f"{type(e).__name__}: {e}"[:2000])
        (home / "spec.json").write_text(json.dumps(spec.to_dict(), ensure_ascii=False, indent=1))
        out["instruction"] = spec.instruction
        report = await offline_gate(
            spec, record, trace.start, trace.last, mobilegym_root=self.mobilegym_root, during=trace.steps, masks=masks
        )
        (home / "gate.json").write_text(
            json.dumps({"record": record, **report.to_dict()}, ensure_ascii=False, indent=1)
        )
        if not report.passed:
            failed = [c.name for c in report.failed()]
            detail = [f"{c.name}: {c.detail}" for c in report.failed()]
            return self._lose(home, out, "gate", "gate:" + first_failed(failed), detail)
        try:
            rules = static_rules(spec, trace, load_frames(trace_dir), masks=masks)
        except SpecError as e:  # a discovered value read from a row the start lacks passes compile (LIN-3995 round 3)
            return self._lose(home, out, "static", "rule:spec_error", f"{type(e).__name__}: {e}"[:2000])
        if failed := [c for c in rules if not c.ok]:
            return self._lose(home, out, "static", failed[0].name, [f"{c.name}: {c.detail}" for c in failed])
        return await self.passed(home, out, row, spec=spec, record=record, trace=trace, masks=masks)

    async def passed(
        self, home: Path, out: dict, row: dict, *, spec, record: dict, trace: Trace, masks: Masks
    ) -> dict:
        """A candidate through all four stages: P2 accepts it in the planner; the end-to-end driver goes on to S4."""
        self.explorer.planner.accept(row["try_id"], signature(trace, masks), spec.instruction)
        return self._write(home, {**out, "stage": ADMITTED, "reason": None, "detail": None})

    def masks(self, app: str, family: str) -> Masks:
        """The app's no-op masks the explorer learned; a desktop app's are the template's, which the explorer never
        saves (``explore.MaskStore.get``)."""
        if family == "desktop":
            return desktop_spec.masks()
        return Masks.from_dict(json.loads(self.explorer.masks.path(app).read_text()))

    def _lose(self, home: Path, out: dict, stage: str, reason: str, detail: Any) -> dict:
        self.explorer.planner.fail(out["try_id"], reason)
        return self._write(home, {**out, "stage": stage, "reason": reason, "detail": detail})

    @staticmethod
    def _write(home: Path, out: dict) -> dict:
        home.mkdir(parents=True, exist_ok=True)
        (home / "funnel.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        return out


def report(out: Path) -> dict:
    """The funnel by stage: candidates in, lost with reasons, admitted; explore's losses split into ``reasons`` (tries
    that ran) and ``not_run`` (no episode ran), which add up to its ``lost``; per-role call rates (explorer calls
    per try, author calls per candidate and per candidate that reached author, counted in the call log) with tokens;
    sandbox seconds per candidate, the no-op mask runs included; and the explorer's own report of the same tries."""
    out = Path(out)
    rows = [json.loads(p.read_text()) for p in sorted((out / "tries").glob("*/funnel.json"))]
    n = len(rows)

    def mean(values):
        return round(statistics.fmean(values), 2) if values else None

    stages, remaining = {}, n
    for stage in STAGES:
        lost = [r for r in rows if r["stage"] == stage]
        stages[stage] = {
            "in": remaining,
            "lost": len(lost),
            "reasons": dict(Counter(r["reason"] for r in lost if not r["not_run"]).most_common()),
        }
        if stage == "explore":
            stages[stage]["not_run"] = dict(Counter(r["reason"] for r in lost if r["not_run"]).most_common())
        remaining -= len(lost)
    admitted = sum(r["stage"] == ADMITTED for r in rows)
    not_run = sum(r["not_run"] for r in rows)
    calls = read_calls(out / "calls.jsonl") if (out / "calls.jsonl").exists() else []
    author_calls = Counter(c.context.get("try_id") for c in calls if c.stage == "author")
    reached = [r for r in rows if r["stage"] != "explore"]
    tokens = {}
    for stage in ("explore", "author"):
        mine = [c for c in calls if c.stage == stage]
        tokens[stage] = {
            "calls": len(mine),
            "prompt_tokens": sum(c.prompt_tokens or 0 for c in mine),
            "completion_tokens": sum(c.completion_tokens or 0 for c in mine),
            "wall_s": round(sum(c.wall_s or 0 for c in mine), 1),
            "errors": sum(c.error is not None for c in mine),
        }
    mask_s = sum(explore.MaskStore(out, SandboxSpec()).setup_s().values())
    return {
        "candidates": n,
        "not_run": not_run,
        "admitted": admitted,
        "yield": round(admitted / n, 3) if n else None,
        "yield_ran": round(admitted / (n - not_run), 3) if n > not_run else None,
        "stages": stages,
        "explore_calls_per_try": mean([r["explore_calls"] for r in rows]),
        "author_calls_per_candidate": round(sum(author_calls[r["try_id"]] for r in rows) / n, 3) if n else None,
        "author_calls_per_authored": (
            round(sum(author_calls[r["try_id"]] for r in reached) / len(reached), 3) if reached else None
        ),
        "tokens": tokens,
        "sandbox_s_per_candidate": mean([r["sandbox_s"] for r in rows]),
        "mask_setup_s": round(mask_s, 1),
        "sandbox_s_per_candidate_with_masks": (
            round((sum(r["sandbox_s"] for r in rows) + mask_s) / n, 1) if n else None
        ),
        "explore": explore.report(out),
    }


async def run(funnel: Funnel, candidates: int, concurrency: int) -> list[dict]:
    """Up to ``candidates`` new candidates, ``concurrency`` at once, each printed as it closes."""
    rows: list[dict] = []
    started = 0

    async def worker():
        nonlocal started
        while started < candidates:
            started += 1
            row = await funnel.candidate()
            if row is None:
                return
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("try_id", "stage", "reason")}, ensure_ascii=False), flush=True)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    go = sub.add_parser("run", help="run candidates through the funnel, then print the report")
    go.add_argument("out", type=Path)
    go.add_argument("--base-url", required=True, help="the explorer model's OpenAI-compatible endpoint")
    go.add_argument("--model", default="default")
    go.add_argument("--temperature", type=float, default=None, help="the explorer's sampling temperature")
    go.add_argument("--max-tokens", type=int, default=None, help="the explorer's reply budget")
    go.add_argument("--author-base-url", default=None, help="the author's endpoint (default: --base-url)")
    go.add_argument("--author-model", default=None, help="the author's model (default: --model)")
    go.add_argument("--author-temperature", type=float, default=0.8)
    go.add_argument("--author-max-tokens", type=int, default=4096)
    go.add_argument("--candidates", type=int, default=50)
    go.add_argument("--concurrency", type=int, default=4, help="candidates (sandboxes) at once")
    go.add_argument("--run-seed", default="p2-funnel")
    go.add_argument("--inventory", type=Path, default=None, help="default: the MobileGym one; inventory/desktop.json")
    go.add_argument("--allow-provisional", action="store_true", help="hand out provisional cells (the desktop stub's)")
    explore.add_compound_share(go)
    go.add_argument("--mobilegym-root", default=None, help="the offline judge's MobileGym checkout (default: env)")
    show = sub.add_parser("report", help="print the report of a run")
    show.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "run":
        if args.concurrency < 1 or args.candidates < 1:
            parser.error("--candidates and --concurrency must be at least 1")
        args.out.mkdir(parents=True, exist_ok=True)
        kwargs = {"model": args.model, "temperature": args.temperature, "max_tokens": args.max_tokens}
        explorer = explore.Explorer(
            args.out,
            explore.open_planner(
                args.out,
                run_seed=args.run_seed,
                inventory=args.inventory,
                allow_provisional=args.allow_provisional,
                compound_share=args.compound_share,
            ),
            base_url=args.base_url,
            request_kwargs={k: v for k, v in kwargs.items() if v is not None},
            spec=SandboxSpec(
                ttl_s=explore.SANDBOX_TTL_S, max_live=args.concurrency, metadata={"recipe": "cua_synth_funnel"}
            ),
        )
        client = ChatClient(
            base_url=(args.author_base_url or args.base_url).rstrip("/") + "/v1",
            model=args.author_model or args.model,
            temperature=args.author_temperature,
            max_tokens=args.author_max_tokens,
        )
        generator = Generator(client, CostLedger(), explorer.log)
        with contextlib.closing(explorer.log):
            asyncio.run(
                run(Funnel(explorer, generator, mobilegym_root=args.mobilegym_root), args.candidates, args.concurrency)
            )
    summary = report(args.out)
    (args.out / "funnel_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
