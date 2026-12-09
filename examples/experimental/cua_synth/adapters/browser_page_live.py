"""Live checks of the browser-page substrate on AgentENV: re-admit existing MobileGym tasks (D2), replay them (D4).

- ``lift``: existing MobileGym train tasks whose reference oracle is a state write (an answer sheet or criteria
  targets) become ``TaskRecord``s with their sampled params pinned, the reference oracle, and probes (a wrong
  answer or target value, partial, the oracle plus an unrelated write), all read from the sandbox through ``/task/reset``.
- ``gate``: the core's gate on each lifted record, then on three corrupted-verifier copies of it: ``always_pass``,
  ``always_fail``, and ``wrong_entity`` (the template's check under params sampled with another seed).
- ``replay``: each admitted record's ``to_native`` through the MobileGym agent function's episode loop, with a
  scripted policy (WAIT, the oracle's ANSWER if any, COMPLETE) and the oracle applied before the first action.

    python -m examples.experimental.cua_synth.adapters.browser_page_live --count 24 --out /tmp/cua_synth/bp-live \\
        --split-file /tmp/cua_synth/bp-splits.json [--workers 6]

Takes the endpoint and key variables ``browser_page/template/build_template.py`` documents; writes ``gate.jsonl`` (each
lifted record, its gate result and its copies'), ``admitted.jsonl``, ``replay.jsonl`` and ``summary.json`` to ``--out``.
"""

import argparse
import asyncio
import dataclasses
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web
from examples.experimental.browser_page.episode import run_browser_episode
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_adapter, mobilegym_agent
from examples.experimental.cua_synth.adapters.browser_page import SET_STATE_JS, BrowserPageSubstrate, native_task
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.splits import load_or_create

ANSWER_SHEET_SUFFIX = " 然后打开 答题卡 APP 在里面回答问题并提交"
PROBE_KINDS = {
    "wrong_answer": "wrong_value",
    "wrong_value": "wrong_value",
    "partial": "partial",
    "side_effect": "unrelated_write",
}
ALWAYS_PASS = {"assertions": [{"source": "os", "path": "", "op": "nonempty"}], "expected_changes": []}


def pick(substrate: BrowserPageSubstrate, count: int) -> list[dict]:
    """MobileGym train records whose template has a state-write oracle, alternating answer and criteria kinds."""
    kinds: dict[str, list[dict]] = {"answer": [], "criteria": []}
    by_id = {t["task_id"]: t for w in substrate.catalog["worlds"].values() for t in w["templates"]}
    for line in (mobilegym_agent.TASKS_DIR / "train.jsonl").read_text().splitlines():
        record = json.loads(line)
        kind = by_id.get(record["task_id"], {}).get("oracle_kind")
        if kind in kinds:
            kinds[kind].append(record)
    picked = []
    for i in range(max(map(len, kinds.values()))):
        picked += [rows[i] for rows in kinds.values() if i < len(rows)]
    return picked[:count]


def lift(substrate: BrowserPageSubstrate, upstream: dict, split_of: dict) -> tuple[TaskRecord | None, dict]:
    """One existing task as a gated-ready record, and its reference (params resampled for wrong-entity copies)."""
    session = substrate.open(upstream["suite"])
    try:
        native = mobilegym_adapter.task_record({**upstream, "reference": True})
        info = substrate._call(substrate._reset(session.client, native))
    finally:
        substrate.close(session)
    ref = info.get("reference") or {}
    if not ref.get("oracle"):
        return None, {"task_id": upstream["task_id"], "lift_error": f"no reference oracle (kind {ref.get('kind')})"}
    task_id, params = upstream["task_id"], info["params"]
    instruction = info["instruction"].removesuffix(ANSWER_SHEET_SUFFIX)
    family, split = split_of[upstream["suite"]]
    record = TaskRecord(
        id=f"browser_page-{task_id}-upstream",
        substrate=substrate.name,
        world_id=upstream["suite"],
        world_family=family,
        split=split,
        instruction=instruction,
        reset={"task_id": task_id, "task_seed": upstream["task_seed"], "params": params},
        verifier=_judge(task_id, params),
        oracle=Script(lang="mobilegym-patch", source=json.dumps({"patches": ref["oracle"]}, ensure_ascii=False)),
        probes=[
            Probe(
                name=name,
                kind=PROBE_KINDS[name],
                script=Script(lang="mobilegym-patch", source=json.dumps({"patches": p}, ensure_ascii=False)),
            )
            for name, p in ref["probes"].items()
        ],
        provenance=Provenance(strategy="upstream", parent_task=task_id),
    )
    return record, {"task_id": task_id, "kind": ref["kind"], "alt_params": ref.get("alt_params")}


def _judge(task_id: str, params: dict) -> Script:
    return Script(
        lang="mobilegym-judge", source=json.dumps({"task_id": task_id, "params": params}, ensure_ascii=False)
    )


def corrupted(record: TaskRecord, alt_params: dict | None) -> list[TaskRecord]:
    app = record.reset["task_id"].split(".")[0]
    always_fail = {
        "assertions": [{"path": f"{app}.__cua_synth_absent__", "op": "eq", "expected": "never"}],
        "expected_changes": [],
    }
    verifiers = {
        "always_pass": Script(lang="mobilegym-assert", source=json.dumps(ALWAYS_PASS)),
        "always_fail": Script(lang="mobilegym-assert", source=json.dumps(always_fail)),
    }
    if alt_params:
        verifiers["wrong_entity"] = _judge(record.reset["task_id"], alt_params)
    return [
        record.model_copy(update={"id": f"{record.id}-corrupt-{name}", "verifier": verifier, "gate": None})
        for name, verifier in verifiers.items()
    ]


def gate_one(substrate: BrowserPageSubstrate, upstream: dict, split_of: dict) -> dict:
    start = time.monotonic()
    try:
        record, meta = lift(substrate, upstream, split_of)
    except Exception as e:
        return {"task_id": upstream["task_id"], "lift_error": f"{type(e).__name__}: {e}"}
    if record is None:
        return meta
    record.gate = run_gate(substrate, record)
    copies = []
    for copy in corrupted(record, meta.get("alt_params")):
        copy.gate = run_gate(substrate, copy)
        copies.append({"id": copy.id, "status": copy.gate.status, "reason": copy.gate.reason})
    return {
        **meta,
        "record": json.loads(record.to_jsonl()),
        "status": record.gate.status,
        "reason": record.gate.reason,
        "corrupted": copies,
        "wall_s": round(time.monotonic() - start, 1),
    }


class OracleReplayRecipe(mobilegym_agent.MobileGymRecipe):
    """The agent function's recipe, with the record's oracle applied to the page before the first action runs."""

    def __init__(self, oracle: Script):
        super().__init__()
        self.oracle, self.applied = oracle, False

    async def execute(self, page, action: dict) -> dict:
        if not self.applied:
            self.applied = True
            if self.oracle.lang == "mobilegym-patch":
                for patch in json.loads(self.oracle.source).get("patches", []):
                    await page.evaluate(SET_STATE_JS, {"patch": patch, "deep": True, "reload": False})
            else:
                await page.evaluate(self.oracle.source)
        return await super().execute(page, action)


def _reply(action: dict) -> str:
    return f"<THINK>\nreplaying the oracle\n</THINK>\n<ANSWER>\n{json.dumps(action, ensure_ascii=False)}\n</ANSWER>"


async def replay_one(record: TaskRecord, template: str) -> dict:
    answer = json.loads(record.oracle.source).get("answer") if record.oracle.lang == "mobilegym-patch" else None
    replies = [_reply({"action": "WAIT", "value": 0})]
    if answer is not None:
        replies.append(_reply({"action": "ANSWER", "value": answer}))
    replies.append(_reply({"action": "COMPLETE", "return": "done"}))
    pending = list(replies)

    async def chat(request: web.Request) -> web.Response:
        await request.json()
        content = pending.pop(0) if pending else _reply({"action": "COMPLETE", "return": "done"})
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": content}}]})

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        row = mobilegym_agent.dataset_row(native_task(record))
        spec = dataclasses.replace(mobilegym_agent.sandbox_spec(), template=template)
        result = await run_browser_episode(
            OracleReplayRecipe(record.oracle),
            spec,
            f"http://127.0.0.1:{port}",
            row["prompt"],
            {},
            row["metadata"],
        )
    finally:
        await runner.cleanup()
    report = result["browser_page"]["reward_report"]
    return {
        "id": record.id,
        "reward": result["reward"],
        "is_correct": report.get("is_correct"),
        "exit_status": result["exit_status"],
        "episode": report.get("episode"),
        "error": report.get("error"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=24, help="existing MobileGym tasks to lift and gate")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--template", default=None)
    p.add_argument("--workers", type=int, default=6, help="tasks gated at once, one sandbox each")
    p.add_argument("--replay", type=int, default=None, help="admitted records to replay (default all)")
    args = p.parse_args()

    substrate = BrowserPageSubstrate(template=args.template)
    split_of = load_or_create(args.split_file, substrate.list_worlds()).assignments(substrate.list_worlds())
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda u: gate_one(substrate, u, split_of), pick(substrate, args.count)))
    (args.out / "gate.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    admitted = [TaskRecord.model_validate(r["record"]) for r in rows if r.get("status") == "admitted"]
    for record in admitted:
        record.native = native_task(record)
    (args.out / "admitted.jsonl").write_text("".join(r.to_jsonl() + "\n" for r in admitted))

    async def replay_all() -> list[dict]:
        out = []
        for record in admitted[: args.replay]:
            try:
                out.append(await replay_one(record, substrate.spec.template))
            except Exception as e:
                out.append({"id": record.id, "error": f"{type(e).__name__}: {e}"})
        return out

    replays = asyncio.run(replay_all())
    (args.out / "replay.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in replays))
    gated = [r for r in rows if "status" in r]
    copies = [c for r in gated for c in r["corrupted"]]
    summary = {
        "template": substrate.spec.template,
        "picked": len(rows),
        "lift_errors": [r for r in rows if "lift_error" in r],
        "gated": len(gated),
        "readmitted": sum(r["status"] == "admitted" for r in gated),
        "causes": dict(Counter((r["reason"] or "").split(":")[0] for r in gated if r["status"] != "admitted")),
        "corrupted": len(copies),
        "corrupted_rejected": sum(c["status"] == "rejected" for c in copies),
        "corrupted_by_kind": {
            kind: dict(Counter(c["status"] for c in copies if c["id"].endswith(kind)))
            for kind in ("always_pass", "always_fail", "wrong_entity")
        },
        "corrupted_causes": dict(Counter((c["reason"] or "").split(":")[0] for c in copies)),
        "replayed": len(replays),
        "replay_score_1": sum(r.get("reward") == 1.0 and bool(r.get("is_correct")) for r in replays),
        "wall_s": round(time.monotonic() - start, 1),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
