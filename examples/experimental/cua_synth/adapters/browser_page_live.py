"""Live checks of the browser-page substrate on AgentENV: re-admit existing MobileGym tasks (D2), replay them (D4).

- ``lift``: existing MobileGym train tasks whose reference oracle is a state write (an answer sheet or criteria
  targets) become ``TaskRecord``s with their sampled params pinned, the reference oracle, and probes (a wrong
  answer or target value, partial, the oracle plus an unrelated write), all read from the sandbox through ``/task/reset``.
- ``gate``: the core's gate on each lifted record, then on three corrupted-verifier copies of it: ``always_pass``,
  ``always_fail``, and ``wrong_entity`` (the template's check under params sampled with another seed).
- ``synthesized``: hand-written records of the shapes a generator emits (a new task over a world's apps with start
  data, patch and JavaScript oracles, an answer from a script), gated the same way.
- ``replay``: the admitted records written by the core runner's ``emit`` to ``admitted.jsonl``, that file turned
  into Miles prompt data by ``mobilegym_agent.write_data``, and each row run through ``mobilegym_agent.run`` with a scripted policy (WAIT, the
  oracle's ANSWER if any, COMPLETE); the oracle is written to the page before the first action.

    python -m examples.experimental.cua_synth.adapters.browser_page_live --count 24 --out /tmp/cua_synth/bp-live \\
        --split-file /tmp/cua_synth/bp-splits.json [--workers 6]

Takes the endpoint and key variables ``browser_page/template/build_template.py`` documents; writes ``gate.jsonl`` (each
record, its gate result and its copies'), ``admitted.jsonl`` and ``prompt_data/``, ``replay.jsonl`` and
``summary.json`` to ``--out``.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from aiohttp import web
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_adapter, mobilegym_agent
from examples.experimental.cua_synth.adapters.browser_page import SET_STATE_JS, BrowserPageSubstrate
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Candidate, Probe, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.runner import emit
from examples.experimental.cua_synth.splits import load_or_create

ANSWER_SHEET_SUFFIX = " 然后打开 答题卡 APP 在里面回答问题并提交"
PROBE_KINDS = {
    "wrong_answer": "wrong_value",
    "wrong_value": "wrong_value",
    "partial": "partial",
    "side_effect": "unrelated_write",
}
ALWAYS_PASS = {"assertions": [{"source": "os", "path": "hardware", "op": "nonempty"}], "expected_changes": []}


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


SYNTH_NOTE = {
    "apps": {"notes": {"notes": [{"id": "synth_n1", "title": "周末计划", "content": "", "folderId": "unfiled"}]}}
}
NEW_NOTE_JS = """async ({title}) => {
    const notes = window.__SIM__.getState().apps.notes.notes;
    const note = {...notes[0], id: "synth_n1", title, content: ""};
    window.__SIM__.setState({apps: {notes: {notes: [...notes, note]}}}, {deep: true, reload: false});
    return {};
}"""


def _js(body: str, arg: dict | None = None) -> Script:
    """A mobilegym-js script: an async function, its argument bound in."""
    return Script(lang="mobilegym-js", source=f"() => ({body})({json.dumps(arg or {}, ensure_ascii=False)})")


def _patch(*patches, answer=None) -> Script:
    return Script(
        lang="mobilegym-patch", source=json.dumps({"patches": list(patches), "answer": answer}, ensure_ascii=False)
    )


def _assert(assertions: list, expected_changes: list) -> Script:
    spec = {"assertions": assertions, "expected_changes": expected_changes}
    return Script(lang="mobilegym-assert", source=json.dumps(spec, ensure_ascii=False))


def synthesized(split_of: dict) -> list[TaskRecord]:
    """Hand-written candidates of the shapes a generator emits: new tasks over apps, start data, both oracle languages."""
    view = {"apps": {"notes": {"settings": {"notesViewMode": "list"}}}}
    candidates = [
        (
            "notes",
            Candidate(
                instruction="把便签的显示方式改为宫格视图",
                reset={"apps": ["notes"], "patches": [view]},
                verifier=_assert(
                    [{"path": "notes.settings.notesViewMode", "expected": "grid", "initial_must_differ": True}],
                    ["notes.settings.notesViewMode"],
                ),
                oracle=_patch({"apps": {"notes": {"settings": {"notesViewMode": "grid"}}}}),
                probes=[
                    Probe(
                        name="column",
                        kind="wrong_value",
                        script=_patch({"apps": {"notes": {"settings": {"notesViewMode": "column"}}}}),
                    ),
                    Probe(
                        name="and_word_count",
                        kind="unrelated_write",
                        script=_patch(
                            {"apps": {"notes": {"settings": {"notesViewMode": "grid", "showWordCount": False}}}}
                        ),
                    ),
                ],
            ),
        ),
        (
            "notes",
            Candidate(
                instruction="新建一条标题为「周末计划」的便签",
                reset={"apps": ["notes"]},
                verifier=_assert(
                    [{"path": "notes.notes", "op": "new_contains", "expected": {"title": "周末计划"}}], ["notes.notes"]
                ),
                oracle=_js(NEW_NOTE_JS, {"title": "周末计划"}),
                probes=[
                    Probe(name="other_title", kind="wrong_value", script=_js(NEW_NOTE_JS, {"title": "周末安排"})),
                    Probe(
                        name="untouched_list",
                        kind="partial",
                        script=_patch({"apps": {"notes": {"selectedFolderId": "call"}}}),
                    ),
                ],
            ),
        ),
        (
            "wechat",
            Candidate(
                instruction="我的微信号是什么？查到后直接回答。",
                reset={"apps": ["wechat"]},
                verifier=_assert([{"source": "answer", "op": "contains", "expected": "xiaoming001"}], []),
                oracle=_js("async () => ({answer: window.__SIM__.getState().apps.wechat.user.wxid})"),
                probes=[
                    Probe(
                        name="a_contacts_id",
                        kind="wrong_entity",
                        script=_js("async () => ({answer: window.__SIM__.getState().apps.wechat.contacts[0].wxid})"),
                    )
                ],
            ),
        ),
    ]
    records = []
    for world, candidate in candidates:
        family, split = split_of[world]
        provenance = Provenance(strategy="hand_written")
        records.append(
            TaskRecord.from_candidate(
                candidate,
                substrate="browser_page",
                world_id=world,
                world_family=family,
                split=split,
                provenance=provenance,
            )
        )
    return records


def gate_synthesized(substrate: BrowserPageSubstrate, record: TaskRecord) -> dict:
    start = time.monotonic()
    record.gate = run_gate(substrate, record)
    return {
        "task_id": record.id,
        "kind": "synthesized",
        "record": json.loads(record.to_jsonl()),
        "status": record.gate.status,
        "reason": record.gate.reason,
        "corrupted": [],
        "wall_s": round(time.monotonic() - start, 1),
    }


class _Replay:
    """The oracle of the episode being replayed, and the answer it produced, shared with the scripted policy."""

    oracle: Script | None = None
    answer: str | None = None
    turns = 0


def _replay_recipe(replay: _Replay) -> type:
    class OracleReplayRecipe(mobilegym_agent.MobileGymRecipe):
        """The agent function's recipe, writing the oracle to the page before its first action runs."""

        async def execute(self, page, action: dict) -> dict:
            if replay.oracle is not None:
                oracle, replay.oracle = replay.oracle, None
                if oracle.lang == "mobilegym-patch":
                    spec = json.loads(oracle.source)
                    for patch in spec.get("patches", []):
                        await page.evaluate(SET_STATE_JS, {"patch": patch, "deep": True, "reload": False})
                    replay.answer = spec.get("answer")
                else:
                    result = await page.evaluate(oracle.source)
                    replay.answer = result.get("answer") if isinstance(result, dict) else None
            return await super().execute(page, action)

    return OracleReplayRecipe


def _reply(action: dict) -> str:
    return f"<THINK>\nreplaying the oracle\n</THINK>\n<ANSWER>\n{json.dumps(action, ensure_ascii=False)}\n</ANSWER>"


async def replay_file(
    rows_path: Path, oracles: dict[str, Script], template: str, limit: int | None = None
) -> list[dict]:
    """Each prompt row of *rows_path* through ``mobilegym_agent.run``, the agent function Miles calls, oracle injected."""
    replay = _Replay()

    async def chat(request: web.Request) -> web.Response:
        await request.json()
        replay.turns += 1
        if replay.turns == 1:
            action = {"action": "WAIT", "value": 0}
        elif replay.turns == 2 and replay.answer is not None:
            action = {"action": "ANSWER", "value": replay.answer}
        else:
            action = {"action": "COMPLETE", "return": "done"}
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": _reply(action)}}]})

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    base_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    real_recipe, previous = mobilegym_agent.MobileGymRecipe, os.environ.get(mobilegym_agent.TEMPLATE_ENV)
    # the test boundary: the agent function builds its recipe by this module-level name
    mobilegym_agent.MobileGymRecipe = _replay_recipe(replay)
    os.environ[mobilegym_agent.TEMPLATE_ENV] = template
    out = []
    try:
        for line in rows_path.read_text().splitlines()[:limit]:
            row = json.loads(line)
            task_name = row["metadata"]["task"]["task_name"]
            replay.oracle, replay.answer, replay.turns = oracles[task_name], None, 0
            try:
                result = await mobilegym_agent.run(base_url, row["prompt"], {}, row["metadata"])
            except Exception as e:
                out.append({"id": task_name, "error": f"{type(e).__name__}: {e}"})
                continue
            report = result["browser_page"]["reward_report"]
            out.append(
                {
                    "id": task_name,
                    "reward": result["reward"],
                    "is_correct": report.get("is_correct"),
                    "exit_status": result["exit_status"],
                    "episode": report.get("episode"),
                    "error": report.get("error"),
                }
            )
    finally:
        mobilegym_agent.MobileGymRecipe = real_recipe
        if previous is None:
            os.environ.pop(mobilegym_agent.TEMPLATE_ENV, None)
        else:
            os.environ[mobilegym_agent.TEMPLATE_ENV] = previous
        await runner.cleanup()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=24, help="existing MobileGym tasks to lift and gate")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--template", default=None)
    p.add_argument("--workers", type=int, default=6, help="tasks gated at once, one sandbox each")
    p.add_argument("--replay", type=int, default=None, help="admitted records to replay (default all)")
    args = p.parse_args()

    host = _provenance()  # before anything runs, so a checkout that moves during the run is not credited
    substrate = BrowserPageSubstrate(template=args.template)
    split_file = load_or_create(args.split_file, substrate.list_worlds())
    split_of = split_file.assignments(substrate.list_worlds())
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        upstream = list(pool.map(lambda u: gate_one(substrate, u, split_of), pick(substrate, args.count)))
        synth = list(pool.map(lambda r: gate_synthesized(substrate, r), synthesized(split_of)))
    rows = upstream + synth
    (args.out / "gate.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    admitted = [TaskRecord.model_validate(r["record"]) for r in rows if r.get("status") == "admitted"]
    # admitted.jsonl is written by the core runner's own emit, and the recipe's writer turns that file into prompt data
    with (args.out / "admitted.jsonl").open("x") as out:
        for record in admitted:
            emit(record, split_file, substrate, out)
    mobilegym_agent.write_data(str(args.out / "prompt_data"), tasks=args.out / "admitted.jsonl")
    oracles = {r.id: r.oracle for r in admitted}
    rows_path = args.out / "prompt_data" / "admitted.jsonl"
    replays = asyncio.run(replay_file(rows_path, oracles, substrate.spec.template, limit=args.replay))
    (args.out / "replay.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in replays))
    gated = [r for r in upstream if "status" in r]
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
        "synthesized": {r["task_id"]: r["reason"] or r["status"] for r in synth},
        "replayed": len(replays),
        "replay_score_1": sum(r.get("reward") == 1.0 and bool(r.get("is_correct")) for r in replays),
        "host": host,
        "wall_s": round(time.monotonic() - start, 1),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _provenance() -> dict:
    """The driver's inputs: its checkout's commit and whether it was clean, and the Python and e2b versions."""
    repo = Path(__file__).resolve().parent
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout
    return {"commit": head, "dirty": bool(dirty.strip()), "python": sys.version.split()[0], "e2b": version("e2b")}


if __name__ == "__main__":
    main()
