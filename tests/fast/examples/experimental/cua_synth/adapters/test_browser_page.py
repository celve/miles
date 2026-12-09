"""The browser-page substrate against a fake page server whose judge is the recipe's own assertion code."""

import asyncio
import contextlib
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from examples.experimental.browser_page.page_client import PageError
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_agent, mobilegym_synth
from examples.experimental.cua_synth.adapters import browser_page, browser_page_catalog, browser_page_fields
from examples.experimental.cua_synth.adapters.browser_page import BrowserPageSubstrate
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.runner import emit
from examples.experimental.cua_synth.splits import load_or_create
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import InfraError
from miles.rollout.agentic.errors import InfraAbort

START = {
    "apps": {"notes": {"notes": [{"id": "n1", "title": "Old"}], "sort": "date"}},
    "os": {"hardware": {"wifi": True}},
}
CATALOG = {
    "version": 1,
    "worlds": {
        "notes": {
            "apps": ["notes"],
            "description": "notes suite",
            "templates": [
                {"task_id": "notes.SetSort", "apps": ["notes"], "example": "Sort notes by title", "parameters": {}}
            ],
        }
    },
    "apps": {"notes": {"state": START["apps"]["notes"], "screens": [{"path": "/", "states": "list"}]}},
}
GOOD = {
    "assertions": [{"path": "notes.sort", "op": "eq", "expected": "title"}],
    "expected_changes": ["notes.sort"],
}


def patch_script(*patches, answer=None) -> Script:
    return Script(lang="mobilegym-patch", source=json.dumps({"patches": list(patches), "answer": answer}))


def sort_to(value) -> dict:
    return {"apps": {"notes": {"sort": value}}}


def record(verifier=GOOD, reset=None, oracle=None, probes=None, lang="mobilegym-assert", world="notes") -> TaskRecord:
    return TaskRecord(
        id=f"browser_page-{world}-x",
        substrate="browser_page",
        world_id=world,
        world_family=world,
        split="train",
        instruction="Sort notes by title",
        reset=reset if reset is not None else {"apps": ["notes"]},
        verifier=Script(lang=lang, source=json.dumps(verifier)),
        oracle=oracle or patch_script(sort_to("title")),
        probes=(
            probes
            if probes is not None
            else [Probe(name="wrong", kind="wrong_value", script=patch_script(sort_to("size")))]
        ),
        provenance=Provenance(strategy="test"),
    )


def _merge(dst: dict, patch: dict) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge(dst[key], value)
        else:
            dst[key] = copy.deepcopy(value)


class FakePage:
    """The page server's task endpoints, judging assert verifiers with ``mobilegym_synth``'s assertions."""

    def __init__(self, log: list, faults: dict):
        self.log, self.faults = log, faults
        self.state = self.init = None

    def _fault(self, name: str):
        if self.faults.get(name):
            raise self.faults[name].pop(0)

    async def reset(self, body):
        self.log.append(("reset", body))

    async def task_reset(self, task):
        await asyncio.sleep(0)  # lets other sessions' calls interleave on the substrate's loop
        self._fault("task_reset")
        self.log.append(("task_reset", task))
        self.state = copy.deepcopy(START)
        for patch in task.get("patches", []):
            _merge(self.state, patch)
        self.init = copy.deepcopy(self.state)
        return {"task_id": task["task_id"], "instruction": task.get("instruction")}

    async def evaluate(self, expression, arg=None, *, timeout_ms=None):
        if expression == browser_page.APPS_STATE_JS:
            return copy.deepcopy(self.state["apps"])
        self._fault("evaluate")
        self.log.append(("evaluate", expression))
        if expression == browser_page.SET_STATE_JS:
            _merge(self.state, arg["patch"])
            return None
        return {"answer": None if "noop" in expression else "from js"}

    async def task_reward(self, task):
        await asyncio.sleep(0)
        self._fault("task_reward")
        self.log.append(("task_reward", task["episode"]))
        verifier = task["verifier"]
        if verifier["kind"] != "assert":
            return {"reward": 0.0, "is_correct": False, "error": "fake judges assert verifiers only"}
        judged = SimpleNamespace(
            apps_init=self.init["apps"],
            apps=self.state["apps"],
            os_init=self.init["os"],
            os=self.state["os"],
            init_obs=SimpleNamespace(route={}),
            route={},
            answer=task["episode"]["answer"],
        )
        apps = task.get("apps") or [task["suite"]]
        checks = [mobilegym_synth.assertion_check(a, judged, apps) for a in verifier["assertions"]]
        passed = sum(c["passed"] for c in checks)
        return {"reward": passed / len(checks), "is_correct": passed == len(checks), "goal_checks": checks}


@pytest.fixture
def sub(tmp_path, monkeypatch):
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(CATALOG))
    log, faults = [], {}

    @contextlib.asynccontextmanager
    async def fake_sandbox(spec):
        log.append(("open", spec.template))
        yield FakePage(log, faults)
        log.append(("close", spec.template))

    monkeypatch.setattr(browser_page, "open_sandbox", fake_sandbox)
    substrate = BrowserPageSubstrate(template="mobilegym-test", catalog=str(catalog))
    substrate.log, substrate.faults = log, faults
    return substrate


def test_worlds_are_suites_with_their_apps_state_templates_and_screens(sub):
    assert [(w.id, w.family) for w in sub.list_worlds()] == [("notes", "notes")]
    ctx = sub.world_context("notes")
    assert ctx.apps == ["notes"] and ctx.state_schema == {"notes": START["apps"]["notes"]}
    assert ctx.templates[0]["task_id"] == "notes.SetSort" and ctx.example_tasks == ["Sort notes by title"]
    assert ctx.screens == {"notes": [{"path": "/", "states": "list"}]}
    assert "mobilegym-assert" in ctx.script_api and "templates" in ctx.model_dump()


def test_gate_admits_a_good_task_and_sends_what_to_native_emits(sub):
    rec = record(reset={"apps": ["notes"], "patches": [{"apps": {"notes": {"sort": "date"}}}]})
    result = run_gate(sub, rec)
    assert result.status == "admitted", result
    resets = [entry[1] for entry in sub.log if entry[0] == "task_reset"]
    assert len(resets) == 3 and all(r == sub.to_native(rec) for r in resets)
    assert resets[0]["synth"] == {"apps": ["notes"], "difficulty": "L2"}
    assert resets[0]["task_id"] == "synth.browser_page-notes-x" and resets[0]["instruction"] == rec.instruction
    assert [e[0] for e in sub.log].count("open") == 1 and sub.log[-1][0] == "close"


@pytest.mark.parametrize(
    "verifier,reason",
    [
        (
            {"assertions": [{"source": "os", "path": "hardware.wifi", "op": "eq", "expected": True}]},
            "untouched_not_zero",
        ),
        ({"assertions": [{"path": "notes.selectedFolderId", "op": "eq", "expected": "x"}]}, "oracle_not_one"),
        ({"assertions": [{"path": "notes.sort", "op": "changed"}]}, "probe_not_zero:wrong"),
    ],
)
def test_planted_verifiers_are_rejected(sub, verifier, reason):
    assert run_gate(sub, record(verifier=verifier)).reason == reason


def test_partial_progress_reads_as_zero(sub):
    verifier = {"assertions": [*GOOD["assertions"], {"path": "notes.notes", "op": "length_at_least", "expected": 2}]}
    probe = Probe(name="half", kind="partial", script=patch_script(sort_to("title")))
    oracle = patch_script(sort_to("title"), {"apps": {"notes": {"notes": [{"id": "n1"}, {"id": "n2"}]}}})
    rec = record(verifier=verifier, oracle=oracle, probes=[probe])
    session = sub.open("notes")
    sub.reset(session, rec)
    assert sub.run_script(session, probe.script).ok
    verdict = sub.verify(session, rec)
    assert (verdict.score, verdict.success, verdict.details["reward"]) == (0.0, False, 0.5)
    assert run_gate(sub, rec).status == "admitted"


def test_answer_from_a_script_reaches_the_judge(sub):
    verifier = {"assertions": [{"source": "answer", "op": "contains", "expected": "from js"}]}
    oracle = Script(lang="mobilegym-js", source="async () => ({answer: 'from js'})")
    probe = Probe(name="silent", kind="other", script=patch_script(sort_to("x")))
    assert run_gate(sub, record(verifier=verifier, oracle=oracle, probes=[probe])).status == "admitted"
    assert ("task_reward", {"stop_reason": "COMPLETE", "steps": 1, "answer": "from js"}) in sub.log


@pytest.mark.parametrize(
    "reset",
    [
        {"task_id": "notes.SetSort", "apps": ["notes"]},
        {"apps": ["notes"], "params": {"x": 1}},
        {"apps": ["notes"], "unknown": 1},
        {"apps": []},
        {"apps": ["x"]},
        {"task_id": "bilibili.UpdateNicknameTask"},
        {"task_id": "notes.SetSort_i0"},
    ],
)
def test_a_malformed_reset_is_rejected_once_not_retried(sub, reset):
    result = run_gate(sub, record(reset=reset))
    assert result.status == "rejected" and result.reason == "verifier_error:untouched"
    assert result.checks[0].attempts == 1 and result.checks[0].details["error"].startswith("reset:")
    assert not any(e[0] == "task_reset" for e in sub.log)


REFUSED = "POST /task/reset: 500 adapter_error: mobilegym_adapter.reset_task raised InvalidRecord: start patch 0 threw"
HOOK_FAILED = "POST /task/reset: 500 adapter_error: mobilegym_adapter.reset_task raised RuntimeError: incomplete state"


def test_a_record_the_recipe_refuses_is_the_candidates(sub):
    sub.faults["task_reset"] = [InfraAbort("BrowserPageServerError", REFUSED)]
    result = run_gate(sub, record())
    assert (result.status, result.reason, result.checks[0].attempts) == ("rejected", "verifier_error:untouched", 1)


def test_any_other_adapter_failure_is_infra(sub):
    sub.faults["task_reset"] = [InfraAbort("BrowserPageServerError", HOOK_FAILED) for _ in range(3)]
    assert run_gate(sub, record()).status == "aborted"
    sub.faults["task_reset"] = [InfraAbort("BrowserPageServerError", HOOK_FAILED)]
    assert run_gate(sub, record()).status == "admitted"


def test_infra_failures_abort_after_retries(sub):
    sub.faults["task_reset"] = [InfraAbort("BrowserPageUnreachable", "gone") for _ in range(3)]
    result = run_gate(sub, record())
    assert result.status == "aborted" and result.reason.startswith("infra:untouched:InfraError")
    assert [e[0] for e in sub.log].count("open") == 3


def test_a_verifier_the_judge_cannot_run_is_a_verifier_error(sub):
    refused = REFUSED.replace("/task/reset", "/task/reward").replace("reset_task", "reward")
    sub.faults["task_reward"] = [InfraAbort("BrowserPageServerError", refused)]
    assert run_gate(sub, record()).reason == "verifier_error:untouched"
    rec = record(verifier={"task_id": "notes.SetSort"}, reset={"task_id": "notes.SetSort"}, lang="mobilegym-judge")
    assert run_gate(sub, rec).reason == "verifier_error:untouched"


@pytest.mark.parametrize(
    "script,fault",
    [
        (Script(lang="python", source="print(1)"), None),
        (Script(lang="mobilegym-patch", source="not json"), None),
        (Script(lang="mobilegym-patch", source=json.dumps({"patches": "x"})), None),
        (Script(lang="mobilegym-js", source="() => { throw 1 }"), PageError("page_error", 422, "threw")),
    ],
)
def test_a_broken_oracle_is_rejected(sub, script, fault):
    if fault:
        sub.faults["evaluate"] = [fault]
    assert run_gate(sub, record(oracle=script)).reason == "oracle_error"


def test_infra_during_a_script_is_infra(sub):
    session = sub.open("notes")
    sub.reset(session, record())
    sub.faults["evaluate"] = [InfraAbort("BrowserPageTimeout", "slow")]
    with pytest.raises(InfraError, match="BrowserPageTimeout"):
        sub.run_script(session, patch_script(sort_to("title")))


def test_to_native_emits_recipe_records():
    sub = BrowserPageSubstrate(template="mobilegym-test")
    rec = record(
        world="bilibili",
        verifier={"task_id": "bilibili.UpdateNicknameTask", "params": {"new_name": "neo"}},
        reset={
            "task_id": "bilibili.UpdateNicknameTask",
            "task_seed": 3,
            "params": {"new_name": "neo"},
            "difficulty": "L3",
        },
        lang="mobilegym-judge",
    )
    native = sub.to_native(rec)
    assert native == {
        "task_id": "bilibili.UpdateNicknameTask",
        "task_seed": 3,
        "suite": "bilibili",
        "task_name": rec.id,
        "data_source": "cua_synth",
        "instruction": rec.instruction,
        "verifier": {"kind": "judge", "params": {"new_name": "neo"}},
        "params": {"new_name": "neo"},
        "difficulty": "L3",
    }
    other = rec.model_copy(update={"verifier": Script(lang="mobilegym-judge", source=json.dumps({"task_id": "x.Y"}))})
    with pytest.raises(ValueError, match="own template"):
        sub.to_native(other)
    with pytest.raises(ValueError, match="verifier lang"):
        sub.to_native(rec.model_copy(update={"verifier": Script(lang="js", source="{}")}))
    with pytest.raises(ValueError, match="op"):
        sub.to_native(record(verifier={"assertions": [{"op": "regex"}]}))
    with pytest.raises(ValueError, match="own family"):
        sub.to_native(rec.model_copy(update={"world_family": "notes"}))


def test_every_reset_of_a_record_samples_the_same_start():
    sub = BrowserPageSubstrate(template="mobilegym-test")
    reset = {"task_id": "bilibili.UpdateNicknameTask"}
    rec = record(world="bilibili", reset=reset, verifier={"params": {}}, lang="mobilegym-judge")
    seeds = {sub.to_native(rec)["task_seed"] for _ in range(3)}
    assert len(seeds) == 1 and isinstance(seeds.pop(), int)
    other = record(world="bilibili", reset=reset, verifier={"params": {"new_name": "x"}}, lang="mobilegym-judge")
    assert sub.to_native(other.model_copy(update={"id": "another"}))["task_seed"] != sub.to_native(rec)["task_seed"]


def test_committed_catalog_shows_real_records_for_parameter_variation():
    catalog = browser_page.load_catalog()
    worlds = catalog["worlds"]
    assert len(worlds) >= 20 and sum(len(w["templates"]) for w in worlds.values()) >= 416
    assert all(app in catalog["apps"] for w in worlds.values() for app in w["apps"])
    contacts = catalog["apps"]["wechat"]["state"]["contacts"]
    assert isinstance(contacts, list) and len(contacts) > 1 and all("name" in c for c in contacts)
    splits = {t["mobilegym_split"] for w in worlds.values() for t in w["templates"]}
    assert {"train", "test"} <= splits


def test_benchmark_test_templates_never_reach_the_generator(tmp_path):
    held = sorted(browser_page.benchmark_templates())
    assert len(held) == 256
    sub = BrowserPageSubstrate(template="mobilegym-test")
    seen = set()
    for world in sub.list_worlds():
        ctx = sub.world_context(world.id)
        ids = {t["task_id"] for t in ctx.templates}
        assert not ids & set(held) and {t["mobilegym_split"] for t in ctx.templates} <= {"train", "none"}
        held_text = {t["example"] for t in sub.catalog["worlds"][world.id]["templates"] if t["task_id"] in held} - {
            t["example"] for t in ctx.templates
        }
        prompt = json.dumps(ctx.model_dump(), ensure_ascii=False)
        assert not [text for text in held_text if text in prompt]
        seen |= ids
    assert len(seen) >= 160
    rows = [json.loads(line) for line in browser_page_catalog.TASKS.read_text().splitlines()]
    assert rows == browser_page_catalog.task_map(sub.catalog) and not {r["task_id"] for r in rows} & set(held)


@pytest.mark.parametrize("suffix", ["", "_i0"])
def test_a_record_on_a_benchmark_test_template_is_refused(suffix):
    sub = BrowserPageSubstrate(template="mobilegym-test")
    held = sorted(browser_page.benchmark_templates())[0] + suffix
    suite = held.split(".")[0]
    rec = record(verifier={"task_id": held}, reset={"task_id": held}, lang="mobilegym-judge", world=suite)
    with pytest.raises(ValueError, match="not a template of world"):
        sub.to_native(rec)


@pytest.mark.parametrize(
    "reset, verifier",
    [
        ({"apps": ["notes"], "patches": [{"apps": {"wechat": {"chats": []}}}]}, GOOD),
        (None, {"assertions": [{"path": "wechat.chats", "op": "nonempty"}], "expected_changes": ["sort"]}),
        (
            None,
            {
                "assertions": [
                    {"op": "any_of", "expected": [GOOD["assertions"][0], {"path": "sms.x", "op": "absent"}]}
                ],
                "expected_changes": ["sort"],
            },
        ),
        (None, {"assertions": GOOD["assertions"], "expected_changes": ["sort", "apps.wechat.chats"]}),
        ({"apps": ["notes", "calendar"]}, {"assertions": GOOD["assertions"], "expected_changes": ["calendar.events"]}),
        (None, {"assertions": [{"path": "", "op": "contains", "expected": {"wechat": {}}}]}),
        (None, {"assertions": [{"path": "[id=u1]", "op": "nonempty"}]}),
        (None, {"assertions": [{"source": "os", "path": "runningApps", "op": "contains", "expected": "wechat"}]}),
        ({"apps": ["notes"], "patches": [{"os": {"providers": {"sms": {}}}}]}, GOOD),
    ],
)
def test_a_record_sets_up_and_judges_only_its_worlds_apps(sub, reset, verifier):
    with pytest.raises(ValueError, match="not in world 'notes'|outside the task's apps|must start at|may read only"):
        sub.to_native(record(verifier=verifier, reset=reset))
    relative = {"assertions": GOOD["assertions"], "expected_changes": ["sort", "os.wifi", "apps.notes.notes"]}
    assert sub.to_native(record(verifier=relative))["verifier"]["expected_changes"] == relative["expected_changes"]


def test_the_runners_admitted_file_is_the_recipes_prompt_data(sub, tmp_path):
    split_file = load_or_create(tmp_path / "splits.json", sub.list_worlds())
    rec = record().model_copy(update={"split": split_file.assignments(sub.list_worlds())["notes"][1]})
    with (tmp_path / "admitted.jsonl").open("w") as out:
        emit(rec, split_file, sub, out)
    mobilegym_agent.write_data(str(tmp_path / "prompt_data"), tasks=tmp_path / "admitted.jsonl")
    (row,) = [json.loads(line) for line in (tmp_path / "prompt_data" / "admitted.jsonl").read_text().splitlines()]
    assert row["metadata"]["task"] == sub.to_native(rec)


@pytest.mark.parametrize(
    "reset, verifier",
    [
        ({"apps": ["notes"], "patches": [{"apps": 5}]}, GOOD),
        ({"apps": ["notes"], "patches": [{"dom": {}}]}, GOOD),
        (None, {"assertions": [{"op": "any_of", "expected": [5]}]}),
        (None, {"assertions": [{"op": "any_of", "expected": 5}]}),
    ],
)
def test_a_malformed_record_is_rejected_once_not_retried_as_infra(sub, reset, verifier):
    rec = record(verifier=verifier, reset=reset)
    with pytest.raises(ValueError):
        sub.to_native(rec)
    result = run_gate(sub, rec)
    assert (result.status, result.reason) == ("rejected", "verifier_error:untouched")
    assert [entry for entry in sub.log if entry[0] == "task_reset"] == []


def test_gates_run_concurrently_on_one_substrate(sub):
    verifiers = [GOOD, {"assertions": [{"path": "notes.selectedFolderId", "op": "eq", "expected": "x"}]}]
    records = [
        record(verifier=verifiers[i % 2]).model_copy(update={"id": f"browser_page-notes-{i}"}) for i in range(8)
    ]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda r: run_gate(sub, r), records))
    assert [r.status for r in results] == ["admitted", "rejected"] * 4
    assert {r.reason for r in results[1::2]} == {"oracle_not_one"}
    assert [e[0] for e in sub.log].count("open") == 8 == [e[0] for e in sub.log].count("close")


def test_a_judge_verifier_with_expected_changes_is_rejected_once(sub):
    rec = record(
        verifier={"task_id": "notes.SetSort", "expected_changes": [5]},
        reset={"task_id": "notes.SetSort"},
        lang="mobilegym-judge",
    )
    with pytest.raises(ValueError, match="expected_changes"):
        sub.to_native(rec)
    assert run_gate(sub, rec).reason == "verifier_error:untouched"
    assert not any(e[0] == "task_reset" for e in sub.log)


def test_world_context_lists_each_apps_fields_from_its_store_type_and_sample(sub):
    fields = sub.world_context("notes").state_fields["notes"]
    assert "isPrivate:boolean" in fields and "sort:string" in fields and fields.startswith("{notes:{id:string,")
    assert "state_fields" in sub.world_context("notes").script_api


def test_state_fields_are_one_compact_type_per_app_without_drafts_or_input_mirrors():
    weather = {"cities": {"*": {"aqi": "string"}, "wuhan": {"aqi": "string"}, "sanya": {"aqi": "string"}}}
    assert browser_page_fields.render(weather, ("weather",)) == "{cities:{(*|wuhan|sanya):{aqi:string}}}"
    notes = {"titleDraft": "string", "sort": '"date"|"title"', "tags": ['"a"|"b"'], "my key": "any"}
    assert browser_page_fields.render(notes, ("notes",)) == "{sort:'date'|'title',tags:('a'|'b')[],\"my key\":any}"
    quoted = {"who": '"A|B"|"Bob\'s"|"x\\ny"|"ok"|string'}
    assert browser_page_fields.render(quoted, ("t",)) == "{who:'A|B'|\"Bob's\"|\"x\\ny\"|'ok'|string}"
    ebay = {"search": {"current": {"query": "string"}, "history": [{"query": "string"}]}}
    assert browser_page_fields.render(ebay, ("ebay",)) == "{search:{history:{query:string}[]}}"


def test_every_catalog_world_fits_the_context_cap_and_shows_every_app():
    full = BrowserPageSubstrate(template="mobilegym-test")
    window = 164_096 - 40_960  # the pilot generator's context less its --max-tokens
    for world in full.list_worlds():
        ctx = full.world_context(world.id)
        assert browser_page.context_bytes(ctx) <= browser_page.CONTEXT_BYTES, world.id
        assert set(ctx.state_schema) == {a for a in ctx.apps if a in full.catalog["apps"]} and "\\u" not in ctx.shown()
        prompt = "".join(m["content"] for m in candidate_prompt(ctx, "Write one new task."))
        assert len(prompt.encode()) <= window - 10_000, world.id


def test_a_context_that_cannot_be_cut_to_the_cap_is_refused(sub, monkeypatch):
    sub.catalog["worlds"]["notes"]["templates"][0]["example"] = "x" * 4_000
    ctx = sub.world_context("notes")
    assert len(ctx.example_tasks[0]) == browser_page.TEXT_CHARS + 1 and len(ctx.templates[0]["example"]) == 401
    monkeypatch.setattr(browser_page, "CONTEXT_BYTES", 2_000)
    with pytest.raises(browser_page.ContextTooLarge, match="notes"):
        sub.world_context("notes")


def test_records_are_checked_against_every_field_after_the_context_is_cut(sub, monkeypatch):
    rows = [{"id": "n1", "title": "Old"}, {"id": "n2", "title": "Trip", "voiceSecs": 3}]
    sub.catalog["apps"]["notes"]["state"] = {"notes": rows, "sort": "date"}
    sub.fields = browser_page_fields.load(sub.catalog["apps"])
    monkeypatch.setattr(browser_page, "CONTEXT_RUNGS", ((1, 120, 400),))
    ctx = sub.world_context("notes")
    assert ctx.state_schema["notes"]["notes"] == [{"id": "n1", "title": "Old"}]
    voiced = {"assertions": [{"path": "notes.notes[id=n2].voiceSecs", "op": "eq", "expected": 4}]}
    sub.to_native(record(verifier=voiced))


@pytest.mark.parametrize(
    "reset, verifier",
    [
        (None, {"assertions": [{"path": "notes.notes[id=n1].private", "op": "eq", "expected": True}]}),
        (
            None,
            {
                "assertions": [
                    {
                        "op": "any_of",
                        "expected": [
                            {"path": "notes.notes[id=n1].private", "expected": True},
                            {"path": "notes.notes[id=n1].isPrivate", "expected": True},
                        ],
                    }
                ]
            },
        ),
        (None, {"assertions": [{"path": "notes.notes", "op": "new_contains", "expected": {"date": "2026-02-14"}}]}),
        (None, {"assertions": [{"path": "notes.notes[private=true]", "op": "absent"}]}),
        ({"apps": ["notes"], "patches": [{"apps": {"notes": {"files": [{"name": "a.txt"}]}}}]}, GOOD),
        ({"apps": ["notes"], "patches": [{"apps": {"notes": {"notes[]": {"id": "n2", "private": True}}}}]}, GOOD),
        ({"apps": ["notes"], "patches": [{"apps": {"notes": {"notes[private=true]": {"title": "x"}}}}]}, GOOD),
    ],
)
def test_a_record_naming_a_field_its_app_lacks_is_rejected_once(sub, reset, verifier):
    rec = record(verifier=verifier, reset=reset)
    with pytest.raises(ValueError, match="fields the apps do not have"):
        sub.to_native(rec)
    assert run_gate(sub, rec).reason == "verifier_error:untouched"
    assert not any(e[0] == "task_reset" for e in sub.log)
    sub.to_native(record(verifier={"assertions": [{"path": "notes.notes[id=n1].isPrivate", "expected": True}]}))
    appended = {"apps": {"notes": {"notes[]": [{"id": "n2", "title": "New"}], "notes[id=n1]": {"isPrivate": True}}}}
    sub.to_native(record(reset={"apps": ["notes"], "patches": [appended]}))


def test_an_assertion_on_a_draft_the_ui_types_into_is_rejected(sub):
    sub.catalog["worlds"]["ebay"] = {"apps": ["ebay"], "description": "ebay suite", "templates": []}
    sub.catalog["apps"]["ebay"] = {"state": {"search": {"current": {"query": ""}, "history": []}}, "screens": []}
    sub.fields = browser_page_fields.load(sub.catalog["apps"])
    typed = {"assertions": [{"path": "ebay.search.current.query", "op": "eq", "expected": "吸尘器"}]}
    parent = {"assertions": [{"path": "ebay.search", "op": "contains", "expected": {"current": {"query": "吸尘器"}}}]}
    for verifier in (typed, parent, {"assertions": [{"path": "ebay.search", "op": "changed"}]}):
        with pytest.raises(ValueError, match="draft"):
            sub.to_native(record(verifier=verifier, reset={"apps": ["ebay"]}, world="ebay"))
    searched = {"assertions": [{"path": "ebay.search.history", "op": "new_contains", "expected": {"query": "吸尘器"}}]}
    sub.to_native(record(verifier=searched, reset={"apps": ["ebay"]}, world="ebay"))


def test_an_oracle_or_probe_that_writes_a_field_its_app_lacks_is_rejected(sub):
    stray = {"apps": {"notes": {"notes": [{"id": "n1", "title": "Old"}, {"id": "n2", "title": "Trip", "date": "x"}]}}}
    assert run_gate(sub, record(oracle=patch_script(sort_to("title"), stray))).reason == "oracle_error"
    probe = Probe(name="stray", kind="wrong_value", script=patch_script(sort_to("size"), stray))
    result = run_gate(sub, record(probes=[probe]))
    assert result.reason == "probe_error:stray" and "notes.notes.[].date" in result.checks[-1].details["error"]


def test_a_patch_script_naming_a_field_its_app_lacks_is_rejected_before_it_runs(sub):
    typo = patch_script(sort_to("size"), {"apps": {"notes": {"notes[private=true]": {"title": "x"}}}})
    result = run_gate(sub, record(probes=[Probe(name="typo", kind="wrong_value", script=typo)]))
    assert result.reason == "probe_error:typo" and "notes.notes.[].private" in result.checks[-1].details["error"]


def test_a_script_that_changes_no_app_state_still_runs(sub):
    navigate = Probe(name="navigate", kind="partial", script=Script(lang="mobilegym-js", source="async () => 'noop'"))
    repeat = Probe(name="repeat", kind="partial", script=patch_script(sort_to("date")))
    assert run_gate(sub, record(probes=[navigate, repeat])).status == "admitted"


@pytest.mark.parametrize("path", ["notes.notes[].isPrivate", "notes.notes[0]", "notes.notes]"])
def test_an_assertion_path_step_the_judge_cannot_read_is_rejected(sub, path):
    with pytest.raises(ValueError, match="path step"):
        sub.to_native(record(verifier={"assertions": [{"path": path, "op": "absent"}]}))
    assert run_gate(sub, record(verifier={"assertions": [{"path": path, "op": "absent"}]})).status == "rejected"
