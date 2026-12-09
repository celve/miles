"""The browser-page substrate against a fake page server whose judge is the recipe's own assertion code."""

import contextlib
import copy
import json
from types import SimpleNamespace

import pytest

from examples.experimental.browser_page.page_client import PageError
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_synth
from examples.experimental.cua_synth.adapters import browser_page, browser_page_catalog
from examples.experimental.cua_synth.adapters.browser_page import BrowserPageSubstrate, native_task
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.substrate import InfraError
from miles.rollout.agentic.errors import InfraAbort

START = {"apps": {"notes": {"notes": [{"id": "n1", "title": "Old"}], "sort": "date"}}, "os": {"wifi": True}}
CATALOG = {
    "version": 1,
    "worlds": {
        "notes": {
            "apps": ["notes"],
            "description": "notes suite",
            "templates": [{"task_id": "notes.SetSort", "example": "Sort notes by title", "parameters": {}}],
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


def record(verifier=GOOD, reset=None, oracle=None, probes=None, lang="mobilegym-assert") -> TaskRecord:
    return TaskRecord(
        id="browser_page-notes-x",
        substrate="browser_page",
        world_id="notes",
        world_family="notes",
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
        self._fault("task_reset")
        self.log.append(("task_reset", task))
        self.state = copy.deepcopy(START)
        for patch in task.get("patches", []):
            _merge(self.state, patch)
        self.init = copy.deepcopy(self.state)
        return {"task_id": task["task_id"], "instruction": task.get("instruction")}

    async def evaluate(self, expression, arg=None, *, timeout_ms=None):
        self._fault("evaluate")
        self.log.append(("evaluate", expression))
        if expression == browser_page.SET_STATE_JS:
            _merge(self.state, arg["patch"])
            return None
        return {"answer": "from js"}

    async def task_reward(self, task):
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
        checks = [mobilegym_synth.assertion_check(a, judged) for a in verifier["assertions"]]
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
    assert len(resets) == 3 and all(r == native_task(rec) for r in resets)
    assert resets[0]["synth"] == {"apps": ["notes"], "difficulty": "L2"}
    assert resets[0]["task_id"] == "synth.browser_page-notes-x" and resets[0]["instruction"] == rec.instruction
    assert [e[0] for e in sub.log].count("open") == 1 and sub.log[-1][0] == "close"


@pytest.mark.parametrize(
    "verifier,reason",
    [
        ({"assertions": [{"source": "os", "path": "wifi", "op": "eq", "expected": True}]}, "untouched_not_zero"),
        ({"assertions": [{"path": "notes.missing", "op": "eq", "expected": 1}]}, "oracle_not_one"),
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
    ],
)
def test_a_malformed_reset_is_rejected_once_not_retried(sub, reset):
    result = run_gate(sub, record(reset=reset))
    assert result.status == "rejected" and result.reason == "verifier_error:untouched"
    assert result.checks[0].attempts == 1 and result.checks[0].details["error"].startswith("reset:")
    assert not any(e[0] == "task_reset" for e in sub.log)


def test_an_adapter_error_on_task_reset_is_the_candidates(sub):
    sub.faults["task_reset"] = [
        InfraAbort("BrowserPageServerError", "POST /task/reset: 500 adapter_error: no such app")
    ]
    result = run_gate(sub, record())
    assert (result.status, result.reason, result.checks[0].attempts) == ("rejected", "verifier_error:untouched", 1)


def test_infra_failures_abort_after_retries(sub):
    sub.faults["task_reset"] = [InfraAbort("BrowserPageUnreachable", "gone") for _ in range(3)]
    result = run_gate(sub, record())
    assert result.status == "aborted" and result.reason.startswith("infra:untouched:InfraError")
    assert [e[0] for e in sub.log].count("open") == 3


def test_a_verifier_the_judge_cannot_run_is_a_verifier_error(sub):
    sub.faults["task_reward"] = [InfraAbort("BrowserPageServerError", "POST /task/reward: 500 adapter_error: boom")]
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
    rec = record(
        verifier={"task_id": "bilibili.UpdateNicknameTask", "params": {"new_name": "neo"}},
        reset={
            "task_id": "bilibili.UpdateNicknameTask",
            "task_seed": 3,
            "params": {"new_name": "neo"},
            "difficulty": "L3",
        },
        lang="mobilegym-judge",
    )
    native = native_task(rec)
    assert native == {
        "task_id": "bilibili.UpdateNicknameTask",
        "task_seed": 3,
        "suite": "notes",
        "task_name": rec.id,
        "data_source": "cua_synth",
        "instruction": rec.instruction,
        "verifier": {"kind": "judge", "params": {"new_name": "neo"}},
        "params": {"new_name": "neo"},
        "difficulty": "L3",
    }
    other = rec.model_copy(update={"verifier": Script(lang="mobilegym-judge", source=json.dumps({"task_id": "x.Y"}))})
    with pytest.raises(ValueError, match="own template"):
        native_task(other)
    with pytest.raises(ValueError, match="verifier lang"):
        native_task(rec.model_copy(update={"verifier": Script(lang="js", source="{}")}))
    bad_assert = record(verifier={"assertions": [{"op": "regex"}]})
    with pytest.raises(ValueError, match="op"):
        native_task(bad_assert)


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


def test_a_record_on_a_benchmark_test_template_is_refused():
    held = sorted(browser_page.benchmark_templates())[0]
    rec = record(verifier={"task_id": held}, reset={"task_id": held}, lang="mobilegym-judge")
    with pytest.raises(ValueError, match="benchmark test template"):
        native_task(rec)
