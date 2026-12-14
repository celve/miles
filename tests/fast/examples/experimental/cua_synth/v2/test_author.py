"""Design §3 S3: the author call sees the cell, actions, material diff and key frames of a real trace, goes through
``Generator.ask`` under stage ``author`` with its full prompt and reply logged, and is refused when its spec does not
compile."""

import json

import pytest
from examples.experimental.cua_synth.calls import CallLog, read_calls
from examples.experimental.cua_synth.generator import Completion, CostLedger, Generator
from examples.experimental.cua_synth.v2.author import app_of, author, key_frames, messages
from examples.experimental.cua_synth.v2.planner import CellBrief
from examples.experimental.cua_synth.v2.spec import SpecError

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases

PNG = b"\x89PNG\r\n\x1a\nfake"


class FixtureClient:
    """A chat endpoint that answers every call with one fixed reply."""

    model = "fixture-author"

    def __init__(self, reply: str):
        self.reply, self.seen = reply, []

    def complete(self, messages):
        self.seen.append(messages)
        return Completion(text=self.reply, prompt_tokens=10, completion_tokens=5, raw="{}", status=200)


def brief(app="notes", operation="create"):
    return CellBrief(
        try_id="t1", cell_id=f"mobilegym/mobilegym/{app}/{operation}", wording=f"in {app}, {operation} something",
        memory=(), value_seeds=(), depth_target=2,
    )  # fmt: skip


def written(trace_id, tmp_path, pngs=True):
    trace_dir = cases.write_trace(trace_id, tmp_path / trace_id)
    if pngs:
        (trace_dir / "frames").mkdir(exist_ok=True)
        for frame in range(8):
            (trace_dir / "frames" / f"{frame}.png").write_bytes(PNG)
    return trace_dir


def test_a_fixture_reply_becomes_the_spec_and_the_call_is_logged_as_author(tmp_path):
    app, reply, _ = cases.CASES["notes.create"]
    client = FixtureClient("Here it is:\n" + reply.model_dump_json(by_alias=True))
    log = CallLog(tmp_path / "calls.jsonl")
    trace_dir = written("notes.create", tmp_path)

    spec = author(Generator(client, CostLedger(), log), trace_dir, cases.masks(app), brief(), call_id="c1")
    log.close()

    assert spec.app == "notes" and spec.instruction == reply.instruction
    assert [e.field for e in spec.required()] == ["title", "content"]
    (call,) = read_calls(tmp_path / "calls.jsonl")
    assert (call.stage, call.call_id, call.error) == ("author", "c1", None)
    assert call.context["cell_id"] == "mobilegym/mobilegym/notes/create" and call.reply == client.reply


def test_the_prompt_holds_the_cell_the_actions_the_material_diff_and_the_key_frames(tmp_path):
    trace_dir = written("notes.create", tmp_path)
    trace = cases.load("notes.create", tmp_path / "again")

    system, user = messages(trace, trace_dir, cases.masks("notes"), brief())

    body = json.loads(user["content"][0]["text"])
    assert body["cell"] == {"id": "mobilegym/mobilegym/notes/create", "operation": "in notes, create something"}
    assert [a["name"] for a in body["actions"]] == ["click", "click", "type", "click", "type", "click"]
    assert [(c["source"], c["kind"]) for c in body["changes"]] == [("apps", "added")]
    assert body["changes"][0]["after"]["title"] == "Groceries"
    images = [p for p in user["content"] if p["type"] == "image_url"]
    assert len(images) == len(key_frames(trace, cases.masks("notes"))) >= 2
    assert images[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "forbidden" in system["content"]


def test_a_volatile_change_never_reaches_the_prompt(tmp_path):
    trace = cases.load("clock.enable_alarm", tmp_path)

    _, user = messages(trace, tmp_path / "clock.enable_alarm", cases.masks("clock"), brief("clock", "toggle"))

    paths = [c["path"] for c in json.loads(user["content"][0]["text"])["changes"]]
    assert paths == ["clock.alarms[id=a2].enabled", 'services.alarm_manager.alarms["com.android.deskclock:a2"]']


def test_key_frames_are_the_first_each_that_changed_the_diff_and_the_last(tmp_path):
    trace = cases.load("notes.create", tmp_path)

    # the row appears when step 3 types its title, step 5 types its text, and step 6 is the last
    assert key_frames(trace, cases.masks("notes")) == [0, 3, 5, 6]


def test_a_reply_that_does_not_compile_is_refused_and_logged_with_its_error(tmp_path):
    bad = cases.reply("Tick it", [{"class": "required", "path": "notes.todos", "entity": "row",
                                   "key": {"text": "nobody"}, "field": "completed", "value": {"target": True}}])  # fmt: skip
    log = CallLog(tmp_path / "calls.jsonl")

    with pytest.raises(SpecError, match="selects 0 rows"):
        author(Generator(FixtureClient(bad.model_dump_json(by_alias=True)), CostLedger(), log),
               written("notes.todo_done", tmp_path, pngs=False), cases.masks("notes"), brief())  # fmt: skip
    log.close()

    (call,) = read_calls(tmp_path / "calls.jsonl")
    assert call.stage == "author" and "SpecError" in call.error


def test_app_of_reads_the_planners_cell_id():
    assert app_of("mobilegym/mobilegym/gallery/favorite") == "gallery"
    with pytest.raises(ValueError):
        app_of("gallery/favorite")
