"""Design §3 S3: the author call sees the cell, actions, material diff and key frames of a real trace, goes through
``Generator.ask`` under stage ``author`` with its full prompt and reply logged, and is refused when its spec does not
compile."""

import json

import pytest
from examples.experimental.cua_synth.calls import CallLog, read_calls
from examples.experimental.cua_synth.generator import Completion, CostLedger, Generator
from examples.experimental.cua_synth.v2 import author as author_module
from examples.experimental.cua_synth.v2.author import _row_key, app_of, author, key_frames, messages
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.diff import diff
from examples.experimental.cua_synth.v2.planner import CellBrief
from examples.experimental.cua_synth.v2.spec import SpecError

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases

PNG = b"\x89PNG\r\n\x1a\nfake"


class FixtureClient:
    """A chat endpoint that answers each call with the next reply, the last one repeated."""

    model = "fixture-author"

    def __init__(self, *replies: str):
        self.replies, self.seen = list(replies), []

    @property
    def reply(self) -> str:
        return self.replies[0]

    def complete(self, messages):
        self.seen.append(messages)
        text = self.replies[min(len(self.seen), len(self.replies)) - 1]
        return Completion(text=text, prompt_tokens=10, completion_tokens=5, raw="{}", status=200)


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

    calls = read_calls(tmp_path / "calls.jsonl")
    assert [(c.stage, c.context["attempt"]) for c in calls] == [("author", 0), ("author", 1), ("author", 2)]
    assert all("SpecError" in c.error for c in calls)


BAD_TODO = cases.reply("Tick it", [{"class": "required", "path": "notes.todos", "entity": "row", "key": {"text": "nobody"},
                                    "field": "completed", "value": {"target": True}}])  # fmt: skip


@pytest.mark.parametrize("first", [BAD_TODO.model_dump_json(by_alias=True), "I could not find a task."],
                         ids=["refused", "unparsed"])  # fmt: skip
def test_a_refused_or_unparsed_reply_is_asked_again_with_why(first, tmp_path):
    app, good, _ = cases.CASES["notes.todo_done"]
    client = FixtureClient(first, good.model_dump_json(by_alias=True))
    log = CallLog(tmp_path / "calls.jsonl")

    spec = author(Generator(client, CostLedger(), log), written("notes.todo_done", tmp_path, pngs=False),
                  cases.masks(app), brief(), call_id="c1")  # fmt: skip
    log.close()

    assert spec.instruction == good.instruction
    calls = read_calls(tmp_path / "calls.jsonl")
    assert [(c.context["attempt"], c.error is None) for c in calls] == [(0, False), (1, True)]
    assert calls[0].call_id == "c1"
    retry = client.seen[1]
    assert retry[-2] == {"role": "assistant", "content": retry[-2]["content"]} and "refused" in retry[-1]["content"]
    assert ("selects 0 rows" if first.startswith("{") else "InvalidCandidate") in retry[-1]["content"]


def test_a_reply_whose_task_record_is_refused_is_asked_again(tmp_path):
    app, good, _ = cases.CASES["notes.todo_done"]
    bad = good.model_dump(by_alias=True)
    bad["entries"][0]["path"] = 'notes["todos"]'
    client = FixtureClient(json.dumps(bad, ensure_ascii=False), good.model_dump_json(by_alias=True))
    log = CallLog(tmp_path / "calls.jsonl")

    spec = author(Generator(client, CostLedger(), log), written("notes.todo_done", tmp_path, pngs=False),
                  cases.masks(app), brief())  # fmt: skip
    log.close()

    assert spec.entries[0].path == "notes.todos"
    calls = read_calls(tmp_path / "calls.jsonl")
    assert [(c.context["attempt"], c.error is None) for c in calls] == [(0, False), (1, True)]
    assert "is not a key, a row selector" in client.seen[1][-1]["content"]


def test_a_change_to_a_row_named_by_its_generated_id_gives_the_rows_natural_key(tmp_path):
    trace = cases.load("notes.todo_done", tmp_path)

    _, user = messages(trace, tmp_path / "notes.todo_done", cases.masks("notes"), brief("notes", "edit"))

    changes = json.loads(user["content"][0]["text"])["changes"]
    assert [(c["path"], c["row_key"]) for c in changes] == [
        ("notes.todos[id=xt_1].completed", {"text": "明天去车站"}),
        ("notes.todos[id=xt_1].updatedAt", {"text": "明天去车站"}),
    ]


def test_an_sms_thread_is_hinted_by_its_sender_the_name_on_screen_not_its_phone_number():
    rows = [{"id": "huawei-cloud", "sender": "华为云", "phoneNumber": "95533", "isUnread": True},
            {"id": "china-telecom", "sender": "中国电信", "phoneNumber": "10000", "isUnread": True}]  # fmt: skip
    start, end = (
        Bundle("mobilegym", kind, {"apps": {}, "os": {"providers": {"sms": {"conversations": r}}}, "route": {}}, step)
        for kind, r, step in (("start", rows, 0), ("end", [{**rows[0], "isUnread": False}, rows[1]], 1))
    )

    (change,) = diff(start, end)

    assert _row_key(change, start) == {"row_key": {"sender": "华为云"}}


def test_a_removed_row_gives_its_natural_key_and_the_prompt_says_how_to_remove_it(tmp_path):
    trace = cases.load("gallery.delete", tmp_path, fixture=cases.GALLERY_DELETE)

    system, user = messages(trace, tmp_path / "gallery.delete", cases.masks("gallery"), brief("gallery", "delete"))

    (change,) = json.loads(user["content"][0]["text"])["changes"]
    assert (change["kind"], change["row_key"]) == ("removed", {"name": "IMG_20260320_yiheyuan_wanshoushan.jpg"})
    assert '"removed_row"' in system["content"]


def test_app_of_reads_the_planners_cell_id():
    assert app_of("mobilegym/mobilegym/gallery/favorite") == "gallery"
    with pytest.raises(ValueError):
        app_of("gallery/favorite")


def test_a_reply_quoting_an_id_no_screen_shows_is_asked_again(tmp_path, monkeypatch):
    app, good, _ = cases.CASES["notes.todo_done"]
    hidden = good.model_copy(update={"instruction": good.instruction + ' (id "td_9")'})
    monkeypatch.setattr(
        author_module, "quoted_ids", lambda spec, start, end: ["td_9"] if "td_9" in spec.instruction else []
    )
    client = FixtureClient(hidden.model_dump_json(by_alias=True), good.model_dump_json(by_alias=True))
    log = CallLog(tmp_path / "calls.jsonl")

    spec = author(Generator(client, CostLedger(), log), written("notes.todo_done", tmp_path, pngs=False),
                  cases.masks(app), brief())  # fmt: skip
    log.close()

    assert spec.instruction == good.instruction
    assert "an internal id no screen shows: name the item by what the screen shows" in client.seen[1][-1]["content"]
