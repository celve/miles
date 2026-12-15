"""Design §6: the canonical change signature names a workflow, the instance key one concrete task of it, and the index
refuses a held instance and an instance past the per-workflow cap."""

import dataclasses

import pytest
from examples.experimental.cua_synth.v2 import dedup
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Cell, Evidence, Inventory
from examples.experimental.cua_synth.v2.spec import Spec

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases
from tests.fast.examples.experimental.cua_synth.v2.desktop_fixtures import FIXTURES

NOTES = Cell(
    substrate="mobilegym", family="notes", app="notes", app_name="Notes (笔记)", operation="edit",
    evidence=(Evidence(source="audit", ref="notes:x"),), added_in=1,
)  # fmt: skip
RESET = {"apps": ["notes"]}
SHOPPING = {"title": "购物清单"}  # xn_1 in the packed traces' start state
SHOPPING_CONTENT = "牛奶\n鸡蛋\n洗衣液"


@pytest.fixture(scope="module")
def start(tmp_path_factory):
    return cases.load("notes.rename", tmp_path_factory.mktemp("trace")).start


def spec(*entries: dict, instruction: str = "x") -> Spec:
    return Spec.model_validate({"app": "notes", "instruction": instruction, "entries": list(entries)})


def row(field: str, target, key=SHOPPING, **kw) -> dict:
    return {"class": "required", "path": "notes.notes", "entity": "row", "key": key, "field": field,
            "value": {"target": target}, **kw}  # fmt: skip


def new_note(title: str = "Groceries", content: str = "milk", **kw) -> list[dict]:
    return [{"class": "required", "path": "notes.notes", "entity": "new_row", "field": f, "value": {"target": v}, **kw}
            for f, v in (("title", title), ("content", content))]  # fmt: skip


def key(s: Spec, start, cell: Cell = NOTES, reset: dict = RESET) -> dedup.Key:
    return dedup.key(s, cell, reset, start, start)


def test_a_rename_to_another_title_is_another_instance_of_the_same_workflow(start):
    a, b = key(spec(row("title", "Groceries")), start), key(spec(row("title", "Errands")), start)

    assert a.signature == b.signature and a.instance != b.instance


def test_wording_and_the_authors_role_do_not_change_either_key(start):
    a = key(spec(row("title", "Groceries")), start)
    b = key(spec(row("title", "Groceries", role="whichever note"), instruction="Retitle it"), start)

    assert (a.signature, a.instance) == (b.signature, b.instance)


def test_a_row_named_by_another_natural_key_is_the_same_instance(start):
    by_title = key(spec(row("title", "Groceries")), start)
    by_title_and_content = key(spec(row("title", "Groceries", key={**SHOPPING, "content": SHOPPING_CONTENT})), start)

    assert by_title.instance == by_title_and_content.instance


def test_a_discovered_value_keys_as_the_value_it_reads(start):
    discovered = row("title", None)
    discovered["value"] = {"discovered": "apps:notes.notes[id=xn_2].title"}

    assert key(spec(discovered), start).instance == key(spec(row("title", "客户来电记录")), start).instance


def test_row_selectors_and_indices_are_canonicalized_out_of_the_signature(start):
    def tick(todo):
        return spec({"class": "required", "path": f"notes.todos[id={todo}].completed", "value": {"target": True}})

    assert dedup.workflow_steps("contacts.list.3.name") == ("contacts", "list", "*", "name")
    assert dedup.workflow_steps("notes.todos[id=xt_1].completed") == ("notes", "todos", "*", "completed")
    a, b = key(tick("xt_1"), start), key(tick("xt_2"), start)
    assert a.signature == b.signature and a.instance != b.instance


def test_two_spellings_of_one_path_are_one_workflow_and_one_instance(start):
    def view(path):
        return key(spec({"class": "required", "path": path, "value": {"target": "list"}}), start)

    plain, quoted = view("notes.settings.notesViewMode"), view('notes.settings.["notesViewMode"]')

    assert (plain.signature, plain.instance) == (quoted.signature, quoted.instance)
    assert dedup.workflow_steps('notes.["a.b"]') != dedup.workflow_steps("notes.a.b")


def test_a_field_reached_through_a_row_selector_is_the_row_entry_naming_that_row(start):
    by_key = key(spec(row("title", "Groceries")), start)
    by_selector = key(spec({"class": "required", "path": "notes.notes[id=xn_1].title", "value": {"target": "Groceries"}}),
                      start)  # fmt: skip

    assert (by_key.signature, by_key.instance) == (by_selector.signature, by_selector.instance)


def test_a_removed_row_keys_as_a_removal_of_that_row(start):
    removed = {"class": "required", "path": "notes.notes", "entity": "removed_row", "key": SHOPPING}
    a, b = key(spec(removed), start), key(spec(row("title", "Groceries")), start)

    assert a.body["signature"]["entries"] == [["apps", ("notes", "notes"), (), "removed"]]
    assert a.body["instance"]["entries"][0][2] == b.body["instance"]["entries"][0][2] == "id=xn_1"


def test_another_reset_is_another_instance(start):
    a = key(spec(row("title", "Groceries")), start)
    b = key(spec(row("title", "Groceries")), start, reset={"apps": ["notes"], "patches": [{"op": "x"}]})

    assert a.signature == b.signature and a.instance != b.instance


def test_another_field_is_another_workflow(start):
    assert key(spec(row("content", "milk")), start).signature != key(spec(row("title", "milk")), start).signature


def test_the_authors_new_row_label_and_what_repair_may_change_do_not_change_the_instance(start):
    plain = key(spec(*new_note()), start)
    labelled = key(spec(*new_note(row="the new note")), start)
    loosened = key(spec(*new_note(match="any_of", options=["milk", "Milk"])), start)

    assert plain.instance == labelled.instance == loosened.instance


@pytest.mark.parametrize(
    "entries, operation",
    [
        (new_note(), "create"),
        ([row("pinned", True)], "organize"),
        ([row("trashedAt", 1797273300000)], "delete"),
        ([row("trashedAt", None)], None),  # Restore clears trashedAt: organize by the inventory, not a delete
        ([{"class": "required", "path": "notes.notes[id=xn_1].pinned", "value": {"target": True}}], "organize"),
        ([row("title", "Groceries")], "edit"),
        ([{"class": "required", "path": "notes.settings.notesViewMode", "value": {"target": "list"}}], "settings"),
        ([row("pinned", True), row("title", "Groceries")], None),
        ([{"class": "required", "path": "notes.todos[id=xt_1].completed", "value": {"target": True}}], "edit"),
        ([{"class": "required", "path": "notes.folders", "entity": "member", "change": "removed",
           "value": {"target": "x"}}], None),
    ],
)  # fmt: skip
def test_the_operation_is_what_the_spec_alone_shows_by_the_inventorys_evidence(entries, operation, start):
    assert dedup.operation_of(spec(*entries), start) == operation


def test_the_goal_the_planner_handed_out_does_not_change_the_signature(start):
    pin, organize = spec(row("pinned", True)), NOTES.model_copy(update={"operation": "organize"})

    assert key(pin, start).signature == key(pin, start, cell=organize).signature


def test_the_index_refuses_a_held_instance_and_frees_it_on_release(start):
    index, k = dedup.Index(), key(spec(row("title", "Groceries")), start)
    index.claim("a", k)

    assert index.check("a", k) is None
    assert index.check("b", k) == "duplicate"
    assert index.check("b", k, accepted_only=True) is None
    index.accept("a")
    assert index.check("b", k, accepted_only=True) == "duplicate"
    index.release("a")
    assert index.check("b", k) is None


def test_a_workflow_takes_at_most_its_cap_of_instances(start):
    index = dedup.Index()
    for i in range(dedup.MAX_INSTANCES):
        index.claim(f"c{i}", key(spec(row("title", f"title {i}")), start))

    assert index.check("new", key(spec(row("title", "one more")), start)) == "instance_cap"
    assert index.check("new", key(spec(row("content", "one more")), start)) is None


def test_every_inventory_cell_with_evidence_has_a_row_or_a_reason_and_every_row_names_a_cell():
    cells = [c for name in ("mobilegym.json", "desktop.json") for c in Inventory.load(INVENTORY_DIR / name).cells]
    known = {(c.app, c.operation) for c in cells}
    rows = {(r.app, r.operation) for r in dedup.OPERATIONS if r.operation != dedup.EITHER}

    by_rule = {c.id for c in cells if c.substrate == "mobilegym" and c.operation == "settings" and c.app != "settings"}
    missing = [c.id for c in cells if c.evidence and (c.app, c.operation) not in rows
               and c.id not in by_rule and c.id not in dedup.WITHOUT_ROWS]  # fmt: skip
    assert missing == [] and rows <= known and set(dedup.WITHOUT_ROWS) <= {c.id for c in cells}


def required(path: str, target=None, source: str = "apps", **kw) -> dict:
    return {"class": "required", "source": source, "path": path, "value": {"target": target}, **kw}


def removed(path: str, value, source: str = "apps") -> dict:
    return required(path, value, source, entity="member", change="removed")


def added(path: str, value=None, source: str = "apps", **kw) -> dict:
    return required(path, value, source, entity="member", **kw) if value is not None else \
        required(path, "x", source, entity="new_row", field="name")  # fmt: skip


def node(field: str, target) -> dict:
    return required("fileSystem.nodes", target, "os", entity="row", key={"name": "a.jpg"}, field=field)


@pytest.mark.parametrize(
    "app, entries, operation",
    [
        ("x", [required("x.posts.new_1", {"text": "hi"}), added("x.user.postIds", "new_1")], "create"),
        ("bilibili", [required("bilibili.user.school"), required("bilibili.user.enrollmentYear")], "delete"),
        ("bilibili", [required("bilibili.user.name", "Ann")], "edit"),
        ("alipay", [removed("alipay.billSearchHistory", "rent")], "delete"),
        ("alipay", [added("alipay.transferRecords"), required("alipay.balance.total", 90)], "transact"),
        ("file_manager", [node("name", "b.jpg"), node("path", "/b.jpg")], "edit"),
        ("file_manager", [node("parentId", "f2"), node("path", "/f2/a.jpg")], "organize"),
        ("file_manager", [node("path", "/b.jpg")], None),  # a rename and a move both rewrite it
        ("sms", [added("providers.sms.conversations", source="os"),
                 added("providers.sms.messagesByConversationId.new-1", source="os")], "create"),
        ("sms", [added("providers.sms.messagesByConversationId.abc-bank", source="os")], "communicate"),
        ("reddit", [required("reddit.posts.p9", {"title": "t"}), added("reddit.user.postIds", "p9"),
                    required("reddit.user.postVotes.p9", "up")], "create"),
        ("reddit", [required("reddit.user.postVotes.my_post_1", "up")], "social"),
        ("tencent_meeting", [required("tencent_meeting.scheduledMeetings", "cancelled", entity="row",
                                      key={"title": "Weekly"}, field="status")], "delete"),
        ("settings", [required("preferences.wifi_password__Xiaomi_AX3", "x", "os")], "settings"),
        ("wechat", [added("wechat.chats[id=c1].messages")], "communicate"),
        ("wechat", [required("wechat.moments", "x", entity="new_row", field="content")], None),
    ],
)  # fmt: skip
def test_each_operation_is_read_from_the_write_its_evidence_names(app, entries, operation, start):
    s = Spec.model_validate({"app": app, "instruction": "x", "entries": entries})

    assert dedup.operation_of(s, start) == operation


LIST = '["/home/user/Documents/list.txt"]'
REPORT = '["/home/user/Documents/report.docx"]'


@pytest.mark.parametrize(
    "fixture, app, entry, operation",
    [
        ("gedit-append-save", "text_editor", required(LIST, "milk", "files", entity="member"), "edit"),
        ("gedit-grid-pref", "text_editor",
         required('["org.gnome.gedit.preferences.editor"].background-pattern', "'grid'", "gsettings"), "settings"),
        ("writer-append-docx", "writer", required(REPORT, "Draft report. Approved.", "files", entity="member"), None),
    ],
)  # fmt: skip
def test_a_desktop_task_is_classified_only_where_the_desktop_inventory_has_evidence(fixture, app, entry, operation):
    s = Spec.model_validate({"app": app, "instruction": "x", "entries": [entry]})

    assert dedup.operation_of(s, Trace.load(FIXTURES / fixture).start) == operation


GEDIT = Cell(substrate="desktop", family="text_editor", app="text_editor", app_name="gedit", operation="edit",
             evidence=(Evidence(source="audit", ref="gedit"),), added_in=2)  # fmt: skip


def with_file(bundle: Bundle, path: str, text: str) -> Bundle:
    return dataclasses.replace(bundle, sources={**bundle.sources, "files": {**bundle.sources["files"], path: text}})


def milk(path: str = "/home/user/Documents/list.txt") -> Spec:
    return Spec.model_validate({"app": "text_editor", "instruction": 'Add "milk" and save it.', "entries": [
        required(f'["{path}"]', "milk", "files", entity="member")], "literals": [{"text": "milk", "entry": 0}]})  # fmt: skip


def test_a_desktop_line_added_in_another_place_is_another_instance_of_the_same_workflow():
    trace = Trace.load(FIXTURES / "gedit-append-save")
    first = with_file(trace.last, "/home/user/Documents/list.txt", "milk\neggs\n")
    at_end = dedup.key(milk(), GEDIT, trace.record.get("reset"), trace.start, trace.last)
    at_start = dedup.key(milk(), GEDIT, trace.record.get("reset"), trace.start, first)

    assert at_end.signature == at_start.signature and at_end.instance != at_start.instance


def test_which_document_a_task_edits_is_its_instance_not_its_workflow():
    trace = Trace.load(FIXTURES / "gedit-append-save")
    other = "/home/user/Documents/todo.txt"
    renamed = with_file(trace.last, other, "eggs\nmilk\n")
    a = dedup.key(milk(), GEDIT, trace.record.get("reset"), trace.start, trace.last)
    b = dedup.key(milk(other), GEDIT, trace.record.get("reset"), trace.start, renamed)

    assert a.signature == b.signature and a.instance != b.instance


CAPTURED = {"notes.create": "create", "notes.rename": "edit", "notes.list_view": "settings",
            "notes.list_view_and_count": "settings", "notes.todo_done": "edit", "gallery.favorite": "organize",
            "clock.enable_alarm": "edit", "clock.disable_alarm": "edit", "settings.bluetooth_off": "settings",
            "contacts.star": "organize"}  # fmt: skip


@pytest.mark.parametrize("name", sorted(cases.CASES))
def test_every_captured_task_is_classified_as_the_operation_its_app_writes(name, tmp_path):
    app, reply, _ = cases.CASES[name]
    trace = cases.load(name, tmp_path)

    assert dedup.operation_of(Spec.from_reply(reply, app=app), trace.start) == CAPTURED[name]


def test_a_bare_document_path_is_the_same_document_as_its_bracketed_spelling():
    trace = Trace.load(FIXTURES / "gedit-append-save")
    bare = Spec.model_validate({**milk().model_dump(by_alias=True), "entries": [
        required("/home/user/Documents/list.txt", "milk", "files", entity="member")]})  # fmt: skip
    a, b = (dedup.key(s, GEDIT, None, trace.start, trace.last) for s in (milk(), bare))

    assert (a.signature, a.instance) == (b.signature, b.instance)
