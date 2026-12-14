"""Design §6: the canonical change signature names a workflow, the instance key one concrete task of it, and the index
refuses a held instance and an instance past the per-workflow cap."""

import pytest
from examples.experimental.cua_synth.v2 import dedup
from examples.experimental.cua_synth.v2.inventory import Cell, Evidence
from examples.experimental.cua_synth.v2.spec import Spec

NOTES = Cell(
    substrate="mobilegym", family="notes", app="notes", app_name="Notes (笔记)", operation="edit",
    evidence=(Evidence(source="audit", ref="notes:x"),), added_in=1,
)  # fmt: skip
RESET = {"apps": ["notes"]}


def rename(title: str, note: str = "购物清单", role: str = "the note the user names") -> Spec:
    entry = {"class": "required", "path": "notes.notes", "entity": "row", "key": {"title": note}, "field": "title",
             "role": role, "value": {"target": title}}  # fmt: skip
    return Spec.model_validate({"app": "notes", "instruction": f"Rename {note} to {title}", "entries": [entry]})


def tick(todo_id: str) -> Spec:
    entry = {"class": "required", "path": f"notes.todos[id={todo_id}].completed", "value": {"target": True}}
    return Spec.model_validate({"app": "notes", "instruction": "Tick it off", "entries": [entry]})


def test_a_rename_to_another_title_is_another_instance_of_the_same_workflow():
    a, b = dedup.key(rename("Groceries"), NOTES, RESET), dedup.key(rename("Errands"), NOTES, RESET)

    assert a.signature == b.signature and a.instance != b.instance


def test_wording_and_the_authors_role_do_not_change_either_key():
    a = dedup.key(rename("Groceries"), NOTES, RESET)
    b = dedup.key(rename("Groceries", role="whichever note").model_copy(update={"instruction": "Retitle it"}), NOTES,
                  RESET)  # fmt: skip

    assert (a.signature, a.instance) == (b.signature, b.instance)


def test_row_selectors_and_indices_are_canonicalized_out_of_the_signature():
    a, b = dedup.key(tick("xt_1"), NOTES, RESET), dedup.key(tick("xt_2"), NOTES, RESET)

    assert dedup.canonical_path("contacts.list.3.name") == "contacts.list.*.name"
    assert dedup.canonical_path("notes.todos[id=xt_1].completed") == "notes.todos[*].completed"
    assert a.signature == b.signature and a.instance != b.instance


def test_another_reset_is_another_instance():
    a = dedup.key(rename("Groceries"), NOTES, RESET)
    b = dedup.key(rename("Groceries"), NOTES, {"apps": ["notes"], "patches": [{"op": "x"}]})

    assert a.signature == b.signature and a.instance != b.instance


def test_another_field_or_change_kind_is_another_workflow():
    content = rename("Groceries").model_copy(deep=True)
    content.entries[0].field = "content"

    assert dedup.key(content, NOTES, RESET).signature != dedup.key(rename("Groceries"), NOTES, RESET).signature


@pytest.mark.parametrize(
    "entries, operation",
    [
        ([{"class": "required", "path": "notes.settings.notesViewMode", "value": {"target": "list"}}], "settings"),
        ([{"class": "required", "path": "contacts.blocked", "entity": "member", "change": "removed",
           "value": {"target": "x"}}], "delete"),
        ([{"class": "required", "path": "notes.notes", "entity": "new_row", "field": "title", "value": {"target": "a"}}],
         None),
        ([{"class": "required", "path": "notes.settings.notesViewMode", "value": {"target": "list"}},
          {"class": "required", "path": "notes.notes", "entity": "new_row", "field": "title",
           "value": {"target": "a"}}], None),
        ([{"class": "required", "path": "notes.todos[id=xt_1].completed", "value": {"target": True}}], None),
    ],
)  # fmt: skip
def test_the_operation_is_what_the_spec_alone_shows(entries, operation):
    spec = Spec.model_validate({"app": "notes", "instruction": "x", "entries": entries})

    assert dedup.operation_of(spec) == operation


def test_the_goal_the_planner_handed_out_does_not_change_the_signature():
    organize = NOTES.model_copy(update={"operation": "organize"})
    pin = rename("Groceries").model_copy(deep=True)
    pin.entries[0].field, pin.entries[0].value.target = "pinned", True

    assert dedup.key(pin, NOTES, RESET).signature == dedup.key(pin, organize, RESET).signature


def test_the_authors_new_row_label_and_what_repair_may_change_do_not_change_the_instance():
    def note(row: str = "", match: str = "exact", options: tuple = ()) -> Spec:
        entries = [{"class": "required", "path": "notes.notes", "entity": "new_row", "row": row, "field": field,
                    "value": {"target": value}, "match": match, "options": list(options)}
                   for field, value in (("title", "Groceries"), ("content", "milk"))]  # fmt: skip
        return Spec.model_validate({"app": "notes", "instruction": "Add it", "entries": entries})

    keys = {
        dedup.key(s, NOTES, RESET).instance
        for s in (note(), note("the new note"), note(match="any_of", options=("b", "a")))
    }

    assert len(keys) == 1


def test_the_index_refuses_a_held_instance_and_frees_it_on_release():
    index, k = dedup.Index(), dedup.key(rename("Groceries"), NOTES, RESET)
    index.claim("a", k)

    assert index.check("a", k) is None
    assert index.check("b", k) == "duplicate"
    assert index.check("b", k, accepted_only=True) is None
    index.accept("a")
    assert index.check("b", k, accepted_only=True) == "duplicate"
    index.release("a")
    assert index.check("b", k) is None


def test_a_workflow_takes_at_most_its_cap_of_instances():
    index = dedup.Index()
    for i in range(dedup.MAX_INSTANCES):
        index.claim(f"c{i}", dedup.key(rename(f"title {i}"), NOTES, RESET))

    assert index.check("new", dedup.key(rename("one more"), NOTES, RESET)) == "instance_cap"
    assert index.check("new", dedup.key(tick("xt_1"), NOTES, RESET)) is None
