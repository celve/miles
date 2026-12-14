"""Design §6: the inventory is versioned, grows only by a new version, and its MobileGym cells come from the app's
UI (templates, screens, handlers), not from verifier keys."""

import pytest

from examples.experimental.cua_synth.v2 import derive_mobilegym as derive
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Cell, Evidence, Inventory
from examples.experimental.cua_synth.v2.stub_desktop import stub


def _cell(op: str = "create", **kw) -> Cell:
    fields = {"evidence": (Evidence(source="audit", ref="notes:x"),), "added_in": 1, **kw}
    return Cell(substrate="mobilegym", family="notes", app="notes", app_name="Notes", operation=op, **fields)


def test_adding_a_cell_makes_the_next_version_and_logs_why(tmp_path):
    v1 = Inventory(substrate="mobilegym", version=1, cells=(_cell(),))
    v2 = v1.with_cell(_cell("delete", added_in=7), reason="reached by t@0")
    assert (v1.version, len(v1.cells)) == (1, 1)
    assert v2.version == 2 and v2.cell("mobilegym/notes/notes/delete").added_in == 2
    assert v2.history[-1].added == ("mobilegym/notes/notes/delete",) and v2.history[-1].reason == "reached by t@0"
    assert v1.digest() != v2.digest()
    v2.save(tmp_path / "i.json")
    assert Inventory.load(tmp_path / "i.json") == v2


def test_a_listed_cell_is_not_added_again():
    v1 = Inventory(substrate="mobilegym", version=1, cells=(_cell(),))
    with pytest.raises(ValueError, match="already in version 1"):
        v1.with_cell(_cell(), reason="x")


def test_a_provisional_cell_is_demonstrated_in_the_next_version():
    v1 = Inventory(substrate="mobilegym", version=1, cells=(_cell(basis="provisional", evidence=()),))
    v2 = v1.demonstrated("mobilegym/notes/notes/create", Evidence(source="explorer", ref="t@0"), reason="probe")
    assert v2.version == 2 and v2.cells[0].basis == "demonstrated"
    assert v2.history[-1].demonstrated == ("mobilegym/notes/notes/create",)


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"version": 2}, "history must log every version"),
        ({"cells": (_cell(), _cell())}, "listed twice"),
        ({"cells": (_cell(added_in=3),)}, "added after version 1"),
        ({"substrate": "desktop"}, "another substrate"),
    ],
)
def test_an_inconsistent_inventory_is_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        Inventory(**{"substrate": "mobilegym", "version": 1, "cells": (_cell(),), **bad})


def test_a_demonstrated_cell_needs_evidence():
    with pytest.raises(ValueError, match="needs evidence"):
        _cell(evidence=())


def test_template_names_map_by_their_leading_verbs_and_switches_go_by_their_keys():
    assert derive.template_operations("CreateFolderAndMoveNote", "notes", settings_keys=False) == {
        "create",
        "organize",
    }
    assert derive.template_operations("ChangeViewMode", "notes", settings_keys=True) == {"settings"}
    assert derive.template_operations("ToggleAlarm", "clock", settings_keys=False) == {"edit"}
    assert derive.template_operations("DeleteSeededOwnPost", "reddit", settings_keys=False) == {"delete"}
    assert derive.template_operations("Reddit_UpvoteAnyComment", "reddit", settings_keys=False) == {"social"}
    assert derive.template_operations("ConfigureLanguageAndFastPay", "alipay", settings_keys=True) == {"settings"}


def test_handler_names_propose_operations_and_gestures_propose_nothing():
    assert derive.name_operations("BatchDelete") == {"delete"}
    assert derive.name_operations("ToggleFavorite") == {"organize"}
    assert derive.name_operations("PointerMove") == set()


def test_screen_words_map_to_operations_and_keypads_evidence_nothing():
    assert derive.screen_operations("contact.new.open", "新建联系人") == {"create"}
    assert derive.screen_operations("gallery.photo.modal.rename", "图片预览页 - 重命名弹窗") == {"edit"}
    assert derive.screen_operations("transferPassword.keypad.delete", "删除") == set()


def test_navigation_entries_read_through_nested_braces():
    text = """uiStates: [
        { id: 'gallery.photo.modal.rename', search: { modal: 'rename' }, description: '重命名弹窗' },
      ],
      transitions: [{
        id: 'contact.new.open',
        search: {},
        params: {},
        label: '新建联系人',
      }]"""
    assert derive.nav_entries(text) == [
        ("gallery.photo.modal.rename", "重命名弹窗"),
        ("contact.new.open", "新建联系人"),
    ]


def _template(task_id, split="train", objective="operate", apps=("notes",), criteria=None, changes=()):
    return {
        "task_id": task_id,
        "mobilegym_split": split,
        "objective": objective,
        "apps": list(apps),
        "criteria": criteria,
        "expected_changes": list(changes),
    }


def test_templates_left_out_are_test_split_queries_cross_app_and_route_only():
    catalog = {
        "worlds": {
            "notes": {
                "templates": [
                    _template("notes.CreateNewNote"),
                    _template("notes.DeleteTodo", split="test"),
                    _template("notes.CountNotes", objective="query"),
                    _template("notes.ShareNoteToWechat", apps=("notes", "wechat")),
                    _template("notes.OpenTrash", criteria={"route": "/trash"}),
                    _template("notes.ChangeViewMode", criteria={"settings.notesViewMode": "{mode}"}),
                ]
            }
        }
    }
    found, left = derive.template_evidence(catalog)
    assert {k: sorted(e.ref for e in v) for k, v in found.items()} == {
        ("notes", "create"): ["notes.CreateNewNote"],
        ("notes", "settings"): ["notes.ChangeViewMode"],
    }
    assert left == {
        "benchmark test split": ["notes.DeleteTodo"],
        "cross-app (deferred)": ["notes.ShareNoteToWechat"],
        "query (deferred)": ["notes.CountNotes"],
        "route only": ["notes.OpenTrash"],
    }


def _source(tmp_path):
    app = tmp_path / "system" / "Notes"
    app.mkdir(parents=True)
    (app / "manifest.ts").write_text("id: 'notes',\n  displayName: '笔记',\n  displayNameEn: 'Notes',")
    (app / "navigation.declaration.ts").write_text("{ id: 'notes.trash', description: '回收站' }")
    (app / "NotesApp.tsx").write_text("const handleDeleteNote = () => store.remove(id);")
    return tmp_path


CATALOG = {"apps": {"notes": {}}, "worlds": {"notes": {"templates": [_template("notes.CreateNewNote")]}}}


def test_a_proposal_enters_the_inventory_only_through_a_keep_verdict(tmp_path):
    src = _source(tmp_path)
    assert derive.audit_todo(CATALOG, src) == {
        "notes/delete": ["handler system/Notes/NotesApp.tsx:handleDeleteNote"],
        "notes/organize": ["screen notes:notes.trash"],
    }
    audit = [
        {
            "cell": "notes/delete",
            "verdict": "keep",
            "source": "system/Notes/NotesApp.tsx:1",
            "change": "removes a note",
        },
        {"cell": "notes/organize", "verdict": "drop", "source": "notes:notes.trash", "change": "opens a page"},
    ]
    inv = derive.derive(CATALOG, src, audit)
    assert {c.operation: [e.source for e in c.evidence] for c in inv.cells} == {
        "create": ["template"],
        "delete": ["audit"],
    }
    assert inv.cells[0].app_name == "Notes (笔记)"


def test_derivation_stops_on_an_unaudited_proposal_or_a_stale_verdict(tmp_path):
    src = _source(tmp_path)
    with pytest.raises(ValueError, match="no audit verdict: \\['notes/organize'\\]"):
        derive.derive(CATALOG, src, [{"cell": "notes/delete", "verdict": "drop", "source": "x", "change": "x"}])
    stale = [
        {"cell": f"notes/{op}", "verdict": "drop", "source": "x", "change": "x"}
        for op in ("delete", "organize", "edit")
    ]
    with pytest.raises(ValueError, match="nothing proposes: \\['notes/edit'\\]"):
        derive.derive(CATALOG, src, stale)


def test_the_committed_mobilegym_inventory_rests_on_templates_and_audited_source():
    inv = Inventory.load(INVENTORY_DIR / "mobilegym.json")
    assert inv.substrate == "mobilegym" and inv.version == 1
    assert all(c.family == c.app and c.basis == "demonstrated" for c in inv.cells)
    assert all({e.source for e in c.evidence} <= {"template", "audit"} and c.evidence for c in inv.cells)
    assert "mobilegym/gallery/gallery/create" not in {c.id for c in inv.cells}
    assert not {c.app for c in inv.cells} & derive.NOT_USER_APPS
    test_split = {
        t["task_id"] for w in _catalog()["worlds"].values() for t in w["templates"] if t["mobilegym_split"] == "test"
    }
    assert not {e.ref for c in inv.cells for e in c.evidence if e.source == "template"} & test_split


def _catalog() -> dict:
    import json

    return json.loads(derive.CATALOG.read_text())


def test_the_committed_desktop_stub_is_provisional_and_matches_its_builder():
    inv = Inventory.load(INVENTORY_DIR / "desktop.json")
    assert inv == stub()
    assert all(c.basis == "provisional" for c in inv.cells)
    assert {"calc", "vscode"} <= {c.family for c in inv.cells}
