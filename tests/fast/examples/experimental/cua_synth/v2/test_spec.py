"""The spec compiler (design §3 S3, D6): what each entry compiles to, what it refuses, and the compiled matchers fuzzed
against MobileGym's own assertion code."""

import copy
import dataclasses
import random
import re
import types

import pytest
from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import assertion_check
from examples.experimental.cua_synth.v2 import spec as spec_module
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.clock_audit import ClockStamp
from examples.experimental.cua_synth.v2.spec import (
    AuthorReply,
    Spec,
    SpecError,
    compile_spec,
    displays,
    instruction_literals,
    key_displays,
    natural_key,
)

ROWS = [
    {"id": "t1", "text": "Gym", "owner": "me", "done": False},
    {"id": "t2", "text": "Gym", "owner": "ann", "done": False},
    {"id": "t3", "text": "Read", "owner": "me", "done": True, "updatedAt": 5},
]
START = {
    "apps": {
        "todo": {"items": ROWS, "settings": {"theme": "light", "font": "Sans"}, "titleDraft": ""},
        "other": {"x": 1},
    },
    "os": {"providers": {"media": {"favorites": ["/a.jpg"]}}},
}
NEW_ROWS = [{"id": "n1", "text": "Swim", "owner": "me", "list": "home"}, {"id": "n2", "text": "Run"}]
END = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": ROWS + NEW_ROWS}}}
ME = {"owner": "me"}
# the todo app's declared row fields, as browser_page_fields reads a real app's store type
TODO_FIELDS = {"todo": {"items": [{"id": "string", "text": "string", "owner": "string", "ownerId": "string",
                                   "done": "boolean", "list": "string", "tags": "string[]", "color": "string",
                                   "updatedAt": "number"}]}}  # fmt: skip


@pytest.fixture(autouse=True)
def todo_fields(monkeypatch):
    monkeypatch.setattr(spec_module, "_app_fields", lambda: TODO_FIELDS)


def bundle(state=START) -> Bundle:
    return Bundle("mobilegym", "start", {"apps": state["apps"], "os": state["os"], "route": {}}, 0)


def entry(path, value=None, cls="required", **kw):
    return {"class": cls, "path": path, **({"value": {"target": value}} if value is not None else {}), **kw}


def spec(entries, instruction=None, literals=None, app="todo", actor=None) -> Spec:
    """A spec whose instruction quotes and binds every required target, option and row key, unless they are given."""
    if instruction is None:
        quoted, literals = [], []
        for i, e in enumerate(entries):
            target = (e.get("value") or {}).get("target")
            if e["class"] != "required":
                continue
            if e.get("entity") in ("row", "removed_row"):
                text = next((str(v) for v in e.get("key", {}).values()), "row")
                quoted, literals = quoted + [text], literals + [{"text": text, "entry": i, "to": "key"}]
            for value in e.get("options") or ([target] if target is not None else []):
                if not isinstance(value, bool):
                    quoted, literals = quoted + [str(value)], literals + [{"text": str(value), "entry": i}]
        instruction = "Do it: " + ", ".join(f'"{q}"' for q in dict.fromkeys(quoted))
    reply = AuthorReply.model_validate({"instruction": instruction, "entries": entries, "literals": literals or []})
    return Spec.from_reply(reply, app, actor)


def compiled(entries, end=END, actor=ME, start=START, **kw):
    return compile_spec(spec(entries, actor=actor, **kw), bundle(start), bundle(end))


def test_a_field_compiles_to_eq_and_its_exact_path():
    assert compiled([entry("todo.settings.theme", "dark")]) == {
        "kind": "assert",
        "assertions": [{"source": "apps", "path": "todo.settings.theme", "op": "eq", "expected": "dark"}],
        "expected_changes": ["apps.todo.settings.theme"],
    }


def test_an_owned_row_found_by_its_natural_key_and_the_acting_user_is_followed_by_its_identity():
    verifier = compiled([entry("todo.items", True, entity="row", key={"text": "Gym"}, field="done")])

    assert verifier["assertions"] == [
        {"source": "apps", "path": "todo.items[id=t1].done", "op": "eq", "expected": True}
    ]
    assert verifier["expected_changes"] == ["apps.todo.items[id=t1].done", "apps.todo.items._relative_order"]


@pytest.mark.parametrize(
    "key, actor, error",
    [
        ({"text": "Read"}, None, "need the acting user"),
        ({"text": "Read"}, {}, "need the acting user"),
        ({"text": "Gym", "owner": "ann"}, ME, "owner fields"),
        ({"text": "Gym"}, {"owner": "bob"}, "selects 0 rows"),
    ],
)
def test_an_owned_row_is_named_with_the_acting_user_or_refused(key, actor, error):
    with pytest.raises(SpecError, match=error):
        compiled([entry("todo.items", True, entity="row", key=key, field="done")], actor=actor)


def test_an_owner_id_field_constrains_the_row_without_being_its_key():
    rows = [{"id": "a", "text": "Gym", "ownerId": "u1"}, {"id": "b", "text": "Gym", "ownerId": "u2"}]
    state = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}
    gym = [entry("todo.items", True, entity="row", key={"text": "Gym"}, field="done")]

    verifier = compiled(gym, start=state, end=state, actor={"ownerId": "u2"})

    assert verifier["assertions"][0]["path"] == "todo.items[id=b].done"
    assert verifier["expected_changes"][0] == "apps.todo.items[id=b].done"


@pytest.mark.parametrize(
    "source, path, rows, key, actor",
    [
        ("os", "providers.sms.conversations", [{"sender": "华为云"}, {"sender": "中国电信"}], {"sender": "中国电信"}, {}),
        ("apps", "redbook.chats", [{"userId": "u7", "username": "Ann"}, {"userId": "u9", "username": "Bo"}],
         {"username": "Bo"}, {"userId": "xiaoming"}),
        ("apps", "redbook.notifications", [{"userId": "u7", "username": "Ann"}, {"userId": "u9", "username": "Bo"}],
         {"username": "Bo"}, {"userId": "xiaoming"}),
    ],
)  # fmt: skip
def test_a_counterparty_field_is_not_the_acting_users_so_the_row_is_found_by_its_key(source, path, rows, key, actor):
    state = copy.deepcopy(START)
    node = state[source]
    *parents, last = path.split(".")
    for name in parents:
        node = node.setdefault(name, {})
    node[last] = [{"id": f"c{i}", **r, "isPinned": False} for i, r in enumerate(rows)]
    pin = [entry(path, True, entity="row", key=key, field="isPinned", source=source)]

    verifier = compiled(pin, start=state, end=state, actor=actor, app=path.split(".")[0 if source == "apps" else 1])

    assert verifier["assertions"][0]["path"] == f"{path}[id=c1].isPinned"


def test_a_rows_identity_selects_it_and_its_clock_stamp_is_allowed():
    rows = [{k: v for k, v in r.items() if k != "owner"} for r in ROWS]
    state = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}
    s = spec([entry("todo.items", False, entity="row", key={"text": "Read"}, field="done")])

    verifier = compile_spec(s, bundle(state), bundle(state))

    assert verifier["assertions"][0]["path"] == "todo.items[id=t3].done"
    assert "apps.todo.items[id=t3].updatedAt" in verifier["expected_changes"]


def test_a_new_row_matches_exactly_once_with_its_references_and_lists_pinned_or_unset_and_a_counted_addition():
    entries = [entry("todo.items", "Swim", entity="new_row", field="text")]

    verifier = compiled(entries)

    once = [a for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert [a["expected"] for a in once] == [{"owner": "me", "text": "Swim"}]
    absent = {a["path"] for a in verifier["assertions"] if a["op"] == "absent"}
    assert absent == {f"todo.items[text=Swim].{f}" for f in ("ownerId", "tags")}
    assert verifier["expected_changes"] == ["apps.todo.items[+1]"]


@pytest.mark.parametrize(
    "extra, error",
    [
        (entry("todo.items", "Run", entity="new_row", field="text", row="b"), "at most one new row"),
        (entry("todo.items", "Run", entity="member"), "new row or members"),
    ],
)
def test_a_list_takes_one_new_row(extra, error):
    with pytest.raises(SpecError, match=error):
        compiled([entry("todo.items", "Swim", entity="new_row", field="text"), extra])


def test_a_boolean_is_never_an_any_of_option_by_way_of_one():
    options = [entry("todo.settings.theme", True, match="any_of", options=[1, "dark"])]

    with pytest.raises(SpecError, match="the value among them"):
        compiled(
            options, instruction='Use 1 or "dark"', literals=[{"text": "1", "entry": 0}, {"text": "dark", "entry": 0}]
        )


@pytest.fixture
def color_a_kind(monkeypatch):
    """``color`` declared as an enum, so a new row's unstated color stays pinned unless it is a clock stamp."""
    items = {**TODO_FIELDS["todo"]["items"][0], "color": '"red"|"blue"'}
    monkeypatch.setattr(spec_module, "_app_fields", lambda: {"todo": {"items": [items]}})


@pytest.mark.parametrize(
    "value, pinned",
    [(1_000_030_000, False), (1_000_030, False), (1_000_000_000 - 120_000, True), (1_000_200_000, True), (7, True)],
    ids=["stamp in ms", "stamp in s", "before the episode", "after it", "a count"],
)
@pytest.mark.usefixtures("color_a_kind")
def test_a_declared_stamp_is_left_unpinned_only_when_it_is_the_episodes_clock(value, pinned, monkeypatch):
    monkeypatch.setattr(
        spec_module, "CLOCK_STAMPS", {("apps.todo.items", "color"): {ClockStamp("ms"), ClockStamp("s")}}
    )

    def clocked(state, ms):
        return {**state, "os": {**state["os"], "time": {"timestamp": ms}}}

    rows = ROWS + [{"id": "n1", "text": "Swim", "list": "home", "color": value}]
    end = clocked(
        {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}, 1_000_060_000
    )

    s = spec(
        [
            entry("todo.items", "Swim", entity="new_row", field="text"),
        ],
        actor=ME,
    )
    verifier = compile_spec(s, bundle(clocked(START, 1_000_000_000)), bundle(end))

    (row,) = [a["expected"] for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert ("color" in row) is pinned


T0 = 1_797_250_090_000  # 2026-12-14 12:08:10 UTC, 20:08 on a phone at UTC+8


def at_clock(ms: int, formatted: str) -> Bundle:
    return bundle({**START, "os": {**START["os"], "time": {"timestamp": ms, "formatted": formatted}}})


@pytest.mark.parametrize(
    "fmt, value, read",
    [
        ("ms", T0 + 30_000, True),
        ("s", (T0 + 30_000) // 1000, True),
        ("iso", "2026-12-14T20:08:40", True),
        ("iso", "2026-12-14T12:08:40.000Z", True),
        ("iso", "2026-12-14T21:08:40", False),
        ("date", "2026-12-14", True),
        ("date", "2026-12-13", False),
        ("time", "20:09", True),
        ("time", "20:30", False),
        ("elapsed", 45_000, True),
        ("elapsed", 600_000, False),
        ("ms", "20:09", False),
    ],
)
def test_a_stamp_is_read_in_its_declared_format_in_the_phones_zone(fmt, value, read):
    start, end = at_clock(T0, "20:08"), at_clock(T0 + 60_000, "20:09")

    assert spec_module.clock_stamp(value, start, end, ClockStamp(fmt)) is read


RECHARGE, ORDER = r"recharge_(?P<ms>\d{13})_[0-9a-f]+", r"EK(?P<tail>\d{8})01"


@pytest.mark.parametrize(
    "pattern, value, read",
    [
        (RECHARGE, f"recharge_{T0 + 5_000}_3fa2c1", True),
        (RECHARGE, "recharge_1600000000000_3fa2c1", False),
        (ORDER, f"EK{str(T0 + 5_000)[-8:]}01", True),
        (ORDER, f"EK{str(T0 + 5_000)[-8:]}0199", False),
        (ORDER, f"M{str(T0 + 5_000)[-8:]}01", False),
        (None, f"tr_{T0 + 5_000}_7", False),
    ],
    ids=[
        "recharge id",
        "recharge id off the clock",
        "12306 order",
        "longer digit run",
        "another producer",
        "no pattern",
    ],
)
def test_an_id_is_read_only_whole_in_its_producers_format(pattern, value, read):
    start, end = at_clock(T0, "20:08"), at_clock(T0 + 60_000, "20:09")

    assert spec_module.clock_stamp(value, start, end, ClockStamp("id", pattern)) is read


@pytest.mark.parametrize(
    "target, field, formats",
    [
        ("apps.wechat.moments", "timestamp", {"ms"}),
        ("apps.wechat.chats[id=c1].messages", "timestamp", {"ms"}),
        ("apps.alipay.chatHistory.c1", "timestamp", {"ms"}),
        ("apps.railway12306.orders", "createTime", {"iso"}),
        ("os.providers.sms.conversations", "timestamp", {"time"}),
        ("apps.wechat.chats", "timestamp", set()),
        ("apps.notes.notes", "alarmAt", set()),
        ("apps.calendar.events", "startTs", set()),
    ],
    ids=["list", "nested list", "list in a map", "iso", "local time", "outer list", "a reminder", "an event's start"],
)
def test_the_audited_stamps_are_declared_for_their_lists_and_user_set_times_are_not(target, field, formats):
    assert {s.format for s in spec_module.declared_stamps(target, field)} == formats


@pytest.mark.parametrize(
    "app, rows, row, stamp",
    [
        ("railway12306", "orders", {"id": "EK1", "trainNo": "G1"}, ("createTime", "2026-12-14T20:08:40")),
        ("spotify", "playHistory", {"trackId": "t9"}, ("timestamp", T0 + 30_000)),
    ],
    ids=["a 12306 order's local ISO time", "a Spotify play's ms"],
)
def test_an_audited_stamp_on_another_apps_new_row_is_not_pinned(app, rows, row, stamp, monkeypatch):
    field, value = stamp
    monkeypatch.setattr(
        spec_module, "_app_fields", lambda: {app: {rows: [{**{k: "string" for k in row}, field: "string"}]}}
    )
    key, target = next((k, v) for k, v in row.items() if k != "id")

    def state(listed, ms, formatted):
        return {"apps": {app: {rows: listed}}, "os": {"time": {"timestamp": ms, "formatted": formatted}}}

    s = spec([entry(f"{app}.{rows}", target, entity="new_row", field=key)], app=app)
    verifier = compile_spec(
        s, bundle(state([], T0, "20:08")), bundle(state([{**row, field: value}], T0 + 60_000, "20:09"))
    )

    (expected,) = [a["expected"] for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert field not in expected and expected[key] == target


def clocked_items(rows, ms):
    state = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": ROWS + rows}}}
    return bundle({**state, "os": {**state["os"], "time": {"timestamp": ms, "formatted": "20:09"}}})


@pytest.mark.parametrize("kind, pinned", [("clock", False), ("text", True)])
@pytest.mark.usefixtures("color_a_kind")
def test_a_stamp_declared_for_some_rows_is_unpinned_only_on_them(kind, pinned, monkeypatch):
    stamp = ClockStamp("time", when=(("kind", "clock"),))
    monkeypatch.setattr(spec_module, "CLOCK_STAMPS", {("apps.todo.items", "color"): {stamp}})
    new = {"id": "n1", "text": "Swim", "list": "home", "kind": kind, "color": "20:09"}

    s = spec(
        [
            entry("todo.items", "Swim", entity="new_row", field="text"),
        ],
        actor=ME,
    )
    verifier = compile_spec(s, clocked_items([], T0), clocked_items([new], T0 + 60_000))

    (row,) = [a["expected"] for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert ("color" in row) is pinned


def test_a_stamp_a_later_edit_sets_is_unpinned_but_must_be_present(monkeypatch):
    monkeypatch.setattr(spec_module, "CLOCK_STAMPS", {("apps.todo.items", "color"): {ClockStamp("ms", edit=True)}})
    new = {"id": "n1", "text": "Swim", "list": "home", "color": T0 + 30_000}

    s = spec([entry("todo.items", "Swim", entity="new_row", field="text")], actor=ME)
    verifier = compile_spec(s, clocked_items([], T0), clocked_items([new], T0 + 60_000))

    (row,) = [a["expected"] for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert "color" not in row
    assert {"source": "apps", "path": "todo.items[text=Swim].color", "op": "changed"} in verifier["assertions"]


@pytest.mark.parametrize("rows", [[], ROWS], ids=["empty list", "list with rows"])
def test_a_new_row_is_also_read_through_its_selector(rows):
    start = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}
    added = rows + [{"id": "n1", "text": "Swim"}]
    end = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": added}}}

    verifier = compiled([entry("todo.items", "Swim", entity="new_row", field="text")], start=start, end=end)

    assert {"source": "apps", "path": "todo.items[text=Swim].text", "op": "eq", "expected": "Swim"} in verifier[
        "assertions"
    ]


def test_a_new_row_no_required_value_tells_apart_is_refused():
    rows = ROWS + [{"id": "n1", "text": "Gym"}]
    end = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}

    with pytest.raises(SpecError, match="no required field tells the new row"):
        compiled([entry("todo.items", "Gym", entity="new_row", field="text")], end=end)


def test_an_unstated_undeclared_field_on_the_clock_is_free():
    rows = ROWS + [{"id": "n1", "text": "Swim", "list": "home", "color": 1_000_030_000}]
    end = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}
    end = {**end, "os": {**end["os"], "time": {"timestamp": 1_000_060_000}}}
    start = {**START, "os": {**START["os"], "time": {"timestamp": 1_000_000_000}}}

    verifier = compile_spec(spec([entry("todo.items", "Swim", entity="new_row", field="text")], actor=ME),
                            bundle(start), bundle(end))  # fmt: skip

    (row,) = [a["expected"] for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert "color" not in row


def test_a_required_clock_value_stays_pinned():
    rows = ROWS + [{"id": "n1", "text": "Swim", "list": "home", "color": 1_000_030_000}]
    end = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}
    end = {**end, "os": {**end["os"], "time": {"timestamp": 1_000_060_000}}}
    start = {**START, "os": {**START["os"], "time": {"timestamp": 1_000_000_000}}}
    entries = [entry("todo.items", "Swim", entity="new_row", field="text"),
               entry("todo.items", 1_000_030_000, entity="new_row", field="color")]  # fmt: skip

    verifier = compile_spec(spec(entries, actor=ME), bundle(start), bundle(end))

    (row,) = [a["expected"] for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert row["color"] == 1_000_030_000


def test_an_incidental_new_row_field_is_not_frozen():
    entries = [
        entry("todo.items", "Swim", entity="new_row", field="text"),
        entry("todo.items", cls="incidental", entity="new_row", field="list"),
    ]

    assert compiled(entries)["assertions"][0]["expected"] == {"owner": "me", "text": "Swim"}


def test_members_compile_to_contains_and_not_contains():
    entries = [
        entry("providers.media.favorites", "/b.jpg", source="os", entity="member"),
        entry("providers.media.favorites", "/a.jpg", source="os", entity="member", change="removed"),
    ]

    verifier = compiled(entries)

    assert [a["op"] for a in verifier["assertions"]] == ["contains", "not_contains"]
    assert verifier["expected_changes"] == [
        "os.providers.media.favorites[-=/a.jpg]",
        "os.providers.media.favorites[+1]",
    ]


def test_incidental_entries_are_allowed_and_forbidden_ones_and_unlisted_ones_are_not():
    entries = [
        entry("todo.settings.theme", "dark"),
        entry("todo.settings.font", cls="incidental"),
        entry("todo.titleDraft", cls="forbidden"),
    ]

    verifier = compiled(entries)

    assert len(verifier["assertions"]) == 1
    assert verifier["expected_changes"] == ["apps.todo.settings.theme", "apps.todo.settings.font"]


def test_a_discovered_value_is_read_from_the_start_and_frozen():
    copied = {
        "class": "required",
        "path": "todo.settings.font",
        "value": {"discovered": "apps:todo.items[id=t3].text"},
    }

    assert compiled([copied])["assertions"][0]["expected"] == "Read"


@pytest.mark.parametrize(
    "entries, error",
    [
        ([], "at least one required entry"),
        ([entry("todo.settings.theme")], "states its value"),
        ([entry("other.x", 2)], "starts at the task's app"),
        ([entry("", 2)], "names a path"),
        (
            [entry("providers.media.favorites", True, source="os", entity="row", key={"a": 1}, field="x")],
            "selects 0 rows",
        ),
        ([entry("todo.items", True, entity="row", key={"text": "Nope"}, field="done")], "selects 0 rows"),
        ([entry("todo.items", True, entity="row", key={"id": "t3"}, field="done")], "generated"),
        ([entry("todo.items[id=t3].done", True)], "selects no row"),
        ([entry("todo.items", True, entity="row", field="done")], "natural key"),
        ([entry("todo.settings.theme", True, entity="row", key={"a": 1}, field="x")], "not a list"),
        ([entry("todo.items", "x", entity="new_row")], "names its field"),
        ([entry("todo.items", "Nope", entity="new_row", field="text")], "holds 0 new rows"),
        ([entry("todo.titleDraft", "milk")], "draft"),
        ([entry("todo.settings.theme", "dark", match="any_of", options=["dark"])], "at least two options"),
        ([entry("todo.settings.theme", "dark", match="any_of", options=["a", "b"])], "the value among them"),
        ([entry("todo.settings.theme", "dark", match="normalized")], "normalized is refused"),
        (
            [
                entry(
                    "providers.media.favorites",
                    "/b.jpg",
                    source="os",
                    entity="member",
                    match="any_of",
                    options=["/b.jpg", "/c.jpg"],
                )
            ],
            "matches exactly",
        ),
        (
            [
                {
                    "class": "required",
                    "path": "todo.settings.font",
                    "value": {"discovered": "apps:todo.items[id=t3].text"},
                    "match": "any_of",
                    "options": ["Read", "Sans"],
                }
            ],
            "matches exactly",
        ),
        (
            [{"class": "required", "path": "todo.settings.font", "value": {"discovered": "apps:todo.items[id=t3]"}}],
            "text or a number",
        ),
        (
            [
                entry("todo.items", "Swim", entity="new_row", field="text"),
                entry("todo.items", cls="forbidden", entity="new_row", field="nope"),
            ],
            "not fields of this list's rows",
        ),
        (
            [
                entry("todo.items", "Swim", entity="new_row", field="text"),
                entry("todo.items", cls="forbidden", entity="new_row", field="list", row="b"),
            ],
            "one it requires",
        ),
        ([{"class": "required", "path": "todo.settings.font", "value": {"discovered": "apps:todo.nope"}}], "nothing"),
        ([{"class": "required", "path": "todo.settings.font", "value": {"discovered": "todo.items"}}], "<apps|os>"),
        ([entry("todo.settings.theme", "dark"), entry("todo.settings", cls="incidental")], "not a container"),
        ([entry("todo.settings.theme", "dark"), entry("todo.settings", cls="forbidden")], "overlap"),
        ([entry("todo.settings.theme", "dark"), entry("todo.settings.theme", cls="forbidden")], "overlap"),
    ],
)
def test_the_compiler_refuses_what_it_cannot_check_exactly(entries, error):
    with pytest.raises(SpecError, match=error):
        compiled(entries)


THEME = [entry("todo.settings.theme", "dark")]


@pytest.mark.parametrize(
    "instruction, literals, error",
    [
        ('Set the theme to "dark"', [], r"\['dark'\] are bound to no entry"),
        ("Set the theme to dork", [{"text": "dark", "entry": 0}], "not a quoted text or number"),
        ("Set the theme to darkness", [{"text": "dark", "entry": 0}], "not a quoted text or number"),
        ('Set the theme to "dark" for -30 minutes', [{"text": "dark", "entry": 0}, {"text": "30", "entry": 0}],
         "not a quoted text or number"),
        ('Set the theme to "dark", 设置为-30分钟', [{"text": "dark", "entry": 0}, {"text": "30", "entry": 0}],
         "not a quoted text or number"),
        ('Set the theme to "dark", 设置为－30分钟', [{"text": "dark", "entry": 0}, {"text": "30", "entry": 0}],
         "not a quoted text or number"),
        ('Set the theme to "dark", 设置为．30分钟', [{"text": "dark", "entry": 0}, {"text": "30", "entry": 0}],
         "not a quoted text or number"),
        ('Set the theme to "dark" at 5:00', [{"text": "dark", "entry": 0}, {"text": "5:00", "entry": 0}], "does not state"),
        ('Set the theme to "black"', [{"text": "black", "entry": 0}], "admits 'dark', which the instruction never states"),
        ('Set the theme to "Gym"', [{"text": "Gym", "entry": 0}], "does not state the value"),
        ('Set the theme to "dark"', [{"text": "dark", "entry": 3}], "lacks"),
        ('Set the theme to "dark"', [{"text": "dark", "entry": 0, "to": "key"}], "does not state the key"),
        ("Make it nicer", [], "never states"),
    ],
)  # fmt: skip
def test_an_instructions_literals_state_exactly_what_they_bind(instruction, literals, error):
    with pytest.raises(SpecError, match=error):
        compiled(THEME, instruction=instruction, literals=literals)


def test_an_unquoted_word_of_the_instruction_may_state_its_entry():
    assert compiled(THEME, instruction="Set the theme to dark", literals=[{"text": "dark", "entry": 0}])


@pytest.mark.parametrize(
    "instruction, literals",
    [
        ('Open "Display" and set the theme to "dark"', [{"text": "dark", "entry": 0}]),
        ('Open "Display" and set the theme to "dark"', [{"text": "dark", "entry": 0}, {"text": "Display", "entry": 0}]),
        ('Open Display and set the theme to "dark"', [{"text": "dark", "entry": 0}, {"text": "Display", "entry": 0, "to": "label"}]),
    ],
    ids=["unbound", "bound to an entry it does not state", "bound as a label"],
)  # fmt: skip
def test_a_quoted_label_no_state_value_holds_stands_and_must_be_shown(instruction, literals):
    s = spec(THEME, instruction=instruction, literals=literals)

    assert compile_spec(s, bundle(), bundle(END))
    assert spec_module.label_texts(s, bundle(), bundle(END)) == ["Display"]
    assert (["Display"], None) in spec_module.discovered_texts(s, bundle(), bundle(END))


@pytest.mark.parametrize(
    "instruction, literals, error",
    [
        ('Open "Gym" and set the theme to "dark"', [{"text": "dark", "entry": 0}], r"\['Gym'\] are bound to no entry"),
        ('Open "12" and set the theme to "dark"', [{"text": "dark", "entry": 0}], r"\['12'\] are bound to no entry"),
        ('Open "Gym" and set the theme to "dark"', [{"text": "dark", "entry": 0}, {"text": "Gym", "entry": 0, "to": "label"}],
         r"is held in the app's state at apps:todo\.items\[0\]\.text"),
    ],
    ids=["a state value", "a number", "a state value bound as a label"],
)  # fmt: skip
def test_a_quoted_text_the_state_holds_is_never_a_label(instruction, literals, error):
    with pytest.raises(SpecError, match=error):
        compiled(THEME, instruction=instruction, literals=literals)


def test_every_any_of_option_is_stated():
    options = [entry("todo.settings.theme", "dark", match="any_of", options=["dark", "black"])]

    with pytest.raises(SpecError, match="admits 'black'"):
        compiled(options, instruction='Use the "dark" theme', literals=[{"text": "dark", "entry": 0}])
    compiled(options, instruction="Use the dark or black theme", literals=[])


def test_a_new_rows_list_is_pinned_whole_through_its_anchor_and_an_object_is_free():
    new = {"id": "n1", "text": "Swim", "tags": [], "style": {"bold": True}}
    end = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": ROWS + [new]}}}

    verifier = compiled([entry("todo.items", "Swim", entity="new_row", field="text")], end=end)

    tagged = {
        **end,
        "apps": {**end["apps"], "todo": {**end["apps"]["todo"], "items": ROWS + [{**new, "tags": ["x"]}]}},
    }
    restyled = {
        **end,
        "apps": {**end["apps"], "todo": {**end["apps"]["todo"], "items": ROWS + [{**new, "style": {}}]}},
    }
    assert {"source": "apps", "path": "todo.items[text=Swim].tags", "op": "eq", "expected": []} in verifier[
        "assertions"
    ]
    assert passes(verifier, START, end) and passes(verifier, START, restyled)
    assert not passes(verifier, START, tagged)


@pytest.mark.parametrize(
    "instruction, text", [("把字号设置为30", "30"), ("把字号设置为３０", "30"), ("把字号设置为３０", "３０")]
)
def test_a_number_binds_in_any_width_it_is_written_in(instruction, text):
    assert compiled([entry("todo.settings.font", 30)], instruction=instruction, literals=[{"text": text, "entry": 0}])


@pytest.mark.parametrize("instruction", ["Use the dark theme", 'Use the "DARK" theme'])
def test_a_fields_word_value_may_appear_unquoted_and_a_quoted_one_binds_in_any_case(instruction):
    literals = [{"text": "DARK", "entry": 0}] if '"' in instruction else []

    compiled(THEME, instruction=instruction, literals=literals)


REMOVED = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": ROWS[:2]}}}


@pytest.mark.parametrize("path", ["todo.items", 'todo["items"]'])
def test_a_removed_row_is_read_gone_by_its_identity_and_only_its_removal_is_allowed(path):
    held = {"source": "apps", "path": "todo.items[id=t3]"}

    assert compiled([entry(path, entity="removed_row", key={"text": "Read"})], end=REMOVED) == {
        "kind": "assert",
        "assertions": [{**held, "op": "absent"}, {**held, "op": "changed"}],
        "expected_changes": ["apps.todo.items[id=t3]"],
    }


NO_IDS = {
    **START,
    "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": [{"text": "Gym"}, {"text": "Read"}]}},
}


@pytest.mark.parametrize(
    "removed, kw, error",
    [
        (entry("todo.items", entity="removed_row", key={"text": "Read"}, field="done"), {}, "no field and no value"),
        (entry("todo.items", True, entity="removed_row", key={"text": "Read"}), {}, "no field and no value"),
        (entry("todo.items", cls="forbidden", entity="removed_row", key={"text": "Read"}), {}, "no field and no value"),
        (entry("todo.items", cls="incidental", entity="removed_row", key={"text": "Read"}), {}, "no field and no value"),
        (entry("todo.items", entity="removed_row", key={"id": "t3"}), {}, "natural key"),
        (entry("todo.items", entity="removed_row", key={"text": "Read"}), {"end": END}, "still holds"),
        (entry("todo.items", entity="removed_row", key={"text": "Read"}),
         {"start": NO_IDS, "end": {**NO_IDS, "apps": {**NO_IDS["apps"], "todo": {**NO_IDS["apps"]["todo"], "items": [{"text": "Gym"}]}}},
          "actor": {}}, "identity bench_env names rows by"),
        (entry("todo.items", entity="removed_row", key={"text": "Read"}), {"instruction": "Delete it", "literals": []},
         "never names by its key"),
    ],
    ids=["a field", "a value", "forbidden", "incidental", "a generated key", "still at the end", "no identity", "key unnamed"],
)  # fmt: skip
def test_a_removed_row_is_refused_unless_its_list_names_it_and_the_end_lacks_it(removed, kw, error):
    with pytest.raises(SpecError, match=error):
        compiled([removed], **{"end": REMOVED, **kw})


def test_a_row_needs_its_key_named():
    gym = [entry("todo.items", True, entity="row", key={"text": "Gym"}, field="done")]

    with pytest.raises(SpecError, match="never names by its key"):
        compiled(gym, instruction="Tick it off", literals=[])
    compiled(gym, instruction='Tick off "Gym"', literals=[{"text": "Gym", "entry": 0, "to": "key"}])


def test_literal_display_forms():
    assert instruction_literals("Rename 「旧」 to 'new' and call 13800138000") == ["旧", "new", "13800138000"]
    assert instruction_literals("Set it to .30, -30 or 20:30 in Room-30") == [".30", "-30", "20:30", "30"]
    assert instruction_literals("将睡眠定时器设置为-30分钟") == ["-30"]
    assert instruction_literals("设置为－30分钟，．30 或 ３０") == ["-30", ".30", "30"]
    assert displays("/sdcard/DCIM/a.jpg") == ["/sdcard/DCIM/a.jpg", "a.jpg"]
    assert displays(True) == [] and displays(5.0) == ["5"]
    row = types.SimpleNamespace(key={"hour": 7, "minute": 5})
    assert key_displays(row) == ["7", "5", "7:05", "07:05"]


def test_a_row_renamed_by_its_own_key_is_followed_by_its_identity():
    renamed = [entry("todo.items", "Swim", entity="row", key={"text": "Read"}, field="text")]
    rows = copy.deepcopy(ROWS)
    rows[2]["text"] = "Swim"
    end = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}

    verifier = compiled(renamed, instruction='Rename "Read" to "Swim"',
                        literals=[{"text": "Read", "entry": 0, "to": "key"}, {"text": "Swim", "entry": 0}])  # fmt: skip

    assert verifier["assertions"] == [
        {"source": "apps", "path": "todo.items[id=t3].text", "op": "eq", "expected": "Swim"}
    ]
    assert passes(verifier, START, end) and not passes(verifier, START, START)


def test_a_row_with_no_identity_cannot_be_renamed_by_its_own_key():
    rows = [{k: v for k, v in r.items() if k not in ("id", "owner")} for r in ROWS]
    state = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows}}}
    s = spec([entry("todo.items", "Swim", entity="row", key={"text": "Read"}, field="text")],
             instruction='Rename "Read" to "Swim"',
             literals=[{"text": "Read", "entry": 0, "to": "key"}, {"text": "Swim", "entry": 0}])  # fmt: skip

    with pytest.raises(SpecError, match="no identity"):
        compile_spec(s, bundle(state), bundle(state))


def test_a_spec_round_trips_through_its_versioned_dict():
    s = spec(THEME)

    body = s.to_dict()

    assert body["schema"] == "cua_synth.v2.spec/1" and body["entries"][0]["class"] == "required"
    assert Spec.model_validate(body) == s


# ---- the compiled matchers, fuzzed against mobilegym_synth.assertion_check ------------------------------------


def judge(start, end):
    return types.SimpleNamespace(
        apps_init=start["apps"], apps=end["apps"], os_init=start["os"], os=end["os"],
        init_obs=types.SimpleNamespace(route={}), route={}, answer="",
    )  # fmt: skip


def passes(verifier, start, end):
    return all(assertion_check(a, judge(start, end), ["todo"])["passed"] for a in verifier["assertions"])


def with_theme(value):
    return {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "settings": {"theme": value}}}}


VALUES = [True, False, 0, 1, 2.5, "", "Dark", "dark", "DARK", "dark mode", "darker", "light", "ｄａｒｋ", None, [], {}]


@pytest.mark.parametrize("seed", range(5))
def test_fuzzed_field_matchers_pass_exactly_the_values_their_mode_allows(seed):
    rng = random.Random(seed)
    exact = compiled(THEME)
    anyof = compiled([entry("todo.settings.theme", "dark", match="any_of", options=["dark", "black"])])
    for value in rng.sample(VALUES + ["black", "Black"], 12):
        end = with_theme(value)
        assert passes(exact, START, end) is (value == "dark"), value
        assert passes(anyof, START, end) is (value in ("dark", "black")), value


@pytest.mark.parametrize("seed", range(5))
def test_fuzzed_row_and_new_row_matchers_follow_the_selected_row_only(seed):
    rng = random.Random(seed)
    row = compiled([entry("todo.items", True, entity="row", key={"text": "Gym"}, field="done")])
    new = compiled([entry("todo.items", "Swim", entity="new_row", field="text")])
    for _ in range(20):
        rows = copy.deepcopy(ROWS)
        target, other = rng.choice([(0, 1), (0, 2), (1, 0)])
        rows[target]["done"] = rng.choice([True, False, 1, "true"])
        swim = {"owner": "me", "list": rng.choice(["home", "work"])}
        added = rng.choice([[], [{"id": "n1", "text": "Swim", **swim}], [{"id": "t1x", "text": "swim", **swim}],
                            [{"id": "n1", "text": "Swim", **swim}, {"id": "n2", "text": "Swim", **swim}]])  # fmt: skip
        if rng.random() < 0.3:
            rows[other]["text"] = "Swim"
        end = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows + added}}}
        want_row = rows[0]["done"] == True and rows[0]["text"] == "Gym"  # noqa: E712  MobileGym matches by ==
        # an old row renamed Swim is the full verifier's side-effect failure and can shadow the new row's selector
        renamed = any(r["text"] == "Swim" for r in rows)
        want_new = sum(r["text"] == "Swim" for r in added) == 1
        assert passes(row, START, end) is want_row, (rows, added)
        if not renamed:
            assert passes(new, START, end) is want_new, (rows, added)


def with_items(rows, state=START, **apps):
    return {**state, "apps": {**state["apps"], **apps, "todo": {**state["apps"]["todo"], "items": rows}}}


@pytest.fixture
def timed_fields(monkeypatch):
    items = {**TODO_FIELDS["todo"]["items"][0], "dueTs": "number"}
    monkeypatch.setattr(spec_module, "_app_fields", lambda: {"todo": {"items": [items]}})


@pytest.mark.usefixtures("timed_fields")
@pytest.mark.parametrize(
    "said, refused",
    [("today", True), ("今天", True), ("明天下午", True), ("周五", True), ("三点", True), ("tonight", True),
     ("下个月", True), ("next month", True), ("三天后", True), ("in two days", True), ("月底", True), ("周末", True),
     ("", False), ("写一点", False)],
)  # fmt: skip
def test_a_new_rows_time_said_in_words_needs_a_required_time_entry(said, refused):
    end = with_items(ROWS + [{"id": "n1", "text": "Swim", "dueTs": 1_000_000}])
    swim = [entry("todo.items", "Swim", entity="new_row", field="text")]
    instruction = f'Add "Swim" {said}'

    if refused:
        with pytest.raises(SpecError, match=r"says when .* no required entry checks the new row's time \['dueTs'\]"):
            compiled(swim, end=end, instruction=instruction, literals=[{"text": "Swim", "entry": 0}])
    else:
        compiled(swim, end=end, instruction=instruction, literals=[{"text": "Swim", "entry": 0}])
    due = swim + [entry("todo.items", 1_000_000, entity="new_row", field="dueTs")]
    compiled(due, end=end, instruction=f'Add "Swim" due "1000000" {said}',
             literals=[{"text": "Swim", "entry": 0}, {"text": "1000000", "entry": 1}])  # fmt: skip


@pytest.mark.usefixtures("timed_fields")
def test_a_time_word_inside_a_bound_text_is_still_read_as_a_time():
    # sol's #305 round 4: 'for "tomorrow"' bound to the title would mask the date, so a time-named title is refused
    end = with_items(ROWS + [{"id": "n1", "text": "Tomorrow", "dueTs": 1_000_000}])

    with pytest.raises(SpecError, match="says when"):
        compiled([entry("todo.items", "Tomorrow", entity="new_row", field="text")], end=end,
                 instruction='Add "Tomorrow"', literals=[{"text": "Tomorrow", "entry": 0}])  # fmt: skip


@pytest.mark.parametrize(
    "held, where",
    [({"other": {"tabs": ["Display"]}}, r"apps:other\.tabs\[0\]"), ({"os": {"installedApps": [{"name": "Display"}]}},
     r"os:installedApps\[0\]\.name")],
    ids=["another app", "the os"],
)  # fmt: skip
def test_a_label_any_state_holds_is_refused_naming_where_it_is_held(held, where):
    def holding(state):
        return {**state, "apps": {**state["apps"], **({"other": held["other"]} if "other" in held else {})},
                "os": {**state["os"], **held.get("os", {})}}  # fmt: skip

    literals = [{"text": "dark", "entry": 0}, {"text": "Display", "entry": 0, "to": "label"}]
    s = spec(THEME, instruction='Open "Display" and set the theme to "dark"', literals=literals)

    with pytest.raises(SpecError, match=rf"held in the app's state at {where}.*write it unquoted"):
        compile_spec(s, bundle(holding(START)), bundle(holding(END)))


NESTED = {"todo": {"items": [{**TODO_FIELDS["todo"]["items"][0], "steps": [{"id": "string", "text": "string"}]}]}}


@pytest.mark.parametrize("selected, key, ok", [("t3", "Read", True), ("t1", "Gym", False), ("t3", "Gym", False)])
def test_a_key_text_names_the_row_an_entrys_path_selects_only_when_it_shows_that_row_alone(
    selected, key, ok, monkeypatch
):
    monkeypatch.setattr(spec_module, "_app_fields", lambda: NESTED)
    rows = [{**r, "steps": []} for r in ROWS]
    added = [{**r, "steps": [{"id": "s1", "text": "Stretch"}]} if r["id"] == selected else r for r in rows]
    entries = [entry(f"todo.items[id={selected}].steps", "Stretch", entity="new_row", field="text")]
    literals = [{"text": key, "entry": 0, "to": "key"}, {"text": "Stretch", "entry": 0}]
    s = spec(entries, instruction=f'In "{key}" add the step "Stretch"', literals=literals)

    if ok:
        verifier = compile_spec(s, bundle(with_items(rows)), bundle(with_items(added)))
        assert verifier["assertions"][0]["path"] == "todo.items[id=t3].steps"
    else:
        with pytest.raises(SpecError, match=f"literal '{key}' does not state the key of entry 0"):
            compile_spec(s, bundle(with_items(rows)), bundle(with_items(added)))


BY_ID = {r["id"]: r for r in ROWS}
MAP_START = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "byId": BY_ID}}}
SWIM = {"id": "n1", "text": "Swim", "owner": "me", "tags": []}


def with_map(rows: dict) -> dict:
    return {**MAP_START, "apps": {**MAP_START["apps"], "todo": {**MAP_START["apps"]["todo"], "byId": rows}}}


@pytest.fixture
def map_fields(monkeypatch):
    monkeypatch.setattr(spec_module, "_app_fields", lambda: {"todo": {"byId": {"*": TODO_FIELDS["todo"]["items"][0]}}})


@pytest.mark.usefixtures("map_fields")
def test_a_new_row_in_a_map_keyed_by_its_rows_ids_is_checked_as_a_list_row_is():
    end = with_map({**BY_ID, "n1": SWIM})

    verifier = compile_spec(spec([entry("todo.byId", "Swim", entity="new_row", field="text")], actor=ME),
                            bundle(MAP_START), bundle(end))  # fmt: skip

    assert {"source": "apps", "path": "todo.byId[text=Swim].tags", "op": "eq", "expected": []} in verifier[
        "assertions"
    ]
    assert verifier["expected_changes"] == ["apps.todo.byId[+1]"]
    assert passes(verifier, MAP_START, end)
    for wrong in ({**SWIM, "tags": ["x"]}, {**SWIM, "ownerId": "u1"}, {**SWIM, "owner": "ann"}):
        assert not passes(verifier, MAP_START, with_map({**BY_ID, "n1": wrong})), wrong
    assert not passes(verifier, MAP_START, MAP_START)


@pytest.mark.usefixtures("map_fields")
def test_a_row_and_a_removed_row_in_a_map_are_read_by_identity_and_allowed_at_their_key():
    done = with_map({**BY_ID, "t1": {**BY_ID["t1"], "done": True}})
    gone = with_map({k: r for k, r in BY_ID.items() if k != "t3"})
    tick = [entry("todo.byId", True, entity="row", key={"text": "Gym"}, field="done")]
    drop = [entry("todo.byId", entity="removed_row", key={"text": "Read"})]

    ticked = compile_spec(spec(tick, actor=ME), bundle(MAP_START), bundle(done))
    removed = compile_spec(spec(drop, actor=ME), bundle(MAP_START), bundle(gone))

    assert ticked["assertions"] == [{"source": "apps", "path": "todo.byId.t1.done", "op": "eq", "expected": True}]
    assert [a["path"] for a in removed["assertions"]] == ["todo.byId.t3", "todo.byId.t3"]
    assert ticked["expected_changes"] == ["apps.todo.byId.t1.done"]
    assert removed["expected_changes"] == ["apps.todo.byId.t3"]
    assert passes(ticked, MAP_START, done) and not passes(ticked, MAP_START, MAP_START)
    assert passes(removed, MAP_START, gone) and not passes(removed, MAP_START, MAP_START)
    # sol's #309 round-1 case: the key still held, by the row under another id or by a list
    for kept in ({**BY_ID["t3"], "id": "other"}, [BY_ID["t3"]]):
        assert not passes(removed, MAP_START, with_map({**BY_ID, "t3": kept})), kept


@pytest.mark.usefixtures("map_fields")
def test_a_selector_inside_a_map_is_refused_for_the_key_bench_env_names_its_row_by():
    done = with_map({**BY_ID, "t1": {**BY_ID["t1"], "done": True}})
    with pytest.raises(SpecError, match="write the row's key"):
        compile_spec(spec([entry("todo.byId[id=t1].done", True)], actor=ME), bundle(MAP_START), bundle(done))


@pytest.mark.usefixtures("map_fields")
@pytest.mark.parametrize("rows", [{"k1": {**SWIM}}, {"n1": [SWIM]}], ids=["key is not the row's id", "a map of lists"])
def test_a_map_whose_values_are_not_rows_keyed_by_their_ids_is_refused(rows):
    with pytest.raises(SpecError, match="not rows keyed by their own ids"):
        compile_spec(spec([entry("todo.byId", "Swim", entity="new_row", field="text")], actor=ME),
                     bundle(with_map({})), bundle(with_map(rows)))  # fmt: skip


def test_a_reference_into_data_no_state_holds_stays_pinned_unless_it_carries_the_episodes_clock():
    start = at_clock(1_797_296_000_000, "08:00")
    end = at_clock(1_797_296_060_000, "08:01")
    entries = [entry("todo.items", "Swim", entity="new_row", field="text")]
    # sol's #309 round-1 case: a parent the app minted in the reset's last seconds, held at the start
    parent_row = {"id": "x1", "text": "Parent", "owner": "me", "ref": "p_1797295995000"}
    started = dataclasses.replace(start, sources={**start.sources, "apps": with_items(ROWS + [parent_row])["apps"]})
    cases = (("p_1879539450872778943", True), ("p_1797296030000", False), ("p_1797295995000", True))
    for parent, pinned in cases:
        row = {"id": "n1", "text": "Swim", "owner": "me", "parentId": parent}
        ended = dataclasses.replace(end, sources={**end.sources, "apps": with_items(ROWS + [parent_row, row])["apps"]})
        verifier = compile_spec(spec(entries, actor=ME), started, ended)
        once = next(a for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once")
        assert ("parentId" in once["expected"]) is pinned, parent


@pytest.mark.parametrize(
    "e, error",
    [
        (entry("todo.items", True, entity="row", key={"text": "Swim"}, field="done"),
         r"selects 0 rows at the start, not 1; its rows' readable fields are \['text'\], and a row the episode adds is a new_row entry"),
        (entry("providers.media.favorites", "/a.jpg", entity="member"),
         "providers.media.favorites is os state, so its source is 'os'"),
    ],
)  # fmt: skip
def test_a_refusal_says_how_the_reply_can_be_mended(e, error):
    with pytest.raises(SpecError, match=error):
        compiled([e])


def test_a_key_text_on_an_entry_that_changes_nothing_in_the_selected_row_names_no_row(monkeypatch):
    # sol's #305 round-1 case: a recipient named through an unrelated incidental entry while the send goes elsewhere
    monkeypatch.setattr(spec_module, "_app_fields", lambda: NESTED)
    rows = [{**r, "steps": []} for r in ROWS]
    added = [{**r, "steps": [{"id": "s1", "text": "Stretch"}]} if r["id"] == "t1" else r for r in rows]
    entries = [entry("todo.items[id=t1].steps", "Stretch", entity="new_row", field="text"),
               entry("todo.items[id=t3].done", cls="incidental")]  # fmt: skip
    literals = [{"text": "Read", "entry": 1, "to": "key"}, {"text": "Stretch", "entry": 0}]
    s = spec(entries, instruction='In "Read" add the step "Stretch"', literals=literals)

    with pytest.raises(SpecError, match="'Read'"):
        compile_spec(s, bundle(with_items(rows)), bundle(with_items(added)))


def test_a_key_text_never_names_a_row_two_selectors_deep():
    rows = [{**r, "steps": [{"id": f"s{r['id']}", "text": f"Step {r['id']}", "notes": []}]} for r in ROWS]
    s = spec([entry("todo.items[id=t3].steps[id=st3].notes", "x", entity="new_row", field="text")], instruction="x")

    assert spec_module._selected_displays(s.entries[0], bundle(with_items(rows))) == []


def test_a_forbidden_object_on_a_new_row_is_pinned_whole():
    # Codex's #305 review: new_contains reads an object as a subset, so an added key would pass
    new = {"id": "n1", "text": "Swim", "style": {"bold": True}}
    end = with_items(ROWS + [new])
    forbid = entry("todo.items", cls="forbidden", entity="new_row", field="style")

    verifier = compiled([entry("todo.items", "Swim", entity="new_row", field="text"), forbid], end=end)

    assert passes(verifier, START, end)
    assert not passes(verifier, START, with_items(ROWS + [{**new, "style": {"bold": True, "italic": True}}]))


def test_a_new_rows_fields_copied_from_the_item_it_refers_to_stay_pinned():
    # LIN-3993's S5 rerun: a liked 搁浅 by another artist passed, since the instruction names only the title
    catalog = [{"id": "c9", "text": "Swim", "list": "pool", "color": "blue"}]
    start = with_items(ROWS, other={"catalog": catalog})
    liked = {"id": "c9", "text": "Swim", "list": "pool", "color": "blue", "done": False}
    end = with_items(ROWS + [liked], start)

    verifier = compiled([entry("todo.items", "Swim", entity="new_row", field="text")], start=start, end=end)

    (expected,) = [a["expected"] for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert expected == {"id": "c9", "text": "Swim", "list": "pool", "color": "blue"}
    assert not passes(verifier, start, with_items(ROWS + [{**liked, "list": "other"}], start))
    assert passes(verifier, start, with_items(ROWS + [{**liked, "done": True}], start))


def test_required_changes_inside_two_selected_rows_name_each(monkeypatch):
    # sol's #305 round-2 case: a send named to 王芳 that also went to 张伟
    monkeypatch.setattr(spec_module, "_app_fields", lambda: NESTED)
    rows = [{**r, "steps": []} for r in ROWS]
    added = [{**r, "steps": [{"id": "s1", "text": "Stretch"}]} if r["id"] in ("t1", "t3") else r for r in rows]
    entries = [entry("todo.items[id=t3].steps", "Stretch", entity="new_row", field="text"),
               entry("todo.items[id=t1].steps", "Stretch", entity="new_row", field="text")]  # fmt: skip
    literals = [
        {"text": "Read", "entry": 0, "to": "key"},
        {"text": "Stretch", "entry": 0},
        {"text": "Stretch", "entry": 1},
    ]
    s = spec(entries, instruction='In "Read" add the step "Stretch"', literals=literals)

    with pytest.raises(SpecError, match=r"never names \['todo.items\[id=t1\]'\]"):
        compile_spec(s, bundle(with_items(rows)), bundle(with_items(added)))


@pytest.mark.parametrize("cls", ["incidental", "forbidden", "required"])
def test_a_discovered_value_from_a_row_only_the_end_holds_is_refused(cls):
    # LIN-3995's round 3: an incidental new-row field read from the added row passed compile, then visibility raised
    swim = entry("todo.items", "Swim", entity="new_row", field="text")
    read = {"class": cls, "path": "todo.items", "entity": "new_row", "field": "list",
            "value": {"discovered": "apps:todo.items[id=n1].list"}}  # fmt: skip

    with pytest.raises(
        SpecError, match=r"holds nothing in the start state: .*is a \{'target': \.\.\.\} or is left out"
    ):
        compiled([swim, read], instruction='Add "Swim"', literals=[{"text": "Swim", "entry": 0}])


def test_an_empty_discovered_source_is_refused_in_any_class():
    # sol's #310 round 1: an empty string skipped the truthiness check and bypassed discovery
    read = {
        "class": "incidental",
        "path": "todo.items",
        "entity": "new_row",
        "field": "list",
        "value": {"discovered": ""},
    }
    swim = entry("todo.items", "Swim", entity="new_row", field="text")

    with pytest.raises(SpecError, match=r"is not <apps\|os>:<path>"):
        compiled([swim, read], instruction='Add "Swim"', literals=[{"text": "Swim", "entry": 0}])


CHATS = [
    {"id": "w1", "isMuted": False, "isSticky": False, "user": {"name": "张伟", "wxid": "w1", "avatar": "a.jpg"}},
    {"id": "w2", "isMuted": True, "isSticky": False, "user": {"name": "王芳", "wxid": "w2", "avatar": "b.jpg"}},
]


def with_todo(**kw):
    return {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], **kw}}}


def test_a_row_is_keyed_by_a_field_one_level_deep_when_no_top_level_field_tells_it_apart():
    start, end = with_todo(chats=CHATS), with_todo(chats=[{**CHATS[0], "isMuted": True, "isSticky": True}, CHATS[1]])
    both = [
        entry("todo.chats", True, entity="row", key={"user.name": "张伟"}, field=f) for f in ("isMuted", "isSticky")
    ]

    verifier = compiled(both, start=start, end=end, instruction="把“张伟”的聊天设为免打扰并置顶",
                        literals=[{"text": "张伟", "entry": 0, "to": "key"}])  # fmt: skip

    assert [a["path"] for a in verifier["assertions"]] == ["todo.chats[id=w1].isMuted", "todo.chats[id=w1].isSticky"]
    assert passes(verifier, start, end) and not passes(verifier, start, start)
    assert natural_key(CHATS[0], CHATS) == {"user.name": "张伟"}
    assert natural_key(ROWS[2], ROWS) == {"text": "Read"}
    with pytest.raises(SpecError, match=r"readable fields are \['user.name'\]"):
        compiled(
            [entry("todo.chats", True, entity="row", key={"name": "张伟"}, field="isMuted")], start=start, end=end
        )
    with pytest.raises(SpecError, match="not the generated or owner fields"):
        compiled(
            [entry("todo.chats", True, entity="row", key={"user.wxid": "w1"}, field="isMuted")], start=start, end=end
        )


def test_a_row_key_field_the_instruction_never_states_is_refused():
    twins = [
        {**CHATS[0], "isAlert": True},
        {**CHATS[1], "user": {**CHATS[1]["user"], "name": "张伟"}, "isAlert": False},
    ]
    gyms = [*ROWS, {"id": "t4", "text": "Gym", "owner": "me", "done": False, "color": "red"}]
    start = with_todo(chats=twins, items=gyms)
    cases = [
        ("todo.chats", {"user.name": "张伟", "isAlert": True}, "isMuted", "张伟"),
        ("todo.items", {"text": "Gym", "color": "red"}, "done", "Gym"),
    ]

    for path, key, field, text in cases:
        with pytest.raises(SpecError, match="selects a row by key fields .* the instruction never states"):
            compiled([entry(path, True, entity="row", key=key, field=field)], start=start, end=start,
                     instruction=f"Do it for “{text}”", literals=[{"text": text, "entry": 0, "to": "key"}])  # fmt: skip


def test_a_key_bound_on_one_entry_of_a_row_names_that_row_only():
    end = with_todo(chats=[{**CHATS[0], "isMuted": True}, {**CHATS[1], "isSticky": True}])
    rows = [
        entry("todo.chats", True, entity="row", key={"user.name": n}, field=f)
        for n, f in (("张伟", "isMuted"), ("王芳", "isSticky"))
    ]

    with pytest.raises(SpecError, match="required entry 1 names a row the instruction never names by its key"):
        compiled(rows, start=with_todo(chats=CHATS), end=end, instruction="把“张伟”设为免打扰，并置顶王芳",
                 literals=[{"text": "张伟", "entry": 0, "to": "key"}])  # fmt: skip


@pytest.mark.parametrize(
    "forbidden, done",
    [
        (entry("todo.settings.font", cls="forbidden"), "'Sans' -> 'Mono'"),
        (entry("todo.items", cls="forbidden", entity="row", key={"text": "Read"}, field="done"), "True -> False"),
        (
            entry("providers.media.favorites", "/b.jpg", "forbidden", source="os", entity="member", change="added"),
            "'/b.jpg' added",
        ),
    ],
)
def test_a_forbidden_change_the_explorers_end_holds_is_refused(forbidden, done):
    rows = copy.deepcopy(ROWS)
    rows[2]["done"] = False
    end = with_todo(items=rows, settings={"theme": "dark", "font": "Mono"})
    end = {**end, "os": {"providers": {"media": {"favorites": ["/a.jpg", "/b.jpg"]}}}}
    dark = entry("todo.settings.theme", "dark")

    with pytest.raises(
        SpecError, match=f"the explorer's end holds the change this entry forbids \\({re.escape(done)}\\)"
    ):
        compiled([dark, forbidden], end=end)
    compiled([dark, forbidden], end=with_todo(settings={"theme": "dark", "font": "Sans"}))


def test_the_start_value_of_a_required_change_may_be_said_unbound():
    start, end = with_todo(settings={"size": 2}), with_todo(settings={"size": 3})
    size = [entry("todo.settings.size", 3)]

    compiled(size, start=start, end=end, instruction="把字号从 2 调到 3", literals=[{"text": "3", "entry": 0}])
    compiled(
        size,
        start=start,
        end=end,
        instruction="Move the size from level 2 to level 3",
        literals=[{"text": "3", "entry": 0}],
    )
    for said, unbound in (
        ("把字号从 4 调到 3", "4"),
        ("把字号从 3 调到 2", "2"),
        ("把字号调到 3，不是 2", "2"),
        ("把字号从 2 调到 3，再调回 2", "2"),
        ("把字号从 2 调到 3，再调回 ２", "2"),
        ("把字号从 2 调到 3，再调回 ²", "2"),
    ):
        with pytest.raises(SpecError, match=rf"literals \['{unbound}'\] are bound to no entry"):
            compiled(size, start=start, end=end, instruction=said, literals=[{"text": "3", "entry": 0}])


def test_a_required_member_written_in_its_field_is_told_where_its_value_goes():
    removed = entry("providers.media.favorites", source="os", entity="member", change="removed", field="/a.jpg")

    with pytest.raises(SpecError, match=r"a member is the value, \{'target': '/a.jpg'\}, with no field"):
        compiled([removed], end={**START, "os": {"providers": {"media": {"favorites": []}}}})


def test_a_key_bound_on_one_entry_names_every_entry_of_that_row():
    rows = copy.deepcopy(ROWS)
    rows[2].update(done=False, color="red")
    read = [entry("todo.items", False, entity="row", key={"text": "Read"}, field="done"),
            entry("todo.items", "red", entity="row", key={"text": "Read"}, field="color")]  # fmt: skip

    verifier = compiled(read, end=with_todo(items=rows), instruction='把 "Read" 标为未完成，颜色设为 "red"',
                        literals=[{"text": "Read", "entry": 0, "to": "key"}, {"text": "red", "entry": 1}])  # fmt: skip

    assert [a["path"] for a in verifier["assertions"]] == ["todo.items[id=t3].done", "todo.items[id=t3].color"]


def test_a_second_field_a_new_row_copies_from_its_item_is_refused_as_a_required_entry():
    # LIN-3993 round 4 row 6: a required artist beside the title let the judge read the partial probe as completed
    start = with_items(ROWS, other={"catalog": [{"id": "c9", "text": "Swim", "list": "pool", "color": "blue"}]})
    end = with_items(ROWS + [{"id": "c9", "text": "Swim", "list": "pool", "color": "blue", "done": False}], start)
    swim = entry("todo.items", "Swim", entity="new_row", field="text")

    with pytest.raises(
        SpecError, match=r"\['list'\] are copied from the item .* by 'text': make \['list'\] incidental"
    ):
        compiled([swim, entry("todo.items", "pool", entity="new_row", field="list")], start=start, end=end)
    verifier = compiled([swim, entry("todo.items", "pool", "incidental", entity="new_row", field="list")],
                        start=start, end=end, instruction='Add "Swim" from "pool"',
                        literals=[{"text": "Swim", "entry": 0}, {"text": "pool", "entry": 1}])  # fmt: skip
    assert passes(verifier, start, end)
    assert not passes(
        verifier, start, with_items(ROWS + [{"id": "c9", "text": "Swim", "list": "gym", "color": "blue"}], start)
    )
    # sol's #320 round 2: an incidental copy stating another value than the item's would pass unchecked
    with pytest.raises(SpecError, match=r"\['list'\] are copied from the item .* which holds \['pool'\]"):
        compiled([swim, entry("todo.items", "gym", "incidental", entity="new_row", field="list")],
                 start=start, end=end, instruction='Add "Swim" from "gym"',
                 literals=[{"text": "Swim", "entry": 0}, {"text": "gym", "entry": 1}])  # fmt: skip
    # sol's #320 round 3: a spare option holding the item's value leaves the stated one unchecked
    with pytest.raises(SpecError, match="states exactly that value, or none"):
        compiled([swim, entry("todo.items", "gym", "incidental", entity="new_row", field="list", match="any_of",
                              options=["gym", "pool"])],
                 start=start, end=end, instruction='Add "Swim" from "gym"',
                 literals=[{"text": "Swim", "entry": 0}, {"text": "gym", "entry": 1}])  # fmt: skip
    compiled([swim, entry("todo.items", cls="incidental", entity="new_row", field="list")], start=start, end=end)
    compiled([entry("todo.items", "Swim", entity="new_row", field="text"),
              entry("todo.items", "home", entity="new_row", field="list")])  # fmt: skip
    # Codex's #320 case: an uncopied required field first leaves the one copied field allowed
    noted = with_items(ROWS + [{"id": "c9", "text": "Swim", "list": "pool", "color": "blue", "note": "n7"}], start)
    compiled([entry("todo.items", "n7", entity="new_row", field="note"), swim], start=start, end=noted)


@pytest.mark.parametrize(
    "shown", ["刚刚", "3分钟前", "两小时前", "just now", "5 minutes ago", "an hour ago", "5m", "3h"]
)
def test_a_time_shown_relative_to_now_is_never_required(shown):
    # LIN-3993 round 4 row 7: X shows a new post's time as "刚刚", derived from createdAt
    end = with_items(ROWS + [{**NEW_ROWS[0], "time": shown}])

    with pytest.raises(SpecError, match="is a time shown relative to now"):
        compiled([entry("todo.items", "Swim", entity="new_row", field="text"),
                  entry("todo.items", shown, entity="new_row", field="time")], end=end)  # fmt: skip
    compiled([entry("todo.items", "Swim", entity="new_row", field="text")], end=end)


@pytest.mark.parametrize("value", ["15 minutes", "now", "3分钟", "刚刚", "just now", "5m"])
def test_a_duration_or_a_text_outside_a_time_field_is_no_relative_time(value):
    # sol's #320 round 1: a note whose content is "just now" is the user's text, not a derived time
    compiled([entry("todo.settings.theme", value)])
    compiled(
        [entry("todo.items", value, entity="new_row", field="text")],
        end=with_items(ROWS + [{**NEW_ROWS[0], "text": value}]),
    )


def test_a_quoted_id_must_be_shown_on_screen():
    # LIN-3995's author A/B: "set the city to 'chongqing'" quotes an id no screen shows
    from examples.experimental.cua_synth.v2.frames import Frame, Text
    from examples.experimental.cua_synth.v2.gate import visibility

    start = with_items(
        ROWS, other={"liked": {"likedPostIds": ["p_77"]}, "cities": {"bj": {"id": "bj", "name": "北京"}}}
    )
    for quoted in ("t3", "p_77", "bj"):
        end = {**start, "apps": {**start["apps"], "todo": {**start["apps"]["todo"], "cityId": quoted}}}
        s = spec([entry("todo.cityId", quoted)])
        hidden = visibility(s, bundle(start), bundle(end), [Frame(0, (1, 1), (Text("Read", (0, 0, 1, 1)),))])
        shown = visibility(s, bundle(start), bundle(end), [Frame(0, (1, 1), (Text(quoted, (0, 0, 1, 1)),))])
        assert (hidden.ok, shown.ok) == (False, True), quoted
    assert spec_module.quoted_ids(spec([entry("todo.settings.theme", "dark")]), bundle(start), bundle(START)) == []


def test_a_quoted_text_bound_as_a_plain_value_is_no_id():
    # sol's #321 round 1: a font level "3" beside a contact id 3, and a city id quoted in ‘…’
    start = with_items(ROWS + [{"id": "3", "text": "Swim"}], other={"weather": {"selectedCityId": "bj"}})
    level = spec([entry("todo.settings.theme", "3")], instruction='Set the theme to level "3"',
                 literals=[{"text": "3", "entry": 0}])  # fmt: skip
    assert spec_module.quoted_ids(level, bundle(start), bundle(start)) == []


@pytest.mark.parametrize("quote", ['"{}"', "‘{}’", "＂{}＂"])
def test_an_id_bound_to_an_id_field_is_quoted_in_any_quotes(quote):
    start = with_items(ROWS + [{"id": "3", "text": "Swim"}])
    city = spec([entry("todo.settings.theme", "dark"), entry("todo.cityId", "t3", "incidental")],
                instruction=f'Set "dark" for {quote.format("t3")}',
                literals=[{"text": "dark", "entry": 0}, {"text": "t3", "entry": 1}])  # fmt: skip
    assert spec_module.quoted_ids(city, bundle(start), bundle(start)) == ["t3"]


def test_an_id_bound_to_an_id_field_stays_an_id_when_also_bound_as_a_plain_value():
    # sol's #321 round 2: a second, plain binding of the same text must not hide the id binding
    start = with_items(ROWS)
    city = spec([entry("todo.settings.theme", "t3"), entry("todo.cityId", "t3", "incidental")],
                instruction='Set "t3"', literals=[{"text": "t3", "entry": 0}, {"text": "t3", "entry": 1}])  # fmt: skip
    assert spec_module.quoted_ids(city, bundle(start), bundle(start)) == ["t3"]
    # sol's round 3: the id entry left unbound, its value said as a word, and the text bound only to a plain entry
    word = spec([entry("todo.settings.theme", "t3", "incidental"), entry("todo.cityId", "t3")],
                instruction='Set "t3"', literals=[{"text": "t3", "entry": 0}])  # fmt: skip
    assert spec_module.quoted_ids(word, bundle(start), bundle(start)) == ["t3"]
