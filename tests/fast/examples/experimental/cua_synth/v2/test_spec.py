"""The spec compiler (design §3 S3, D6): what each entry compiles to, what it refuses, and the compiled matchers fuzzed
against MobileGym's own assertion code."""

import random
import types

import pytest
from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import assertion_check
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.spec import AuthorReply, Spec, SpecError, compile_spec, instruction_literals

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


def bundle(state=START) -> Bundle:
    return Bundle("mobilegym", "start", {"apps": state["apps"], "os": state["os"], "route": {}}, 0)


def spec(instruction="Do it", entries=(), literals=(), app="todo") -> Spec:
    reply = AuthorReply.model_validate(
        {"instruction": instruction, "entries": list(entries), "literals": list(literals)}
    )
    return Spec.from_reply(reply, app)


def entry(path, value=None, cls="required", **kw):
    return {"class": cls, "path": path, **({"value": {"target": value}} if value is not None else {}), **kw}


def test_a_field_compiles_to_eq_and_its_exact_path():
    verifier = compile_spec(spec(entries=[entry("todo.settings.theme", "dark")]), bundle())

    assert verifier == {
        "kind": "assert",
        "assertions": [{"source": "apps", "path": "todo.settings.theme", "op": "eq", "expected": "dark"}],
        "expected_changes": ["apps.todo.settings.theme"],
    }


def test_a_row_by_a_natural_key_and_its_owner_compiles_to_a_list_match_and_its_row_identity():
    row = entry("todo.items", True, entity="row", key={"text": "Gym", "owner": "me"}, field="done")

    verifier = compile_spec(spec(entries=[row]), bundle())

    assert verifier["assertions"] == [
        {
            "source": "apps",
            "path": "todo.items",
            "op": "contains",
            "expected": {"text": "Gym", "owner": "me", "done": True},
        }
    ]
    assert verifier["expected_changes"] == ["apps.todo.items[id=t1].done", "apps.todo.items._relative_order"]


def test_a_row_by_one_key_field_uses_a_selector_and_allows_its_clock_stamp():
    row = entry("todo.items", False, entity="row", key={"text": "Read"}, field="done")

    verifier = compile_spec(spec(entries=[row]), bundle())

    assert verifier["assertions"][0]["path"] == "todo.items[text=Read].done"
    assert "apps.todo.items[id=t3].updatedAt" in verifier["expected_changes"]


def test_new_rows_compile_to_one_exactly_once_match_each_and_a_counted_addition():
    entries = [
        entry("todo.items", "Swim", entity="new_row", field="text", row="a"),
        entry("todo.items", "me", entity="new_row", field="owner", row="a"),
        entry("todo.items", "Run", entity="new_row", field="text", row="b"),
    ]

    verifier = compile_spec(spec(entries=entries), bundle())

    assert [a["expected"] for a in verifier["assertions"]] == [{"text": "Swim", "owner": "me"}, {"text": "Run"}]
    assert {a["op"] for a in verifier["assertions"]} == {"new_contains_exactly_once"}
    assert verifier["expected_changes"] == ["apps.todo.items[+2]"]


def test_members_compile_to_contains_and_not_contains():
    entries = [
        entry("providers.media.favorites", "/b.jpg", source="os", entity="member"),
        entry("providers.media.favorites", "/a.jpg", source="os", entity="member", change="removed"),
    ]

    verifier = compile_spec(spec(entries=entries), bundle())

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

    verifier = compile_spec(spec(entries=entries), bundle())

    assert len(verifier["assertions"]) == 1
    assert verifier["expected_changes"] == ["apps.todo.settings.theme", "apps.todo.settings.font"]


def test_a_discovered_value_is_read_from_the_start_and_frozen():
    copied = {
        "class": "required",
        "path": "todo.settings.font",
        "value": {"discovered": "apps:todo.items[id=t3].text"},
    }

    verifier = compile_spec(spec(entries=[copied]), bundle())

    assert verifier["assertions"][0]["expected"] == "Read"


@pytest.mark.parametrize(
    "entries, literals, error",
    [
        ([], [], "at least one required entry"),
        ([entry("todo.settings.theme")], [], "states its value"),
        ([entry("other.x", 2)], [], "starts at the task's app"),
        ([entry("todo.items", True, entity="row", key={"text": "Gym"}, field="done")], [], "selects 2 rows"),
        ([entry("todo.items", True, entity="row", key={"text": "Nope"}, field="done")], [], "selects 0 rows"),
        ([entry("todo.items", True, entity="row", field="done")], [], "natural key"),
        ([entry("todo.settings.theme", True, entity="row", key={"a": 1}, field="x")], [], "not a list"),
        ([entry("todo.items", "x", entity="new_row")], [], "names its field"),
        ([entry("todo.titleDraft", "milk")], [], "draft"),
        ([entry("todo.settings.theme", "dark", match="any_of", options=["dark"])], [], "at least two options"),
        ([entry("todo.settings.theme", "dark", match="any_of", options=["a", "b"])], [], "the value among them"),
        ([entry("todo.settings.theme", 3, match="normalized")], [], "normalized"),
        ([entry("todo.items", "x", entity="new_row", field="text", match="normalized")], [], "normalized"),
        (
            [{"class": "required", "path": "todo.settings.font", "value": {"discovered": "apps:todo.nope"}}],
            [],
            "nothing",
        ),
        (
            [{"class": "required", "path": "todo.settings.font", "value": {"discovered": "todo.items"}}],
            [],
            "<apps|os>",
        ),
        ([entry("todo.settings.theme", "dark")], [{"text": "blue", "entry": 0}], "not in the instruction"),
        ([entry("todo.settings.theme", "dark")], [{"text": "Do", "entry": 3}], "lacks"),
        ([entry("todo.settings.theme", "dark")], [{"text": "Do", "entry": 0, "to": "key"}], "has none"),
        ([entry("todo.settings[bad")], [], "not a key"),
    ],
)
def test_the_compiler_refuses_what_it_cannot_check_exactly(entries, literals, error):
    with pytest.raises(SpecError, match=error):
        compile_spec(spec(entries=entries, literals=literals), bundle())


def test_every_quoted_text_and_number_in_the_instruction_is_bound():
    entries = [entry("todo.settings.theme", "dark")]
    unbound = spec('Set the theme to "dark" at 5:00', entries, [{"text": "dark", "entry": 0}])
    bound = spec(
        'Set the theme to "dark" at 5:00', entries, [{"text": "dark", "entry": 0}, {"text": "5:00", "entry": 0}]
    )

    with pytest.raises(SpecError, match=r"\['5:00'\]"):
        compile_spec(unbound, bundle())
    compile_spec(bound, bundle())
    assert instruction_literals("Rename 「旧」 to 'new' and call 13800138000") == ["旧", "new", "13800138000"]


def test_a_spec_round_trips_through_its_versioned_dict():
    s = spec(entries=[entry("todo.settings.theme", "dark")])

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
    exact = compile_spec(spec(entries=[entry("todo.settings.theme", "dark")]), bundle())
    loose = compile_spec(spec(entries=[entry("todo.settings.theme", "dark", match="normalized")]), bundle())
    anyof = compile_spec(
        spec(entries=[entry("todo.settings.theme", "dark", match="any_of", options=["dark", "black"])]), bundle()
    )
    for value in rng.sample(VALUES + ["black", "Black"], 12):
        end = with_theme(value)
        assert passes(exact, START, end) is (value == "dark"), value
        assert passes(loose, START, end) is (isinstance(value, str) and "dark" in value.casefold()), value
        assert passes(anyof, START, end) is (value in ("dark", "black")), value


@pytest.mark.parametrize("seed", range(5))
def test_fuzzed_row_and_new_row_matchers_follow_the_selected_row_only(seed):
    rng = random.Random(seed)
    row = compile_spec(
        spec(entries=[entry("todo.items", True, entity="row", key={"text": "Gym", "owner": "me"}, field="done")]),
        bundle(),
    )
    new = compile_spec(spec(entries=[entry("todo.items", "Swim", entity="new_row", field="text")]), bundle())
    for _ in range(20):
        rows = [dict(r) for r in ROWS]
        target, other = rng.choice([(0, 1), (0, 2), (1, 0)])
        rows[target]["done"] = rng.choice([True, False, 1, "true"])
        added = rng.choice([[], [{"id": "n1", "text": "Swim"}], [{"id": "t1x", "text": "swim"}],
                            [{"id": "n1", "text": "Swim"}, {"id": "n2", "text": "Swim"}]])  # fmt: skip
        if rng.random() < 0.3:
            rows[other]["text"] = "Swim"
        end = {**START, "apps": {**START["apps"], "todo": {**START["apps"]["todo"], "items": rows + added}}}
        want_row = (
            rows[0]["done"] == True and rows[0]["text"] == "Gym"
        )  # noqa: E712  MobileGym matches by ==, so 1 passes
        assert passes(row, START, end) is want_row, (rows, added)
        assert passes(new, START, end) is (sum(r["text"] == "Swim" for r in added) == 1), (rows, added)
