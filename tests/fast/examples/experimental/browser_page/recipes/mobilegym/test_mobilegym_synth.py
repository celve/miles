"""Synthesized MobileGym records: validation, assertions, and (with a MobileGym checkout on MOBILEGYM_ROOT) bench_env."""

import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import mobilegym_adapter
import mobilegym_synth
import pytest

ROOT = os.environ.get("MOBILEGYM_ROOT", "")
needs_mobilegym = pytest.mark.skipif(
    not (Path(ROOT) / "bench_env").is_dir(), reason="needs a MobileGym checkout on MOBILEGYM_ROOT"
)
TEMPLATE = {"task_id": "wechat.ToggleDiscoverEntry", "task_seed": 7, "suite": "wechat", "apps": ["wechat"]}
FREE = {
    "task_id": "synth.notes-1",
    "suite": "notes",
    "instruction": "Add a note titled Groceries",
    "synth": {"apps": ["notes"], "difficulty": "L2"},
    "verifier": {
        "kind": "assert",
        "assertions": [{"path": "notes.notes", "op": "new_contains", "expected": {"title": "Groceries"}}],
        "expected_changes": ["notes.notes"],
    },
}


def judge_input(init: dict, final: dict, answer: str | None = None, route=None):
    return SimpleNamespace(
        apps_init=init.get("apps", {}),
        apps=final.get("apps", {}),
        os_init=init.get("os", {}),
        os=final.get("os", {}),
        init_obs=SimpleNamespace(route={}),
        route=route or {},
        answer=answer,
    )


@pytest.mark.parametrize(
    "record",
    [
        {**TEMPLATE, "params": {"entry": "live"}, "patches": [{"apps": {}}], "instruction": "Hide Live"},
        {**TEMPLATE, "verifier": {"kind": "judge", "params": {"toggle": True}}},
        FREE,
    ],
)
def test_task_record_accepts_synthesized_records(record):
    assert mobilegym_adapter.task_record(record) is record


@pytest.mark.parametrize(
    "change",
    [
        {"params": ["entry"]},
        {"instruction": "  "},
        {"patches": {"apps": {}}},
        {"patches": [{"apps": 5}]},
        {"patches": [{"dom": {}}]},
        {"verifier": {"kind": "assert", "assertions": [{"op": "any_of", "expected": [5]}]}},
        {"reference": "yes"},
        {"verifier": {"kind": "js"}},
        {"verifier": {"kind": "assert", "assertions": []}},
        {"verifier": {"kind": "assert", "assertions": [{"op": "regex"}]}},
        {"verifier": {"kind": "assert", "assertions": [{"source": "dom"}]}},
        {"verifier": {"kind": "assert", "assertions": [{"op": "any_of", "expected": [{"op": "nope"}]}]}},
        {"synth": {"apps": []}},
        {"synth": {"apps": ["notes"], "difficulty": "L9"}},
        {"verifier": {"kind": "judge"}},
        {"params": {"x": 1}},
    ],
)
def test_task_record_refuses_a_malformed_synthesized_record(change):
    with pytest.raises(ValueError):
        mobilegym_adapter.task_record({**FREE, **change})


@pytest.mark.parametrize("changes", [[5], ["wechat.discover"], "x"])
def test_a_judge_verifier_takes_no_expected_changes(changes):
    record = {**TEMPLATE, "verifier": {"kind": "judge", "params": {}, "expected_changes": changes}}
    with pytest.raises(mobilegym_synth.InvalidRecord, match="expected_changes"):
        mobilegym_adapter.task_record(record)


def test_plain_records_take_the_unchanged_path():
    assert not mobilegym_synth.has_fields({"task_id": "alipay.CheckBalance", "task_seed": 1})


STATE = {
    "apps": {
        "notes": {"notes": [{"id": "n1", "title": "Old"}], "settings": {"sort": "date"}},
        "wechat": {"contacts": [{"wxid": "u1", "name": "Alice", "city": "Paris"}]},
    },
    "os": {"hardware": {"wifi": True}, "activeAppId": "notes", "runningApps": ["notes", "wechat"]},
}
APPS = ["notes", "wechat"]


@pytest.mark.parametrize(
    "assertion,final_change,answer,passed",
    [
        (
            {"path": "notes.settings.sort", "op": "eq", "expected": "title"},
            ("notes", "settings", "sort", "title"),
            None,
            True,
        ),
        ({"path": "notes.settings.sort", "op": "eq", "expected": "title"}, None, None, False),
        (
            {"path": "wechat.contacts[name=Alice].city", "expected": "Oslo"},
            ("wechat", "contacts", 0, "city", "Oslo"),
            None,
            True,
        ),
        ({"path": "wechat.contacts[name=Bob].city", "op": "absent"}, None, None, True),
        ({"path": "notes.settings.sort", "op": "changed"}, None, None, False),
        ({"path": "notes.settings.sort", "op": "changed"}, ("notes", "settings", "sort", "x"), None, True),
        ({"source": "os", "path": "hardware.wifi", "op": "eq", "expected": True}, None, None, True),
        ({"source": "answer", "op": "contains", "expected": "paris"}, None, "It is PARIS", True),
        ({"source": "answer", "op": "contains", "expected": "paris"}, None, None, False),
        ({"path": "notes.notes", "op": "contains", "expected": {"title": "Old"}}, None, None, True),
        ({"path": "notes.notes", "op": "new_contains", "expected": {"title": "Old"}}, None, None, False),
        ({"path": "notes.notes", "op": "nonempty"}, None, None, True),
        ({"path": "notes.notes", "op": "length_at_least", "expected": 2}, None, None, False),
        (
            {
                "op": "any_of",
                "expected": [
                    {"path": "notes.settings.sort", "expected": "x"},
                    {"source": "os", "path": "hardware.wifi", "expected": True},
                ],
            },
            None,
            None,
            True,
        ),
        ({"path": "notes.settings.sort", "expected": "date", "initial_must_differ": True}, None, None, False),
    ],
)
def test_assertions_follow_openmobile2_semantics(assertion, final_change, answer, passed):
    final = copy.deepcopy(STATE)
    if final_change:
        *path, value = final_change
        node = final["apps"]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    check = mobilegym_synth.assertion_check(assertion, judge_input(STATE, final, answer), APPS)
    assert check["passed"] is passed


@pytest.mark.parametrize(
    "assertion",
    [
        {"path": "", "op": "contains", "expected": {"wechat": {}}},
        {"path": "wechat.contacts", "op": "nonempty"},
        {"source": "os", "path": "activeAppId", "op": "eq", "expected": "wechat"},
        {"source": "route", "path": "path", "op": "eq", "expected": "/chat/u1"},
    ],
)
def test_assertions_observe_only_the_tasks_apps(assertion):
    final = copy.deepcopy(STATE)
    final["os"]["activeAppId"] = "wechat"
    route = {"app": "wechat", "path": "/chat/u1"}
    assert mobilegym_synth.assertion_check(assertion, judge_input(STATE, final, route=route), APPS)["passed"]
    assert not mobilegym_synth.assertion_check(assertion, judge_input(STATE, final, route=route), ["notes"])["passed"]


@pytest.mark.parametrize(
    "change",
    [
        {"patches": [{"apps": {"wechat": {"contacts": []}}}]},
        {"patches": [{"os": {"providers": {}}}]},
        {"verifier": {"kind": "assert", "assertions": [{"path": "", "op": "nonempty"}]}},
        {"verifier": {"kind": "assert", "assertions": [{"path": "wechat.contacts", "op": "nonempty"}]}},
        {"verifier": {"kind": "assert", "assertions": [{"op": "any_of", "expected": [{"path": "wechat.x"}]}]}},
        {"verifier": {**FREE["verifier"], "expected_changes": ["apps.wechat.contacts"]}},
    ],
)
def test_a_record_sets_up_and_judges_only_its_tasks_apps(change):
    record = {**FREE, **change}
    mobilegym_adapter.task_record(record)
    with pytest.raises(mobilegym_synth.InvalidRecord):
        mobilegym_synth.check_scope(record, ["notes"])
    mobilegym_synth.check_scope(FREE, ["notes"])
    mobilegym_synth.check_scope({**FREE, "patches": [{"os": {"hardware": {"wifi": False}}}]}, ["notes"])


def test_an_assertion_reads_every_os_path_such_as_the_media_store_gallery_writes():
    favorite = {"source": "os", "path": "providers.media.favorites", "op": "contains", "expected": "/sdcard/a.jpg"}
    final = copy.deepcopy(STATE)
    final["os"]["providers"] = {"media": {"favorites": ["/sdcard/a.jpg"]}}
    assert mobilegym_synth.assertion_check(favorite, judge_input(STATE, final), ["gallery"])["passed"]
    assert not mobilegym_synth.assertion_check(favorite, judge_input(STATE, STATE), ["gallery"])["passed"]
    mobilegym_synth.check_scope({**FREE, "verifier": {"kind": "assert", "assertions": [favorite]}}, ["notes"])


def test_an_os_key_with_dots_is_read_as_a_quoted_literal_and_a_malformed_path_is_refused():
    path = 'services.alarm_manager.alarms["com.android.deskclock:a2"].enabled'
    enabled = {"source": "os", "path": path, "op": "eq", "expected": True}
    final = copy.deepcopy(STATE)
    final["os"]["services"] = {"alarm_manager": {"alarms": {"com.android.deskclock:a2": {"enabled": True}}}}
    assert mobilegym_synth.assertion_check(enabled, judge_input(STATE, final), ["clock"])["passed"]
    assert not mobilegym_synth.assertion_check(enabled, judge_input(STATE, STATE), ["clock"])["passed"]
    for bad in ('alarms["a2"', "alarms..x", "alarms."):
        with pytest.raises(mobilegym_synth.InvalidRecord, match="path step"):
            mobilegym_synth.check_record(
                {**FREE, "verifier": {"kind": "assert", "assertions": [{**enabled, "path": bad}]}}
            )


def test_new_contains_finds_only_rows_the_episode_added():
    final = copy.deepcopy(STATE)
    final["apps"]["notes"]["notes"].append({"id": "n2", "title": "Groceries", "body": "milk"})
    assertion = {"path": "notes.notes", "op": "new_contains", "expected": {"title": "groceries"}}
    assert not mobilegym_synth.assertion_check(assertion, judge_input(STATE, final), APPS)[
        "passed"
    ]  # exact field match
    assertion["expected"] = {"title": "Groceries"}
    assert mobilegym_synth.assertion_check(assertion, judge_input(STATE, final), APPS)["passed"]
    twice = {**assertion, "op": "new_contains_exactly_once"}
    final["apps"]["notes"]["notes"].append({"id": "n3", "title": "Groceries"})
    assert not mobilegym_synth.assertion_check(twice, judge_input(STATE, final), APPS)["passed"]


@pytest.mark.parametrize("op", ["new_contains", "new_contains_exactly_once"])
def test_an_existing_row_edited_in_place_is_not_new(op):
    final = copy.deepcopy(STATE)
    final["apps"]["notes"]["notes"][0] = {"id": "n1", "title": "Alipay Balance", "content": "100023.46"}
    assertion = {"path": "notes.notes", "op": op, "expected": {"title": "Alipay Balance", "content": "100023.46"}}
    assert not mobilegym_synth.assertion_check(assertion, judge_input(STATE, final), APPS)["passed"]
    final["apps"]["notes"]["notes"].append({"id": "n9", "title": "Alipay Balance", "content": "100023.46"})
    assert mobilegym_synth.assertion_check(assertion, judge_input(STATE, final), APPS)["passed"]


def test_each_row_is_judged_by_its_own_identity_in_a_mixed_list():
    init = {"apps": {"notes": {"rows": [{"id": "a", "t": 0}, {"key": "k", "t": 0}, {"t": 0}]}}, "os": {}}
    final = copy.deepcopy(init)
    final["apps"]["notes"]["rows"][0]["t"] = 1
    final["apps"]["notes"]["rows"][1]["t"] = 1
    for expected in ({"id": "a", "t": 1}, {"key": "k", "t": 1}):
        assertion = {"path": "notes.rows", "op": "new_contains", "expected": expected}
        assert not mobilegym_synth.assertion_check(assertion, judge_input(init, final), ["notes"])["passed"]
    final["apps"]["notes"]["rows"].append({"id": "b", "t": 1})
    assertion = {"path": "notes.rows", "op": "new_contains_exactly_once", "expected": {"t": 1}}
    assert mobilegym_synth.assertion_check(assertion, judge_input(init, final), ["notes"])["passed"]


def test_a_row_selector_selects_inside_a_map_keyed_by_its_rows_ids_as_in_a_list():
    init = {"apps": {"redbook": {"notes": {"n1": {"id": "n1", "title": "Old", "tags": []}}}}, "os": {}}
    final = copy.deepcopy(init)
    final["apps"]["redbook"]["notes"]["n2"] = {"id": "n2", "title": "New", "tags": ["a"]}
    del final["apps"]["redbook"]["notes"]["n1"]
    checks = [
        ({"path": "redbook.notes", "op": "new_contains_exactly_once", "expected": {"title": "New"}}, True),
        ({"path": "redbook.notes[title=New].tags", "op": "eq", "expected": ["a"]}, True),
        ({"path": "redbook.notes[title=New].pinned", "op": "absent"}, True),
        ({"path": "redbook.notes[id=n1]", "op": "absent"}, True),
        ({"path": "redbook.notes[id=n1]", "op": "changed"}, True),
        ({"path": "redbook.notes[title=New].tags", "op": "eq", "expected": []}, False),
    ]
    for assertion, passed in checks:
        assert mobilegym_synth.assertion_check(assertion, judge_input(init, final), ["redbook"])["passed"] is passed


def test_rows_without_an_identity_are_new_only_beyond_the_rows_already_there():
    init = {"apps": {"notes": {"tags": [{"name": "a"}]}}, "os": {}}
    final = {"apps": {"notes": {"tags": [{"name": "a"}, {"name": "a"}]}}, "os": {}}
    assertion = {"path": "notes.tags", "op": "new_contains_exactly_once", "expected": {"name": "a"}}
    assert mobilegym_synth.assertion_check(assertion, judge_input(init, final), ["notes"])["passed"]
    assert not mobilegym_synth.assertion_check(assertion, judge_input(init, init), ["notes"])["passed"]


@pytest.mark.parametrize(
    "op,expected,answer,passed",
    [
        ("contains", "超出预算", "超出预算", True),
        ("contains", "超出预算", "价格 3401.11 元，超出预算。", True),
        ("contains", "超出预算", "没有超出预算", False),
        ("contains", "在预算内", "不在预算内", False),
        ("not_contains", "超出预算", "没有超出预算", True),
        ("contains", "over budget", "It is not over budget", False),
        ("contains", "wxid_boss_007", "Boss 的微信号是wxid_boss_007", True),
        ("contains", "wxid_boss_007", "wxid_boss_0079", False),
        ("contains", "100023.46", "余额 100023.46 元", True),
        ("contains", "100023.46", "100023.467", False),
        ("eq", "1", "1条", True),
        ("eq", 1, "共1条", True),
        ("eq", "1", "现在私密便签共有1条", False),
        ("contains", 1, "现在私密便签共有1条", True),
        ("eq", "1", "不是1条", False),
        ("contains", "1", "不是1条", False),
        ("eq", "5", ".5", False),
        ("eq", "12.5", "¥12.5", True),
        ("contains", "超出预算", "超出预算不成立", False),
        ("contains", "超出预算", "超出预算，不建议购买", True),
        ("eq", "1", "11", False),
        ("eq", "1", "从2条变成1条", False),
        ("eq", "1", "1以下", False),
        ("contains", "1", "1以下", False),
        ("contains", "超出预算", "超出预算是错误判断", False),
        ("contains", "超出预算", "结论：超出预算", True),
        ("eq", "Site Visit", "site visit.", True),
        ("eq", "Site Visit", "Site Visit tomorrow", False),
        ("contains", "wxid_test", "wxid_test 是你的微信号", True),
        ("contains", "wxid_test", "你的微信号是 wxid_test", True),
        ("contains", "wxid_test", "wxid_test is your WeChat ID.", True),
        ("contains", "wxid_test", "wxid_test 不是你的微信号", False),
        ("contains", "wxid_test", "wxid_test 是错的", False),
        ("contains", "wxid_test", "wxid_test 是你的微信号吗？", False),
        ("contains", "wxid_test", "wxid_test 是你的微信号？", False),
        ("contains", "wxid_test", "wxid_test 是你的微信号？对吗", False),
        ("contains", "wxid_test", "wxid_test is not your WeChat ID", False),
        ("contains", "wxid_test", "wxid_test is neither your WeChat ID nor your phone number", False),
        ("contains", "wxid_test", "wxid_test 是你的微信号还是手机号", False),
        ("contains", "wxid_test", "wxid_test 是谣言", False),
        ("contains", "wxid_test", "wxid_test 是你的昵称，不是微信号", False),
        ("contains", "wxid_test", "wxid_test is your display name, not your WeChat ID", False),
        ("contains", "wxid_test", "“wxid_test 是你的微信号？”", False),
        ("contains", "wxid_test", "wxid_test 是你的微信号。", True),
        ("contains", "wxid_test", "“wxid_test 是你的微信号”", True),
        ("contains", "wxid_test", "wxid_test 是你的微信号以外的字符串", False),
        ("contains", "wxid_test", "wxid_test is your non-WeChat ID", False),
        ("contains", "wxid_test", "wxid_test is your display name. Your WeChat ID is wxid_actual", False),
        ("contains", "wxid_test", "wxid_test is your", False),
        ("contains", "wxid_test", "wxid_test isyour WeChat ID", False),
        ("contains", "wxid_test", "wxid_test 是你的账号", True),
        ("contains", "超出预算", "超出预算是谣言", False),
        ("contains", "wxid_test", "不，wxid_test 是", False),
        ("contains", 1, "1 是你的条数", False),
    ],
)
def test_answer_assertions_match_whole_tokens_and_respect_negation(op, expected, answer, passed):
    assertion = {"source": "answer", "path": "", "op": op, "expected": expected}
    assert mobilegym_synth.assertion_check(assertion, judge_input(STATE, STATE, answer), APPS)["passed"] is passed


# ---- with MobileGym's bench_env --------------------------------------------------------------------------------


@pytest.fixture
def flow():
    for path in (ROOT, os.path.join(ROOT, "mobilegym-rl")):
        if path not in sys.path:
            sys.path.insert(0, path)
    flow, _ = mobilegym_adapter._mobilegym()
    return flow


def observation(state: dict):
    from bench_env.env.base import Observation

    return Observation(state=state, route={})


def discover_state(**visible) -> dict:
    return {"apps": {"wechat": {"settings": {"discover": {k: {"visible": v} for k, v in visible.items()}}}}, "os": {}}


@needs_mobilegym
def test_pinned_params_and_instruction_reach_the_template(flow):
    record = {**TEMPLATE, "params": {"entry": "live", "toggle": True}, "instruction": "Show Live on Discover"}
    task = mobilegym_synth.load_task(flow, record)
    assert task.params["entry"] == "live" and task.params["toggle"] is True
    assert {"entry", "toggle"} <= task._user_params
    assert task.description == "Show Live on Discover"
    with pytest.raises(ValueError, match="no parameters"):
        mobilegym_synth.load_task(flow, {**TEMPLATE, "params": {"contact": "x"}})


@needs_mobilegym
def test_judge_verifier_uses_its_own_params_on_the_templates_check(flow):
    from bench_env.task.judge import JudgeInput

    record = {**TEMPLATE, "params": {"entry": "live", "toggle": True}}
    task = mobilegym_synth.load_task(flow, record)
    oracle = mobilegym_synth.criteria_patch(task, list(task.criteria))
    assert oracle == {"apps": {"wechat": {"settings": {"discover": {"live": {"visible": True}}}}}}
    init, final = discover_state(live=False, games=False), discover_state(live=True, games=False)
    judge_input_ = JudgeInput(observation(init), observation(final))
    assert mobilegym_synth.judge_task(task, record).evaluate(judge_input_).success
    wrong = {**record, "verifier": {"kind": "judge", "params": {"entry": "games"}}}
    assert (
        not mobilegym_synth.judge_task(mobilegym_synth.load_task(flow, record), wrong).evaluate(judge_input_).success
    )


@needs_mobilegym
def test_assert_verifier_judges_with_side_effects(flow):
    from bench_env.task.judge import JudgeInput

    task = mobilegym_synth.load_task(flow, FREE)
    assert type(task).__name__ == "SynthTask" and task.apps == ["notes"] and task.description == FREE["instruction"]
    judged = mobilegym_synth.judge_task(task, FREE)
    final = copy.deepcopy(STATE)
    final["apps"]["notes"]["notes"].append({"id": "n2", "title": "Groceries"})
    result = judged.evaluate(JudgeInput(observation(STATE), observation(final)))
    assert result.success and result.clean
    final["apps"]["notes"]["settings"]["sort"] = "title"
    result = judged.evaluate(JudgeInput(observation(STATE), observation(final)))
    assert result.success and not result.clean and not result.passed
    assert not judged.evaluate(JudgeInput(observation(STATE), observation(STATE))).success


@needs_mobilegym
def test_unrelated_write_avoids_the_tasks_own_paths(flow):
    task = mobilegym_synth.load_task(flow, {**TEMPLATE, "params": {"entry": "live", "toggle": True}})
    assert mobilegym_synth.task_paths(task) == ("settings.discover.live.visible",)
    state = {
        "apps": {
            "wechat": {
                "_temp": {"x": True},
                "settings": {"discover": {"live": {"visible": False}, "games": {"visible": True}}},
                "user": {"name": "Ann"},
            }
        }
    }
    patch = mobilegym_synth.unrelated_write(task, state, mobilegym_synth.task_paths(task))
    assert patch == {"apps": {"wechat": {"settings": {"discover": {"games": {"visible": False}}}}}}
    assert mobilegym_synth.unrelated_write(task, state, ("settings", "user")) is None
    c4 = mobilegym_synth.side_effect_patch(flow.load_task_by_id({"task_id": "alipay.EnableDarkMode"}), {"apps": {}})
    assert c4 is None


@needs_mobilegym
def test_wrong_value_probe_changes_one_target(flow):
    task = mobilegym_synth.load_task(
        flow, {"task_id": "bilibili.UpdateNicknameTask", "task_seed": 1, "params": {"new_name": "neo"}}
    )
    assert mobilegym_synth.wrong_value_patch(task) == {"apps": {"bilibili": {"user": {"name": "neo (wrong)"}}}}
    toggles = mobilegym_synth.load_task(flow, {**TEMPLATE, "params": {"entry": "live", "toggle": True}})
    assert mobilegym_synth.wrong_value_patch(toggles) is None


@needs_mobilegym
def test_resample_draws_other_params_for_wrong_entity_copies(flow):
    task = mobilegym_synth.load_task(flow, {**TEMPLATE, "params": {"entry": "live", "toggle": True}})
    alt = mobilegym_synth.resample(task, {"apps": {}, "os": {}})
    assert alt is not None and alt != task.params and set(alt) == set(task.params)


class _Page:
    def __init__(self, ready=True, fail=None, closed=False):
        self.ready, self.fail, self.closed, self.writes = ready, fail, closed, []

    async def evaluate(self, expression, arg=None):
        if arg is None:
            return self.ready
        if self.fail is not None:
            raise self.fail
        self.writes.append(arg["patch"])

    def is_closed(self):
        return self.closed


class _Env:
    def __init__(self, page):
        self.page = page

    async def get_observation(self):
        return "re-read"


async def test_start_patches_are_written_and_a_failing_one_is_the_records():
    playwright = pytest.importorskip("playwright.async_api")
    record = {**FREE, "patches": [{"apps": {"notes": {"sort": "title"}}}]}
    env = _Env(_Page())
    assert await mobilegym_synth.after_setup(env, None, record, "first") == ("re-read", {})
    assert env.page.writes == record["patches"]
    with pytest.raises(mobilegym_synth.InvalidRecord, match="start patch 0"):
        await mobilegym_synth.after_setup(_Env(_Page(fail=playwright.Error("Error: bad patch"))), None, record, None)
    with pytest.raises(playwright.Error):
        await mobilegym_synth.after_setup(
            _Env(_Page(fail=playwright.Error("closed"), closed=True)), None, record, None
        )
    with pytest.raises(playwright.TimeoutError):
        await mobilegym_synth.after_setup(_Env(_Page(fail=playwright.TimeoutError("slow"))), None, record, None)
    with pytest.raises(RuntimeError, match="not loaded"):
        await mobilegym_synth.after_setup(_Env(_Page(ready=False)), None, record, None)


@needs_mobilegym
def test_an_unknown_template_is_an_invalid_record(flow):
    with pytest.raises(mobilegym_synth.InvalidRecord, match="no MobileGym task"):
        mobilegym_synth.load_task(flow, {"task_id": "notes.NoSuchTask", "params": {}})


def test_an_apps_assertion_starting_at_a_literal_key_is_scoped_by_that_key():
    favorite = {"path": '["gallery"].favorites', "op": "nonempty"}
    mobilegym_synth.check_scope({**FREE, "verifier": {"kind": "assert", "assertions": [favorite]}}, ["gallery"])
    with pytest.raises(mobilegym_synth.InvalidRecord, match="must start at"):
        mobilegym_synth.check_scope({**FREE, "verifier": {"kind": "assert", "assertions": [favorite]}}, ["notes"])
