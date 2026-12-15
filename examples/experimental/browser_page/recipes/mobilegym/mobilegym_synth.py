"""Synthesized MobileGym task records, and the reference states of an existing task.

Runs in the sandbox beside ``mobilegym_adapter.py``, which calls it only for a record carrying one of
``FIELDS``; a record of ``tasks/*.jsonl`` never reaches it. The fields:

- ``params``: template parameters pinned for this task; MobileGym samples only the others.
- ``instruction``: replaces the template's rendered description; grounded mode still appends the answer-sheet sentence.
- ``patches``: ``__SIM__.setState`` deep patches applied after setup, before the judge's initial state is read.
- ``synth``: ``{"apps": [...], "difficulty": "L1".."L4"}`` for a task with no MobileGym class (``task_id`` is then
  only a name); it needs ``instruction`` and an ``assert`` verifier.
- ``verifier``: ``{"kind": "judge", "params": {...}}`` judges with the template's own ``check_goals`` under these
  params; ``{"kind": "assert", "assertions": [...], "expected_changes": [...]}`` judges with the assertions below, its
  expected changes in bench_env's path grammar or an assertion path's (``bench_change_path``).
  Either way bench_env's side-effect diff and the cookbook's reward formula apply.
- ``reference``: true asks ``/task/reset`` for the task's reference oracle and probe states (C4's scenarios).

Assertions follow OpenMobile-2's RL task format (MobileGym++ ``bench_env/task/workflows/verifier_v1.py``,
Apache-2.0): ``{"source": "apps"|"os"|"route"|"answer", "path": "wechat.chats[id=c1].messages", "op": ..., "expected": ...}``.
On the answer, ``eq`` matches the whole answer (a number alone, with at most a count word and a ``UNITS`` unit) and
``contains`` a whole number or token that ends a clause, or a token named by a plain possessive predicate
(``wxid_test 是你的微信号``), holding no negation (``answer_eq``, ``answer_contains``);
``new_*`` ops count a row as new only by an identity absent at the start.

A record sets up and judges only its task's apps (``check_scope``): its patches and expected changes name no other app
and its patches no ``os`` field but the device-level ``OS_FIELDS``, and its assertions read a view of the state holding
only those apps, the foreground route when it is one of them, and the whole ``os`` state, where the OS keeps what apps
write through it, such as Gallery's media store (``scoped_roots``). The side-effect diff still reads the whole state.
"""

import json
import random
import re
import unicodedata
from typing import Any

FIELDS = ("params", "instruction", "patches", "synth", "verifier", "reference")
DIFFICULTIES = ("L1", "L2", "L3", "L4")
SOURCES = ("apps", "os", "route", "answer")
OPS = (
    "eq",
    "contains",
    "not_contains",
    "absent",
    "changed",
    "approx",
    "nonempty",
    "length_at_least",
    "new_contains",
    "new_contains_exactly_once",
    "any_of",
)
# an assertion path's steps: a key, a row selector contacts[name=Alice], or a quoted literal key ["a.b"] holding dots
_KEY = r'[^.\[\]"]+(?:\[[^="\]]+=[^\]]+\])?'
_LITERAL = r'\["(?:[^"\\]|\\.)*"\]'
_PATH = re.compile(rf"(?:{_KEY}|{_LITERAL})(?:\.{_KEY}|\.?{_LITERAL})*")
_PATH_STEP = re.compile(rf'(?P<literal>{_LITERAL})|(?P<field>[^.\[\]"]+)(?:\[(?P<key>[^="\]]+)=(?P<value>[^\]]+)\])?')
_RESAMPLE_TRIES = 16
# the fields that name a list row, in the order a new row is told from an edited one
ROW_IDS = ("id", "key")
_WORD = re.compile(r"[A-Za-z0-9_]")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)")
_CLAUSE = re.compile(r"[,，。;；!！?？:：\n]|(?<!\d)\.|\.(?!\d)")
_NEGATION = re.compile(r"不|没|未|非|无(?!论)|别|\bnot\b|\bno\b|n't|\bnever\b")
# The one copula form taken, filling the rest of the answer: "wxid_test 是你的微信号", "wxid_test is your WeChat ID".
_IDENTITY = re.compile(
    r"(?:\s*是\s*|\s+is\s+)(?:你的|您的|我的|他的|她的|它的|你们的|我们的|他们的|对方的|(?:your|my|his|her|their|our|its)\s+)"
    r"\s*(?:微信|wechat\s+|支付宝|alipay\s+|qq\s*)?"
    r"(?:号|账号|帐号|用户名|手机号|电话号码|号码|邮箱|id|username|account|phone\s+number|number|email)"
)
_QUOTES = "\"'“”‘’「」『』《》()（）[]【】"
_END_PUNCT = ".,，。;；:：!！?？"
# what may follow a number in an answer: a count or measure unit, never a qualifier such as 以下 or 左右
UNITS = (
    "条 个 次 件 人 位 名 张 篇 首 本 项 封 天 日 周 月 年 岁 元 块 角 分 秒 小时 分钟 公里 千米 米 厘米 斤 公斤 千克 克 度"
    " 层 号 台 部 辆 场 页 章 集 期 遍 笔 单 份 杯 瓶 % km m kg g yuan rmb cny usd"
).split()
_UNIT = "(?:" + "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True)) + ")"
_NUMBER_TEXT = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
# a number given alone: an optional count word or currency sign, the number, an optional unit (1, 1条, 共3个, ¥12.5)
_NUMERIC_ANSWER = re.compile(rf"(?:共有|一共|总共|共)?\s*[¥$€£]?\s*(?P<number>{_NUMBER_TEXT})\s*{_UNIT}?")
_UNIT_TAIL = re.compile(rf"\s*{_UNIT}?\s*")
# device-level OS fields, which carry no app's identity or data except activeAppId; a start patch may write only these
OS_FIELDS = ("activeAppId", "locale", "time", "location", "hardware", "settings")
PATCH_KEYS = ("apps", "os")
# MobileGymEnv.set_state's write, without the try/except that hides a failing patch
SET_STATE_JS = "({patch}) => { window.__SIM__.setState(patch, {deep: true, reload: false}); }"


class InvalidRecord(ValueError):
    """The record cannot be set up as written: the candidate's fault, never the sandbox's."""


def has_fields(record: dict) -> bool:
    return any(key in record for key in FIELDS)


def check_record(record: dict) -> None:
    """Raise ``InvalidRecord`` for a malformed synthesized record."""
    params = record.get("params", {})
    if not isinstance(params, dict):
        raise InvalidRecord(f"params must be an object, not {params!r}")
    instruction = record.get("instruction")
    if "instruction" in record and (not isinstance(instruction, str) or not instruction.strip()):
        raise InvalidRecord("instruction must be a non-empty string")
    patches = record.get("patches", [])
    if not isinstance(patches, list) or not all(_is_patch(p) for p in patches):
        raise InvalidRecord('patches must be a list of {"apps": {...}, "os": {...}} state patch objects')
    if not isinstance(record.get("reference", False), bool):
        raise InvalidRecord("reference must be a boolean")
    verifier = record.get("verifier")
    if verifier is not None:
        _check_verifier(verifier)
    synth = record.get("synth")
    if synth is None:
        return
    apps = synth.get("apps") if isinstance(synth, dict) else None
    if not isinstance(apps, list) or not apps or not all(isinstance(a, str) and a for a in apps):
        raise InvalidRecord("synth.apps must be a non-empty list of app ids")
    if synth.get("difficulty", "L2") not in DIFFICULTIES:
        raise InvalidRecord(f"synth.difficulty must be one of {DIFFICULTIES}")
    if instruction is None or verifier is None or verifier["kind"] != "assert" or params:
        raise InvalidRecord("a synth task needs an instruction and an assert verifier, and takes no params")


def _is_patch(patch: Any) -> bool:
    return isinstance(patch, dict) and all(k in PATCH_KEYS and isinstance(v, dict) for k, v in patch.items())


def check_scope(record: dict, apps: list[str]) -> None:
    """Raise ``InvalidRecord`` when a checked record sets up or judges anything but *apps* and the device-level OS."""
    allowed = set(apps)
    for patch in record.get("patches", []):
        outside = sorted(set(patch.get("apps", {})) - allowed) + sorted(
            f"os.{k}" for k in set(patch.get("os", {})) - set(OS_FIELDS) - {"activeAppId"}
        )
        if outside:
            raise InvalidRecord(f"a start patch writes {outside}, outside the task's apps {sorted(allowed)}")
    verifier = record.get("verifier") or {}
    for assertion in verifier.get("assertions", []) if verifier.get("kind") == "assert" else []:
        _check_assertion_scope(assertion, allowed)
    for change in verifier.get("expected_changes", []):
        app = _change_app(change, apps)
        if app is not None and app not in allowed:
            raise InvalidRecord(f"expected change {change!r} is outside the task's apps {sorted(allowed)}")


def _check_assertion_scope(assertion: dict, allowed: set[str]) -> None:
    if assertion.get("op", "eq") == "any_of":
        for option in assertion["expected"]:
            _check_assertion_scope(option, allowed)
        return
    steps = path_steps(assertion.get("path", ""))
    head = (steps[0] if isinstance(steps[0], str) else steps[0][0]) if steps else ""
    if assertion.get("source", "apps") == "apps" and head not in allowed:
        raise InvalidRecord(f"an apps assertion must start at one of the task's apps {sorted(allowed)}, not {head!r}")


def _change_app(path: str, apps: list[str]) -> str | None:
    """The app an expected change belongs to, resolved as bench_env's ``BaseTask`` evaluation does; None for ``os.``."""
    if path.startswith("os."):
        return None
    path = bench_change_path(path)
    if path.startswith("apps."):
        return _head(path.removeprefix("apps."))
    return apps[0] if len(apps) == 1 else _head(path)


def _head(path: str) -> str:
    return path.split(".", 1)[0].split("[", 1)[0]


def bench_change_path(path: str) -> str:
    """An expected change in bench_env's own grammar (dotted, ``[]``, ``*``, ``field[key=value]``), where a key with dots
    is spelled bare: an assertion path's ``["a.b"]`` literal step becomes ``.a.b``."""
    return re.sub(rf"\.?({_LITERAL})", lambda m: "." + json.loads(m.group(1)[1:-1]), path).removeprefix(".")


def _check_verifier(verifier: Any) -> None:
    if not isinstance(verifier, dict) or verifier.get("kind") not in ("judge", "assert"):
        raise InvalidRecord('verifier must be {"kind": "judge", ...} or {"kind": "assert", ...}')
    if verifier["kind"] == "judge":
        if not isinstance(verifier.get("params", {}), dict):
            raise InvalidRecord("verifier.params must be an object")
        if "expected_changes" in verifier:
            raise InvalidRecord("a judge verifier takes no expected_changes: the template declares its own")
        return
    assertions = verifier.get("assertions")
    if not isinstance(assertions, list) or not assertions:
        raise InvalidRecord("an assert verifier needs a non-empty assertions list")
    for assertion in assertions:
        _check_assertion(assertion)
    changes = verifier.get("expected_changes", [])
    if not isinstance(changes, list) or not all(isinstance(c, str) for c in changes):
        raise InvalidRecord("verifier.expected_changes must be a list of state paths")


def _check_assertion(assertion: Any) -> None:
    if not isinstance(assertion, dict):
        raise InvalidRecord(f"an assertion is an object, not {assertion!r}")
    op = assertion.get("op", "eq")
    if op not in OPS:
        raise InvalidRecord(f"assertion op {op!r} is not one of {OPS}")
    if op == "any_of":
        options = assertion.get("expected")
        if not isinstance(options, list) or not options:
            raise InvalidRecord("any_of needs a non-empty list of assertions in expected")
        for option in options:
            _check_assertion(option)
        return
    if assertion.get("source", "apps") not in SOURCES:
        raise InvalidRecord(f"assertion source must be one of {SOURCES}")
    if not isinstance(assertion.get("path", ""), str):
        raise InvalidRecord("assertion path must be a string")
    try:
        path_steps(assertion.get("path", ""))
    except ValueError as e:
        raise InvalidRecord(str(e)) from e


def load_task(flow, record: dict):
    """The bench_env task a synthesized record sets up: its template with pinned params, or a class-less task."""
    check_record(record)
    if "synth" in record:
        task = _bare_task(record["synth"]["apps"], record["synth"].get("difficulty", "L2"), record)
    else:
        try:
            task = flow.load_task_by_id(record)
        except (KeyError, ValueError) as e:
            raise InvalidRecord(f"no MobileGym task {record['task_id']!r}: {e}") from e
        params = record.get("params", {})
        _check_params(task, params)
        # what BaseTask.__init__ does with **params: MobileGym's sampler leaves user params alone
        task.params.update(params)
        task._user_params.update(params)
    check_scope(record, task.apps)
    if "instruction" in record:
        task.task_name = record["instruction"]
    return task


def _check_params(task, params: dict) -> None:
    unknown = sorted(set(params) - set(task.parameters) - set(task.params))
    if unknown:
        raise InvalidRecord(f"{task.id} has no parameters {unknown}")


def _bare_task(apps: list[str], difficulty: str, record: dict, checks=None, expected_changes=()):
    from bench_env.task.base import BaseTask

    namespace = {
        "apps": list(apps),
        "difficulty": difficulty,
        "expected_changes": list(expected_changes),
        "_suite": str(record.get("suite") or "synth"),
    }
    if checks is not None:
        namespace["check_goals"] = lambda self, input: checks(input)
    return type("SynthTask", (BaseTask,), namespace)(task_name=record.get("instruction", ""))


async def after_setup(env, task, record: dict, init_obs):
    """Apply the record's start patches and re-read the initial observation; return it and any reference."""
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import TimeoutError as PlaywrightTimeout

    patches = record.get("patches", [])
    if patches and not await env.page.evaluate("() => Boolean(window.__SIM__?.setState)"):
        raise RuntimeError("the simulator's __SIM__.setState is not loaded")
    for i, patch in enumerate(patches):
        try:
            await env.page.evaluate(SET_STATE_JS, {"patch": patch})
        except PlaywrightTimeout:
            raise
        except PlaywrightError as e:
            if env.page.is_closed():
                raise
            raise InvalidRecord(f"start patch {i} threw in the page: {e}") from e
    if record.get("patches"):
        init_obs = await env.get_observation()
    extra = {}
    if record.get("reference"):
        extra["reference"] = await reference(env, task, init_obs)
    return init_obs, extra


def judge_task(task, record: dict):
    """The task whose judge scores the episode: the template under the verifier's params, or the assertions."""
    verifier = record.get("verifier")
    if verifier is None:
        return task
    if verifier["kind"] == "judge":
        params = verifier.get("params", {})
        _check_params(task, params)
        task.params.update(params)
        return task
    assertions, apps = verifier["assertions"], list(task.apps)
    return _bare_task(
        apps,
        task.difficulty,
        record,
        checks=lambda input: [assertion_check(a, input, apps) for a in assertions],
        expected_changes=[bench_change_path(p) for p in verifier.get("expected_changes", [])],
    )


# ---- assertions -----------------------------------------------------------------------------------------------


def path_steps(path: str) -> list[str | tuple[str, str, str]]:
    """``path``'s steps: a key, or ``(field, key, value)`` for a row selector. A ValueError if it is not a path."""
    if path and _PATH.fullmatch(path) is None:
        raise ValueError(
            f'assertion path step of {path!r} is not a key, a row selector field[key=value] or ["literal"]'
        )
    return [
        (
            json.loads(step["literal"][1:-1])
            if step["literal"]
            else step["field"] if step["key"] is None else (step["field"], step["key"], step["value"])
        )
        for step in _PATH_STEP.finditer(path)
    ]


def resolve(root: Any, path: str) -> Any:
    current = root
    for part in path_steps(path):
        if isinstance(part, tuple):
            field, key, value = part
            rows = current.get(field) if isinstance(current, dict) else None
            # a map keyed by its rows' ids (Redbook notes) selects among its values, as a list does
            rows = list(rows.values()) if isinstance(rows, dict) else rows
            if not isinstance(rows, list):
                return None
            current = next((r for r in rows if isinstance(r, dict) and str(r.get(key)) == value), None)
        elif isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit():
            index = int(part)
            current = current[index] if index < len(current) else None
        else:
            return None
    return current


def _matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and _matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and all(any(_matches(a, e) for a in actual) for e in expected)
    return actual == expected


def _contains(actual: Any, expected: Any) -> bool:
    if isinstance(actual, str):
        return str(expected).casefold() in actual.casefold()
    if isinstance(actual, list):
        return any(_matches(row, expected) for row in actual)
    if isinstance(actual, dict) and isinstance(expected, dict):
        return _matches(actual, expected)
    return False


def _new_rows(actual: Any, initial: Any) -> list | None:
    """Rows added since the start: a row whose own identity (``ROW_IDS``) was absent, never an existing row edited.

    A row with no identity field is new only beyond the equal rows already there."""
    if isinstance(actual, list) and isinstance(initial, list):
        before = {_identity(r) for r in initial} - {None}
        unmatched = [r for r in initial if _identity(r) is None]
        added = []
        for row in actual:
            identity = _identity(row)
            if identity is not None:
                if identity not in before:
                    added.append(row)
            elif row in unmatched:
                unmatched.remove(row)
            else:
                added.append(row)
        return added
    if isinstance(actual, dict) and isinstance(initial, dict):
        return [row for key, row in actual.items() if key not in initial]
    return None


def _identity(row: Any) -> str | None:
    key = next((k for k in ROW_IDS if isinstance(row, dict) and k in row), None)
    return None if key is None else json.dumps([key, row[key]], sort_keys=True, ensure_ascii=False)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold().strip()
    return text.lstrip(_QUOTES).rstrip(_QUOTES + _END_PUNCT).strip()


def _numeric(expected: Any) -> float | None:
    if _is_number(expected):
        return float(expected)
    if isinstance(expected, str) and re.fullmatch(r"\s*-?\d+(\.\d+)?\s*", expected):
        return float(expected)
    return None


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def answer_eq(answer: str, expected: Any) -> bool:
    """The whole answer is *expected*: for a number, that number alone, with at most a count word and a unit."""
    text, number = _norm(answer), _numeric(expected)
    if number is None:
        return text == _norm(expected)
    match = _NUMERIC_ANSWER.fullmatch(text)
    return bool(match) and _number(match.group("number")) == number


def answer_contains(answer: str, expected: Any) -> bool:
    """A clause of the answer ends in *expected* (a whole token; a number may take a unit), or names a non-numeric
    *expected* followed by nothing but ``是``/``is``, a possessive and an identifier noun in an answer asking nothing
    (``wxid_test 是你的微信号``), and holds no negation."""
    question = "?" in str(answer) or "？" in str(answer)
    text, number = _norm(answer), _numeric(expected)
    if number is not None:
        spans = [m.span() for m in _NUMBER.finditer(text) if _number(m.group()) == number]
    else:
        needle = _norm(expected)
        spans = [(m.start(), m.start() + len(needle)) for m in re.finditer(f"(?={re.escape(needle)})", text)]
        spans = [(a, b) for a, b in spans if needle and _whole(text, a, b)]
    return any(_asserted(text, a, b, number is not None, question) for a, b in spans)


def _whole(text: str, start: int, end: int) -> bool:
    """No ASCII word character runs on past an ASCII word character at either end of the match."""
    left = start == 0 or not (_WORD.match(text[start]) and _WORD.match(text[start - 1]))
    right = end == len(text) or not (_WORD.match(text[end - 1]) and _WORD.match(text[end]))
    return left and right


def _asserted(text: str, start: int, end: int, number: bool, question: bool = False) -> bool:
    """``text[start:end]`` ends its clause, past a unit for a number (超出预算是错误判断 and 1以下 do not), or, not a
    number in an answer that asks nothing, is followed by nothing but ``是``/``is``, a possessive and an identifier
    noun (wxid_test 是你的微信号, not wxid_test 是你的昵称，不是微信号); and nothing earlier in the clause negates it
    (没有超出预算)."""
    rest = text[end:]
    tail = _UNIT_TAIL.match(rest).end() if number else len(rest) - len(rest.lstrip())
    if tail < len(rest) and not _CLAUSE.match(rest, tail):
        if number or question or not _IDENTITY.fullmatch(rest):
            return False
    return not _NEGATION.search(_CLAUSE.split(text[:start])[-1])


def scoped_roots(input, apps: list[str]) -> dict[str, tuple[Any, Any]]:
    """(initial, final) per assertion source: what an assert verifier over *apps* may observe of a ``JudgeInput``."""
    allowed = set(apps)

    def app_states(state):
        return {app: value for app, value in (state or {}).items() if app in allowed}

    def device(os_state):
        view = dict(os_state or {})
        if view.get("activeAppId") not in allowed:
            view["activeAppId"] = None
        return view

    def foreground(route):
        return route if isinstance(route, dict) and route.get("app") in allowed else {}

    return {
        "apps": (app_states(input.apps_init), app_states(input.apps)),
        "os": (device(input.os_init), device(input.os)),
        "route": (foreground(input.init_obs.route), foreground(input.route)),
        "answer": (None, input.answer or ""),
    }


def assertion_check(assertion: dict, input, apps: list[str]) -> dict:
    """One bench_env check dict for *assertion* over the view of a ``JudgeInput`` that a task on *apps* may observe."""
    op = assertion.get("op", "eq")
    if op == "any_of":
        checks = [assertion_check(option, input, apps) for option in assertion["expected"]]
        return {
            "field": assertion.get("field") or "any_of",
            "expected": [c["expected"] for c in checks],
            "actual": [c["actual"] for c in checks],
            "passed": any(c["passed"] for c in checks),
        }
    source = assertion.get("source", "apps")
    initial_root, final_root = scoped_roots(input, apps)[source]
    path = assertion.get("path", "")
    initial = resolve(initial_root, path) if initial_root is not None else None
    actual = resolve(final_root, path)
    expected = assertion.get("expected")
    new_rows = _new_rows(actual, initial) if op.startswith("new_") else None
    if source == "answer" and op in ("eq", "contains", "not_contains"):
        matched = answer_eq(actual, expected) if op == "eq" else answer_contains(actual, expected)
        passed = not matched if op == "not_contains" else matched
    elif op == "eq":
        passed = actual == expected
    elif op == "contains":
        passed = _contains(actual, expected)
    elif op == "not_contains":
        passed = not _contains(actual, expected)
    elif op == "absent":
        passed = actual is None
    elif op == "changed":
        passed = actual != initial
    elif op == "approx":
        tolerance = assertion.get("tolerance", 0)
        passed = _is_number(actual) and _is_number(expected) and abs(actual - expected) <= tolerance
    elif op == "nonempty":
        passed = isinstance(actual, (str, list, dict)) and len(actual) > 0
    elif op == "length_at_least":
        passed = isinstance(actual, (str, list, dict)) and len(actual) >= int(expected)
    elif op == "new_contains":
        passed = new_rows is not None and any(_contains(row, expected) for row in new_rows)
    else:  # new_contains_exactly_once
        passed = new_rows is not None and sum(_contains(row, expected) for row in new_rows) == 1
    if assertion.get("initial_must_differ", False):
        passed = passed and initial != expected
    return {
        "field": assertion.get("field") or f"{source}.{path}",
        "expected": expected,
        "actual": actual,
        "passed": bool(passed),
    }


# ---- reference states of an existing task (C4's scenarios) ----------------------------------------------------


def oracle_kind(task) -> str | None:
    """``answer`` when the oracle can fill the answer sheet, ``criteria`` when it can write every criterion."""
    from bench_env.task.base import BaseTask
    from bench_env.task.common_tasks import AnswerTask, CriteriaTask

    # the class that defines check_goals decides the judge's path, as in bench_env's Evaluator
    definer = next((c for c in type(task).__mro__ if "check_goals" in c.__dict__), BaseTask)
    if isinstance(task, AnswerTask) and task.answer_fields and definer in (BaseTask, AnswerTask):
        return "answer"
    if (
        isinstance(task, CriteriaTask)
        and definer is CriteriaTask
        and task.criteria
        and task.answer is None
        and type(task).get_answer is CriteriaTask.get_answer
        and not task.answer_fields
    ):
        for key, value in task.criteria.items():
            if key == "route" or callable(value) or "[" in key or (":" not in key and len(task.apps) != 1):
                return None
        return "criteria"
    return None


def criteria_patch(task, keys) -> dict:
    from bench_env.task.common_tasks import _resolve_path_template, _set_nested

    patch: dict = {}
    for raw_key in keys:
        resolved = _resolve_path_template(raw_key, task.params)
        app_id, path = resolved.split(":", 1) if ":" in resolved else (task.apps[0], resolved)
        _set_nested(patch.setdefault(app_id, {}), path, task._format_value(task.criteria[raw_key]))
    return {"apps": patch}


def answer_patch(task, expected: list, right: list[bool]) -> dict:
    fields = task._resolve_answer_fields()
    answers = {}
    for i, (field, value, ok) in enumerate(zip(fields, expected, right, strict=True)):
        if field.get("repeatable"):
            value = value if isinstance(value, list) else [value]
            answers[str(i)] = value if ok else ["zzz-wrong"]
        elif ok:
            answers[str(i)] = value
        else:
            options = [o for o in field.get("options") or [] if str(o) != str(value)]
            answers[str(i)] = (
                options[0] if options else (value + 7 if isinstance(value, (int, float)) else "zzz-wrong")
            )
    return {"apps": {"answer_sheet": {"answers": answers, "submitted": True}}}


def side_effect_patch(task, state: dict) -> dict | None:
    """Change the first top-level scalar of the task's first app (C4's side effect)."""
    app_id = task.apps[0]
    for key, value in sorted(state.get("apps", {}).get(app_id, {}).items()):
        if isinstance(value, bool):
            return {"apps": {app_id: {key: not value}}}
        if isinstance(value, str) and value:
            return {"apps": {app_id: {key: value + " (edited)"}}}
    return None


def task_paths(task) -> tuple[str, ...]:
    """Dotted paths in the task's first app that its expected changes and criteria touch, up to any row selector."""
    app_id, paths = task.apps[0], []
    from bench_env.task.common_tasks import _resolve_path_template

    criteria = getattr(task, "criteria", None) or {}  # config-access-exempt: only CriteriaTask has criteria
    raw = list(task.expected_changes) + [k for k in criteria if k != "route"]
    for path in raw:
        path = _resolve_path_template(path, task.params)
        if ":" in path:
            owner, path = path.split(":", 1)
            if owner != app_id:
                continue
        for prefix in (f"apps.{app_id}.", f"{app_id}."):
            path = path.removeprefix(prefix)
        paths.append(re.split(r"\[", path, maxsplit=1)[0].rstrip("."))
    return tuple(sorted(set(paths)))


def unrelated_write(task, state: dict, avoid: tuple[str, ...], max_depth: int = 3) -> dict | None:
    """Flip or edit the first scalar of the task's first app, searching nested objects, that no path in *avoid* touches."""
    app_id = task.apps[0]

    def related(path: str) -> bool:
        return any(path == a or path.startswith(a + ".") or a.startswith(path + ".") for a in avoid)

    def walk(node: dict, prefix: str):
        for key, value in sorted(node.items()):
            path = f"{prefix}.{key}" if prefix else str(key)
            if str(key).startswith("_"):  # bench_env ignores apps.*._temp and similar scratch state
                continue
            if isinstance(value, dict) and prefix.count(".") < max_depth - 1:
                if not any(path == a or path.startswith(a + ".") for a in avoid):
                    found = walk(value, path)
                    if found:
                        return found
            elif not related(path) and isinstance(value, bool):
                return path, not value
            elif not related(path) and isinstance(value, str) and value:
                return path, value + " (edited)"
        return None

    found = walk(state.get("apps", {}).get(app_id, {}), "")
    if found is None:
        return None
    from bench_env.task.common_tasks import _set_nested

    patch = {}
    _set_nested(patch, found[0], found[1])
    return {"apps": {app_id: patch}}


def wrong_value_patch(task) -> dict | None:
    """The criteria oracle with its first string or number target changed; None when every target is a bool."""
    from bench_env.task.common_tasks import _resolve_path_template, _set_nested

    for key in task.criteria:
        value = task._format_value(task.criteria[key])
        if isinstance(value, str) and value:
            wrong = value + " (wrong)"
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            wrong = value + 1
        else:
            continue
        patch = criteria_patch(task, list(task.criteria))
        resolved = _resolve_path_template(key, task.params)
        app_id, path = resolved.split(":", 1) if ":" in resolved else (task.apps[0], resolved)
        _set_nested(patch["apps"].setdefault(app_id, {}), path, wrong)
        return patch
    return None


async def reference(env, task, init_obs) -> dict:
    """The oracle and probe patches C4 writes for *task*, and params resampled under other seeds."""
    from bench_env.env.base import Observation
    from bench_env.task.judge import JudgeInput

    kind = oracle_kind(task)
    state = await env.get_state(required_apps=list(task.apps) or None)
    out: dict = {"kind": kind, "oracle": None, "probes": {}, "alt_params": resample(task, state)}
    if kind == "answer":
        expected = task.get_expected_response(JudgeInput(init_obs, Observation(state=state)))
        expected = list(expected) if isinstance(expected, (list, tuple)) else [expected]
        n = len(expected)
        out["oracle"] = [answer_patch(task, expected, [True] * n)]
        out["probes"]["wrong_answer"] = [answer_patch(task, expected, [False] * n)]
        if n > 1:
            out["probes"]["partial"] = [answer_patch(task, expected, [i == 0 for i in range(n)])]
    elif kind == "criteria":
        keys = list(task.criteria)
        out["oracle"] = [criteria_patch(task, keys)]
        if len(keys) > 1:
            out["probes"]["partial"] = [criteria_patch(task, keys[:1])]
        wrong = wrong_value_patch(task)
        if wrong is not None:
            out["probes"]["wrong_value"] = [wrong]
    if out["oracle"] is not None:
        side = unrelated_write(task, state, avoid=task_paths(task))
        if side is not None:
            out["probes"]["side_effect"] = out["oracle"] + [side]
    return out


def resample(task, state: dict) -> dict | None:
    """The task's params sampled under another seed, the first draw that changes one; None if none does."""
    if not task.sampler:
        return None
    from bench_env.task.sampler import TaskSampler

    base = task._seed if isinstance(task._seed, int) else 0
    rng = random.Random(base)
    for _ in range(_RESAMPLE_TRIES):
        drawn = TaskSampler(schema=task.parameters, seed=rng.getrandbits(32)).sample(state, task=task).params
        alt = {**task.params, **{k: v for k, v in drawn.items() if k in task.params}}
        if alt != task.params:
            return alt
    return None
