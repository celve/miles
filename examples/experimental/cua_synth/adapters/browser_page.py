"""The browser-page substrate: MobileGym apps in a browser-page sandbox on AgentENV.

A world is one MobileGym task suite (``bench_env/task/<suite>``) and its family is the suite. MobileGym's benchmark
test-split templates never reach the generator's context, and a record set up on one is refused. A task is set up,
scripted and judged through the MobileGym recipe's page server, so the gate runs exactly the record that
``to_native`` emits for the recipe's agent function (``recipes/mobilegym/mobilegym_agent.py``). Generated scripts
run only inside the sandbox page; verifiers are data, judged by MobileGym's own code in the sandbox.

``record.reset`` (``BrowserPageReset``) names a MobileGym template with pinned ``params``, or the ``apps`` of a task
with no template, plus ``patches`` of start data. Script and verifier languages are in ``SCRIPT_API``.
"""

import asyncio
import functools
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Literal

from examples.experimental.browser_page.page_client import PageClient, PageError
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_adapter, mobilegym_synth, mobilegym_template
from examples.experimental.browser_page.sandbox import SandboxSpec, open_sandbox
from examples.experimental.cua_synth.adapters import browser_page_fields
from examples.experimental.cua_synth.record import Script, TaskRecord, Verdict
from examples.experimental.cua_synth.substrate import InfraError, ScriptResult, World, WorldContext
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from miles.rollout.agentic.errors import InfraAbort

CATALOG = Path(__file__).resolve().parent / "browser_page_catalog.json"
BENCHMARK_TASKS = mobilegym_template.HERE / "tasks" / "test.jsonl"
VERIFIER_LANGS = {"mobilegym-judge": "judge", "mobilegym-assert": "assert"}
SCRIPT_LANGS = ("mobilegym-patch", "mobilegym-js")
# bench_env's MobileGymEnv.set_state expression
SET_STATE_JS = """({patch, deep, reload}) => {
    if (window.__SIM__?.setState) {
        window.__SIM__.setState(patch, {deep, reload});
    }
}"""
SIM_READY_JS = "() => Boolean(window.__SIM__?.setState)"
APPS_STATE_JS = "() => window.__SIM__.getState().apps"
SCRIPT_TIMEOUT_MS = 60_000
_CALL_TIMEOUT_S = 900
# the world part of a generator prompt, in UTF-8 bytes: a byte-level BPE token covers at least one byte, so this bounds
# its tokens, leaving 13k of Qwen3.8's 123k prompt window (164k less 40k for output) for the rest of the prompt
CONTEXT_BYTES = 110_000
# (rows per list, characters per string, characters per screen description; 0 drops it) for the sample state and
# screens, tried in order
CONTEXT_RUNGS = ((6, 120, 400), (4, 100, 300), (3, 80, 200), (2, 60, 120), (1, 40, 60), (1, 24, 0))
TEXT_CHARS = 400  # per string of a template or example task

SCRIPT_API = """MobileGym simulates an Android phone in a browser page; app state is JSON at window.__SIM__.getState()
({"apps": {<app>: {...}}, "os": {...}}). The state fields under each world's apps are what scripts write and verifiers read.
state_fields gives each app's fields as one TypeScript-like type read from its store ({key:type,...}, string, number,
'a'|'b' for literals, * for any key, row[] for a list, (k1|k2):type for keys of one shape, any where the type is open);
state_schema shows sample data only, lists cut to their first rows. A record whose patches, "apps" assertions (selector
fields included), oracle or probes name a field the app does not have is rejected, and so is an assertion that reads a
draft or a subtree holding one (a field named *Draft, or eBay's search.current, which follows the search box as the
user types; state_fields leaves both out): check what the app records once the action is done, such as a row it adds.

reset (an object) sets the task up:
  {"task_id": "<suite>.<Template>", "params": {...}, "patches": [...]}  a MobileGym template of this world's `templates`, its
                                     parameters pinned (unpinned ones are sampled once, by a seed fixed for the record)
  {"apps": ["notes", ...], "difficulty": "L1".."L4", "patches": [...]}   a new task over apps of this world, with no template
  patches: start data, each a deep-merge patch {"apps": {"<app>": {...}}} written with __SIM__.setState after setup
           (a list is replaced whole; a key "rows[]" appends a row or a list of rows, "rows[id=x]" merges into the
           matching rows, or deletes them when its value is null).

verifier (lang + JSON source):
  "mobilegym-judge"   {"task_id": "<same template>", "params": {...}}   the template's own MobileGym check, with these params
  "mobilegym-assert"  {"assertions": [...], "expected_changes": ["<app>.<path>", ...]}
     each assertion {"source": "apps"|"os"|"answer", "path": "<app>.<key>.<key>", "op": ..., "expected": ...};
     a path step may select a list row: "wechat.contacts[name=Alice].city"; ops: eq, contains (substring, or a list row
     matching the expected sub-object), not_contains, absent, changed, approx (+ "tolerance"), nonempty, length_at_least,
     new_contains (a row whose id, or key, was absent at the start matches; an edited row is not new),
     new_contains_exactly_once, any_of (expected = assertions);
     "initial_must_differ": true also requires the start value to differ from expected.
     source "answer" is the agent's final ANSWER text (path ""): eq compares the whole answer, a number alone with at most
     a count word and a unit such as 条/个/元/% ("1", "1条", "共1条"; not "1以下" or "现在共有1条"); contains needs a whole
     number or token that ends a clause holding no negation ("Boss的微信号是wxid_boss_007" and "现在共有1条" contain
     theirs; "没有超出预算", "超出预算不成立" and "超出预算是错误判断" do not contain "超出预算"); state the expected answer
     in its affirmative form. A path step is a key, a list index or a row selector field[key=value]. Every changed state path not in expected_changes is a
     side effect, which fails the task. A "mobilegym-assert" verifier is required with an "apps" reset.
  Score is 1 only when every check passes with no side effect, else 0.

oracle and probes (lang + source), run on the start state in the page:
  "mobilegym-patch"  {"patches": [<deep-merge patch>, ...], "answer": "<final ANSWER text>" | null}
  "mobilegym-js"     an async JavaScript function `async () => { ...; return {"answer": "..."} }` run in the page; it may
                     read and write window.__SIM__.getState() / window.__SIM__.setState(patch, {deep: true, reload: false}).
A probe leaves a plausibly-wrong end state (wrong entity, wrong value, partial, an unrelated write) the verifier must score 0."""


class BrowserPageReset(BaseModel):
    """``TaskRecord.reset`` on this substrate."""

    model_config = ConfigDict(extra="forbid")

    task_id: str | None = None
    task_seed: int | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    apps: list[str] | None = None
    difficulty: Literal["L1", "L2", "L3", "L4"] | None = None
    patches: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _template_or_apps(self) -> "BrowserPageReset":
        if (self.task_id is None) == (self.apps is None):
            raise ValueError("reset names a template task_id or the apps of a new task, not both")
        if self.apps is not None and (self.params or self.task_seed is not None):
            raise ValueError("a new task over apps takes no params or seed")
        if self.apps is not None and not self.apps:
            raise ValueError("apps must not be empty")
        return self


class BrowserPageWorldContext(WorldContext):
    """The core's context plus what parameter variation needs: the world's templates and screens."""

    templates: list[dict[str, Any]] = Field(default_factory=list)
    state_fields: dict[str, str] = Field(default_factory=dict)
    screens: dict[str, list[dict[str, str]]] = Field(default_factory=dict)


class ContextTooLarge(ValueError):
    """A world's context stays over ``CONTEXT_BYTES`` with everything that can be cut cut; refused before generation."""


class CandidateError(Exception):
    """The record cannot be set up or run; the candidate's fault, never infra."""


def _sample(value: Any, rows: int | None, chars: int) -> Any:
    """*value* with each list cut to its first *rows* rows (None keeps them) and each string to *chars* characters."""
    if isinstance(value, str):
        return value if len(value) <= chars else value[:chars] + "…"
    if isinstance(value, list):
        return [_sample(v, rows, chars) for v in value[:rows]]
    if isinstance(value, dict):
        return {k: _sample(v, rows, chars) for k, v in value.items()}
    return value


def _screen(screen: dict, chars: int) -> dict:
    if not chars:
        return {k: v for k, v in screen.items() if k != "states"}
    return {**screen, "states": _sample(screen.get("states", ""), 1, chars)}


def context_bytes(ctx: WorldContext) -> int:
    """The UTF-8 size of what a prompt shows of *ctx*, which no byte-level BPE tokenizer exceeds in tokens."""
    return len(ctx.shown().encode()) + len(ctx.script_api.encode())


def load_catalog(path: Path = CATALOG) -> dict:
    return json.loads(Path(path).read_text())


@functools.cache
def benchmark_templates() -> frozenset[str]:
    """MobileGym's 256 test-split templates: held out of every prompt and every synthesized task."""
    return frozenset(json.loads(line)["task_id"] for line in BENCHMARK_TASKS.read_text().splitlines())


def generator_templates(world: dict) -> list[dict]:
    return [t for t in world["templates"] if t["task_id"] not in benchmark_templates()]


def native_task(record: TaskRecord, world: dict) -> dict:
    """The MobileGym task JSONL record for *record*, as the recipe's agent function loads it.

    *world* is the catalog entry of ``record.world_id``. The task is a template the generator sees there (never a
    held-out benchmark one) or a new task over the world's apps, and the recipe's ``check_scope`` keeps what the record
    sets up and judges to the task's apps; its assertions also observe only those (``mobilegym_synth.scoped_roots``).
    Oracle and probe scripts are the candidate's actions and may write anywhere: the verifier judges what they leave.
    """
    if record.world_family != record.world_id:
        raise ValueError(f"a browser-page world is its own family: {record.world_id!r} is not {record.world_family!r}")
    reset = BrowserPageReset.model_validate(record.reset)
    templates = {t["task_id"]: t for t in generator_templates(world)}
    if reset.task_id is not None and reset.task_id not in templates:
        raise ValueError(f"{reset.task_id!r} is not a template of world {record.world_id!r} open to synthesis")
    verifier = _verifier(record.verifier)
    task_apps = reset.apps if reset.task_id is None else templates[reset.task_id]["apps"]
    outside = set(task_apps) - set(world["apps"])
    if outside:
        raise ValueError(f"apps {sorted(outside)} are not in world {record.world_id!r}")
    seed = reset.task_seed
    if reset.task_id is not None and seed is None:
        # every reset of one record must sample the same start, so an omitted seed is derived from the record
        seed = int.from_bytes(hashlib.sha256(record.id.encode()).digest()[:4], "big")
    native: dict[str, Any] = {
        "task_id": reset.task_id or f"synth.{record.id}",
        "task_seed": seed,
        "suite": record.world_id,
        "task_name": record.id,
        "data_source": "cua_synth",
        "instruction": record.instruction,
        "verifier": verifier,
    }
    if reset.apps is not None:
        native["synth"] = {"apps": reset.apps, "difficulty": reset.difficulty or "L2"}
        native["apps"] = reset.apps
    else:
        if verifier["kind"] == "judge" and verifier.pop("task_id", reset.task_id) != reset.task_id:
            raise ValueError("a mobilegym-judge verifier names the reset's own template")
        native["params"] = reset.params
        if reset.difficulty:
            native["difficulty"] = reset.difficulty
    if reset.patches:
        native["patches"] = reset.patches
    native = mobilegym_adapter.task_record(native)
    mobilegym_synth.check_scope(native, task_apps)
    return native


def _verifier(script: Script) -> dict:
    kind = VERIFIER_LANGS.get(script.lang)
    if kind is None:
        raise ValueError(f"verifier lang must be one of {sorted(VERIFIER_LANGS)}, not {script.lang!r}")
    spec = json.loads(script.source)
    if not isinstance(spec, dict):
        raise ValueError("a verifier source is a JSON object")
    return {**spec, "kind": kind}


def _invalid_record(e: InfraAbort) -> bool:
    """The recipe refused the record as written (``mobilegym_synth.InvalidRecord``); any other adapter failure is infra."""
    return " adapter_error: " in str(e) and " raised InvalidRecord: " in str(e)


class _Loop:
    """A private event loop on a daemon thread: the protocol is synchronous and the page client is not."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, name="browser-page-substrate", daemon=True).start()

    def run(self, coro, timeout_s: float = _CALL_TIMEOUT_S):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout_s)


class _Session:
    def __init__(self, world_id: str, cm, client: PageClient):
        self.world_id, self.cm, self.client = world_id, cm, client
        self.answer: str | None = None
        self.native: dict | None = None
        self.reset_error: str | None = None


class BrowserPageSubstrate:
    name = "browser_page"

    def __init__(
        self,
        *,
        template: str | None = None,
        catalog: str | None = None,
        provider: Literal["e2b", "local"] = "e2b",
        ttl_s: int = 1800,
        metadata: dict[str, str] | None = None,
    ):
        self.catalog = load_catalog(Path(catalog) if catalog else CATALOG)
        self.fields = browser_page_fields.load(self.catalog["apps"])
        self.spec = SandboxSpec(
            provider=provider,
            template=template or mobilegym_template.alias(),
            ttl_s=ttl_s,
            metadata={"recipe": "cua-synth-browser-page", **(metadata or {})},
        )
        self._loop = _Loop()

    # ---- worlds ----------------------------------------------------------------------------------------------

    def list_worlds(self) -> list[World]:
        return [World(id=suite, family=suite) for suite in sorted(self.catalog["worlds"])]

    def world_context(self, world_id: str) -> BrowserPageWorldContext:
        """The world as the generator sees it, its sample state and screens cut down a rung at a time until it fits
        ``CONTEXT_BYTES``, or a ``ContextTooLarge``; ``state_fields`` is shown compactly, and records are still checked
        against every field."""
        world = self.catalog["worlds"][world_id]
        apps, templates = world["apps"], _sample(generator_templates(world), None, TEXT_CHARS)
        known = [app for app in apps if app in self.catalog["apps"]]
        for rows, chars, screen_chars in CONTEXT_RUNGS:
            ctx = BrowserPageWorldContext(
                world=World(id=world_id, family=world_id),
                description=world["description"],
                state_schema={app: _sample(self.catalog["apps"][app]["state"], rows, chars) for app in known},
                apps=apps,
                example_tasks=[t["example"] for t in templates if t.get("example")],
                script_api=SCRIPT_API,
                templates=templates,
                state_fields={
                    app: browser_page_fields.render(self.fields[app], (app,)) for app in apps if app in self.fields
                },
                screens={
                    app: [_screen(s, screen_chars) for s in self.catalog["apps"][app]["screens"]] for app in known
                },
            )
            size = context_bytes(ctx)
            if size <= CONTEXT_BYTES:
                return ctx
        raise ContextTooLarge(
            f"world {world_id!r} is {size} bytes on the last rung, over CONTEXT_BYTES={CONTEXT_BYTES}"
        )

    # ---- sessions --------------------------------------------------------------------------------------------

    def open(self, world_id: str) -> _Session:
        if world_id not in self.catalog["worlds"]:
            raise KeyError(f"no browser-page world {world_id!r}")
        return self._call(self._open(world_id))

    async def _open(self, world_id: str) -> _Session:
        cm = open_sandbox(self.spec)
        client = await cm.__aenter__()
        return _Session(world_id, cm, client)

    def close(self, session: _Session) -> None:
        self._call(session.cm.__aexit__(None, None, None))

    def reset(self, session: _Session, record: TaskRecord) -> None:
        session.answer, session.native, session.reset_error = None, None, None
        try:
            session.native = self.to_native(record)
        except (ValueError, ValidationError) as e:
            session.reset_error = f"{type(e).__name__}: {e}"
            return
        try:
            self._call(self._reset(session.client, session.native))
        except CandidateError as e:
            session.reset_error = str(e)

    async def _reset(self, client: PageClient, native: dict) -> dict:
        await client.reset({"url": mobilegym_adapter.APP_URL, **mobilegym_adapter.DEVICE})
        try:
            return await client.task_reset(native)
        except InfraAbort as e:
            if _invalid_record(e):
                raise CandidateError(f"task reset: {e}") from e
            raise

    def run_script(self, session: _Session, script: Script) -> ScriptResult:
        if session.reset_error is not None:
            return ScriptResult(ok=False, details={"error": f"reset: {session.reset_error}"})
        try:
            answer = self._call(self._run_checked(session.client, script))
        except CandidateError as e:
            return ScriptResult(ok=False, details={"error": str(e)})
        if answer is not None:
            session.answer = answer
        return ScriptResult(ok=True, details={"answer": answer} if answer is not None else {})

    async def _run_checked(self, client: PageClient, script: Script) -> str | None:
        before = await client.evaluate(APPS_STATE_JS)
        answer = await self._run_script(client, script)
        unknown = browser_page_fields.added_unknown(before, await client.evaluate(APPS_STATE_JS), self.fields)
        if unknown:
            raise CandidateError(f"the script wrote fields the apps do not have: {unknown}; see state_fields")
        return answer

    async def _run_script(self, client: PageClient, script: Script) -> str | None:
        try:
            if script.lang == "mobilegym-patch":
                spec = json.loads(script.source)
                patches, answer = spec.get("patches", []), spec.get("answer")
                if not isinstance(patches, list) or not all(isinstance(p, dict) for p in patches):
                    raise CandidateError("patches must be a list of state patch objects")
                unknown = browser_page_fields.unknown_in_patches(patches, self.fields)
                if unknown:
                    raise CandidateError(f"the patches write fields the apps do not have: {unknown}; see state_fields")
                if patches and not await client.evaluate(SIM_READY_JS):
                    raise InfraAbort("BrowserPageServerError", "the simulator's __SIM__.setState is not loaded")
                for patch in patches:
                    await client.evaluate(SET_STATE_JS, {"patch": patch, "deep": True, "reload": False})
            elif script.lang == "mobilegym-js":
                result = await client.evaluate(script.source, None, timeout_ms=SCRIPT_TIMEOUT_MS)
                answer = result.get("answer") if isinstance(result, dict) else None
            else:
                raise CandidateError(f"script lang must be one of {SCRIPT_LANGS}, not {script.lang!r}")
        except (ValueError, AttributeError) as e:
            raise CandidateError(f"{type(e).__name__}: {e}") from e
        except PageError as e:
            raise CandidateError(f"the script failed in the page: {e}") from e
        if answer is not None and not isinstance(answer, str):
            raise CandidateError(f"answer must be a string, not {answer!r}")
        return answer

    def verify(self, session: _Session, record: TaskRecord) -> Verdict:
        if session.reset_error is not None:
            return Verdict(error=f"reset: {session.reset_error}")
        episode = {"stop_reason": "COMPLETE", "steps": 1, "answer": session.answer}
        report = self._call(self._reward(session.client, {**session.native, "episode": episode}))
        if isinstance(report, str):
            return Verdict(error=report)
        details = {k: report.get(k) for k in ("reward", "signals", "goal_checks", "unexpected_changes")}
        if report.get("error"):
            return Verdict(details=details, error=str(report["error"]))
        # MobileGym's reward credits partial progress; the gate reads only full, clean success
        correct = bool(report.get("is_correct"))
        return Verdict(score=1.0 if correct else 0.0, success=correct, details=details)

    async def _reward(self, client: PageClient, task: dict) -> dict | str:
        try:
            return await client.task_reward(task)
        except InfraAbort as e:
            if _invalid_record(e):
                return f"task reward: {e}"
            raise

    def to_native(self, record: TaskRecord) -> dict:
        world = self.catalog["worlds"].get(record.world_id)
        if world is None:
            raise ValueError(f"no browser-page world {record.world_id!r}")
        native = native_task(record, world)
        browser_page_fields.check_record(native, self.fields)
        return native

    # ---- helpers ---------------------------------------------------------------------------------------------

    def _call(self, coro):
        try:
            return self._loop.run(coro)
        except InfraAbort as e:
            raise InfraError(f"{e.exit_status}: {e}") from e
        except PageError as e:
            raise InfraError(f"page server refused a request the substrate made: {e}") from e
        except TimeoutError as e:
            raise InfraError(f"no answer in {_CALL_TIMEOUT_S} s") from e
