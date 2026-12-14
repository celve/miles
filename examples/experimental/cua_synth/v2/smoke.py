"""The §7 smoke: one hand-made v2 record per substrate through export → S6 manifest → load → materialize → reset →
episode → training reward, on Pillar 1's own entry points, with a scripted model stand-in instead of a policy.

    python -m examples.experimental.cua_synth.v2.smoke <out dir> [--case <name> ...] [--concurrency 4]

The two records (MobileGym WeChat, ``mobilegym-assert`` with a native ``apps`` + ``patches`` reset; desktop
``python-reward`` on the ScaleCUA template, untrusted) are exported with their manifest and imported both by
``records.load_cua_synth`` and by the agent's prompt-data CLI, which test_smoke shows is the command the launcher's
``prepare`` emits for ``--cua-synth-catalog``. Each case runs one written prompt row through ``agent.run``: the scripted
stand-in answers ``/v1/chat/completions`` with fixed replies (``None`` is the session's context-length refusal;
``filler`` answers every turn after them), and the case checks the episode's ``reward``, ``pillar1.state_success`` and
``pillar1.eligible``, or the ``InfraAbort`` that discards the sample. A pending record, beside an admitted one in a file
whose manifest does not bind it, runs in S4 yet fails training import. Every episode saves its evidence trace under
a new ``<out>/bundles/run-*/<substrate>/<case>``, whose end bundle must record how it exited (a desktop one after
the settle step) and score offline as it did live. Prints one JSON line per check and exits 1 on any mismatch. Needs the AgentENV variables (``E2B_API_URL``,
``E2B_SANDBOX_URL``, ``E2B_API_KEY_FILE``), ``MOBILEGYM_ROOT`` (a MobileGym checkout at the template's commit, for the
offline scores) and the MobileGym template this checkout builds
(``python -m examples.experimental.pillar1.x11_chrome.templates mobilegym``).
"""

import argparse
import asyncio
import base64
import contextlib
import dataclasses
import json
import sys
import tempfile
import threading
from contextvars import ContextVar
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2 import desktop_evidence, export_manifest
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.verify import verify_trace
from examples.experimental.pillar1 import agent, records
from examples.experimental.pillar1.x11 import open_screen
from examples.experimental.pillar1.x11_chrome.session import STOP_REASONS

from miles.rollout.agentic.errors import InfraAbort

# browser_page.episode reads a 400 matching this as the session refusing a turn as too long for the context
REFUSAL = "This model's maximum context length is 32768 tokens."


class ScriptedPolicy:
    """A stand-in for the policy's chat endpoint: each request gets the next of ``replies``, then ``filler``; a
    ``None`` reply is a context-length refusal. ``requests`` keeps each request's text parts, images dropped."""

    def __init__(self, replies: list[str | None], filler: str | None = None):
        self.replies, self.filler, self.requests = list(replies), filler, []
        policy = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = policy._answer(body)
                data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def _answer(self, body: dict) -> tuple[int, dict | str]:
        self.requests.append([(m.get("role"), _texts(m)) for m in body["messages"]])
        turn = len(self.requests)
        if turn <= len(self.replies):
            reply = self.replies[turn - 1]
        elif self.filler is not None:
            reply = self.filler
        else:
            return 500, f"the script has no reply for turn {turn}"
        if reply is None:
            return 400, json.dumps({"object": "error", "message": REFUSAL})
        return 200, {"choices": [{"message": {"role": "assistant", "content": reply}}]}

    def __enter__(self) -> "ScriptedPolicy":
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()

    @property
    def instruction(self) -> str | None:
        """The task text of the first user message of the first request, as the model saw it."""
        first = next((texts for role, texts in (self.requests or [[]])[0] if role == "user"), [])
        return first[-1].removeprefix("Task: ") if first and first[-1].startswith("Task: ") else None


def _texts(message: dict) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    return [part["text"] for part in content or [] if part.get("type") == "text"]


# The WeChat task of v1's rejected `browser_page-wechat-3b75bfb5de6c`, whose one-part probes MobileGym scored 0.4.
PHOTO = "/sdcard/DCIM/Camera/IMG_20260320_yiheyuan_wanshoushan.jpg"
CAPTION = "春天真好"
WECHAT_ASSERT = {
    "assertions": [
        {"path": "wechat.settings.privacy.friendConfirmation", "op": "eq", "expected": False},
        {"path": "wechat.moments", "op": "new_contains", "expected": {"images": [PHOTO], "content": CAPTION}},
    ],
    "expected_changes": ["settings.privacy.friendConfirmation", "moments[+1]"],
}
# The start patch empties Moments, so the start state is told from MobileGym's default feed of five.
WECHAT_PATCH = {"apps": {"wechat": {"moments": [], "settings": {"privacy": {"friendConfirmation": True}}}}}
LIST_PATH = "/home/user/Desktop/list.txt"
LIST_START = b"eggs\n"
# a v2 desktop verifier reads the end evidence bundle (``desktop_evidence``), taken after the settle step
LIST_REWARD = f"""import json, sys
saved = json.load(open(sys.argv[2]))["sources"]["files"].get({LIST_PATH!r}) or ""
lines = [line.strip() for line in saved.splitlines() if line.strip()]
done = [item in lines for item in ("milk", "bread")]
print("REWARD:", 1.0 if lines == ["eggs", "milk", "bread"] else 0.5 if any(done) and lines[0] == "eggs" else 0.0)
"""


def wechat_record() -> RuntimeTaskRecord:
    return RuntimeTaskRecord(
        id="cua_synth:wechat-smoke-friendverify-moment",
        template=records.mobilegym_pin(),
        instruction=f"关闭微信加好友验证，然后把上周拍的颐和园万寿山照片发到朋友圈，配文为'{CAPTION}'",
        reset={"apps": ["wechat"], "patches": [WECHAT_PATCH]},
        verify={
            "lang": "mobilegym-assert",
            "source": json.dumps(WECHAT_ASSERT, ensure_ascii=False),
            "reward": "success",
        },
        split="train",
        family="wechat",
    )


def desktop_record() -> RuntimeTaskRecord:
    return RuntimeTaskRecord(
        id="cua_synth:text_editor-smoke-shopping-list",
        template=next(iter(records.V2_DESKTOP_TEMPLATES)),
        instruction="Add milk and then bread to the shopping list open on the desktop, one item per line, and save it.",
        reset={
            "config": [
                {"type": "download", "parameters": {"files": [{"url": "./list.txt", "path": LIST_PATH}]}},
                # an `open` step waited out the whole reset timeout on this template; launching gedit takes seconds
                {"type": "launch", "parameters": {"command": ["gedit", LIST_PATH]}},
                {"type": "sleep", "parameters": {"seconds": 3}},
            ],
            "files": {"list.txt": base64.b64encode(LIST_START).decode()},
        },
        verify={"lang": "python-reward", "source": LIST_REWARD, "reward": "success"},
        split="train",
        family="text_editor",
    )


def verifier_error(record: RuntimeTaskRecord) -> RuntimeTaskRecord:
    """``record`` with a verifier that crashes on any state: a compiled check whose literal the judge cannot read."""
    if record.verify["lang"] == "mobilegym-assert":
        broken = {
            **WECHAT_ASSERT,
            "assertions": [{"path": "wechat.moments", "op": "length_at_least", "expected": "many"}],
        }
        source = json.dumps(broken, ensure_ascii=False)
    else:
        source = (
            "import json, sys\njson.load(open(sys.argv[2]))['sources']['files']['/home/user/Desktop/missing.txt']\n"
            "print('REWARD:', 1.0)\n"
        )
    return record.model_copy(
        update={"id": f"{record.id}-verifier-error", "verify": {**record.verify, "source": source}}
    )


def pending(record: RuntimeTaskRecord) -> RuntimeTaskRecord:
    return record.model_copy(update={"id": f"{record.id}-pending"})


def act(*lines: str) -> list[str]:
    return [f"Action: {line}" for line in lines]


DONE = 'The task is complete.\nAction: done(answer="")'
WAIT = "Action: wait(seconds=1)"
NO_ACTION = "I will now tap the publish button."

# Screens read on the 576x1280 X11 phone at the integration tip's template.
TO_PRIVACY = act("click(x=503, y=1228)", "click(x=288, y=698)", "click(x=288, y=877)")
FRIEND_VERIFY = act("click(x=512, y=174)")
RECOMMEND_CONTACTS = act("click(x=528, y=354)")
TO_ALBUM = act(
    "click(x=32, y=91)",
    "click(x=32, y=91)",
    "click(x=359, y=1228)",
    "click(x=288, y=160)",
    "click(x=536, y=91)",
    "click(x=288, y=1087)",
)
PICK_PHOTO, PICK_LAKE = act("click(x=110, y=173)"), act("click(x=540, y=602)")
POST = act("click(x=505, y=1241)", f'type(text="{CAPTION}")', "click(x=513, y=91)")
WECHAT_DONE = [*TO_PRIVACY, *FRIEND_VERIFY, *TO_ALBUM, *PICK_PHOTO, *POST]


@dataclass(frozen=True)
class Expect:
    """The result's values; ``raw`` is the verifier's own score beside the v2 reward: MobileGym's upstream reward (the
    partial credit v1 trained on) or the desktop ``REWARD`` line."""

    reward: float
    state_success: bool
    eligible: bool
    exit_status: str
    raw: float | None = None


@dataclass(frozen=True)
class Case:
    """One episode: ``record`` names the row (``main``, ``pending`` or ``verifier_error``); ``expect`` is the result's
    values, or the ``InfraAbort`` exit status that discards the sample."""

    name: str
    substrate: str
    replies: list[str | None]
    expect: Expect | str
    filler: str | None = None
    record: str = "main"


WECHAT_CASES = [
    Case("no_op", "mobilegym", [DONE], Expect(0.0, False, True, "done", raw=0.0)),
    Case("success", "mobilegym", [*WECHAT_DONE, DONE], Expect(1.0, True, True, "done", raw=1.0)),
    Case(
        "wrong_finish",
        "mobilegym",
        [*TO_PRIVACY, *FRIEND_VERIFY, *TO_ALBUM, *PICK_LAKE, *POST, DONE],
        Expect(0.0, False, True, "done", raw=0.4),
    ),
    Case("partial", "mobilegym", [*TO_PRIVACY, *FRIEND_VERIFY, DONE], Expect(0.0, False, True, "done", raw=0.4)),
    Case(
        "collateral_edit",
        "mobilegym",
        [*TO_PRIVACY, *FRIEND_VERIFY, *RECOMMEND_CONTACTS, *TO_ALBUM, *PICK_PHOTO, *POST, DONE],
        Expect(0.0, False, True, "done", raw=0.8),
    ),
    Case("invalid_format", "mobilegym", [*WECHAT_DONE, NO_ACTION], Expect(-1.0, True, False, "format_error", raw=1.0)),
    Case("refusal", "mobilegym", [*WECHAT_DONE, None], Expect(0.0, True, False, "model_refused", raw=0.5)),
    Case("turn_cap", "mobilegym", WECHAT_DONE, Expect(0.0, True, False, "max_turns", raw=0.5), filler=WAIT),
    Case("verifier_error", "mobilegym", [DONE], "VerifierError", record="verifier_error"),
    Case("pending_in_s4", "mobilegym", [DONE], Expect(0.0, False, True, "done", raw=0.0), record="pending"),
]


# gedit at the reset's 1920x1080 desktop; xdotool types no newline, so each item is its own Return
EDIT = act("click(x=450, y=400)", 'key(keys="ctrl+End")')
MILK, BREAD = act('key(keys="Return")', 'type(text="milk")'), act('key(keys="Return")', 'type(text="bread")')
SAVE = act('key(keys="ctrl+s")')
SHOUT_EGGS = act('key(keys="ctrl+Home")', 'key(keys="shift+End")', 'type(text="EGGS")')
LIST_DONE = [*EDIT, *MILK, *BREAD, *SAVE]

DESKTOP_CASES = [
    Case("no_op", "desktop", [DONE], Expect(0.0, False, True, "done", raw=0.0)),
    Case("success", "desktop", [*LIST_DONE, DONE], Expect(1.0, True, True, "done", raw=1.0)),
    Case("wrong_finish", "desktop", [*EDIT, *MILK, *BREAD, DONE], Expect(0.0, False, True, "done", raw=0.0)),
    Case("partial", "desktop", [*EDIT, *MILK, *SAVE, DONE], Expect(0.0, False, True, "done", raw=0.5)),
    Case("collateral_edit", "desktop", [*SHOUT_EGGS, *LIST_DONE, DONE], Expect(0.0, False, True, "done", raw=0.0)),
    Case("invalid_format", "desktop", [*LIST_DONE, NO_ACTION], Expect(-1.0, True, False, "format_error", raw=1.0)),
    Case("refusal", "desktop", [*LIST_DONE, None], Expect(0.0, True, False, "model_refused", raw=1.0)),
    # desktop training never required done, so a correct state at the cap keeps its reward (LIN-3983 Manager's pick)
    Case("turn_cap", "desktop", LIST_DONE, Expect(1.0, True, False, "max_turns", raw=1.0), filler=WAIT),
    Case("verifier_error", "desktop", [DONE], "VerifierError", record="verifier_error"),
]
CASES = {f"{c.substrate}/{c.name}": c for c in WECHAT_CASES + DESKTOP_CASES}


@dataclass(frozen=True)
class Exported:
    v2: Path  # the admitted rows, with their S6 manifest beside
    pending: Path  # an admitted row and the pending one, under a manifest that binds only the first
    s4: Path  # rows only S4 runs, with no manifest: broken verifiers
    upstream: Path  # an empty upstream catalog, as the agent's prompt-data command takes at least one


def export(out: Path) -> Exported:
    out.mkdir(parents=True, exist_ok=True)
    admitted = [wechat_record(), desktop_record()]
    files = Exported(out / "v2.jsonl", out / "pending.jsonl", out / "s4.jsonl", out / "upstream.jsonl")
    _write(files.v2, admitted)
    export_manifest.write_manifest(files.v2, [(r, export_manifest.TRAINABLE) for r in admitted])
    _write(files.pending, [admitted[0], pending(admitted[0])])
    export_manifest.write_manifest(files.pending, [(admitted[0], export_manifest.TRAINABLE)])
    _write(files.s4, [verifier_error(r) for r in admitted])
    files.upstream.write_text("")
    return files


def _write(path: Path, rows: list[RuntimeTaskRecord]) -> None:
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))


@dataclass(frozen=True)
class Loaded:
    cli: dict[str, dict]  # the admitted rows by id, as the agent's prompt-data CLI wrote them for training
    s4: dict[str, dict]  # every other row, built as S4 builds a prompt row from a record no manifest admits
    checks: list[dict]

    def row_for(self, case: "Case") -> tuple[str, dict]:
        """The row a case runs, and where it came from: an admitted record's only from the training path."""
        record_id = record_for(case).id
        return ("agent_cli", self.cli[record_id]) if case.record == "main" else ("s4", self.s4[record_id])


def load(files: Exported, out: Path) -> Loaded:
    """The prompt rows, the admitted ones as the agent's prompt-data CLI writes them, and the load checks.

    The launcher's own ``prepare`` emits that CLI for ``--cua-synth-catalog``; test_smoke runs the command it emits on
    this export and compares it with ``load_cua_synth``, as no launcher runs here."""
    imported = records.load_cua_synth([files.v2], splits=["train"])
    rows = write_prompts(files, out / "prompts.jsonl")
    pending_id = pending(wechat_record()).id
    try:
        records.load_cua_synth([files.pending])
        refused = None
    except records.RecordError as e:
        refused = str(e)
    checks = [
        _check("loaded_count", len(imported) == len(rows) == 2, load_cua_synth=len(imported), agent_cli=len(rows)),
        _check(
            "loaded_ids",
            [r.id for r in imported] == [row["metadata"]["id"] for row in rows],
            ids=[row["metadata"]["id"] for row in rows],
        ),
        _check(
            "pending_fails_training_import",
            refused == f"{pending_id}: not admitted; its manifest does not bind it",
            error=refused,
        ),
    ]
    cli = {row["metadata"]["id"]: row for row in rows}
    s4 = {r.id: records.prompt_row(r) for r in records.read_records([files.pending, files.s4]) if r.id not in cli}
    return Loaded(cli, s4, checks)


def write_prompts(files: Exported, prompts: Path) -> list[dict]:
    """The agent's prompt-data CLI on this export, as the launcher's ``prepare`` runs it; its written rows."""
    agent.main(
        ["--write-prompts", str(prompts), "--split", "train", str(files.upstream), "--cua-synth", str(files.v2)]
    )
    return [json.loads(line) for line in prompts.read_text().splitlines()]


def _check(name: str, ok: bool, **facts) -> dict:
    return {"check": name, "ok": bool(ok), **facts}


def record_for(case: Case) -> RuntimeTaskRecord:
    main = wechat_record() if case.substrate == "mobilegym" else desktop_record()
    return {"main": main, "pending": pending(main), "verifier_error": verifier_error(main)}[case.record]


async def run_case(case: Case, loaded: Loaded, bundles: Path | None = None) -> dict:
    """One episode through ``agent.run`` on its prompt row, and how it compares with ``case.expect``; a desktop
    episode's start state is read off the guest after its reset, and every episode saves its evidence trace under
    ``bundles/<substrate>/<case>`` (``observed_screen``)."""
    source, row = loaded.row_for(case)
    start: dict = {}
    _START.set(start)
    evidence = bundles / case.substrate / case.name if bundles is not None else None
    if evidence is not None and evidence.exists():
        # an earlier run's trace there would pass for this episode's capture
        problems = [f"{evidence} already exists; each episode saves its evidence into a new directory"]
        return {"check": f"{case.substrate}/{case.name}", "row": source, "ok": False, "problems": problems}
    _EVIDENCE.set(evidence)
    with ScriptedPolicy(case.replies, case.filler) as policy:
        try:
            result = await agent.run(policy.base_url, row["prompt"], metadata=row["metadata"])
            aborted = None
        except InfraAbort as e:
            result, aborted = None, f"{e.exit_status}: {e}"
    outcome = {"check": f"{case.substrate}/{case.name}", "row": source, "instruction_shown": policy.instruction}
    problems = []
    if policy.instruction != record_for(case).instruction:
        problems.append("the model was not shown the record's instruction")
    if case.substrate == "desktop":
        outcome["start"] = start
        if start.get("list") != LIST_START.decode() or GEDIT_WINDOW not in start.get("windows", ""):
            problems.append("the desktop did not start with the seeded list open in gedit")
    if evidence is not None:
        outcome["bundles"], found = await check_trace(evidence, result, aborted)
        problems += found
    if isinstance(case.expect, str):
        outcome["aborted"] = aborted
        if aborted is None or not aborted.startswith(case.expect + ":"):
            problems.append(f"expected InfraAbort {case.expect}")
        return {**outcome, "ok": not problems, "problems": problems}
    if result is None:
        return {**outcome, "ok": False, "aborted": aborted, "problems": ["the episode aborted"]}
    pillar1, details = result["pillar1"], json.loads(result["pillar1"].get("details") or "{}")
    trained = await agent.reward_func(None, SimpleNamespace(metadata=result))
    got = Expect(
        reward=trained,
        state_success=pillar1["state_success"],
        eligible=pillar1["eligible"],
        exit_status=result["exit_status"],
        raw=details.get("reward" if case.substrate == "mobilegym" else "raw_score"),
    )
    outcome |= {"got": got.__dict__, "turns": pillar1["turns"], "details": details}
    for field in ("reward", "state_success", "eligible", "exit_status", "raw"):
        want = getattr(case.expect, field)
        if want is not None and getattr(got, field) != want:
            problems.append(f"{field}: expected {want!r}, got {getattr(got, field)!r}")
    return {**outcome, "ok": not problems, "problems": problems}


async def check_trace(path: Path, result: dict | None, aborted: str | None) -> tuple[dict, list[str]]:
    """What an episode's saved trace holds, and how it falls short: a start bundle, one per action on MobileGym, and an
    end bundle on every exit, the abort included, whose episode is how the agent ended and which scores offline as
    live; a desktop end bundle is also settled and scorable, unless the abort is the hold it calls for."""
    try:
        trace = Trace.load(path)
    except (OSError, ValueError) as e:
        return {"error": f"{type(e).__name__}: {e}"}, ["no readable evidence trace"]
    end = trace.end
    episode = end.episode if end is not None else None
    facts = {
        "steps": len(trace.steps),
        "end": None if end is None else {"step": end.step, "exit": end.meta.get("exit"), "episode": _asdict(episode)},
        "errors": list(trace.errors),
    }
    problems = [f"capture failed: {e}" for e in trace.errors]
    if end is None:
        return facts, [*problems, "no end bundle"]
    desktop = trace.family == "desktop"
    held = desktop_evidence.unscorable(trace.start, end) if desktop else None
    if held is not None and not (aborted or "").startswith(held[0] + ":"):
        problems.append("the end bundle cannot be scored: {}: {}".format(*held))
    if aborted is not None:
        if not str(end.meta.get("exit", "")).startswith("raised InfraAbort"):
            problems.append(f"the end bundle does not record the abort: {end.meta.get('exit')!r}")
        if desktop and held is None and aborted.startswith("VerifierError:"):
            facts["offline"] = await verify_trace(trace)
            if facts["offline"]["error"] is None:
                problems.append("the verifier the live judge saw fail scores the saved trace offline")
        return facts, problems
    stop_reason = STOP_REASONS[result["exit_status"]]
    # a desktop trace keeps no per-step state, so its steps are the actions the episode took
    steps = sum(not a.startswith("done(") for a in result["pillar1"]["actions"]) if desktop else len(trace.steps)
    if episode is None or (episode.stop_reason, episode.steps) != (stop_reason, steps):
        problems.append(f"the end bundle's episode is {episode}, not {stop_reason} after {steps} steps")
    if episode is None or held is not None:
        return facts, problems
    live = json.loads(result["pillar1"]["details"])
    offline = await verify_trace(trace)
    if desktop:
        facts["offline"] = {k: offline[k] for k in ("raw_score", "success")}
        live = {"raw_score": live.get("raw_score"), "success": result["pillar1"]["state_success"]}
    else:
        facts["offline"] = {k: offline[k] for k in ("reward", "is_correct", "signals")}
        live = {k: live[k] for k in ("reward", "is_correct", "signals")}
    if facts["offline"] != live:
        problems.append("the saved trace scores differently offline than the live judge")
    return facts, problems


def _asdict(episode) -> dict | None:
    return None if episode is None else dataclasses.asdict(episode)


_START: ContextVar[dict] = ContextVar("start")
_EVIDENCE: ContextVar[Path | None] = ContextVar("evidence", default=None)
GEDIT_WINDOW = "list.txt (~/Desktop) - gedit"


@contextlib.asynccontextmanager
async def observed_screen(task, spec):
    """``x11.open_screen``, which also reads a desktop's start state into the episode's ``_START`` before any turn, and
    has the session save its evidence trace where ``_EVIDENCE`` says."""
    async with open_screen(task, spec, evidence=_EVIDENCE.get()) as screen:
        if screen.family == "desktop":
            listed = await screen.session.run(f"cat {LIST_PATH}", user="root", timeout_s=60)
            windows = await screen.session.run("DISPLAY=:0 wmctrl -l", user="root", timeout_s=60)
            _START.get().update(list=listed.stdout, windows=windows.stdout)
        yield screen


def start_state(outcomes: dict[str, dict]) -> list[dict]:
    """MobileGym's start state, read off the no-op episode: what its judge saw is the reset's, as nothing acted."""
    if not ((wechat := outcomes.get("mobilegym/no_op")) and "details" in wechat):
        return []
    actual = {c["field"]: c["actual"] for c in wechat["details"].get("goal_checks", [])}
    ok = (
        actual.get("apps.wechat.settings.privacy.friendConfirmation") is True
        and actual.get("apps.wechat.moments") == []
    )
    return [_check("mobilegym/start_state", ok, goal_checks_actual=actual)]


async def smoke(out: Path, names: list[str], concurrency: int) -> list[dict]:
    with _observed():
        return await _smoke(out, names, concurrency)


@contextlib.contextmanager
def _observed():
    """The agent opens its screen through ``observed_screen`` for the smoke only; the wrapper only reads the guest."""
    opened, agent.open_screen = agent.open_screen, observed_screen
    try:
        yield
    finally:
        agent.open_screen = opened


async def _smoke(out: Path, names: list[str], concurrency: int) -> list[dict]:
    loaded = load(export(out), out)
    (out / "bundles").mkdir(exist_ok=True)
    bundles = Path(tempfile.mkdtemp(dir=out / "bundles", prefix="run-"))
    checks = list(loaded.checks)
    for check in checks:
        print(json.dumps(check, ensure_ascii=False), flush=True)
    gate = asyncio.Semaphore(concurrency)

    async def one(name: str) -> dict:
        async with gate:
            outcome = await run_case(CASES[name], loaded, bundles=bundles)
        print(json.dumps({k: v for k, v in outcome.items() if k != "details"}, ensure_ascii=False), flush=True)
        return outcome

    outcomes = {o["check"]: o for o in await asyncio.gather(*(one(n) for n in dict.fromkeys(names)))}
    checks += list(outcomes.values())
    for check in start_state(outcomes):
        print(json.dumps(check, ensure_ascii=False), flush=True)
        checks.append(check)
    (out / "results.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, default=str) + "\n" for c in checks))
    return checks


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="where the export, the prompt data and results.jsonl go")
    parser.add_argument("--case", action="append", choices=sorted(CASES), help="repeatable; default every case")
    parser.add_argument("--concurrency", type=int, default=4, help="sandboxes at once")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    checks = asyncio.run(smoke(args.out, args.case or list(CASES), args.concurrency))
    failed = [c["check"] for c in checks if not c["ok"]]
    print(json.dumps({"checks": len(checks), "failed": failed}, ensure_ascii=False))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
