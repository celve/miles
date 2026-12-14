"""The §7 smoke: one hand-made v2 record per substrate through export → S6 manifest → load → materialize → reset →
episode → training reward, on Pillar 1's own entry points, with a scripted model stand-in instead of a policy.

    python -m examples.experimental.cua_synth.v2.smoke <out dir> [--case <name> ...] [--concurrency 4]

The two records (MobileGym WeChat, ``mobilegym-assert`` with a native ``apps`` + ``patches`` reset; desktop
``python-reward`` on the ScaleCUA template, untrusted) are exported with their manifest and imported both by
``records.load_cua_synth`` and by the launcher's ``--cua-synth`` prompt-data command. Each case runs one written prompt
row through ``agent.run``: the scripted stand-in answers ``/v1/chat/completions`` with fixed replies (``None`` is the
session's context-length refusal; ``filler`` answers every turn after them), and the case checks the episode's
``reward``, ``pillar1.state_success`` and ``pillar1.eligible``, or the ``InfraAbort`` that discards the sample. A
pending record (no manifest entry) runs in S4 yet fails training import. Prints one JSON line per check and exits 1
on any mismatch. Needs the AgentENV variables (``E2B_API_URL``, ``E2B_SANDBOX_URL``, ``E2B_API_KEY_FILE``) and the
MobileGym template this checkout builds (``python -m examples.experimental.pillar1.x11_chrome.templates mobilegym``).
"""

import argparse
import asyncio
import base64
import hashlib
import json
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2 import export_manifest
from examples.experimental.pillar1 import agent, records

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
        self.requests.append([_texts(m) for m in body["messages"]])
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
        """The task text the model was shown in its first request."""
        texts = [t for m in (self.requests or [[]])[0] for t in ([m] if isinstance(m, str) else m)]
        task = [t for t in texts if t.startswith("Task: ")]
        return task[0].removeprefix("Task: ") if task else None


def _texts(message: dict) -> str | list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return content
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
LIST_REWARD = f"""from pathlib import Path
lines = [line.strip() for line in Path({LIST_PATH!r}).read_text().splitlines() if line.strip()]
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
            "from pathlib import Path\nPath('/home/user/Desktop/missing.txt').read_text()\nprint('REWARD:', 1.0)\n"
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
    s4: Path  # rows S4 runs that no manifest admits: pending ones and broken verifiers
    upstream: Path  # an empty upstream catalog, as the launcher's command takes at least one


def export(out: Path) -> Exported:
    out.mkdir(parents=True, exist_ok=True)
    admitted = [wechat_record(), desktop_record()]
    files = Exported(out / "v2.jsonl", out / "s4.jsonl", out / "upstream.jsonl")
    files.v2.write_text("".join(r.model_dump_json() + "\n" for r in admitted))
    export_manifest.write_manifest(files.v2, [(r, export_manifest.TRAINABLE) for r in admitted])
    s4 = [pending(r) for r in admitted] + [verifier_error(r) for r in admitted]
    files.s4.write_text("".join(r.model_dump_json() + "\n" for r in s4))
    files.upstream.write_text("")
    return files


def load(files: Exported, out: Path) -> tuple[dict[str, dict], list[dict]]:
    """The prompt rows by record id, the admitted ones as the launcher's prompt-data command writes them, and the
    load checks."""
    imported = records.load_cua_synth([files.v2], splits=["train"])
    prompts = out / "prompts.jsonl"
    # the command run_pillar1_qwen3_8_27b.prepare runs for --cua-synth-catalog
    agent.main(
        ["--write-prompts", str(prompts), "--split", "train", str(files.upstream), "--cua-synth", str(files.v2)]
    )
    rows = [json.loads(line) for line in prompts.read_text().splitlines()]
    try:
        records.load_cua_synth([files.s4])
        refused = None
    except records.RecordError as e:
        refused = str(e)
    checks = [
        _check("loaded_count", len(imported) == len(rows) == 2, imported=len(imported), launcher=len(rows)),
        _check(
            "loaded_ids",
            [r.id for r in imported] == [row["metadata"]["id"] for row in rows],
            ids=[row["metadata"]["id"] for row in rows],
        ),
        _check(
            "pending_fails_training_import", refused is not None and "no S6 export manifest" in refused, error=refused
        ),
    ]
    by_id = {row["metadata"]["id"]: row for row in rows}
    by_id |= {r.id: records.prompt_row(r) for r in records.read_records([files.s4])}
    return by_id, checks


def _check(name: str, ok: bool, **facts) -> dict:
    return {"check": name, "ok": bool(ok), **facts}


def row_for(case: Case, rows: dict[str, dict]) -> dict:
    main = wechat_record() if case.substrate == "mobilegym" else desktop_record()
    record = {"main": main, "pending": pending(main), "verifier_error": verifier_error(main)}[case.record]
    return rows[record.id]


async def run_case(case: Case, row: dict) -> dict:
    """One episode through ``agent.run`` on its prompt row, and how it compares with ``case.expect``."""
    with ScriptedPolicy(case.replies, case.filler) as policy:
        try:
            result = await agent.run(policy.base_url, row["prompt"], metadata=row["metadata"])
            aborted = None
        except InfraAbort as e:
            result, aborted = None, f"{e.exit_status}: {e}"
    outcome = {"check": f"{case.substrate}/{case.name}", "instruction_shown": policy.instruction}
    problems = []
    if policy.instruction != row["prompt"]:
        problems.append("the model was not shown the record's instruction")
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


def start_state(outcomes: dict[str, dict]) -> list[dict]:
    """The start state, read off the no-op episodes: what the judge saw is the reset's, as nothing acted."""
    checks = []
    if (wechat := outcomes.get("mobilegym/no_op")) and "details" in wechat:
        actual = {c["field"]: c["actual"] for c in wechat["details"].get("goal_checks", [])}
        ok = (
            actual.get("apps.wechat.settings.privacy.friendConfirmation") is True
            and actual.get("apps.wechat.moments") == []
        )
        checks.append(_check("mobilegym/start_state", ok, goal_checks_actual=actual))
    if (desk := outcomes.get("desktop/no_op")) and "details" in desk:
        want = hashlib.sha256(LIST_START).hexdigest()
        log = desk["details"].get("reset", [])
        checks.append(_check("desktop/start_state", want in json.dumps(log), sha256=want, reset_log=log))
    return checks


async def smoke(out: Path, names: list[str], concurrency: int) -> list[dict]:
    files = export(out)
    rows, checks = load(files, out)
    for check in checks:
        print(json.dumps(check, ensure_ascii=False), flush=True)
    gate = asyncio.Semaphore(concurrency)

    async def one(name: str) -> dict:
        async with gate:
            outcome = await run_case(CASES[name], row_for(CASES[name], rows))
        print(json.dumps({k: v for k, v in outcome.items() if k != "details"}, ensure_ascii=False), flush=True)
        return outcome

    outcomes = {o["check"]: o for o in await asyncio.gather(*(one(n) for n in names))}
    checks += [{k: v for k, v in o.items()} for o in outcomes.values()]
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
    checks = asyncio.run(smoke(args.out, args.case or list(CASES), args.concurrency))
    failed = [c["check"] for c in checks if not c["ok"]]
    print(json.dumps({"checks": len(checks), "failed": failed}, ensure_ascii=False))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
