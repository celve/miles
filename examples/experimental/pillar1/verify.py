"""One verify call over the four Tier-1 verifier kinds, dispatched on the record's `verify.lang`.

    verifier = Verifier(scalecua_dir=<SCALE-CUA checkout>, scalecua_data=<ScaleCUA HF snapshot>)
    records = verifier.load(catalog_paths, splits=["train"])         # unjudgeable records left out, named in .excluded
    async with open_desktop_session(materialize(record)) as session:  # or x11_chrome.session.open_session
        verdict = await verifier.verify(record, session, answer, end="done", gate=None)  # answer None: no done

| `verify.lang` | session | judged by |
| --- | --- | --- |
| `osworld-evaluator` | `DesktopSession` | SCALE-CUA's desktop_env host-side through `SandboxBridge` (`desktop_osworld.OSWorldJudge`) |
| `python-reward` | `DesktopSession` | the task's `reward.py` in the guest, its last `REWARD: x` line |
| `webharbor-upstream` | `WebHarborSession` | the task's own `tests/test.sh` (`x11_chrome.session`) |
| `mobilegym-judge` | `MobileGymSession` | MobileGym's judge on the page's final state (`x11_chrome.session`) |
| `mobilegym-assert` | `MobileGymSession` | a cua_synth v2 row's assertions, by the recipe's `mobilegym_synth` in the guest |

The verdict's `score` may be partial (MobileGym). A cua_synth v2 row (`verify.reward = "success"`) scores 1 or 0 on
its verdict's `success`, which is the state alone. A verdict with `error` set is a verifier that crashed on this state,
never a 0 to train on. A guest read or request that never completed or was refused raises `InfraAbort`, the rollout's
discard. Upstream graders run as their benchmark defines them, OSWorld's postconfig saves included (Manager's ruling on
LIN-3892, 2026-12-12), so they credit an edit the agent left unsaved; a verifier that is not upstream runs under
`guard.sh`. A v2 desktop row's verifier reads the start and end evidence bundles (`desktop_evidence`), the end one
taken by the session's settle step, which never saves for the agent. No grader runs Playwright: the judge's process
gets a stand-in that refuses it.
"""

import ast
import asyncio
import base64
import json
import re
import shlex
import sys
import tempfile
import threading
import types
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from examples.experimental.browser_page.page_client import PageError
from examples.experimental.cua_synth.adapters.desktop import as_user, parse_reward, reward_command
from examples.experimental.cua_synth.adapters.desktop_osworld import GUARD, GUEST_GUARD
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.substrate import InfraError
from examples.experimental.cua_synth.v2 import desktop_evidence
from examples.experimental.pillar1.desktop import DesktopSession
from examples.experimental.pillar1.records import V2_REWARD, RecordError, load_records
from examples.experimental.pillar1.x11_chrome.session import MobileGymSession, WebHarborSession

from miles.rollout.agentic.errors import InfraAbort

REWARD_TIMEOUT_S = 180

# Manager's ruling on LIN-3892, 2026-12-12: WebHarbor's own verifier cannot judge these; it is not patched.
_SHOTS_DIR = (
    "WebHarbor's tests/build_trajectory.py reads shots_dir (l.523) before assigning it (l.545), "
    "so it crashes on any run with screenshots"
)
_RECORDER = "its verifier wants the screenshot chain of another recorder than the X11 session's"
UNJUDGEABLE: dict[str, str] = {
    f"webharbor:drugs-com--{n}": _RECORDER if n in (2, 4, 10, 11) else _SHOTS_DIR for n in range(21)
}
_PLAYWRIGHT = "its grader reaches Playwright ({}), which Pillar 1 never runs (Linyu: only X11, no Playwright)"
UNJUDGEABLE |= {
    f"scalecua:{task}": _PLAYWRIGHT.format(why)
    for task, why in {
        "236833a3-5704-47fc-888c-4f298f09f799_traj_verify_2": "active_tab_info",
        "2888b4e6-5b47-4b57-8bf5-c73827890774_traj_verify_4": "active_tab_info",
        "82279c77-8fc6-46f6-9622-3ba96f61b477_traj_verify_5": "open_tabs_info",
        "ae78f875-5b98-4907-bbb5-9c737fc68c03_traj_verify_4": "postconfig chrome_open_tabs",
        "b4f95342-463e-4179-8c3f-193cd7241fb2_traj_verify_2": "open_tabs_info",
        "b4f95342-463e-4179-8c3f-193cd7241fb2_traj_verify_3": "active_tab_info",
        "b4f95342-463e-4179-8c3f-193cd7241fb2_traj_verify_4": "active_tab_info",
        "b7895e80-f4d1-4648-bee0-4eb45a6f1fa8_traj_verify_0": "active_tab_html_parse",
        "b7895e80-f4d1-4648-bee0-4eb45a6f1fa8_traj_verify_2": "active_tab_html_parse",
        "c1fa57f3-c3db-4596-8f09-020701085416_traj_verify_0": "active_tab_info",
        "c1fa57f3-c3db-4596-8f09-020701085416_traj_verify_1": "active_tab_info",
        "c1fa57f3-c3db-4596-8f09-020701085416_traj_verify_2": "active_tab_info",
        "c1fa57f3-c3db-4596-8f09-020701085416_traj_verify_3": "open_tabs_info",
        "da46d875-6b82-4681-9284-653b0c7ae241_traj_verify_4": "active_tab_info",
        "0e5303d4-8820-42f6-b18d-daf7e633de21_traj_verify_5": "active_tab_info",
    }.items()
}
UNJUDGEABLE["hybridcua:b88a0860-140b-4c19-a753-79f5d1618a37"] = _PLAYWRIGHT.format("reward.py imports it")
_RESET_PLAYWRIGHT = (
    "its reset initial_setup.py imports Playwright, which Pillar 1 never runs (Linyu: only X11, no Playwright)"
)
UNJUDGEABLE |= {
    f"hybridcua:{task}": _RESET_PLAYWRIGHT
    for task in (
        "00000000-0000-4000-8000-000000000023",
        "05e00b74-59ec-4a60-be63-8e5e59dbb91e",
        "73488edc-895e-4d5d-8e0c-7c84f3958773",
        "aa90a833-40be-4b0c-b5d1-a61f3e76c9bc",
    )
}
UNJUDGEABLE["scalecua:3aaa4e37-dc91-482e-99af-132a612d40f3_traj_verify_3"] = (
    "its postconfig steps have no parameters, which desktop_env's SetupController indexes before running any"
)
UNJUDGEABLE["scalecua:58d3eeeb-e9d0-499f-962e-fd0db2a744d8_traj_verify_4"] = (
    "its expected rule names a file in the dataset author's checkout (/home/lvbowen/...), which no reset reproduces"
)
_SETUP_TIMEOUT = "its postconfig passes execute a timeout, which desktop_env's SetupController rejects on every run"
_ARITY = "its metric takes one argument but desktop_env passes it the expected rule too, failing on every run"
UNJUDGEABLE |= {f"scalecua:4188d3a4-077d-46b7-9c86-23e1a036f6c1_traj_verify_{n}": _SETUP_TIMEOUT for n in (3, 4, 5)}
UNJUDGEABLE |= {f"scalecua:358aa0a7-6677-453f-ae35-e440f004c31e_traj_verify_{n}": _SETUP_TIMEOUT for n in (3, 4)}
UNJUDGEABLE |= {
    f"scalecua:{task}": _ARITY
    for task in (
        "2cd43775-7085-45d8-89fa-9e35c0a915cf_traj_verify_1",
        "455d3c66-7dc6-4537-a39a-36d3e9119df7_traj_verify_0",
        "c59742c0-4323-4b9d-8a02-723c251deaa0_traj_verify_1",
        "ce88f674-ab7a-43da-9201-468d38539e4a_traj_verify_0",
        "3ce045a0-877b-42aa-8d2c-b4a863336ab8_traj_verify_7",
        "b6781586-6346-41cd-935a-a6b1487918fc_traj_verify_5",
        "c288e301-e626-4b98-a1ab-159dcb162af5_traj_verify_1",
    )
}
_CLIPBOARD = "its metric is_in_vm_clickboard indexes its first argument as the config, but desktop_env passes the clipboard text"
UNJUDGEABLE |= {f"scalecua:716a6079-22da-47f1-ba73-c9d58f986a38_traj_verify_{n}": _CLIPBOARD for n in (0, 1)}
INFEASIBLE = "an OSWorld infeasible task scores 1 only after a FAIL action, which Pillar 1's seven actions lack"


def unjudgeable(record: RuntimeTaskRecord) -> str | None:
    """Why no harness can judge `record`, or None."""
    if record.id in UNJUDGEABLE:
        return UNJUDGEABLE[record.id]
    if record.verify.get("lang") == "osworld-evaluator" and _evaluator(record).get("func") == "infeasible":
        return INFEASIBLE
    return None


# Text that is not Python is held to anything that reads as an import of it, so an unparsable script fails closed.
_IMPORT_TEXT = re.compile(r"(?:import|from)\s[\w\s.,()]*\bplaywright\b|['\"]playwright\b")


def _called_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _literal(node: ast.expr) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None


def _python_imports_playwright(source: str) -> bool:
    """Whether `source` imports Playwright by a literal name, or runs a literal command that does.

    Known limit: a static scan does not see a computed module name, `exec`/`eval` or an encoded payload, and nothing
    at runtime refuses one on the guest (the ScaleCUA image installs Playwright)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return bool(_IMPORT_TEXT.search(source))
    importers = {"__import__", "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            importers |= {alias.asname for alias in node.names if alias.name == "import_module" and alias.asname}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if node.level == 0 else []
        elif isinstance(node, ast.Call) and _called_name(node.func) in importers:
            keywords = {kw.arg: _literal(kw.value) for kw in node.keywords}
            name = _literal(node.args[0]) if node.args else keywords.get("name")
            package = _literal(node.args[1]) if len(node.args) > 1 else keywords.get("package")
            if not isinstance(name, str):
                continue
            if name.startswith(".") and isinstance(package, str):
                name = package  # importlib resolves ".x" against `package`, so the top level is the package's
            names = [name]
        elif isinstance(node, ast.Call) and _called_name(node.func) in _RUNS_COMMAND:
            values = [_literal(arg) for arg in node.args] + [_literal(kw.value) for kw in node.keywords]
            words = [v for v in values if isinstance(v, str)]
            if _argv_imports_playwright(words) or any(
                _command_imports_playwright(v) for v in values if isinstance(v, (str, list, tuple))
            ):
                return True
            continue
        else:
            continue
        if any(name.split(".")[0] == "playwright" for name in names):
            return True
    return False


# subprocess, os and asyncio calls that run their literal arguments as a child command.
_RUNS_COMMAND = frozenset(
    {"run", "call", "check_call", "check_output", "Popen", "getoutput", "getstatusoutput", "system", "popen"}
    | {"create_subprocess_exec", "create_subprocess_shell"}
    | {f"{base}{suffix}" for base in ("exec", "spawn") for suffix in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")}
)
# `-c` with its payload in the next word or attached (`-c'…'`), and the shells' combined options ending in it.
_INLINE = re.compile(r"-[A-Za-z]*c(?P<attached>.*)", re.S)
_MODULE = re.compile(r"-m(?P<attached>.*)", re.S)


def _argv_imports_playwright(argv: list[str]) -> bool:
    for flag, arg in zip(argv, [*argv[1:], ""], strict=False):
        if inline := _INLINE.fullmatch(flag):
            code = inline["attached"] or arg
            if _python_imports_playwright(code) or _command_imports_playwright(code):
                return True
        if module := _MODULE.fullmatch(flag):
            if (module["attached"] or arg).split(".")[0] == "playwright":
                return True
    return False


def _command_imports_playwright(value: Any) -> bool:
    """Whether a reset step or evaluator, at any depth, runs Python inline (`-c`, `-m`) that imports Playwright."""
    if isinstance(value, dict):
        return any(_command_imports_playwright(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        argv = all(isinstance(v, str) for v in value) and _argv_imports_playwright(list(value))
        return argv or any(_command_imports_playwright(v) for v in value)
    if isinstance(value, str):
        try:
            return _argv_imports_playwright(shlex.split(value))
        except ValueError:
            return bool(_IMPORT_TEXT.search(value))
    return False


def playwright_imports(record: RuntimeTaskRecord) -> list[str]:
    """Where `record`'s reset files, reset steps or verify fields import Playwright."""
    reset = dict(record.reset or {})
    found = [
        f"reset.files[{rel}]"
        for rel, data in (reset.pop("files", None) or {}).items()
        if _python_imports_playwright(base64.b64decode(data).decode("utf-8", "replace"))
    ]
    found += [f"reset.{key}" for key, value in reset.items() if _command_imports_playwright(value)]
    for key, value in record.verify.items():
        if not isinstance(value, str):
            continue
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = None
        structured = isinstance(parsed, (dict, list))
        if _command_imports_playwright(parsed) if structured else _python_imports_playwright(value):
            found.append(f"verify.{key}")
    return found


def _evaluator(record: RuntimeTaskRecord) -> dict:
    try:
        evaluator = json.loads(record.verify["source"])
    except (KeyError, TypeError, ValueError) as e:
        raise RecordError(f"{record.id}: its osworld evaluator is not JSON: {e}") from e
    if not isinstance(evaluator, dict):
        raise RecordError(f"{record.id}: its osworld evaluator is not an object")
    return evaluator


class Verifier:
    """`scalecua_dir` (a SCALE-CUA checkout) with `scalecua_data` (ScaleCUA's HF snapshot) enables `osworld-evaluator`;
    `judge` and `bridge` replace the OSWorld judge and `SandboxBridge` for tests."""

    def __init__(
        self,
        *,
        scalecua_dir: str | Path | None = None,
        scalecua_data: str | Path | None = None,
        judge=None,
        bridge: Callable | None = None,
    ):
        if judge is None and scalecua_dir and scalecua_data:
            from examples.experimental.cua_synth.adapters.desktop_osworld import OSWorldJudge

            refuse_playwright()
            judge = OSWorldJudge(scalecua_dir, Path(scalecua_data) / "osworld/judge_functions/rl_tasks")
        if bridge is None:
            from examples.experimental.scalecua_desktop.bridge import SandboxBridge as bridge
        self.judge, self.bridge = judge, bridge
        self.excluded: dict[str, str] = {}

    def load(self, paths: Iterable[Path], **filters) -> list[RuntimeTaskRecord]:
        """PR A's `load_records(paths, **filters)` less the records no harness can judge, each named in `excluded`
        with its reason; a record this verifier cannot judge for want of configuration fails the load."""
        kept = []
        for record in load_records(paths, **filters):
            if reason := unjudgeable(record):
                self.excluded[record.id] = reason
            else:
                self.check(record)
                kept.append(record)
        return kept

    def check(self, record: RuntimeTaskRecord) -> None:
        """Raise `RecordError` unless this verifier can judge `record`."""
        if reason := unjudgeable(record):
            raise RecordError(f"{record.id}: no harness can judge it: {reason}")
        if found := playwright_imports(record):
            raise RecordError(
                f"{record.id}: {', '.join(found)} imports Playwright and the record is not in UNJUDGEABLE"
            )
        lang = record.verify.get("lang")
        if lang not in _JUDGES:
            raise RecordError(f"{record.id}: no verifier for verify.lang {lang!r}; known: {sorted(_JUDGES)}")
        if lang == "osworld-evaluator":
            _evaluator(record)
            if self.judge is None:
                raise RecordError(f"{record.id}: osworld-evaluator needs Verifier(scalecua_dir=, scalecua_data=)")

    async def verify(
        self,
        record: RuntimeTaskRecord,
        session,
        answer: str | None = None,
        *,
        end: str | None = None,
        gate: str | None = None,
    ) -> Verdict:
        """Judge the session's current state after an episode that ended as `end` (`x11_chrome.session.STOP_REASONS`),
        `gate` the typed-code gate's reason if it closed (kept in a desktop end bundle); infra failures raise
        `InfraAbort`."""
        self.check(record)
        session_type, judge = _JUDGES[record.verify["lang"]]
        if not isinstance(session, session_type):
            raise RecordError(f"{record.id}: judged on a {type(session).__name__}, not a {session_type.__name__}")
        if isinstance(session, DesktopSession) and session.task.record.id != record.id:
            raise RecordError(f"{record.id}: judged on the session of {session.task.record.id}")
        try:
            return await judge(self, record, session, answer, end, gate)
        except InfraError as e:
            raise InfraAbort("VerifierGuestLost", str(e)) from e
        except PageError as e:
            raise InfraAbort("VerifierRequestRefused", str(e)) from e

    async def _python_reward(self, record: RuntimeTaskRecord, session: DesktopSession, answer, end, gate) -> Verdict:
        path = f"{session.task.guest_dir}/verify/reward.py"
        await session.write({"verify/reward.py": record.verify["source"].encode()}, session.task.guest_dir)
        if session.task.trusted:  # upstream reward scripts run as CUA-Gym ran them
            command = as_user(reward_command(path))
        else:
            guard_dir, guard_name = GUEST_GUARD.rsplit("/", 1)
            await session.write({guard_name: GUARD.read_bytes()}, guard_dir)
            command = f"sh {GUEST_GUARD} {reward_command(path)}"
        if session.v2:  # a v2 verifier reads the bundles, the end one taken by the settle step
            await session.settle(answer, end, gate)
            code = shlex.quote(desktop_evidence.REWARD_CODE)
            bundles = f"{session.evidence_dir}/start.json {session.evidence_dir}/end.json"
            command = (
                f"sh {GUEST_GUARD} timeout {desktop_evidence.REWARD_TIMEOUT_S} python3 -c {code} {path} {bundles}"
            )
        result = await session.run(command, timeout_s=REWARD_TIMEOUT_S)
        verdict = parse_reward(result.stdout or "", result.stderr or "", result.exit_code)
        if record.verify.get("reward") == V2_REWARD:
            desktop_evidence.v2_verdict(verdict)
        return _with_reset(verdict, session)

    async def _osworld(self, record: RuntimeTaskRecord, session: DesktopSession, answer, end, gate) -> Verdict:
        evaluator, trusted = _evaluator(record), session.task.trusted

        # The judge's lost-request log and guest-arch shim are per thread, so it runs whole on one.
        def judge() -> Verdict:
            _TRIED.playwright = []
            with self.bridge(session.sandbox) as bridge, tempfile.TemporaryDirectory() as cache:
                verdict = self.judge.verdict(bridge.vm_ip, evaluator, record.id, cache, trusted=trusted)
            if _TRIED.playwright:
                return Verdict(
                    error=f"the grader tried Playwright ({_TRIED.playwright[0]}), which Pillar 1 never runs"
                )
            return verdict

        return _with_reset(await asyncio.to_thread(judge), session)

    async def _chrome(self, record: RuntimeTaskRecord, session, answer: str | None, end: str | None, gate) -> Verdict:
        return await session.verify(answer, end)


_TRIED = threading.local()


class PlaywrightRefused(RuntimeError):
    pass


def _refuse(name: str):
    def refused(*args, **kwargs):
        vars(_TRIED).setdefault("playwright", []).append(name)
        raise PlaywrightRefused(f"Pillar 1 runs no Playwright: {name}")

    return refused


def _sync_api_attribute(name: str):
    # inspect.getmodule reads __file__ off every module in sys.modules, so a private name must stay missing.
    if name.startswith("_"):
        raise AttributeError(f"module 'playwright.sync_api' has no attribute {name!r}")
    return _refuse(f"playwright.sync_api.{name}")


_STAND_IN = types.ModuleType("playwright")
_STAND_IN.sync_api = types.ModuleType("playwright.sync_api")
_STAND_IN.sync_api.Error = _STAND_IN.sync_api.TimeoutError = PlaywrightRefused
_STAND_IN.sync_api.__getattr__ = _sync_api_attribute
_STAND_IN.__file__ = _STAND_IN.sync_api.__file__ = None


def refuse_playwright() -> None:
    """Make `playwright` a stand-in that refuses every use, before desktop_env imports it at module level."""
    if sys.modules.get("playwright") not in (None, _STAND_IN):
        raise RuntimeError("Playwright is already imported in this process; Pillar 1's judge runs without it")
    sys.modules |= {"playwright": _STAND_IN, "playwright.sync_api": _STAND_IN.sync_api}


def _with_reset(verdict: Verdict, session: DesktopSession) -> Verdict:
    verdict.details.setdefault("reset", session.reset_log)
    return verdict


_JUDGES = {
    "osworld-evaluator": (DesktopSession, Verifier._osworld),
    "python-reward": (DesktopSession, Verifier._python_reward),
    "webharbor-upstream": (WebHarborSession, Verifier._chrome),
    "mobilegym-judge": (MobileGymSession, Verifier._chrome),
    "mobilegym-assert": (MobileGymSession, Verifier._chrome),
}
