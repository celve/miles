"""The verify dispatch per kind against stand-in sandboxes, judges and page clients, and the load-time refusals."""

import ast
import base64
import contextlib
import dataclasses
import http.server
import inspect
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from examples.experimental.cua_synth.adapters import desktop_osworld
from examples.experimental.cua_synth.adapters.desktop import REPLAY as CUA_REPLAY
from examples.experimental.cua_synth.adapters.desktop_osworld import GUEST_GUARD, OSWorldJudge
from examples.experimental.pillar1 import desktop
from examples.experimental.pillar1 import records as pr
from examples.experimental.pillar1 import verify as pv
from examples.experimental.pillar1.x11_chrome import session as x11

from miles.rollout.agentic.errors import InfraAbort

from ..cua_synth.test_desktop import _OK, _judge, _swallowing_getter
from .test_records import _hybridcua, _jsonl, _mobilegym, _record, _scalecua, _webharbor_upstream
from .x11_chrome.test_session import MOBILE, PASS, FakeSandbox

PAGE_CLIENT = x11._Client
STATE_REWARD = "print('checking'); print('REWARD:', 1.0 if state.get('saved') else 0.0)"


class CommandExitException(Exception):
    def __init__(self, exit_code, stdout="", stderr=""):
        self.exit_code, self.stdout, self.stderr = exit_code, stdout, stderr


class TimeoutException(Exception):
    """What e2b raises for a command's deadline and for a stream lost with its sandbox."""


SETTLED = {
    "windows": [],
    "answered": [],
    "terminated": [],
    "killed": [],
    "stable": True,
    "still_s": 2.0,
    "seconds": 2.0,
}


class DesktopSandbox:
    """`state` is the guest; a reward script is Python run with it as `state`; `lose` names a command that never returns.
    `guest` is what `capture.py` reads and `settle` its settle report; a v2 reward runs as Python on the saved bundles.
    """

    def __init__(self):
        self.state, self.written, self.ran, self.lose = {}, {}, [], None
        self.guest, self.settle = {"files": {}, "configs": {}, "gsettings": ""}, dict(SETTLED)
        self.lost_with = ConnectionResetError("stream closed")
        self.commands = SimpleNamespace(run=self._run)
        self.files = SimpleNamespace(write=self._write, read=self._read)

    async def _write(self, path, data):
        self.written[path] = data.encode() if isinstance(data, str) else data

    async def _read(self, path, format="text", **kwargs):
        return self.written[path]

    def _capture(self, command):
        mode, out = re.search(r"capture\.py (start|settle) ([^ ']+)", command).groups()
        captured = {**self.guest, **({"settle": self.settle} if mode == "settle" else {})}
        self.written[out] = json.dumps(captured).encode()
        return SimpleNamespace(exit_code=0, stdout="", stderr="")

    def _v2_reward(self):
        from examples.experimental.cua_synth.v2 import desktop_evidence

        with tempfile.TemporaryDirectory() as scratch:
            names = ("verify/reward.py", "evidence/start.json", "evidence/end.json")
            for name in names:
                Path(scratch, name.split("/")[1]).write_bytes(self.written[f"/tmp/cua_synth/{name}"])
            argv = [sys.executable, "-c", desktop_evidence.REWARD_CODE, "reward.py", "start.json", "end.json"]
            run = subprocess.run(argv, cwd=scratch, capture_output=True, text=True)
        if run.returncode:
            raise CommandExitException(run.returncode, run.stdout, run.stderr)
        return SimpleNamespace(exit_code=0, stdout=run.stdout, stderr=run.stderr)

    async def _run(self, command, *, user, timeout, envs):
        self.ran.append(command)
        if self.lose and self.lose in command:
            raise self.lost_with
        if command == "cat /tmp/cua_synth-reset.log":
            return SimpleNamespace(exit_code=0, stdout='{"ok": true, "index": 0}\n', stderr="")
        if "capture.py" in command:
            return self._capture(command)
        if "evidence/end.json" in command:
            return self._v2_reward()
        if "verify/reward.py" in command:
            out, code = io.StringIO(), 0
            with contextlib.redirect_stdout(out):
                try:
                    exec(self.written["/tmp/cua_synth/verify/reward.py"].decode(), {"state": self.state})
                except Exception:  # noqa: BLE001
                    code = 1
            if code:
                raise CommandExitException(code, out.getvalue(), "Traceback")
            return SimpleNamespace(exit_code=0, stdout=out.getvalue(), stderr="")
        return SimpleNamespace(exit_code=0, stdout="", stderr="")


@pytest.fixture
def desktop_box(monkeypatch):
    e2b = types.ModuleType("e2b")
    e2b.CommandExitException, e2b.TimeoutException = CommandExitException, TimeoutException
    monkeypatch.setitem(sys.modules, "e2b", e2b)
    box = DesktopSandbox()

    @contextlib.asynccontextmanager
    async def open_e2b(spec):
        box.template, box.ttl_s = spec.template, spec.ttl_s
        yield box

    monkeypatch.setattr(desktop, "open_e2b", open_e2b)
    return box


class Bridge:
    vm_ip = "h:1:2:3:4"

    def __init__(self, sandbox):
        self.sandbox = sandbox

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def _hybrid(tmp_path, source=STATE_REWARD):
    record = _hybridcua(tmp_path)
    return record.model_copy(update={"verify": {**record.verify, "source": source}})


def _osworld_verifier(evaluate, seen=None):
    return pv.Verifier(judge=_judge(evaluate, seen=seen), bridge=Bridge)


def test_every_lang_the_loader_admits_has_a_judge():
    assert set(pv._JUDGES) == set().union(*pr.VERIFY_LANGS.values(), *pr.V2_VERIFY_LANGS.values())


# python-reward


async def test_python_reward_scores_the_guest_state_with_the_tasks_own_script(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        wrong = await pv.Verifier().verify(record, session)
        desktop_box.state["saved"] = True
        right = await pv.Verifier().verify(record, session)
    assert (wrong.score, wrong.success, wrong.error) == (0.0, False, None)
    assert (right.score, right.success) == (1.0, True)
    assert desktop_box.template == "cuagym-desktop" and desktop_box.ran[0] == "sh /tmp/cua_synth/reset.sh"
    assert right.details["reset"] == [{"ok": True, "index": 0}]
    assert desktop_box.written["/tmp/cua_synth/replay.py"] == desktop.REPLAY.read_bytes()
    assert desktop_box.written["/tmp/cua_synth/cua_replay.py"] == CUA_REPLAY.read_bytes()
    assert "runuser -u user" in desktop_box.ran[-1] and GUEST_GUARD not in desktop_box.ran[-1]


async def test_python_reward_whose_guest_read_is_lost_is_infra_not_a_zero(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        desktop_box.lose = "verify/reward.py"
        with pytest.raises(InfraAbort, match="stream closed"):
            await pv.Verifier().verify(record, session)


async def test_python_reward_whose_command_stream_dies_with_its_sandbox_is_infra(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        desktop_box.lose, desktop_box.lost_with = "verify/reward.py", TimeoutException("context deadline exceeded")
        with pytest.raises(InfraAbort, match="deadline"):
            await pv.Verifier().verify(record, session)


async def test_python_reward_that_crashes_is_a_verdict_error(tmp_path, desktop_box):
    record = _hybrid(tmp_path, "print('REWARD: 1.0'); raise SystemError")
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        verdict = await pv.Verifier().verify(record, session)
    assert verdict.error.startswith("reward script exited 1") and not verdict.success


async def test_an_untrusted_reward_script_runs_under_the_guard(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    task = dataclasses.replace(pr.materialize(record), trusted=False)
    async with desktop.open_desktop_session(task) as session:
        await pv.Verifier().verify(record, session)
    assert desktop_box.ran[-1].startswith(f"sh {GUEST_GUARD} timeout 120 python3")
    assert desktop_box.written[GUEST_GUARD].startswith(b"#!/bin/sh")


async def test_a_reset_that_fails_or_never_answers_is_infra(tmp_path, desktop_box):
    desktop_box.lose = "reset.sh"
    with pytest.raises(InfraAbort, match="DesktopCommandFailed|stream closed"):
        async with desktop.open_desktop_session(pr.materialize(_hybrid(tmp_path))):
            pass


# osworld-evaluator


async def test_osworld_scores_through_the_bridge_with_the_guest_arch(tmp_path, desktop_box):
    record = _scalecua(tmp_path)
    seen = []
    verifier = _osworld_verifier(lambda: 1.0 if platform.machine() == "x86_64" else 0.5, seen)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        verdict = await verifier.verify(record, session)
    assert (verdict.score, verdict.success) == (1.0, True) and verdict.details["reset"]
    assert seen == [json.loads(record.verify["source"])]


async def test_osworld_wrong_state_is_zero_and_a_lost_read_is_infra(tmp_path, desktop_box, guest):
    import requests

    record = _scalecua(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        guest["/missing"] = 404
        assert (await _osworld_verifier(_swallowing_getter("/missing")).verify(record, session)).score == 0.0
        guest["/file"] = requests.exceptions.ConnectionError("reset")
        with pytest.raises(InfraAbort, match="GET /file: ConnectionError"):
            await _osworld_verifier(_swallowing_getter("/file")).verify(record, session)
        guest["/image"] = "truncated"
        with pytest.raises(InfraAbort, match="GET /image: ChunkedEncodingError"):
            await _osworld_verifier(_swallowing_getter("/image")).verify(record, session)


NO_ROUTE = (
    404,
    b"<h1>Not Found</h1><p>The requested URL was not found on the server. If you entered the URL manually",
)


@pytest.mark.parametrize("answers", [[403] * 3, [500] * 3, [405] * 3, [400, 503, 401], [NO_ROUTE] * 3])
async def test_osworld_file_read_the_guest_or_gateway_refuses_is_infra(tmp_path, desktop_box, guest, answers):
    record = _scalecua(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        guest["/file"] = list(answers)
        with pytest.raises(InfraAbort, match="refused with"):
            await _osworld_verifier(_swallowing_getter("/file")).verify(record, session)
        guest["/file"] = [(404, b'{"error": "File not found"}')]
        assert (await _osworld_verifier(_swallowing_getter("/file")).verify(record, session)).score == 0.0
        guest["/file"] = [500, 200]
        assert (await _osworld_verifier(_swallowing_getter("/file")).verify(record, session)).score == 1.0


async def test_a_trusted_getter_writes_its_host_temp_files_in_the_calls_cache(tmp_path, desktop_box):
    record = _scalecua(tmp_path)
    written = []

    def evaluate():
        path = os.path.join(tempfile.gettempdir(), "local_folders_list.txt")
        with tempfile.NamedTemporaryFile(delete=False) as other:
            written.extend([path, other.name])
        return 1.0

    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        await _osworld_verifier(evaluate).verify(record, session)
        await _osworld_verifier(evaluate).verify(record, session)
    caches = {Path(p).parent for p in written}
    assert len(caches) == 2 and not caches & {Path(tempfile.gettempdir())}


class SetupController:
    def __init__(self, cache_dir, **kwargs):
        self.cache_dir = cache_dir

    def reset_cache_dir(self, cache_dir):
        self.cache_dir = cache_dir


def _env(cache, metric=None):
    def check_list(result, rules):
        return 1.0 if open(result).read() == "Invoices" else 0.0

    class DesktopEnv:
        def _set_task_info(self, info):
            self.cache_dir = os.path.join(self.cache_dir_base, info["id"])
            self.metric = metric or check_list

    judge = object.__new__(OSWorldJudge)
    judge._desktop_env = SimpleNamespace(DesktopEnv=DesktopEnv)
    judge._controllers = (lambda **kw: None, SetupController)
    return judge._env("h:1:2:3:4", {"func": "check_list", "result": {"type": "x"}}, "t", cache, True)


def test_a_metric_that_opens_a_host_path_its_inputs_name_outside_the_cache_is_refused(tmp_path):
    outside = tmp_path / "host.jpg"
    outside.write_text("Invoices")
    (tmp_path / "cache").mkdir()

    def opens_original(result, expected):
        try:
            return 1.0 if open(expected["rules"]["original_path"]).read() == result else 0.0
        except OSError:
            return 0.0

    read = []

    def reads_original(result, expected):
        with open(expected["rules"]["original_path"]) as f:
            read.append(f.read())
        return 1.0

    for metric in (opens_original, reads_original):
        env = _env(str(tmp_path / "cache"), metric=metric)
        for original in (outside, tmp_path / "author-checkout" / "missing.jpg"):
            with pytest.raises(ValueError, match="outside the judge's cache"):
                env.metric("Invoices", {"rules": {"original_path": str(original)}})
    assert read == []
    compares = _env(str(tmp_path / "cache"), metric=lambda result, expected: float(result == str(outside)))
    assert compares.metric(str(outside), {}) == 1.0
    inside = tmp_path / "cache" / "t" / "original.jpg"
    inside.parent.mkdir()
    inside.write_text("Invoices")
    assert env.metric("Invoices", {"rules": {"original_path": str(inside)}}) == 1.0


def test_a_trusted_getters_fixed_temp_file_lands_in_the_cache_and_still_scores(tmp_path):
    def get_local_folder_list():
        path = os.path.join(tempfile.gettempdir(), "local_folders_list.txt")
        with open(path, "w") as f:
            f.write("Invoices")
        return path

    cache = str(tmp_path)
    with desktop_osworld.judge_tempdir(cache):
        env = _env(cache)
        result = get_local_folder_list()
        assert result == os.path.join(cache, "local_folders_list.txt") and env.metric(result, {}) == 1.0


def test_postconfig_writes_where_the_cache_getter_reads(tmp_path):
    env = _env(str(tmp_path))
    assert env.setup_controller.cache_dir == env.cache_dir == str(tmp_path / "t")


@pytest.fixture
def no_playwright(monkeypatch):
    for name in ("playwright", "playwright.sync_api"):
        monkeypatch.setitem(sys.modules, name, None)  # undone by deleting the key, whatever the test put there


async def test_a_grader_that_reaches_for_playwright_is_a_verdict_error_not_a_zero(
    tmp_path, desktop_box, no_playwright
):
    pv.refuse_playwright()
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright

    def evaluate():
        try:
            sync_playwright()
        except PlaywrightTimeout:
            return 0.5
        except Exception:  # noqa: BLE001
            return 0.0  # what desktop_env's Chrome getters do with a failed connect
        return 1.0

    record = _scalecua(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        verdict = await _osworld_verifier(evaluate).verify(record, session)
    assert "tried Playwright (playwright.sync_api.sync_playwright)" in verdict.error


def test_the_scalecua_verifier_loads_its_judge_against_the_playwright_stand_in(monkeypatch, no_playwright):
    seen = []

    class Judge:
        def __init__(self, scalecua_dir, judges_dir):
            from playwright.sync_api import sync_playwright  # desktop_env's module-level import

            seen.append((sys.modules["playwright"], sync_playwright, judges_dir))

    monkeypatch.setattr(desktop_osworld, "OSWorldJudge", Judge)
    verifier = pv.Verifier(scalecua_dir="/scale-cua", scalecua_data="/data")
    ((package, sync_playwright, judges_dir),) = seen
    assert isinstance(verifier.judge, Judge) and judges_dir == Path("/data/osworld/judge_functions/rl_tasks")
    assert package is pv._STAND_IN
    with pytest.raises(pv.PlaywrightRefused):
        sync_playwright()


def test_code_that_inspects_its_caller_still_runs_once_playwright_is_refused(no_playwright):
    pv.refuse_playwright()
    namespace = {}
    exec(compile("import sys; frame = sys._getframe()", "<no module>", "exec"), namespace)

    assert inspect.getframeinfo(namespace["frame"]).filename == "<no module>"
    assert inspect.getmodule(namespace["frame"]) is None
    assert inspect.getmodule(pv._refuse) is pv
    for name in ("playwright", "playwright.sync_api"):
        assert sys.modules[name].__spec__ is None and sys.modules[name].__file__ is None
    assert not hasattr(sys.modules["playwright.sync_api"], "_impl")
    with pytest.raises(pv.PlaywrightRefused):
        sys.modules["playwright.sync_api"].sync_playwright()


def test_the_desktop_reset_and_verify_path_imports_no_playwright():
    modules = [Path(m.__file__) for m in (pv, desktop)] + [desktop.REPLAY]
    for path in modules:
        imported = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        assert not {n for n in imported if n.partition(".")[0] == "playwright"}, path
    code = (
        "import sys; import examples.experimental.pillar1.verify;"
        "sys.exit(any(m.partition('.')[0] == 'playwright' for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(pv.__file__).parents[3]).returncode == 0


class DevTools(http.server.BaseHTTPRequestHandler):
    """Chrome's DevTools HTTP endpoint over a list of page targets."""

    pages: list

    def _answer(self, body):
        data = json.dumps(body).encode() if not isinstance(body, bytes) else body
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/json/list":
            return self._answer(self.pages)
        target = self.path.removeprefix("/json/close/")
        self.pages[:] = [p for p in self.pages if p["id"] != target]
        self._answer(b"Target is closing")

    def do_PUT(self):
        url = self.path.partition("?")[2]
        from urllib.parse import unquote

        page = {"id": f"t{len(self.pages) + 1}", "type": "page", "url": unquote(url)}
        self.pages.append(page)
        self._answer(page)

    def log_message(self, *args):
        pass


def _guest_replay(tmp_path, monkeypatch, server):
    """The guest's replay.py beside cua_synth's, imported with Playwright blocked and DevTools at `server`."""
    shutil.copy(CUA_REPLAY, tmp_path / "cua_replay.py")
    shutil.copy(desktop.REPLAY, tmp_path / "replay.py")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("playwright", "playwright.sync_api"):
        monkeypatch.setitem(sys.modules, name, None)
    for name in ("cua_replay", "replay"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import cua_replay
    import replay

    monkeypatch.setattr(cua_replay, "CHROMIUM", f"http://127.0.0.1:{server.server_port}")
    return replay


def test_the_reset_opens_chrome_tabs_over_devtools_without_playwright(tmp_path, monkeypatch):
    DevTools.pages = [{"id": "blank", "type": "page", "url": "about:blank"}, {"id": "w", "type": "service_worker"}]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), DevTools)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    replay = _guest_replay(tmp_path, monkeypatch, server)
    cua_replay = sys.modules["cua_replay"]
    urls = ["https://www.example.com/a?b=c d", "https://www.wikipedia.org/"]
    steps = [{"type": "chrome_open_tabs", "parameters": {"urls_to_open": urls}}]
    (tmp_path / "reset.json").write_text(json.dumps({"config": steps}))
    monkeypatch.setattr(sys, "argv", ["replay.py", str(tmp_path / "reset.json"), str(tmp_path), "server"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert cua_replay.main() == 0
    server.shutdown()
    assert replay.chrome_open_tabs is cua_replay.chrome_open_tabs
    assert [p["url"] for p in DevTools.pages if p["type"] == "page"] == urls
    assert json.loads(out.getvalue().splitlines()[0])["ok"]


@pytest.mark.parametrize("lands", ["missing", "blank"])
def test_the_reset_fails_when_a_tab_never_opens_its_page(tmp_path, monkeypatch, lands):
    class Stuck(DevTools):
        def do_PUT(self):
            page = {"id": "new", "type": "page", "url": "about:blank"}
            if lands == "blank":
                self.pages.append(page)
            self._answer(page)

    Stuck.pages = [{"id": "blank", "type": "page", "url": "about:blank"}]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stuck)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    replay = _guest_replay(tmp_path, monkeypatch, server)
    monkeypatch.setattr(replay, "LOAD_S", 0.3)
    result = replay.chrome_open_tabs({"urls_to_open": ["https://www.wikipedia.org/"]})
    server.shutdown()
    assert not result["ok"] and "never opened" in result["error"]


class GuestServer(http.server.BaseHTTPRequestHandler):
    """The template's guest server on :5000, recording what reaches it."""

    posted: list = []

    def do_POST(self):
        self.posted.append(self.path)
        body = b"File opened and window activated successfully"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _guest_tools(tmp_path, monkeypatch, windows):
    """`gio` and `wmctrl` stand-ins on PATH: gio logs its call to its own file, wmctrl logs every call and lists
    `windows`."""
    bin_dir, gio_log, calls = tmp_path / "bin", tmp_path / "gio.log", tmp_path / "calls"
    bin_dir.mkdir()
    listing = "".join(f"0x0{i}  0 user-virtual-machine {title}\n" for i, title in enumerate(windows))
    (bin_dir / "gio").write_text(f'#!/bin/sh\necho "gio $*" >> {gio_log}\n')
    (bin_dir / "wmctrl").write_text(
        f'#!/bin/sh\necho "wmctrl $*" >> {calls}\nif [ "$1" = -l ]; then printf %s {shlex.quote(listing)}; fi\n'
    )
    for tool in ("gio", "wmctrl"):
        (bin_dir / tool).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return gio_log, calls


class _Clock:
    """The replayer's `time`: `sleep` advances `monotonic` instead of waiting."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.mark.parametrize(
    ("name", "windows", "ok"),
    [
        ("notes.txt", ["notes.txt (~/Documents) - gedit"], True),
        ("notes.txt", ["user-virtual-machine notes2.txt - gedit", "Terminal"], False),
        ("notes.txt", ["notnotes.txt (~/Documents) - gedit", "notes.txt.bak - gedit", "my-notes - gedit"], False),
        ("report.docx", ["report.docx - LibreOffice Writer"], True),
        ("budget.xlsx", ["budget.xlsx - LibreOffice Calc"], True),
        ("draft.odt", ["draft.odt - LibreOffice Writer"], True),
        (
            "red.png",
            ["[red] (imported)-1.0 (RGB color 8-bit gamma integer, GIMP built-in sRGB, 1 layer) 1x1 – GIMP"],
            True,
        ),
    ],
)
def test_a_v2_reset_opens_a_file_with_gio_and_its_own_bounded_window_wait(tmp_path, monkeypatch, name, windows, ok):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), GuestServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    GuestServer.posted = []
    replay = _guest_replay(tmp_path, monkeypatch, server)
    cua_replay = sys.modules["cua_replay"]
    monkeypatch.setattr(cua_replay, "SERVER", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(cua_replay, "LOG", str(tmp_path / "launched.log"))
    monkeypatch.setattr(replay, "OPEN_S", 2.0)
    monkeypatch.setattr(replay, "time", _Clock())
    started = []

    def spawn(*args, **kwargs):
        started.append(subprocess.Popen(*args, **kwargs))
        return started[-1]

    # gio runs detached, so its log line can land after wmctrl's raise unless the test waits for it.
    monkeypatch.setattr(replay, "subprocess", SimpleNamespace(run=subprocess.run, Popen=spawn))
    gio_log, calls = _guest_tools(tmp_path, monkeypatch, windows)
    notes = tmp_path / name
    notes.write_text("eggs\n")
    steps = [{"type": "open", "parameters": {"path": str(notes)}}]
    (tmp_path / "reset.json").write_text(json.dumps({"config": steps, "open": "gio"}))
    monkeypatch.setattr(sys, "argv", ["replay.py", str(tmp_path / "reset.json"), str(tmp_path), "server"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert replay.main() == (0 if ok else 1)
    server.shutdown()
    assert GuestServer.posted == []
    assert json.loads(out.getvalue().splitlines()[0])["ok"] is ok
    assert [p.wait() for p in started] == [0]
    assert gio_log.read_text().splitlines() == [f"gio open {notes}"]
    raised = ["wmctrl -i -a 0x00"] if ok else []
    assert calls.read_text().splitlines() == ["wmctrl -l"] * (1 if ok else 3) + raised


def test_an_upstream_reset_still_opens_through_the_guest_server(tmp_path, monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), GuestServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    GuestServer.posted = []
    replay = _guest_replay(tmp_path, monkeypatch, server)
    monkeypatch.setattr(sys.modules["cua_replay"], "SERVER", f"http://127.0.0.1:{server.server_port}")
    (tmp_path / "a.docx").write_bytes(b"x")
    steps = [{"type": "open", "parameters": {"path": str(tmp_path / "a.docx")}}]
    (tmp_path / "reset.json").write_text(json.dumps({"config": steps}))
    monkeypatch.setattr(sys, "argv", ["replay.py", str(tmp_path / "reset.json"), str(tmp_path), "server"])
    with contextlib.redirect_stdout(io.StringIO()):
        assert replay.main() == 0
    server.shutdown()
    assert GuestServer.posted == ["/setup/open_file"]


async def test_an_upstream_desktop_row_captures_no_evidence_unless_asked(tmp_path, desktop_box):
    async with desktop.open_desktop_session(pr.materialize(_hybrid(tmp_path))) as session:
        await pv.Verifier().verify(session.task.record, session)
    assert not any("capture.py" in c for c in desktop_box.ran)
    assert "/tmp/cua_synth/capture.py" not in desktop_box.written
    assert "open" not in json.loads(desktop_box.written["/tmp/cua_synth/reset.json"])


async def test_a_generated_file_metric_over_a_value_getter_is_refused(tmp_path, desktop_box):
    record = _scalecua(tmp_path)
    reads_host_file = {**_OK, "func": "check_csv"}
    record = record.model_copy(update={"verify": {**record.verify, "source": json.dumps(reads_host_file)}})
    task = dataclasses.replace(pr.materialize(record), trusted=False)
    async with desktop.open_desktop_session(task) as session:
        verdict = await _osworld_verifier(lambda: 1.0).verify(record, session)
    assert "pairing:check_csv" in verdict.error and verdict.score == 0.0


# webharbor-upstream


async def test_webharbor_wrong_state_is_zero(tmp_path, sandbox, webharbor):
    record = _webharbor_upstream(tmp_path / "tasks")
    sandbox.logs |= {"reward.json": '{"reward": 0}', "verifier_stdout.txt": '{"pass": false}'}
    async with x11.open_session(webharbor) as session:
        verdict = await pv.Verifier().verify(record, session, None)
    assert (verdict.score, verdict.success, verdict.error) == (0.0, False, None)


class LosesTheReward(FakeSandbox):
    async def _run(self, command, *, user, timeout, envs):
        if command == "cat /logs/verifier/reward.json":
            raise ConnectionResetError("stream closed")
        return await super()._run(command, user=user, timeout=timeout, envs=envs)


async def test_webharbor_lost_read_is_infra(tmp_path, sandbox, webharbor):
    record = _webharbor_upstream(tmp_path / "tasks")
    async with x11.open_session(webharbor) as session:
        session.sandbox = LosesTheReward(PASS)
        with pytest.raises(InfraAbort, match="stream closed"):
            await pv.Verifier().verify(record, session, "x")


def _page_client(handler):
    client = PAGE_CLIENT("http://page")
    client._http = httpx.AsyncClient(base_url="http://page", transport=httpx.MockTransport(handler))
    return client


def _refusing(request):
    return httpx.Response(409, json={"error": {"kind": "not_ready", "message": "no episode open"}})


async def test_webharbor_finish_refused_over_http_is_infra(tmp_path, sandbox, webharbor):
    record = _webharbor_upstream(tmp_path / "tasks")
    async with x11.open_session(webharbor) as session:
        session.client = _page_client(_refusing)
        with pytest.raises(InfraAbort, match="no episode open"):
            await pv.Verifier().verify(record, session, "x")


# mobilegym-judge


async def test_mobilegym_wrong_state_is_zero_and_partial_credit_passes_through(sandbox, monkeypatch):
    record = _mobilegym()
    async with x11.open_session(MOBILE) as session:
        assert (await pv.Verifier().verify(record, session, "")).score == 0.4

        async def wrong(task):
            return {"reward": 0.0, "is_correct": False}

        monkeypatch.setattr(session.client, "task_reward", wrong)
        verdict = await pv.Verifier().verify(record, session, None)
    assert (verdict.score, verdict.success, verdict.error) == (0.0, False, None)


def _lost(request):
    raise httpx.ReadError("connection reset by peer", request=request)


def _cut_off(request):
    return httpx.Response(200, headers={"content-type": "application/json"}, content=b'{"reward": 0.0, "is_co')


@pytest.mark.parametrize(
    "handler,match", [(_lost, "reset by peer"), (_refusing, "no episode open"), (_cut_off, "JSON")]
)
async def test_mobilegym_reward_read_lost_or_refused_over_http_is_infra(sandbox, handler, match):
    async with x11.open_session(MOBILE) as session:
        session.client = _page_client(handler)
        with pytest.raises(InfraAbort, match=match):
            await pv.Verifier().verify(_mobilegym(), session, None)


# load and dispatch refusals


def test_load_leaves_out_unjudgeable_records_by_name_with_their_reasons(tmp_path):
    wh = _webharbor_upstream(tmp_path / "tasks")
    drugs = [wh.model_copy(update={"id": f"webharbor:drugs-com--{n}", "split": "held_out"}) for n in (0, 4)]
    infeasible = _record(id="scalecua:inf", verify={"lang": "osworld-evaluator", "source": '{"func": "infeasible"}'})
    path = _jsonl(tmp_path / "c.jsonl", [wh, *drugs, infeasible, _hybrid(tmp_path / "h")])
    verifier = pv.Verifier(judge=object())
    assert [r.id for r in verifier.load([path])] == [wh.id, "hybridcua:b1"]
    assert verifier.excluded == {
        "webharbor:drugs-com--0": pv._SHOTS_DIR,
        "webharbor:drugs-com--4": pv._RECORDER,
        "scalecua:inf": pv.INFEASIBLE,
    }
    assert sum(i.startswith("webharbor:drugs-com--") for i in pv.UNJUDGEABLE) == 21 and len(pv.UNJUDGEABLE) == 57


def _with_file(record, rel, text):
    files = {**record.reset["files"], rel: base64.b64encode(text.encode()).decode()}
    return record.model_copy(update={"reset": {**record.reset, "files": files}})


def _in_reset_file(record, source):
    return _with_file(record, "initial_setup.py", f"import os\n{source}\n"), "reset.files[initial_setup.py]"


def _in_grader(record, source):
    return (
        record.model_copy(update={"verify": {**record.verify, "source": f"{source}\nprint('REWARD: 1.0')"}}),
        "verify.source",
    )


def _in_reset_step(record, source):
    step = {"type": "execute", "parameters": {"command": ["python3", "-c", source]}}
    return record.model_copy(update={"reset": {**record.reset, "config": [step]}}), "reset.config"


def _in_reset_shell(record, source):
    step = {"type": "execute", "parameters": {"command": shlex.join(["python3", "-c", source]), "shell": True}}
    return record.model_copy(update={"reset": {**record.reset, "config": [step]}}), "reset.config"


def _in_reset_attached_flag(record, source):
    step = {"type": "execute", "parameters": {"command": ["python3", f"-c{source}"]}}
    return record.model_copy(update={"reset": {**record.reset, "config": [step]}}), "reset.config"


def _in_reset_login_shell(record, source):
    command = f"bash -lc {shlex.quote(shlex.join(['python3', '-c', source]))}"
    step = {"type": "execute", "parameters": {"command": command, "shell": True}}
    return record.model_copy(update={"reset": {**record.reset, "config": [step]}}), "reset.config"


@pytest.mark.parametrize(
    "place",
    [_in_reset_file, _in_grader, _in_reset_step, _in_reset_shell, _in_reset_attached_flag, _in_reset_login_shell],
)
@pytest.mark.parametrize(
    "source",
    [
        "from playwright.sync_api import sync_playwright",
        "import os, playwright.sync_api",
        "if True: import playwright",
        "__import__('playwright')",
        "import importlib\nimportlib.import_module('playwright.async_api')",
        "from importlib import import_module as load\nload('playwright.sync_api')",
        "from importlib import import_module\nimport_module(name='playwright.sync_api')",
        "from importlib import import_module\nimport_module('.sync_api', package='playwright')",
        "import subprocess\nsubprocess.run(['python3', '-c', 'import playwright'], check=True)",
        "import subprocess\nsubprocess.run(\"python3 -c'import playwright'\", shell=True)",
        "import os\nos.execvp('python3', ['python3', '-m', 'playwright', '--version'])",
        'import os\nos.system(\'bash -lc "python3 -c \\\\"import playwright\\\\""\')',
    ],
)
def test_an_unnamed_record_whose_reset_or_grader_imports_playwright_fails_at_load(tmp_path, place, source):
    compile(source, "<case>", "exec")
    bad, where = place(_hybrid(tmp_path), source)
    with pytest.raises(pr.RecordError, match=re.escape(where) + " imports Playwright"):
        pv.Verifier(judge=object()).load([_jsonl(tmp_path / "p.jsonl", [bad])])


def test_a_named_playwright_record_is_excluded_with_its_reason(tmp_path):
    bad, _ = _in_reset_file(_hybrid(tmp_path), "import playwright")
    named = bad.model_copy(update={"id": "hybridcua:73488edc-895e-4d5d-8e0c-7c84f3958773"})
    verifier = pv.Verifier(judge=object())
    assert verifier.load([_jsonl(tmp_path / "n.jsonl", [named])]) == []
    assert verifier.excluded == {named.id: pv._RESET_PLAYWRIGHT}


@pytest.mark.parametrize("place", [_in_reset_file, _in_grader, _in_reset_step])
def test_a_script_that_only_discusses_playwright_loads(tmp_path, place):
    prose = (
        '"""Read tabs over CDP, not Playwright\'s context.pages:\n\n'
        '    from playwright.sync_api import sync_playwright\n    import playwright\n"""\n'
        "# import playwright\nNOTE = 'playwright is not installed'\n"
        "print('Example: python3 -m playwright --version', ['python3', '-c', 'import playwright'])"
    )
    record, _ = place(_hybrid(tmp_path), prose)
    assert pv.Verifier(judge=object()).load([_jsonl(tmp_path / "c.jsonl", [record])]) == [record]


async def test_verify_refuses_an_unjudgeable_record_or_the_wrong_session(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        with pytest.raises(pr.RecordError, match="no harness can judge"):
            await pv.Verifier().verify(record.model_copy(update={"id": "webharbor:drugs-com--1"}), session)
        with pytest.raises(pr.RecordError, match="judged on a DesktopSession"):
            await pv.Verifier().verify(_mobilegym(), session)
        with pytest.raises(pr.RecordError, match="session of hybridcua:b1"):
            await pv.Verifier().verify(record.model_copy(update={"id": "hybridcua:other"}), session)


def test_an_unknown_lang_or_a_missing_judge_fails_at_load(tmp_path):
    unknown = _record(verify={"lang": "llm-judge", "source": "{}"})
    with pytest.raises(pr.RecordError, match="llm-judge"):
        pv.Verifier(judge=object()).load([_jsonl(tmp_path / "u.jsonl", [unknown])])
    with pytest.raises(pr.RecordError, match="needs Verifier"):
        pv.Verifier().load([_jsonl(tmp_path / "o.jsonl", [_record()])])
    with pytest.raises(pr.RecordError, match="not JSON"):
        pv.Verifier(judge=object()).load(
            [_jsonl(tmp_path / "j.jsonl", [_record(verify={"lang": "osworld-evaluator", "source": "{"})])]
        )
