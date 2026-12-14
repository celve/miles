"""The guest's desktop capture and settle step, run on this host with the desktop's tools stood in."""

import hashlib
import importlib.util
import itertools
import json
import sys
import types

import pytest
from examples.experimental.cua_synth.v2 import desktop_evidence


@pytest.fixture
def capture(tmp_path, monkeypatch):
    """capture.py imported fresh, its home directory ``tmp_path / "home"``."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    spec = importlib.util.spec_from_file_location("capture_under_test", desktop_evidence.CAPTURE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_documents_are_contents_text_base64_or_size_and_hash_and_hidden_files_are_left_out(capture, monkeypatch):
    home = capture.HOME
    for rel, data in {
        "Documents/notes.txt": b"milk\n",
        "Pictures/dot.png": b"\x89PNG\r\n\x1a\n\x00",
        "Videos/big.mp4": b"x" * 64,
        "Documents/.~lock.notes.txt#": b"lock",
        "Documents/.hidden/inner.txt": b"no",
        "requirement.txt": b"top level",
        ".bashrc": b"no",
        "server/main.py": b"no",
    }.items():
        path = f"{home}/{rel}"
        __import__("os").makedirs(path.rsplit("/", 1)[0], exist_ok=True)
        open(path, "wb").write(data)
    monkeypatch.setattr(capture, "MAX_FILE_BYTES", 32)
    assert capture.documents() == {
        f"{home}/Documents/notes.txt": "milk\n",
        f"{home}/Pictures/dot.png": {"base64": "iVBORw0KGgoA"},
        f"{home}/Videos/big.mp4": {"size": 64, "sha256": hashlib.sha256(b"x" * 64).hexdigest(), "omitted": "size"},
        f"{home}/requirement.txt": "top level",
    }


@pytest.mark.parametrize(
    ("name", "pressed"),
    [
        ("Don’t Save", True),
        ("Don't Save", True),
        ("Close without Saving", True),
        ("Discard Changes", True),
        ("Save", False),
        ("Save As…", False),
        ("Cancel", False),
    ],
)
def test_only_a_dont_save_button_is_ever_pressed(capture, monkeypatch, name, pressed):
    class Node:
        def __init__(self, role, name="", children=()):
            self.role, self.name, self.children, self.done = role, name, list(children), 0

        childCount = property(lambda self: len(self.children))

        def getChildAtIndex(self, i):
            return self.children[i]

        def getRoleName(self):
            return self.role

        def queryAction(self):
            return types.SimpleNamespace(doAction=lambda i: setattr(self, "done", self.done + 1))

    button = Node("push button", name)
    inside_a_frame = Node("push button", name)
    app = Node(
        "application",
        "soffice",
        [Node("alert", "", [Node("panel", "", [button])]), Node("frame", "", [inside_a_frame])],
    )
    registry = types.SimpleNamespace(getDesktop=lambda i: Node("desktop", "", [app]))
    monkeypatch.setitem(sys.modules, "pyatspi", types.SimpleNamespace(Registry=registry))
    assert capture.answer() == ([f"soffice: {name}"] if pressed else [])
    assert (button.done, inside_a_frame.done) == (int(pressed), 0)


def test_gimps_quit_dialog_is_discarded_with_ctrl_d_only_once_it_is_the_active_window(capture, monkeypatch):
    ran = []

    def run(argv, timeout=30.0):
        ran.append(argv)
        return "41943041\n" if argv[1] == "getactivewindow" else ""

    monkeypatch.setattr(capture, "_run", run)
    monkeypatch.setattr(capture.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=""))
    monkeypatch.setattr(capture, "_command", lambda pid: {7: "gimp-2.10", 8: "gedit"}[pid])
    monkeypatch.setattr(
        capture, "app_windows", lambda: [("0x02800001", 7, "Quit GIMP"), ("0x02800002", 8, "Close notes")]
    )
    assert capture.answer_prompts() == ["gimp: ctrl+d on Quit GIMP"]
    assert ["xdotool", "key", "--clearmodifiers", "ctrl+d"] in ran
    monkeypatch.setattr(capture, "_run", lambda argv, timeout=30.0: "1\n" if argv[1] == "getactivewindow" else "")
    assert capture.answer_prompts() == []


class Desktop:
    """Windows that close when asked, unless one holds a save prompt the answer must clear first."""

    def __init__(self, windows, prompt=None, stuck=()):
        self.windows, self.prompt, self.stuck, self.closed, self.signals = dict(windows), prompt, set(stuck), [], []
        self.pids = {pid for pid, _ in self.windows.values()}

    def run(self, argv, timeout=30.0):
        if argv[:2] == ["wmctrl", "-lp"]:
            return "".join(f"{w} 0 {pid} host {title}\n" for w, (pid, title) in self.windows.items())
        if argv[:3] == ["wmctrl", "-i", "-c"]:
            self.closed.append(argv[3])
            pid, _ = self.windows.get(argv[3], (None, None))
            if pid is not None and pid != self.prompt and pid not in self.stuck:
                del self.windows[argv[3]]
                self.pids.discard(pid)
        return ""

    def answer(self):
        if self.prompt is None:
            return []
        self.prompt = None
        return ["gedit: Close without Saving"]

    def kill(self, pid, sig):
        self.signals.append((pid, sig))
        self.pids.discard(pid)
        self.windows = {w: v for w, v in self.windows.items() if v[0] != pid}


@pytest.fixture
def desktop(capture, monkeypatch):
    def make(**kwargs):
        d = Desktop(**kwargs)
        monkeypatch.setattr(capture, "_run", d.run)
        monkeypatch.setattr(capture, "answer_prompts", d.answer)
        monkeypatch.setattr(capture, "alive", lambda pid: pid in d.pids)
        monkeypatch.setattr(capture.os, "kill", d.kill)
        monkeypatch.setattr(capture.time, "sleep", lambda s: None)
        return d

    return make


def test_the_close_answers_a_save_prompt_without_saving_and_closes_every_app_window(capture, desktop):
    d = desktop(windows={"0x1": (10, "*notes.txt - gedit"), "0x2": (11, "report.odt - LibreOffice Writer")}, prompt=10)
    report = capture.close_apps(close_s=5.0)
    assert report["answered"] == ["gedit: Close without Saving"] and not d.windows
    assert report["terminated"] == report["killed"] == [] and d.signals == []
    assert report["windows"] == ["*notes.txt - gedit", "report.odt - LibreOffice Writer"]


def test_an_app_that_never_closes_is_terminated_after_the_bound(capture, desktop, monkeypatch):
    clock = itertools.count(0.0, 1.0)
    monkeypatch.setattr(capture.time, "monotonic", lambda: next(clock))
    d = desktop(windows={"0x1": (12, "vlc")}, stuck={12})
    report = capture.close_apps(close_s=3.0)
    assert d.signals == [(12, capture.signal.SIGTERM)] and len(report["terminated"]) == 1 and not d.windows


def test_settling_waits_for_the_config_files_to_hold_still(capture):
    now = [0.0]
    marks = iter([{"a": 1}, {"a": 2}, {"a": 3}] + [{"a": 3}] * 100)

    def sleep(s):
        now[0] += s

    stable, waited = capture.hold_still(
        settle_s=10.0, still_s=1.0, clock=lambda: now[0], sleep=sleep, marks=lambda: next(marks)
    )
    assert stable and waited == pytest.approx(1.5, abs=0.01)


def test_settling_gives_up_at_its_bound_when_a_config_file_keeps_changing(capture):
    now, counter = [0.0], itertools.count()

    def sleep(s):
        now[0] += s

    stable, waited = capture.hold_still(
        settle_s=3.0, still_s=1.0, clock=lambda: now[0], sleep=sleep, marks=lambda: {"a": next(counter)}
    )
    assert not stable and waited == pytest.approx(3.0, abs=0.01)


def test_the_settle_step_reads_documents_before_any_app_closes_and_settings_after_they_hold_still(
    capture, monkeypatch, tmp_path
):
    order = []
    monkeypatch.setattr(capture, "documents", lambda: order.append("documents") or {"f": "saved"})
    monkeypatch.setattr(capture, "close_apps", lambda: order.append("close") or {"windows": []})
    monkeypatch.setattr(capture, "hold_still", lambda: order.append("still") or (True, 2.0))
    monkeypatch.setattr(capture, "configs", lambda: order.append("configs") or {})
    monkeypatch.setattr(capture, "gsettings", lambda: order.append("gsettings") or "")
    out = tmp_path / "evidence" / "end.capture.json"
    monkeypatch.setattr(sys, "argv", ["capture.py", "settle", str(out)])
    assert capture.main() == 0
    assert order == ["documents", "close", "still", "configs", "gsettings"]
    found = json.loads(out.read_text())
    assert found["files"] == {"f": "saved"} and found["settle"]["stable"] is True
    order.clear()
    monkeypatch.setattr(sys, "argv", ["capture.py", "start", str(out)])
    assert capture.main() == 0 and order == ["documents", "configs", "gsettings"]
    assert "settle" not in json.loads(out.read_text())


def test_a_zombie_is_not_alive(capture, monkeypatch, tmp_path):
    stat = {1: "1 (gedit) Z 0", 2: "2 (soffice.bin) S 0"}
    real_open = open

    def fake_open(path, *a, **k):
        if path.startswith("/proc/"):
            pid = int(path.split("/")[2])
            if pid not in stat:
                raise FileNotFoundError(path)
            return __import__("io").StringIO(stat[pid])
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    assert [capture.alive(p) for p in (1, 2, 3)] == [False, True, False]
