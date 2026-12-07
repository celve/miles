import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
import uuid
from pathlib import Path

import pytest

from miles.rollout.agentic import sandbox_run

_REPO = Path(__file__).resolve().parents[4]


class _FakeE2B:
    """A sandbox service holding ``sandboxes`` (id -> metadata), behind the sync e2b SDK's list and kill."""

    def __init__(self, sandboxes: dict[str, dict[str, str]], fail_kill: set[str] = frozenset()):
        self.sandboxes = dict(sandboxes)
        self.fail_kill = fail_kill
        self.queries = []
        fake = self

        class SandboxQuery:
            def __init__(self, metadata):
                self.metadata = metadata

        class Paginator:
            def __init__(self, pages):
                self.pages = pages

            @property
            def has_next(self):
                return bool(self.pages)

            def next_items(self):
                return self.pages.pop(0)

        class Sandbox:
            @staticmethod
            def list(query, **opts):
                fake.queries.append(query.metadata)
                hits = [
                    types.SimpleNamespace(sandbox_id=sandbox_id)
                    for sandbox_id, metadata in fake.sandboxes.items()
                    if query.metadata.items() <= metadata.items()
                ]
                return Paginator([hits[:1], hits[1:]] if hits else [])

            @staticmethod
            def kill(sandbox_id, **opts):
                if sandbox_id in fake.fail_kill:
                    raise RuntimeError("503 from the service")
                return fake.sandboxes.pop(sandbox_id, None) is not None

        self.module = types.ModuleType("e2b")
        self.module.Sandbox, self.module.SandboxQuery = Sandbox, SandboxQuery


@pytest.fixture
def service(monkeypatch):
    def install(sandboxes, **kwargs):
        fake = _FakeE2B(sandboxes, **kwargs)
        monkeypatch.setitem(sys.modules, "e2b", fake.module)
        monkeypatch.setenv("E2B_API_KEY", "e2b_" + "0" * 40)
        return fake

    return install


def _harbor_label(run_id):
    return {sandbox_run.HARBOR_JOB_LABEL: str(sandbox_run.harbor_job_id(run_id))}


def test_kill_run_kills_both_backends_sandboxes_of_the_run_only(service):
    fake = service(
        {
            "page-1": {"miles-run": "run-7", "browser-page-owner": "me"},
            "page-2": {"miles-run": "run-7"},
            "trial-1": {**_harbor_label("run-7"), "harbor.trial_name": "t1"},
            "other-run": {"miles-run": "run-8"},
            "other-harbor": _harbor_label("run-8"),
            "unlabelled": {},
        }
    )

    assert sandbox_run.kill_run("run-7") == ["page-1", "page-2", "trial-1"]
    assert sorted(fake.sandboxes) == ["other-harbor", "other-run", "unlabelled"]


def test_a_dry_run_kills_nothing(service):
    fake = service({"page-1": {"miles-run": "run-7"}})

    assert sandbox_run.kill_run("run-7", dry_run=True) == ["page-1"]
    assert list(fake.sandboxes) == ["page-1"]


def test_a_failed_kill_is_raised_after_the_others_are_killed(service):
    fake = service({"a": {"miles-run": "r"}, "b": {"miles-run": "r"}}, fail_kill={"a"})

    with pytest.raises(RuntimeError, match="1 of run r's 2 sandboxes were not killed: .*a: "):
        sandbox_run.kill_run("r")
    assert list(fake.sandboxes) == ["a"]


def test_the_harbor_job_id_is_a_stable_uuid_per_run():
    assert sandbox_run.harbor_job_id("run-7") == sandbox_run.harbor_job_id("run-7")
    assert sandbox_run.harbor_job_id("run-7") != sandbox_run.harbor_job_id("run-8")
    assert isinstance(sandbox_run.harbor_job_id("run-7"), uuid.UUID)


def test_run_labels_follow_the_env(monkeypatch):
    monkeypatch.delenv(sandbox_run.RUN_ID_ENV_VAR, raising=False)
    assert sandbox_run.run_labels() == {}
    monkeypatch.setenv(sandbox_run.RUN_ID_ENV_VAR, "run-7")
    assert sandbox_run.run_labels() == {"miles-run": "run-7"}


def test_the_cli_kills_the_run_and_reports_it(service, capsys):
    service({"a": {"miles-run": "run 7"}})

    sandbox_run.main(["--kill-run", "run 7"])

    assert capsys.readouterr().out.strip() == "killed 1 sandbox(es): a"


def test_the_cli_exits_nonzero_when_a_kill_fails(service, capsys):
    service({"a": {"miles-run": "r"}}, fail_kill={"a"})

    with pytest.raises(SystemExit) as exit_info:
        sandbox_run.main(["--kill-run", "r"])

    assert exit_info.value.code == 1 and "were not killed" in capsys.readouterr().err


def test_the_cli_waits_for_a_process_named_without_its_start_time(service, monkeypatch):
    fake = service({"a": {"miles-run": "r"}})
    monkeypatch.setattr(sandbox_run, "_PARENT_POLL_S", 0.05)
    driver = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    cli = threading.Thread(
        target=sandbox_run.main, args=(["--kill-run", "r", "--after-exit-of", str(driver.pid), "--delay", "0"],)
    )
    cli.start()

    time.sleep(0.5)
    assert "a" in fake.sandboxes, "swept while the process still ran"
    driver.kill()
    driver.wait()
    cli.join(timeout=10)

    assert fake.sandboxes == {}


def test_sigterm_ends_the_block_and_the_run_is_swept(service):
    fake = service({"a": {"miles-run": "r"}})
    previous = signal.getsignal(signal.SIGTERM)

    with pytest.raises(SystemExit) as exit_info:
        with sandbox_run.sweep_on_exit("r"):
            os.kill(os.getpid(), signal.SIGTERM)

    assert exit_info.value.code == 128 + signal.SIGTERM
    assert fake.sandboxes == {} and signal.getsignal(signal.SIGTERM) is previous


def test_a_sweep_that_fails_does_not_replace_the_blocks_outcome(service, caplog):
    service({"a": {"miles-run": "r"}}, fail_kill={"a"})

    with pytest.raises(ValueError, match="the episode failed"):
        with sandbox_run.sweep_on_exit("r"):
            raise ValueError("the episode failed")

    assert "sweeping run r's sandboxes failed" in caplog.text


def test_off_the_main_thread_the_block_still_sweeps(service):
    fake = service({"a": {"miles-run": "r"}})

    def block():
        with sandbox_run.sweep_on_exit("r"):
            pass

    thread = threading.Thread(target=block)
    thread.start()
    thread.join()

    assert fake.sandboxes == {}


_FAKE_E2B = """
import json, os
from pathlib import Path
from types import SimpleNamespace

STATE = Path(os.environ["FAKE_E2B_STATE"])
KILLED = STATE.with_suffix(".killed")


def _live():
    killed = set(KILLED.read_text().split()) if KILLED.exists() else set()
    return {i: m for i, m in json.loads(STATE.read_text()).items() if i not in killed}


class SandboxQuery:
    def __init__(self, metadata):
        self.metadata = metadata


class _Paginator:
    def __init__(self, items):
        self.items, self.has_next = items, True

    def next_items(self):
        self.has_next = False
        return self.items


class Sandbox:
    @staticmethod
    def list(query, **opts):
        live = _live()
        return _Paginator([SimpleNamespace(sandbox_id=i) for i, m in live.items() if query.metadata.items() <= m.items()])

    @staticmethod
    def kill(sandbox_id, **opts):
        with open(KILLED, "a") as f:
            f.write(sandbox_id + "\\n")
        return True
"""


def _driver(tmp_path, body: str) -> subprocess.Popen:
    """A process standing in for a run's driver, with the fake service on its path."""
    (tmp_path / "fake" / "e2b").mkdir(parents=True)
    (tmp_path / "fake" / "e2b" / "__init__.py").write_text(_FAKE_E2B)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(tmp_path / "fake"), str(_REPO), os.environ.get("PYTHONPATH", "")]),
        "FAKE_E2B_STATE": str(tmp_path / "state.json"),
        "E2B_API_KEY": "e2b_" + "0" * 40,
        "TMPDIR": str(tmp_path),
    }
    code = "import os, signal, sys, time\nfrom miles.rollout.agentic import sandbox_run\n" + body
    return subprocess.Popen([sys.executable, "-c", code], cwd=_REPO, env=env)


def _live(tmp_path) -> list[str]:
    killed = tmp_path / "state.killed"
    gone = set(killed.read_text().split()) if killed.exists() else set()
    return sorted(set(json.loads((tmp_path / "state.json").read_text())) - gone)


@pytest.mark.parametrize("ending", ["exit", "sigkill", "ray_job_stop"])
def test_the_exit_sweeper_kills_the_runs_sandboxes_once_the_driver_is_gone_however_it_went(tmp_path, ending):
    (tmp_path / "state.json").write_text(
        json.dumps({"mine": {"miles-run": "run-7"}, "trial": _harbor_label("run-7"), "theirs": {"miles-run": "run-8"}})
    )
    end = {"exit": "sys.exit(0)", "sigkill": "os.kill(os.getpid(), signal.SIGKILL)", "ray_job_stop": "time.sleep(60)"}
    driver = _driver(tmp_path, f"sandbox_run.start_exit_sweeper('run-7', delay_s=0)\ntime.sleep(2)\n{end[ending]}\n")

    time.sleep(1)
    assert _live(tmp_path) == ["mine", "theirs", "trial"], "swept while the driver still ran"
    if ending == "ray_job_stop":
        _stop_as_ray_does(driver.pid)
    driver.wait(timeout=30)
    deadline = time.monotonic() + 30
    while _live(tmp_path) != ["theirs"] and time.monotonic() < deadline:
        time.sleep(0.2)

    assert _live(tmp_path) == ["theirs"]
    assert "killed 2 sandbox(es)" in (tmp_path / "miles-sandbox-sweep-run-7.log").read_text()


def _stop_as_ray_does(pid: int) -> None:
    """``ray job stop``: SIGTERM, then SIGKILL, to the driver and every descendant (ray's JobSupervisor._kill_processes)."""
    import psutil

    time.sleep(1)  # the sweeper's launch has finished
    driver = psutil.Process(pid)
    processes = [driver, *driver.children(recursive=True)]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            try:
                process.send_signal(sig)
            except psutil.NoSuchProcess:
                pass


def test_a_driver_without_the_services_key_starts_no_sweeper(tmp_path, monkeypatch):
    for name in ("E2B_API_KEY", "E2B_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a sweeper started"))

    sandbox_run.start_exit_sweeper("run-7")


def test_a_driver_whose_start_time_cannot_be_read_starts_no_sweeper(monkeypatch, caplog):
    monkeypatch.setenv("E2B_API_KEY", "e2b_" + "0" * 40)

    def unreadable(pid):
        raise PermissionError("no access")

    monkeypatch.setattr(sandbox_run, "_start_time", unreadable)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a sweeper started"))

    sandbox_run.start_exit_sweeper("run-7")

    assert "no sweeper for run run-7" in caplog.text


def test_a_sweeper_that_cannot_start_never_fails_the_driver(monkeypatch, caplog):
    monkeypatch.setenv("E2B_API_KEY", "e2b_" + "0" * 40)

    def broken(*args, **kwargs):
        raise OSError("no such file")

    monkeypatch.setattr(subprocess, "run", broken)

    sandbox_run.start_exit_sweeper("run-7")

    assert "no sweeper for run run-7" in caplog.text
