import os
import signal
import sys
import threading
import types
import uuid

import pytest

from miles.rollout.agentic import sandbox_run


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


def test_the_launcher_command_quotes_the_run_id_and_never_fails_the_launcher():
    assert sandbox_run.kill_run_command("run 7") == (
        "python3 -m miles.rollout.agentic.sandbox_run --kill-run 'run 7' || true"
    )
    assert sandbox_run.kill_run_command("r", api_key_file="/keys/e 2b").startswith(
        "E2B_API_KEY_FILE='/keys/e 2b' python3"
    )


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


def test_a_launcher_sweeps_after_a_ray_job_but_not_after_a_kubernetes_detach():
    commands = []
    backend = types.SimpleNamespace(exec_command_cpu=commands.append)

    def config(cluster_backend):
        return types.SimpleNamespace(cluster_backend=types.SimpleNamespace(value=cluster_backend), run_uuid="u1")

    assert sandbox_run.sweep_after_job(backend, config("kubernetes"), api_key_file=None) is None
    sandbox_run.sweep_after_job(backend, config("ray"), api_key_file=None)()
    [command] = commands
    assert command.endswith("python3 -m miles.rollout.agentic.sandbox_run --kill-run u1 || true")
