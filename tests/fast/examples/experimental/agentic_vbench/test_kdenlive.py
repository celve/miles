"""AgenticVBench Pro's Kdenlive task: recipe translation, trial wiring, the desktop tool turn and the ungradeable rule."""

import asyncio
import base64
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")

import agent_function as af  # noqa: E402
import kdenlive_template as kt  # noqa: E402
import kdenlive_verifier as kv  # noqa: E402
from desktop_agent import DesktopToolError, KdenliveDesktopAgent  # noqa: E402


def _upstream(tmp_path: Path) -> Path:
    task = tmp_path / kt.TASK_REL_DIR
    for sub in ("environment/desktop", "steps/solve/tests", "steps/solve/workdir"):
        (task / sub).mkdir(parents=True)
    (task / "environment/Dockerfile").write_text(
        "# agent image\nFROM ubuntu:24.04\nARG KDENLIVE_URL=https://x/k\nRUN apt-get update \\\n    && apt-get install -y xvfb\n"
        "ENV PATH=/opt/kdenlive/bin:$PATH DISPLAY=:1\nCOPY desktop/server.py /opt/avb/\n"
        "RUN --mount=type=secret,id=hf_token,required=false python3 /opt/avb/fetch.py\nWORKDIR /workspace\n"
    )
    (task / "environment/desktop/server.py").write_text("print('hi')\n")
    (task / "steps/solve/tests/Dockerfile").write_text("FROM python:3.12-slim-bookworm\nCOPY . /tests/\n")
    (task / "steps/solve/tests/test.sh").write_text("#!/bin/bash\n")
    (task / "steps/solve/tests/test.sh").chmod(0o755)
    (task / "steps/solve/workdir/setup.sh").write_text("#!/bin/bash\n")
    return tmp_path


def test_recipe_translates_the_pinned_dockerfiles(tmp_path: Path):
    repo = _upstream(tmp_path)
    image, commands, workdir = kt.recipe(repo, "policy")
    assert (image, workdir) == ("mirror.gcr.io/library/ubuntu:24.04", "/workspace")
    assert commands[0].startswith("export KDENLIVE_URL=https://x/k; apt-get update")
    assert "> /opt/avb/server.py" in commands[1]
    assert commands[2].endswith("DISPLAY=:1; python3 /opt/avb/fetch.py") and "--mount" not in commands[2]
    assert any("chmod 755 /tests/test.sh" in c for c in kt.recipe(repo, "grader")[1])

    before = kt.template_name(repo, "policy")
    (repo / kt.TASK_REL_DIR / "environment/desktop/server.py").write_text("print('changed')\n")
    assert kt.template_name(repo, "policy") != before


def _settings(tmp_path: Path, grader: str) -> af.Settings:
    return af.Settings(
        cache_dir=tmp_path,
        template_id="policy",
        max_turns=9,
        max_images=5,
        vision_enabled=True,
        image_role="tool",
        verifier_timeout_sec=1800,
        grader_template_id=grader,
    )


def test_kdenlive_row_gets_the_desktop_agent_and_its_own_grader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / kt.TASK_ID).mkdir()
    for key, value in {"HARBOR_ENV_TYPE": "e2b", "HARBOR_TASKS_DIR": str(tmp_path), "AGENT_TIMEOUT": "3900"}.items():
        monkeypatch.setenv(key, value)
    row = {"instance_id": kt.TASK_ID}
    config = af.build_trial_config(row, "http://127.0.0.1:1/sessions/a/v1", {}, _settings(tmp_path, "grader"))
    assert config.agent.import_path == af.KDENLIVE_IMPORT_PATH
    assert config.agent.kwargs["time_limit_sec"] == 3900 < config.agent.override_timeout_sec
    assert config.verifier.kwargs["template_id"] == "grader"
    phases = (
        config.agent.override_setup_timeout_sec,
        config.agent.override_timeout_sec,
        config.verifier.override_timeout_sec,
    )
    assert config.timeout_multiplier == 1.0 and sum(phases) + 600 < 12600  # the trial cap the run sets
    assert config.environment.kwargs["prebuilt_template_id"] == "policy"
    for grader in ("", "policy"):
        with pytest.raises(ValueError, match="VBENCH_GRADER_TEMPLATE_ID"):
            af.build_trial_config(row, "http://127.0.0.1:1/v1", {}, _settings(tmp_path, grader))


class _Desktop:
    """A sandbox whose `computer` call prints text and, for a screenshot, leaves an image."""

    def __init__(self):
        self.calls = []
        self.shot = False

    async def exec(self, command, **kwargs):
        blob = command.split("computer_call.py ")[1].split(" ")[0]
        self.calls.append(json.loads(base64.b64decode(blob)))
        self.shot = self.calls[-1]["action"] == "screenshot"
        return SimpleNamespace(return_code=0, stdout=f"did {self.calls[-1]['action']}\n", stderr="")

    async def is_file(self, path, user=None):
        return self.shot

    async def download_file(self, remote, local):
        from PIL import Image

        Image.new("RGB", (1600, 1000)).save(local, "PNG")


def test_computer_calls_pass_arguments_through_and_return_png(tmp_path: Path):
    agent = KdenliveDesktopAgent(logs_dir=tmp_path, model_name="openai/model", max_images=1)
    state = {"tool_counts": {}, "images_sent": 0, "image_bytes": 0}
    desktop = _Desktop()

    async def call(args):
        return await agent._exec_tool("computer", args, desktop, state)

    text, url, done = asyncio.run(call('{"action": "screenshot"}'))
    assert (text, done) == ("did screenshot", False) and url.startswith("data:image/png;base64,")
    click = {"action": "left_click", "coordinate": "[10, 20]"}
    assert asyncio.run(call(json.dumps(click))) == ("did left_click", None, False)
    assert desktop.calls[1] == click
    text, url, _ = asyncio.run(call('{"action": "screenshot"}'))
    assert url is None and "image budget exhausted" in text
    assert len(state["image_sha256"]) == state["images_sent"] == 1
    assert state["computer_actions"] == {"screenshot": 2, "left_click": 1}


@pytest.mark.parametrize(
    "verdicts, reward, tries",
    [([False, True], 0.25, 2), ([True], 0.25, 1), ([False, False], None, 2), (["fault", "fault", True], 0.25, 3)],
)
def test_ungradeable_is_retried_once_and_never_becomes_a_zero(tmp_path: Path, monkeypatch, verdicts, reward, tries):
    queue = list(verdicts)

    async def grade_once(output_dir, **kwargs):
        ok = queue.pop(0)
        if ok == "fault":
            raise OSError("sandbox gone")
        return {
            "gradeable": ok,
            "reward": 0.25 if ok else None,
            "grading_error": {"error": "crashed"},
            "pro_reward_json": {},
        }

    async def export(self, export_dir):
        return ["a.kdenlive"]

    monkeypatch.setattr(kv, "grade_once", grade_once)
    monkeypatch.setattr(kv.KdenliveVerifier, "_export_policy_output", export)
    verifier = object.__new__(kv.KdenliveVerifier)
    verifier.trial_paths, verifier.template_id, verifier.verifier_timeout_sec = (
        SimpleNamespace(verifier_dir=tmp_path),
        "g",
        1,
    )
    if reward is None:
        with pytest.raises(kv.UngradeableError, match="crashed"):
            asyncio.run(verifier.verify())
        assert "UngradeableError" in af._INFRA_EXCEPTIONS
    else:
        assert asyncio.run(verifier.verify()).rewards == {"reward": reward, "gradeable": 1.0}
    record = json.loads((tmp_path / "isolated_grade.json").read_text())
    assert (record["attempts"], record["reward"]) == (tries, reward)


def _trial(outcome):
    class Trial:
        paths = SimpleNamespace(trial_dir="trial")

        @classmethod
        async def create(cls, config):
            return cls()

        async def run(self):
            if isinstance(outcome, BaseException):
                raise outcome
            if outcome == "stall":  # the grader hangs after the policy's turns
                await asyncio.sleep(3600)
            now = outcome.pop(0) if isinstance(outcome, list) else outcome
            if not isinstance(now, dict):
                return now
            ran = SimpleNamespace(started_at=None, finished_at=None)
            return SimpleNamespace(agent_execution=ran, verifier_result=SimpleNamespace(rewards=now))

    return Trial


@pytest.mark.parametrize(
    "outcome", ["stall", OSError("sandbox gone"), {"reward": 0.0}, {"reward": 0.0, "gradeable": 0.0}]
)
def test_an_episode_without_a_verified_grade_is_discarded(monkeypatch: pytest.MonkeyPatch, outcome):
    _patch_run(monkeypatch, outcome)
    with pytest.raises(af.InfraAbort, match="no verified grade"):
        asyncio.run(af.run("http://127.0.0.1:1/sessions/a", "", metadata={"instance_id": kt.TASK_ID}))


def test_an_episode_lost_before_its_first_turn_starts_again(monkeypatch: pytest.MonkeyPatch):
    lost = SimpleNamespace(
        agent_execution=None,
        agent_setup=object(),
        exception_info=SimpleNamespace(exception_type="RuntimeError", exception_message="Kdenlive did not come up"),
    )
    outcomes = [lost, {"reward": 0.5, "gradeable": 1.0}]
    _patch_run(monkeypatch, outcomes)
    out = asyncio.run(af.run("http://127.0.0.1:1/sessions/a", "", metadata={"instance_id": kt.TASK_ID}))
    assert out["reward"] == 0.5 and not outcomes


def test_a_dropped_group_ends_the_run_instead_of_being_refilled():
    from capped_data_source import CappedRolloutDataSource

    from miles.utils.retry_utils import NonRetryableError
    from miles.utils.types import Sample

    source = object.__new__(CappedRolloutDataSource)
    source.args = SimpleNamespace(num_rollout=1, rollout_batch_size=1, n_samples_per_prompt=8, rollout_shuffle=False)
    source.dataset = type("OneRow", (), {"samples": [Sample()], "__len__": lambda self: 1})()
    source.sample_offset = source.sample_group_index = source.sample_index = source.epoch_id = 0
    assert [len(group) for group in source.get_samples(1)] == [8]
    with pytest.raises(NonRetryableError, match="dropped"):
        source.get_samples(1)


def test_a_sample_without_a_verdict_has_no_reward():
    def reward(**metadata):
        return asyncio.run(af.reward_func(None, SimpleNamespace(metadata=metadata)))

    graded = {"reward": 0.0, "gradeable": 1.0}
    assert reward(instance_id=kt.TASK_ID) is None  # the agent worker crashed
    assert reward(instance_id=kt.TASK_ID, reward=0.0, eval_report=graded) == 0.0
    assert reward(instance_id="agentic-vbench-assembly-task1") == 0.0


@pytest.mark.parametrize("name", ["computer", "run_bash"])
def test_a_tool_the_sandbox_cannot_run_is_infrastructure(tmp_path: Path, name: str):
    class Broken:
        async def exec(self, *args, **kwargs):
            raise OSError("stream lost")

    agent = KdenliveDesktopAgent(logs_dir=tmp_path, model_name="openai/model")
    state = {"tool_counts": {}, "images_sent": 0, "image_bytes": 0, "bash_nonzero_exits": 0}
    with pytest.raises(DesktopToolError, match="stream lost"):
        asyncio.run(agent._exec_tool(name, {"action": "screenshot", "command": "ls"}, Broken(), state))
    assert "DesktopToolError" in af._INFRA_EXCEPTIONS


def test_a_graded_zero_is_a_zero(monkeypatch: pytest.MonkeyPatch):
    _patch_run(monkeypatch, {"reward": 0.0, "gradeable": 1.0})
    out = asyncio.run(af.run("http://127.0.0.1:1/sessions/a", "", metadata={"instance_id": kt.TASK_ID}))
    assert (out["reward"], out["exit_status"]) == (0.0, "Submitted")


def _patch_run(monkeypatch, outcome):
    import harbor.trial.trial as harbor_trial

    monkeypatch.setattr(harbor_trial, "Trial", _trial(outcome))
    monkeypatch.setattr(af.haf, "_ensure_provider_key", lambda: None)
    monkeypatch.setattr(af.haf, "_trial_timeout_s", lambda: 0.05)
    monkeypatch.setattr(af.Settings, "from_env", classmethod(lambda cls: None))
    monkeypatch.setattr(af, "build_trial_config", lambda *args: None)


def test_the_hard_cap_stops_tool_calls_and_shortens_the_shell(tmp_path: Path):
    agent = KdenliveDesktopAgent(logs_dir=tmp_path, model_name="openai/model", time_limit_sec=3900)
    agent._hard_stop = time.monotonic() + 42
    assert agent._within_limit("run_bash", '{"command": "x", "timeout_sec": 300}')["timeout_sec"] <= 42
    assert agent._within_limit("run_bash", "{bad") == "{bad"
