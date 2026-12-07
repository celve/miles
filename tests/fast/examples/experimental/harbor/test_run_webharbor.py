"""The WebHarbor launcher's train argv and rollout environment, recorded from execute() with a stand-in backend."""

import json
import shlex
import sys
import types

import pytest
import run_webharbor_qwen3_vl_4b as launcher


class _RecordingBackend:
    def __init__(self):
        self.calls = []

    def execute_train(self, **kwargs):
        self.calls.append(kwargs)


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    for name in ("harbor", "e2b"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setenv("E2B_API_KEY", "e2b_x")
    monkeypatch.delenv("HARBOR_TRIAL_START_INTERVAL_SEC", raising=False)
    monkeypatch.delenv("MODEL_ARGS_ROTARY_BASE", raising=False)
    monkeypatch.delenv("HARBOR_AGENT_KWARGS", raising=False)
    (tmp_path / "tasks" / "4shared--0").mkdir(parents=True)
    rows = tmp_path / "webharbor.jsonl"
    rows.write_text(json.dumps({"prompt": "p", "metadata": {"instance_id": "4shared--0", "agent_name": "openwebrl"}}))
    args = launcher.ScriptArgs(
        harbor_env_type="e2b",
        harbor_tasks_dir=str(tmp_path / "tasks"),
        prompt_data=str(rows),
        output_dir="/shared",
        run_id="r1",
        session_server_external_host="10.0.0.1",
    )
    backend = _RecordingBackend()
    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: backend)
    launcher.execute(args)
    (call,) = backend.calls
    return call


def _flags(train_args: str) -> dict[str, str | None]:
    tokens = shlex.split(train_args)
    flags = {}
    for index, token in enumerate(tokens):
        if token.startswith("--"):
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            flags[token] = None if following is None or following.startswith("--") else following
    return flags


def test_screenshots_train_on_the_tree_server_in_token_space(recorded):
    flags = _flags(recorded["train_args"])
    assert flags["--use-session-server"] == "v2"
    assert {
        "--multimodal-token-space-processing",
        "--use-miles-router",
        "--sglang-enable-token-space-processor",
    } <= set(flags)
    assert flags["--shared-media-dir"] == "/shared/r1/media"
    assert flags["--tito-model"] == "qwen3_vl"
    assert flags["--session-server-external-host"] == "10.0.0.1"
    assert flags["--session-server-ip"] == "0.0.0.0", "the sandboxes reach the session servers from outside"


def test_decoding_and_lengths_are_webharbor_rls(recorded):
    flags = _flags(recorded["train_args"])
    assert (flags["--rollout-temperature"], flags["--rollout-top-p"], flags["--rollout-top-k"]) == (
        "0.6",
        "0.95",
        "20",
    )
    assert flags["--rollout-max-response-len"] == "4096"
    assert flags["--max-seq-len"] == str(32768 + 4096), "OpenWebRL's prompt limit plus a reply"


def test_the_rollout_workers_run_openwebrl(recorded):
    env = recorded["extra_env_vars"]
    assert env["HARBOR_AGENT_IMPORT_PATH"] == "webharbor_compat:OpenWebRLWebHarbor"
    assert env["HARBOR_TRIAL_START_INTERVAL_SEC"] == "0.5"
    assert json.loads(env["HARBOR_ENV_KWARGS"])["run_entrypoint"] is True
    assert json.loads(env["HARBOR_AGENT_KWARGS"]) == {"assistant_prefill": "none"}
    assert recorded["megatron_model_type"] == "qwen3-4B"


def test_the_callers_agent_kwargs_are_kept(tmp_path, monkeypatch):
    for name in ("harbor", "e2b"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setenv("E2B_API_KEY", "e2b_x")
    monkeypatch.setenv("HARBOR_AGENT_KWARGS", '{"context_num_screenshots": 50, "assistant_prefill": "auto"}')
    env = launcher._rollout_env(launcher.ScriptArgs(harbor_env_type="e2b"))
    assert json.loads(env["HARBOR_AGENT_KWARGS"]) == {"context_num_screenshots": 50, "assistant_prefill": "auto"}
