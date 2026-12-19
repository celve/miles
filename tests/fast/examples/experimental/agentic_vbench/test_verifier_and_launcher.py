import asyncio
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from miles.rollout.agentic.agent_function import InfraAbort
from miles.utils.types import Sample


def test_extract_safe_tar_drops_traversal_and_symlinks(tmp_path: Path):
    pytest.importorskip("harbor")
    from verifier import _extract_safe_tar

    tar_path = tmp_path / "out.tar"
    good = tmp_path / "solution.json"
    good.write_text('{"segments": []}')
    with tarfile.open(tar_path, "w") as tf:
        tf.add(good, arcname="solution.json")
        evil = tarfile.TarInfo("../evil.txt")
        evil.size = 4
        tf.addfile(evil, __import__("io").BytesIO(b"evil"))
        sym = tarfile.TarInfo("link.txt")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)

    dest = tmp_path / "extracted"
    files = _extract_safe_tar(tar_path, dest)
    assert files == ["solution.json"]
    assert not (tmp_path / "evil.txt").exists()
    assert not (dest / "link.txt").exists()


def test_build_trial_config_wires_custom_agent_and_isolated_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("harbor")
    import agent_function as af

    tasks_dir = tmp_path / "tasks"
    tdir = tasks_dir / "agentic-vbench-assembly-task1"
    tdir.mkdir(parents=True)
    (tdir / "task.toml").write_text('version = "1.0"\n[environment]\nnetwork_mode = "no-network"\n')

    cache_dir = tmp_path / "cache"
    (cache_dir / "materials_tar").mkdir(parents=True)
    (cache_dir / "materials_tar" / "agentic-vbench-assembly-task1.tar").write_bytes(b"tar")

    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2b")
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(tasks_dir))
    monkeypatch.setenv("VBENCH_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("VBENCH_TEMPLATE_ID", "lin4112-agenticvbench-v1-test")
    monkeypatch.setenv("VBENCH_VISION_ENABLED", "false")
    monkeypatch.setenv("HARBOR_AGENT_MAX_ITERATIONS", "20")

    settings = af.Settings.from_env()
    cfg = af.build_trial_config(
        {"instance_id": "agentic-vbench-assembly-task1", "family": "assembly"},
        "http://127.0.0.1:30100/sessions/abc/v1",
        {"temperature": 1.0, "top_p": 1.0},
        settings,
    )
    assert cfg.agent.import_path == "agent:AgenticVBenchAgent"
    assert cfg.verifier.import_path == "verifier:IsolatedAgentEnvVerifier"
    assert cfg.environment.kwargs["prebuilt_template_id"] == "lin4112-agenticvbench-v1-test"
    assert cfg.agent.kwargs["vision_enabled"] is False
    assert cfg.agent.kwargs["max_turns"] == 20
    assert cfg.verifier.kwargs["cache_dir"] == str(cache_dir)


def test_reward_func_preserves_float_and_verifier_infra_maps_to_infra_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("harbor")
    import agent_function as af

    s1 = Sample(index=0, prompt="p1", metadata={"reward": 0.625})
    s2 = Sample(index=1, prompt="p2", metadata={"reward": 0.125})
    assert asyncio.run(af.reward_func(None, s1)) == pytest.approx(0.625)
    assert asyncio.run(af.reward_func(None, [s1, s2])) == [pytest.approx(0.625), pytest.approx(0.125)]

    exc = SimpleNamespace(exception_type="VerifierInfraError", exception_message="sandbox down")
    result = SimpleNamespace(exception_info=exc, steps=[])
    cause = af._is_verifier_infra_failure(result)
    assert cause is not None and cause[0] == "VerifierInfraError"

    # Confirm run() raises InfraAbort instead of returning reward 0 on verifier infra errors.
    monkeypatch.setattr(af.haf, "_ensure_provider_key", lambda: None)
    monkeypatch.setattr(af, "build_trial_config", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setenv("VBENCH_CACHE_DIR", str(tmp_path))

    class _FakeTrial:
        paths = SimpleNamespace(trial_dir=tmp_path / "trial")

        @classmethod
        async def create(cls, config):
            return cls()

        async def run(self):
            return result

    import harbor.trial.trial as trial_mod

    monkeypatch.setattr(trial_mod, "Trial", _FakeTrial)
    with pytest.raises(InfraAbort, match="VerifierInfraError"):
        asyncio.run(af.run("http://127.0.0.1:30100/sessions/x", "p", metadata={"instance_id": "t1"}))


def test_launcher_builds_eval_and_train_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("harbor")
    import run_qwen3_8_27b_agentic_vbench as launcher

    captured: dict = {}

    class _FakeBackend:
        def execute_train(self, **kwargs):
            captured.update(kwargs)

    tasks_dir = tmp_path / "tasks"
    (tasks_dir / "t1").mkdir(parents=True)
    (tasks_dir / "t1" / "task.toml").write_text('version = "1.0"\n')
    data_file = tmp_path / "smoke.jsonl"
    data_file.write_text(json.dumps({"prompt": "p", "metadata": {"instance_id": "t1"}}) + "\n")

    monkeypatch.setenv("E2B_API_KEY", "e2b_test_key")
    monkeypatch.setattr(launcher.launch_common, "preflight_task_dirs", lambda *a, **kw: None)

    args = launcher.ScriptArgs(
        mode="debug_rollout_only",
        prompt_data=str(data_file),
        harbor_tasks_dir=str(tasks_dir),
        vbench_cache_dir=str(tmp_path / "cache"),
        vbench_template_id="lin4112-agenticvbench-v1-abc",
        vision_enabled=False,
    )
    monkeypatch.setattr(args, "create_backend", lambda: _FakeBackend())
    launcher.execute(args)

    train_args = captured["train_args"]
    assert "--debug-rollout-only" in train_args
    assert "--use-session-server v2" in train_args
    assert "--multimodal-token-space-processing" in train_args
    assert "--sglang-enable-token-space-processor" in train_args
    assert "--sglang-tool-call-parser qwen3_coder" in train_args
    assert "--sglang-reasoning-parser qwen3" in train_args
    assert "--sglang-mm-processor-worker-num 16" in train_args
    assert "--megatron-to-hf-mode raw" in train_args
    assert "--custom-model-provider-path miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider" in train_args
    assert "--optimizer-cpu-offload" in train_args
    assert "--tito-model qwen38small" in train_args
    assert "--apply-chat-template " not in train_args
    assert "--apply-chat-template-kwargs" in train_args
    assert "--rollout-shuffle" not in train_args
    assert args.graceful_ray_stop is True
    assert captured["extra_env_vars"]["VBENCH_VISION_ENABLED"] == "false"
    assert (
        json.loads(captured["extra_env_vars"]["HARBOR_ENV_KWARGS"])["prebuilt_template_id"]
        == "lin4112-agenticvbench-v1-abc"
    )


def test_create_agentenv_sandbox_reconnects_to_reserved_sandbox_url(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("e2b")
    import e2b
    import verifier

    calls: list[tuple[str, dict]] = []

    class _FakeSandbox:
        def __init__(self, url: str) -> None:
            self.sandbox_id = "sb-123"
            self.envd_api_url = url

        async def get_info(self):
            return SimpleNamespace(metadata={"_sandbox_url": "https://gateway.tail.ts.net/sb-123"})

        @classmethod
        async def create(cls, **kwargs):
            calls.append(("create", kwargs))
            return cls("https://49983-sb-123.sslip.io")

        @classmethod
        async def connect(cls, sandbox_id: str, **kwargs):
            calls.append(("connect", {"sandbox_id": sandbox_id, **kwargs}))
            return cls(kwargs["sandbox_url"])

    monkeypatch.setattr(e2b, "AsyncSandbox", _FakeSandbox)
    monkeypatch.setattr(verifier, "install_macos_system_dns", lambda: None)

    sb = asyncio.run(
        verifier.create_agentenv_sandbox(
            template_id="tpl",
            timeout=180,
            allow_internet_access=False,
            metadata={"owner": "t"},
            api_key="k",
        )
    )
    assert sb.envd_api_url == "https://gateway.tail.ts.net/sb-123"
    assert [c[0] for c in calls] == ["create", "connect"]
    assert calls[0][1]["allow_internet_access"] is False
    assert calls[1][1]["sandbox_url"] == "https://gateway.tail.ts.net/sb-123"
