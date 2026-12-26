import asyncio
import json
import shlex
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from miles.rollout.agentic.agent_function import InfraAbort
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.misc import call_agent_preflight_hook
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
    assert cfg.agent.skip_model_parsing is True
    assert cfg.verifier.import_path == "verifier:IsolatedAgentEnvVerifier"
    assert cfg.environment.kwargs["prebuilt_template_id"] == "lin4112-agenticvbench-v1-test"
    assert cfg.agent.kwargs["vision_enabled"] is False
    assert cfg.agent.kwargs["max_turns"] == 20
    assert cfg.verifier.kwargs["cache_dir"] == str(cache_dir)

    import sys
    from harbor.agents.factory import AgentFactory

    monkeypatch.setitem(sys.modules, "litellm", None)
    agent = AgentFactory.create_agent_from_config(cfg.agent, logs_dir=tmp_path / "agent_logs")
    assert agent.name() == "agentic-vbench"
    assert agent.to_agent_info().name == "agentic-vbench"


def test_claude_code_rows_run_claude_code_over_the_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("harbor")
    import agent_function as af

    task = "agentic-vbench-sequencing-task1"
    tasks_dir = tmp_path / "tasks"
    (tasks_dir / task).mkdir(parents=True)
    (tasks_dir / task / "task.toml").write_text('version = "1.0"\n[environment]\nnetwork_mode = "no-network"\n')
    cache_dir = tmp_path / "cache"
    (cache_dir / "materials_tar").mkdir(parents=True)
    (cache_dir / "materials_tar" / f"{task}.tar").write_bytes(b"tar")
    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2b")
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(tasks_dir))
    monkeypatch.setenv("VBENCH_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("VBENCH_TEMPLATE_ID", "vbench-claude-test")
    monkeypatch.setenv("HARBOR_AGENT_MAX_ITERATIONS", "20")
    monkeypatch.setenv("AGENT_MAX_OUTPUT_TOKENS", "4096")

    cfg = af.build_trial_config(
        {"instance_id": task, "agent_name": "claude-code"},
        "http://10.220.71.11:30100/sessions/abc/v1",
        {"temperature": 1.0},
        af.Settings.from_env(),
    )
    assert cfg.agent.import_path == "claude_agent:ClaudeCodeVBenchAgent"
    assert cfg.agent.env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18080/sessions/abc"
    assert cfg.agent.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "4096"
    assert cfg.agent.env["DISABLE_AUTO_COMPACT"] == "1"
    assert cfg.agent.env["CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR"] == "1"
    assert cfg.agent.kwargs["session_url"] == "http://10.220.71.11:30100/sessions/abc"
    assert cfg.verifier.import_path == "verifier:IsolatedAgentEnvVerifier"

    from harbor.agents.factory import AgentFactory

    agent = AgentFactory.create_agent_from_config(cfg.agent, logs_dir=tmp_path / "agent_logs")
    flags = agent.build_cli_flags()
    assert "--tools Bash,Read,Write,Edit" in flags
    assert "--disallowedTools WebSearch,WebFetch" in flags
    assert "--max-turns 20" in flags
    assert "--append-system-prompt" in flags and "open it with the Read tool" in flags
    assert agent.model_connection.inference_base_url == "http://127.0.0.1:18080/sessions/abc"


def test_preflight_checks_this_host_when_the_run_starts_its_agents_here(monkeypatch: pytest.MonkeyPatch):
    import agent_function as af

    checked = []
    monkeypatch.setattr(af, "_check_setup", lambda: checked.append(True))
    agent = CustomFunctionConfig(path="agent_function.run")
    args = ImmutableNamespace(custom_agent_function_path=agent, rollout_dataset_agent_functions=[])
    asyncio.run(call_agent_preflight_hook(args))
    assert checked == [True]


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
    result = SimpleNamespace(exception_info=exc, step_results=[], verifier_result=None)
    cause = af._is_infra_failure(result)
    assert cause is not None and cause[0] == "VerifierInfraError"

    model_exc = SimpleNamespace(exception_type="ModelServiceError", exception_message="502")
    model_result = SimpleNamespace(
        exception_info=model_exc, step_results=[], verifier_result=SimpleNamespace(rewards={"reward": 0.0})
    )
    assert af._is_infra_failure(model_result)[0] == "ModelServiceError"

    timeout_exc = SimpleNamespace(
        exception_type="AgentTimeoutError",
        exception_message="timeout",
        policy=SimpleNamespace(should_grade=True),
    )
    missing_ver = SimpleNamespace(exception_info=timeout_exc, step_results=[], verifier_result=None)
    assert af._is_infra_failure(missing_ver)[0] == "VerifierMissing"

    sb_exc = SimpleNamespace(exception_type="SandboxUnreachableException", exception_message="tunnel closed")
    sb_res = SimpleNamespace(
        exception_info=sb_exc, step_results=[], verifier_result=SimpleNamespace(rewards={"reward": 0.0})
    )
    assert af._is_infra_failure(sb_res)[0] == "SandboxUnreachableException"

    # Confirm run() raises InfraAbort instead of returning reward 0 on verifier/model infra errors.
    monkeypatch.setattr(af.haf, "_ensure_provider_key", lambda: None)
    monkeypatch.setattr(af.haf, "_discard_cause", lambda r: None)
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

    class _BoomCreateTrial:
        @classmethod
        async def create(cls, config):
            raise ModuleNotFoundError("no litellm")

    monkeypatch.setattr(trial_mod, "Trial", _BoomCreateTrial)
    with pytest.raises(InfraAbort) as exc_info:
        asyncio.run(af.run("http://127.0.0.1:30100/sessions/x", "p", metadata={"instance_id": "t1"}))
    assert exc_info.value.exit_status == "TrialCreateFailed"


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
    monkeypatch.delenv("HARBOR_TRIALS_DIR", raising=False)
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
    assert "--session-fit-max-seq-len" in train_args
    assert "--max-seq-len 49152" in train_args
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
    assert "--dynamic-sampling-filter-path" not in train_args
    assert "--rollout-num-gpus " not in train_args
    assert args.graceful_ray_stop is True
    assert captured["extra_env_vars"]["VBENCH_VISION_ENABLED"] == "false"
    assert captured["extra_env_vars"]["HARBOR_VERIFIER_TIMEOUT_SEC"] == "1800"
    assert captured["extra_env_vars"]["HARBOR_TRIALS_DIR"].endswith(f"/{args.run_id}/trials")
    assert (
        json.loads(captured["extra_env_vars"]["HARBOR_ENV_KWARGS"])["prebuilt_template_id"]
        == "lin4112-agenticvbench-v1-abc"
    )

    captured.clear()
    train_mode_args = launcher.ScriptArgs(
        mode="train",
        prompt_data=str(data_file),
        harbor_tasks_dir=str(tasks_dir),
        vbench_cache_dir=str(tmp_path / "cache"),
        vbench_template_id="lin4112-agenticvbench-v1-abc",
    )
    monkeypatch.setattr(train_mode_args, "create_backend", lambda: _FakeBackend())
    launcher.execute(train_mode_args)
    assert (
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted"
        in captured["train_args"]
    )
    assert "--rollout-shuffle" in captured["train_args"]
    assert "--dump-details" in captured["train_args"]


def _launched(launcher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides) -> dict:
    """What the launcher hands to the training backend, with the flags parsed into a dict."""
    calls: dict = {}

    class _FakeBackend:
        def execute_train(self, **kwargs):
            calls["train"] = kwargs

        def convert_checkpoint(self, **kwargs):
            calls["convert"] = kwargs

    monkeypatch.setenv("E2B_API_KEY", "e2b_test_key")
    monkeypatch.setattr(launcher.launch_common, "preflight_task_dirs", lambda *a, **kw: None)
    args = launcher.ScriptArgs(prompt_data=str(tmp_path / "train.jsonl"), **overrides)
    monkeypatch.setattr(args, "create_backend", lambda: _FakeBackend())
    launcher.prepare(args)
    launcher.execute(args)
    words = shlex.split(calls["train"]["train_args"])
    flags: dict[str, str | None] = {}
    for word, value in zip(words, [*words[1:], "--"], strict=True):
        if word.startswith("--"):
            assert word not in flags, f"{word} is passed twice"
            flags[word] = None if value.startswith("--") else value
    return calls | {"flags": flags}


def test_qwen4_trains_on_half_the_node_and_serves_on_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("harbor")
    import run_qwen3_8_27b_agentic_vbench as launcher

    launched = _launched(launcher, tmp_path, monkeypatch, model_name="Qwen4-35B-A3B", max_seq_len=65536)
    flags = launched["flags"]
    assert launched["train"]["megatron_model_type"] == "qwen4-35B-A3B"
    assert launched["train"]["num_gpus_per_node"] == 8
    assert flags["--actor-num-gpus-per-node"] == flags["--rollout-num-gpus"] == "4"
    assert "--colocate" not in flags
    assert (flags["--tensor-model-parallel-size"], flags["--expert-model-parallel-size"]) == ("2", "4")
    assert flags["--rollout-num-gpus-per-engine"] == flags["--sglang-ep-size"] == "2"
    assert flags["--hf-checkpoint"].endswith("/Qwen4-35B-A3B")
    assert flags["--custom-model-provider-path"].endswith("qwen3_8_next.model_provider.qwen4_mm_model_provider")
    assert flags["--tito-model"] == flags["--sglang-reasoning-parser"] == flags["--sglang-tool-call-parser"] == "qwen4"
    assert flags["--log-probs-backend"] == "fused_lm_head"
    assert flags["--sglang-linear-attn-prefill-backend"] == "flashinfer"
    assert "--use-rollout-routing-replay" in flags
    assert "--sglang-disable-radix-cache" not in flags, "Claude Code resends its whole history every call"
    assert launched["train"]["extra_env_vars"]["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
    assert launched["convert"]["num_gpus_per_node"] == 2
    assert launched["convert"]["command_env_vars"] == {"CUDA_DEVICE_MAX_CONNECTIONS": "1"}
    assert flags["--rollout-function-path"] == "vbench_rollout.RolloutFn"


def test_qwen4_eval_uses_full_node_and_v2_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("harbor")
    import run_qwen3_8_27b_agentic_vbench as launcher

    eval_run = _launched(
        launcher,
        tmp_path,
        monkeypatch,
        model_name="Qwen4-35B-A3B",
        mode="debug_rollout_only",
        max_seq_len=65536,
        vbench_whisper_url="http://127.0.0.1:26400",
        vbench_kimi_url="http://127.0.0.1:26410",
        vbench_template_map_file=str(tmp_path / "repurpose_templates.json"),
        vbench_max_concurrent_uploads=32,
    )
    flags = eval_run["flags"]
    assert flags["--rollout-num-gpus"] == "8"
    assert "--actor-num-gpus-per-node" not in flags
    assert flags["--rollout-num-gpus-per-engine"] == flags["--sglang-ep-size"] == "2"
    assert flags["--sglang-mm-process-config"] == '{"image_decoder":"pil"}'
    assert flags["--sglang-linear-attn-prefill-backend"] == "triton"
    assert eval_run["train"]["extra_env_vars"]["VBENCH_WHISPER_URL"] == "http://127.0.0.1:26400"
    assert eval_run["train"]["extra_env_vars"]["VBENCH_KIMI_URL"] == "http://127.0.0.1:26410"
    assert eval_run["train"]["extra_env_vars"]["VBENCH_MAX_CONCURRENT_UPLOADS"] == "32"

    train_run = _launched(
        launcher,
        tmp_path,
        monkeypatch,
        model_name="Qwen4-35B-A3B",
        mode="train",
        rollout_shuffle=False,
        max_seq_len=65536,
    )
    assert "--no-rollout-shuffle" in train_run["flags"]
    assert "--rollout-shuffle" not in train_run["flags"]
    assert train_run["flags"]["--rollout-function-path"] == "vbench_rollout.RolloutFn"


def test_qwen38_keeps_its_colocated_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("harbor")
    import run_qwen3_8_27b_agentic_vbench as launcher

    launched = _launched(launcher, tmp_path, monkeypatch)
    flags = launched["flags"]
    assert launched["train"]["megatron_model_type"] == "qwen3.8-27B"
    assert (flags["--actor-num-gpus-per-node"], flags["--tensor-model-parallel-size"]) == ("8", "4")
    assert "--colocate" in flags and "--rollout-num-gpus" not in flags
    assert not flags.keys() & {"--log-probs-backend", "--use-rollout-routing-replay", "--model-name"}
    assert launched["convert"]["num_gpus_per_node"] == 8


def test_grade_exported_output_scores_policy_judge_crash_as_zero_and_keeps_infra_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("e2b")
    import verifier
    from e2b.sandbox.commands.command_handle import CommandExitException

    mat_tar = tmp_path / "m.tar"
    with tarfile.open(mat_tar, "w"):
        pass
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "judge.py").write_text("# stub\n")
    (tests_dir / "test.sh").write_text("python3 /tests/judge.py\n")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "solution.json").write_text("[]")

    mode_holder = {"mode": "policy_crash"}

    class _FakeFiles:
        async def write(self, path: str, data: bytes, **kwargs):
            return None

        async def read(self, path: str, format: str = "text"):
            class NotFoundException(Exception):
                pass

            raise NotFoundException("missing")

    class _FakeCommands:
        async def run(self, cmd: str, **kwargs):
            if cmd != "bash /tests/test.sh":
                return SimpleNamespace(exit_code=0, stdout="", stderr="")
            if mode_holder["mode"] == "policy_crash":
                raise CommandExitException(
                    stdout="", stderr="AttributeError: 'list' object has no attribute 'get'", exit_code=1, error=""
                )
            if mode_holder["mode"] == "judge_timeout":
                raise TimeoutError("command timed out")
            raise CommandExitException(
                stdout="", stderr="ModuleNotFoundError: No module named 'colour'", exit_code=1, error=""
            )

    class _FakeSandbox:
        files = _FakeFiles()
        commands = _FakeCommands()

        async def kill(self):
            return True

    async def _fake_create(**kw):
        return _FakeSandbox()

    monkeypatch.setattr(verifier, "create_agentenv_sandbox", _fake_create)
    monkeypatch.setattr(verifier, "install_macos_system_dns", lambda: None)

    res_crash = asyncio.run(
        verifier.grade_exported_output(
            task_id="t1",
            exported_output_dir=out_dir,
            materials_tar_path=mat_tar,
            golden_dir=None,
            tests_dir=tests_dir,
            template_id="tpl",
            api_key="k",
        )
    )
    assert res_crash["reward"] == 0.0 and res_crash["gradeable"] is True
    assert res_crash["policy_failure"] == "judge_crash"

    mode_holder["mode"] = "judge_timeout"
    res_timeout = asyncio.run(
        verifier.grade_exported_output(
            task_id="t1",
            exported_output_dir=out_dir,
            materials_tar_path=mat_tar,
            golden_dir=None,
            tests_dir=tests_dir,
            template_id="tpl",
            api_key="k",
        )
    )
    assert res_timeout["reward"] == 0.0 and res_timeout["policy_failure"] == "judge_timeout"

    mode_holder["mode"] = "missing_pkg"
    with pytest.raises(verifier.VerifierInfraError, match="misconfiguration"):
        asyncio.run(
            verifier.grade_exported_output(
                task_id="t1",
                exported_output_dir=out_dir,
                materials_tar_path=mat_tar,
                golden_dir=None,
                tests_dir=tests_dir,
                template_id="tpl",
                api_key="k",
            )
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
