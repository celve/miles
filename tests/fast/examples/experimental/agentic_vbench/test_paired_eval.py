import asyncio
import json
import shlex
from types import SimpleNamespace

import pytest

from miles.rollout.base_types import GenerateFnOutput


def command(monkeypatch, mode):
    import run_qwen3_8_27b_agentic_vbench as runner

    captured = {}
    backend = SimpleNamespace(execute_train=lambda **kw: captured.update(kw))
    monkeypatch.setattr(runner.ScriptArgs, "create_backend", lambda self: backend)
    monkeypatch.setattr(runner.launch_common, "preflight_task_dirs", lambda *args: None)
    monkeypatch.setattr(runner, "_worker_env", lambda args: {})
    runner.execute(runner.ScriptArgs(mode=mode, prompt_data="cases.jsonl", num_rollout=15))
    return shlex.split(captured["train_args"])


def test_fixed_evaluation_does_not_submit_training_groups(monkeypatch):
    args = command(monkeypatch, "debug_rollout_only")
    assert args[args.index("--num-rollout") + 1] == "0"
    assert args[args.index("--eval-prompt-data") + 2] == "cases.jsonl"
    assert args[args.index("--n-samples-per-eval-prompt") + 1] == "8"
    assert "--dynamic-sampling-filter-path" not in args
    assert "--sglang-enable-deterministic-inference" in args
    assert args[args.index("--custom-generate-function-path") + 1] == "paired_eval.generate"
    train = command(monkeypatch, "train")
    assert train[train.index("--num-rollout") + 1] == "15"
    assert "--use-tis" in train and "--dynamic-sampling-filter-path" in train
    for cmd in (args, train):
        assert json.loads(cmd[cmd.index("--sglang-mm-process-config") + 1]) == {"image_decoder": "pil"}


@pytest.mark.parametrize("aborts", [0, 1, 3])
def test_slot_retries_only_aborted_attempts(tmp_path, aborts):
    from paired_eval import run_slot

    calls = []

    async def fake_generate(request):
        calls.append(request.sampling_params["sampling_seed"])
        failed = len(calls) <= aborts
        metadata = {"exit_status": "VerifierInfraError"} if failed else {"exit_status": "Submitted", "reward": 0.0}
        sample = SimpleNamespace(status="aborted" if failed else "completed", metadata=metadata, tokens=[])
        return GenerateFnOutput(samples=[sample])

    request = SimpleNamespace(
        args=SimpleNamespace(dump_details=str(tmp_path)),
        sample=SimpleNamespace(metadata={"instance_id": "a"}),
        sampling_params={"sampling_seed": 42},
    )
    if aborts == 3:
        with pytest.raises(RuntimeError, match="exhausted"):
            asyncio.run(run_slot(request, fake_generate, "aborted"))
    else:
        asyncio.run(run_slot(request, fake_generate, "aborted"))
    assert calls == [42] * min(3, aborts + 1)
    records = [json.loads(p.read_text()) for p in (tmp_path / "slots").glob("*.json")]
    assert len(records) == len(calls)
    assert sum(r["reward"] == 0 for r in records) == (aborts < 3)


def test_a_split_episode_fills_its_slot_once(tmp_path):
    from paired_eval import run_slot

    async def fake_generate(request):
        metadata = {"exit_status": "Submitted", "reward": 0.25}
        parts = [SimpleNamespace(status="completed", metadata=metadata, tokens=[0] * n) for n in (3, 5, 4)]
        return GenerateFnOutput(samples=parts)

    request = SimpleNamespace(
        args=SimpleNamespace(dump_details=str(tmp_path)),
        sample=SimpleNamespace(metadata={"instance_id": "a"}),
        sampling_params={"sampling_seed": 42},
    )
    result = asyncio.run(run_slot(request, fake_generate, "aborted"))

    (record,) = [json.loads(p.read_text()) for p in (tmp_path / "slots").glob("*.json")]
    assert (record["reward"], record["samples"]) == (0.25, 3)
    assert [len(sample.tokens) for sample in result.samples] == [5]


def test_paired_command_registers_agent_options(monkeypatch):
    import argparse

    from miles.utils.args.custom_function import (
        CustomFunctionConfig,
        add_user_provided_function_arguments,
        resolve_custom_function_configs,
    )
    from miles.utils.args.schema import BaseConfig

    class GeneratorConfig(BaseConfig):
        custom_generate_function_path: CustomFunctionConfig

    argv = command(monkeypatch, "debug_rollout_only")
    monkeypatch.setattr("sys.argv", ["train.py", *argv])
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--custom-generate-function-path")
    add_user_provided_function_arguments(parser, config_class=GeneratorConfig)
    args, _ = parser.parse_known_args()
    resolve_custom_function_configs(args, config_class=GeneratorConfig)
    options = args.custom_generate_function_path.config
    assert options.custom_agent_function_mode == "subproc"
    assert options.custom_agent_function_worker is None


def test_slot_treats_session_bridge_infra_errors_on_timeout_as_retryable(tmp_path):
    from paired_eval import run_slot

    bad_trial = tmp_path / "trials" / "t_bad"
    (bad_trial / "agent").mkdir(parents=True)
    (bad_trial / "agent" / "session_bridge.json").write_text(
        json.dumps({"session_bridge": {"infra_errors": ["whisper HTTP 502: TimeoutError"]}}),
        encoding="utf-8",
    )
    good_trial = tmp_path / "trials" / "t_good"
    (good_trial / "agent").mkdir(parents=True)
    (good_trial / "agent" / "session_bridge.json").write_text(
        json.dumps({"session_bridge": {"infra_errors": []}}),
        encoding="utf-8",
    )

    # Seed an already-written attempt 0 that timed out with bridge infra_errors; resume must detect and rerun it.
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()
    (slot_dir / "rep-1-42-0.json").write_text(
        json.dumps(
            {
                "task": "rep-1",
                "seed": 42,
                "attempt": 0,
                "exit_status": "TimeLimitExceeded",
                "aborted": False,
                "reward": 0.0,
                "trial_dir": str(bad_trial),
                "session_id": "s0",
                "samples": 1,
            }
        ),
        encoding="utf-8",
    )

    calls = []

    async def fake_generate(request):
        calls.append(1)
        md = {"exit_status": "Submitted", "reward": 0.5, "trial_dir": str(good_trial), "session_id": "s1"}
        return GenerateFnOutput(samples=[SimpleNamespace(status="completed", metadata=md, tokens=[1, 2])])

    req = SimpleNamespace(
        args=SimpleNamespace(dump_details=str(tmp_path)),
        sample=SimpleNamespace(metadata={"instance_id": "rep-1"}),
        sampling_params={"sampling_seed": 42},
    )
    out = asyncio.run(run_slot(req, fake_generate, "aborted"))
    assert len(calls) == 1
    assert out.samples[0].metadata["reward"] == 0.5
    assert (slot_dir / "rep-1-42-1.json").is_file()
