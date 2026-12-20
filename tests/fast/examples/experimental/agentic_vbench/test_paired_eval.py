import asyncio
import json
import shlex
from types import SimpleNamespace

import pytest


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
        sample = SimpleNamespace(status="aborted" if failed else "completed", metadata=metadata)
        return SimpleNamespace(samples=[sample])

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
