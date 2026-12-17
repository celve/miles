"""The REEL launcher's argv, parsed by Miles, which imports the agent: REEL's GRPO settings, the agent and its frozen
generators."""

import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from examples.reel.paths import ROOT_ENV_VAR, reel_root
from tests.fast.fixtures.args_fixtures import parse_megatron_test_config
from transformers import Qwen3_5Config

if reel_root() is None:
    pytest.skip(f"needs REEL's checkout: set {ROOT_ENV_VAR}", allow_module_level=True)

from examples.reel.paths import REEL_COMMIT
from examples.reel.run_reel_qwen35_9b import H3_DEFAULTS, MM_PROCESS_CONFIG, ScriptArgs, _train_args, execute, prepare
from tests.fast.backends.sglang_utils.test_compute_server_args import compute

from miles.backends.megatron_utils.model import get_optimizer_param_scheduler
from miles.utils.args.trainer_utils import compute_trainer_config
from miles.utils.external_utils.command_utils import encode_pseudo_file

SCORER_CONFIG = Path(__file__).resolve().parents[4] / "examples" / "reel" / "scorer_config.yaml"

from miles.backends.sglang_utils.sglang_config import EngineKind

JUDGE = {"judge": "Qwen3.8-27B", "judge_gpus": 1}


async def reel_reward(args, samples, **kwargs):
    return [None] * len(samples)


def _parse(tmp_path, monkeypatch, **script_args):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr("megatron.training.arguments.get_device_arch_version", lambda: 9)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    text = {
        "hidden_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 1,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
    }
    Qwen3_5Config(text_config=text | {"intermediate_size": 256}).save_pretrained(tmp_path / "redflash6-sft")
    (tmp_path / "redflash6-sft_torch_dist").mkdir(exist_ok=True)
    args = ScriptArgs(run_id="test", model_dir=str(tmp_path), data_dir=str(tmp_path), **script_args)
    return args, parse_megatron_test_config("--ffn-hidden-size", "256", *shlex.split(_train_args(args)))


def test_the_grpo_settings_are_reels_with_kl_off(tmp_path, monkeypatch):
    _, config = _parse(tmp_path, monkeypatch)

    assert (config.rollout_batch_size, config.n_samples_per_prompt, config.global_batch_size) == (4, 8, 32)
    assert (config.rollout_temperature, config.rollout_top_p, config.rollout_top_k) == (0.7, 0.8, 20)
    assert (config.eps_clip, config.eps_clip_c, config.kl_coef) == (0.2, 3.0, 0.0) and not config.use_kl_loss
    assert config.raw_megatron.base_args["lr"] == 5e-7
    assert config.apply_chat_template_kwargs["enable_thinking"] is False
    assert (config.max_seq_len, config.rollout_max_response_len) == (65536, 4096)


@pytest.mark.parametrize(("window_size", "rows"), [(1, "train.jsonl"), (4, "train_window4.jsonl")])
def test_a_window_size_picks_its_rows(tmp_path, monkeypatch, window_size, rows):
    _, config = _parse(tmp_path, monkeypatch, window_size=window_size, **(JUDGE if window_size > 1 else {}))

    assert config.prompt_data == f"{tmp_path}/reel/{rows}"


def test_a_window_trains_each_shot_as_its_own_unit_with_reels_credit(tmp_path, monkeypatch):
    _, config = _parse(tmp_path, monkeypatch, window_size=4, **JUDGE)

    assert config.session_rollout_id_per_sample
    assert config.custom_reward_post_process_path.path == "examples.reel.credit.post_process"
    assert config.global_batch_size == 4 * 8 * 4


@pytest.mark.parametrize("num_rollout", [1, 2, 3, 5, 400])
def test_a_windows_lr_schedule_counts_one_step_per_rollout(tmp_path, monkeypatch, num_rollout):
    """--global-batch-size counts shots, so Megatron's own train_iters would be num_rollout // 4; under 4 rollouts
    that is 0, and the scheduler refuses a zero-length decay."""
    _, config = _parse(tmp_path, monkeypatch, window_size=4, num_rollout=num_rollout, **JUDGE)
    trainer = compute_trainer_config(config, config.raw_megatron.trainers[0])
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=5e-7)

    scheduler = get_optimizer_param_scheduler(args=trainer, optimizer=optimizer)

    assert scheduler.lr_decay_steps == num_rollout * config.global_batch_size
    assert scheduler.get_lr(optimizer.param_groups[0]) == 5e-7


@pytest.mark.parametrize(
    "settings",
    [{}, {"reward_path": "examples.reel.reward.reward"}, {"reward_path": f"{__name__}.reel_reward", **JUDGE}],
    ids=["no-judge", "reels-reward-without-its-judge", "another-reward"],
)
def test_a_window_needs_reels_reward_and_its_judge(tmp_path, monkeypatch, settings):
    with pytest.raises(AssertionError, match="a window needs REEL's reward and its judge"):
        _parse(tmp_path, monkeypatch, window_size=4, **settings)


def test_a_window_needs_a_scorer_named_judge(tmp_path, monkeypatch):
    (entry,) = yaml.safe_load(SCORER_CONFIG.read_text())
    other = encode_pseudo_file(yaml.safe_dump([entry | {"name": "critic"}]))

    with pytest.raises(AssertionError, match="must name a scorer 'judge'"):
        _parse(tmp_path, monkeypatch, window_size=4, scorer_config=other, **JUDGE)


@pytest.mark.parametrize(
    "change", [{"zero_on_failure": True}, {"backend": "worker"}], ids=["zero-on-failure", "worker-backend"]
)
def test_a_windows_judge_must_be_sglang_and_drop_what_it_fails(tmp_path, monkeypatch, change):
    (entry,) = yaml.safe_load(SCORER_CONFIG.read_text())
    config = encode_pseudo_file(yaml.safe_dump([entry | change]))

    with pytest.raises(AssertionError, match="sglang scorer with zero_on_failure: false"):
        _parse(tmp_path, monkeypatch, window_size=4, scorer_config=config, **JUDGE)


@pytest.mark.parametrize(
    "extra",
    [
        "--scorer-config " + encode_pseudo_file("[]"),
        f"--custom-rm-path={__name__}.reel_reward",
        "--custom-reward-post-process-path examples.reel.credit.post_process",
    ],
    ids=["scorer-config", "reward", "post-process"],
)
def test_a_window_refuses_scoring_overrides_in_extra_args(tmp_path, monkeypatch, extra):
    with pytest.raises(AssertionError, match="--extra-args cannot set"):
        _parse(tmp_path, monkeypatch, window_size=4, extra_args=extra, **JUDGE)


def test_single_shots_keep_one_unit_per_episode(tmp_path, monkeypatch):
    _, config = _parse(tmp_path, monkeypatch)

    assert not config.session_rollout_id_per_sample and config.raw_megatron.base_args["lr_decay_iters"] is None
    assert config.custom_reward_post_process_path is None and config.global_batch_size == 32


def test_the_agent_and_its_reward_are_the_recipes(tmp_path, monkeypatch):
    _, config = _parse(tmp_path, monkeypatch)

    assert config.custom_agent_function_path.path == "examples.reel.agent.run"
    assert config.custom_rm_path.path == "examples.reel.smoke_reward.completion_reward"
    assert config.use_session_server == "v2" and config.tito_model == "qwen35"
    assert config.shared_media_dir == "/root/shared_data/test/media"


def test_the_generators_are_frozen_engines_the_agent_finds_by_name(tmp_path, monkeypatch):
    args, config = _parse(tmp_path, monkeypatch)

    policy, h3, zimage = config.sglang.models
    assert policy.name == "policy" and policy.server_groups[0].overrides["dtype"] == "bfloat16"
    assert (h3.name, h3.update_weights, h3.request_defaults) == ("h3", False, H3_DEFAULTS)
    assert (zimage.name, zimage.update_weights) == ("zimage", False)
    assert {h3.server_groups[0].engine_kind, zimage.server_groups[0].engine_kind} == {EngineKind.DIFFUSION}
    assert (args.h3_gpus, config.actor_num_gpus_per_node, config.rollout_num_gpus) == (4, 2, 6)


def test_a_rollout_only_run_gives_the_trainers_gpus_to_h3(tmp_path, monkeypatch):
    args, config = _parse(tmp_path, monkeypatch, rollout_only=True)

    assert config.debug_rollout_only and config.rollout_num_gpus == 8 and args.h3_gpus == 6


def test_reels_own_reward_and_judge_replace_the_smoke_reward(tmp_path, monkeypatch):
    scorers = tmp_path / "scorers.yaml"
    scorers.write_text("[]\n")

    args, config = _parse(
        tmp_path,
        monkeypatch,
        reward_path=f"{__name__}.reel_reward",
        scorer_config=str(scorers),
        judge="Qwen3.8-27B",
        judge_gpus=1,
    )

    assert config.custom_rm_path.path == f"{__name__}.reel_reward"
    judge = config.sglang.models[-1]
    assert (judge.name, judge.role.value, judge.model_path) == ("judge", "reward", f"{tmp_path}/Qwen3.8-27B")
    assert args.h3_gpus == 3


def test_a_judge_alone_brings_reels_v1_reward_and_its_scorers_wherever_the_driver_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    args, config = _parse(tmp_path, monkeypatch, judge="Qwen3.8-27B", judge_gpus=1)

    assert config.custom_rm_path.path == "examples.reel.reward.reward"
    assert f"--scorer-config {SCORER_CONFIG} " in _train_args(args)
    assert [scorer.name for scorer in config.scorers] == ["judge"]
    assert config.sglang.models[-1].name == "judge"


def test_a_judge_brings_its_scorer_beside_a_reward_the_launch_names(tmp_path, monkeypatch):
    args, config = _parse(
        tmp_path, monkeypatch, reward_path=f"{__name__}.reel_reward", judge="Qwen3.8-27B", judge_gpus=1
    )

    assert config.custom_rm_path.path == f"{__name__}.reel_reward"
    assert args.scorer_config == str(SCORER_CONFIG)
    assert [scorer.name for scorer in config.scorers] == ["judge"]


@pytest.mark.parametrize("where", ["inline", "a path with spaces"])
def test_a_judge_takes_any_scorer_config_miles_reads(where, tmp_path, monkeypatch):
    text = SCORER_CONFIG.read_text()
    if where == "inline":
        scorer_config = encode_pseudo_file(text)
    else:
        (tmp_path / "my scorers").mkdir()
        scorer_config = tmp_path / "my scorers" / "scorers.yaml"
        scorer_config.write_text(text)

    _, config = _parse(tmp_path, monkeypatch, scorer_config=str(scorer_config), judge="Qwen3.8-27B", judge_gpus=1)

    assert [scorer.name for scorer in config.scorers] == ["judge"]


def test_the_judge_samples_clips_as_reels_reward_was_checked_and_the_policy_as_trained(tmp_path, monkeypatch):
    _, config = _parse(tmp_path, monkeypatch, judge="Qwen3.8-27B", judge_gpus=1)

    policy, judge = config.sglang.models[0], config.sglang.models[-1]
    launched = {m.name: compute(config, sglang_overrides=m.server_groups[0].overrides) for m in (policy, judge)}
    assert launched["judge"]["mm_process_config"] == {"video": {"fps": 8, "min_frames": 16, "max_frames": 32}}
    assert launched["policy"]["mm_process_config"] == MM_PROCESS_CONFIG


def test_a_judge_needs_its_gpus():
    with pytest.raises(AssertionError, match="--judge and --judge-gpus"):
        ScriptArgs(judge="Qwen3.8-27B")


def _backend(monkeypatch):
    calls = SimpleNamespace(commands=[], conversions=[], trains=[])
    backend = SimpleNamespace(
        exec_command_cpu=calls.commands.append,
        convert_checkpoint=lambda **kw: calls.conversions.append(kw),
        execute_train=lambda **kw: calls.trains.append(kw),
    )
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda self: backend)
    return calls


def test_reels_code_is_cloned_outside_the_repository_and_named_to_the_job(monkeypatch):
    calls = _backend(monkeypatch)
    args = ScriptArgs(run_id="r", data_dir="/d", output_dir="/o", rollout_only=True)

    prepare(args)
    execute(args)

    assert calls.commands == [
        "[ -d /d/reel/REEL ] || git clone https://github.com/xuhang07/REEL.git /d/reel/REEL; "
        f"git -C /d/reel/REEL checkout {REEL_COMMIT}"
    ]
    assert calls.conversions == []
    (train,) = calls.trains
    assert train["extra_env_vars"] == {"REEL_DIR": "/d/reel/REEL", "REEL_RECORD_DIR": "/o/r/episodes"}


def test_judge_payload_first_reaches_a_windows_reward(monkeypatch):
    calls = _backend(monkeypatch)

    execute(ScriptArgs(run_id="r", rollout_only=True, window_size=4, judge_payload_first=True, **JUDGE))

    (train,) = calls.trains
    assert train["extra_env_vars"]["REEL_JUDGE_PAYLOAD_FIRST"] == "1"
    with pytest.raises(AssertionError, match="orders a window's judge"):
        ScriptArgs(judge_payload_first=True, **JUDGE)


def test_training_converts_the_checkpoint_on_the_trainers_gpus(monkeypatch):
    calls = _backend(monkeypatch)

    prepare(ScriptArgs(model_dir="/m"))

    (conversion,) = calls.conversions
    assert (conversion["hf_checkpoint"], conversion["num_gpus_per_node"]) == ("/m/redflash6-sft", 2)
