"""Miles' trainer against LLM-I's veRL: ``trainer_golden.json`` holds the weight veRL's step gave each response token and
the weight decay its optimizer gave each parameter (``make_trainer_golden.py`` wrote it from LLM-I a20e409's code)."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from megatron.core.optimizer import _get_param_groups
from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state
from tests.fast.ray.rollout.conftest import make_args, make_sample

from miles.backends.megatron_utils.model import (
    _optimizer_config,
    get_optimizer_param_scheduler,
    optimizer_config_overrides,
)
from miles.backends.training_utils.data.context_parallel import get_sum_of_sample_mean
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data
from miles.utils.args.trainer_utils import compute_trainer_config

from .test_launcher import _parse

GOLDEN = json.loads((Path(__file__).parent / "trainer_golden.json").read_text())
RECIPE_STEP = GOLDEN["loss"][0]


@pytest.fixture(autouse=True)
def _parallel_state():
    make_parallel_state()


def _samples(case: dict) -> list:
    return [
        make_sample(index=i, tokens=list(range(p + r)), response_length=r, reward=float(i % 3))
        for i, (p, r) in enumerate(zip(case["prompt_lens"], case["response_lens"], strict=True))
    ]


def _token_weights(args, samples, *, calculate_per_token_loss: bool, global_batch_size: int) -> list[float]:
    """Each sample's response-token weight in the step loss: Miles' reducer on the converted data, divided as the
    loss is (by the step's tokens or its samples)."""
    data = convert_samples_to_train_data(
        args,
        samples,
        metadata={},
        custom_convert_samples_to_train_data_func=None,
        custom_reward_post_process_func=None,
    )
    lengths = data["response_lengths"]
    reducer = get_sum_of_sample_mean(
        [len(tokens) for tokens in data["tokens"]],
        lengths,
        [torch.tensor(mask) for mask in data["loss_masks"]],
        calculate_per_token_loss,
        denominators=torch.tensor(data["rollout_mask_sums"], dtype=torch.float32),
    )
    per_token = torch.ones(sum(lengths), dtype=torch.float64, requires_grad=True)
    (reducer(per_token) / (sum(lengths) if calculate_per_token_loss else global_batch_size)).backward()
    weights = []
    for grads in per_token.grad.split(lengths):
        (weight,) = set(grads.tolist())
        weights.append(weight)
    return weights


@pytest.mark.parametrize("case", GOLDEN["loss"], ids=["llmi_grpo_step", "tied_lengths"])
def test_the_token_mean_groups_weigh_each_token_as_verl_does(case):
    args = make_args(
        rewards_normalization=False,
        loss_token_mean_group_size=case["micro"],
        loss_token_mean_partitions=case["world_size"],
    )

    weights = _token_weights(
        args, _samples(case), calculate_per_token_loss=False, global_batch_size=len(case["prompt_lens"])
    )

    assert weights == pytest.approx(case["weights"], rel=1e-6)


def test_the_launchers_loss_weighs_each_token_as_verl_does(monkeypatch, tmp_path):
    config = _parse(tmp_path, monkeypatch)

    weights = _token_weights(
        config,
        _samples(RECIPE_STEP),
        calculate_per_token_loss=config.raw_megatron.base_args["calculate_per_token_loss"],
        global_batch_size=config.global_batch_size,
    )

    assert weights == pytest.approx(RECIPE_STEP["weights"], rel=1e-6)


@pytest.mark.parametrize(
    "extra, refusal",
    [
        (["--calculate-per-token-loss"], "--calculate-per-token-loss bypasses"),
        (["--global-batch-size", "128"], "one optimizer step"),
        (["--loss-token-mean-group-size", "-4"], "must be positive"),
        (["--rollout-batch-size", "4", "--global-batch-size", "32"], "do not cut into 16 equal partitions"),
    ],
)
def test_groups_the_loss_cannot_weigh_are_refused(monkeypatch, tmp_path, extra, refusal):
    with pytest.raises(ValueError, match=refusal):
        _parse(tmp_path, monkeypatch, extra_argv=extra)


@pytest.fixture
def one_rank_group(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'process-group'}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _megatron_module() -> torch.nn.Module:
    root = torch.nn.Module()
    for name, shape in GOLDEN["params"]:
        *path, leaf = name.split(".")
        module = root
        for part in path:
            if not hasattr(module, part):  # config-access-exempt: walks a parameter's dotted name
                module.add_module(part, torch.nn.Module())
            module = module.get_submodule(part)
        module.register_parameter(leaf, torch.nn.Parameter(torch.zeros(shape)))
    return root


def test_the_launcher_decays_every_parameter_as_verl_does(monkeypatch, tmp_path, one_rank_group):
    config = _parse(tmp_path, monkeypatch)
    args = compute_trainer_config(config, config.raw_megatron.trainers[0])
    optimizer_config = _optimizer_config(args)
    module = _megatron_module()
    groups = _get_param_groups(
        [module],
        optimizer_config,
        optimizer_config_overrides(optimizer_config, apply_wd_to_all_params=args.apply_wd_to_all_params),
    )
    optimizer = torch.optim.AdamW(groups, lr=optimizer_config.lr)

    get_optimizer_param_scheduler(args=args, optimizer=optimizer)

    decay = {id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]}
    assert [decay[id(p)] for p in module.parameters()] == GOLDEN["weight_decay"]
