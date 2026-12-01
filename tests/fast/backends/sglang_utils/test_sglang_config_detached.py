from __future__ import annotations

import pytest
from tests.fast.backends.sglang_utils.test_sglang_config_engine_kind import _make_args
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config, parse_megatron_test_config
from tests.fast.fixtures.sglang_config_fixtures import resolve_sglang_config

_POLICY = "  - name: policy\n    server_groups:\n      - {worker_type: regular, num_gpus: 1}\n"
_RULES = {
    "update_weights": "update_weights must be false",
    "first": "must not be the first model",
    "eval_name": "must not be named eval",
    "offload": "must not be offloaded for the trainer",
}


def _judge(
    *,
    name: str = "judge",
    update_weights: str = "false",
    detached: str | None = "true",
    kind: str = "text",
    gpus: int = 1,
) -> str:
    return (
        f"  - name: {name}\n    model_path: /models/judge\n    update_weights: {update_weights}\n"
        + (f"    detached: {detached}\n" if detached is not None else "")
        + f"    server_groups:\n      - {{worker_type: regular, num_gpus: {gpus}, num_gpus_per_engine: {gpus}, "
        + f"engine_kind: {kind}}}\n"
    )


def _resolve(tmp_path, *models: str, **overrides):
    path = tmp_path / "config.yaml"
    path.write_text("sglang:\n" + "".join(models))
    return resolve_sglang_config(_make_args(**(dict(sglang_config=str(path), rollout_num_gpus=2) | overrides)))


class TestWhichModelsAreDetached:
    def test_a_frozen_text_model_is_detached_only_when_it_says_so(self, tmp_path):
        """A reference or reward model written before the option must still pause, abort and count."""
        assert [m.detached for m in _resolve(tmp_path, _POLICY, _judge(detached=None)).models] == [False, False]
        assert [m.detached for m in _resolve(tmp_path, _POLICY, _judge()).models] == [False, True]

    @pytest.mark.parametrize("gpus", [1, 2])
    def test_a_diffusion_model_is_detached_without_saying_so(self, tmp_path, gpus):
        models = (_POLICY, _judge(detached=None, kind="diffusion", gpus=gpus))
        cfg = _resolve(tmp_path, *models, rollout_num_gpus=1 + gpus)
        assert [m.detached for m in cfg.models] == [False, True]
        assert cfg.models[1].server_groups[0].num_gpus_per_engine == gpus


class TestDetachedModelRules:
    @pytest.mark.parametrize(
        ("rule", "models", "overrides"),
        [
            ("update_weights", (_POLICY, _judge(update_weights="true")), {}),
            ("first", (_judge(), _POLICY), {}),
            ("eval_name", (_POLICY, _judge(name="eval")), {}),
            (
                "offload",
                (_POLICY, _judge()),
                {"colocate": True, "offload_rollout": True, "actor_num_gpus_per_node": 2},
            ),
        ],
    )
    def test_each_rule_alone_is_named(self, tmp_path, rule, models, overrides):
        with pytest.raises(ValueError, match="Detached model '") as exc_info:
            _resolve(tmp_path, *models, **overrides)
        assert [name for name, text in _RULES.items() if text in str(exc_info.value)] == [rule]


class TestDetachedWithTheParsersGpuLayout:
    """The real parser sets where the judge's GPUs are: under --colocate, always on the trainer's."""

    @staticmethod
    def _parse(tmp_path, *argv: str, models: tuple[str, ...] = (_POLICY, _judge()), parse=parse_fsdp_test_config):
        path = tmp_path / "config.yaml"
        path.write_text("sglang:\n" + "".join(models))
        return parse("--sglang-config", str(path), "--actor-num-gpus-per-node", "2", "--rollout-num-gpus", "2", *argv)

    @pytest.mark.parametrize(
        ("parse", "argv"),
        [
            (parse_fsdp_test_config, ("--offload-rollout",)),
            (parse_fsdp_test_config, ("--colocate", "--no-offload-rollout")),
            (parse_megatron_test_config, ("--colocate", "--no-offload-rollout", "--fully-async")),
        ],
    )
    def test_allowed_where_its_gpus_are_not_offloaded(self, tmp_path, parse, argv):
        judge = self._parse(tmp_path, *argv, parse=parse).sglang.models[1]
        assert judge.detached and not judge.server_groups[0].needs_offload

    @pytest.mark.parametrize(
        ("parse", "argv"),
        [(parse_fsdp_test_config, ()), (parse_megatron_test_config, ("--fully-async",))],
    )
    def test_refused_under_colocate_with_its_default_offloading(self, tmp_path, parse, argv):
        with pytest.raises(ValueError, match="Detached model 'judge' .* its GPUs must not be offloaded"):
            self._parse(tmp_path, "--colocate", *argv, parse=parse)

    @pytest.mark.parametrize("offload", ["--offload-rollout", "--no-offload-rollout"])
    def test_colocate_has_no_gpus_beyond_the_trainers_for_it(self, tmp_path, offload):
        policy = _POLICY.replace("num_gpus: 1", "num_gpus: 2")
        with pytest.raises(AssertionError, match=r"total GPUs \(3\) != rollout_num_gpus \+ eval_num_gpus \(2\)"):
            self._parse(tmp_path, "--rollout-num-gpus", "3", "--colocate", offload, models=(policy, _judge()))

    def test_colocate_refuses_the_eval_gpus_that_would_push_it_beyond_the_trainers(self, tmp_path):
        eval_model = "  - name: eval\n    server_groups:\n      - {worker_type: regular, num_gpus: 1}\n"
        argv = ("--colocate", "--eval-num-gpus", "1", "--eval-interval", "1", "--eval-hf-dir", str(tmp_path))
        argv += ("--eval-prompt-data", "gsm8k", "/data/gsm8k.parquet")
        with pytest.raises(AssertionError, match="Snapshot eval is not supported with --colocate"):
            self._parse(tmp_path, *argv, models=(_POLICY, eval_model, _judge()))
