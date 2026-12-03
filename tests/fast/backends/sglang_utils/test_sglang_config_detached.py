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
    "weight_offload": "weights must not be offloaded for the trainer",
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
        """A reference or reward model written before the option must still count toward the policy's limit."""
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
                "weight_offload",
                (_POLICY, _judge()),
                {
                    "colocate": True,
                    "offload_rollout": True,
                    "actor_num_gpus_per_node": 2,
                    "offload_rollout_level": ["weight"],
                },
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
    def _parse(tmp_path, *argv: str, parse=parse_fsdp_test_config):
        path = tmp_path / "config.yaml"
        path.write_text("sglang:\n" + _POLICY + _judge())
        return parse("--sglang-config", str(path), "--actor-num-gpus-per-node", "2", "--rollout-num-gpus", "2", *argv)

    @pytest.mark.parametrize(
        ("parse", "argv", "offloaded"),
        [
            (parse_fsdp_test_config, ("--offload-rollout",), False),
            (parse_fsdp_test_config, ("--colocate", "--no-offload-rollout"), False),
            (parse_megatron_test_config, ("--colocate", "--no-offload-rollout", "--fully-async"), False),
            (parse_fsdp_test_config, ("--colocate", "--offload-rollout-level", "kv_cache"), True),
            (parse_megatron_test_config, ("--colocate", "--fully-async", "--offload-rollout-level", "kv_cache"), True),
        ],
    )
    def test_allowed_unless_its_weights_are_offloaded(self, tmp_path, parse, argv, offloaded):
        """A KV cache comes back empty after an offload, which a judge never minds."""
        judge = self._parse(tmp_path, *argv, parse=parse).sglang.models[1]
        assert judge.detached and judge.server_groups[0].needs_offload == offloaded

    @pytest.mark.parametrize(
        ("parse", "argv"),
        [(parse_fsdp_test_config, ()), (parse_megatron_test_config, ("--fully-async",))],
    )
    def test_refused_where_colocate_offloads_its_weights_by_default(self, tmp_path, parse, argv):
        """Only update_weights models get their weights back after an offload, so a frozen judge would lose its own."""
        with pytest.raises(ValueError, match="Detached model 'judge' .* its weights must not be offloaded"):
            self._parse(tmp_path, "--colocate", *argv, parse=parse)
