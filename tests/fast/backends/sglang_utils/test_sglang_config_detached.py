from __future__ import annotations

import pytest
from tests.fast.backends.sglang_utils.test_sglang_config_engine_kind import _make_args
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from tests.fast.fixtures.sglang_config_fixtures import resolve_sglang_config

_POLICY = "  - name: policy\n    server_groups:\n      - {worker_type: regular, num_gpus: 1}\n"
_RULES = {
    "update_weights": "update_weights must be false",
    "first": "must not be the first model",
    "eval_name": "must not be named eval",
    "offload": "must not be offloaded for the trainer",
}


def _judge(
    *, name: str = "judge", update_weights: str = "false", detached: str | None = "true", kind: str = "text"
) -> str:
    return (
        f"  - name: {name}\n    model_path: /models/judge\n    update_weights: {update_weights}\n"
        + (f"    detached: {detached}\n" if detached is not None else "")
        + f"    server_groups:\n      - {{worker_type: regular, num_gpus: 1, engine_kind: {kind}}}\n"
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

    def test_a_diffusion_model_is_detached_without_saying_so(self, tmp_path):
        cfg = _resolve(tmp_path, _POLICY, _judge(detached=None, kind="diffusion"))
        assert [m.detached for m in cfg.models] == [False, True]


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

    def test_a_detached_model_is_refused_under_colocate_through_the_parser(self, tmp_path):
        """Colocation gives inference only the trainer's GPUs, so every model there is offloaded for the trainer."""
        path = tmp_path / "config.yaml"
        path.write_text("sglang:\n" + _POLICY + _judge())
        with pytest.raises(ValueError, match="Detached model 'judge' .* its GPUs must not be offloaded"):
            parse_fsdp_test_config(
                "--sglang-config", str(path), "--actor-num-gpus-per-node", "2", "--rollout-num-gpus", "2", "--colocate"
            )
