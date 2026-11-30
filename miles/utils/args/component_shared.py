import argparse
from typing import ClassVar

from miles.backends.sglang_utils.sglang_config import SglangConfig
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.args.configs.sglang_client import SglangClientConfig
from miles.utils.args.schema import BaseConfig


class SglangFieldsConfig(SglangClientConfig):
    sglang: SglangConfig

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        SglangConfig.add_arguments(parser)
        # required whenever expert projections are LoRA targets, inert otherwise
        # (sglang's own default is False)
        parser.set_defaults(sglang_lora_use_virtual_experts=True)


class RewardPoolFieldsConfig(BaseConfig):
    _mutable_fields: ClassVar[frozenset[str]] = frozenset({"service_pool_urls"})

    reward_pools: list[RewardPoolConfig] = []
    # Each pool's URL on the rollout executor's HTTP front, keyed by pool name; set once the front is up.
    service_pool_urls: dict[str, str] | None = None
