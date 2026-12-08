import dataclasses
import inspect
import pickle

import pytest
import torch
import torch.distributed.fsdp as torch_fsdp
from torch.distributed.fsdp._fully_shard._fsdp_api import MixedPrecisionPolicy as TorchMixedPrecisionPolicy

import miles.backends.torchtitan_utils  # noqa: F401  # runs compat.backport_torch_apis()
from miles.backends.torchtitan_utils import compat

_TORCH_TAKES_OVERRIDE_FN = "param_dtype_override_fn" in {f.name for f in dataclasses.fields(TorchMixedPrecisionPolicy)}


def test_mixed_precision_policy_stays_torchs_class_after_the_backport():
    policy_cls = torch_fsdp.MixedPrecisionPolicy

    assert policy_cls is TorchMixedPrecisionPolicy
    assert policy_cls | None == TorchMixedPrecisionPolicy | None


def test_mixed_precision_policy_takes_the_unset_override_torchtitan_passes():
    policy = torch_fsdp.MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, param_dtype_override_fn=None
    )

    assert isinstance(policy, TorchMixedPrecisionPolicy)
    assert policy == TorchMixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    assert dataclasses.replace(policy, reduce_dtype=None).reduce_dtype is None
    assert pickle.loads(pickle.dumps(policy)) == policy


def test_backport_is_idempotent():
    init = torch_fsdp.MixedPrecisionPolicy.__init__

    compat.backport_torch_apis()

    assert torch_fsdp.MixedPrecisionPolicy.__init__ is init
    assert "param_dtype_override_fn" in inspect.signature(torch_fsdp.MixedPrecisionPolicy).parameters


@pytest.mark.skipif(_TORCH_TAKES_OVERRIDE_FN, reason="torch>=2.15 implements param_dtype_override_fn")
def test_mixed_precision_policy_refuses_a_set_override_before_torch_2_15():
    with pytest.raises(NotImplementedError, match="needs torch>=2.15"):
        torch_fsdp.MixedPrecisionPolicy(param_dtype_override_fn=lambda param: None)
