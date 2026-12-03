import json
import os

import pytest
from tests.fast.fixtures.hook_consumer_fixtures import _hook
from tests.fast.ray.rollout.conftest import make_rollout_config

from miles.ray.rollout.rollout_executor import RolloutExecutor
from miles.rollout.generate_utils.model_routers import MODEL_ROUTERS_ENV_VAR
from miles.utils import object_store
from miles.utils.function_registry import function_registry
from miles.utils.media_refs import SHARED_MEDIA_DIR_ENV_VAR


class _SourceBuilt(Exception):
    pass


async def test_executor_init_exports_routers_and_media_dir_before_any_agent_runs(monkeypatch, tmp_path):
    """Agent processes the executor starts inherit its environment, so init writes what they look models up in."""
    for name in (MODEL_ROUTERS_ENV_VAR, SHARED_MEDIA_DIR_ENV_VAR):
        monkeypatch.setenv(name, "stale")
    hook = _hook()
    args = make_rollout_config(
        debug_train_only=True,
        data_source_path=hook,
        object_store_backend="ray",
        use_wandb=False,
        use_mlflow=False,
        sglang_model_routers={"policy": ("10.0.0.1", 30000), "painter": ("10.0.0.2", 30001)},
        shared_media_dir=str(tmp_path),
    )
    monkeypatch.setattr(object_store, "_INSTANCE", None)
    executor = RolloutExecutor(
        args=args, router_providers=[], session_server_provider=None, inference_controller_provider=object()
    )
    seen = {}

    def source(view) -> None:
        seen.update({name: os.environ[name] for name in (MODEL_ROUTERS_ENV_VAR, SHARED_MEDIA_DIR_ENV_VAR)})
        raise _SourceBuilt

    with function_registry.temporary(hook.path, source), pytest.raises(_SourceBuilt):
        await executor.init()

    assert json.loads(seen[MODEL_ROUTERS_ENV_VAR]) == {
        "policy": "http://10.0.0.1:30000",
        "painter": "http://10.0.0.2:30001",
    }
    assert seen[SHARED_MEDIA_DIR_ENV_VAR] == str(tmp_path)
