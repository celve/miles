"""Finds the router of a model that ``--sglang-config`` names, for clients of frozen models."""

import json
import os
from argparse import Namespace

from miles.utils.http_utils import wrap_ipv6
from miles.utils.retry_utils import NonRetryableError

# The rollout executor sets it for the agent processes it starts: a JSON object of model name -> router URL.
MODEL_ROUTERS_ENV_VAR = "MILES_MODEL_ROUTERS"


def model_router_url(args: Namespace, model_name: str) -> str:
    """The base URL of ``model_name``'s router; unlike ``get_model_url``, an unknown name never means the policy's."""
    return _lookup(_router_urls(args), model_name)


def agent_model_router_url(model_name: str) -> str:
    """``model_router_url`` for an agent function, which has no ``args``, also in a child process of its own.

    Reads ``MILES_MODEL_ROUTERS``, which ``export_model_routers`` sets; a process on another host must be handed it.
    """
    return _lookup(json.loads(os.environ.get(MODEL_ROUTERS_ENV_VAR, "{}")), model_name)


def export_model_routers(args: Namespace) -> None:
    """Put every model's router URL in this process's environment, which the agent processes it starts inherit."""
    os.environ[MODEL_ROUTERS_ENV_VAR] = json.dumps(_router_urls(args))


def _router_urls(args: Namespace) -> dict[str, str]:
    routers = args.sglang_model_routers or {}
    return {name: f"http://{wrap_ipv6(host)}:{port}" for name, (host, port) in routers.items()}


def _lookup(urls: dict[str, str], model_name: str) -> str:
    if model_name not in urls:
        # NonRetryableError, so a reward function that builds its client cannot swallow a misnamed model.
        raise NonRetryableError(f"no router for model {model_name!r}; the run's models are {sorted(urls)}")
    return urls[model_name]
