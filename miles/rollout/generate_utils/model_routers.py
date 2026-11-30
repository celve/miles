"""Finds the router of a model that ``--sglang-config`` names, for clients of frozen models."""

from argparse import Namespace

from miles.utils.http_utils import wrap_ipv6
from miles.utils.retry_utils import NonRetryableError


def model_router_url(args: Namespace, model_name: str) -> str:
    """The base URL of ``model_name``'s router; unlike ``get_model_url``, an unknown name never means the policy's."""
    routers = args.sglang_model_routers or {}
    if model_name not in routers:
        # NonRetryableError, so a reward function that builds its client cannot swallow a misnamed model.
        raise NonRetryableError(f"no router for model {model_name!r}; the run's models are {sorted(routers)}")
    host, port = routers[model_name]
    return f"http://{wrap_ipv6(host)}:{port}"
