"""Finds a service pool's HTTP URL by name, for code a pool's Ray handle cannot reach, such as agent functions."""

import json
import os
from argparse import Namespace

from miles.utils.retry_utils import NonRetryableError

# The rollout executor sets it for the agent processes it starts: a JSON object of pool name -> URL.
SERVICE_POOLS_ENV_VAR = "MILES_SERVICE_POOLS"


def service_pool_url(name: str, *, args: Namespace | None = None) -> str:
    """Pool ``name``'s base URL, which takes a typed call as ``POST <url>/call``.

    Reads ``args.service_pool_urls`` when given, else ``MILES_SERVICE_POOLS``, so an agent function without ``args`` in
    a child process finds it too; another host is handed the URL. Like ``model_router_url``, an unknown name raises.
    """
    if args is not None:
        urls = args.service_pool_urls or {}
    else:
        urls = json.loads(os.environ.get(SERVICE_POOLS_ENV_VAR, "{}"))
    if name not in urls:
        # NonRetryableError, so a caller that retries cannot swallow a misnamed pool.
        raise NonRetryableError(f"no service pool {name!r}; the run's pools are {sorted(urls)}")
    return urls[name]
