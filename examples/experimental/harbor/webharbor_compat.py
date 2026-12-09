"""WebHarbor's three Harbor agents, loaded on the Harbor this example installs.

aiming-lab/WebHarbor's ``harbor/agents/webharbor_agents`` was written for Harbor
0.24 (tested at WebHarbor db506e3a). Harbor 0.25 removed the two 0.24 names it
uses: the ``harbor.agents.model_connection`` module, whose
``ModelConnectionSpec(passthrough=True)`` is now a plain ``ModelConnectionSpec()``
in ``harbor.agents.agent_auth_resolution``, and ``ResolvedModelConnection``'s
``base_url`` and ``configured_base_url``, which OpenCodeWebHarbor reads. This
module supplies both from their 0.28 equivalents, then imports WebHarbor's own
source unchanged, so that source stays the reference.

Each class here is WebHarbor's, with ``model_info`` added to its options: Miles
sends that to every agent, and the options models refuse names they do not declare.

Set ``WEBHARBOR_DIR`` to a WebHarbor checkout and name a class here in
``HARBOR_AGENT_IMPORT_PATH``, e.g. ``webharbor_compat:OpenWebRLWebHarbor``, with
``agent_name`` ``openwebrl`` in the data so the matching binding hands it the session.
"""

import importlib
import os
import sys
import types
from pathlib import Path
from typing import Any

from harbor.agents.agent_auth_resolution import ModelConnectionSpec, ResolvedModelConnection
from pydantic import Field, create_model

WORKER_ENV = ("WEBHARBOR_*",)

_LEGACY_CONNECTION_MODULE = "harbor.agents.model_connection"


def _legacy_model_connection_spec(*, passthrough: bool = False, **fields: Any):
    # 0.25 made forwarding the connection env as is what every spec does, so passthrough has no field left.
    return ModelConnectionSpec(**fields)


def _install_harbor_024_names() -> None:
    legacy = types.ModuleType(_LEGACY_CONNECTION_MODULE)
    legacy.ModelConnectionSpec = _legacy_model_connection_spec
    sys.modules.setdefault(_LEGACY_CONNECTION_MODULE, legacy)
    ResolvedModelConnection.configured_base_url = property(lambda c: c.user_supplied_base_url)
    ResolvedModelConnection.base_url = property(lambda c: c.execution_base_url or c.inference_base_url)


def _webharbor_agents_dir() -> Path:
    if not (raw := os.getenv("WEBHARBOR_DIR", "").strip()):
        raise ImportError("set WEBHARBOR_DIR to a checkout of https://github.com/aiming-lab/WebHarbor")
    agents_dir = Path(raw) / "harbor" / "agents"
    if not (agents_dir / "webharbor_agents").is_dir():
        raise ImportError(f"WEBHARBOR_DIR={raw} holds no harbor/agents/webharbor_agents")
    return agents_dir


def _accepting_model_info(agent_cls: type) -> type:
    options = agent_cls.options_model
    if "model_info" not in options.model_fields:
        options = create_model(
            options.__name__,
            __base__=options,
            model_info=(dict[str, Any] | None, Field(default=None, description="Sent by Miles; unused.")),
        )
    return type(agent_cls.__name__, (agent_cls,), {"options_model": options, "__module__": __name__})


_install_harbor_024_names()
if str(agents_dir := _webharbor_agents_dir()) not in sys.path:
    sys.path.insert(0, str(agents_dir))

BrowserUseWebHarbor = _accepting_model_info(importlib.import_module("webharbor_agents.browseruse").BrowserUseWebHarbor)
OpenCodeWebHarbor = _accepting_model_info(
    importlib.import_module("webharbor_agents.opencode_webharbor").OpenCodeWebHarbor
)
OpenWebRLWebHarbor = _accepting_model_info(importlib.import_module("webharbor_agents.openwebrl").OpenWebRLWebHarbor)
