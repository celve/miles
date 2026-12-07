"""WebHarbor's agents, written for Harbor 0.24, built by the real harbor package through webharbor_compat.

Runs against a stand-in WebHarbor tree that uses the same 0.24 names WebHarbor's agents do, and
against a real checkout too when WEBHARBOR_DIR names one.
"""

import importlib
import os
import sys
import textwrap

import pytest

harbor = pytest.importorskip("harbor")

import harbor_agent_function as haf  # noqa: E402
from harbor.agents.factory import AgentFactory  # noqa: E402

_SESSION_URL = "http://trainer:30000/sessions/s1/v1"
_COMPAT_MODULES = ("webharbor_compat", "webharbor_agents", "openwebrl_runtime")

_STAND_IN_AGENTS = {
    "__init__.py": "",
    "browseruse.py": """
        from harbor.agents.base import BaseAgent
        from harbor.agents.model_connection import ModelConnectionSpec
        from harbor.agents.options import AgentOptions

        class BrowserUseOptions(AgentOptions):
            max_steps: int = 50

        class BrowserUseWebHarbor(BaseAgent):
            options_model = BrowserUseOptions
            MODEL_CONNECTION = ModelConnectionSpec(passthrough=True)

            @staticmethod
            def name():
                return "browseruse-webharbor"

            def version(self):
                return "0.1.0"

            async def setup(self, environment):
                pass

            async def run(self, instruction, environment, context):
                pass
        """,
    "openwebrl.py": """
        from harbor.agents.model_connection import ModelConnectionSpec
        from webharbor_agents.browseruse import BrowserUseOptions, BrowserUseWebHarbor

        class OpenWebRLOptions(BrowserUseOptions):
            temperature: float = 0.6
            top_p: float = 0.95
            top_k: int = 20
            max_response_len: int = 4096
            max_context: int = 32768
            assistant_prefill: str = "auto"

        class OpenWebRLWebHarbor(BrowserUseWebHarbor):
            options_model = OpenWebRLOptions
            MODEL_CONNECTION = ModelConnectionSpec(passthrough=True)

            @staticmethod
            def name():
                return "openwebrl"
        """,
    "opencode_webharbor.py": """
        from harbor.agents.installed.opencode import OpenCode, OpenCodeOptions

        class OpenCodeWebHarborOptions(OpenCodeOptions):
            last_k: int = 3

        class OpenCodeWebHarbor(OpenCode):
            options_model = OpenCodeWebHarborOptions

            @staticmethod
            def name():
                return "opencode-webharbor"

            def endpoint(self):
                conn = self.model_connection
                return conn.configured_base_url or conn.base_url or conn.env.get("OPENAI_BASE_URL")
        """,
}


def _stand_in_checkout(root):
    package = root / "harbor" / "agents" / "webharbor_agents"
    package.mkdir(parents=True)
    for name, source in _STAND_IN_AGENTS.items():
        (package / name).write_text(textwrap.dedent(source))
    return root


def _drop_compat_modules():
    return {name: sys.modules.pop(name) for name in list(sys.modules) if name.startswith(_COMPAT_MODULES)}


@pytest.fixture(params=["stand-in", "checkout"])
def webharbor(request, tmp_path, monkeypatch):
    if request.param == "checkout":
        if not os.environ.get("WEBHARBOR_DIR"):
            pytest.skip("set WEBHARBOR_DIR to a WebHarbor checkout to build its agents")
    else:
        monkeypatch.setenv("WEBHARBOR_DIR", str(_stand_in_checkout(tmp_path / "WebHarbor")))
    monkeypatch.setattr(sys, "path", list(sys.path))
    saved = _drop_compat_modules()
    yield importlib.import_module("webharbor_compat")
    _drop_compat_modules()
    sys.modules.update(saved)


@pytest.fixture
def tasks_dir(tmp_path, monkeypatch):
    (tmp_path / "tasks" / "task-1").mkdir(parents=True)
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(tmp_path / "tasks"))
    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2b")
    monkeypatch.delenv("HARBOR_AGENT_KWARGS", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    return tmp_path


def _agent(tmp_path, monkeypatch, agent_name, class_name):
    monkeypatch.setenv("HARBOR_AGENT_IMPORT_PATH", f"webharbor_compat:{class_name}")
    cfg = haf.build_trial_config(
        {"instance_id": "task-1", "agent_name": agent_name, "max_seq_len": 4096},
        _SESSION_URL,
        {"temperature": 0.8, "max_tokens": 512},
    )
    return AgentFactory.create_agent_from_config(cfg.agent, logs_dir=tmp_path / "logs")


@pytest.mark.parametrize(
    ("agent_name", "class_name"),
    [("openwebrl", "OpenWebRLWebHarbor"), ("browseruse-webharbor", "BrowserUseWebHarbor")],
)
def test_each_bound_agent_is_built_with_the_session_as_its_endpoint(
    webharbor, tasks_dir, monkeypatch, agent_name, class_name
):
    agent = _agent(tasks_dir, monkeypatch, agent_name, class_name)

    assert agent.name() == agent_name
    assert agent.model_connection.env["OPENAI_BASE_URL"] == _SESSION_URL
    assert agent.model_connection.env["OPENAI_API_KEY"] == "dummy"


def test_openwebrl_takes_the_requests_sampling(webharbor, tasks_dir, monkeypatch):
    options = _agent(tasks_dir, monkeypatch, "openwebrl", "OpenWebRLWebHarbor").options

    assert options.temperature == 0.8
    assert options.max_context == 4096
    assert options.assistant_prefill == "none"


def test_opencode_webharbor_finds_the_endpoint_under_its_024_names(webharbor, tasks_dir, monkeypatch):
    agent = _agent(tasks_dir, monkeypatch, "opencode", "OpenCodeWebHarbor")
    connection = agent.model_connection

    assert agent.name() == "opencode-webharbor"
    assert connection.configured_base_url == connection.base_url == _SESSION_URL


def test_without_a_checkout_the_module_names_the_variable(tasks_dir, monkeypatch):
    monkeypatch.delenv("WEBHARBOR_DIR", raising=False)
    saved = _drop_compat_modules()
    try:
        with pytest.raises(ImportError, match="WEBHARBOR_DIR"):
            importlib.import_module("webharbor_compat")
    finally:
        _drop_compat_modules()
        sys.modules.update(saved)
