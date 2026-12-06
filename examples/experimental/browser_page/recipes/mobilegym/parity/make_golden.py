"""Record MobileGym's own GenericAgentV2, MobileGymEnv and Controller.run on a corpus, for the recipe's parity test.

Runs MobileGym's code, not the recipe's: the prompt, the parse of every reply in ``corpus.json``, the page calls each
action's handler makes (``page.evaluate`` answering true), and whole scripted episodes through ``Controller.run``
(stop reason, step count, answer and the messages sent to the model). Needs a MobileGym checkout at the template's
pin and bench_env's requirements (``bench_env/requirements.txt`` plus ``requests``)::

    MOBILEGYM_ROOT=<checkout> python parity/make_golden.py \\
        > tests/fast/examples/experimental/browser_page/recipes/mobilegym/generic_v2_golden.json
"""

import asyncio
import base64
import json
import os
import subprocess
import sys
from enum import Enum
from pathlib import Path

ROOT = Path(os.environ["MOBILEGYM_ROOT"]).resolve()
sys.path.insert(0, str(ROOT))

from bench_env.agent import AgentConfig  # noqa: E402
from bench_env.agent.generic_v2 import GenericAgentV2  # noqa: E402
from bench_env.env import mobile_gym  # noqa: E402
from bench_env.env.base import Observation  # noqa: E402
from bench_env.env.mobile_gym import MobileGymEnv  # noqa: E402
from bench_env.runner import base as runner  # noqa: E402

CORPUS = json.loads((Path(__file__).resolve().parent / "corpus.json").read_text())
SCREENSHOT = b"\xff\xd8 a jpeg"
IMAGE = "data:image/jpeg;base64," + base64.b64encode(SCREENSHOT).decode()


class RecordingPage:
    """The Playwright page calls a handler makes; every ``evaluate`` reports the simulator API present."""

    def __init__(self):
        self.calls: list[list] = []

    async def evaluate(self, expression, arg=None):
        self.calls.append(["evaluate", " ".join(expression.split()), arg])
        return True

    async def wait_for_function(self, expression, timeout=None):
        self.calls.append(["wait_for_function", " ".join(expression.split())])


def make_env() -> tuple[MobileGymEnv, RecordingPage]:
    env = MobileGymEnv(url="http://localhost/", verbose=False)
    page = RecordingPage()
    env._page = page

    async def observation(*, include_state=True):
        return Observation(screenshot_bytes=SCREENSHOT, route={}, state={}, step_idx=env._step_count)

    async def state(*, required_apps=None):
        return {}

    env._get_observation = observation
    env.get_state = state
    return env, page


async def _no_sleep(seconds):
    return None


def parse(reply: str) -> dict:
    agent = GenericAgentV2(llm=None, config=AgentConfig(stream=False))
    try:
        action = agent.parse_response(reply)
    except Exception as e:
        return {"raises": type(e).__name__}
    return {"type": action.action_type.name, "data": action.data}


async def perform(reply: str) -> dict:
    agent = GenericAgentV2(llm=None, config=AgentConfig(stream=False))
    action = agent.parse_response(reply)
    env, page = make_env()
    try:
        await env.step(action)
    except (ValueError, TypeError) as e:
        return {"format_error": type(e).__name__, "calls": page.calls}
    return {"calls": page.calls}


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list[list] = []

    def chat(self, messages, args=None):
        recorded = json.loads(json.dumps(messages).replace(IMAGE, "<image>"))
        assert recorded[0] == {"role": "system", "content": GenericAgentV2.SYSTEM_PROMPT}
        self.requests.append([{"role": "system", "content": "<system_prompt>"}, *recorded[1:]])
        return type("Reply", (), {"content": self.replies.pop(0)})()


class Task:
    id = "demo.Task"
    description = "打开设置"
    apps = []

    def teardown(self, env):
        pass


async def episode(scenario: dict) -> dict:
    env, page = make_env()
    llm = ScriptedLLM(scenario["replies"])
    agent = GenericAgentV2(llm=llm, config=AgentConfig(stream=False))
    initial = Observation(screenshot_bytes=SCREENSHOT, route={}, state={}, step_idx=0)
    result, *_ = await runner.Controller.run(
        env, agent, Task(), initial, max_steps=scenario["max_steps"], loop_threshold=8
    )
    stop = result.stop_reason
    return {
        "stop_reason": stop.name if isinstance(stop, Enum) else stop,
        "steps": result.steps,
        "answer": result.agent_answer,
        "requests": llm.requests,
        "page_calls": page.calls,
    }


async def main() -> None:
    mobile_gym.asyncio.sleep = _no_sleep
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    golden = {
        "mobilegym_commit": commit,
        "system_prompt": GenericAgentV2.SYSTEM_PROMPT,
        "app_name_map": MobileGymEnv.APP_NAME_MAP,
        "task_description": Task.description,
        "replies": [{"reply": reply, "parsed": parse(reply)} for reply in CORPUS["replies"]],
        "actions": [
            {"reply": reply, **(await perform(reply))} for reply in CORPUS["replies"] if "raises" not in parse(reply)
        ],
        "episodes": [{**scenario, **(await episode(scenario))} for scenario in CORPUS["episodes"]],
    }
    json.dump(golden, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    asyncio.run(main())
