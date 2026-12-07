"""A model-free fixture recipe on counter.html and ``counter_adapter``: replies are ``tap X Y`` or ``done``.

Its agent function takes the sandbox from ``metadata["sandbox"]`` (``SandboxSpec`` fields), so the same recipe
runs on the local provider in the tests and on AgentENV in ``scripted_episode.py``.
"""

import math

from examples.experimental.browser_page.episode import BrowserRecipe, Step, run_browser_episode
from examples.experimental.browser_page.sandbox import SandboxSpec

MOBILE = {"viewport": {"width": 360, "height": 800}, "device_scale_factor": 1, "is_mobile": True, "has_touch": True}


class CounterRecipe(BrowserRecipe):
    max_steps = 6

    def __init__(self, keep_images: int | None = 1):
        self.keep_images = keep_images

    def reset_request(self, metadata: dict) -> dict:
        return {"url": metadata["url"], **MOBILE}

    def parse(self, reply: str) -> Step:
        words = reply.split()
        if words == ["done"]:
            return Step(done=True)
        if len(words) == 3 and words[0] == "tap":
            try:
                x, y = float(words[1]), float(words[2])
            except ValueError:
                x = y = math.nan
            if math.isfinite(x) and math.isfinite(y):
                return Step(actions=({"type": "tap", "x": x, "y": y},))
        return Step(error=f"expected 'tap X Y' or 'done', got {reply[:80]!r}")


async def run(base_url, prompt, request_kwargs, metadata, **kwargs) -> dict:
    recipe = CounterRecipe(keep_images=metadata.get("keep_images", 1))
    spec = SandboxSpec(**metadata["sandbox"])
    return await run_browser_episode(recipe, spec, base_url, prompt, request_kwargs, metadata)
