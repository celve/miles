"""MobileGym as a Miles agent function: GenericAgentV2's prompt and parser, and bench_env's runner, on the browser-page loop.

``--custom-agent-function-path examples.experimental.browser_page.recipes.mobilegym.mobilegym_agent.run`` with a
prompt of ``[{"role": "system", "content": SYSTEM_PROMPT}]`` (``dataset_row``) and ``metadata["task"]`` a record of
``tasks/*.jsonl``. One call is one episode in one ``mobilegym`` sandbox, as ``BaseRunner.run_episode`` runs it:

- the user turn is the screenshot (JPEG q80, 1080x2400) and ``[任务]\\n<instruction>`` or ``[Step n]``; earlier turns
  keep their text and the model's replies but lose the screenshot, so on a v2 session each step is its own sample;
- a reply is parsed as ``GenericAgentV2`` does (``mobilegym_policy``); the actions run through ``/evaluate`` with
  ``MobileGymEnv``'s own scripts, then wait ``0.8 * U(0.5, 1.125)`` s as it does;
- the episode stops on COMPLETE or ABORT (an unreadable reply is an ABORT), FORMAT_ERROR, the same action 8 times
  running (REPETITIVE_LOOP, not executed) or the task's step limit (MAX_STEPS), and ``/task/reward`` scores it.

``MOBILEGYM_TEMPLATE`` names the sandbox template (default: ``mobilegym_template.alias()``), and
``MOBILEGYM_MAX_SANDBOXES`` caps the episodes holding a sandbox slot at once across the rollout (default 96), over-sampling
included.
"""

import argparse
import asyncio
import base64
import io
import json
import os
import random
from collections import deque
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from examples.experimental.browser_page.episode import (
    BrowserRecipe,
    EpisodeLog,
    Observation,
    Step,
    run_browser_episode,
)
from examples.experimental.browser_page.page_client import PageClient, PageError
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_adapter, mobilegym_template
from examples.experimental.browser_page.recipes.mobilegym.mobilegym_policy import (
    DEVICE_SCALE_FACTOR,
    LOOP_THRESHOLD,
    PHYSICAL_ACTIONS,
    SYSTEM_PROMPT,
    FormatError,
    MobileAction,
    app_id,
    check_points,
    parse_reply,
    to_css,
    to_physical,
    user_text,
)
from examples.experimental.browser_page.sandbox import SandboxSpec
from PIL import Image

from miles.rollout.agentic.credentials import resolve_provider_api_key

TEMPLATE_ENV = "MOBILEGYM_TEMPLATE"
MAX_SANDBOXES_ENV = "MOBILEGYM_MAX_SANDBOXES"
# MobileGym's env_pool_size; AgentENV held 128 browser-page sandboxes as headroom
DEFAULT_MAX_SANDBOXES = 96
TASKS_DIR = Path(__file__).resolve().parent / "tasks"
# the cookbook's RuntimeConfig.delay_after_action, jittered by MobileGymEnv.step
DELAY_AFTER_ACTION_S = 0.8
JPEG_QUALITY = 80
OPEN_APP_TIMEOUT_MS = 60_000
# WORKER_ENV: what an agent worker forwards to this module's calls
WORKER_ENV = (TEMPLATE_ENV, MAX_SANDBOXES_ENV, "BROWSER_PAGE_*")

# MobileGymEnv's page scripts at the pinned commit; the parity test compares them whitespace-insensitively
TAP_JS = "({x,y}) => { if (window.__SIM_INPUT__?.tap) { window.__SIM_INPUT__.tap(x,y); return true; } return false; }"
DOUBLE_TAP_JS = (
    "({x,y}) => { if (window.__SIM_INPUT__?.doubleTap) { window.__SIM_INPUT__.doubleTap(x,y); return true; } "
    "return false; }"
)
LONG_PRESS_JS = (
    "async ({x,y,d}) => { if (window.__SIM_INPUT__?.longPress) { await window.__SIM_INPUT__.longPress(x,y,d); "
    "return true; } return false; }"
)
LONG_PRESS_FALLBACK_JS = """async ({x,y,d}) => {
    const t = document.elementFromPoint(x,y) || document.body;
    t.dispatchEvent(new PointerEvent("pointerdown", {bubbles:true, clientX:x, clientY:y}));
    await new Promise(r => setTimeout(r, d));
    t.dispatchEvent(new PointerEvent("pointerup", {bubbles:true, clientX:x, clientY:y}));
}"""
TYPE_JS = (
    "async ({t, clear}) => { if (window.__SIM_INPUT__?.type) { await window.__SIM_INPUT__.type(t, {clear}); "
    "return true; } return false; }"
)
SWIPE_JS = """async ({sx,sy,ex,ey,d}) => {
    if (window.__SIM_INPUT__?.swipe) { await window.__SIM_INPUT__.swipe({x:sx,y:sy},{x:ex,y:ey},{ms:d}); return true; }
    return false;
}"""
DRAG_JS = """async ({sx,sy,ex,ey,d}) => {
    if (window.__SIM_INPUT__?.drag) { await window.__SIM_INPUT__.drag({x:sx,y:sy},{x:ex,y:ey},{ms:d}); return true; }
    return false;
}"""
BACK_JS = """() => {
    if (window.__OS__?.handleBack) { window.__OS__.handleBack(); return; }
    history.back();
}"""
HOME_JS = """() => {
    if (window.__OS__?.goHome) { window.__OS__.goHome(); return true; }
    return false;
}"""
RECENT_JS = """() => {
    if (window.__SIM_INPUT__?.recent) { window.__SIM_INPUT__.recent(); return; }
    if (window.__OS__?.showRecents) { window.__OS__.showRecents(); }
}"""
ENTER_JS = """() => {
    if (window.__SIM_INPUT__?.enter) { window.__SIM_INPUT__.enter(); return; }
    const el = document.activeElement || document.body;
    el.dispatchEvent(new KeyboardEvent('keydown', {key:'Enter',code:'Enter',bubbles:true,cancelable:true}));
    el.dispatchEvent(new KeyboardEvent('keyup', {key:'Enter',code:'Enter',bubbles:true,cancelable:true}));
}"""
# _open_app's two Playwright wait_for_function calls, in the page: a missing __OS__.openApp throws, a slow route does not
OPEN_APP_JS = """async ({a, t}) => {
    const until = async (ready) => {
        const end = performance.now() + t;
        while (!ready()) {
            if (performance.now() > end) return false;
            await new Promise(r => setTimeout(r, 100));
        }
        return true;
    };
    if (!(await until(() => Boolean(window.__OS__?.openApp)))) throw new Error(`__OS__.openApp not ready in ${t} ms`);
    window.__OS__.openApp(a);
    return await until(() => Boolean(window.__OS__?.getAppRoute?.()?.app));
}"""


class MobileGymRecipe(BrowserRecipe):
    """One episode's state: bench_env's ``Controller.run`` bookkeeping around ``GenericAgentV2``."""

    keep_images = 1
    omitted_image_text = None

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.instruction = ""
        self.steps = 0
        self.answer: str | None = None
        self.stop_reason: str | None = None
        self._recent: deque[str] = deque(maxlen=LOOP_THRESHOLD)

    def reset_request(self, metadata: dict) -> dict:
        return {"url": mobilegym_adapter.APP_URL, **mobilegym_adapter.DEVICE}

    def task(self, metadata: dict) -> dict:
        return mobilegym_adapter.task_record(metadata.get("task"))

    def start(self, task_info: dict | None) -> None:
        self.instruction = task_info["instruction"]
        self.max_steps = int(task_info["max_steps"])

    def observation_message(self, observation: Observation) -> dict:
        return {
            "role": "user",
            "content": [
                jpeg_part(observation.screenshot),
                {"type": "text", "text": user_text(observation.step, self.instruction)},
            ],
        }

    def parse(self, reply: str) -> Step:
        """One ``Controller.run`` iteration up to ``env.step``: loop check, then the action's points, then a stop."""
        self.steps += 1
        try:
            action = parse_reply(reply)
        except FormatError as e:
            return self._stop("FORMAT_ERROR", str(e))
        self._recent.append(action.fingerprint)
        if len(self._recent) == LOOP_THRESHOLD and len(set(self._recent)) == 1:
            return self._stop("REPETITIVE_LOOP")
        try:
            check_points(action)
        except FormatError as e:
            return self._stop("FORMAT_ERROR", str(e))
        if action.type == "ANSWER":
            self.answer = str(action.data.get("value", ""))
        if action.type in ("COMPLETE", "ABORT"):
            unreadable = action.type == "ABORT" and action.data.get("value") in ("empty_response", "invalid_json")
            return self._stop(action.type, action.data["value"] if unreadable else None)
        return Step(actions=({"type": action.type, "data": action.data},))

    async def execute(self, page: PageClient, action: dict) -> dict:
        await perform(page, MobileAction(action["type"], action["data"]))
        if action["type"] in PHYSICAL_ACTIONS:
            await asyncio.sleep(DELAY_AFTER_ACTION_S * self.rng.uniform(0.5, 1.125))
        return {}

    async def reward(self, page: PageClient, task: dict, log: EpisodeLog) -> dict:
        episode = {"stop_reason": self.stop_reason or "MAX_STEPS", "steps": self.steps, "answer": self.answer}
        report = await page.task_reward({**task, "episode": episode})
        return {**report, "episode": episode}

    def _stop(self, stop_reason: str, error: str | None = None) -> Step:
        self.stop_reason = stop_reason
        return Step(done=True, error=error)


async def perform(page: PageClient, action: MobileAction) -> None:
    """``MobileGymEnv``'s handler for *action*, through the page server; NOOP, ANSWER and the stops send nothing."""
    data = action.data
    if action.type in ("CLICK", "DOUBLE_TAP"):
        x, y = to_css(*to_physical(data.get("point")))
        await (_tap(page, x, y) if action.type == "CLICK" else _double_tap(page, x, y))
    elif action.type == "LONG_PRESS":
        x, y = to_css(*to_physical(data.get("point")))
        arg = {"x": x, "y": y, "d": 800}
        try:
            await page.evaluate(LONG_PRESS_JS, arg)
        except PageError:
            await page.evaluate(LONG_PRESS_FALLBACK_JS, arg)
    elif action.type == "TYPE":
        if data.get("point"):
            await _tap(page, *to_css(*to_physical(data["point"])), delay_s=0.1)
        await _type_text(page, str(data.get("value", "")), clear=bool(data.get("clear", False)))
    elif action.type in ("SWIPE", "DRAG"):
        await _swipe(
            page, to_physical(data.get("point1")), to_physical(data.get("point2")), drag=action.type == "DRAG"
        )
    elif action.type in ("BACK", "RECENT", "ENTER"):
        script = {"BACK": BACK_JS, "RECENT": RECENT_JS, "ENTER": ENTER_JS}[action.type]
        try:
            await page.evaluate(script)
        except PageError:
            pass
    elif action.type == "HOME":
        try:
            used = await page.evaluate(HOME_JS)
        except PageError:
            used = False
        if not used:
            await page.action({"type": "navigate", "url": mobilegym_adapter.APP_URL})
    elif action.type == "WAIT":
        await asyncio.sleep(max(0.0, float(data.get("value", 1.0))))
    elif action.type == "AWAKE":
        await _open_app(page, str(data.get("value", "")).strip())


async def _tap(page: PageClient, x: float, y: float, delay_s: float | None = None) -> None:
    if not await _try_evaluate(page, TAP_JS, {"x": x, "y": y}):
        await page.action({"type": "tap", "x": x, "y": y})
    if delay_s is not None:
        await asyncio.sleep(delay_s)


async def _double_tap(page: PageClient, x: float, y: float) -> None:
    if not await _try_evaluate(page, DOUBLE_TAP_JS, {"x": x, "y": y}):
        await page.action({"type": "tap", "x": x, "y": y})
        await asyncio.sleep(0.1)
        await page.action({"type": "tap", "x": x, "y": y})


async def _type_text(page: PageClient, text: str, *, clear: bool) -> None:
    if await _try_evaluate(page, TYPE_JS, {"t": text, "clear": clear}):
        return
    if clear:
        await page.action({"type": "key", "key": "Control+a"})
        await page.action({"type": "key", "key": "Backspace"})
    if text:
        await page.action({"type": "type", "text": text})


async def _swipe(page: PageClient, start: tuple[float, float], end: tuple[float, float], *, drag: bool) -> None:
    """``_swipe``/``_drag``: the simulator's gesture in CSS pixels, else a touch swipe (MobileGym's fallback is a mouse drag)."""
    (x1, y1), (x2, y2) = start, end
    arg = {
        "sx": x1 / DEVICE_SCALE_FACTOR,
        "sy": y1 / DEVICE_SCALE_FACTOR,
        "ex": x2 / DEVICE_SCALE_FACTOR,
        "ey": y2 / DEVICE_SCALE_FACTOR,
        "d": 400,
    }
    if await _try_evaluate(page, DRAG_JS if drag else SWIPE_JS, arg):
        return
    (cx1, cy1), (cx2, cy2) = to_css(x1, y1), to_css(x2, y2)
    await page.action({"type": "swipe", "x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2, "duration_ms": 400})


async def _open_app(page: PageClient, name: str) -> None:
    if not name or (target := app_id(name)) is None:
        return
    # both of the page's waits, plus the request itself
    await page.evaluate(
        OPEN_APP_JS, {"a": target, "t": OPEN_APP_TIMEOUT_MS}, timeout_ms=2 * OPEN_APP_TIMEOUT_MS + 5_000
    )


async def _try_evaluate(page: PageClient, script: str, arg: dict) -> bool:
    """MobileGym's ``try: used = evaluate(...)``: a script that throws counts as not used."""
    try:
        return bool(await page.evaluate(script, arg))
    except PageError:
        return False


def jpeg_part(png: bytes) -> dict:
    """The screenshot as MobileGym sends it: ``page.screenshot(type="jpeg", quality=80)``, here re-encoded from PNG."""
    buffer = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()},
    }


def dataset_row(record: dict) -> dict:
    """A Miles prompt-data row for one task record: the system prompt, and the record as ``metadata["task"]``.

    *record* is a ``tasks/*.jsonl`` record, or a CUA synthesis ``TaskRecord`` as its runner emits it, whose ``native``
    field is that task record.
    """
    task = record["native"] if isinstance(record.get("native"), dict) and "schema_version" in record else record
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}],
        "metadata": {"task": mobilegym_adapter.task_record(task)},
    }


def sandbox_spec() -> SandboxSpec:
    return SandboxSpec(
        template=os.environ.get(TEMPLATE_ENV) or mobilegym_template.alias(),
        max_live=max_sandboxes(os.environ.get(MAX_SANDBOXES_ENV) or str(DEFAULT_MAX_SANDBOXES)),
        metadata={"recipe": "mobilegym"},
    )


def max_sandboxes(value: str) -> int:
    try:
        limit = int(value)
    except ValueError:
        limit = 0
    if limit < 1:
        raise ValueError(f"{MAX_SANDBOXES_ENV} must be a positive integer, got {value!r}")
    return limit


async def run(base_url, prompt, request_kwargs, metadata, headers: dict | None = None, **kwargs) -> dict:
    """The agent function; *headers* (an endpoint's ``Authorization``) are for ``evaluate.py``, not a Miles session."""
    recipe, spec = MobileGymRecipe(), sandbox_spec()
    return await run_browser_episode(recipe, spec, base_url, prompt, request_kwargs, metadata, headers=headers)


async def reward_func(args, samples, **kwargs):
    """The episode's reward, which ``run`` returned into each sample's metadata."""
    if isinstance(samples, list):
        return [sample.metadata.get("reward", 0.0) for sample in samples]
    return samples.metadata.get("reward", 0.0)


async def preflight(args) -> None:
    """Fail the launch, not every sample, when this host cannot open a MobileGym sandbox."""
    spec = sandbox_spec()
    try:
        version("e2b")
    except PackageNotFoundError as e:
        raise RuntimeError(
            "the MobileGym recipe opens AgentENV sandboxes with the e2b SDK: pip install 'e2b>=2.12'"
        ) from e
    from e2b import AsyncTemplate

    api_opts = {"api_key": resolve_provider_api_key("E2B_API_KEY", "E2B_API_KEY_FILE", "~/.config/e2b/api_key")}
    template = spec.template
    if not await AsyncTemplate.alias_exists(template, **api_opts):
        raise RuntimeError(
            f"no sandbox template {template!r} on {os.environ.get('E2B_API_URL', 'E2B')}: build it with "
            "python examples/experimental/browser_page/recipes/mobilegym/mobilegym_template.py"
        )


def write_data(out_dir: str, tasks: Path | None = None) -> None:
    """Task records as Miles prompt data (``dataset_row``) under *out_dir*: ``tasks/{train,test}.jsonl``, or *tasks*,
    another file of them, such as the CUA synthesis runner's ``admitted.jsonl``, written under its own name."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    sources = [Path(tasks)] if tasks else [TASKS_DIR / f"{split}.jsonl" for split in ("train", "test")]
    for source in sources:
        records = [json.loads(line) for line in source.read_text().splitlines() if line]
        with open(Path(out_dir) / source.name, "w") as f:
            f.writelines(json.dumps(dataset_row(record), ensure_ascii=False) + "\n" for record in records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write MobileGym task records as Miles prompt data.")
    parser.add_argument("--write-data", required=True, metavar="DIR")
    parser.add_argument("--tasks", type=Path, default=None, help="a task JSONL file instead of tasks/{train,test}")
    args = parser.parse_args()
    write_data(args.write_data, args.tasks)
