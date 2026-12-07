"""The generic browser-page episode: a recipe drives a page in a sandbox through Miles' agent-function contract.

A recipe's agent function opens one episode per call::

    RECIPE = MyRecipe()
    SPEC = SandboxSpec(template="my-recipe-<digest>")

    async def run(base_url, prompt, request_kwargs, metadata, **kwargs):
        return await run_browser_episode(RECIPE, SPEC, base_url, prompt, request_kwargs, metadata)

The loop resets the page and the task, then per step takes a screenshot, sends the recipe's message with it to the
session URL, parses the reply into actions and sends them, until the recipe says done or the step cap; then it
asks the recipe for the reward. Failures the policy cannot cause raise ``InfraAbort``; see the README.
"""

import asyncio
import base64
import logging
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from examples.experimental.browser_page.page_client import PageClient, PageError
from examples.experimental.browser_page.sandbox import SandboxSpec, open_sandbox

from miles.rollout.agentic.errors import InfraAbort

logger = logging.getLogger(__name__)

OMITTED_IMAGE_TEXT = "(earlier screenshot omitted)"
# the 400 body of a request past the model's context: SGLang's two length checks, vLLM's and OpenAI's wording and code
_CONTEXT_REFUSAL = re.compile(r"(model's|maximum) context length|context_length_exceeded", re.IGNORECASE)


@dataclass(frozen=True)
class Step:
    """What the recipe's parser made of one model reply."""

    actions: tuple[dict, ...] = ()
    done: bool = False
    # why the reply could not be parsed, if it could not; the next observation carries it back to the recipe
    error: str | None = None


@dataclass(frozen=True)
class Observation:
    step: int
    screenshot: bytes
    url: str
    title: str
    previous: Step | None = None
    action_errors: tuple[PageError, ...] = ()


@dataclass
class EpisodeLog:
    steps: int = 0
    actions: int = 0
    action_errors: int = 0
    parse_errors: int = 0
    end: str = "max_steps"
    awaiting_model: bool = False
    timings: dict[str, float] = field(default_factory=dict)


class BrowserRecipe:
    """A recipe's side of the episode. ``reset_request`` and ``parse`` have no default."""

    max_steps: int = 20
    # image-history policy: send only the last N screenshots, replacing earlier ones with a text part; None keeps all
    keep_images: int | None = 1
    # the text part that replaces a dropped screenshot; None drops the image part with nothing in its place
    omitted_image_text: str | None = OMITTED_IMAGE_TEXT
    # wall clock for the steps; past it the episode ends with reward 0, which the policy can cause by stalling
    step_budget_s: float = 1800.0

    def reset_request(self, metadata: dict) -> dict:
        """The ``POST /reset`` body: the app's URL and the device."""
        raise NotImplementedError

    def task(self, metadata: dict) -> Any:
        """The task sent to the adapter's ``reset_task`` and ``reward``; None skips ``/task/reset``."""
        return metadata.get("task")

    def start(self, task_info: dict | None) -> None:
        """Called once the page and task are reset, with ``/task/reset``'s answer (None without a task)."""

    def observation_message(self, observation: Observation) -> dict:
        """The user turn that shows the model the page; the first one follows the sample's prompt."""
        text = f"Step {observation.step}. Page: {observation.title} ({observation.url})"
        if observation.previous is not None and observation.previous.error:
            text += f"\nYour last reply could not be parsed: {observation.previous.error}"
        for error in observation.action_errors:
            text += f"\nAn action was rejected: {error}"
        return {"role": "user", "content": [image_part(observation.screenshot), {"type": "text", "text": text}]}

    def parse(self, reply: str) -> Step:
        raise NotImplementedError

    async def execute(self, page: PageClient, action: dict) -> dict:
        """Send one of a ``Step``'s actions and return the page's ``{"url", "title"}``; a ``PageError`` is the policy's."""
        return await page.action(action)

    async def reward(self, page: PageClient, task: Any, log: EpisodeLog) -> dict:
        """``{"reward": float, ...}``; by default the adapter's ``/task/reward``."""
        return await page.task_reward(task)


def image_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def trim_images(messages: list[dict], keep: int | None, placeholder: str | None = OMITTED_IMAGE_TEXT) -> list[dict]:
    """The messages with every image part but the last *keep* replaced by *placeholder*, or removed when it is None.

    The input is not changed."""
    if keep is None:
        return messages
    if keep < 1:
        raise ValueError(f"keep_images must be at least 1 or None, got {keep}")
    positions = [
        (i, j)
        for i, message in enumerate(messages)
        if isinstance(message.get("content"), list)
        for j, part in enumerate(message["content"])
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    dropped = set(positions[:-keep])
    if not dropped:
        return messages
    trimmed = []
    for i, message in enumerate(messages):
        if not any(i == m for m, _ in dropped):
            trimmed.append(message)
            continue
        content = []
        for j, part in enumerate(message["content"]):
            if (i, j) not in dropped:
                content.append(part)
            elif placeholder is not None:
                content.append({"type": "text", "text": placeholder})
        trimmed.append({**message, "content": content})
    return trimmed


async def run_browser_episode(
    recipe: BrowserRecipe,
    spec: SandboxSpec,
    base_url: str,
    prompt: Any,
    request_kwargs: dict | None,
    metadata: dict | None,
    *,
    headers: dict[str, str] | None = None,
) -> dict:
    """One episode, for an agent function to return: ``{"reward", "exit_status", "browser_page": {...}}``.

    *headers* go with every chat request, such as an endpoint's ``Authorization``; a Miles session needs none."""
    metadata = metadata or {}
    log = EpisodeLog()
    task = recipe.task(metadata)
    async with (
        open_sandbox(spec) as page,
        httpx.AsyncClient(base_url=base_url, timeout=None, headers=headers) as policy,
    ):
        first = await _setup(recipe, page, task, metadata, log)
        start = time.monotonic()
        try:
            async with asyncio.timeout(recipe.step_budget_s):
                await _steps(recipe, page, policy, list(_messages(prompt)), request_kwargs or {}, first, log)
        except TimeoutError as e:
            # a reply is bounded by max_tokens, so a model call the budget outlasts is the endpoint stalling
            if log.awaiting_model:
                raise InfraAbort("ModelCallFailed", f"no reply within the {recipe.step_budget_s} s step budget") from e
            log.end = "timeout"
        log.timings["steps_s"] = round(time.monotonic() - start, 3)
        if log.end in ("timeout", "model_refused"):
            return _result(0.0, log, {})
        report = await _outside_policy("reward", recipe.reward(page, task, log))
    return _result(report["reward"], log, report)


async def _setup(recipe: BrowserRecipe, page: PageClient, task: Any, metadata: dict, log: EpisodeLog) -> Observation:
    start = time.monotonic()
    info = await _outside_policy("reset", page.reset(recipe.reset_request(metadata)))
    task_info = None if task is None else await _outside_policy("task reset", page.task_reset(task))
    recipe.start(task_info)
    log.timings["reset_s"] = round(time.monotonic() - start, 3)
    return await _observe(page, step=0, info=info)


async def _steps(
    recipe: BrowserRecipe,
    page: PageClient,
    policy: httpx.AsyncClient,
    messages: list[dict],
    request_kwargs: dict,
    observation: Observation,
    log: EpisodeLog,
) -> None:
    for step in range(recipe.max_steps):
        messages.append(recipe.observation_message(observation))
        request = trim_images(messages, recipe.keep_images, recipe.omitted_image_text)
        log.awaiting_model = True
        reply = await _chat(policy, request, request_kwargs, first=step == 0)
        log.awaiting_model = False
        if reply is None:
            log.end = "model_refused"
            return
        messages.append(reply)
        parsed = recipe.parse(reply.get("content") or "")
        log.steps = step + 1
        log.parse_errors += parsed.error is not None
        info, errors = {"url": observation.url, "title": observation.title}, []
        for action in parsed.actions:
            log.actions += 1
            try:
                info = await recipe.execute(page, action)
            except PageError as e:
                errors.append(e)
        log.action_errors += len(errors)
        if parsed.done:
            log.end = "done"
            return
        if step + 1 == recipe.max_steps:
            return
        observation = await _observe(page, step=step + 1, info=info)
        observation = replace(observation, previous=parsed, action_errors=tuple(errors))


async def _observe(page: PageClient, *, step: int, info: dict) -> Observation:
    """The screenshot, with the URL and title the last reset or action reported."""
    screenshot = await _outside_policy("screenshot", page.screenshot())
    return Observation(step=step, screenshot=screenshot, url=info.get("url", ""), title=info.get("title", ""))


async def _chat(policy: httpx.AsyncClient, messages: list[dict], request_kwargs: dict, *, first: bool) -> dict | None:
    """The assistant message, or None when the session refused the request, which is the policy's outcome.

    A refusal is a 400 whose body says the request outgrew the model's context, after the episode's first turn; any other
    4xx, or any 4xx before the policy has written anything, aborts the episode like a 5xx."""
    try:
        response = await policy.post(
            "/v1/chat/completions", json={"model": "default", "messages": messages, **request_kwargs}
        )
    except httpx.HTTPError as e:
        raise InfraAbort("ModelCallFailed", f"chat request: {e!r}") from e
    if response.status_code == 400 and not first and _CONTEXT_REFUSAL.search(response.text):
        logger.info(f"session refused a turn with {response.status_code}: {response.text[:300]}")
        return None
    if response.status_code != 200:
        raise InfraAbort("ModelCallFailed", f"chat request: {response.status_code} {response.text[:300]}")
    try:
        message = response.json()["choices"][0]["message"]
        return {k: v for k, v in message.items() if v is not None}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        raise InfraAbort("ModelCallFailed", f"chat reply has no message: {response.text[:300]}") from e


async def _outside_policy(what: str, call):
    """Await a request the policy did not make: a ``PageError`` here is the recipe's or the sandbox's, not the policy's."""
    try:
        return await call
    except PageError as e:
        raise InfraAbort("BrowserPageRejected", f"{what}: {e}") from e


def _messages(prompt: Any) -> list[dict]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return list(prompt)


def _result(reward: float, log: EpisodeLog, report: dict) -> dict:
    return {
        "reward": float(reward),
        "exit_status": log.end,
        "browser_page": {
            "steps": log.steps,
            "actions": log.actions,
            "action_errors": log.action_errors,
            "parse_errors": log.parse_errors,
            "timings": log.timings,
            "reward_report": report,
        },
    }
