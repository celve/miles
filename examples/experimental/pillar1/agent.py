"""Pillar 1's agent function: one Tier-1 catalog task, one episode over X11, rewarded by the verify dispatcher.

    --custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate
    --custom-agent-function-path examples.experimental.pillar1.agent.run
    --custom-rm-path examples.experimental.pillar1.agent.reward_func

A sample's metadata is one ``RuntimeTaskRecord`` (``records.prompt_row``). The episode materializes it, opens its
family's X11 sandbox and loops: screenshot → chat request on the session → one of the seven actions → X11 input, until
``done``, the family's turn cap (desktop 30, WebHarbor 20, MobileGym 20 or its own lower limit) or a format failure.
Each request carries every screenshot until there are more than ``PILLAR1_IMAGES_HIGH``; then the oldest become
placeholders, ``HIGH - LOW`` at a time, whenever the count passes the high mark (``ImageWindow``). The requests between
two drops extend each other, so Session v2 trains them as one sample. The verifier then judges the sandbox's state:

| how the episode ended | reward |
| --- | --- |
| ``done`` or the turn cap | ``verdict.score``; 0 when a desktop episode typed shell or code (LIN-2761's gate) |
| a reply without exactly one valid action | -1, not judged |
| the session refused a turn as too long for the context | 0, not judged |

A verdict with ``error`` set, and every sandbox, transport or verifier infra failure, raise ``InfraAbort``: the sample
is discarded. No ``bash`` and no Pillar 2 tool exist here, and nothing on this path runs Playwright.

Env vars, read where the agent runs:
  PILLAR1_SCALECUA_DIR, PILLAR1_SCALECUA_DATA    a SCALE-CUA checkout and ScaleCUA's HF snapshot (osworld-evaluator)
  PILLAR1_WEBHARBOR_TASKS, PILLAR1_WEBHARBOR_REVISION
                                                 a ChilleD/WebHarbor-Tasks checkout's tasks/ and its commit (WebHarbor)
  PILLAR1_COORDINATES                            ``pixel`` (default) or ``grid1000``, the space of the model's points
  PILLAR1_MAX_SANDBOXES                          sandboxes alive at once over the rollout, every family (default 64)
  PILLAR1_IMAGES_HIGH, PILLAR1_IMAGES_LOW        the screenshot window's high and low marks (default 10 and 5);
                                                 2 and 1 keep the last two on every turn, as LIN-3923 ran
  BROWSER_PAGE_RUN_ID                            labels the run's sandboxes for ``browser_page.sandbox --kill-run``
  E2B_API_URL, E2B_SANDBOX_URL, E2B_API_KEY_FILE AgentENV
"""

import argparse
import asyncio
import json
import math
import os
import tempfile
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import httpx
from examples.experimental.browser_page.episode import _chat, trim_images
from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.pillar1.actions import (
    COORDINATES,
    Coordinates,
    Done,
    FormatError,
    Key,
    Type,
    describe,
    parse,
)
from examples.experimental.pillar1.prompt import observation_turn, system_prompt, task_turn
from examples.experimental.pillar1.records import (
    SPLITS,
    RecordError,
    WebHarborTasks,
    kind_of,
    materialize,
    prompt_row,
    source_of,
)
from examples.experimental.pillar1.terminal_block import typed_code
from examples.experimental.pillar1.verify import Verifier
from examples.experimental.pillar1.x11 import Screen, open_screen
from examples.experimental.pillar1.x11_chrome.session import InputError

from miles.rollout.agentic.agent_function import only_worker_mode
from miles.rollout.agentic.errors import InfraAbort

WORKER_ENV = ("PILLAR1_*", "BROWSER_PAGE_*")
FORMAT_FAILURE_REWARD = -1.0
DEFAULT_MAX_SANDBOXES = 64
GATE = "typed shell or code text"
_TERMINAL_KEYS = ({"ctrl", "alt", "t"}, {"alt", "F2"})
_DETAILS_CHARS = 4000

Chat = Callable[[list[dict], bool], Awaitable[dict | None]]


@dataclass(frozen=True)
class ImageWindow:
    """Which screenshots a request carries: all of them up to ``high``; past it the oldest become placeholders,
    ``high - low`` at a time, so a request carries ``low + 1`` to ``high``. The dropped set only grows, so every request
    until the next drop extends the one before it; ``high=k, low=k-1`` keeps the last k on every turn."""

    high: int = 10
    low: int = 5

    def __post_init__(self) -> None:
        if not 1 <= self.low < self.high:
            raise ValueError(f"the screenshot window needs 1 <= low < high, not high={self.high} low={self.low}")

    def dropped(self, images: int) -> int:
        if images <= self.high:
            return 0
        step = self.high - self.low
        return step * math.ceil((images - self.high) / step)

    def apply(self, messages: list[dict]) -> list[dict]:
        """The messages with the dropped screenshots replaced by ``trim_images``' placeholder; the input is not changed."""
        images = sum(
            isinstance(part, dict) and part.get("type") == "image_url"
            for message in messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
        )
        dropped = self.dropped(images)
        return trim_images(messages, images - dropped) if dropped else messages


DEFAULT_IMAGES = ImageWindow()


@dataclass(frozen=True)
class Config:
    scalecua_dir: str | None = None
    scalecua_data: str | None = None
    webharbor_tasks: str | None = None
    webharbor_revision: str | None = None
    coordinates: Coordinates = "pixel"
    max_sandboxes: int = DEFAULT_MAX_SANDBOXES
    images: ImageWindow = DEFAULT_IMAGES

    @classmethod
    def from_env(cls) -> "Config":
        env = {name: os.environ.get(f"PILLAR1_{name.upper()}") or None for name in cls.__dataclass_fields__}
        coordinates = env.pop("coordinates") or "pixel"
        if coordinates not in COORDINATES:
            raise ValueError(f"PILLAR1_COORDINATES={coordinates!r}; one of {COORDINATES}")
        max_sandboxes = int(env.pop("max_sandboxes") or DEFAULT_MAX_SANDBOXES)
        if max_sandboxes < 1:
            raise ValueError(f"PILLAR1_MAX_SANDBOXES must be at least 1, not {max_sandboxes}")
        env.pop("images")
        images = ImageWindow(
            high=int(os.environ.get("PILLAR1_IMAGES_HIGH") or DEFAULT_IMAGES.high),
            low=int(os.environ.get("PILLAR1_IMAGES_LOW") or DEFAULT_IMAGES.low),
        )
        return cls(**env, coordinates=coordinates, max_sandboxes=max_sandboxes, images=images)

    def verifier(self, record: RuntimeTaskRecord) -> Verifier:
        """A verifier that can judge ``record``, else ``RecordError``; only OSWorld's judge loads desktop_env."""
        verifier = self.make_verifier(osworld=record.verify.get("lang") == "osworld-evaluator")
        verifier.check(record)
        return verifier

    def make_verifier(self, *, osworld: bool) -> Verifier:
        if osworld:
            return Verifier(scalecua_dir=self.scalecua_dir, scalecua_data=self.scalecua_data)
        return Verifier()

    def webharbor(self, out_dir: Path) -> WebHarborTasks | None:
        if not (self.webharbor_tasks and self.webharbor_revision):
            return None
        return WebHarborTasks(Path(self.webharbor_tasks), self.webharbor_revision, out_dir)


@dataclass
class EpisodeLog:
    family: str
    turns: int = 0
    actions: list[str] = field(default_factory=list)
    refused: int = 0
    terminal_attempts: int = 0
    gate: str | None = None
    format_error: str | None = None
    model_s: float = 0.0


async def run(
    base_url: str,
    prompt: Any,
    request_kwargs: dict | None = None,
    metadata: dict | None = None,
    **kwargs,
) -> dict:
    """One episode; ``prompt`` is the record's instruction, which the episode shows as its family resets it."""
    config = Config.from_env()
    record = record_of(metadata or {})
    try:
        verifier = config.verifier(record)
    except RecordError as e:
        raise InfraAbort("Pillar1RecordError", str(e)) from e
    spec = SandboxSpec(max_live=config.max_sandboxes, metadata={"recipe": "pillar1"})
    with tempfile.TemporaryDirectory(prefix="pillar1-") as work:
        try:
            # a fresh dir per episode: a prepared WebHarbor task dir is never reused
            task = materialize(record, webharbor=config.webharbor(Path(work) / "webharbor"))
        except (RecordError, OSError, KeyError, ValueError) as e:
            raise InfraAbort("Pillar1RecordError", f"{record.id}: {type(e).__name__}: {e}") from e
        async with (
            open_screen(task, spec) as screen,
            httpx.AsyncClient(base_url=base_url, timeout=None) as policy,
        ):

            async def chat(messages: list[dict], first: bool) -> dict | None:
                return await _chat(policy, messages, request_kwargs or {}, first=first)

            return await run_episode(
                screen, record, verifier, chat, coordinates=config.coordinates, images=config.images
            )


async def run_episode(
    screen: Screen,
    record: RuntimeTaskRecord,
    verifier: Verifier,
    chat: Chat,
    *,
    coordinates: Coordinates,
    images: ImageWindow = DEFAULT_IMAGES,
) -> dict:
    """The loop on an open screen, then its verdict; ``chat`` answers a request with the assistant message, or None
    when the session refused it as too long."""
    started, log = time.monotonic(), EpisodeLog(family=screen.family)
    prompt = system_prompt(screen=screen.size, coordinates=coordinates, max_turns=screen.max_turns)
    messages = [{"role": "system", "content": prompt}, task_turn(screen.instruction, await screen.observe(None))]
    answer, end = None, "max_turns"
    for turn in range(1, screen.max_turns + 1):
        asked = time.monotonic()
        reply = await chat(images.apply(messages), turn == 1)
        log.model_s += time.monotonic() - asked
        if reply is None:
            return _result(0.0, "model_refused", log, started)
        messages.append(reply)
        log.turns = turn
        try:
            action = parse(reply.get("content") or "", screen=screen.size, coordinates=coordinates)
        except FormatError as e:
            log.format_error = str(e)
            return _result(FORMAT_FAILURE_REWARD, "format_error", log, started)
        log.actions.append(describe(action))
        if isinstance(action, Done):
            # the verifiers read None as "never called done", which scores MobileGym as overdue
            answer, end = action.answer or "", "done"
            break
        _watch(action, screen, log)
        refused = None
        try:
            await screen.act(action)
        except InputError as e:
            refused, log.refused = str(e), log.refused + 1
        messages.append(observation_turn(await screen.observe(action), turn=turn, refused=refused))
    verdict = await verifier.verify(record, screen.session, answer)
    if verdict.error is not None:
        raise InfraAbort("VerifierError", f"{record.id}: {verdict.error}")
    return _result(0.0 if log.gate else verdict.score, end, log, started, verdict)


def _watch(action, screen: Screen, log: EpisodeLog) -> None:
    """LIN-2761's monitors on a desktop: typed shell or code gates the reward, and terminal attempts are counted."""
    if screen.family != "desktop":
        return
    if isinstance(action, Type):
        log.gate = log.gate or (GATE if typed_code(action.text) else None)
        log.terminal_attempts += action.text.strip().lower() in ("terminal", "xterm", "console")
    elif isinstance(action, Key):
        log.terminal_attempts += any(set(chord.split("+")) in _TERMINAL_KEYS for chord in action.keys.split())


def _result(reward: float, end: str, log: EpisodeLog, started: float, verdict=None) -> dict:
    elapsed = time.monotonic() - started
    pillar1 = {
        "family": log.family,
        "turns": log.turns,
        "actions": log.actions,
        "refused": log.refused,
        "terminal_attempts": log.terminal_attempts,
        "gate": log.gate,
        "format_error": log.format_error,
        "elapsed_s": round(elapsed, 3),
    }
    if verdict is not None:
        details = json.dumps(verdict.details, ensure_ascii=False, default=str)
        pillar1 |= {"score": verdict.score, "success": verdict.success, "details": details[-_DETAILS_CHARS:]}
    return {
        "reward": float(reward),
        "exit_status": end,
        "pillar1": pillar1,
        "agent_metrics": {"total_tool_time": round(elapsed - log.model_s, 3)},
    }


def record_of(metadata: dict) -> RuntimeTaskRecord:
    """The catalog record a sample carries, without what Miles and the sampler added beside its fields."""
    fields = {k: v for k, v in metadata.items() if k in RuntimeTaskRecord.model_fields}
    try:
        return RuntimeTaskRecord.model_validate(fields)
    except ValueError as e:
        raise InfraAbort("Pillar1RecordError", f"metadata is not a RuntimeTaskRecord: {e}") from e


async def reward_func(args, samples, **kwargs):
    """The episode's reward, which ``run`` returned into each sample's metadata."""
    if isinstance(samples, list):
        return [sample.metadata.get("reward", 0.0) for sample in samples]
    return samples.metadata.get("reward", 0.0)


async def preflight(args) -> None:
    """Fail the launch, not every sample, when no episode of the prompt data could start or be judged here."""
    await asyncio.to_thread(_check_setup, args)


def _check_setup(args) -> None:
    config = Config.from_env()
    try:
        version("e2b")
    except PackageNotFoundError as e:
        raise RuntimeError("Pillar 1 opens AgentENV sandboxes with the e2b SDK: pip install 'e2b>=2.12'") from e
    if only_worker_mode(args):
        return  # the agent worker holds the checkouts and the key
    records = [record_of(json.loads(line)["metadata"]) for line in _lines(args.prompt_data)]
    verifiers: dict[bool, Verifier] = {}
    for record in records:
        osworld = record.verify.get("lang") == "osworld-evaluator"
        if osworld not in verifiers:
            verifiers[osworld] = config.make_verifier(osworld=osworld)
        verifiers[osworld].check(record)
    if "webharbor" in {kind_of(r) for r in records} and config.webharbor(Path()) is None:
        raise RuntimeError("WebHarbor records need PILLAR1_WEBHARBOR_TASKS and PILLAR1_WEBHARBOR_REVISION")
    for path in filter(None, (config.scalecua_dir, config.scalecua_data, config.webharbor_tasks)):
        if not Path(path).is_dir():
            raise FileNotFoundError(f"{path} is not a directory on this host")


def _lines(prompt_data) -> list[str]:
    path = prompt_data[0] if isinstance(prompt_data, list | tuple) else prompt_data
    # split on newlines only: str.splitlines also breaks at U+2028 inside a JSON string
    return [line for line in Path(path).read_text().split("\n") if line.strip()]


def write_prompts(out: Path, catalog: list[Path], *, splits: list[str]) -> dict:
    """The prompt data of ``catalog``'s judgeable records (``records.prompt_row``), and what was left out and why."""
    verifier = Config.from_env().make_verifier(osworld=True)
    records = verifier.load(catalog, splits=splits)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(prompt_row(r)) + "\n" for r in records))
    out.with_suffix(".excluded.json").write_text(json.dumps(verifier.excluded, indent=1, ensure_ascii=False))
    by_source = Counter(source_of(r) for r in records)
    return {"records": len(records), "by_source": dict(sorted(by_source.items())), "excluded": len(verifier.excluded)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write Pillar 1 prompt data from the Tier-1 catalog.")
    parser.add_argument("--write-prompts", type=Path, required=True, help="the JSONL to write")
    parser.add_argument("--split", action="append", choices=SPLITS, help="repeatable; default train")
    parser.add_argument("catalog", type=Path, nargs="+", help="per-source catalog JSONL (.jsonl or .jsonl.gz)")
    args = parser.parse_args(argv)
    print(json.dumps(write_prompts(args.write_prompts, args.catalog, splits=args.split or ["train"]), indent=1))


if __name__ == "__main__":
    main()
