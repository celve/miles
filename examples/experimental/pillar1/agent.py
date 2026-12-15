"""Pillar 1's agent function: one Tier-1 catalog task, one episode over X11, rewarded by the verify dispatcher.

    --custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate
    --custom-agent-function-path examples.experimental.pillar1.agent.run
    --custom-rm-path examples.experimental.pillar1.agent.reward_func

A sample's metadata is one ``RuntimeTaskRecord`` (``records.prompt_row``). The episode materializes it, opens its
family's X11 sandbox and loops: screenshot → chat request on the session → one of the seven actions → X11 input, until
``done``, the family's turn cap (desktop 30, WebHarbor 20, MobileGym 20 or its own lower limit) or a format failure.
Each request carries the last two screenshots. The verifier then judges the sandbox's state:

| how the episode ended | reward |
| --- | --- |
| ``done`` or the turn cap | ``verdict.score``; 0 when a desktop episode typed shell or code (LIN-2761's gate) |
| a reply without exactly one valid action | -1, not judged (a cua_synth v2 row is judged, for its state) |
| the session refused a turn as too long for the context | 0, not judged (a cua_synth v2 row is judged, for its state) |

Each result keeps three values apart (design §4): ``reward``, the training reward above; ``pillar1.state_success``, the
verifier's verdict on the end state alone (None when not judged); and ``pillar1.eligible``, whether the episode itself
counts: ``done`` called within the cap, a valid format, no refusal and, on a desktop, no typed code.

A verdict with ``error`` set, and every sandbox, transport or verifier infra failure, raise ``InfraAbort``: the sample
is discarded. No ``bash`` and no Pillar 2 tool exist here, and nothing on this path runs Playwright.

Env vars, read where the agent runs:
  PILLAR1_SCALECUA_DIR, PILLAR1_SCALECUA_DATA    a SCALE-CUA checkout and ScaleCUA's HF snapshot (osworld-evaluator)
  PILLAR1_WEBHARBOR_TASKS, PILLAR1_WEBHARBOR_REVISION
                                                 a ChilleD/WebHarbor-Tasks checkout's tasks/ and its commit (WebHarbor)
  PILLAR1_COORDINATES                            ``pixel`` (default) or ``grid1000``, the space of the model's points
  PILLAR1_MAX_SANDBOXES                          sandboxes alive at once over the rollout, every family (default 64)
  BROWSER_PAGE_RUN_ID                            labels the run's sandboxes for ``browser_page.sandbox --kill-run``
  E2B_API_URL, E2B_SANDBOX_URL, E2B_API_KEY_FILE AgentENV
"""

import argparse
import asyncio
import json
import logging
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
    CUA_SYNTH,
    SPLITS,
    RecordError,
    WebHarborTasks,
    kind_of,
    load_cua_synth,
    materialize,
    prompt_row,
    source_of,
)
from examples.experimental.pillar1.terminal_block import typed_code
from examples.experimental.pillar1.verify import Verifier
from examples.experimental.pillar1.x11 import Screen, open_screen
from examples.experimental.pillar1.x11_chrome.session import STOP_REASONS, InputError

from miles.rollout.agentic.agent_function import only_worker_mode
from miles.rollout.agentic.errors import InfraAbort

WORKER_ENV = ("PILLAR1_*", "BROWSER_PAGE_*")
FORMAT_FAILURE_REWARD = -1.0
KEEP_SCREENSHOTS = 2
DEFAULT_MAX_SANDBOXES = 64
GATE = "typed shell or code text"
_TERMINAL_KEYS = ({"ctrl", "alt", "t"}, {"alt", "F2"})
_DETAILS_CHARS = 4000
# a connection lost before a reply; the server may still have run the request, so only a stateless endpoint resends
TRANSIENT = (httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError)
CHAT_BACKOFF_S = 0.5
# below uvicorn's 5 s keep-alive (SGLang's server): at httpx's own 5 s a reused connection races the server's close
KEEPALIVE_S = 2.0

logger = logging.getLogger(__name__)

Chat = Callable[[list[dict], bool], Awaitable[dict | None]]


@dataclass(frozen=True)
class Config:
    scalecua_dir: str | None = None
    scalecua_data: str | None = None
    webharbor_tasks: str | None = None
    webharbor_revision: str | None = None
    coordinates: Coordinates = "pixel"
    max_sandboxes: int = DEFAULT_MAX_SANDBOXES

    @classmethod
    def from_env(cls) -> "Config":
        env = {name: os.environ.get(f"PILLAR1_{name.upper()}") or None for name in cls.__dataclass_fields__}
        coordinates = env.pop("coordinates") or "pixel"
        if coordinates not in COORDINATES:
            raise ValueError(f"PILLAR1_COORDINATES={coordinates!r}; one of {COORDINATES}")
        max_sandboxes = int(env.pop("max_sandboxes") or DEFAULT_MAX_SANDBOXES)
        if max_sandboxes < 1:
            raise ValueError(f"PILLAR1_MAX_SANDBOXES must be at least 1, not {max_sandboxes}")
        return cls(**env, coordinates=coordinates, max_sandboxes=max_sandboxes)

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
    *,
    evidence: Path | None = None,
    request_timeout_s: float | None = None,
    on_call: Callable[["ChatCall"], None] | None = None,
    coordinates: Coordinates | None = None,
    chat_retries: int = 0,
    **kwargs,
) -> dict:
    """One episode; ``prompt`` is the record's instruction, which the episode shows as its family resets it.

    cua_synth S4 alone passes the rest (training never does): ``evidence``, a directory for the session's bundle trace
    and each screenshot the model was shown, as ``frames/<n>.png``; ``request_timeout_s``, the wall-clock deadline of each
    chat request, past which it fails as ``ModelCallFailed``; ``on_call``, told of each chat request as it ends;
    ``coordinates``, the space of the model's points, in place of ``PILLAR1_COORDINATES``; ``chat_retries``, how often a
    request that loses its connection is sent again, with doubling backoff, within its deadline. Training keeps 0: its
    session server may still commit the lost request, and its reward would then follow a reply the agent never used."""
    config = Config.from_env()
    if coordinates is not None and coordinates not in COORDINATES:
        raise ValueError(f"coordinates={coordinates!r}; one of {COORDINATES}")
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
            # only an S4 call names evidence, so a screen opener that takes none still serves training
            open_screen(task, spec, **({} if evidence is None else {"evidence": evidence})) as screen,
            httpx.AsyncClient(
                base_url=base_url, timeout=None, limits=httpx.Limits(keepalive_expiry=KEEPALIVE_S)
            ) as policy,
        ):
            if evidence is not None:
                screen = FramedScreen(screen, Path(evidence) / "frames")

            retried: list[str] = []

            async def chat(messages: list[dict], first: bool) -> dict | None:
                retried.clear()
                try:
                    # the whole request, a response that keeps trickling and every retry included
                    async with asyncio.timeout(request_timeout_s):
                        return await _retrying(
                            lambda: _chat(policy, messages, request_kwargs or {}, first=first), chat_retries, retried
                        )
                except TimeoutError as e:
                    raise InfraAbort("ModelCallFailed", f"chat request: no reply within {request_timeout_s} s") from e

            if on_call is not None:
                chat = _told(chat, policy, on_call, retried)
            return await run_episode(
                screen,
                record,
                verifier,
                chat,
                coordinates=coordinates or config.coordinates,
                whole_details=evidence is not None,
            )


async def _retrying(call: Callable[[], Awaitable[dict | None]], retries: int, retried: list[str]) -> dict | None:
    """``call``, sent again up to ``retries`` times with doubling backoff while it fails on a ``TRANSIENT`` connection
    error; each resend, once it goes out, is logged and the error it follows appended to ``retried``."""
    lost = ""
    for attempt in range(retries + 1):
        if attempt:
            await asyncio.sleep(CHAT_BACKOFF_S * 2 ** (attempt - 1))
            retried.append(lost)
            logger.warning(f"chat request resent ({attempt}/{retries}) after {lost}")
        try:
            return await call()
        except InfraAbort as e:
            if attempt == retries or not isinstance(e.__cause__, TRANSIENT):
                raise
            lost = repr(e.__cause__)


@dataclass(frozen=True)
class ChatCall:
    """One chat request as it ended: the messages sent, the reply message (None when refused or failed), the HTTP
    status and body the server sent (None when nothing came back), ``error``, why there is no reply, and ``retries``,
    the transient connection errors it was sent again after."""

    messages: list[dict]
    reply: dict | None
    status: int | None
    response: str | None
    error: str | None
    wall_s: float
    retries: tuple[str, ...] = ()


def _told(chat: Chat, client: httpx.AsyncClient, on_call: Callable[[ChatCall], None], retried: list[str]) -> Chat:
    """``chat``, telling ``on_call`` of each request however it ends; a reply whose content is not text fails as
    ``ModelCallFailed`` first."""
    answered: dict = {}

    async def keep(response: httpx.Response) -> None:
        await response.aread()
        answered.update(status=response.status_code, body=response.text)

    client.event_hooks = {**client.event_hooks, "response": [*client.event_hooks["response"], keep]}

    async def told(messages: list[dict], first: bool) -> dict | None:
        answered.clear()
        asked, reply, error = time.monotonic(), None, None
        try:
            reply = await chat(messages, first)
            if reply is not None and not isinstance(reply.get("content"), str | None):
                kind, reply = type(reply.get("content")).__name__, None
                raise InfraAbort("ModelCallFailed", f"chat request: the reply's content is a {kind}, not text")
            error = None if reply is not None else "context-length refusal"
            return reply
        except InfraAbort as e:
            error = f"{e.exit_status}: {e}"
            raise
        finally:
            wall_s = round(time.monotonic() - asked, 3)
            on_call(
                ChatCall(messages, reply, answered.get("status"), answered.get("body"), error, wall_s, tuple(retried))
            )

    return told


async def run_episode(
    screen: Screen,
    record: RuntimeTaskRecord,
    verifier: Verifier,
    chat: Chat,
    *,
    coordinates: Coordinates,
    whole_details: bool = False,
) -> dict:
    """The loop on an open screen, then its verdict; ``chat`` answers a request with the assistant message, or None
    when the session refused it as too long. A v2 record's verdict details stay whole, and so do any S4 episode's
    (``whole_details``), since S4 parses the raw report."""
    started, log = time.monotonic(), EpisodeLog(family=screen.family)
    prompt = system_prompt(screen=screen.size, coordinates=coordinates, max_turns=screen.max_turns)
    messages = [{"role": "system", "content": prompt}, task_turn(screen.instruction, await screen.observe(None))]
    answer, end, v2 = None, "max_turns", source_of(record) == CUA_SYNTH
    whole = v2 or whole_details

    async def early(reward: float, end: str) -> dict:
        screen.end_episode(STOP_REASONS[end], None)
        # a v2 row's state is judged on every exit, so S4 can compare it with the judge's
        verdict = await _judge(record, verifier, screen, None, end, log.gate) if v2 else None
        return _result(reward, end, log, started, verdict, whole=whole)

    for turn in range(1, screen.max_turns + 1):
        asked = time.monotonic()
        reply = await chat(trim_images(messages, KEEP_SCREENSHOTS), turn == 1)
        log.model_s += time.monotonic() - asked
        if reply is None:
            return await early(0.0, "model_refused")
        messages.append(reply)
        log.turns = turn
        try:
            action = parse(reply.get("content") or "", screen=screen.size, coordinates=coordinates)
        except FormatError as e:
            log.format_error = str(e)
            return await early(FORMAT_FAILURE_REWARD, "format_error")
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
    verdict = await _judge(record, verifier, screen, answer, end, log.gate)
    return _result(0.0 if log.gate else verdict.score, end, log, started, verdict, whole=whole)


class FramedScreen:
    """``screen``, saving each screenshot it shows the model as ``frames/<n>.png``, n counting from 0 at the start."""

    def __init__(self, screen: Screen, frames: Path):
        self._screen, self._frames, self._next = screen, frames, 0
        frames.mkdir(parents=True, exist_ok=True)

    def __getattr__(self, name: str):
        return getattr(self._screen, name)  # config-access-exempt: a proxy serves the wrapped screen's attributes

    async def observe(self, action) -> bytes:
        png = await self._screen.observe(action)
        (self._frames / f"{self._next}.png").write_bytes(png)
        self._next += 1
        return png


async def _judge(record: RuntimeTaskRecord, verifier: Verifier, screen: Screen, answer: str | None, end: str, gate):
    verdict = await verifier.verify(record, screen.session, answer, end=end, gate=gate)
    if verdict.error is not None:
        raise InfraAbort("VerifierError", f"{record.id}: {verdict.error}")
    return verdict


def _watch(action, screen: Screen, log: EpisodeLog) -> None:
    """LIN-2761's monitors on a desktop: typed shell or code gates the reward, and terminal attempts are counted."""
    if screen.family != "desktop":
        return
    if isinstance(action, Type):
        log.gate = log.gate or (GATE if typed_code(action.text) else None)
        log.terminal_attempts += action.text.strip().lower() in ("terminal", "xterm", "console")
    elif isinstance(action, Key):
        log.terminal_attempts += any(set(chord.split("+")) in _TERMINAL_KEYS for chord in action.keys.split())


def _result(reward: float, end: str, log: EpisodeLog, started: float, verdict=None, *, whole: bool = False) -> dict:
    """The episode's result; ``whole`` keeps the verdict's details uncut, as S4 reads a v2 row's raw report."""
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
        "state_success": None if verdict is None else verdict.success,
        "eligible": end == "done" and log.gate is None,
    }
    if verdict is not None:
        details = json.dumps(verdict.details, ensure_ascii=False, default=str)
        pillar1 |= {
            "score": verdict.score,
            "success": verdict.success,
            "details": details if whole else details[-_DETAILS_CHARS:],
        }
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


def write_prompts(out: Path, catalog: list[Path], *, splits: list[str], cua_synth: list[Path] = ()) -> dict:
    """The prompt data of ``catalog``'s judgeable records (``records.prompt_row``), and what was left out and why;
    ``cua_synth`` files are v2 exports, each imported only as its S6 manifest admits it (``records.load_cua_synth``).
    """
    verifier = Config.from_env().make_verifier(osworld=True)
    records = verifier.load(catalog, splits=splits)
    for record in (v2 := load_cua_synth(cua_synth, splits=splits)):
        verifier.check(record)
    records += v2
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
    parser.add_argument(
        "--cua-synth",
        type=Path,
        action="append",
        default=[],
        help="repeatable; a v2 export with its S6 manifest beside",
    )
    args = parser.parse_args(argv)
    summary = write_prompts(args.write_prompts, args.catalog, splits=args.split or ["train"], cua_synth=args.cua_synth)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
