"""Strategies decide which world to generate for and what to ask; `zero_shot` is the core's one built-in."""

import json
import random
from collections.abc import Iterator
from typing import Protocol

from examples.experimental.cua_synth.record import Candidate
from examples.experimental.cua_synth.substrate import Substrate, World, WorldContext
from pydantic import BaseModel

SYSTEM_PROMPT = (
    "You write tasks for a computer-use agent, each with an executable verifier, an oracle that solves it, "
    "and negative probes that leave plausibly-wrong end states the verifier must reject."
)


class Request(BaseModel):
    """`candidate` set means the strategy built the task itself: the runner gates it without calling the generator."""

    world_id: str
    messages: list[dict]
    strategy: str
    parent_task: str | None = None
    binding: str | None = None
    candidate: Candidate | None = None


class Strategy(Protocol):
    """`worlds` holds only train-split worlds, and a request for any other is refused before generation. An optional
    `screen(request, candidate) -> cause | None` rejects a candidate as `screen_<cause>` before the gate. With
    `--concurrency N > 1`, `screen` runs on worker threads, concurrently with `requests()` and with other screens."""

    name: str

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[Request]: ...


def candidate_prompt(ctx: WorldContext, ask: str) -> list[dict]:
    """The shared prompt frame: world context, script API, the ask, and the candidate JSON schema."""
    world = ctx.model_dump(exclude={"script_api"})
    user = (
        f"World:\n{json.dumps(world, indent=1)}\n\nHow scripts reach this world:\n{ctx.script_api}\n\n{ask}\n\n"
        "Rules: the verifier must score 0 on the untouched start state, 1 after the oracle, and 0 after every probe. Give at least two "
        "probes of different kinds (wrong_entity, wrong_value, partial, unrelated_write), each a realistic mistake.\n\n"
        f"Reply with one JSON object matching this schema and nothing else:\n{json.dumps(Candidate.model_json_schema())}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class ZeroShot:
    name = "zero_shot"

    def requests(self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random) -> Iterator[Request]:
        order = list(worlds)
        rng.shuffle(order)
        for i in range(count):
            world = order[i % len(order)]
            messages = candidate_prompt(
                substrate.world_context(world.id), "Write one new task in this world that is unlike the examples."
            )
            yield Request(world_id=world.id, messages=messages, strategy=self.name)
