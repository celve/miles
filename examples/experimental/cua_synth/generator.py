"""Generator client for any OpenAI-compatible endpoint (self-hosted SGLang or a paid API), with a cost ledger and a
call log."""

import hashlib
import json
import os
import re
import threading
import time
from typing import TypeVar

import httpx
from examples.experimental.cua_synth.calls import CallLog, ModelCall, new_call_id
from examples.experimental.cua_synth.record import Candidate
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class Completion(BaseModel):
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class InvalidCandidate(ValueError):
    def __init__(self, error: str, raw: str):
        super().__init__(error)
        self.raw = raw


class ChatClient:
    """POSTs to `<base_url>/chat/completions`; the key is read from an env var so it never lands in records."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.8,
        max_tokens: int = 4096,
        timeout_s: float = 600,
    ):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.temperature, self.max_tokens, self.timeout_s = temperature, max_tokens, timeout_s

    @classmethod
    def from_env(
        cls, *, base_url: str | None = None, model: str | None = None, key_env: str = "CUA_SYNTH_API_KEY", **kwargs
    ) -> "ChatClient":
        base_url = base_url or os.environ.get("CUA_SYNTH_BASE_URL")
        model = model or os.environ.get("CUA_SYNTH_MODEL")
        if not base_url or not model:
            raise ValueError("set --base-url/--model or CUA_SYNTH_BASE_URL/CUA_SYNTH_MODEL")
        return cls(base_url=base_url, model=model, api_key=os.environ.get(key_env), **kwargs)

    def complete(self, messages: list[dict]) -> Completion:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        resp = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        return Completion(
            text=data["choices"][0]["message"]["content"] or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )


class ModelCost(BaseModel):
    """`gpu_hours` is None for a model with neither a price nor a GPU count: its cost is unknown, not zero."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0
    usd: float = 0.0
    gpu_hours: float | None = None


class CostLedger:
    """Prices are USD per million (prompt, completion) tokens, for a paid API. A self-hosted model is booked in
    engine-busy GPU-hours from `gpus`, the GPUs serving it: the time any of its calls is in flight times that count,
    each moment shared equally among the calls then in flight."""

    def __init__(self, prices: dict[str, tuple[float, float]] | None = None, gpus: dict[str, float] | None = None):
        self.prices, self.gpus = prices or {}, gpus or {}
        self.models: dict[str, ModelCost] = {}
        self._spans: list[tuple[str, str, float, float]] = []  # (model, key, start, end) on the monotonic clock
        self._lock = threading.Lock()

    def add(
        self, model: str, completion: Completion, wall_s: float, *, key: str | None = None, start: float | None = None
    ) -> None:
        """Priced by `model`, booked under `key` (default `model`), so a gate stage's calls can be counted apart;
        `start` is the call's `time.monotonic()` at sending, by default `wall_s` before now."""
        p_in, p_out = self.prices.get(model, (0.0, 0.0))
        start = time.monotonic() - wall_s if start is None else start
        with self._lock:  # the runner's workers generate concurrently
            cost = self.models.setdefault(key or model, ModelCost())
            cost.calls += 1
            cost.prompt_tokens += completion.prompt_tokens
            cost.completion_tokens += completion.completion_tokens
            cost.wall_s += wall_s
            cost.usd += (completion.prompt_tokens * p_in + completion.completion_tokens * p_out) / 1e6
            self._spans.append((model, key or model, start, start + wall_s))

    def _gpu_hours(self) -> dict[str, float]:
        booked: dict[str, float] = {}
        with self._lock:
            spans = [s for s in self._spans if s[0] in self.gpus]
        for model in {s[0] for s in spans}:
            events = sorted(
                (t, opens, i) for i, (m, _, a, b) in enumerate(spans) if m == model for t, opens in ((a, 1), (b, 0))
            )
            active: dict[int, str] = {}
            last = None
            for t, opens, i in events:
                if active and t > last:
                    share = (t - last) * self.gpus[model] / len(active) / 3600
                    for key in active.values():
                        booked[key] = booked.get(key, 0.0) + share
                last = t
                if opens:
                    active[i] = spans[i][1]
                else:
                    active.pop(i)
        return booked

    def _booked(self) -> dict[str, ModelCost]:
        hours = self._gpu_hours()
        with self._lock:
            keys = {key: model for model, key, _, _ in self._spans}
            return {
                key: cost.model_copy(
                    update={
                        "gpu_hours": hours.get(key, 0.0) if keys.get(key) in self.gpus else None,
                    }
                )
                for key, cost in self.models.items()
            }

    @property
    def total_usd(self) -> float:
        return sum(c.usd for c in self.models.values())

    @property
    def total_gpu_hours(self) -> float:
        return sum(self._gpu_hours().values())

    @property
    def unbooked(self) -> list[str]:
        """Models called with neither a price nor a GPU count, whose cost the ledger cannot state."""
        with self._lock:
            called = {model for model, _, _, _ in self._spans}
        return sorted(m for m in called if m not in self.prices and m not in self.gpus)

    def to_dict(self) -> dict:
        return {m: c.model_dump() for m, c in self._booked().items()}


def prompt_hash(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]


def parse_candidate(text: str) -> Candidate:
    return parse_reply(text, Candidate)


def parse_reply(text: str, schema: type[T]) -> T:
    """Validate the last top-level JSON object in the reply, fenced or not, that fits `schema`; a reply may first
    echo the schema it was shown, which is itself an object, and then write the candidate's members without braces."""
    decoder = json.JSONDecoder()
    spans, pos = [], 0
    while (start := text.find("{", pos)) != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:  # JSONDecodeError, or Python's int digit limit
            pos = start + 1
            continue
        if isinstance(obj, dict):
            spans.append((obj, text[start:end], end))
        pos = end
    # Validated from the JSON text, as before, so a lone surrogate escape fails here rather than at emit.
    for _, span, _ in reversed(spans):
        try:
            return schema.model_validate_json(span)
        except ValidationError:
            pass
    shown = schema.model_json_schema()
    for obj, _, end in reversed(spans):
        props = obj.get("properties")
        if (
            obj.get("title") == shown["title"]
            and isinstance(props, dict)
            and props.keys() == shown["properties"].keys()
        ):
            try:
                return schema.model_validate_json(_members_after(text, end))
            except (ValueError, RecursionError):  # ValidationError is a ValueError
                pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is None:
        raise InvalidCandidate("no JSON object in the reply", text)
    try:
        return schema.model_validate_json(match.group(0))
    except ValidationError as e:
        raise InvalidCandidate(str(e), text) from e


def _members_after(text: str, end: int) -> str:
    """The object a reply meant after an echoed schema, when it wrote the candidate's members bare (`"instruction": ...}`
    or `, "instruction": ...}`) instead of opening a new object; members that go on after it closes make it invalid."""
    rest = text[end:].lstrip().removeprefix(",").lstrip()
    if not rest.startswith('"'):
        raise ValueError("no members after the schema")
    _, stop = json.JSONDecoder().raw_decode("{" + rest)
    if not re.fullmatch(r"\s*(```\s*)?", rest[stop - 1 :]):
        raise ValueError("the reply goes on after the members close")
    return "{" + rest[: stop - 1]


class Generator:
    """Books every call in `ledger` and, with a `log`, writes its full prompt and raw reply there."""

    def __init__(self, client: ChatClient, ledger: CostLedger, log: CallLog | None = None):
        self.client, self.ledger, self.log = client, ledger, log

    @property
    def model(self) -> str:
        return self.client.model

    def generate(self, messages: list[dict], *, call_id: str | None = None, context: dict | None = None) -> Candidate:
        return self.ask(messages, Candidate, call_id=call_id, context=context)

    def ask(
        self,
        messages: list[dict],
        schema: type[T],
        *,
        stage: str | None = None,
        call_id: str | None = None,
        context: dict | None = None,
    ) -> T:
        call = ModelCall(
            call_id=call_id or new_call_id(), stage=stage, model=self.client.model, messages=messages,
            context=context or {},
        )  # fmt: skip
        start = time.monotonic()
        try:
            completion = self.client.complete(messages)
        except Exception as e:
            self._write(call.model_copy(update={"wall_s": time.monotonic() - start, "error": _cause(e)}))
            raise
        wall_s = time.monotonic() - start
        key = None if stage is None else f"{self.client.model} {stage}"
        self.ledger.add(self.client.model, completion, wall_s, key=key, start=start)
        call = call.model_copy(
            update={"reply": completion.text, "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens, "wall_s": wall_s}
        )  # fmt: skip
        try:
            reply = parse_reply(completion.text, schema)
        except Exception as e:
            self._write(call.model_copy(update={"error": _cause(e)}))
            raise
        self._write(call)
        return reply

    def _write(self, call: ModelCall) -> None:
        if self.log is not None:
            self.log.write(call)


def _cause(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"
