"""Client for scoring a video clip with a frozen VLM this run serves, through its router's OpenAI chat endpoint.

A judge is a later model in ``--sglang-config`` with ``update_weights: false`` and ``detached: true``, so a call in
flight outlives a weight update or a rollout abort. The caller owns the rubric: its text, the numbers the answer must
hold and their weights. The clip is sent as a path, so it must be in a directory every engine's node mounts.
"""

import asyncio
import json
import logging
import re
from argparse import Namespace
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from miles.utils.http_utils import GeneralHttpClientProvider, wrap_ipv6
from miles.utils.retry_utils import NonRetryableError, retry

logger = logging.getLogger(__name__)

_ENDPOINT = "/v1/chat/completions"
# Prose can hold nothing that may start an object, list, code block or tag, except an interval such as [0, 16).
_PROSE = r"""(?:[^{\[`~<"]|"(?!\s*:)|\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*[\])])*"""
# Each format an answer may have: all the text before its verdict, and all the text after it.
_FORMATS = tuple(
    (re.compile(before, re.IGNORECASE), re.compile(after))
    for before, after in (
        # Bare prose must end a sentence, so the verdict can't follow "1," or "draft:", on its line or the one before.
        (rf"""(?:{_PROSE}[.!?]["”]?\s)?\s*""", r"\s*"),
        (rf"{_PROSE}```(?:json)?\s*", r"\s*```\s*"),
        # GLM's box.
        (rf"{_PROSE}<\|begin_of_box\|>\s*", r"\s*<\|end_of_box\|>\s*"),
    )
)


@dataclass(frozen=True)
class ScoreField:
    """A number the judge must answer, from ``minimum`` to ``maximum``, and its weight in the reward."""

    minimum: float
    maximum: float
    weight: float = 1.0


@dataclass(frozen=True)
class JudgeRubric:
    """``instructions`` must ask for prose and then one JSON object holding every key of ``fields``.

    Any answer not in one of these formats, with nothing after it, is malformed:

    - the object alone, or after prose whose last sentence ends in ``.``, ``!`` or ``?`` and any closing quote
    - the object in a closed backtick code fence, labelled ``json`` or not at all, with any prose before the fence
    - the object in GLM's closed ``<|begin_of_box|>``, with any prose before the box

    The prose can't hold ``{``, a backtick, ``~``, ``<``, a quoted key or any ``[`` but a numeric interval's, such as
    ``[0, 16)``.

    ``sampling`` is added to each chat request, such as ``max_tokens``, ``temperature`` or ``chat_template_kwargs``.
    """

    instructions: str
    fields: Mapping[str, ScoreField]
    sampling: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert self.fields, "a rubric needs at least one score field"
        owned = {"messages", "n", "stream"} & set(self.sampling)
        assert not owned, f"the judge client sets {sorted(owned)} itself"


@dataclass(frozen=True)
class JudgeVerdict:
    """``reward`` is the weighted sum of ``scores``, or what ``zero_on_failure`` decides when ``error`` is set."""

    reward: float | None
    scores: dict[str, float] | None = None
    answer: str | None = None
    error: str | None = None


class _AttemptFailed(Exception):
    def __init__(self, message: str, *, answer: str | None = None) -> None:
        super().__init__(message)
        self.answer = answer


class VlmJudgeClient:
    """Scores clips with the judge behind ``base_url``.

    Each attempt that times out, fails to connect, gets a 5xx, is cut off or gets an answer the rubric rejects is
    retried. When all of them fail, ``zero_on_failure`` decides the reward: 0, or ``None``, which drops the sample's
    group. Any other refusal, such as a 400 for a clip the engine cannot read, raises ``NonRetryableError``, which
    stops the rollout.
    """

    def __init__(
        self,
        base_url: str,
        *,
        zero_on_failure: bool,
        timeout_secs: float,
        max_retries: int = 3,
        max_concurrency: int | None = None,
        retry_initial_delay_secs: float = 1.0,
    ) -> None:
        assert timeout_secs > 0 and max_retries >= 0 and (max_concurrency is None or max_concurrency >= 1)
        self.url = base_url.rstrip("/") + _ENDPOINT
        self._zero_on_failure = zero_on_failure
        self._timeout_secs = timeout_secs
        self._max_attempts = max_retries + 1
        self._retry_initial_delay_secs = retry_initial_delay_secs
        self._semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None

    async def score_clip(self, *, video_path: str | Path, text: str, rubric: JudgeRubric) -> JudgeVerdict:
        """Score the clip at ``video_path`` against ``text``, such as the request it was generated for."""
        payload = _payload(video_path=Path(video_path), text=text, rubric=rubric)
        try:
            return await retry(
                lambda _attempt: self._score_once(payload, rubric),
                initial_delay=self._retry_initial_delay_secs,
                max_attempts=self._max_attempts,
            )
        except _AttemptFailed as e:
            error = f"{self.url}: {self._max_attempts} attempts failed, last: {e}"
            logger.warning(error)
            return JudgeVerdict(reward=0.0 if self._zero_on_failure else None, answer=e.answer, error=error)

    async def _score_once(self, payload: dict, rubric: JudgeRubric) -> JudgeVerdict:
        if self._semaphore is None:
            answer = await self._post(payload)
        else:
            async with self._semaphore:
                answer = await self._post(payload)
        scores = _parse_scores(answer, rubric.fields)
        reward = sum(rubric.fields[name].weight * value for name, value in scores.items())
        return JudgeVerdict(reward=reward, scores=scores, answer=answer)

    async def _post(self, payload: dict) -> str:
        client = GeneralHttpClientProvider.client()
        try:
            response = await asyncio.wait_for(client.post(self.url, json=payload), timeout=self._timeout_secs)
        except (TimeoutError, asyncio.TimeoutError) as e:
            raise _AttemptFailed(f"no answer within {self._timeout_secs}s") from e
        except httpx.TransportError as e:
            raise _AttemptFailed(repr(e)) from e
        if response.status_code >= 500:
            raise _AttemptFailed(f"HTTP {response.status_code}: {response.text[:2000]}")
        if response.status_code != 200:
            raise NonRetryableError(
                f"{self.url} refused the request with {response.status_code}: {response.text[:2000]}"
            )
        return _message_content(response)


def vlm_judge_client(args: Namespace, model_name: str, **kwargs) -> VlmJudgeClient:
    """Build a client for the named model's router; ``kwargs`` go to ``VlmJudgeClient``."""
    routers = args.sglang_model_routers or {}
    if model_name not in routers:
        # get_model_url would fall back to the policy's router here, and the policy would judge itself.
        raise NonRetryableError(f"no router for judge model {model_name!r}; the run's models are {sorted(routers)}")
    host, port = routers[model_name]
    return VlmJudgeClient(f"http://{wrap_ipv6(host)}:{port}", **kwargs)


def _payload(*, video_path: Path, text: str, rubric: JudgeRubric) -> dict:
    video = {"type": "video_url", "video_url": {"url": video_path.as_uri()}}
    return {
        **rubric.sampling,
        # The rubric comes first, so every clip it scores shares that prefix in the engine's cache.
        "messages": [
            {"role": "system", "content": rubric.instructions},
            {"role": "user", "content": [video, {"type": "text", "text": text}]},
        ],
    }


def _message_content(response: httpx.Response) -> str:
    try:
        choice = response.json()["choices"][0]
        content, finish_reason = choice["message"]["content"], choice["finish_reason"]
    except (ValueError, LookupError, TypeError) as e:
        raise _AttemptFailed(f"no chat message in the answer: {response.text[:2000]}") from e
    if not isinstance(content, str):
        raise _AttemptFailed(f"the chat message has no text: {response.text[:2000]}")
    # An answer cut off by max_tokens or an abort may hold a draft of the verdict, but not the verdict.
    if finish_reason != "stop":
        raise _AttemptFailed(f"the answer ended with finish_reason {finish_reason!r}", answer=content)
    return content


def _parse_scores(answer: str, fields: Mapping[str, ScoreField]) -> dict[str, float]:
    verdict = _final_json_object(answer)
    if verdict is None:
        raise _AttemptFailed("the answer is not one JSON object in an allowed format", answer=answer)
    scores = {}
    for name, score_field in fields.items():
        value = verdict.get(name)
        # bool is an int in Python.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise _AttemptFailed(f"{name} is {value!r}, not a number", answer=answer)
        # This also rejects the infinity that json reads from a number such as 1e999.
        if not score_field.minimum <= value <= score_field.maximum:
            raise _AttemptFailed(
                f"{name} is {value}, outside {score_field.minimum} to {score_field.maximum}", answer=answer
            )
        scores[name] = float(value)
    return scores


def _reject_constant(name: str) -> None:
    """Refuse the NaN, Infinity and -Infinity that Python's json accepts, although they are not JSON."""
    raise ValueError(f"{name} is not JSON")


def _final_json_object(text: str) -> dict | None:
    """The JSON object that starts at the first brace in ``text``, if ``text`` has one of ``_FORMATS``, or None."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        verdict, end = json.JSONDecoder(parse_constant=_reject_constant).raw_decode(text, start)
    except ValueError:
        return None
    before, after = text[:start], text[end:]
    if not any(opening.fullmatch(before) and closing.fullmatch(after) for opening, closing in _FORMATS):
        return None
    return verdict
