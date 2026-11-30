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
# An object, or a list of them; any other [ is prose, such as "frames [0, 16)".
_OPENING = re.compile(r"\{|\[\s*\{")
# A whole JSON string, so brackets inside it do not count, or a bracket, or a quote that is never closed.
_STRING_OR_BRACKET = re.compile(r'"(?:[^"\\]|\\.)*"|[{}\[\]"]', re.DOTALL)
# What may follow the verdict: the end of a code fence, or a special token such as GLM's <|end_of_box|>.
_CLOSING_MARKS = re.compile(r"(?:\s|```|<\|\w+\|>)*")


@dataclass(frozen=True)
class ScoreField:
    """A number the judge must answer, from ``minimum`` to ``maximum``, and its weight in the reward."""

    minimum: float
    maximum: float
    weight: float = 1.0


@dataclass(frozen=True)
class JudgeRubric:
    """``instructions`` must ask for an answer that ends in one JSON object holding every key of ``fields``.

    Only a closing code fence or special token may follow that object; any other ending is a malformed answer.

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
        raise _AttemptFailed("the answer does not end with a JSON object", answer=answer)
    scores = {}
    for name, score_field in fields.items():
        value = verdict.get(name)
        # bool is an int in Python.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise _AttemptFailed(f"{name} is {value!r}, not a number", answer=answer)
        # This also rejects the NaN and Infinity that json accepts.
        if not score_field.minimum <= value <= score_field.maximum:
            raise _AttemptFailed(
                f"{name} is {value}, outside {score_field.minimum} to {score_field.maximum}", answer=answer
            )
        scores[name] = float(value)
    return scores


def _final_json_object(text: str) -> dict | None:
    """The JSON object that ends ``text``, or None.

    Brackets are matched before anything is parsed, so a draft before or inside a broken verdict is never taken for it.
    """
    value, end = "", 0
    while opening := _OPENING.search(text, end):
        start, end = opening.start(), _matching_close(text, opening.start())
        if end is None:
            return None
        value = text[start:end]
    if not _CLOSING_MARKS.fullmatch(text, end):
        return None
    try:
        verdict = json.loads(value)
    except ValueError:
        return None
    return verdict if isinstance(verdict, dict) else None


def _matching_close(text: str, start: int) -> int | None:
    """The index after the bracket that closes the one at ``start``, or None."""
    depth = 0
    for token in _STRING_OR_BRACKET.finditer(text, start):
        if token[0] == '"':
            return None
        if token[0] in ("{", "["):
            depth += 1
        elif token[0] in ("}", "]"):
            depth -= 1
            if depth == 0:
                return token.end()
    return None
