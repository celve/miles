"""LLM-I's two judges, called over the OpenAI chat endpoint of the run's frozen judge engines.

Ported from LLM-I's ``verl/utils/reward_score/judge_client.py`` (a20e409, Apache-2.0): the repo's system prompts, the
``Question: ...\\nAnswer: ...`` user turn, text interleaved with JPEG images for the MLLM judge, and the scores of a
call that fails (1s) or an answer missing a score (1 for that score). LLM-I's OpenAI client gives each call 3 attempts
(``max_retries=2``) on connection errors, timeouts, 408, 409, 429 and 5xx, with a 100 s (LLM) or 150 s (MLLM)
timeout. The judges ran on vLLM, whose ``--generation-config auto`` fills what a request leaves out from the model's
``generation_config.json``; SGLang is sent those values explicitly.
"""

import asyncio
import base64
import io
import logging
import math
import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import httpx
from examples.experimental.llmi.scoring import parse_llm_judge, parse_mllm_judge
from PIL import Image

from miles.utils.http_utils import GeneralHttpClientProvider

logger = logging.getLogger(__name__)

_PROMPTS = Path(__file__).parent / "system_prompts"
_ATTEMPTS = 3
_RETRY_STATUSES = frozenset({408, 409, 429})
_RETRY_INITIAL_DELAY_SECS = 0.5
_RETRY_MAX_DELAY_SECS = 8.0
LLM_JUDGE_TIMEOUT_SECS = 100.0
MLLM_JUDGE_TIMEOUT_SECS = 150.0
# Qwen3-235B-A22B-Instruct-2507: temperature from LLM-I's request, top-k and top-p from its generation_config.json.
LLM_JUDGE_SAMPLING = {"temperature": 0.5, "top_k": 20, "top_p": 0.8}
# Qwen2.5-VL-72B-Instruct's generation_config.json; LLM-I's request sets nothing.
MLLM_JUDGE_SAMPLING = {"temperature": 1e-6, "repetition_penalty": 1.05, "top_k": -1, "top_p": 1.0}
_LLM_SEED_MAX = 1000000


class JudgeCallFailed(RuntimeError):
    pass


@cache
def system_prompt(name: str) -> str:
    return (_PROMPTS / name).read_text()


def user_turn(answer: str, question: str) -> str:
    return f"Question: {question}\nAnswer: {answer}"


@dataclass(frozen=True)
class Judges:
    llm_url: str
    mllm_url: str
    mllm_max_pixels: int
    retry_initial_delay_secs: float = _RETRY_INITIAL_DELAY_SECS

    async def llm(self, *, answer: str, question: str) -> tuple[tuple[int, int], bool]:
        """(text, tag) scores and whether the call succeeded; a failed call scores (1, 1)."""
        body = {
            "model": "default",
            "messages": [
                {"role": "system", "content": system_prompt("llmjudge.txt")},
                {"role": "user", "content": user_turn(answer, question)},
            ],
            "seed": random.randint(0, _LLM_SEED_MAX),
            **LLM_JUDGE_SAMPLING,
        }
        try:
            output = await self._chat(self.llm_url, body, timeout_secs=LLM_JUDGE_TIMEOUT_SECS)
        except JudgeCallFailed as e:
            logger.warning(f"LLM judge failed: {e}")
            return (1, 1), False
        return parse_llm_judge(output), True

    async def mllm(
        self, *, answer: str, question: str, images: list[Image.Image]
    ) -> tuple[tuple[int, int, int], bool]:
        """(quality, task relevance, text-image relevance) and whether the call succeeded; no image scores 5s and a
        failed call 1s."""
        if not images:
            return (5, 5, 5), True
        try:
            body = {
                "model": "default",
                "messages": [
                    {"role": "system", "content": system_prompt("mllmjudge.txt")},
                    {"role": "user", "content": self._interleave(user_turn(answer, question), images)},
                ],
                **MLLM_JUDGE_SAMPLING,
            }
            output = await self._chat(self.mllm_url, body, timeout_secs=MLLM_JUDGE_TIMEOUT_SECS)
        except Exception as e:
            logger.warning(f"MLLM judge failed: {e!r}")
            return (1, 1, 1), False
        return parse_mllm_judge(output), True

    def _interleave(self, text: str, images: list[Image.Image]) -> list[dict]:
        content = []
        for i, segment in enumerate(text.split("<image>")):
            if segment:
                content.append({"type": "text", "text": segment})
            if i < len(images):
                content.append(
                    {"type": "image_url", "image_url": {"url": jpeg_data_url(images[i], self.mllm_max_pixels)}}
                )
        return content

    async def _chat(self, url: str, body: dict, *, timeout_secs: float) -> str:
        client = GeneralHttpClientProvider.client()
        last = ""
        for attempt in range(_ATTEMPTS):
            if attempt:
                delay = min(self.retry_initial_delay_secs * 2 ** (attempt - 1), _RETRY_MAX_DELAY_SECS)
                await asyncio.sleep(delay * (1 - 0.25 * random.random()))
            try:
                response = await client.post(url, json=body, timeout=timeout_secs)
            except httpx.HTTPError as e:
                last = repr(e)
                continue
            if response.status_code in _RETRY_STATUSES or response.status_code >= 500:
                last = f"HTTP {response.status_code}: {response.text[:500]}"
                continue
            if response.status_code != 200:
                raise JudgeCallFailed(f"{url} refused with {response.status_code}: {response.text[:500]}")
            try:
                return response.json()["choices"][0]["message"]["content"].strip()
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
                raise JudgeCallFailed(f"{url} answered 200 without a message: {e!r}") from e
        raise JudgeCallFailed(f"{url}: {_ATTEMPTS} attempts failed, last: {last}")


def jpeg_data_url(image: Image.Image, max_pixels: int) -> str:
    """The image as LLM-I's judge client sends it: RGB, JPEG at PIL's default quality, as a data URL; a nonzero
    ``max_pixels`` first scales it as Qwen2.5-VL's processor would (sides multiples of 28, area at most that)."""
    image = image.convert("RGB")
    if max_pixels:
        size = _qwen_vl_size(image.width, image.height, max_pixels=max_pixels)
        if size != image.size:
            image = image.resize(size, Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def _qwen_vl_size(
    width: int, height: int, *, max_pixels: int, factor: int = 28, min_pixels: int = 56 * 56
) -> tuple[int, int]:
    """qwen_vl_utils' ``smart_resize``, as (width, height)."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return w_bar, h_bar
