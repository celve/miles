"""One interface to a run's scorers, named in ``--reward-service-config``: small models such as HPSv3 on scorer workers (reward pools),
and frozen VLM judges this run serves. A reward function gets it as its ``reward_service`` keyword argument.

Every scorer has the same failure rule for an item: one every attempt failed on, or one the scorer cannot score (an
image HPSv3 cannot decode, media a judge refuses), gets 0.0 or None as the scorer's ``zero_on_failure`` says. None
drops the sample's group. A judge's attempt that times out, gets a server error or a malformed answer is retried; a
pool makes one attempt, since its client already restarts a dead worker and a batch that timed out keeps running.
"""

import asyncio
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from miles.rollout.rm_hub.vlm_judge import JudgeAttemptFailed, JudgeRefused, JudgeRubric, vlm_judge_client
from miles.utils.args.configs.reward_service import RewardBackend, RewardScorerConfig
from miles.utils.function_registry import load_function
from miles.utils.retry_utils import NonRetryableError, retry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageMedia:
    """An encoded image, such as a PNG."""

    data: bytes


@dataclass(frozen=True)
class ClipMedia:
    """A video clip at a path every judge engine's node mounts."""

    path: str | Path


Media = ImageMedia | ClipMedia


class _AttemptFailed(Exception):
    pass


class WorkerScorer:
    """Scorer workers (a reward pool): one attempt scores the whole list in the pool's batches; it takes images, as bytes."""

    batches = True
    retries = False
    media = (ImageMedia,)

    def __init__(self, pool, *, timeout_secs: float) -> None:
        self._pool = pool
        self._timeout_secs = timeout_secs

    async def attempt(self, media: list[ImageMedia], texts: list[str]) -> list[float | None]:
        try:
            return await asyncio.wait_for(self._pool.score([m.data for m in media], texts), self._timeout_secs)
        except (TimeoutError, asyncio.TimeoutError) as e:
            raise _AttemptFailed(f"no answer within {self._timeout_secs}s") from e
        except Exception as e:
            # A worker's error, a dead worker after the pool's own restarts, or a result of the wrong length.
            raise _AttemptFailed(repr(e)) from e


class SGLangScorer:
    """A frozen VLM judge the run serves through SGLang: one attempt is one chat request for one item, with the rubric for its medium."""

    batches = False
    retries = True

    def __init__(self, *, args, model: str, rubrics: Mapping[type, JudgeRubric], timeout_secs: float, max_concurrency):
        self.media = tuple(rubrics)
        self._args, self._model, self._rubrics = args, model, rubrics
        self._client_kwargs = dict(timeout_secs=timeout_secs, max_concurrency=max_concurrency)
        self._client = None

    async def attempt(self, media: list[Media], texts: list[str]) -> list[float | None]:
        (item,), (text,) = media, texts
        try:
            if self._client is None:
                # The routers are known once the rollout runs, not when its functions are built.
                self._client = vlm_judge_client(self._args, self._model, **self._client_kwargs)
            rubric = self._rubrics[type(item)]
            if isinstance(item, ImageMedia):
                verdict = await self._client.score_image(image=item.data, text=text, rubric=rubric)
            else:
                verdict = await self._client.score_clip(video_path=item.path, text=text, rubric=rubric)
        except JudgeAttemptFailed as e:
            raise _AttemptFailed(str(e)) from e
        except JudgeRefused as e:
            logger.warning(f"judge {self._model!r} refused an item: {e}")
            return [None]
        except NonRetryableError:
            raise
        except Exception as e:
            # The client types every failure of the judge itself, so this is bad input or a bug: a retry can't fix it.
            raise NonRetryableError(f"could not call judge {self._model!r}: {e!r}") from e
        return [verdict.reward]


class RewardService:
    def __init__(self, scorers: Mapping[str, tuple[object, RewardScorerConfig]]) -> None:
        self._scorers = dict(scorers)

    @classmethod
    def from_args(cls, args, *, pools: Mapping[str, object]) -> "RewardService":
        scorers = {}
        for config in args.reward_service:
            if config.backend == RewardBackend.WORKER:
                scorer = WorkerScorer(pools[config.target], timeout_secs=config.timeout_secs)
            else:
                media = {"image": ImageMedia, "clip": ClipMedia}
                rubrics = {media[medium]: load_function(path) for medium, path in config.rubric_paths.items()}
                scorer = SGLangScorer(
                    args=args,
                    model=config.target,
                    rubrics=rubrics,
                    timeout_secs=config.timeout_secs,
                    max_concurrency=config.max_concurrency,
                )
            scorers[config.name] = (scorer, config)
        return cls(scorers)

    async def score(self, name: str, media: Sequence[Media], texts: Sequence[str]) -> list[float | None]:
        """One reward per item, in order: 0.0 or None for an item that failed, as the scorer's zero_on_failure says.

        A call the reward function got wrong raises ``NonRetryableError``, which stops the rollout: anything it passes
        is checked here, so a scorer's refusal of an item can only be about the item itself.
        """
        self._check_call(name, media, texts)
        scorer, config = self._scorers[name]
        groups = [list(range(len(media)))] if scorer.batches else [[i] for i in range(len(media))]
        results = await asyncio.gather(
            *(self._score_group(name, [media[i] for i in g], [texts[i] for i in g]) for g in groups if g)
        )
        return [reward for group in results for reward in group]

    def _check_call(self, name: str, media: Sequence[Media], texts: Sequence[str]) -> None:
        # Any other error only drops the group, and the same call would drop every refill.
        if not isinstance(name, str):
            raise NonRetryableError(f"the scorer name is a {type(name).__name__}, not a str")
        for argument, value in (("media", media), ("texts", texts)):
            if not isinstance(value, list | tuple):
                raise NonRetryableError(f"{argument} is a {type(value).__name__}, not a list or tuple")
        if name not in self._scorers:
            raise NonRetryableError(
                f"no scorer {name!r} in --reward-service-config; the run's scorers are {sorted(self._scorers)}"
            )
        scorer, _ = self._scorers[name]
        if len(media) != len(texts):
            raise NonRetryableError(f"{len(media)} media for {len(texts)} texts")
        if wrong := sorted({type(m).__name__ for m in media if not isinstance(m, scorer.media)}):
            taken = [kind.__name__ for kind in scorer.media]
            raise NonRetryableError(f"scorer {name!r} takes {taken}, not {wrong}")
        for index, (item, text) in enumerate(zip(media, texts, strict=True)):
            if not isinstance(text, str):
                raise NonRetryableError(f"text {index} for scorer {name!r} is a {type(text).__name__}, not a str")
            if isinstance(item, ImageMedia) and not (isinstance(item.data, bytes) and item.data):
                raise NonRetryableError(f"image {index} for scorer {name!r} is not encoded bytes: {item.data!r:.100}")
            if isinstance(item, ClipMedia) and not (
                isinstance(item.path, str | Path) and Path(item.path).is_absolute()
            ):
                raise NonRetryableError(f"clip {index} for scorer {name!r} is not an absolute path: {item.path!r}")

    async def _score_group(self, name: str, media: list[Media], texts: list[str]) -> list[float | None]:
        scorer, config = self._scorers[name]
        failed = 0.0 if config.zero_on_failure else None
        try:
            max_attempts = config.max_retries + 1 if scorer.retries else 1
            rewards = await retry(
                lambda _attempt: self._attempt(scorer, media, texts),
                initial_delay=config.retry_initial_delay_secs,
                max_attempts=max_attempts,
            )
        except _AttemptFailed as e:
            logger.warning(f"scorer {name!r}: {max_attempts} attempt{'s' * (max_attempts > 1)} failed, last: {e}")
            return [failed] * len(media)
        if unscored := rewards.count(None):
            logger.warning(f"scorer {name!r} could not score {unscored} of {len(media)} items")
        return [failed if reward is None else reward for reward in rewards]

    @staticmethod
    async def _attempt(scorer, media: list[Media], texts: list[str]) -> list[float | None]:
        rewards = await scorer.attempt(media, texts)
        if len(rewards) != len(media) or not all(
            r is None or (isinstance(r, float) and math.isfinite(r)) for r in rewards
        ):
            raise _AttemptFailed(f"malformed result for {len(media)} items: {rewards!r:.2000}")
        return rewards
