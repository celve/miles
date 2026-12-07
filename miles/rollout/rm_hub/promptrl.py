"""PromptRL's rewards (arXiv 2602.01382; code G-U-N/UniRL@53c28c9): a format reward on the prompt refiner's output and a
generation reward on the image, each sample's chosen by its reward tag.

- Format: 1.0 when `<answer>...</answer>` appears anywhere in the output (across lines), else 0.0
  (`unirl/train_geneval.py` 204-206). The refined prompt the generator renders is the last answer, stripped, or the
  whole output without tags when there is none (`unimodel/qwenflux/qwenflux_inference.py` 166-171).
- Generation: the scorer named by the sample's `reward_tag` in its metadata (`--scorer-config` names the scorer as the
  tag), on the image's PNG bytes. GenEval's scorer reads the sample's GenEval spec; OCR's reads the original prompt,
  never the rewrite.

`rewards` gives each sample's sum of the two, as the release weights them (1.0 each); the format reward comes from the
`format` scorer in `--scorer-config`, `FormatScorer`, beside the generation scorers.

A sample's metadata carries the tag, the original prompt and, for GenEval, the spec; `examples/experimental/promptrl/make_data.py`
writes them.
"""

import asyncio
import enum
import json
import re
from collections.abc import Mapping, Sequence

from miles.rollout.rm_hub.scorers import ImageMedia, Scorer
from miles.utils.retry_utils import NonRetryableError

FORMAT_SCORER = "format"
REWARD_TAG_KEY = "reward_tag"
ORIGINAL_PROMPT_KEY = "original_prompt"
GENEVAL_SPEC_KEY = "geneval_spec"

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


class RewardTag(str, enum.Enum):
    GENEVAL = "geneval"
    OCR = "ocr"


def format_reward(completion: str) -> float:
    return 1.0 if _ANSWER.search(completion) else 0.0


def refined_prompt(completion: str) -> str:
    answers = _ANSWER.findall(completion)
    text = answers[-1] if answers else completion
    return text.strip().replace("<answer>", "").replace("</answer>", "")


class FormatScorer:
    """`format_reward` as a reward pool scorer: the text it gets is the refiner's raw output, and it ignores the image."""

    def __init__(self, *, device) -> None:
        pass

    def score_batch(self, images: list[bytes], completions: list[str]) -> list[float]:
        return [format_reward(completion) for completion in completions]


def scorer_text(metadata: Mapping) -> str:
    """What the sample's generation scorer scores its image against."""
    tag = RewardTag(metadata[REWARD_TAG_KEY])
    if tag == RewardTag.GENEVAL:
        return json.dumps(metadata[GENEVAL_SPEC_KEY])
    return metadata[ORIGINAL_PROMPT_KEY]


async def generation_rewards(
    metadatas: Sequence[Mapping], images: Sequence[bytes], scorers: Mapping[str, Scorer]
) -> list[float | None]:
    """Each image's generation reward from the scorer its sample's tag names, in order; one `score` call per tag."""
    by_tag: dict[str, list[int]] = {}
    for index, metadata in enumerate(metadatas):
        by_tag.setdefault(RewardTag(metadata[REWARD_TAG_KEY]).value, []).append(index)
    if missing := sorted(set(by_tag) - set(scorers)):
        raise NonRetryableError(f"no scorer named {missing} in --scorer-config, which samples' reward tags name")
    tags = list(by_tag)
    scored = await asyncio.gather(
        *(
            scorers[tag].score(
                [ImageMedia(data=images[i]) for i in by_tag[tag]], [scorer_text(metadatas[i]) for i in by_tag[tag]]
            )
            for tag in tags
        )
    )
    in_order: list[float | None] = [None] * len(images)
    for tag, values in zip(tags, scored, strict=True):
        for index, value in zip(by_tag[tag], values, strict=True):
            in_order[index] = value
    return in_order


async def rewards(
    metadatas: Sequence[Mapping], completions: Sequence[str], images: Sequence[bytes], scorers: Mapping[str, Scorer]
) -> list[float | None]:
    """Each sample's format reward plus its generation reward, in order; None when either is None."""
    if FORMAT_SCORER not in scorers:
        raise NonRetryableError(f"no scorer named {FORMAT_SCORER!r} in --scorer-config")
    media = [ImageMedia(data=image) for image in images]
    formats, generations = await asyncio.gather(
        scorers[FORMAT_SCORER].score(media, list(completions)), generation_rewards(metadatas, images, scorers)
    )
    return [None if f is None or g is None else f + g for f, g in zip(formats, generations, strict=True)]
