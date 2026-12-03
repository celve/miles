import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch
from PIL import Image

from miles.backends.training_utils.data.token_space_media_process import (
    RolloutEngineProcessorArgs,
    build_trainer_processor,
)
from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.errors import UpstreamResponseError
from miles.rollout.session.token_space import MM_TOKEN_EXPANSION_START_LEN
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizerType
from miles.utils.media_refs import collect_media_refs
from miles.utils.processing_utils import load_processor

COUNTED_TITO_MODELS = frozenset(
    {TITOTokenizerType.QWEN3_VL.value, TITOTokenizerType.QWEN35.value, TITOTokenizerType.QWEN38_SMALL.value}
)
COUNTED_IMAGE_SETTINGS = frozenset({"min_pixels", "max_pixels", "size"})
# A turn carrying any other media (audio) keeps the prefix check.
COUNTED_MEDIA = frozenset({"images", "videos"})


def count_kwargs(image_kwargs: dict[str, Any]) -> dict[str, Any]:
    size = image_kwargs.get("size")
    rest = {key: value for key, value in image_kwargs.items() if key != "size"}
    if not isinstance(size, dict):
        return rest
    return {"min_pixels": size["shortest_edge"], "max_pixels": size["longest_edge"], **rest}


class ImageTokenCounter:
    """Counts each image's tokens, and expands each clip into the tokens the engines expand it into."""

    def __init__(
        self,
        processor: Any,
        placeholder_id: int,
        video_placeholder_id: int,
        processor_args: RolloutEngineProcessorArgs,
    ) -> None:
        self.processor = processor
        self.placeholder_id = placeholder_id
        self.video_placeholder_id = video_placeholder_id
        self.processor_args = processor_args
        self.image_kwargs = count_kwargs(json.loads(processor_args.mm_process_config_json).get("image") or {})
        self._counts: dict[str, int] = {}
        # SGLang's token-space processor, built at the first clip so image-only runs never load it.
        self._video_processor = None

    def count(self, path: str) -> int:
        cached = self._counts.get(path)
        if cached is not None:
            return cached
        with Image.open(path) as handle:
            size = (handle.height, handle.width)
        count = int(
            self.processor._get_num_multimodal_tokens(image_sizes=[size], **self.image_kwargs).num_image_tokens[0]
        )
        if count <= 0:
            raise ValueError(f"{path} ({size[1]}x{size[0]}) expands into {count} tokens")
        self._counts[path] = count
        return count

    async def expand_videos(self, paths: Sequence[str]) -> list[list[int]]:
        """Each clip's tokens, frames and timestamps included, as SGLang samples it under the run's caps."""
        if not paths:
            return []
        if self._video_processor is None:
            self._video_processor = await asyncio.to_thread(_build_video_processor, self.processor_args)
        outputs = await asyncio.gather(
            *(
                self._video_processor.process(
                    video_data=[path], input_ids=[self.video_placeholder_id], video_device="cpu"
                )
                for path in paths
            )
        )
        return [output["input_ids"][0].tolist() for output in outputs]


def _build_video_processor(processor_args: RolloutEngineProcessorArgs):
    """The engines' token-space processor on this host's CPU, without the engines' feature cache, so the check
    decodes each clip itself."""
    mm_process_config = json.loads(processor_args.mm_process_config_json)
    # The decode device changes no token, and this host may have no GPU.
    mm_process_config.pop("video_preprocessing_device", None)
    args = replace(
        processor_args,
        mm_process_config_json=json.dumps(mm_process_config, sort_keys=True),
        token_space_preprocess_cache_dir=None,
    )
    return build_trainer_processor(
        args, mm_processor_worker_num=1, mm_io_worker_num=1, device=torch.device("cpu")
    ).core


def build_image_token_counter(config: SessionServerConfig, tokenizer: Any) -> ImageTokenCounter | None:
    processor_args = config.rollout_engine_processor_args
    if processor_args is None or config.tito_model not in COUNTED_TITO_MODELS:
        return None
    if not set(json.loads(processor_args.mm_process_config_json).get("image") or {}) <= COUNTED_IMAGE_SETTINGS:
        return None
    processor = load_processor(config.hf_checkpoint, trust_remote_code=True)
    if processor is None:
        raise ValueError(
            f"--tito-model {config.tito_model} needs an image processor, but {config.hf_checkpoint!r} has none"
        )
    placeholder_id, video_placeholder_id = (
        _placeholder_id(tokenizer, token) for token in (processor.image_token, processor.video_token)
    )
    return ImageTokenCounter(processor, placeholder_id, video_placeholder_id, processor_args)


def _placeholder_id(tokenizer: Any, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == tokenizer.unk_token_id:
        raise ValueError(f"tokenizer does not know the media placeholder {token!r}")
    return int(token_id)


def expand_input_ids(ids: Sequence[int], expansions: Mapping[int, Sequence[Sequence[int]]]) -> list[int]:
    """``ids`` with each placeholder of ``expansions`` replaced by its media's tokens, in order."""
    for placeholder_id, media in expansions.items():
        found = sum(1 for token_id in ids if token_id == placeholder_id)
        if found != len(media):
            raise ValueError(f"prompt has {found} placeholder token(s) {placeholder_id} but {len(media)} media")
    expanded: list[int] = []
    taken = dict.fromkeys(expansions, 0)
    for token_id in ids:
        if token_id in expansions:
            expanded.extend(expansions[token_id][taken[token_id]])
            taken[token_id] += 1
        else:
            expanded.append(token_id)
    return expanded


def carries_only_counted_media(request_body: dict[str, Any]) -> bool:
    return set(collect_media_refs(request_body.get("messages") or [], None) or {}) <= COUNTED_MEDIA


def _new_media(refs: list[str], new_placeholders: int, kind: str) -> list[str]:
    if new_placeholders > len(refs):
        raise UpstreamResponseError(
            f"the request expands {new_placeholders} {kind} placeholder(s) but its messages carry {len(refs)} {kind}(s)"
        )
    return refs[len(refs) - new_placeholders :]


async def expected_engine_prompt(request_body: dict[str, Any], counter: ImageTokenCounter) -> list[int]:
    start = request_body[MM_TOKEN_EXPANSION_START_LEN]
    ids = request_body["input_ids"]
    refs = collect_media_refs(request_body["messages"], None) or {}
    images = _new_media(refs.get("images", []), ids[start:].count(counter.placeholder_id), "image")
    videos = _new_media(refs.get("videos", []), ids[start:].count(counter.video_placeholder_id), "video")
    expansions = {
        counter.placeholder_id: [[counter.placeholder_id] * counter.count(path) for path in images],
        counter.video_placeholder_id: await counter.expand_videos(videos),
    }
    return ids[:start] + expand_input_ids(ids[start:], expansions)


async def assert_engine_expansion_matches(
    request_body: dict[str, Any], choice: dict[str, Any], counter: ImageTokenCounter
) -> None:
    if MM_TOKEN_EXPANSION_START_LEN not in request_body:
        return
    effective = choice.get("prompt_token_ids")
    if not isinstance(effective, list):
        raise UpstreamResponseError(
            "the engine did not return the expanded prompt it ran; it needs --enable-token-space-processor"
        )
    expected = await expected_engine_prompt(request_body, counter)
    if effective == expected:
        return
    first_diff = next(
        (i for i, (a, b) in enumerate(zip(effective, expected, strict=False)) if a != b),
        min(len(effective), len(expected)),
    )
    raise UpstreamResponseError(
        f"the engine's expanded prompt differs from the session server's: engine has {len(effective)} tokens, "
        f"expected {len(expected)} (first difference at index {first_diff}); the engine's media processing "
        "disagrees with --hf-checkpoint's processor or the run's --sglang-mm-process-config, or the media were "
        "dropped on the way"
    )
