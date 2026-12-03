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
    """Expands each image and clip into the tokens the engines expand it into."""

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
        image_settings = json.loads(processor_args.mm_process_config_json).get("image") or {}
        # The HF count reads only the resize settings; images under any other setting go through SGLang's processor.
        self.counts_images = set(image_settings) <= COUNTED_IMAGE_SETTINGS
        self.image_kwargs = count_kwargs(image_settings)
        self._counts: dict[str, int] = {}
        # SGLang's token-space processor, built at first use so a run of HF-counted images alone never loads it.
        self._token_space_processor = None
        self._token_space_processor_lock = asyncio.Lock()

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

    async def expand_images(self, paths: Sequence[str]) -> list[list[int]]:
        if self.counts_images:
            return [[self.placeholder_id] * self.count(path) for path in paths]
        processor = await self._processor(paths)
        return await _expand_each(
            paths,
            lambda path: processor.core.process(
                image_data=[path], input_ids=[self.placeholder_id], image_device=processor.image_device
            ),
        )

    async def expand_videos(self, paths: Sequence[str]) -> list[list[int]]:
        """Each clip's tokens, frames and timestamps included, as SGLang samples it under the run's caps."""
        processor = await self._processor(paths)
        return await _expand_each(
            paths,
            lambda path: processor.core.process(
                video_data=[path], input_ids=[self.video_placeholder_id], video_device="cpu"
            ),
        )

    async def _processor(self, paths: Sequence[str]):
        if paths and self._token_space_processor is None:
            # Sessions share this counter, and several reach their first media together at a batch's start.
            async with self._token_space_processor_lock:
                if self._token_space_processor is None:
                    self._token_space_processor = await asyncio.to_thread(
                        _build_token_space_processor, self.processor_args
                    )
        return self._token_space_processor


async def _expand_each(paths: Sequence[str], process) -> list[list[int]]:
    outputs = await asyncio.gather(*(process(path) for path in paths))
    return [output["input_ids"][0].tolist() for output in outputs]


def _build_token_space_processor(processor_args: RolloutEngineProcessorArgs):
    """The engines' token-space processor on this host's CPU, without the engines' feature cache, so the check
    decodes each media itself."""
    mm_process_config = json.loads(processor_args.mm_process_config_json)
    # The decode device changes no token, and this host may have no GPU.
    mm_process_config.pop("video_preprocessing_device", None)
    args = replace(
        processor_args,
        mm_process_config_json=json.dumps(mm_process_config, sort_keys=True),
        token_space_preprocess_cache_dir=None,
    )
    return build_trainer_processor(args, mm_processor_worker_num=1, mm_io_worker_num=1, device=torch.device("cpu"))


def build_image_token_counter(config: SessionServerConfig, tokenizer: Any) -> ImageTokenCounter | None:
    return media_token_counter(
        hf_checkpoint=config.hf_checkpoint,
        processor_args=config.rollout_engine_processor_args,
        tito_model=config.tito_model,
        tokenizer=tokenizer,
    )


def media_token_counter(
    *, hf_checkpoint: str, processor_args: RolloutEngineProcessorArgs | None, tito_model: str, tokenizer: Any
) -> ImageTokenCounter | None:
    """The counter for a run's media, or None off token space or for a family whose turns are not counted."""
    if processor_args is None or tito_model not in COUNTED_TITO_MODELS:
        return None
    processor = load_processor(hf_checkpoint, trust_remote_code=True)
    if processor is None:
        raise ValueError(f"--tito-model {tito_model} needs an image processor, but {hf_checkpoint!r} has none")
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


def _new_media(refs: list[str], new_placeholders: int, kind: str, *, start: int) -> list[str]:
    # As SGLang expands: a full expansion (start 0) uses every media, a partial one only the last few.
    if new_placeholders > len(refs) or (start == 0 and new_placeholders != len(refs)):
        raise UpstreamResponseError(
            f"the request expands {new_placeholders} {kind} placeholder(s) but its messages carry {len(refs)} {kind}(s)"
        )
    return refs[len(refs) - new_placeholders :]


async def expected_engine_prompt(request_body: dict[str, Any], counter: ImageTokenCounter) -> list[int]:
    start = request_body[MM_TOKEN_EXPANSION_START_LEN]
    ids = request_body["input_ids"]
    refs = collect_media_refs(request_body["messages"], None) or {}
    images = _new_media(refs.get("images", []), ids[start:].count(counter.placeholder_id), "image", start=start)
    videos = _new_media(refs.get("videos", []), ids[start:].count(counter.video_placeholder_id), "video", start=start)
    expansions = {
        counter.placeholder_id: await counter.expand_images(images),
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
