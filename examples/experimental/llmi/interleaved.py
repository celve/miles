"""Turn a response's ``<imgen>`` tags into images: run each valid tag's tool, edits after the image they edit, and
replace each tag with ``<image>`` or ``<fail_to_generate_image>``.

Ported from LLM-I's ``InterleavedGenerator`` (``imageutils/interleaved_gen.py`` at a20e409, Apache-2.0), with asyncio
in place of its thread pools: the same batches, dependencies, replacements and per-tool counts.
"""

import asyncio
import logging
import math
from typing import Protocol

from examples.experimental.llmi.tags import IMGEN_PATTERN, TOOLS, is_image_valid, parse_image_tag
from PIL import Image

logger = logging.getLogger(__name__)


class Tools(Protocol):
    """The four tools; each returns an image, or ``None`` or an exception for a failed call."""

    async def diffusion(self, prompt: str) -> Image.Image | None: ...

    async def search(self, query: str) -> Image.Image | None: ...

    async def code(self, code: str) -> Image.Image | None: ...

    async def edit(self, image: Image.Image, prompt: str) -> Image.Image | None: ...


def empty_stats() -> dict[str, dict]:
    return {tool: {"total": 0, "success": 0, "success_rate": 1.0} for tool in TOOLS}


async def interleaved_generation(
    content: str, tools: Tools, *, multimodal_inputs: list[Image.Image] | None = None, max_workers: int = 8
) -> tuple[str, list[Image.Image], dict[str, dict]]:
    """Return the text with every tag replaced, the images that came back in tag order, and per-tool counts."""
    tags = IMGEN_PATTERN.findall(content)
    if not tags:
        return content, [], empty_stats()

    initial_mm_len = len(multimodal_inputs) if multimodal_inputs else 0
    jobs = [_job(tag, i, initial_mm_len=initial_mm_len, total_tags=len(tags)) for i, tag in enumerate(tags)]
    results: list[tuple[Image.Image | None, str | None] | None] = [None] * len(jobs)
    pending = set(range(len(jobs)))
    semaphore = asyncio.Semaphore(max_workers)

    while pending:
        live_image_pool = (multimodal_inputs or []) + [res[0] if res is not None else None for res in results]
        runnable = [idx for idx in pending if _is_runnable(jobs[idx]["dependency"], results)]
        if not runnable:
            for idx in pending:
                results[idx] = (None, jobs[idx]["source"])
            break

        batch = [_run_job(tools, jobs[idx], len(tags), live_image_pool, semaphore) for idx in runnable]
        for idx, result in zip(runnable, await asyncio.gather(*batch), strict=True):
            results[idx] = result
            pending.remove(idx)

    return _replace_tags(content, results)


def _job(tag_info: str, index: int, *, initial_mm_len: int, total_tags: int) -> dict:
    data = parse_image_tag(tag_info)
    if not isinstance(data, dict) or "source" not in data:
        return {"tag_info": tag_info, "source": None, "dependency": math.inf}
    job = {"tag_info": tag_info, "source": data["source"], "dependency": None}
    if data["source"] == "edit":
        # An edit runs after the earlier tag whose image it edits; an index outside the images it could see never runs.
        try:
            img_index = int(data["params"].get("img_index", -1))
            if not 0 <= img_index < initial_mm_len + total_tags:
                job["dependency"] = math.inf
            elif img_index >= initial_mm_len:
                dependency = img_index - initial_mm_len
                job["dependency"] = math.inf if dependency >= index else dependency
        except Exception as e:
            logger.debug(f"edit tag {index} has no usable img_index: {e!r}")
            job["dependency"] = math.inf
    return job


async def _run_job(
    tools: Tools, job: dict, tag_len: int, live_image_pool: list, semaphore: asyncio.Semaphore
) -> tuple[Image.Image | None, str | None]:
    async with semaphore:
        try:
            return await _tag2image(tools, job["tag_info"], tag_len, live_image_pool)
        except Exception as e:
            logger.warning(f"image tag raised: {e!r}")
            return None, job["source"]


def _is_runnable(dependency, results: list) -> bool:
    if dependency is None:
        return True
    return isinstance(dependency, int) and results[dependency] is not None


async def _tag2image(
    tools: Tools, imagetag: str, tag_len: int, multimodal_inputs: list
) -> tuple[Image.Image | None, str | None]:
    mm_len = len(multimodal_inputs) if multimodal_inputs else 0
    if not is_image_valid(imagetag, tag_len, mm_len):
        return None, None
    data = parse_image_tag(imagetag)
    source = data["source"]
    params = data["params"]
    if source == "diffusion":
        return await tools.diffusion(params["prompt"]), source
    if source == "search":
        return await tools.search(params["query"]), source
    if source == "code":
        return await tools.code(params["code"]), source
    if not multimodal_inputs:
        return None, source
    try:
        image = multimodal_inputs[int(params["img_index"])].copy()
        return await tools.edit(image, params["prompt"]), source
    except Exception as e:
        logger.warning(f"edit of image {params['img_index']} failed: {e!r}")
        return None, source


def _replace_tags(content: str, results: list) -> tuple[str, list[Image.Image], dict[str, dict]]:
    stats = {tool: {"total": 0, "success": 0} for tool in TOOLS}
    images = []
    for image, source in results:
        if source is None:
            continue
        stats[source]["total"] += 1
        if isinstance(image, Image.Image):
            images.append(image)
            stats[source]["success"] += 1

    replacements = iter(results)
    processed = IMGEN_PATTERN.sub(
        lambda _match: "<image>" if isinstance(next(replacements)[0], Image.Image) else "<fail_to_generate_image>",
        content,
    )
    for counts in stats.values():
        counts["success_rate"] = round(counts["success"] / counts["total"], 4) if counts["total"] > 0 else 1.0
    return processed, images, stats
