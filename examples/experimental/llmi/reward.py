"""LLM-I's reward as `--custom-rm-path examples.experimental.llmi.reward.llmi_rm`, and its per-step logging as
`--custom-rollout-log-function-path` / `--custom-eval-rollout-log-function-path` `...reward.log_rollout_data` /
`...reward.log_eval_rollout_data`.

What LLM-I's reward manager (``verl/workers/reward_manager/llmi.py`` at a20e409) does for one response: drop any
``<think>`` block, run its ``<imgen>`` tags' tools, score the image count (graded for ``split == "train"``, exact
otherwise), ask both judges, and return R = 0.2·rule + 0.5·llm + 0.3·mllm·rule. A response with no image gets MLLM
5/5/5 and one with more than 10 gets 1/1/1 without a call; empty text scores text 1; a stage that raises scores 0. The
reward is never ``None``, which would drop the group. Prompts come from `make_data.py`, whose metadata carries the
dataset's ``data_source`` and ``extra_info``.
"""

import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass

import numpy as np
from examples.experimental.llmi.interleaved import interleaved_generation
from examples.experimental.llmi.judges import Judges
from examples.experimental.llmi.scoring import (
    JudgeScores,
    RewardWeights,
    attempted_tools,
    calculate_r_tool,
    compose,
    failed_components,
    image_num_score,
    image_num_score_eval,
    stats_components,
    succeeded_tools,
    tool_f1,
)
from examples.experimental.llmi.tags import IMGEN_PATTERN, TOOLS
from examples.experimental.llmi.tools import ENGINE_TIMEOUT_SECS, LlmiTools, SerpApiImageSearch
from PIL import Image

from miles.rollout.generate_utils.image_generation import image_generation_client
from miles.rollout.sglang_rollout import get_model_url
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.metric_utils import compute_rollout_step
from miles.utils.retry_utils import NonRetryableError
from miles.utils.tracking_utils import tracking
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

REWARD_KEY = "llmi_reward"
INTERLEAVED_SOURCES = ("interleaved", "interleaved_mm")
_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_MAX_JUDGED_IMAGES = 10
# The components LLM-I's metrics average only over samples whose MLLM components are not 0 (those with an image).
_NONZERO_MEAN_KEYS = ("mllm_score", "img_quality_score", "ti_rel_score", "tq_rel_score")
_MEAN_KEYS = ("img_num_score", "llm_score", "llm_text_score", "llm_image_score", "r_tool")


class LlmiRewardConfig(BaseConfig):
    llmi_llm_judge_model: A[str, Arg(help="The LLM judge's name in --sglang-config.")] = "llm_judge"
    llmi_mllm_judge_model: A[str, Arg(help="The MLLM judge's name in --sglang-config.")] = "mllm_judge"
    llmi_diffusion_model: A[str, Arg(help="The Qwen-Image engine's name in --sglang-config.")] = "qwen_image"
    llmi_edit_model: A[str, Arg(help="The Qwen-Image-Edit engine's name in --sglang-config.")] = "qwen_image_edit"
    llmi_diffusion_max_concurrency: A[
        int | None, Arg(help="Image requests in flight to the diffusion model; one per engine keeps them unqueued.")
    ] = None
    llmi_edit_max_concurrency: A[int | None, Arg(help="Edit requests in flight to the edit model.")] = None
    llmi_mllm_max_pixels: A[
        int, Arg(help="Scale each image the MLLM judge sees to at most this many pixels first; 0 sends it as is.")
    ] = (28 * 28 * 1000)
    llmi_code_python: A[str | None, Arg(help="The interpreter the code tool runs; unset, this process's.")] = None
    llmi_serpapi_key_env: A[str, Arg(help="The environment variable holding the SerpAPI key.")] = "SERP_API_KEY"
    llmi_max_tool_samples: A[int, Arg(help="Responses whose tools run at once (LLM-I's vlm_max_workers).")] = 6
    llmi_max_tool_calls: A[int, Arg(help="Tool calls of one response at once (LLM-I's per-response pool).")] = 8
    llmi_max_judged_samples: A[int, Arg(help="Responses being judged at once (LLM-I's score_max_workers).")] = 8
    llmi_image_dir: A[str | None, Arg(help="Save every image a tool returns here, as PNG; unset saves none.")] = None
    llmi_llm_text_factor: A[float, Arg()] = RewardWeights.llm_text
    llmi_llm_image_factor: A[float, Arg()] = RewardWeights.llm_image
    llmi_mllm_quality_factor: A[float, Arg()] = RewardWeights.mllm_quality
    llmi_mllm_ti_factor: A[float, Arg()] = RewardWeights.mllm_ti
    llmi_mllm_tq_factor: A[float, Arg()] = RewardWeights.mllm_tq
    llmi_llm_factor: A[float, Arg()] = RewardWeights.llm
    llmi_mllm_factor: A[float, Arg()] = RewardWeights.mllm
    llmi_img_num_factor: A[float, Arg()] = RewardWeights.img_num


class LlmiLogConfig(BaseConfig):
    llmi_sample_log: A[str | None, Arg(help="Directory for one JSONL of scored samples per rollout and eval.")] = None


@dataclass
class _State:
    tools: LlmiTools
    judges: Judges
    weights: RewardWeights
    tool_samples: asyncio.Semaphore
    judged_samples: asyncio.Semaphore


_states: dict[tuple[asyncio.AbstractEventLoop, str], _State] = {}


async def llmi_rm(args, sample: Sample, **kwargs) -> float:
    state = _state(args)
    metadata = sample.metadata
    response = _THINK.sub("", sample.response) if "<think>" in sample.response else sample.response
    started = time.time()
    try:
        async with state.tool_samples:
            vlm_text, images, stats = await interleaved_generation(
                response, state.tools, max_workers=args.llmi_max_tool_calls
            )
    except Exception as e:
        logger.warning(f"tool stage of sample {sample.index} raised: {e!r}")
        return _record(sample, failed_components() | {"failed_stage": "tools", "tool_secs": time.time() - started})
    tool_secs = time.time() - started
    try:
        async with state.judged_samples:
            parts = await _score(
                state, response=response, vlm_text=vlm_text, images=images, stats=stats, metadata=metadata
            )
    except Exception as e:
        logger.warning(f"scoring stage of sample {sample.index} raised: {e!r}")
        return _record(sample, failed_components() | {"failed_stage": "score", "tool_secs": tool_secs})
    parts |= {
        "tool_secs": tool_secs,
        "judge_secs": time.time() - started - tool_secs,
        "vlm_response": vlm_text,
        "tags": len(IMGEN_PATTERN.findall(response)),
        "image_paths": _save_images(args.llmi_image_dir, images),
    }
    return _record(sample, parts)


llmi_rm.config_class = LlmiRewardConfig


def _record(sample: Sample, parts: dict) -> float:
    sample.metadata[REWARD_KEY] = parts
    return parts["score"]


async def _score(state: _State, *, response: str, vlm_text: str, images: list, stats: dict, metadata: dict) -> dict:
    """LLM-I's ``compute_score`` and the reward manager's composition; raises where LLM-I's would."""
    data_source, extra_info = metadata["data_source"], metadata["extra_info"]
    if data_source not in INTERLEAVED_SOURCES:
        # LLM-I's compute_score returns None for any other source, and unpacking that fails the sample.
        raise ValueError(f"LLM-I scores only {INTERLEAVED_SOURCES}, got data_source {data_source!r}")
    count_rule = image_num_score if extra_info["split"] == "train" else image_num_score_eval
    img_num = count_rule(vlm_text, extra_info["image_num"])
    required, attempted = set(extra_info["tools"]), attempted_tools(stats)
    r_tool = calculate_r_tool(required, attempted, succeeded_tools(stats))

    question = extra_info["question"]
    llm_call = asyncio.ensure_future(state.judges.llm(answer=response, question=question))
    mllm_ok = True
    if "<image>" not in vlm_text:
        mllm = (5, 5, 5)
    elif vlm_text.count("<image>") > _MAX_JUDGED_IMAGES:
        mllm = (1, 1, 1)
    else:
        mllm, mllm_ok = await state.judges.mllm(answer=vlm_text, question=question, images=images)
    (llm_text, llm_image), llm_ok = await llm_call
    if vlm_text.replace("<image>", "").strip() == "":
        llm_text = 1

    judges = JudgeScores(llm_text=llm_text, llm_image=llm_image, img_quality=mllm[0], ti_rel=mllm[1], tq_rel=mllm[2])
    parts = compose(
        img_num_score=img_num, judges=judges, r_tool=r_tool, has_image="<image>" in vlm_text, weights=state.weights
    )
    f1, precision, recall = tool_f1(required, attempted)
    return (
        parts
        | stats_components(stats)
        | {
            "tool_f1": f1,
            "tool_precision": precision,
            "tool_recall": recall,
            "llm_judge_ok": llm_ok,
            "mllm_judge_ok": mllm_ok,
            "images": len(images),
        }
    )


def _state(args) -> _State:
    """Clients and caps shared by every sample this event loop scores with the same settings; an unknown model name
    raises here, outside the per-sample catch."""
    settings = {
        name: getattr(args, name) for name in LlmiRewardConfig.model_fields
    }  # config-access-exempt: own fields
    key = (asyncio.get_running_loop(), json.dumps([settings, args.sglang_model_routers], sort_keys=True, default=str))
    if key not in _states:
        if not args.rollout_skip_special_tokens:
            raise NonRetryableError("llmi_rm scores the decoded response: run with --rollout-skip-special-tokens")
        tools = LlmiTools(
            diffusion_client=image_generation_client(
                args,
                args.llmi_diffusion_model,
                timeout_secs=ENGINE_TIMEOUT_SECS,
                max_retries=0,
                max_concurrency=args.llmi_diffusion_max_concurrency,
            ),
            edit_client=image_generation_client(
                args,
                args.llmi_edit_model,
                timeout_secs=ENGINE_TIMEOUT_SECS,
                max_retries=0,
                max_concurrency=args.llmi_edit_max_concurrency,
            ),
            searcher=SerpApiImageSearch(os.environ.get(args.llmi_serpapi_key_env)),
            python=args.llmi_code_python or sys.executable,
        )
        judges = Judges(
            llm_url=get_model_url(args, args.llmi_llm_judge_model, "/v1/chat/completions", strict=True),
            mllm_url=get_model_url(args, args.llmi_mllm_judge_model, "/v1/chat/completions", strict=True),
            mllm_max_pixels=args.llmi_mllm_max_pixels,
        )
        weights = RewardWeights(
            llm_text=args.llmi_llm_text_factor,
            llm_image=args.llmi_llm_image_factor,
            mllm_quality=args.llmi_mllm_quality_factor,
            mllm_ti=args.llmi_mllm_ti_factor,
            mllm_tq=args.llmi_mllm_tq_factor,
            llm=args.llmi_llm_factor,
            mllm=args.llmi_mllm_factor,
            img_num=args.llmi_img_num_factor,
        )
        if not tools.searcher.has_key:
            logger.warning(f"${args.llmi_serpapi_key_env} is unset: every search tag fails")
        _states[key] = _State(
            tools=tools,
            judges=judges,
            weights=weights,
            tool_samples=asyncio.Semaphore(args.llmi_max_tool_samples),
            judged_samples=asyncio.Semaphore(args.llmi_max_judged_samples),
        )
    return _states[key]


def _save_images(image_dir: str | None, images: list[Image.Image]) -> list[str]:
    if image_dir is None or not images:
        return []
    try:
        os.makedirs(image_dir, exist_ok=True)
    except OSError as e:
        logger.warning(f"could not make the image directory {image_dir}: {e!r}")
        return []
    stem = uuid.uuid4().hex
    paths = []
    for i, image in enumerate(images):
        path = os.path.join(image_dir, f"{stem}_{i}.png")
        try:
            image.save(path, format="PNG")
        except Exception as e:
            logger.warning(f"could not save image {path}: {e!r}")
            continue
        paths.append(path)
    return paths


def llmi_metrics(parts: list[dict]) -> dict[str, float]:
    """LLM-I's training metrics (``score/*``, as its ``metric_utils`` computes them), plus per-tool counts, tool F1,
    failures and latencies, over the scored samples of one rollout or eval."""
    metrics = {f"score/{key}": float(np.mean([p[key] for p in parts])) for key in _MEAN_KEYS}
    metrics["score/overall_score"] = float(np.mean([p["score"] for p in parts]))
    with_image = [p for p in parts if p["img_quality_score"] != 0]
    for key in _NONZERO_MEAN_KEYS:
        values = [p[key] for p in parts if p[key] != 0] if key != "mllm_score" else [p[key] for p in with_image]
        if values:
            metrics[f"score/{key}"] = float(np.mean(values))
    for tool in TOOLS:
        total = sum(p[f"stats/{tool}_total"] for p in parts)
        success = sum(p[f"stats/{tool}_success"] for p in parts)
        metrics[f"stats/{tool}_total"] = float(total)
        metrics[f"stats/{tool}_success"] = float(success)
        if total:
            metrics[f"stats/{tool}_success_rate"] = success / total
    scored = [p for p in parts if "failed_stage" not in p]
    metrics["failed_samples"] = float(len(parts) - len(scored))
    if scored:
        for key in ("tool_f1", "tool_precision", "tool_recall", "images", "tags"):
            metrics[key] = float(np.mean([p[key] for p in scored]))
        metrics["llm_judge_failures"] = float(sum(not p["llm_judge_ok"] for p in scored))
        metrics["mllm_judge_failures"] = float(sum(not p["mllm_judge_ok"] for p in scored))
        for key in ("tool_secs", "judge_secs"):
            values = [p[key] for p in scored]
            metrics[f"{key}_p50"] = float(np.percentile(values, 50))
            metrics[f"{key}_max"] = float(max(values))
    return metrics


def validation_metrics(parts: list[dict]) -> dict[str, float]:
    """veRL's validation means of every component LLM-I's reward manager records, zeros included."""
    keys = [k for k, v in failed_components().items() if isinstance(v, float) and not k.endswith("_success_rate")]
    return {f"val/{key}": float(np.mean([p[key] for p in parts])) for key in keys}


def log_rollout_data(rollout_id, args, samples: list[Sample], rollout_extra_metrics, rollout_time) -> bool:
    """`--custom-rollout-log-function-path`: LLM-I's components per step, under ``rollout/llmi/``."""
    scored = [s for s in samples if REWARD_KEY in s.metadata]
    if scored:
        metrics = {f"rollout/llmi/{k}": v for k, v in llmi_metrics([s.metadata[REWARD_KEY] for s in scored]).items()}
        metrics["rollout/llmi/unscored"] = float(len(samples) - len(scored))
        metrics["rollout/step"] = compute_rollout_step(args, rollout_id)
        logger.info(f"llmi rollout {rollout_id}: {json.dumps(metrics)}")
        tracking.log(args, metrics, step_key="rollout/step")
        _write_samples(args.llmi_sample_log, f"rollout_{rollout_id:05d}.jsonl", scored)
    return False


log_rollout_data.config_class = LlmiLogConfig


def log_eval_rollout_data(rollout_id, args, data: dict, extra_metrics) -> bool:
    """`--custom-eval-rollout-log-function-path`: per eval dataset, LLM-I's components under ``eval/<name>/llmi/``."""
    metrics = {}
    for name, result in data.items():
        scored = [s for s in result.get("samples") or [] if REWARD_KEY in s.metadata]
        if not scored:
            continue
        parts = [s.metadata[REWARD_KEY] for s in scored]
        metrics |= {f"eval/{name}/llmi/{k}": v for k, v in (llmi_metrics(parts) | validation_metrics(parts)).items()}
        _write_samples(args.llmi_sample_log, f"eval_{rollout_id:05d}_{name}.jsonl", scored)
    if metrics:
        metrics["eval/step"] = compute_rollout_step(args, rollout_id)
        logger.info(f"llmi eval {rollout_id}: {json.dumps(metrics)}")
        tracking.log(args, metrics, step_key="eval/step")
    return False


log_eval_rollout_data.config_class = LlmiLogConfig


def _write_samples(directory: str | None, filename: str, samples: list[Sample]) -> None:
    if directory is None:
        return
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, filename), "w") as f:
        for s in samples:
            row = {"index": s.index, "group": s.group_index, "reward": s.reward, "response": s.response}
            row |= {"extra_info": s.metadata.get("extra_info"), **s.metadata[REWARD_KEY]}
            f.write(json.dumps(row, default=str) + "\n")
