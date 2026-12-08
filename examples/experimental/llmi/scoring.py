"""LLM-I's reward arithmetic: the image-count rules, r_tool, the judges' score parsers and the composed reward.

Ported line for line from LLM-I (https://github.com/ByteDance-BandAI/LLM-I at a20e409, Apache-2.0):
``verl/utils/reward_score/llmi_rm.py``, ``verl/utils/reward_score/judge_client.py`` (``extract_score``) and
``verl/workers/reward_manager/llmi.py`` (the composition and the logged components). Tool F1 is ours: no released
code computes the paper's Fig. 6 metric.
"""

import re
from dataclasses import dataclass

from examples.experimental.llmi.tags import TOOLS

# LLM-I's `image_num` codes: -1 asks for no image, 0 leaves it free, 99 asks for at least one.
NO_IMAGE, ANY_COUNT, AT_LEAST_ONE = -1, 0, 99
_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_LLM_TEXT = re.compile(r"Text:\s*(-?\d+)")
_LLM_IMAGE = re.compile(r"Image:\s*(-?\d+)")
_MLLM_QUALITY = re.compile(r"Image Quality:\s*(-?\d+)")
_MLLM_TASK = re.compile(r"Task Relevance:\s*(-?\d+)")
_MLLM_TEXT_IMAGE = re.compile(r"Text-Image Relevance:\s*(-?\d+)")
TOOL_DIFFICULTY_WEIGHTS = {"code": 0.4, "edit": 0.3, "search": 0.2, "diffusion": 0.1}


@dataclass(frozen=True)
class RewardWeights:
    """The factors `recipe/llmi/llmi_grpo.sh` passes to LLM-I's reward manager."""

    llm_text: float = 1.4
    llm_image: float = 0.6
    mllm_quality: float = 1.0
    mllm_ti: float = 1.0
    mllm_tq: float = 1.0
    llm: float = 0.5
    mllm: float = 0.3
    img_num: float = 0.2


@dataclass(frozen=True)
class JudgeScores:
    """Raw 1-5 judge scores, named as LLM-I names them: ``ti_rel`` is the MLLM judge's "Task Relevance"
    (image-question) and ``tq_rel`` its "Text-Image Relevance" (image-text)."""

    llm_text: int
    llm_image: int
    img_quality: int
    ti_rel: int
    tq_rel: int


def image_num_score(vlm_response: str, image_num: int) -> float:
    """The training rule: graded towards the requested count, 0.3 off per image past it."""
    valid_count = vlm_response.count("<image>")
    if image_num == NO_IMAGE:
        return 1 if valid_count == 0 else 0
    if image_num == ANY_COUNT:
        return 1
    if image_num == AT_LEAST_ONE:
        return 1 if valid_count > 0 else 0
    score = 1 if valid_count == image_num else valid_count / image_num
    if score > 1.0:
        score = max(0, 1.0 - (valid_count - image_num) * 0.3)
    return score


def image_num_score_eval(vlm_response: str, image_num: int) -> int:
    """The evaluation rule: the exact count, or 0."""
    valid_count = vlm_response.count("<image>")
    if image_num == NO_IMAGE:
        return 1 if valid_count == 0 else 0
    if image_num == ANY_COUNT:
        return 1
    if image_num == AT_LEAST_ONE:
        return 1 if valid_count > 0 else 0
    return 1 if image_num == valid_count else 0


def attempted_tools(stats: dict) -> set[str]:
    return {tool for tool, counts in stats.items() if counts["total"] > 0}


def succeeded_tools(stats: dict) -> set[str]:
    return {tool for tool, counts in stats.items() if counts["success"] > 0}


def calculate_r_tool(
    required_tools: set[str],
    attempted: set[str],
    succeeded: set[str],
    *,
    weights: dict[str, float] = TOOL_DIFFICULTY_WEIGHTS,
    beta: float = 0.5,
    tools_are_optional: bool = True,
) -> float:
    if not required_tools:
        if tools_are_optional:
            return 0.0
        return 1.0 if not attempted else 0.0
    denominator = sum(weights.get(t, 0) for t in required_tools)
    if denominator == 0:
        return 1.0 if not attempted else 0.0
    r_attempt = sum(weights.get(t, 0) for t in required_tools.intersection(attempted)) / denominator
    r_success = sum(weights.get(t, 0) for t in required_tools.intersection(succeeded)) / denominator
    return beta * r_success + (1 - beta) * r_attempt


def tool_f1(required_tools: set[str], attempted: set[str]) -> tuple[float, float, float]:
    """F1, precision and recall of the tools a response attempted against the prompt's listed tools; a response that
    attempts none on a prompt that lists none scores 1 on all three."""
    if not required_tools and not attempted:
        return 1.0, 1.0, 1.0
    hits = len(required_tools & attempted)
    precision = hits / len(attempted) if attempted else 0.0
    recall = hits / len(required_tools) if required_tools else 0.0
    return 2 * hits / (len(required_tools) + len(attempted)), precision, recall


def parse_llm_judge(output: str) -> tuple[int, int]:
    """``Text:`` and ``Image:`` of the LLM judge's answer, 1 for either it lacks."""
    clean = _THINK.sub("", output)
    text, image = _LLM_TEXT.search(clean), _LLM_IMAGE.search(clean)
    return int(text.group(1)) if text else 1, int(image.group(1)) if image else 1


def parse_mllm_judge(output: str) -> tuple[int, int, int]:
    """``Image Quality:``, ``Task Relevance:`` and ``Text-Image Relevance:`` of the MLLM judge's answer, 1 for any it
    lacks; unlike the LLM judge's, its answer keeps any ``<think>`` block."""
    matches = (_MLLM_QUALITY.search(output), _MLLM_TASK.search(output), _MLLM_TEXT_IMAGE.search(output))
    quality, task, text_image = (int(m.group(1)) if m else 1 for m in matches)
    return quality, task, text_image


def compose(
    *, img_num_score: float, judges: JudgeScores, r_tool: float, has_image: bool, weights: RewardWeights
) -> dict[str, float]:
    """The reward and the components LLM-I logs for one sample.

    The reward uses the MLLM scores as given (5/5/5 for a response with no image); the logged MLLM components of such a
    response are 0, as LLM-I's reward manager records them, so the batch means can leave them out.
    """
    llm_score = (weights.llm_text * judges.llm_text + weights.llm_image * judges.llm_image) / (
        weights.llm_text + weights.llm_image
    )
    llm_score = (llm_score - 1) / 4
    mllm_score = (
        weights.mllm_quality * judges.img_quality + weights.mllm_ti * judges.ti_rel + weights.mllm_tq * judges.tq_rel
    ) / (weights.mllm_quality + weights.mllm_ti + weights.mllm_tq)
    mllm_score = (mllm_score - 1) / 4
    score = weights.img_num * img_num_score + weights.mllm * mllm_score * img_num_score + weights.llm * llm_score
    logged_mllm = (judges.img_quality, judges.ti_rel, judges.tq_rel, mllm_score) if has_image else (0, 0, 0, 0)
    return {
        "img_num_score": img_num_score,
        "llm_text_score": judges.llm_text,
        "llm_image_score": judges.llm_image,
        "img_quality_score": logged_mllm[0],
        "ti_rel_score": logged_mllm[1],
        "tq_rel_score": logged_mllm[2],
        "llm_score": llm_score,
        "mllm_score": logged_mllm[3],
        "r_tool": r_tool,
        "score": score,
    }


def failed_components() -> dict[str, float]:
    """What LLM-I records for a sample whose tool or scoring stage raised: every component 0, reward 0."""
    zero_stats = {f"stats/{tool}_{field}": 0.0 for tool in TOOLS for field in ("total", "success", "success_rate")}
    return {
        **dict.fromkeys(
            (
                "img_num_score",
                "llm_text_score",
                "llm_image_score",
                "img_quality_score",
                "ti_rel_score",
                "tq_rel_score",
                "llm_score",
                "mllm_score",
                "r_tool",
                "score",
            ),
            0.0,
        ),
        **zero_stats,
    }


def stats_components(stats: dict) -> dict[str, float]:
    return {
        f"stats/{tool}_{field}": stats[tool][field] for tool in TOOLS for field in ("total", "success", "success_rate")
    }
