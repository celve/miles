"""OCR accuracy of an image, FlowGRPO's rule (yifan123/flow_grpo@879042c, `flow_grpo/ocr.py` 14-61), as a reward pool
scorer on PNG bytes. The reading and the rule are `miles.rollout.rm_hub.ocr.OcrScorer`'s: PaddleOCR 2.x in English on the
CPU without the angle classifier, and 1 - min(edit distance, len(target)) / len(target) on lowercased texts without
spaces, or 1 when the target appears in the reading.

The target is the text between the prompt's first two double quotes; pass the original prompt, not a rewrite. PaddleOCR
gets the PNG's RGB array, as FlowGRPO feeds it.
"""

import io
import logging

import numpy as np
from PIL import Image, UnidentifiedImageError

from miles.rollout.rm_hub.ocr import OcrScorer

logger = logging.getLogger(__name__)


def ocr_target(prompt: str) -> str | None:
    """The text a prompt asks to render, or None for a prompt with no quote or an empty quoted span."""
    parts = prompt.split('"')
    if len(parts) < 2 or not parts[1].replace(" ", ""):
        return None
    return parts[1]


class OCRScorer:
    def __init__(self, *, device) -> None:
        self._scorer = OcrScorer()

    def score_batch(self, images: list[bytes], prompts: list[str]) -> list[float | None]:
        """Each image's reward against its prompt's quoted text; None for an image that does not decode or a prompt
        with nothing quoted (FlowGRPO would crash on both)."""
        return [self._score(image, prompt) for image, prompt in zip(images, prompts, strict=True)]

    def _score(self, image: bytes, prompt: str) -> float | None:
        pixels = _decode(image)
        if ocr_target(prompt) is None or pixels is None:
            logger.warning(f"OCR cannot score: prompt {prompt!r:.200}, image decoded: {pixels is not None}")
            return None
        return self._scorer(pixels, prompt)


def _decode(image: bytes) -> np.ndarray | None:
    try:
        return np.array(Image.open(io.BytesIO(image)).convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError):
        return None
