"""OCR accuracy of an image, FlowGRPO's rule (yifan123/flow_grpo@879042c, `flow_grpo/ocr.py` 14-61), as a reward pool
scorer on PNG bytes: PaddleOCR 2.x in English on the CPU, without the angle classifier.

The target is the text between the prompt's first two double quotes; pass the original prompt, not a rewrite. Both
texts are lowercased with spaces removed, and the reward is 1 when the target appears in the recognised text, else
1 - min(edit distance, len(target)) / len(target). PaddleOCR gets the PNG's RGB array, as FlowGRPO feeds it.
"""

import io
import logging

import numpy as np
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)


def ocr_target(prompt: str) -> str | None:
    """The text a prompt asks to render, or None for a prompt with no quote or an empty quoted span."""
    parts = prompt.split('"')
    if len(parts) < 2 or not _normalize(parts[1]):
        return None
    return parts[1]


def ocr_reward(lines: list | None, target: str) -> float:
    """The reward of PaddleOCR's lines for one image (`result[0]`: `[box, (text, confidence)]` each, or None)."""
    recognized = _normalize("".join(text if confidence > 0 else "" for _, (text, confidence) in lines or []))
    target = _normalize(target)
    distance = 0 if target in recognized else edit_distance(recognized, target)
    # Many unrelated recognised characters cost at most the whole target.
    return 1 - min(distance, len(target)) / len(target)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance: insertions, deletions and substitutions, each costing 1."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def _normalize(text: str) -> str:
    return text.replace(" ", "").lower()


class OCRScorer:
    def __init__(self, *, device) -> None:
        _patch_numpy_for_imgaug()
        # Imported here: PaddleOCR is installed only for OCR runs (paddleocr 2.9.1, paddlepaddle 2.6.2).
        from paddleocr import PaddleOCR

        self._ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=False, show_log=False)

    def score_batch(self, images: list[bytes], prompts: list[str]) -> list[float | None]:
        """Each image's reward against its prompt's quoted text; None for an image that does not decode or a prompt
        with nothing quoted (FlowGRPO would crash on both)."""
        return [self._score(image, prompt) for image, prompt in zip(images, prompts, strict=True)]

    def _score(self, image: bytes, prompt: str) -> float | None:
        target = ocr_target(prompt)
        pixels = _decode(image)
        if target is None or pixels is None:
            logger.warning(f"OCR cannot score: target {target!r}, image decoded: {pixels is not None}")
            return None
        try:
            result = self._ocr.ocr(pixels, cls=False)
        except Exception as e:
            # FlowGRPO scores a failed reading as the full distance, which is 0.
            logger.warning(f"OCR failed: {e!r}")
            return 0.0
        return ocr_reward(result[0], target)


def _decode(image: bytes) -> np.ndarray | None:
    try:
        decoded = Image.open(io.BytesIO(image))
        return np.array(decoded.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def _patch_numpy_for_imgaug() -> None:
    # paddleocr 2.x imports imgaug, which still reads np.sctypes (removed in numpy 2).
    if not hasattr(np, "sctypes"):  # config-access-exempt: numpy 2 removed sctypes
        np.sctypes = {
            "int": [np.int8, np.int16, np.int32, np.int64],
            "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
            "float": [np.float16, np.float32, np.float64],
            "complex": [np.complex64, np.complex128],
            "others": [bool, object, bytes, str, np.void],
        }
