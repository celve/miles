"""Our GenEval, OCR and format rewards against the values the references' own code gave on the same inputs, recorded by
`make_fixtures.py`: GenEval through the server's scoring path with its detector and CLIP replaced by each case's
recorded output, OCR through `OCRScorer` with PaddleOCR's lines replaced the same way."""

import base64
import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from examples.experimental.promptrl import geneval_server
from PIL import Image

from miles.rollout.rm_hub.image.ocr import OCRScorer
from miles.rollout.rm_hub.promptrl import format_reward, refined_prompt

_FIXTURES = Path(__file__).parent
_CANVAS = 512
_COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
# Cases whose correctness turns on how np.argsort orders equal confidences, which differs between CPUs (x86 AVX-512
# fails case 18, arm64 passes it); GenEval and the release sort the same way, and every case's score is order-free.
_TIE_ORDER_DEPENDENT = frozenset(
    {4, 18, 22, 61, 78, 88, 115, 124, 141, 155, 172, 182, 321, 342, 360, 366, 373, 379, 385, 394}
)


def _cases(name: str) -> list[dict]:
    return json.loads((_FIXTURES / name).read_text())


def _canvas_png() -> bytes:
    # make_fixtures.py's canvas: each pixel encodes its coordinates, so a crop's corner names its box.
    y, x = np.mgrid[0:_CANVAS, 0:_CANVAS]
    pixels = np.stack([x % 256, y % 256, (x // 256) * 16 + (y // 256)], axis=-1).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


class _RecordedModels:
    """Stands in for Mask2Former and CLIP: the case's boxes, and each crop's color from the case's table."""

    def __init__(self, classnames: list[str]) -> None:
        self.classnames = classnames
        self.case: dict = {}

    def models(self) -> geneval_server.Models:
        return geneval_server.Models(
            device="cpu",
            detector=None,
            inference_detector=self._detect,
            clip=None,
            transform=lambda crop: torch.tensor(crop.getpixel((0, 0))),
            tokenizer=None,
            zero_shot_classifier=lambda *args: None,
            run_classification=self._classify,
        )

    def _detect(self, detector, images):
        bbox = [
            np.array([box[:5] for box in self.case["objects"].get(name, [])], dtype=np.float32).reshape(-1, 5)
            for name in self.classnames
        ]
        return [(bbox, None) for _ in images]

    def _classify(self, clip, classifier, loader, device):
        colors = {(box[0], box[1]): box[5] for boxes in self.case["objects"].values() for box in boxes}
        logits = []
        for corners, _ in loader:
            for r, g, b in corners.tolist():
                row = torch.zeros(len(_COLORS))
                row[_COLORS.index(colors[((b // 16) * 256 + r, (b % 16) * 256 + g)])] = 1.0
                logits.append(row)
        return torch.stack(logits), None


def test_geneval_matches_the_release_and_the_official_evaluator():
    recorded = _RecordedModels(geneval_server._OBJECT_NAMES.read_text().splitlines())
    geneval = geneval_server.GenEval(recorded.models())
    image = base64.b64encode(_canvas_png()).decode()
    cases = _cases("geneval_cases.json")
    assert {case["spec"]["tag"] for case in cases} == {
        "single_object",
        "two_object",
        "counting",
        "colors",
        "position",
        "color_attr",
    }
    for index, case in enumerate(cases):
        recorded.case = case
        body = json.dumps({"images": [image], "specs": [case["spec"]]}).encode()
        (result,) = geneval_server.answer(geneval, body)["results"]
        assert result["score"] == pytest.approx(case["release_score"], abs=1e-12), case
        assert case["official_correct"] == case["release_correct"], case
        if index not in _TIE_ORDER_DEPENDENT:
            assert result["correct"] == case["official_correct"], case


@pytest.fixture
def paddle(monkeypatch):
    """PaddleOCR answering the lines `paddle.lines` holds, or raising for "raise"."""

    class PaddleOCR:
        lines = None

        def __init__(self, **kwargs):
            assert kwargs == {"use_angle_cls": False, "lang": "en", "use_gpu": False, "show_log": False}

        def ocr(self, image, cls):
            assert cls is False and image.dtype == np.uint8 and image.shape[-1] == 3
            if PaddleOCR.lines == "raise":
                raise RuntimeError("recorded failure")
            return [PaddleOCR.lines]

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
    return PaddleOCR


def test_ocr_matches_flowgrpo(paddle):
    scorer = OCRScorer(device=torch.device("cpu"))
    png = _canvas_png()
    for case in _cases("ocr_cases.json"):
        paddle.lines = case["lines"]
        (reward,) = scorer.score_batch([png], [case["prompt"]])
        assert reward == pytest.approx(case["flowgrpo_reward"], abs=1e-12), case


def test_format_and_refined_prompt_match_the_release():
    for case in _cases("format_cases.json"):
        assert format_reward(case["completion"]) == case["release_format"], case
        assert refined_prompt(case["completion"]) == case["release_refined"], case
