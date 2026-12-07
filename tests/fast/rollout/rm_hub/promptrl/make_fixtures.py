"""Record the reference values `test_promptrl_parity.py` checks against, by running the references' own code with their
models replaced by recorded outputs:

- GenEval: the release's service closure (G-U-N/UniRL@53c28c9 `rewards_services/api_services/geneval_scorer_service/
  gen_eval.py`, its `scores` and its `rewards`) and GenEval's `evaluate_images.py` (djghosh13/geneval@af4902f), with
  mmdet's detector returning each case's boxes and CLIP naming each crop's color from the case's table.
- OCR: FlowGRPO's `OcrScorer.__call__` (yifan123/flow_grpo@879042c `flow_grpo/ocr.py`), PaddleOCR returning each case's
  lines; needs python-Levenshtein and torch.
- Format: the release's `format_reward` (`unirl/train_geneval.py`) and `extract_thinking_content`
  (`unimodel/qwenflux/qwenflux_inference.py`), lifted from their files unchanged.

    python tests/fast/rollout/rm_hub/promptrl/make_fixtures.py --unirl ../UniRL --geneval ../geneval \\
        --flow-grpo ../flow_grpo --out tests/fast/rollout/rm_hub/promptrl
"""

import argparse
import ast
import importlib.util
import json
import os
import random
import re
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
_CANVAS = 512
_SEED = 20261207


class _Recorded:
    """The current case's detector output and colors, which the stubbed models return."""

    bbox: list[np.ndarray] = []
    colors: dict[tuple[int, int], str] = {}


def _encode_canvas() -> Image.Image:
    # Each pixel encodes its own coordinates, so a crop's top-left pixel says which box it is.
    y, x = np.mgrid[0:_CANVAS, 0:_CANVAS]
    pixels = np.stack([x % 256, y % 256, (x // 256) * 16 + (y // 256)], axis=-1).astype(np.uint8)
    return Image.fromarray(pixels)


def _decode_corner(crop: Image.Image) -> tuple[int, int]:
    r, g, b = crop.getpixel((0, 0))
    return (b // 16) * 256 + r, (b % 16) * 256 + g


def _install_stubs(classnames: list[str]) -> None:
    def inference_detector(model, imgs):
        return [(_Recorded.bbox, None)] if isinstance(imgs, list) else (_Recorded.bbox, None)

    mmdet = types.ModuleType("mmdet")
    mmdet.__file__ = "/stub/mmdet/__init__.py"
    apis = types.ModuleType("mmdet.apis")
    apis.init_detector = lambda *args, **kwargs: object()
    apis.inference_detector = inference_detector
    mmdet.apis = apis

    open_clip = types.ModuleType("open_clip")
    open_clip.create_model_and_transforms = lambda *args, **kwargs: (None, None, lambda image: image)
    open_clip.get_tokenizer = lambda arch: None

    def run_classification(model, classifier, dataloader, device, **kwargs):
        logits = []
        for crops, _ in dataloader:
            for crop in crops:
                row = torch.zeros(len(COLORS))
                row[COLORS.index(_Recorded.colors[_decode_corner(crop)])] = 1.0
                logits.append(row)
        return torch.stack(logits), None

    zsc = types.ModuleType("clip_benchmark.metrics.zeroshot_classification")
    zsc.zero_shot_classifier = lambda *args, **kwargs: object()
    zsc.run_classification = run_classification
    metrics = types.ModuleType("clip_benchmark.metrics")
    metrics.zeroshot_classification = zsc
    clip_benchmark = types.ModuleType("clip_benchmark")
    clip_benchmark.metrics = metrics

    class _Loader:
        """DataLoader without workers or collation: the stub classifier reads each crop."""

        def __init__(self, dataset, batch_size, **kwargs):
            self.items = [dataset[i] for i in range(len(dataset))]

        def __iter__(self):
            yield [crop for crop, _ in self.items], None

    torch.utils.data.DataLoader = _Loader
    # GenEval's evaluate_images.py asserts CUDA at import.
    torch.cuda.is_available = lambda: True
    sys.modules.update(
        {
            "mmdet": mmdet,
            "mmdet.apis": apis,
            "open_clip": open_clip,
            "clip_benchmark": clip_benchmark,
            "clip_benchmark.metrics": metrics,
            "clip_benchmark.metrics.zeroshot_classification": zsc,
        }
    )


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _random_case(rng: random.Random, spec: dict, classnames: list[str]) -> dict:
    """Detections around what the spec asks: the asked count give or take, confidences either side of both
    thresholds, colors mostly the asked one, and a distractor class."""
    classes = {req["class"] for req in spec.get("include", []) + spec.get("exclude", [])}
    classes.add(rng.choice(classnames))
    corners = set()
    objects = {}
    for classname in sorted(classes):
        asked = max([req["count"] for req in spec.get("include", []) if req["class"] == classname] or [1])
        boxes = []
        for _ in range(rng.choice([0, asked - 1, asked, asked, asked, asked + 1, asked + 2, 18])):
            while True:
                x0, y0 = rng.randrange(0, _CANVAS - 64), rng.randrange(0, _CANVAS - 64)
                if (x0, y0) not in corners:
                    break
            corners.add((x0, y0))
            x1, y1 = x0 + rng.randrange(16, _CANVAS - x0), y0 + rng.randrange(16, _CANVAS - y0)
            wanted = [req.get("color") for req in spec.get("include", []) if req["class"] == classname]
            color = wanted[0] if wanted and wanted[0] and rng.random() < 0.7 else rng.choice(COLORS)
            confidence = round(rng.choice([0.25, 0.31, 0.5, 0.85, 0.91, 0.99, rng.random()]), 4)
            boxes.append([x0, y0, x1, y1, confidence, color])
        objects[classname] = boxes
    return {"spec": spec, "objects": objects}


def _bbox(case: dict, classnames: list[str]) -> list[np.ndarray]:
    return [
        np.array([box[:5] for box in case["objects"].get(name, [])], dtype=np.float32).reshape(-1, 5)
        for name in classnames
    ]


def geneval_cases(unirl: Path, geneval: Path, flow_grpo: Path, count: int) -> list[dict]:
    classnames = (geneval / "evaluation/object_names.txt").read_text().splitlines()
    _install_stubs(classnames)
    service_dir = unirl / "rewards_services/api_services/geneval_scorer_service"
    release = _load(service_dir / "gen_eval.py", "release_gen_eval")
    official = _load(geneval / "evaluation/evaluate_images.py", "official_evaluate_images")
    official.args = argparse.Namespace(options={})
    official.classnames = classnames
    official.object_detector, official.clip_model, official.tokenizer = object(), None, None
    official.transform = lambda image: image
    official.THRESHOLD, official.COUNTING_THRESHOLD, official.MAX_OBJECTS = 0.3, 0.9, 16
    official.NMS_THRESHOLD, official.POSITION_THRESHOLD = 1.0, 0.1

    specs = [
        json.loads(line) for line in (flow_grpo / "dataset/geneval/train_metadata.jsonl").read_text().splitlines()
    ]
    specs += [json.loads(line) for line in (geneval / "prompts/evaluation_metadata.jsonl").read_text().splitlines()]
    rng = random.Random(_SEED)
    canvas = _encode_canvas()
    cases = []
    with tempfile.TemporaryDirectory() as work:
        cwd = os.getcwd()
        # The release loads object_names.txt from, and writes tmp.jpg to, its working directory.
        os.chdir(work)
        Path("object_names.txt").write_text((service_dir / "object_names.txt").read_text())
        compute_geneval = release.load_geneval()
        image_path = Path(work) / "canvas.png"
        canvas.save(image_path)
        by_tag = {}
        for spec in specs:
            by_tag.setdefault(spec["tag"], []).append(spec)
        sampled = [
            spec
            for tag in sorted(by_tag)
            for spec in rng.sample(by_tag[tag], min(count // len(by_tag), len(by_tag[tag])))
        ]
        for spec in sampled:
            case = _random_case(rng, spec, classnames)
            _Recorded.bbox = _bbox(case, classnames)
            _Recorded.colors = {(b[0], b[1]): b[5] for boxes in case["objects"].values() for b in boxes}
            scores, rewards, *_ = compute_geneval([canvas], [spec], False)
            official_result = official.evaluate_image(str(image_path), spec)
            case |= {
                "release_score": scores[0],
                "release_correct": rewards[0] == 1.0,
                "official_correct": official_result["correct"],
            }
            cases.append(case)
        os.chdir(cwd)
    return cases


def ocr_cases(flow_grpo: Path, count: int) -> list[dict]:
    paddleocr = types.ModuleType("paddleocr")

    class PaddleOCR:
        lines = None

        def __init__(self, **kwargs):
            pass

        def ocr(self, image, cls):
            if PaddleOCR.lines == "raise":
                raise RuntimeError("recorded failure")
            return [PaddleOCR.lines]

    paddleocr.PaddleOCR = PaddleOCR
    sys.modules["paddleocr"] = paddleocr
    scorer = _load(flow_grpo / "flow_grpo/ocr.py", "flowgrpo_ocr").OcrScorer()
    prompts = (flow_grpo / "dataset/ocr/train.txt").read_text().splitlines()
    prompts += (flow_grpo / "dataset/ocr/test.txt").read_text().splitlines()
    rng = random.Random(_SEED)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    cases = []
    for prompt in rng.sample(prompts, count):
        lines = _random_reading(rng, prompt.split('"')[1])
        PaddleOCR.lines = lines
        (reward,) = scorer([image], [prompt])
        cases.append({"prompt": prompt, "lines": lines, "flowgrpo_reward": reward})
    return cases


def _random_reading(rng: random.Random, target: str):
    kind = rng.choice(
        ["exact", "case", "spaces", "typo", "drop", "extra", "split", "noise", "none", "empty", "zero", "raise"]
    )
    box = [[0, 0], [1, 0], [1, 1], [0, 1]]
    if kind == "none":
        return None
    if kind == "empty":
        return []
    if kind == "raise":
        return "raise"
    text = target
    if kind == "case":
        text = text.upper()
    elif kind == "spaces":
        text = text.replace(" ", "  ") + " "
    elif kind == "typo":
        chars = list(text)
        for _ in range(rng.randrange(1, 4)):
            chars[rng.randrange(len(chars))] = rng.choice("abcxyz019")
        text = "".join(chars)
    elif kind == "drop":
        text = text[: rng.randrange(0, len(text))]
    elif kind == "extra":
        text = "SALE " + text + " now open"
    elif kind == "noise":
        text = "".join(rng.choice("qwertyuiop ") for _ in range(rng.randrange(1, 3 * len(text) + 2)))
    if kind == "split":
        cut = rng.randrange(0, len(text) + 1)
        return [[box, [text[:cut], 0.9]], [box, [text[cut:], 0.8]]]
    if kind == "zero":
        cut = rng.randrange(1, len(text) + 1)
        return [[box, [text[:cut], 0.9]], [box, ["#", 0.0]], [box, [text[cut:], 0.7]]]
    return [[box, [text, round(rng.random(), 3)]]]


def format_cases(unirl: Path) -> list[dict]:
    namespace = {"re": re, "List": list}
    for path, names in [
        (unirl / "unirl/train_geneval.py", {"format_reward"}),
        (unirl / "unimodel/qwenflux/qwenflux_inference.py", {"extract_thinking_content"}),
    ]:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    completions = [
        "<answer>a red cat</answer>",
        "  <answer>  a red cat \n on a mat </answer>  ",
        "think first\n<answer>one</answer> then <answer>two</answer>",
        "<answer>first</answer>\n<answer></answer>",
        "no tags at all, just a prompt",
        "  <answer> unclosed",
        "closed only </answer> here",
        "<ANSWER>upper</ANSWER>",
        "<answer>\nmultiline\nanswer\n</answer>",
        "",
        "<answer><answer>nested</answer></answer>",
        "<think>plan</think><answer>a photo of two dogs</answer>",
    ]
    extract = namespace["extract_thinking_content"]
    rewards = namespace["format_reward"](completions)
    return [
        {"completion": text, "release_format": reward, "release_refined": extract(None, text)}
        for text, reward in zip(completions, rewards, strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unirl", type=Path, required=True)
    parser.add_argument("--geneval", type=Path, required=True)
    parser.add_argument("--flow-grpo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geneval-cases", type=int, default=600)
    parser.add_argument("--ocr-cases", type=int, default=600)
    args = parser.parse_args()
    out = args.out.resolve()
    fixtures = {
        "geneval_cases.json": geneval_cases(
            args.unirl.resolve(), args.geneval.resolve(), args.flow_grpo.resolve(), args.geneval_cases
        ),
        "ocr_cases.json": ocr_cases(args.flow_grpo.resolve(), args.ocr_cases),
        "format_cases.json": format_cases(args.unirl.resolve()),
    }
    for name, cases in fixtures.items():
        (out / name).write_text("[\n" + ",\n".join(json.dumps(case) for case in cases) + "\n]\n")
        print(f"{len(cases)} cases in {out / name}")


if __name__ == "__main__":
    main()
