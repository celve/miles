"""GenEval over HTTP for `miles.rollout.rm_hub.image.geneval.GenEvalScorer`: Mask2Former Swin-S finds the objects,
CLIP ViT-L-14 names their colors, and `geneval_rules` scores each image against its GenEval spec.

It runs in GenEval's own venv (torch 2.1, mmcv-full 1.7.2, mmdet 2.27, open_clip, clip_benchmark), which
`setup_geneval_env.sh` builds, from the Miles checkout's root. One process serves one GPU:

    CUDA_VISIBLE_DEVICES=7 python -m examples.experimental.promptrl.geneval_server --port 18300 \\
        --detector-config <venv>/lib/python3.10/site-packages/mmdet/.mim/configs/mask2former/\\
mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py \\
        --detector-checkpoint <models>/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth

POST /score {"images": [<base64 PNG>, ...], "specs": [<GenEval metadata record>, ...]} answers {"results": [...]}, one
per image: {"score": <PromptRL's partial credit>, "correct": <GenEval's official rule>}, or null for bytes that do not
decode as an image. A body it cannot read answers 400. GET /health answers 200 once the models are loaded.

The model side is PromptRL's service (G-U-N/UniRL@53c28c9, `geneval_scorer_service/gen_eval.py`), with its fixes: it
starts (the release imports a `common/utils.py` it does not ship), port and GPU come from the command line (the release
pins 18085 and GPUs 0-7), and `correct` is GenEval's at-least rule (the release's strict check wants exact counts).
Like the release, the detector gets the decoded PNG's RGB array, which mmdet reads as BGR; GenEval's own
`evaluate_images.py` hands it the file, read as BGR, so the two can disagree on an image.
"""

import argparse
import base64
import binascii
import dataclasses
import io
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from examples.experimental.promptrl import geneval_rules
from PIL import Image, ImageOps, UnidentifiedImageError

_OBJECT_NAMES = Path(__file__).with_name("geneval_object_names.txt")
_BACKGROUND = "#999"
_COLOR_TEMPLATES = [
    "a photo of a {{c}} {classname}",
    "a photo of a {{c}}-colored {classname}",
    "a photo of a {{c}} object",
]


@dataclasses.dataclass(frozen=True)
class Models:
    """The detector and CLIP, with the functions of mmdet and clip_benchmark that run them."""

    device: str
    detector: object
    inference_detector: Callable
    clip: object
    transform: Callable
    tokenizer: object
    zero_shot_classifier: Callable
    run_classification: Callable


def load_models(*, device: str, detector_config: str, detector_checkpoint: str, clip_arch: str) -> Models:
    # Imported here: only GenEval's venv has them, and Miles' tests import this module.
    import open_clip
    from clip_benchmark.metrics import zeroshot_classification
    from mmdet.apis import inference_detector, init_detector

    clip, _, transform = open_clip.create_model_and_transforms(clip_arch, pretrained="openai", device=device)
    return Models(
        device=device,
        detector=init_detector(detector_config, detector_checkpoint, device=device),
        inference_detector=inference_detector,
        clip=clip,
        transform=transform,
        tokenizer=open_clip.get_tokenizer(clip_arch),
        zero_shot_classifier=zeroshot_classification.zero_shot_classifier,
        run_classification=zeroshot_classification.run_classification,
    )


class GenEval:
    def __init__(self, models: Models) -> None:
        self._models = models
        self._classnames = [line.strip() for line in _OBJECT_NAMES.read_text().splitlines()]
        self._color_classifiers = {}
        self._lock = threading.Lock()

    def score(self, images: list[Image.Image], specs: list[dict]) -> list[dict]:
        with self._lock, torch.no_grad():
            results = self._models.inference_detector(self._models.detector, [np.array(image) for image in images])
            return [
                self._score_one(result, image, spec)
                for result, image, spec in zip(results, images, specs, strict=True)
            ]

    def _score_one(self, result, image: Image.Image, spec: dict) -> dict:
        bbox = result[0] if isinstance(result, tuple) else result
        segm = result[1] if isinstance(result, tuple) and len(result) > 1 else None
        objects = geneval_rules.select_objects(bbox, segm, self._classnames, spec["tag"])
        colors_of = self._colors_of(ImageOps.exif_transpose(image))
        return {
            "score": float(geneval_rules.partial_score(objects, spec, colors_of)),
            "correct": geneval_rules.official_correct(objects, spec, colors_of),
        }

    def _colors_of(self, image: Image.Image):
        cache = {}

        def colors_of(classname: str, objects: list) -> list[str]:
            # Both rules pass a prefix of the class's detections, so its length names it.
            key = (classname, len(objects))
            if key not in cache:
                cache[key] = self._classify_colors(image, objects, classname)
            return cache[key]

        return colors_of

    def _classify_colors(self, image: Image.Image, objects: list, classname: str) -> list[str]:
        models = self._models
        if classname not in self._color_classifiers:
            templates = [template.format(classname=classname) for template in _COLOR_TEMPLATES]
            self._color_classifiers[classname] = models.zero_shot_classifier(
                models.clip, models.tokenizer, geneval_rules.COLORS, templates, models.device
            )
        loader = torch.utils.data.DataLoader(_Crops(image, objects, models.transform), batch_size=16, num_workers=0)
        pred, _ = models.run_classification(models.clip, self._color_classifiers[classname], loader, models.device)
        return [geneval_rules.COLORS[index.item()] for index in pred.argmax(1)]


class _Crops:
    """Each object's box, with everything outside its mask grey, as GenEval crops it for CLIP."""

    def __init__(self, image: Image.Image, objects: list, transform) -> None:
        self._image = image.convert("RGB")
        self._blank = Image.new("RGB", image.size, color=_BACKGROUND)
        self._objects = objects
        self._transform = transform

    def __len__(self) -> int:
        return len(self._objects)

    def __getitem__(self, index: int):
        box, mask = self._objects[index]
        image = self._image
        if mask is not None:
            assert tuple(image.size[::-1]) == tuple(mask.shape), (index, image.size[::-1], mask.shape)
            image = Image.composite(image, self._blank, Image.fromarray(mask))
        # A tuple: Pillow 11 refuses an array as the box; both round each coordinate.
        return self._transform(image.crop(tuple(box[:4]))), 0


def read_request(body: bytes) -> tuple[list[Image.Image | None], list[dict]]:
    """The request's images, None for any that does not decode, and their specs; ValueError for a malformed body."""
    try:
        request = json.loads(body)
        encoded, specs = request["images"], request["specs"]
    except (json.JSONDecodeError, TypeError, KeyError) as e:
        raise ValueError(f"not a JSON object with images and specs: {e!r}") from e
    if not (isinstance(encoded, list) and isinstance(specs, list) and len(encoded) == len(specs)):
        raise ValueError("images and specs must be lists of one length")
    for spec in specs:
        if not (isinstance(spec, dict) and isinstance(spec.get("tag"), str) and isinstance(spec.get("include"), list)):
            raise ValueError(f"not a GenEval spec: {spec!r:.300}")
    return [_decode(image) for image in encoded], specs


def answer(geneval, body: bytes) -> dict:
    images, specs = read_request(body)
    valid = [i for i, image in enumerate(images) if image is not None]
    results = [None] * len(images)
    if valid:
        scored = geneval.score([images[i] for i in valid], [specs[i] for i in valid])
        for index, result in zip(valid, scored, strict=True):
            results[index] = result
    return {"results": results}


def _decode(encoded) -> Image.Image | None:
    try:
        image = Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))
        image.load()
    except (binascii.Error, TypeError, ValueError, UnidentifiedImageError, OSError):
        return None
    # The release's client sends RGB PNGs; any other mode is made RGB, so the detector always gets three channels.
    return image if image.mode == "RGB" else image.convert("RGB")


def _handler(geneval):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/score":
                self.send_error(404)
                return
            try:
                reply = answer(geneval, self.rfile.read(int(self.headers["Content-Length"])))
            except ValueError as e:
                self.send_error(400, explain=str(e))
                return
            self._send(200, reply)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True})
            else:
                self.send_error(404)

        def _send(self, status: int, reply: dict):
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detector-config", required=True, help="mmdet's mask2former_swin-s-p4-w7-224 config file.")
    parser.add_argument("--detector-checkpoint", required=True, help="Its COCO checkpoint (.pth).")
    parser.add_argument("--clip-arch", default="ViT-L-14")
    args = parser.parse_args()
    models = load_models(
        device=args.device,
        detector_config=args.detector_config,
        detector_checkpoint=args.detector_checkpoint,
        clip_arch=args.clip_arch,
    )
    geneval = GenEval(models)
    server = ThreadingHTTPServer((args.host, args.port), _handler(geneval))
    print(f"geneval server ready on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
