"""PromptRL's reward plumbing: a sample's tag picks its scorer, GenEvalScorer talks to the real server handler, OCR's
unscorable inputs, and the converters' rows."""

import asyncio
import json
import sys
import threading
import types
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import torch
import yaml
from examples.experimental.promptrl import eval_release, geneval_server, make_data
from tests.fast.rollout.rm_hub.promptrl.test_promptrl_parity import _canvas_png

from miles.rollout.rm_hub.image.geneval import GenEvalScorer
from miles.rollout.rm_hub.image.ocr import OCRScorer, ocr_target
from miles.rollout.rm_hub.promptrl import RewardTag, generation_rewards
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.args.configs.scorer import RewardScorerConfig
from miles.utils.function_registry import load_function
from miles.utils.retry_utils import NonRetryableError

_SPEC = {"tag": "single_object", "include": [{"class": "cat", "count": 1}], "prompt": "a photo of a cat"}


class _Scorer:
    def __init__(self, reward: float) -> None:
        self.reward = reward
        self.calls = []

    async def score(self, media, texts):
        self.calls.append(([m.data for m in media], list(texts)))
        return [self.reward] * len(media)


def test_each_sample_is_scored_by_its_tags_scorer_on_its_text():
    metadatas = [
        {"reward_tag": "ocr", "original_prompt": 'a sign saying "Open"'},
        {"reward_tag": "geneval", "original_prompt": "a photo of a cat", "geneval_spec": _SPEC},
        {"reward_tag": "ocr", "original_prompt": 'a mug with "Hi"'},
    ]
    scorers = {"ocr": _Scorer(0.5), "geneval": _Scorer(0.25)}
    rewards = asyncio.run(generation_rewards(metadatas, [b"a", b"b", b"c"], scorers))
    assert rewards == [0.5, 0.25, 0.5]
    assert scorers["ocr"].calls == [([b"a", b"c"], ['a sign saying "Open"', 'a mug with "Hi"'])]
    assert scorers["geneval"].calls == [([b"b"], [json.dumps(_SPEC)])]


def test_a_tag_with_no_scorer_stops_the_rollout():
    with pytest.raises(NonRetryableError, match="geneval"):
        asyncio.run(generation_rewards([{"reward_tag": "geneval", "geneval_spec": _SPEC}], [b"a"], {}))


class _GenEval:
    """The server's model side: scores each image by its width, so a reply shows which images reached it."""

    def __init__(self) -> None:
        self.calls = []

    def score(self, images, specs):
        self.calls.append(specs)
        return [{"score": image.width / 1000, "correct": True} for image in images]


@pytest.fixture
def server():
    geneval = _GenEval()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), geneval_server._handler(geneval))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield geneval, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_geneval_scorer_sends_valid_items_and_keeps_unscorable_ones_none(server):
    geneval, url = server
    scorer = GenEvalScorer(device=torch.device("cpu"), urls=[url])
    png = _canvas_png()
    texts = [json.dumps(_SPEC), "not json", json.dumps(_SPEC), json.dumps({"tag": "x"})]
    assert scorer.score_batch([png, png, b"not a png", png], texts) == [0.512, None, None, None]
    assert geneval.calls == [[_SPEC]]


def test_geneval_scorer_raises_when_the_server_refuses(server):
    _, url = server
    with pytest.raises(httpx.HTTPStatusError):
        GenEvalScorer(device=torch.device("cpu"), urls=[url + "/missing"]).score_batch([b"x"], [json.dumps(_SPEC)])


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        json.dumps({"images": ["a"], "specs": []}).encode(),
        json.dumps({"images": ["a"], "specs": [{"tag": "x"}]}).encode(),
    ],
)
def test_the_server_refuses_a_malformed_request(body):
    with pytest.raises(ValueError):
        geneval_server.read_request(body)


@pytest.mark.parametrize("prompt", ["no quotes here", 'an empty "" span', 'only spaces "   " here'])
def test_ocr_cannot_score_a_prompt_with_nothing_quoted(prompt, monkeypatch):
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=lambda **kwargs: None))
    assert ocr_target(prompt) is None
    assert OCRScorer(device=torch.device("cpu")).score_batch([_canvas_png()], [prompt]) == [None]


def test_ocr_cannot_score_bytes_that_are_not_an_image(monkeypatch):
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=lambda **kwargs: None))
    assert OCRScorer(device=torch.device("cpu")).score_batch([b"nope"], ['a "sign"']) == [None]


def test_converters_write_the_request_tag_and_scorer_inputs():
    record = {"tag": "counting", "include": [{"class": "dog", "count": 2}], "exclude": [{"class": "dog", "count": 3}]}
    (geneval,) = make_data.rows(RewardTag.GENEVAL, json.dumps(record | {"prompt": " a photo of two dogs "}) + "\n")
    assert geneval["messages"] == [
        {"role": "user", "content": make_data.GENEVAL_REQUEST.format(prompt="a photo of two dogs")}
    ]
    assert geneval["metadata"] == {
        "reward_tag": "geneval",
        "original_prompt": "a photo of two dogs",
        "geneval_spec": record | {"prompt": "a photo of two dogs"},
    }
    ocr = make_data.rows(RewardTag.OCR, 'a sign saying "Open"\n a mug with "Hi" ')
    assert [row["metadata"] for row in ocr] == [
        {"reward_tag": "ocr", "original_prompt": 'a sign saying "Open"'},
        {"reward_tag": "ocr", "original_prompt": 'a mug with "Hi"'},
    ]
    assert ocr[1]["messages"][0]["content"].startswith("Please enhance the following image generation prompt")


def test_release_geneval_output_is_laid_out_by_prompt_and_summarised_as_geneval_does(tmp_path):
    records = [_SPEC, {"tag": "counting", "include": [{"class": "dog", "count": 2}], "prompt": "two dogs"}]
    metadata = tmp_path / "evaluation_metadata.jsonl"
    metadata.write_text("".join(json.dumps(record) + "\n" for record in records))
    # The release splits prompts across GPUs and numbers folders per GPU.
    for folder, record in [("1_00000", records[1]), ("0_00000", records[0])]:
        (tmp_path / "release" / folder / "samples").mkdir(parents=True)
        (tmp_path / "release" / folder / "metadata.jsonl").write_text(json.dumps(record))
        for k in range(2):
            (tmp_path / "release" / folder / "samples" / f"{k:05}.png").write_bytes(folder.encode())
    eval_release.geneval_layout(tmp_path / "release", metadata, tmp_path / "images", images_per_prompt=2)
    assert (tmp_path / "images/00001/samples/00000.png").read_bytes() == b"1_00000"
    assert json.loads((tmp_path / "images/00001/metadata.jsonl").read_text()) == records[1]

    results = tmp_path / "results.jsonl"
    rows = [(0, 0, True), (0, 1, True), (1, 0, True), (1, 1, False)]
    results.write_text(
        "".join(
            json.dumps(
                {
                    "filename": str(tmp_path / f"images/{i:05}/samples/{k:05}.png"),
                    "correct": ok,
                    "metadata": json.dumps(records[i]),
                }
            )
            + "\n"
            for i, k, ok in rows
        )
    )
    summary = eval_release.geneval_per_prompt(results, metadata, tmp_path / "per_prompt.jsonl")
    assert summary == {"counting": 0.5, "single_object": 1.0, "overall": 0.75, "images": 4}
    per_prompt = [json.loads(line) for line in (tmp_path / "per_prompt.jsonl").read_text().splitlines()]
    assert [row["correct"] for row in per_prompt] == [[True, True], [True, False]]


def test_release_geneval_layout_refuses_a_missing_prompt(tmp_path):
    metadata = tmp_path / "evaluation_metadata.jsonl"
    metadata.write_text(json.dumps(_SPEC) + "\n")
    (tmp_path / "release").mkdir()
    with pytest.raises(AssertionError, match="no images for prompts"):
        eval_release.geneval_layout(tmp_path / "release", metadata, tmp_path / "images", images_per_prompt=4)


@pytest.mark.parametrize("jpeg", [False, True])
def test_release_ocr_output_is_scored_against_its_caption(tmp_path, monkeypatch, jpeg):
    seen = []

    class PaddleOCR:
        def __init__(self, **kwargs):
            pass

        def ocr(self, image, cls):
            seen.append(image.shape)
            return [[[None, ["OPEN", 0.9]]]]

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
    monkeypatch.setattr(eval_release, "_scorer", None)
    (tmp_path / "00003.png").write_bytes(_canvas_png())
    assert eval_release._score_ocr((3, str(tmp_path / "00003.png"), 'a sign "Open"', jpeg)) == (3, 1.0)
    assert seen == [(512, 512, 3)]


def test_the_recipes_pool_and_scorer_configs_name_one_scorer_per_tag():
    folder = Path(eval_release.__file__).parent
    pools = [
        RewardPoolConfig(**entry, num_gpus_per_node=8)
        for entry in yaml.safe_load((folder / "reward_pools.yaml").read_text())
    ]
    scorers = [RewardScorerConfig(**entry) for entry in yaml.safe_load((folder / "scorers.yaml").read_text())]
    assert {scorer.name for scorer in scorers} == {tag.value for tag in RewardTag}
    assert {scorer.target for scorer in scorers} == {pool.name for pool in pools}
    assert {load_function(pool.scorer_path) for pool in pools} == {GenEvalScorer, OCRScorer}
