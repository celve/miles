"""PromptRL's reward plumbing: a sample's tag picks its scorer, GenEvalScorer talks to the real server handler, OCR's
unscorable inputs, and the converters' rows."""

import asyncio
import json
import os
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
from miles.rollout.rm_hub.promptrl import FORMAT_SCORER, FormatScorer, RewardTag, generation_rewards, rewards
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


def test_a_samples_reward_is_its_format_reward_plus_its_generation_reward():
    metadatas = [
        {"reward_tag": "ocr", "original_prompt": 'a sign saying "Open"'},
        {"reward_tag": "geneval", "original_prompt": "a photo of a cat", "geneval_spec": _SPEC},
    ]

    class _Format(_Scorer):
        async def score(self, media, texts):
            self.calls.append(([m.data for m in media], list(texts)))
            return FormatScorer(device=torch.device("cpu")).score_batch([m.data for m in media], list(texts))

    scorers = {FORMAT_SCORER: _Format(0.0), "ocr": _Scorer(0.5), "geneval": _Scorer(None)}
    completions = ["<answer>a red OPEN sign</answer>", "a cat"]
    assert asyncio.run(rewards(metadatas, completions, [b"a", b"b"], scorers)) == [1.5, None]
    assert scorers[FORMAT_SCORER].calls == [([b"a", b"b"], completions)]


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


@pytest.mark.parametrize("reading", [[], [[[None, ["OPEN"]]]], [[None]]])
def test_ocr_scores_a_reading_it_cannot_parse_zero_as_flowgrpo_does(reading, monkeypatch):
    class PaddleOCR:
        def __init__(self, **kwargs):
            pass

        def ocr(self, image, cls):
            return reading

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
    assert OCRScorer(device=torch.device("cpu")).score_batch([_canvas_png()], ['a "sign"']) == [0.0]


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
    assert [row["prompt"] for row in [geneval, *ocr]] == [
        "a photo of two dogs",
        'a sign saying "Open"',
        'a mug with "Hi"',
    ]


def _run_started(folder: Path, seconds_ago: float = 60) -> None:
    """The release's config.json, which its script rewrites when a run starts."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}")
    os.utime(folder / "config.json", (os.path.getmtime(folder / "config.json") - seconds_ago,) * 2)


def _from_an_earlier_run(*files: Path) -> None:
    for file in files:
        os.utime(file, (os.path.getmtime(file) - 3600,) * 2)


def test_release_geneval_output_is_laid_out_by_prompt_and_summarised_as_geneval_does(tmp_path):
    records = [_SPEC, {"tag": "counting", "include": [{"class": "dog", "count": 2}], "prompt": "two dogs"}]
    metadata = tmp_path / "evaluation_metadata.jsonl"
    metadata.write_text("".join(json.dumps(record) + "\n" for record in records))
    _run_started(tmp_path / "release")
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
    summary = eval_release.geneval_per_prompt(
        results, metadata, tmp_path / "report" / "per_prompt.jsonl", images_per_prompt=2
    )
    assert summary == {"counting": 0.5, "single_object": 1.0, "overall": 0.75, "images": 4}
    per_prompt = [json.loads(line) for line in (tmp_path / "report" / "per_prompt.jsonl").read_text().splitlines()]
    assert [row["correct"] for row in per_prompt] == [[True, True], [True, False]]


def _geneval_results(tmp_path, records, rows):
    results = tmp_path / "results.jsonl"
    results.write_text(
        "".join(
            json.dumps(
                {"filename": f"/x/images/{i:05}/samples/{k:05}.png", "correct": True, "metadata": json.dumps(m)}
            )
            + "\n"
            for i, k, m in rows
        )
    )
    metadata = tmp_path / "evaluation_metadata.jsonl"
    metadata.write_text("".join(json.dumps(record) + "\n" for record in records))
    return results, metadata


_COUNTING = {"tag": "counting", "include": [{"class": "dog", "count": 2}], "prompt": "two dogs"}


@pytest.mark.parametrize(
    "rows, match",
    [
        ([(0, 0, _SPEC), (0, 1, _SPEC)], "distinct results"),
        ([(0, 0, _SPEC), (0, 0, _SPEC), (1, 0, _COUNTING), (1, 1, _COUNTING)], "distinct results"),
        ([(0, 0, _SPEC), (0, 1, _SPEC), (1, 0, _COUNTING), (1, 1, _COUNTING), (1, 2, _COUNTING)], "distinct results"),
        ([(0, 0, _SPEC), (0, 1, _SPEC), (1, 0, _COUNTING), (1, 1, _SPEC)], "another prompt"),
        ([(0, 0, _SPEC), (0, 1, _SPEC), (1, 0, _COUNTING), (1, 1, _COUNTING), (2, 0, _SPEC)], "past"),
    ],
)
def test_release_geneval_summary_refuses_results_that_are_not_every_prompts_images_once(tmp_path, rows, match):
    results, metadata = _geneval_results(tmp_path, [_SPEC, _COUNTING], rows)
    with pytest.raises(AssertionError, match=match):
        eval_release.geneval_per_prompt(results, metadata, tmp_path / "per_prompt.jsonl", images_per_prompt=2)


@pytest.mark.parametrize("stale", ["samples/00001.png", "metadata.jsonl"])
def test_release_geneval_layout_refuses_renders_left_by_an_earlier_run(tmp_path, stale):
    metadata = tmp_path / "evaluation_metadata.jsonl"
    metadata.write_text(json.dumps(_SPEC) + "\n")
    folder = tmp_path / "release" / "0_00000"
    (folder / "samples").mkdir(parents=True)
    (folder / "metadata.jsonl").write_text(json.dumps(_SPEC))
    for k in range(2):
        (folder / "samples" / f"{k:05}.png").write_bytes(b"png")
    _run_started(tmp_path / "release", seconds_ago=60)
    _from_an_earlier_run(folder / stale)
    with pytest.raises(AssertionError, match="predate"):
        eval_release.geneval_layout(tmp_path / "release", metadata, tmp_path / "images", images_per_prompt=2)
    (tmp_path / "release" / "config.json").unlink()
    with pytest.raises(AssertionError, match="no config.json"):
        eval_release.geneval_layout(tmp_path / "release", metadata, tmp_path / "images2", images_per_prompt=2)


def test_release_geneval_layout_refuses_a_folder_already_laid_out(tmp_path):
    metadata = tmp_path / "evaluation_metadata.jsonl"
    metadata.write_text(json.dumps(_SPEC) + "\n")
    (tmp_path / "images" / "00000").mkdir(parents=True)
    with pytest.raises(AssertionError, match="not empty"):
        eval_release.geneval_layout(tmp_path / "release", metadata, tmp_path / "images", images_per_prompt=4)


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


def _ocr_release(tmp_path, captions):
    prompts = tmp_path / "ocr_test.txt"
    prompts.write_text('a sign "Open"\n\na mug "Hi"\n')
    out = tmp_path / "ocr"
    _run_started(out)
    for index, caption in captions.items():
        (out / f"{index:05d}.png").write_bytes(_canvas_png())
        (out / f"{index:05d}_caption.txt").write_text(caption)
    return out, prompts


@pytest.mark.parametrize(
    "captions, match",
    [
        ({0: 'a sign "Open"'}, "missing \\[1\\]"),
        ({0: 'a sign "Open"', 1: 'a mug "Hi"', 2: "extra"}, "extra \\[2\\]"),
        ({0: 'a sign "Open"', 1: 'a cup "Hi"'}, "is not prompt 1"),
    ],
)
def test_release_ocr_refuses_renders_that_are_not_the_prompt_files(tmp_path, captions, match):
    out, prompts = _ocr_release(tmp_path, captions)
    with pytest.raises(AssertionError, match=match):
        eval_release.ocr(out, prompts, tmp_path / "per_prompt.jsonl", workers=1, jpeg=False)


@pytest.mark.parametrize("stale", ["00001.png", "00001_caption.txt"])
def test_release_ocr_refuses_renders_left_by_an_earlier_run(tmp_path, stale):
    out, prompts = _ocr_release(tmp_path, {0: 'a sign "Open"', 1: 'a mug "Hi"'})
    _from_an_earlier_run(out / stale)
    with pytest.raises(AssertionError, match="predate"):
        eval_release.ocr(out, prompts, tmp_path / "per_prompt.jsonl", workers=1, jpeg=False)


def test_release_ocr_refuses_a_mean_over_unscored_prompts(tmp_path, monkeypatch):
    out, prompts = _ocr_release(tmp_path, {0: 'a sign "Open"', 1: 'a mug "Hi"'})
    (out / "00001.png").write_bytes(b"not a png")

    class _Pool:
        def __init__(self, workers):
            self.joined = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            # A real pool's exit terminates its workers, which can deadlock PaddleOCR's SIGTERM handler.
            assert exc[0] is not None or self.joined, "the pool was left to terminate its workers"
            return False

        def close(self):
            pass

        def join(self):
            self.joined = True

        def imap_unordered(self, fn, items, chunksize):
            return map(fn, items)

    class PaddleOCR:
        def __init__(self, **kwargs):
            pass

        def ocr(self, image, cls):
            return [[[None, ["OPEN", 0.9]]]]

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
    monkeypatch.setattr(eval_release, "_scorer", None)
    monkeypatch.setattr(eval_release.multiprocessing, "get_context", lambda method: types.SimpleNamespace(Pool=_Pool))
    with pytest.raises(AssertionError, match="could not score prompts \\[1\\]"):
        eval_release.ocr(out, prompts, tmp_path / "per_prompt.jsonl", workers=1, jpeg=False)
    (out / "00001.png").write_bytes(_canvas_png())
    assert eval_release.ocr(out, prompts, tmp_path / "report" / "per_prompt.jsonl", workers=1, jpeg=False) == 0.5


def test_the_recipes_configs_name_the_format_scorer_and_one_scorer_per_tag():
    folder = Path(eval_release.__file__).parent
    pools = [
        RewardPoolConfig(**entry, num_gpus_per_node=8)
        for entry in yaml.safe_load((folder / "reward_pools.yaml").read_text())
    ]
    scorers = [RewardScorerConfig(**entry) for entry in yaml.safe_load((folder / "scorers.yaml").read_text())]
    assert {scorer.name for scorer in scorers} == {tag.value for tag in RewardTag} | {FORMAT_SCORER}
    assert {scorer.target for scorer in scorers} == {pool.name for pool in pools}
    assert {load_function(pool.scorer_path) for pool in pools} == {GenEvalScorer, OCRScorer, FormatScorer}
