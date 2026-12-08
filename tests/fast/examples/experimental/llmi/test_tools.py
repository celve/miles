"""The tools and judges against fake HTTP servers, the code tool against stand-in plotting modules."""

import asyncio
import base64
import io
import json
import time
from urllib.parse import parse_qs, urlparse

import pytest
from examples.experimental.llmi import judges
from examples.experimental.llmi.judges import Judges, jpeg_data_url
from examples.experimental.llmi.tools import LlmiTools, SerpApiImageSearch, run_code
from PIL import Image

from miles.rollout.generate_utils.image_generation import ImageGenerationClient
from miles.utils.test_utils.mock_image_engine import MockImageEngine, ScriptedReply

from .conftest import json_reply, png


def _serpapi_body(originals: list[str]) -> dict:
    """A SerpAPI google_images answer, cut to the fields its documentation lists for each result."""
    results = [
        {
            "position": i + 1,
            "thumbnail": f"https://serpapi.com/thumb/{i}.jpeg",
            "source": "example.com",
            "title": f"result {i}",
            "link": f"https://example.com/page/{i}",
            "original": original,
            "original_width": 400,
            "original_height": 400,
            "is_product": False,
        }
        for i, original in enumerate(originals)
    ]
    return {"search_metadata": {"status": "Success"}, "images_results": results}


class TestSearch:
    def test_the_first_url_that_downloads_large_enough_wins(self, http_factory):
        images = {"/small.png": png(300, 300), "/edge.png": png(401, 399), "/ok.png": png(400, 400)}
        host = http_factory(
            lambda m, path, h, b: (200, "image/png", images[path]) if path in images else (404, "text/plain", b"")
        )
        urls = [f"{host.url}/missing.png", f"{host.url}/small.png", f"{host.url}/edge.png", f"{host.url}/ok.png"]
        api = http_factory(lambda m, path, h, b: json_reply(_serpapi_body(urls)))

        image = asyncio.run(SerpApiImageSearch("key", url=f"{api.url}/search").get_image("eiffel tower"))

        assert image.size == (400, 400)
        (_, path, _) = api.requests[0]
        assert parse_qs(urlparse(path).query) == {
            "q": ["eiffel tower"],
            "engine": ["google_images"],
            "api_key": ["key"],
        }

    def test_only_the_top_15_results_are_tried(self, http_factory):
        host = http_factory(
            lambda m, path, h, b: (200, "image/png", png(400, 400)) if path == "/15.png" else (404, "", b"")
        )
        urls = [f"{host.url}/{i}.png" for i in range(20)]
        api = http_factory(lambda m, path, h, b: json_reply(_serpapi_body(urls)))

        assert asyncio.run(SerpApiImageSearch("key", url=api.url).get_image("q")) is None

    def test_a_redirect_is_followed(self, http_factory):
        host = http_factory(
            lambda m, path, h, b: (
                (302, "", b"/real.png") if path == "/moved.png" else (200, "image/png", png(500, 400))
            )
        )
        api = http_factory(lambda m, path, h, b: json_reply(_serpapi_body([f"{host.url}/moved.png"])))

        assert asyncio.run(SerpApiImageSearch("key", url=api.url).get_image("q")).size == (500, 400)

    @pytest.mark.parametrize(
        "reply",
        [json_reply({"error": "Invalid API key."}, status=401), json_reply({"images_results": []}), json_reply({})],
    )
    def test_an_error_or_empty_answer_is_retried_three_times(self, http_factory, reply):
        api = http_factory(lambda m, p, h, b: reply)

        assert asyncio.run(SerpApiImageSearch("key", url=api.url).get_image("q")) is None
        assert len(api.requests) == 3

    def test_an_answer_that_is_not_json_fails_at_once(self, http_factory):
        api = http_factory(lambda m, p, h, b: (200, "text/html", b"<html>"))

        assert asyncio.run(SerpApiImageSearch("key", url=api.url).get_image("q")) is None
        assert len(api.requests) == 1

    def test_without_a_key_nothing_is_sent(self, http_factory):
        api = http_factory(lambda m, p, h, b: json_reply(_serpapi_body([])))

        assert asyncio.run(SerpApiImageSearch(None, url=api.url).get_image("q")) is None
        assert api.requests == []


_PYPLOT_STANDIN = """
import io
import sys
from PIL import Image
rcParams = {}
def plot(*args, **kwargs): pass
def title(*args, **kwargs): pass
def bar(*args, **kwargs): pass
def close(*args): pass
def savefig(buffer, format=None, bbox_inches=None):
    Image.new("RGBA", (64, 48)).save(buffer, format="PNG")
"""


@pytest.fixture
def plotting_standins(tmp_path, monkeypatch):
    """matplotlib, pandas and seaborn stand-ins on the code tool's PYTHONPATH; the figure is a 64x48 PNG."""
    (tmp_path / "matplotlib").mkdir()
    (tmp_path / "matplotlib" / "__init__.py").write_text("")
    (tmp_path / "matplotlib" / "pyplot.py").write_text(_PYPLOT_STANDIN)
    (tmp_path / "pandas.py").write_text("")
    (tmp_path / "seaborn.py").write_text("")
    (tmp_path / "numpy.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))


class TestCode:
    @pytest.mark.parametrize(
        "code",
        [
            "plt.plot([1, 2])",
            "```python\nplt.bar(['a'], [1])\n```",
            "plt.plot([1])\\nplt.title(\\'x\\')",
            # print() output waits in the text buffer, so it lands after the PNG and the image still opens.
            "print('hello')\nplt.plot([1])",
        ],
    )
    def test_the_figure_comes_back(self, plotting_standins, code):
        import sys

        image = asyncio.run(run_code(code, python=sys.executable))

        assert image.size == (64, 48)

    @pytest.mark.parametrize(
        "code", ["plt.plot([1, 2]\n", "sys.stdout.buffer.write(b'junk')\nplt.plot([1])", "import sys\nsys.exit(0)"]
    )
    def test_a_failure_returns_none(self, plotting_standins, code):
        import sys

        assert asyncio.run(run_code(code, python=sys.executable)) is None

    def test_a_timeout_kills_the_code(self, plotting_standins):
        import sys

        started = time.monotonic()
        assert asyncio.run(run_code("import time\ntime.sleep(30)", python=sys.executable, timeout_secs=0.5)) is None
        assert time.monotonic() - started < 10

    def test_a_missing_interpreter_returns_none(self):
        assert asyncio.run(run_code("plt.plot([1])", python="/no/such/python")) is None


class TestEngines:
    def _tools(self, engine: MockImageEngine) -> LlmiTools:
        client = ImageGenerationClient(engine.url, timeout_secs=5.0, max_retries=0)
        return LlmiTools(diffusion_client=client, edit_client=client, searcher=SerpApiImageSearch(None), python="")

    def test_diffusion_asks_for_llmi_s_qwen_image_settings(self):
        engine = MockImageEngine()
        try:
            image = asyncio.run(self._tools(engine).diffusion("a cat"))
        finally:
            engine.close()

        assert image.size == (1024, 1024)
        (body,) = engine.requests
        assert {k: body[k] for k in ("prompt", "width", "height", "num_inference_steps", "guidance_scale")} == {
            "prompt": "a cat",
            "width": 1024,
            "height": 1024,
            "num_inference_steps": 25,
            "guidance_scale": 1.0,
        }
        assert isinstance(body["seed"], int) and "negative_prompt" not in body

    def test_edit_sends_the_image_at_llmi_s_qwen_image_edit_settings(self):
        engine = MockImageEngine()
        source = Image.new("RGB", (32, 16), (1, 2, 3))
        try:
            image = asyncio.run(self._tools(engine).edit(source, "make it blue"))
        finally:
            engine.close()

        assert image.size == (16, 16)
        (form,) = engine.requests
        assert (form["prompt"], form["num_inference_steps"], form["guidance_scale"]) == ("make it blue", "50", "1.0")
        assert Image.open(io.BytesIO(form["image"][2])).size == (32, 16) and "size" not in form

    def test_every_call_draws_a_fresh_seed(self):
        engine = MockImageEngine()
        try:
            for _ in range(3):
                asyncio.run(self._tools(engine).diffusion("a cat"))
        finally:
            engine.close()

        assert len({body["seed"] for body in engine.requests}) == 3

    def test_an_engine_failure_is_one_attempt_and_raises(self):
        engine = MockImageEngine([ScriptedReply(status=500), ScriptedReply()])
        try:
            with pytest.raises(Exception, match="1 attempts failed"):
                asyncio.run(self._tools(engine).diffusion("a cat"))
        finally:
            engine.close()
        assert len(engine.requests) == 1


def _chat_reply(content: str) -> tuple[int, str, bytes]:
    return json_reply({"choices": [{"message": {"role": "assistant", "content": f"  {content}\n"}}]})


class TestJudges:
    def _judges(self, llm, mllm, max_pixels=0) -> Judges:
        return Judges(llm_url=llm.url, mllm_url=mllm.url, mllm_max_pixels=max_pixels, retry_initial_delay_secs=0.01)

    def test_the_llm_judge_gets_llmi_s_prompt_and_sampling(self, http_factory):
        llm = http_factory(lambda m, p, h, b: _chat_reply("Text: 4\nImage: 2"))

        scores, ok = asyncio.run(self._judges(llm, llm).llm(answer="the answer", question="the question"))

        assert (scores, ok) == ((4, 2), True)
        body = json.loads(llm.requests[0][2])
        assert body["messages"] == [
            {"role": "system", "content": judges.system_prompt("llmjudge.txt")},
            {"role": "user", "content": "Question: the question\nAnswer: the answer"},
        ]
        assert (body["temperature"], body["top_k"], body["top_p"]) == (0.5, 20, 0.8)
        assert 0 <= body["seed"] <= 1000000

    def test_the_mllm_judge_gets_text_and_images_interleaved(self, http_factory):
        mllm = http_factory(
            lambda m, p, h, b: _chat_reply("Image Quality: 4\nTask Relevance: 3\nText-Image Relevance: 5")
        )
        images = [Image.new("RGB", (40, 30)), Image.new("RGB", (30, 40))]

        scores, ok = asyncio.run(
            self._judges(mllm, mllm).mllm(answer="a <image> b <image>", question="q", images=images)
        )

        assert (scores, ok) == ((4, 3, 5), True)
        body = json.loads(mllm.requests[0][2])
        content = body["messages"][1]["content"]
        assert [part["type"] for part in content] == ["text", "image_url", "text", "image_url"]
        assert content[0]["text"] == "Question: q\nAnswer: a " and content[2]["text"] == " b "
        assert content[1]["image_url"] == {"url": jpeg_data_url(images[0], 0)}
        assert (body["temperature"], body["repetition_penalty"], body["top_k"], body["top_p"]) == (1e-6, 1.05, -1, 1.0)
        assert "seed" not in body

    @pytest.mark.parametrize("status", [408, 409, 429, 500, 503])
    def test_a_retryable_failure_gets_three_attempts_then_scores_1(self, http_factory, status):
        llm = http_factory(lambda m, p, h, b: json_reply({"detail": "busy"}, status=status))

        assert asyncio.run(self._judges(llm, llm).llm(answer="a", question="q")) == ((1, 1), False)
        assert len(llm.requests) == 3

    def test_a_retry_that_succeeds_scores(self, http_factory):
        replies = iter([json_reply({}, status=503), _chat_reply("Text: 3\nImage: 3")])
        llm = http_factory(lambda m, p, h, b: next(replies))

        assert asyncio.run(self._judges(llm, llm).llm(answer="a", question="q")) == ((3, 3), True)

    @pytest.mark.parametrize("status", [400, 404, 422])
    def test_a_refusal_is_not_retried(self, http_factory, status):
        mllm = http_factory(lambda m, p, h, b: json_reply({"detail": "too long"}, status=status))

        result = asyncio.run(
            self._judges(mllm, mllm).mllm(answer="<image>", question="q", images=[Image.new("RGB", (8, 8))])
        )

        assert result == ((1, 1, 1), False) and len(mllm.requests) == 1

    def test_an_unreachable_judge_scores_1(self):
        dead = type("Dead", (), {"url": "http://127.0.0.1:9"})()

        assert asyncio.run(self._judges(dead, dead).llm(answer="a", question="q")) == ((1, 1), False)

    def test_max_pixels_scales_as_qwen_vl_would(self):
        image = Image.new("RGB", (2000, 1000))

        decoded = Image.open(io.BytesIO(base64.b64decode(jpeg_data_url(image, 28 * 28 * 1000).split(",", 1)[1])))

        assert decoded.size == (1232, 616) and decoded.width % 28 == 0 and decoded.height % 28 == 0
        assert decoded.width * decoded.height <= 28 * 28 * 1000

    def test_unset_max_pixels_sends_the_image_as_is(self):
        decoded = Image.open(
            io.BytesIO(base64.b64decode(jpeg_data_url(Image.new("RGBA", (999, 77)), 0).split(",")[1]))
        )

        assert (decoded.size, decoded.mode, decoded.format) == ((999, 77), "RGB", "JPEG")
