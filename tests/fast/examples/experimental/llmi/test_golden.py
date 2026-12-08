"""The port against LLM-I's own reward code: ``golden.json`` holds what LLM-I a20e409 returned on `fixtures.py`'s inputs
(`make_golden.py` wrote it), and each test replays the same inputs on the port."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from examples.experimental.llmi import reward, scoring, tags, tools
from examples.experimental.llmi.interleaved import interleaved_generation
from examples.experimental.llmi.judges import JudgeCallFailed, Judges

from miles.utils.types import Sample

from .fixtures import FakeTools, label_of, mllm_content_summary

GOLDEN = json.loads((Path(__file__).parent / "golden.json").read_text())


class ScriptedJudges(Judges):
    """The port's judges with each chat call answered from a script: an answer, or a failure for None."""

    def __init__(self, llm_output: str | None = None, mllm_output: str | None = None) -> None:
        super().__init__(llm_url="llm", mllm_url="mllm", mllm_max_pixels=0)
        object.__setattr__(self, "outputs", {"llm": llm_output, "mllm": mllm_output})
        object.__setattr__(self, "requests", {"llm": [], "mllm": []})

    async def _chat(self, url: str, body: dict, *, timeout_secs: float) -> str:
        self.requests[url].append(body)
        if self.outputs[url] is None:
            raise JudgeCallFailed("scripted judge failure")
        return self.outputs[url]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("tag, expected", GOLDEN["parse_image_tag"])
def test_parse_image_tag(tag, expected):
    assert repr(tags.parse_image_tag(tag)) == expected


@pytest.mark.parametrize("tag, tag_len, input_image_num, expected", GOLDEN["is_image_valid"])
def test_is_image_valid(tag, tag_len, input_image_num, expected):
    assert tags.is_image_valid(tag, tag_len, input_image_num) is expected


def test_image_count_rules():
    for count, image_num, train, evaluation in GOLDEN["image_num_score"]:
        response = "<image>" * count
        assert scoring.image_num_score(response, image_num) == pytest.approx(train), (count, image_num)
        assert scoring.image_num_score_eval(response, image_num) == evaluation, (count, image_num)


@pytest.mark.parametrize("required, attempted, succeeded, expected", GOLDEN["r_tool"])
def test_r_tool(required, attempted, succeeded, expected):
    assert scoring.calculate_r_tool(set(required), set(attempted), set(succeeded)) == pytest.approx(expected)


@pytest.mark.parametrize("output, expected", GOLDEN["llm_judge"])
def test_llm_judge_scores(output, expected):
    (scores, ok) = asyncio.run(ScriptedJudges(llm_output=output).llm(answer="answer", question="question"))
    assert list(scores) == expected and ok is (output is not None)


@pytest.mark.parametrize("output, num_images, expected", GOLDEN["mllm_judge"])
def test_mllm_judge_scores(output, num_images, expected):
    judges = ScriptedJudges(mllm_output=output)
    images = [FakeTools.image("x")] * num_images
    (scores, _ok) = asyncio.run(judges.mllm(answer="answer", question="question", images=images))
    assert list(scores) == expected
    assert len(judges.requests["mllm"]) == (1 if num_images else 0)


def test_code_tool_wraps_the_code_as_llmi_does():
    assert tools._CODE_HEAD == GOLDEN["code_constants"]["head_code"]
    assert tools._CODE_FOOTER == GOLDEN["code_constants"]["footer_code"]


@pytest.mark.parametrize("code, expected", GOLDEN["sanitize_code"])
def test_sanitize_code(code, expected):
    assert tools.sanitize_code(code) == expected


@pytest.mark.parametrize("case", GOLDEN["interleaved"], ids=lambda case: case["response"][:30])
def test_interleaved_generation(case):
    processed, images, stats = asyncio.run(interleaved_generation(case["response"], FakeTools()))

    assert processed == case["processed"]
    assert [label_of(image) for image in images] == case["labels"]
    assert stats == case["stats"]


@pytest.mark.parametrize("case", GOLDEN["rewards"], ids=lambda case: case["response"][:30])
def test_reward(case, monkeypatch):
    judges = ScriptedJudges(llm_output=case["llm_output"], mllm_output=case["mllm_output"])
    state = reward._State(
        tools=FakeTools(),
        judges=judges,
        weights=scoring.RewardWeights(),
        tool_samples=asyncio.Semaphore(6),
        judged_samples=asyncio.Semaphore(8),
    )
    monkeypatch.setattr(reward, "_state", lambda args: state)
    sample = Sample(
        index=0,
        response=case["response"],
        metadata={"data_source": case["data_source"], "extra_info": case["extra_info"]},
    )

    score = asyncio.run(reward.llmi_rm(SimpleNamespace(llmi_max_tool_calls=8, llmi_image_dir=None), sample))

    parts = sample.metadata[reward.REWARD_KEY]
    assert score == pytest.approx(case["reward"])
    assert {key: parts[key] for key in case["extra"]} == pytest.approx(case["extra"])
    llm_messages = [
        [m | {"content": _sha256(m["content"])} if m["role"] == "system" else m for m in body["messages"]]
        for body in judges.requests["llm"]
    ]
    assert llm_messages == case["llm_messages"]
    mllm_bodies = judges.requests["mllm"]
    assert [mllm_content_summary(b["messages"][1]["content"]) for b in mllm_bodies] == case["mllm_content"]
    assert [_sha256(b["messages"][0]["content"]) for b in mllm_bodies] == case["mllm_system"]
