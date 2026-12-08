"""`llmi_rm` wired to fake engines and judges through its router entries, and the per-step log functions."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from examples.experimental.llmi import reward
from examples.experimental.llmi.reward import REWARD_KEY, LlmiLogConfig, LlmiRewardConfig, llmi_rm

from miles.utils.retry_utils import NonRetryableError
from miles.utils.test_utils.mock_image_engine import MockImageEngine
from miles.utils.types import Sample

from .conftest import json_reply

_TAG = "<imgen>{'source': 'diffusion', 'description': 'cat', 'params': {'prompt': 'a cat'}}</imgen>"
_EDIT = (
    "<imgen>{'source': 'edit', 'description': 'blue', 'params': {'img_index': 0, 'prompt': 'make it blue'}}</imgen>"
)


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(reward, "_states", {})


@pytest.fixture
def engine():
    engine = MockImageEngine()
    yield engine
    engine.close()


def _judge_server(http_factory, llm_answer: str = "Text: 5\nImage: 4"):
    def answer(method, path, headers, body):
        mllm = "image_url" in body.decode()
        content = "Image Quality: 4\nTask Relevance: 5\nText-Image Relevance: 3" if mllm else llm_answer
        return json_reply({"choices": [{"message": {"content": content}}]})

    return http_factory(answer)


def _args(engine, judge, **overrides) -> SimpleNamespace:
    defaults = {name: field.default for name, field in LlmiRewardConfig.model_fields.items()}
    routers = {
        "policy": ("127.0.0.1", 1),
        "qwen_image": (engine.url.removeprefix("http://").split(":")[0], int(engine.url.rsplit(":", 1)[1])),
        "qwen_image_edit": (engine.url.removeprefix("http://").split(":")[0], int(engine.url.rsplit(":", 1)[1])),
        "llm_judge": (judge.host, judge.port),
        "mllm_judge": (judge.host, judge.port),
    }
    values = defaults | dict(
        rollout_skip_special_tokens=True,
        sglang_model_routers=routers,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=1,
        llmi_mllm_max_pixels=0,
    )
    return SimpleNamespace(**(values | overrides))


def _sample(
    response: str, *, image_num: int = 1, split: str = "train", tools=("diffusion",), index: int = 0
) -> Sample:
    extra_info = {"image_num": image_num, "question": "Draw a cat.", "split": split, "tools": list(tools)}
    return Sample(index=index, response=response, metadata={"data_source": "interleaved", "extra_info": extra_info})


def _score(args, *samples: Sample) -> list[float]:
    async def run():
        return await asyncio.gather(*(llmi_rm(args, s) for s in samples))

    return asyncio.run(run())


class TestReward:
    def test_a_tagged_response_is_drawn_judged_and_scored(self, engine, http_factory):
        judge = _judge_server(http_factory)
        sample = _sample(f"A cat {_TAG}, then blue {_EDIT}.", image_num=2, tools=("diffusion", "edit"))

        (score,) = _score(_args(engine, judge), sample)

        parts = sample.metadata[REWARD_KEY]
        assert parts["vlm_response"] == "A cat <image>, then blue <image>."
        assert (parts["img_num_score"], parts["llm_text_score"], parts["img_quality_score"]) == (1, 5, 4)
        assert score == pytest.approx(0.2 + 0.3 * (4 + 5 + 3 - 3) / 12 + 0.5 * ((1.4 * 5 + 0.6 * 4) / 2 - 1) / 4)
        assert parts["stats/edit_success"] == 1 and parts["tool_f1"] == 1.0 and parts["images"] == 2
        assert len(engine.requests) == 2 and len(judge.requests) == 2

    def test_a_judge_that_is_down_scores_1_and_never_none(self, engine):
        dead = SimpleNamespace(host="127.0.0.1", port=9)
        sample = _sample(f"A cat {_TAG}.")

        (score,) = _score(_args(engine, dead), sample)

        parts = sample.metadata[REWARD_KEY]
        assert (parts["llm_text_score"], parts["img_quality_score"], parts["llm_judge_ok"]) == (1, 1, False)
        assert score == pytest.approx(0.2)

    def test_a_scoring_stage_that_raises_scores_0(self, engine, http_factory):
        sample = _sample("Text only.")
        del sample.metadata["extra_info"]["split"]

        (score,) = _score(_args(engine, _judge_server(http_factory)), sample)

        assert score == 0.0 and sample.metadata[REWARD_KEY]["failed_stage"] == "score"

    def test_a_think_block_is_dropped_before_the_tools_and_judges(self, engine, http_factory):
        judge = _judge_server(http_factory)
        sample = _sample(f"<think>maybe {_TAG}</think>No pictures.", image_num=-1, tools=())

        _score(_args(engine, judge), sample)

        assert engine.requests == []
        assert json.loads(judge.requests[0][2])["messages"][1]["content"].endswith("Answer: No pictures.")

    def test_images_are_saved_when_asked(self, engine, http_factory, tmp_path):
        sample = _sample(f"A cat {_TAG}.")

        _score(_args(engine, _judge_server(http_factory), llmi_image_dir=str(tmp_path)), sample)

        (path,) = sample.metadata[REWARD_KEY]["image_paths"]
        assert path.startswith(str(tmp_path)) and path.endswith(".png")

    def test_an_image_directory_that_cannot_be_made_still_scores(self, engine, http_factory, tmp_path):
        (tmp_path / "taken").write_text("a file where the directory should be")
        sample = _sample(f"A cat {_TAG}.")

        (score,) = _score(_args(engine, _judge_server(http_factory), llmi_image_dir=str(tmp_path / "taken")), sample)

        assert score > 0 and sample.metadata[REWARD_KEY]["image_paths"] == []

    def test_tool_concurrency_is_capped(self, http_factory):
        engine = MockImageEngine()
        try:
            from miles.utils.test_utils.mock_image_engine import ScriptedReply

            engine._replies = [ScriptedReply(delay_secs=0.2)] * 8
            samples = [_sample(f"A cat {_TAG}.", index=i) for i in range(8)]
            _score(_args(engine, _judge_server(http_factory), llmi_max_tool_samples=3), *samples)
        finally:
            engine.close()

        assert engine.max_in_flight == 3

    def test_skipped_special_tokens_are_required(self, engine, http_factory):
        with pytest.raises(NonRetryableError, match="--rollout-skip-special-tokens"):
            _score(_args(engine, _judge_server(http_factory), rollout_skip_special_tokens=False), _sample("x"))

    def test_an_unknown_model_stops_the_run(self, engine, http_factory):
        with pytest.raises(NonRetryableError, match="no_such_judge"):
            _score(_args(engine, _judge_server(http_factory), llmi_llm_judge_model="no_such_judge"), _sample("x"))


def _parts(**overrides) -> dict:
    base = {
        "img_num_score": 1,
        "llm_text_score": 5,
        "llm_image_score": 4,
        "img_quality_score": 4,
        "ti_rel_score": 5,
        "tq_rel_score": 3,
        "llm_score": 0.85,
        "mllm_score": 0.75,
        "r_tool": 1.0,
        "score": 0.85,
        "tool_f1": 1.0,
        "tool_precision": 1.0,
        "tool_recall": 1.0,
        "images": 1,
        "tags": 1,
        "llm_judge_ok": True,
        "mllm_judge_ok": True,
        "tool_secs": 1.0,
        "judge_secs": 2.0,
    }
    stats = {f"stats/{t}_{f}": 0 for t in ("diffusion", "search", "code", "edit") for f in ("total", "success")}
    stats |= {"stats/diffusion_total": 1, "stats/diffusion_success": 1}
    return base | stats | overrides


class TestMetrics:
    def test_llmi_s_means_leave_samples_without_images_out_of_the_mllm_scores(self):
        no_image = _parts(img_quality_score=0, ti_rel_score=0, tq_rel_score=0, mllm_score=0, img_num_score=0)

        metrics = reward.llmi_metrics([_parts(), no_image])

        assert metrics["score/img_num_score"] == 0.5
        assert metrics["score/img_quality_score"] == 4 and metrics["score/mllm_score"] == 0.75
        assert metrics["stats/diffusion_total"] == 2 and metrics["stats/diffusion_success_rate"] == 1.0
        assert "stats/search_success_rate" not in metrics

    def test_failed_samples_count_as_zeros_and_are_counted(self):
        failed = reward.failed_components() | {"failed_stage": "tools", "tool_secs": 0.1}

        metrics = reward.llmi_metrics([_parts(), failed])

        assert metrics["score/overall_score"] == pytest.approx(0.425) and metrics["failed_samples"] == 1
        assert metrics["tool_f1"] == 1.0

    def test_validation_means_keep_the_zeros(self):
        no_image = _parts(img_quality_score=0, ti_rel_score=0, tq_rel_score=0, mllm_score=0)

        assert reward.validation_metrics([_parts(), no_image])["val/img_quality_score"] == 2


class TestLogFunctions:
    def _samples(self) -> list[Sample]:
        scored = Sample(index=0, response="r", reward=0.85, metadata={REWARD_KEY: _parts(), "extra_info": {}})
        return [scored, Sample(index=1, response="r2", metadata={})]

    def test_rollout_metrics_go_to_tracking_and_the_sample_log(self, monkeypatch, tmp_path):
        logged = []
        monkeypatch.setattr(reward.tracking, "log", lambda args, metrics, step_key: logged.append((metrics, step_key)))
        monkeypatch.setattr(reward, "compute_rollout_step", lambda args, rollout_id: rollout_id)
        args = SimpleNamespace(llmi_sample_log=str(tmp_path))

        assert reward.log_rollout_data(3, args, self._samples(), {}, 10.0) is False

        ((metrics, step_key),) = logged
        assert step_key == "rollout/step" and metrics["rollout/step"] == 3
        assert metrics["rollout/llmi/score/overall_score"] == 0.85 and metrics["rollout/llmi/unscored"] == 1
        (row,) = [json.loads(line) for line in (tmp_path / "rollout_00003.jsonl").read_text().splitlines()]
        assert row["score"] == 0.85 and row["reward"] == 0.85

    def test_eval_metrics_are_per_dataset(self, monkeypatch):
        logged = []
        monkeypatch.setattr(reward.tracking, "log", lambda args, metrics, step_key: logged.append((metrics, step_key)))
        monkeypatch.setattr(reward, "compute_rollout_step", lambda args, rollout_id: rollout_id)
        data = {"llmi_test": {"rewards": [0.85, 0.0], "samples": self._samples()}}

        assert reward.log_eval_rollout_data(10, SimpleNamespace(llmi_sample_log=None), data, None) is False

        ((metrics, step_key),) = logged
        assert step_key == "eval/step"
        assert metrics["eval/llmi_test/llmi/score/img_num_score"] == 1
        assert metrics["eval/llmi_test/llmi/val/img_quality_score"] == 4

    def test_both_log_functions_share_one_config(self):
        assert reward.log_rollout_data.config_class is reward.log_eval_rollout_data.config_class is LlmiLogConfig
