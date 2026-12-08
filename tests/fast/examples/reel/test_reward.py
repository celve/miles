"""REEL's v1 single-shot reward against what REEL's own code makes of the same trajectories (``make_fixtures.py``),
scored through the shipped scorer config and a fake judge server."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from examples.reel import reward as reel
from miles.rollout.rm_hub.scorers import SGLangScorer
from miles.utils.args.configs.scorer import RewardScorerConfig
from miles.utils.types import Sample

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text())["fixtures"]
SCORER_CONFIG = Path(reel.__file__).with_name("scorer_config.yaml")
MP4_BYTES = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64
SOURCE_SENTENCE = (
    " Source reference videos are represented only by provenance hashes; do not infer their visual content."
)


class FakeJudge:
    """Answers /v1/chat/completions with each answer in turn, repeating the last, and keeps the requests."""

    def __init__(self, *answers: str) -> None:
        self.requests: list[dict] = []
        judge = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                judge.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                answer = answers[min(len(judge.requests), len(answers)) - 1]
                body = json.dumps({"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def scorer(self) -> SGLangScorer:
        (entry,) = yaml.safe_load(SCORER_CONFIG.read_text())
        config = RewardScorerConfig(**(entry | {"retry_initial_delay_secs": 0.0}))
        port = self._server.server_address[1]
        return SGLangScorer(config, args=SimpleNamespace(sglang_model_routers={"judge": ("127.0.0.1", port)}))

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def judge_factory():
    judges = []

    def make(*answers: str) -> FakeJudge:
        judges.append(FakeJudge(*answers))
        return judges[-1]

    yield make
    for judge in judges:
        judge.close()


def answer(trajectory_quality, video_quality, *, position=0, memory_utility=0) -> str:
    return json.dumps(
        {
            "episode_position": position,
            "trajectory_quality": trajectory_quality,
            "video_quality": video_quality,
            "memory_utility": memory_utility,
            "failure_tags": [],
            "rationale": "The courier and the market match the request.",
        }
    )


def write_episode(tmp_path: Path, trajectory: dict) -> Sample:
    (tmp_path / "clip.mp4").write_bytes(MP4_BYTES)
    (tmp_path / "still.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    text = json.dumps(trajectory).replace("@CLIP@", str(tmp_path / "clip.mp4"))
    (tmp_path / "trajectory.json").write_text(text.replace("@PNG@", str(tmp_path / "still.png")))
    return Sample(index=0, metadata={reel.TRAJECTORY_KEY: str(tmp_path / "trajectory.json")})


def without_sources(text: str) -> tuple[str, dict]:
    """REEL's judge text as the port sends it: no source-video sentence, no teacher source in the payload."""
    prose, payload = text[: text.index("{")], json.loads(text[text.index("{") :])
    for shot in payload["shots"]:
        shot.pop("source_teacher_trajectory", None), shot.pop("source_reference_video", None)
    return prose.replace(SOURCE_SENTENCE, ""), payload


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f["name"] for f in FIXTURES])
def test_matches_reels_own_reward(fixture, tmp_path, judge_factory):
    judge = judge_factory(answer(*(fixture["judge_scores"] or (0, 0))))
    sample = write_episode(tmp_path, fixture["trajectory"])
    expected = fixture["reel"]

    got = asyncio.run(reel.reward(None, sample, judge=judge.scorer()))

    if "reel_raises" in expected:
        assert got is None and judge.requests == []
        return
    shot = fixture["trajectory"]["shots"][0]
    assert reel.protocol_score(shot) == expected["protocol"]
    assert got == pytest.approx(expected["reward"], abs=1e-12)
    assert len(judge.requests) == int(expected["judge_called"])
    review = json.loads((tmp_path / reel.REVIEW_FILE).read_text())
    assert review["protocol"] == expected["protocol"] and review["reward"] == got
    if expected["judge_called"]:
        (request,) = judge.requests
        clip, text = request["messages"][1]["content"]
        assert clip["video_url"]["url"] == (tmp_path / "clip.mp4").resolve().as_uri()
        assert without_sources(text["text"].replace(str((tmp_path / "clip.mp4").resolve()), "@CLIP@")) == (
            without_sources(expected["judge_user_text"])
        )


def test_a_group_gets_one_reward_per_episode(tmp_path, judge_factory):
    by_name = {f["name"]: f for f in FIXTURES}
    samples = []
    for name in ("clean", "registry_not_first", "infra_tool_failure"):
        (tmp_path / name).mkdir()
        samples.append(write_episode(tmp_path / name, by_name[name]["trajectory"]))
    judge = judge_factory(answer(7, 8))

    rewards = asyncio.run(reel.reward(None, samples, judge=judge.scorer()))

    assert rewards == [pytest.approx(by_name["clean"]["reel"]["reward"]), 0.0, None]


@pytest.mark.parametrize(
    "bad_answer",
    [
        answer(7, 8, position=1),
        answer(7, 8, memory_utility=3),
        answer(11, 8),
        answer("7", 8),
        # REEL's own nested shape: the judge client reads top-level numbers.
        json.dumps({"episode_position": 0, "scores": {"trajectory_quality": 7, "video_quality": 8}}),
        "Trajectory 7, video 8.",
    ],
    ids=["wrong-position", "memory-utility", "out-of-range", "string-score", "nested-scores", "no-json"],
)
def test_a_judge_answer_reel_would_reject_drops_the_group_after_three_attempts(bad_answer, tmp_path, judge_factory):
    judge = judge_factory(bad_answer)
    sample = write_episode(tmp_path, FIXTURES[0]["trajectory"])

    assert asyncio.run(reel.reward(None, sample, judge=judge.scorer())) is None
    assert len(judge.requests) == 3


def test_a_retried_answer_scores(tmp_path, judge_factory):
    judge = judge_factory("not json", answer(7, 8))
    sample = write_episode(tmp_path, FIXTURES[0]["trajectory"])

    assert asyncio.run(reel.reward(None, sample, judge=judge.scorer())) == pytest.approx(0.2 + 0.025 * 7 + 0.055 * 8)


def test_the_judge_gets_reels_rubric_and_settings(tmp_path, judge_factory):
    judge = judge_factory(answer(7, 8))
    asyncio.run(reel.reward(None, write_episode(tmp_path, FIXTURES[0]["trajectory"]), judge=judge.scorer()))

    (request,) = judge.requests
    assert request["temperature"] == 0.0 and request["max_tokens"] == 4096
    assert request["messages"][0] == {"role": "system", "content": reel.JUDGE_INSTRUCTIONS}


def test_a_sample_without_a_trajectory_stops_the_rollout(judge_factory):
    with pytest.raises(ValueError, match="reel_trajectory_path"):
        asyncio.run(reel.reward(None, Sample(index=0, metadata={}), judge=judge_factory().scorer()))


def test_an_unreadable_trajectory_drops_the_group(tmp_path, judge_factory):
    (tmp_path / "trajectory.json").write_text('{"mode": "single", "mode": "multi"}')
    sample = Sample(index=0, metadata={reel.TRAJECTORY_KEY: str(tmp_path / "trajectory.json")})

    assert asyncio.run(reel.reward(None, sample, judge=judge_factory().scorer())) is None
