"""REEL's v1 single-shot reward against what REEL's own reward code makes of the same episodes, scored through the
shipped scorer config and a fake judge server. Needs ``REEL_DIR``, a checkout of REEL at
``paths.REEL_COMMIT``; REEL's reward runs in its own process (``reel_oracle.py``)."""

import asyncio
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from examples.reel.paths import ROOT_ENV_VAR, reel_root

if reel_root() is None:
    pytest.skip(f"needs REEL's checkout: set {ROOT_ENV_VAR}", allow_module_level=True)

from examples.reel import reel_source  # noqa: E402
from examples.reel import reward as reel  # noqa: E402
from tests.fast.examples.reel import cases  # noqa: E402

from miles.rollout.rm_hub.scorers import SGLangScorer  # noqa: E402
from miles.utils.args.configs.scorer import RewardScorerConfig  # noqa: E402
from miles.utils.types import Sample  # noqa: E402

CASES = cases.cases()
SCORER_CONFIG = Path(reel.__file__).with_name("scorer_config.yaml")


@pytest.fixture(scope="module")
def reel_results(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("oracle") / "results.json"
    oracle = Path(__file__).with_name("reel_oracle.py")
    # Isolated (-I): a regular `tools` package on PYTHONPATH, such as Miles' or Megatron's, would shadow REEL's.
    run = subprocess.run(
        [sys.executable, "-I", str(oracle), str(reel_root()), str(out)], capture_output=True, text=True
    )
    assert run.returncode == 0, f"REEL's own reward failed; it needs REEL's requirements:\n{run.stderr}"
    return json.loads(out.read_text())


class FakeJudge:
    """Answers /v1/chat/completions with each answer in turn, repeating the last, and keeps the requests; an answer
    may be a function of the request."""

    def __init__(self, *answers: str, delay: float = 0.0) -> None:
        self.requests: list[dict] = []
        self.in_flight = self.most_in_flight = 0
        judge = self
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    judge.requests.append(request)
                    answer = answers[min(len(judge.requests), len(answers)) - 1]
                    judge.in_flight += 1
                    judge.most_in_flight = max(judge.most_in_flight, judge.in_flight)
                time.sleep(delay)
                with lock:
                    judge.in_flight -= 1
                answer = answer(request) if callable(answer) else answer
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

    def scorer(self, **settings) -> SGLangScorer:
        (entry,) = yaml.safe_load(SCORER_CONFIG.read_text())
        config = RewardScorerConfig(**(entry | {"retry_initial_delay_secs": 0.0} | settings))
        return SGLangScorer(config, args=self.args)

    @property
    def args(self) -> SimpleNamespace:
        return SimpleNamespace(sglang_model_routers={"judge": ("127.0.0.1", self._server.server_address[1])})

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def judge_factory():
    judges = []

    def make(*answers: str, delay: float = 0.0) -> FakeJudge:
        judges.append(FakeJudge(*answers, delay=delay))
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
    (tmp_path / "clip.mp4").write_bytes(cases.MP4_BYTES)
    (tmp_path / "still.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    text = json.dumps(trajectory).replace("@CLIP@", str(tmp_path / "clip.mp4"))
    (tmp_path / "trajectory.json").write_text(text.replace("@PNG@", str(tmp_path / "still.png")))
    return Sample(index=0, metadata={reel.TRAJECTORY_KEY: str(tmp_path / "trajectory.json")})


def test_each_episode_of_a_run_keeps_its_own_review(tmp_path, judge_factory):
    trajectory, scores = CASES["clean"]
    sample = write_episode(tmp_path, trajectory)
    samples = []
    for name in ("one", "two"):
        path = (tmp_path / "trajectory.json").rename(tmp_path / f"{name}.json")
        samples.append(Sample(index=len(samples), metadata={reel.TRAJECTORY_KEY: str(path)}))
        sample = write_episode(tmp_path, trajectory)

    rewards = asyncio.run(reel.reward(None, samples + [sample], judge=judge_factory(answer(*scores)).scorer()))

    for name, value in zip(("one", "two", "trajectory"), rewards, strict=True):
        assert json.loads((tmp_path / f"{name}.reward_review.json").read_text())["reward"] == value


def without_sources(text: str) -> dict:
    """The payload REEL's judge sees, less the teacher source entries we do not have."""
    payload = json.loads(text[text.index("{") :])
    for shot in payload["shots"]:
        shot.pop("source_teacher_trajectory", None), shot.pop("source_reference_video", None)
    return payload


@pytest.mark.parametrize("name", list(CASES))
def test_matches_reels_own_reward(name, tmp_path, judge_factory, reel_results):
    trajectory, scores = CASES[name]
    expected = reel_results[name]
    judge = judge_factory(answer(*(scores or (0, 0))))

    got = asyncio.run(reel.reward(None, write_episode(tmp_path, trajectory), judge=judge.scorer()))

    if "raises" in expected:
        assert got is None and judge.requests == []
        return
    assert reel.protocol_score(trajectory["shots"][0]) == expected["protocol"]
    assert got == pytest.approx(expected["reward"], abs=1e-12)
    assert len(judge.requests) == int(expected["judge_called"])
    record = json.loads(reel.review_path(tmp_path / "trajectory.json").read_text())
    assert record["protocol"] == expected["protocol"] and record["reward"] == got
    if expected["judge_called"]:
        (request,) = judge.requests
        assert request["messages"][0]["content"] == reel.CLIP_RUBRIC.instructions
        clip, text = request["messages"][1]["content"]
        assert clip["video_url"]["url"] == (tmp_path / "clip.mp4").resolve().as_uri()
        sent = text["text"].replace(str((tmp_path / "clip.mp4").resolve()), cases.CLIP)
        assert sent[: sent.index("{")] == expected["judge_text"][: expected["judge_text"].index("{")]
        assert without_sources(sent) == without_sources(expected["judge_text"])


def test_the_judge_prompt_is_reels_with_its_scores_unnested():
    raw = reel_source._module_value(
        reel_source._parse(Path(str(reel_root())), reel_source._REWARD), "_JUDGE_SYSTEM_PROMPT"
    ).split("\n")
    flat = reel.CLIP_RUBRIC.instructions.split("\n")

    assert '"scores"' not in reel.CLIP_RUBRIC.instructions and len(flat) == len(raw) - 2
    assert [line.strip().rstrip(",") for line in flat] == [
        line.strip().rstrip(",") for line in raw if line not in ('  "scores": {', "  },")
    ]


def test_a_group_gets_one_reward_per_episode(tmp_path, judge_factory):
    samples = []
    for name in ("clean", "registry_not_first", "infra_tool_failure"):
        (tmp_path / name).mkdir()
        samples.append(write_episode(tmp_path / name, CASES[name][0]))
    judge = judge_factory(answer(7, 8))

    rewards = asyncio.run(reel.reward(None, samples, judge=judge.scorer()))

    assert rewards == [pytest.approx(0.2 + 0.025 * 7 + 0.055 * 8), 0.0, None]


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
    sample = write_episode(tmp_path, CASES["clean"][0])

    assert asyncio.run(reel.reward(None, sample, judge=judge.scorer())) is None
    assert len(judge.requests) == 3


def test_a_retried_answer_scores(tmp_path, judge_factory):
    judge = judge_factory("not json", answer(7, 8))
    sample = write_episode(tmp_path, CASES["clean"][0])

    assert asyncio.run(reel.reward(None, sample, judge=judge.scorer())) == pytest.approx(0.2 + 0.025 * 7 + 0.055 * 8)


def test_the_judge_gets_reels_rubric_and_settings(tmp_path, judge_factory):
    judge = judge_factory(answer(7, 8))
    asyncio.run(reel.reward(None, write_episode(tmp_path, CASES["clean"][0]), judge=judge.scorer()))

    (request,) = judge.requests
    assert request["temperature"] == 0.0 and request["max_tokens"] == 8192
    assert request["messages"][0] == {"role": "system", "content": reel.CLIP_RUBRIC.instructions}


def test_a_sample_without_a_trajectory_stops_the_rollout(judge_factory):
    with pytest.raises(ValueError, match="reel_trajectory_path"):
        asyncio.run(reel.reward(None, Sample(index=0, metadata={}), judge=judge_factory().scorer()))


def test_an_unreadable_trajectory_drops_the_group(tmp_path, judge_factory):
    (tmp_path / "trajectory.json").write_text('{"mode": "single", "mode": "multi"}')
    sample = Sample(index=0, metadata={reel.TRAJECTORY_KEY: str(tmp_path / "trajectory.json")})

    assert asyncio.run(reel.reward(None, sample, judge=judge_factory().scorer())) is None
