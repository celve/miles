"""REEL's multi-shot reward and per-shot credit against REEL's own multi-mode reward on the same windows
(``reel_oracle.py``), scored through the shipped scorer config and a fake judge server. Needs ``REEL_DIR``."""

import asyncio
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from examples.reel.paths import ROOT_ENV_VAR, reel_root

if reel_root() is None:
    pytest.skip(f"needs REEL's checkout: set {ROOT_ENV_VAR}", allow_module_level=True)

from examples.reel import credit  # noqa: E402
from examples.reel import reward as reel  # noqa: E402
from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state  # noqa: E402
from tests.fast.examples.reel import cases  # noqa: E402
from tests.fast.examples.reel.test_reward import judge_factory, reel_results, without_sources  # noqa: E402, F401
from tests.fast.ray.rollout.conftest import make_rollout_config, make_sample  # noqa: E402
from tests.fast.rollout.generate_hub.test_agentic_v2 import (  # noqa: E402
    _generate_input,
    _patch_agent,
    _session_metadata,
    _Tracer,
)

from miles.backends.training_utils.data.context_parallel import get_sum_of_sample_mean  # noqa: E402
from miles.backends.training_utils.loss.hub.advantages import compute_advantages  # noqa: E402
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data  # noqa: E402
from miles.rollout.generate_hub import agentic_tool_call  # noqa: E402
from miles.rollout.session.samples.codec import SamplesReply  # noqa: E402
from miles.utils.retry_utils import NonRetryableError  # noqa: E402
from miles.utils.types import Sample  # noqa: E402

WINDOWS = cases.window_cases()


def window_answer(scores):
    """The judge's answer for the position its request names, from that position's (trajectory, video, memory)."""

    def answer(request) -> str:
        text = "\n".join(part.get("text", "") for part in request["messages"][1]["content"])
        position = int(re.search(r"target_episode_position=(\d+)", text)[1])
        terms = dict(zip(("trajectory_quality", "video_quality", "memory_utility"), scores[position], strict=True))
        return json.dumps({"episode_position": position, **terms, "failure_tags": [], "rationale": "Matches."})

    return answer


def write_window(tmp_path: Path, trajectory: dict, *, group_index=0, index=0) -> list[Sample]:
    """The window's trajectory on disk and one sample per shot, each ending on its shot's last chat response."""
    (tmp_path / "clip.mp4").write_bytes(cases.MP4_BYTES)
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(trajectory).replace("@CLIP@", str(tmp_path / "clip.mp4")))
    return [
        Sample(
            group_index=group_index,
            index=index,
            metadata={reel.TRAJECTORY_KEY: str(path), "leaf": {"response_id": shot["miles"]["response_ids"][-1]}},
        )
        for shot in trajectory["shots"]
    ]


def score(judge, samples):
    return asyncio.run(reel.reward(judge.args, samples, judge=judge.scorer()))


@pytest.mark.parametrize("name", list(WINDOWS))
def test_matches_reels_own_multi_shot_reward(name, tmp_path, judge_factory, reel_results):  # noqa: F811
    trajectory, scores = WINDOWS[name]
    expected = reel_results[name]
    judge = judge_factory(window_answer(scores or [(0, 0, 0)] * len(trajectory["shots"])))
    samples = write_window(tmp_path, trajectory)

    returns = score(judge, samples)

    if "raises" in expected:
        assert returns == [None] * len(samples) and judge.requests == []
        return
    assert None not in returns
    record = json.loads(reel.review_path(tmp_path / "trajectory.json").read_text())
    assert record["protocol"]["shots"] == expected["protocols"]
    assert record["reward"] == pytest.approx(expected["reward"], abs=1e-12)
    assert record["local_shot_rewards"] == pytest.approx(expected["local_shot_rewards"], abs=1e-12)
    episode, locals_ = expected["reward"], expected["local_shot_rewards"]
    assert reel.SPEC.local_mix == 0.5
    assert returns == pytest.approx([min(1.0, max(0.0, 0.5 * episode + 0.5 * local)) for local in locals_], abs=1e-12)
    assert len(judge.requests) == len(expected["judge_texts"]) == (len(samples) if expected["judge_called"] else 0)
    sent = sorted(
        (request["messages"][1]["content"][1]["text"] for request in judge.requests),
        key=lambda text: text.split("\n", 1)[0],
    )
    for text, reels in zip(sent, sorted(expected["judge_texts"], key=lambda t: t.split("\n", 1)[0]), strict=True):
        text = text.replace(str((tmp_path / "clip.mp4").resolve()), cases.CLIP)
        assert text[: text.index("{")] == reels[: reels.index("{")]
        assert without_sources(text) == without_sources(reels)


def test_one_judge_call_per_shot_each_on_its_own_clip_and_position(tmp_path, judge_factory):  # noqa: F811
    trajectory, scores = WINDOWS["window_four_shots_penalized"]
    for position, shot in enumerate(trajectory["shots"]):
        (tmp_path / f"clip{position}.mp4").write_bytes(cases.MP4_BYTES + bytes([position]))
        shot["output_video_path"] = str(tmp_path / f"clip{position}.mp4")
    trajectory["shot_video_paths"] = [shot["output_video_path"] for shot in trajectory["shots"]]
    judge = judge_factory(window_answer(scores))

    score(judge, write_window(tmp_path, trajectory))

    calls = sorted(
        (request["messages"][1]["content"][1]["text"].split("\n", 1)[0], request["messages"][1]["content"][0])
        for request in judge.requests
    )
    assert calls == [
        (
            f"target_episode_position={p}",
            {"type": "video_url", "video_url": {"url": (tmp_path / f"clip{p}.mp4").as_uri()}},
        )
        for p in range(4)
    ]
    assert all(request["max_tokens"] == 8192 for request in judge.requests)


def _before_the_position(request) -> str:
    """The prompt up to the shot's position line: the system prompt and the user text before the clip, less that line."""
    content = request["messages"][1]["content"]
    clip = next(i for i, part in enumerate(content) if part["type"] == "video_url")
    text = "".join(part["text"] for part in content[:clip])
    return json.dumps([request["messages"][0], text[: text.rfind("target_episode_position=")]])


def _judged_window(tmp_path, make_judge, monkeypatch, *, payload_first: bool):
    trajectory, scores = copy.deepcopy(WINDOWS["window_four_shots_penalized"])
    for position, shot in enumerate(trajectory["shots"]):
        (tmp_path / f"clip{position}.mp4").write_bytes(cases.MP4_BYTES + bytes([position]))
        shot["output_video_path"] = str(tmp_path / f"clip{position}.mp4")
    trajectory["shot_video_paths"] = [shot["output_video_path"] for shot in trajectory["shots"]]
    monkeypatch.setenv("REEL_JUDGE_PAYLOAD_FIRST", "1" if payload_first else "0")
    judge = make_judge(window_answer(scores))
    returns = score(judge, write_window(tmp_path, trajectory))
    record = json.loads(reel.review_path(tmp_path / "trajectory.json").read_text())
    requests = sorted(
        judge.requests, key=lambda request: json.loads(window_answer(scores)(request))["episode_position"]
    )
    return returns, record, requests


def test_payload_first_shares_everything_up_to_each_shots_position(tmp_path, judge_factory, monkeypatch):  # noqa: F811
    _, _, requests = _judged_window(tmp_path, judge_factory, monkeypatch, payload_first=True)

    shared = {_before_the_position(request) for request in requests}
    assert len(requests) == 4 and len(shared) == 1
    text = json.loads(shared.pop())[1]
    assert len(json.loads(text[text.index("{") :])["shots"]) == 4
    for position, request in enumerate(requests):
        before, clip = request["messages"][1]["content"]
        assert before["text"].endswith(f"}}\ntarget_episode_position={position}") and clip["type"] == "video_url"


def test_payload_first_only_moves_the_position_line(tmp_path, judge_factory, monkeypatch):  # noqa: F811
    (tmp_path / "old").mkdir(), (tmp_path / "new").mkdir()
    old = _judged_window(tmp_path / "old", judge_factory, monkeypatch, payload_first=False)
    new = _judged_window(tmp_path / "new", judge_factory, monkeypatch, payload_first=True)

    assert new[0] == old[0] and None not in new[0]
    assert {k: v for k, v in new[1].items() if k not in ("trajectory_path", "clips")} == {
        k: v for k, v in old[1].items() if k not in ("trajectory_path", "clips")
    }
    for position, (before, after) in enumerate(zip(old[2], new[2], strict=True)):
        (clip, reels), (moved, clip_after) = before["messages"][1]["content"], after["messages"][1]["content"]
        line = f"target_episode_position={position}"
        rest = moved["text"].removesuffix(f"\n{line}")
        assert moved["text"].endswith(f"\n{line}")
        assert reels["text"].replace(str(tmp_path / "old"), str(tmp_path / "new")) == f"{line}\n{rest}"
        assert clip["video_url"]["url"].replace("/old/", "/new/") == clip_after["video_url"]["url"]
        assert before["messages"][0] == after["messages"][0]


def test_an_unreadable_payload_order_stops_the_rollout(tmp_path, judge_factory, monkeypatch):  # noqa: F811
    monkeypatch.setenv("REEL_JUDGE_PAYLOAD_FIRST", "true")
    trajectory, scores = WINDOWS["window_clean"]

    with pytest.raises(NonRetryableError, match="REEL_JUDGE_PAYLOAD_FIRST is 'true'"):
        score(judge_factory(window_answer(scores)), write_window(tmp_path, trajectory))


def test_a_window_is_judged_once_whatever_order_its_samples_come_in(tmp_path, judge_factory):  # noqa: F811
    trajectory, scores = WINDOWS["window_four_shots_penalized"]
    samples = write_window(tmp_path, trajectory)
    judge = judge_factory(window_answer(scores))

    returns = score(judge, samples[::-1])

    assert len(judge.requests) == 4
    assert returns == [sample.metadata[reel.CREDIT_KEY]["return"] for sample in samples[::-1]]
    assert [sample.metadata[reel.CREDIT_KEY]["episode_position"] for sample in samples[::-1]] == [3, 2, 1, 0]


@pytest.mark.parametrize(
    "kept", [[0, 1, 3], [0, 1, 1, 3], [0, 1, 2, 3, 2]], ids=["missing", "duplicate-masks-missing", "branched"]
)
def test_a_window_without_exactly_one_sample_per_shot_is_dropped_unjudged(kept, tmp_path, judge_factory):  # noqa: F811
    """A shot the session dropped or one that branched breaks REEL's one output per shot: the group is dropped and
    refilled rather than trained with a missing or doubled position."""
    trajectory, scores = WINDOWS["window_four_shots_penalized"]
    samples = write_window(tmp_path, trajectory)
    judge = judge_factory(window_answer(scores))

    returns = score(judge, [samples[p] for p in kept])

    assert returns == [None] * len(kept) and judge.requests == []
    assert all(reel.CREDIT_KEY not in sample.metadata for sample in samples)


def test_windows_share_the_scorers_judge_concurrency(tmp_path, judge_factory):  # noqa: F811
    judge = judge_factory(window_answer([(7, 7, 7)] * 2), delay=0.05)
    scorer = judge.scorer(max_concurrency=1)
    samples = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        samples += write_window(tmp_path / name, WINDOWS["window_clean"][0])

    asyncio.run(reel.reward(judge.args, samples, judge=scorer))

    assert len(judge.requests) == 4 and judge.most_in_flight == 1


def test_single_shots_and_windows_share_the_scorers_judge_concurrency(tmp_path, judge_factory):  # noqa: F811
    trajectory, scores = WINDOWS["window_clean"]
    single, (t, v) = cases.cases()["clean"]
    judge = judge_factory(_by_mode(scores, (t, v)), delay=0.05)
    scorer = judge.scorer(max_concurrency=1)
    (tmp_path / "w").mkdir(), (tmp_path / "s").mkdir()
    samples = write_window(tmp_path / "w", trajectory)
    (tmp_path / "s" / "clip.mp4").write_bytes(cases.MP4_BYTES)
    (tmp_path / "s" / "t.json").write_text(json.dumps(single).replace("@CLIP@", str(tmp_path / "s" / "clip.mp4")))
    samples.append(Sample(index=1, metadata={reel.TRAJECTORY_KEY: str(tmp_path / "s" / "t.json")}))

    values = asyncio.run(reel.reward(judge.args, samples, judge=scorer))

    assert None not in values and len(judge.requests) == 3 and judge.most_in_flight == 1


def test_each_sample_carries_its_shots_credit(tmp_path, judge_factory):  # noqa: F811
    trajectory, scores = WINDOWS["window_clean"]
    samples = write_window(tmp_path, trajectory)
    returns = score(judge_factory(window_answer(scores)), samples)

    assert None not in returns
    first, second = (sample.metadata[reel.CREDIT_KEY] for sample in samples)
    assert (first["episode_position"], second["episode_position"]) == (0, 1)
    assert (first["trajectory_quality"], first["video_quality"], first["memory_utility"]) == (0.7, 0.8, 0.6)
    assert first["episode"] == second["episode"] and [first["return"], second["return"]] == returns


@pytest.mark.parametrize("response_id", [None, "chatcmpl-unknown"])
def test_a_sample_no_shot_answered_stops_the_rollout(response_id, tmp_path, judge_factory):  # noqa: F811
    samples = write_window(tmp_path, WINDOWS["window_clean"][0])
    samples[0].metadata["leaf"] = {"response_id": response_id}

    with pytest.raises(ValueError, match="miles.response_ids"):
        score(judge_factory(window_answer([(7, 7, 7)] * 2)), samples)


def test_a_judge_that_fails_one_shot_drops_the_window(tmp_path, judge_factory):  # noqa: F811
    judge = judge_factory(
        lambda request: "not json" if "position=1" in json.dumps(request) else window_answer([(7, 7, 7)] * 2)(request)
    )

    assert score(judge, write_window(tmp_path, WINDOWS["window_clean"][0])) == [None, None]


def test_a_judge_that_zeroes_failures_stops_the_rollout_unasked(tmp_path, judge_factory):  # noqa: F811
    judge = judge_factory(window_answer([(7, 7, 7)] * 2))
    samples = write_window(tmp_path, WINDOWS["window_clean"][0])

    with pytest.raises(NonRetryableError, match="zero_on_failure: True"):
        asyncio.run(reel.reward(judge.args, samples, judge=judge.scorer(zero_on_failure=True)))
    assert judge.requests == []


def test_single_shot_episodes_score_as_before_beside_a_window(tmp_path, judge_factory, reel_results):  # noqa: F811
    (tmp_path / "w").mkdir(), (tmp_path / "s").mkdir()
    trajectory, scores = WINDOWS["window_clean"]
    samples = write_window(tmp_path / "w", trajectory)
    single, (t, v) = cases.cases()["clean"]
    (tmp_path / "s" / "clip.mp4").write_bytes(cases.MP4_BYTES)
    (tmp_path / "s" / "t.json").write_text(json.dumps(single).replace("@CLIP@", str(tmp_path / "s" / "clip.mp4")))
    single_sample = Sample(index=1, metadata={reel.TRAJECTORY_KEY: str(tmp_path / "s" / "t.json")})
    judge = judge_factory(_by_mode(scores, (t, v)))

    values = score(judge, samples + [single_sample])

    assert values[2] == pytest.approx(reel_results["clean"]["reward"], abs=1e-12)
    assert reel.CREDIT_KEY not in single_sample.metadata


def _by_mode(window_scores, single_scores):
    window = window_answer(window_scores)

    def answer(request):
        if '"mode": "single"' in request["messages"][1]["content"][1]["text"]:
            return json.dumps(
                {
                    "episode_position": 0,
                    "trajectory_quality": single_scores[0],
                    "video_quality": single_scores[1],
                    "memory_utility": 0,
                    "failure_tags": [],
                    "rationale": "x",
                }
            )
        return window(request)

    return answer


# ----------------------------- per-shot credit -----------------------------


def credited(group_index, index, position, value, trajectory_path, rollout_id, tokens=4):
    sample = make_sample(group_index=group_index, index=index, reward=value, response_length=tokens)
    sample.rollout_id = rollout_id
    sample.metadata[reel.CREDIT_KEY] = {
        "episode_position": position,
        "episode": 0.5,
        "trajectory_path": trajectory_path,
    }
    return sample


def test_credit_standardizes_per_prompt_and_shot_position(tmp_path):
    args = make_rollout_config(
        advantage_estimator="grpo",
        rewards_normalization=True,
        grpo_std_normalization=True,
        custom_reward_post_process_path="examples.reel.credit.post_process",
    )
    returns = {
        (0, 0, 0): 0.9,
        (0, 0, 1): 0.2,
        (0, 1, 0): 0.5,
        (0, 1, 1): 0.6,
        (0, 2, 0): 0.4,
        (0, 2, 1): 0.1,
        (1, 0, 0): 0.3,
        (1, 0, 1): 0.3,
        (1, 1, 0): 0.7,
        (1, 1, 1): 0.3,
    }
    samples = [
        credited(g, 10 * g + w, p, r, str(tmp_path / f"g{g}w{w}.json"), rollout_id=(10 * g + w) * 2**20 + p)
        for (g, w, p), r in returns.items()
    ]

    out = convert_samples_to_train_data(args, samples, {}, None, credit.post_process)

    for row, ((g, _w, p), r) in enumerate(returns.items()):
        peers = [value for (g2, _, p2), value in returns.items() if (g2, p2) == (g, p)]
        mean = sum(peers) / len(peers)
        std = (sum((x - mean) ** 2 for x in peers) / (len(peers) - 1)) ** 0.5
        assert out["raw_reward"][row] == pytest.approx(r)
        assert out["rewards"][row] == pytest.approx((r - mean) / (std + 1e-6) if std > 0 else r - mean, abs=1e-6)
    rows = json.loads((tmp_path / "g0w0.credit.json").read_text())
    assert [row["episode_position"] for row in rows] == [0, 1] and rows[0]["group_size"] == 3
    assert rows[0]["advantage"] == pytest.approx(out["rewards"][0])


def _window_outputs(monkeypatch, index, lengths, masks, per_sample) -> list[Sample]:
    """One agent call's shot samples, given their rollout ids by the real generate function."""
    leaves = [
        Sample(status=Sample.Status.COMPLETED, tokens=list(range(3 + n)), response_length=n, loss_mask=list(mask))
        for n, mask in zip(lengths, masks, strict=True)
    ]
    tracer = _Tracer(SamplesReply(samples=leaves, session_metadata=_session_metadata(), empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    generate_input = _generate_input(session_rollout_id_per_sample=per_sample)
    generate_input.sample.index = index
    return asyncio.run(agentic_tool_call.generate(generate_input)).samples


@pytest.mark.parametrize("per_sample", [True, False])
def test_each_shots_advantage_lands_on_its_own_tokens_only_per_sample(tmp_path, monkeypatch, per_sample):
    """Two windows of two shots, from rollout ids to each token's policy gradient: with per-sample ids each shot is
    its own loss unit, its advantage reaching only its own unmasked tokens, each weighted by 1 / its own token count;
    with the call's shared id, a shot's tokens are weighted by the whole window's count."""
    make_parallel_state()
    lengths, masks = [3, 5, 4, 6], [[1, 1, 1], [1, 0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1, 1, 1]]
    returns = [0.9, 0.1, 0.3, 0.7]
    samples = []
    for window in range(2):
        rows = slice(2 * window, 2 * window + 2)
        outputs = _window_outputs(monkeypatch, window, lengths[rows], masks[rows], per_sample)
        for position, sample in enumerate(outputs):
            path = str(tmp_path / f"w{window}.json")
            sample.group_index, sample.reward = 0, returns[2 * window + position]
            sample.metadata[reel.CREDIT_KEY] = {"episode_position": position, "episode": 0.5, "trajectory_path": path}
            samples.append(sample)
    args = make_rollout_config(
        advantage_estimator="grpo",
        rewards_normalization=True,
        grpo_std_normalization=True,
        custom_reward_post_process_path="examples.reel.credit.post_process",
    )

    data = convert_samples_to_train_data(args, samples, {}, None, credit.post_process)
    loss_masks = [torch.tensor(mask, dtype=torch.float32) for mask in data["loss_masks"]]
    advantages, _ = compute_advantages(
        args=SimpleNamespace(advantage_estimator="grpo"),
        kl=[torch.zeros(n) for n in data["response_lengths"]],
        rewards=data["rewards"],
        log_probs=None,
        loss_masks=loss_masks,
        total_lengths=[len(tokens) for tokens in data["tokens"]],
        response_lengths=data["response_lengths"],
    )
    log_probs = torch.zeros(sum(lengths), requires_grad=True)
    ratio = torch.exp(log_probs - log_probs.detach())
    sum_of_sample_mean = get_sum_of_sample_mean(
        [len(tokens) for tokens in data["tokens"]],
        data["response_lengths"],
        loss_masks,
        denominators=torch.tensor(data["rollout_mask_sums"], dtype=torch.float32),
    )
    sum_of_sample_mean(-ratio * torch.cat(advantages)).backward()

    advantage = 0.5**0.5 * torch.tensor([1.0, -1.0, -1.0, 1.0])
    own = [sum(mask) for mask in masks]
    window_total = [own[0] + own[1]] * 2 + [own[2] + own[3]] * 2
    for row, (grad, mask) in enumerate(zip(log_probs.grad.split(lengths), loss_masks, strict=True)):
        denominator = own[row] if per_sample else window_total[row]
        expected = -advantage[row] * mask / denominator
        assert torch.allclose(grad, expected, atol=1e-5), (row, grad, expected)
    assert len(set(data["rollout_ids"])) == (4 if per_sample else 2)
