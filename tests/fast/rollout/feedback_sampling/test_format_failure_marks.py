"""WildAWM failing-turn loss on the Harbor/OpenCode path, end to end.

An agent calls the real session server (v1, as the Harbor recipe runs it) in front of the mock SGLang server,
whose qwen25 parser drops a malformed call as SGLang does. The session server marks the failing turn, the Harbor
reward function scores it, and the real adaptive group runner masks the kept failures to that turn.
"""

import importlib.util
import itertools
import math
from pathlib import Path

import pytest
from tests.fast.fixtures.generation_fixtures import extra_argv_for_variant
from tests.fast.fixtures.rollout_fixtures import RolloutEnvConfig
from tests.fast.rollout.inference_rollout.integration.utils import MODULAR_ROLLOUT_BASE_ARGV, load_and_call_rollout

from miles.ray.rollout.rollout_executor import _compute_rollout_function_config
from miles.rollout.feedback_sampling.adaptive_group import generate_and_rm_adaptive_group
from miles.rollout.feedback_sampling.group_outcome import (
    FORMAT_FAILURE_KEY,
    FORMAT_FAILURE_SPAN_KEY,
    GroupStatus,
    read_outcome,
)
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState
from miles.rollout.reward_shaping import PRECOMPUTED_ADVANTAGE_KEY
from miles.utils.async_utils import run
from miles.utils.test_utils import mock_tools
from miles.utils.test_utils.mock_sglang_server import ProcessResult
from miles.utils.types import Sample

_GENERATE = Path(__file__).resolve().parents[4] / "examples" / "swe-agent-harbor-docker" / "generate.py"
_spec = importlib.util.spec_from_file_location("harbor_generate", _GENERATE)
_harbor_generate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_harbor_generate)
harbor_reward = _harbor_generate.reward_func

G = 4
QUESTION = "What is 42 + year?"
_GOOD_CALL = 'Let me get the year.\n<tool_call>\n{"name": "get_year", "arguments": {}}\n</tool_call><|im_end|>\n'
# a well-formed call that leads to _second_turn, so the malformed turn sits mid-trajectory
_OPENING_CALL = 'Checking the year.\n<tool_call>\n{"name": "get_year", "arguments": {}}\n</tool_call><|im_end|>\n'
# arguments that are not a JSON object: the parser passes the call on and the agent recovers
_BAD_ARGS_CALL = 'Once more.\n<tool_call>\n{"name": "get_year", "arguments": []}\n</tool_call><|im_end|>\n'
# broken JSON: the parser drops the call, so the agent sees plain text and stops
_DROPPED_CALL = 'Let me look.\n<tool_call>\n{"name": "get_year", "arguments": {}\n</tool_call><|im_end|>\n'
# an opener with no call: the parser drops it
_EMPTY_CALL = "Let me look.\n<tool_call>\n<|im_end|>\n"
# a name that is not a string: the parser raises, and SGLang answers with the raw text and no calls
_UNREADABLE_CALL = 'Let me look.\n<tool_call>\n{"name": ["get_year"], "arguments": {}}\n</tool_call><|im_end|>\n'
_ANSWER = "The answer is 42 + 2026 = 2068."
_first_turns: itertools.cycle | None = None
_second_turn: str | None = None


def _process_fn(prompt: str) -> ProcessResult:
    if "<tool_response>" not in prompt:
        return ProcessResult(text=next(_first_turns), finish_reason="stop")
    if "Checking the year." in prompt and prompt.count("<tool_response>") == 1:
        return ProcessResult(text=_second_turn, finish_reason="stop")
    return ProcessResult(text=_ANSWER, finish_reason="stop")


async def verifier_agent(**kwargs) -> dict:
    """What the Harbor agent function returns: the verifier passes every attempt that answered."""
    await mock_tools.run_agentic_tool_call(**kwargs)
    return {"reward": 1.0, "exit_status": "Submitted"}


def _config(*extra: str) -> RolloutEnvConfig:
    argv = [
        *MODULAR_ROLLOUT_BASE_ARGV,
        *extra_argv_for_variant("agentic_tool_call", custom_agent_function_path=f"{__name__}.verifier_agent"),
        # the bare flag is v1, the server the Harbor/OpenCode recipe runs
        "--use-session-server",
        "--sglang-tool-call-parser",
        "qwen25",
        "--data-source-path",
        "miles.rollout.feedback_sampling.data_source.FeedbackDataSource",
        "--feedback-adaptive-group",
        "--n-samples-per-prompt",
        str(G),
        "--custom-rm-path",
        f"{__name__}.harbor_reward",
        *extra,
    ]
    return RolloutEnvConfig(
        extra_argv=argv, data_rows=[{"input": [{"role": "user", "content": QUESTION}], "label": ""}]
    )


_MARKED = _config("--session-mark-format-failures")


def _run_one_group(env, first_turns: list[str], second_turn: str | None = None) -> tuple[list[Sample], object]:
    global _first_turns, _second_turn
    _first_turns, _second_turn = itertools.cycle(first_turns), second_turn
    env.mock_server.process_fn = _process_fn
    state = GenerateState(_compute_rollout_function_config(env.args, env.args.rollout_function_path))
    (group,) = env.data_source.get_samples(1)
    kept = run(generate_and_rm_adaptive_group(state, group, state.sampling_params.copy()))
    return kept, read_outcome(kept)


def _trained_text(sample: Sample, tokenizer) -> str:
    response = sample.tokens[len(sample.tokens) - sample.response_length :]
    return tokenizer.decode([token for token, keep in zip(response, sample.loss_mask, strict=True) if keep])


@pytest.mark.parametrize("rollout_env", [pytest.param(_MARKED, id="marked")], indirect=True)
def test_a_malformed_turn_mid_trajectory_is_the_only_turn_a_kept_failure_trains(rollout_env):
    kept, outcome = _run_one_group(rollout_env, [_GOOD_CALL, _OPENING_CALL], second_turn=_BAD_ARGS_CALL)

    assert outcome.status == GroupStatus.READY
    failures = [sample for sample in kept if sample.metadata.get(FORMAT_FAILURE_KEY)]
    assert failures and len(failures) < G
    tokenizer = mock_tools._TOKENIZER
    for sample in failures:
        assert sample.reward == -1.0 and sample.metadata["reward"] == 1.0
        assert sample.response.startswith("Checking the year.") and _ANSWER in sample.response
        assert sample.metadata[FORMAT_FAILURE_SPAN_KEY][0] > 0
        assert _trained_text(sample, tokenizer) == _BAD_ARGS_CALL
        assert sample.metadata[PRECOMPUTED_ADVANTAGE_KEY] < 0
    for sample in kept:
        if sample not in failures:
            assert sample.reward == 1.0 and FORMAT_FAILURE_SPAN_KEY not in sample.metadata
            assert set(sample.loss_mask) == {0, 1}


@pytest.mark.parametrize("rollout_env", [pytest.param(_MARKED, id="marked")], indirect=True)
@pytest.mark.parametrize(
    "call", [_DROPPED_CALL, _EMPTY_CALL, _UNREADABLE_CALL], ids=["bad-json", "no-body", "name-not-a-string"]
)
def test_a_pool_whose_calls_the_parser_dropped_trains_only_the_dropped_turn_at_the_penalty(rollout_env, call):
    kept, outcome = _run_one_group(rollout_env, [_OPENING_CALL], second_turn=call)

    assert outcome.status == GroupStatus.READY
    tokenizer = mock_tools._TOKENIZER
    for sample in kept:
        assert sample.response.startswith("Checking the year.")
        assert sample.metadata[FORMAT_FAILURE_KEY] is True
        assert sample.metadata[PRECOMPUTED_ADVANTAGE_KEY] == pytest.approx(-1 / math.sqrt(len(outcome.pool_rewards)))
        assert _trained_text(sample, tokenizer) == call


@pytest.mark.parametrize("rollout_env", [pytest.param(_config(), id="unmarked")], indirect=True)
def test_without_the_flag_the_same_attempts_are_classified_by_reward_alone(rollout_env):
    kept, outcome = _run_one_group(rollout_env, [_GOOD_CALL, _OPENING_CALL], second_turn=_BAD_ARGS_CALL)

    assert outcome.status == GroupStatus.MASTERED
    assert not any(FORMAT_FAILURE_KEY in sample.metadata for sample in kept)


@pytest.mark.parametrize("rollout_env", [pytest.param(_MARKED, id="marked")], indirect=True)
def test_evaluation_keeps_the_verifier_reward_of_a_malformed_attempt(rollout_env):
    global _first_turns, _second_turn
    _first_turns, _second_turn = itertools.cycle([_OPENING_CALL]), _BAD_ARGS_CALL
    rollout_env.mock_server.process_fn = _process_fn

    out = load_and_call_rollout(rollout_env.args, rollout_env.data_source, mode="eval")

    samples = out.data["toy"]["samples"]
    assert samples and all(sample.reward == 1.0 for sample in samples)
    assert not any(FORMAT_FAILURE_KEY in sample.metadata for sample in samples)
