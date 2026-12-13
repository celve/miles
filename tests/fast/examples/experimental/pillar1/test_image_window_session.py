"""A Pillar 1 episode through the real Session v2 server: the screenshot window decides how many samples it trains."""

import io

import httpx
import pytest
from examples.experimental.browser_page.episode import _chat
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.pillar1 import agent
from PIL import Image
from tests.fast.examples.experimental.pillar1.test_agent import RECORD, FakeScreen, FakeVerifier
from tests.fast.rollout.session.test_token_space_images import TokenSpaceEngine, _make_core

from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, decode_samples_and_merge_input_sample
from miles.utils.types import Sample

TURNS = 15


class ColorScreen(FakeScreen):
    """A screen whose every observation is a distinct small PNG, as the token-space processor needs real images."""

    async def observe(self, action):
        self.observed.append(action)
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (len(self.observed) * 15 % 256, 40, 90)).save(buffer, format="PNG")
        return buffer.getvalue()


async def _episode_samples(tokenizer, processor_core, tmp_path, **window) -> tuple[list[Sample], list[int]]:
    engine = TokenSpaceEngine(processor_core, tokenizer, reply="Action: wait(1)")
    core, registry = _make_core("v2", tokenizer, engine, tmp_path)
    session_id = registry.create_session()

    async def serve(request: httpx.Request) -> httpx.Response:
        response = await core.chat_completions(session_id, method="POST", query="", headers={}, body=request.content)
        return httpx.Response(response.status_code, content=response.body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve), base_url="http://session") as policy:

        async def chat(messages, first):
            return await _chat(policy, messages, {}, first=first)

        result = await agent.run_episode(
            ColorScreen(max_turns=TURNS),
            RECORD,
            FakeVerifier(Verdict(score=1.0, success=True)),
            chat,
            coordinates="pixel",
            **window,
        )
    assert result["exit_status"] == "max_turns" and result["pillar1"]["turns"] == TURNS
    reply = await core.collect_samples(session_id, max_seq_len=None)
    assert reply.status_code == 200, reply.body
    samples = decode_samples_and_merge_input_sample(reply.body, Sample(), fields=COMPUTED_FIELDS_V2).samples
    return samples, engine.output_ids


async def test_the_default_window_trains_a_chunk_of_turns_as_one_sample(tokenizer, processor_core, tmp_path):
    samples, reply_ids = await _episode_samples(tokenizer, processor_core, tmp_path)
    # Turns 1-10 extend one another; turn 11 drops screenshots 1-5 and opens the next chunk.
    first, second = sorted(samples, key=lambda s: s.metadata["leaf"]["node_id"])
    assert len(first.metadata["leaf"]["path_node_ids"]) == 10 and len(second.metadata["leaf"]["path_node_ids"]) == 5
    assert len(first.multimodal_inputs["images"]) == len(second.multimodal_inputs["images"]) == 10
    assert first.loss_mask.count(1) == 10 * len(reply_ids)
    assert second.loss_mask.count(1) == 5 * len(reply_ids)
    # The ten replies the second chunk carries over sit in its prompt, outside the trained response.
    prompt = second.tokens[: len(second.tokens) - second.response_length]
    carried = sum(prompt[i : i + len(reply_ids)] == reply_ids for i in range(len(prompt)))
    assert carried == 10


async def test_the_per_turn_window_trains_every_turn_after_the_second_alone(tokenizer, processor_core, tmp_path):
    samples, reply_ids = await _episode_samples(
        tokenizer, processor_core, tmp_path, images=agent.ImageWindow(high=2, low=1)
    )
    assert len(samples) == TURNS - 1
    assert sum(s.loss_mask.count(1) for s in samples) == TURNS * len(reply_ids)


@pytest.mark.parametrize(("high", "low"), [(10, 5), (8, 4), (2, 1)])
def test_requests_between_drops_extend_one_another(high, low):
    window = agent.ImageWindow(high=high, low=low)
    kept = [n - window.dropped(n) for n in range(1, 41)]
    assert max(kept) == high and min(kept[high:]) == low + 1
    for n in range(1, 40):
        assert window.dropped(n + 1) in (window.dropped(n), window.dropped(n) + high - low)
