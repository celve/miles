"""The tokens the session server builds for a REEL shot are the ones REEL's SFT checkpoint was trained on.

REEL's reference is the checkpoint's own chat template (Qwen3.5-9B's, which redflash6/sft ships unchanged) rendering
REEL's system prompt with the key-sorted tools; the session side is Miles' Qwen3.5 TITO tokenizer rendering what the
agent sends."""

import json
import sys
from pathlib import Path

import pytest
from examples.experimental.reel.paths import ROOT_ENV_VAR, reel_root
from transformers import AutoTokenizer

if reel_root() is None:
    pytest.skip(f"needs REEL's checkout: set {ROOT_ENV_VAR}", allow_module_level=True)

import tools
from examples.experimental.reel import reel_bridge
from examples.experimental.reel.reel_bridge import SYSTEM_CONTENT, SYSTEM_PROMPT, TOOL_SCHEMAS

import miles
from miles.utils.chat_template_utils.tito_tokenizer import (
    TITOTokenizerType,
    get_tito_tokenizer,
    resolve_fixed_chat_template,
)
from miles.utils.processing_utils import load_tokenizer

MODEL = "Qwen/Qwen3.5-9B"
TEMPLATE_ARGS = {"enable_thinking": False}
REQUEST = "A red fox runs through deep snow at dawn. No spoken dialogue."
CALL = (
    "<tool_call>\n<function=view_material_registry>\n<parameter=snapshot_id>\nnull\n</parameter>\n"
    "<parameter=cursor>\nnull\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>"
)


@pytest.fixture(scope="module")
def official():
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def tito():
    template, _ = resolve_fixed_chat_template(TITOTokenizerType.QWEN35)
    tokenizer = load_tokenizer(MODEL, chat_template_path=template, trust_remote_code=True)
    return get_tito_tokenizer(tokenizer, tokenizer_type=TITOTokenizerType.QWEN35, chat_template_kwargs=TEMPLATE_ARGS)


def _first_turn(tito) -> list[int]:
    messages = [{"role": "system", "content": SYSTEM_CONTENT}, {"role": "user", "content": REQUEST}]
    return tito.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)


def test_the_first_turn_is_reels_trained_prompt_token_for_token(tito, official):
    reel = official.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": REQUEST}],
        tools=TOOL_SCHEMAS,
        add_generation_prompt=True,
        tokenize=False,
        **TEMPLATE_ARGS,
    )

    assert _first_turn(tito) == official.encode(reel, add_special_tokens=False)
    # REEL's export and RL loop key-sort every schema; SGLang's Tool model would put "type" first.
    assert '<tools>\n{"function": {"description": "Read the authoritative' in reel


def test_a_tool_result_and_host_event_extend_the_tokens_as_reels_loop_does_after_the_turn_break(tito, official):
    """REEL's own loop renders observations with ``render_qwen35_environment_fragment``. It drops the template's
    newline after the sampled ``<|im_end|>``, which the session keeps, as the SFT conversations have it."""
    old = [
        {"role": "system", "content": SYSTEM_CONTENT},
        {"role": "user", "content": REQUEST},
        {"role": "assistant", "content": CALL},
    ]
    envelope = json.dumps({"trusted_tool_observation": {"name": "inspect_candidate", "result": {"ok": True}}})
    event = json.dumps({"trusted_runtime_observation": {"name": "attach_generation_evidence", "result": {}}})
    new = [
        *old,
        {
            "role": "tool",
            "content": [{"type": "text", "text": envelope}, {"type": "image_url", "image_url": {"url": "/m/a.png"}}],
        },
        {"role": "user", "content": [{"type": "text", "text": event}]},
    ]
    generated = _first_turn(tito) + official.encode(CALL + "<|im_end|>", add_special_tokens=False)

    merged = tito.merge_tokens(old_messages=old, new_messages=new, pretokenized_token_ids=generated)

    reel = reel_bridge.render_environment_fragment(
        [
            {"role": "tool", "content": [{"type": "text", "text": envelope}, {"type": "image"}]},
            {"role": "user", "content": [{"type": "text", "text": event}]},
        ]
    )
    assert reel.startswith("<|im_end|>\n")
    expected = official.encode(reel.removeprefix("<|im_end|>"), add_special_tokens=False)
    assert merged[len(generated) :] == expected


def test_reels_parser_reads_the_checkpoints_call_and_refuses_prose():
    assert reel_bridge.parse_tool_call(CALL) == (
        "view_material_registry",
        {"snapshot_id": None, "cursor": None, "limit": 50},
    )
    with pytest.raises(reel_bridge.ToolCallFormatError, match="must be empty"):
        reel_bridge.parse_tool_call("Let me look first.\n" + CALL)
    with pytest.raises(reel_bridge.ToolCallFormatError, match="'limit' is a required property"):
        reel_bridge.parse_tool_call(CALL.replace("<parameter=limit>\n50\n</parameter>\n", ""))


def test_the_bridge_pins_reels_prompt_and_schemas():
    assert reel_bridge.sha256_text(SYSTEM_PROMPT) == reel_bridge.SYSTEM_PROMPT_SHA256
    assert len(TOOL_SCHEMAS) == 9 and SYSTEM_CONTENT.endswith(SYSTEM_PROMPT.strip())


def test_reels_modules_never_shadow_miles_own():
    reel_paths = [path for path in sys.path if path.startswith(str(reel_bridge.REEL_ROOT))]

    assert reel_paths == [str(reel_bridge.REEL_ROOT / "tools")]
    assert Path(tools.__path__[0]) == Path(miles.__file__).parents[1] / "tools"
