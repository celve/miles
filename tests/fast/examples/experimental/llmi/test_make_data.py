import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from examples.experimental.llmi import make_data


def _parquet(path, prompts: list[str]) -> None:
    rows = [
        {
            "data_source": "interleaved",
            "prompt": prompt,
            "ability": "interleaved",
            "reward_model": {"ground_truth": "", "style": "llmjudge"},
            "extra_info": {"image_num": 1, "index": i, "question": prompt, "split": "train", "tools": ["code"]},
        }
        for i, prompt in enumerate(prompts)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_rows_become_llmi_s_system_and_user_messages(tmp_path):
    _parquet(tmp_path / "train.parquet", ["Plot a sine wave."])

    assert make_data.convert(tmp_path / "train.parquet", tmp_path / "train.jsonl") == 1

    (row,) = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert row["prompt"] == [
        {"role": "system", "content": make_data.SYSTEM_PROMPT_PATH.read_text()},
        {"role": "user", "content": "Plot a sine wave."},
    ]
    assert row["metadata"] == {
        "data_source": "interleaved",
        "extra_info": {
            "image_num": 1,
            "index": 0,
            "question": "Plot a sine wave.",
            "split": "train",
            "tools": ["code"],
        },
    }
    assert "tools" not in row


class _CountingTokenizer:
    """Renders messages as their contents joined and counts one token per character."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return "".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


def test_a_prompt_over_8k_tokens_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(
        make_data,
        "apply_chat_template",
        lambda messages, tokenizer, add_generation_prompt: tokenizer.apply_chat_template(messages),
    )
    _parquet(tmp_path / "train.parquet", ["short", "x" * 9000])

    with pytest.raises(ValueError, match="row 1: .* over LLM-I's 8192"):
        make_data.convert(tmp_path / "train.parquet", tmp_path / "train.jsonl", tokenizer=_CountingTokenizer())
