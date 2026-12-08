"""Turn LLM-I's parquet files (https://huggingface.co/datasets/ByteDance-BandAI/LLM-I, ``train/train.parquet`` and
``train/test.parquet``) into Miles prompt data for `reward.py`.

LLM-I's veRL dataset replaces each text-only row's system prompt with ``system_prompts/training/llmi.txt``: the policy
sees that system message and the row's ``prompt`` as the user message. Miles has no system-prompt replacement, so each
row's ``prompt`` is written here as those two messages, for ``--input-key prompt --apply-chat-template``. The row's
``data_source`` and ``extra_info`` go to ``metadata``, nested, so ``extra_info["tools"]`` never reads as chat tools.
With a tokenizer, every rendered prompt is checked against LLM-I's 8,192-token limit, which its recipe enforces with
``truncation="error"``.

  python -m examples.experimental.llmi.make_data train.parquet /root/datasets/llmi/train.jsonl \\
      --tokenizer /root/models/Qwen3-4B-Instruct-2507
"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from miles.utils.chat_template_utils import apply_chat_template
from miles.utils.processing_utils import load_tokenizer

SYSTEM_PROMPT_PATH = Path(__file__).parent / "system_prompts" / "llmi.txt"
MAX_PROMPT_TOKENS = 8192


def to_row(record: dict, system_prompt: str) -> dict:
    return {
        "prompt": [{"role": "system", "content": system_prompt}, {"role": "user", "content": record["prompt"]}],
        "metadata": {"data_source": record["data_source"], "extra_info": record["extra_info"]},
    }


def convert(source: Path, out: Path, *, tokenizer=None) -> int:
    system_prompt = SYSTEM_PROMPT_PATH.read_text()
    rows = [to_row(record, system_prompt) for record in pq.read_table(source).to_pylist()]
    if tokenizer is not None:
        for i, row in enumerate(rows):
            # veRL renders the chat template to text, then tokenizes it without special tokens.
            text = apply_chat_template(row["prompt"], tokenizer=tokenizer, add_generation_prompt=True)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(ids) > MAX_PROMPT_TOKENS:
                raise ValueError(f"{source} row {i}: {len(ids)} prompt tokens, over LLM-I's {MAX_PROMPT_TOKENS}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="An LLM-I parquet file.")
    parser.add_argument("out", type=Path, help="The JSONL to write.")
    parser.add_argument("--tokenizer", help="The policy's HF checkpoint, to check prompt lengths.")
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.tokenizer, trust_remote_code=True) if args.tokenizer else None
    print(f"{convert(args.source, args.out, tokenizer=tokenizer)} prompts in {args.out}")


if __name__ == "__main__":
    main()
