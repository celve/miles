"""PromptRL prompt data for Miles from FlowGRPO's and GenEval's prompt files: one row per prompt, the refiner's request
as one user message, and the reward tag, original prompt and (GenEval) spec in `metadata`, which
`miles.rollout.rm_hub.promptrl` reads.

    python -m examples.experimental.promptrl.make_data geneval flow_grpo/dataset/geneval/train_metadata.jsonl geneval_train.jsonl
    python -m examples.experimental.promptrl.make_data geneval geneval/prompts/evaluation_metadata.jsonl geneval_eval.jsonl
    python -m examples.experimental.promptrl.make_data ocr flow_grpo/dataset/ocr/train.txt ocr_train.jsonl
    python -m examples.experimental.promptrl.make_data ocr flow_grpo/dataset/ocr/test.txt ocr_eval.jsonl

The sources (FlowGRPO at 879042c, GenEval at af4902f) and their sizes: GenEval train 50,000 records, official GenEval
553, OCR train 19,653 lines, OCR-1k 1,018 lines. Train with `--input-key messages --apply-chat-template`: the release
sends one user turn through Qwen2.5-VL's chat template, with its default system prompt. A run without the refiner reads
the original prompt with `--input-key prompt`.

The GenEval request is the release's trainer's (`unirl/train_geneval.py` 57-62). The release has no OCR trainer; the OCR
request is its OCR checkpoint's inference template, `ocr_clarity_v2` (`unified_inference.py`), the one the released
`promptrl_ocr` is evaluated with. A GenEval record's prompt is stripped and the rest of the record is the spec, as the
release's dataset builds it (`train_geneval.py` 160-184); an OCR line is stripped, as FlowGRPO reads it.
"""

import argparse
import json
from pathlib import Path

from miles.rollout.rm_hub.promptrl import GENEVAL_SPEC_KEY, ORIGINAL_PROMPT_KEY, REWARD_TAG_KEY, RewardTag

GENEVAL_REQUEST = (
    "Please provide an enhanced prompt for the following image generation prompt to "
    "make the image more realistic, detailed, with clear separation and precise alignment "
    "of all entities.\nOriginal prompt: {prompt}. "
    "Directly provide the improved prompt in <answer> </answer> tags."
)
OCR_REQUEST = (
    "Please enhance the following image generation prompt with specific focus on TEXT clarity and readability.\n"
    "Original prompt: {prompt}. Directly provide the improved prompt in <answer> </answer> tags."
)


def geneval_row(record: dict) -> dict:
    prompt = str(record["prompt"]).strip()
    spec = {key: value for key, value in record.items() if key != "prompt"} | {"prompt": prompt}
    return _row(RewardTag.GENEVAL, GENEVAL_REQUEST.format(prompt=prompt), prompt, {GENEVAL_SPEC_KEY: spec})


def ocr_row(line: str) -> dict:
    prompt = line.strip()
    return _row(RewardTag.OCR, OCR_REQUEST.format(prompt=prompt), prompt, {})


def _row(tag: RewardTag, request: str, prompt: str, extra: dict) -> dict:
    metadata = {REWARD_TAG_KEY: tag.value, ORIGINAL_PROMPT_KEY: prompt} | extra
    return {"prompt": prompt, "messages": [{"role": "user", "content": request}], "metadata": metadata}


def rows(task: RewardTag, text: str) -> list[dict]:
    lines = text.splitlines()
    if task == RewardTag.GENEVAL:
        return [geneval_row(json.loads(line)) for line in lines if line.strip()]
    return [ocr_row(line) for line in lines]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", type=RewardTag, choices=list(RewardTag))
    parser.add_argument("source", type=Path, help="A GenEval metadata .jsonl, or a FlowGRPO OCR .txt.")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    converted = rows(args.task, args.source.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in converted))
    print(f"{len(converted)} {args.task.value} prompts in {args.out}")


if __name__ == "__main__":
    main()
