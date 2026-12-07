"""Score images PromptRL's release rendered (G-U-N/UniRL@53c28c9 `unified_inference.py`) with our pieces.

`geneval-layout` links the release's GenEval output, whose folders are `<gpu>_<index on that GPU>` (which GenEval's
`evaluate_images.py` skips, since it reads only all-digit folders), into GenEval's layout, one folder per prompt numbered
by the prompt's line in the metadata file:

    python -m examples.experimental.promptrl.eval_release geneval-layout outputs/geneval geneval/prompts/evaluation_metadata.jsonl \\
        geneval_official/images

`geneval-per-prompt` turns `evaluate_images.py`'s results into one row per prompt and the official summary (per-tag
accuracy, and their mean as the overall score, as `summary_scores.py` computes it):

    python -m examples.experimental.promptrl.eval_release geneval-per-prompt geneval_official/results.jsonl \\
        geneval/prompts/evaluation_metadata.jsonl geneval_official/per_prompt.jsonl

`ocr` scores the release's t2i output (`<index>.png` with `<index>_caption.txt`, the original prompt) with
`miles.rollout.rm_hub.image.ocr.OCRScorer`, one row per image and the mean. `--jpeg` re-encodes each image as JPEG first,
as the release's own `eval.py` sends them to its OCR service:

    python -m examples.experimental.promptrl.eval_release ocr outputs/ocr ocr_per_prompt.jsonl --workers 32
"""

import argparse
import io
import json
import multiprocessing
import re
import shutil
from pathlib import Path

import torch
from PIL import Image

from miles.rollout.rm_hub.image.ocr import OCRScorer

_IMAGE = re.compile(r"^(\d+)\.png$")


def geneval_layout(release_out: Path, metadata_file: Path, out: Path, *, images_per_prompt: int) -> None:
    records = [json.loads(line) for line in metadata_file.read_text().splitlines() if line.strip()]
    index_of = {json.dumps(record, sort_keys=True): i for i, record in enumerate(records)}
    assert len(index_of) == len(records), f"{metadata_file} repeats a record, so a folder cannot name its prompt"
    seen = {}
    for folder in sorted(p for p in release_out.iterdir() if (p / "metadata.jsonl").is_file()):
        index = index_of[json.dumps(json.loads((folder / "metadata.jsonl").read_text()), sort_keys=True)]
        assert index not in seen, f"{folder} and {seen.get(index)} hold the same prompt"
        seen[index] = folder
        samples = sorted((folder / "samples").glob("*.png"))
        assert len(samples) == images_per_prompt, f"{folder} holds {len(samples)} images, not {images_per_prompt}"
        target = out / f"{index:05}"
        (target / "samples").mkdir(parents=True, exist_ok=True)
        shutil.copy(folder / "metadata.jsonl", target / "metadata.jsonl")
        if (folder / "thinking_prompts.txt").is_file():
            shutil.copy(folder / "thinking_prompts.txt", target / "thinking_prompts.txt")
        for sample in samples:
            link = target / "samples" / sample.name
            if not link.exists():
                link.symlink_to(sample.resolve())
    missing = sorted(set(range(len(records))) - set(seen))
    assert not missing, f"no images for prompts {missing}"
    print(f"{len(seen)} prompts x {images_per_prompt} images in {out}")


def geneval_per_prompt(results_file: Path, metadata_file: Path, out: Path) -> dict:
    records = [json.loads(line) for line in metadata_file.read_text().splitlines() if line.strip()]
    rows = [json.loads(line) for line in results_file.read_text().splitlines() if line.strip()]
    by_prompt: dict[int, list[bool]] = {}
    for row in rows:
        by_prompt.setdefault(int(Path(row["filename"]).parent.parent.name), []).append(bool(row["correct"]))
    per_prompt = [
        {"index": i, "tag": records[i]["tag"], "prompt": records[i]["prompt"], "correct": by_prompt[i]}
        for i in sorted(by_prompt)
    ]
    out.write_text("".join(json.dumps(row) + "\n" for row in per_prompt))
    by_tag: dict[str, list[bool]] = {}
    for row in rows:
        by_tag.setdefault(json.loads(row["metadata"])["tag"], []).append(bool(row["correct"]))
    summary = {tag: sum(values) / len(values) for tag, values in sorted(by_tag.items())}
    summary["overall"] = sum(summary.values()) / len(by_tag)
    summary["images"] = len(rows)
    print(json.dumps(summary, indent=2))
    return summary


def _ocr_images(images_dir: Path) -> list[tuple[int, Path, str]]:
    found = []
    for path in images_dir.iterdir():
        if (match := _IMAGE.match(path.name)) and (caption := path.with_name(f"{match[1]}_caption.txt")).is_file():
            found.append((int(match[1]), path, caption.read_text(encoding="utf-8").strip()))
    return sorted(found)


_scorer: OCRScorer | None = None


def _score_ocr(item: tuple[int, str, str, bool]) -> tuple[int, float | None]:
    global _scorer
    index, path, prompt, jpeg = item
    if _scorer is None:
        _scorer = OCRScorer(device=torch.device("cpu"))
    data = Path(path).read_bytes()
    if jpeg:
        buffer = io.BytesIO()
        Image.open(io.BytesIO(data)).convert("RGB").save(buffer, format="JPEG")
        data = buffer.getvalue()
    (reward,) = _scorer.score_batch([data], [prompt])
    return index, reward


def ocr(images_dir: Path, out: Path, *, workers: int, jpeg: bool) -> float:
    images = _ocr_images(images_dir)
    items = [(index, str(path), prompt, jpeg) for index, path, prompt in images]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        rewards = dict(pool.imap_unordered(_score_ocr, items, chunksize=4))
    rows = []
    for index, path, prompt in images:
        thinking = path.with_name(f"{index:05d}_thinking.txt")
        refined = thinking.read_text(encoding="utf-8") if thinking.is_file() else None
        rows.append({"index": index, "prompt": prompt, "refined_prompt": refined, "reward": rewards[index]})
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    scored = [row["reward"] for row in rows if row["reward"] is not None]
    mean = sum(scored) / len(scored)
    print(json.dumps({"images": len(rows), "scored": len(scored), "mean": mean, "jpeg": jpeg}))
    return mean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    layout = commands.add_parser("geneval-layout")
    layout.add_argument("release_out", type=Path)
    layout.add_argument("metadata", type=Path)
    layout.add_argument("out", type=Path)
    layout.add_argument("--images-per-prompt", type=int, default=4)
    per_prompt = commands.add_parser("geneval-per-prompt")
    per_prompt.add_argument("results", type=Path)
    per_prompt.add_argument("metadata", type=Path)
    per_prompt.add_argument("out", type=Path)
    ocr_parser = commands.add_parser("ocr")
    ocr_parser.add_argument("images", type=Path)
    ocr_parser.add_argument("out", type=Path)
    ocr_parser.add_argument("--workers", type=int, default=8)
    ocr_parser.add_argument("--jpeg", action="store_true")
    args = parser.parse_args()
    if args.command == "geneval-layout":
        geneval_layout(args.release_out, args.metadata, args.out, images_per_prompt=args.images_per_prompt)
    elif args.command == "geneval-per-prompt":
        geneval_per_prompt(args.results, args.metadata, args.out)
    else:
        ocr(args.images, args.out, workers=args.workers, jpeg=args.jpeg)


if __name__ == "__main__":
    main()
