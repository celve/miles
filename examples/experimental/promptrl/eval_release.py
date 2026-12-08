"""Score images PromptRL's release rendered (G-U-N/UniRL@53c28c9 `unified_inference.py`) with our pieces.

Each refuses an incomplete set rather than average a subset: the release's script logs a failed batch and carries on, and
writes into an existing output folder. So each also refuses an image older than the folder's `config.json`, which the
release rewrites when it starts: an image left there by an earlier run.

`geneval-layout` links the release's GenEval output, whose folders are `<gpu>_<index on that GPU>` (which GenEval's
`evaluate_images.py` skips, since it reads only all-digit folders), into a new folder in GenEval's layout, one folder per
prompt numbered by the prompt's line in the metadata file, each with all its images:

    python -m examples.experimental.promptrl.eval_release geneval-layout outputs/geneval geneval/prompts/evaluation_metadata.jsonl \\
        geneval_official/images

`geneval-per-prompt` turns `evaluate_images.py`'s results, which must hold every prompt's images once each, into one row
per prompt and the official summary (per-tag accuracy, and their mean as the overall score, as `summary_scores.py`
computes it):

    python -m examples.experimental.promptrl.eval_release geneval-per-prompt geneval_official/results.jsonl \\
        geneval/prompts/evaluation_metadata.jsonl geneval_official/per_prompt.jsonl

`ocr` scores the release's t2i output (`<index>.png` with `<index>_caption.txt`, the original prompt) with
`miles.rollout.rm_hub.image.ocr.OCRScorer`, one row per prompt of the prompt file it was rendered from, and the mean.
`--jpeg` re-encodes each image as JPEG first, as the release's own `eval.py` sends them to its OCR service:

    python -m examples.experimental.promptrl.eval_release ocr outputs/ocr UniRL/prompts/ocr_test.txt ocr_per_prompt.jsonl \\
        --workers 32 --jpeg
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


def _require_this_run(release_out: Path, files: list[Path]) -> None:
    config = release_out / "config.json"
    assert config.is_file(), f"{release_out} has no config.json, so its run cannot be told apart from an earlier one"
    started = config.stat().st_mtime
    stale = [str(f) for f in files if f.stat().st_mtime < started]
    assert not stale, f"{len(stale)} files predate {config}, left by an earlier run: {stale[:5]}"


def geneval_layout(release_out: Path, metadata_file: Path, out: Path, *, images_per_prompt: int) -> None:
    records = [json.loads(line) for line in metadata_file.read_text().splitlines() if line.strip()]
    index_of = {json.dumps(record, sort_keys=True): i for i, record in enumerate(records)}
    assert len(index_of) == len(records), f"{metadata_file} repeats a record, so a folder cannot name its prompt"
    assert not out.exists() or not any(out.iterdir()), f"{out} is not empty: lay each render set out in a new folder"
    seen = {}
    for folder in sorted(p for p in release_out.iterdir() if (p / "metadata.jsonl").is_file()):
        index = index_of[json.dumps(json.loads((folder / "metadata.jsonl").read_text()), sort_keys=True)]
        assert index not in seen, f"{folder} and {seen.get(index)} hold the same prompt"
        seen[index] = folder
        samples = sorted((folder / "samples").glob("*.png"))
        assert len(samples) == images_per_prompt, f"{folder} holds {len(samples)} images, not {images_per_prompt}"
        _require_this_run(release_out, [folder / "metadata.jsonl", *samples])
        target = out / f"{index:05}"
        (target / "samples").mkdir(parents=True)
        shutil.copy(folder / "metadata.jsonl", target / "metadata.jsonl")
        if (folder / "thinking_prompts.txt").is_file():
            shutil.copy(folder / "thinking_prompts.txt", target / "thinking_prompts.txt")
        for sample in samples:
            (target / "samples" / sample.name).symlink_to(sample.resolve())
    missing = sorted(set(range(len(records))) - set(seen))
    assert not missing, f"no images for prompts {missing}"
    print(f"{len(seen)} prompts x {images_per_prompt} images in {out}")


def geneval_per_prompt(results_file: Path, metadata_file: Path, out: Path, *, images_per_prompt: int) -> dict:
    records = [json.loads(line) for line in metadata_file.read_text().splitlines() if line.strip()]
    rows = [json.loads(line) for line in results_file.read_text().splitlines() if line.strip()]
    by_prompt: dict[int, list[bool]] = {}
    files: dict[int, set[str]] = {}
    for row in rows:
        index = int(Path(row["filename"]).parent.parent.name)
        assert index < len(records), f"{row['filename']} names prompt {index}, past {metadata_file}'s {len(records)}"
        assert json.loads(row["metadata"]) == records[index], f"{row['filename']} was scored against another prompt"
        by_prompt.setdefault(index, []).append(bool(row["correct"]))
        files.setdefault(index, set()).add(row["filename"])
    counts = {i: (len(by_prompt.get(i, [])), len(files.get(i, ()))) for i in range(len(records))}
    incomplete = [i for i, count in counts.items() if count != (images_per_prompt, images_per_prompt)]
    assert not incomplete, f"prompts without {images_per_prompt} distinct results each: {incomplete[:20]}"
    out.parent.mkdir(parents=True, exist_ok=True)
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


def _ocr_images(images_dir: Path, prompt_file: Path) -> list[tuple[int, Path, str]]:
    """Every prompt's image, numbered by its line among the file's non-blank lines as the release numbers them."""
    prompts = [line.strip() for line in prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    indices = sorted(int(match[1]) for path in images_dir.iterdir() if (match := _IMAGE.match(path.name)))
    expected = set(range(len(prompts)))
    assert indices == sorted(expected), (
        f"{images_dir} is not {prompt_file}'s {len(prompts)} images: missing {sorted(expected - set(indices))[:20]}, "
        f"extra {sorted(set(indices) - expected)[:20]}"
    )
    found = []
    for index, prompt in enumerate(prompts):
        caption = images_dir / f"{index:05d}_caption.txt"
        assert (
            caption.is_file() and caption.read_text(encoding="utf-8").strip() == prompt
        ), f"{caption} is not prompt {index} of {prompt_file}"
        found.append((index, images_dir / f"{index:05d}.png", prompt))
    _require_this_run(images_dir, [p for _, png, _ in found for p in (png, png.with_name(f"{png.stem}_caption.txt"))])
    return found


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


def ocr(images_dir: Path, prompt_file: Path, out: Path, *, workers: int, jpeg: bool) -> float:
    images = _ocr_images(images_dir, prompt_file)
    items = [(index, str(path), prompt, jpeg) for index, path, prompt in images]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        rewards = dict(pool.imap_unordered(_score_ocr, items, chunksize=4))
        # Leaving the block terminates the workers, and PaddleOCR's SIGTERM handler can deadlock a worker forever.
        pool.close()
        pool.join()
    rows = []
    for index, path, prompt in images:
        thinking = path.with_name(f"{index:05d}_thinking.txt")
        refined = thinking.read_text(encoding="utf-8") if thinking.is_file() else None
        rows.append({"index": index, "prompt": prompt, "refined_prompt": refined, "reward": rewards[index]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    unscored = [row["index"] for row in rows if row["reward"] is None]
    assert not unscored, f"OCRScorer could not score prompts {unscored[:20]}; see {out}"
    mean = sum(row["reward"] for row in rows) / len(rows)
    print(json.dumps({"images": len(rows), "mean": mean, "jpeg": jpeg}))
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
    per_prompt.add_argument("--images-per-prompt", type=int, default=4)
    ocr_parser = commands.add_parser("ocr")
    ocr_parser.add_argument("images", type=Path)
    ocr_parser.add_argument("prompts", type=Path)
    ocr_parser.add_argument("out", type=Path)
    ocr_parser.add_argument("--workers", type=int, default=8)
    ocr_parser.add_argument("--jpeg", action="store_true")
    args = parser.parse_args()
    if args.command == "geneval-layout":
        geneval_layout(args.release_out, args.metadata, args.out, images_per_prompt=args.images_per_prompt)
    elif args.command == "geneval-per-prompt":
        geneval_per_prompt(args.results, args.metadata, args.out, images_per_prompt=args.images_per_prompt)
    else:
        ocr(args.images, args.prompts, args.out, workers=args.workers, jpeg=args.jpeg)


if __name__ == "__main__":
    main()
