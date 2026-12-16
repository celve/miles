"""The shared task envelope: the six fields that cross from a category pipeline to everything downstream.

``task_id``, ``category`` and ``group`` count and route; ``instruction`` goes to the learner; ``package_ref`` and
``lineage_ref`` pin the package directory and its provenance record by content digest (``<path>@sha256:<hex>``,
relative to the batch root). Nothing downstream opens the package except through its scripts, so a category can
change what is inside it without touching this file.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Envelope:
    task_id: str
    category: str
    group: str
    instruction: str
    package_ref: str
    lineage_ref: str


def write_batch_entry(root: Path, envelope_fields: dict, package_dir: Path, lineage: dict) -> Envelope:
    """Pin a finished package and its lineage under ``root`` and append the envelope to ``envelopes.jsonl``."""
    lineage_path = root / "lineage" / f"{envelope_fields['task_id']}.json"
    lineage_path.parent.mkdir(parents=True, exist_ok=True)
    lineage_path.write_text(json.dumps(lineage, indent=1, sort_keys=True))
    envelope = Envelope(
        **envelope_fields,
        package_ref=f"{package_dir.relative_to(root)}@{digest_tree(package_dir)}",
        lineage_ref=f"{lineage_path.relative_to(root)}@{digest_file(lineage_path)}",
    )
    with open(root / "envelopes.jsonl", "a") as f:
        f.write(json.dumps(asdict(envelope)) + "\n")
    return envelope


def read_batch(root: Path) -> list[Envelope]:
    lines = (root / "envelopes.jsonl").read_text().splitlines()
    return [Envelope(**json.loads(line)) for line in lines if line.strip()]


def resolve(root: Path, ref: str) -> Path:
    """The path a ref names, after checking its digest; raises if the content changed since it was pinned."""
    rel, _, digest = ref.partition("@")
    path = root / rel
    actual = digest_tree(path) if path.is_dir() else digest_file(path)
    if actual != digest:
        raise ValueError(f"{ref}: content is now {actual}")
    return path


def digest_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def digest_tree(path: Path) -> str:
    """One digest over every file's relative path and bytes, in path order; caches are skipped."""
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(f.relative_to(path).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return "sha256:" + h.hexdigest()
