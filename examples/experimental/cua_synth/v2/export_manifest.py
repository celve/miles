"""The S6 export manifest: the file beside an emitted v2 JSONL that admits its records to training.

Pillar 1 trains on a ``cua_synth`` record only when the manifest beside its file (``<name>.manifest.json`` for
``<name>.jsonl`` or ``<name>.jsonl.gz``) binds the record's id to its ``digest``, ``split`` and ``label``. The digest
covers every field, the verifier and the pinned template included, so a changed verifier or image no longer matches.
S4 runs a record without one (``pillar1.records.materialize`` never reads it).

    {"schema_version": 1, "records": [{"id": "cua_synth:...", "digest": "sha256:...", "split": "train",
                                       "label": "trainable"}, ...]}
"""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1
# design §4: only trainable rows are emitted to train; reserve rows wait in a file the sampler does not draw
Label = Literal["trainable", "reserve", "easy"]
TRAINABLE: Label = "trainable"


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    split: Literal["train", "held_out"]
    label: Label


class ExportManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    records: list[Entry]

    def by_id(self) -> dict[str, Entry]:
        entries: dict[str, Entry] = {}
        for entry in self.records:
            if entries.setdefault(entry.id, entry) is not entry:
                raise ValueError(f"the manifest binds {entry.id} twice")
        return entries


def record_digest(record: RuntimeTaskRecord) -> str:
    canonical = json.dumps(record.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def manifest_path(jsonl: Path) -> Path:
    jsonl = Path(jsonl)
    return jsonl.with_name(jsonl.name.removesuffix(".gz").removesuffix(".jsonl") + ".manifest.json")


def read_manifest(jsonl: Path) -> ExportManifest:
    """The manifest beside ``jsonl``; a missing or malformed one raises ``ValueError``."""
    path = manifest_path(jsonl)
    try:
        return ExportManifest.model_validate_json(path.read_text())
    except FileNotFoundError as e:
        raise ValueError(f"{jsonl} has no S6 export manifest at {path}") from e
    except ValueError as e:
        raise ValueError(f"{path} is not an S6 export manifest: {e}") from e


def write_manifest(jsonl: Path, labelled: Iterable[tuple[RuntimeTaskRecord, Label]]) -> Path:
    """Bind each ``(record, label)`` of the file ``jsonl`` in the manifest beside it."""
    entries = [Entry(id=r.id, digest=record_digest(r), split=r.split, label=label) for r, label in labelled]
    path = manifest_path(jsonl)
    path.write_text(ExportManifest(records=entries).model_dump_json(indent=1) + "\n")
    return path
