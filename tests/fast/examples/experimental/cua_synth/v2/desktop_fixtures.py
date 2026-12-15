"""LIN-3989's recorded desktop traces (r4, ``desktop_parity record`` at 580a33cfb) as test fixtures, and LIN-3997's
rehearsal trace setting Impress's AutoRecovery interval through Tools › Options (``impress-autorecovery-interval``,
explorer try at 9bb5ac80f, its frames left out).

Each config string over ``LIMIT`` characters (LibreOffice's recent-document thumbnails) is replaced by its digest, which
keeps every equality the diff and the verifier read; everything else is the trace as recorded.

    python -m tests.fast.examples.experimental.cua_synth.v2.desktop_fixtures <r4 traces dir> [<rehearsal trace dir>]
"""

import hashlib
import shutil
import sys
from pathlib import Path

from examples.experimental.cua_synth.v2.bundle import Bundle, Trace, TraceWriter

FIXTURES = Path(__file__).with_name("fixtures") / "desktop"
TRACES = (
    "chrome-home-button",
    "gedit-append-save",
    "gedit-append-unsaved",
    "gedit-grid-pref",
    "impress-title-pptx",
    "vlc-one-instance",
    "writer-append-docx",
    "writer-new-docx",
    "writer-unsaved",
)
LIMIT = 2048


def prune(value):
    if isinstance(value, dict):
        return {k: prune(v) for k, v in value.items()}
    if isinstance(value, list):
        return [prune(v) for v in value]
    if isinstance(value, str) and len(value) > LIMIT:
        return "<pruned sha256:" + hashlib.sha256(value.encode()).hexdigest() + ">"
    return value


def pruned(bundle: Bundle) -> Bundle:
    return Bundle(**{**bundle.__dict__, "sources": {**bundle.sources, "config": prune(bundle.sources["config"])}})


def copy(source: Path, name: str) -> None:
    trace, dest = Trace.load(source), FIXTURES / name
    shutil.rmtree(dest, ignore_errors=True)
    writer = TraceWriter(dest, family=trace.family, record=trace.record, template=trace.template)
    for bundle in (trace.start, *trace.steps, trace.end):
        writer.add(pruned(bundle))


def main(source: Path, rehearsal: Path | None = None) -> None:
    for name in TRACES:
        copy(source / name, name)
    if rehearsal is not None:
        copy(rehearsal, "impress-autorecovery-interval")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
