"""Typed state readers: facts about a guest file with its identity (path, sha256), status and capture time.

``status`` is ``ok``; ``missing`` (no file) or ``unreadable`` (a file that is not a valid one of its kind): a
deliverable the learner failed to produce; or ``error``: the reader itself broke, so the attempt is invalid. Volatile fields sit under ``capture`` so
two resets can be compared on the rest. Each reader also archives the raw bytes it read under ``archive_dir``.
"""

import datetime
import hashlib
import json
import shlex
from pathlib import Path

GUEST_DIR = "/tmp/row2-readers"
_HERE = Path(__file__).parent
_GUEST_FILES = ("uno_guest.py", "workbook_guest.py")


def read_workbook(env, path: str, archive_dir: Path | None = None) -> dict:
    """Every sheet of a saved workbook (name, visibility, typed values, displayed text, formulas), read through
    LibreOffice UNO after a full recalculation."""
    facts, _ = _identify(env, path, "workbook/uno", archive_dir)
    if facts["status"] != "ok":
        return facts
    try:
        _install(env)
        out = json.loads(env.run(f"cd {GUEST_DIR} && python3 workbook_guest.py {shlex.quote(path)}", timeout=180))
        if "unreadable" in out:
            facts.update(status="unreadable", error=out["unreadable"][-2000:])
        else:
            facts["sheets"] = out["sheets"]
    except Exception as e:
        facts.update(status="error", error=str(e)[-2000:])
    return facts


def read_pdf(env, path: str, archive_dir: Path | None = None) -> dict:
    """A saved PDF's text, one list of lines per page, from poppler's ``pdftotext -layout``."""
    facts, data = _identify(env, path, "pdf/pdftotext", archive_dir)
    if facts["status"] != "ok":
        return facts
    if b"%PDF-" not in data[:1024]:
        return dict(facts, status="unreadable", error="no %PDF- header in the first 1024 bytes")
    try:
        out = "/tmp/row2-pdftotext.txt"
        cmd = f"rm -f {out}; pdftotext -layout {shlex.quote(path)} {out} 2>/dev/null; echo $?"
        code = env.run(cmd, timeout=120).strip()
        if code == "1":  # pdftotext's exit code for a file it cannot open or parse: the learner's file.
            return dict(facts, status="unreadable", error="pdftotext could not open or parse the file")
        if code != "0":
            raise RuntimeError(f"pdftotext exited {code}")
        pages = env.get(out).decode().split("\f")
        if pages and not pages[-1].strip():
            pages.pop()
        facts["pages"] = [[line.rstrip() for line in page.splitlines()] for page in pages]
    except Exception as e:
        facts.update(status="error", error=str(e)[-2000:])
    return facts


def stable(facts):
    """Facts without their ``capture`` fields, for comparing two captures."""
    if isinstance(facts, dict):
        return {k: stable(v) for k, v in facts.items() if k != "capture"}
    if isinstance(facts, list):
        return [stable(v) for v in facts]
    return facts


def _identify(env, path: str, reader: str, archive_dir: Path | None) -> tuple[dict, bytes | None]:
    facts = {"reader": reader, "path": path, "status": "ok", "capture": {"at": _now()}}
    try:
        data = env.get(path)
    except Exception as e:
        return dict(facts, status="error", error=str(e)[-2000:]), None
    if data is None:
        return dict(facts, status="missing"), None
    facts["sha256"] = hashlib.sha256(data).hexdigest()
    facts["capture"]["mtime"] = env.run(f"stat -c %Y {shlex.quote(path)}", check=False).strip()
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        (archive_dir / Path(path).name).write_bytes(data)
    return facts, data


def _install(env) -> None:
    env.run(f"mkdir -p {GUEST_DIR}")
    for name in _GUEST_FILES:
        env.put(f"{GUEST_DIR}/{name}", (_HERE / name).read_text())


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
