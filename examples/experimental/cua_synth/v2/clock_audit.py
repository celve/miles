"""Every place MobileGym's app and OS code reads the clock or writes what it read, and the audit that judges them.

``inventory/mobilegym_clock_audit.json`` judges each clock read ``clock_sites`` finds, and each sink
``clock_sinks.mjs`` finds (a line writing a clock-derived value into a field, key or slot, written to
``inventory/mobilegym_clock_sinks.json``), all at ``MOBILEGYM_COMMIT``. A sink is ``stamp`` (with each row path and
field it lands in and how), ``user_set``, ``derived`` or ``other``, as the file's ``verdicts`` define them, unless its
whole file is listed quiet with a reason. ``spec.CLOCK_STAMPS`` is read from the stamps, so a sink dropped from the
audit leaves its line unjudged and fails the test.

    python -m examples.experimental.cua_synth.v2.clock_audit --mobilegym-src <dir>   # what the audit lacks or names wrongly
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

INVENTORY_DIR = Path(__file__).parent / "inventory"
AUDIT = INVENTORY_DIR / "mobilegym_clock_audit.json"
# written by clock_sinks.mjs from the MobileGym source at MOBILEGYM_COMMIT
SINKS = INVENTORY_DIR / "mobilegym_clock_sinks.json"
# every destination the audit declares, so removing or relabelling one is an edit here too (LIN-3983 Manager's ruling)
DESTINATIONS = INVENTORY_DIR / "mobilegym_clock_destinations.json"
ROOTS = ("apps", "os", "system")
CLOCK_FUNCTIONS = (
    "now",
    "realNow",
    "getDate",
    "formatTime",
    "formatDate",
    "formatDateCN",
    "getDayOfWeek",
    "getDayOfWeekCN",
    "getISOString",
    "getToday",
    "getBootTime",
)
_SKIP = re.compile(r"(\.test\.|\.spec\.|/tests?/|/__tests__/)")
_NAMED_IMPORT = re.compile(r"import\s*\{([^}]*)\}\s*from\s*['\"][^'\"]*\bTimeService['\"]")
_HOOK = re.compile(r"const\s*\{([^}]*)\}\s*=\s*useSystemTime\(")


@dataclass(frozen=True)
class Site:
    file: str
    line: int
    text: str

    @property
    def ref(self) -> str:
        return f"{self.file}:{self.line}"


def _local_names(text: str) -> set[str]:
    """Names this file binds to a clock function, by a named TimeService import or a ``useSystemTime`` destructure."""
    names = set()
    for group in (*_NAMED_IMPORT.findall(text), *_HOOK.findall(text)):
        for part in group.split(","):
            source, _, alias = part.strip().partition(" as ")
            source = source.strip().partition(":")[0].strip()
            local = (alias or part.partition(":")[2] or source).strip()
            if source in CLOCK_FUNCTIONS and local:
                names.add(local)
    return names


def _pattern(names: set[str]) -> re.Pattern:
    calls = [rf"\bTimeService\.(?:{'|'.join(CLOCK_FUNCTIONS)})\(\)", r"\bDate\.now\(\)", r"\bnew Date\(\)"]
    calls += [r"\bperformance\.now\(\)", r"(?<![\w.])useClockDate\(\)"]
    calls += [rf"(?<![\w.]){re.escape(n)}\(\)" for n in sorted(names)]
    return re.compile("|".join(calls))


def clock_sites(src: Path) -> list[Site]:
    """Each source line that reads the current time, outside tests and the clock service itself."""
    sites = []
    for root in ROOTS:
        for path in sorted((src / root).rglob("*.ts*")):
            rel = path.relative_to(src).as_posix()
            if path.suffix not in (".ts", ".tsx") or _SKIP.search(rel) or rel == "os/TimeService.ts":
                continue
            text = path.read_text(encoding="utf-8")
            pattern = _pattern(_local_names(text))
            for number, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if pattern.search(line) and not stripped.startswith(("//", "*", "/*", "import ")):
                    sites.append(Site(rel, number, stripped))
    return sites


def load_audit(path: Path = AUDIT) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ClockStamp:
    """How an app writes its clock into a field: ``format``, the id's ``pattern`` (one named group ``ms``, ``s`` or
    ``tail``), the row values (``when``) that mark rows holding it, and whether a later edit sets it (``edit``)."""

    format: str
    pattern: str | None = None
    when: tuple[tuple[str, Any], ...] = ()
    edit: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> ClockStamp:
        return cls(d["format"], d.get("pattern"), tuple(sorted((d.get("when") or {}).items())), bool(d.get("edit")))


def stamps(audit: dict) -> dict[tuple[str, str], frozenset[ClockStamp]]:
    """The (list path, field) pairs the audit's sinks stamp from the app's clock, with how each is written."""
    found: dict[tuple[str, str], set[ClockStamp]] = {}
    for verdict in audit["sinks"]:
        for stamp in verdict["stamps"]:
            found.setdefault((stamp["path"], stamp["field"]), set()).add(ClockStamp.from_dict(stamp))
    return {k: frozenset(v) for k, v in found.items()}


def destinations(audit: dict) -> list[dict]:
    """The audit's declared destinations, one per (path, field) and way of writing it, in a stable order."""
    rows = {
        (path, field, stamp): {
            "path": path,
            "field": field,
            "format": stamp.format,
            "pattern": stamp.pattern,
            "when": dict(stamp.when),
            "edit": stamp.edit,
        }  # fmt: skip
        for (path, field), found in stamps(audit).items()
        for stamp in found
    }
    return [rows[k] for k in sorted(rows, key=lambda k: json.dumps(rows[k], sort_keys=True))]


def destination_mismatches(audit: dict, committed: list[dict]) -> dict[str, list[dict]]:
    """Destinations the audit declares that the committed snapshot lacks, and the reverse."""
    declared = destinations(audit)
    return {
        "unsnapshotted": [d for d in declared if d not in committed],
        "undeclared": [d for d in committed if d not in declared],
    }


def load_destinations(path: Path = DESTINATIONS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_sinks(path: Path = SINKS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["sinks"]


def sink_mismatches(audit: dict, scanned: list[dict]) -> dict[str, list[str]]:
    """Where the audit and the scan disagree: sinks outside the quiet files it has not judged, judged sinks the scan no
    longer finds or reads differently, and, per scanned key of a judged sink, a disposition missing or unbacked."""
    quiet = audit["quiet_files"]
    found = {s["sink"]: s for s in scanned}
    judged = {v["sink"]: v for v in audit["sinks"]}
    files = {ref.rsplit(":", 1)[0] for ref in found}
    copied = {stamp["via"] for v in audit["sinks"] for stamp in v["stamps"] if "via" in stamp}
    keys_differ, unstamped, stray, uncited = [], [], [], []
    for ref, verdict in judged.items():
        if ref not in found:
            continue
        keys = verdict["keys"]
        if set(keys) != set(found[ref]["keys"]):
            keys_differ.append(ref)
        stamped = {stamp["key"] for stamp in verdict["stamps"]}
        # a field key needs its own stamp; a key carrying the row needs only some stamp on the line
        unstamped += [f"{ref} {k}" for k, d in keys.items()
                      if (d == "stamp" and k not in stamped) or (d == "carries" and not stamped)]  # fmt: skip
        stray += [f"{ref} {k}" for k in stamped if keys.get(k) not in ("stamp", "carries")]
        uncited += [f"{ref} {k}" for k, d in keys.items() if d == "copy" and ref not in copied]
        if (verdict["verdict"] == "stamp") != any(d in ("stamp", "carries") for d in keys.values()):
            stray.append(f"{ref} (verdict)")
    return {
        "unjudged": sorted(r for r in found if r not in judged and r.rsplit(":", 1)[0] not in quiet),
        "gone": sorted(r for r in judged if r not in found),
        "changed": sorted(r for r in judged if r in found and found[r]["text"] != judged[r]["text"]),
        "judged_in_quiet": sorted(r for r in judged if r.rsplit(":", 1)[0] in quiet),
        "quiet_without_sinks": sorted(f for f in quiet if f not in files),
        "keys_differ": sorted(keys_differ),
        "unstamped_keys": sorted(unstamped),
        "stray_stamps": sorted(stray),
        "uncited_copies": sorted(uncited),
    }


def mismatches(audit: dict, src: Path) -> dict[str, list[str]]:
    """Clock reads a scan finds that the audit lacks, and audited reads whose line no longer reads as recorded."""
    found = {s.ref: s.text for s in clock_sites(src)}
    judged = {v["site"]: v["text"] for v in audit["sites"]}
    return {
        "unjudged": sorted(r for r in found if r not in judged),
        "gone": sorted(r for r in judged if r not in found),
        "changed": sorted(r for r in found if r in judged and judged[r] != found[r]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mobilegym-src", type=Path, required=True, help="MobileGym source at MOBILEGYM_COMMIT")
    parser.add_argument("--sites", action="store_true", help="print every clock site instead")
    args = parser.parse_args()
    if args.sites:
        for site in clock_sites(args.mobilegym_src):
            print(json.dumps({"site": site.ref, "text": site.text}, ensure_ascii=False))
        return
    audit = load_audit()
    report = {"reads": mismatches(audit, args.mobilegym_src), "sinks": sink_mismatches(audit, load_sinks())}
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
