"""Every place MobileGym's app and OS code reads the clock, and the audit that says which of them stamp a new row.

``spec.CLOCK_STAMPS`` is read from ``inventory/mobilegym_clock_audit.json``: one verdict per clock read ``clock_sites``
finds in the MobileGym source at ``MOBILEGYM_COMMIT``, ``stamp`` (with each list path, field and format it lands in),
``user_set``, ``derived`` or ``other``, as the file's ``verdicts`` define them. The test checks the audit names exactly
the sites a scan finds, so a clock read nobody judged fails it.

    python -m examples.experimental.cua_synth.v2.clock_audit --mobilegym-src <dir>   # sites the audit lacks or names wrongly
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

INVENTORY_DIR = Path(__file__).parent / "inventory"
AUDIT = INVENTORY_DIR / "mobilegym_clock_audit.json"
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


def stamps(audit: dict) -> dict[tuple[str, str], frozenset[str]]:
    """The (list path, field) pairs the audit finds stamped from the app's clock, with the formats each is written in."""
    found: dict[tuple[str, str], set[str]] = {}
    for verdict in audit["sites"]:
        for stamp in verdict["stamps"]:
            found.setdefault((stamp["path"], stamp["field"]), set()).add(stamp["format"])
    return {k: frozenset(v) for k, v in found.items()}


def mismatches(audit: dict, src: Path) -> dict[str, list[str]]:
    """Sites a scan finds that the audit lacks, and audited sites whose line no longer reads as recorded."""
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
    print(json.dumps(mismatches(load_audit(), args.mobilegym_src), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
