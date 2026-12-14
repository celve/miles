"""The clock audit behind ``spec.CLOCK_STAMPS``: every clock read in MobileGym's app and OS code has a verdict."""

import os
import subprocess
from pathlib import Path

import pytest
from examples.experimental.browser_page.recipes.mobilegym.mobilegym_template import MOBILEGYM_COMMIT
from examples.experimental.cua_synth.v2 import clock_audit, spec

ROOT = Path(os.environ.get("MOBILEGYM_ROOT", "/nonexistent"))
VERDICTS = {"stamp", "user_set", "derived", "other"}
FORMATS = {"ms", "s", "iso", "date", "time", "elapsed", "id"}


def _commit(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def write(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)


def test_a_scan_finds_each_way_code_reads_the_clock(tmp_path):
    write(
        tmp_path,
        "apps/A/state.ts",
        "import * as TimeService from '../../os/TimeService';\nconst a = { at: TimeService.now() };\n// TimeService.now()\n",
    )
    write(
        tmp_path,
        "apps/A/pages/P.tsx",
        "import { now as timeNow, fromTimestamp } from '@/os/TimeService';\nconst b = `T${timeNow()}`;\nconst c = fromTimestamp(1);\n",
    )
    write(
        tmp_path,
        "apps/A/pages/H.tsx",
        "const { now } = useSystemTime();\nsave({ t: now() });\nconst d = new Date();\nconst e = new Date(5);\n",
    )
    write(tmp_path, "os/Svc.ts", "export const f = Date.now();\n")
    write(tmp_path, "os/TimeService.ts", "export function now() { return Date.now(); }\n")
    write(tmp_path, "apps/A/state.test.ts", "Date.now();\n")

    found = [s.ref for s in clock_audit.clock_sites(tmp_path)]

    assert found == [
        "apps/A/pages/H.tsx:2",
        "apps/A/pages/H.tsx:3",
        "apps/A/pages/P.tsx:2",
        "apps/A/state.ts:2",
        "os/Svc.ts:1",
    ]


def test_a_clock_read_the_audit_has_not_judged_is_reported(tmp_path):
    write(tmp_path, "apps/A/state.ts", "const a = { at: Date.now() };\nconst b = { at: Date.now() };\n")
    audit = {"sites": [{"site": "apps/A/state.ts:1", "text": "const a = { at: Date.now() };", "verdict": "other",
                        "stamps": [], "note": "x"}]}  # fmt: skip

    assert clock_audit.mismatches(audit, tmp_path) == {"unjudged": ["apps/A/state.ts:2"], "gone": [], "changed": []}


def test_every_verdict_is_well_formed_and_clock_stamps_is_the_audits_stamps():
    audit = clock_audit.load_audit()
    sites = audit["sites"]

    assert audit["mobilegym_commit"] == MOBILEGYM_COMMIT
    assert len({s["site"] for s in sites}) == len(sites)
    for site in sites:
        assert site["verdict"] in VERDICTS and site["note"], site
        assert (site["verdict"] == "stamp") == bool(site["stamps"]), site
        for stamp in site["stamps"]:
            assert stamp["format"] in FORMATS and stamp["path"].startswith(("apps.", "os.")), site
            assert stamp["where"].partition(":")[2].isdigit(), site
    assert spec.CLOCK_STAMPS == clock_audit.stamps(audit)
    assert spec.CLOCK_STAMPS[("apps.wechat.moments", "timestamp")] == {"ms"}


@pytest.mark.skipif(not (ROOT / "apps").is_dir(), reason="needs a MobileGym checkout on MOBILEGYM_ROOT")
def test_the_audit_judges_every_clock_read_in_the_pinned_sources():
    if _commit(ROOT) not in (None, MOBILEGYM_COMMIT):
        pytest.skip(f"{ROOT} is not at MobileGym {MOBILEGYM_COMMIT}")

    assert clock_audit.mismatches(clock_audit.load_audit(), ROOT) == {"unjudged": [], "gone": [], "changed": []}
