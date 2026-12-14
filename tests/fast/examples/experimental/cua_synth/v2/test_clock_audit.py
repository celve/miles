"""The clock audit behind ``spec.CLOCK_STAMPS``: every clock read and every sink a scan finds in MobileGym's app and
OS code has a verdict, so a stamp dropped from the audit fails here."""

import copy
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from examples.experimental.browser_page.recipes.mobilegym.mobilegym_template import MOBILEGYM_COMMIT
from examples.experimental.cua_synth.v2 import clock_audit, spec

ROOT = Path(os.environ.get("MOBILEGYM_ROOT", "/nonexistent"))
# a directory holding the typescript package, such as a MobileGym checkout's node_modules/typescript
TYPESCRIPT = os.environ.get("MOBILEGYM_TYPESCRIPT", "")
VERDICTS = {"stamp", "user_set", "derived", "other"}
FORMATS = {"ms", "s", "iso", "date", "time", "elapsed", "id"}
NO_DIFFERENCE = {"unjudged": [], "gone": [], "changed": [], "judged_in_quiet": [], "quiet_without_sinks": []}


def _commit(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def needs_pinned_source():
    if not (ROOT / "apps").is_dir():
        pytest.skip("needs a MobileGym checkout on MOBILEGYM_ROOT")
    if _commit(ROOT) not in (None, MOBILEGYM_COMMIT):
        pytest.skip(f"{ROOT} is not at MobileGym {MOBILEGYM_COMMIT}")


def write(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)


def test_a_scan_finds_each_way_code_reads_the_clock(tmp_path):
    write(tmp_path, "apps/A/state.ts",
          "import * as TimeService from '../../os/TimeService';\nconst a = { at: TimeService.now() };\n// TimeService.now()\n")  # fmt: skip
    write(tmp_path, "apps/A/pages/P.tsx",
          "import { now as timeNow, fromTimestamp } from '@/os/TimeService';\nconst b = `T${timeNow()}`;\nconst c = fromTimestamp(1);\n")  # fmt: skip
    write(tmp_path, "apps/A/pages/H.tsx",
          "const { now } = useSystemTime();\nsave({ t: now() });\nconst d = new Date();\nconst e = new Date(5);\n")  # fmt: skip
    write(
        tmp_path,
        "os/Svc.ts",
        "export const f = Date.now();\nconst g = performance.now();\nconst h = useClockDate();\n",
    )
    write(tmp_path, "os/TimeService.ts", "export function now() { return Date.now(); }\n")
    write(tmp_path, "apps/A/state.test.ts", "Date.now();\n")

    found = [s.ref for s in clock_audit.clock_sites(tmp_path)]

    assert found == ["apps/A/pages/H.tsx:2", "apps/A/pages/H.tsx:3", "apps/A/pages/P.tsx:2", "apps/A/state.ts:2",
                     "os/Svc.ts:1", "os/Svc.ts:2", "os/Svc.ts:3"]  # fmt: skip


def test_a_clock_read_the_audit_has_not_judged_is_reported(tmp_path):
    write(tmp_path, "apps/A/state.ts", "const a = { at: Date.now() };\nconst b = { at: Date.now() };\n")
    audit = {"sites": [{"site": "apps/A/state.ts:1", "text": "const a = { at: Date.now() };"}]}

    assert clock_audit.mismatches(audit, tmp_path) == {"unjudged": ["apps/A/state.ts:2"], "gone": [], "changed": []}


def test_the_audit_judges_every_sink_of_the_committed_scan():
    assert clock_audit.sink_mismatches(clock_audit.load_audit(), clock_audit.load_sinks()) == NO_DIFFERENCE


@pytest.mark.parametrize(
    "path, field",
    [
        ("apps.alipay.transferRecords", "timestamp"),
        ("apps.notes.notes", "trashedAt"),
        ("apps.wechat.moments", "timestamp"),
    ],
)
def test_a_stamp_sink_dropped_from_the_audit_is_unjudged(path, field):
    audit = clock_audit.load_audit()
    victims = [v["sink"] for v in audit["sinks"] if any((s["path"], s["field"]) == (path, field) for s in v["stamps"])]
    dropped = {**audit, "sinks": [v for v in audit["sinks"] if v["sink"] not in victims]}

    assert victims and (path, field) not in clock_audit.stamps(dropped)
    assert clock_audit.sink_mismatches(dropped, clock_audit.load_sinks())["unjudged"] == sorted(victims)


def test_a_sink_whose_file_is_called_quiet_while_judged_is_reported():
    audit = copy.deepcopy(clock_audit.load_audit())
    judged = next(v["sink"] for v in audit["sinks"] if v["verdict"] == "stamp")
    audit["quiet_files"][judged.rsplit(":", 1)[0]] = "x"

    assert judged in clock_audit.sink_mismatches(audit, clock_audit.load_sinks())["judged_in_quiet"]


def test_every_verdict_is_well_formed_and_clock_stamps_is_the_audits_stamps():
    audit = clock_audit.load_audit()

    assert audit["mobilegym_commit"] == MOBILEGYM_COMMIT
    assert all(reason for reason in audit["quiet_files"].values())
    for sink in audit["sinks"]:
        assert sink["verdict"] in VERDICTS and sink["note"], sink
        assert (sink["verdict"] == "stamp") == bool(sink["stamps"]), sink
        for stamp in sink["stamps"]:
            assert stamp["format"] in FORMATS and stamp["path"].startswith(("apps.", "os.")), sink
            if stamp["format"] == "id":
                assert set(re.compile(stamp["pattern"]).groupindex) in ({"ms"}, {"s"}, {"tail"}), sink
            assert re.fullmatch(r"[\w/.\-]+\.tsx?:\d+", stamp.get("via", "a.ts:1")), sink
    assert spec.CLOCK_STAMPS == clock_audit.stamps(audit)


def test_a_field_that_holds_user_text_in_some_rows_is_declared_only_for_the_clocks_rows():
    (content,) = clock_audit.stamps(clock_audit.load_audit())[("apps.wechat.chats[].messages", "content")]

    assert content.when == (("type", "time"),)


def test_the_audit_judges_every_clock_read_in_the_pinned_sources():
    needs_pinned_source()

    assert clock_audit.mismatches(clock_audit.load_audit(), ROOT) == {"unjudged": [], "gone": [], "changed": []}


def test_each_copy_a_stamp_names_writes_that_field_in_the_pinned_sources():
    needs_pinned_source()
    for sink in clock_audit.load_audit()["sinks"]:
        for stamp in sink["stamps"]:
            if "via" not in stamp or stamp["field"].startswith("("):
                continue
            file, line = stamp["via"].rsplit(":", 1)
            text = (ROOT / file).read_text(encoding="utf-8").splitlines()[int(line) - 1]
            # a copy of a whole object names only an outer key (``{ bundle }`` carries ``bundle.now.obsTime``)
            keys = re.findall(r"\w+", stamp["path"].split(".", 2)[-1] + "." + stamp["field"])
            assert any(re.search(rf"\b{k}\b", text) for k in keys), (sink, text)


@pytest.mark.skipif(not (TYPESCRIPT and shutil.which("node")), reason="needs node and MOBILEGYM_TYPESCRIPT")
def test_the_committed_sink_scan_is_what_the_pinned_sources_give():
    needs_pinned_source()
    script = Path(clock_audit.__file__).with_name("clock_sinks.mjs")
    out = subprocess.run(["node", script, ROOT, TYPESCRIPT], capture_output=True, text=True, check=True).stdout

    assert json.loads(out)["sinks"] == clock_audit.load_sinks()
