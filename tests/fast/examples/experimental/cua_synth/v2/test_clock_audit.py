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
from examples.experimental.cua_synth.v2.clock_audit import ClockStamp

ROOT = Path(os.environ.get("MOBILEGYM_ROOT", "/nonexistent"))
# a directory holding the typescript package, such as a MobileGym checkout's node_modules/typescript
TYPESCRIPT = os.environ.get("MOBILEGYM_TYPESCRIPT", "")
VERDICTS = {"stamp", "user_set", "derived", "other"}
FORMATS = {"ms", "s", "iso", "date", "time", "elapsed", "id"}
NO_DIFFERENCE = dict.fromkeys(
    ["unjudged", "gone", "changed", "judged_in_quiet", "quiet_without_sinks", "keys_differ", "unstamped_keys",
     "stray_stamps", "uncited_copies"],
    [],
)  # fmt: skip
DISPOSITIONS = VERDICTS - {"stamp"} | {"stamp", "carries", "copy"}
# stamps the source shows beyond doubt: reclassifying one away fails here, not silently
KNOWN = {
    ("apps.wechat.moments", "timestamp"): ClockStamp("ms"),
    ("apps.wechat.auth.verificationCodes", "issuedAt"): ClockStamp("ms"),
    ("apps.wechat.chats[].messages", "content"): ClockStamp("time", when=(("type", "time"),)),
    ("apps.alipay.transferRecords", "timestamp"): ClockStamp("ms"),
    ("apps.alipay.transferRecords", "orderId"): ClockStamp("id", r"EK(?P<tail>\d{8})01"),
    ("apps.notes.notes", "trashedAt"): ClockStamp("ms", edit=True),
    ("apps.railway12306.orders", "createTime"): ClockStamp("iso"),
    ("apps.x.posts{}", "createdAt"): ClockStamp("iso"),
    ("apps.reddit.comments{}", "created_utc"): ClockStamp("s"),
    ("apps.tencent_meeting.history[].participations", "duration"): ClockStamp("elapsed"),
    ("os.fileSystem.nodes", "createdAt"): ClockStamp("ms"),
}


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


def without(audit: dict, sink: str, drop) -> dict:
    audit = copy.deepcopy(audit)
    verdict = next(v for v in audit["sinks"] if v["sink"] == sink)
    verdict["stamps"] = [s for s in verdict["stamps"] if not drop(s)]
    return audit


def test_one_field_dropped_from_a_line_that_stamps_two_is_reported():
    audit = without(clock_audit.load_audit(), "apps/Wechat/state.ts:613", lambda s: s["field"] == "issuedAt")
    found = clock_audit.sink_mismatches(audit, clock_audit.load_sinks())

    assert found == {**NO_DIFFERENCE, "unstamped_keys": ["apps/Wechat/state.ts:613 issuedAt"]}
    assert ("apps.wechat.auth.verificationCodes", "id") in clock_audit.stamps(audit)


def test_a_stamp_line_relabelled_other_is_reported():
    audit = clock_audit.load_audit()
    sink = next(
        v["sink"]
        for v in audit["sinks"]
        if any(s["field"] == "timestamp" and s["path"] == "apps.alipay.transferRecords" for s in v["stamps"])
    )
    audit = without(audit, sink, lambda s: True)
    next(v for v in audit["sinks"] if v["sink"] == sink)["verdict"] = "other"

    assert f"{sink} timestamp" in clock_audit.sink_mismatches(audit, clock_audit.load_sinks())["unstamped_keys"]


def test_the_stamps_the_source_shows_beyond_doubt_are_declared():
    stamps = clock_audit.stamps(clock_audit.load_audit())

    assert {k: v for k, v in KNOWN.items() if v not in stamps.get(k, ())} == {}


def test_the_committed_destinations_are_the_audits():
    assert clock_audit.destination_mismatches(clock_audit.load_audit(), clock_audit.load_destinations()) == {
        "unsnapshotted": [],
        "undeclared": [],
    }


def relabelled(audit: dict, sink: str) -> dict:
    audit = without(audit, sink, lambda s: True)
    verdict = next(v for v in audit["sinks"] if v["sink"] == sink)
    verdict["verdict"], verdict["keys"] = "other", dict.fromkeys(verdict["keys"], "other")
    return audit


@pytest.mark.parametrize(
    "edit, gone",
    [
        (
            lambda a: without(
                a,
                "system/Clock/ClockApp.tsx:138",
                lambda s: s["path"] == "os.services.alarm_manager.alarms{}" and s["field"] == "(key)",
            ),
            ("os.services.alarm_manager.alarms{}", "(key)"),
        ),
        (
            lambda a: relabelled(a, "system/Settings/state.ts:105"),
            ("apps.settings.wifi.savedNetworks", "lastConnectedAt"),
        ),
    ],
    ids=["one of a key's destinations dropped", "a stamp line relabelled other with its keys"],
)
def test_a_destination_the_source_scan_cannot_miss_fails_unless_the_snapshot_is_edited_too(edit, gone):
    audit = edit(clock_audit.load_audit())
    committed = clock_audit.load_destinations()
    lost = [d for d in committed if (d["path"], d["field"]) == gone]

    assert clock_audit.sink_mismatches(audit, clock_audit.load_sinks()) == NO_DIFFERENCE
    assert lost and clock_audit.destination_mismatches(audit, committed) == {"unsnapshotted": [], "undeclared": lost}
    edited = [d for d in committed if d not in lost]
    assert clock_audit.destination_mismatches(audit, edited) == {"unsnapshotted": [], "undeclared": []}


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
        assert set(sink["keys"].values()) <= DISPOSITIONS, sink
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
