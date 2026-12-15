"""Desktop evidence bundles: parsing what the guest read, diff and masks by file path and config key, and offline
scoring of a saved pair by a v2 python-reward verifier."""

import base64
import dataclasses
import io
import json
import struct
import zipfile
import zlib

import pytest
from examples.experimental.cua_synth.v2 import desktop_evidence as de
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, Trace, TraceWriter
from examples.experimental.cua_synth.v2.diff import NoopRun, diff, drop_reason, learn_masks, material
from examples.experimental.cua_synth.v2.verify import verify, verify_trace

HOME = "/home/user"
XCU = f"{HOME}/.config/libreoffice/4/user/registrymodifications.xcu"
VLCRC = f"{HOME}/.config/vlc/vlcrc"
PREFS = f"{HOME}/.config/google-chrome/Default/Preferences"
DOC = f"{HOME}/Documents/list.txt"


def xcu(*items):
    body = "".join(items)
    return (
        '<?xml version="1.0" encoding="UTF-8"?><oor:items xmlns:oor="http://openoffice.org/2001/registry" '
        'xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f"{body}</oor:items>"
    )


def prop(path, name, value):
    return f'<item oor:path="{path}"><prop oor:name="{name}" oor:op="fuse"><value>{value}</value></prop></item>'


AUTOSAVE = prop("/org.openoffice.Office.Recovery/AutoSave", "Enabled", "true")
RECENT = prop("/org.openoffice.Office.Common/Misc", "LastTipOfTheDayShown", "{}")


def captured(doc="eggs\n", autosave="true", tip="1", vlc="0", gs="'monospace 12'", home_button=False):
    return {
        "files": {DOC: doc},
        "configs": {
            XCU: xcu(
                prop("/org.openoffice.Office.Recovery/AutoSave", "Enabled", autosave),
                prop("/org.openoffice.Office.Common/Misc", "LastTipOfTheDayShown", tip),
            ),
            VLCRC: f"[qt]\n# comment\n#qt-privacy-ask=1\nqt-privacy-ask={vlc}\n",
            PREFS: json.dumps({"browser": {"show_home_button": home_button}}),
        },
        "gsettings": f"org.gnome.gedit.preferences.editor editor-font {gs}\norg.gnome.desktop.interface clock-format '24h'\n",
    }


SETTLED = {"stable": True, "terminated": [], "killed": []}


def bundle(kind="start", gate=None, episode=None, **state):
    meta = {"settle": SETTLED} if kind == "end" else {}
    sources = de.sources(captured(**state), gate)
    return Bundle("desktop", kind, sources, step=0 if kind == "start" else 3, episode=episode, meta=meta)


def test_the_xcu_is_keyed_by_path_node_and_property_with_lists_and_nil():
    text = xcu(
        AUTOSAVE,
        '<item oor:path="/org.openoffice.Office.Common/History/PickList">'
        '<node oor:name="ItemList" oor:op="replace"><node oor:name="file:///a.odt" oor:op="replace">'
        '<prop oor:name="Title" oor:op="fuse"><value>a</value></prop></node></node></item>',
        '<item oor:path="/a/b"><prop oor:name="L" oor:op="fuse"><value><it>x</it><it>y</it></value></prop></item>',
        '<item oor:path="/a/b"><prop oor:name="N" oor:op="fuse"><value xsi:nil="true"/></prop></item>',
    )
    assert de.xcu_settings(text) == {
        "/org.openoffice.Office.Recovery/AutoSave/Enabled": "true",
        "/org.openoffice.Office.Common/History/PickList/ItemList/file:///a.odt/Title": "a",
        "/a/b/L": ["x", "y"],
        "/a/b/N": None,
    }


def test_prefs_js_gsettings_and_an_unparsable_config_file():
    prefs = 'user_pref("mail.shell.checkDefaultClient", false);\nuser_pref("x.name", "a \\"b\\"");\n'
    assert de.prefs_settings(prefs) == {"mail.shell.checkDefaultClient": False, "x.name": 'a "b"'}
    assert de.parse_gsettings("org.a k 'v w'\nbad\n") == {"org.a": {"k": "'v w'"}}
    assert de.parse_config(XCU, "<not xml") == {"<raw>": "<not xml"}
    assert de.parse_config(PREFS, "{") == {"<raw>": "{"}


def test_a_desktop_bundle_holds_the_four_sources_and_round_trips(tmp_path):
    start = bundle(gate=None)
    assert set(start.sources) == {"files", "config", "gsettings", "gate"}
    assert start.sources["config"][VLCRC] == {"qt-privacy-ask": "0"}
    end = bundle("end", gate="typed shell or code text", episode=Episode("COMPLETE", 3, "done"), doc="eggs\nmilk\n")
    writer = TraceWriter(tmp_path, family="desktop", record={"id": "r"}, template="scalecua-desktop-home-d6345b87a8")
    writer.add(start)
    writer.add(end)
    trace = Trace.load(tmp_path)
    assert trace.end == end and trace.start == start and trace.steps == ()


def test_the_diff_is_keyed_by_file_path_and_config_key():
    changes = diff(bundle(), bundle("end", doc="eggs\nmilk\n", vlc="1", gs="'monospace 14'", home_button=True))
    assert {(c.source, c.keys) for c in changes} == {
        ("files", (DOC,)),
        ("config", (VLCRC, "qt-privacy-ask")),
        ("config", (PREFS, "browser", "show_home_button")),
        ("gsettings", ("org.gnome.gedit.preferences.editor", "editor-font")),
    }
    assert [(c.added, c.removed) for c in changes if c.source == "files"] == [(("milk",), ())]


def test_masks_from_three_no_op_runs_hide_a_volatile_key_and_keep_the_edit():
    runs = [
        NoopRun(bundle(), bundle("end", tip="2")),
        NoopRun(bundle(), bundle("end", tip="3")),
        NoopRun(bundle(), bundle("end", tip="4", autosave="true"), opened_app=True),
    ]
    masks = learn_masks(runs, family="desktop", app="writer")
    assert masks.patterns == {("config", (XCU, "/org.openoffice.Office.Common/Misc/LastTipOfTheDayShown"))}
    changed = material(diff(bundle(), bundle("end", tip="9", autosave="false", doc="eggs\nmilk\n")), masks)
    assert {(c.source, c.keys[-1]) for c in changed} == {
        ("config", "/org.openoffice.Office.Recovery/AutoSave/Enabled"),
        ("files", DOC),
    }


def trace_of(start, end):
    return Trace("desktop", None, {}, start, (), end)


def test_a_config_another_app_writes_drops_the_trace_and_an_empty_change_is_dropped():
    masks = learn_masks([NoopRun(bundle(), bundle("end"))] * 2 + [NoopRun(bundle(), bundle("end"), opened_app=True)])
    writer_edit = trace_of(bundle(), bundle("end", autosave="false", doc="eggs\nmilk\n"))
    assert drop_reason(writer_edit, masks, ["writer"]) is None
    assert drop_reason(writer_edit, masks, ["vlc"]) == "second_app"
    assert drop_reason(trace_of(bundle(), bundle("end")), masks, ["writer"]) == "empty"
    assert drop_reason(trace_of(bundle(), bundle("end", gs="'x'")), masks, ["writer"]) == "second_app"
    assert drop_reason(trace_of(bundle(), bundle("end", doc="x")), masks, ["vlc"]) is None


REWARD = f"""import json, sys
start, end = (json.load(open(p)) for p in sys.argv[1:])
before, after = start["sources"]["files"][{DOC!r}], end["sources"]["files"][{DOC!r}]
print("REWARD:", 1.0 if after == before + "milk\\n" else 0.5 if "milk" in after else 0.0)
"""


def record(source=REWARD, reward="success"):
    return {"id": "cua_synth:gedit-x", "verify": {"lang": "python-reward", "source": source, "reward": reward}}


def test_offline_scoring_reads_the_bundle_pair_and_clamps_a_v2_reward():
    start = bundle()
    assert de.report(de.score(record(), start, bundle("end", doc="eggs\nmilk\n"))) == {
        "score": 1.0,
        "success": True,
        "raw_score": 1.0,
        "error": None,
    }
    partial = de.score(record(), start, bundle("end", doc="milk\n"))
    assert (partial.score, partial.success, partial.details["raw_score"]) == (0.0, False, 0.5)
    upstream = de.score(record(reward=None), start, bundle("end", doc="milk\n"))
    assert upstream.score == 0.5


def test_offline_scoring_runs_the_verifier_isolated_from_this_process(monkeypatch):
    monkeypatch.setenv("CUA_SECRET", "leak")
    probe = (
        "import os, sys\n"
        "seen = sorted(os.listdir('.')), os.environ.get('CUA_SECRET'), sys.argv\n"
        "print('REWARD:', 1.0 if seen == (['end.json', 'reward.py', 'start.json'], None,"
        " ['reward.py', 'start.json', 'end.json']) else 0.0)\n"
    )
    assert de.score(record(probe), bundle(), bundle("end")).score == 1.0


def test_a_crashing_verifier_is_an_error_not_a_score():
    verdict = de.score(record("raise SystemExit(3)"), bundle(), bundle("end"))
    assert verdict.error == "reward script exited 3: " and verdict.score == 0.0


def test_a_verifier_reads_the_episode_and_gate_from_the_end_bundle():
    reads = (
        "import json, sys\nend = json.load(open(sys.argv[2]))\n"
        "print('REWARD:', 1.0 if (end['episode']['answer'], end['sources']['gate']) == ('42', None) else 0.0)\n"
    )
    end = bundle("end", episode=Episode("COMPLETE", 3, "41"))
    assert de.score(record(reads), bundle(), end).score == 0.0
    assert de.score(record(reads), bundle(), end, Episode("COMPLETE", 3, "42")).score == 1.0


async def test_verify_dispatches_a_desktop_pair_and_a_saved_trace(tmp_path):
    start, end = bundle(), bundle("end", doc="eggs\nmilk\n", episode=Episode("COMPLETE", 3, ""))
    assert (await verify(record(), start, end))["score"] == 1.0
    with pytest.raises(ValueError, match="start bundle"):
        await verify(record(), end, end)
    writer = TraceWriter(tmp_path, family="desktop", record=record(), template=None)
    writer.add(start)
    writer.add(end)
    assert await verify_trace(Trace.load(tmp_path)) == {"score": 1.0, "success": True, "raw_score": 1.0, "error": None}


@pytest.mark.parametrize(
    ("meta", "status"),
    [
        ({}, "DesktopNotSettled"),
        ({"settle": {**SETTLED, "stable": False}}, "DesktopSettleTimeout"),
        ({"settle": {**SETTLED, "terminated": ["vlc (pid 12)"]}}, "DesktopCloseForced"),
    ],
)
async def test_offline_verify_refuses_an_end_the_live_episode_would_have_been_held_on(meta, status):
    end = dataclasses.replace(bundle("end", doc="eggs\nmilk\n"), meta=meta)
    with pytest.raises(ValueError, match=status):
        await verify(record(), bundle(), end)


BIG = {"size": 18 << 20, "sha256": "a" * 64, "omitted": "size"}
UNREADABLE = {"unreadable": "[Errno 13] Permission denied"}


@pytest.mark.parametrize(
    ("before", "after", "held"),
    [
        ("eggs\n", "milk\n", False),
        (BIG, BIG, False),
        (BIG, {**BIG, "sha256": "b" * 64}, True),
        (BIG, "a 12 MiB file the verifier could read", True),
        ("small", BIG, True),
        (BIG, None, True),
        (UNREADABLE, UNREADABLE, True),
    ],
)
async def test_a_file_the_capture_could_not_keep_holds_unless_both_ends_are_the_same_digest(before, after, held):
    start, end = bundle(), bundle("end", doc="eggs\nmilk\n")
    big = f"{HOME}/Pictures/scan.tiff"
    start = dataclasses.replace(start, sources={**start.sources, "files": {**start.sources["files"], big: before}})
    files = {**end.sources["files"], **({} if after is None else {big: after})}
    end = dataclasses.replace(end, sources={**end.sources, "files": files})
    assert (de.unscorable(start, end) is not None) is held
    if held:
        with pytest.raises(ValueError, match="DesktopFileNotCaptured"):
            await verify(record(), start, end)
    else:
        assert (await verify(record(), start, end))["score"] == 1.0


async def test_a_trace_without_an_end_bundle_is_refused_not_scored_from_its_start(tmp_path):
    writer = TraceWriter(tmp_path, family="desktop", record=record(), template=None)
    writer.add(bundle())
    with pytest.raises(ValueError, match="DesktopNotSettled: a start bundle"):
        await verify_trace(Trace.load(tmp_path))


def test_a_verifier_never_sees_what_the_trace_notes_about_the_capture():
    end = bundle("end", episode=Episode("COMPLETE", 3, ""))
    noted = dataclasses.replace(end, meta={**end.meta, "at": 1.0, "exit": "raised InfraAbort: X"})
    assert de.bundle_json(noted) == de.bundle_json(end) and json.loads(de.bundle_json(end))["meta"] == {}


def office(name: str, members: dict[str, str], when=(2026, 1, 1, 0, 0, 0)) -> dict:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for member, text in members.items():
            z.writestr(zipfile.ZipInfo(member, when), text)
    return {"base64": base64.b64encode(out.getvalue()).decode()}


def core(created, modified, title="Report"):
    return (
        f'<dc:title>{title}</dc:title><dcterms:created xsi:type="dcterms:W3CDTF">{created}</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{modified}</dcterms:modified>'
    )


def layout(guid):
    return f'<a:p><a:fld id="{guid}" type="slidenum"><a:t>&lt;#&gt;</a:t></a:fld></a:p>'


def view(files=None, config=None):
    sources = {"files": files or {}, "config": config or {}, "gsettings": {}, "gate": None}
    return de.replay_view(Bundle("desktop", "end", sources, step=1)).sources


GUID_A, GUID_B = "{88A99EAB-5828-4D84-94EB-1E2300000001}", "{53EFD32B-2F33-4926-ADD5-F42AA2000002}"


def deck(
    created="2026-12-15T03:56:30Z", modified="2026-12-15T03:57:30Z", guid=GUID_A, slide="Roadmap", when=None, **extra
):
    members = {
        "docProps/core.xml": core(created, modified),
        "ppt/slideLayouts/slideLayout1.xml": layout(guid),
        "ppt/slideMasters/slideMaster1.xml": layout(guid),
        "ppt/slides/slide1.xml": f'<a:t>{slide}</a:t><a:fld id="{GUID_A}"/>',
    }
    return office("deck.pptx", {**members, **extra}, when or (2026, 1, 1, 0, 0, 0))


def test_an_office_document_sets_aside_only_its_save_dates_and_its_layouts_field_ids():
    saved = view({DOC: deck()})
    again = view({DOC: deck("2026-12-15T04:01:33Z", "2026-12-15T04:02:36Z", GUID_B, when=(2026, 12, 15, 4, 1, 33))})
    assert saved == again
    assert saved["files"][DOC]["zip"]["docProps/core.xml"] == core(de.REGENERATED, de.REGENERATED)
    for changed in (
        deck(slide="Rodmapa"),
        deck(**{"ppt/slides/slide1.xml": f'<a:t>Roadmap</a:t><a:fld id="{GUID_B}"/>'}),
        deck(
            **{"docProps/core.xml": core("2026-12-15T03:56:30Z", "2026-12-15T03:57:30Z", title="2026-12-15T04:01:33Z")}
        ),
        deck(**{"docProps/app.xml": "<TotalTime>2</TotalTime>"}),
    ):
        assert view({DOC: changed}) != saved


def tiff_exif(saved: bytes, original: bytes) -> bytes:
    """EXIF as GIMP writes it: IFD0 with DateTime (the save time) and a pointer to the Exif IFD's DateTimeOriginal."""
    ifd0 = struct.pack("<H", 2) + struct.pack("<HHII", 0x0132, 2, 20, 38) + struct.pack("<HHII", 0x8769, 4, 1, 58)
    sub = struct.pack("<H", 1) + struct.pack("<HHII", 0x9003, 2, 20, 76) + struct.pack("<I", 0)
    return b"Exif\0\0" + b"II*\0" + struct.pack("<I", 8) + ifd0 + struct.pack("<I", 0) + saved + sub + original


def png_file(pixel=b"\xff\x00\x00", stamp=(2026, 12, 15, 3, 58, 31), **chunks) -> dict:
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    year, month, day, hour, minute, second = stamp
    when = f"{year}:{month:02}:{day:02} {hour:02}:{minute:02}:{second:02}".encode()
    exif = tiff_exif(when + b"\0", chunks.get("original", b"2026:01:02 03:04:05\0"))
    hexed = exif.hex()
    raw = f"\nexif\n    {len(exif)}\n" + "\n".join(hexed[i : i + 72] for i in range(0, len(hexed), 72)) + "\n"
    profile = bytearray(chunks.get("profile", bytes(128)))
    profile[24:36] = struct.pack(">6H", year, month, day, hour, minute, second)
    xmp = (
        f'<rdf:Description xmpMM:DocumentID="gimp:docid:gimp:{second}" xmpMM:InstanceID="xmp.iid:{second}" '
        f'xmpMM:OriginalDocumentID="xmp.did:{second}" GIMP:TimeStamp="17972783{second}" '
        f'{chunks.get("xmp", "")}><stEvt:x stEvt:instanceID="xmp.iid:{second}" stEvt:when="{when.decode()}"/>'
    )
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    data += chunk(b"zTXt", b"Raw profile type exif\x00\x00" + zlib.compress(raw.encode()))
    data += chunk(b"iCCP", b"GIMP built-in sRGB\x00\x00" + zlib.compress(bytes(profile)))
    data += chunk(b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + xmp.encode())
    data += chunk(b"pHYs", chunks.get("phys", bytes(9))) + chunk(b"tIME", struct.pack(">HBBBBB", *stamp))
    data += chunk(b"IDAT", zlib.compress(b"\x00" + pixel)) + chunk(b"IEND", b"")
    return {"base64": base64.b64encode(data).decode()}


def test_a_png_sets_aside_only_gimps_save_time_and_xmp_ids_not_a_photos_capture_date():
    saved = view({DOC: png_file()})
    assert view({DOC: png_file(stamp=(2026, 12, 15, 4, 3, 35))}) == saved
    for changed in (
        png_file(b"\x00\xff\xff"),
        png_file(original=b"2025:06:07 08:09:10\0"),
        png_file(profile=bytes(127) + b"\x01"),
        png_file(xmp='dc:creator="someone"'),
        png_file(phys=b"\x00" * 8 + b"\x01"),
    ):
        assert view({DOC: changed}) != saved


CLOCK = "13441751937070132"


def test_chrome_preferences_set_aside_only_the_fields_chrome_regenerates():
    def prefs(clock, check_time="13441751937070132", **extra):
        site = {"last_modified": clock, "setting": {"lastEngagementTime": float(clock), "rawScore": 3.0}}
        return {
            PREFS: {
                "profile": {
                    "last_engagement_time": clock,
                    "content_settings": {"exceptions": {"site_engagement": {"chrome://settings/,*": site}}},
                },
                "in_product_help": {"session_last_active_time": clock},
                "zerosuggest": {"cachedresults": f"suggestions at {clock}"},
                "browser": {"show_home_button": True, "check_time": check_time},
                **extra,
            },
            XCU: {"/org.openoffice.Setup/Product/LastTimeDonateShown": clock},
        }

    first, second = (view(config=prefs(clock))["config"] for clock in (CLOCK, "13441752243476986"))
    assert first[PREFS] == second[PREFS] and first[XCU] != second[XCU]
    assert first[PREFS]["browser"]["check_time"] == "13441751937070132"
    assert first[PREFS]["profile"]["last_engagement_time"] == de.REGENERATED
    for changed in (
        prefs(CLOCK, check_time="13441752243476986"),
        prefs(CLOCK, bookmark_bar={"show_on_all_tabs": True}),
    ):
        assert view(config=changed)["config"][PREFS] != first[PREFS]
