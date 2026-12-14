"""Desktop evidence bundles: parsing what the guest read, diff and masks by file path and config key, and offline
scoring of a saved pair by a v2 python-reward verifier."""

import json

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


def bundle(kind="start", gate=None, episode=None, **state):
    return Bundle(
        "desktop", kind, de.sources(captured(**state), gate), step=0 if kind == "start" else 3, episode=episode
    )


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
    assert {c.after for c in changes if c.source == "files"} == {"eggs\nmilk\n"}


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
