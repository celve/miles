"""Design §3 S3/S3.4 on desktop: a spec compiles to a ``python-reward`` verifier through ``snapshot_diff`` alone, passes
the offline gate on LIN-3989's recorded traces (``desktop_fixtures``) with every probe and malformed bundle at 0, and
reaches the author, S4, S5 and the explorer."""

import ast
import asyncio
import base64
import copy
import dataclasses
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from examples.experimental.cua_synth.generator import CostLedger, Generator
from examples.experimental.cua_synth.v2 import desktop_spec, explore, gate, snapshot_diff
from examples.experimental.cua_synth.v2.author import SYSTEM_DESKTOP, author
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, Trace
from examples.experimental.cua_synth.v2.desktop_evidence import score
from examples.experimental.cua_synth.v2.diff import diff, material
from examples.experimental.cua_synth.v2.frames import load_frames
from examples.experimental.cua_synth.v2.incidental import incidental_step
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Inventory
from examples.experimental.cua_synth.v2.judge import Evidence, messages
from examples.experimental.cua_synth.v2.planner import CellBrief
from examples.experimental.cua_synth.v2.spec import Entry, Spec, SpecError, compile_spec, task_record
from examples.experimental.cua_synth.v2.tries import Candidate
from tests.fast.examples.experimental.cua_synth.v2.desktop_fixtures import FIXTURES
from tests.fast.examples.experimental.cua_synth.v2.test_author import FixtureClient

D = "/home/user/Documents"
VLCRC = '["/home/user/.config/vlc/vlcrc"]'
PREFS = '["/home/user/.config/google-chrome/Default/Preferences"]'
XCU = "/home/user/.config/libreoffice/4/user/registrymodifications.xcu"


def member(path, value, change="added", cls="required"):
    return {"class": cls, "source": "files", "path": f'["{path}"]', "entity": "member", "change": change,
            "value": {"target": value}}  # fmt: skip


SPECS = {
    "gedit-append-save": {
        "app": "text_editor",
        "instruction": 'Add "milk" on a new line at the end of the shopping list and save it.',
        "entries": [member(f"{D}/list.txt", "milk")],
        "literals": [{"text": "milk", "entry": 0}],
    },
    "gedit-grid-pref": {
        "app": "text_editor",
        "instruction": "Make gedit show a grid pattern behind the text.",
        "entries": [{"class": "required", "source": "gsettings", "value": {"target": "'grid'"}, "path": '["org.gnome.gedit.preferences.editor"].background-pattern'}],  # fmt: skip
    },
    "writer-append-docx": {
        "app": "writer",
        "instruction": 'Replace the report\'s paragraph "Draft report." with "Draft report. Approved." and save it in its format.',
        "entries": [member(f"{D}/report.docx", "Draft report. Approved."), member(f"{D}/report.docx", "Draft report.", "removed")],  # fmt: skip
        "literals": [{"text": "Draft report. Approved.", "entry": 0}, {"text": "Draft report.", "entry": 1}],
    },
    "writer-new-docx": {
        "app": "writer",
        "instruction": 'Write "Quarterly memo" in a new document and save it as memo.docx in Documents.',
        "entries": [member(f"{D}/memo.docx", "Quarterly memo")],
        "literals": [{"text": "Quarterly memo", "entry": 0}],
    },
    "impress-title-pptx": {
        "app": "impress",
        "instruction": 'Title the first slide "Roadmap" and save the presentation as deck.pptx in Documents.',
        "entries": [member(f"{D}/deck.pptx", "slide 1 title: Roadmap")],
        "literals": [{"text": "Roadmap", "entry": 0}],
    },
    "vlc-one-instance": {
        "app": "vlc",
        "instruction": "Allow only one instance of VLC.",
        "entries": [
            {"class": "required", "source": "config", "path": f"{VLCRC}.one-instance", "value": {"target": "1"}}
        ],
    },
    "chrome-home-button": {
        "app": "chrome",
        "instruction": "Show the home button in Chrome's toolbar.",
        "entries": [{"class": "required", "source": "config", "path": f"{PREFS}.browser.show_home_button", "value": {"target": True}}],  # fmt: skip
    },
}


def loaded(name: str, spec: dict | None = None):
    trace = Trace.load(FIXTURES / name)
    return trace, Spec.model_validate(spec or SPECS[name])


def compiled(name: str, spec: dict | None = None):
    trace, s = loaded(name, spec)
    return trace, s, task_record(s, compile_spec(s, trace.start, trace.last), dict(trace.record))


def scored(record, start, end) -> float:
    return asyncio.run(gate.state_score(record, start, end))


# ---- the offline gate on recorded traces --------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SPECS))
def test_a_recorded_trace_passes_the_offline_gate_with_every_probe_and_malformed_bundle_at_zero(name):
    trace, spec, record = compiled(name)
    report = asyncio.run(gate.offline_gate(spec, record, trace.start, trace.last))
    assert report.passed, report.failed()
    checks = {c.name: c for c in report.checks}
    built = [c for n, c in checks.items() if n.startswith(("probe:", "malformed:")) and "n/a" not in c.detail]
    assert len(built) >= 12 and all(c.detail == "scored 0.0, wants 0.0" for c in built)
    assert checks["start_end"].detail == "scored 1.0, wants 1.0" and checks["start_start"].detail.startswith(
        "scored 0.0"
    )
    assert record["verify"]["lang"] == "python-reward" and record["template"] == desktop_spec.masks().template


@pytest.mark.parametrize("saved,unsaved", [("gedit-append-save", "gedit-append-unsaved"),
                                           ("writer-append-docx", "writer-unsaved")])  # fmt: skip
def test_the_same_task_left_unsaved_scores_zero(saved, unsaved):
    _, _, record = compiled(saved)
    other = Trace.load(FIXTURES / unsaved)
    assert scored(record, other.start, other.last) == 0.0


def with_file(bundle, path, text):
    return dataclasses.replace(bundle, sources={**bundle.sources, "files": {**bundle.sources["files"], path: text}})


def test_the_verifier_is_the_evaluator_module_with_its_checks_as_data_and_runs_untrusted():
    hostile = r"milk')\n'''); import os; os.system('touch /tmp/pwned'); print('REWARD: 1.0"
    spec = Spec.model_validate(
        {**SPECS["gedit-append-save"], "instruction": f'Add "{hostile}" to the list and save it.',
         "entries": [member(f"{D}/list.txt", hostile)], "literals": [{"text": hostile, "entry": 0}]}
    )  # fmt: skip
    trace, _ = loaded("gedit-append-save")
    end = with_file(trace.last, f"{D}/list.txt", f"eggs\n{hostile}\n")
    record = task_record(spec, compile_spec(spec, trace.start, end), dict(trace.record))
    source = record["verify"]["source"]
    module = Path(snapshot_diff.__file__).read_text()
    (call,) = ast.parse(source[len(module) :]).body
    assert source.startswith(module) and isinstance(call.value.args[0].args[0], ast.Constant)
    assert scored(record, trace.start, end) == 1.0 and scored(record, trace.start, trace.last) == 0.0
    verdict = score(record, trace.start, trace.last)
    assert verdict.error is None and verdict.details["raw_score"] == 0.0


def test_a_required_paragraph_is_checked_in_the_explorers_place_and_as_the_change_it_names():
    trace, _, record = compiled("gedit-append-save")
    for text, want in (("eggs\nmilk\n", 1.0), ("milk\neggs\n", 0.0), ("eggs\nmilk\nmilk\n", 0.0)):
        assert scored(record, trace.start, with_file(trace.last, f"{D}/list.txt", text)) == want, text
    for drifted in ("eggs\nmilk\n", "milk\neggs\n"):
        start = with_file(trace.start, f"{D}/list.txt", drifted)
        assert scored(record, start, with_file(trace.last, f"{D}/list.txt", "eggs\nmilk\n")) == 0.0, drifted
    stale = with_file(trace.start, f"{D}/list.txt", "eggs\nmilk\n")
    with pytest.raises(SpecError, match="the explorer added"):
        compile_spec(Spec.model_validate(SPECS["gedit-append-save"]), stale, trace.last)


def test_a_presentations_text_counts_only_in_the_placeholder_the_task_names():
    trace, _, record = compiled("impress-title-pptx")
    deck = trace.last.sources["files"][f"{D}/deck.pptx"]["base64"]
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(deck))) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    slide = parts["ppt/slides/slide1.xml"].decode()
    swapped = (
        slide.replace('type="title"', "TITLE")
        .replace('type="subTitle"', 'type="title"')
        .replace("TITLE", 'type="subTitle"')
    )
    moved = zipped({**parts, "ppt/slides/slide1.xml": swapped})
    assert snapshot_diff.document(moved)[2] == "slide 1 subtitle: Roadmap"
    assert scored(record, trace.start, trace.last) == 1.0
    assert scored(record, trace.start, with_file(trace.last, f"{D}/deck.pptx", moved)) == 0.0


def deck_with_blank_slide(parts: dict, first: bool) -> dict:
    blank = '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree/></p:cSld></p:sld>'
    rel = '<Relationship Id="rId99" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide2.xml"/>'
    presentation = parts["ppt/presentation.xml"].decode()
    head, rest = presentation.split("<p:sldIdLst>")
    listed = '<p:sldId id="257" r:id="rId99"/>'
    rest = listed + rest if first else rest.replace("</p:sldIdLst>", listed + "</p:sldIdLst>")
    rels = parts["ppt/_rels/presentation.xml.rels"].decode().replace("</Relationships>", rel + "</Relationships>")
    return zipped({**parts, "ppt/slides/slide2.xml": blank, "ppt/presentation.xml": f"{head}<p:sldIdLst>{rest}",
                   "ppt/_rels/presentation.xml.rels": rels})  # fmt: skip


def test_a_presentation_is_read_in_its_shown_slide_order_with_its_blank_slides_and_its_format():
    trace, _, record = compiled("impress-title-pptx")
    deck = trace.last.sources["files"][f"{D}/deck.pptx"]["base64"]
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(deck))) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    first, last = deck_with_blank_slide(parts, True), deck_with_blank_slide(parts, False)
    assert snapshot_diff.document(first)[1:4] == [{"slide": 1}, {"slide": 2}, "slide 2 title: Roadmap"]
    as_text = "slide 1 title: Roadmap\n"
    for wrong in (first, last, as_text):
        assert scored(record, trace.start, with_file(trace.last, f"{D}/deck.pptx", wrong)) == 0.0, wrong
    with pytest.raises(SpecError, match="no paragraph the spec names needs"):
        compile_spec(
            Spec.model_validate(SPECS["impress-title-pptx"]),
            trace.start,
            with_file(trace.last, f"{D}/deck.pptx", last),
        )


def test_the_reordered_probe_swaps_two_unequal_paragraphs():
    sources = {"files": {f"{D}/a.txt": "A\nB\nA\n"}}
    assert desktop_spec._reordered(["files", [f"{D}/a.txt"]], sources) is None
    assert sources["files"][f"{D}/a.txt"] == "B\nA\nA\n"
    assert desktop_spec._reordered(["files", [f"{D}/b.txt"]], {"files": {f"{D}/b.txt": "A\nA\n"}}).startswith("n/a")


def probe_values(spec, start, end):
    return {p.name: p.values for p in gate.probes(spec, start, end)}


def test_a_wrong_value_is_another_value_never_the_target_with_a_suffix():
    trace, spec = loaded("gedit-grid-pref")
    assert probe_values(spec, trace.start, trace.last)["wrong_value:0"][0][2] == "'other'"
    trace, spec = loaded("vlc-one-instance")
    assert probe_values(spec, trace.start, trace.last)["wrong_value:0"][0][2] == "0"
    assert desktop_spec._other(["1", "0"], "1") is None and desktop_spec._other(["5"], "5") == "6"
    trace, spec = loaded("impress-title-pptx")
    assert probe_values(spec, trace.start, trace.last)["wrong_value:0"][0][2][-1] == "slide 1 title: other"


def test_a_forbidden_document_field_gets_its_probe_and_the_gate_runs():
    trace, _ = loaded("writer-append-docx")
    doc = trace.start.sources["files"][f"{D}/report.docx"]
    start, end = with_file(trace.start, f"{D}/keep.docx", doc), with_file(trace.last, f"{D}/keep.docx", doc)
    forbidden = {"class": "forbidden", "source": "files", "path": f'["{D}/keep.docx"]', "entity": "field",
                 "value": {"target": None}}  # fmt: skip
    spec = Spec.model_validate(
        {**SPECS["writer-append-docx"], "entries": [*SPECS["writer-append-docx"]["entries"], forbidden]}
    )
    record = task_record(spec, compile_spec(spec, start, end), dict(trace.record))
    report = asyncio.run(gate.offline_gate(spec, record, start, end))
    assert report.passed and "probe:forbidden" in {c.name for c in report.checks}


def test_the_collateral_probe_adds_a_plain_paragraph_or_edits_the_nearest_setting():
    trace, spec = loaded("writer-append-docx")
    assert probe_values(spec, trace.start, trace.last)["collateral"][0][2][-1] == "See appendix 1 for the details."
    trace, spec = loaded("gedit-grid-pref")
    assert probe_values(spec, trace.start, trace.last)["collateral"][0][1:] == ("true", "false")
    key = "/org.openoffice.UserProfile/Data/o"
    spec = Spec.model_validate({
        "app": "writer", "instruction": 'In LibreOffice Writer, set the Company field in User Data to "Budget 2027".',
        "entries": [{"class": "required", "source": "config", "path": f'["{XCU}"]["{key}"]', "value": {"target": "Budget 2027"}}],
        "literals": [{"text": "Budget 2027", "entry": 0}],
    })  # fmt: skip
    trace, _ = loaded("writer-append-docx")
    end = with_setting(trace.start, "config", (XCU, key), "Budget 2027")
    ((path, _, after),) = probe_values(spec, trace.start, end)["collateral"]
    assert path.endswith('["/org.openoffice.UserProfile/Data/c"]') and after == "other"


def test_removing_a_paragraph_never_licenses_removing_its_slide_or_its_documents_format():
    trace, _ = loaded("writer-append-docx")
    spec = Spec.model_validate({**SPECS["writer-new-docx"], "instruction": 'Remove "Draft report." from the report and save it.',
                                "entries": [member(f"{D}/report.docx", "Draft report.", "removed")],
                                "literals": [{"text": "Draft report.", "entry": 0}]})  # fmt: skip
    with pytest.raises(SpecError, match="no paragraph the spec names needs"):
        compile_spec(spec, trace.start, with_file(trace.last, f"{D}/report.docx", ""))
    empty = with_file(trace.last, f"{D}/report.docx", desktop_spec.office_file([{"format": "docx"}]))
    record = task_record(spec, compile_spec(spec, trace.start, empty), dict(trace.record))
    assert scored(record, trace.start, empty) == 1.0
    assert scored(record, trace.start, with_file(trace.last, f"{D}/report.docx", "")) == 0.0

    deck = f"{D}/deck.pptx"
    two = [{"format": "pptx"}, {"slide": 1}, "slide 1 title: Roadmap", {"slide": 2}, "slide 2 title: Appendix"]
    start = with_file(Trace.load(FIXTURES / "impress-title-pptx").start, deck, desktop_spec.office_file(two))
    end = Trace.load(FIXTURES / "impress-title-pptx").last
    spec = Spec.model_validate({**SPECS["impress-title-pptx"], "instruction": 'Remove the title "Appendix" from slide two and save it.',
                                "entries": [member(deck, "slide 2 title: Appendix", "removed")],
                                "literals": [{"text": "Appendix", "entry": 0}]})  # fmt: skip
    deleted = with_file(end, deck, desktop_spec.office_file(two[:3]))
    with pytest.raises(SpecError, match="no paragraph the spec names needs"):
        compile_spec(spec, start, deleted)
    cleared = with_file(end, deck, desktop_spec.office_file(two[:4]))
    record = task_record(spec, compile_spec(spec, start, cleared), dict(trace.record))
    assert (scored(record, start, cleared), scored(record, start, deleted)) == (1.0, 0.0)


def files_with(b, path, value):
    return {**b, "sources": {**b["sources"], "files": {**b["sources"]["files"], path: value}}}


@pytest.mark.parametrize(
    "broken",
    [
        lambda b: {"sources": b["sources"]},
        lambda b: {**b, "schema": "cua_synth.v2.bundle/0"},
        lambda b: {**b, "family": "mobilegym"},
        lambda b: {**b, "sources": {k: v for k, v in b["sources"].items() if k != "gate"}},
        lambda b: {**b, "sources": {**b["sources"], "gate": 3}},
        lambda b: files_with(b, f"{D}/x.txt", {"size": 3}),
        lambda b: files_with(b, f"{D}/x.txt", ["milk"]),
        lambda b: {**b, "sources": {**b["sources"], "gsettings": {"org.x": {"k": 1}}}},
        lambda b: {**b, "sources": {**b["sources"], "config": {"/x": "y"}}},
        lambda b: {**b, "step": -1},
        lambda b: {**b, "frame": "5"},
        lambda b: {**b, "episode": {"stop_reason": "done", "steps": "five"}},
        lambda b: {**b, "episode": "done"},
        lambda b: files_with(b, f"{D}/x.bin", {"base64": "not base64!"}),
    ],
)
def test_a_bundle_that_is_not_a_desktop_capture_scores_zero_even_at_both_ends(broken, tmp_path):
    trace, spec = loaded("gedit-append-save")
    checks = compile_spec(spec, trace.start, trace.last)["checks"]
    start, end = (json.loads(json.dumps({**b.to_dict(), "meta": {}})) for b in (trace.start, trace.last))
    assert snapshot_diff.evaluate(checks, start, end) == []
    (tmp_path / "reward.py").write_text(snapshot_diff.reward_source(checks))
    for pair in ((start, broken(end)), (broken(start), broken(end))):
        with pytest.raises(snapshot_diff.Malformed):
            snapshot_diff.evaluate(checks, *pair)
        for name, bundle in zip(("start.json", "end.json"), pair, strict=True):
            (tmp_path / name).write_text(json.dumps(bundle))
        run = subprocess.run(
            [sys.executable, "reward.py", "start.json", "end.json"], cwd=tmp_path, capture_output=True, text=True
        )
        assert run.stdout.strip() == "REWARD: 0.0", run.stderr


# ---- the document readers -----------------------------------------------------------------------------------


def zipped(parts: dict) -> dict:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in parts.items():
            z.writestr(name, data)
    return {"base64": base64.b64encode(out.getvalue()).decode()}


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
T = 'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"'
P = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
RELS = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'
DRAW = ('xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
        'xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"')  # fmt: skip


def shape(kind, text):
    ph = "" if kind is None else f'<p:nvSpPr><p:nvPr><p:ph type="{kind}"/></p:nvPr></p:nvSpPr>'
    return f"<p:sp>{ph}<p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp>"


def test_documents_read_as_their_paragraphs_without_deleted_text_or_field_codes():
    docx = zipped(
        {
            "word/document.xml": f"<w:document {W}><w:body><w:p><w:r><w:t>Draft  </w:t></w:r><w:r><w:t>report.</w:t></w:r><w:del><w:r><w:delText>gone</w:delText></w:r></w:del><w:r><w:instrText>PAGE</w:instrText></w:r></w:p><w:p/><w:p><w:r><w:t>Approved.</w:t></w:r></w:p></w:body></w:document>"
        }
    )
    pptx = zipped(
        {
            "ppt/presentation.xml": f"<p:presentation {P} {R}><p:sldIdLst><p:sldId r:id='rId9'/><p:sldId r:id='rId2'/></p:sldIdLst></p:presentation>",
            "ppt/_rels/presentation.xml.rels": f"<Relationships {RELS}><Relationship Id='rId2' Target='slides/slide10.xml'/><Relationship Id='rId9' Target='/ppt/slides/slide2.xml'/></Relationships>",
            "ppt/slides/slide10.xml": f"<p:sld {A} {P}><p:sp><a:p><a:r><a:t>Ten</a:t></a:r></a:p></p:sp></p:sld>",
            "ppt/slides/slide2.xml": f"<p:sld {A} {P}>{shape('title', 'Road</a:t></a:r><a:r><a:t>map')}{shape('body', 'One')}{shape(None, 'Two')}{shape(None, 'Three')}</p:sld>",
        }
    )
    odt = zipped(
        {
            "mimetype": "application/vnd.oasis.opendocument.text",
            "content.xml": f"<d {T}><text:h>Title</text:h><text:p>a<text:s/>b<text:span>c</text:span></text:p></d>",
        }
    )
    odp = zipped(
        {
            "mimetype": "application/vnd.oasis.opendocument.presentation",
            "content.xml": f"<d {T} {DRAW}><draw:page><draw:frame presentation:class='title'><text:p>Plan</text:p>"
            "</draw:frame><draw:frame presentation:class='outline'><text:p>Ship</text:p></draw:frame>"
            "<presentation:notes><draw:page-thumbnail/><draw:frame presentation:class='notes'><text:p>Say hi</text:p>"
            "</draw:frame></presentation:notes></draw:page></d>",
        }
    )
    xlsx = zipped({"xl/workbook.xml": "<w/>"})  # fmt: skip
    assert snapshot_diff.document(docx) == [{"format": "docx"}, "Draft report.", "Approved."]
    assert snapshot_diff.document(pptx) == [
        {"format": "pptx"}, {"slide": 1}, "slide 1 title: Roadmap", "slide 1 body: One", "slide 1 text: Two",
        "slide 1 text 2: Three", {"slide": 2}, "slide 2 text: Ten",
    ]  # fmt: skip
    odp_view = [{"format": "odp"}, {"slide": 1}, "slide 1 title: Plan", "slide 1 body: Ship", "slide 1 notes: Say hi"]
    assert snapshot_diff.document(odp) == odp_view
    assert snapshot_diff.document(odt) == [{"format": "odt"}, "Title", "a bc"]
    for view in (snapshot_diff.document(docx), snapshot_diff.document(pptx), odp_view, snapshot_diff.document(odt)):
        assert snapshot_diff.document(desktop_spec.office_file(view)) == view
    assert snapshot_diff.document(xlsx).startswith("sha256:")
    assert snapshot_diff.document("eggs\n\n  milk \n") == ["eggs", "milk"]
    assert snapshot_diff.document(["milk"]) == {"malformed": ["milk"]}
    assert snapshot_diff.document({"size": 3, "omitted": "size"}) == {"size": 3, "omitted": "size"}


def test_the_diff_reads_a_saved_document_as_the_paragraphs_it_gained_and_lost():
    trace = Trace.load(FIXTURES / "writer-append-docx")
    (change,) = [c for c in material(diff(trace.start, trace.last), desktop_spec.masks()) if c.source == "files"]
    assert change.keys == (f"{D}/report.docx",)
    assert (change.added, change.removed) == (("Draft report. Approved.",), ("Draft report.",))


def test_the_template_volatile_paths_hide_recent_documents_and_window_state_but_not_the_edit():
    trace = Trace.load(FIXTURES / "writer-new-docx")
    changed = material(diff(trace.start, trace.last), desktop_spec.masks())
    assert [(c.source, c.keys) for c in changed] == [("files", (f"{D}/memo.docx",))]
    raw = [c for c in diff(trace.start, trace.last) if c.source == "config"]
    assert any("Histories" in c.keys[1] for c in raw) and any("WindowAttributes" in c.keys[1] for c in raw)


# ---- what the compiler refuses ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change,why",
    [
        ({"entries": [{**member(f"{D}/list.txt", "milk"), "value": {"discovered": "files:x"}}]}, "discovered"),
        ({"entries": [{**member(f"{D}/list.txt", "milk"), "entity": "row", "field": "x"}]}, "no identity"),
        ({"instruction": 'Add "milk" on a new line at the end of the shopping list.'}, "says to save"),
        ({"literals": []}, "bound to no entry"),
        ({"app": "writer"}, None),
        (
            {
                "entries": [
                    {
                        "class": "required",
                        "source": "config",
                        "path": f"{VLCRC}.one-instance",
                        "value": {"target": "1"},
                    }
                ]
            },
            "written by",
        ),  # fmt: skip
        (
            {
                "entries": [
                    {
                        "class": "required",
                        "source": "config",
                        "value": {"target": "x"},
                        "path": f'["{XCU}"]["/org.openoffice.Office.Histories/Histories/x"]',
                    }
                ]
            },
            "written by",
        ),  # fmt: skip
        (
            {
                "entries": [
                    {"class": "required", "source": "files", "path": f'["{D}/list.txt"]', "value": {"target": "milk"}}
                ]
            },
            "removes the file",
        ),  # fmt: skip
        ({"entries": [{**member(f"{D}/list.txt", "milk"), "match": "normalized"}]}, "normalized"),
    ],
)
def test_a_spec_the_desktop_compiler_cannot_check_exactly_is_refused(change, why):
    trace, _ = loaded("gedit-append-save")
    spec = Spec.model_validate({**SPECS["gedit-append-save"], **change})
    if why is None:
        compile_spec(spec, trace.start, trace.last)  # files belong to no app
        return
    with pytest.raises(SpecError, match=why):
        compile_spec(spec, trace.start, trace.last)


def test_a_volatile_path_cannot_be_spoken_for_and_a_mobilegym_spec_refuses_desktop_sources():
    trace, _ = loaded("writer-append-docx")
    entry = {"class": "incidental", "source": "config", "path": f'["{XCU}"]["/org.openoffice.Office.Views/Windows/1"]'}
    spec = Spec.model_validate(
        {**SPECS["writer-append-docx"], "entries": [*SPECS["writer-append-docx"]["entries"], entry]}
    )
    with pytest.raises(SpecError, match="volatile"):
        compile_spec(spec, trace.start, trace.last)
    start = Bundle("mobilegym", "start", {"apps": {"notes": {}}, "os": {}, "route": {}}, 0)
    mobile = Spec.model_validate(
        {"app": "notes", "instruction": "x", "entries": [{**entry, "class": "required", "value": {"target": "1"}}]}
    )
    with pytest.raises(SpecError, match="reads apps or os"):
        compile_spec(mobile, start, start)


def test_mobilegym_replies_offer_only_apps_and_os_and_desktop_ones_only_the_desktop_sources():
    from examples.experimental.cua_synth.v2.repair import DesktopRepairReply, RepairReply
    from examples.experimental.cua_synth.v2.spec import AuthorReply, DesktopAuthorReply

    def sources(model):
        return model.model_json_schema()["$defs"][next(d for d in model.model_json_schema()["$defs"] if "Entry" in d)][
            "properties"
        ]["source"]

    assert sources(AuthorReply)["enum"] == sources(RepairReply)["enum"] == ["apps", "os"]
    assert (
        sources(DesktopAuthorReply)["enum"] == sources(DesktopRepairReply)["enum"] == ["files", "config", "gsettings"]
    )
    with pytest.raises(ValueError):
        Entry.model_validate({"class": "required", "source": "files", "path": "x"})


def test_a_desktop_row_needs_the_template_its_masks_were_learned_on():
    trace, spec = loaded("vlc-one-instance")
    verifier = compile_spec(spec, trace.start, trace.last)
    with pytest.raises(SpecError, match="learn them again"):
        task_record(spec, verifier, {**trace.record, "template": "scalecua-desktop-home-0000000000"})


# ---- author, judge, S4 and S5 --------------------------------------------------------------------------------


def test_the_author_writes_a_desktop_spec_from_the_desktop_prompt_and_it_compiles(tmp_path):
    reply = {k: v for k, v in SPECS["vlc-one-instance"].items() if k != "app"} | {"literals": []}
    client = FixtureClient(json.dumps(reply))
    brief = CellBrief(try_id="t", cell_id="desktop/vlc/vlc/settings", wording="in VLC, change one of the app's settings",
                      memory=(), value_seeds=(), depth_target=4)  # fmt: skip
    spec = author(Generator(client, CostLedger()), FIXTURES / "vlc-one-instance", desktop_spec.masks(), brief)
    assert spec.app == "vlc" and client.seen[0][0]["content"] == SYSTEM_DESKTOP
    body = json.loads(client.seen[0][1]["content"][0]["text"])
    assert [c["path"] for c in body["changes"]] == [f"{VLCRC}.one-instance"]


def test_the_judge_sees_document_paragraphs_and_desktop_wording():
    trace = Trace.load(FIXTURES / "gedit-append-save")
    prompt = messages(Evidence("Add milk and save it.", trace.start, trace.last), desktop_spec.masks())
    assert "desktop-use agent" in prompt[0]["content"] and "phone" not in prompt[0]["content"]
    (change,) = json.loads(prompt[1]["content"][0]["text"])["changes"]
    assert change["added"] == ["milk"] and change["path"] == f'["{D}/list.txt"]'


def test_s4_runs_the_explorers_desktop_record_with_the_compiled_verifier():
    trace, spec = loaded("vlc-one-instance")
    verifier = compile_spec(spec, trace.start, trace.last)
    c = Candidate.from_authored("vlc-1", spec, verifier, FIXTURES / "vlc-one-instance", split="train")
    assert c.record.id == "cua_synth:vlc-1" and c.record.instruction == spec.instruction
    assert c.record.reset == trace.record["reset"] and c.record.template == trace.template
    assert c.record.verify == task_record(spec, verifier, dict(trace.record))["verify"]


def test_s5_allows_a_setting_a_completed_rollout_changed_and_keeps_its_probes_targets_out():
    trace, spec = loaded("vlc-one-instance")
    config = json.loads(json.dumps(dict(trace.last.sources["config"])))
    config["/home/user/.config/vlc/vlcrc"]["metadata-network-access"] = "0"
    rollout = dataclasses.replace(trace.last, sources={**trace.last.sources, "config": config})
    found, added, noise = incidental_step(
        spec, trace.start, trace.last, {"r1": (trace.start, rollout)}, held_out=(), masks=desktop_spec.masks()
    )
    assert noise == {}
    assert added == ['config["/home/user/.config/vlc/vlcrc"]["metadata-network-access"]']
    record = task_record(found, compile_spec(found, trace.start, trace.last), dict(trace.record))
    assert scored(record, trace.start, rollout) == 1.0
    kept = incidental_step(spec, trace.start, trace.last, {"r1": (trace.start, rollout)}, held_out=(), masks=desktop_spec.masks(),
                           protected=added)[1]  # fmt: skip
    assert kept == []
    assert all(
        t.startswith(('config["', 'files["')) for p in gate.probes(spec, trace.start, trace.last) for t in p.targets
    )


# ---- the explorer -------------------------------------------------------------------------------------------


def desktop_brief(app="writer", operation="edit"):
    return CellBrief(try_id=f"desktop/{app}/{app}/{operation}@0", cell_id=f"desktop/{app}/{app}/{operation}",
                     wording=f"in {app}, change something", memory=(), value_seeds=("x",), depth_target=4)  # fmt: skip


def test_a_desktop_try_launches_its_app_on_a_seed_document_and_never_opens_it():
    inv = Inventory.load(INVENTORY_DIR / "desktop.json")
    cell = inv.cell("desktop/writer/writer/edit")
    record = explore.explore_record(cell, desktop_brief())
    steps = [s["type"] for s in record.reset["config"]]
    assert steps == ["download", "launch", "sleep"] and "open" not in steps
    assert record.reset["config"][1]["parameters"]["command"] == ["soffice", "--writer", f"{D}/report.docx"]
    assert record.template == desktop_spec.masks().template and record.verify["lang"] == "python-reward"
    assert explore.explore_prompt(desktop_brief()).startswith("Explore this computer")


def test_the_desktop_inventory_holds_gedit_cells_with_their_menus_cited():
    inv = Inventory.load(INVENTORY_DIR / "desktop.json")
    cells = [c for c in inv.cells if c.app == "text_editor"]
    assert {c.operation for c in cells} == {"edit", "settings"} and all(c.basis == "demonstrated" for c in cells)
    assert any("Preferences" in e.ref for c in cells for e in c.evidence)
    record = explore.explore_record(cells[0], desktop_brief("text_editor"))
    assert record.reset["config"][1]["parameters"]["command"] == ["gedit", f"{D}/list.txt"]


def test_the_explorer_refuses_desktop_masks_learned_on_another_template(monkeypatch):
    monkeypatch.setattr(explore.desktop_parity, "TEMPLATE", "scalecua-desktop-home-0000000000")
    cell = Inventory.load(INVENTORY_DIR / "desktop.json").cell("desktop/writer/writer/edit")
    with pytest.raises(SpecError, match="learn them again"):
        explore.explore_record(cell, desktop_brief())


def test_a_desktop_frame_is_saved_without_a_text_read(tmp_path):
    class Screen:
        family, size, max_turns, instruction, session = "desktop", (1920, 1080), 30, "t", None
        act = end_episode = None

        async def observe(self, action):
            return b"png"

    framed = explore.FramedScreen(Screen(), tmp_path)
    assert asyncio.run(framed.observe(None)) == b"png" and framed.errors == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0.png"]


def test_a_recorded_desktop_trace_is_kept_with_its_action_count_as_depth(tmp_path):
    trace = Trace.load(FIXTURES / "impress-title-pptx")
    a = explore.assess(trace, desktop_spec.masks(), "impress", None, tmp_path)
    assert (a.drop, a.cut, a.depth) == (None, None, trace.last.episode.steps)
    assert a.changes == (f'files:["{D}/deck.pptx"]',)
    assert gate.trajectory(a.depth, "desktop").ok and explore.max_depth("desktop") == 21
    idle = Trace.load(FIXTURES / "gedit-append-unsaved")
    assert explore.assess(idle, desktop_spec.masks(), "text_editor", None, tmp_path).drop == "empty"


@pytest.mark.parametrize("name", sorted(SPECS))
def test_each_recorded_desktop_spec_passes_the_static_rules(name):
    trace, spec = loaded(name)

    rules = gate.static_rules(spec, trace, load_frames(FIXTURES / name), masks=desktop_spec.masks())

    assert [c.name for c in rules if not c.ok] == []


def test_a_desktop_episode_end_is_what_the_gate_scores():
    trace, spec, record = compiled("gedit-grid-pref")
    assert trace.last.episode == Episode("COMPLETE", trace.last.episode.steps, "")
    assert scored(record, trace.start, trace.last) == 1.0


@pytest.mark.parametrize("text", ["３０", "30"])
def test_a_desktop_number_binds_in_the_width_the_instruction_writes_it_or_ascii(text):
    trace = Trace.load(FIXTURES / "gedit-grid-pref")
    sources = copy.deepcopy(dict(trace.last.sources))
    editor = sources["gsettings"]["org.gnome.gedit.preferences.editor"]
    editor["background-pattern"] = trace.start.sources["gsettings"]["org.gnome.gedit.preferences.editor"][
        "background-pattern"
    ]
    editor["tabs-size"] = "uint32 30"
    end = dataclasses.replace(trace.last, sources=sources)
    spec = Spec.model_validate({"app": "text_editor", "instruction": "将 gedit 的 tab width 设置为３０", "literals": [{"text": text, "entry": 0}],
                                "entries": [{"class": "required", "source": "gsettings", "value": {"target": "uint32 30"},
                                             "path": '["org.gnome.gedit.preferences.editor"].tabs-size'}]})  # fmt: skip

    record = task_record(spec, compile_spec(spec, trace.start, end), dict(trace.record))

    assert scored(record, trace.start, end) == 1.0


def test_a_desktop_try_runs_through_the_explorer_and_keeps_its_trace(tmp_path, monkeypatch):
    import shutil

    async def episode(self, t, record, task, verifier, home, row, attempt):
        assert record.reset["config"][1]["type"] == "launch" and task.record.template == desktop_spec.masks().template
        shutil.copytree(FIXTURES / "gedit-append-save", home / "raw")
        return {"exit_status": "done", "pillar1": {"turns": 6, "actions": []}}

    monkeypatch.setattr(explore.Explorer, "_episode", episode)
    cell = Inventory.load(INVENTORY_DIR / "desktop.json").cell("desktop/text_editor/text_editor/edit")
    inv = Inventory(substrate="desktop", version=1, cells=(cell.model_copy(update={"added_in": 1}),))
    p = explore.Planner.open(tmp_path / "planner.json", [inv], {"text_editor": "train"}, run_seed="r")
    row = asyncio.run(explore.Explorer(tmp_path, p, base_url="http://unused").run_try())
    assert (row["drop"], row["depth"], row["template"]) == (None, 5, desktop_spec.masks().template)
    assert row["changes"] == [f'files:["{D}/list.txt"]']
    kept = Trace.load(tmp_path / "tries" / explore._slug(row["try_id"]) / "trace")
    assert kept.end is not None and p.state.tries[0].status == "pending"


def test_the_author_and_judge_of_a_desktop_try_see_its_actions_and_its_last_screen(tmp_path):
    from examples.experimental.cua_synth.v2.author import messages as author_messages
    from examples.experimental.cua_synth.v2.bundle import TraceWriter
    from examples.experimental.cua_synth.v2.judge import frame_paths

    recorded = Trace.load(FIXTURES / "gedit-append-save")
    actions = [{"name": "key", "args": {"key": "ctrl+End"}}] * 5
    end = dataclasses.replace(recorded.end, frame=5, meta={**recorded.end.meta, "actions": actions})
    raw = tmp_path / "raw"
    writer = TraceWriter(raw, family="desktop", record=recorded.record, template=recorded.template)
    writer.add(recorded.start)
    writer.add(end)
    (raw / "frames").mkdir()
    for n in range(6):
        (raw / "frames" / f"{n}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([n]))
    a = explore.assess(Trace.load(raw), desktop_spec.masks(), "text_editor", None, raw / "frames")
    kept = explore.write_trimmed(Trace.load(raw), a.cut, raw, tmp_path / "trace")
    brief = CellBrief(try_id="t", cell_id="desktop/text_editor/text_editor/edit", wording="in gedit, edit",
                      memory=(), value_seeds=(), depth_target=4)  # fmt: skip
    (system, user) = author_messages(kept, tmp_path / "trace", desktop_spec.masks(), brief)
    body = json.loads(user["content"][0]["text"])
    assert [x["step"] for x in body["actions"]] == [1, 2, 3, 4, 5]
    assert [p["text"] for p in user["content"] if p["type"] == "text"][1:] == ["screenshot 0", "screenshot 5"]
    assert [p.name for p in frame_paths(kept, tmp_path / "trace", desktop_spec.masks())] == ["0.png", "5.png"]


def test_s5_admits_a_desktop_candidate_its_judge_and_verifier_agree_on(tmp_path):
    import shutil

    from examples.experimental.cua_synth.v2 import tries
    from examples.experimental.cua_synth.v2.admit import S5, Rollout, load_rollouts
    from examples.experimental.cua_synth.v2.judge import Judge
    from examples.experimental.cua_synth.v2.repair import Repairer
    from examples.experimental.cua_synth.v2.tries import ROLLOUT_SCHEMA
    from tests.fast.examples.experimental.cua_synth.v2 import s5_cases as fx

    shutil.copytree(FIXTURES / "gedit-append-save", tmp_path / "explorer")
    texts = ["eggs\nmilk\n", "milk\neggs\n", None, "eggs\nmilk\n"]
    for n, text in enumerate(texts):
        home = tmp_path / "cand" / "rollouts" / str(n)
        shutil.copytree(FIXTURES / "gedit-append-save", home / "trace")
        trace = Trace.load(home / "trace")
        end = trace.end if text is None else with_file(trace.end, f"{D}/list.txt", text)
        end = dataclasses.replace(end, sources=trace.start.sources) if text is None else end
        end.save(home / "trace" / "end.json.gz")
        (home / "trace" / "frames").mkdir()
        (home / "trace" / "frames" / "0.png").write_bytes(fx.PNG)
        body = {"schema": ROLLOUT_SCHEMA, "rollout_id": str(n), "actor": "policy", "model": "fixture",
                "checkpoint": "iter_39", "valid": True, "infra_error": None, "exit_status": "done",
                "reward": float(text == "eggs\nmilk\n"), "eligible": True, "state_success": text == "eggs\nmilk\n",
                "answer": "", "steps": 5, "record_digest": "sha256:fixture", "pillar1": {"gate": None}}  # fmt: skip
        (home / "rollout.json").write_text(json.dumps(body))
        Rollout.load(home)

    def judge_answer(body, images):
        lists = [c.get("after") for c in body["changes"] if c["source"] == "files"]
        done = lists == [["eggs", "milk"]] and len(body["changes"]) == 1
        return {"verdict": "completed" if done else "failed", "reason": "fixture"}

    judge_gen, _ = fx.generator(judge_answer, tmp_path / "calls.jsonl", "glm-judge")
    repair_gen, repair_chat = fx.generator(lambda body, images: {}, tmp_path / "calls.jsonl", "glm-judge")
    s5 = S5(Spec.model_validate(SPECS["gedit-append-save"]), tmp_path / "explorer",
            load_rollouts(tmp_path / "cand" / "rollouts"), Judge(judge_gen, family="glm", author_family="qwen"),
            Repairer(repair_gen, family="glm"), desktop_spec.masks(), label=tries.label, rounds=2,
            candidate="c1", out=tmp_path / "cand")  # fmt: skip
    outcome = asyncio.run(s5.run())
    assert (outcome.status, outcome.label, outcome.successes["policy"]) == ("admitted", "trainable", 2)
    assert repair_chat.requests == [] and outcome.record["verify"]["lang"] == "python-reward"


def with_setting(bundle, source, keys, value):
    sources = copy.deepcopy(dict(bundle.sources))
    holder = sources[source]
    for key in keys[:-1]:
        holder = holder.setdefault(key, {})
    if value is ...:
        holder.pop(keys[-1], None)
    else:
        holder[keys[-1]] = value
    return dataclasses.replace(bundle, sources=sources)


def test_a_document_path_written_bare_is_that_documents_one_key():
    trace, _, record = compiled("gedit-append-save")
    bare = {**SPECS["gedit-append-save"], "entries": [{**member(f"{D}/list.txt", "milk"), "path": f"{D}/list.txt"}]}
    assert compiled("gedit-append-save", bare)[2]["verify"] == record["verify"]


VLC = "/home/user/.config/vlc/vlcrc"


@pytest.mark.parametrize(
    "key,value,instruction,why",
    [
        ("one-instance", "1", "Allow only one instance of VLC.", None),
        ("one-instance", "1", "Turn on the VLC setting.", "shows as 'Allow only one instance'"),
        ("playlist-tree", "1", "In VLC, create a new playlist.", "shows as 'Display playlist tree'"),
        ("qt-notification", "2", "In VLC, always show the media change popup.", None),
        ("qt-notification", "2", 'In VLC, set the notification setting to "2".', "which the app shows as 'always'"),
        ("qt-notification", "2", 'In VLC, set the media change popup to "Always".', None),
        ("audio-filter", "equalizer", "In VLC, turn on the equalizer.", "no known label"),
    ],
)
def test_a_required_setting_is_named_by_the_label_the_app_shows_for_it(key, value, instruction, why):
    trace = Trace.load(FIXTURES / "vlc-one-instance")
    end = with_setting(trace.last, "config", (VLC, key), value)
    end = with_setting(end, "config", (VLC, "one-instance"), value if key == "one-instance" else "0")
    start = with_setting(trace.start, "config", (VLC, "one-instance"), "0")
    literals = [{"text": q, "entry": 0} for q in re.findall(r'"([^"]+)"', instruction)]
    spec = Spec.model_validate({"app": "vlc", "instruction": instruction, "literals": literals, "entries": [
        {"class": "required", "source": "config", "path": f'["{VLC}"].{key}', "value": {"target": value}}]})  # fmt: skip
    if why is None:
        record = task_record(spec, compile_spec(spec, start, end), dict(trace.record))
        assert scored(record, start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=why):
            compile_spec(spec, start, end)


@pytest.mark.parametrize("written", ["grid", '"grid"', "'grid'"])
def test_a_setting_written_without_its_stored_quotes_compiles_to_the_stored_form(written):
    from examples.experimental.cua_synth.v2.spec import label_texts

    trace = Trace.load(FIXTURES / "gedit-grid-pref")
    reply = {**SPECS["gedit-grid-pref"], "instruction": 'In gedit, change the background pattern to "grid".',
             "literals": [{"text": "grid", "entry": 0}]}  # fmt: skip
    reply["entries"] = [{**reply["entries"][0], "value": {"target": written}}]
    spec = desktop_spec.as_stored(Spec.model_validate(reply), trace.last)
    (assertion,) = compile_spec(spec, trace.start, trace.last)["checks"]["assertions"]
    assert assertion["expected"] == "'grid'" and label_texts(spec, trace.start, trace.last) == []


def test_a_try_whose_every_change_is_an_object_is_refused_before_any_author_call(tmp_path):
    from examples.experimental.cua_synth.v2.bundle import TraceWriter
    from examples.experimental.cua_synth.v2.funnel import author_reason

    recorded = Trace.load(FIXTURES / "chrome-home-button")
    prefs = json.loads(PREFS)[0]
    home = ("browser", "show_home_button")
    end = with_setting(recorded.last, "config", (prefs, *home), ...)
    end = with_setting(end, "config", (prefs, "custom_links"), {"initialized": True, "list": [{"title": "Maps", "url": "https://maps.google.com/"}]})  # fmt: skip
    end = with_setting(end, "config", (prefs, "ntp", "num_personal_suggestions"), 3)
    writer = TraceWriter(tmp_path / "trace", family="desktop", record=recorded.record, template=recorded.template)
    writer.add(recorded.start)
    writer.add(end)
    client = FixtureClient("{}")
    brief = CellBrief(try_id="t", cell_id="desktop/chrome/chrome/create", wording="in Chrome, create something",
                      memory=(), value_seeds=(), depth_target=4)  # fmt: skip
    with pytest.raises(desktop_spec.Inexpressible, match="custom_links") as refused:
        author(Generator(client, CostLedger()), tmp_path / "trace", desktop_spec.masks(), brief)
    assert client.seen == [] and author_reason(refused.value) == "author:inexpressible"


def test_the_author_sees_each_desktop_settings_label():
    reply = {k: v for k, v in SPECS["vlc-one-instance"].items() if k != "app"} | {"literals": []}
    client = FixtureClient(json.dumps(reply))
    brief = CellBrief(try_id="t", cell_id="desktop/vlc/vlc/settings", wording="in VLC, change a setting",
                      memory=(), value_seeds=(), depth_target=4)  # fmt: skip
    author(Generator(client, CostLedger()), FIXTURES / "vlc-one-instance", desktop_spec.masks(), brief)
    (change,) = json.loads(client.seen[0][1]["content"][0]["text"])["changes"]
    assert change["label"].startswith("Allow only one instance (VLC Tools › Preferences")


XCU = "/home/user/.config/libreoffice/4/user/registrymodifications.xcu"
CITY = "/org.openoffice.UserProfile/Data/l"


def authored(tmp_path, recorded, end, reply, cell):
    from examples.experimental.cua_synth.v2.bundle import TraceWriter

    writer = TraceWriter(tmp_path / "trace", family="desktop", record=recorded.record, template=recorded.template)
    writer.add(recorded.start)
    writer.add(end)
    brief = CellBrief(try_id="t", cell_id=cell, wording="change a setting", memory=(), value_seeds=(), depth_target=4)
    spec = author(
        Generator(FixtureClient(json.dumps(reply)), CostLedger()), tmp_path / "trace", desktop_spec.masks(), brief
    )
    return spec, task_record(spec, compile_spec(spec, recorded.start, end), dict(recorded.record))


def test_a_config_string_keeps_what_the_user_typed_quotes_included(tmp_path):
    recorded = Trace.load(FIXTURES / "writer-append-docx")
    unedited = dataclasses.replace(
        recorded.last, sources={**recorded.last.sources, "files": recorded.start.sources["files"]}
    )
    typed = with_setting(unedited, "config", (XCU, CITY), '"Lisbon"')
    plain = with_setting(unedited, "config", (XCU, CITY), "Lisbon")
    reply = {"instruction": 'In LibreOffice, set the City in your user data to "Lisbon".', "literals": [{"text": "Lisbon", "entry": 0}],
             "entries": [{"class": "required", "source": "config", "path": f'["{XCU}"]["{CITY}"]', "value": {"target": "Lisbon"}}]}  # fmt: skip
    spec, record = authored(tmp_path, recorded, typed, reply, "desktop/writer/writer/settings")
    assert spec.entries[0].value.target == "Lisbon"
    assert (scored(record, recorded.start, typed), scored(record, recorded.start, plain)) == (0.0, 1.0)


def test_a_documents_text_is_never_read_as_a_gvariant_number():
    trace, _ = loaded("gedit-append-save")
    end = with_file(trace.last, f"{D}/list.txt", "eggs\nuint32 8\n")
    spec = Spec.model_validate({**SPECS["gedit-append-save"], "instruction": 'Add "8" at the end of the list and save it.',
                                "entries": [member(f"{D}/list.txt", "uint32 8")], "literals": [{"text": "8", "entry": 0}]})  # fmt: skip
    with pytest.raises(SpecError, match="does not state the value"):
        compile_spec(spec, trace.start, end)


def test_a_setting_is_named_outside_the_value_the_instruction_states():
    recorded = Trace.load(FIXTURES / "writer-append-docx")
    end = with_setting(recorded.last, "config", (XCU, CITY), "City of Lisbon")
    spec = Spec.model_validate({"app": "writer", "instruction": 'Set the First name to "City of Lisbon".',
                                "literals": [{"text": "City of Lisbon", "entry": 0}],
                                "entries": [{"class": "required", "source": "config", "path": f'["{XCU}"]["{CITY}"]',
                                             "value": {"target": "City of Lisbon"}}]})  # fmt: skip
    with pytest.raises(SpecError, match="shows as 'City'"):
        compile_spec(spec, recorded.start, end)


AUTOSAVE = "/org.openoffice.Office.Common/Save/Document"


def autorecovery(instruction, entries, literals=()):
    return Spec.model_validate({"app": "impress", "instruction": instruction, "literals": list(literals), "entries": [
        {"class": "required", "source": "config", "path": f'["{XCU}"]["{key}"]', "value": {"target": value}}
        for key, value in entries]})  # fmt: skip


def test_the_autorecovery_interval_is_required_on_the_key_this_templates_gui_writes():
    trace = Trace.load(FIXTURES / "impress-autorecovery-interval")
    spec = autorecovery("In LibreOffice Impress, save AutoRecovery information every 2 minutes.",
                        [(f"{AUTOSAVE}/AutoSaveTimeIntervall", "2"), (f"{AUTOSAVE}/AutoSave", "true")],
                        [{"text": "2", "entry": 0}])  # fmt: skip
    record = task_record(spec, compile_spec(spec, trace.start, trace.last), dict(trace.record))
    report = asyncio.run(gate.offline_gate(spec, record, trace.start, trace.last))
    assert report.passed, report.failed()
    other = autorecovery("In LibreOffice Impress, save AutoRecovery information every 2 minutes.",
                         [("/org.openoffice.Office.Recovery/AutoSave/TimeIntervall", "2")], [{"text": "2", "entry": 0}])  # fmt: skip
    with pytest.raises(SpecError, match="never changed it"):
        compile_spec(other, trace.start, trace.last)


def test_a_required_field_the_explorer_never_changed_is_refused_at_the_check():
    trace = Trace.load(FIXTURES / "impress-autorecovery-interval")
    spec = autorecovery("In LibreOffice Impress, turn off the tips shown at startup.",
                        [("/org.openoffice.Office.Common/Misc/ShowTipOfTheDay", "false")])  # fmt: skip
    with pytest.raises(SpecError, match="never changed it, so no task can require it"):
        compile_spec(spec, trace.start, trace.last)


def lines_edited(start_text, end_text, instruction, removed, added, literals):
    trace, _ = loaded("gedit-append-save")
    start, end = (with_file(b, f"{D}/list.txt", t) for b, t in ((trace.start, start_text), (trace.last, end_text)))
    spec = Spec.model_validate({"app": "text_editor", "instruction": instruction,
                                "literals": [{"text": t, "entry": e} for t, e in literals],
                                "entries": [*(member(f"{D}/list.txt", r, "removed") for r in removed),
                                            *(member(f"{D}/list.txt", a) for a in added)]})  # fmt: skip
    return trace, spec, start, end


@pytest.mark.parametrize(
    "start_text,end_text,instruction,removed,added,literals,why",
    [
        ("eggs\n", "eg\nLisbon\n", 'Change "eggs" so list.txt holds "eg" and "Lisbon", and save it.', ["eggs"], ["eg", "Lisbon"], [("eggs", 0), ("eg", 1), ("Lisbon", 2)], "'eg', a piece of the removed 'eggs'"),
        ("Draft report.\n", "report.\n", 'Delete "Draft report." so list.txt reads "report.", and save it.', ["Draft report."], ["report."], [("Draft report.", 0), ("report.", 1)], "a piece of the removed 'Draft report.'"),
        ("Draft report.\n", "- Team offsiteDraft report .\n", 'Turn "Draft report." into "- Team offsiteDraft report ." and save it.', ["Draft report."], ["- Team offsiteDraft report ."], [("Draft report.", 0), ("- Team offsiteDraft report .", 1)], "runs text into 'Draft'"),
        ("eggs\n", "Lisbon\n", 'Replace "eggs" with "Lisbon" in list.txt and save it.', ["eggs"], ["Lisbon"], [("eggs", 0), ("Lisbon", 1)], None),
        ("Draft report.\n", "Draft report. Approved.\n", 'Change "Draft report." to "Draft report. Approved." and save it.', ["Draft report."], ["Draft report. Approved."], [("Draft report.", 0), ("Draft report. Approved.", 1)], None),
    ],
)  # fmt: skip
def test_a_line_the_explorer_left_half_edited_is_a_slip_no_task_requires(start_text, end_text, instruction, removed, added, literals, why):  # fmt: skip
    trace, spec, start, end = lines_edited(start_text, end_text, instruction, removed, added, literals)
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=re.escape(why)):
            compile_spec(spec, start, end)


@pytest.mark.parametrize(
    "start_text,end_text,instruction,literals,why",
    [
        ("Draft report.\n", "Final report.\n", 'Change the word "Draft" to "Final" in list.txt and save it.', [], None),
        ("eggs\n", "apples\n", 'Replace the existing line in list.txt with "apples" and save it.', [("apples", 1)], None),
        ("eggs\nmilk\n", "apples\nmilk\n", 'Replace the existing line in list.txt with "apples" and save it.', [("apples", 1)], "admits 'eggs', which the instruction never states"),
        ("eggs\n", "apples\n", 'Add "apples" to list.txt and save it.', [("apples", 1)], "admits 'eggs', which the instruction never states"),
        ("Draft report.\n", "Final report.\n", 'Change the word "Draft" to "Last" in list.txt and save it.', [], "are bound to no entry"),
        ("Draft report.\n", "Final report.\n", 'Change the word "Final" to "Draft" in list.txt and save it.', [], "are bound to no entry"),
        ("Drafting Draft.\n", "Finaling Draft.\n", 'Replace the word "Draft" with "Final" in list.txt and save it.', [], "are bound to no entry"),
        ("Draft report.\n", "Quarterly report.\n", 'Change the line to begin with "Quarterly" instead of "Draft" and save list.txt.', [], None),
        ("Draft report.\n", "Final report.\n", 'Keep the word "Draft"; add a new line with "Final" and save list.txt.', [], "with nothing negated"),
        ("Draft report.\n", "Final report.\n", 'Do not change the word "Draft" to "Final", and save list.txt.', [], "with nothing negated"),
        ("Draft report.\n", "Final report.\n", 'Edit list.txt to contain "Draft" along with "Final" and save it.', [], "are bound to no entry"),
        ("Draft report.\n", "Final report.\n", 'Change the word "Draft" in the report. Do not change it to "Final", and save list.txt.', [], "with nothing negated"),
        ("Draft report.\n", "Final report.\n", 'Change the word "Draft" in list.txt but never change it to "Final", and save it.', [], "with nothing negated"),
    ],
)  # fmt: skip
def test_a_removed_line_is_stated_by_a_word_changed_in_it_or_by_replacing_all_the_text(start_text, end_text, instruction, literals, why):  # fmt: skip
    old, new = start_text.splitlines()[0], end_text.splitlines()[0]
    trace, spec, start, end = lines_edited(start_text, end_text, instruction, [old], [new], literals)
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=why):
            compile_spec(spec, start, end)


@pytest.mark.parametrize(
    "key,value,instruction,why",
    [
        ("qt-minimal-view", "1", 'In VLC, turn on "Start in minimal view" in the preferences.', None),
        ("qt-minimal-view", "0", 'In VLC, turn on "Start in minimal view mode" in the preferences.', "turns 'Minimal Interface' off, but the instruction asks to turn it on"),
        ("qt-recentplay", "0", 'In VLC, clear the "recently played" list.', "literal 'recently played' does not state"),
        ("qt-continue", "2", 'In VLC, set "Continue playback?" to "Always".', None),
        ("qt-continue", "0", 'In VLC, set "Continue playback?" to "Never".', None),
        ("qt-continue", "0", 'In VLC, set "Continue playback?" to Never.', None),
        ("qt-continue", "2", "In VLC, set Continue playback? to Always.", None),
        ("qt-continue", "0", 'Never set "Continue playback?" to "Never".', "the instruction says 'Never'"),
        ("qt-notification", "2", "In VLC, turn off the Always show media change popup setting.", "name that option"),
        ("qt-continue", "2", 'In VLC, set "Continue playback?" to "Ask".', "literal 'Ask' does not state the value"),
    ],
)  # fmt: skip
def test_a_quoted_label_names_its_setting_and_a_switch_turns_the_way_the_instruction_says(
    key, value, instruction, why
):
    test_a_required_setting_is_named_by_the_label_the_app_shows_for_it(key, value, instruction, why)


@pytest.mark.parametrize(
    "instruction,bound,why",
    [
        ('In Chrome Settings › Appearance, switch the theme to "Classic".', False, None),
        ('In Chrome Settings › Appearance, switch the theme to "Classic".', True, None),
        ('In Chrome Settings › Appearance, switch the theme to "GTK".', True, r"literal 'GTK' does not state the value of entry 0 \(shown as \['0', 'classic'\]\)"),
        ('Use QT instead of "Classic" for the Chrome theme.', False, r"literals \['Classic'\] are bound to no entry"),
        ('Use QT instead of "Classic" for the Chrome theme.', True, "also names its option 'qt'|name that option as the one to choose"),
        ('Switch the Chrome theme to QT and create a New Tab shortcut named "Classic".', False, r"literals \['Classic'\] are bound to no entry"),
        ('Switch the Chrome theme to QT and create a New Tab shortcut named "Classic".', True, "also names its option 'qt'|name that option as the one to choose"),
        ('Do not switch the Chrome theme to "Classic".', False, "the instruction says 'not'"),
        ('Keep the Chrome theme unchanged; do not switch it to "Classic".', True, "the instruction says 'Keep'"),
        ("Don't switch the Chrome theme to 'Classic'.", False, "the instruction says \"n't\""),
        ('Switch the Chrome theme from GTK to "Classic".', False, None),
        ('Don’t switch the Chrome theme to "Classic".', False, "the instruction says 'n’t'"),
        ('Avoid switching the Chrome theme to "Classic".', False, "the instruction says 'Avoid'"),
        ("Choose the Chrome theme from QT or Classic.", False, "also names its option 'qt'|name that option as the one to choose"),
        ("In Google Chrome, open the Appearance settings and switch the theme from Classic to the system option.", False, "name that option"),
        ('In Google Chrome, open the Appearance settings and switch the theme from "Classic" to the system option.', True, "name that option"),
        ("In Google Chrome, open the Appearance settings and switch the theme from Classic back to the system option.", False, "name that option"),
        ('In Google Chrome, open the Appearance settings and switch the theme from "Classic" back to the system option.', True, "name that option"),
        ("Switch the theme from the Classic theme to the system option.", False, "name that option"),
        ('In Google Chrome, switch the theme to the "Classic" theme.', False, None),
        ("In Google Chrome, change the theme currently set to Classic back to the system option.", False, "name that option"),
        ('In Google Chrome, change the theme currently set to "Classic" back to the system option.', True, "name that option"),
        ("With the Chrome theme on Classic, switch it back to the system option.", False, "name that option"),
    ],
)  # fmt: skip
def test_chromes_theme_is_named_by_the_button_that_sets_it_and_no_other(instruction, bound, why):
    trace = Trace.load(FIXTURES / "chrome-home-button")
    prefs = json.loads(PREFS)[0]
    end = with_setting(trace.last, "config", (prefs, "browser", "show_home_button"), ...)
    end = with_setting(end, "config", (prefs, "extensions", "theme", "system_theme"), 0)
    start = with_setting(trace.start, "config", (prefs, "extensions", "theme", "system_theme"), 1)
    quoted = re.findall(r'"([^"]+)"', instruction)
    spec = Spec.model_validate({"app": "chrome", "instruction": instruction,
                                "literals": [{"text": q, "entry": 0} for q in quoted] if bound else [],
                                "entries": [{"class": "required", "source": "config", "path": f"{PREFS}.extensions.theme.system_theme", "value": {"target": 0}}]})  # fmt: skip
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=why):
            compile_spec(spec, start, end)


def test_the_autorecovery_interval_is_stated_in_minutes_and_required_when_stated():
    trace = Trace.load(FIXTURES / "impress-autorecovery-interval")
    hours = autorecovery("In LibreOffice Impress, save AutoRecovery information every 2 hours.",
                         [(f"{AUTOSAVE}/AutoSaveTimeIntervall", "2"), (f"{AUTOSAVE}/AutoSave", "true")],
                         [{"text": "2", "entry": 0}])  # fmt: skip
    with pytest.raises(SpecError, match="say the value with its unit"):
        compile_spec(hours, trace.start, trace.last)
    checkbox = autorecovery("In LibreOffice Impress, save AutoRecovery information every 2 minutes.",
                            [(f"{AUTOSAVE}/AutoSaveTimeIntervall", "2"), (f"{AUTOSAVE}/AutoSave", "true")],
                            [{"text": "2", "entry": 0}])  # fmt: skip
    checkbox.entries[0].cls = "incidental"
    with pytest.raises(SpecError, match="incidental entry 0 .* not one the app writes itself: make it required"):
        compile_spec(checkbox, trace.start, trace.last)


@pytest.mark.parametrize(
    "instruction,why",
    [
        ('Replace the word "eggs" with "apples" in list.txt and save it.', "admits 'eggs'|admits 'milk'"),
        ('Replace the line in list.txt with "apples" and save it.', "admits 'eggs'|admits 'milk'"),
        ('Replace the text in list.txt with "apples" and save it.', None),
        ('Replace the text "eggs" with "apples" in list.txt and save it.', "admits 'milk'|bound to no entry"),
        ('Replace all text in list.txt with "Final word" and save it.', None),
        ('Replace the text in the first line of list.txt with "apples" and save it.', "admits 'eggs'|admits 'milk'"),
    ],
)
def test_only_a_whole_text_replacement_stands_for_every_removed_line(instruction, why):
    added = "Final word" if "Final word" in instruction else "apples"
    literals = [(added, 2)] + ([("eggs", 0)] if '"eggs"' in instruction else [])
    trace, spec, start, end = lines_edited("eggs\nmilk\n", f"{added}\n", instruction, ["eggs", "milk"], [added], literals)  # fmt: skip
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=why):
            compile_spec(spec, start, end)


def test_a_chosen_options_own_words_are_no_competing_option():
    trace = Trace.load(FIXTURES / "gedit-grid-pref")
    key = ("org.gnome.gedit.preferences.editor", "background-pattern")
    start = with_setting(trace.start, "gsettings", key, "'grid'")
    end = with_setting(trace.last, "gsettings", key, "'none'")
    spec = Spec.model_validate({"app": "text_editor", "instruction": "Set the gedit background pattern to no grid.",
                                "entries": [{"class": "required", "source": "gsettings", "value": {"target": "'none'"}, "path": '["org.gnome.gedit.preferences.editor"].background-pattern'}]})  # fmt: skip
    assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0


def test_replacing_all_the_text_never_stands_for_repeated_lines():
    trace, spec, start, end = lines_edited("eggs\neggs\n", "apples\n", 'Replace the text in list.txt with "apples" and save it.',
                                           ["eggs", "eggs"], ["apples"], [("apples", 2)])  # fmt: skip
    with pytest.raises(SpecError, match="admits 'eggs', which the instruction never states"):
        compile_spec(spec, start, end)


@pytest.mark.parametrize("instruction", ['Set the City to "Company" and set Company to "Lisbon".',
                                         'Set the City to "Company" and set "Company" to "Lisbon".',
                                         'Set the City to the text "Company" and set "Company" to "Lisbon".',
                                         'Enter "Company" in the City field and set Company to "Lisbon".',
                                         'Set the City to the literal text "Company" and set Company to "Lisbon".',
                                         'Set Company to "Lisbon" and "Company" as the City.',
                                         'Set "Company" to "Lisbon" and "Company" as the City.'])  # fmt: skip
@pytest.mark.parametrize(
    "literals,why",
    [
        ([("Lisbon", 0)], r"the instruction's literals \['Company'\] are bound to no entry"),
        ([("Lisbon", 0), ("Company", 0)], "literal 'Company' does not state the value of entry 0"),
        ([("Lisbon", 0), ("Company", 99)], "literal 'Company' binds no value of an entry"),
    ],
)
def test_a_label_quoted_as_a_value_is_a_value_and_a_binding_is_checked(instruction, literals, why):
    recorded = Trace.load(FIXTURES / "writer-append-docx")
    company = "/org.openoffice.UserProfile/Data/o"
    end = with_setting(recorded.last, "config", (XCU, company), "Lisbon")
    spec = Spec.model_validate({"app": "writer", "instruction": instruction,
                                "literals": [{"text": t, "entry": e} for t, e in literals],
                                "entries": [{"class": "required", "source": "config", "path": f'["{XCU}"]["{company}"]',
                                             "value": {"target": "Lisbon"}}]})  # fmt: skip
    with pytest.raises(SpecError, match=why):
        compile_spec(spec, recorded.start, end)


def test_a_choice_between_options_names_each_of_them():
    trace = Trace.load(FIXTURES / "chrome-home-button")
    prefs = json.loads(PREFS)[0]
    end = with_setting(trace.last, "config", (prefs, "browser", "show_home_button"), ...)
    end = with_setting(end, "config", (prefs, "extensions", "theme", "system_theme"), 0)
    start = with_setting(trace.start, "config", (prefs, "extensions", "theme", "system_theme"), 1)
    spec = Spec.model_validate({"app": "chrome", "instruction": "Switch the Chrome theme to Classic or QT.",
                                "entries": [{"class": "required", "source": "config", "path": f"{PREFS}.extensions.theme.system_theme",
                                             "value": {"target": 0}, "match": "any_of", "options": [0, 2]}]})  # fmt: skip
    assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0


@pytest.mark.parametrize(
    "instruction,home,why",
    [
        ("In Chrome, set Theme to Classic, then enable Show home button.", True, None),
        ("In Chrome, set Theme to Classic and enable Show home button, then click it to open the home page.", True, None),
        ("In Chrome, enable Show home button, then set Theme to Classic.", True, None),
        ("In Chrome, set Theme to Classic and return to the New Tab page.", False, None),
        ("In Chrome, set Theme to Classic back to the system option.", False, "name that option"),
        ("With the Chrome theme on Classic, enable Show home button.", True, "name that option"),
        ("In Chrome, set Theme to Classic, then switch it back to the system option.", False, "name that option"),
        ("In Chrome, set Theme to Classic, then change the theme to the system option.", False, "name that option"),
        ("In Chrome, set Theme to Classic, then switch it to the system option.", False, "name that option"),
        ("In Chrome, set Theme to QT, then change the theme to Classic.", False, None),
        ("In Chrome, set Theme to Classic and go back to Settings.", False, None),
    ],
)  # fmt: skip
def test_an_option_is_chosen_in_its_own_command_whatever_the_other_commands_say(instruction, home, why):
    trace = Trace.load(FIXTURES / "chrome-home-button")
    prefs = json.loads(PREFS)[0]
    end = trace.last if home else with_setting(trace.last, "config", (prefs, "browser", "show_home_button"), ...)
    end = with_setting(end, "config", (prefs, "extensions", "theme", "system_theme"), 0)
    start = with_setting(trace.start, "config", (prefs, "extensions", "theme", "system_theme"), 1)
    entries = [{"class": "required", "source": "config", "path": f"{PREFS}.extensions.theme.system_theme", "value": {"target": 0}}]  # fmt: skip
    if home:
        entries.append(SPECS["chrome-home-button"]["entries"][0])
    spec = Spec.model_validate({"app": "chrome", "instruction": instruction, "entries": entries})
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=why):
            compile_spec(spec, start, end)


@pytest.mark.parametrize(
    "instruction,continued,popup,why",
    [
        ('Set "Continue playback?" to "Ask" and set Show media change popup to "Always".', "1", "2", None),
        ('Set "Continue playback?" to "Always" and turn off the media change popup.', "2", "2", "name that option"),
        ('Set "Continue playback?" to "Always" and set Show media change popup to "Always".', "2", "2", None),
        ('Set Continue playback? to "Ask" and set Show media change popup to "Always".', "1", "2", None),
        ('In VLC, set Continue playback? to "Ask". For Show media change popup, set it to "Always".', "1", "2", None),
        ('In VLC, set Continue playback? to "Ask". For Show media change popup, set it to "Always".', "2", "2", "does not state the value|name that option"),
    ],
)  # fmt: skip
def test_each_settings_option_is_read_in_the_command_that_names_it(instruction, continued, popup, why):
    trace = Trace.load(FIXTURES / "vlc-one-instance")
    start = with_setting(trace.start, "config", (VLC, "one-instance"), "0")
    end = with_setting(trace.last, "config", (VLC, "one-instance"), "0")
    end = with_setting(
        with_setting(end, "config", (VLC, "qt-continue"), continued), "config", (VLC, "qt-notification"), popup
    )
    values = [q for q in re.findall(r'"([^"]+)"', instruction) if q != "Continue playback?"]
    literals = [{"text": q, "entry": i} for i, q in enumerate(values)]
    spec = Spec.model_validate({"app": "vlc", "instruction": instruction, "literals": literals, "entries": [
        {"class": "required", "source": "config", "path": f'["{VLC}"].qt-continue', "value": {"target": continued}},
        {"class": "required", "source": "config", "path": f'["{VLC}"].qt-notification', "value": {"target": popup}}]})  # fmt: skip
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=why):
            compile_spec(spec, start, end)


def test_a_whole_text_command_inside_a_quoted_text_is_no_command():
    trace, spec, start, end = lines_edited("eggs\nmilk\n", "Replace the text with apples\n", 'Append a new line containing "Replace the text with apples" to list.txt and save it.',
                                           ["eggs", "milk"], ["Replace the text with apples"], [("Replace the text with apples", 2)])  # fmt: skip
    with pytest.raises(SpecError, match="admits 'eggs'|admits 'milk'"):
        compile_spec(spec, start, end)


@pytest.mark.parametrize(
    "start_text,end_text,instruction,why",
    [
        ("Draft report.\n", "Final\n", 'Replace the text after the first word in list.txt with "Final" and save it.', "admits 'Draft report.'"),
        ("eggs\nmilk\nbread\n", "apples\n", 'Replace the text in the first two lines of list.txt with "apples" and save it.', "admits"),
        ("Draft report.\n", "Final\n", 'Replace the text in list.txt, starting after the first word, with "Final" and save it.', "admits 'Draft report.'"),
        ("Draft report.\n", "Final\n", 'Replace the first line of list.txt with "Final" and save it.', None),
        ("Draft report.\n", "Final\n", 'Replace the first line with "Final" and save list.txt.', None),
        ("eggs\nmilk\n", "Final\n", 'Replace the text in list.txt with "Final" and save it.', None),
    ],
)  # fmt: skip
def test_a_whole_text_replacement_has_the_whole_text_as_its_object(start_text, end_text, instruction, why):
    removed, added = start_text.splitlines(), end_text.splitlines()
    trace, spec, start, end = lines_edited(
        start_text, end_text, instruction, removed, added, [(added[0], len(removed))]
    )
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=why):
            compile_spec(spec, start, end)


@pytest.mark.parametrize(
    "texts,instruction,why",
    [
        ({"notes.txt": ("Plan\nBudget\n", "Review\n")}, 'Replace the text in list.txt with "apples" and append "Review" to notes.txt. Save both files.', "admits 'Plan'"),
        ({"notes.txt": ("Plan\nBudget\n", "Review\n")}, 'Replace the text with "apples" and append "Review" to notes.txt. Save both files.', "admits"),
        ({"notes.txt": ("Plan\nBudget\n", "Plan\nBudget\n")}, 'Replace the text in notes.txt with "apples" and save both files.', "admits 'eggs'"),
        ({"archive/list.txt": ("Plan\nBudget\n", "Review\n")}, f'Replace the text in list.txt with "apples" and append "Review" to {D}/archive/list.txt. Save both files.', "admits"),
        ({"notes.txt": ("Plan\nBudget\n", "Plan\nBudget\nReview\n")}, 'Replace the text in list.txt with "apples" and append "Review" to notes.txt. Save both files.', None),
        ({"notes.txt": ("Plan\nBudget\n", "Plan\nBudget\nReview\n")}, 'Replace the text in document.txt with "apples" and append "Review" to notes.txt. Save both files.', None),
        ({"notes.txt": ("Plan\nBudget\n", "Plan\nBudget\nReview\n")}, 'Replace the text in file.txt with "apples" and append "Review" to notes.txt. Save both files.', None),
    ],
)  # fmt: skip
def test_a_whole_text_replacement_covers_only_the_document_it_names(texts, instruction, why):
    trace, _ = loaded("gedit-append-save")
    main = next((n for n in ("document.txt", "file.txt") if n in instruction), "list.txt")
    texts = {"list.txt": ("eggs\n", "eggs\n"), main: ("eggs\nmilk\n", "apples\n"), **texts}
    start, end = trace.start, trace.last
    for name, (was, now) in texts.items():
        start, end = with_file(start, f"{D}/{name}", was), with_file(end, f"{D}/{name}", now)
    entries = [member(f"{D}/{name}", line, change)
               for name, (was, now) in texts.items()
               for line, change in [*((x, "removed") for x in was.split() if x not in now.split()),
                                    *((x, "added") for x in now.split() if x not in was.split())]]  # fmt: skip
    literals = [{"text": e["value"]["target"], "entry": i} for i, e in enumerate(entries)
                if e["change"] == "added" and e["value"]["target"] in instruction]  # fmt: skip
    spec = Spec.model_validate(
        {"app": "text_editor", "instruction": instruction, "literals": literals, "entries": entries}
    )
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=why):
            compile_spec(spec, start, end)


@pytest.mark.parametrize(
    "keys,start_value,end_value,theme,why",
    [
        (("homepage",), ..., "https://www.bbc.co.uk/", False, "has no known label, so no instruction can ask for it"),
        (("browser", "clear_data", "cache_basic"), True, False, False, "make it required, with the instruction asking to set 'Cached images and files'"),
        (("extensions", "theme", "id"), "custom", "", False, "not one the app writes itself"),
        (("extensions", "theme", "id"), "custom", "", True, None),
        (("profile", "safety_hub_menu_notifications", "passwords", "result", "timestamp"), ..., "13400000000000000", False, None),
    ],
)  # fmt: skip
def test_a_setting_the_explorer_changed_is_incidental_only_when_the_app_writes_it(keys, start_value, end_value, theme, why):  # fmt: skip
    trace = Trace.load(FIXTURES / "chrome-home-button")
    prefs = json.loads(PREFS)[0]
    start, end = (
        with_setting(b, "config", (prefs, *keys), v) for b, v in ((trace.start, start_value), (trace.last, end_value))
    )
    required = {"class": "required", "source": "config", "path": f"{PREFS}.browser.show_home_button", "value": {"target": True}}  # fmt: skip
    instruction = "Show the home button in Chrome's toolbar."
    if theme:
        end = with_setting(end, "config", (prefs, "browser", "show_home_button"), ...)
        start = with_setting(start, "config", (prefs, "extensions", "theme", "system_theme"), 1)
        end = with_setting(end, "config", (prefs, "extensions", "theme", "system_theme"), 0)
        required = {"class": "required", "source": "config", "path": f"{PREFS}.extensions.theme.system_theme", "value": {"target": 0}}  # fmt: skip
        instruction = "In Chrome, set Theme to Classic."
    incidental = {"class": "incidental", "source": "config", "path": PREFS + "".join(f".{k}" for k in keys), "value": {"target": end_value}}  # fmt: skip
    spec = Spec.model_validate({"app": "chrome", "instruction": instruction, "entries": [required, incidental]})
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=re.escape(why)):
            compile_spec(spec, start, end)


@pytest.mark.parametrize(
    "instruction,value,why",
    [
        ("In Chrome, delete the browsing history.", False, "turns 'Browsing history' off, but the instruction never says to turn it off"),
        ("In Chrome, clear the browsing history.", True, "never says to turn it on"),
        ("In Chrome's Delete browsing data dialog, uncheck Browsing history.", False, None),
        ("In Chrome's Delete browsing data dialog, turn off Browsing history.", False, None),
        ("In Chrome's Delete browsing data dialog, tick Browsing history.", True, None),
        ("In Chrome's Delete browsing data dialog, deselect Browsing history.", False, None),
        ("Turn browsing history off in Chrome.", False, None),
        ("Turn browsing history on in Chrome.", False, "turns 'Browsing history' off, but the instruction asks to turn it on"),
        ("In Chrome's Delete browsing data dialog, check Browsing history.", False, "turns 'Browsing history' off, but the instruction asks to turn it on"),
        ("In Chrome's Delete browsing data dialog, tick Browsing history.", False, "asks to turn it on"),
        ("In Chrome's Delete browsing data dialog, uncheck Browsing history.", True, "asks to turn it off"),
        ("In Chrome's Delete browsing data dialog, deselect Browsing history.", True, "asks to turn it off"),
    ],
)  # fmt: skip
def test_a_switch_is_turned_in_words_never_by_an_action_on_what_it_names(instruction, value, why):
    trace = Trace.load(FIXTURES / "chrome-home-button")
    keys = (json.loads(PREFS)[0], "browser", "clear_data", "browsing_history_basic")
    start = with_setting(trace.start, "config", keys, not value)
    end = with_setting(
        with_setting(trace.last, "config", keys[:2] + ("show_home_button",), ...), "config", keys, value
    )
    spec = Spec.model_validate({"app": "chrome", "instruction": instruction, "entries": [
        {"class": "required", "source": "config", "path": f"{PREFS}.browser.clear_data.browsing_history_basic", "value": {"target": value}}]})  # fmt: skip
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=re.escape(why)):
            compile_spec(spec, start, end)


def test_an_absolute_file_name_is_that_path_alone():
    nested = f"{D}/archive{D}/list.txt"
    assert desktop_spec._the_file(f"{D}/list.txt", {nested}) is None
    assert desktop_spec._the_file("list.txt", {nested}) == nested


@pytest.mark.parametrize(
    "instruction,why",
    [
        ("In VLC media player, switch the interface to the minimal view.", None),
        ("In VLC, open the preferences (show all settings) and set it to start in the minimal view.", None),
        ("In VLC, close the minimal view.", "never says to turn it on"),
    ],
)  # fmt: skip
def test_a_switch_is_turned_on_by_choosing_its_state_or_by_the_verb_its_name_opens_with(instruction, why):
    trace = Trace.load(FIXTURES / "vlc-one-instance")
    vlcrc = json.loads(VLCRC)[0]
    end = with_setting(with_setting(trace.last, "config", (vlcrc, "one-instance"), ...), "config", (vlcrc, "qt-minimal-view"), "1")  # fmt: skip
    start = with_setting(trace.start, "config", (vlcrc, "one-instance"), ...)
    spec = Spec.model_validate({"app": "vlc", "instruction": instruction, "entries": [
        {"class": "required", "source": "config", "path": f"{VLCRC}.qt-minimal-view", "value": {"target": "1"}}]})  # fmt: skip
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=re.escape(why)):
            compile_spec(spec, start, end)


def test_hiding_a_shown_setting_turns_it_off():
    trace, spec = loaded("chrome-home-button", {**SPECS["chrome-home-button"], "instruction": "Hide the home button in Chrome's toolbar."})  # fmt: skip
    with pytest.raises(SpecError, match="turns 'Show home button' on, but the instruction asks to turn it off"):
        compile_spec(spec, trace.start, trace.last)


@pytest.mark.parametrize(
    "instruction",
    ["Turn the home button on in Chrome.", "In Chrome, switch the toolbar home button on."],
)
def test_a_switch_turned_with_its_name_between_the_verb_and_the_direction(instruction):
    trace, spec = loaded("chrome-home-button", {**SPECS["chrome-home-button"], "instruction": instruction})
    assert scored(task_record(spec, compile_spec(spec, trace.start, trace.last), dict(trace.record)), trace.start, trace.last) == 1.0  # fmt: skip


def test_a_label_that_opens_with_its_verb_commands_its_switch_on():
    trace = Trace.load(FIXTURES / "gedit-grid-pref")
    schema = "org.gnome.gedit.preferences.editor"
    start = with_setting(trace.start, "gsettings", (schema, "highlight-current-line"), "false")
    end = with_setting(trace.last, "gsettings", (schema, "highlight-current-line"), "true")
    end = with_setting(end, "gsettings", (schema, "background-pattern"), trace.start.sources["gsettings"][schema]["background-pattern"])  # fmt: skip
    spec = Spec.model_validate({"app": "text_editor", "instruction": "Highlight current line in gedit.", "entries": [
        {"class": "required", "source": "gsettings", "path": f'["{schema}"].highlight-current-line', "value": {"target": "true"}}]})  # fmt: skip
    assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0


def test_a_turn_command_reads_its_first_direction_not_a_later_locative_on():
    trace, spec = loaded("chrome-home-button", {**SPECS["chrome-home-button"], "instruction": "Turn off the home button on the Chrome toolbar."})  # fmt: skip
    with pytest.raises(SpecError, match="turns 'Show home button' on, but the instruction asks to turn it off"):
        compile_spec(spec, trace.start, trace.last)


def test_a_label_verb_inside_a_control_named_as_a_place_commands_nothing():
    trace = Trace.load(FIXTURES / "gedit-grid-pref")
    schema = "org.gnome.gedit.preferences.editor"
    start = with_setting(trace.start, "gsettings", (schema, "highlight-current-line"), "false")
    end = with_setting(trace.last, "gsettings", (schema, "highlight-current-line"), "true")
    spec = Spec.model_validate({**SPECS["gedit-grid-pref"], "instruction": "In gedit Preferences, find the Highlight current line setting and set the background pattern to grid.",
                                "entries": [*SPECS["gedit-grid-pref"]["entries"], {"class": "required", "source": "gsettings", "path": f'["{schema}"].highlight-current-line', "value": {"target": "true"}}]})  # fmt: skip
    with pytest.raises(
        SpecError, match="turns 'Highlight current line' on, but the instruction never says to turn it on"
    ):
        compile_spec(spec, start, end)


@pytest.mark.parametrize(
    "instruction,value,why",
    [
        ("In LibreOffice, turn Show tips on startup off.", "false", "both on and off after the verb"),
        ("In LibreOffice, turn Show tips on startup off.", "true", "both on and off after the verb"),
        ("In LibreOffice, turn off Show tips on startup.", "false", None),
        ("In LibreOffice, turn off Show tips on startup.", "true", "asks to turn it off"),
    ],
)  # fmt: skip
def test_a_setting_name_holding_on_leaves_a_trailing_direction_unsure(instruction, value, why):
    trace = Trace.load(FIXTURES / "chrome-home-button")
    keys = (XCU, "/org.openoffice.Office.Common/Misc/ShowTipOfTheDay")
    start = with_setting(trace.start, "config", keys, "false" if value == "true" else "true")
    end = with_setting(with_setting(trace.last, "config", (json.loads(PREFS)[0], "browser", "show_home_button"), ...), "config", keys, value)  # fmt: skip
    spec = Spec.model_validate({"app": "writer", "instruction": instruction, "entries": [
        {"class": "required", "source": "config", "path": f'["{XCU}"]["{keys[1]}"]', "value": {"target": value}}]})  # fmt: skip
    if why is None:
        assert scored(task_record(spec, compile_spec(spec, start, end), dict(trace.record)), start, end) == 1.0
    else:
        with pytest.raises(SpecError, match=re.escape(why)):
            compile_spec(spec, start, end)


def test_a_turn_with_a_locative_on_before_its_off_is_unsure():
    trace, spec = loaded("chrome-home-button", {**SPECS["chrome-home-button"], "instruction": "Turn the home button on the Chrome toolbar off."})  # fmt: skip
    with pytest.raises(SpecError, match="both on and off after the verb"):
        compile_spec(spec, trace.start, trace.last)
