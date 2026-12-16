import copy
import io
import json
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from examples.experimental.row2_synth.calc import task as calc
from examples.experimental.row2_synth.calc.generate import Cell, Discard, build_task, sample_cell
from examples.experimental.row2_synth.calc.ods import write_ods

NS = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}


def _ods_sheets(data: bytes) -> list:
    root = ET.fromstring(zipfile.ZipFile(io.BytesIO(data)).read("content.xml"))
    out = []
    for t in root.iter(f"{{{NS['table']}}}table"):
        rows = []
        for r in t.iter(f"{{{NS['table']}}}table-row"):
            row = []
            for c in r.iter(f"{{{NS['table']}}}table-cell"):
                kind = c.get(f"{{{NS['office']}}}value-type")
                p = c.find("text:p", NS)
                row.append(
                    None if kind is None else float(c.get(f"{{{NS['office']}}}value")) if kind == "float" else p.text
                )
            rows.append(row)
        out.append((t.get(f"{{{NS['table']}}}name"), rows))
    return out


def test_ods_is_deterministic_and_well_formed():
    sheets = [("Notes", [["a & <b>"]]), ("Data", [["x", "y"], [1, 2.5], [None, "z"]])]
    data = write_ods(sheets, active_sheet="Data")
    assert data == write_ods(sheets, active_sheet="Data")
    z = zipfile.ZipFile(io.BytesIO(data))
    first = z.infolist()[0]
    assert (first.filename, first.compress_type) == ("mimetype", zipfile.ZIP_STORED)
    assert _ods_sheets(data) == [("Notes", [["a & <b>"]]), ("Data", [["x", "y"], [1.0, 2.5], [None, "z"]])]
    assert b'<config:config-item config:name="ActiveTable" config:type="string">Data<' in z.read("settings.xml")


@pytest.fixture(scope="module")
def tasks():
    rng = random.Random(7)
    out = []
    for i, group in enumerate(["lookup", "lookup_pdf"] * 6):
        while True:
            try:
                out.append(build_task(f"t{i}", sample_cell(rng, group), rng.randrange(2**31)))
                break
            except Discard:
                pass
    return out


def test_generation_is_seeded_and_expected_is_an_independent_join(tasks):
    task, workbook = tasks[0]
    again = build_task(task["task_id"], Cell(**task["cell"]), task["seed"])
    assert again == (task, workbook)
    for task, workbook in tasks:
        sheets = dict(task["sheets"])
        assert _ods_sheets(workbook) == [(n, _floats(r)) for n, r in task["sheets"]]
        ref = {r[0]: r for r in sheets[task["ref"]["sheet"]][1:]}
        t = task["target"]
        rows = sheets[t["sheet"]][1:]
        assert all(r[t["value_col"]] is None for r in rows)
        assert task["expected"] == {r[0]: ref[r[t["key_col"]]][task["ref"]["attr_index"] - 1] for r in rows}
        assert (task.get("pdf") is not None) == (task["group"] == "lookup_pdf")


def test_unsound_spec_is_discarded():
    rng = random.Random(0)
    reasons = set()
    for _ in range(300):
        try:
            build_task("t", Cell("lookup", 3, 6, "Region"), rng.randrange(2**31))
        except Discard as e:
            reasons.add(str(e).split(" is ")[0])
    assert reasons, "Region with few rows should sometimes collide with a mistake"


def _floats(rows):
    return [[float(v) if isinstance(v, (int, float)) else v for v in r] for r in rows]


def _package(tmp_path, task, workbook):
    pkg = tmp_path / task["task_id"]
    pkg.mkdir()
    (pkg / "task.json").write_text(json.dumps(task))
    (pkg / calc.WORKBOOK_ASSET).write_bytes(workbook)
    return pkg


def _facts(task, values=None, extra=None, pdf="rows"):
    """What the readers would report after writing ``values`` into the target column."""
    sheets = copy.deepcopy(task["sheets"])
    t = task["target"]
    for name, rows in sheets:
        if name == t["sheet"] and values is not None:
            for i, v in enumerate(values, start=1):
                rows[i][t["value_col"]] = v
    for sheet, r, c, v in extra or []:
        dict(sheets)[sheet][r][c] = v
    wb = {"status": "ok", "sheets": [{"name": n, "cells": _floats(rows), "formulas": {}} for n, rows in sheets]}
    facts = {"workbook": wb}
    if task.get("pdf"):
        if pdf == "missing":
            facts["pdf"] = {"status": "missing"}
        else:
            target = dict(sheets)[t["sheet"]]
            lines = ["   ".join(calc._display(v) for v in row if v is not None) for row in target]
            if pdf == "column":
                lines = [calc._display(row[t["value_col"]]) for row in target if row[t["value_col"]] is not None]
            facts["pdf"] = {"status": "ok", "pages": [[t["sheet"], *lines, "Page 1"]]}
    return facts


def test_verifier_scores_each_probe_on_its_side(tasks, tmp_path):
    for task, workbook in tasks:
        pkg = _package(tmp_path, task, workbook)
        expected = list(task["expected"].values())
        assert calc.grade(_facts(task, expected), pkg).status == "pass"
        assert calc.grade(_facts(task), pkg).status == "fail"
        for name, values in calc.mistake_values(task, dict(task["sheets"])).items():
            assert calc.grade(_facts(task, values), pkg).status == "fail", name
        assert calc.grade(_facts(task, expected[:-1]), pkg).status == "fail"
        t = task["target"]
        qty = dict(task["sheets"])[t["sheet"]][0].index("Qty")
        collateral = (t["sheet"], 1, qty, dict(task["sheets"])[t["sheet"]][1][qty] + 1)
        verdict = calc.grade(_facts(task, expected, extra=[collateral]), pkg)
        assert verdict.status == "fail" and verdict.reasons[0].startswith("collateral")
        other = next(n for n, _ in task["sheets"] if n != t["sheet"])
        assert calc.grade(_facts(task, expected, extra=[(other, 0, 0, "edited")]), pkg).status == "fail"
        if task.get("pdf"):
            assert calc.grade(_facts(task, expected, pdf="missing"), pkg).reasons == ("pdf missing",)
            assert calc.grade(_facts(task, expected, pdf="column"), pkg).status == "fail"


def test_verifier_invalid_and_structure(tasks, tmp_path):
    task, workbook = tasks[1]
    pkg = _package(tmp_path, task, workbook)
    expected = list(task["expected"].values())
    broken = _facts(task, expected)
    broken["workbook"] = {"status": "error", "error": "soffice died"}
    assert calc.grade(broken, pkg).status == "invalid"
    pdf_broken = _facts(task, expected)
    pdf_broken["pdf"] = {"status": "error", "error": "pdftotext died"}
    assert calc.grade(pdf_broken, pkg).status == "invalid"
    assert calc.grade({"workbook": {"status": "missing"}, "pdf": {"status": "missing"}}, pkg).status == "fail"
    renamed = _facts(task, expected)
    renamed["workbook"]["sheets"][0]["name"] += " (2)"
    assert calc.grade(renamed, pkg).status == "fail"
    assert calc.grade(_facts(task, [str(v) + " " for v in expected]), pkg).status == "fail"


def test_pdf_token_match_is_whole_word():
    assert calc._has_token("K-210   SP6   Ben Lau", "Ben Lau")
    assert not calc._has_token("K-210   SP6   Ben Laurent", "Ben Lau")
    assert not calc._has_token("XK-2100 Ben Lau", "K-210")


def test_package_scripts_are_the_category_shims(tasks, tmp_path):
    task, workbook = tasks[0]
    pkg = _package(tmp_path, task, workbook)
    for script in (Path(calc.__file__).parent / "package").glob("*.py"):
        shutil.copy(script, pkg / script.name)
    from examples.experimental.row2_synth.shared.qualify import probes_for

    names = [p.name for p in probes_for(pkg)]
    assert names[:4] == ["reset", "reset_repeat", "noop", "golden"] and names[-1] == "reachability"
    assert "mistake.collateral" in names and "alternate.literal_values" in names
