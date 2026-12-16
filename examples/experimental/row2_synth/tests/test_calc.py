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
    data = write_ods(sheets)
    assert data == write_ods(sheets)
    z = zipfile.ZipFile(io.BytesIO(data))
    first = z.infolist()[0]
    assert (first.filename, first.compress_type) == ("mimetype", zipfile.ZIP_STORED)
    assert _ods_sheets(data) == [("Notes", [["a & <b>"]]), ("Data", [["x", "y"], [1.0, 2.5], [None, "z"]])]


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


def _shown(v, fmt=None):
    """A cell as Calc displays it: General format, or a percentage with one decimal."""
    if v is None:
        return v
    if fmt == "blank":
        return ""
    if isinstance(v, str):
        return v
    if fmt == "percent":
        return f"{v * 100:.1f}%"
    if fmt == "rounded":
        return f"{v:.1f}"
    return str(int(v)) if float(v).is_integer() else f"{v:.10g}"


def _facts(task, values=None, extra=None, pdf="rows", formulas=None, hidden=(), answer_format=None):
    """What the readers would report after writing ``values`` into the target column and exporting a PDF."""
    sheets = copy.deepcopy(task["sheets"])
    t = task["target"]
    for name, rows in sheets:
        if name == t["sheet"] and values is not None:
            for i, v in enumerate(values, start=1):
                rows[i][t["value_col"]] = v
    for sheet, r, c, v in extra or []:
        dict(sheets)[sheet][r][c] = v
    text = {
        n: [
            [
                _shown(v, answer_format if (n == t["sheet"] and c == t["value_col"] and r) else None)
                for c, v in enumerate(row)
            ]
            for r, row in enumerate(rows)
        ]
        for n, rows in sheets
    }
    wb = {
        "status": "ok",
        "sheets": [
            {
                "name": n,
                "visible": n not in hidden,
                "cells": _floats(rows),
                "text": text[n],
                "formulas": (formulas or {}).get(n, {}),
            }
            for n, rows in sheets
        ],
    }
    facts = {"workbook": wb}
    if task.get("pdf"):
        original = {n: [[_shown(v) for v in row] for row in rows] for n, rows in task["sheets"]}
        shown = original if pdf == "stale" else text
        facts["pdf"] = (
            {"status": pdf} if pdf in ("missing", "unreadable") else {"status": "ok", "pages": _pages(t, shown, pdf)}
        )
    return facts


def _pages(t, text, mode):
    def lines(rows, cols=None):
        return [
            "   ".join(v for i, v in enumerate(row) if v is not None and (cols is None or i in cols)) for row in rows
        ]

    target = text[t["sheet"]]
    if mode == "column":
        return [[t["sheet"], *lines(target[1:], {t["value_col"]}), "Page 1"]]
    if mode == "report":
        return [["Report", *lines(target, {0, t["value_col"]}), "Page 1"]]
    pages = [[t["sheet"], *lines(target), "Page 1"]]
    if mode == "reversed":
        return [[t["sheet"], *lines(target[:1]), *reversed(lines(target[1:])), "Page 1"]]
    if mode == "duplicated":
        return pages + pages
    if mode == "workbook":
        pages += [[n, *lines(rows), f"Page {i + 2}"] for i, (n, rows) in enumerate(text.items()) if n != t["sheet"]]
    return pages


def _qty_cell(task):
    t = task["target"]
    rows = dict(task["sheets"])[t["sheet"]]
    return rows[0].index("Qty"), rows[1][rows[0].index("Qty")]


def test_verifier_scores_each_probe_on_its_side(tasks, tmp_path):
    for task, workbook in tasks:
        pkg = _package(tmp_path, task, workbook)
        t = task["target"]
        expected = list(task["expected"].values())
        assert calc.grade(_facts(task, expected), pkg).status == "pass"
        answer_formulas = {t["sheet"]: {f"{r},{t['value_col']}": "=VLOOKUP(...)" for r in range(1, t["n_rows"] + 1)}}
        assert calc.grade(_facts(task, expected, formulas=answer_formulas), pkg).status == "pass"
        assert calc.grade(_facts(task), pkg).status == "fail"
        for name, values in calc.mistake_values(task, dict(task["sheets"])).items():
            assert calc.grade(_facts(task, values), pkg).status == "fail", name
        assert calc.grade(_facts(task, expected[:-1]), pkg).status == "fail"
        qty_col, qty = _qty_cell(task)
        verdict = calc.grade(_facts(task, expected, extra=[(t["sheet"], 1, qty_col, qty + 1)]), pkg)
        assert verdict.status == "fail" and verdict.reasons[0].startswith("collateral")
        same_value = _facts(task, expected, formulas={t["sheet"]: {f"1,{qty_col}": f"={qty}+0"}})
        assert calc.grade(same_value, pkg).reasons == (
            f"collateral {t['sheet']}!{calc._col(qty_col)}2: formula ={qty}+0",
        )
        other = next(n for n, _ in task["sheets"] if n != t["sheet"])
        assert calc.grade(_facts(task, expected, extra=[(other, 0, 0, "edited")]), pkg).status == "fail"
        if task.get("pdf"):
            assert calc.grade(_facts(task, expected, pdf="missing"), pkg).reasons == ("pdf missing",)
            assert calc.grade(_facts(task, expected, pdf="unreadable"), pkg).reasons == ("pdf unreadable",)
            for mode in ("column", "report", "workbook", "stale", "reversed", "duplicated"):
                assert calc.grade(_facts(task, expected, pdf=mode), pkg).status == "fail", mode
            assert calc.grade(_facts(task, expected, answer_format="percent"), pkg).status == "pass"
            assert calc.grade(_facts(task, expected, answer_format="blank"), pkg).status == "fail"
            if task["attr"] == "Commission rate":
                assert calc.grade(_facts(task, expected, answer_format="rounded"), pkg).status == "fail"
        hidden = calc.grade(_facts(task, expected, hidden=(other,)), pkg)
        assert hidden.reasons == (f"collateral sheet {other} hidden",)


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
    assert calc.grade({"workbook": {"status": "unreadable"}, "pdf": {"status": "missing"}}, pkg).status == "fail"
    renamed = _facts(task, expected)
    renamed["workbook"]["sheets"][0]["name"] += " (2)"
    assert calc.grade(renamed, pkg).status == "fail"
    assert calc.grade(_facts(task, [str(v) + " " for v in expected]), pkg).status == "fail"


def test_pdf_row_match_is_exact():
    assert calc._is_row("K-210   SP6   25   Ben Lau", ["K-210", "SP6", "25", "Ben Lau"])
    assert not calc._is_row("K-210   SP6   25   Ben Laurent", ["K-210", "SP6", "25", "Ben Lau"])
    assert not calc._is_row("K-210   Ben Lau", ["K-210", "SP6", "25", "Ben Lau"])
    assert not calc._is_row("K-210   SP6   25   Ben Lau   extra", ["K-210", "SP6", "25", "Ben Lau"])


def test_package_scripts_are_the_category_shims(tasks, tmp_path):
    task, workbook = tasks[0]
    pkg = _package(tmp_path, task, workbook)
    for script in (Path(calc.__file__).parent / "package").glob("*.py"):
        shutil.copy(script, pkg / script.name)
    from examples.experimental.row2_synth.shared.qualify import probes_for

    names = [p.name for p in probes_for(pkg)]
    assert names[:4] == ["reset", "reset_repeat", "noop", "golden"] and names[-1] == "reachability"
    assert "mistake.collateral" in names and "alternate.literal_values" in names
