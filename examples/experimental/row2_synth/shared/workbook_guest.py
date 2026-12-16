"""Guest-side: print one workbook's sheets as typed cells (JSON), read through LibreOffice UNO.

    python3 workbook_guest.py <path>
"""

import json
import sys

import uno
from uno_guest import load, office

EMPTY, TEXT, FORMULA = (uno.Enum("com.sun.star.table.CellContentType", k) for k in ("EMPTY", "TEXT", "FORMULA"))


def _cell(cell):
    kind = cell.getType()
    if kind == EMPTY:
        return None, None
    if kind == FORMULA:
        if cell.getError():
            return cell.getString(), cell.getFormula()
        # FormulaResultType2: 1 value, 2 text (com.sun.star.sheet.FormulaResult).
        value = cell.getValue() if cell.FormulaResultType2 == 1 else cell.getString()
        return value, cell.getFormula()
    return (cell.getString() if kind == TEXT else cell.getValue()), None


def _sheet(sheet):
    cursor = sheet.createCursor()
    cursor.gotoEndOfUsedArea(False)
    end = cursor.getRangeAddress()
    rows, formulas = [], {}
    for r in range(end.EndRow + 1):
        row = []
        for c in range(end.EndColumn + 1):
            value, formula = _cell(sheet.getCellByPosition(c, r))
            row.append(value)
            if formula is not None:
                formulas[f"{r},{c}"] = formula
        rows.append(row)
    while rows and all(v is None for v in rows[-1]):
        rows.pop()
    return {"name": sheet.getName(), "cells": rows, "formulas": formulas}


def main(path):
    with office() as desktop:
        try:
            doc = load(desktop, path, read_only=True)
        except Exception as e:  # LibreOffice is up but cannot open this file: the file is at fault.
            json.dump({"unreadable": f"{type(e).__name__}: {e}"}, sys.stdout)
            return
        try:
            doc.calculateAll()
            sheets = doc.getSheets()
            out = [_sheet(sheets.getByIndex(i)) for i in range(sheets.getCount())]
        finally:
            doc.close(True)
    json.dump({"sheets": out}, sys.stdout)


if __name__ == "__main__":
    main(sys.argv[1])
