"""Guest-side: apply scripted cell writes to a workbook, save it, and optionally export a PDF, through UNO.

    python3 edit_guest.py <spec.json>

spec: {"path", "writes": [{"sheet", "row", "col", "value" | "formula"}], "save": bool,
       "pdf": null | {"path", "sheet", "range": null | "D2:D9", "before_writes": bool}}
"""

import json
import sys

import uno
from uno_guest import load, office, props


def _export_pdf(doc, pdf):
    """Export one sheet (or one range of it), or the whole workbook when ``sheet`` is null."""
    options = props(FilterName="calc_pdf_Export")
    if pdf.get("sheet"):
        selection = doc.getSheets().getByName(pdf["sheet"])
        if pdf.get("range"):
            selection = selection.getCellRangeByName(pdf["range"])
        filter_data = uno.Any("[]com.sun.star.beans.PropertyValue", props(Selection=selection))
        options += props(FilterData=filter_data)
    doc.storeToURL(uno.systemPathToFileUrl(pdf["path"]), options)


def main(spec_path):
    spec = json.load(open(spec_path))
    pdf = spec.get("pdf")
    with office() as desktop:
        doc = load(desktop, spec["path"], read_only=False)
        try:
            if pdf and pdf.get("before_writes"):
                _export_pdf(doc, pdf)
            sheets = doc.getSheets()
            for w in spec["writes"]:
                cell = sheets.getByName(w["sheet"]).getCellByPosition(w["col"], w["row"])
                if "formula" in w:
                    cell.setFormula(w["formula"])
                elif isinstance(w["value"], str):
                    cell.setString(w["value"])
                else:
                    cell.setValue(w["value"])
            doc.calculateAll()
            if spec.get("save", True):
                doc.store()
            if pdf and not pdf.get("before_writes"):
                _export_pdf(doc, pdf)
        finally:
            doc.close(True)


if __name__ == "__main__":
    main(sys.argv[1])
