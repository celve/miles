"""A minimal, byte-deterministic ODS writer: named sheets of strings and numbers, opened on a chosen sheet."""

import io
import zipfile
from xml.sax.saxutils import escape, quoteattr

_NS = (
    'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
    'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
    'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
    'xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" '
    'xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" '
    'xmlns:config="urn:oasis:names:tc:opendocument:xmlns:config:1.0" '
    'xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" office:version="1.2"'
)
_MANIFEST = f"""<?xml version="1.0" encoding="UTF-8"?>
<manifest:manifest {_NS}>
 <manifest:file-entry manifest:full-path="/" manifest:media-type="application/vnd.oasis.opendocument.spreadsheet"/>
 <manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>
 <manifest:file-entry manifest:full-path="styles.xml" manifest:media-type="text/xml"/>
 <manifest:file-entry manifest:full-path="settings.xml" manifest:media-type="text/xml"/>
</manifest:manifest>"""
_STYLES = f'<?xml version="1.0" encoding="UTF-8"?>\n<office:document-styles {_NS}/>'
_FIXED_TIME = (1980, 1, 1, 0, 0, 0)

Cell = str | int | float | None


def write_ods(sheets: list[tuple[str, list[list[Cell]]]], active_sheet: str, column_width_cm: float = 3.0) -> bytes:
    """ODS bytes for ``sheets`` (name, rows); the same input always gives the same bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        # ODF requires an uncompressed ``mimetype`` as the first entry.
        _add(z, "mimetype", "application/vnd.oasis.opendocument.spreadsheet", zipfile.ZIP_STORED)
        _add(z, "META-INF/manifest.xml", _MANIFEST)
        _add(z, "styles.xml", _STYLES)
        _add(z, "settings.xml", _settings(active_sheet))
        _add(z, "content.xml", _content(sheets, column_width_cm))
    return buf.getvalue()


def _add(z: zipfile.ZipFile, name: str, text: str, compress: int = zipfile.ZIP_DEFLATED) -> None:
    info = zipfile.ZipInfo(name, date_time=_FIXED_TIME)
    info.compress_type = compress
    z.writestr(info, text.encode())


def _content(sheets, column_width_cm: float) -> str:
    body = "".join(_table(name, rows) for name, rows in sheets)
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<office:document-content {_NS}>'
        '<office:automatic-styles><style:style style:name="co1" style:family="table-column">'
        f'<style:table-column-properties style:column-width="{column_width_cm}cm"/></style:style>'
        "</office:automatic-styles>"
        f"<office:body><office:spreadsheet>{body}</office:spreadsheet></office:body></office:document-content>"
    )


def _table(name: str, rows: list[list[Cell]]) -> str:
    width = max((len(r) for r in rows), default=1)
    out = [f"<table:table table:name={quoteattr(name)}>"]
    out.append(f'<table:table-column table:style-name="co1" table:number-columns-repeated="{width}"/>')
    for row in rows:
        out.append("<table:table-row>" + "".join(_cell(v) for v in row) + "</table:table-row>")
    out.append("</table:table>")
    return "".join(out)


def _cell(value: Cell) -> str:
    if value is None:
        return "<table:table-cell/>"
    if isinstance(value, bool):
        raise TypeError("booleans are not supported")
    if isinstance(value, (int, float)):
        return (
            f'<table:table-cell office:value-type="float" office:value="{value!r}">'
            f"<text:p>{value!r}</text:p></table:table-cell>"
        )
    return f'<table:table-cell office:value-type="string"><text:p>{escape(value)}</text:p></table:table-cell>'


def _settings(active_sheet: str) -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<office:document-settings {_NS}><office:settings>'
        '<config:config-item-set config:name="ooo:view-settings"><config:config-item-map-indexed config:name="Views">'
        '<config:config-item-map-entry><config:config-item config:name="ViewId" config:type="string">view1'
        "</config:config-item>"
        '<config:config-item config:name="ActiveTable" config:type="string">'
        f"{escape(active_sheet)}</config:config-item>"
        "</config:config-item-map-entry></config:config-item-map-indexed></config:config-item-set>"
        "</office:settings></office:document-settings>"
    )
