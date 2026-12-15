"""The desktop inventory's stub: provisional cells per single-app desktop family, for P2's explorer probe to fill.

No desktop menu or dialog has been reached through the X11 template yet, so these cells carry no evidence and the
planner hands them out only with `allow_provisional`. A probe try that reaches an operation adds a demonstrated cell
in the next inventory version. `multi_apps` is a cross-app family (deferred) and `pdf` names no app of its own.

    python -m examples.experimental.cua_synth.v2.stub_desktop
"""

from examples.experimental.cua_synth.adapters.desktop import FAMILY
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Cell, Evidence, Inventory

APPS = {
    "chrome": "Google Chrome",
    "gimp": "GIMP",
    "calc": "LibreOffice Calc",
    "impress": "LibreOffice Impress",
    "writer": "LibreOffice Writer",
    "thunderbird": "Thunderbird",
    "vlc": "VLC",
    "vscode": "VS Code",
    "os": "the Ubuntu desktop",
}
OPERATIONS = ("create", "edit", "delete", "settings")
# Cells beyond the stub: gedit is on the template though no ScaleCUA domain names it, each cell with the UI path that
# reaches it, as LIN-3989's scripted traces drove it (desktop_parity.TRACES).
ADDED = (
    (
        "edit",
        "gedit's open document: type, then Ctrl+S (the header bar's Save); LIN-3989 r4 gedit-append-save, gedit-replace-save",
    ),
    (
        "settings",
        "gedit's main menu (header bar, right) > Preferences > the grid-pattern option, which writes gsettings "
        "org.gnome.gedit.preferences.editor background-pattern; LIN-3989 r4 gedit-grid-pref",
    ),
)


def stub() -> Inventory:
    if unknown := sorted(set(APPS) - set(FAMILY.values())):
        raise ValueError(f"not desktop families: {unknown}")
    cells = tuple(
        Cell(substrate="desktop", family=f, app=f, app_name=name, operation=op, basis="provisional", added_in=1)
        for f, name in APPS.items()
        for op in OPERATIONS
    )
    inv = Inventory(
        substrate="desktop",
        version=1,
        derived_from={"method": "examples/experimental/cua_synth/v2/stub_desktop.py"},
        cells=cells,
    )
    for operation, path in ADDED:
        cell = Cell(
            substrate="desktop",
            family="text_editor",
            app="text_editor",
            app_name="gedit",
            operation=operation,
            evidence=(Evidence(source="audit", ref=path),),
            added_in=1,
        )
        inv = inv.with_cell(cell, reason=f"gedit {operation}, reached as {path}")
    return inv


if __name__ == "__main__":
    stub().save(INVENTORY_DIR / "desktop.json")
