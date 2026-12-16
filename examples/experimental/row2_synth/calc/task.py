"""The Calc lookup category on the shared desktop: setup, reference solutions, probes, capture and verifier.

Every function takes the package directory and reads its ``task.json``; the package's own scripts are thin
shims over these, so the runner only ever sees ``setup(env)``, ``apply(env)``, ``capture``/``grade`` and probes.
Scripted states (golden, alternates, mistakes) close the desktop's Calc and edit the saved file over UNO; the
demonstration instead drives Calc's GUI through the learner's ``/execute`` interface.
"""

import functools
import json
import shlex
import time
from pathlib import Path

from examples.experimental.row2_synth.shared import readers
from examples.experimental.row2_synth.shared.qualify import Verdict

WORKBOOK_ASSET = "workbook.ods"
GUEST_DIR = "/tmp/row2-calc"
SETTLE_S = 3
_HERE = Path(__file__).parent
_STALE_REF = "Branches (old)"


def load_task(package_dir: Path) -> dict:
    return json.loads((Path(package_dir) / "task.json").read_text())


# --- setup ---------------------------------------------------------------------------------------------------


def setup(env, package_dir: Path) -> None:
    """Put the workbook in the home folder and open it in Calc on its chosen sheet."""
    task = load_task(package_dir)
    data = (Path(package_dir) / WORKBOOK_ASSET).read_bytes()
    env.put(task["file"], data)
    name = task["file"].rsplit("/", 1)[1]
    env.spawn(f"soffice --calc {shlex.quote(task['file'])}")
    env.wait_for(f"wmctrl -l | grep -qF {shlex.quote(name + ' - LibreOffice Calc')}", timeout=180, gui=True)
    time.sleep(SETTLE_S)
    # Calc on this image ignores an ODS's saved active sheet, so setup selects it with the keyboard.
    env.act(_go_to_sheet(task, task["active_sheet"]))
    if env.get(task["file"]) != data:
        raise RuntimeError("the workbook changed while Calc opened it")
    if task.get("pdf") and env.get(task["pdf"]) is not None:
        raise RuntimeError(f"{task['pdf']} exists before the attempt")


# --- scripted states -----------------------------------------------------------------------------------------


def golden(env, package_dir: Path) -> None:
    task = load_task(package_dir)
    _scripted(env, task, _formula_writes(task), pdf=_pdf(task))


def alternates(package_dir: Path) -> dict:
    """Other valid completions: literal values instead of formulas, and (PDF tasks) a whole-workbook PDF."""
    task = load_task(package_dir)
    values = _value_writes(task, list(task["expected"].values()))
    out = {"literal_values": lambda env: _scripted(env, task, values, pdf=_pdf(task))}
    if task.get("pdf"):
        out["whole_workbook_pdf"] = lambda env: _scripted(env, task, values, pdf=dict(_pdf(task), sheet=None))
    return out


def mistakes(package_dir: Path) -> dict:
    """Plausible wrong completions, each of which the verifier must score 0."""
    task = load_task(package_dir)
    pdf = _pdf(task)
    expected = list(task["expected"].values())
    out = {
        name: functools.partial(_scripted, task=task, writes=_value_writes(task, values), pdf=pdf)
        for name, values in mistake_values(task, dict(task["sheets"])).items()
    }
    out["partial"] = functools.partial(_scripted, task=task, writes=_value_writes(task, expected)[:-1], pdf=pdf)
    out["collateral"] = functools.partial(
        _scripted, task=task, writes=_formula_writes(task) + [_collateral(task)], pdf=pdf
    )
    if pdf:
        formulas = _formula_writes(task)
        out["missing_pdf"] = functools.partial(_scripted, task=task, writes=formulas, pdf=None)
        out["stale_pdf"] = functools.partial(_scripted, task=task, writes=formulas, pdf=dict(pdf, before_writes=True))
        column = _col(task["target"]["value_col"])
        rng = f"{column}2:{column}{task['target']['n_rows'] + 1}"
        out["value_column_only_pdf"] = functools.partial(
            _scripted, task=task, writes=formulas, pdf=dict(pdf, range=rng)
        )
    return out


def mistake_values(task: dict, sheets: dict) -> dict:
    """Target-column values for each value-level mistake, aligned with ``task["expected"]``."""
    t, attr = task["target"], task["ref"]["attr_index"]
    ref_rows = sheets[task["ref"]["sheet"]][1:]
    by_code = {r[0]: r for r in ref_rows}
    keys = [row[t["key_col"]] for row in sheets[t["sheet"]][1 : t["n_rows"] + 1]]
    neighbour = attr + 1 if attr < len(ref_rows[0]) else attr - 1
    out = {
        "neighbour_column": [by_code[k][neighbour - 1] for k in keys],
        "positional": [ref_rows[i % len(ref_rows)][attr - 1] for i in range(len(keys))],
    }
    if _STALE_REF in sheets:
        stale = {r[0]: r for r in sheets[_STALE_REF][1:]}
        out["stale_reference_sheet"] = [stale[k][attr - 1] for k in keys]
    return out


def noop(env, package_dir: Path) -> None:
    """The learner saves without changing anything."""
    env.act("pyautogui.hotkey('ctrl', 's'); time.sleep(2)")


# --- demonstration through the learner's interface -----------------------------------------------------------


def demonstrate(env, package_dir: Path) -> None:
    """Solve the task in Calc's GUI with keyboard actions only, as a learner would."""
    task = load_task(package_dir)
    t = task["target"]
    env.act(
        _go_to_sheet(task, t["sheet"])
        + f"pyautogui.hotkey('ctrl', 'home'); pyautogui.press('right', presses={t['value_col']}); pyautogui.press('down')"
    )
    env.act(f"pyautogui.write({_formula(task, 1)!r}, interval=0.02); pyautogui.press('enter')")
    if t["n_rows"] > 1:
        env.act(
            "pyautogui.press('up'); pyautogui.keyDown('shift'); "
            f"pyautogui.press('down', presses={t['n_rows'] - 1}); pyautogui.keyUp('shift'); pyautogui.hotkey('ctrl', 'd')"
        )
    env.act("pyautogui.hotkey('ctrl', 'home'); pyautogui.hotkey('ctrl', 's'); time.sleep(2)")
    if task.get("pdf"):
        # Help > Search Commands, then the PDF Options dialog (range: the selected sheet) and the save dialog.
        env.act("pyautogui.hotkey('shift', 'esc'); time.sleep(1.5); pyautogui.write('Export as PDF', interval=0.03)")
        env.act("time.sleep(1.5); pyautogui.press('enter'); time.sleep(3); pyautogui.press('enter'); time.sleep(3)")
        env.act("pyautogui.press('enter'); time.sleep(3)")
        env.wait_for(f"test -s {shlex.quote(task['pdf'])}", timeout=60)


# --- capture and verifier ------------------------------------------------------------------------------------


def capture(env, package_dir: Path, archive_dir: Path) -> dict:
    task = load_task(package_dir)
    facts = {"workbook": readers.read_workbook(env, task["file"], archive_dir)}
    if task.get("pdf"):
        facts["pdf"] = readers.read_pdf(env, task["pdf"], archive_dir)
    return facts


def grade(facts: dict, package_dir: Path) -> Verdict:
    """Pass only if the saved workbook is the original plus exactly the expected column, and any PDF shows it."""
    task = load_task(package_dir)
    wb = facts["workbook"]
    if wb["status"] == "error":
        return Verdict("invalid", (f"workbook reader: {wb.get('error', '')[:300]}",))
    if wb["status"] == "missing":
        return Verdict("fail", ("workbook missing",))
    reasons = _workbook_diffs(task, wb["sheets"])
    if task.get("pdf"):
        pdf = facts["pdf"]
        if pdf["status"] == "error":
            return Verdict("invalid", (f"pdf reader: {pdf.get('error', '')[:300]}",))
        reasons += ["pdf missing"] if pdf["status"] == "missing" else _pdf_diffs(task, pdf["pages"])
    return Verdict("fail", tuple(reasons)) if reasons else Verdict("pass", ())


def _workbook_diffs(task: dict, got_sheets: list) -> list[str]:
    want_names = [n for n, _ in task["sheets"]]
    got_names = [s["name"] for s in got_sheets]
    if got_names != want_names:
        return [f"sheets {got_names} != {want_names}"]
    t = task["target"]
    reasons = []
    for (name, rows), got in zip(task["sheets"], got_sheets, strict=True):
        want = [list(r) for r in rows]
        if name == t["sheet"]:
            for i, value in enumerate(task["expected"].values(), start=1):
                want[i][t["value_col"]] = value
        reasons += _grid_diffs(name, want, got["cells"], target_col=t["value_col"] if name == t["sheet"] else None)
    return reasons[:20]


def _grid_diffs(sheet: str, want: list, got: list, target_col: int | None) -> list[str]:
    out = []
    for r in range(max(len(want), len(got))):
        w_row = want[r] if r < len(want) else []
        g_row = got[r] if r < len(got) else []
        for c in range(max(len(w_row), len(g_row))):
            w = w_row[c] if c < len(w_row) else None
            g = g_row[c] if c < len(g_row) else None
            if not _same(w, g):
                kind = "answer" if c == target_col and r > 0 else "collateral"
                out.append(f"{kind} {sheet}!{_col(c)}{r + 1}: {g!r} != {w!r}")
    return out


def _same(want, got) -> bool:
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return abs(want - got) <= 1e-9 * max(1.0, abs(want))
    return want == got


def _pdf_diffs(task: dict, pages: list) -> list[str]:
    lines = [line for page in pages for line in page]
    missing = []
    for order_id, value in task["expected"].items():
        if not any(_has_token(line, order_id) and _has_token(line, _display(value)) for line in lines):
            missing.append(f"pdf has no row {order_id} with {_display(value)}")
    return missing[:20]


def _has_token(line: str, token: str) -> bool:
    i = line.find(token)
    while i >= 0:
        before, after = line[i - 1 : i], line[i + len(token) : i + len(token) + 1]
        if not before.strip() and not after.strip():
            return True
        i = line.find(token, i + 1)
    return False


def _display(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


# --- helpers -------------------------------------------------------------------------------------------------


def _pdf(task: dict) -> dict | None:
    return {"path": task["pdf"], "sheet": task["target"]["sheet"]} if task.get("pdf") else None


def _formula(task: dict, row: int) -> str:
    t, ref = task["target"], task["ref"]
    sheet = "'" + ref["sheet"].replace("'", "''") + "'"
    last = _col(len(dict(task["sheets"])[ref["sheet"]][0]) - 1)
    rng = f"${sheet}.$A$2:${last}${ref['n_rows'] + 1}"
    return f"=VLOOKUP({_col(t['key_col'])}{row + 1};{rng};{ref['attr_index']};0)"


def _formula_writes(task: dict) -> list[dict]:
    t = task["target"]
    return [
        {"sheet": t["sheet"], "row": r, "col": t["value_col"], "formula": _formula(task, r)}
        for r in range(1, t["n_rows"] + 1)
    ]


def _value_writes(task: dict, values: list) -> list[dict]:
    t = task["target"]
    return [{"sheet": t["sheet"], "row": r, "col": t["value_col"], "value": v} for r, v in enumerate(values, start=1)]


def _collateral(task: dict) -> dict:
    t = task["target"]
    header = dict(task["sheets"])[t["sheet"]][0]
    qty_col = header.index("Qty")
    qty = dict(task["sheets"])[t["sheet"]][1][qty_col]
    return {"sheet": t["sheet"], "row": 1, "col": qty_col, "value": qty + 1}


def _go_to_sheet(task: dict, sheet: str) -> str:
    """Keyboard actions that select ``sheet`` from any starting sheet: to the first one, then forward."""
    names = [n for n, _ in task["sheets"]]
    first = "pyautogui.hotkey('ctrl', 'pageup'); time.sleep(0.3); " * (len(names) - 1)
    return first + "pyautogui.hotkey('ctrl', 'pagedown'); time.sleep(0.3); " * names.index(sheet)


def _col(index: int) -> str:
    return chr(ord("A") + index)


def _scripted(env, task: dict, writes: list[dict], pdf: dict | None, save: bool = True) -> None:
    """Close the desktop's Calc, then edit the saved workbook over UNO."""
    name = task["file"].rsplit("/", 1)[1]
    env.run("pkill -x soffice.bin; sleep 2; true", check=False)
    env.run(f"rm -f {shlex.quote(task['file'].rsplit('/', 1)[0] + '/.~lock.' + name + '#')}")
    env.run(f"mkdir -p {GUEST_DIR}")
    env.put(f"{GUEST_DIR}/uno_guest.py", (Path(readers.__file__).parent / "uno_guest.py").read_text())
    env.put(f"{GUEST_DIR}/edit_guest.py", (_HERE / "edit_guest.py").read_text())
    env.put(f"{GUEST_DIR}/spec.json", json.dumps({"path": task["file"], "writes": writes, "save": save, "pdf": pdf}))
    env.run(f"cd {GUEST_DIR} && python3 edit_guest.py spec.json", timeout=180)
