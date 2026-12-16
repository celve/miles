"""The Calc lookup category on the shared desktop: setup, reference solutions, probes, capture and verifier.

Every function takes the package directory and reads its ``task.json``; the package's own scripts are thin
shims over these, so the runner only ever sees ``setup(env)``, ``apply(env)``, ``capture``/``grade`` and probes.
Scripted states (golden, alternates, mistakes) close the desktop's Calc and edit the saved file over UNO; the
demonstration instead drives Calc's GUI through the learner's ``/execute`` interface.
"""

import functools
import json
import re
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
    """Put the workbook in the home folder and open it in Calc, which shows its first sheet."""
    task = load_task(package_dir)
    data = (Path(package_dir) / WORKBOOK_ASSET).read_bytes()
    env.put(task["file"], data)
    name = task["file"].rsplit("/", 1)[1]
    env.spawn(f"soffice --calc {shlex.quote(task['file'])}")
    env.wait_for(f"wmctrl -l | grep -qF {shlex.quote(name + ' - LibreOffice Calc')}", timeout=180, gui=True)
    time.sleep(SETTLE_S)
    if env.get(task["file"]) != data:
        raise RuntimeError("the workbook changed while Calc opened it")
    if task.get("pdf") and env.get(task["pdf"]) is not None:
        raise RuntimeError(f"{task['pdf']} exists before the attempt")


# --- scripted states -----------------------------------------------------------------------------------------


def golden(env, package_dir: Path) -> None:
    task = load_task(package_dir)
    _scripted(env, task, _formula_writes(task), pdf=_pdf(task))


def alternates(package_dir: Path) -> dict:
    """Other valid completions: literal values instead of lookup formulas, and the answer formatted as a percentage."""
    task = load_task(package_dir)
    values = _value_writes(task, list(task["expected"].values()))
    percent = [dict(w, format="0.0%") for w in _formula_writes(task)]
    return {
        "literal_values": functools.partial(_scripted, task=task, writes=values, pdf=_pdf(task)),
        "percent_format": functools.partial(_scripted, task=task, writes=percent, pdf=_pdf(task)),
    }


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
        _scripted, task=task, writes=_formula_writes(task) + [_collateral(task, formula=False)], pdf=pdf
    )
    other = next(n for n, _ in task["sheets"] if n != task["target"]["sheet"])
    out["hidden_sheet"] = functools.partial(_scripted, task=task, writes=_formula_writes(task), pdf=pdf, hide=[other])
    out["same_value_formula"] = functools.partial(
        _scripted, task=task, writes=_formula_writes(task) + [_collateral(task, formula=True)], pdf=pdf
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
        blank = [dict(w, format=";;;") for w in formulas]
        out["blank_format_pdf"] = functools.partial(_scripted, task=task, writes=blank, pdf=pdf)
        out["whole_workbook_pdf"] = functools.partial(_scripted, task=task, writes=formulas, pdf=dict(pdf, sheet=None))
        report = [0, task["target"]["value_col"]]
        out["id_value_report_pdf"] = functools.partial(
            _scripted, task=task, writes=formulas, pdf=dict(pdf, columns=report)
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
    """Pass only if the saved workbook is the original plus exactly the expected column, and the PDF (if asked
    for) is that sheet's export: every row of it, each on one line, and nothing else."""
    task = load_task(package_dir)
    deliverables = {"workbook": facts["workbook"]} | ({"pdf": facts["pdf"]} if task.get("pdf") else {})
    if broken := [
        f"{k} reader: {v.get('error', '')[:300]}" for k, v in deliverables.items() if v["status"] == "error"
    ]:
        return Verdict("invalid", tuple(broken))
    reasons = [f"{k} {v['status']}" for k, v in deliverables.items() if v["status"] in ("missing", "unreadable")]
    if facts["workbook"]["status"] == "ok":
        reasons += _workbook_diffs(task, facts["workbook"]["sheets"])
    saved = {s["name"]: s for s in facts["workbook"].get("sheets", [])}.get(task["target"]["sheet"])
    if task.get("pdf") and facts["pdf"]["status"] == "ok":
        # The PDF is judged against the saved sheet, so without one it cannot pass.
        reasons += (
            _pdf_diffs(task["target"]["sheet"], saved, facts["pdf"]["pages"])
            if saved
            else ["pdf not checked: no saved sheet"]
        )
    return Verdict("fail", tuple(reasons)) if reasons else Verdict("pass", ())


def _workbook_diffs(task: dict, got_sheets: list) -> list[str]:
    want_names = [n for n, _ in task["sheets"]]
    got_names = [s["name"] for s in got_sheets]
    if got_names != want_names:
        return [f"sheets {got_names} != {want_names}"]
    t = task["target"]
    reasons = [f"collateral sheet {s['name']} hidden" for s in got_sheets if not s["visible"]]
    for (name, rows), got in zip(task["sheets"], got_sheets, strict=True):
        want = _final_rows(task) if name == t["sheet"] else rows
        reasons += _grid_diffs(name, want, got["cells"], target_col=t["value_col"] if name == t["sheet"] else None)
        # The fixtures hold literals only, so a formula outside the answer column is an edit even if its value matches.
        for key, formula in got["formulas"].items():
            r, c = map(int, key.split(","))
            if not (name == t["sheet"] and c == t["value_col"] and 1 <= r <= t["n_rows"]):
                reasons.append(f"collateral {name}!{_col(c)}{r + 1}: formula {formula}")
    return reasons[:20]


def _final_rows(task: dict) -> list[list]:
    t = task["target"]
    rows = [list(r) for r in dict(task["sheets"])[t["sheet"]]]
    for i, value in enumerate(task["expected"].values(), start=1):
        rows[i][t["value_col"]] = value
    return rows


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


def _pdf_diffs(sheet: str, saved: dict, pages: list) -> list[str]:
    """The PDF must be the saved sheet's export: its rows in order, as displayed, one line each holding exactly
    those cells, and no other line but the sheet-name header and page footer (Calc's print defaults). Every
    displayed cell must show its value in full (any decimal or percentage rendering of the exact number), so a
    format that blanks or rounds a cell fails; whether the values are right is the workbook check's job."""
    reasons = [
        f"pdf would not show {_col(c)}{r + 1} in full: {text!r} for {value!r}"
        for r, (cells, shown) in enumerate(zip(saved["cells"], saved["text"], strict=True))
        for c, (value, text) in enumerate(zip(cells, shown, strict=True))
        if value is not None and not _shows(value, text)
    ]
    rows = [r for r in ([v for v in row if v is not None] for row in saved["text"]) if r]
    lines = [
        line.strip()
        for page in pages
        for line in page
        if line.strip() and line.strip() != sheet and not re.fullmatch(r"Page \d+", line.strip())
    ]
    for i in range(max(len(rows), len(lines))):
        row, line = rows[i] if i < len(rows) else None, lines[i] if i < len(lines) else None
        if row is None:
            reasons.append(f"pdf line not in the {sheet} sheet: {line[:80]}")
        elif line is None:
            reasons.append(f"pdf has no line {' | '.join(row)}")
        elif not _is_row(line, row):
            reasons.append(f"pdf line {i + 1} is {line[:80]!r}, not {' | '.join(row)}")
    return reasons[:20]


def _shows(value, text: str) -> bool:
    if isinstance(value, str):
        return text == value
    t = text.replace(",", "").strip()
    try:
        shown = float(t[:-1]) / 100 if t.endswith("%") else float(t)
    except ValueError:
        return False
    return abs(shown - value) <= 1e-9 * max(1.0, abs(value))


def _is_row(line: str, cells: list[str]) -> bool:
    """``line`` is exactly ``cells`` in order, separated by whitespace."""
    rest = line
    for cell in cells:
        if not rest.startswith(cell) or (rest[len(cell) : len(cell) + 1].strip()):
            return False
        rest = rest[len(cell) :].lstrip()
    return rest == ""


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


def _collateral(task: dict, formula: bool) -> dict:
    """An edit to the first order's Qty: a new value, or the same value as a formula."""
    t = task["target"]
    header = dict(task["sheets"])[t["sheet"]][0]
    qty_col = header.index("Qty")
    qty = dict(task["sheets"])[t["sheet"]][1][qty_col]
    edit = {"formula": f"={qty}+0"} if formula else {"value": qty + 1}
    return {"sheet": t["sheet"], "row": 1, "col": qty_col, **edit}


def _go_to_sheet(task: dict, sheet: str) -> str:
    """Keyboard actions that select ``sheet`` from any starting sheet: to the first one, then forward."""
    names = [n for n, _ in task["sheets"]]
    first = "pyautogui.hotkey('ctrl', 'pageup'); time.sleep(0.3); " * (len(names) - 1)
    return first + "pyautogui.hotkey('ctrl', 'pagedown'); time.sleep(0.3); " * names.index(sheet)


def _col(index: int) -> str:
    return chr(ord("A") + index)


def _scripted(env, task: dict, writes: list[dict], pdf: dict | None, hide: tuple = ()) -> None:
    """Close the desktop's Calc, then edit the saved workbook over UNO."""
    name = task["file"].rsplit("/", 1)[1]
    env.run("pkill -x soffice.bin; sleep 2; true", check=False)
    env.run(f"rm -f {shlex.quote(task['file'].rsplit('/', 1)[0] + '/.~lock.' + name + '#')}")
    env.run(f"mkdir -p {GUEST_DIR}")
    env.put(f"{GUEST_DIR}/uno_guest.py", (Path(readers.__file__).parent / "uno_guest.py").read_text())
    env.put(f"{GUEST_DIR}/edit_guest.py", (_HERE / "edit_guest.py").read_text())
    env.put(
        f"{GUEST_DIR}/spec.json", json.dumps({"path": task["file"], "writes": writes, "hide": list(hide), "pdf": pdf})
    )
    env.run(f"cd {GUEST_DIR} && python3 edit_guest.py spec.json", timeout=180)
