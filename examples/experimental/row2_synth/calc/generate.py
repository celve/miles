"""Calc lookup tasks: related tables in one workbook, a column to fill by key, and the expected rows computed here.

The expected values come from a plain dictionary join over the generated tables, never from the golden patch or
LibreOffice, so the verifier's answer is independent of the reference solution. A spec that would let a plausible
mistake (positional copy, neighbouring column, stale reference sheet) pass the verifier is discarded here, before
any desktop starts.
"""

import random
import string
from dataclasses import dataclass

from examples.experimental.row2_synth.calc.ods import write_ods
from examples.experimental.row2_synth.calc.task import mistake_values

GROUPS = ("lookup", "lookup_pdf")
GUEST_DIR = "/home/user"
REF_HEADER = ["Code", "Branch", "Region", "Manager", "Commission rate"]
ATTRS = {"Region": 3, "Manager": 4, "Commission rate": 5}
_ATTR_PHRASE = {"Region": "region", "Manager": "branch manager", "Commission rate": "commission rate"}
_FIRST = ["Ada", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hugo", "Ines", "Jonas", "Kira", "Liam", "Mei"]
_LAST = ["Wong", "Okafor", "Silva", "Novak", "Haddad", "Larsen", "Tanaka", "Moreau", "Kowalski", "Ruiz", "Iyer"]
_REGIONS = ["North", "South", "East", "West", "Central"]
_CITIES = ["Harbour", "Hillside", "Riverside", "Old Town", "Airport", "Lakeside", "Market", "Station", "Parkview"]
_TARGET_NAMES = ["Orders", "Q2 Orders", "April"]
_REF_NAMES = ["Branches", "Branch list", "Offices"]
_FILES = ["Orders", "branch_orders", "q2_sales"]
_DECOYS = ("Notes", "Orders 2025", "Branches (old)", "Summary")


class Discard(ValueError):
    """The sampled spec cannot make a sound task; the pipeline draws another."""


@dataclass(frozen=True)
class Cell:
    """A coverage cell: what kind of task to make, not how."""

    group: str
    n_sheets: int
    n_rows: int
    attr: str


def sample_cell(rng: random.Random, group: str) -> Cell:
    return Cell(group=group, n_sheets=rng.randint(3, 6), n_rows=rng.randint(6, 12), attr=rng.choice(list(ATTRS)))


def build_task(task_id: str, cell: Cell, seed: int) -> tuple[dict, bytes]:
    """The private task record and the workbook bytes for one coverage cell; raises ``Discard``."""
    rng = random.Random(seed)
    branches = _branches(rng, rng.randint(max(4, cell.n_rows // 2), 8))
    target_name, ref_name = rng.choice(_TARGET_NAMES), rng.choice(_REF_NAMES)
    key_col = rng.choice([1, 2])
    header = ["Order ID", "Branch", "Qty", "Amount"] if key_col == 1 else ["Order ID", "Date", "Branch", "Qty"]
    value_col = len(header)
    orders = _orders(
        rng, branches, cell.n_rows, key_col, prefix=rng.choice(string.ascii_uppercase[:-1])
    )  # "Z" is the archive decoy's
    target_rows = [header + [cell.attr]] + [row + [None] for row in orders]
    ref_rows = [REF_HEADER] + [list(b) for b in branches]

    decoys = rng.sample(_DECOYS, cell.n_sheets - 2)
    sheets = {target_name: target_rows, ref_name: ref_rows}
    sheets.update({name: _decoy(rng, name, branches, header, key_col, cell.attr) for name in decoys})
    order = list(sheets)
    rng.shuffle(order)

    by_code = {b[0]: b for b in branches}
    attr_index = ATTRS[cell.attr]
    expected = {row[0]: by_code[row[key_col]][attr_index - 1] for row in orders}
    task = {
        "task_id": task_id,
        "group": cell.group,
        "cell": cell.__dict__,
        "seed": seed,
        "file": f"{GUEST_DIR}/{rng.choice(_FILES)}.ods",
        "sheets": [[name, sheets[name]] for name in order],
        "target": {"sheet": target_name, "key_col": key_col, "value_col": value_col, "n_rows": len(orders)},
        "ref": {"sheet": ref_name, "n_rows": len(branches), "attr_index": attr_index},
        "attr": cell.attr,
        "expected": expected,
    }
    if cell.group == "lookup_pdf":
        task["pdf"] = task["file"][: -len(".ods")] + ".pdf"
    task["instruction"] = _instruction(task)
    _check_discriminates(task, by_code, sheets)
    workbook = write_ods([(n, sheets[n]) for n in order])
    return task, workbook


def _branches(rng: random.Random, n: int) -> list[list]:
    codes = rng.sample([f"{a}{b}{d}" for a in "NSEWC" for b in "KLMPR" for d in "123456789"], n)
    names = rng.sample(_CITIES, n)
    people = rng.sample([f"{f} {last}" for f in _FIRST for last in _LAST], n)
    rates = rng.sample(range(15, 61), n)
    return [[codes[i], names[i], rng.choice(_REGIONS), people[i], rates[i] / 1000] for i in range(n)]


def _orders(rng: random.Random, branches: list[list], n: int, key_col: int, prefix: str) -> list[list]:
    ids = sorted(rng.sample(range(100, 999), n))
    rows = []
    for i in ids:
        code = rng.choice(branches)[0]
        qty = rng.randint(1, 40)
        if key_col == 1:
            rows.append([f"{prefix}-{i}", code, qty, round(qty * rng.uniform(4, 60), 2)])
        else:
            rows.append([f"{prefix}-{i}", f"2026-04-{rng.randint(1, 30):02d}", code, qty])
    return rows


def _decoy(rng: random.Random, name: str, branches, header, key_col, attr) -> list[list]:
    if name == "Notes":
        return [["Exported from the order system"], ["Do not edit the Summary sheet by hand"]]
    if name == "Summary":
        return [["Metric", "Value"], ["Branches", len(branches)], ["Last refresh", "2026-04-30"]]
    if name == "Branches (old)":
        stale = [list(b) for b in branches]
        people = [b[3] for b in stale]
        for b, person in zip(stale, people[1:] + people[:1], strict=True):
            b[2], b[3], b[4] = rng.choice(_REGIONS), person, round(b[4] + 0.005, 3)
        return [REF_HEADER] + stale
    by_code = {b[0]: b for b in branches}
    old = _orders(rng, branches, 5, key_col, prefix="Z")
    return [header + [attr]] + [row + [by_code[row[key_col]][ATTRS[attr] - 1]] for row in old]


def _instruction(task: dict) -> str:
    t, ref = task["target"], task["ref"]
    file = task["file"].rsplit("/", 1)[1]
    key = task["sheets"][[n for n, _ in task["sheets"]].index(t["sheet"])][1][0][t["key_col"]]
    text = (
        f"In {file} in your home folder, fill the empty {task['attr']} column on the {t['sheet']} sheet with each "
        f"order's {_ATTR_PHRASE[task['attr']]} from the {ref['sheet']} sheet, matching on the {key} code. "
        "Save the workbook in place. Do not change any other cell's contents or any sheet's name, order or visibility."
    )
    if task.get("pdf"):
        text += (
            f" Then export the {t['sheet']} sheet as {task['pdf'].rsplit('/', 1)[1]} in the same folder,"
            " with each row of the sheet printed on one line and every value shown in full."
        )
    return text


def _check_discriminates(task: dict, by_code: dict, sheets: dict) -> None:
    """Every planned mistake must change at least two target cells, or the verifier could not tell it apart."""
    expected = list(task["expected"].values())
    if len(set(map(str, expected))) < 2:
        raise Discard("every order gets the same value")
    for name, values in mistake_values(task, sheets).items():
        if sum(a != b for a, b in zip(values, expected, strict=True)) < 2:
            raise Discard(f"mistake {name} is indistinguishable from the answer")
