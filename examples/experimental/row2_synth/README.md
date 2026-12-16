# Row 2 task synthesis: one Calc pipeline on shared utilities

A vertical slice of the Row 2 synthesis design: each category owns its pipeline, and only execution, reading and qualification are shared. This directory holds one category, LibreOffice Calc lookups (with an optional PDF export), and exactly the shared utilities it uses. Nothing here is generic for its own sake: a utility moves into `shared/` only because the Calc pipeline calls it and nothing in it names Calc.

| Path | Owner | What it does |
|---|---|---|
| [`shared/envelope.py`](shared/envelope.py) | shared | The six-field envelope (`task_id`, `category`, `group`, `instruction`, `package_ref`, `lineage_ref`). Refs pin a package directory and its lineage record by content digest; `resolve` refuses a package that changed. |
| [`shared/sandbox.py`](shared/sandbox.py) | shared | `Desktop`, the `env` every package script receives: a fresh AgentENV sandbox from the Row 2 desktop template ([`cua_eval/osworld/template.py`](../cua_eval/osworld/template.py)), shell and file access, and `act`, which runs learner-style pyautogui code through the guest server's `/execute`. `start_attempt` allocates one and calls the package's `setup(env)`. |
| [`shared/readers.py`](shared/readers.py) | shared | Typed readers with identity, status and capture time: a workbook (sheet names and visibility; each cell's value, displayed text and formula) through LibreOffice UNO ([`workbook_guest.py`](shared/workbook_guest.py), [`uno_guest.py`](shared/uno_guest.py)) and a PDF through `pdftotext -layout`. `missing` and `unreadable` (a file that is not a valid one of its kind) are the learner's failure; `error`, the reader breaking, invalidates the attempt. |
| [`shared/qualify.py`](shared/qualify.py) | shared | The gate. Each check runs on its own fresh desktop: reset and no-op score 0, golden and alternates 1, each targeted mistake (a `collateral` one required) 0, the demonstration 1; two resets give the same facts; re-grading archived facts gives the live verdict. |
| [`calc/generate.py`](calc/generate.py), [`calc/ods.py`](calc/ods.py) | Calc | Coverage cell → related tables (orders, a branch reference, decoy sheets such as a stale reference) → a byte-deterministic ODS. The expected column is a plain dictionary join; specs a planned mistake could pass are discarded before any desktop starts. |
| [`calc/task.py`](calc/task.py), [`calc/edit_guest.py`](calc/edit_guest.py) | Calc | Setup (open the workbook in Calc), golden patch (VLOOKUP formulas over UNO, save, export), alternates, mistakes, the GUI demonstration, capture and the verifier. |
| [`calc/package/`](calc/package) | Calc | The four scripts copied into every package (`initial_setup.py`, `golden_patch.py`, `verifier.py`, `probes.py`); the runner sees only these. |
| [`calc/pipeline.py`](calc/pipeline.py) | Calc | `generate` writes packages, lineage and envelopes; `qualify` resolves each envelope's package and lineage, refuses a package generated at another code revision, and runs the gate on the template the lineage recorded. |

## Run it

From the miles root, with the AgentENV endpoint and key set as for the desktop template (`E2B_API_URL`, `E2B_SANDBOX_URL`, `E2B_API_KEY` or `E2B_API_KEY_FILE`) and the template built once (`python -m examples.experimental.cua_eval.osworld.template`):

```bash
python -m examples.experimental.row2_synth.calc.pipeline generate --out /tmp/calc-batch --count 5 --seed 0
python -m examples.experimental.row2_synth.calc.pipeline qualify --batch /tmp/calc-batch --workers 8
python -m pytest -o addopts="" examples/experimental/row2_synth/tests   # no sandbox needed
```

`generate` needs no sandbox and makes no model call. A batch is `envelopes.jsonl`, `packages/<task_id>/` (`task.json` with the private answer, `workbook.ods`, the four scripts), `lineage/<task_id>.json` (seeds, coverage cell, asset digests, code revision, template), and after `qualify`, `qualification/<task_id>/<check>/` (facts, archived files) and `report.json`.

## The Calc tasks

Two groups share one generator. `lookup`: fill an empty column (manager, region or commission rate) on the orders sheet from a reference sheet by branch code, save in place, and change no other cell's contents and no sheet's name, order or visibility. `lookup_pdf`: the same, then export that sheet as a PDF with each row on one line and every value shown in full. Workbooks hold three to six sheets: decoys include an archived orders sheet and a stale copy of the reference table.

The verifier reads the saved workbook, not the window. The instruction names exactly what must stay unchanged, and the verifier checks all of it. It passes only if the sheets keep their names, order and visibility and every cell equals the original apart from the expected column, so a stale reference, a positional copy, a neighbouring column, a missing row or any other edited cell fails; because the fixtures hold literals only, a formula anywhere outside the answer column fails even when its value matches. The PDF must be the saved sheet's export: each of its rows, header included and as the saved workbook displays it, as one line holding exactly those cells in order, and no other line apart from Calc's default sheet-name header and page footer. Every cell must show its exact value (any decimal or percentage rendering passes; a format that blanks or rounds a cell fails), and the values themselves are the workbook check's job. A missing or non-PDF file fails, and so does one exported before the edits, one holding only the new column, a two-column ID/value report, or the whole workbook.

The mistakes the gate tries are `neighbour_column`, `positional`, `stale_reference_sheet` (when that decoy is present), `partial`, `collateral` (a changed Qty), `same_value_formula` (a Qty replaced by a formula giving the same value) and `hidden_sheet`, plus `missing_pdf`, `stale_pdf`, `value_column_only_pdf`, `blank_format_pdf` (answer cells formatted `;;;`), `whole_workbook_pdf` and `id_value_report_pdf` for `lookup_pdf`. The alternates are literal values instead of formulas, and the answer formatted as a percentage (`0.0%`). The demonstration is keyboard-only through `/execute`: go to the sheet, type one VLOOKUP, fill down, save, and for a PDF use Help > Search Commands, "Export as PDF", and accept both dialogs.

## Known limits

- The PDF check needs each row on one printed line, which the instruction asks for. Generated sheets fit one page width (3 cm columns); a row split across pages fails.
- Calc on this image ignores an ODS's saved active sheet, so every task opens on its first sheet (the sheet order is shuffled per task); the demonstration navigates from the first sheet.
- The workbook reader captures values and formulas, not cell formatting, so a formatting-only edit is not detected.
- Scripted states (golden, alternates, mistakes) close the desktop's Calc and edit the saved file over UNO; only the demonstration uses the GUI.
- Not built here, though the design calls for them: difficulty screening (eight attempts by the starting checkpoint), overlap checks against held-out tasks, the coverage planner and MCP tool conditions.
