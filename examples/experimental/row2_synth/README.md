# Row 2 task synthesis: one Calc pipeline on shared utilities

A vertical slice of the Row 2 synthesis design: each category owns its pipeline, and only execution, reading and qualification are shared. This directory holds one category, LibreOffice Calc lookups (with an optional PDF export), and exactly the shared utilities it uses. Nothing here is generic for its own sake: a utility moves into `shared/` only because the Calc pipeline calls it and nothing in it names Calc.

| Path | Owner | What it does |
|---|---|---|
| [`shared/envelope.py`](shared/envelope.py) | shared | The six-field envelope (`task_id`, `category`, `group`, `instruction`, `package_ref`, `lineage_ref`). Refs pin a package directory and its lineage record by content digest; `resolve` refuses a package that changed. |
| [`shared/sandbox.py`](shared/sandbox.py) | shared | `Desktop`, the `env` every package script receives: a fresh AgentENV sandbox from the Row 2 desktop template ([`cua_eval/osworld/template.py`](../cua_eval/osworld/template.py)), shell and file access, and `act`, which runs learner-style pyautogui code through the guest server's `/execute`. `start_attempt` allocates one and calls the package's `setup(env)`. |
| [`shared/readers.py`](shared/readers.py) | shared | Typed readers with identity, status and capture time: a workbook through LibreOffice UNO ([`workbook_guest.py`](shared/workbook_guest.py), [`uno_guest.py`](shared/uno_guest.py)) and a PDF through `pdftotext -layout`. `missing` is the learner's failure; `error` invalidates the attempt. |
| [`shared/qualify.py`](shared/qualify.py) | shared | The gate. Each check runs on its own fresh desktop: reset and no-op score 0, golden and alternates 1, each targeted mistake (a `collateral` one required) 0, the demonstration 1; two resets give the same facts; re-grading archived facts gives the live verdict. |
| [`calc/generate.py`](calc/generate.py), [`calc/ods.py`](calc/ods.py) | Calc | Coverage cell → related tables (orders, a branch reference, decoy sheets such as a stale reference) → a byte-deterministic ODS. The expected column is a plain dictionary join; specs a planned mistake could pass are discarded before any desktop starts. |
| [`calc/task.py`](calc/task.py), [`calc/edit_guest.py`](calc/edit_guest.py) | Calc | Setup (open the workbook in Calc and select its starting sheet), golden patch (VLOOKUP formulas over UNO, save, export), alternates, mistakes, the GUI demonstration, capture and the verifier. |
| [`calc/package/`](calc/package) | Calc | The four scripts copied into every package (`initial_setup.py`, `golden_patch.py`, `verifier.py`, `probes.py`); the runner sees only these. |
| [`calc/pipeline.py`](calc/pipeline.py) | Calc | `generate` writes packages, lineage and envelopes; `qualify` resolves each envelope and runs the gate. |

## Run it

From the miles root, with the AgentENV endpoint and key set as for the desktop template (`E2B_API_URL`, `E2B_SANDBOX_URL`, `E2B_API_KEY` or `E2B_API_KEY_FILE`) and the template built once (`python -m examples.experimental.cua_eval.osworld.template`):

```bash
python -m examples.experimental.row2_synth.calc.pipeline generate --out /tmp/calc-batch --count 5 --seed 0
python -m examples.experimental.row2_synth.calc.pipeline qualify --batch /tmp/calc-batch --workers 8
python -m pytest -o addopts="" examples/experimental/row2_synth/tests   # no sandbox needed
```

`generate` needs no sandbox and makes no model call. A batch is `envelopes.jsonl`, `packages/<task_id>/` (`task.json` with the private answer, `workbook.ods`, the four scripts), `lineage/<task_id>.json` (seeds, coverage cell, asset digests, code revision, template), and after `qualify`, `qualification/<task_id>/<check>/` (facts, archived files) and `report.json`.

## The Calc tasks

Two groups share one generator. `lookup`: fill an empty column (manager, region or commission rate) on the orders sheet from a reference sheet by branch code, save in place, leave everything else unchanged. `lookup_pdf`: the same, then export that sheet as a PDF. Workbooks hold three to six sheets: decoys include an archived orders sheet and a stale copy of the reference table.

The verifier reads the saved workbook, not the window. It passes only if every sheet equals the original apart from the expected column, so a stale reference, a positional copy, a neighbouring column, a missing row or any other edited cell fails. A PDF must show each order ID with its value on one line; a missing PDF fails, and one exported before the edits or holding only the new column fails too.

The mistakes the gate tries are `neighbour_column`, `positional`, `stale_reference_sheet` (when that decoy is present), `partial` and `collateral`, plus `missing_pdf`, `stale_pdf` and `value_column_only_pdf` for `lookup_pdf`. The alternates are literal values instead of formulas and, for `lookup_pdf`, a whole-workbook PDF. The demonstration is keyboard-only through `/execute`: change sheet, type one VLOOKUP, fill down, save, and for a PDF use Help > Search Commands, "Export as PDF", and accept both dialogs.

## Known limits

- The PDF check needs each row on one printed line. Generated sheets fit one page width (3 cm columns); a learner who widens columns until a row splits across pages fails the PDF check.
- Calc on this image ignores an ODS's saved active sheet, so setup selects the starting sheet with keyboard actions and does not check the visible sheet afterwards.
- Scripted states (golden, alternates, mistakes) close the desktop's Calc and edit the saved file over UNO; only the demonstration uses the GUI.
- Not built here, though the design calls for them: difficulty screening (eight attempts by the starting checkpoint), overlap checks against held-out tasks, the coverage planner and MCP tool conditions.
