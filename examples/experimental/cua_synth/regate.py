"""Re-gate existing records with the fidelity stages, each measured on its own.

Each record gets the 0/1/0 gate with near misses (`--near-misses`) and, independently of that outcome, the fidelity
judge's verdict (`--fidelity-judge`), so their effects can be counted apart and together. Writes `regated.jsonl`, one
row per record: `{id, world_id, gate, near_misses, judge, judge_error}`.

    python -m examples.experimental.cua_synth.regate --substrate fake --records admitted.jsonl --out /tmp/regate \
        --near-misses --fidelity-judge --base-url http://localhost:30000/v1 --model qwen3.8-27b --concurrency 16
"""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.experimental.cua_synth.calls import bound_log
from examples.experimental.cua_synth.fidelity import Fidelity
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.generator import ChatClient, CostLedger, Generator
from examples.experimental.cua_synth.record import TaskRecord
from examples.experimental.cua_synth.runner import SUBSTRATES, _parse_gpus, load
from examples.experimental.cua_synth.substrate import Substrate

logger = logging.getLogger(__name__)


def regate_one(
    substrate: Substrate, record: TaskRecord, *, near_misses: Fidelity | None, judge: Fidelity | None, attempts: int
) -> dict:
    record = record.model_copy(deep=True, update={"gate": None, "near_misses": []})
    if near_misses is not None:
        gate = near_misses.gate(substrate, record, attempts=attempts)
    else:
        gate = run_gate(substrate, record, attempts=attempts)
    row = {"id": record.id, "world_id": record.world_id, "gate": gate.model_dump(), "judge": None, "judge_error": None}
    row["near_misses"] = [p.model_dump() for p in record.near_misses]
    if judge is not None:
        try:
            row["judge"] = judge.verdict(substrate.world_context(record.world_id), record).model_dump()
        except Exception as e:
            row["judge_error"] = f"{type(e).__name__}: {e}"
    return row


def regate(
    substrate: Substrate,
    records: list[TaskRecord],
    out: Path,
    *,
    near_misses: Fidelity | None,
    judge: Fidelity | None,
    attempts: int = 3,
    concurrency: int = 1,
) -> list[dict]:
    """Rows land in `out` in input order; a record whose work raised is logged with `error` and the rest go on. Model
    calls go to `<out stem>.calls.jsonl` beside `out`, never `out` itself, unless a generator has its own log."""

    def work(record: TaskRecord) -> dict:
        try:
            return regate_one(substrate, record, near_misses=near_misses, judge=judge, attempts=attempts)
        except Exception as e:
            logger.warning("regate of %s failed", record.id, exc_info=True)
            return {"id": record.id, "world_id": record.world_id, "error": f"{type(e).__name__}: {e}"}

    rows = []
    generators = [stage.generator for stage in (near_misses, judge) if stage is not None]
    with out.open("x") as f, bound_log(generators, out.with_name(f"{out.stem}.calls.jsonl")), ThreadPoolExecutor(
        max_workers=concurrency
    ) as pool:
        for row in pool.map(work, records):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--substrate", required=True, help=f"one of {sorted(SUBSTRATES)} or module:Class")
    p.add_argument("--substrate-kwargs", default="{}", help="JSON object passed to the substrate's constructor")
    p.add_argument("--records", type=Path, required=True, help="JSONL of task records to re-gate")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--base-url", required=True, help="OpenAI-compatible base URL of the fidelity model")
    p.add_argument("--model", required=True)
    p.add_argument("--near-misses", action="store_true")
    p.add_argument("--fidelity-judge", action="store_true")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout-s", type=float, default=600)
    p.add_argument("--attempts", type=int, default=3, help="tries per gate check and per fidelity call")
    p.add_argument("--concurrency", type=int, default=1, help="records re-gated at once, one session each")
    p.add_argument("--gpus", action="append", default=[], metavar="MODEL=N",
                   help="GPUs serving a self-hosted model, which books its calls in engine-busy GPU-hours")  # fmt: skip
    args = p.parse_args(argv)
    if not (args.near_misses or args.fidelity_judge):
        p.error("ask for --near-misses, --fidelity-judge or both")

    substrate = load(args.substrate, SUBSTRATES)(**json.loads(args.substrate_kwargs))
    records = [TaskRecord.model_validate_json(line) for line in args.records.read_text().splitlines() if line.strip()]
    client = ChatClient.from_env(
        base_url=args.base_url, model=args.model, temperature=args.temperature, max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
    )  # fmt: skip
    ledger = CostLedger(gpus=_parse_gpus(args.gpus))
    gen = Generator(client, ledger)
    near = Fidelity(gen, near_misses=True, attempts=args.attempts) if args.near_misses else None
    judge = Fidelity(gen, judge=True, attempts=args.attempts) if args.fidelity_judge else None
    args.out.mkdir(parents=True, exist_ok=False)
    rows = regate(substrate, records, args.out / "regated.jsonl", near_misses=near, judge=judge,
                  attempts=args.attempts, concurrency=args.concurrency)  # fmt: skip
    (args.out / "cost.json").write_text(json.dumps(ledger.to_dict(), indent=2))
    return rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
