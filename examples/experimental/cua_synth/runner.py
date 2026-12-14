"""Generate, gate and emit tasks for one substrate and strategy.

Example (self-hosted generator, fake substrate):
    python -m examples.experimental.cua_synth.runner --substrate fake --strategy zero_shot --count 20 \
        --out /tmp/cua_synth/run1 --split-file /tmp/cua_synth/fake_splits.json \
        --base-url http://localhost:30000/v1 --model Qwen/Qwen3-32B
"""

import argparse
import importlib
import json
import logging
import math
import os
import queue
import random
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from examples.experimental.cua_synth.calls import CallLog, new_call_id
from examples.experimental.cua_synth.fidelity import Fidelity
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.generator import ChatClient, CostLedger, Generator, InvalidCandidate, prompt_hash
from examples.experimental.cua_synth.record import GateResult, Provenance, TaskRecord
from examples.experimental.cua_synth.splits import SplitError, SplitFile, load_or_create
from examples.experimental.cua_synth.strategy import Request, Strategy
from examples.experimental.cua_synth.substrate import CandidateError, Substrate

logger = logging.getLogger(__name__)

SUBSTRATES = {
    "fake": "examples.experimental.cua_synth.fake:FakeSubstrate",
    "harbor_worlds": "examples.experimental.cua_synth.adapters.harbor_worlds:HarborWorlds",
    "browser_page": "examples.experimental.cua_synth.adapters.browser_page:BrowserPageSubstrate",
    "desktop": "examples.experimental.cua_synth.adapters.desktop:DesktopSubstrate",
}
STRATEGIES = {
    "zero_shot": "examples.experimental.cua_synth.strategy:ZeroShot",
    "parameter_variation": "examples.experimental.cua_synth.strategies.parameter_variation:ParameterVariation",
    "failure_driven": "examples.experimental.cua_synth.strategies.failure_driven:FailureDriven",
    "two_app_handoff": "examples.experimental.cua_synth.strategies.two_app_handoff:TwoAppHandoff",
}
_OUTPUTS = ("admitted", "rejected", "aborted", "invalid", "generator_error")


def load(spec: str, registry: dict[str, str]):
    """Resolve a registry name or a `module:attr` path."""
    module, attr = registry.get(spec, spec).split(":")
    cls = getattr(importlib.import_module(module), attr)  # config-access-exempt: CLI names a class by module:attr
    return cls


class NativeConversionError(Exception):
    pass


def emit(record: TaskRecord, split_file: SplitFile, substrate: Substrate, out: IO[str]) -> None:
    """Write an admitted record, refusing one whose world or family crosses splits."""
    split_file.check(record)
    try:
        native = substrate.to_native(record)
    except Exception as e:
        raise NativeConversionError(f"{type(e).__name__}: {e}") from e
    record.native = native
    out.write(record.to_jsonl() + "\n")


def _emit_or_abort(record: TaskRecord, split_file: SplitFile, substrate: Substrate, out: IO[str]) -> str:
    """Emit an admitted record; a failed native conversion is infra, so the record becomes aborted, unless the
    substrate raised `CandidateError`, which rejects it."""
    try:
        emit(record, split_file, substrate, out)
    except NativeConversionError as e:
        logger.warning("to_native failed for %s", record.id, exc_info=True)
        if isinstance(e.__cause__, CandidateError):
            update = {"status": "rejected", "reason": f"candidate_error:to_native: {e.__cause__}"}
        else:
            update = {"status": "aborted", "reason": f"infra:to_native:{e}"}
        record.gate = record.gate.model_copy(update=update)
    return record.gate.status


@dataclass
class _Outcome:
    """What one worker produced for one request; the main thread does all bookkeeping from it."""

    request: Request
    provenance: Provenance
    record: TaskRecord | None = None
    invalid: InvalidCandidate | None = None
    error: str | None = None  # the generator call raised something other than an invalid candidate


def _work(
    req: Request,
    provenance: Provenance,
    *,
    family: str,
    split: str,
    substrate: Substrate,
    generator: Generator | None,
    screen,
    admitted_ids: set[str],
    attempts: int,
    fidelity: Fidelity | None = None,
) -> _Outcome:
    """Generate, screen and gate one candidate; it skips the gate for an id already admitted."""
    outcome = _Outcome(request=req, provenance=provenance)
    try:
        candidate = (
            req.candidate
            if req.candidate is not None
            else generator.generate(req.messages, call_id=provenance.call_id, context={"world_id": req.world_id})
        )
    except InvalidCandidate as e:
        outcome.invalid = e
        return outcome
    except Exception as e:
        logger.warning("generator call failed for %s", req.world_id, exc_info=True)
        outcome.error = f"{type(e).__name__}: {e}"
        return outcome
    record = TaskRecord.from_candidate(
        candidate,
        substrate=substrate.name,
        world_id=req.world_id,
        world_family=family,
        split=split,
        provenance=provenance,
    )
    outcome.record = record
    if record.id in admitted_ids:
        return outcome
    cause = screen(req, candidate) if screen is not None else None
    if cause is not None:
        record.gate = GateResult(status="rejected", reason=f"screen_{cause}")
    elif fidelity is not None:
        record.gate = fidelity.gate(substrate, record, attempts=attempts)
    else:
        record.gate = run_gate(substrate, record, attempts=attempts)
    return outcome


class _Books:
    """Output files, counts, causes and admitted ids, touched only by the main thread."""

    def __init__(self, out_dir: Path, split_file: SplitFile, substrate: Substrate):
        self.files = {k: (out_dir / f"{k}.jsonl").open("x") for k in _OUTPUTS}
        self.split_file, self.substrate = split_file, substrate
        self.counts, self.causes, self.admitted_ids = Counter(), Counter(), set()

    def take(self, outcome: _Outcome) -> None:
        if outcome.invalid is not None:
            self.counts["invalid"] += 1
            self.causes["invalid_candidate"] += 1
            row = {
                "world_id": outcome.request.world_id,
                "provenance": outcome.provenance.model_dump(),
                "error": str(outcome.invalid),
                "raw": outcome.invalid.raw,
            }
            self.files["invalid"].write(json.dumps(row) + "\n")
            self.files["invalid"].flush()
            return
        record = outcome.record
        if record is None:
            self.counts["generator_error"] += 1
            self.causes["generator_error"] += 1
            row = {
                "world_id": outcome.request.world_id,
                "provenance": outcome.provenance.model_dump(),
                "error": outcome.error,
            }
            self.files["generator_error"].write(json.dumps(row) + "\n")
            self.files["generator_error"].flush()
            return
        if record.gate is None or (record.gate.status == "admitted" and record.id in self.admitted_ids):
            self.causes["duplicate"] += 1
            return
        status = record.gate.status
        if status == "admitted":
            status = _emit_or_abort(record, self.split_file, self.substrate, self.files["admitted"])
        if status == "admitted":
            self.admitted_ids.add(record.id)
        self.counts[status] += 1
        if status != "admitted":
            self.causes[record.gate.reason.split(":")[0]] += 1
            self.files[status].write(record.to_jsonl() + "\n")
        self.files[status].flush()

    def close(self) -> None:
        for f in self.files.values():
            f.close()


class _Pool:
    """Runs work on up to `size` threads, handing each outcome to `take` in true completion order; size 1 runs inline."""

    def __init__(self, size: int, take):
        self.size, self.take, self.in_flight = size, take, 0
        self.executor = ThreadPoolExecutor(max_workers=size) if size > 1 else None
        self.done: queue.Queue[Future] = queue.Queue()

    def submit(self, fn, /, **kwargs) -> None:
        if self.executor is None:
            self.take(fn(**kwargs))
            return
        self.executor.submit(fn, **kwargs).add_done_callback(self.done.put)
        self.in_flight += 1
        if self.in_flight >= self.size:
            self._take_next()

    def _take_next(self) -> None:
        future = self.done.get()
        self.in_flight -= 1
        self.take(future.result())

    def drain(self) -> None:
        """Record every submitted outcome, even after a failure, then raise the first error among them."""
        first = None
        while self.in_flight:
            try:
                self._take_next()
            except Exception as e:
                first = first or e
        if self.executor is not None:
            self.executor.shutdown()
        if first is not None:
            raise first


def run(
    *,
    substrate: Substrate,
    strategy: Strategy,
    generator: Generator | None,
    split_file: SplitFile,
    count: int,
    out_dir: Path,
    seed: int = 0,
    attempts: int = 3,
    concurrency: int = 1,
    fidelity: Fidelity | None = None,
) -> dict:
    """Generate and gate up to `concurrency` candidates at once (1 runs on the caller's thread), recording outcomes
    in completion order; a failed run still records the work already submitted and writes a summary with `error`."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    all_worlds = substrate.list_worlds()
    pool = split_file.assignments(all_worlds)
    worlds = [w for w in all_worlds if pool[w.id][1] == "train"]
    assignment = {w.id: pool[w.id] for w in worlds}
    screen = getattr(strategy, "screen", None)  # config-access-exempt: Strategy.screen is optional
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    books = _Books(out_dir, split_file, substrate)
    unlogged = [g for g in (generator, fidelity and fidelity.generator) if g is not None and g.log is None]
    log = CallLog(out_dir / "calls.jsonl")
    for g in unlogged:  # the run's own calls.jsonl unless the caller gave a log; unbound again at the end
        g.log = log
    workers = _Pool(concurrency, books.take)
    start, failure, drain_failure = time.monotonic(), None, None
    try:
        for yielded in strategy.requests(substrate, worlds, count, random.Random(seed)):
            req = yielded.model_copy(deep=True)  # the strategy may reuse and mutate what it yielded
            if req.world_id not in assignment:
                raise SplitError(
                    f"strategy {strategy.name} asked for world {req.world_id!r}, which is not in the pool's train split"
                )
            family, split = assignment[req.world_id]
            built = req.candidate is not None
            if not built and generator is None:
                raise ValueError(f"strategy {strategy.name} needs a generator: set --base-url and --model")
            provenance = Provenance(
                strategy=req.strategy,
                parent_task=req.parent_task,
                binding=req.binding,
                generator_model=None if built else generator.model,
                prompt_hash=None if built else prompt_hash(req.messages),
                call_id=None if built else new_call_id(),
            )
            workers.submit(
                _work, req=req, provenance=provenance, family=family, split=split, substrate=substrate,
                generator=generator, screen=screen, admitted_ids=books.admitted_ids, attempts=attempts,
                fidelity=fidelity,
            )  # fmt: skip
    except BaseException as e:
        failure = e
    try:
        workers.drain()
    except Exception as e:
        if failure is None:
            failure = e
        else:
            drain_failure = e
            logger.error("recording submitted work after %r also failed", failure, exc_info=True)
    books.close()
    log.close()
    for g in unlogged:
        g.log = None
    ledger = generator.ledger if generator is not None else CostLedger()
    summary = _summary(
        substrate.name, strategy.name, count, books.counts, books.causes, ledger, time.monotonic() - start
    )
    for key, error in (("error", failure), ("drain_error", drain_failure)):
        if error is not None:
            summary[key] = f"{type(error).__name__}: {error}"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if failure is not None:
        raise failure
    return summary


def _summary(
    substrate: str, strategy: str, requested: int, counts: Counter, causes: Counter, ledger: CostLedger, wall_s: float
) -> dict:
    admitted, gated = counts["admitted"], counts["admitted"] + counts["rejected"]
    tokens = sum(c.prompt_tokens + c.completion_tokens for c in ledger.models.values())
    gpu_hours = ledger.total_gpu_hours
    return {
        "substrate": substrate,
        "strategy": strategy,
        "requested": requested,
        **{k: counts[k] for k in _OUTPUTS},
        "yield": admitted / requested if requested else 0.0,
        "gate_pass_rate": admitted / gated if gated else 0.0,
        "rejection_causes": dict(causes),
        "cost": ledger.to_dict(),
        "total_usd": ledger.total_usd,
        "usd_per_admitted": ledger.total_usd / admitted if admitted else None,
        "total_gpu_hours": gpu_hours,
        "gpu_hours_per_admitted": gpu_hours / admitted if admitted else None,
        "unbooked_models": ledger.unbooked,
        "tokens_per_admitted": tokens / admitted if admitted else None,
        "wall_s": wall_s,
    }


def _parse_gpus(items: list[str]) -> dict[str, float]:
    gpus = {}
    for item in items:
        model, _, count = item.rpartition("=")
        gpus[model] = float(count)
        if not model or not math.isfinite(gpus[model]) or gpus[model] <= 0:
            raise ValueError(f"--gpus takes MODEL=N with N a positive number of GPUs, not {item!r}")
    return gpus


def _parse_prices(items: list[str]) -> dict[str, tuple[float, float]]:
    prices = {}
    for item in items:
        model, _, rates = item.rpartition("=")
        p_in, p_out = (float(x) for x in rates.split(","))
        prices[model] = (p_in, p_out)
    return prices


def add_fidelity_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--near-misses", action=argparse.BooleanOptionalAction, default=None,
                   help="gate on near misses from a separate adversarial call (default: on whenever a model is set)")  # fmt: skip
    p.add_argument("--fidelity-judge", action="store_true", help="reject what a fidelity judge says disagrees")
    p.add_argument("--fidelity-temperature", type=float, default=0.6, help="sampling temperature of both calls")


def fidelity_from_args(args: argparse.Namespace, generator: Generator | None) -> Fidelity | None:
    """Both fidelity calls go to the generator's endpoint and model, billed to its ledger; near misses default to on
    with a model and off without one, and `--no-near-misses` turns them off for an ablation."""
    near_misses = generator is not None if args.near_misses is None else args.near_misses
    if not (near_misses or args.fidelity_judge):
        return None
    if generator is None:
        raise ValueError("--near-misses and --fidelity-judge need a model: set --base-url and --model")
    client = ChatClient(
        base_url=generator.client.base_url, model=generator.client.model, api_key=generator.client.api_key,
        temperature=args.fidelity_temperature, max_tokens=generator.client.max_tokens,
        timeout_s=generator.client.timeout_s,
    )  # fmt: skip
    return Fidelity(Generator(client, generator.ledger, generator.log), near_misses=near_misses,
                    judge=args.fidelity_judge, attempts=args.attempts)  # fmt: skip


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--substrate", required=True, help=f"one of {sorted(SUBSTRATES)} or module:Class")
    p.add_argument("--substrate-kwargs", default="{}", help="JSON object passed to the substrate's constructor")
    p.add_argument("--strategy", default="zero_shot", help=f"one of {sorted(STRATEGIES)} or module:Class")
    p.add_argument("--strategy-kwargs", default="{}", help="JSON object passed to the strategy's constructor")
    p.add_argument("--count", type=int, required=True, help="generation requests to make")
    p.add_argument("--out", type=Path, required=True, help="new output directory for this run")
    p.add_argument("--split-file", type=Path, required=True, help="the pool's split file; written on first use")
    p.add_argument("--held-out-fraction", type=float, default=0.2)
    p.add_argument("--split-seed", default="cua-synth-v1")
    p.add_argument("--base-url", help="OpenAI-compatible base URL (default $CUA_SYNTH_BASE_URL)")
    p.add_argument("--model", help="generator model (default $CUA_SYNTH_MODEL)")
    p.add_argument("--api-key-env", default="CUA_SYNTH_API_KEY", help="env var holding the API key")
    p.add_argument(
        "--price",
        action="append",
        default=[],
        metavar="MODEL=IN,OUT",
        help="USD per 1M tokens, for a paid API",
    )
    p.add_argument(
        "--gpus",
        action="append",
        default=[],
        metavar="MODEL=N",
        help="GPUs serving a self-hosted model, which books its calls in engine-busy GPU-hours",
    )
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout-s", type=float, default=600, help="seconds one generator call may take")
    p.add_argument("--attempts", type=int, default=3, help="tries per gate check before an infra abort")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=1, help="candidates generated and gated at once")
    add_fidelity_args(p)
    args = p.parse_args(argv)

    substrate = load(args.substrate, SUBSTRATES)(**json.loads(args.substrate_kwargs))
    strategy = load(args.strategy, STRATEGIES)(**json.loads(args.strategy_kwargs))
    split_file = load_or_create(
        args.split_file, substrate.list_worlds(), held_out_fraction=args.held_out_fraction, seed=args.split_seed
    )
    generator = None
    if args.base_url or args.model or os.environ.get("CUA_SYNTH_BASE_URL") or os.environ.get("CUA_SYNTH_MODEL"):
        client = ChatClient.from_env(
            base_url=args.base_url,
            model=args.model,
            key_env=args.api_key_env,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
        )
        ledger = CostLedger(_parse_prices(args.price), _parse_gpus(args.gpus))
        generator = Generator(client, ledger)
    summary = run(
        fidelity=fidelity_from_args(args, generator),
        substrate=substrate,
        strategy=strategy,
        generator=generator,
        split_file=split_file,
        count=args.count,
        out_dir=args.out,
        seed=args.seed,
        attempts=args.attempts,
        concurrency=args.concurrency,
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
