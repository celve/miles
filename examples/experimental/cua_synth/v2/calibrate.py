"""P3's judge calibration harness (design §5, Manager's pick A1): run the S5 judge over rollouts with bundles and
independent labels, and report how often it is right.

The manifest is JSONL, one rollout per line: ``{"rollout": <dir>, "label": "completed"|"failed", "family": <app family>,
"actor": <policy|solver|...>, "workflow": <id>}``, with an optional ``instruction`` (else the trace record's). A rollout
dir is S4's ``rollouts/<n>`` (holding ``trace/``) or a trace dir itself. Items split into development and evaluation
halves by a fixed hash of their workflow. Running the development half freezes the judge (``--freeze`` writes the
prompt digest, model, endpoint, reply budget, the masks' content and the development workflows), and the evaluation
half refuses any other judge, masks or workflow the development half held. ``--split fresh`` evaluates every rollout of
a manifest of workflows the development half never held, as the evaluation half is, whichever half their ids hash to.
The judge's system prompt (``--prompt``) and the frames it is shown (``--frame-set``) are part of the frozen judge. Every rollout with an end bundle and key
frames is judged twice, with its frames and diff-only, since probe states have no screens; the rest are reported apart
as incomplete. The report gives, per arm, overall and by family and by actor: correct ÷ all labelled, false completed ÷
independently labelled failures, and abstentions apart (a reply with no valid verdict, such as a thinking model's that
spends its whole budget, counts as an abstention and is listed, never stopping the run); the bar is ≥90% correct and
≤5% false completed, over at least one failure, on the evaluation half,
and the half as a whole meets it only when no labelled rollout was incomplete.

    python -m examples.experimental.cua_synth.v2.calibrate --manifest m.jsonl --split dev --freeze frozen.json \
        --base-url http://judge:30000/v1 --model <judge> --family glm --author-family qwen --masks <out>/masks --out cal/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from examples.experimental.cua_synth.calls import bound_log
from examples.experimental.cua_synth.generator import ChatClient, CostLedger, Generator, InvalidCandidate
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.diff import Masks
from examples.experimental.cua_synth.v2.judge import FRAME_SETS, PROMPTS, Evidence, Judge, frame_paths, prompt_digest
from examples.experimental.pillar1 import transport

LABELS = ("completed", "failed")
DEV_SHARE = 0.5
ARMS = ("frames", "diff_only")
MAX_TOKENS = 4096
TEMPERATURE = 0.0  # every calibration call; a frozen judge is used at this temperature only
BAR = {"accuracy": 0.90, "false_completed_rate": 0.05}


@dataclass(frozen=True)
class Item:
    rollout: str
    label: str
    family: str
    actor: str
    workflow: str
    instruction: str | None = None

    def __post_init__(self):
        if self.label not in LABELS:
            raise ValueError(f"{self.rollout}: label {self.label!r} is not one of {LABELS}")

    @property
    def trace_dir(self) -> Path:
        path = Path(self.rollout)
        return path / "trace" if (path / "trace" / "trace.json").exists() else path


def load_manifest(path: Path) -> list[Item]:
    lines = Path(path).read_text().splitlines()
    return [Item(**json.loads(line)) for line in lines if line.strip()]


def half(workflow: str) -> str:
    """The half a workflow falls in, fixed by its id alone."""
    point = int(hashlib.sha256(workflow.encode()).hexdigest()[:8], 16) / 0x1_0000_0000
    return "dev" if point < DEV_SHARE else "eval"


def split(items: Sequence[Item]) -> dict[str, list[Item]]:
    halves: dict[str, list[Item]] = {"dev": [], "eval": []}
    for item in items:
        halves[half(item.workflow)].append(item)
    return halves


def masks_digest(folder: Path | None) -> str:
    """The masks' content, file by file, or ``none``."""
    if folder is None:
        return "none"
    files = sorted(Path(folder).glob("*.json"))
    return "sha256:" + hashlib.sha256(b"".join(p.name.encode() + b"\0" + p.read_bytes() for p in files)).hexdigest()


@dataclass(frozen=True)
class Setup:
    """What a judge is besides its model and masks: its system prompt and which frames it is shown."""

    prompt: str = "v1"
    frame_set: str = "key"

    def __post_init__(self):
        if self.prompt not in PROMPTS or self.frame_set not in FRAME_SETS:
            raise ValueError(f"{self}: prompt one of {PROMPTS}, frame_set one of {FRAME_SETS}")


def judge_identity(
    model: str, base_url: str, masks: str, max_tokens: int = MAX_TOKENS, setup: Setup = Setup()
) -> dict:
    return {"prompt": prompt_digest(), "model": model, "base_url": base_url.rstrip("/"), "masks": masks,
            "max_tokens": max_tokens, "dev_share": DEV_SHARE, "judge_prompt": setup.prompt,
            "frame_set": setup.frame_set}  # fmt: skip


def freeze(
    path: Path,
    model: str,
    base_url: str,
    masks: str,
    dev: Sequence[Item],
    max_tokens: int = MAX_TOKENS,
    setup: Setup = Setup(),
) -> dict:
    frozen = judge_identity(model, base_url, masks, max_tokens, setup)
    frozen |= {"dev_workflows": sorted({i.workflow for i in dev})}
    Path(path).write_text(json.dumps(frozen, indent=1))
    return frozen


def check_frozen(
    path: Path,
    model: str,
    base_url: str,
    masks: str,
    evaluation: Sequence[Item],
    max_tokens: int = MAX_TOKENS,
    setup: Setup = Setup(),
) -> None:
    """Refuse an evaluation by a judge other than the one frozen on the development half, or on its workflows."""
    if not Path(path).exists():
        raise ValueError(f"no frozen judge at {path}: freeze it on the development half first")
    frozen, now = json.loads(Path(path).read_text()), judge_identity(model, base_url, masks, max_tokens, setup)
    seen = {k: frozen.get(k) for k in now}
    if seen != now:
        raise ValueError(f"the judge changed since it was frozen: {seen} is now {now}")
    shared = sorted({i.workflow for i in evaluation} & set(frozen.get("dev_workflows") or ()))
    if shared:
        raise ValueError(f"workflows {shared} were in the development half")


def frozen_judge(path: Path) -> dict:
    """A frozen judge's identity for a caller outside calibration (S5): refused when the code that builds the judge's
    input changed since it was frozen."""
    frozen = json.loads(Path(path).read_text())
    if frozen.get("prompt") != prompt_digest():
        raise ValueError(f"{path}: the judge's prompt digest {frozen.get('prompt')} is now {prompt_digest()}")
    Setup(frozen["judge_prompt"], frame_set=frozen["frame_set"])
    return frozen


def judge_items(
    judge: Judge, items: Sequence[Item], masks_for: Callable[[Trace], Masks], *, frames: bool, frame_set: str = "key"
) -> list[dict]:
    rows = []
    for item in items:
        trace = Trace.load(item.trace_dir)
        masks = masks_for(trace)
        instruction = item.instruction or trace.record.get("instruction") or ""
        evidence = Evidence.of_trace(instruction, item.trace_dir, masks, frames=frames, frame_set=frame_set)
        try:
            verdict = judge.label(evidence, masks, context={"calibration": item.rollout, "workflow": item.workflow})
        except InvalidCandidate as e:
            rows.append(
                {**asdict(item), "verdict": "cant_tell", "reason": f"invalid reply: {e}"[:500], "call_id": None}
            )
            continue
        rows.append({**asdict(item), "verdict": verdict.verdict, "reason": verdict.reason, "call_id": verdict.call_id})
    return rows


def metrics(rows: Sequence[dict]) -> dict:
    labelled = len(rows)
    correct = sum(r["verdict"] == r["label"] for r in rows)
    failures = sum(r["label"] == "failed" for r in rows)
    false_completed = sum(r["label"] == "failed" and r["verdict"] == "completed" for r in rows)
    abstained = sum(r["verdict"] == "cant_tell" for r in rows)
    out = {"labelled": labelled, "correct": correct, "failures": failures, "false_completed": false_completed,
           "abstained": abstained, "accuracy": _rate(correct, labelled),
           "false_completed_rate": _rate(false_completed, failures), "abstention_rate": _rate(abstained, labelled)}  # fmt: skip
    out["meets_bar"] = (
        failures > 0
        and out["accuracy"] >= BAR["accuracy"]
        and out["false_completed_rate"] <= BAR["false_completed_rate"]
    )
    return out


def report(rows_by_arm: dict[str, list[dict]]) -> dict:
    out = {}
    for arm, rows in rows_by_arm.items():
        out[arm] = {
            "overall": metrics(rows),
            "by_family": {
                k: metrics([r for r in rows if r["family"] == k]) for k in sorted({r["family"] for r in rows})
            },
            "by_actor": {k: metrics([r for r in rows if r["actor"] == k]) for k in sorted({r["actor"] for r in rows})},
        }
    return out


def complete(item: Item, masks_for: Callable[[Trace], Masks], frame_set: str = "key") -> bool:
    """Whether a rollout can be judged in both arms: an end bundle, and frames of ``frame_set`` on disk."""
    trace = Trace.load(item.trace_dir)
    return trace.end is not None and bool(frame_paths(trace, item.trace_dir, masks_for(trace), frame_set))


def calibrate(judge: Judge, items: Sequence[Item], masks_for: Callable[[Trace], Masks]) -> tuple[dict, dict]:
    """The report over the complete ``items`` in both arms, the incomplete ones apart, and the judged rows."""
    frame_set = judge.frame_set
    paired = [i for i in items if complete(i, masks_for, frame_set)]
    rows = {arm: judge_items(judge, paired, masks_for, frames=arm == "frames", frame_set=frame_set) for arm in ARMS}
    result = report(rows) | {"incomplete": [i.rollout for i in items if i not in paired]}
    result["invalid_replies"] = {arm: [r["rollout"] for r in rows[arm] if r["call_id"] is None] for arm in ARMS}
    result["meets_bar"] = not result["incomplete"] and all(result[arm]["overall"]["meets_bar"] for arm in ARMS)
    return result, rows


def render(result: dict) -> str:
    lines = [f"{'arm':<10} {'slice':<22} {'n':>4} {'correct':>8} {'false compl.':>13} {'abstain':>8}  bar"]
    for arm in ARMS:
        parts = result[arm]
        slices = [("overall", parts["overall"])]
        slices += [(f"family={k}", m) for k, m in parts["by_family"].items()]
        slices += [(f"actor={k}", m) for k, m in parts["by_actor"].items()]
        for name, m in slices:
            fc = f"{m['false_completed']}/{m['failures']}"
            lines.append(
                f"{arm:<10} {name:<22} {m['labelled']:>4} {m['accuracy']:>8.1%} {fc:>13} {m['abstained']:>8}"
                f"  {'met' if m['meets_bar'] else 'not met'}"
            )
    lines.append(f"incomplete (no end bundle or no key frames), left out of both arms: {len(result['incomplete'])}")
    invalid = {arm: len(rows) for arm, rows in result["invalid_replies"].items()}
    lines.append(f"replies with no valid verdict, counted as abstentions: {invalid}")
    lines.append(f"bar over the whole half, both arms: {'met' if result['meets_bar'] else 'not met'}")
    return "\n".join(lines)


def masks_from(folder: Path | None) -> Callable[[Trace], Masks]:
    """Each trace's masks from ``<folder>/<app>.json``, the explorer's layout: a synth row's first app's, as learned;
    an upstream MobileGym row (apps at ``apps``, no ``synth``) gets every app's joined, for its crossapp tasks. None
    for an app none was learned for."""

    def load(app: str) -> Masks | None:
        path = Path(folder) / f"{app}.json" if folder else None
        return Masks.from_dict(json.loads(path.read_text())) if path and path.exists() else None

    def masks_for(trace: Trace) -> Masks:
        record = trace.record or {}
        if "synth" in record:
            apps = (record.get("synth") or {}).get("apps") or []
            return (load(apps[0]) if apps else None) or Masks()
        found = [m for m in map(load, record.get("apps") or []) if m is not None]
        return Masks(frozenset().union(*(m.patterns for m in found))) if found else Masks()

    return masks_for


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "eval", "fresh"), required=True, help="fresh: the whole manifest")
    parser.add_argument("--freeze", type=Path, required=True, help="written on dev, required to match on eval")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--family", required=True, help="the judge's model family")
    parser.add_argument("--author-family", required=True)
    parser.add_argument("--masks", type=Path, default=None)
    parser.add_argument(
        "--max-tokens", type=int, default=MAX_TOKENS, help="the judge's reply budget, thinking included"
    )
    parser.add_argument("--prompt", choices=PROMPTS, default="v1", help="the judge's system prompt")
    parser.add_argument("--frame-set", choices=FRAME_SETS, default="key", help="the frames the judge is shown")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    setup = Setup(args.prompt, args.frame_set)
    manifest = load_manifest(args.manifest)
    items = manifest if args.split == "fresh" else split(manifest)[args.split]
    if args.split != "dev":
        check_frozen(args.freeze, args.model, args.base_url, masks_digest(args.masks), items, args.max_tokens, setup)
    args.out.mkdir(parents=True, exist_ok=True)
    generator = Generator(
        ChatClient.from_env(
            base_url=args.base_url, model=args.model, temperature=TEMPERATURE, max_tokens=args.max_tokens
        ),
        CostLedger(),
        resends=transport.STATELESS_RESENDS,
    )
    with bound_log([generator], args.out / "calls.jsonl"):
        judge = Judge(generator, family=args.family, author_family=args.author_family, prompt=args.prompt,
                      frame_set=args.frame_set)  # fmt: skip
        result, rows = calibrate(judge, items, masks_from(args.masks))
    if args.split == "dev":
        freeze(args.freeze, args.model, args.base_url, masks_digest(args.masks), items, args.max_tokens, setup)
    body = {"split": args.split, "prompt": prompt_digest(), "model": args.model, "setup": asdict(setup), "report": result,
            "rows": rows}  # fmt: skip
    (args.out / f"report-{args.split}.json").write_text(json.dumps(body, ensure_ascii=False, indent=1))
    print(render(result))
    return 0


def _rate(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


if __name__ == "__main__":
    sys.exit(main())
