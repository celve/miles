"""The shared qualification gate: run a package's own known successes, mistakes and demonstration on fresh desktops.

Each check gets its own sandbox: setup, one action (or none), capture, grade. Admission needs every check to land
on its expected side: reset and no-op score 0, the golden patch and each alternate 1, each targeted mistake
(``collateral`` among them) 0, and the demonstration through the learner's interface 1. Two fresh resets must
give the same facts, and re-grading each check's archived facts must give its live verdict. A check whose setup,
action or reader broke is ``invalid``, which never counts as either side.

A package supplies ``initial_setup.setup(env)``, ``golden_patch.apply(env)``, ``verifier.capture(env, dir)``
and ``verifier.grade(facts) -> Verdict``, and ``probes.noop``, ``probes.demonstrate``, ``probes.ALTERNATES``
and ``probes.MISTAKES`` (name -> action). The gate reads nothing else of the package.
"""

import datetime
import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from examples.experimental.row2_synth.shared.readers import stable
from examples.experimental.row2_synth.shared.sandbox import Desktop, SetupError, load_script, start_attempt

logger = logging.getLogger(__name__)

REQUIRED_MISTAKES = ("collateral",)


@dataclass(frozen=True)
class Verdict:
    status: str  # "pass", "fail" or "invalid"
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Probe:
    name: str
    expect: str
    act: Callable | None


def probes_for(package_dir: Path) -> list[Probe]:
    golden = load_script(package_dir, "golden_patch")
    p = load_script(package_dir, "probes")
    if missing := [m for m in REQUIRED_MISTAKES if m not in p.MISTAKES]:
        raise ValueError(f"package {package_dir} has no {missing} mistake")
    return [
        Probe("reset", "fail", None),
        Probe("reset_repeat", "fail", None),
        Probe("noop", "fail", p.noop),
        Probe("golden", "pass", golden.apply),
        *(Probe(f"alternate.{k}", "pass", f) for k, f in p.ALTERNATES.items()),
        *(Probe(f"mistake.{k}", "fail", f) for k, f in p.MISTAKES.items()),
        Probe("reachability", "pass", p.demonstrate),
    ]


def qualify(
    package_dir: Path, out_dir: Path, template: str | None = None, workers: int = 4, desktop_factory=Desktop.create
) -> dict:
    """Run every check for one package, write ``out_dir/qualification.json`` and return it."""
    started = _now()
    probes = probes_for(package_dir)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(
            pool.map(lambda p: _run_check(package_dir, p, out_dir / p.name, template, desktop_factory), probes)
        )
    by_name = {r["check"]: r for r in rows}
    resets = [_facts(out_dir, by_name[k]) for k in ("reset", "reset_repeat")]
    resets_agree = resets[0] is not None and stable(resets[0]) == stable(resets[1])
    result = {
        "package": str(package_dir),
        "template": template,
        "started_at": started,
        "finished_at": _now(),
        "admitted": resets_agree and all(r["ok"] for r in rows),
        "resets_agree": resets_agree,
        "checks": rows,
    }
    (out_dir / "qualification.json").write_text(json.dumps(result, indent=1))
    return result


def _run_check(package_dir: Path, probe: Probe, check_dir: Path, template, desktop_factory) -> dict:
    verifier = load_script(package_dir, "verifier")
    check_dir.mkdir(parents=True, exist_ok=True)
    row = {"check": probe.name, "expect": probe.expect, "facts": None}
    try:
        env = start_attempt(package_dir, template, desktop_factory)
    except SetupError as e:
        return dict(row, verdict="invalid", reasons=[str(e)[-500:]], archived=None, ok=False)
    with env:
        try:
            if probe.act is not None:
                probe.act(env)
            facts = verifier.capture(env, check_dir / "files")
        except Exception as e:
            logger.exception("%s: %s failed", package_dir, probe.name)
            return dict(
                row, verdict="invalid", reasons=[f"action or capture failed: {e}"[-500:]], archived=None, ok=False
            )
    facts_path = check_dir / "facts.json"
    facts_path.write_text(json.dumps(facts, indent=1))
    live = verifier.grade(facts)
    archived = verifier.grade(json.loads(facts_path.read_text()))
    ok = live.status == probe.expect and archived == live
    return dict(
        row,
        facts=str(facts_path.relative_to(check_dir.parent)),
        verdict=live.status,
        reasons=list(live.reasons),
        archived=archived.status,
        ok=ok,
    )


def _facts(out_dir: Path, row: dict) -> dict | None:
    return json.loads((out_dir / row["facts"]).read_text()) if row["facts"] else None


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
