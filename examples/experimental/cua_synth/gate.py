"""The 0/1/0 gate: 0 on the untouched start, 1 after the oracle, 0 and no success after every negative probe and every
near miss."""

import logging

from examples.experimental.cua_synth.record import Check, GateResult, Script, TaskRecord, Verdict
from examples.experimental.cua_synth.substrate import CandidateError, ScriptResult, Substrate

logger = logging.getLogger(__name__)
_ONE_TOLERANCE = 1e-6  # only the oracle's 1, where summed partial-credit weights can land at 0.9999999


class _Session:
    """One open session per gate, reopened after an infra failure."""

    def __init__(self, substrate: Substrate, world_id: str):
        self._substrate, self._world_id, self._handle = substrate, world_id, None

    def get(self):
        if self._handle is None:
            self._handle = self._substrate.open(self._world_id)
        return self._handle

    def drop(self) -> None:
        if self._handle is not None:
            try:
                self._substrate.close(self._handle)
            except Exception:
                logger.warning("closing a failed session raised", exc_info=True)
            self._handle = None


def _run_once(substrate: Substrate, session: _Session, record: TaskRecord, script: Script | None):
    handle = session.get()
    substrate.reset(handle, record)
    if script is not None:
        try:
            result = substrate.run_script(handle, script)
        except CandidateError as e:  # the script's own fault, which a near miss's script may have too
            result = ScriptResult(ok=False, details={"error": str(e)})
        if not result.ok:
            return result, None
    return None, substrate.verify(handle, record)


def _judge_near_miss(name: str, requirement: str | None, failed_script, verdict) -> tuple[Check, str | None]:
    """A near miss the adversary could not realise, or one the verifier errors on, is never the candidate's fault."""
    check = Check(name=f"near_miss:{name}", passed=True, details={"requirement": requirement})
    if failed_script is not None:
        check.details |= {"skipped": "script_failed", **failed_script.details}
        return check, None
    check.score, check.success = verdict.score, verdict.success
    if verdict.error is not None:
        check.details |= {"skipped": "verifier_error", "error": verdict.error}
        return check, None
    check.passed = verdict.score == 0.0 and not verdict.success
    return check, None if check.passed else f"near_miss_not_zero:{name}: {requirement}"


def _judge(name: str, failed_script: ScriptResult | None, verdict: Verdict | None) -> tuple[Check, str | None]:
    if failed_script is not None:
        cause = "oracle_error" if name == "oracle" else f"probe_error:{name.removeprefix('probe:')}"
        return Check(name=name, passed=False, details=failed_script.details), cause
    check = Check(name=name, passed=False, score=verdict.score, success=verdict.success, details=verdict.details)
    if verdict.error is not None:
        check.details = {**verdict.details, "error": verdict.error}
        return check, f"verifier_error:{name}"
    if name == "untouched":
        check.passed, cause = verdict.score == 0.0 and not verdict.success, "untouched_not_zero"
    elif name == "oracle":
        check.passed, cause = abs(verdict.score - 1) < _ONE_TOLERANCE and verdict.success, "oracle_not_one"
    else:
        check.passed, cause = (
            verdict.score == 0.0 and not verdict.success,
            f"probe_not_zero:{name.removeprefix('probe:')}",
        )
    return check, None if check.passed else cause


def run_gate(
    substrate: Substrate, record: TaskRecord, *, attempts: int = 3, min_probes: int = 1, near_misses_only: bool = False
) -> GateResult:
    """Run every check from a fresh reset, stopping at the first that fails; infra failures abort, never reject, and a
    `CandidateError` from the reset or verifier rejects without a retry.
    `near_misses_only` runs just the near-miss checks, for a record whose other checks already passed."""
    plan = [(f"near_miss:{p.name}", p.script) for p in record.near_misses]
    if not near_misses_only:
        if len(record.probes) < min_probes:
            return GateResult(status="rejected", reason="no_probes")
        plan = (
            [("untouched", None), ("oracle", record.oracle)]
            + [(f"probe:{p.name}", p.script) for p in record.probes]
            + plan
        )
    requirements = {f"near_miss:{p.name}": p.requirement for p in record.near_misses}
    session = _Session(substrate, record.world_id)
    checks: list[Check] = []
    try:
        for name, script in plan:
            for attempt in range(1, attempts + 1):
                try:
                    failed_script, verdict = _run_once(substrate, session, record, script)
                    break
                except CandidateError as e:
                    checks.append(Check(name=name, passed=False, attempts=attempt, details={"error": str(e)}))
                    return GateResult(status="rejected", reason=f"candidate_error:{name}: {e}", checks=checks)
                except Exception as e:
                    logger.warning("gate %s check %s attempt %d: infra failure %r", record.id, name, attempt, e)
                    session.drop()
                    if attempt == attempts:
                        return GateResult(
                            status="aborted", reason=f"infra:{name}:{type(e).__name__}: {e}", checks=checks
                        )
            if name in requirements:
                check, cause = _judge_near_miss(
                    name.removeprefix("near_miss:"), requirements[name], failed_script, verdict
                )
            else:
                check, cause = _judge(name, failed_script, verdict)
            check.attempts = attempt
            checks.append(check)
            if cause is not None:
                return GateResult(status="rejected", reason=cause, checks=checks)
        return GateResult(status="admitted", checks=checks)
    finally:
        session.drop()
