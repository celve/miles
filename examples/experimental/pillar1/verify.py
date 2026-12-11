"""One verify call over the four Tier-1 verifier kinds, dispatched on the record's `verify.lang`.

    verifier = Verifier(scalecua_dir=<SCALE-CUA checkout>, scalecua_data=<ScaleCUA HF snapshot>)
    records = verifier.load(catalog_paths, splits=["train"])         # unjudgeable records left out, named in .excluded
    async with open_desktop_session(materialize(record)) as session:  # or x11_chrome.session.open_session
        verdict = await verifier.verify(record, session, answer)      # answer: done's, None when the agent never called it

| `verify.lang` | session | judged by |
| --- | --- | --- |
| `osworld-evaluator` | `DesktopSession` | SCALE-CUA's desktop_env host-side through `SandboxBridge` (`desktop_osworld.OSWorldJudge`) |
| `python-reward` | `DesktopSession` | the task's `reward.py` in the guest, its last `REWARD: x` line |
| `webharbor-upstream` | `WebHarborSession` | the task's own `tests/test.sh` (`x11_chrome.session`) |
| `mobilegym-judge` | `MobileGymSession` | MobileGym's judge on the page's final state (`x11_chrome.session`) |

The verdict's `score` may be partial (MobileGym). A verdict with `error` set is a verifier that crashed on this state,
never a 0 to train on. A guest read or request that never completed raises `InfraAbort`, the rollout's discard.
"""

import asyncio
import json
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

from examples.experimental.browser_page.page_client import PageError
from examples.experimental.cua_synth.adapters.desktop import as_user, parse_reward, reward_command
from examples.experimental.cua_synth.adapters.desktop_osworld import GUARD, GUEST_GUARD
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.substrate import InfraError
from examples.experimental.pillar1.desktop import DesktopSession
from examples.experimental.pillar1.records import RecordError, load_records
from examples.experimental.pillar1.x11_chrome.session import MobileGymSession, WebHarborSession

from miles.rollout.agentic.errors import InfraAbort

REWARD_TIMEOUT_S = 180

# Manager's ruling on LIN-3892, 2026-12-12: WebHarbor's own verifier cannot judge these; it is not patched.
_SHOTS_DIR = (
    "WebHarbor's tests/build_trajectory.py reads shots_dir (l.523) before assigning it (l.545), "
    "so it crashes on any run with screenshots"
)
_RECORDER = "its verifier wants the screenshot chain of another recorder than the X11 session's"
UNJUDGEABLE: dict[str, str] = {
    f"webharbor:drugs-com--{n}": _RECORDER if n in (2, 4, 10, 11) else _SHOTS_DIR for n in range(21)
}
INFEASIBLE = "an OSWorld infeasible task scores 1 only after a FAIL action, which Pillar 1's seven actions lack"


def unjudgeable(record: RuntimeTaskRecord) -> str | None:
    """Why no harness can judge `record`, or None."""
    if record.id in UNJUDGEABLE:
        return UNJUDGEABLE[record.id]
    if record.verify.get("lang") == "osworld-evaluator" and _evaluator(record).get("func") == "infeasible":
        return INFEASIBLE
    return None


def _evaluator(record: RuntimeTaskRecord) -> dict:
    try:
        evaluator = json.loads(record.verify["source"])
    except (KeyError, TypeError, ValueError) as e:
        raise RecordError(f"{record.id}: its osworld evaluator is not JSON: {e}") from e
    if not isinstance(evaluator, dict):
        raise RecordError(f"{record.id}: its osworld evaluator is not an object")
    return evaluator


class Verifier:
    """`scalecua_dir` (a SCALE-CUA checkout) with `scalecua_data` (ScaleCUA's HF snapshot) enables `osworld-evaluator`;
    `judge` and `bridge` replace the OSWorld judge and `SandboxBridge` for tests."""

    def __init__(
        self,
        *,
        scalecua_dir: str | Path | None = None,
        scalecua_data: str | Path | None = None,
        judge=None,
        bridge: Callable | None = None,
    ):
        if judge is None and scalecua_dir and scalecua_data:
            from examples.experimental.cua_synth.adapters.desktop_osworld import OSWorldJudge

            judge = OSWorldJudge(scalecua_dir, Path(scalecua_data) / "osworld/judge_functions/rl_tasks")
        if bridge is None:
            from examples.experimental.scalecua_desktop.bridge import SandboxBridge as bridge
        self.judge, self.bridge = judge, bridge
        self.excluded: dict[str, str] = {}

    def load(self, paths: Iterable[Path], **filters) -> list[RuntimeTaskRecord]:
        """PR A's `load_records(paths, **filters)` less the records no harness can judge, each named in `excluded`
        with its reason; a record this verifier cannot judge for want of configuration fails the load."""
        kept = []
        for record in load_records(paths, **filters):
            if reason := unjudgeable(record):
                self.excluded[record.id] = reason
            else:
                self.check(record)
                kept.append(record)
        return kept

    def check(self, record: RuntimeTaskRecord) -> None:
        """Raise `RecordError` unless this verifier can judge `record`."""
        if reason := unjudgeable(record):
            raise RecordError(f"{record.id}: no harness can judge it: {reason}")
        lang = record.verify.get("lang")
        if lang not in _JUDGES:
            raise RecordError(f"{record.id}: no verifier for verify.lang {lang!r}; known: {sorted(_JUDGES)}")
        if lang == "osworld-evaluator":
            _evaluator(record)
            if self.judge is None:
                raise RecordError(f"{record.id}: osworld-evaluator needs Verifier(scalecua_dir=, scalecua_data=)")

    async def verify(self, record: RuntimeTaskRecord, session, answer: str | None = None) -> Verdict:
        """Judge the session's current state; infra failures raise `InfraAbort`."""
        self.check(record)
        session_type, judge = _JUDGES[record.verify["lang"]]
        if not isinstance(session, session_type):
            raise RecordError(f"{record.id}: judged on a {type(session).__name__}, not a {session_type.__name__}")
        if isinstance(session, DesktopSession) and session.task.record.id != record.id:
            raise RecordError(f"{record.id}: judged on the session of {session.task.record.id}")
        try:
            return await judge(self, record, session, answer)
        except InfraError as e:
            raise InfraAbort("VerifierGuestLost", str(e)) from e
        except PageError as e:
            raise InfraAbort("VerifierRequestRefused", str(e)) from e

    async def _python_reward(self, record: RuntimeTaskRecord, session: DesktopSession, answer: str | None) -> Verdict:
        path = f"{session.task.guest_dir}/verify/reward.py"
        await session.write({"verify/reward.py": record.verify["source"].encode()}, session.task.guest_dir)
        if session.task.trusted:  # upstream reward scripts run as CUA-Gym ran them
            command = as_user(reward_command(path))
        else:
            guard_dir, guard_name = GUEST_GUARD.rsplit("/", 1)
            await session.write({guard_name: GUARD.read_bytes()}, guard_dir)
            command = f"sh {GUEST_GUARD} {reward_command(path)}"
        result = await session.run(command, timeout_s=REWARD_TIMEOUT_S)
        return _with_reset(parse_reward(result.stdout or "", result.stderr or "", result.exit_code), session)

    async def _osworld(self, record: RuntimeTaskRecord, session: DesktopSession, answer: str | None) -> Verdict:
        evaluator, trusted = _evaluator(record), session.task.trusted

        # The judge's lost-request log and guest-arch shim are per thread, so it runs whole on one.
        def judge() -> Verdict:
            with self.bridge(session.sandbox) as bridge, tempfile.TemporaryDirectory() as cache:
                return self.judge.verdict(bridge.vm_ip, evaluator, record.id, cache, trusted=trusted)

        return _with_reset(await asyncio.to_thread(judge), session)

    async def _chrome(self, record: RuntimeTaskRecord, session, answer: str | None) -> Verdict:
        return await session.verify(answer)


def _with_reset(verdict: Verdict, session: DesktopSession) -> Verdict:
    verdict.details.setdefault("reset", session.reset_log)
    return verdict


_JUDGES = {
    "osworld-evaluator": (DesktopSession, Verifier._osworld),
    "python-reward": (DesktopSession, Verifier._python_reward),
    "webharbor-upstream": (WebHarborSession, Verifier._chrome),
    "mobilegym-judge": (MobileGymSession, Verifier._chrome),
}
