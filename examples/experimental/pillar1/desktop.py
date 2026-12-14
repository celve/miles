"""A ScaleCUA or HybridCUA task on its desktop template, open on an AgentENV sandbox and reset to its start state.

    async with open_desktop_session(materialize(record)) as session:
        result = await session.run("DISPLAY=:0 xdotool getmouselocation", user="user", timeout_s=30)
        verdict = await verifier.verify(record, session)

The reset is LIN-3778's desktop adapter's: the task's guest files uploaded under ``task.guest_dir`` and
``task.reset_command`` run once, which replays its setup steps on display ``:0`` at 1920x1080, with
``desktop_guest/replay.py`` opening Chrome tabs over DevTools instead of Playwright, and, for a v2 row, running an
``open`` step as ``gio open``. A sandbox, transport or reset failure raises ``InfraAbort``.

A v2 (``cua_synth``) row's session captures a ``desktop`` evidence bundle right after the reset, and ``settle`` takes
the end one: the settle step (``cua_synth/v2/desktop_guest/capture.py``), then the bundle its verifier judges, both
saved in the guest for it. With ``evidence=<dir>`` any desktop session also saves a bundle trace there: the start, and
the end on every exit, the last judged one, else one settled at the exit, before the sandbox is killed.
"""

import contextlib
import dataclasses
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

from examples.experimental.browser_page.sandbox import SandboxSpec, open_e2b
from examples.experimental.cua_synth.adapters.desktop import as_user
from examples.experimental.cua_synth.v2 import desktop_evidence
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, TraceWriter
from examples.experimental.pillar1.records import CUA_SYNTH, DesktopTask, kind_of, source_of
from examples.experimental.pillar1.x11_chrome.session import STOP_REASONS

from miles.rollout.agentic.errors import InfraAbort

# The desktop adapter's limits: a reset may take 20 minutes, and an episode with its judging well under half an hour.
RESET_TIMEOUT_S = 1200
TTL_S = 1800
REPLAY = Path(__file__).with_name("desktop_guest") / "replay.py"
# the settle step's own bounds (close, then config files still) plus reading the allow-list
CAPTURE_TIMEOUT_S = 180


class DesktopSession:
    """One desktop task on one sandbox; ``reset_log`` is each setup step's outcome, downloads with their sha256.
    ``steps`` counts the actions observed (``x11.DesktopScreen``), ``actions`` lists them as a trace names them."""

    def __init__(self, sandbox, task: DesktopTask, evidence: TraceWriter | None = None):
        self.sandbox, self.task, self.evidence = sandbox, task, evidence
        self.instruction, self.display, self.screen = task.record.instruction, task.display, task.screen
        self.reset_log: list[dict] = []
        self.v2 = source_of(task.record) == CUA_SYNTH
        self.steps = 0
        self.actions: list[dict] = []
        self.start: Bundle | None = None
        self.judged: Bundle | None = None
        self._exit: Episode | None = None

    @property
    def evidence_dir(self) -> str:
        return f"{self.task.guest_dir}/evidence"

    async def run(self, command: str, *, user: str | None = None, timeout_s: float, envs: dict | None = None):
        """A command's ``exit_code``, ``stdout`` and ``stderr``; a command that never finished, its deadline passed or its
        stream lost, raises ``InfraAbort``."""
        from e2b import CommandExitException

        try:
            return await self.sandbox.commands.run(command, user=user, timeout=timeout_s, envs=envs)
        except CommandExitException as e:
            return e
        except Exception as e:
            raise InfraAbort("DesktopCommandFailed", f"{command[:200]}: {e!r}") from e

    async def write(self, files: dict[str, bytes], root: str) -> None:
        try:
            for rel, data in files.items():
                await self.sandbox.files.write(f"{root}/{rel}", data)
        except Exception as e:
            raise InfraAbort("DesktopUploadFailed", f"{root}: {e!r}") from e

    async def read(self, path: str) -> bytes:
        try:
            return bytes(await self.sandbox.files.read(path, format="bytes"))
        except Exception as e:
            raise InfraAbort("DesktopReadFailed", f"{path}: {e!r}") from e

    async def reset(self) -> None:
        files = {**self.task.guest_files, "cua_replay.py": self.task.guest_files["replay.py"]}
        files["replay.py"] = REPLAY.read_bytes()
        if self.v2:
            reset = json.loads(files["reset.json"])
            files["reset.json"] = json.dumps({**reset, "open": "gio"}).encode()
        if self.v2 or self.evidence is not None:
            files["capture.py"] = desktop_evidence.CAPTURE.read_bytes()
        await self.write(files, self.task.guest_dir)
        result = await self.run(self.task.reset_command, timeout_s=RESET_TIMEOUT_S)
        if result.exit_code:
            raise InfraAbort(
                "DesktopResetFailed", f"exit {result.exit_code}: {(result.stdout + result.stderr)[-1500:]}"
            )
        log = await self.run("cat /tmp/cua_synth-reset.log", timeout_s=60)
        self.reset_log = [json.loads(line) for line in log.stdout.splitlines() if line.startswith("{")]

    async def capture(self, kind: str, *, episode: Episode | None = None, gate: str | None = None, **meta) -> Bundle:
        """The guest's evidence as a bundle: as it is for ``start``, after the settle step for ``end``."""
        out = f"{self.evidence_dir}/{kind}.capture.json"
        mode = "start" if kind == "start" else "settle"
        command = as_user(f"python3 {self.task.guest_dir}/capture.py {mode} {out}")
        result = await self.run(command, timeout_s=CAPTURE_TIMEOUT_S)
        if result.exit_code:
            raise InfraAbort("DesktopCaptureFailed", f"exit {result.exit_code}: {(result.stderr or '')[-1500:]}")
        captured = json.loads(await self.read(out))
        record = self.task.record
        meta = {"task_id": record.id, "template": record.template, "at": time.time(), **meta}
        if "settle" in captured:
            meta["settle"] = captured["settle"]
        step = 0 if kind == "start" else self.steps
        if kind == "end":
            meta["actions"] = list(self.actions)  # a desktop trace has no step bundles to carry them
        sources = desktop_evidence.sources(captured, gate)
        # the screenshot after the last action is frame ``steps``, as frame 0 is the start
        return Bundle(family="desktop", kind=kind, sources=sources, step=step, frame=step, episode=episode, meta=meta)

    async def capture_start(self) -> None:
        self.start = await self.capture("start")
        await self.write({"evidence/start.json": desktop_evidence.bundle_json(self.start)}, self.task.guest_dir)
        if self.evidence is not None:
            self.evidence.add(self.start)

    def end_episode(self, stop_reason: str, answer: str | None) -> None:
        """How an episode that skips the verifier ended, for the end bundle an exit captures."""
        self._exit = Episode(stop_reason, self.steps, answer)

    async def settle(self, answer: str | None, end: str | None, gate: str | None) -> Bundle:
        """The settle step and the end bundle a v2 verifier judges, saved beside the start one in the guest; an end
        that cannot be scored (``desktop_evidence.unscorable``) raises ``InfraAbort`` (the episode is held), with the
        bundle kept as ``judged``."""
        stop_reason = STOP_REASONS[end or ("max_turns" if answer is None else "done")]
        bundle = await self.capture("end", episode=Episode(stop_reason, self.steps, answer), gate=gate)
        self.judged = bundle
        await self.write({"evidence/end.json": desktop_evidence.bundle_json(bundle)}, self.task.guest_dir)
        held = desktop_evidence.unscorable(self.start, bundle)
        if held is not None:
            raise InfraAbort(*held)
        return bundle


@contextlib.asynccontextmanager
async def open_desktop_session(
    task: DesktopTask, spec: SandboxSpec | None = None, *, evidence: Path | None = None
) -> AsyncIterator[DesktopSession]:
    """Boot ``task``'s template and reset it; the sandbox is killed on exit. ``spec``'s own template is ignored, and a
    v2 task's must still be a pinned one (``records.kind_of``). ``evidence`` is a directory for the bundle trace."""
    if source_of(task.record) == CUA_SYNTH:
        kind_of(task.record)
    spec = dataclasses.replace(spec or SandboxSpec(ttl_s=TTL_S), template=task.record.template)
    writer = None
    if evidence is not None:
        record = task.record.model_dump(mode="json")
        writer = TraceWriter(evidence, family="desktop", record=record, template=task.record.template)
    async with open_e2b(spec) as sandbox:
        session = DesktopSession(sandbox, task, writer)
        await session.reset()
        if session.v2 or writer is not None:
            await session.capture_start()
        async with _end_capture(session):
            yield session


@contextlib.asynccontextmanager
async def _end_capture(session: DesktopSession) -> AsyncIterator[None]:
    """Save the end bundle however the episode exits; a failed capture is noted in the trace, never raised over it."""
    how = "returned"
    try:
        yield
    except BaseException as e:
        how = f"raised {type(e).__name__}: {e}"[:500]
        raise
    finally:
        if session.evidence is not None and session.start is not None:
            try:
                if session.judged is not None:
                    end = dataclasses.replace(session.judged, meta={**session.judged.meta, "exit": how})
                else:
                    end = await session.capture("end", episode=session._exit, exit=how)
                session.evidence.add(end)
            except Exception as e:
                session.evidence.error(f"end capture after the episode {how}: {type(e).__name__}: {e}"[:1000])
