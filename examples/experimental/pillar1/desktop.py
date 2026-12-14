"""A ScaleCUA or HybridCUA task on its desktop template, open on an AgentENV sandbox and reset to its start state.

    async with open_desktop_session(materialize(record)) as session:
        result = await session.run("DISPLAY=:0 xdotool getmouselocation", user="user", timeout_s=30)
        verdict = await verifier.verify(record, session)

The reset is LIN-3778's desktop adapter's: the task's guest files uploaded under ``task.guest_dir`` and
``task.reset_command`` run once, which replays its setup steps on display ``:0`` at 1920x1080, with
``desktop_guest/replay.py`` opening Chrome tabs over DevTools instead of Playwright. A sandbox, transport or reset
failure raises ``InfraAbort``.
"""

import contextlib
import dataclasses
import json
from collections.abc import AsyncIterator
from pathlib import Path

from examples.experimental.browser_page.sandbox import SandboxSpec, open_e2b
from examples.experimental.pillar1.records import CUA_SYNTH, DesktopTask, kind_of, source_of

from miles.rollout.agentic.errors import InfraAbort

# The desktop adapter's limits: a reset may take 20 minutes, and an episode with its judging well under half an hour.
RESET_TIMEOUT_S = 1200
TTL_S = 1800
REPLAY = Path(__file__).with_name("desktop_guest") / "replay.py"


class DesktopSession:
    """One desktop task on one sandbox; ``reset_log`` is each setup step's outcome, downloads with their sha256."""

    def __init__(self, sandbox, task: DesktopTask):
        self.sandbox, self.task = sandbox, task
        self.instruction, self.display, self.screen = task.record.instruction, task.display, task.screen
        self.reset_log: list[dict] = []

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

    async def reset(self) -> None:
        files = self.task.guest_files
        await self.write(
            {**files, "cua_replay.py": files["replay.py"], "replay.py": REPLAY.read_bytes()}, self.task.guest_dir
        )
        result = await self.run(self.task.reset_command, timeout_s=RESET_TIMEOUT_S)
        if result.exit_code:
            raise InfraAbort(
                "DesktopResetFailed", f"exit {result.exit_code}: {(result.stdout + result.stderr)[-1500:]}"
            )
        log = await self.run("cat /tmp/cua_synth-reset.log", timeout_s=60)
        self.reset_log = [json.loads(line) for line in log.stdout.splitlines() if line.startswith("{")]


@contextlib.asynccontextmanager
async def open_desktop_session(task: DesktopTask, spec: SandboxSpec | None = None) -> AsyncIterator[DesktopSession]:
    """Boot ``task``'s template and reset it; the sandbox is killed on exit. ``spec``'s own template is ignored, and a
    v2 task's must still be a pinned one (``records.kind_of``)."""
    if source_of(task.record) == CUA_SYNTH:
        kind_of(task.record)
    spec = dataclasses.replace(spec or SandboxSpec(ttl_s=TTL_S), template=task.record.template)
    async with open_e2b(spec) as sandbox:
        session = DesktopSession(sandbox, task)
        await session.reset()
        yield session
