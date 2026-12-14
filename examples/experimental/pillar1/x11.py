"""Pillar 1's executor: each family's session as one X11 screen the agent sees and acts on.

    async with open_screen(materialize(record, webharbor=...), spec) as screen:
        png = await screen.observe(None)
        await screen.act(Click(x=640, y=360))
        png = await screen.observe(Click(x=640, y=360))
        verdict = await verifier.verify(record, screen.session, answer)

Input is xdotool on display ``:0`` as the desktop's own user (``user`` on desktop templates, ``ubuntu`` in the X11
Chrome ones); every screenshot is the X11 root window, at the display's own size. A desktop is reset by PR D's session
and has its terminals taken before the first screenshot. A sandbox or transport failure raises ``InfraAbort``; input
xdotool refuses raises ``InputError``, which is the policy's.
"""

import asyncio
import contextlib
import dataclasses
import shlex
from collections.abc import AsyncIterator
from pathlib import Path

from examples.experimental.browser_page.page_client import PageError
from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.pillar1 import desktop
from examples.experimental.pillar1.actions import Action, Key, Type, Wait, xdotool_argv
from examples.experimental.pillar1.records import DesktopTask, MobileGymTask, Task
from examples.experimental.pillar1.terminal_block import BLOCK_SCRIPT
from examples.experimental.pillar1.x11_chrome import session as x11_chrome
from examples.experimental.pillar1.x11_chrome.session import InputError

from miles.rollout.agentic.errors import InfraAbort

DISPLAY = ":0"
DESKTOP_USER = "user"
# LIN-2761's settle_sec: the desktop's apps get this long after an action before the screenshot.
DESKTOP_SETTLE_S = 2.0
DESKTOP_SHOT = "/tmp/pillar1-screen.png"
TURN_CAPS = {"desktop": 30, "webharbor": 20, "mobilegym": 20}
INPUT_TIMEOUT_S = 60.0


class Screen:
    """One task's X11 display: ``size`` is (width, height) in the pixels of every screenshot and every point."""

    family: str

    def __init__(self, session, *, user: str, size: tuple[int, int], max_turns: int):
        self.session, self.user, self.size, self.max_turns = session, user, size, max_turns
        self.instruction: str = session.instruction
        self.blocked: list[str] = []

    async def act(self, action: Action) -> None:
        if isinstance(action, Type):
            await self._type(action.text)
        elif isinstance(action, Wait):
            await asyncio.sleep(action.seconds)
        else:
            await self._xdotool(*xdotool_argv(action))

    async def observe(self, action: Action | None) -> bytes:
        """The screen once it settled after ``action``, or at the start for None."""
        raise NotImplementedError

    def end_episode(self, stop_reason: str, answer: str | None) -> None:
        """How an episode that skips the verifier ended, for the evidence a MobileGym session saves."""

    async def _xdotool(self, *argv: str) -> None:
        command = f"DISPLAY={DISPLAY} " + shlex.join(["xdotool", *argv])
        result = await self.session.run(command, user=self.user, timeout_s=INPUT_TIMEOUT_S)
        if result.exit_code:
            raise InputError(f"xdotool {' '.join(argv)[:200]}: {(result.stderr or '').strip()[-300:]}")

    async def _type(self, text: str) -> None:
        """Type into the focused field, pasting what xdotool cannot type: it drops most characters no key holds."""
        if text.isascii():
            return await self._xdotool("type", "--delay", "12", "--", text)
        copy = f"printf %s {shlex.quote(text)} | DISPLAY={DISPLAY} xclip -selection clipboard >/dev/null 2>&1"
        result = await self.session.run(copy, user=self.user, timeout_s=INPUT_TIMEOUT_S)
        if result.exit_code:
            raise InfraAbort("X11ClipboardFailed", f"xclip exit {result.exit_code}: {(result.stderr or '')[-300:]}")
        await self._xdotool("key", "ctrl+v")


class DesktopScreen(Screen):
    family = "desktop"

    def __init__(self, session: desktop.DesktopSession):
        super().__init__(session, user=DESKTOP_USER, size=session.screen, max_turns=TURN_CAPS["desktop"])

    async def block_terminals(self) -> None:
        """Take the desktop user's terminals away; a block that fails is a lost sandbox, never the policy's."""
        command = f"bash -c {shlex.quote(BLOCK_SCRIPT)} block {DESKTOP_USER}"
        result = await self.session.run(command, user="root", timeout_s=INPUT_TIMEOUT_S)
        output = (result.stdout or "") + (result.stderr or "")
        if result.exit_code or "STILL-RUN" in output or "blocked:" not in output:
            raise InfraAbort("TerminalBlockFailed", output[-1500:])
        self.blocked = output.rpartition("blocked:")[2].split()

    async def observe(self, action: Action | None) -> bytes:
        if action is not None:
            self.session.steps += 1
            self.session.actions.append({"name": type(action).__name__.lower(), "args": _evidence(action)})
        if action is not None and not isinstance(action, Wait):
            await asyncio.sleep(DESKTOP_SETTLE_S)
        shot = f"DISPLAY={DISPLAY} import -silent -window root {DESKTOP_SHOT}"
        result = await self.session.run(shot, user=self.user, timeout_s=INPUT_TIMEOUT_S)
        if result.exit_code:
            raise InfraAbort("DesktopScreenshotFailed", f"exit {result.exit_code}: {(result.stderr or '')[-500:]}")
        try:
            png = await self.session.sandbox.files.read(DESKTOP_SHOT, format="bytes", user=self.user)
        except Exception as e:
            raise InfraAbort("DesktopScreenshotFailed", f"read {DESKTOP_SHOT}: {e!r}") from e
        return bytes(png)

    def end_episode(self, stop_reason: str, answer: str | None) -> None:
        self.session.end_episode(stop_reason, answer)


class ChromeScreen(Screen):
    """WebHarbor or MobileGym in Chrome: PR C's session observes, which records WebHarbor's evidence."""

    def __init__(self, session: x11_chrome.ChromeSession, *, family: str, max_turns: int):
        display = session.display
        super().__init__(
            session, user=x11_chrome.AGENT_USER, size=(display.width, display.height), max_turns=max_turns
        )
        self.family = family

    async def observe(self, action: Action | None) -> bytes:
        try:
            if action is None:
                return await self.session.observe()
            return await self.session.observe(type(action).__name__.lower(), **_evidence(action))
        except PageError as e:
            raise InfraAbort("X11ChromeObserveFailed", str(e)) from e

    def end_episode(self, stop_reason: str, answer: str | None) -> None:
        self.session.end_episode(stop_reason, answer)


def _evidence(action: Action) -> dict:
    """The action's arguments as WebHarbor's evidence names them: a key press is ``key``, as Playwright MCP's."""
    if isinstance(action, Key):
        return {"key": action.keys}
    return dataclasses.asdict(action)


@contextlib.asynccontextmanager
async def open_screen(task: Task, spec: SandboxSpec, *, evidence: Path | None = None) -> AsyncIterator[Screen]:
    """Boot and reset ``task``'s sandbox under ``spec``'s limits (its template is the task's); killed on exit.

    ``evidence`` is the directory a desktop or MobileGym session saves its bundle trace in (``desktop``,
    ``x11_chrome.session``)."""
    if isinstance(task, DesktopTask):
        spec = dataclasses.replace(spec, ttl_s=desktop.TTL_S)
        async with desktop.open_desktop_session(task, spec, evidence=evidence) as session:
            screen = DesktopScreen(session)
            await screen.block_terminals()
            yield screen
        return
    async with x11_chrome.open_session(task, spec, evidence=evidence) as session:
        if isinstance(task, MobileGymTask):
            # MobileGym's own step limit for the task, when it is below the run's cap
            yield ChromeScreen(session, family="mobilegym", max_turns=min(TURN_CAPS["mobilegym"], session.max_steps))
        else:
            yield ChromeScreen(session, family="webharbor", max_turns=TURN_CAPS["webharbor"])
