"""A WebHarbor or MobileGym task in full Chrome on an AgentENV sandbox's X11 display.

    async with open_session(materialize(record, webharbor=...)) as session:
        png = await session.observe()                       # the X11 screen at the start page
        await session.xdotool("mousemove", "628", "360", "click", "1")
        png = await session.observe("click", x=628, y=360)  # after each action: wait for the page, record, screenshot
        verdict = await session.verify(answer="...", end="done")  # answer None when the agent never called done

With ``evidence=<dir>`` a MobileGym session saves a ``cua_synth.v2.bundle`` trace there: the judge's start state after
reset, the state after every action, and the end state on every exit, before the sandbox is killed.

The agent sees the X11 root window and acts through xdotool as the sandbox's agent user. Only the grader reads Chrome, over
its DevTools port, from inside the sandbox. A sandbox, transport or verifier-setup failure raises ``InfraAbort``.
"""

import contextlib
import dataclasses
import io
import json
import shlex
import tarfile
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path

import tomllib
from examples.experimental.browser_page.page_client import PageClient
from examples.experimental.browser_page.sandbox import SandboxSpec, open_e2b
from examples.experimental.cua_synth.adapters.harbor_worlds import classify, webharbor_test_sh
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, TraceWriter
from examples.experimental.pillar1.records import MobileGymTask, RecordError, WebHarborTask
from examples.experimental.pillar1.x11_chrome import templates

from miles.rollout.agentic.errors import InfraAbort

AGENT_USER = "ubuntu"
DISPLAY = ":0"
# How a Pillar 1 episode ended, as MobileGym's grader names its stop reasons; a refused turn ran out of room.
STOP_REASONS = {
    "done": "COMPLETE",
    "max_turns": "MAX_STEPS",
    "format_error": "FORMAT_ERROR",
    "model_refused": "MAX_STEPS",
}


class InputError(ValueError):
    """xdotool refused the input, such as a key it does not know."""


class _Client(PageClient):
    async def observe(self, name: str | None, args: dict) -> bytes:
        return (await self._request("POST", "/observe", {"name": name, "args": args})).content

    async def finish(self, answer: str | None) -> dict:
        return await self._json("POST", "/finish", {"answer": answer})

    async def snapshot(self, start: bool = False) -> dict:
        return await self._json("POST", "/snapshot", {"start": start})


class ChromeSession:
    """One task on one sandbox. ``display`` is the screen's size in pixels, the space of screenshots and clicks."""

    instruction: str

    def __init__(self, sandbox, client: _Client, template: templates.X11Template):
        self.sandbox, self.client = sandbox, client
        self.display = template.display
        self.steps = 0

    async def screenshot(self) -> bytes:
        """The X11 root window as PNG, recorded nowhere."""
        return await self.client.screenshot()

    async def xdotool(self, *argv: str, timeout_s: float = 60.0) -> None:
        result = await self.run(
            f"DISPLAY={DISPLAY} " + shlex.join(["xdotool", *argv]), user=AGENT_USER, timeout_s=timeout_s
        )
        if result.exit_code:
            raise InputError(f"xdotool {argv}: {result.stderr.strip()[-500:]}")

    async def type_text(self, text: str) -> None:
        """Type into the focused field, pasting what xdotool cannot type: it drops most characters no key holds."""
        if text.isascii():
            return await self.xdotool("type", "--delay", "12", "--", text)
        copy = f"printf %s {shlex.quote(text)} | DISPLAY={DISPLAY} xclip -selection clipboard >/dev/null 2>&1"
        await self.run(copy, user=AGENT_USER, timeout_s=60)
        await self.xdotool("key", "ctrl+v")

    async def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """Drag the left button in ten moves over 0.2 s; MobileGym's swipes ignore a single jump."""
        argv = ["mousemove", str(x1), str(y1), "mousedown", "1"]
        for i in range(1, 11):
            argv += ["sleep", "0.02", "mousemove", str(x1 + (x2 - x1) * i // 10), str(y1 + (y2 - y1) * i // 10)]
        await self.xdotool(*argv, "mouseup", "1")

    async def observe(self, name: str | None = None, **args) -> bytes:
        """The screen once the page has settled after the action ``name``, which the verifier's evidence records.

        ``name`` is ``click`` (with ``x`` and ``y``), ``type`` (with ``text``), ``drag``, ``scroll``, ``key`` or ``wait``, with
        the arguments it ran with; call it once without a name before the first action."""
        if name is not None:
            self.steps += 1
        return await self.client.observe(name, args)

    async def run(self, command: str, *, user: str, timeout_s: float, envs: dict[str, str] | None = None):
        """A command's ``exit_code``, ``stdout`` and ``stderr``; a command that never finished raises ``InfraAbort``."""
        from e2b import CommandExitException

        try:
            return await self.sandbox.commands.run(command, user=user, timeout=timeout_s, envs=envs)
        except CommandExitException as e:
            return e
        except Exception as e:
            raise InfraAbort("X11ChromeCommandFailed", f"{command[:200]}: {e!r}") from e

    async def verify(self, answer: str | None, end: str | None = None) -> Verdict:
        """Judge the state; ``end`` is how the episode ended (``STOP_REASONS``), by default ``done`` iff an answer."""
        raise NotImplementedError

    def end_episode(self, stop_reason: str, answer: str | None) -> None:
        """How an episode that skips ``verify`` ended, for its saved evidence; only MobileGym saves any."""


class WebHarborSession(ChromeSession):
    """Judged by the task's own ``tests/test.sh``, run as root in the site's sandbox as Harbor runs it."""

    def __init__(self, sandbox, client: _Client, template: templates.X11Template, task: WebHarborTask):
        super().__init__(sandbox, client, template)
        self.task_dir, self.instruction = task.task_dir, task.record.instruction

    async def verify(self, answer: str | None, end: str | None = None) -> Verdict:
        await self.client.finish(answer)
        config = tomllib.loads((self.task_dir / "task.toml").read_text())
        env = {**config["environment"]["env"], **config["verifier"].get("env", {})}
        try:
            await self.sandbox.files.write("/tmp/tests.tgz", _tests_archive(self.task_dir / "tests"), user="root")
        except Exception as e:
            raise InfraAbort("X11ChromeUploadFailed", f"{self.task_dir}/tests: {e!r}") from e
        await self.run(
            "mkdir -p /tests && tar -xzf /tmp/tests.tgz -C /tests && bash /tests/test.sh",
            user="root",
            timeout_s=config["verifier"]["timeout_sec"],
            envs=env,
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("reward.json", "prepared.json", "verifier_stdout.txt", "test-stderr.txt"):
                result = await self.run(f"cat /logs/verifier/{name}", user="root", timeout_s=60)
                if result.exit_code == 0:
                    (Path(tmp) / name).write_text(result.stdout)
            reward = Path(tmp) / "reward.json"
            rewards = json.loads(reward.read_text()) if reward.exists() else None
            outcome = classify(
                "webharbor",
                exception_type=None,
                exception_message="",
                rewards=rewards,
                verifier_dir=Path(tmp),
                agent_dir=Path(tmp),
            )
            stdout = Path(tmp) / "verifier_stdout.txt"
            if outcome.infra is not None:
                raise InfraAbort("WebHarborVerifierFailed", outcome.infra)
            outcome.verdict.details["verifier_stdout"] = stdout.read_text()[-4000:] if stdout.exists() else ""
        return outcome.verdict


class MobileGymSession(ChromeSession):
    """Judged by MobileGym's own judge on the page's final state, through the recipe's adapter.

    A v2 task (``reward == "success"``) scores 1 exactly when MobileGym calls the episode correct, and its verdict's
    ``success`` is the state alone (``signals.passed``: goal reached, nothing else changed), whatever the termination.
    """

    def __init__(
        self,
        sandbox,
        client: _Client,
        template: templates.X11Template,
        task: MobileGymTask,
        reset: dict,
        evidence: TraceWriter | None = None,
    ):
        super().__init__(sandbox, client, template)
        # the prompt MobileGym renders at the task's seed, and its own step limit
        self.task, self.instruction, self.max_steps = task.task, reset["instruction"], reset["max_steps"]
        self.reward = task.reward
        self.evidence, self.alias = evidence, template.alias
        self._exit: Episode | None = None

    async def observe(self, name: str | None = None, **args) -> bytes:
        png = await super().observe(name, **args)
        if name is not None and self.evidence is not None:
            await self.capture("step", action={"name": name, "args": args})
        return png

    def end_episode(self, stop_reason: str, answer: str | None) -> None:
        self._exit = Episode(stop_reason, self.steps, answer)

    async def capture(self, kind: str, **meta) -> Bundle:
        """Save the guest's snapshot as the trace's next bundle; the end bundle takes the judged or declared episode."""
        snapshot = await self.client.snapshot(start=kind == "start")
        meta = {"task_id": self.task.get("task_id"), "template": self.alias, "at": time.time(), **meta}
        bundle = Bundle.from_snapshot("mobilegym", kind, snapshot, meta)
        if kind == "end" and bundle.episode is None:
            bundle = bundle.with_episode(self._exit)
        self.evidence.add(bundle)
        return bundle

    async def verify(self, answer: str | None, end: str | None = None) -> Verdict:
        stop_reason = STOP_REASONS[end or ("max_turns" if answer is None else "done")]
        episode = {"stop_reason": stop_reason, "steps": self.steps, "answer": answer}
        report = await self.client.task_reward({**self.task, "episode": episode})
        error = report.get("error") or None
        if self.reward == "success":
            passed = (report.get("signals") or {}).get("passed")
            if passed is None:
                error = error or "the MobileGym report has no signals.passed, the state verdict"
            score = 1.0 if report["is_correct"] else 0.0
            return Verdict(score=score, success=bool(passed), details=report, error=error)
        return Verdict(score=report["reward"], success=report["is_correct"], details=report, error=error)


@contextlib.asynccontextmanager
async def open_session(
    task: WebHarborTask | MobileGymTask, spec: SandboxSpec | None = None, *, evidence: Path | None = None
) -> AsyncIterator[ChromeSession]:
    """Boot ``task``'s template and reset it; the sandbox is killed on exit. ``spec``'s own template is ignored, and a
    task pinned to a template (v2) opens exactly that one or is refused.

    ``evidence`` is a directory for a MobileGym session's bundle trace."""
    webharbor = isinstance(task, WebHarborTask)
    if webharbor and evidence is not None:
        raise ValueError("only a MobileGym session saves evidence bundles")
    template = templates.webharbor_template(task.task_dir) if webharbor else templates.mobilegym_x11_template()
    pin = None if webharbor else task.template
    if pin is not None and pin != template.alias:
        raise RecordError(f"{task.record.id}: pinned to template {pin}, but this checkout builds {template.alias}")
    spec = dataclasses.replace(spec or SandboxSpec(), template=pin or template.alias)
    async with open_e2b(spec) as sandbox:
        url = f"{spec.scheme}://{sandbox.get_host(templates.PORT)}"
        client = _Client(url, traffic_token=sandbox.traffic_access_token, timeout_s=spec.request_timeout_s)
        try:
            await client.wait_healthy(spec.ready_timeout_s)
            if webharbor:
                yield WebHarborSession(sandbox, client, template, task)
            else:
                reset = await client.task_reset(task.task)
                writer = None
                if evidence is not None:
                    writer = TraceWriter(evidence, family="mobilegym", record=task.task, template=template.alias)
                session = MobileGymSession(sandbox, client, template, task, reset, writer)
                if writer is not None:
                    await session.capture("start")
                async with _end_capture(session):
                    yield session
        finally:
            await client.aclose()


@contextlib.asynccontextmanager
async def _end_capture(session: MobileGymSession) -> AsyncIterator[None]:
    """Capture the end bundle however the episode exits; a failed capture is noted in the trace, never raised over it."""
    how = "returned"
    try:
        yield
    except BaseException as e:
        how = f"raised {type(e).__name__}: {e}"[:500]
        raise
    finally:
        if session.evidence is not None:
            try:
                await session.capture("end", exit=how)
            except Exception as e:
                session.evidence.error(f"end capture after the episode {how}: {type(e).__name__}: {e}"[:1000])


def _tests_archive(tests: Path) -> bytes:
    """The task's ``tests/``, its ``test.sh`` telling a broken verifier or setup from a failed run."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in sorted(p for p in tests.rglob("*") if p.is_file()):
            data = path.read_bytes()
            if path == tests / "test.sh":
                data = webharbor_test_sh(data.decode()).encode()
            info = tarfile.TarInfo(str(path.relative_to(tests)))
            info.size, info.mode = len(data), 0o755 if path.suffix == ".sh" else 0o644
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()
