"""A WebHarbor or MobileGym task in full Chrome on an AgentENV sandbox's X11 display.

    async with open_webharbor(task_dir) as session:        # or open_mobilegym(task_row)
        png = await session.observe()                      # the X11 screen at the start page
        await session.xdotool("mousemove", "628", "360", "click", "1")
        png = await session.observe("click", x=628, y=360) # after each action: wait for the page, record, screenshot
        verdict = await session.verify(answer="...")       # None when the agent never called done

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
from collections.abc import AsyncIterator
from pathlib import Path

import tomllib
from examples.experimental.browser_page.page_client import PageClient
from examples.experimental.browser_page.sandbox import SandboxSpec, open_e2b
from examples.experimental.cua_synth.adapters.harbor_worlds import classify, webharbor_test_sh
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.pillar1.x11_chrome import templates

from miles.rollout.agentic.errors import InfraAbort

AGENT_USER = "ubuntu"
DISPLAY = ":0"


class InputError(ValueError):
    """xdotool refused the input, such as a key it does not know."""


class _Client(PageClient):
    async def observe(self, name: str | None, args: dict) -> bytes:
        return (await self._request("POST", "/observe", {"name": name, "args": args})).content

    async def finish(self, answer: str | None) -> dict:
        return await self._json("POST", "/finish", {"answer": answer})


class ChromeSession:
    """One task on one sandbox. ``display`` is the screen's size in pixels, the space of screenshots and clicks."""

    def __init__(self, sandbox, client: _Client, template: templates.X11Template, instruction: str):
        self.sandbox, self.client, self.instruction = sandbox, client, instruction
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

    async def observe(self, name: str | None = None, **args) -> bytes:
        """The screen once the page has settled after the action ``name``, which the verifier's evidence records.

        ``name`` is ``click``, ``drag``, ``scroll``, ``type``, ``key`` or ``wait`` with the arguments it ran with (``text``
        for what was typed); call it once without a name before the first action."""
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

    async def verify(self, answer: str | None) -> Verdict:
        raise NotImplementedError


class WebHarborSession(ChromeSession):
    """Judged by the task's own ``tests/test.sh``, run as root in the site's sandbox as Harbor runs it."""

    task_dir: Path

    async def verify(self, answer: str | None) -> Verdict:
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
    """Judged by MobileGym's own judge on the page's final state, through the recipe's adapter."""

    task: dict
    max_steps: int

    async def verify(self, answer: str | None) -> Verdict:
        stop_reason = "MAX_STEPS" if answer is None else "COMPLETE"
        episode = {"stop_reason": stop_reason, "steps": self.steps, "answer": answer}
        report = await self.client.task_reward({**self.task, "episode": episode})
        return Verdict(
            score=report["reward"], success=report["is_correct"], details=report, error=report.get("error") or None
        )


@contextlib.asynccontextmanager
async def open_webharbor(task_dir: Path, spec: SandboxSpec | None = None) -> AsyncIterator[WebHarborSession]:
    """A prepared WebHarbor task dir (``prepare_web_tasks.py --kind webharbor``) with Chrome on its site's start page."""
    template = templates.webharbor_template(task_dir)
    instruction = (Path(task_dir) / "instruction.md").read_text().strip()
    async with _open(WebHarborSession, template, instruction, spec) as session:
        session.task_dir = Path(task_dir)
        yield session


@contextlib.asynccontextmanager
async def open_mobilegym(task: dict, spec: SandboxSpec | None = None) -> AsyncIterator[MobileGymSession]:
    """A MobileGym task row (``tasks/*.jsonl``, with its ``task_seed``) reset on the phone-shaped display.

    ``instruction`` is the prompt MobileGym renders at that seed."""
    async with _open(MobileGymSession, templates.mobilegym_x11_template(), "", spec) as session:
        reset = await session.client.task_reset(task)
        session.task, session.instruction, session.max_steps = task, reset["instruction"], reset["max_steps"]
        yield session


@contextlib.asynccontextmanager
async def _open(cls, template: templates.X11Template, instruction: str, spec: SandboxSpec | None) -> AsyncIterator:
    spec = dataclasses.replace(spec or SandboxSpec(), template=template.alias)
    async with open_e2b(spec) as sandbox:
        url = f"{spec.scheme}://{sandbox.get_host(templates.PORT)}"
        client = _Client(url, traffic_token=sandbox.traffic_access_token, timeout_s=spec.request_timeout_s)
        try:
            await client.wait_healthy(spec.ready_timeout_s)
            yield cls(sandbox, client, template, instruction)
        finally:
            await client.aclose()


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
