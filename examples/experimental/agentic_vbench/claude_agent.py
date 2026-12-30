"""Claude Code as the AgenticVBench policy agent: baked CLI, no network, its Messages calls over SessionBridge."""

from __future__ import annotations

import asyncio
import json
import shlex
from collections.abc import Awaitable
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from agent import ModelServiceError, stage_materials
from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions
from harbor.agents.options import Cli
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from session_bridge import BRIDGE_PORT, SessionBridge

SYSTEM_PROMPT = """You are a video and audio editing engineer working inside a Linux workspace with no network.
Do not run `pip install` or download from the internet; everything you need is preinstalled offline.
All task source materials are in `/workspace/materials/`. Use `/workspace/work/` for temporary files, and place all required deliverables in `/workspace/output/` exactly as the task instructions specify.
`ffmpeg`, `ffprobe`, `python3`, `cv2`, `numpy`, `scipy`, `skimage`, `soundfile`, `librosa`, `PIL`, `matplotlib`, and offline Piper TTS are installed.
To look at footage, render an image and then open it with the Read tool, or inspect speech/sound:
- speech transcript with timestamps (fast built-in GPU Whisper tool; do not load Whisper locally): `transcribe FILE` (or `transcribe --json FILE`)
- video frame grid: `python3 /opt/vbench/inspect_media.py grid --paths CLIP [CLIP ...] --out /workspace/work/grid.jpg [--start S --end S --num-frames N]`
- audio waveform and spectrogram: `python3 /opt/vbench/inspect_media.py audio --path FILE --out /workspace/work/audio.jpg`
- offline voice-over narration (when a brief asks for a new narrator): `echo "Your script" | piper -m /opt/vbench/voices/en_US-lessac-medium.onnx -f /workspace/work/vo.wav`

Working rules:
1. Look at the actual footage, audio, or transcript before choosing clips, ordering shots, cutting speech, or tuning filters. Do not guess from filenames.
2. Verify your final outputs in `/workspace/output/` (existence, duration, streams, manifest JSON schema, and how they look) before you finish.
"""


class ClaudeCodeVBenchOptions(ClaudeCodeOptions):
    task_id: str = ""
    base_task_id: str = ""
    family: str = ""
    clip_perm_json: str = ""
    materials_tar_path: str = ""
    session_url: str = ""
    whisper_url: str = ""
    # A small fixed tool set keeps the prompt short and leaves no subagents or background tools to call the model.
    tools: Annotated[str | None, Cli("--tools")] = "Bash,Read,Write,Edit"
    append_system_prompt: Annotated[str | None, Cli("--append-system-prompt")] = SYSTEM_PROMPT


# Runs in the policy sandbox: a TCP connect to each blocked target, and one GET through the bridge.
_PROBE = """
import json, socket, sys, urllib.error, urllib.request
report = {}
for name, host, port in json.loads(sys.argv[1]):
    try:
        socket.create_connection((host, port), timeout=8).close()
        report[name] = "connected"
    except OSError as exc:
        report[name] = type(exc).__name__
try:
    urllib.request.urlopen(sys.argv[2], timeout=60)
    report["bridge"] = "200"
except urllib.error.HTTPError as exc:
    report["bridge"] = str(exc.code)
except OSError as exc:
    report["bridge"] = type(exc).__name__
print(json.dumps(report))
"""


class SandboxIsolationError(RuntimeError):
    """Raised when an E2B sandbox fails the strict pre-run network-isolation probe."""


async def probe_isolation(environment: BaseEnvironment, session_url: str) -> dict[str, str]:
    """The bridge must answer with its refusal; no blocked target may accept a connection."""
    session = urlsplit(session_url)
    blocked = [
        ("public_name", "api.anthropic.com", 443),
        ("public_ip", "1.1.1.1", 80),
        ("session_server", session.hostname, session.port),
    ]
    command = f"python3 -c {shlex.quote(_PROBE)} {shlex.quote(json.dumps(blocked))} http://127.0.0.1:{BRIDGE_PORT}/"
    result = await environment.exec(command, timeout_sec=120)
    report = json.loads((result.stdout or "{}").strip().splitlines()[-1])
    if report.get("bridge") != "404" or any(report.get(name, "connected") == "connected" for name, _, _ in blocked):
        raise SandboxIsolationError(f"the policy sandbox's network is not isolated as intended: {report}")
    return report


async def run_through_bridge(bridge: SessionBridge, cli: Awaitable[None]) -> None:
    """Await the CLI's run; a failed model call or a broken bridge fails the run as infrastructure, even if the CLI
    retried past it: the session may have recorded the turn whose reply was lost."""
    run, broken = asyncio.ensure_future(cli), asyncio.ensure_future(bridge.broken.wait())
    try:
        await asyncio.wait({run, broken}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        broken.cancel()
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
    error = None if run.cancelled() else run.exception()
    if bridge.stats["infra_errors"]:
        raise ModelServiceError(f"model service failed: {bridge.stats['infra_errors'][0]}") from error
    if error:
        raise error


class ClaudeCodeVBenchAgent(ClaudeCode):
    options_model = ClaudeCodeVBenchOptions
    options: ClaudeCodeVBenchOptions
    _report: dict[str, Any] | None = None

    async def configure(self, environment: BaseEnvironment) -> None:
        await super().configure(environment)
        clip_perm = json.loads(self.options.clip_perm_json) if self.options.clip_perm_json else None
        tar_path = Path(self.options.materials_tar_path) if self.options.materials_tar_path else None
        await stage_materials(
            environment,
            self.options.task_id,
            tar_path,
            base_task_id=self.options.base_task_id,
            family=self.options.family,
            clip_perm=clip_perm,
        )

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        # Harbor's exec cannot stream stdin, so the bridge drives the E2B sandbox itself.
        bridge = SessionBridge(environment._sandbox, self.options.session_url, whisper_url=self.options.whisper_url)
        self._report = {"session_bridge": bridge.stats}
        try:
            async with bridge:
                self._report["isolation"] = await probe_isolation(environment, self.options.session_url)
                await run_through_bridge(bridge, super().run(instruction, environment, context))
        finally:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "session_bridge.json").write_text(json.dumps(self._report) + "\n", encoding="utf-8")

    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        context.metadata = {**(context.metadata or {}), **(self._report or {})}
