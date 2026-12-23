"""Claude Code as the AgenticVBench policy agent: baked CLI, no network, its Messages calls over SessionBridge."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Annotated, Any

from agent import ModelServiceError, stage_materials
from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions
from harbor.agents.options import Cli
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from session_bridge import BRIDGE_PORT, SessionBridge

SYSTEM_PROMPT = """You are a video and audio editing engineer working inside a Linux workspace with no network.
All task source materials are in `/workspace/materials/`. Use `/workspace/work/` for temporary files, and place all required deliverables in `/workspace/output/` exactly as the task instructions specify.
`ffmpeg`, `ffprobe`, `python3`, `cv2`, `numpy`, `scipy`, `skimage`, `soundfile`, `librosa`, `PIL` and `matplotlib` are installed.
To look at footage, render an image and then open it with the Read tool:
- video frame grid: `python3 /opt/vbench/inspect_media.py grid --paths CLIP [CLIP ...] --out /workspace/work/grid.jpg [--start S --end S --num-frames N]`
- audio waveform and spectrogram: `python3 /opt/vbench/inspect_media.py audio --path FILE --out /workspace/work/audio.jpg`

Working rules:
1. Look at the actual footage or audio before choosing clips, ordering shots or tuning filters. Do not guess from filenames.
2. Verify your final outputs in `/workspace/output/` (existence, duration, streams, manifest JSON schema, and how they look) before you finish.
"""


class ClaudeCodeVBenchOptions(ClaudeCodeOptions):
    task_id: str = ""
    materials_tar_path: str = ""
    session_url: str = ""
    # A small fixed tool set keeps the prompt short and leaves no subagents or background tools to call the model.
    tools: Annotated[str | None, Cli("--tools")] = "Bash,Read,Write,Edit"
    append_system_prompt: Annotated[str | None, Cli("--append-system-prompt")] = SYSTEM_PROMPT


async def probe_isolation(environment: BaseEnvironment, session_url: str) -> dict[str, str]:
    """curl's exit code per target: the bridge must answer; the internet and the session server must not."""
    targets = {
        "bridge": f"http://127.0.0.1:{BRIDGE_PORT}/",
        "public_name": "https://api.anthropic.com",
        "public_ip": "http://1.1.1.1",
        "session_server": session_url,
    }
    script = "; ".join(
        f"curl -s -o /dev/null -m 8 {shlex.quote(url)}; echo {name}=$?" for name, url in targets.items()
    )
    result = await environment.exec(script, timeout_sec=60)
    codes = dict(word.split("=", 1) for word in (result.stdout or "").split() if "=" in word)
    if codes.get("bridge") != "0" or any(codes.get(name, "0") == "0" for name in targets if name != "bridge"):
        raise RuntimeError(f"the policy sandbox's network is not isolated as intended: {codes}")
    return codes


class ClaudeCodeVBenchAgent(ClaudeCode):
    options_model = ClaudeCodeVBenchOptions
    options: ClaudeCodeVBenchOptions
    _report: dict[str, Any] | None = None

    async def configure(self, environment: BaseEnvironment) -> None:
        await super().configure(environment)
        await stage_materials(environment, self.options.task_id, Path(self.options.materials_tar_path))

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        # Harbor's exec cannot stream stdin, so the bridge drives the E2B sandbox itself.
        bridge = SessionBridge(environment._sandbox, self.options.session_url)
        self._report = {"session_bridge": bridge.stats}
        try:
            async with bridge:
                self._report["isolation"] = await probe_isolation(environment, self.options.session_url)
                await super().run(instruction, environment, context)
        except Exception as exc:
            if bridge.stats["infra_errors"]:
                raise ModelServiceError(f"model service failed: {bridge.stats['infra_errors'][0]}") from exc
            raise
        finally:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "session_bridge.json").write_text(json.dumps(self._report) + "\n", encoding="utf-8")

    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        context.metadata = {**(context.metadata or {}), **(self._report or {})}
