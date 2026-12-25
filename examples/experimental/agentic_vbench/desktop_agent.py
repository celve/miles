"""Desktop agent for AgenticVBench Pro's Kdenlive task: Pro's own `computer` tool plus the container shell."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from typing import Any, ClassVar

from agent import TOOLS_SCHEMA, AgenticVBenchAgent, _is_cmd_timeout, _parse_tool_args, _truncate_text
from harbor.environments.base import BaseEnvironment
from kdenlive_template import COMPUTER_CALL

_BRIEF_MINUTES = 60  # the instruction's own budget, which Pro's status line counts down
_SHOT = "/tmp/avb_computer_call.png"


class DesktopToolError(RuntimeError):
    """The sandbox could not run a tool at all; a call the tool itself rejects is text for the model instead."""


class KdenliveDesktopAgent(AgenticVBenchAgent):
    """Drives the already-open Kdenlive; every `computer` call runs Pro's MCP server code inside the sandbox."""

    closing_turns: ClassVar[int] = 20  # saving and rendering through the interface takes about ten

    system_prompt: ClassVar[
        str
    ] = """You are a video editor working on a Linux desktop where Kdenlive is already open.

Tools:
- `computer`: see and operate the desktop (screenshots, mouse, keyboard). Pass `see=true` to get a screenshot back with an action.
- `run_bash`: a shell on the same machine, for reading the brief and looking at the material.
- `finish`: call it once the saved project and its render are both in `/workspace/output/`.

Look at a screenshot before you click, and check the result after each step. Do the editing in Kdenlive. Leave enough time to save the project and render it: without both files the work scores nothing."""

    @staticmethod
    def name() -> str:
        return "kdenlive-desktop"

    async def setup(self, environment: BaseEnvironment) -> None:
        # Pro's setup.sh deletes itself, so a copy runs.
        started = await environment.exec(
            "bash -lc 'cp /opt/avb/setup.sh /tmp/setup.sh && /tmp/setup.sh'", timeout_sec=400, user="root"
        )
        if started.return_code != 0 or "main window 0x" not in (started.stdout or ""):
            raise RuntimeError(f"Kdenlive did not come up: {started.stdout} {started.stderr}")
        schema = await self._computer(environment, "--schema")
        shared = [t for t in TOOLS_SCHEMA if t["function"]["name"] in ("run_bash", "finish")]
        self.tools = [{"type": "function", "function": json.loads(schema.stdout)}, *shared]
        self._deadline_ts = time.time() + _BRIEF_MINUTES * 60
        self._hard_stop = time.monotonic() + self._opts().time_limit_sec

    async def _computer(self, environment: BaseEnvironment, call: str):
        command = f"rm -f {_SHOT}; /opt/avb/venv/bin/python -W ignore {COMPUTER_CALL} {call} --out {_SHOT}"
        deadline = getattr(self, "_deadline_ts", 0)
        return await environment.exec(
            f"bash -lc '{command}'", timeout_sec=120, user="root", env={"AVB_DEADLINE_TS": str(deadline)}
        )

    def _within_limit(self, name: str, raw_args: Any) -> Any:
        """Shorten a shell command's timeout to what is left of the episode."""
        if name != "run_bash" or not self._opts().time_limit_sec:
            return raw_args
        try:
            args = _parse_tool_args(raw_args)
            asked = int(args.get("timeout_sec") or 120)
        except (TypeError, ValueError):
            return raw_args  # the shared tool reports the bad argument
        return {**args, "timeout_sec": min(asked, int(self._hard_stop - time.monotonic()))}

    async def _exec_tool(
        self, name: str, raw_args: Any, environment: BaseEnvironment, state: dict[str, Any]
    ) -> tuple[str, str | None, bool]:
        try:
            return await self._run_tool(name, raw_args, environment, state)
        except DesktopToolError:
            raise
        except Exception as exc:
            raise DesktopToolError(f"{name}: {type(exc).__name__}: {exc}") from exc

    async def _run_tool(
        self, name: str, raw_args: Any, environment: BaseEnvironment, state: dict[str, Any]
    ) -> tuple[str, str | None, bool]:
        if name in ("run_bash", "finish"):
            return await super()._exec_tool(name, self._within_limit(name, raw_args), environment, state)
        state["tool_counts"][name] = state["tool_counts"].get(name, 0) + 1
        if name != "computer":
            return json.dumps({"error": f"unknown tool {name!r}"}), None, False
        try:
            args = _parse_tool_args(raw_args)
        except Exception as exc:
            return json.dumps({"error": f"invalid JSON arguments for computer: {exc}"}), None, False
        actions = state.setdefault("computer_actions", {})
        action = str(args.get("action"))
        actions[action] = actions.get(action, 0) + 1

        blob = base64.b64encode(json.dumps(args).encode()).decode()
        try:
            res = await self._computer(environment, blob)
        except Exception as exc:
            if _is_cmd_timeout(exc):
                return "[computer error] the action timed out after 120s", None, False
            raise
        if res.return_code != 0:
            raise DesktopToolError(f"computer call failed ({res.return_code}): {(res.stderr or '')[-800:]}")
        text = _truncate_text((res.stdout or "").strip(), 4000)
        if not await environment.is_file(_SHOT, user="root"):
            return text, None, False
        if state["images_sent"] >= self._opts().max_images:
            return f"{text}\n[image budget exhausted; image omitted]", None, False
        data_url, nbytes, rejected = await self._download_image_data_url(environment, _SHOT, "image/png")
        if data_url is None:
            return f"{text}\n[image omitted: {rejected}]", None, False
        state["images_sent"] += 1
        digest = hashlib.sha256(base64.b64decode(data_url.partition(",")[2])).hexdigest()
        state.setdefault("image_sha256", []).append(digest)
        state["image_bytes"] += nbytes
        return text, data_url, False
