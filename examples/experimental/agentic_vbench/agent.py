"""Host-side multimodal Harbor BaseAgent for AgenticVBench v1 through Miles's session server."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import shlex
import tempfile
import time
from pathlib import Path
from typing import Any, ClassVar

import httpx
from harbor.agents.agent_auth_resolution import ModelConnectionSpec
from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field
from renumber import apply_clip_perm_shell_cmd
from verifier import upload_slot

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a video and audio editing engineer working inside a Linux workspace.
All task source materials are in `/workspace/materials/`. You may use `/workspace/work/` for temporary files, and you MUST place all required deliverables in `/workspace/output/` exactly as specified by the task instructions.

You have access to these tools:
- `run_bash`: execute bash commands in `/workspace` (`ffmpeg`, `ffprobe`, `python3`, `cv2`, `numpy`, `scipy`, `skimage`, `soundfile`, `librosa`, `PIL`, `matplotlib` are preinstalled).
- `inspect_video`: extract a timestamped frame contact-sheet grid from one video (across a time range) or an overview grid across multiple candidate clips, returning both metadata and the image so you can see the footage directly.
- `inspect_audio`: render a labeled waveform and spectrogram image plus per-second acoustic diagnostics for a `.wav` file or a video's audio track.
- `inspect_image`: view any still frame, crop, or diagnostic chart you saved under `/workspace/`.
- `finish`: call once you have rendered and verified all deliverables in `/workspace/output/`.

Working rules:
1. Always inspect the actual footage or audio before choosing clips, ordering shots, or tuning filter parameters — do not guess from filenames alone.
2. For tasks with many candidate clips, call `inspect_video` with batches of clip paths (e.g. 6-9 clips at once) to view an overview contact sheet before drilling into specific clips or time ranges.
3. Verify your final rendered outputs in `/workspace/output/` (file existence, duration, stream validity, manifest JSON schema, and visual/audio quality via `inspect_video` or `inspect_audio`) before calling `finish`.
"""

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a bash command in /workspace inside the isolated container and return exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to execute in /workspace."},
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Command timeout in seconds (10 to 300, default 120).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_video",
            "description": (
                "Extract timestamped frames from one video (across start_sec..end_sec) or an overview grid across "
                "multiple candidate clips (up to 12 paths), returning metadata and the rendered JPEG contact sheet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "One or more video file paths under /workspace (e.g. ['/workspace/materials/1.mp4']).",
                    },
                    "start_sec": {"type": "number", "description": "Start timestamp in seconds (single-video mode)."},
                    "end_sec": {
                        "type": "number",
                        "description": "End timestamp in seconds (single-video mode; omit for EOF).",
                    },
                    "num_frames": {
                        "type": "integer",
                        "description": "Frames to sample in single-video mode (1-12, default 6).",
                    },
                    "frames_per_clip": {
                        "type": "integer",
                        "description": "Frames per clip in multi-clip mode (1 or 2, default 1).",
                    },
                    "cols": {"type": "integer", "description": "Grid column count (optional)."},
                    "tile_width": {"type": "integer", "description": "Tile width in pixels (160-512, default 360)."},
                },
                "required": ["paths"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_audio",
            "description": "Analyze a WAV file or video audio track and return per-second acoustic stats plus a waveform/spectrogram image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to audio or video file under /workspace."},
                    "start_sec": {"type": "number", "description": "Window start in seconds (default 0)."},
                    "end_sec": {"type": "number", "description": "Window end in seconds (omit for full clip)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image",
            "description": "Inspect a PNG/JPEG image file created under /workspace (e.g. an extracted frame crop or plot).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to image file under /workspace."},
                    "max_width": {"type": "integer", "description": "Max width in pixels (128-1024, default 896)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "End the task after verifying all required deliverables are saved in /workspace/output/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of deliverables and verification."},
                },
                "required": ["summary"],
            },
        },
    },
]

_CONTEXT_LIMIT_HINTS = (
    "maximum context length",
    "context_length_exceeded",
    "max_seq_len",
    "exceeds the model's maximum",
    "prompt is too long",
    "input length",
)


def _truncate_text(text: str, limit: int = 6000) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 48
    return f"{text[:head]}\n...[truncated {len(text) - limit} chars]...\n{text[-tail:]}"


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must decode to a JSON object")
    return parsed


class ModelServiceError(RuntimeError):
    """Raised when the model/session endpoint fails with a transport error or 5xx/rate-limit response."""


def _is_cmd_timeout(exc: BaseException) -> bool:
    return isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or type(exc).__name__ == "TimeoutException"


def _is_context_limit_error(status_code: int, body: str) -> bool:
    if status_code not in (400, 413, 422):
        return False
    low = body.lower()
    return any(hint in low for hint in _CONTEXT_LIMIT_HINTS)


async def stage_materials(
    environment: BaseEnvironment,
    task_id: str,
    materials_tar_path: Path | None,
    *,
    base_task_id: str = "",
    family: str = "",
    clip_perm: dict[str, str] | None = None,
) -> None:
    """Reset /workspace and unpack the task's materials: baked into the template, else uploaded from the cache."""
    if family == "repurpose":
        # Move instead of copy so a 4.7 GB source video does not double container disk usage.
        prep = await environment.exec(
            "rm -rf /workspace/materials /workspace/output /workspace/work /tests && "
            "mkdir -p /workspace/materials /workspace/output /workspace/work && "
            "test -f /baked/source.mp4 && test -f /baked/brief.md && "
            "mv /baked/source.mp4 /workspace/materials/source.mp4 && "
            "cp /baked/brief.md /workspace/materials/brief.md",
            timeout_sec=120,
        )
        if prep.return_code != 0:
            raise RuntimeError(f"Repurpose workspace staging failed ({prep.return_code}): {prep.stderr or prep.stdout}")
        return

    if materials_tar_path is None or not materials_tar_path.is_file():
        raise FileNotFoundError(f"Cached materials tar not found: {materials_tar_path}")

    baked_id = base_task_id or task_id
    baked = f"/opt/vbench_materials/{baked_id}.tar"
    prep = await environment.exec(
        "rm -rf /workspace/materials /workspace/output /workspace/work /tests && "
        "mkdir -p /workspace/materials /workspace/output /workspace/work && "
        f"if [ -f {shlex.quote(baked)} ]; then "
        f"tar -xf {shlex.quote(baked)} -C /workspace/materials && rm -rf /opt/vbench_materials && echo VBENCH_BAKED_OK; "
        "else rm -rf /opt/vbench_materials && echo VBENCH_BAKED_MISSING; fi",
        timeout_sec=120,
    )
    if prep.return_code != 0:
        raise RuntimeError(f"Workspace reset failed ({prep.return_code}): {prep.stderr or prep.stdout}")
    if "VBENCH_BAKED_OK" not in (prep.stdout or ""):
        async with upload_slot():
            await environment.upload_file(materials_tar_path, "/tmp/materials.tar")
        unpack = await environment.exec(
            "tar -xf /tmp/materials.tar -C /workspace/materials && rm -f /tmp/materials.tar",
            timeout_sec=120,
        )
        if unpack.return_code != 0:
            raise RuntimeError(f"Materials unpack failed ({unpack.return_code}): {unpack.stderr or unpack.stdout}")

    if clip_perm:
        rename = await environment.exec(apply_clip_perm_shell_cmd(clip_perm), timeout_sec=60)
        if rename.return_code != 0:
            raise RuntimeError(f"Clip renumbering failed ({rename.return_code}): {rename.stderr or rename.stdout}")


class AgenticVBenchAgentOptions(AgentOptions):
    api_base: str = ""
    api_key: str = "dummy"
    task_id: str = ""
    materials_tar_path: str = ""
    max_turns: int = 45
    max_images: int = 16
    vision_enabled: bool = True
    image_role: str = "tool"
    request_timeout_sec: float = 300.0
    temperature: float | None = None
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    model_info: dict[str, Any] = Field(default_factory=dict)


class AgenticVBenchAgent(BaseAgent):
    """Append-only multimodal tool-use agent speaking OpenAI chat completions to Miles's session server."""

    MODEL_CONNECTION: ClassVar[ModelConnectionSpec | None] = ModelConnectionSpec()
    options_model: ClassVar[type[AgentOptions] | None] = AgenticVBenchAgentOptions

    def __init__(self, *args: Any, skip_model_parsing: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, skip_model_parsing=skip_model_parsing, **kwargs)

    @staticmethod
    def name() -> str:
        return "agentic-vbench"

    def version(self) -> str | None:
        return "0.1.0"

    def _opts(self) -> AgenticVBenchAgentOptions:
        assert isinstance(self.options, AgenticVBenchAgentOptions)
        return self.options

    async def setup(self, environment: BaseEnvironment) -> None:
        opts = self._opts()
        await stage_materials(environment, opts.task_id, Path(opts.materials_tar_path))

    async def _post_completion(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, Any]],
    ) -> tuple[int, dict[str, Any] | None, str]:
        opts = self._opts()
        url = f"{opts.api_base.rstrip('/')}/chat/completions"
        model = (self.model_name or "model").removeprefix("openai/")
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": TOOLS_SCHEMA,
            "tool_choice": "auto",
            **opts.sampling_params,
        }
        if opts.temperature is not None:
            body["temperature"] = opts.temperature
        headers = {"Authorization": f"Bearer {opts.api_key}", "Content-Type": "application/json"}
        try:
            resp = await client.post(url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise ModelServiceError(f"Model endpoint transport error ({type(exc).__name__}): {exc}") from exc
        if resp.status_code != 200:
            return resp.status_code, None, resp.text[:2000]
        return 200, resp.json(), ""

    async def _download_jpeg_data_url(
        self, environment: BaseEnvironment, remote_path: str
    ) -> tuple[str | None, int, str | None]:
        with tempfile.TemporaryDirectory(prefix="vbench_img_") as tmp_dir:
            local = Path(tmp_dir) / "obs.jpg"
            await environment.download_file(remote_path, local)
            raw = local.read_bytes()
        try:
            await environment.exec(f"rm -f {shlex.quote(remote_path)}", timeout_sec=15)
        except Exception:
            pass
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
            if w < 28 or h < 28 or max(w / max(h, 1), h / max(w, 1)) >= 100.0:
                return None, 0, f"invalid dimensions {w}x{h} for vision encoder (need >=28px and aspect ratio <100)"
        except Exception:
            pass
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", len(raw), None

    async def _exec_tool(
        self,
        name: str,
        raw_args: Any,
        environment: BaseEnvironment,
        state: dict[str, Any],
    ) -> tuple[str, str | None, bool]:
        """Execute one tool call; returns (text_payload, optional_data_url, finished)."""
        opts = self._opts()
        state["tool_counts"][name] = state["tool_counts"].get(name, 0) + 1
        try:
            args = _parse_tool_args(raw_args)
        except Exception as exc:
            return json.dumps({"error": f"invalid JSON arguments for {name}: {exc}"}), None, False

        if name == "finish":
            listing = ""
            has_file_out = "unknown"
            try:
                ls = await environment.exec("ls -la /workspace/output", timeout_sec=30)
                has_file = await environment.exec(
                    "find /workspace/output -maxdepth 3 -type f | head -n 1", timeout_sec=15
                )
                listing = _truncate_text(ls.stdout or ls.stderr or "", 2000)
                has_file_out = (has_file.stdout or "").strip()
            except Exception:
                pass
            if not has_file_out and state.get("empty_finish_warnings", 0) == 0:
                state["empty_finish_warnings"] = 1
                return (
                    json.dumps(
                        {
                            "status": "not_finished",
                            "error": "/workspace/output/ is currently empty. Render and verify all required deliverables in /workspace/output/ before calling finish.",
                            "output_listing": listing,
                        }
                    ),
                    None,
                    False,
                )
            return (
                json.dumps(
                    {
                        "status": "finished",
                        "summary": str(args.get("summary", ""))[:500],
                        "output_listing": listing,
                    }
                ),
                None,
                True,
            )

        if name == "run_bash":
            cmd = str(args.get("command", "")).strip()
            if not cmd:
                return json.dumps({"error": "empty command"}), None, False
            try:
                raw_timeout = args.get("timeout_sec")
                timeout_sec = max(10, min(int(raw_timeout if raw_timeout is not None else 120), 300))
            except (TypeError, ValueError) as exc:
                return json.dumps({"error": f"invalid timeout_sec for run_bash: {exc}"}), None, False
            try:
                res = await environment.exec(f"bash -lc {shlex.quote(cmd)}", cwd="/workspace", timeout_sec=timeout_sec)
            except Exception as exc:
                if _is_cmd_timeout(exc):
                    state["bash_nonzero_exits"] += 1
                    return (
                        json.dumps(
                            {
                                "exit_code": 124,
                                "error": f"command timed out after {timeout_sec}s; split or optimize the command (e.g. faster ffmpeg preset, stream copy, or subsampled frames) and retry",
                            }
                        ),
                        None,
                        False,
                    )
                raise
            if res.return_code != 0:
                state["bash_nonzero_exits"] += 1
            payload = {
                "exit_code": res.return_code,
                "stdout": _truncate_text(res.stdout or "", 4000),
                "stderr": _truncate_text(res.stderr or "", 2000),
            }
            return json.dumps(payload), None, False

        if name in ("inspect_video", "inspect_audio", "inspect_image"):
            obs_idx = state["obs_counter"] + 1
            state["obs_counter"] = obs_idx
            remote_out = f"/tmp/vbench_obs_{obs_idx}.jpg"

            try:
                if name == "inspect_video":
                    paths = args.get("paths")
                    if isinstance(paths, str):
                        paths = [paths]
                    if not isinstance(paths, list) or not paths:
                        return json.dumps({"error": "inspect_video requires non-empty `paths` list"}), None, False
                    cmd_parts = ["python3", "/opt/vbench/inspect_media.py", "grid", "--out", remote_out, "--paths"]
                    cmd_parts.extend(str(p) for p in paths[:12])
                    if args.get("start_sec") is not None:
                        cmd_parts.extend(["--start", str(float(args["start_sec"]))])
                    if args.get("end_sec") is not None:
                        cmd_parts.extend(["--end", str(float(args["end_sec"]))])
                    if args.get("num_frames") is not None:
                        cmd_parts.extend(["--num-frames", str(int(args["num_frames"]))])
                    if args.get("frames_per_clip") is not None:
                        cmd_parts.extend(["--frames-per-clip", str(int(args["frames_per_clip"]))])
                    if args.get("cols") is not None:
                        cmd_parts.extend(["--cols", str(int(args["cols"]))])
                    tw = int(args["tile_width"]) if args.get("tile_width") is not None else 360
                    cmd_parts.extend(["--tile-width", str(max(160, min(tw, 512)))])
                elif name == "inspect_audio":
                    path = str(args.get("path", "")).strip()
                    if not path:
                        return json.dumps({"error": "inspect_audio requires `path`"}), None, False
                    cmd_parts = [
                        "python3",
                        "/opt/vbench/inspect_media.py",
                        "audio",
                        "--path",
                        path,
                        "--out",
                        remote_out,
                    ]
                    if args.get("start_sec") is not None:
                        cmd_parts.extend(["--start", str(float(args["start_sec"]))])
                    if args.get("end_sec") is not None:
                        cmd_parts.extend(["--end", str(float(args["end_sec"]))])
                else:
                    path = str(args.get("path", "")).strip()
                    if not path:
                        return json.dumps({"error": "inspect_image requires `path`"}), None, False
                    cmd_parts = [
                        "python3",
                        "/opt/vbench/inspect_media.py",
                        "image",
                        "--path",
                        path,
                        "--out",
                        remote_out,
                    ]
                    mw = int(args["max_width"]) if args.get("max_width") is not None else 896
                    cmd_parts.extend(["--max-width", str(max(128, min(mw, 1024)))])
            except (TypeError, ValueError) as exc:
                return json.dumps({"error": f"invalid numeric argument for {name}: {exc}"}), None, False

            try:
                res = await environment.exec(
                    " ".join(shlex.quote(c) for c in cmd_parts), cwd="/workspace", timeout_sec=120
                )
            except Exception as exc:
                if _is_cmd_timeout(exc):
                    return (
                        json.dumps({"error": f"{name} timed out after 120s; reduce clip count or range and retry"}),
                        None,
                        False,
                    )
                raise
            if res.return_code != 0:
                return (
                    json.dumps(
                        {
                            "error": f"{name} failed (exit {res.return_code})",
                            "stdout": _truncate_text(res.stdout or "", 1500),
                            "stderr": _truncate_text(res.stderr or "", 1500),
                        }
                    ),
                    None,
                    False,
                )

            meta_text = _truncate_text((res.stdout or "").strip(), 4000)
            if not opts.vision_enabled:
                try:
                    await environment.exec(f"rm -f {shlex.quote(remote_out)}", timeout_sec=15)
                except Exception:
                    pass
                return f"{meta_text}\n[vision disabled: image omitted]", None, False
            if state["images_sent"] >= opts.max_images:
                try:
                    await environment.exec(f"rm -f {shlex.quote(remote_out)}", timeout_sec=15)
                except Exception:
                    pass
                return (
                    f"{meta_text}\n[image budget exhausted ({opts.max_images}/{opts.max_images}); image omitted]",
                    None,
                    False,
                )

            data_url, nbytes, reject_reason = await self._download_jpeg_data_url(environment, remote_out)
            if reject_reason is not None or data_url is None:
                return f"{meta_text}\n[image omitted: {reject_reason}]", None, False
            state["images_sent"] += 1
            state["image_bytes"] += nbytes
            return meta_text, data_url, False

        return json.dumps({"error": f"unknown tool {name!r}"}), None, False

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        opts = self._opts()
        started = time.monotonic()
        ls_mat = await environment.exec("ls -la /workspace/materials", timeout_sec=30)
        mat_listing = _truncate_text(ls_mat.stdout or "(empty)", 3000)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{instruction.strip()}\n\nCurrent `/workspace/materials/` listing:\n```\n{mat_listing}\n```",
            },
        ]

        state: dict[str, Any] = {
            "task_id": opts.task_id,
            "vision_enabled": opts.vision_enabled,
            "image_role": opts.image_role,
            "max_turns": opts.max_turns,
            "max_images": opts.max_images,
            "turns": 0,
            "obs_counter": 0,
            "images_sent": 0,
            "image_bytes": 0,
            "tool_counts": {},
            "bash_nonzero_exits": 0,
            "empty_finish_warnings": 0,
            "unclosed_think_turns": 0,
            "empty_assistant_turns": 0,
            "model_sec": 0.0,
            "tool_sec": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "stop_reason": "max_turns",
            "http_errors": [],
        }

        timeout = httpx.Timeout(opts.request_timeout_sec, connect=30.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                for turn in range(1, opts.max_turns + 1):
                    state["turns"] = turn
                    t_model = time.monotonic()
                    status_code, data, err_body = await self._post_completion(client, messages)
                    state["model_sec"] += time.monotonic() - t_model

                    if status_code != 200 or data is None:
                        state["http_errors"].append({"turn": turn, "status": status_code, "body": err_body[:500]})
                        if _is_context_limit_error(status_code, err_body):
                            state["stop_reason"] = "context_limit"
                            break
                        if status_code >= 500 or status_code in (408, 429):
                            state["stop_reason"] = f"model_http_{status_code}"
                            raise ModelServiceError(
                                f"Model endpoint HTTP {status_code} at turn {turn}: {err_body[:400]}"
                            )
                        state["stop_reason"] = f"http_{status_code}"
                        raise RuntimeError(f"Model endpoint HTTP {status_code} at turn {turn}: {err_body[:400]}")

                    usage = data.get("usage") or {}
                    state["input_tokens"] += int(usage.get("prompt_tokens") or 0)
                    state["output_tokens"] += int(usage.get("completion_tokens") or 0)

                    choices = data.get("choices") or []
                    if not choices:
                        state["stop_reason"] = "empty_choices"
                        break
                    choice = choices[0]
                    msg = choice.get("message") or {}
                    content = msg.get("content")
                    reasoning = msg.get("reasoning_content")
                    tool_calls = msg.get("tool_calls") or []

                    # Keep exact assistant fields unmodified so Miles TITO extends a single trajectory root.
                    assistant_record: dict[str, Any] = {"role": "assistant", "content": content or ""}
                    if reasoning is not None:
                        assistant_record["reasoning_content"] = reasoning
                    if tool_calls:
                        assistant_record["tool_calls"] = tool_calls
                    messages.append(assistant_record)

                    if not (content or "").strip() and not tool_calls:
                        state["empty_assistant_turns"] += 1
                        if reasoning:
                            state["unclosed_think_turns"] += 1

                    if not tool_calls:
                        state["stop_reason"] = str(choice.get("finish_reason") or "stop")
                        break

                    finished = False
                    pending_user_images: list[dict[str, Any]] = []
                    t_tool = time.monotonic()
                    for idx, tc in enumerate(tool_calls):
                        fn = tc.get("function") or {}
                        tc_id = tc.get("id") or f"call_{turn}_{idx}"
                        tc_name = str(fn.get("name") or "")
                        text_payload, data_url, did_finish = await self._exec_tool(
                            tc_name, fn.get("arguments"), environment, state
                        )
                        if not did_finish:
                            img_note = (
                                f"images {state['images_sent']}/{opts.max_images}"
                                if opts.vision_enabled
                                else "vision disabled"
                            )
                            warn = (
                                " — finalize and verify /workspace/output/ deliverables soon"
                                if turn >= max(1, opts.max_turns - 4)
                                else ""
                            )
                            text_payload = f"{text_payload}\n[budget: turn {turn}/{opts.max_turns}, {img_note}{warn}]"
                        if data_url and opts.image_role == "tool":
                            tool_content: Any = [
                                {"type": "text", "text": text_payload},
                                {"type": "image_url", "image_url": {"url": data_url}},
                            ]
                        else:
                            tool_content = text_payload
                            if data_url:
                                pending_user_images.append(
                                    {"type": "text", "text": f"Visual observation from {tc_name}:"}
                                )
                                pending_user_images.append({"type": "image_url", "image_url": {"url": data_url}})
                        messages.append(
                            {"role": "tool", "tool_call_id": tc_id, "name": tc_name, "content": tool_content}
                        )
                        finished = finished or did_finish
                    if pending_user_images:
                        messages.append({"role": "user", "content": pending_user_images})
                    state["tool_sec"] += time.monotonic() - t_tool

                    if finished:
                        state["stop_reason"] = "finish_tool"
                        break
        except BaseException as exc:
            if state["stop_reason"] == "max_turns":
                state["stop_reason"] = type(exc).__name__
            raise
        finally:
            try:
                ls_out = await environment.exec("ls -la /workspace/output", timeout_sec=15)
                state["output_listing"] = _truncate_text(ls_out.stdout or "", 2000)
            except BaseException:
                state["output_listing"] = ""
            state["wall_sec"] = round(time.monotonic() - started, 3)
            state["model_sec"] = round(state["model_sec"], 3)
            state["tool_sec"] = round(state["tool_sec"], 3)

            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "diagnostics.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

            # Save a text-only transcript (strip base64 image payloads so trial logs stay small).
            compact_msgs = _strip_base64_for_log(messages)
            (self.logs_dir / "transcript.json").write_text(json.dumps(compact_msgs, indent=2) + "\n", encoding="utf-8")

            context.n_input_tokens = state["input_tokens"]
            context.n_output_tokens = state["output_tokens"]
            context.metadata = {
                "turns": state["turns"],
                "images_sent": state["images_sent"],
                "image_bytes": state["image_bytes"],
                "vision_enabled": state["vision_enabled"],
                "stop_reason": state["stop_reason"],
                "unclosed_think_turns": state["unclosed_think_turns"],
                "bash_nonzero_exits": state["bash_nonzero_exits"],
                "tool_counts": state["tool_counts"],
            }


def _strip_base64_for_log(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    parts.append({"type": "image_url", "image_url": {"url": f"<data_url len={len(url)}>"}})
                else:
                    parts.append(part)
            cleaned.append({**msg, "content": parts})
        else:
            cleaned.append(msg)
    return cleaned
