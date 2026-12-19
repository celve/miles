from __future__ import annotations

import asyncio
import io
import json
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from tests.fast.fixtures.session_fixtures import make_session_server_config

from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, decode_samples_and_merge_input_sample
from miles.rollout.session.v2.core import SessionCoreV2
from miles.rollout.session.v2.session_state import SessionRegistryV2
from miles.utils.chat_template_utils import get_tito_tokenizer
from miles.utils.chat_template_utils.tito_tokenizer import TEMPLATE_DIR, Qwen38SmallTITOTokenizer
from miles.utils.types import Sample


@dataclass
class _FakeExecResult:
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0


class _FakeEnvironment:
    def __init__(self, jpeg_bytes: bytes) -> None:
        self.jpeg_bytes = jpeg_bytes
        self.commands: list[str] = []
        self.uploaded: list[tuple[str, str]] = []
        self.files: dict[str, bytes] = {}

    async def exec(self, command: str, cwd: str | None = None, timeout_sec: int | None = None, **kwargs: Any):
        self.commands.append(command)
        if "inspect_media.py" in command:
            # Extract `--out <path>` and store fake JPEG bytes.
            parts = command.split()
            out_idx = parts.index("--out") + 1
            out_path = parts[out_idx].strip("'\"")
            self.files[out_path] = self.jpeg_bytes
            return _FakeExecResult(
                stdout=json.dumps({"status": "ok", "output_image": out_path, "grid_size": [448, 252], "num_tiles": 2}),
                return_code=0,
            )
        if "ls -la /workspace/materials" in command:
            return _FakeExecResult(stdout="1.mp4\n2.mp4\n", return_code=0)
        if "ls -la /workspace/output" in command:
            return _FakeExecResult(stdout="solution.mp4\nsolution.json\n", return_code=0)
        return _FakeExecResult(stdout="ok\n", return_code=0)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploaded.append((str(source_path), target_path))

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        Path(target_path).write_bytes(self.files[source_path])


class _FakeQwenTokenizer:
    """Minimal deterministic tokenizer running the real qwen3.8 fixed Jinja template with <|image_pad|> tokens."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {
            "\n": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<|vision_start|>": 4,
            "<|image_pad|>": 5,
            "<|vision_end|>": 6,
        }
        self.inv_vocab: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.all_special_ids: list[int] = [2, 3, 4, 5, 6]
        self.added_tokens_decoder: dict[int, Any] = {}
        self.name_or_path: str = "Qwen/Qwen3.8-27B"
        self.chat_template = (TEMPLATE_DIR / Qwen38SmallTITOTokenizer.FIXED_TEMPLATE.template).read_text(
            encoding="utf-8"
        )

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        skip = set(self.all_special_ids) if skip_special_tokens else set()
        return "".join(self.inv_vocab.get(i, "") for i in ids if i not in skip)

    def _id(self, piece: str) -> int:
        if piece not in self.vocab:
            idx = len(self.vocab) + 1
            self.vocab[piece] = idx
            self.inv_vocab[idx] = piece
        return self.vocab[piece]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._id(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        specials = ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "\n")
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched = None
            for sp in specials:
                if text.startswith(sp, pos):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._id(matched))
                pos += len(matched)
            else:
                next_pos = pos + 1
                while (
                    next_pos < n
                    and not any(text.startswith(sp, next_pos) for sp in specials)
                    and text[next_pos] != " "
                ):
                    next_pos += 1
                if next_pos < n and text[next_pos] == " ":
                    next_pos += 1
                ids.append(self._id(text[pos:next_pos]))
                pos = next_pos
        return ids

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str | list[int]:
        from jinja2 import Environment

        env = Environment()
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        tmpl = env.from_string(self.chat_template)
        rendered = tmpl.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        return self.encode(rendered) if tokenize else rendered


class _StubSGLangBackend:
    """Expands each `<|image_pad|>` after `mm_token_expansion_start_len` into 4 tokens and returns scripted tool calls."""

    def __init__(self, tok: _FakeQwenTokenizer, replies: list[dict[str, Any]]) -> None:
        self.tok = tok
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []
        self._pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
        self._im_end_id = tok.convert_tokens_to_ids("<|im_end|>")

    async def do_proxy(self, request: Any, path: str, *, body: bytes, headers: dict[str, str] | None = None) -> dict:
        payload = json.loads(body)
        self.bodies.append(payload)
        sent_ids = list(payload["input_ids"])
        expanded_ids: list[int] = []
        start_len = payload.get("mm_token_expansion_start_len")
        if start_len is not None:
            expanded_ids.extend(sent_ids[:start_len])
            for tid in sent_ids[start_len:]:
                if tid == self._pad_id:
                    expanded_ids.extend([self._pad_id] * 4)
                else:
                    expanded_ids.append(tid)
        else:
            expanded_ids = sent_ids

        reply = self.replies.pop(0)
        text_parts = []
        if reply.get("content"):
            text_parts.append(reply["content"])
        for tc in reply.get("tool_calls") or []:
            fn = tc["function"]
            args = json.loads(fn["arguments"])
            params = "".join(
                f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
                for k, v in args.items()
            )
            text_parts.append(f"<tool_call>\n<function={fn['name']}>\n{params}</function>\n</tool_call>")
        out_text = "\n\n".join(text_parts) + "<|im_end|>"
        out_ids = self.tok.encode(out_text)
        logprobs = [[-0.1, tid, None] for tid in out_ids]
        message: dict[str, Any] = {"role": "assistant", "content": reply.get("content", "")}
        if reply.get("tool_calls"):
            message["tool_calls"] = reply["tool_calls"]
        choice: dict[str, Any] = {
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if reply.get("tool_calls") else "stop",
            "meta_info": {
                "output_token_logprobs": logprobs,
                "prompt_tokens": len(expanded_ids),
                "completion_tokens": len(out_ids),
            },
        }
        if payload.get("return_prompt_token_ids"):
            choice["prompt_token_ids"] = expanded_ids
        response = {
            "id": f"chatcmpl-{len(self.bodies)}",
            "object": "chat.completion",
            "choices": [choice],
            "usage": {"prompt_tokens": len(expanded_ids), "completion_tokens": len(out_ids)},
        }
        return {
            "status_code": 200,
            "response_body": json.dumps(response),
            "headers": {"content-type": "application/json"},
        }


def _make_jpeg_bytes(color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_materials_tar(tmp_path: Path) -> Path:
    tar_path = tmp_path / "materials.tar"
    src = tmp_path / "1.mp4"
    src.write_bytes(b"mp4-placeholder")
    with tarfile.open(tar_path, "w") as tf:
        tf.add(src, arcname="1.mp4")
    return tar_path


def _install_session_client(core: SessionCoreV2, session_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Route httpx.AsyncClient.post straight into Miles's SessionCoreV2 without opening a TCP socket."""

    async def _fake_post(self, url: str, *, json: dict[str, Any], headers: dict[str, str] | None = None):
        body = __import__("orjson").dumps(json)
        resp = await core.chat_completions(session_id, method="POST", query="", headers=headers or {}, body=body)
        return httpx.Response(
            status_code=resp.status_code, content=resp.body, headers={"content-type": "application/json"}
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)


def test_multimodal_tool_turn_replays_cleanly_through_session_server_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("harbor")
    from agent import AgenticVBenchAgent
    from harbor.models.agent.context import AgentContext

    tok = _FakeQwenTokenizer()
    media_dir = tmp_path / "shared_media"
    jpeg_bytes = _make_jpeg_bytes()
    replies = [
        {
            "content": "Let me inspect clip 1 first.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "inspect_video",
                        "arguments": json.dumps({"paths": ["/workspace/materials/1.mp4"]}),
                    },
                }
            ],
        },
        {
            "content": "Now render output.",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "run_bash", "arguments": json.dumps({"command": "echo render"})},
                }
            ],
        },
        {
            "content": "Done.",
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "finish", "arguments": json.dumps({"summary": "Rendered output."})},
                }
            ],
        },
    ]
    backend = _StubSGLangBackend(tok, replies)
    tito = get_tito_tokenizer(tok, "qwen38small", chat_template_kwargs={"enable_thinking": False})
    config = make_session_server_config(
        tito_model="qwen38small",
        apply_chat_template_kwargs={"enable_thinking": False},
        use_session_server="v2",
        session_sample_picker_path="miles.rollout.session.v2.picker_hub.drop_rolled_back_leaves",
        session_sample_postprocessor_path="miles.rollout.session.v2.postprocessor_hub.default_postprocess",
        multimodal_token_space_processing=True,
        shared_media_dir=str(media_dir),
        inline_media=False,
    )
    registry = SessionRegistryV2(tokenizer=tok, tito_tokenizer=tito)
    core = SessionCoreV2(backend=backend, registry=registry, config=config)

    async def _run():
        create_resp = await core.create_session()
        session_id = json.loads(create_resp.body)["session_id"]
        _install_session_client(core, session_id, monkeypatch)

        agent = AgenticVBenchAgent(
            logs_dir=tmp_path / "agent_logs",
            model_name="openai/model",
            api_base=f"http://session.invalid/sessions/{session_id}/v1",
            task_id="agentic-vbench-assembly-task1",
            materials_tar_path=str(_make_materials_tar(tmp_path)),
            max_turns=10,
            max_images=4,
            vision_enabled=True,
            image_role="tool",
        )
        env = _FakeEnvironment(jpeg_bytes)
        ctx = AgentContext()
        await agent.setup(env)
        await agent.run("Assemble the storyboard.", env, ctx)

        session_resp = await core.get_session(session_id)
        session_payload = json.loads(session_resp.body)
        collect_resp = await core.collect_samples(session_id, max_seq_len=32768, agent_metadata={"reward": 0.75})
        return ctx, session_payload, collect_resp

    ctx, session_payload, collect_resp = asyncio.run(_run())
    assert collect_resp.status_code == 200, collect_resp.body.decode("utf-8", errors="replace")
    assert ctx.metadata["images_sent"] == 1
    assert ctx.metadata["stop_reason"] == "finish_tool"
    tree = session_payload["metadata"]["tree"]
    roots = [n for n in tree["nodes"] if n["parent"] is None]
    assert len(roots) == 1
    assert len(tree["nodes"]) == 3

    decoded = decode_samples_and_merge_input_sample(
        collect_resp.body,
        Sample(index=0, prompt="Assemble"),
        fields=COMPUTED_FIELDS_V2,
    )
    samples = decoded.samples
    assert len(samples) == 1
    sample = samples[0]
    assert sample.multimodal_inputs is not None
    image_paths = sample.multimodal_inputs["images"]
    assert len(image_paths) == 1
    assert Path(image_paths[0]).read_bytes() == jpeg_bytes
    assert len(backend.bodies) == 3
    assert "mm_token_expansion_start_len" in backend.bodies[1]
    assert (
        session_payload["metadata"].get("tito_session_mismatch") is None
        or session_payload["metadata"]["tito_session_mismatch"] == []
    )


def test_vision_disabled_and_image_cap_omit_images_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("harbor")
    from agent import AgenticVBenchAgent
    from harbor.models.agent.context import AgentContext

    jpeg_bytes = _make_jpeg_bytes()
    seen_bodies: list[dict[str, Any]] = []
    replies = [
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "inspect_video",
                                    "arguments": '{"paths": ["/workspace/materials/1.mp4"]}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Done."},
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 10},
        },
    ]

    async def _fake_post(self, url: str, *, json: dict[str, Any], headers: dict[str, str] | None = None):
        seen_bodies.append(__import__("copy").deepcopy(json))
        return httpx.Response(status_code=200, json=replies[len(seen_bodies) - 1])

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    agent = AgenticVBenchAgent(
        logs_dir=tmp_path / "logs",
        model_name="openai/model",
        api_base="http://session.invalid/v1",
        task_id="t1",
        materials_tar_path=str(_make_materials_tar(tmp_path)),
        max_turns=5,
        max_images=4,
        vision_enabled=False,
    )
    env = _FakeEnvironment(jpeg_bytes)
    ctx = AgentContext()
    asyncio.run(agent.run("Test", env, ctx))

    assert ctx.metadata["images_sent"] == 0
    assert ctx.metadata["vision_enabled"] is False
    tool_msg = seen_bodies[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert isinstance(tool_msg["content"], str)
    assert "vision disabled" in tool_msg["content"]


def test_image_cap_and_context_limit_handle_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("harbor")
    from agent import AgenticVBenchAgent
    from harbor.models.agent.context import AgentContext

    jpeg_bytes = _make_jpeg_bytes()
    calls = 0
    seen_bodies: list[dict[str, Any]] = []

    async def _fake_post(self, url: str, *, json: dict[str, Any], headers: dict[str, str] | None = None):
        nonlocal calls
        calls += 1
        seen_bodies.append(__import__("copy").deepcopy(json))
        if calls <= 2:
            return httpx.Response(
                status_code=200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"c{calls}",
                                        "type": "function",
                                        "function": {
                                            "name": "inspect_video",
                                            "arguments": '{"paths": ["/workspace/materials/1.mp4"]}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 100 * calls, "completion_tokens": 10},
                },
            )
        return httpx.Response(status_code=400, text="maximum context length exceeded")

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    agent = AgenticVBenchAgent(
        logs_dir=tmp_path / "logs",
        model_name="openai/model",
        api_base="http://session.invalid/v1",
        task_id="t1",
        materials_tar_path=str(_make_materials_tar(tmp_path)),
        max_turns=10,
        max_images=1,
        vision_enabled=True,
    )
    env = _FakeEnvironment(jpeg_bytes)
    ctx = AgentContext()
    asyncio.run(agent.run("Test", env, ctx))

    assert ctx.metadata["images_sent"] == 1
    assert ctx.metadata["stop_reason"] == "context_limit"
    # Second inspect_video response omits image cleanly when max_images=1 is reached.
    assert "image budget exhausted" in seen_bodies[2]["messages"][-1]["content"]


def test_model_service_error_and_finally_diagnostics_and_distinct_tool_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("harbor")
    from agent import AgenticVBenchAgent, ModelServiceError
    from harbor.models.agent.context import AgentContext

    jpeg_bytes = _make_jpeg_bytes()
    calls = 0
    seen_bodies: list[dict[str, Any]] = []

    async def _fake_post(self, url: str, *, json: dict[str, Any], headers: dict[str, str] | None = None):
        nonlocal calls
        calls += 1
        seen_bodies.append(__import__("copy").deepcopy(json))
        if calls == 1:
            return httpx.Response(
                status_code=200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "type": "function",
                                        "function": {"name": "run_bash", "arguments": '{"command": "echo a", "timeout_sec": null}'},
                                    },
                                    {
                                        "type": "function",
                                        "function": {"name": "run_bash", "arguments": '{"command": "echo b"}'},
                                    },
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                },
            )
        return httpx.Response(status_code=502, text="bad gateway")

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    logs_dir = tmp_path / "logs"
    agent = AgenticVBenchAgent(
        logs_dir=logs_dir,
        model_name="openai/model",
        api_base="http://session.invalid/v1",
        task_id="t1",
        materials_tar_path=str(_make_materials_tar(tmp_path)),
        max_turns=5,
        max_images=4,
    )
    env = _FakeEnvironment(jpeg_bytes)
    ctx = AgentContext()
    with pytest.raises(ModelServiceError, match="HTTP 502"):
        asyncio.run(agent.run("Test", env, ctx))

    assert (logs_dir / "diagnostics.json").is_file()
    assert (logs_dir / "transcript.json").is_file()
    diag = json.loads((logs_dir / "diagnostics.json").read_text())
    assert diag["stop_reason"] == "model_http_502"
    tool_msgs = [m for m in seen_bodies[1]["messages"] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_1_0", "call_1_1"]

    async def _connect_err(self, url: str, *, json: dict[str, Any], headers: dict[str, str] | None = None):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx.AsyncClient, "post", _connect_err)
    with pytest.raises(ModelServiceError, match="ConnectError"):
        asyncio.run(agent.run("Test", env, AgentContext()))
