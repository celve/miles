import asyncio
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image
from pydantic import TypeAdapter
from sglang.srt.entrypoints.openai.protocol import Tool
from tests.ci.ci_register import register_cpu_ci
from tests.fast.rollout.generate_utils import test_video_generation

from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.agentic.diffusion_tools import (
    DiffusionTools,
    GeneratedMedia,
    ImageToolConfig,
    ToolError,
    VideoToolConfig,
)
from miles.rollout.agentic.errors import InfraAbort
from miles.rollout.generate_utils.model_routers import MODEL_ROUTERS_ENV_VAR, export_model_routers
from miles.utils.media_refs import collect_media_refs
from miles.utils.retry_utils import NonRetryableError
from miles.utils.test_utils import diffusion_tool_agents as agents
from miles.utils.test_utils.mock_image_engine import MockImageEngine, ScriptedReply, png_bytes
from miles.utils.test_utils.mock_video_engine import CLIP_BYTES

register_cpu_ci(est_time=70, suite="stage-b-cpu", labels=["rollout"])

# the video engines behind a real Miles router
video_env = test_video_generation.make_env

_IMAGE = ImageToolConfig(model="painter", width=64, height=32, max_concurrent_jobs=2, max_retries=0)
_VIDEO = VideoToolConfig(
    model="director",
    min_seconds=2,
    max_seconds=5,
    max_references=1,
    max_concurrent_jobs=2,
    deadline_secs=30.0,
    max_retries=0,
)
_H3 = VideoToolConfig(
    model="h3",
    min_seconds=4,
    max_seconds=8,
    min_references=1,
    max_concurrent_jobs=1,
    max_retries=0,
    request_fields=agents.h3_fields,
)


def _call(name: str, arguments, call_id: str = "call-1") -> dict:
    arguments = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.fixture
def image_engine():
    engines: list[MockImageEngine] = []

    def make(*replies: ScriptedReply) -> MockImageEngine:
        engines.append(MockImageEngine(list(replies)))
        return engines[-1]

    yield make
    for engine in engines:
        engine.close()


@pytest.fixture
def routers(monkeypatch):
    def set_routers(**urls: str) -> None:
        monkeypatch.setenv(MODEL_ROUTERS_ENV_VAR, json.dumps(urls))

    set_routers()
    return set_routers


async def test_the_specs_are_sglang_tools_for_the_configured_tools(tmp_path, routers):
    routers(painter="http://127.0.0.1:1", director="http://127.0.0.1:2", h3="http://127.0.0.1:3")

    both = DiffusionTools(seed=0, image=_IMAGE, video=_VIDEO, media_dir=str(tmp_path)).specs
    video_only = DiffusionTools(seed=0, video=_VIDEO, media_dir=str(tmp_path)).specs

    assert [tool.function.name for tool in TypeAdapter(list[Tool]).validate_python(both)] == [
        "generate_image",
        "generate_video",
    ]
    assert [spec["function"]["name"] for spec in video_only] == ["generate_video"]
    video = both[1]["function"]["parameters"]
    assert (video["properties"]["seconds"]["minimum"], video["properties"]["seconds"]["maximum"]) == (2, 5)
    assert video["properties"]["reference_images"]["maxItems"] == 1 and video["required"] == ["prompt"]
    h3 = DiffusionTools(seed=0, video=_H3, media_dir=str(tmp_path)).specs[0]["function"]["parameters"]
    assert h3["properties"]["reference_images"]["minItems"] == 1
    assert h3["required"] == ["prompt", "reference_images"]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"min_seconds": 6}, "min_seconds <= max_seconds"),
        ({"min_references": -1}, "min_references <= max_references"),
        ({"min_references": 2, "max_references": 1}, "min_references <= max_references"),
    ],
)
def test_a_video_config_with_impossible_limits_is_refused(kwargs, error):
    with pytest.raises(ValueError, match=error):
        VideoToolConfig(model="director", max_seconds=5, max_concurrent_jobs=1, **kwargs)


async def test_an_image_call_writes_the_png_and_replies_with_its_path(tmp_path, image_engine, routers):
    engine = image_engine()
    routers(painter=engine.url)
    tools = DiffusionTools(seed=5, image=_IMAGE, media_dir=str(tmp_path))

    reply = await tools.call(_call("generate_image", {"prompt": "a red cube"}))

    media, text = reply["content"]
    path = media["image_url"]["url"]
    assert reply["role"] == "tool" and reply["tool_call_id"] == "call-1"
    assert media == {"type": "image_url", "image_url": {"url": path}}
    assert text == {"type": "text", "text": f"image saved at {path}"}
    assert os.path.commonpath([path, str(tmp_path)]) == str(tmp_path)
    assert Image.open(path).size == (64, 32)
    assert (engine.requests[0]["prompt"], engine.requests[0]["seed"]) == ("a red cube", 5)
    assert tools.media == [GeneratedMedia(kind="image", path=path, seed=5, tool_call_id="call-1")]


async def test_a_video_call_replies_with_the_clip_the_engine_wrote(tmp_path, video_env, routers):
    env = video_env()
    routers(director=env.server.url)
    reference = tmp_path / "cat.png"
    reference.write_bytes(png_bytes(4, 4))
    tools = DiffusionTools(seed=9, video=_VIDEO, media_dir=str(tmp_path))

    arguments = {"prompt": "<Picture 1> walks", "seconds": 2, "reference_images": [str(reference)]}
    reply = await tools.call(_call("generate_video", arguments))

    media, text = reply["content"]
    path = media["video_url"]["url"]
    assert media == {"type": "video_url", "video_url": {"url": path}}
    assert text == {"type": "text", "text": f"video saved at {path}"}
    assert os.path.dirname(path) == str(tmp_path)
    with open(path, "rb") as clip:
        assert clip.read() == CLIP_BYTES
    submission = env.engines[0].submissions[0]
    assert (submission["seed"], submission["seconds"], submission["output_path"]) == (9, 2, str(tmp_path))
    assert submission["conditions"] == [{"type": "image", "role": "reference", "uri": f"file://{reference}"}]


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("generate_audio", {"prompt": "a song"}, "unknown tool 'generate_audio'"),
        ("generate_image", "{not json", "not JSON"),
        ("generate_image", "[1]", "must be a JSON object"),
        ("generate_image", {}, "missing argument(s) ['prompt']"),
        ("generate_image", {"prompt": "a cube", "width": 9}, "unexpected argument(s) ['width']"),
        ("generate_image", {"prompt": " "}, "prompt must be a non-empty string"),
        ("generate_video", {"prompt": "a walk", "seconds": 6}, "seconds must be a whole number from 2 to 5"),
        ("generate_video", {"prompt": "a walk", "seconds": 1}, "seconds must be a whole number from 2 to 5"),
        ("generate_video", {"prompt": "a walk", "seconds": True}, "seconds must be a whole number"),
        ("generate_video", {"prompt": "a walk", "reference_images": "cat.png"}, "must be a list of paths"),
        ("generate_video", {"prompt": "a walk", "reference_images": ["/etc/hosts"]}, "is not a file in"),
        ("generate_video", {"prompt": "a walk", "reference_images": ["{tmp}/gone.png"]}, "is not a file in"),
        ("generate_video", {"prompt": "a walk", "reference_images": ["{tmp}/a", "{tmp}/b"]}, "at most 1 reference"),
    ],
)
async def test_a_call_the_policy_can_fix_comes_back_as_a_tool_error(
    tmp_path, image_engine, video_env, routers, name, arguments, error
):
    engine, env = image_engine(), video_env()
    routers(painter=engine.url, director=env.server.url)
    if (
        isinstance(arguments, dict)
        and "reference_images" in arguments
        and isinstance(arguments["reference_images"], list)
    ):
        arguments = {**arguments, "reference_images": [p.format(tmp=tmp_path) for p in arguments["reference_images"]]}
    tools = DiffusionTools(seed=0, image=_IMAGE, video=_VIDEO, media_dir=str(tmp_path))

    reply = await tools.call(_call(name, arguments))

    assert reply["role"] == "tool" and reply["content"].startswith("Error: ")
    assert error in reply["content"]
    assert engine.requests == [] and env.engines[0].submissions == []
    assert tools.media == []
    assert [(e.cause, e.tool_call_id) for e in tools.errors] == [("arguments", "call-1")]


async def test_an_image_the_engine_refuses_comes_back_as_a_tool_error(tmp_path, image_engine, routers, caplog):
    engine = image_engine(ScriptedReply(status=400))
    routers(painter=engine.url)
    tools = DiffusionTools(seed=0, image=_IMAGE, media_dir=str(tmp_path))

    reply = await tools.call(_call("generate_image", {"prompt": "x"}))

    assert reply["content"].startswith("Error: the engine refused the request") and "400" in reply["content"]
    assert tools.errors == [ToolError("generate_image", "refused", reply["content"][len("Error: ") :], "call-1")]
    assert "generate_image call call-1: the engine refused the request" in caplog.text


async def test_a_clip_the_engine_refuses_comes_back_as_a_tool_error(tmp_path, video_env, routers, caplog):
    env = video_env(refuse_status=422)
    routers(director=env.server.url)
    tools = DiffusionTools(seed=0, video=_VIDEO, media_dir=str(tmp_path))

    reply = await tools.call(_call("generate_video", {"prompt": "x"}))

    assert reply["content"].startswith("Error: the engine refused the request") and "422" in reply["content"]
    assert tools.errors == [ToolError("generate_video", "refused", reply["content"][len("Error: ") :], "call-1")]
    assert "generate_video call call-1: the engine refused the request" in caplog.text


@pytest.mark.parametrize(
    "reply",
    [ScriptedReply(status=503), ScriptedReply(body=b'{"data": []}')],
    ids=["unavailable", "not-an-image"],
)
async def test_an_image_engine_that_gives_no_image_aborts_the_episode(tmp_path, image_engine, routers, reply):
    engine = image_engine(reply)
    routers(painter=engine.url)
    tools = DiffusionTools(seed=0, image=_IMAGE, media_dir=str(tmp_path))

    with pytest.raises(InfraAbort, match="diffusion tool failed"):
        await tools.call(_call("generate_image", {"prompt": "x"}))


async def test_a_video_engine_whose_jobs_fail_aborts_the_episode(tmp_path, video_env, routers):
    env = video_env(fail_jobs=True)
    routers(director=env.server.url)
    tools = DiffusionTools(seed=0, video=_VIDEO, media_dir=str(tmp_path))

    with pytest.raises(InfraAbort, match="diffusion tool failed"):
        await tools.call(_call("generate_video", {"prompt": "x"}))


def test_an_agent_process_finds_a_router_by_name_once_the_routers_are_exported(routers):
    with pytest.raises(NonRetryableError, match="no router for model 'painter'"):
        asyncio.run(call_agent_function(agents.find_router, mode="subproc", model="painter"))

    export_model_routers(SimpleNamespace(sglang_model_routers={"painter": ("::1", 30001), "policy": ("10.0.0.2", 1)}))

    assert (
        asyncio.run(call_agent_function(agents.find_router, mode="subproc", model="painter")) == "http://[::1]:30001"
    )


def test_jobs_are_limited_across_agent_processes(tmp_path, image_engine, routers):
    engine = image_engine(*[ScriptedReply(delay_secs=1.0)] * 6)
    routers(painter=engine.url)

    async def six_agents() -> list[dict]:
        calls = [
            call_agent_function(
                agents.answer_tool_call,
                mode="subproc",
                seed=seed,
                tool_call=_call("generate_image", {"prompt": f"cube {seed}"}),
                image=_IMAGE,
                media_dir=str(tmp_path),
            )
            for seed in range(6)
        ]
        return await asyncio.gather(*calls)

    replies = asyncio.run(six_agents())

    assert all(isinstance(reply["content"], list) for reply in replies)
    assert len(engine.requests) == 6
    assert engine.max_in_flight == _IMAGE.max_concurrent_jobs


async def test_the_replies_media_are_collected_as_the_same_paths(tmp_path, image_engine, video_env, routers):
    engine, env = image_engine(), video_env()
    routers(painter=engine.url, director=env.server.url)
    tools = DiffusionTools(seed=0, image=_IMAGE, video=_VIDEO, media_dir=str(tmp_path))

    image_reply = await tools.call(_call("generate_image", {"prompt": "a cat"}, call_id="call-1"))
    video_reply = await tools.call(_call("generate_video", {"prompt": "it walks"}, call_id="call-2"))

    assert collect_media_refs([image_reply, video_reply], media_dir=None) == {
        "images": [tools.media[0].path],
        "videos": [tools.media[1].path],
    }
    assert [media.seed for media in tools.media] == [0, 1]


def _mp4(path, *, width: int, height: int, frames: int) -> bytes:
    writer = imageio_ffmpeg.write_frames(str(path), (width, height), fps=8, macro_block_size=1)
    writer.send(None)
    for i in range(frames):
        writer.send(np.full((height, width, 3), 30 * i, dtype=np.uint8).tobytes())
    writer.close()
    return path.read_bytes()


_H3_VALIDATOR = """
import json, sys
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    request_validation, task_profiles,
)
for line in sys.stdin:
    try:
        canonical = request_validation.minimax_h3_validate_canonical_request(**json.loads(line))
        read = {"seconds": canonical["target"]["duration_seconds"], "task": task_profiles.partition_for_task(canonical["task"])}
    except Exception as error:
        read = {"error": f"{type(error).__name__}: {error}"}
    print(json.dumps(read), flush=True)
"""


@pytest.fixture(scope="module")
def h3_checkpoint():
    """What SGLang's MiniMax-H3 validator reads from a request: its length and task partition, or its error."""
    # A child, as an engine runs it: conftest's torchtitan shim replaces MixedPrecisionPolicy on torch < 2.15.
    child = subprocess.Popen(
        [sys.executable, "-c", _H3_VALIDATOR], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )

    def reads(request: dict) -> dict:
        child.stdin.write(json.dumps(request) + "\n")
        child.stdin.flush()
        line = child.stdout.readline()
        assert line, f"the H3 validator exited with {child.wait()}"
        return json.loads(line)

    yield reads
    child.stdin.close()
    child.wait(timeout=30)


def _reference(tmp_path) -> str:
    reference = tmp_path / "cat.png"
    reference.write_bytes(png_bytes(4, 4))
    return str(reference)


@pytest.mark.parametrize("seconds", [4, 6])
async def test_an_h3_call_sends_a_request_the_ref2va_checkpoint_accepts(
    tmp_path, video_env, routers, h3_checkpoint, seconds
):
    env = video_env()
    routers(h3=env.server.url)
    arguments = {"prompt": "<Picture 1> walks", "seconds": seconds, "reference_images": [_reference(tmp_path)]}

    reply = await DiffusionTools(seed=3, video=_H3, media_dir=str(tmp_path)).call(_call("generate_video", arguments))

    assert reply["content"][0]["type"] == "video_url"
    assert h3_checkpoint(env.engines[0].submissions[0]) == {"seconds": float(seconds), "task": "ref2va"}


async def test_an_h3_call_without_a_reference_comes_back_as_a_tool_error(tmp_path, video_env, routers):
    env = video_env()
    routers(h3=env.server.url)

    reply = await DiffusionTools(seed=0, video=_H3, media_dir=str(tmp_path)).call(
        _call("generate_video", {"prompt": "a walk", "seconds": 4})
    )

    assert "at least 1 reference image(s), got 0" in reply["content"]
    assert env.engines[0].submissions == []


async def test_an_h3_call_shorter_than_h3_allows_comes_back_as_a_tool_error(tmp_path, video_env, routers):
    env = video_env()
    routers(h3=env.server.url)

    reply = await DiffusionTools(seed=0, video=_H3, media_dir=str(tmp_path)).call(
        _call("generate_video", {"prompt": "a walk", "seconds": 2, "reference_images": [_reference(tmp_path)]})
    )

    assert "seconds must be a whole number from 4 to 8" in reply["content"]
    assert env.engines[0].submissions == []


def test_an_agent_process_decodes_the_clip_its_reply_names(tmp_path, video_env, routers, h3_checkpoint):
    env = video_env(clip_bytes=_mp4(tmp_path / "fixture.mp4", width=32, height=16, frames=6))
    routers(h3=env.server.url)

    result = asyncio.run(
        call_agent_function(
            agents.answer_and_decode_clip,
            mode="subproc",
            tool_call=_call(
                "generate_video",
                {"prompt": "<Picture 1> walks", "seconds": 4, "reference_images": [_reference(tmp_path)]},
            ),
            video=_H3,
            media_dir=str(tmp_path),
        )
    )

    assert (result["size"], result["frames"]) == ([32, 16], 6)
    assert result["reply"]["content"][0]["video_url"]["url"].startswith(str(tmp_path))
    assert h3_checkpoint(env.engines[0].submissions[0]) == {"seconds": 4.0, "task": "ref2va"}
