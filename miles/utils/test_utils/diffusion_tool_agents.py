"""Agent functions that use the diffusion tools, module-level so that an agent process imports them as a real agent."""

import imageio_ffmpeg

from miles.rollout.agentic.diffusion_tools import DiffusionTools, ImageToolConfig, VideoToolConfig
from miles.rollout.generate_utils.model_routers import agent_model_router_url

PAINTER_IMAGE = ImageToolConfig(model="painter", width=64, height=32, max_concurrent_jobs=1, max_retries=0)


def h3_fields(seconds: int, reference_images: tuple[str, ...]) -> dict:
    """MiniMax-H3's fields for one call: it reads the length only from ``target``, and ref2va needs a reference."""
    return {
        "task": "ref2va" if reference_images else "t2va",
        "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": float(seconds)},
    }


async def answer_tool_call(
    *,
    seed: int,
    tool_call: dict,
    image: ImageToolConfig | None = None,
    video: VideoToolConfig | None = None,
    media_dir: str | None = None,
    **kwargs,
) -> dict:
    tools = DiffusionTools(seed=seed, image=image, video=video, media_dir=media_dir)
    return await tools.call(tool_call)


async def answer_and_decode_clip(*, tool_call: dict, video: VideoToolConfig, media_dir: str, **kwargs) -> dict:
    """Answers a ``generate_video`` call and decodes the clip its reply names, in this agent's own process."""
    reply = await DiffusionTools(seed=0, video=video, media_dir=media_dir).call(tool_call)
    path = reply["content"][0]["video_url"]["url"]
    frames = imageio_ffmpeg.read_frames(path)
    meta = next(frames)
    return {"reply": reply, "size": list(meta["size"]), "frames": sum(1 for _ in frames)}


async def find_router(*, model: str, **kwargs) -> str:
    return agent_model_router_url(model)


async def paint_one_image(**kwargs) -> None:
    """An agentic_tool_call agent that asks the run's ``painter`` model for one image."""
    tools = DiffusionTools(seed=0, image=PAINTER_IMAGE)
    await tools.call({"id": "call-0", "function": {"name": "generate_image", "arguments": '{"prompt": "a red cube"}'}})
