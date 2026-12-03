"""Agent functions that use the diffusion tools, module-level so that an agent process imports them as a real agent."""

from miles.rollout.agentic.diffusion_tools import DiffusionTools, ImageToolConfig, VideoToolConfig
from miles.rollout.generate_utils.model_routers import agent_model_router_url

PAINTER_IMAGE = ImageToolConfig(model="painter", width=64, height=32, max_concurrent_jobs=1, max_retries=0)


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


async def find_router(*, model: str, **kwargs) -> str:
    return agent_model_router_url(model)


async def paint_one_image(**kwargs) -> None:
    """An agentic_tool_call agent that asks the run's ``painter`` model for one image."""
    tools = DiffusionTools(seed=0, image=PAINTER_IMAGE)
    await tools.call({"id": "call-0", "function": {"name": "generate_image", "arguments": '{"prompt": "a red cube"}'}})
