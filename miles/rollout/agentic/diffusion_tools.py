"""Image and video generation as tools an agent function offers its policy.

The policy calls ``generate_image`` or ``generate_video``. The reply is a tool message whose media part holds the path
of a file in the shared media directory, which every engine and trainer rank mounts, and whose text gives that path so
a later call can name the image as a reference. A call the policy can fix (a bad argument, a request the engine
refuses) comes back as a tool error it reads and is listed in ``DiffusionTools.errors``; an engine that stays
unavailable ends the episode with ``InfraAbort("DiffusionUnavailable")``, so its group is dropped.

Each frozen model is found by name through the router URLs the rollout executor exports, so this works in an agent
function's own process, which has no ``args``. Jobs per model are limited across all of a rollout's agent processes.
"""

import json
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from miles.rollout.agentic.errors import InfraAbort
from miles.rollout.agentic.rollout_limits import rollout_semaphore
from miles.rollout.generate_utils.image_generation import (
    ImageGenerationClient,
    ImageGenerationRefused,
    ImageGenerationUnavailable,
    ImageRequest,
)
from miles.rollout.generate_utils.model_routers import agent_model_router_url
from miles.rollout.generate_utils.video_generation import (
    VideoGenerationClient,
    VideoGenerationRefused,
    VideoGenerationUnavailable,
    VideoRequest,
)
from miles.utils.media_refs import agent_shared_media_dir, materialize_media_ref
from miles.utils.retry_utils import NonRetryableError

logger = logging.getLogger(__name__)

IMAGE_TOOL = "generate_image"
VIDEO_TOOL = "generate_video"


@dataclass(frozen=True)
class ImageToolConfig:
    """What the run fixes for every image; the policy chooses only the prompt and the negative prompt."""

    model: str
    width: int
    height: int
    max_concurrent_jobs: int
    timeout_secs: float = 300.0
    max_retries: int = 2
    num_inference_steps: int | None = None
    guidance_scale: float | None = None


@dataclass(frozen=True)
class VideoToolConfig:
    """What the run fixes for every clip; the policy chooses the prompt, the length and the reference images.

    ``request_fields(seconds, reference_images)`` returns the model's own request fields for one call, such as H3's
    ``task`` and ``target``, from the length and reference paths already checked against this config. Make it a
    module-level function, so the config can be handed to an agent process.
    """

    model: str
    max_seconds: int
    max_concurrent_jobs: int
    min_seconds: int = 1
    min_references: int = 0
    max_references: int | None = None
    deadline_secs: float = 1800.0
    max_retries: int = 2
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    request_fields: Callable[[int, tuple[str, ...]], Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.min_seconds <= self.max_seconds:
            raise ValueError(f"need 1 <= min_seconds <= max_seconds, got {self.min_seconds} and {self.max_seconds}")
        if self.min_references < 0 or (self.max_references is not None and self.max_references < self.min_references):
            raise ValueError(
                f"need 0 <= min_references <= max_references, got {self.min_references} and {self.max_references}"
            )


@dataclass(frozen=True)
class GeneratedMedia:
    kind: str  # "image" or "video"
    path: str
    seed: int
    tool_call_id: str


@dataclass(frozen=True)
class ToolError:
    """A call answered with an error: ``refused`` by the engine (a 4xx, which a run-fixed setting can cause as well as
    the policy), or ``arguments`` the policy sent that the tool rejected before any request."""

    tool: str | None
    cause: str  # "refused" or "arguments"
    message: str
    tool_call_id: str


class _ToolCallError(Exception):
    """A call the policy can correct; its message is the tool's reply."""


class _EngineRefused(_ToolCallError):
    pass


class DiffusionTools:
    """The tools of one episode: ``specs`` go in the policy's chat request, ``call`` answers each tool call.

    The n-th request sent to an engine, counting from 0, uses seed ``(seed + n) % 2**32``; the policy never picks one,
    and a retry resends the same seed.
    """

    def __init__(
        self,
        *,
        seed: int,
        image: ImageToolConfig | None = None,
        video: VideoToolConfig | None = None,
        media_dir: str | None = None,
    ) -> None:
        if image is None and video is None:
            raise ValueError("DiffusionTools needs an image or a video tool")
        media_dir = media_dir or agent_shared_media_dir()
        if media_dir is None or not os.path.isabs(media_dir):
            raise ValueError(f"the media directory must be an absolute path every node mounts, got {media_dir!r}")
        self.media_dir = os.path.normpath(media_dir)
        self.media: list[GeneratedMedia] = []
        self.errors: list[ToolError] = []
        self._seed = seed
        self._requests_sent = 0
        self._image = image
        self._video = video
        self.specs: list[dict] = []
        if image is not None:
            self._image_client = ImageGenerationClient(
                agent_model_router_url(image.model), timeout_secs=image.timeout_secs, max_retries=image.max_retries
            )
            self.specs.append(_image_spec())
        if video is not None:
            self._video_client = VideoGenerationClient(
                agent_model_router_url(video.model),
                clip_dir=self.media_dir,
                deadline_secs=video.deadline_secs,
                max_retries=video.max_retries,
            )
            self.specs.append(_video_spec(video))

    async def call(self, tool_call: Any) -> dict:
        """The tool message answering ``tool_call``, an OpenAI tool call or its dict.

        Raises:
            InfraAbort: The engine stayed unavailable or answered with something that is not media.
        """
        tool_call_id, name, raw_arguments = _parse_call(tool_call)
        try:
            arguments = _arguments(raw_arguments)
            if name == IMAGE_TOOL and self._image is not None:
                kind, (path, seed) = "image", await self._generate_image(arguments)
            elif name == VIDEO_TOOL and self._video is not None:
                kind, (path, seed) = "video", await self._generate_video(arguments)
            else:
                tools = [spec["function"]["name"] for spec in self.specs]
                raise _ToolCallError(f"unknown tool {name!r}; the tools are {tools}")
        except _ToolCallError as e:
            cause = "refused" if isinstance(e, _EngineRefused) else "arguments"
            if cause == "refused":
                logger.warning(f"{name} call {tool_call_id}: {e}")
            self.errors.append(ToolError(tool=name, cause=cause, message=str(e), tool_call_id=tool_call_id))
            return {"role": "tool", "tool_call_id": tool_call_id, "content": f"Error: {e}"}
        self.media.append(GeneratedMedia(kind=kind, path=path, seed=seed, tool_call_id=tool_call_id))
        media_part = {"type": f"{kind}_url", f"{kind}_url": {"url": path}}
        text_part = {"type": "text", "text": f"{kind} saved at {path}"}
        return {"role": "tool", "tool_call_id": tool_call_id, "content": [media_part, text_part]}

    async def _generate_image(self, arguments: dict) -> tuple[str, int]:
        _check_keys(arguments, required={"prompt"}, optional={"negative_prompt"})
        config = self._image
        request = ImageRequest(
            prompt=_text(arguments, "prompt"),
            negative_prompt=_text(arguments, "negative_prompt") if "negative_prompt" in arguments else None,
            seed=self._next_seed(),
            width=config.width,
            height=config.height,
            num_inference_steps=config.num_inference_steps,
            guidance_scale=config.guidance_scale,
        )
        async with rollout_semaphore(f"diffusion-tool-{config.model}", config.max_concurrent_jobs):
            png = await _generate(self._image_client.generate_image(request), refused=ImageGenerationRefused)
        return materialize_media_ref(png, self.media_dir), request.seed

    async def _generate_video(self, arguments: dict) -> tuple[str, int]:
        _check_keys(arguments, required={"prompt"}, optional={"seconds", "reference_images"})
        config = self._video
        seconds = arguments.get("seconds", config.max_seconds)
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int)
            or not config.min_seconds <= seconds <= config.max_seconds
        ):
            raise _ToolCallError(
                f"seconds must be a whole number from {config.min_seconds} to {config.max_seconds}, got {seconds!r}"
            )
        prompt = _text(arguments, "prompt")
        reference_images = self._reference_images(arguments.get("reference_images", []))
        request = VideoRequest(
            prompt=prompt,
            reference_images=reference_images,
            seed=self._next_seed(),
            seconds=seconds,
            num_inference_steps=config.num_inference_steps,
            guidance_scale=config.guidance_scale,
            fields=config.request_fields(seconds, reference_images) if config.request_fields else {},
        )
        async with rollout_semaphore(f"diffusion-tool-{config.model}", config.max_concurrent_jobs):
            path = await _generate(self._video_client.generate_video(request), refused=VideoGenerationRefused)
        return path, request.seed

    def _reference_images(self, paths: Any) -> tuple[str, ...]:
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise _ToolCallError(f"reference_images must be a list of paths, got {paths!r}")
        if (most := self._video.max_references) is not None and len(paths) > most:
            raise _ToolCallError(f"at most {most} reference image(s), got {len(paths)}")
        if len(paths) < (least := self._video.min_references):
            raise _ToolCallError(f"at least {least} reference image(s), got {len(paths)}")
        for path in paths:
            # Engines read what a reference names, so it must be a file in the shared media directory.
            if not (os.path.isabs(path) and _is_within(path, self.media_dir) and os.path.isfile(path)):
                raise _ToolCallError(f"reference image {path!r} is not a file in {self.media_dir}")
        return tuple(paths)

    def _next_seed(self) -> int:
        seed = (self._seed + self._requests_sent) % 2**32
        self._requests_sent += 1
        return seed


async def _generate(generation, *, refused: type[NonRetryableError]):
    try:
        return await generation
    except refused as e:
        raise _EngineRefused(f"the engine refused the request: {e}") from e
    except (ImageGenerationUnavailable, VideoGenerationUnavailable, NonRetryableError) as e:
        raise InfraAbort("DiffusionUnavailable", f"diffusion tool failed: {e}") from e


def _is_within(path: str, directory: str) -> bool:
    return os.path.commonpath([os.path.normpath(path), directory]) == directory


def _parse_call(tool_call: Any) -> tuple[str, str, Any]:
    if isinstance(tool_call, Mapping):
        function = tool_call.get("function") or {}
        return tool_call.get("id"), function.get("name"), function.get("arguments")
    return tool_call.id, tool_call.function.name, tool_call.function.arguments


def _arguments(raw: Any) -> dict:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as e:
            raise _ToolCallError(f"the arguments are not JSON: {e}") from e
    if not isinstance(raw, dict):
        raise _ToolCallError(f"the arguments must be a JSON object, got {raw!r}")
    return raw


def _check_keys(arguments: dict, *, required: set[str], optional: set[str]) -> None:
    if missing := sorted(required - arguments.keys()):
        raise _ToolCallError(f"missing argument(s) {missing}")
    if unexpected := sorted(arguments.keys() - required - optional):
        raise _ToolCallError(f"unexpected argument(s) {unexpected}")


def _text(arguments: dict, name: str) -> str:
    value = arguments[name]
    if not isinstance(value, str) or not value.strip():
        raise _ToolCallError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _image_spec() -> dict:
    return _function_spec(
        IMAGE_TOOL,
        "Generate one image from a text prompt. The reply shows the image and gives its path.",
        {
            "prompt": {"type": "string", "description": "What the image shows."},
            "negative_prompt": {"type": "string", "description": "What the image must not show."},
        },
        required=["prompt"],
    )


def _video_spec(config: VideoToolConfig) -> dict:
    return _function_spec(
        VIDEO_TOOL,
        "Generate one video clip from a text prompt. The reply shows the clip and gives its path.",
        {
            "prompt": {"type": "string", "description": "What happens in the clip."},
            "seconds": {
                "type": "integer",
                "minimum": config.min_seconds,
                "maximum": config.max_seconds,
                "description": f"The clip's length in whole seconds, {config.max_seconds} if left out.",
            },
            "reference_images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Paths of images from earlier replies that the clip should show.",
                **({"minItems": config.min_references} if config.min_references else {}),
                **({} if config.max_references is None else {"maxItems": config.max_references}),
            },
        },
        required=["prompt", "reference_images"] if config.min_references else ["prompt"],
    )


def _function_spec(name: str, description: str, properties: dict, *, required: list[str]) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}
