"""REEL's host on the run's frozen generators: Z-Image for ``generate_image``, MiniMax-H3 for the shot's clip.

The host steps are REEL's own, called on a collector that holds only what they read: ``H3StoryCollector.
_generation_step`` (the compile, compiler feedback for what H3 cannot take, the reservation under REEL's seed rule, the
render and the candidate bundle) and ``StoryCollector._final_evidence_step`` (the selected clip's opening and tail
frames). What is written here is what differs from REEL's deployment:
- ``ZImageCreator``: REEL's image-creator port on Z-Image through ``ImageTool``.
- ``H3Compiler``: REEL's offline H3 check of the plan (``H3R2AVPromptAdapter.prepare``), then a request for the run's
  H3 in place of REEL's Gemini rewrite. An opening frame and an ending keyframe go to H3 as its native keyframes; a
  middle keyframe, which H3 cannot take, goes as a reference where the plan allows that fallback.
- ``H3Renderer``: the clip from the run's H3 engine through the diffusion tools' video client.
"""

import asyncio
import hashlib
import json
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from examples.reel.reel_bridge import sha256_text

from miles.rollout.agentic.diffusion_tools import ImageTool
from miles.rollout.generate_utils.video_generation import VideoGenerationClient, VideoRequest

from reel_h3_adapter import H3PEError, H3R2AVPromptAdapter  # isort: skip
from reel_h3_collector import H3StoryCollector  # isort: skip
from reel_h3_transport import file_sha256  # isort: skip
from storymem_adapter.models import sha256_json  # isort: skip
from storymem_policy.ports import VisualEvidenceCreationRequest, VisualEvidenceCreationResult  # isort: skip
from storymem_policy_collector import FFmpegFinalEvidence  # isort: skip

H3_MAX_REFERENCES = 12
COMPILER_VERSION = "miles.reel.h3-native-keyframes.v1"
VIDEO_RETRIES = 2


class HostInfrastructureError(RuntimeError):
    """A generator refused or failed in a way the policy did not cause."""


def image_seed(request_id: str) -> int:
    return int(hashlib.sha256(f"{request_id}:image".encode()).hexdigest()[:8], 16)


class ZImageCreator:
    """REEL's ``VisualEvidenceCreator`` port on Z-Image through ``ImageTool``.

    The runtime calls ``create`` from a worker thread, so the image request runs on the agent's event loop. Z-Image
    makes images from text, so a call's input images are not used; the private receipt lists them."""

    def __init__(self, model: Mapping[str, Any], *, media_dir: str, loop: asyncio.AbstractEventLoop) -> None:
        self._model, self._media_dir, self._loop = model, media_dir, loop
        self._tool: ImageTool | None = None
        self.created: list[dict] = []

    def start(self, seed: int) -> None:
        """The shot's image seed, known once REEL's runtime has named the shot."""
        self._tool = ImageTool(self._model, seed=seed, media_dir=self._media_dir)

    def create(self, request: VisualEvidenceCreationRequest) -> VisualEvidenceCreationResult:
        brief = str(request.creation_spec["visual_brief"])
        call = {
            "id": request.request_id,
            "function": {"name": ImageTool.name, "arguments": json.dumps({"prompt": brief})},
        }
        message = asyncio.run_coroutine_threadsafe(self._tool.call(call), self._loop).result()
        if isinstance(message["content"], str):
            raise HostInfrastructureError(f"image generation refused: {message['content'][:500]}")
        # ImageTool names its PNG by content hash alone; REEL's runtime reads the type from the extension.
        path = Path(request.output_dir) / f"{request.request_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(message["content"][0]["image_url"]["url"], path)
        receipt = {
            "backend": "z-image",
            "seed": self._tool.media[-1].seed,
            "visual_brief_sha256": sha256_text(brief),
            "input_paths_not_used": [str(p) for p in request.input_paths],
        }
        self.created.append({"request_id": request.request_id, "path": str(path), **receipt})
        return VisualEvidenceCreationResult(request_id=request.request_id, output_path=path, private_receipt=receipt)


def _placement(lineage: Mapping[str, Any]) -> tuple[str, str, str | None]:
    """Where one authorized image goes on H3's request, and the outcome the policy is told: ``(slot, outcome, effect)``.

    ``prepare`` named the image's REEL role: the opening frame, a keyframe (ending or middle) or a reference."""
    binding = lineage["binding"]
    requested = binding["intended_effect"]
    if lineage["role"] == "first_frame":
        return "first_frame", "applied_as_requested", requested
    if lineage["role"] == "keyframe" and binding["timeline_role"] == "ending":
        return "last_frame", "applied_as_requested", requested
    if lineage["role"] == "reference":
        return "reference", "applied_as_requested", requested
    if binding["fallback"] == "allow_as_reference":
        return "reference", "allowed_fallback", "visual_reference"
    if binding["fallback"] == "allow_drop":
        return "dropped", "not_applied", None
    # REEL's collector answers this code with compiler feedback, which the policy can revise its plan on.
    raise H3PEError("reference.effect", "H3 takes keyframes only at the opening and the end")


class H3Compiler:
    """The ``backend_adapter.compile`` REEL's H3 collector calls, for the run's H3 rather than REEL's PE and transport."""

    def __init__(self, *, artifact_root: Path, seconds: int) -> None:
        self._check = H3R2AVPromptAdapter(
            artifact_root=artifact_root, gemini_client=None, max_references=H3_MAX_REFERENCES
        )
        self._seconds = seconds

    def compile(self, *, state: Any, raw_prompt: str, seed: int) -> SimpleNamespace:
        prepared = self._check.prepare(state=state, raw_prompt=raw_prompt).document
        data = state.data
        plan = data["accepted_evidence_plan"]
        placed = [(row, *_placement(row)) for row in prepared["reference_lineage"]]
        frames = {
            slot: str(row["content_path"]) for row, slot, _, _ in placed if slot in ("first_frame", "last_frame")
        }
        references = [str(row["content_path"]) for row, slot, _, _ in placed if slot == "reference"]
        if not frames and not references:
            raise H3PEError("reference.capacity", "every image of the plan was dropped")
        if not references:
            # H3's ref2va renders from at least one reference, so a keyframe-only plan lends it its first frame.
            references = [next(iter(frames.values()))]
        request = {
            "prompt": plan["generation_prompt"],
            "seed": seed,
            "seconds": self._seconds,
            "first_frame": frames.get("first_frame"),
            "last_frame": frames.get("last_frame"),
            "reference_images": references,
        }
        outcomes = [
            {
                "binding_id": row["binding"]["binding_id"],
                "outcome": outcome,
                "applied_effect": effect,
                "reason_code": {
                    "applied_as_requested": "condition.applied",
                    "allowed_fallback": "condition.fallback",
                    "not_applied": "condition.unsupported",
                }[outcome],
            }
            for row, _, outcome, effect in placed
        ]
        conditions = [
            {
                "ordinal": ordinal,
                "binding_ids": [row["binding"]["binding_id"]],
                "modality": "image",
                "content_path": str(row["content_path"]),
                "applied_effect": effect,
            }
            for ordinal, (row, _, _, effect) in enumerate(
                ((row, slot, outcome, effect) for row, slot, outcome, effect in placed if outcome != "not_applied"),
                start=1,
            )
        ]
        base = {
            "schema_version": COMPILER_VERSION,
            "request_id": data["request_id"],
            "plan_sha256": plan["plan_sha256"],
            "prompt": plan["generation_prompt"],
        }
        wire = {"schema_version": COMPILER_VERSION, "request": request}
        receipt = {"schema_version": COMPILER_VERSION, "binding_outcomes": outcomes, "compiled_conditions": conditions}
        digests = {name: sha256_json(value) for name, value in (("base", base), ("wire", wire), ("receipt", receipt))}
        artifact = {name: f"miles_h3_{name}_" + digest.removeprefix("sha256:") for name, digest in digests.items()}
        reservation_input = {
            "request_id": data["request_id"],
            "raw_request_sha256": data["shot_requirement_sha256"],
            "plan_id": plan["plan_id"],
            "plan_sha256": plan["plan_sha256"],
            "base_prompt_artifact_id": artifact["base"],
            "base_prompt_artifact_sha256": digests["base"],
            "wire_prompt_artifact_id": artifact["wire"],
            "wire_prompt_artifact_sha256": digests["wire"],
            "compilation_receipt_id": artifact["receipt"],
            "compilation_receipt_sha256": digests["receipt"],
            "binding_outcomes": outcomes,
            "compiled_conditions": conditions,
            "generator_prompt_sha256": sha256_text(request["prompt"]),
            "generator_seed": seed,
        }
        document = {
            "h3_request": request,
            "lineage": {"prepared_references": prepared["reference_lineage"]},
            "base_prompt_artifact": base,
            "wire_prompt_artifact": wire,
            "compilation_receipt": receipt,
            "reservation_input": reservation_input,
        }
        return SimpleNamespace(request=request, document=document, reservation_input=reservation_input)


class H3Renderer:
    """The ``h3.generate`` REEL's H3 collector calls: one clip from the run's H3 engine, called from a worker thread."""

    def __init__(
        self, model: Mapping[str, Any], *, media_dir: str, request_fields, loop: asyncio.AbstractEventLoop
    ) -> None:
        self._client = VideoGenerationClient.for_model(model, clip_dir=media_dir, max_retries=VIDEO_RETRIES)
        self._request_fields = request_fields
        self._loop = loop

    def generate(self, *, generation_key: str, request: Mapping[str, Any], lineage: Any = None) -> dict:
        references = tuple(request["reference_images"])
        video = VideoRequest(
            prompt=request["prompt"],
            seed=request["seed"],
            seconds=request["seconds"],
            reference_images=references,
            first_frame=request["first_frame"],
            last_frame=request["last_frame"],
            fields=self._request_fields(request["seconds"], references),
        )
        started = time.monotonic()
        path = asyncio.run_coroutine_threadsafe(self._client.generate_video(video), self._loop).result()
        return {
            "render_seconds": round(time.monotonic() - started, 3),
            "generation_key": generation_key,
            "request_sha256": sha256_json(dict(request)),
            "output_path": path,
            "output_sha256": file_sha256(Path(path)),
            "h3_job_id": generation_key,
        }


def make_collector(
    *,
    image_creator: ZImageCreator,
    video_model: Mapping[str, Any],
    media_dir: str,
    seconds: int,
    request_fields,
    artifact_root: Path,
    loop: asyncio.AbstractEventLoop,
) -> H3StoryCollector:
    """An ``H3StoryCollector`` holding only what its host steps read; its constructor wires REEL's own services."""
    collector = object.__new__(H3StoryCollector)
    collector.visual_evidence_creator = image_creator
    collector.backend_adapter = H3Compiler(artifact_root=artifact_root, seconds=seconds)
    collector.h3 = H3Renderer(video_model, media_dir=media_dir, request_fields=request_fields, loop=loop)
    collector.finalizer = FFmpegFinalEvidence()
    return collector


class H3Host:
    """One shot's host steps, REEL's collector methods over its host checkpoint ``record``."""

    def __init__(
        self, collector: H3StoryCollector, *, record: dict, shot_dir: Path, story_id: str, shot_spec: Mapping
    ):
        self.collector, self.record, self.shot_dir = collector, record, shot_dir
        self.story_id, self.shot_spec = story_id, shot_spec

    async def generation_step(self, runtime) -> None:
        await asyncio.to_thread(
            H3StoryCollector._generation_step,
            self.collector,
            runtime=runtime,
            host=self.record,
            shot_dir=self.shot_dir,
            story_id=self.story_id,
            shot_index=int(self.shot_spec["shot_index"]),
            sequence_index=int(self.shot_spec["episode_position"]),
            raw_prompt=runtime.state.data["shot_requirement"],
            pe_mode=self.record["pe_mode"],
        )

    async def final_evidence_step(self, runtime) -> None:
        await asyncio.to_thread(
            H3StoryCollector._final_evidence_step,
            self.collector,
            runtime=runtime,
            host=self.record,
            shot_dir=self.shot_dir,
        )
