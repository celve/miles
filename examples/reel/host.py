"""REEL's host on the run's frozen generators: Z-Image for ``generate_image``, MiniMax-H3 for the shot's clip.

The host steps are REEL's own, called on a collector that holds only what they read: ``H3StoryCollector.
_generation_step`` (the compile, compiler feedback for what H3 cannot take, the reservation under REEL's seed rule, the
render and the candidate bundle) and ``StoryCollector._final_evidence_step`` (the selected clip's opening and tail
frames). What is written here is what differs from REEL's deployment:
- ``ZImageCreator``: REEL's image-creator port on Z-Image through ``ImageTool``.
- ``H3Compiler``: REEL's offline H3 check of the plan (``H3R2AVPromptAdapter.prepare``), then a request for the run's
  H3 in place of REEL's Gemini rewrite. As in REEL's H3 transport, every image goes as a reference in binding order and
  its temporal role reaches H3 through the prompt, here REEL's prepared prompt and definitions with each ``<Image k>``
  named ``<Picture k>``, H3's label for its k-th reference. The one exception is the previous shot's tail frame bound as
  the opening frame: it also goes as H3's frame-0 keyframe, so the shot opens on it.
- ``H3Renderer``: the clip from the run's H3 engine through the diffusion tools' ``generate_video``.
"""

import asyncio
import hashlib
import json
import re
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from examples.reel.reel_bridge import sha256_text

from miles.rollout.agentic.diffusion_tools import ImageTool, VideoTool

from reel_h3_adapter import H3R2AVPromptAdapter  # isort: skip
from reel_h3_collector import H3StoryCollector  # isort: skip
from reel_h3_transport import file_sha256  # isort: skip
from storymem_adapter.models import sha256_json  # isort: skip
from storymem_policy.ports import VisualEvidenceCreationRequest, VisualEvidenceCreationResult  # isort: skip
from storymem_policy_collector import FFmpegFinalEvidence  # isort: skip

H3_MAX_REFERENCES = 12
COMPILER_VERSION = "miles.reel.h3-prepared-prompt.v1"
# REEL's H3 transport records the same: frame roles are asked for in the prompt, not imposed on pixels.
TEMPORAL_ROLES_ENFORCEMENT = "prompt_semantics_only_not_pixel_locked"
TAIL_KEYFRAME_ENFORCEMENT = "previous_tail_first_frame_pixel_keyframe_others_prompt_only"
# REEL's source kinds for the previous shot's tail frame (``MemoryPolicyRuntime._evidence_record``).
TAIL_SOURCE_KINDS = frozenset({"sequence_context", "previous_tail"})
_IMAGE_LABEL = re.compile(r"<Image (\d+)>")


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


def wire_prompt(prepared: Mapping[str, Any]) -> str:
    """The policy's prompt in REEL's subject labels, then what each label and each image (in H3's order) stands for.

    REEL's ``<Image k>`` becomes ``<Picture k>``: SGLang's MiniMax-H3 labels its k-th reference so, and keyframes,
    which it does not number, never displace a reference here."""
    definitions = [f"{subject['label']} is {subject['description']}." for subject in prepared["subjects"]]
    definitions += [reference["definition"] for reference in prepared["references"]]
    return _IMAGE_LABEL.sub(r"<Picture \1>", prepared["generation_prompt"] + "\n\n" + "\n".join(definitions))


def tail_keyframe(lineage: list[Mapping[str, Any]]) -> str | None:
    """The previous shot's tail frame when the plan binds it as REEL's opening frame (role ``first_frame``)."""
    rows = [
        row for row in lineage if row["role"] == "first_frame" and row["binding"]["source_kind"] in TAIL_SOURCE_KINDS
    ]
    return str(rows[0]["content_path"]) if rows else None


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
        lineage = prepared["reference_lineage"]
        first_frame = tail_keyframe(lineage)
        request = {
            "prompt": wire_prompt(prepared["input"]),
            "seed": seed,
            "seconds": self._seconds,
            "reference_images": [str(row["content_path"]) for row in lineage],
            **({"first_frame": first_frame} if first_frame else {}),
        }
        outcomes = [
            {
                "binding_id": row["binding"]["binding_id"],
                "outcome": "applied_as_requested",
                "applied_effect": row["binding"]["intended_effect"],
                "reason_code": "condition.applied",
            }
            for row in lineage
        ]
        conditions = [
            {
                "ordinal": ordinal,
                "binding_ids": [row["binding"]["binding_id"]],
                "modality": "image",
                "content_path": str(row["content_path"]),
                "applied_effect": row["binding"]["intended_effect"],
            }
            for ordinal, row in enumerate(lineage, start=1)
        ]
        base = {
            "schema_version": COMPILER_VERSION,
            "request_id": data["request_id"],
            "plan_sha256": plan["plan_sha256"],
            "prompt": plan["generation_prompt"],
        }
        wire = {"schema_version": COMPILER_VERSION, "request": request}
        receipt = {
            "schema_version": COMPILER_VERSION,
            "binding_outcomes": outcomes,
            "compiled_conditions": conditions,
            "temporal_roles_enforcement": TAIL_KEYFRAME_ENFORCEMENT if first_frame else TEMPORAL_ROLES_ENFORCEMENT,
            **({"first_frame_keyframe": first_frame} if first_frame else {}),
        }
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
    """The ``h3.generate`` REEL's H3 collector calls: one clip through ``generate_video``, called from a worker thread.

    Each clip gets its own tool, so its first request carries the seed REEL's reservation fixed."""

    def __init__(
        self, model: Mapping[str, Any], *, media_dir: str, request_fields, loop: asyncio.AbstractEventLoop
    ) -> None:
        self._model, self._media_dir, self._request_fields, self._loop = model, media_dir, request_fields, loop

    def generate(self, *, generation_key: str, request: Mapping[str, Any], lineage: Any = None) -> dict:
        tool = VideoTool(
            self._model,
            seed=request["seed"],
            max_seconds=request["seconds"],
            min_references=1,
            max_references=H3_MAX_REFERENCES,
            request_fields=self._request_fields,
            media_dir=self._media_dir,
            first_frame=True,
        )
        arguments = {k: request[k] for k in ("prompt", "seconds", "reference_images", "first_frame") if k in request}
        call = {"id": generation_key, "function": {"name": VideoTool.name, "arguments": json.dumps(arguments)}}
        started = time.monotonic()
        message = asyncio.run_coroutine_threadsafe(tool.call(call), self._loop).result()
        if isinstance(message["content"], str):
            raise HostInfrastructureError(f"clip generation refused: {message['content'][:500]}")
        path = tool.media[-1].path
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
