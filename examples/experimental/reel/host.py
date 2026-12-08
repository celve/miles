"""REEL's host on the run's frozen generators: Z-Image for ``generate_image``, MiniMax-H3 for the shot's clip.

REEL's runtime owns every policy-visible rule. The host does what REEL's H3 collector does
(``REEL/tools/reel_h3_collector.py``) once the runtime waits on it:
- ``awaiting_generation``: REEL's offline H3 check of the accepted plan (``H3R2AVPromptAdapter.prepare``: one to twelve
  authorized image bindings, at most one opening and one ending frame), whose refusals go back as compiler feedback;
  a reservation under REEL's seed rule; the clip from H3 through ``VideoTool``; REEL's candidate bundle.
- ``awaiting_final_evidence``: the opening and tail frames of the selected clip (REEL's ``FFmpegFinalEvidence``) in
  REEL's final bundle.
One departure: REEL's H3 path rewrites the policy's ``generation_prompt`` with Gemini; here H3 gets it unchanged.
"""

import asyncio
import hashlib
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from examples.experimental.reel.reel_bridge import canonical_json, sha256_text

from miles.rollout.agentic.diffusion_tools import ImageTool, VideoTool

from reel_h3_adapter import H3PEError, H3R2AVPromptAdapter  # isort: skip
from storymem_policy.ports import VisualEvidenceCreationRequest, VisualEvidenceCreationResult  # isort: skip
from storymem_policy_collector import FFmpegFinalEvidence, StoryCollector, _safe_id  # isort: skip

# reel_h3_collector.py's mapping of H3 compile refusals to the runtime's neutral reasons.
H3_FEEDBACK_REASONS = {
    "reference.capacity": "condition.unsupported",
    "reference.modality": "condition.unsupported",
    "reference.effect": "condition.unsupported",
    "reference.opening_conflict": "condition.conflict",
    "reference.ending_conflict": "condition.conflict",
}
H3_MAX_REFERENCES = 12
WIRE_SCHEMA = "miles.reel.h3-passthrough-wire.v1"
RECEIPT_SCHEMA = "miles.reel.h3-passthrough-compilation.v1"
_LINEAGE_KEYS = (
    "base_prompt_artifact_id",
    "base_prompt_artifact_sha256",
    "wire_prompt_artifact_id",
    "wire_prompt_artifact_sha256",
    "compilation_receipt_id",
    "compilation_receipt_sha256",
)


class HostInfrastructureError(RuntimeError):
    """A generator refused or failed in a way the policy did not cause."""


def sha256_json(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _seed_from(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)}}


def _media_path(message: dict, kind: str) -> str:
    """The file a diffusion tool's reply names; a reply in text is an engine refusal."""
    if isinstance(message["content"], str):
        raise HostInfrastructureError(f"{kind} generation refused: {message['content'][:500]}")
    return message["content"][0][f"{kind}_url"]["url"]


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
        call = _tool_call(request.request_id, ImageTool.name, {"prompt": brief})
        message = asyncio.run_coroutine_threadsafe(self._tool.call(call), self._loop).result()
        # ImageTool names its PNG by content hash alone; REEL's runtime reads the type from the extension.
        path = Path(request.output_dir) / f"{request.request_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_media_path(message, "image"), path)
        receipt = {
            "backend": "z-image",
            "seed": self._tool.media[-1].seed,
            "visual_brief_sha256": sha256_text(brief),
            "input_paths_not_used": [str(p) for p in request.input_paths],
        }
        self.created.append({"request_id": request.request_id, "path": str(path), **receipt})
        return VisualEvidenceCreationResult(request_id=request.request_id, output_path=path, private_receipt=receipt)


def _h3_compiler(artifact_root: Path) -> H3R2AVPromptAdapter:
    # Only ``prepare`` runs, which never calls the PE client.
    return H3R2AVPromptAdapter(artifact_root=artifact_root, gemini_client=None, max_references=H3_MAX_REFERENCES)


class H3Host:
    """The host steps of one shot, recording what REEL's collector keeps in ``host_checkpoint.json``."""

    def __init__(
        self,
        model: Mapping[str, Any],
        *,
        shot_dir: Path,
        media_dir: str,
        seconds: int,
        request_fields,
    ) -> None:
        self.model = model
        self.shot_dir = shot_dir
        self.media_dir = media_dir
        self.seconds = seconds
        self.request_fields = request_fields
        self.record: dict[str, Any] = {"generations": {}, "final_bundle": None, "compilation_feedback": []}

    async def generation_step(self, runtime) -> None:
        data = runtime.state.data
        try:
            prepared = _h3_compiler(self.shot_dir / "h3").prepare(
                state=runtime.state, raw_prompt=data["shot_requirement"]
            )
        except H3PEError as error:
            if error.code not in H3_FEEDBACK_REASONS:
                raise
            self._feedback(runtime, error)
            return
        seed = StoryCollector._generation_seed(runtime)
        compilation = self._compile(runtime, prepared.document, seed)
        reservation = runtime.reserve_generation(compilation["reservation_input"])
        generation_id = str(reservation["generation_id"])
        path = await self._render(generation_id, compilation["h3_request"], seed)
        row = {
            "generation_id": generation_id,
            "backend": "h3",
            "status": "completed",
            "reservation": reservation,
            "compilation": compilation,
            "output_path": path,
            "output_sha256": file_sha256(path),
        }
        self.record["generations"][generation_id] = row
        runtime.attach_generation_evidence(self._candidate_bundle(runtime, row, reservation))

    def _feedback(self, runtime, error: H3PEError) -> None:
        data = runtime.state.data
        plan = data["accepted_evidence_plan"]
        feedback = {
            "request_id": data["request_id"],
            "raw_request_sha256": data["shot_requirement_sha256"],
            "plan_id": plan["plan_id"],
            "plan_sha256": plan["plan_sha256"],
            "binding_id": None,
            "reason_code": H3_FEEDBACK_REASONS[error.code],
        }
        self.record["compilation_feedback"].append({"h3_code": error.code, **feedback})
        runtime.attach_compilation_feedback(feedback)

    def _compile(self, runtime, prepared: Mapping[str, Any], seed: int) -> dict:
        """``H3BackendAdapter.compile`` without its Gemini rewrite: the wire prompt is the policy's own."""
        data = runtime.state.data
        plan = data["accepted_evidence_plan"]
        prompt = plan["generation_prompt"]
        references = [self._reference(row) for row in prepared["reference_lineage"]]
        h3_request = {"prompt": prompt, "reference_images": [r["path"] for r in references], "seconds": self.seconds}
        base = {
            "schema_version": "reel.h3.planner-prompt.v1",
            "request_id": data["request_id"],
            "raw_prompt_sha256": data["shot_requirement_sha256"],
            "plan_sha256": plan["plan_sha256"],
            "prompt": prompt,
            "prompt_sha256": sha256_text(prompt),
        }
        wire = {"schema_version": WIRE_SCHEMA, "prompt": prompt, "references": references}
        outcomes = [
            {
                "binding_id": r["binding_id"],
                "outcome": "applied_as_requested",
                "applied_effect": r["intended_effect"],
                "reason_code": "condition.applied",
            }
            for r in references
        ]
        conditions = [
            {
                "ordinal": index,
                "binding_ids": [r["binding_id"]],
                "modality": "image",
                "content_path": r["path"],
                "applied_effect": r["intended_effect"],
            }
            for index, r in enumerate(references, 1)
        ]
        base_hash, wire_hash = sha256_json(base), sha256_json(wire)
        receipt = {
            "schema_version": RECEIPT_SCHEMA,
            "backend": "h3",
            "request_sha256": sha256_json(h3_request),
            "base_prompt_sha256": base_hash,
            "wire_prompt_sha256": wire_hash,
            "binding_outcomes": outcomes,
            "compiled_conditions": conditions,
        }
        receipt_hash = sha256_json(receipt)
        reservation_input = {
            "request_id": data["request_id"],
            "raw_request_sha256": data["shot_requirement_sha256"],
            "plan_id": plan["plan_id"],
            "plan_sha256": plan["plan_sha256"],
            "base_prompt_artifact_id": "h3_base_" + base_hash.removeprefix("sha256:"),
            "base_prompt_artifact_sha256": base_hash,
            "wire_prompt_artifact_id": "h3_wire_" + wire_hash.removeprefix("sha256:"),
            "wire_prompt_artifact_sha256": wire_hash,
            "compilation_receipt_id": "h3_compilation_" + receipt_hash.removeprefix("sha256:"),
            "compilation_receipt_sha256": receipt_hash,
            "binding_outcomes": outcomes,
            "compiled_conditions": conditions,
            "generator_prompt_sha256": sha256_text(prompt),
            "generator_seed": seed,
        }
        return {
            "h3_request": h3_request,
            "base_prompt_artifact": base,
            "wire_prompt_artifact": wire,
            "compilation_receipt": receipt,
            "reservation_input": reservation_input,
        }

    @staticmethod
    def _reference(lineage: Mapping[str, Any]) -> dict:
        """One authorized reference; ``prepare`` copied its bytes under this shot's directory, which H3 can read."""
        binding = lineage["binding"]
        return {
            "label": lineage["label"],
            "binding_id": binding["binding_id"],
            "intended_effect": binding["intended_effect"],
            "role": lineage["role"],
            "content_sha256": lineage["content_sha256"],
            "path": str(lineage["content_path"]),
        }

    async def _render(self, generation_id: str, request: Mapping[str, Any], seed: int) -> str:
        tool = VideoTool(
            self.model,
            seed=seed,
            min_seconds=self.seconds,
            max_seconds=self.seconds,
            min_references=1,
            max_references=H3_MAX_REFERENCES,
            request_fields=self.request_fields,
            media_dir=self.media_dir,
        )
        message = await tool.call(_tool_call(generation_id, VideoTool.name, dict(request)))
        return _media_path(message, "video")

    def _candidate_bundle(self, runtime, row: dict, reservation: Mapping[str, Any]) -> dict:
        """reel_h3_collector.py's candidate bundle for one rendered clip."""
        data = runtime.state.data
        plan = data["accepted_evidence_plan"]
        generation_id = row["generation_id"]
        reserved = data["generation_reservations"][reservation["generation_reservation_id"]]
        bundle_id = "candidate_bundle_" + _safe_id(generation_id, "generation")
        candidate_id = "candidate_" + _safe_id(generation_id, "generation")
        video_path = Path(row["output_path"])
        bundle = {
            "bundle_kind": "candidate_feedback",
            "bundle_id": bundle_id,
            "request_id": data["request_id"],
            "raw_request_sha256": data["shot_requirement_sha256"],
            "plan_id": plan["plan_id"],
            "plan_sha256": plan["plan_sha256"],
            "generation_reservation_id": reservation["generation_reservation_id"],
            **{key: reserved[key] for key in _LINEAGE_KEYS},
            "condition_signature_sha256": reservation["condition_signature_sha256"],
            "generation_id": generation_id,
            "generation_output_sha256": row["output_sha256"],
            "review_target_evidence_id": candidate_id,
            "binding_outcomes": row["compilation"]["reservation_input"]["binding_outcomes"],
            "derived_evidence": [
                {
                    "evidence_id": candidate_id,
                    "modality": "video",
                    "description": "Real generated video candidate for memory-condition adherence review.",
                    "semantic_roles": sorted({r for b in plan["ranked_bindings"] for r in b["semantic_roles"]}),
                    "subject_ids": list(dict.fromkeys(s for b in plan["ranked_bindings"] for s in b["subject_ids"])),
                    "representation": {
                        "representation_id": "repr_" + candidate_id,
                        "modality": "video",
                        "mime_type": "video/mp4",
                        "size_bytes": video_path.stat().st_size,
                        "sha256": row["output_sha256"],
                        "path": str(video_path.resolve()),
                    },
                    "writeback_candidate": False,
                }
            ],
        }
        row.update(candidate_bundle_id=bundle_id, candidate_id=candidate_id, plan_id=plan["plan_id"])
        row["lineage"] = {
            key: bundle[key]
            for key in (
                "generation_reservation_id",
                *_LINEAGE_KEYS,
                "condition_signature_sha256",
                "generation_id",
                "generation_output_sha256",
            )
        }
        return bundle

    async def final_evidence_step(self, runtime) -> None:
        """``StoryCollector._final_evidence_step``: the selected clip's opening and tail frames in a final bundle."""
        data = runtime.state.data
        selected = data.get("selected_generation") or {}
        generation_id = str(selected.get("generation_id") or "")
        candidate = self.record["generations"].get(generation_id)
        if candidate is None:
            raise HostInfrastructureError("the selected generation is not one this host rendered")
        plans = [*(data.get("plan_history") or []), data.get("accepted_evidence_plan")]
        matches = [p for p in plans if isinstance(p, Mapping) and p.get("plan_id") == selected["plan_id"]]
        if len(matches) != 1:
            raise HostInfrastructureError("the selected generation's plan is ambiguous")
        plan = matches[0]
        derived = await asyncio.to_thread(
            FFmpegFinalEvidence().derive,
            video_path=candidate["output_path"],
            output_dir=self.shot_dir / "final_evidence" / _safe_id(generation_id, "generation"),
            generation_id=generation_id,
            subject_ids=list(dict.fromkeys(s for b in plan.get("ranked_bindings") or [] for s in b["subject_ids"])),
            semantic_roles=sorted({r for b in plan.get("ranked_bindings") or [] for r in b["semantic_roles"]}),
        )
        bundle = {
            "bundle_kind": "final_accepted",
            "bundle_id": "final_bundle_" + _safe_id(generation_id, "generation"),
            "request_id": data["request_id"],
            "raw_request_sha256": data["shot_requirement_sha256"],
            "plan_id": plan["plan_id"],
            "plan_sha256": plan["plan_sha256"],
            **json.loads(json.dumps(candidate["lineage"])),
            "accepted_candidate_bundle_id": candidate["candidate_bundle_id"],
            "selection_disposition": (
                "condition_pass" if selected.get("decision") == "accept_conditions" else "budget_best_effort"
            ),
            "finalization_receipt_id": "finalize_" + _safe_id(generation_id, "generation"),
            "derived_evidence": derived,
        }
        self.record["final_bundle"] = bundle
        runtime.attach_generation_evidence(bundle)


def image_seed(request_id: str) -> int:
    return _seed_from(f"{request_id}:image")
