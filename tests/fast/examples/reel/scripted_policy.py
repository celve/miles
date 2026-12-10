"""A scripted REEL policy: each step reads the observations so far and writes the next Qwen3.5 XML tool call."""

import json
from collections.abc import Callable
from dataclasses import dataclass

from examples.reel.agent import ChatRefused

Step = Callable[["Observed"], str]


def xml_call(name: str, arguments: dict) -> str:
    """One call in the Qwen3.5 template's tool-call form, as the checkpoint writes it."""
    parameters = "".join(f"<parameter={key}>\n{_value(value)}\n</parameter>\n" for key, value in arguments.items())
    return f"<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>"


def _value(value) -> str:
    return value if isinstance(value, str) else json.dumps(value)


class Observed:
    """The tool results and host events of a conversation, latest last."""

    def __init__(self, messages: list[dict]) -> None:
        self.tools: list[tuple[str, dict]] = []
        self.events: list[tuple[str, dict]] = []
        for message in messages:
            if message["role"] not in ("tool", "user") or isinstance(message["content"], str):
                continue
            payload = json.loads(message["content"][0]["text"])
            if "trusted_tool_observation" in payload:
                self.tools.append(tuple(payload["trusted_tool_observation"].values()))
            else:
                self.events.append(tuple(payload["trusted_runtime_observation"].values()))

    def tool(self, name: str, *, ok: bool = True) -> dict:
        return next(result for n, result in reversed(self.tools) if n == name and result.get("ok") is ok)

    def event(self, name: str | None = None) -> dict:
        return next(result for n, result in reversed(self.events) if name in (None, n))

    @property
    def registry(self) -> dict:
        return self.tool("view_material_registry")


class ScriptedPolicy:
    """``chat`` for ``run_shot``: answers each turn with its next step and keeps every request's messages."""

    def __init__(self, steps: list[Step | str]) -> None:
        self.steps = list(steps)
        self.requests: list[list[dict]] = []

    async def __call__(self, messages: list[dict]) -> tuple[dict, str, dict, str]:
        self.requests.append(json.loads(json.dumps(messages)))
        if not self.steps:
            # ends the shot as a refused turn would, keeping its record
            raise ChatRefused("the script ended")
        step = self.steps.pop(0)
        finish_reason = "stop"
        if isinstance(step, Cut):
            step, finish_reason = step.reply, "length"
        text = step if isinstance(step, str) else step(Observed(messages))
        usage = {
            "prompt_tokens": 100 * len(self.requests),
            "completion_tokens": 10,
            "total_tokens": 100 * len(self.requests) + 10,
        }
        return {"role": "assistant", "content": text}, finish_reason, usage, f"chatcmpl-{len(self.requests)}"


@dataclass
class Cut:
    """A reply the engine cut at its length limit."""

    reply: Step | str


def registry(observed: Observed) -> str:
    return xml_call("view_material_registry", {"snapshot_id": None, "cursor": None, "limit": 50})


def search(observed: Observed) -> str:
    filters = {"tags": [], "modalities": ["image"], "semantic_roles": [], "timeline_roles": []}
    return xml_call(
        "search_memory_bank",
        {"snapshot_id": observed.registry["snapshot_id"], "query": "the fox", "filters": filters, "top_k": 5},
    )


def create_image(
    brief: str = "A red fox mid-stride in deep snow, wide shot.", inputs: list | None = None, subjects: tuple = ()
) -> Step:
    def step(observed: Observed) -> str:
        return xml_call(
            "generate_image",
            {
                "purpose": "opening_frame_evidence",
                "visual_brief": brief,
                "input_evidence": inputs or [],
                "requirement_ids": ["req_fox"],
                "subject_ids": list(subjects),
                "semantic_roles": ["identity", "scene"],
            },
        )

    return step


def inspect_created(observed: Observed) -> str:
    created = observed.tool("generate_image")
    return xml_call(
        "inspect_candidate",
        {
            "candidate_id": created["candidate_id"],
            "requested_uses": [created["purpose"]],
            "comparison_evidence_ids": [],
        },
    )


def assess(scope: str, decision: str, *, result: str = "pass") -> Step:
    def step(observed: Observed) -> str:
        inspection = observed.tool("inspect_candidate")
        candidate = inspection["candidate_id"]
        rows = lambda key, id_key: [  # noqa: E731
            {
                "check_id" if id_key == "check_id" else "use_id": row[id_key],
                "result": result,
                "evidence_ids": inspection["evidence_ids"],
                "rationale": "As seen.",
            }
            for row in inspection[key]
        ]
        retrying = decision in ("retry", "revise_evidence_plan")
        return xml_call(
            "submit_candidate_assessment",
            {
                "inspection_id": inspection["inspection_id"],
                "candidate_id": candidate,
                "check_results": rows("checklist", "check_id"),
                "use_results": rows("requested_uses", "use_id"),
                "assessment_scope": scope,
                "assessment_result": result,
                "decision": decision,
                "candidate_ranking": _ranking(observed, scope, candidate),
                "selected_candidate_id": None if retrying else candidate,
                "retry_instruction": "Frame the fox closer." if retrying else None,
                "changed_axes": ["framing"] if retrying else [],
            },
        )

    return step


def _ranking(observed: Observed, scope: str, candidate: str) -> list[str]:
    """Every candidate of the pool: clips in generation order (the runtime's order when their checks tie), else the
    current image first."""
    if scope == "condition_adherence":
        return [r["review_target_evidence_id"] for n, r in observed.events if n == "attach_generation_evidence"]
    else:
        group = next(r for n, r in observed.tools if n == "generate_image" and r.get("candidate_id") == candidate)
        pool = [
            r["candidate_id"]
            for n, r in observed.tools
            if n == "generate_image" and r.get("generation_group_id") == group["generation_group_id"]
        ]
    return [candidate, *(c for c in reversed(pool) if c and c != candidate)]


def view_created(observed: Observed) -> str:
    created = observed.tool("generate_image")
    item = {
        "source_kind": "generated_evidence",
        "source_id": created["candidate_id"],
        "discovery_id": created["candidate_id"],
        "representation_id": created["representation"]["representation_id"],
        "time_range": None,
    }
    return xml_call("view_memories", {"snapshot_id": observed.registry["snapshot_id"], "items": [item]})


def view_tail_and_memory(observed: Observed) -> str:
    """The previous shot's tail frame from the registry and the first memory the last search found."""
    (tail,) = observed.registry["sequence_context"]
    search = observed.tool("search_memory_bank")
    items = [
        {
            "source_kind": "sequence_context",
            "source_id": tail["evidence_id"],
            "discovery_id": observed.registry["snapshot_id"],
            "representation_id": None,
            "time_range": None,
        },
        {
            "source_kind": "retrieved_memory",
            "source_id": search["candidates"][0]["evidence_id"],
            "discovery_id": search["search_id"],
            "representation_id": None,
            "time_range": None,
        },
    ]
    return xml_call("view_memories", {"snapshot_id": observed.registry["snapshot_id"], "items": items})


def plan_from_tail(
    tail: tuple[str, str] | None = ("exact_opening_state", "opening"),
    memory: tuple[str, str] = ("identity_reference", "timeless"),
) -> Step:
    """A plan that binds the previous shot's tail frame with ``tail``'s effect and timeline role first, unless ``tail``
    is None, then the memory viewed with it with ``memory``'s."""

    def step(observed: Observed) -> str:
        viewed_tail, viewed_memory = observed.tool("view_memories")["items"]
        uses = [(viewed_tail, *tail)] if tail else []
        uses.append((viewed_memory, *memory))
        bindings = [
            {
                "binding_id": f"bind_{rank}",
                "requirement_ids": ["req_fox"],
                "source_kind": item["source_kind"],
                "evidence_id": item["evidence_id"],
                "representation_id": item["representation"]["representation_id"],
                "authorization_id": item["authorization_id"],
                "modality": "image",
                "semantic_roles": ["identity", "scene"],
                "subject_ids": [],
                "intended_effect": effect,
                "timeline_role": timeline,
                "rank": rank,
                "priority": 90,
                "required": True,
                "fallback": "allow_as_reference",
            }
            for rank, (item, effect, timeline) in enumerate(uses, start=1)
        ]
        return _plan_call(observed, bindings, version=1, parent=False, bind=True)

    return step


def plan(
    *,
    bind: bool = True,
    authorization: str | None = None,
    version: int = 1,
    parent: bool = False,
    effect: str | None = None,
    timeline: str | None = None,
    fallback: str = "allow_as_reference",
    subjects: tuple[str, ...] = (),
) -> Step:
    def step(observed: Observed) -> str:
        bindings = []
        if bind:
            views = [r["items"][0] for n, r in observed.tools if n == "view_memories" and r.get("ok")]
            item = [v for v in views if v["source_kind"] == "generated_evidence"][-1]
            bindings.append(
                {
                    "binding_id": f"bind_{version}",
                    "requirement_ids": ["req_fox"],
                    "source_kind": item["source_kind"],
                    "evidence_id": item["evidence_id"],
                    "representation_id": item["representation"]["representation_id"],
                    "authorization_id": authorization or item["authorization_id"],
                    "modality": "image",
                    "semantic_roles": ["identity", "scene"],
                    "subject_ids": list(subjects),
                    "intended_effect": effect or ("exact_opening_state" if version == 1 else "identity_reference"),
                    "timeline_role": timeline or ("opening" if version == 1 else "timeless"),
                    "rank": 1,
                    "priority": 90,
                    "required": True,
                    "fallback": fallback,
                }
            )
        return _plan_call(observed, bindings, version=version, parent=parent, bind=bind, subjects=subjects)

    return step


def _plan_call(observed: Observed, bindings: list, *, version: int, parent: bool, bind: bool, subjects=()) -> str:
    registry_result = observed.registry
    requirement = {
        "requirement_id": "req_fox",
        "description": "The fox's look and the snowy field at the start.",
        "semantic_roles": ["identity", "scene"],
        "subject_ids": list(subjects),
        "acceptable_modalities": ["image"],
        "priority": 90,
        "required": True,
    }
    return xml_call(
        "submit_evidence_plan",
        {
            "request_id": registry_result["request_id"],
            "raw_request_sha256": registry_result["raw_request_sha256"],
            "condition_budget_id": registry_result["condition_budget"]["budget_id"],
            "parent_plan_id": observed.tool("submit_evidence_plan")["evidence_plan"]["plan_id"] if parent else None,
            "version": version,
            "requirements": [requirement],
            "ranked_bindings": bindings,
            "unfulfilled_requirement_ids": [] if bind else ["req_fox"],
            "selection_mode": "requirements_met" if bind else "best_effort",
            "rationale": "The created frame covers the fox and the field.",
            "generation_prompt": "A red fox runs through deep snow across a wide field in morning light.",
            "attempt_kind": "initial" if version == 1 else "repair",
        },
    )


def view_candidate(observed: Observed) -> str:
    event = observed.event("attach_generation_evidence")
    item = {
        "source_kind": "generation_derived",
        "source_id": event["review_target_evidence_id"],
        "discovery_id": event["bundle_id"],
        "representation_id": None,
        "time_range": None,
    }
    return xml_call("view_memories", {"snapshot_id": observed.registry["snapshot_id"], "items": [item]})


def inspect_video(observed: Observed) -> str:
    event = observed.event("attach_generation_evidence")
    bound = [row["evidence_id"] for row in observed.tool("submit_evidence_plan")["evidence_plan"]["ranked_bindings"]]
    return xml_call(
        "inspect_candidate",
        {
            "candidate_id": event["review_target_evidence_id"],
            "requested_uses": ["condition_adherence"],
            "comparison_evidence_ids": bound,
        },
    )


def stage_memory(observed: Observed) -> str:
    created = observed.tool("generate_image")
    first_inspection = next(r for n, r in observed.tools if n == "inspect_candidate" and r.get("ok"))
    view = next(r for n, r in observed.tools if n == "view_memories" and r.get("ok"))["items"][0]
    record = {
        "record_id": None,
        "source_kind": "generated_evidence",
        "source_evidence_id": created["candidate_id"],
        "representation_id": created["representation"]["representation_id"],
        "authorization_id": view["authorization_id"],
        "modality": "image",
        "source_selector": None,
        "semantic_roles": ["identity"],
        "timeline_role": "timeless",
        "tags": ["fox"],
        "description": "A red fox with a white-tipped tail.",
        "stable_facts": ["red fur"],
        "reuse_scope": "story",
        "writeback_evidence_ids": first_inspection["writeback_evidence_ids"],
    }
    return xml_call(
        "update_memory_bank", {"records": [record], "registry_updates": [], "rationale": "The fox recurs."}
    )


def inspect_unknown(observed: Observed) -> str:
    """A well-formed call the runtime rejects."""
    return xml_call(
        "inspect_candidate",
        {"candidate_id": "evidence_999999", "requested_uses": ["reference_evidence"], "comparison_evidence_ids": []},
    )


def finish(*, staged: bool = True) -> Step:
    def step(observed: Observed) -> str:
        plan_id = observed.tool("submit_evidence_plan")["evidence_plan"]["plan_id"]
        transaction = observed.tool("update_memory_bank")["transaction_id"] if staged else None
        return xml_call(
            "finish_memory_session",
            {
                "accepted_plan_id": plan_id,
                "memory_transaction_id": transaction,
                "writeback_disposition": "commit_staged" if staged else "not_needed",
                "rationale": "The shot is done.",
            },
        )

    return step


def later_shot(**plan_kwargs) -> list[Step]:
    """A window's later shot: it views the previous shot's tail frame and the carried memory, plans from them
    (``plan_from_tail``), and stages nothing."""
    return [
        registry,
        search,
        view_tail_and_memory,
        plan_from_tail(**plan_kwargs),
        view_candidate,
        inspect_video,
        assess("condition_adherence", "accept_conditions"),
        finish(staged=False),
    ]


def happy_path() -> list[Step]:
    """Every one of the nine tools once or more, ending in a finished shot with one memory staged."""
    return [
        registry,
        search,
        create_image(),
        inspect_created,
        assess("created_evidence_suitability", "select"),
        view_created,
        plan(),
        view_candidate,
        inspect_video,
        assess("condition_adherence", "accept_conditions"),
        stage_memory,
        finish(),
    ]
