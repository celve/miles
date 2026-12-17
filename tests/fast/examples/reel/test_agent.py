"""REEL's agent function against a scripted policy and Z-Image and H3 stand-ins: every tool, the budgets,
view-to-authorize, the host steps and infrastructure failures."""

import asyncio
import hashlib
import json

import pytest
from examples.reel.paths import ROOT_ENV_VAR, reel_root
from tests.ci.ci_register import register_cpu_ci

if reel_root() is None:
    pytest.skip(f"needs REEL's checkout: set {ROOT_ENV_VAR}", allow_module_level=True)

from examples.reel import agent
from examples.reel.agent import play_window, run_shot, state_seed
from examples.reel.host import H3Renderer, HostInfrastructureError
from examples.reel.reel_bridge import inherit_online_state, story_registry

from . import scripted_policy as sp

register_cpu_ci(est_time=60, suite="stage-b-cpu", labels=["rollout"])

REQUEST = "A red fox runs through deep snow at dawn. No spoken dialogue."


async def _shot(engines, tmp_path, steps, *, index: int = 0, seed: dict | None = None, **kwargs):
    policy = sp.ScriptedPolicy(steps)
    result = await run_shot(
        chat=policy,
        models=engines.models,
        media_dir=str(tmp_path),
        episode_dir=tmp_path / "reel" / "episode",
        story_id="fable",
        episode_id="episode",
        shot_spec={"shot_index": index, "episode_position": index, "shot_requirement": REQUEST},
        state_seed=seed or state_seed(),
        **kwargs,
    )
    return result, policy


def _calls(record) -> list[tuple[str, bool, str | None]]:
    return [(row["name"], row["result"]["ok"], row["result"].get("error")) for row in record["tool_calls"]]


async def test_an_episode_runs_all_nine_tools_to_a_finished_shot(engines, tmp_path):
    result, policy = await _shot(engines, tmp_path, sp.happy_path())

    record = result.record
    assert record["completed"] and record["phase"] == "complete" and record["protocol_error"] is None
    assert {name for name, ok, _ in _calls(record)} == {
        "view_material_registry",
        "search_memory_bank",
        "view_memories",
        "generate_image",
        "inspect_candidate",
        "submit_candidate_assessment",
        "update_memory_bank",
        "submit_evidence_plan",
        "finish_memory_session",
    }
    assert all(ok for _, ok, _ in _calls(record))
    assert record["assistant_turns"] == 12 and record["infrastructure_failures"] == []
    assert [event["name"] for event in record["host_events"]] == ["attach_generation_evidence"] * 2
    assert record["final_memory_ids"] == ["memory_000001"]
    (image_request,) = engines.image_engine.requests
    assert image_request["prompt"] == "A red fox mid-stride in deep snow, wide shot."
    (clip_request,) = engines.video_engine.submissions
    prompt, definitions = clip_request["prompt"].split("\n\n")
    assert prompt == "A red fox runs through deep snow across a wide field in morning light."
    assert definitions.startswith("<Picture 1> is the first frame")
    assert clip_request["target"] == {"short_edge": 480, "aspect_ratio": "16:9", "duration_seconds": 5.0}
    keyframe, reference = clip_request["conditions"]
    assert (keyframe["role"], keyframe["frame_index"], reference["role"]) == ("keyframe", 0, "reference")
    assert _sha256(keyframe) == _sha256(reference) and reference["uri"].removeprefix("file://").startswith(
        str(tmp_path)
    )
    (outcome,) = record["host_events"][0]["observation"]["binding_outcomes"]
    assert (outcome["outcome"], outcome["applied_effect"]) == ("applied_as_requested", "exact_opening_state")
    assert result.output_video_path == record["output_video_path"] and record["output_video_sha256"]
    tail = result.carry["previous_evidence"]
    assert [row["source_kind"] for row in tail.values()] == ["sequence_context"]


async def test_the_policy_sees_reels_observation_messages_with_their_media(engines, tmp_path):
    _, policy = await _shot(engines, tmp_path, sp.happy_path())

    first, last = policy.requests[0], policy.requests[-1]
    assert [m["role"] for m in first] == ["system", "user"] and first[1]["content"] == REQUEST
    inspected = next(m for m in last if m["role"] == "tool" and "inspection_000001" in m["content"][0]["text"])
    assert [part["type"] for part in inspected["content"]] == ["text", "image_url"]
    assert json.loads(inspected["content"][0]["text"])["trusted_tool_observation"]["name"] == "inspect_candidate"
    clip_views = [m for m in last if m["role"] == "tool" and any(p["type"] == "video_url" for p in m["content"])]
    assert len(clip_views) == 2  # view_memories, then inspect_candidate, as REEL's runtime attaches it
    plan_turn = next(
        i for i, m in enumerate(last) if m["role"] == "tool" and '"submit_evidence_plan"' in m["content"][0]["text"]
    )
    host = last[plan_turn + 1]
    assert host["role"] == "user"
    event = json.loads(host["content"][0]["text"])["trusted_runtime_observation"]
    assert event["name"] == "attach_generation_evidence" and event["result"]["phase"] == "generation_review"


async def test_the_history_keeps_a_call_as_the_model_wrote_it_while_the_tool_gets_null(engines, tmp_path):
    written = sp.xml_call("view_material_registry", {"snapshot_id": "None", "cursor": "None", "limit": 50})

    result, policy = await _shot(engines, tmp_path, [written])

    assert _calls(result.record) == [("view_material_registry", True, None)]
    assert policy.requests[1][2] == {"role": "assistant", "content": written}


async def test_a_third_image_exceeds_the_creation_budget(engines, tmp_path):
    steps = [
        sp.registry,
        sp.create_image(),
        sp.inspect_created,
        sp.assess("created_evidence_suitability", "retry", result="fail"),
        sp.create_image("A red fox, close up, in deep snow."),
        sp.inspect_created,
        sp.assess("created_evidence_suitability", "select"),
        sp.create_image("A third fox."),
    ]

    result, _ = await _shot(engines, tmp_path, steps)

    assert _calls(result.record)[-1] == ("generate_image", False, "creation_budget_exhausted")
    assert len(engines.image_engine.requests) == 2


async def test_more_than_four_input_images_are_refused(engines, tmp_path):
    inputs = [
        {
            "source_kind": "generated_evidence",
            "evidence_id": f"evidence_{i}",
            "representation_id": "repr",
            "authorization_id": "viewauth",
            "modality": "image",
            "semantic_roles": ["identity"],
            "subject_ids": [],
        }
        for i in range(5)
    ]

    result, _ = await _shot(engines, tmp_path, [sp.registry, sp.create_image(inputs=inputs)])

    assert _calls(result.record)[-1] == ("generate_image", False, "too_many_inputs")
    assert engines.image_engine.requests == []


async def test_an_unviewed_input_image_is_refused(engines, tmp_path):
    inputs = [
        {
            "source_kind": "generated_evidence",
            "evidence_id": "evidence_000009",
            "representation_id": "repr_000009",
            "authorization_id": "viewauth_000009",
            "modality": "image",
            "semantic_roles": ["identity"],
            "subject_ids": [],
        }
    ]

    result, _ = await _shot(engines, tmp_path, [sp.registry, sp.create_image(inputs=inputs)])

    assert _calls(result.record)[-1] == ("generate_image", False, "view_authorization_required")


async def test_a_plan_cannot_bind_evidence_without_its_view_authorization(engines, tmp_path):
    steps = [*sp.happy_path()[:6], sp.plan(authorization="viewauth_000042")]

    result, _ = await _shot(engines, tmp_path, steps)

    name, ok, error = _calls(result.record)[-1]
    assert (name, ok) == ("submit_evidence_plan", False) and "authoriz" in error
    assert engines.video_engine.submissions == []


async def test_a_candidate_clip_must_be_viewed_before_it_is_inspected(engines, tmp_path):
    steps = [*sp.happy_path()[:7], sp.inspect_video]

    result, _ = await _shot(engines, tmp_path, steps)

    assert _calls(result.record)[-1] == ("inspect_candidate", False, "tool_not_allowed")


async def test_a_plan_with_no_image_goes_back_to_the_policy_as_h3_compiler_feedback(engines, tmp_path):
    steps = [sp.registry, sp.plan(bind=False)]

    result, policy = await _shot(engines, tmp_path, steps + [sp.registry])

    (event,) = result.record["host_events"]
    assert event["name"] == "attach_compilation_feedback" and result.record["phase"] == "planning"
    assert event["observation"]["remaining_condition_revisions"] == 0
    assert event["observation"]["reason_code"] == "condition.unsupported"
    assert engines.video_engine.submissions == []


async def test_a_second_condition_revision_is_refused(engines, tmp_path):
    revise = sp.assess("condition_adherence", "revise_evidence_plan", result="fail")
    steps = [
        *sp.happy_path()[:9],
        revise,
        sp.plan(version=2, parent=True),
        sp.view_candidate,
        sp.inspect_video,
        revise,
    ]

    result, _ = await _shot(engines, tmp_path, steps)

    calls = _calls(result.record)
    assert calls[9] == ("submit_candidate_assessment", True, None)
    assert calls[-1][:2] == ("submit_candidate_assessment", False) and "revision" in calls[-1][2]
    assert len(engines.video_engine.submissions) == 2


async def test_the_turn_budget_ends_a_shot_at_48_turns(engines, tmp_path):
    result, policy = await _shot(engines, tmp_path, [sp.registry] + [sp.search] * 60)

    assert result.record["assistant_turns"] == agent.MAX_TURNS == 48 and len(result.record["tool_calls"]) == 47
    assert result.record["protocol_error"].startswith("turn 48 ended") and not result.record["completed"]


async def test_more_than_six_rejected_calls_end_the_shot(engines, tmp_path):
    result, _ = await _shot(engines, tmp_path, [sp.registry] + [sp.inspect_unknown] * 10)

    assert sum(not ok for _, ok, _ in _calls(result.record)) == 7
    assert result.record["protocol_error"] == "7 rejected tool calls, past the limit of 6"


async def test_a_malformed_reply_gets_reels_repair_observation_three_times(engines, tmp_path):
    result, policy = await _shot(engines, tmp_path, [sp.registry] + ["I will search now."] * 5)

    rejections = result.record["format_rejections"]
    assert [row["retry_allowed"] for row in rejections] == [True, True, True, False]
    assert result.record["protocol_error"].startswith("format rejection budget exhausted")
    host = json.loads(policy.requests[2][-1]["content"][0]["text"])["trusted_runtime_observation"]
    assert host["name"] == "tool_call_format_rejection" and host["result"]["error"] == "invalid_tool_call_format"
    assert "instruction" in host["result"]["repair_contract"]


async def test_a_retry_needs_a_turn_below_the_cap_as_reels_rule_has_it(engines, tmp_path):
    malformed = "I will search now."

    result, _ = await _shot(engines, tmp_path, [sp.registry] + [sp.search] * 44 + [malformed, malformed])

    (last_eligible, first_ineligible) = result.record["format_rejections"]
    assert (last_eligible["assistant_turn"], last_eligible["retry_allowed"]) == (46, True)
    assert (first_ineligible["assistant_turn"], first_ineligible["retry_allowed"]) == (47, False)
    assert result.record["protocol_error"].startswith("rollout turn budget cannot accommodate a format retry")


async def test_a_reply_cut_at_its_length_is_repaired_if_malformed_and_ends_the_shot_if_valid(engines, tmp_path):
    result, policy = await _shot(engines, tmp_path, [sp.registry, sp.Cut("I will sea"), sp.Cut(sp.search)])

    (rejection,) = result.record["format_rejections"]
    assert rejection["retry_allowed"] and len(result.record["tool_calls"]) == 1
    assert result.record["protocol_error"] == "turn 3 ended by length before its call ran"


@pytest.mark.parametrize(
    ("effect", "timeline", "fallback", "role"),
    [
        ("exact_ending_state", "ending", "allow_as_reference", "keyframe of the target video at the end"),
        ("composition_anchor", "middle", "forbidden", "keyframe of the target video during the middle"),
    ],
)
async def test_a_keyframe_goes_to_h3_as_a_reference_with_its_role_in_the_prompt(
    engines, tmp_path, effect, timeline, fallback, role
):
    steps = [*sp.happy_path()[:6], sp.plan(effect=effect, timeline=timeline, fallback=fallback)]

    result, _ = await _shot(engines, tmp_path, steps)

    (clip_request,) = engines.video_engine.submissions
    assert [c["role"] for c in clip_request["conditions"]] == ["reference"]
    assert clip_request["prompt"].split("\n\n")[1].startswith(f"<Picture 1> is a {role}")
    event = result.record["host_events"][0]["observation"]
    (outcome,) = event["binding_outcomes"]
    assert (outcome["outcome"], outcome["applied_effect"]) == ("applied_as_requested", effect)


async def test_a_registry_subject_reaches_h3_by_its_label(engines, tmp_path):
    source = {
        "story_id": "fable",
        "material_library": {
            "ENTITY_1": {
                "material_id": "ENTITY_1",
                "tag": "ENTITY_1",
                "tags": ["ENTITY_1"],
                "name": "the Fox",
                "aliases": ["the Fox"],
                "description": "A lean red fox.",
                "category": "entity",
                "asset_type": "character_reference",
                "first_shot": 0,
            },
        },
    }
    seed = state_seed(story_registry(source))
    (subject,) = seed["registry_items"]
    plan = sp.plan(effect="identity_reference", timeline="timeless", subjects=(subject,))

    steps = sp.happy_path()[:6]
    steps[2] = sp.create_image(subjects=(subject,))

    await _shot(engines, tmp_path, [*steps, plan], seed=seed)

    (clip_request,) = engines.video_engine.submissions
    subject_line, image_line = clip_request["prompt"].split("\n\n")[1].splitlines()
    assert subject_line == "<Subject 1> is the Fox."
    assert image_line.startswith("<Picture 1> is a reference image for <Subject 1>")


async def test_h3_refuses_a_reference_outside_the_runs_media_directory(engines, tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.png"
    outside.write_bytes(b"png")
    renderer = H3Renderer(
        engines.models["h3"], media_dir=str(tmp_path), request_fields=lambda *_: {}, loop=asyncio.get_running_loop()
    )
    request = {"prompt": "A fox.", "seed": 1, "seconds": 5, "reference_images": [str(outside)]}

    with pytest.raises(HostInfrastructureError, match="is not a file in"):
        await asyncio.to_thread(renderer.generate, generation_key="g", request=request)
    assert engines.video_engine.submissions == []


async def test_a_refused_clip_ends_the_shot_as_an_infrastructure_failure(engines, tmp_path):
    engines.video_engine.refuse_status = 422

    result, _ = await _shot(engines, tmp_path, sp.happy_path()[:7])

    (failure,) = result.record["infrastructure_failures"]
    assert failure["tool"] == "host_runtime" and failure["phase"] == "awaiting_generation"
    assert not result.record["completed"]


async def test_an_unavailable_image_engine_is_an_infrastructure_failure(engines, tmp_path):
    engines.image_engine.close()

    result, _ = await _shot(engines, tmp_path, sp.happy_path()[:3])

    (failure,) = result.record["infrastructure_failures"]
    assert failure["tool"] == "generate_image"
    last = result.record["tool_calls"][-1]["result"]
    assert last == {"ok": False, "error": "infrastructure_failure", "message": failure["message"]}


async def test_the_next_shot_starts_from_the_carry_with_the_tail_frame_and_the_memory(engines, tmp_path):
    first, _ = await _shot(engines, tmp_path, sp.happy_path())
    seed = inherit_online_state(state_seed(), first.carry)

    second, policy = await _shot(engines, tmp_path, [sp.registry], index=1, seed=seed)

    assert second.record["initial_state_sha256"] == first.record["final_state_sha256"]
    assert second.record["initial_memory_ids"] == ["memory_000001"] and seed["memory_counter_floor"] == 1
    (sequence,) = sp.Observed(policy.requests[-1]).registry["sequence_context"]
    assert sequence["evidence_id"].startswith("tail_")


def _sha256(condition: dict) -> str:
    with open(condition["uri"].removeprefix("file://"), "rb") as image:
        return hashlib.sha256(image.read()).hexdigest()


def _representation_sha256(record: dict) -> str:
    return record["representations"][record["default_representation_id"]]["sha256"].removeprefix("sha256:")


async def _window(engines, tmp_path, steps, shots: int, *, seed: dict | None = None, episode: str = "episode"):
    """``shots`` shots of one story through ``play_window``, each from ``seed`` (a fresh one if None), as a row gives
    them."""
    policy = sp.ScriptedPolicy(steps)
    specs = [
        ({"shot_index": n, "episode_position": n, "shot_requirement": f"{REQUEST} {n}"}, seed or state_seed())
        for n in range(shots)
    ]
    played = await play_window(
        specs,
        chat=policy,
        models=engines.models,
        media_dir=str(tmp_path),
        episode_dir=tmp_path / "reel" / episode,
        story_id="fable",
        episode_id=episode,
    )
    return played, policy


OPENING = ("exact_opening_state", "opening")
REFERENCE = ("identity_reference", "timeless")


def _keyframes(submission: dict) -> list[tuple[int, str]]:
    return [(c["frame_index"], _sha256(c)) for c in submission["conditions"] if c["role"] == "keyframe"]


def _first_frame_definitions(submission: dict) -> list[str]:
    """The images the prompt defines as the clip's first frame, by content."""
    references = [_sha256(c) for c in submission["conditions"] if c["role"] == "reference"]
    definitions = submission["prompt"].split("\n\n")[1].splitlines()
    first = "is the first frame of the target video."
    return [references[n] for n, line in enumerate(definitions) if line == f"<Picture {n + 1}> {first}"]


@pytest.mark.parametrize(
    "tail, memory, opens_on",
    [
        (OPENING, REFERENCE, "tail"),
        (REFERENCE, OPENING, "memory"),
        (REFERENCE, REFERENCE, None),
        (None, REFERENCE, None),
    ],
    ids=["tail", "picture", "tail-as-reference", "no-tail"],
)
async def test_each_shot_of_a_window_opens_on_the_image_its_plan_binds_as_the_opening_frame(
    engines, tmp_path, tail, memory, opens_on
):
    (first, second), _ = await _window(engines, tmp_path, sp.happy_path() + sp.later_shot(tail=tail, memory=memory), 2)

    opening, following = engines.video_engine.submissions
    (created,) = _first_frame_definitions(opening)
    assert _keyframes(opening) == [(0, created)]
    (carried,), (stored,) = first.carry["previous_evidence"].values(), first.carry["memory_bank"].values()
    expected = {"tail": carried, "memory": stored}.get(opens_on)
    keyframes = [(0, _representation_sha256(expected))] if expected else []
    assert _keyframes(following) == keyframes
    assert _first_frame_definitions(following) == [sha for _, sha in keyframes]
    (generation,) = second.record["miles"]["host"]["generations"].values()
    receipt = generation["compilation"]["compilation_receipt"]
    applied = [
        row["binding_id"] for row in receipt["binding_outcomes"] if row["applied_effect"] == "exact_opening_state"
    ]
    path = following["conditions"][0]["uri"].removeprefix("file://")
    keyframe = [{"binding_id": binding, "content_path": path} for binding in applied]
    assert ([receipt["first_frame_keyframe"]] if "first_frame_keyframe" in receipt else []) == keyframe


async def test_a_single_shot_opens_on_the_image_its_plan_binds_as_the_opening_frame(engines, tmp_path):
    (fresh,), _ = await _window(engines, tmp_path, sp.happy_path(), 1)
    seed = inherit_online_state(state_seed(), fresh.carry)

    (seeded,), _ = await _window(engines, tmp_path, sp.later_shot(), 1, seed=seed, episode="seeded")
    (unbound,), _ = await _window(engines, tmp_path, sp.later_shot(tail=None), 1, seed=seed, episode="unbound")

    (carried,) = fresh.carry["previous_evidence"].values()
    created = _first_frame_definitions(engines.video_engine.submissions[0])
    expected = [created, [_representation_sha256(carried)], []]
    assert [[sha for _, sha in _keyframes(s)] for s in engines.video_engine.submissions] == expected
    assert [_first_frame_definitions(s) for s in engines.video_engine.submissions] == expected
    for shot, keyframes in zip((fresh, seeded, unbound), expected, strict=True):
        (generation,) = shot.record["miles"]["host"]["generations"].values()
        assert ("first_frame_keyframe" in generation["compilation"]["compilation_receipt"]) is bool(keyframes)


async def test_each_reference_is_defined_under_the_picture_label_h3_gives_it(engines, tmp_path):
    (first, second), _ = await _window(engines, tmp_path, sp.happy_path() + sp.later_shot(), 2)

    following = engines.video_engine.submissions[1]
    references = [_sha256(c) for c in following["conditions"] if c["role"] == "reference"]
    tail_line, memory_line = following["prompt"].split("\n\n")[1].splitlines()
    assert tail_line == "<Picture 1> is the first frame of the target video."
    assert memory_line.startswith("<Picture 2> is a reference image") and "<Image" not in following["prompt"]
    ((tail,), (memory,)) = first.carry["previous_evidence"].values(), first.carry["memory_bank"].values()
    assert references == [_representation_sha256(tail), _representation_sha256(memory)]


async def test_a_policy_failure_does_not_shorten_the_window_and_the_carry_passes_through_it(engines, tmp_path):
    steps = sp.happy_path() + ["I will search now."] * 4 + [sp.registry]

    shots, policy = await _window(engines, tmp_path, steps, 3)

    first, failed, last = (shot.record for shot in shots)
    assert first["completed"] and failed["protocol_error"].startswith("format rejection budget exhausted")
    assert _calls(last) == [("view_material_registry", True, None)]
    assert last["initial_memory_ids"] == failed["final_memory_ids"] == ["memory_000001"]
    assert failed["initial_state_sha256"] == first["final_state_sha256"]
    assert last["initial_state_sha256"] == failed["final_state_sha256"]
    openings = [request for request in policy.requests if len(request) == 2]
    assert [request[1]["content"] for request in openings] == [f"{REQUEST} {n}" for n in range(3)]
