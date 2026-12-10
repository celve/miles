"""LIN-3507's single-shot rows as REEL episodes, single shots and 4-shot windows, each with the material registry REEL
builds from its story's plan."""

import json

import pytest
from examples.reel.paths import ROOT_ENV_VAR, reel_root

if reel_root() is None:
    pytest.skip(f"needs REEL's checkout: set {ROOT_ENV_VAR}", allow_module_level=True)

from examples.reel.agent import episode_shots
from examples.reel.prepare_data import convert, reel_row, window_rows
from examples.reel.reel_bridge import decode_state_seed

REQUEST = "A red fox runs through deep snow at dawn. No spoken dialogue."
ROW = {
    "messages": [{"role": "user", "content": REQUEST}],
    "metadata": {"story_id": "fox", "source": "aesop-townsend", "shot_index": 2, "split": "train", "request": REQUEST},
}
PLAN = {
    "story_id": "fox",
    "materials": [
        {"tag": "ENTITY_1", "category": "entity", "aliases": ["the Fox"], "description": "A lean red fox."},
        {"tag": "SCENE_1", "category": "scene", "aliases": ["the field"], "description": "A snowy field at dawn."},
        {"tag": "OBJECT_1", "category": "object", "aliases": ["the trap"], "description": "A rusted iron trap."},
    ],
    "shots": [
        {"shot_index": 1, "active_material_tags": ["SCENE_1"]},
        {"shot_index": 2, "active_material_tags": ["ENTITY_1", "SCENE_1"]},
        {"shot_index": 3, "active_material_tags": ["OBJECT_1"]},
    ],
}


def test_a_row_starts_with_the_materials_its_story_has_shown_by_then():
    row = reel_row(ROW, PLAN)

    assert row["messages"] == ROW["messages"] and row["metadata"]["split"] == "train"
    reel = row["metadata"]["reel"]
    assert (reel["episode_id"], reel["story_id"], reel["shot_index"]) == ("fox/2", "fox", 2)
    seed = decode_state_seed(reel)
    registry = seed["registry_items"]
    assert sorted(registry) == ["subject_entity_1", "subject_scene_1"]
    fox = registry["subject_entity_1"]
    assert (fox["description"], fox["semantic_roles"]) == ("A lean red fox.", ["identity", "appearance", "wardrobe"])
    assert seed["memory_bank"] == seed["uploaded_evidence"] == seed["previous_evidence"] == {}
    assert seed["visual_creation_budget"] == 2 and seed["max_image_reference_inputs"] == 4


def test_a_row_whose_turn_is_not_its_request_or_whose_plan_is_another_storys_is_refused():
    with pytest.raises(ValueError, match="fox/2"):
        reel_row({**ROW, "messages": [{"role": "user", "content": "something else"}]}, PLAN)
    with pytest.raises(ValueError, match="not row fox's"):
        reel_row(ROW, {**PLAN, "story_id": "hare"})


def test_only_lin3507s_published_plans_and_rows_convert(tmp_path):
    (tmp_path / "expand" / "plans").mkdir(parents=True)
    (tmp_path / "expand" / "plans" / "fox.json").write_text(json.dumps(PLAN))

    with pytest.raises(ValueError, match="is not LIN-3507's plans"):
        convert(tmp_path, tmp_path / "out")


def _tale(shots: int) -> tuple[list[dict], dict]:
    """A story of ``shots`` shots whose n-th shot first shows material n."""
    rows = [
        {
            "messages": [{"role": "user", "content": f"Shot {n}."}],
            "metadata": {
                "story_id": "tale",
                "source": "andersen",
                "shot_index": n,
                "split": "heldout",
                "request": f"Shot {n}.",
            },
        }
        for n in range(1, shots + 1)
    ]
    plan = {
        "story_id": "tale",
        "materials": [
            {"tag": f"OBJECT_{n}", "category": "object", "aliases": [f"thing {n}"], "description": f"Thing {n}."}
            for n in range(1, shots + 1)
        ],
        "shots": [{"shot_index": n, "active_material_tags": [f"OBJECT_{n}"]} for n in range(1, shots + 1)],
    }
    return rows, plan


def test_a_five_shot_story_gives_reels_two_four_shot_windows_each_with_the_whole_windows_materials():
    rows, plan = _tale(5)

    first, second = window_rows(list(reversed(rows)), plan)

    assert [w["metadata"]["shot_indices"] for w in (first, second)] == [[1, 2, 3, 4], [2, 3, 4, 5]]
    assert second["messages"] == rows[1]["messages"] and second["metadata"]["split"] == "heldout"
    reel = second["metadata"]["reel"]
    assert (reel["episode_id"], reel["window_start"]) == ("tale:multi:start:0001:k:04", 1)
    specs = reel["shot_specs"]
    assert [s["episode_position"] for s in specs] == [0, 1, 2, 3]
    assert [s["inherit_memory_bank_from_previous_rollout_shot"] for s in specs] == [False, True, True, True]
    shots = episode_shots(reel, second["messages"], second["metadata"])
    assert [spec for spec, _ in shots] == [
        {"shot_index": n, "episode_position": n - 2, "shot_requirement": f"Shot {n}."} for n in range(2, 6)
    ]
    registry = shots[0][1]["registry_items"]
    assert sorted(registry) == [f"subject_object_{n}" for n in range(1, 6)]


def test_a_story_shorter_than_a_window_gives_none():
    assert window_rows(*_tale(3)) == []
