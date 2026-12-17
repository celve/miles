"""``run``, the agent function Miles calls, through a session's chat endpoint: the trajectory it hands the reward."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from examples.reel.paths import ROOT_ENV_VAR, reel_root
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from tests.ci.ci_register import register_cpu_ci

if reel_root() is None:
    pytest.skip(f"needs REEL's checkout: set {ROOT_ENV_VAR}", allow_module_level=True)

from examples.reel import agent

from miles.rollout.agentic.errors import InfraAbort
from miles.utils.http_utils import find_available_port
from miles.utils.media_refs import SHARED_MEDIA_DIR_ENV_VAR
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer

from . import scripted_policy as sp

register_cpu_ci(est_time=30, suite="stage-b-cpu", labels=["rollout"])

REQUEST = "A red fox runs through deep snow at dawn. No spoken dialogue."


@pytest.fixture
def session():
    """A session server stand-in: each chat request is answered by the policy its test installs."""
    app = FastAPI()
    state = {"policy": None, "bodies": []}

    @app.post("/sessions/{session_id}/v1/chat/completions")
    async def chat(session_id: str, request: Request):
        body = await request.json()
        state["bodies"].append(body)
        try:
            reply, finish_reason, usage, response_id = await state["policy"](body["messages"])
        except agent.ChatRefused as refused:
            return JSONResponse(status_code=400, content={"detail": str(refused)})
        return {"id": response_id, "choices": [{"message": reply, "finish_reason": finish_reason}], "usage": usage}

    server = UvicornThreadServer(app, host="127.0.0.1", port=find_available_port(27000))
    server.start()
    yield server, state
    server.stop()


async def _run(session, engines, steps, *, metadata=None, request=REQUEST):
    server, state = session
    state["policy"] = sp.ScriptedPolicy(steps)
    return await agent.run(
        base_url=f"{server.url}/sessions/sess-7",
        prompt=[{"role": "user", "content": request}],
        request_kwargs={"temperature": 0.7, "max_tokens": 4096},
        metadata=metadata or {"reel": {"story_id": "fable", "shot_index": 3}},
        models=engines.models,
    )


async def test_run_hands_the_reward_reels_trajectory(session, engines, tmp_path, monkeypatch):
    monkeypatch.setenv(SHARED_MEDIA_DIR_ENV_VAR, str(tmp_path / "media"))
    monkeypatch.setenv(agent.RECORD_DIR_ENV_VAR, str(tmp_path / "records"))

    result = await _run(session, engines, sp.happy_path())

    path = result["reel_trajectory_path"]
    assert path == str(tmp_path / "records" / "sess-7.json")
    trajectory = json.loads(open(path).read())
    assert trajectory["schema_version"] == "storymem.memory-policy.rl-rollout.v2"
    assert (trajectory["mode"], trajectory["expected_shots"], trajectory["completed_shots"]) == ("single", 1, 1)
    assert (
        trajectory["tool_schema_sha256"] == "sha256:e336f5646468693aac6318684b4c86a0563ee4852d4005955ac317f060da8a34"
    )
    (shot,) = trajectory["shots"]
    assert (shot["shot_index"], shot["shot_requirement"], shot["completed"]) == (3, REQUEST, True)
    assert (
        trajectory["shot_video_paths"] == [shot["output_video_path"]] == [str(tmp_path / "records/sess-7/shot_3.mp4")]
    )
    (media_trajectory,) = (tmp_path / "media" / "reel").glob("*/trajectory.json")
    (clip,) = json.loads(media_trajectory.read_text())["shot_video_paths"]
    assert (
        clip.startswith(str(tmp_path / "media"))
        and open(clip, "rb").read() == open(shot["output_video_path"], "rb").read()
    )
    assert result["reel"]["completed"] and result["agent_metrics"]["total_tool_time"] >= 0
    _, state = session
    assert "tools" not in state["bodies"][0] and state["bodies"][0]["max_tokens"] == 4096


async def test_an_infrastructure_failure_drops_the_sample_after_writing_its_trajectory(
    session, engines, tmp_path, monkeypatch
):
    monkeypatch.setenv(SHARED_MEDIA_DIR_ENV_VAR, str(tmp_path / "media"))
    engines.video_engine.refuse_status = 422

    with pytest.raises(InfraAbort) as aborted:
        await _run(session, engines, sp.happy_path())

    assert aborted.value.exit_status == "ReelInfrastructure"
    (trajectory_path,) = (tmp_path / "media" / "reel").glob("*/trajectory.json")
    assert json.loads(trajectory_path.read_text())["infrastructure_failures"][0]["tool"] == "host_runtime"


async def test_a_row_carries_its_state_seed_in_reels_canonical_form(session, engines, tmp_path, monkeypatch):
    monkeypatch.setenv(SHARED_MEDIA_DIR_ENV_VAR, str(tmp_path / "media"))
    seed = {**agent.state_seed(), "visual_creation_budget": 0}
    encoded = agent.canonical_json(seed)
    metadata = {"reel": {"state_seed": encoded, "state_seed_sha256": agent.sha256_text(encoded)}}

    result = await _run(session, engines, [sp.registry, sp.create_image()], metadata=metadata)

    trajectory = json.loads(open(result["reel_trajectory_path"]).read())
    assert trajectory["shots"][0]["tool_calls"][-1]["result"]["error"] == "creation_budget_exhausted"
    with pytest.raises(ValueError, match="hash mismatch"):
        await _run(session, engines, [], metadata={"reel": {"state_seed": encoded, "state_seed_sha256": "sha256:0"}})


def _window(*requests: str) -> dict:
    """A window row's ``reel`` entry as ``prepare_data`` writes it: one spec per shot, each with the window's seed."""
    seed = agent.canonical_json(agent.state_seed())
    specs = [
        {
            "shot_index": index,
            "shot_requirement": text,
            "state_seed": seed,
            "state_seed_sha256": agent.sha256_text(seed),
        }
        for index, text in enumerate(requests, start=2)
    ]
    return {"episode_id": "fable:multi:start:0001:k:04", "story_id": "fable", "shot_specs": specs}


def _reels_check(trajectory_path: str, mode: str, tmp_path) -> dict:
    oracle, out = Path(__file__).with_name("reel_oracle.py"), tmp_path / "check.json"
    run = subprocess.run(
        [sys.executable, "-I", str(oracle), str(reel_root()), str(out), trajectory_path, mode],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    return json.loads(out.read_text())


async def test_a_window_is_one_multi_shot_trajectory_reels_reward_accepts(session, engines, tmp_path, monkeypatch):
    monkeypatch.setenv(SHARED_MEDIA_DIR_ENV_VAR, str(tmp_path / "media"))
    requests = [f"{REQUEST} Shot {n}." for n in range(1, 5)]
    steps = sp.happy_path() + sp.later_shot() * 3

    result = await _run(session, engines, steps, metadata={"reel": _window(*requests)}, request=requests[0])

    trajectory = json.loads(open(result["reel_trajectory_path"]).read())
    assert (trajectory["mode"], trajectory["expected_shots"], trajectory["completed_shots"]) == ("multi", 4, 4)
    shots = trajectory["shots"]
    assert [(s["shot_index"], s["episode_position"], s["shot_requirement"]) for s in shots] == [
        (n + 2, n, text) for n, text in enumerate(requests)
    ]
    assert [s["initial_memory_ids"] for s in shots] == [[]] + [["memory_000001"]] * 3
    assert trajectory["shot_video_paths"] == [s["output_video_path"] for s in shots]
    assert [row["shot_index"] for row in result["reel"]["shots"]] == [2, 3, 4, 5]
    _, state = session
    openings = [body["messages"] for body in state["bodies"] if len(body["messages"]) == 2]
    assert [[m["role"] for m in opening] for opening in openings] == [["system", "user"]] * 4
    assert [opening[1]["content"] for opening in openings] == requests
    ids = [s["miles"]["response_ids"] for s in shots]
    assert [len(row) for row in ids] == [12, 8, 8, 8] and ids[1][0] == "chatcmpl-13"
    assert _reels_check(result["reel_trajectory_path"], "multi", tmp_path) == {"mode": "multi", "shots": 4}


async def test_reels_reward_refuses_a_window_whose_memory_was_not_carried(session, engines, tmp_path, monkeypatch):
    monkeypatch.setenv(SHARED_MEDIA_DIR_ENV_VAR, str(tmp_path / "media"))
    result = await _run(session, engines, sp.happy_path() + [sp.registry], metadata={"reel": _window("A.", "B.")})
    path = Path(result["reel_trajectory_path"])
    trajectory = json.loads(path.read_text())
    trajectory["shots"][1]["initial_memory_ids"] = []
    path.write_text(json.dumps(trajectory))

    check = _reels_check(str(path), "multi", tmp_path)

    assert "memory state was not carried exactly" in check["raises"]


async def test_an_infrastructure_failure_ends_the_window_and_drops_it(session, engines, tmp_path, monkeypatch):
    monkeypatch.setenv(SHARED_MEDIA_DIR_ENV_VAR, str(tmp_path / "media"))
    engines.video_engine.refuse_status = 422

    with pytest.raises(InfraAbort):
        await _run(session, engines, sp.happy_path() + sp.later_shot(), metadata={"reel": _window("A.", "B.")})

    (trajectory_path,) = (tmp_path / "media" / "reel").glob("*/trajectory.json")
    trajectory = json.loads(trajectory_path.read_text())
    assert (trajectory["mode"], trajectory["expected_shots"], len(trajectory["shots"])) == ("multi", 2, 1)
