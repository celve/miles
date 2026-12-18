"""``run``, the agent function Miles calls, through a session's chat endpoint: the trajectory it hands the reward."""

import json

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
            reply, finish_reason, usage = await state["policy"](body["messages"])
        except agent.ChatRefused as refused:
            return JSONResponse(status_code=400, content={"detail": str(refused)})
        return {"choices": [{"message": reply, "finish_reason": finish_reason}], "usage": usage}

    server = UvicornThreadServer(app, host="127.0.0.1", port=find_available_port(27000))
    server.start()
    yield server, state
    server.stop()


async def _run(session, engines, steps, *, metadata=None):
    server, state = session
    state["policy"] = sp.ScriptedPolicy(steps)
    return await agent.run(
        base_url=f"{server.url}/sessions/sess-7",
        prompt=[{"role": "user", "content": REQUEST}],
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
