"""The CUA RL agent function: the fold window it trains at, and what it refuses to score."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from examples.experimental.cua_eval.osworld import rl_agent  # noqa: E402
from miles.rollout.agentic.agent_function import InfraAbort  # noqa: E402


def _run_args(**overrides):
    defaults = dict(
        model="qwen3.8-27b",
        max_tokens=32768,
        top_p=0.9,
        temperature=0.0,
        action_space="pyautogui",
        observation_type="screenshot",
        coord="relative",
        add_thought_prefix=False,
        history_n=5,
        image_max=10,
        fold_size=5,
        enable_thinking=True,
        path_to_vm=None,
        provider_name="agentenv",
        region=None,
        screen_width=1920,
        screen_height=1080,
        headless=True,
        enable_proxy=False,
        client_password="",
        max_steps=100,
    )
    return argparse.Namespace(**{**defaults, **overrides})


def test_harness_argv_trains_at_ten_five(monkeypatch):
    for name in (
        "CUA_RL_IMAGE_MAX",
        "CUA_RL_FOLD_SIZE",
        "CUA_RL_MAX_STEPS",
        "CUA_RL_MODEL",
        "CUA_RL_ENABLE_THINKING",
    ):
        monkeypatch.delenv(name, raising=False)
    argv = rl_agent._harness_argv()
    assert argv[argv.index("--image_max") + 1] == "10"
    assert argv[argv.index("--fold_size") + 1] == "5"
    assert argv[argv.index("--max_steps") + 1] == "100"
    assert "--enable_thinking" in argv and "--headless" in argv
    assert argv[argv.index("--provider_name") + 1] == "agentenv"


def test_harness_argv_is_overridable(monkeypatch):
    monkeypatch.setenv("CUA_RL_IMAGE_MAX", "20")
    monkeypatch.setenv("CUA_RL_FOLD_SIZE", "10")
    argv = rl_agent._harness_argv()
    assert argv[argv.index("--image_max") + 1] == "20"
    assert argv[argv.index("--fold_size") + 1] == "10"


def test_harness_argv_disables_thinking_via_env(monkeypatch):
    assert "CUA_RL_ENABLE_THINKING" in rl_agent.WORKER_ENV
    monkeypatch.setenv("CUA_RL_ENABLE_THINKING", "0")
    assert "--enable_thinking" not in rl_agent._harness_argv()
    monkeypatch.setenv("CUA_RL_ENABLE_THINKING", "false")
    assert "--enable_thinking" not in rl_agent._harness_argv()
    monkeypatch.setenv("CUA_RL_ENABLE_THINKING", "1")
    assert "--enable_thinking" in rl_agent._harness_argv()
    monkeypatch.setenv("CUA_RL_ENABLE_THINKING", "maybe")
    with pytest.raises(ValueError, match="CUA_RL_ENABLE_THINKING"):
        rl_agent._harness_argv()


def test_agent_kwargs_take_the_fold_window_from_upstream():
    kwargs = rl_agent._agent_kwargs(_run_args(), "http://s/v1", {})
    assert (kwargs["image_max"], kwargs["fold_size"]) == (10, 5)
    assert kwargs["coordinate_type"] == "relative"
    assert kwargs["base_url"] == "http://s/v1"
    assert kwargs["enable_thinking"] is True


def test_trainer_sampling_wins_over_the_harness():
    kwargs = rl_agent._agent_kwargs(_run_args(temperature=0.0), "http://s/v1", {"temperature": 1.0, "top_p": 0.95})
    assert kwargs["temperature"] == 1.0
    assert kwargs["top_p"] == 0.95


def test_env_kwargs_describe_an_agentenv_desktop():
    env_kwargs = rl_agent._env_kwargs(_run_args())
    assert env_kwargs["provider_name"] == "agentenv"
    assert env_kwargs["screen_size"] == (1920, 1080)
    assert env_kwargs["require_a11y_tree"] is False
    assert env_kwargs["headless"] is True


def test_load_example_reads_the_materialized_task(tmp_path, monkeypatch):
    task = {"id": "abc", "instruction": "do the thing"}
    path = tmp_path / "examples" / "cuagym" / "abc.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(task))
    monkeypatch.setenv("CUA_RL_TASKS_DIR", str(tmp_path))
    assert rl_agent._load_example({"task_id": "abc", "source": "cuagym"}) == task


def test_a_missing_task_is_an_infra_abort(tmp_path, monkeypatch):
    monkeypatch.setenv("CUA_RL_TASKS_DIR", str(tmp_path))
    with pytest.raises(InfraAbort):
        rl_agent._load_example({"task_id": "nope", "source": "cuagym"})


def _stub_episode(monkeypatch, result):
    monkeypatch.setattr(rl_agent, "_prepare_process", lambda: Path("/nonexistent"))
    monkeypatch.setattr(rl_agent, "_upstream_run_args", lambda _osworld: _run_args())
    monkeypatch.setattr(rl_agent, "_run_episode", lambda *a, **k: result)


def test_a_scored_episode_returns_its_reward(monkeypatch):
    _stub_episode(monkeypatch, {"scores": [0.75], "steps": 31})
    out = asyncio.run(rl_agent.run("http://session", metadata={"example": {"id": "t", "instruction": "i"}}))
    assert out[rl_agent.REWARD_KEY] == 0.75
    assert out["cua_steps"] == 31


def test_an_ungraded_episode_is_discarded_not_scored_negative(monkeypatch):
    """cua_rl_reward's -1.0 means the grader broke; fed in as a reward it would train avoidance."""
    _stub_episode(monkeypatch, {"scores": [rl_agent.UNGRADED], "steps": 12})
    with pytest.raises(InfraAbort):
        asyncio.run(rl_agent.run("http://session", metadata={"example": {"id": "t", "instruction": "i"}}))


def test_an_episode_with_no_score_at_all_is_discarded(monkeypatch):
    _stub_episode(monkeypatch, {"scores": [], "steps": 4})
    with pytest.raises(InfraAbort):
        asyncio.run(rl_agent.run("http://session", metadata={"example": {"id": "t", "instruction": "i"}}))


def test_a_zero_is_a_real_score_and_is_kept(monkeypatch):
    _stub_episode(monkeypatch, {"scores": [0.0], "steps": 100})
    out = asyncio.run(rl_agent.run("http://session", metadata={"example": {"id": "t", "instruction": "i"}}))
    assert out[rl_agent.REWARD_KEY] == 0.0


def test_the_desktop_cap_defaults_and_is_overridable(monkeypatch):
    monkeypatch.delenv("CUA_RL_MAX_DESKTOPS", raising=False)
    assert rl_agent._max_desktops() == 16
    monkeypatch.setenv("CUA_RL_MAX_DESKTOPS", "8")
    assert rl_agent._max_desktops() == 8


def test_an_episode_holds_a_desktop_slot(monkeypatch):
    """Without the semaphore a GRPO group asks AgentENV for every rollout's desktop at once."""
    held = {}
    _stub_episode(monkeypatch, {"scores": [1.0], "steps": 2})
    real = rl_agent.rollout_semaphore

    def spy(name, limit):
        held["name"], held["limit"] = name, limit
        return real(name, limit)

    monkeypatch.setattr(rl_agent, "rollout_semaphore", spy)
    monkeypatch.setenv("CUA_RL_MAX_DESKTOPS", "3")
    asyncio.run(rl_agent.run("http://session", metadata={"example": {"id": "t", "instruction": "i"}}))
    assert (held["name"], held["limit"]) == (rl_agent._DESKTOP_SLOTS, 3)


def test_the_training_run_accepts_the_agentenv_provider(monkeypatch):
    """Upstream's parser has a fixed provider list; without this patch every episode is discarded."""
    from examples.experimental.cua_eval.osworld.run_qwen import allow_agentenv_choice

    monkeypatch.setattr(argparse.ArgumentParser, "add_argument", argparse.ArgumentParser.add_argument)
    allow_agentenv_choice()
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider_name", choices=["docker", "aws"], default="docker")
    assert parser.parse_args(["--provider_name", "agentenv"]).provider_name == "agentenv"


def _rm_args():
    return argparse.Namespace(custom_rm_path=f"{rl_agent.__name__}.reward_func")


def test_the_framework_scores_a_folded_episode_through_reward_func(monkeypatch):
    """batched_async_rm awaits (args, samples) for the leaves one folded episode becomes."""
    from miles.rollout import rm_hub

    leaves = [argparse.Namespace(metadata={rl_agent.REWARD_KEY: 1.0}, reward_spec=None) for _ in range(3)]
    monkeypatch.setattr(rm_hub, "_spec_custom_rm_path", lambda sample: None)
    monkeypatch.setattr(rm_hub, "compute_custom_function_config", lambda args, path: args)
    assert asyncio.run(rm_hub.batched_async_rm(_rm_args(), leaves)) == [1.0, 1.0, 1.0]


def test_reward_func_scores_one_sample_and_defaults_to_zero():
    sample = argparse.Namespace(metadata={rl_agent.REWARD_KEY: 0.5})
    assert asyncio.run(rl_agent.reward_func(None, sample)) == 0.5
    assert asyncio.run(rl_agent.reward_func(None, argparse.Namespace(metadata={}))) == 0.0


def test_the_session_url_gains_exactly_one_v1_suffix(monkeypatch):
    seen = {}
    monkeypatch.setattr(rl_agent, "_prepare_process", lambda: Path("/nonexistent"))
    monkeypatch.setattr(rl_agent, "_upstream_run_args", lambda _osworld: _run_args())

    def capture(_example, _run_args, session_url, _sampling):
        seen["url"] = session_url
        return {"scores": [1.0], "steps": 1}

    monkeypatch.setattr(rl_agent, "_run_episode", capture)
    asyncio.run(rl_agent.run("http://host:9/sessions/x", metadata={"example": {"id": "t", "instruction": "i"}}))
    assert seen["url"] == "http://host:9/sessions/x/v1"


def test_cua_rl_launcher_supports_multistep_scaled_overrides():
    """Scaled continuous runs override prompt data, save cadence, oversampling, and server worker count."""
    from examples.experimental.cua_eval.osworld import run_cua_rl_qwen3_8_27b as launcher

    default_args = launcher.ScriptArgs(arm="B", round_index=1)
    default_cli = launcher._build_train_args(default_args)
    assert "--save-interval 1 " in default_cli
    assert "--over-sampling-batch-size 4 " in default_cli
    assert "--rollout-batch-size 32 " in default_cli
    assert "--session-server-workers 32 " in default_cli
    assert "--prompt-data /root/rows/armB.round1.jsonl " in default_cli

    scaled_args = launcher.ScriptArgs(
        arm="B",
        round_index=1,
        run_id="cua-rl-scaled-armB",
        prompt_data_path="/scratch/lin4168/rows/armB.5050.jsonl",
        num_rollout=25,
        rollout_batch_size=16,
        n_samples_per_prompt=4,
        global_batch_size=64,
        max_desktops=64,
        save_interval=5,
        over_sampling_batch_size=4,
        session_server_workers=64,
        session_server_port=30010,
        sglang_router_port=31010,
    )
    scaled_cli = launcher._build_train_args(scaled_args)
    assert "--prompt-data /scratch/lin4168/rows/armB.5050.jsonl " in scaled_cli
    assert "--num-rollout 25 " in scaled_cli
    assert "--rollout-batch-size 16 " in scaled_cli
    assert "--global-batch-size 64 " in scaled_cli
    assert "--num-steps-per-rollout 1 " in scaled_cli
    assert "--save-interval 5 " in scaled_cli
    assert "--over-sampling-batch-size 4 " in scaled_cli
    assert "--session-server-workers 64 " in scaled_cli
    assert "--session-server-port 30010 " in scaled_cli
    assert "--sglang-router-port 31010 " in scaled_cli
    assert launcher._extra_env_vars(scaled_args)["CUA_RL_MAX_DESKTOPS"] == "64"


def test_cua_rl_launcher_supports_thinking_off_override():
    from examples.experimental.cua_eval.osworld import run_cua_rl_qwen3_8_27b as launcher

    default_args = launcher.ScriptArgs(arm="B", round_index=1)
    assert "--apply-chat-template-kwargs" not in launcher._build_train_args(default_args)
    assert launcher._extra_env_vars(default_args)["CUA_RL_ENABLE_THINKING"] == "1"

    nothink_args = launcher.ScriptArgs(arm="B", round_index=1, enable_thinking=False)
    nothink_cli = launcher._build_train_args(nothink_args)
    assert """--apply-chat-template-kwargs '{"enable_thinking": false}' """ in nothink_cli
    assert launcher._extra_env_vars(nothink_args)["CUA_RL_ENABLE_THINKING"] == "0"


@pytest.mark.parametrize("runner", ["training", "evaluation"])
@pytest.mark.parametrize(
    "actions, pause, expected_commands",
    [
        (['pyautogui.typewrite("a")', 'pyautogui.press("enter")'] * 206, 0, 1),
        (['pyautogui.press("enter")'] * 610, 0, 2),
        (['pyautogui.press("enter")'] * 3, 0.25, 1),
        (['pyautogui.press("enter")', 'pyautogui.typewrite("a\\\\b\\"!{}")', 'pyautogui.press("enter")'], 0, 1),
        (["pyautogui.click()", "WAIT", 'pyautogui.hotkey("ctrl", "s")', "DONE", "pyautogui.click()"], 0.25, 2),
        (['pyautogui.typewrite("a")', "FAIL"], 0, 1),
        (["WAIT"], 0, 0),
    ],
)
def test_episode_observes_only_the_final_action(monkeypatch, runner, actions, pause, expected_commands):
    import ast
    import time
    from types import SimpleNamespace

    commands, steps, screenshots, sleeps = [], [], [], []

    monkeypatch.setattr(time, "sleep", sleeps.append)

    class Agent:
        def __init__(self, **kwargs):
            pass

        def reset(self, *, vm_ip):
            self.vm_ip = vm_ip

        def predict(self, instruction, obs):
            assert self.vm_ip == "guest"
            return "reply", actions

    class Env:
        vm_ip = "guest"

        def __init__(self, **kwargs):
            self.controller = SimpleNamespace(execute_python_command=commands.append)

        def reset(self, task_config):
            return {}

        def evaluate(self):
            return 0

        def step(self, action, pause):
            steps.append(action)
            if action not in ("FAIL", "DONE", "WAIT"):
                self.controller.execute_python_command(action)
            screenshots.append(len(commands))
            return {"screenshot": b"step"}, 0, action in ("DONE", "FAIL"), {}

        def close(self):
            pass

    def run_one(agent, env, example, limit, instruction, args, directory, scores):
        agent.reset(vm_ip="guest")
        response, predicted = agent.predict(instruction, {})
        assert response == "reply"
        for action in predicted:
            _, _, done, _ = env.step(action, args.sleep_after_execution)
            if done:
                break

    monkeypatch.setitem(sys.modules, "mm_agents.qwen", SimpleNamespace(QwenAgent=Agent))
    monkeypatch.setitem(sys.modules, "desktop_env.desktop_env", SimpleNamespace(DesktopEnv=Env))
    monkeypatch.setitem(sys.modules, "lib_run_single", SimpleNamespace(run_single_example=run_one))
    args = _run_args(sleep_after_execution=pause, max_steps=1)
    if runner == "training":
        monkeypatch.setenv("CUA_RL_EVAL_SETTLE_SECONDS", "0")
        result = rl_agent._run_episode({"instruction": "type"}, args, "http://local", {})
        assert result["last_turn"]["response"] == "reply"
        assert sleeps.pop() == 0
    else:
        import runpy

        from examples.experimental.cua_eval.osworld import provider, rl_pools, run_qwen

        def run_worker(path, run_name):
            import lib_run_single

            agent = Agent()
            for _ in range(2):
                commands.clear()
                steps.clear()
                screenshots.clear()
                sleeps.clear()
                lib_run_single.run_single_example(agent, Env(), {}, 1, "type", args, "out", [])
                assert screenshots == [expected_commands]

        monkeypatch.setattr(sys, "path", sys.path.copy())
        monkeypatch.setattr(sys, "argv", ["run_qwen"])
        monkeypatch.setenv("OSWORLD_RECORDING_UPDATE", "off")
        monkeypatch.setenv("OSWORLD_DIR", str(Path.cwd()))
        monkeypatch.setattr(run_qwen.multiprocessing, "set_start_method", lambda *a, **kw: None)
        for module, name in [(provider, "install"), (rl_pools, "install"), (run_qwen, "record_usage")]:
            monkeypatch.setattr(module, name, lambda *a: None)
        for name in ("pin_thinking", "replay_reasoning_separately", "support_non_ascii_typing", "allow_agentenv_choice"):
            monkeypatch.setattr(run_qwen, name, lambda: None)
        monkeypatch.setattr(runpy, "run_path", run_worker)
        run_qwen.main()
    assert screenshots == [expected_commands]
    assert len(steps) == 1
    assert len(commands) == expected_commands
    if "DONE" in actions or "FAIL" in actions:
        assert steps == ["DONE" if "DONE" in actions else "FAIL"]
    expected = []
    for action in actions:
        if action in ("FAIL", "DONE"):
            break
        if action != "WAIT":
            expected.append(ast.dump(ast.parse(action).body[0]))
    actual = []
    for command in commands:
        for stmt in ast.parse(command).body:
            if ast.unparse(stmt).startswith("time.sleep"):
                sleeps.append(ast.literal_eval(stmt.value.args[0]))
            else:
                actual.append(ast.dump(stmt))
    assert actual == expected
    if pause:
        assert sleeps == [pause] * (len(expected) + 2 * actions.count("WAIT") - int(steps[0] not in ("DONE", "FAIL")))


@pytest.mark.parametrize(
    "action, verdict, expected",
    [
        ("FAIL", None, 1),
        ("DONE", None, 0),
        ("WAIT", None, 0),
        ("DONE", "pass", 1),
        ("DONE", "fail", 0),
        ("DONE", "invalid", -1),
    ],
)
def test_synth_worker_with_upstream_evaluator(tmp_path, monkeypatch, action, verdict, expected):
    import os
    import runpy
    from types import SimpleNamespace

    from examples.experimental.cua_eval.osworld import cua_synth_pools

    if not os.getenv("OSWORLD_DIR"):
        pytest.skip("set OSWORLD_DIR to the upstream OSWorld checkout")
    pkg = tmp_path / "packages/task"
    pkg.mkdir(parents=True)
    task = {} if verdict else {"feasible": False, "evaluator": {"func": "infeasible"}}
    (pkg / "task.json").write_text(json.dumps({"instruction": "test", **task}))
    (pkg / "initial_setup.py").write_text("def setup(desktop): desktop.sandbox.ready = True\n")
    (pkg / "verifier.py").write_text(
        "from types import SimpleNamespace\n"
        "def capture(desktop, archive_dir): return desktop.sandbox.ready\n"
        f"def grade(facts): return SimpleNamespace(status={verdict or 'fail'!r}, reasons=[])\n"
    )
    envelopes = tmp_path / "envelopes.jsonl"
    envelopes.write_text(json.dumps({"task_id": "task", "instruction": "test", "package_ref": "packages/task@sha256:a"}))
    cua_synth_pools.materialize(envelopes, tmp_path)
    monkeypatch.setenv("CUA_RL_TASKS_DIR", str(tmp_path))
    sandbox = SimpleNamespace(ready=False)

    class SetupController:
        def reset_cache_dir(self, cache_dir):
            pass

        def _sleep_setup(self, seconds):
            assert seconds == 5
            return True

        def setup(self, config, enable_proxy):
            for item in config:
                assert getattr(self, f"_{item['type']}_setup")(**item["parameters"])
            return True

    def stub(name, **kwargs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**kwargs))

    stub("gymnasium", Env=object)
    stub("desktop_env.controllers.python", PythonController=None)
    stub("desktop_env.controllers.setup", SetupController=SetupController)
    stub("desktop_env.evaluators", getters=SimpleNamespace(), metrics=SimpleNamespace(infeasible=lambda: None))
    stub("desktop_env.providers", create_vm_manager_and_provider=None)
    stub("desktop_env.recording_update.host", ensure_recording_server=None)
    upstream = Path(os.environ["OSWORLD_DIR"]) / "desktop_env/desktop_env.py"
    desktop_env = runpy.run_path(str(upstream))["DesktopEnv"]

    class Env(desktop_env):
        def __init__(self, **kwargs):
            self.cache_dir_base = str(tmp_path)
            self.provider_name = kwargs["provider_name"]
            self.is_environment_used = self.current_use_proxy = False
            self.vm_ip = "guest"
            self.provider = SimpleNamespace(sandbox=sandbox)
            self.enable_proxy = False
            self.action_space = kwargs["action_space"]
            self.controller = SimpleNamespace(execute_action=lambda command: None)
            self._step_no = self._traj_no = 0
            self.action_history = []
            self._start_emulator()

        def _get_obs(self):
            return {"screenshot": b"step"}

        def _start_emulator(self):
            self.setup_controller = SetupController()

        def evaluate(self):
            assert self._step_no == 1
            observed.append(super().evaluate())
            return observed[-1]

        def close(self):
            pass

    stub("desktop_env.desktop_env", DesktopEnv=Env)
    stub(
        "cua_synth.shared.sandbox",
        Desktop=lambda sandbox, template: SimpleNamespace(sandbox=sandbox),
        load_script=lambda path, name: SimpleNamespace(**runpy.run_path(str(path / f"{name}.py"))),
    )
    agent = SimpleNamespace(reset=lambda **kw: None, predict=lambda *a: ("reply", [action]))
    stub("mm_agents.qwen", QwenAgent=lambda **kw: agent)
    monkeypatch.delenv("CUA_RL_RESET_SETTLE_SECONDS", raising=False)
    monkeypatch.setenv("CUA_RL_EVAL_SETTLE_SECONDS", "0")
    monkeypatch.setattr(rl_agent, "_prepare_process", cua_synth_pools.install)
    monkeypatch.setattr(rl_agent, "_upstream_run_args", lambda _: _run_args(max_steps=1, sleep_after_execution=0))

    observed = []
    episode = rl_agent.run("http://session", metadata={"source": "cua_synth", "task_id": "task"})
    if expected == -1:
        with pytest.raises(InfraAbort) as exc:
            asyncio.run(episode)
        assert exc.value.exit_status == "ungraded"
    else:
        assert asyncio.run(episode)[rl_agent.REWARD_KEY] == expected
    assert sandbox.ready
    assert observed == [expected]


@pytest.mark.parametrize("failure", [None, "grader", "screenshot"])
def test_training_settles_before_one_reset_observation_and_before_grading(monkeypatch, failure):
    import time
    from types import SimpleNamespace

    events = []
    task = {"instruction": "test", "id": "task", "config": [{"type": "launch"}]}
    monkeypatch.setenv("CUA_RL_RESET_SETTLE_SECONDS", "7")
    monkeypatch.setenv("CUA_RL_EVAL_SETTLE_SECONDS", "2")
    monkeypatch.setattr(time, "sleep", events.append)

    class Env:
        vm_ip = "guest"
        controller = SimpleNamespace(start_recording=lambda: pytest.fail("training recorded video"))

        def reset(self, task_config):
            for item in task_config["config"]:
                events.append(item)
            return self._get_obs()

        def _get_obs(self):
            events.append("capture")
            return {"screenshot": b"fresh"}

        def step(self, action, pause):
            events.append(action)
            return {"screenshot": None if failure == "screenshot" else b"end"}, 0, True, {}

        def evaluate(self):
            events.append("grade")
            if failure == "grader":
                raise RuntimeError("grader unavailable")
            return 0.75

        def close(self):
            events.append("close")

    def predict(instruction, obs):
        assert obs["screenshot"] == b"fresh"
        return "reply", ["DONE"]

    agent = SimpleNamespace(reset=lambda **kw: None, predict=predict)
    monkeypatch.setitem(sys.modules, "mm_agents.qwen", SimpleNamespace(QwenAgent=lambda **kw: agent))
    monkeypatch.setitem(sys.modules, "desktop_env.desktop_env", SimpleNamespace(DesktopEnv=lambda **kw: Env()))
    args = _run_args(sleep_after_execution=0)
    if failure == "screenshot":
        with pytest.raises(InfraAbort, match="screenshot"):
            rl_agent._run_episode(task, args, "http://local", {})
        assert events[-2:] == ["DONE", "close"]
        return
    if failure == "grader":
        with pytest.raises(RuntimeError, match="grader unavailable"):
            rl_agent._run_episode(task, args, "http://local", {})
    else:
        result = rl_agent._run_episode(task, args, "http://local", {})
        assert result["scores"] == [0.75] and result["steps"] == 1
        assert result["last_turn"] == {"action": "DONE", "response": "reply", "done": True}
    assert task["config"] == [{"type": "launch"}]
    assert events == [
        {"type": "launch"},
        {"type": "sleep", "parameters": {"seconds": 7}},
        "capture",
        "DONE",
        2,
        "grade",
        "close",
    ]
