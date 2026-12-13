import json
import shlex
from pathlib import Path
from unittest.mock import patch

import pytest
from examples.experimental.pillar1 import agent
from examples.experimental.pillar1.records import prompt_row

from tests.fast.examples.experimental.pillar1.test_agent import RECORD as MOBILEGYM
from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    format_recording,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)
from tests.fast.launch_scripts.sh_harness import assert_matches_snapshot

from miles.utils.arguments import parse_args
from miles.utils.misc import call_agent_preflight_hook

LAUNCHER = REPO_ROOT / "examples/experimental/pillar1/run_pillar1_qwen3_8_27b.py"
# Not in the launch-script suite, which cannot provision the AgentENV key and SDK; recorded here instead.
SNAPSHOTS = Path(__file__).parent / "snapshots"
FIXTURES = Path(__file__).parent / "fixtures"


def _launch(monkeypatch, tmp_path, entrypoint, **overrides):
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    module = import_launch_script(LAUNCHER)
    provisioned = []
    monkeypatch.setattr(module, "provision_provider", lambda env, spec, arg_path: provisioned.append(dict(env)))
    call_entrypoint(module, entrypoint, overrides, sandbox=tmp_path)
    return recording, provisioned


@pytest.mark.parametrize("entrypoint", ["prepare", "execute"])
def test_each_entrypoint_matches_its_recording(monkeypatch, tmp_path, entrypoint):
    recording, provisioned = _launch(monkeypatch, tmp_path, entrypoint, model_dir=str(tmp_path / "models"))
    agent_env = "".join(f"### agent env\n{json.dumps(env, indent=1, sort_keys=True)}\n" for env in provisioned)
    actual = format_recording(recording, sandbox=tmp_path) + agent_env
    assert_matches_snapshot(SNAPSHOTS / f"{entrypoint}.txt", actual, f"{LAUNCHER.name}::{entrypoint}")


def test_the_run_trains_pillar1_episodes_with_lin2761s_recipe(monkeypatch, tmp_path):
    recording, (env,) = _launch(monkeypatch, tmp_path, "execute", coordinates="grid1000", max_sandboxes=48)
    tokens = shlex.split(recording.commands[-1])

    def value(flag):
        return tokens[tokens.index(flag) + 1]

    assert value("--custom-agent-function-path") == "examples.experimental.pillar1.agent.run"
    assert value("--custom-rm-path") == "examples.experimental.pillar1.agent.reward_func"
    assert (value("--use-session-server"), value("--tito-model")) == ("v2", "qwen38small")
    assert value("--apply-chat-template-kwargs") == '{"enable_thinking": false}'
    assert value("--dynamic-sampling-filter-path").endswith("check_reward_nonzero_std")
    assert (value("--rollout-batch-size"), value("--n-samples-per-prompt"), value("--num-steps-per-rollout")) == (
        "32",
        "8",
        "2",
    )
    assert (value("--lr"), value("--rollout-temperature"), value("--tensor-model-parallel-size")) == (
        "1e-6",
        "1.0",
        "4",
    )
    assert "--use-tis" in tokens and "--colocate" in tokens and "--shared-media-dir" in tokens
    quotas = tokens[tokens.index("--feedback-source-quotas") + 1 : tokens.index("--feedback-resample-seed-sources")]
    assert quotas == ["scalecua=7", "hybridcua=7", "webharbor=12", "mobilegym=6"]
    assert value("--feedback-resample-seed-sources") == "mobilegym"
    assert env["PILLAR1_COORDINATES"] == "grid1000" and env["PILLAR1_MAX_SANDBOXES"] == "48"
    assert env["BROWSER_PAGE_RUN_ID"] and env["PILLAR1_WEBHARBOR_REVISION"]


def test_the_screenshot_window_reaches_the_agent_only_when_set(monkeypatch, tmp_path):
    _, (env,) = _launch(monkeypatch, tmp_path, "execute")
    assert not any(name.startswith("PILLAR1_IMAGES_") for name in env)
    _, (env,) = _launch(monkeypatch, tmp_path, "execute", images_high=2, images_low=1)
    assert (env["PILLAR1_IMAGES_HIGH"], env["PILLAR1_IMAGES_LOW"]) == ("2", "1")


def test_prepare_writes_the_train_prompts_from_the_catalog(monkeypatch, tmp_path):
    recording, _ = _launch(monkeypatch, tmp_path, "prepare", catalog_dir="/data/catalog", model_dir=str(tmp_path))
    (write,) = [c for c in recording.commands if "--write-prompts" in c]
    tokens = shlex.split(write)
    assert tokens[tokens.index("--split") + 1] == "train"
    assert [t for t in tokens if t.startswith("/data/catalog/")] == [
        f"/data/catalog/{source}.jsonl.gz" for source in ("scalecua", "hybridcua", "webharbor", "mobilegym")
    ]


async def test_the_launchers_arguments_parse_and_pass_the_agent_setup_check(monkeypatch, tmp_path):
    checkouts = {field: tmp_path / field for field in ("scalecua_dir", "scalecua_data", "webharbor_tasks")}
    for path in checkouts.values():
        path.mkdir()
    overrides = {field: str(path) for field, path in checkouts.items()}
    # the checkpoint's config files only, so parsing needs no Hub
    overrides |= {"model_dir": str(FIXTURES), "data_dir": str(tmp_path / "data")}
    recording, (env,) = _launch(monkeypatch, tmp_path, "execute", **overrides)
    tokens = shlex.split(recording.commands[-1])
    argv = tokens[next(i for i, t in enumerate(tokens) if t.endswith("/train.py")) + 1 :]
    runtime_env = json.loads(next(t for t in tokens if t.startswith("--runtime-env-json=")).partition("=")[2])
    for name, value in runtime_env["env_vars"].items():
        if name != "PYTHONPATH":
            monkeypatch.setenv(name, value)
    prompts = Path(argv[argv.index("--prompt-data") + 1])
    prompts.parent.mkdir(parents=True)
    prompts.write_text(json.dumps(prompt_row(MOBILEGYM)) + "\n")
    # Megatron's validation asks the GPU's architecture; the Phase 2 rank is H200 (9)
    with patch("sys.argv", ["train.py", *argv]), patch(
        "megatron.training.arguments.get_device_arch_version", lambda: 9
    ):
        args = parse_args()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(agent, "version", lambda name: "2.30.0")
    await call_agent_preflight_hook(args)
