"""The MobileGym adapter's request checks, its template's layers and the task records, which need no MobileGym checkout."""

import base64
import json
import subprocess
import sys

import mobilegym_adapter
import mobilegym_template
import pytest
from mobilegym_adapter import EpisodeFacts, episode_facts, task_record

from .conftest import RECIPE_DIR

RECORD = {"task_id": "wechat.ReadMyWxid", "task_seed": 7}


@pytest.mark.parametrize(
    "stop_reason, finished, truncated",
    [
        ("COMPLETE", True, False),
        ("ABORT", True, False),
        ("FORMAT_ERROR", True, False),
        ("MAX_STEPS", False, True),
        ("REPETITIVE_LOOP", False, True),
    ],
)
def test_episode_facts_map_stop_reasons_as_the_runner_does(stop_reason, finished, truncated):
    facts = episode_facts({**RECORD, "episode": {"stop_reason": stop_reason, "steps": 3, "answer": "42"}})
    assert facts == EpisodeFacts(stop_reason, 3, "42")
    assert (facts.finished, facts.truncated) == (finished, truncated)


@pytest.mark.parametrize(
    "episode",
    [
        None,
        {"stop_reason": "ERROR", "steps": 1},
        {"stop_reason": "COMPLETE"},
        {"stop_reason": "COMPLETE", "steps": -1},
        {"stop_reason": "COMPLETE", "steps": True},
        {"stop_reason": "COMPLETE", "steps": 1, "answer": 42},
    ],
)
def test_episode_facts_refuse_what_the_runner_never_scores(episode):
    with pytest.raises(ValueError):
        episode_facts({**RECORD, "episode": episode})


@pytest.mark.parametrize(
    "task", [None, {}, {"task_id": 3}, {"task_id": "x.Y", "task_seed": "7"}, {"task_id": "x.Y", "task_seed": True}]
)
def test_task_record_refuses_a_malformed_task(task):
    with pytest.raises(ValueError):
        task_record(task)


async def test_reward_without_a_reset_on_this_page_raises(monkeypatch):
    monkeypatch.setattr(mobilegym_adapter, "_episode", None)
    with pytest.raises(RuntimeError, match="POST /task/reset first"):
        await mobilegym_adapter.reward(object(), {**RECORD, "episode": {"stop_reason": "COMPLETE", "steps": 1}})


def test_rllm_stub_serves_the_names_the_cookbook_imports(monkeypatch):
    for name in [m for m in sys.modules if m == "rllm" or m.startswith("rllm.")]:
        monkeypatch.delitem(sys.modules, name)
    mobilegym_adapter.install_rllm_stub()
    import rllm
    from rllm.data import Dataset  # noqa: F401
    from rllm.experimental.eval.types import AgentConfig, EvalOutput, Signal, Task  # noqa: F401
    from rllm.types import Episode, Trajectory  # noqa: F401

    assert rllm.evaluator(len) is len and rllm.rollout(name="agent")(len) is len
    assert EvalOutput(reward=0.5, is_correct=False, signals=[Signal("progress", 0.5)]).signals[0].value == 0.5


def test_template_pins_mobilegym_and_its_data_and_installs_the_adapter(tmp_path):
    commands = mobilegym_template.extra_commands()
    joined = "\n".join(commands)
    assert mobilegym_template.MOBILEGYM_COMMIT in joined and len(mobilegym_template.MOBILEGYM_COMMIT) == 40
    assert f"echo '{mobilegym_template.DATA_SHA256}  " in joined and "sha256sum -c -" in joined
    payloads = [base64.b64decode(c.split("echo ")[1].split(" ")[0]) for c in commands[-2:]]
    assert payloads == [(RECIPE_DIR / name).read_bytes() for name in ("mobilegym_adapter.py", "mobilegym_synth.py")]
    # AgentENV refuses an env var holding "<...>" as cross-site scripting
    assert not any("<" in value for value in mobilegym_template.ENVS.values())
    assert mobilegym_template.ENVS["BROWSER_PAGE_ADAPTER"] == "mobilegym_adapter"


def test_nginx_layer_writes_the_site(tmp_path):
    command = mobilegym_template.build_template.file_layer_command(mobilegym_template.NGINX_SITE, str(tmp_path))
    subprocess.run(command, shell=True, check=True)
    site = (tmp_path / "nginx.conf").read_text()
    assert "root /opt/mobilegym/dist;" in site and "alias /opt/mobilegym/mobilegym-data/;" in site


def test_task_records_hold_the_two_splits():
    splits = {}
    for split in ("train", "test"):
        lines = (RECIPE_DIR / "tasks" / f"{split}.jsonl").read_text().splitlines()
        records = [json.loads(line) for line in lines]
        assert all(task_record(r) is r and isinstance(r["task_seed"], int) for r in records)
        splits[split] = {r["task_id"] for r in records}
        assert len(splits[split]) == len(records)
    assert (len(splits["train"]), len(splits["test"])) == (160, 256)
    assert not splits["train"] & splits["test"]
