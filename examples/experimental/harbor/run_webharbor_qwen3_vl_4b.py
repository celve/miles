"""WebHarbor GRPO for Qwen3-VL-4B-Instruct: WebHarbor's OpenWebRL agent on Harbor sandboxes, through the session server.

OpenWebRL sends each turn with only its latest screenshot, so every turn rewrites the observation before it and
opens a root of its own on the v2 session server: each turn is a training sample with its one screenshot, carrying
the trajectory's reward, as OpenWebRL's own turn-level training has it. Decoding is WebHarbor RL's (temperature 0.6,
top-p 0.95, top-k 20, 4,096 tokens a turn, 32,768 tokens of context); top-p trains through sampling-support replay,
which rules out a reference KL term and needs an SGLang that returns flat sampling masks (sglang ``1aa45c6617``).
OpenWebRL sends no ``<think>`` prefill: the session server cannot continue a final assistant message.

Needs: the tasks and prompt rows from ``prepare_web_tasks.py --kind webharbor --agent-name openwebrl`` (README,
"WebHarbor and WildAWM tasks"), a WebHarbor checkout in ``WEBHARBOR_DIR``, the sandbox backend's variables (for
AgentENV, ``HARBOR_ENV_TYPE=e2b``, ``E2B_API_URL``, ``E2B_SANDBOX_URL`` and the key in ``E2B_API_KEY_FILE``), sandboxes that reach this host's
session servers (``--session-server-external-host``), and a directory every engine reads for ``--output-dir``.

Args:
    --num-gpus-per-node: GPUs on the node, shared by the trainer and the engines (colocated).
    --prompt-data: the rows ``prepare_web_tasks.py`` wrote; ``--harbor-tasks-dir`` the task dirs it copied.
    --session-server-external-host: the address the sandboxes reach the session servers on.
    --mode: ``debug_rollout_only`` runs the rollouts without training.

Example:
    HARBOR_ENV_TYPE=e2b WEBHARBOR_DIR=$PWD/WebHarbor python examples/experimental/harbor/run_webharbor_qwen3_vl_4b.py \\
        --num-gpus-per-node 8 --prompt-data /data/webharbor.jsonl --harbor-tasks-dir /data/harbor_tasks \\
        --session-server-external-host 100.81.164.74
"""

import json
import os
from dataclasses import dataclass
from typing import Literal

import typer
from launch_common import (
    METADATA_KEY,
    agentic_pythonpath_dirs,
    agentic_train_args,
    harbor_env_vars,
    preflight_task_dirs,
)

from miles.utils.external_utils import command_utils

MODEL_NAME = "Qwen3-VL-4B-Instruct"
# Qwen3-VL's text model is Qwen3-4B's layout with its own rotary base; the bridge reads the HF checkpoint.
MEGATRON_MODEL_TYPE = "qwen3-4B"
ROTARY_BASE = "5000000"
# OpenWebRL's prompt limit and a turn's reply; --max-seq-len caps a turn's sample, both together.
MAX_CONTEXT = 32768
MAX_RESPONSE_LEN = 4096
MAX_SEQ_LEN = MAX_CONTEXT + MAX_RESPONSE_LEN
WEBHARBOR_ENV_KWARGS = '{"run_entrypoint": true, "entrypoint_env": ["WH_SITE", "WH_PORT", "WH_DB_NAME"]}'


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    mode: Literal["normal", "debug_rollout_only"] = "normal"
    num_gpus_per_node: int = 8
    megatron_path: str = "/root/Megatron-LM"
    model_dir: str = "/root/models"
    prompt_data: str = "/root/datasets/webharbor.jsonl"
    num_rollout: int = 100
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    save_interval: int = 20
    session_server_workers: int = 16
    session_server_external_host: str = ""
    agent_worker: str = ""

    # Harbor settings, as run.py and harbor_agent_function.py read them
    harbor_env_type: str = os.environ.get("HARBOR_ENV_TYPE", "")
    harbor_env_kwargs: str = os.environ.get("HARBOR_ENV_KWARGS", WEBHARBOR_ENV_KWARGS)
    harbor_tasks_dir: str = os.environ.get("HARBOR_TASKS_DIR", "/root/datasets/harbor_tasks")
    harbor_trials_dir: str = os.environ.get("HARBOR_TRIALS_DIR", "/tmp/harbor_trials")
    agent_model_name: str = os.environ.get("AGENT_MODEL_NAME", "model")
    agent_timeout: int = int(os.environ.get("AGENT_TIMEOUT", "5400"))
    e2b_api_key_file: str = os.environ.get("E2B_API_KEY_FILE", "")
    extra_args: str = ""


def prepare(args: ScriptArgs):
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir}")
    U.exec_command_cpu(f"hf download Qwen/{MODEL_NAME} --local-dir {args.model_dir}/{MODEL_NAME}")


def execute(args: ScriptArgs):
    U = args.create_backend()
    run_dir = f"{args.output_dir}/{args.run_id}"

    ckpt_args = (
        f"--hf-checkpoint {args.model_dir}/{MODEL_NAME} "
        "--megatron-to-hf-mode bridge "
        f"--save {run_dir}/checkpoints "
        f"--save-interval {args.save_interval} "
    )
    rollout_args = (
        f"--prompt-data {args.prompt_data} "
        "--input-key prompt "
        f"--metadata-key {METADATA_KEY} "
        "--rollout-shuffle "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--global-batch-size {args.rollout_batch_size * args.n_samples_per_prompt} "
        "--rollout-temperature 0.6 "
        "--rollout-top-p 0.95 "
        "--rollout-top-k 20 "
        f"--rollout-max-response-len {MAX_RESPONSE_LEN} "
        f"--max-seq-len {MAX_SEQ_LEN} "
    )
    agent_args = agentic_train_args(
        tito_model="qwen3_vl",
        session_server_workers=args.session_server_workers,
        session_server_external_host=args.session_server_external_host,
        session_media_dir=f"{run_dir}/media",
        agent_worker=args.agent_worker,
    )
    # OpenWebRL runs in the sandbox, which reaches the session servers from outside the cluster.
    bind_args = "--session-server-ip 0.0.0.0 " if args.session_server_external_host else ""
    grpo_args = "--advantage-estimator grpo --entropy-coef 0.0 --eps-clip 0.2 --eps-clip-high 0.28 "
    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.01 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.999 "
        "--clip-grad 1.0 "
    )
    perf_args = (
        "--tensor-model-parallel-size 1 "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--expert-model-parallel-size 1 "
        "--expert-tensor-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {MAX_SEQ_LEN} "
    )
    sglang_args = "--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.5 "
    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        "--colocate "
    )
    debug_args = "--debug-rollout-only " if args.mode == "debug_rollout_only" else ""

    train_args = (
        f"{ckpt_args}{rollout_args}{agent_args}{bind_args}{grpo_args}{optimizer_args}"
        f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)}"
        f"{perf_args}{sglang_args}{misc_args}{debug_args}{args.extra_args}"
    )

    preflight_task_dirs(args.prompt_data, args.harbor_tasks_dir)
    os.environ["MODEL_ARGS_ROTARY_BASE"] = ROTARY_BASE
    U.execute_train(
        train_args=train_args,
        config=args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        megatron_path=args.megatron_path,
        extra_env_vars=_rollout_env(args),
    )


def _rollout_env(args: ScriptArgs) -> dict[str, str]:
    """The rollout workers' Harbor environment, with WebHarbor's agent."""
    env = harbor_env_vars(args, agent_worker=bool(args.agent_worker))
    env["PYTHONPATH"] = ":".join([args.megatron_path, *agentic_pythonpath_dirs(), str(command_utils.repo_base_dir)])
    env["HARBOR_AGENT_IMPORT_PATH"] = "webharbor_compat:OpenWebRLWebHarbor"
    agent_kwargs = json.loads(env.get("HARBOR_AGENT_KWARGS") or "{}")
    # The session server refuses a prefilled assistant message; an explicit setting is the caller's.
    agent_kwargs.setdefault("assistant_prefill", "none")
    env["HARBOR_AGENT_KWARGS"] = json.dumps(agent_kwargs)
    # 160 sandbox creates in one second failed on AgentENV; 0.5 s apart held (celve/miles#169)
    env.setdefault("HARBOR_TRIAL_START_INTERVAL_SEC", "0.5")
    return env


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
