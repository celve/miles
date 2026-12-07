"""MobileGym GRPO for Qwen3-VL-4B-Instruct on browser-page sandboxes (AgentENV), with MobileGym's RL cookbook settings.

The agent function is ``mobilegym_agent.run``: one episode per sample in a ``mobilegym`` sandbox, on a v2 session in
which each step is a sample of its own, every sample of an episode carrying its reward. The cookbook
(``mobilegym-rl/cookbooks/mobilegym/train_qwen3_vl_4b_verl.sh``) maps onto Miles as the README's table says: 12 tasks
x 8 rollouts and one update per batch, temperature 0.7 and top-p 0.95, 1024 tokens a turn, lr 1e-6, entropy 0.01,
clip 0.2 / 0.28; its 0.001 KL is left out, as Miles cannot combine it with top-p replay. 96 episodes run at once, each
in its own agent process, their sandbox creates paced 0.5 s apart. Validation is ``evaluate.py`` on the HF snapshot
saved every 10 rollouts.

Needs: the ``mobilegym`` template built on AgentENV (``mobilegym_template.py``), the e2b SDK and the AgentENV endpoint
variables (``E2B_API_URL``, ``E2B_SANDBOX_URL``, the key in ``E2B_API_KEY_FILE``), and a host near AgentENV (us-west).
Ctrl-C or SIGTERM stops the Ray job, and once the job is confirmed stopped, however it ended, the launcher kills the
sandboxes it left, labelled with the run's ``--run-uuid`` (``python -m miles.rollout.agentic.sandbox_run --kill-run
<run uuid>`` by hand, e.g. after ``ray job stop``).

Args:
    --num-gpus-per-node: GPUs on the node, shared by the trainer and the engines (colocated).
    --num-rollout: training rollouts (default 14, one pass over the 160 train tasks).
    --mode: ``debug_rollout_only`` runs the rollouts without training.

Example:
    python examples/experimental/browser_page/recipes/mobilegym/run_mobilegym_qwen3_vl_4b.py --num-gpus-per-node 8
"""

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Literal

import typer

from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, provision_provider
from miles.rollout.agentic.sandbox_run import sweep_after_job
from miles.utils.external_utils import command_utils
from miles.utils.run_uuid import generate_run_uuid

MODEL_NAME = "Qwen3-VL-4B-Instruct"
# Qwen3-VL's text model is Qwen3-4B's layout with its own rotary base; the bridge reads the HF checkpoint
MEGATRON_MODEL_TYPE = "qwen3-4B"
ROTARY_BASE = "5000000"
AGENT_MODULE = "examples.experimental.browser_page.recipes.mobilegym.mobilegym_agent"


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    mode: Literal["normal", "debug_rollout_only"] = "normal"
    run_id: str = command_utils.create_run_id()
    num_gpus_per_node: int = 8
    megatron_path: str = "/root/Megatron-LM"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    num_rollout: int = 14
    rollout_batch_size: int = 12
    n_samples_per_prompt: int = 8
    save_interval: int = 10
    session_server_workers: int = 16
    # sandboxes alive at once, however many episodes over-sampling submits; AgentENV held 128 as headroom
    max_sandboxes: int = 96
    e2b_api_key_file: str = field(default_factory=lambda: os.environ.get("E2B_API_KEY_FILE", ""))
    # empty: the alias mobilegym_template.py builds from this checkout
    template: str = field(default_factory=lambda: os.environ.get("MOBILEGYM_TEMPLATE", ""))
    extra_args: str = ""

    @property
    def task_dir(self) -> str:
        return f"{self.data_dir}/mobilegym"


def prepare(args: ScriptArgs):
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.task_dir}")
    U.exec_command_cpu(f"hf download Qwen/{MODEL_NAME} --local-dir {args.model_dir}/{MODEL_NAME}")
    U.exec_command_cpu(f"cd {command_utils.repo_base_dir} && python -m {AGENT_MODULE} --write-data {args.task_dir}")


def execute(args: ScriptArgs):
    if args.max_sandboxes < 1:
        raise ValueError(f"--max-sandboxes must be at least 1, got {args.max_sandboxes}")
    U = args.create_backend()

    ckpt_args = (
        f"--hf-checkpoint {args.model_dir}/{MODEL_NAME} "
        "--megatron-to-hf-mode bridge "
        f"--save {args.output_dir}/{args.run_id}/checkpoints "
        f"--save-interval {args.save_interval} "
        # the cookbook validates every 10 steps; evaluate.py scores these snapshots, one reward per episode and 96
        # sandboxes at a time, which Miles' own eval of step samples would give neither
        f"--save-hf {args.output_dir}/{args.run_id}/hf/iter_{{rollout_id}} "
    )

    # one update per rollout batch, as the cookbook's mini batch (12 tasks) equals its train batch
    rollout_args = (
        f"--prompt-data {args.task_dir}/train.jsonl "
        "--input-key prompt "
        "--metadata-key metadata "
        "--rollout-shuffle "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--global-batch-size {args.rollout_batch_size * args.n_samples_per_prompt} "
        "--rollout-temperature 0.7 "
        # top-p trains through sampling-support replay, which needs a top-k bound and rules out reference KL
        "--rollout-top-p 0.95 "
        "--rollout-top-k 64 "
        "--rollout-max-response-len 1024 "
        "--max-seq-len 40960 "
    )

    # each step drops the previous screenshot, so each step opens a root of its own on the v2 session
    agentic_args = (
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        f"--custom-agent-function-path {AGENT_MODULE}.run "
        f"--custom-rm-path {AGENT_MODULE}.reward_func "
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
        "--use-session-server v2 "
        "--tito-model qwen3_vl "
        f"--session-server-workers {args.session_server_workers} "
        "--use-miles-router "
        "--multimodal-token-space-processing "
        "--sglang-enable-token-space-processor "
        f"--shared-media-dir {args.output_dir}/{args.run_id}/media "
    )

    grpo_args = "--advantage-estimator grpo " "--entropy-coef 0.01 " "--eps-clip 0.2 " "--eps-clip-high 0.28 "

    # verl's actor optimizer defaults, which the cookbook keeps
    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.01 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.999 "
        "--clip-grad 1.0 "
    )

    # the cookbook's ppo_max_token_len_per_gpu; a longer step sample gets a micro-batch of its own, up to --max-seq-len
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
        "--max-tokens-per-gpu 34000 "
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
        "--log-multi-turn "
    )
    debug_args = "--debug-rollout-only " if args.mode == "debug_rollout_only" else ""

    train_args = (
        f"{ckpt_args} "
        f"{rollout_args} "
        f"{agentic_args} "
        f"{grpo_args} "
        f"{optimizer_args} "
        f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)} "
        f"{perf_args} "
        f"{sglang_args} "
        f"{misc_args} "
        f"{debug_args} "
        f"{args.extra_args} "
    )

    os.environ["MODEL_ARGS_ROTARY_BASE"] = ROTARY_BASE
    # named here so the launcher knows the uuid its run's sandboxes carry
    config = dataclasses.replace(args, run_uuid=args.run_uuid or generate_run_uuid())
    U.execute_train(
        train_args=train_args,
        config=config,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        megatron_path=args.megatron_path,
        extra_env_vars={"PYTHONPATH": args.megatron_path, **_sandbox_env(args)},
        # Ctrl-C or SIGTERM then stops the job, which the sweep waits for
        job_lifetime="launcher",
        after_job_stopped=sweep_after_job(U, config, api_key_file=args.e2b_api_key_file or None),
    )


def _sandbox_env(args: ScriptArgs) -> dict[str, str]:
    """The agent processes' AgentENV access (the key by file path)."""
    env = {"MOBILEGYM_MAX_SANDBOXES": str(args.max_sandboxes)}
    if args.template:
        env["MOBILEGYM_TEMPLATE"] = args.template
    provision_provider(env, PROVIDER_CREDENTIALS["e2b"], arg_path=args.e2b_api_key_file)
    return env


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
