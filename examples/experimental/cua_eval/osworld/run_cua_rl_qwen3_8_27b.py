"""GRPO on OSWorld CUA tasks for Qwen3.8-27B, with upstream's QwenAgent folding at 10/5.

One invocation is one GRPO round of one arm of the CUA-Gym vs 50:50 data-mix pilot (LIN-4047).
The arms run interleaved -- A round 1, B round 1, A round 2, ... -- because a screening pass
measured a 0.061 swing from nothing but running later in the evening, which is larger than the
effect being looked for. Each arm keeps its own ``--load``/``--save`` chain, so round N resumes
from the checkpoint round N-1 wrote.

Upstream's QwenAgent folds screenshots: past ``image_max`` it replaces the oldest ``fold_size``
images with text and rebuilds the prompt. That rewrite is why this recipe runs on session server
v2, which records each fold as a new training root, and why it trains at 10/5 rather than the
20/10 evaluation keeps -- a 20/10 root peaks past the model's 262,144 context. ``rl_agent`` takes
every other harness knob from upstream's own parser.

Qwen3.8-27B ships the Qwen3.5-27B architecture, so the multimodal pieces follow
``examples/geo3k_vlm/run_geo3k_qwen3_8_27b.py``: SGLang expands each screenshot's placeholders in
token space and every trainer rank rebuilds the tensors from the shared media files.

What must already exist:
  - the HF checkpoint at ``<model-dir>/Qwen3.8-27B`` and its ``_torch_dist`` conversion;
  - an OSWorld checkout (``--osworld-dir``) with AgentENV credentials in the environment;
  - the tasks materialized by ``rl_pools.materialize`` under ``--tasks-dir``;
  - prompt rows from ``scripts/build_train_rows.py`` under ``--rows-dir``.

Args:
    --arm: which data mix this round trains, ``A`` (CUA-Gym only) or ``B`` (50:50).
    --round-index: 1, 2 or 3; picks the frozen prompt set and names nothing else.
    --num-rollout: rollout batches this invocation runs (default 1, two optimizer steps).
    --rollout-batch-size: prompts with nonconstant reward per rollout (32 by default, 16 for a smaller run).
    --over-sampling-batch-size: refill granularity in prompt groups. Use --no-drop-zero-std-groups
        for a frozen pool without enough reward variation.
    --global-batch-size: episodes per optimizer step. Supplying this alone derives the step count.
    --no-calculate-per-token-loss: revert to per-episode mean loss normalization.
    --no-structured-termination: keep upstream terminal parsing and raw scores for training.
    --no-enable-thinking: run the thinking-off recipe. Pair with explicit --top_p 1.0 in run_qwen
        since upstream evaluation defaults to 0.9 and reference KL requires full sampling support.
    --mm-preprocess-cache-dir: opt into a per-run disk cache under this absolute Ray node-local directory.
        The default uses an 8192 MiB in-memory cache per engine. Disk needs room for a full rollout
        on each node before cleanup and can exhaust /dev/shm shared with Ray.
    --max-desktops: concurrent desktops. Reduce on a shared agent host.
    --reset-settle-seconds: wait after desktop setup before taking the first screenshot.
    --eval-settle-seconds: wait after the last turn before grading.
    --agent-worker-url: run the agent function in a worker there instead of a subprocess,
        for when the trainer's node cannot reach the desktops.
    --train-saved-rollout: train on the rollout this round already dumped instead of running it again.

Example:
    python examples/experimental/cua_eval/osworld/run_cua_rl_qwen3_8_27b.py \
        --skip-prepare \
        --arm A --round-index 1 --no-enable-thinking \
        --model-dir /scratch/lin4047/models \
        --output-dir /scratch/lin4047/rl \
        --rows-dir /scratch/lin4047/rows \
        --tasks-dir /scratch/lin4047/tasks \
        --osworld-dir /scratch/lin4047/OSWorld
"""

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import typer

from examples.experimental.cua_eval.osworld import mm_cache, rl_agent
from miles.utils.external_utils import command_utils
from miles.utils.run_uuid import generate_run_uuid
from miles.utils.workers.types import ClusterBackend

MODEL_NAME = "Qwen3.8-27B"
MEGATRON_MODEL_TYPE = "qwen3.8-27B"
AGENT_FUNCTION = "examples.experimental.cua_eval.osworld.rl_agent"


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    arm: Literal["A", "B"] = "A"
    round_index: int = 1
    mode: Literal["normal", "debug_rollout_only"] = "normal"
    num_gpus_per_node: int = 8
    megatron_model_type: str = MEGATRON_MODEL_TYPE
    megatron_path: str = "/root/Megatron-LM"

    skip_prepare: bool = False
    model_dir: str = "/root/models"
    model_name: str = MODEL_NAME
    rows_dir: str = "/root/rows"
    prompt_data_path: str = ""
    tasks_dir: str = "/root/cua_rl_tasks"
    osworld_dir: str = "/root/OSWorld"
    # Every arm's rounds share one run id so that round N loads what round N-1 saved.
    run_id: str = ""

    num_rollout: int = 1
    rollout_batch_size: int = 32
    over_sampling_batch_size: int | None = 4
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int | None = None
    global_batch_size: int | None = None
    rollout_shuffle: bool = True
    drop_zero_std_groups: bool = True
    use_tis: bool = True
    tis_clip: float = 2.0
    use_kl_loss: bool = True
    kl_loss_coef: float = 0.01
    kl_loss_type: str = "low_var_kl"
    eps_clip: float = 0.2
    eps_clip_high: float = 0.2
    eps_clip_c: float = 3.0
    calculate_per_token_loss: bool = True
    save_interval: int = 1
    # A 10/5 root measured p90 85,751 tokens; the next power of two leaves room for the tail.
    max_seq_len: int = 131072
    rollout_max_response_len: int = 2048
    session_fit_max_seq_len: bool = True

    image_max: int = 10
    fold_size: int = 5
    max_steps: int = 100
    structured_termination: bool = True
    enable_thinking: bool = True
    max_desktops: int = 64
    mm_preprocess_cache_dir: str | None = None
    reset_settle_seconds: int = rl_agent.RESET_SETTLE_SECONDS
    eval_settle_seconds: int = rl_agent.EVAL_SETTLE_SECONDS
    # Every 10/5 sample is longer than 8,192 tokens, so a lower cap leaves one sample per micro-batch and an odd
    # sample count cannot be split evenly over the 2 data-parallel ranks; the longest sample still trains alone.
    max_tokens_per_gpu: int = 65536
    train_saved_rollout: bool = False

    session_server_ip: str = field(default_factory=lambda: os.environ.get("MILES_SESSION_SERVER_IP", ""))
    session_server_external_host: str = ""
    session_server_port: int = 30000
    session_server_workers: int = 32
    sglang_router_port: int = 31000
    agent_worker_url: str = ""

    def __post_init__(self) -> None:
        if hasattr(super(), "__post_init__"):
            super().__post_init__()  # type: ignore[misc]
        episodes = self.rollout_batch_size * self.n_samples_per_prompt
        if self.num_steps_per_rollout is None:
            # Older launch commands specify only the global batch, often one update per rollout.
            self.num_steps_per_rollout = episodes // self.global_batch_size if self.global_batch_size else 2
        if self.num_steps_per_rollout <= 0:
            raise ValueError("--num-steps-per-rollout must be positive")
        if self.global_batch_size is None:
            self.global_batch_size = episodes // self.num_steps_per_rollout
        if self.global_batch_size <= 0 or self.global_batch_size * self.num_steps_per_rollout != episodes:
            raise ValueError("--global-batch-size times --num-steps-per-rollout must equal episodes per rollout")
        if self.reset_settle_seconds < 0 or self.eval_settle_seconds < 0:
            raise ValueError("Desktop settle times must be nonnegative")
        if self.mm_preprocess_cache_dir is not None:
            if self.cluster_backend != ClusterBackend.RAY:
                raise ValueError("--mm-preprocess-cache-dir requires Ray for node-local cleanup")
            if not Path(self.mm_preprocess_cache_dir).is_absolute():
                raise ValueError("--mm-preprocess-cache-dir must be absolute")
            if self.run_uuid is None:
                self.run_uuid = generate_run_uuid()
        if not self.run_id:
            self.run_id = f"cua-rl-10-5-arm{self.arm}"

    @property
    def hf_checkpoint(self) -> str:
        return str(Path(self.model_dir) / self.model_name)

    @property
    def ref_load(self) -> str:
        return str(Path(self.model_dir) / f"{self.model_name}_torch_dist")

    @property
    def checkpoint_dir(self) -> str:
        return str(Path(self.output_dir) / self.run_id / "checkpoints")

    @property
    def traces_dir(self) -> str:
        return str(Path(self.output_dir) / self.run_id / "details")

    @property
    def prompt_data(self) -> str:
        if self.prompt_data_path:
            return self.prompt_data_path
        return str(Path(self.rows_dir) / f"arm{self.arm}.round{self.round_index}.jsonl")

    @property
    def media_dir(self) -> str:
        return str(Path(self.output_dir) / self.run_id / "media")


def _checkpoint_args(args: ScriptArgs) -> str:
    # An empty --load directory starts from --ref-load; round 2 finds round 1's checkpoint there.
    return (
        f"--hf-checkpoint {args.hf_checkpoint} "
        f"--ref-load {args.ref_load} "
        f"--load {args.checkpoint_dir} "
        f"--save {args.checkpoint_dir} "
        f"--save-interval {args.save_interval} "
        "--megatron-to-hf-mode raw "
        "--custom-model-provider-path miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider "
    )


def _rollout_args(args: ScriptArgs) -> str:
    shuffle = "--rollout-shuffle " if args.rollout_shuffle else "--no-rollout-shuffle "
    filtering = (
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.common_filters.apply_reward_nonzero_std_filter "
        if args.drop_zero_std_groups
        else ""
    )
    # Miles counts --num-rollout from the start of the run, and a resumed round starts after the rounds before it.
    over_sampling = (
        f"--over-sampling-batch-size {args.over_sampling_batch_size} "
        if args.over_sampling_batch_size is not None
        else ""
    )
    return (
        f"--prompt-data {args.prompt_data} "
        "--input-key prompt "
        "--metadata-key metadata "
        f"--num-rollout {args.round_index * args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"{over_sampling}{shuffle}{filtering}"
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} "
        "--rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1 "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        f"--max-seq-len {args.max_seq_len} "
        f"--global-batch-size {args.global_batch_size} "
        "--balance-data "
    )


def _multimodal_args(args: ScriptArgs) -> str:
    # A directory replaces SGLang's bounded in-memory cache with unbounded writes.
    disk_cache = ""
    if args.mm_preprocess_cache_dir is not None:
        path = mm_cache.directory(args.mm_preprocess_cache_dir, args.run_uuid)
        disk_cache = (
            f"--sglang-token-space-preprocess-cache-dir {shlex.quote(str(path))} "
            f"--custom-checkpointer-path {mm_cache.__name__}.create_checkpointer "
        )
    # No --multimodal-keys: the screenshots arrive from the desktop through the session server,
    # not from a column of the prompt rows, and the dataset loader would demand that column.
    return (
        f"--shared-media-dir {args.media_dir} "
        "--multimodal-token-space-processing "
        "--sglang-enable-token-space-processor "
        "--sglang-enable-token-space-preprocess-cache "
        "--sglang-token-space-preprocess-cache-trust-url "
        "--sglang-mm-preprocess-cache-size-mb 8192 "
        "--trainer-mm-processor-worker-num 4 "
        f"{disk_cache}"
    )


def _agent_args(args: ScriptArgs) -> str:
    bind = f"--session-server-ip {args.session_server_ip} " if args.session_server_ip else ""
    external = (
        f"--session-server-external-host {args.session_server_external_host} "
        if args.session_server_external_host
        else ""
    )
    # A worker keeps the episode loop on a host that reaches the desktops when the trainer cannot.
    worker = (
        f"--custom-agent-function-mode worker --custom-agent-function-worker {args.agent_worker_url} "
        if args.agent_worker_url
        else ""
    )
    template_kwargs = (
        """--apply-chat-template-kwargs '{"enable_thinking": false}' """
        if not args.enable_thinking
        else ""
    )
    return (
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        f"--custom-agent-function-path {AGENT_FUNCTION}.run "
        f"--custom-rm-path {AGENT_FUNCTION}.reward_func "
        "--tito-model qwen38small "
        f"{template_kwargs}"
        "--use-session-server v2 "
        f"{'--session-fit-max-seq-len ' if args.session_fit_max_seq_len else ''}"
        f"{bind}{external}{worker}"
        f"--session-server-port {args.session_server_port} "
        f"--session-server-workers {args.session_server_workers} "
    )


def _grpo_args(args: ScriptArgs) -> str:
    per_token_loss = "--calculate-per-token-loss " if args.calculate_per_token_loss else ""
    tis = f"--use-tis --tis-clip {args.tis_clip} " if args.use_tis else ""
    kl = (
        f"--use-kl-loss --kl-loss-coef {args.kl_loss_coef} --kl-loss-type {args.kl_loss_type} "
        if args.use_kl_loss
        else "--kl-loss-coef 0.0 "
    )
    return (
        "--advantage-estimator grpo "
        f"{per_token_loss}{tis}{kl}"
        "--kl-coef 0.00 "
        "--entropy-coef 0.00 "
        f"--eps-clip {args.eps_clip} --eps-clip-high {args.eps_clip_high} --eps-clip-c {args.eps_clip_c} "
    )


def _optimizer_args() -> str:
    # A resumed round's iteration total grows with --num-rollout, which Megatron would refuse against the
    # checkpoint's; both schedules are constant, so this round's values replacing the checkpoint's change nothing.
    return (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--override-opt-param-scheduler "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        "--optimizer-cpu-offload "
        "--overlap-cpu-optimizer-d2h-h2d "
        "--use-precision-aware-optimizer "
    )


def _sglang_args(args: ScriptArgs) -> str:
    # One GPU per engine keeps the vision tower unsharded, as the trainer runs it.
    return (
        "--rollout-num-gpus-per-engine 1 "
        "--sglang-mem-fraction-static 0.8 "
        "--sglang-mm-processor-worker-num 16 "
        f"--sglang-router-port {args.sglang_router_port} "
    )


def _performance_args(args: ScriptArgs) -> str:
    return (
        "--log-probs-backend fused_lm_head "
        "--tensor-model-parallel-size 4 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
    )


def _observability_args(args: ScriptArgs) -> str:
    return (
        f"--dump-details {args.traces_dir} "
        "--use-rollout-entropy "
        "--observe-training-entropy "
        "--log-multi-turn "
        f"{command_utils.get_default_wandb_args(__file__, run_name_prefix='cua-rl-10-5', run_id=args.run_id)}"
    )


def _misc_args(args: ScriptArgs) -> str:
    debug = "--debug-rollout-only " if args.mode == "debug_rollout_only" else ""
    if args.train_saved_rollout:
        debug += f"--load-debug-rollout-data {args.traces_dir}/rollout_data/{{rollout_id}}.pt "
    return (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        "--colocate "
        f"{debug}"
    )


def _build_train_args(args: ScriptArgs) -> str:
    return "".join(
        (
            _checkpoint_args(args),
            _rollout_args(args),
            _multimodal_args(args),
            _grpo_args(args),
            _optimizer_args(),
            _observability_args(args),
            _performance_args(args),
            _sglang_args(args),
            _agent_args(args),
            _misc_args(args),
        )
    )


def _extra_env_vars(args: ScriptArgs) -> dict[str, str]:
    """The agent function reads its harness settings here, wherever the rollout runs."""
    env = {
        "PYTHONPATH": f"{command_utils.repo_base_dir}:{args.megatron_path}",
        "OSWORLD_DIR": args.osworld_dir,
        "CUA_RL_TASKS_DIR": args.tasks_dir,
        "CUA_RL_MODEL": args.model_name.lower(),
        "CUA_RL_IMAGE_MAX": str(args.image_max),
        "CUA_RL_FOLD_SIZE": str(args.fold_size),
        "CUA_RL_MAX_STEPS": str(args.max_steps),
        "CUA_RL_MAX_TOKENS": str(args.rollout_max_response_len),
        "CUA_RL_STRUCTURED_TERMINATION": "1" if args.structured_termination else "0",
        "CUA_RL_MAX_DESKTOPS": str(args.max_desktops),
        "CUA_RL_RESET_SETTLE_SECONDS": str(args.reset_settle_seconds),
        "CUA_RL_EVAL_SETTLE_SECONDS": str(args.eval_settle_seconds),
        "CUA_RL_ENABLE_THINKING": "1" if args.enable_thinking else "0",
    }
    # AgentENV credentials belong to the operator's shell, not to this file. The worker client
    # withholds credentials from the worker by design, so under --agent-worker-url these matter
    # only for a trainer that runs the episodes itself.
    for name in (
        "MILES_AGENT_WORKER_SECRET_FILE",
        "E2B_API_URL",
        "E2B_SANDBOX_URL",
        "E2B_API_KEY_FILE",
        "OSWORLD_AGENTENV_TEMPLATE",
        "OSWORLD_AGENTENV_LOCK",
    ):
        if value := os.environ.get(name):
            env[name] = value
    return env


def prepare(args: ScriptArgs) -> None:
    U = args.create_backend()
    # The multimodal model keeps the text model's parameter names, so the text conversion applies.
    U.convert_checkpoint(
        model_name=args.model_name,
        megatron_model_type=args.megatron_model_type,
        num_gpus_per_node=args.num_gpus_per_node,
        dir_dst=args.model_dir,
        hf_checkpoint=args.hf_checkpoint,
        megatron_path=args.megatron_path,
    )


def execute(args: ScriptArgs) -> None:
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.media_dir}")
    U.execute_train(
        train_args=_build_train_args(args),
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        megatron_path=args.megatron_path,
        extra_env_vars=_extra_env_vars(args),
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs) -> None:
    if not args.skip_prepare:
        prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
