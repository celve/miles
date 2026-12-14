"""Pillar 1 GRPO for Qwen3.8-27B on the mixed Tier-1 catalog: ScaleCUA, HybridCUA, WebHarbor and MobileGym over X11.

Every sample is one episode of ``pillar1.agent.run``: the task's X11 sandbox on AgentENV, the seven Pillar 1 actions,
the last two screenshots in each request, and the reward from the task's own verifier. The training side is LIN-2761's
desktop recipe on one 8-GPU node (TP 4, lr 1e-6 constant, 32 tasks x 8 a round, 2 optimizer steps, TIS, groups with
equal rewards dropped, temperature 1, thinking off) on this branch's Qwen3.8 multimodal model, whose vision tower is
frozen. Each round draws its 32 tasks by source quota with the feedback sampler, and MobileGym tasks get a fresh seed
per draw. On one node the trainer and the engines share ``--shared-media-dir``.

Needs: LIN-3835's catalog (``<catalog-dir>/{scalecua,hybridcua,webharbor,mobilegym}.jsonl.gz``), a SCALE-CUA checkout
at 3929e2f with ScaleCUA's HF snapshot, a ChilleD/WebHarbor-Tasks checkout, the X11 templates built on AgentENV
(``python -m examples.experimental.pillar1.x11_chrome.templates``, one per WebHarbor site and one for MobileGym), the
e2b SDK and the AgentENV variables (``E2B_API_URL``, ``E2B_SANDBOX_URL``, the key in ``E2B_API_KEY_FILE``). A stopped
run leaves its sandboxes until their TTL; kill them with
``python -m examples.experimental.browser_page.sandbox --kill-run <run id>``.

Args:
    --catalog-dir: the per-source catalog files.
    --scalecua-dir, --scalecua-data, --webharbor-tasks, --webharbor-revision: the checkouts the verifiers read.
    --source-quotas: tasks per round from each source, adding up to --rollout-batch-size.
    --cua-synth-catalog, --cua-synth-quota: a cua_synth v2 export (its S6 manifest beside it) and the tasks per round it
        supplies as its own source, ``cua_synth``; lower --source-quotas to keep the total. Unset, no v2 row is drawn.
    --coordinates: ``pixel`` (the plan's) or ``grid1000``, the 0-999 grid Qwen3-VL models tend to emit.
    --max-sandboxes: sandboxes alive at once, every family (AgentENV's shared limit is 64 unless announced).
    --mode: ``debug_rollout_only`` runs the rollouts without training.

Example:
    python examples/experimental/pillar1/run_pillar1_qwen3_8_27b.py --catalog-dir /root/datasets/tier1-catalog \\
        --scalecua-dir /root/SCALE-CUA --scalecua-data /root/datasets/scalecua --webharbor-tasks /root/WebHarbor-Tasks/tasks
"""

import os
from dataclasses import dataclass, field
from typing import Literal

import typer

from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, provision_provider
from miles.utils.external_utils import command_utils

MODEL_NAME = "Qwen3.8-27B"
MEGATRON_MODEL_TYPE = "qwen3.8-27B"
AGENT_MODULE = "examples.experimental.pillar1.agent"
SOURCES = ("scalecua", "hybridcua", "webharbor", "mobilegym")


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    mode: Literal["normal", "debug_rollout_only"] = "normal"
    run_id: str = command_utils.create_run_id()
    num_gpus_per_node: int = 8
    megatron_path: str = "/root/Megatron-LM"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    catalog_dir: str = "/root/datasets/tier1-catalog"
    scalecua_dir: str = "/root/SCALE-CUA"
    scalecua_data: str = "/root/datasets/scalecua"
    webharbor_tasks: str = "/root/WebHarbor-Tasks/tasks"
    webharbor_revision: str = "3b1da40d1f52426706aab38ae7cbd1a6dc12e030"
    num_rollout: int = 40
    rollout_batch_size: int = 32
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int = 2
    # the plan's per-round mix; reset it from the Phase 2 screen's pool sizes, each at least 4
    source_quotas: str = "scalecua=7 hybridcua=7 webharbor=12 mobilegym=6"
    cua_synth_catalog: str = ""
    cua_synth_quota: int = 0
    coordinates: Literal["pixel", "grid1000"] = "pixel"
    max_sandboxes: int = 64
    session_server_workers: int = 16
    save_interval: int = 5
    max_tokens_per_gpu: int = 8192
    e2b_api_key_file: str = field(default_factory=lambda: os.environ.get("E2B_API_KEY_FILE", ""))
    extra_args: str = ""

    @property
    def prompt_file(self) -> str:
        return f"{self.data_dir}/pillar1/train.jsonl"

    def __post_init__(self):
        if bool(self.cua_synth_catalog) != bool(self.cua_synth_quota):
            raise ValueError("--cua-synth-catalog and --cua-synth-quota go together")
        if "cua_synth=" in self.source_quotas:
            raise ValueError("give v2 rows their quota with --cua-synth-quota, not in --source-quotas")

    @property
    def quotas(self) -> str:
        """Every source's per-round quota, v2 rows as the separate source ``cua_synth``."""
        return self.source_quotas + (f" cua_synth={self.cua_synth_quota}" if self.cua_synth_catalog else "")

    @property
    def agent_env(self) -> dict[str, str]:
        """What the agent processes read: the verifiers' checkouts, the point space, the sandbox cap, the run label."""
        return {
            "PILLAR1_SCALECUA_DIR": self.scalecua_dir,
            "PILLAR1_SCALECUA_DATA": self.scalecua_data,
            "PILLAR1_WEBHARBOR_TASKS": self.webharbor_tasks,
            "PILLAR1_WEBHARBOR_REVISION": self.webharbor_revision,
            "PILLAR1_COORDINATES": self.coordinates,
            "PILLAR1_MAX_SANDBOXES": str(self.max_sandboxes),
            "BROWSER_PAGE_RUN_ID": self.run_id,
        }


def prepare(args: ScriptArgs):
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}/pillar1")
    U.exec_command_cpu(f"hf download Qwen/{MODEL_NAME} --local-dir {args.model_dir}/{MODEL_NAME}")
    # The multimodal model keeps the text model's parameter names, so the text conversion applies.
    U.convert_checkpoint(
        model_name=MODEL_NAME,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        num_gpus_per_node=args.num_gpus_per_node,
        dir_dst=args.model_dir,
        hf_checkpoint=f"{args.model_dir}/{MODEL_NAME}",
        megatron_path=args.megatron_path,
    )
    env = " ".join(f"{k}={v}" for k, v in args.agent_env.items())
    catalog = " ".join(f"{args.catalog_dir}/{source}.jsonl.gz" for source in SOURCES)
    v2 = f" --cua-synth {args.cua_synth_catalog}" if args.cua_synth_catalog else ""
    U.exec_command_cpu(
        f"cd {command_utils.repo_base_dir} && {env} python -m {AGENT_MODULE} --write-prompts {args.prompt_file} "
        f"--split train {catalog}{v2}"
    )


def execute(args: ScriptArgs):
    U = args.create_backend()

    # A fresh --load directory starts the run from the --ref-load weights at rollout 0.
    ckpt_args = (
        f"--hf-checkpoint {args.model_dir}/{MODEL_NAME} "
        f"--ref-load {args.model_dir}/{MODEL_NAME}_torch_dist "
        f"--load {args.output_dir}/{args.run_id}/checkpoints "
        f"--save {args.output_dir}/{args.run_id}/checkpoints "
        f"--save-interval {args.save_interval} "
        f"--save-hf {args.output_dir}/{args.run_id}/hf/iter_{{rollout_id}} "
        "--megatron-to-hf-mode raw "
        "--custom-model-provider-path miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider "
    )

    # A round is 32 episodes x 8 in two optimizer steps, counted in episodes: each turn of an episode is its own
    # sample, since the request drops all but the last two screenshots.
    rollout_args = (
        f"--prompt-data {args.prompt_file} "
        "--input-key prompt "
        "--metadata-key metadata "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} "
        "--rollout-temperature 1.0 "
        "--rollout-max-response-len 1024 "
        "--max-seq-len 32768 "
        """--apply-chat-template-kwargs '{"enable_thinking": false}' """
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std "
    )

    sampler_args = (
        "--data-source-path miles.rollout.feedback_sampling.data_source.FeedbackDataSource "
        "--feedback-task-id-key id "
        "--feedback-task-selector gaussian "
        f"--feedback-source-quotas {args.quotas} "
        "--feedback-resample-seed-sources mobilegym "
    )

    agentic_args = (
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        f"--custom-agent-function-path {AGENT_MODULE}.run "
        f"--custom-rm-path {AGENT_MODULE}.reward_func "
        "--use-session-server v2 "
        "--tito-model qwen38small "
        f"--session-server-workers {args.session_server_workers} "
        "--use-miles-router "
        "--multimodal-token-space-processing "
        "--sglang-enable-token-space-processor "
        f"--shared-media-dir {args.output_dir}/{args.run_id}/media "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--kl-coef 0.00 "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--use-tis "
    )

    # CPU Adam, as the 27B geo3k recipe runs it.
    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        "--optimizer-cpu-offload "
        "--overlap-cpu-optimizer-d2h-h2d "
        "--use-precision-aware-optimizer "
    )

    perf_args = (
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

    # One GPU per engine keeps the vision tower unsharded, as the trainer runs it.
    sglang_args = (
        "--rollout-num-gpus-per-engine 1 " "--sglang-mem-fraction-static 0.6 " "--sglang-mm-processor-worker-num 16 "
    )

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
        f"{sampler_args} "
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

    env = {"PYTHONPATH": args.megatron_path, **args.agent_env}
    provision_provider(env, PROVIDER_CREDENTIALS["e2b"], arg_path=args.e2b_api_key_file)
    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        megatron_path=args.megatron_path,
        extra_env_vars=env,
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
