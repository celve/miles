"""Miles launcher for AgenticVBench v1: isolated eval (debug_rollout_only) and GRPO training on Qwen3.8-27B or Qwen4-35B-A3B."""

from __future__ import annotations

import json
import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import typer

from miles.utils.external_utils import command_utils

HERE = Path(__file__).resolve().parent
HARBOR_DIR = HERE.parent / "harbor"
if str(HARBOR_DIR) not in sys.path:
    sys.path.insert(0, str(HARBOR_DIR))

import launch_common  # noqa: E402
from build_template import default_template_name  # noqa: E402


@dataclass(frozen=True)
class ModelSetup:
    megatron_model_type: str
    tito_model: str
    model_provider: str
    reasoning_parser: str
    tool_call_parser: str
    parallel_args: str
    engine_args: str
    gpu_args: str
    eval_gpu_args: str | None = None
    eval_engine_args: str | None = None
    convert_num_gpus: int | None = None  # the whole node
    convert_args: str = ""
    convert_env_vars: dict[str, str] | None = None
    env_vars: dict[str, str] = field(default_factory=dict)


MODELS = {
    "Qwen3.8-27B": ModelSetup(
        megatron_model_type="qwen3.8-27B",
        tito_model="qwen38small",
        model_provider="miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider",
        reasoning_parser="qwen3",
        tool_call_parser="qwen3_coder",
        parallel_args="--tensor-model-parallel-size 4 ",
        engine_args="--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.6 ",
        gpu_args="--actor-num-gpus-per-node {num_gpus_per_node} --colocate ",
    ),
    # Half of the node trains and half serves. A 65,536-token attempt fits on the trainers because TP 2 splits its
    # residual streams and fused_lm_head never holds its logits whole.
    "Qwen4-35B-A3B": ModelSetup(
        megatron_model_type="qwen4-35B-A3B",
        tito_model="qwen4",
        model_provider="miles_plugins.models.qwen3_8_next.model_provider.qwen4_mm_model_provider",
        reasoning_parser="qwen4",
        tool_call_parser="qwen4",
        parallel_args=(
            "--tensor-model-parallel-size 2 "
            "--expert-model-parallel-size {half_num_gpus_per_node} "
            "--expert-tensor-parallel-size 1 "
            "--model-name qwen4_exp "
            "--qkv-format thd "
            "--linear-attention-backend flashqla "
            "--log-probs-backend fused_lm_head "
            "--use-rollout-routing-replay "
        ),
        engine_args=(
            "--rollout-num-gpus-per-engine 2 "
            "--sglang-ep-size 2 "
            "--sglang-mem-fraction-static 0.7 "
            "--sglang-linear-attn-prefill-backend flashinfer "
            "--sglang-moe-runner-backend triton "
            "--sglang-chunked-prefill-size 8192 "
        ),
        eval_engine_args=(
            "--rollout-num-gpus-per-engine 2 "
            "--sglang-ep-size 2 "
            "--sglang-mem-fraction-static 0.7 "
            "--sglang-linear-attn-prefill-backend triton "
            "--sglang-moe-runner-backend triton "
            "--sglang-chunked-prefill-size 8192 "
        ),
        gpu_args="--actor-num-gpus-per-node {half_num_gpus_per_node} --rollout-num-gpus {half_num_gpus_per_node} ",
        eval_gpu_args="--rollout-num-gpus {num_gpus_per_node} ",
        convert_num_gpus=2,
        convert_args="--tensor-model-parallel-size 2 ",
        convert_env_vars={"CUDA_DEVICE_MAX_CONNECTIONS": "1"},  # Megatron requires it above TP 1
        env_vars={
            "SGLANG_DISABLE_MULTIMEM_AG": "1",
            "SGLANG_HEALTH_CHECK_TIMEOUT": "120",
            # inductor's compile pool deadlocks under the torch_memory_saver LD_PRELOAD
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
        },
    ),
}


def _from_env(var: str, default: str):
    return field(default_factory=lambda: os.environ.get(var, default))


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    mode: Literal["train", "debug_rollout_only"] = "train"
    model_name: Literal["Qwen3.8-27B", "Qwen4-35B-A3B"] = "Qwen3.8-27B"
    graceful_ray_stop: bool = True
    num_gpus_per_node: int = 8
    model_dir: str = "/scratch/lin4112/models"
    megatron_path: str = "/root/Megatron-LM"
    skip_prepare: bool = True

    prompt_data: str = "/scratch/lin4112/data/grpo12_train.jsonl"
    eval_prompt_data: str = ""
    lr: float = 1e-6
    eval_seed: int = 414900
    num_rollout: int = 6
    rollout_batch_size: int = 12
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int = 2
    max_response_len: int = 2048
    max_seq_len: int = 49152
    max_turns: int = 45
    max_images: int = 16
    vision_enabled: bool = True
    image_role: str = "tool"
    enable_thinking: bool = False
    reasoning_effort: str = "low"
    max_tokens_per_gpu: int = 8192
    eval_interval: int = 6
    n_samples_per_eval_prompt: int = 3
    save_interval: int = 2
    media_dir: str = ""
    inline_media: bool = False
    save_traces_dir: str = ""
    rollout_shuffle: bool = True
    extra_args: str = ""

    vbench_cache_dir: str = _from_env("VBENCH_CACHE_DIR", "/scratch/lin4112/cache")
    vbench_template_id: str = _from_env("VBENCH_TEMPLATE_ID", default_template_name())
    vbench_template_map_file: str = _from_env("VBENCH_TEMPLATE_MAP_FILE", "")
    vbench_whisper_url: str = _from_env("VBENCH_WHISPER_URL", "")
    vbench_kimi_url: str = _from_env("VBENCH_KIMI_URL", "")
    vbench_max_concurrent_uploads: int = field(
        default_factory=lambda: int(os.environ.get("VBENCH_MAX_CONCURRENT_UPLOADS", "32"))
    )
    harbor_env_type: str = _from_env("HARBOR_ENV_TYPE", "e2b")
    harbor_env_kwargs: str = _from_env("HARBOR_ENV_KWARGS", "")
    harbor_tasks_dir: str = _from_env("HARBOR_TASKS_DIR", "/scratch/lin4112/tasks")
    harbor_trials_dir: str = _from_env("HARBOR_TRIALS_DIR", "")
    agent_model_name: str = _from_env("AGENT_MODEL_NAME", "model")
    agent_timeout: int = field(default_factory=lambda: int(os.environ.get("AGENT_TIMEOUT", "1800")))
    verifier_timeout: int = field(default_factory=lambda: int(os.environ.get("HARBOR_VERIFIER_TIMEOUT_SEC", "1800")))
    daytona_api_key_file: str = _from_env("DAYTONA_API_KEY_FILE", "")
    e2b_api_key_file: str = _from_env("E2B_API_KEY_FILE", "")
    modal_config_file: str = _from_env("MODAL_CONFIG_PATH", "")
    novita_api_key_file: str = _from_env("NOVITA_API_KEY_FILE", "")

    session_server_port: int = 30100
    session_server_workers: int = 4
    session_server_external_host: str = ""
    agent_worker: str = ""
    sglang_router_port: int = 31100
    concurrency_per_engine: int = 2


def _media_args(args: ScriptArgs) -> str:
    if not args.inline_media:
        return f"--shared-media-dir {args.media_dir or f'{args.output_dir}/{args.run_id}/media'} "
    if args.media_dir:
        raise ValueError("--media-dir and --inline-media are alternatives")
    return "--inline-media "


def _chat_template_kwargs(args: ScriptArgs) -> str:
    if args.enable_thinking:
        payload: dict[str, object] = {"enable_thinking": True, "reasoning_effort": args.reasoning_effort}
    else:
        payload = {"enable_thinking": False}
    return f"--apply-chat-template-kwargs {shlex.quote(json.dumps(payload))} "


def _resolved_env_kwargs(args: ScriptArgs) -> str:
    raw = json.loads(args.harbor_env_kwargs) if args.harbor_env_kwargs.strip() else {}
    raw.setdefault("prebuilt_template_id", args.vbench_template_id)
    return json.dumps(raw)


def _worker_env(args: ScriptArgs) -> dict[str, str]:
    orig_kwargs = args.harbor_env_kwargs
    orig_trials = args.harbor_trials_dir
    args.harbor_env_kwargs = _resolved_env_kwargs(args)
    args.harbor_trials_dir = orig_trials or f"{args.output_dir}/{args.run_id}/trials"
    try:
        base = launch_common.harbor_env_vars(args, agent_worker=bool(args.agent_worker))
    finally:
        args.harbor_env_kwargs = orig_kwargs
        args.harbor_trials_dir = orig_trials
    out = {
        **base,
        "VBENCH_CACHE_DIR": args.vbench_cache_dir,
        "VBENCH_TEMPLATE_ID": args.vbench_template_id,
        "VBENCH_MAX_IMAGES": str(args.max_images),
        "VBENCH_VISION_ENABLED": "true" if args.vision_enabled else "false",
        "VBENCH_IMAGE_ROLE": args.image_role,
        "VBENCH_MAX_CONCURRENT_UPLOADS": str(args.vbench_max_concurrent_uploads),
        "HARBOR_VERIFIER_TIMEOUT_SEC": str(args.verifier_timeout),
        "HARBOR_AGENT_MAX_ITERATIONS": str(args.max_turns),
        "AGENT_MAX_INPUT_TOKENS": str(args.max_seq_len),
        "AGENT_MAX_OUTPUT_TOKENS": str(args.max_response_len),
    }
    if args.vbench_template_map_file:
        out["VBENCH_TEMPLATE_MAP_FILE"] = args.vbench_template_map_file
    if args.vbench_whisper_url:
        out["VBENCH_WHISPER_URL"] = args.vbench_whisper_url
    if args.vbench_kimi_url:
        out["VBENCH_KIMI_URL"] = args.vbench_kimi_url
    return out


def execute(args: ScriptArgs) -> None:
    U = args.create_backend()
    model = MODELS[args.model_name]
    run_dir = f"{args.output_dir}/{args.run_id}"
    model_path = f"{args.model_dir}/{args.model_name}"
    gpus = {"num_gpus_per_node": args.num_gpus_per_node, "half_num_gpus_per_node": args.num_gpus_per_node // 2}

    # Native eval enumerates each task once without the training scheduler's aborted-group refills.
    paired = args.mode == "debug_rollout_only"
    eval_data = args.prompt_data if paired else args.eval_prompt_data
    eval_count = args.n_samples_per_prompt if paired else args.n_samples_per_eval_prompt
    generator = "paired_eval.generate" if paired else "miles.rollout.generate_hub.agentic_tool_call.generate"

    ckpt_args = (
        f"--hf-checkpoint {model_path} "
        f"--ref-load {model_path}_torch_dist "
        f"--load {run_dir}/checkpoints "
        f"--save {run_dir}/checkpoints "
        f"--save-interval {args.save_interval} "
        f"--save-hf {run_dir}/hf/iter_{{rollout_id}} "
        "--megatron-to-hf-mode raw "
        f"--custom-model-provider-path {model.model_provider} "
    )

    rollout_args = (
        f"--prompt-data {args.prompt_data} "
        "--input-key prompt "
        f"--metadata-key {launch_common.METADATA_KEY} "
        f"{_chat_template_kwargs(args)}"
        f"--num-rollout {0 if paired else args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} "
        f"--rollout-max-response-len {args.max_response_len} "
        "--rollout-temperature 1.0 "
        "--rollout-top-p 1.0 "
        "--rollout-top-k -1 "
        f"--max-seq-len {args.max_seq_len} "
        + ("--rollout-shuffle " if args.mode == "train" and args.rollout_shuffle else ("--no-rollout-shuffle " if args.mode == "train" else ""))
        + f"--sglang-server-concurrency {args.concurrency_per_engine} "
    )

    eval_args = (
        (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data heldout {eval_data} "
            f"--n-samples-per-eval-prompt {eval_count} "
            "--eval-temperature 1.0 "
            "--eval-top-p 1.0 "
        )
        if eval_data
        else ""
    )

    agent_args = (
        f"--custom-generate-function-path {generator} "
        "--custom-agent-function-path agent_function.run "
        "--custom-rm-path agent_function.reward_func "
        "--rollout-function-path vbench_rollout.RolloutFn "
        + (
            "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
            if args.mode == "train"
            else ""
        )
        + f"--tito-model {model.tito_model} "
        + "--session-fit-max-seq-len "
        + f"--session-server-port {args.session_server_port} "
        + f"--session-server-workers {args.session_server_workers} "
        + (
            f"--session-server-external-host {args.session_server_external_host} "
            if args.session_server_external_host
            else ""
        )
        + (
            f"--custom-agent-function-mode worker --custom-agent-function-worker {args.agent_worker} "
            if args.agent_worker
            else ""
        )
    )

    session_image_args = (
        "--use-session-server v2 "
        "--multimodal-token-space-processing "
        "--sglang-enable-token-space-processor "
        f"{_media_args(args)}"
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--kl-coef 0.00 "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--eps-clip-c 3.0 "
        "--use-tis "
    )

    optimizer_args = (
        "--optimizer adam "
        f"--lr {args.lr} "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        "--optimizer-cpu-offload "
        "--overlap-cpu-optimizer-d2h-h2d "
        "--use-precision-aware-optimizer "
    )

    engine_args = model.eval_engine_args if paired and model.eval_engine_args else model.engine_args
    sglang_args = (
        """--sglang-mm-process-config '{"image_decoder":"pil"}' """
        f"{engine_args}"
        "--sglang-mm-processor-worker-num 16 "
        f"--sglang-tool-call-parser {model.tool_call_parser} "
        f"--sglang-reasoning-parser {model.reasoning_parser} "
        f"--sglang-router-port {args.sglang_router_port} "
    )

    perf_args = (
        f"{model.parallel_args.format(**gpus)}"
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
    )

    gpu_args_template = model.eval_gpu_args if paired and model.eval_gpu_args else model.gpu_args
    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--distributed-timeout-minutes 60 "
        "--update-weight-buffer-size 536870912 "
        f"--actor-num-nodes {args.num_nodes} "
        f"{gpu_args_template.format(**gpus)}"
    )

    debug_args = (
        f"--debug-rollout-only --sglang-enable-deterministic-inference --rollout-seed {args.eval_seed} "
        if paired
        else ""
    )
    traces_dir = args.save_traces_dir or f"{run_dir}/details"
    trace_args = f"--dump-details {traces_dir} " if traces_dir else ""

    train_args = (
        f"{ckpt_args}{rollout_args}{eval_args}{agent_args}{session_image_args}"
        f"{grpo_args}{optimizer_args}{perf_args}{sglang_args}{misc_args}"
        f"{debug_args}{trace_args}{args.extra_args}"
    )

    if not args.agent_worker:
        for data in filter(None, (args.prompt_data, args.eval_prompt_data)):
            launch_common.preflight_task_dirs(data, args.harbor_tasks_dir)

    U.execute_train(
        train_args=train_args,
        config=args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=model.megatron_model_type,
        megatron_path=args.megatron_path,
        extra_env_vars=model.env_vars | _worker_env(args),
        extra_python_paths=[str(HERE), *launch_common.agentic_pythonpath_dirs()],
    )


def prepare(args: ScriptArgs) -> None:
    U = args.create_backend()
    model = MODELS[args.model_name]
    U.convert_checkpoint(
        model_name=args.model_name,
        megatron_model_type=model.megatron_model_type,
        num_gpus_per_node=model.convert_num_gpus or args.num_gpus_per_node,
        extra_args=model.convert_args,
        command_env_vars=model.convert_env_vars,
        dir_dst=args.model_dir,
        hf_checkpoint=f"{args.model_dir}/{args.model_name}",
        megatron_path=args.megatron_path,
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs) -> None:
    if not args.skip_prepare and args.mode == "train":
        prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
