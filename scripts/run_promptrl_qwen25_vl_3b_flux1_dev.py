"""PromptRL (arXiv 2602.01382; code G-U-N/UniRL@53c28c9): a Qwen2.5-VL-3B-Instruct prompt refiner and FLUX.1-dev trained
together on one rollout, by `train_multi_policy.py` on 8 colocated GPUs (`examples/experimental/promptrl/joint.py`).

Paper settings (appendix training table): per prompt 8 images, 2 from the original prompt and 6 from the refiner's
rewrites, each with its own noise; reward 1.0 x format + 1.0 x the task's generation reward; 8 prompts x 8 images per
step on 8 GPUs, one optimizer step per model; 512x512, 20 steps all SDE; LR 3e-7 (DiT) and 1e-6 (refiner); KL 4e-3
(DiT) and 1e-2 (refiner, k3, to the initial model). The refiner samples one user turn at temperature 1.0 and top-k 50,
up to 512 tokens, and scores the full vocabulary, as the release's HF generate does. The DiT's settings where the paper is
silent are the FLUX recipe's (`scripts/run_flux1_dev_flow_grpo_ocr.py`); the refiner's are the release's: AdamW
(0.9, 0.999) with no weight decay, gradient clip 1.0. Both LRs decay linearly to 0 with no warmup over 5 epochs of the
prompt set, as the release's one HF Trainer scheduler does under its --num_train_epochs 5: 5 x ceil(19,653 / 8) =
12,285 optimizer steps for OCR and 31,250 for GenEval at 8 prompts per rollout, whatever --num-rollout is. Each model
steps once per rollout, so both are at the same point of their schedules. The default 500 rollouts are the paper's 32K
images of its OCR runs (Fig. 5b).

`--flow-only` trains FLUX.1-dev alone (`train.py`, one policy): 8 images from the original prompt, the same data,
generation reward and DiT settings, and no format reward.

FLUX.1-dev is gated on the Hugging Face Hub, so export HF_TOKEN or pass --flux-path to a local copy. `prepare` installs
the OCR reward's PaddleOCR (CPU) when the image lacks it and builds the prompts from FlowGRPO's files with
`examples/experimental/promptrl/make_data.py`. The GenEval task needs `geneval_server.py` processes, which run outside
the job (`examples/experimental/promptrl/README.md`); pass their URLs.

The launch assumes the node is its own: before it starts it kills every sglang, miles and redis process on the host,
and Ray too unless MILES_SCRIPT_EXTERNAL_RAY=1. On a node other jobs share, start a Ray head of your own, export
RAY_ADDRESS and MILES_SCRIPT_EXTERNAL_RAY=1, and pass --graceful-ray-stop, which skips that sweep.

Args:
    --task: ocr or geneval, the prompts and the generation reward.
    --flow-only: train FLUX.1-dev alone, without the refiner.
    --num-rollout: rollouts to train; each is --rollout-batch-size prompts x 8 images and one optimizer step per model.
    --rollout-batch-size: prompts per rollout, 8 in the paper; the LR horizon is 5 epochs of the prompt set at it.
    --num-gpus: GPUs of the one node, shared by every trainer and engine.
    --refiner-path, --flux-path: local model directories; downloaded under --model-dir when empty.
    --geneval-urls: comma-separated geneval_server.py URLs, for --task geneval.
    --save-interval: rollouts between checkpoints; 0 saves none.
    --dump-train-data: write what each sample trains on, one JSON per policy and rollout, under the run's output dir.
    --extra-args: appended to the train argv.

    python scripts/run_promptrl_qwen25_vl_3b_flux1_dev.py
    python scripts/run_promptrl_qwen25_vl_3b_flux1_dev.py --flow-only
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import typer
import yaml
from scripts.run_sd35_medium_flow_grpo_ocr import _OCR_DEPS_INSTALL

from miles.utils.external_utils import command_utils

REFINER = "Qwen/Qwen2.5-VL-3B-Instruct"
FLUX = "black-forest-labs/FLUX.1-dev"
FLOW_GRPO_REPO = "https://github.com/yifan123/flow_grpo.git"
FLOW_GRPO_COMMIT = "879042c"
TASK_SOURCES = {"ocr": "dataset/ocr/train.txt", "geneval": "dataset/geneval/train_metadata.jsonl"}
# The prompts make_data.py writes from each source, and the release's epochs over them.
TRAIN_PROMPTS = {"ocr": 19_653, "geneval": 50_000}
LR_DECAY_EPOCHS = 5
RECIPE = "examples.experimental.promptrl"
JOINT = f"{RECIPE}.joint"
REFINER_ID, FLUX_ID = "refiner", "flux"
IMAGES_PER_PROMPT = 8
REWRITES_PER_PROMPT = 6

REFINER_LR, FLUX_LR = 1e-6, 3e-7
# The DiT's own settings besides its LR, run-wide in the flow-only run and the flux trainer's overrides in the joint one.
_FLUX_TRAINER = dict(eps_clip=1e-4)
# The refiner's text engine shares each GPU with a FLUX engine.
_REFINER_ENGINE = dict(mem_fraction_static=0.25)


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    task: str = "ocr"
    flow_only: bool = False
    num_rollout: int = 500
    rollout_batch_size: int = 8
    num_gpus: int = 8
    refiner_path: str = ""
    flux_path: str = ""
    geneval_urls: str = "http://127.0.0.1:18300"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    save_interval: int = 0
    dump_train_data: bool = False
    extra_args: str = ""

    def __post_init__(self):
        assert self.task in TASK_SOURCES, f"--task is one of {sorted(TASK_SOURCES)}, got {self.task}"
        assert not (self.flow_only and self.dump_train_data), "--dump-train-data dumps the joint run's two policies"

    @property
    def resolved_refiner_path(self) -> str:
        return self.refiner_path or f"{self.model_dir}/{REFINER.split('/')[1]}"

    @property
    def resolved_flux_path(self) -> str:
        return self.flux_path or f"{self.model_dir}/{FLUX.split('/')[1]}"

    @property
    def recipe_data_dir(self) -> str:
        return f"{self.data_dir}/promptrl"

    @property
    def prompt_data(self) -> str:
        return f"{self.recipe_data_dir}/{self.task}_train.jsonl"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir}/{self.run_id}"

    @property
    def lr_decay_iters(self) -> int:
        return LR_DECAY_EPOCHS * math.ceil(TRAIN_PROMPTS[self.task] / self.rollout_batch_size)


def prepare(args: ScriptArgs) -> None:
    U = args.create_backend()
    U.exec_command_cpu(_OCR_DEPS_INSTALL)
    # Fetch PaddleOCR's models once; the reward pool's workers would each download them and race on a cold cache.
    U.exec_command_cpu(
        f"PYTHONPATH={command_utils.repo_base_dir} python -c "
        "'from miles.rollout.rm_hub.ocr import OcrScorer; OcrScorer()'"
    )
    flow_grpo = f"{args.recipe_data_dir}/flow_grpo"
    U.exec_command_cpu(
        f"mkdir -p {args.recipe_data_dir} && ([ -d {flow_grpo} ] || git clone {FLOW_GRPO_REPO} {flow_grpo}) "
        f"&& git -C {flow_grpo} checkout {FLOW_GRPO_COMMIT}"
    )
    U.exec_command_cpu(
        f"cd {command_utils.repo_base_dir} && python -m {RECIPE}.make_data {args.task} "
        f"{flow_grpo}/{TASK_SOURCES[args.task]} {args.prompt_data}"
    )
    if not args.flow_only and not args.refiner_path:
        U.exec_command_cpu(f"hf download {REFINER} --local-dir {args.resolved_refiner_path}")
    if not args.flux_path:
        U.exec_command_cpu(f"hf download {FLUX} --local-dir {args.resolved_flux_path}")


def execute(args: ScriptArgs) -> None:
    args.create_backend().execute_train(
        train_args=_train_args(args),
        num_gpus_per_node=args.num_gpus,
        megatron_model_type=None,
        train_script="train.py" if args.flow_only else "train_multi_policy.py",
        # The refiner's SGLang engine refuses expandable segments (torch_memory_saver), so only the trainers get them.
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"} if args.flow_only else {},
    )


def _train_args(args: ScriptArgs) -> str:
    policy_args = _flow_only_policy_args(args) if args.flow_only else _joint_policy_args(args)
    return (
        f"{policy_args} {_image_args()} {_reward_args(args)} {_dit_args()} {_optimizer_args(args)} {_misc_args(args)} "
        f"{args.extra_args}"
    )


def _joint_policy_args(args: ScriptArgs) -> str:
    """The run's own arguments are the refiner's; the flux trainer overrides its own."""
    megatron_config = dict(
        trainers=[
            dict(model_id=REFINER_ID),
            dict(
                model_id=FLUX_ID,
                overrides=dict(
                    model_kind="diffusion",
                    loss_type="flow_grpo",
                    hf_checkpoint=args.resolved_flux_path,
                    global_batch_size=args.rollout_batch_size * IMAGES_PER_PROMPT,
                    use_kl_loss=False,
                    lr=FLUX_LR,
                    **_FLUX_TRAINER,
                ),
            ),
        ]
    )
    sglang_config = dict(
        sglang=[
            dict(
                name=REFINER_ID,
                update_weights=True,
                server_groups=[dict(worker_type="regular", num_gpus=args.num_gpus, overrides=_REFINER_ENGINE)],
            ),
            dict(
                name=FLUX_ID,
                model_path=args.resolved_flux_path,
                update_weights=True,
                server_groups=[dict(worker_type="regular", engine_kind="diffusion", num_gpus=args.num_gpus)],
            ),
        ]
    )
    dump_args = f"--promptrl-dump-dir {args.run_dir}/train_data " if args.dump_train_data else ""
    return (
        f"--hf-checkpoint {args.resolved_refiner_path} --ref-load {args.resolved_refiner_path} "
        f"--megatron-config {command_utils.encode_pseudo_file(yaml.dump(megatron_config))} "
        f"--sglang-config {command_utils.encode_pseudo_file(yaml.dump(sglang_config))} "
        f"{_checkpoint_args(args)}"
        f"--prompt-data {args.prompt_data} --input-key messages --apply-chat-template "
        f"--global-batch-size {args.rollout_batch_size * REWRITES_PER_PROMPT} "
        "--rollout-temperature 1.0 --rollout-top-k 50 --rollout-max-response-len 512 "
        # Else SGLang keeps Qwen's stop token in the text an untagged rewrite renders; the release skips it too.
        "--rollout-skip-special-tokens "
        "--disable-sampling-support-replay "
        "--use-kl-loss --kl-loss-type k3 --kl-loss-coef 1e-2 "
        f"--train-env-vars '{json.dumps(dict(PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))}' "
        f"--rollout-function-path {JOINT}.PromptRLRolloutFn "
        f"--custom-convert-samples-to-train-data-path {JOINT}.convert_samples_to_train_data "
        f"--custom-reward-post-process-path {JOINT}.post_process_rewards "
        f"{dump_args}"
        "--diffusion-microgroup-size 1 "
    )


def _flow_only_policy_args(args: ScriptArgs) -> str:
    return (
        f"--hf-checkpoint {args.resolved_flux_path} --model-kind diffusion "
        f"{_checkpoint_args(args)}"
        f"--prompt-data {args.prompt_data} --input-key prompt "
        f"--global-batch-size {args.rollout_batch_size * IMAGES_PER_PROMPT} "
        + "".join(f"--{name.replace('_', '-')} {value} " for name, value in _FLUX_TRAINER.items())
        + f"--custom-rm-path {JOINT}.generation_reward "
        "--diffusion-microgroup-size 8 "
    )


def _checkpoint_args(args: ScriptArgs) -> str:
    if not args.save_interval:
        return ""
    return f"--save {args.run_dir}/checkpoints --save-interval {args.save_interval} "


def _image_args() -> str:
    return (
        "--diffusion-num-steps 20 "
        "--diffusion-guidance-scale 3.5 "
        "--diffusion-noise-level 0.8 "
        "--diffusion-height 512 "
        "--diffusion-width 512 "
        "--diffusion-num-sde-steps 20 "
        "--diffusion-sde-window-range 0,20 "
    )


def _reward_args(args: ScriptArgs) -> str:
    recipe = Path(command_utils.repo_base_dir) / "examples/experimental/promptrl"
    pools = yaml.safe_load((recipe / "reward_pools.yaml").read_text())
    for pool in pools:
        if pool["name"] == "geneval":
            pool["scorer_kwargs"]["urls"] = args.geneval_urls.split(",")
    return (
        f"--reward-pool-config {command_utils.encode_pseudo_file(yaml.dump(pools))} "
        f"--scorer-config {recipe}/scorers.yaml "
        "--reward-key reward "
        f"--custom-rollout-log-function-path {JOINT}.log_rollout_data "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {IMAGES_PER_PROMPT} "
        "--rollout-shuffle "
    )


def _dit_args() -> str:
    return (
        "--advantage-estimator grpo "
        "--diffusion-population-reward-std "
        "--diffusion-kl-beta 4e-3 "
        "--diffusion-kl-std noise_std "
        "--diffusion-train-next-latent sampled "
        "--diffusion-old-log-prob trainer "
        "--diffusion-lora-rank 0 "
        "--diffusion-forward-dtype bf16 "
        "--diffusion-dit-precision bf16 "
        "--diffusion-micro-batch-size-sample 2 "
        "--diffusion-micro-batch-size-tstep 4 "
    )


def _optimizer_args(args: ScriptArgs) -> str:
    lr = FLUX_LR if args.flow_only else REFINER_LR
    return (
        f"--lr {lr} --lr-decay-style linear --lr-decay-iters {args.lr_decay_iters} "
        "--adam-beta1 0.9 --adam-beta2 0.999 --weight-decay 0.0 --clip-grad 1.0 "
    )


def _misc_args(args: ScriptArgs) -> str:
    return (
        "--train-backend fsdp "
        "--micro-batch-size 1 "
        "--gradient-checkpointing "
        "--deterministic-mode "
        "--use-miles-router "
        "--sglang-server-concurrency 64 "
        "--update-weight-buffer-size 2147483648 "
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {args.num_gpus} "
        "--rollout-num-gpus-per-engine 1 "
        f"--num-gpus-per-node {args.num_gpus} "
        "--colocate "
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs) -> None:
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
