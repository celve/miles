"""Flow-GRPO on FLUX.1-dev with the OCR reward, every DiT weight trained: PromptRL's flow-only setting
(arXiv 2602.01382, appendix training table), 8 GPUs colocated (FSDP DP=8 and eight sglang.multimodal_gen engines).

Paper: 512x512, 20 steps all SDE, LR 3e-7, KL 4e-3, 8 prompts x 8 images per step, FlowGRPO's OCR prompts and
reward. Where the paper is silent, PromptRL's release (G-U-N/UniRL@53c28c9): SDE noise 0.8, embedded guidance 3.5
with no true CFG, PPO clip 1e-4, KL over the transition's noise variance, population-std group advantages clamped
to +-5, AdamW (0.9, 0.999) with no weight decay, gradient clip 1.0, LR decayed linearly to 0 with no warmup over 5
epochs of the prompt set (HF Trainer's default schedule under the release's --num_train_epochs 5), bf16 forward. Each rollout is one optimizer step, as in the release. The trainer scores each transition at the fp32 draw
the engine's log-prob was taken at, as the release does, not at the bf16 latent the engine keeps, and its own
detached score is the ratio's old log-prob, so the ratio is 1 on that one step, as the release's is; the engine's
log-prob is logged against it. Deterministic kernels, as in the SD3.5 recipe, keep the KL reference equal to the step-1
policy bit for bit; they cost about 10% of training time on 2 H200s. The default 500 rollouts are 32K images of the
flow-only OCR line (Fig. 5b), which runs on to 77K; the LR horizon does not depend on them: 5 x ceil(19,653 / 8) =
12,285 optimizer steps at 8 prompts per rollout.

FLUX.1-dev is gated on the Hugging Face Hub, so export HF_TOKEN or pass --model-path to a local copy. `prepare`
installs the OCR reward's PaddleOCR (CPU) when the image lacks it.

The launch assumes the node is its own: before it starts it kills every sglang, miles and redis process on the host,
and Ray too unless MILES_SCRIPT_EXTERNAL_RAY=1. On a node other jobs share, start a Ray head of your own, export
RAY_ADDRESS and MILES_SCRIPT_EXTERNAL_RAY=1, and pass --graceful-ray-stop, which skips that sweep.

Args:
    --num-rollout: rollouts to train; each is --rollout-batch-size prompts x 8 images and one optimizer step.
    --rollout-batch-size: prompts per rollout, 8 in the paper; the LR horizon is 5 epochs of the prompt set at it.
    --num-gpus: GPUs of the one node, shared by the FSDP trainer and one engine each.
    --model-path: a local FLUX.1-dev diffusers directory; downloaded to --model-dir when empty.
    --save-interval: rollouts between checkpoints; 0 saves none.
    --extra-args: appended to the train argv.

    python scripts/run_flux1_dev_flow_grpo_ocr.py --num-rollout 500
"""

import math
from dataclasses import dataclass

import typer
from scripts.run_sd35_medium_flow_grpo_ocr import _OCR_DEPS_INSTALL, _REWARD_POOL_CONFIG, DATASET, DATASET_SUBSET

from miles.utils.external_utils import command_utils

MODEL = "black-forest-labs/FLUX.1-dev"
IMAGES_PER_PROMPT = 8
TRAIN_PROMPTS = 19_653  # flowgrpo_ocr/train.jsonl
LR_DECAY_EPOCHS = 5


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    num_rollout: int = 500
    rollout_batch_size: int = 8
    num_gpus: int = 8
    model_path: str = ""
    data_dir: str = "/root/datasets"
    model_dir: str = "/root/models"
    save_interval: int = 0
    extra_args: str = ""

    @property
    def resolved_model_path(self) -> str:
        return self.model_path or f"{self.model_dir}/FLUX.1-dev"

    @property
    def dataset_dir(self) -> str:
        return f"{self.data_dir}/{DATASET.split('/')[-1]}"

    @property
    def lr_decay_iters(self) -> int:
        return LR_DECAY_EPOCHS * math.ceil(TRAIN_PROMPTS / self.rollout_batch_size)


def prepare(args: ScriptArgs) -> None:
    U = args.create_backend()
    U.exec_command_cpu(_OCR_DEPS_INSTALL)
    # Fetch PaddleOCR's models once; the reward pool's workers would each download them and race on a cold cache.
    U.exec_command_cpu(
        f"PYTHONPATH={command_utils.repo_base_dir} python -c "
        "'from miles.rollout.rm_hub.ocr import OcrScorer; OcrScorer()'"
    )
    U.exec_command_cpu(
        f"hf download --repo-type dataset {DATASET} --include '{DATASET_SUBSET}/**' --local-dir {args.dataset_dir}"
    )
    if not args.model_path:
        U.exec_command_cpu(f"hf download {MODEL} --local-dir {args.resolved_model_path}")


def execute(args: ScriptArgs) -> None:
    U = args.create_backend()
    save_dir = f"{args.output_dir}/{args.run_id}/checkpoints"

    ckpt_args = f"--hf-checkpoint {args.resolved_model_path} --model-kind diffusion "
    if args.save_interval:
        ckpt_args += f"--save {save_dir} --save-interval {args.save_interval} "

    rollout_args = (
        f"--prompt-data {args.dataset_dir}/{DATASET_SUBSET}/train.jsonl "
        "--input-key input "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {IMAGES_PER_PROMPT} "
        f"--num-rollout {args.num_rollout} "
        f"--global-batch-size {args.rollout_batch_size * IMAGES_PER_PROMPT} "
        "--diffusion-microgroup-size 8 "
        "--diffusion-num-steps 20 "
        "--diffusion-guidance-scale 3.5 "
        "--diffusion-noise-level 0.8 "
        "--diffusion-height 512 "
        "--diffusion-width 512 "
        "--diffusion-num-sde-steps 20 "
        "--diffusion-sde-window-range 0,20 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--rm-type ocr "
        f"--reward-pool-config {command_utils.encode_pseudo_file(_REWARD_POOL_CONFIG)} "
        "--diffusion-population-reward-std "
        "--eps-clip 1e-4 "
        "--diffusion-kl-beta 4e-3 "
        "--diffusion-kl-std noise_std "
        "--diffusion-train-next-latent sampled "
        "--diffusion-old-log-prob trainer "
    )

    optimizer_args = (
        "--lr 3e-7 "
        "--lr-decay-style linear "
        f"--lr-decay-iters {args.lr_decay_iters} "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.999 "
        "--weight-decay 0.0 "
        "--clip-grad 1.0 "
    )

    sglang_args = (
        "--use-miles-router "
        "--sglang-server-concurrency 64 "
        "--diffusion-dit-precision bf16 "
        "--update-weight-buffer-size 2147483648 "
    )

    train_args = (
        "--train-backend fsdp "
        "--diffusion-lora-rank 0 "
        "--diffusion-forward-dtype bf16 "
        "--gradient-checkpointing "
        "--diffusion-micro-batch-size-sample 2 "
        "--diffusion-micro-batch-size-tstep 4 "
        "--deterministic-mode "
    )

    misc_args = (
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {args.num_gpus} "
        "--rollout-num-gpus-per-engine 1 "
        f"--num-gpus-per-node {args.num_gpus} "
        "--colocate "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {grpo_args} {optimizer_args} {sglang_args} "
            f"{train_args} {misc_args} {args.extra_args}"
        ),
        num_gpus_per_node=args.num_gpus,
        megatron_model_type=None,
        extra_env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs) -> None:
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
