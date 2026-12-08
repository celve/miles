"""PromptRL's prompt refiner (arXiv 2602.01382; code G-U-N/UniRL@53c28c9) on a frozen FLUX.1-dev: GRPO on
Qwen2.5-VL-3B-Instruct, text input, rewriting OCR or GenEval prompts that FLUX.1-dev renders through SGLang Diffusion
(`examples/experimental/promptrl/refiner.py`). FLUX is a second model in `--sglang-config` with `update_weights: false`
and is never trained.

The refiner's settings are PromptRL's, the paper first and the release where the paper is silent: per prompt 6 rewrites
and 8 images (2 from the original prompt), each image its own seed; reward 1.0 x format + 1.0 x the task's generation
reward; advantages over the 8, eps 1e-4, clamped to +-5; the loss on the 6 rewrites, on-policy, k3 KL 1e-2 to the initial
model, token mean per sequence then mean over sequences; 8 prompts per step and one optimizer step per rollout; AdamW
(0.9, 0.999), no weight decay, clip 1.0, LR 1e-6 decaying linearly to 0 with no warmup over 5 epochs of the prompt set
(12,285 steps for OCR, 31,250 for GenEval, whatever --num-rollout is); temperature 1.0, top-k 50, up to 512 tokens,
through Qwen2.5-VL's chat template, full-vocabulary log-probs. FLUX.1-dev renders at 512x512 in 20 steps with embedded
guidance 3.5 and no true CFG, through the engine's deterministic sampler; the paper samples SDE noise only because it
trains FLUX.

The job's GPUs on one node: the refiner's FSDP trainer (--train-gpus), its SGLang engine (--refiner-gpus) and one FLUX
engine per --flux-gpus GPU. Colocation is not used: the frozen FLUX engines would lose their weights when offloaded.

FLUX.1-dev is gated on the Hugging Face Hub, so export HF_TOKEN or pass --flux-path to a local copy. `prepare` installs
the OCR reward's PaddleOCR (CPU) when the image lacks it and builds the prompts from FlowGRPO's files. The GenEval task
needs `geneval_server.py` processes outside the job (`examples/experimental/promptrl/README.md`); pass their URLs.

The launch assumes the node is its own unless MILES_SCRIPT_EXTERNAL_RAY=1 and --graceful-ray-stop are set: before it
starts it kills every sglang, miles and redis process on the host.

Args:
    --task: ocr or geneval, the prompts and the generation reward.
    --num-rollout: rollouts to train; each is --rollout-batch-size prompts x 8 images and one optimizer step.
    --rollout-batch-size: prompts per rollout, 8 in the paper; the LR horizon is 5 epochs of the prompt set at it.
    --train-gpus, --refiner-gpus, --flux-gpus: the job's GPUs, all on one node.
    --refiner-path, --flux-path: local model directories; downloaded under --model-dir when empty.
    --geneval-urls: comma-separated geneval_server.py URLs, for --task geneval.
    --save-interval: rollouts between checkpoints; 0 saves none.
    --dump-train-data: write what each rewrite trains on, with its group's images, under the run's output dir.
    --extra-args: appended to the train argv.

    python scripts/run_promptrl_refiner_qwen25_vl_3b_flux1_dev.py
    python scripts/run_promptrl_refiner_qwen25_vl_3b_flux1_dev.py --task geneval --geneval-urls http://127.0.0.1:18300
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import typer
import yaml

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
REFINER_MODULE = f"{RECIPE}.refiner"
REFINER_ID, FLUX_ID = "refiner", "flux"
# The paper's n - m: rewrites per prompt; refiner.NUM_ORIGINAL images from the original prompt join them.
REWRITES_PER_PROMPT = 6
# FLUX.1-dev as PromptRL renders it; no negative prompt, so SGLang applies the guidance as FLUX's embedded guidance.
FLUX_REQUEST = dict(width=512, height=512, num_inference_steps=20, guidance_scale=3.5)

_OCR_DEPS = {"paddleocr": "2.9.1", "paddlepaddle": "2.6.2", "python-Levenshtein": "0.27.3"}
# Installs the pinned OCR stack unless exactly those versions are present. paddleocr's resolver downgrades numpy below
# 2 and adds GUI OpenCV wheels, so the image's numpy and headless OpenCV are restored afterwards; PaddleOCR 2.9 runs on
# them (miles.rollout.rm_hub.ocr patches the one numpy 2 gap).
_OCR_DEPS_INSTALL = (
    "python -c 'import importlib.metadata as m, sys; "
    f"sys.exit(any(m.version(p) != v for p, v in {json.dumps(_OCR_DEPS)}.items()))' 2>/dev/null || ("
    "set -e; "
    "NUMPY=$(python -c 'import numpy; print(numpy.__version__)'); "
    "OPENCV=$(pip show opencv-python-headless | sed -n 's/^Version: //p'); "
    f"pip install {' '.join(f'{p}=={v}' for p, v in _OCR_DEPS.items())}; "
    "pip uninstall -y opencv-python opencv-contrib-python; "
    'pip install "numpy==$NUMPY"; '
    'pip install --force-reinstall --no-deps "opencv-python-headless==$OPENCV")'
)


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = command_utils.create_run_id()
    task: str = "ocr"
    num_rollout: int = 782
    rollout_batch_size: int = 8
    train_gpus: int = 1
    refiner_gpus: int = 1
    flux_gpus: int = 6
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
        assert self.num_nodes == 1, "the recipe places its trainer and engines on one node"

    @property
    def num_gpus(self) -> int:
        return self.train_gpus + self.refiner_gpus + self.flux_gpus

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
    if not args.refiner_path:
        U.exec_command_cpu(f"hf download {REFINER} --local-dir {args.resolved_refiner_path}")
    if not args.flux_path:
        U.exec_command_cpu(f"hf download {FLUX} --local-dir {args.resolved_flux_path}")


def execute(args: ScriptArgs) -> None:
    args.create_backend().execute_train(
        train_args=_train_args(args),
        num_gpus_per_node=args.num_gpus,
        megatron_model_type=None,
    )


def _train_args(args: ScriptArgs) -> str:
    return (
        f"{_checkpoint_args(args)} {_rollout_args(args)} {_reward_args(args)} {_algorithm_args()} "
        f"{_optimizer_args(args)} {_sglang_args(args)} {_misc_args(args)} "
        f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)} {args.extra_args}"
    )


def _checkpoint_args(args: ScriptArgs) -> str:
    save = (
        f"--save {args.run_dir}/checkpoints --save-interval {args.save_interval} " if args.save_interval else ""
    )
    return f"--hf-checkpoint {args.resolved_refiner_path} --ref-load {args.resolved_refiner_path} {save}"


def _rollout_args(args: ScriptArgs) -> str:
    return (
        f"--prompt-data {args.prompt_data} --input-key messages --apply-chat-template --rollout-shuffle "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {REWRITES_PER_PROMPT} "
        f"--global-batch-size {args.rollout_batch_size * REWRITES_PER_PROMPT} "
        "--rollout-temperature 1.0 --rollout-top-k 50 --rollout-max-response-len 512 "
        # Else SGLang keeps Qwen's stop token in the text an untagged rewrite renders; the release skips it too.
        "--rollout-skip-special-tokens "
        # The trainer scores the full vocabulary, as the release's HF generate with top-k 50 then trains.
        "--disable-sampling-support-replay "
    )


def _reward_args(args: ScriptArgs) -> str:
    recipe = Path(command_utils.repo_base_dir) / "examples/experimental/promptrl"
    pools = yaml.safe_load((recipe / "reward_pools.yaml").read_text())
    for pool in pools:
        if pool["name"] == "geneval":
            pool["scorer_kwargs"]["urls"] = args.geneval_urls.split(",")
    dump = f"--promptrl-dump-dir {args.run_dir}/train_data " if args.dump_train_data else ""
    return (
        f"--reward-pool-config {command_utils.encode_pseudo_file(yaml.dump(pools))} "
        f"--scorer-config {recipe}/scorers.yaml "
        f"--group-rm --custom-rm-path {REFINER_MODULE}.refiner_group_reward --promptrl-generator-model {FLUX_ID} "
        "--reward-key reward "
        f"--custom-reward-post-process-path {REFINER_MODULE}.post_process_rewards "
        f"--custom-convert-samples-to-train-data-path {REFINER_MODULE}.convert_samples_to_train_data {dump}"
        f"--custom-rollout-log-function-path {REFINER_MODULE}.log_rollout_data "
    )


def _algorithm_args() -> str:
    return "--advantage-estimator grpo --use-kl-loss --kl-loss-type k3 --kl-loss-coef 1e-2 --entropy-coef 0.0 "


def _optimizer_args(args: ScriptArgs) -> str:
    return (
        f"--lr 1e-6 --lr-decay-style linear --lr-decay-iters {args.lr_decay_iters} --min-lr 0 --lr-warmup-iters 0 "
        "--adam-beta1 0.9 --adam-beta2 0.999 --weight-decay 0.0 --clip-grad 1.0 "
    )


def _sglang_args(args: ScriptArgs) -> str:
    sglang_config = dict(
        sglang=[
            dict(
                name=REFINER_ID,
                update_weights=True,
                server_groups=[dict(worker_type="regular", num_gpus=args.refiner_gpus)],
            ),
            dict(
                name=FLUX_ID,
                model_path=args.resolved_flux_path,
                update_weights=False,
                request_defaults=FLUX_REQUEST,
                # The responses carry the PNGs; SGLang's default output_path would also write every image to disk.
                server_groups=[
                    dict(
                        worker_type="regular",
                        engine_kind="diffusion",
                        num_gpus=args.flux_gpus,
                        overrides=dict(output_path=None),
                    )
                ],
            ),
        ]
    )
    return (
        f"--sglang-config {command_utils.encode_pseudo_file(yaml.dump(sglang_config))} "
        # The image route exists only on Miles' router.
        "--router miles "
        f"--rollout-num-gpus {args.refiner_gpus + args.flux_gpus} "
        "--rollout-num-gpus-per-engine 1 "
        "--sglang-server-concurrency 64 "
    )


def _misc_args(args: ScriptArgs) -> str:
    return (
        "--train-backend fsdp "
        "--micro-batch-size 1 "
        # Packed micro-batches: the Qwen2.5-VL adapter keeps packed rewrites apart, and the step's training is 3x faster.
        "--use-dynamic-batch-size --max-tokens-per-gpu 16384 "
        "--gradient-checkpointing "
        "--deterministic-mode "
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {args.train_gpus} "
        f"--num-gpus-per-node {args.num_gpus} "
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs) -> None:
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
