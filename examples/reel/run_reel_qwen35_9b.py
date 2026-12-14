"""REEL's single-shot GRPO stage (https://arxiv.org/abs/2610.16632) on Miles: REEL's SFT checkpoint of Qwen3.5-9B
(redflash6/sft, step 1034) plans each shot with REEL's nine memory tools (``agent.py``), Z-Image-Turbo makes its
reference images and MiniMax-H3 (ref2va) renders its clip, all frozen engines of the job.

The GRPO settings are REEL's (paper App. E.4), as LIN-3507's run took them: 4 requests x 8 episodes per step, AdamW at
5e-7, temperature 0.7, top-p 0.8, top-k 20, clip 0.2 with dual clip 3. KL is 0: Miles refuses top-p/top-k sampling
with a reference KL. H3 renders 5 s at a 480 short edge with 10 steps (REEL: 768, 30). The requests are
LIN-3507's REEL-style single shots (``prepare_data.py``), since REEL's are not released.

The reward is a path. With ``--judge`` it defaults to REEL's v1 single-shot reward (``reward.py``), and the judge always
brings a scorer config (``scorer_config.yaml`` unless ``--scorer-config`` names another); without one, the reward defaults
to ``smoke_reward.completion_reward`` (1 for a finished shot), for checking the harness.

Needs: the SFT checkpoint at ``<model-dir>/redflash6-sft``; Z-Image-Turbo and MiniMax-H3 under ``--model-dir``; the rows
at ``<data-dir>/reel/train.jsonl``, or ``train_window4.jsonl`` for windows (``prepare_data.py``). ``prepare`` clones REEL's code at its pin to ``--reel-dir`` and,
to train, converts the checkpoint.

Args:
    --rollout-only: episodes without training (Miles' --debug-rollout-only); the trainer's GPUs go to H3.
    --policy-gpus, --h3-gpus, --zimage-gpus, --judge-gpus, --train-gpus: the job's GPUs, one node.
    --reward-path, --scorer-config, --judge: the reward function, its scorers' YAML and the judge model under
        --model-dir (a frozen ``role: reward`` model named ``judge``).
    --window-size: 1 plays single shots; 4 plays REEL's 4-shot windows, one agent call per window and one sample per
        shot (each shot's conversation is its own). A window trains each shot as its own loss unit with REEL's per-shot
        credit (``credit.py``), so --global-batch-size counts shots: episodes x window size, one optimizer step per
        rollout. It needs REEL's reward (--judge), which drops a window without exactly one sample per shot.
    --judge-payload-first: a window's judge calls put the shared window payload before each shot's clip, so the
        judge's prefix cache holds it once per window (``reward._window_texts``); off asks as REEL's prompt orders it.
    --max-seq-len: where the session server cuts a shot's conversation.
    --model-dir, --data-dir, --output-dir: models, rows and the run's outputs; trajectories go to
        <output-dir>/<run-id>/episodes.
    --reel-dir: REEL's checkout (default <data-dir>/reel/REEL), kept outside this repository for its license.

Example:
    python -m examples.reel.run_reel_qwen35_9b --rollout-only --num-rollout 1  # from the Miles root
"""

import json
import shlex
from dataclasses import dataclass
from pathlib import Path

import typer
import yaml

from examples.reel.paths import (
    PAYLOAD_FIRST_ENV_VAR,
    RECORD_DIR_ENV_VAR,
    REEL_COMMIT,
    REEL_REPO,
    ROOT_ENV_VAR,
    WINDOW_SIZE,
)
from miles.utils.external_utils import command_utils
from miles.utils.file_arg_utils import PSEUDO_FILE_PREFIX, resolve_file_arg

CHECKPOINT = "redflash6-sft"
MEGATRON_MODEL_TYPE = "qwen3.5-9B"
RECIPE = "examples.reel"
TEMPLATE_KWARGS = {"enable_thinking": False}
# The SFT checkpoint's processor: images of 65536 to 262144 pixels; clips at 2 fps, 4 to 12 frames of 65536 pixels.
MM_PROCESS_CONFIG = {
    "image": {"min_pixels": 65536, "max_pixels": 262144},
    "video": {"fps": 2, "min_frames": 4, "max_frames": 12, "min_pixels": 4096, "max_pixels": 65536},
    "video_preprocessing_device": "cpu",
}
# The judge samples clips more densely than the policy: the settings its scores on REEL episodes were checked with.
JUDGE_MM_PROCESS_CONFIG = {"video": {"fps": 8, "min_frames": 16, "max_frames": 32}}
H3_DEFAULTS = {
    "task": "ref2va",
    "target": {"short_edge": 480, "aspect_ratio": "16:9"},
    "reference_resize_mode": "match",
    "num_inference_steps": 10,
}
ZIMAGE_DEFAULTS = {"width": 768, "height": 432, "num_inference_steps": 9, "guidance_scale": 0.0}


# What _check_window_scoring checks; a later copy in --extra-args would win in Miles' parser.
_WINDOW_SCORING_FLAGS = frozenset({"--custom-rm-path", "--scorer-config", "--custom-reward-post-process-path"})


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    rollout_only: bool = False
    num_gpus_per_node: int = 8
    train_gpus: int = 2
    policy_gpus: int = 1
    h3_gpus: int | None = None
    zimage_gpus: int = 1
    judge_gpus: int = 0
    reward_path: str | None = None
    scorer_config: str | None = None
    judge: str | None = None
    judge_payload_first: bool = False
    window_size: int = 1
    num_rollout: int = 400
    rollout_batch_size: int = 4
    n_samples_per_prompt: int = 8
    save_interval: int = 25
    max_seq_len: int = 65536
    max_response_len: int = 4096
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    h3_snapshot: str = "MiniMax-H3"
    zimage_snapshot: str = "Z-Image-Turbo"
    reel_dir: str | None = None
    # REEL's runs share linpool ranks with other jobs, so a launch stops only its own Ray processes.
    graceful_ray_stop: bool = True
    extra_args: str = ""

    def __post_init__(self):
        assert self.num_nodes == 1, "the recipe places its trainer and engines on one node"
        assert self.window_size in (1, WINDOW_SIZE), f"prepare_data writes single shots and {WINDOW_SIZE}-shot windows"
        if self.rollout_only:
            self.train_gpus = 0
        assert (self.judge is None) == (self.judge_gpus == 0), "--judge and --judge-gpus go together"
        assert (self.scorer_config is None) or self.judge, "--scorer-config scores with --judge"
        if self.reward_path is None:
            self.reward_path = f"{RECIPE}.reward.reward" if self.judge else f"{RECIPE}.smoke_reward.completion_reward"
        if self.judge:
            scorer_config = self.scorer_config or str(Path(__file__).with_name("scorer_config.yaml"))
            # A path is made absolute, since the job's driver does not run from the Miles root.
            inline = scorer_config.startswith(PSEUDO_FILE_PREFIX)
            self.scorer_config = scorer_config if inline else str(Path(scorer_config).resolve())
        if self.window_size > 1:
            self._check_window_scoring()
        assert not self.judge_payload_first or self.window_size > 1, "--judge-payload-first orders a window's judge"
        if self.h3_gpus is None:
            self.h3_gpus = (
                self.num_gpus_per_node - self.train_gpus - self.policy_gpus - self.zimage_gpus - self.judge_gpus
            )
        job_gpus = self.train_gpus + self.policy_gpus + self.h3_gpus + self.zimage_gpus + self.judge_gpus
        assert job_gpus == self.num_gpus_per_node and self.h3_gpus > 0, (
            f"the trainer ({self.train_gpus}), policy ({self.policy_gpus}), H3 ({self.h3_gpus}), Z-Image "
            f"({self.zimage_gpus}) and judge ({self.judge_gpus}) GPUs must fill --num-gpus-per-node"
        )
        if self.reel_dir is None:
            self.reel_dir = f"{self.data_dir}/reel/REEL"

    def _check_window_scoring(self) -> None:
        """A window needs REEL's reward on the run's judge: it drops a window without exactly one sample per shot,
        which the per-shot loss units and --global-batch-size rely on, and it asks the scorer named ``judge``."""
        assert (
            self.judge and self.reward_path == f"{RECIPE}.reward.reward"
        ), "a window needs REEL's reward and its judge: pass --judge, and no other --reward-path"
        entries = yaml.safe_load(resolve_file_arg(self.scorer_config)) or []
        names = [entry.get("name") for entry in entries]
        assert "judge" in names, f"a window's --scorer-config must name a scorer 'judge', not only {names}"
        judge = entries[names.index("judge")]
        assert (
            judge.get("backend") == "sglang" and judge.get("zero_on_failure") is False
        ), "a window's judge must be an sglang scorer with zero_on_failure: false; REEL drops a window it fails"
        overridden = sorted({token.split("=")[0] for token in shlex.split(self.extra_args)} & _WINDOW_SCORING_FLAGS)
        assert not overridden, f"a window's scoring is checked at launch, so --extra-args cannot set {overridden}"

    @property
    def policy_path(self) -> str:
        return f"{self.model_dir}/{CHECKPOINT}"

    @property
    def prompt_file(self) -> str:
        return "train.jsonl" if self.window_size == 1 else f"train_window{self.window_size}.jsonl"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir}/{self.run_id}"


def prepare(args: ScriptArgs):
    """REEL's code at its pin and, to train, the checkpoint's Megatron conversion."""
    U = args.create_backend()
    U.exec_command_cpu(
        f"[ -d {args.reel_dir} ] || git clone {REEL_REPO} {args.reel_dir}; "
        f"git -C {args.reel_dir} checkout {REEL_COMMIT}"
    )
    if args.rollout_only:
        return
    U.convert_checkpoint(
        model_name=CHECKPOINT,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        num_gpus_per_node=args.train_gpus,
        dir_dst=args.model_dir,
        hf_checkpoint=args.policy_path,
    )


def execute(args: ScriptArgs):
    U = args.create_backend()
    U.execute_train(
        train_args=_train_args(args),
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        extra_env_vars={ROOT_ENV_VAR: args.reel_dir, RECORD_DIR_ENV_VAR: f"{args.run_dir}/episodes"}
        | ({PAYLOAD_FIRST_ENV_VAR: "1"} if args.judge_payload_first else {}),
    )


def _sglang_config(args: ScriptArgs) -> str:
    diffusion = {"worker_type": "regular", "engine_kind": "diffusion", "num_gpus_per_engine": 1}
    models = [
        {
            "name": "policy",
            "server_groups": [
                {
                    "worker_type": "regular",
                    "num_gpus": args.policy_gpus,
                    "num_gpus_per_engine": 1,
                    # the checkpoint is stored in float32
                    "overrides": {"dtype": "bfloat16"},
                }
            ],
        },
        {
            "name": "h3",
            "model_path": f"{args.model_dir}/{args.h3_snapshot}",
            "update_weights": False,
            "request_defaults": H3_DEFAULTS,
            "request_timeout_secs": 1800,
            "server_groups": [diffusion | {"num_gpus": args.h3_gpus, "overrides": {"model_variant": "ref2va"}}],
        },
        {
            "name": "zimage",
            "model_path": f"{args.model_dir}/{args.zimage_snapshot}",
            "update_weights": False,
            "request_defaults": ZIMAGE_DEFAULTS,
            "request_timeout_secs": 600,
            "server_groups": [diffusion | {"num_gpus": args.zimage_gpus}],
        },
    ]
    if args.judge:
        judge_group = {
            "worker_type": "regular",
            "num_gpus": args.judge_gpus,
            "num_gpus_per_engine": args.judge_gpus,
            "overrides": {
                "mem_fraction_static": 0.8,
                "enable_token_space_processor": False,
                "mm_process_config": JUDGE_MM_PROCESS_CONFIG,
            },
        }
        models.append(
            {
                "name": "judge",
                "model_path": f"{args.model_dir}/{args.judge}",
                "update_weights": False,
                "role": "reward",
                "server_groups": [judge_group],
            }
        )
    return yaml.safe_dump({"sglang": models}, sort_keys=False)


def _train_args(args: ScriptArgs) -> str:
    episodes = args.rollout_batch_size * args.n_samples_per_prompt
    rollout_gpus = args.num_gpus_per_node - args.train_gpus
    encode = command_utils.encode_pseudo_file

    ckpt_args = (
        f"--hf-checkpoint {args.policy_path} "
        "--custom-model-provider-path miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider "
        + (
            ""
            if args.rollout_only
            else f"--ref-load {args.policy_path}_torch_dist --load {args.run_dir}/checkpoints "
            f"--save {args.run_dir}/checkpoints --save-interval {args.save_interval} "
            f"--save-hf {args.run_dir}/hf/step_{{rollout_id}} --megatron-to-hf-mode raw "
        )
    )

    rollout_args = (
        f"--prompt-data {args.data_dir}/reel/{args.prompt_file} --input-key messages --metadata-key metadata "
        "--rollout-shuffle "
        f"--num-rollout {args.num_rollout} --rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} --global-batch-size {episodes * args.window_size} "
        f"--rollout-max-response-len {args.max_response_len} --max-seq-len {args.max_seq_len} "
        "--rollout-temperature 0.7 --rollout-top-p 0.8 --rollout-top-k 20 "
        f"--save-debug-rollout-data {args.run_dir}/dump/rollout_{{rollout_id}}.pt "
        + ("--debug-rollout-only " if args.rollout_only else "")
    )

    agent_args = (
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        f"--custom-agent-function-path {RECIPE}.agent.run "
        f"--custom-rm-path {args.reward_path} "
        + (f"--scorer-config {shlex.quote(args.scorer_config)} " if args.scorer_config else "")
        + "--use-session-server v2 --tito-model qwen35 --router miles "
        + _window_args(args)
        + f"--apply-chat-template-kwargs '{json.dumps(TEMPLATE_KWARGS)}' "
        "--multimodal-token-space-processing --sglang-enable-token-space-processor "
        f"--sglang-mm-process-config '{json.dumps(MM_PROCESS_CONFIG)}' --sglang-image-processor-backend pil "
        f"--shared-media-dir {args.run_dir}/media "
    )

    sglang_args = (
        f"--sglang-config {encode(_sglang_config(args))} "
        f"--rollout-num-gpus {rollout_gpus} --rollout-num-gpus-per-engine 1 "
        f"--sglang-mem-fraction-static 0.6 --sglang-server-concurrency {episodes * 2} "
    )

    # Plain on-policy GRPO, as REEL's settings run: one optimizer step per rollout.
    grpo_args = (
        "--advantage-estimator grpo --eps-clip 0.2 --eps-clip-c 3 --kl-coef 0.00 --entropy-coef 0.00 "
        "--optimizer adam --lr 5e-7 --lr-decay-style constant --weight-decay 0.01 --adam-beta1 0.9 --adam-beta2 0.999 "
    )

    perf_args = (
        "--tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 "
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
        f"--use-dynamic-batch-size --max-tokens-per-gpu {args.max_seq_len} "
        "--attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 --attention-backend flash "
    )

    # Under --debug-rollout-only Miles sizes the absent trainer like the rollout, after Megatron has parsed this count.
    misc_args = (
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {args.train_gpus or rollout_gpus} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
    )

    return (
        ckpt_args
        + rollout_args
        + agent_args
        + sglang_args
        + grpo_args
        + perf_args
        + misc_args
        + command_utils.get_default_wandb_args(__file__, run_id=args.run_id)
        + args.extra_args
    )


def _window_args(args: ScriptArgs) -> str:
    """Each shot its own loss unit, with REEL's per-shot credit; --global-batch-size counts shots, so Megatron's
    train_iters falls K-fold short of the run's optimizer steps, and the LR schedule takes the steps explicitly."""
    if args.window_size == 1:
        return ""
    return (
        "--session-rollout-id-per-sample "
        f"--custom-reward-post-process-path {RECIPE}.credit.post_process "
        f"--lr-decay-iters {args.num_rollout} "
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
