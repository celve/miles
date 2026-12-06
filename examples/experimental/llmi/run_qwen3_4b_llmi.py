"""LLM-I's GRPO recipe for Qwen3-4B-Instruct-2507 (https://github.com/ByteDance-BandAI/LLM-I, `recipe/llmi/llmi_grpo.sh`
at a20e409): the policy writes text with `<imgen>` tags, `reward.py` runs their tools and both judges, and GRPO trains.

The settings are `llmi_grpo.sh`'s: 32 prompts x 8 responses a step and one optimizer step per rollout, an 8k prompt and
24k response limit, one epoch of the 2,166 training prompts (67 steps), no KL, a token-mean loss, PPO clip 0.2 with
dual-clip 10, AdamW lr 1e-6 with 5 warmup steps and cosine decay to 1e-8, weight decay 0.1, gradient clip 1, and a
greedy pass over the 114 test prompts before training and every 10 steps. What differs is listed in the README:
Qwen-Image and Qwen-Image-Edit stand in for Seedream and SeedEdit, the policy and judges run on SGLang, and Miles
trains instead of veRL.

The job's GPUs, placed in this order across nodes of 8, hold the trainer, the policy's engines, the MLLM judge
(Qwen2.5-VL-72B-Instruct, one TP engine), the LLM judge (Qwen3-235B-A22B-Instruct-2507, one TP engine), and one
Qwen-Image and one Qwen-Image-Edit engine per GPU; the default fills 3 nodes so that each judge sits on one node:
node 0 the trainer, policy and MLLM judge, node 1 the LLM judge, node 2 the image engines. Miles numbers nodes by IP,
so the job needs a Ray cluster already joined across the nodes with its head on the lowest-IP node, and
MILES_SCRIPT_EXTERNAL_RAY=1 (the launcher refuses a multi-node run without it, since Miles would otherwise stop that
cluster and start a one-node one). `prepare` downloads on each node the models its engines load, under --model-dir on
that node, and on the head the data, the code tool's venv and the policy's Megatron checkpoint; the rollout process,
which runs the tools, stays on the head. Search calls SerpAPI with the key in $SERP_API_KEY; without one every search
tag fails.

Args:
    --train-gpus, --policy-gpus, --mllm-judge-gpus, --llm-judge-gpus, --diffusion-gpus, --edit-gpus: the layout; they
        add up to --num-nodes x 8, and neither judge may straddle a node.
    --model-dir, --data-dir: models and data; checkpoints, samples and images go under --output-dir.
    --num-rollout: stop after this many steps (unset: one epoch); --save-images keeps every tool image.

Example, on the head of a joined 3-node cluster:
    MILES_SCRIPT_EXTERNAL_RAY=1 RAY_ADDRESS=http://127.0.0.1:8265 python examples/experimental/llmi/run_qwen3_4b_llmi.py \
        --model-dir /scratch/models --data-dir /scratch/datasets --output-dir /scratch/out
"""

import os
from dataclasses import dataclass

import typer

from miles.utils.external_utils import command_utils

POLICY = "Qwen/Qwen3-4B-Instruct-2507"
LLM_JUDGE = "Qwen/Qwen3-235B-A22B-Instruct-2507"
MLLM_JUDGE = "Qwen/Qwen2.5-VL-72B-Instruct"
DIFFUSION = "Qwen/Qwen-Image"
EDIT = "Qwen/Qwen-Image-Edit"
DATASET = "ByteDance-BandAI/LLM-I"
MEGATRON_MODEL_TYPE = "qwen3-4B-Instruct-2507"
RECIPE = "examples.experimental.llmi"
GPUS_PER_NODE = 8
# LLM-I's vLLM judges ran with --max-model-len 32768, so a longer request fails there and scores 1s.
JUDGE_CONTEXT_LENGTH = 32768
# One epoch of LLM-I's 2,166 training prompts at 32 a step, the steps veRL spreads its lr schedule over.
EPOCH_STEPS = 2166 // 32
# LLM-I ran model code in its trainer's interpreter: numpy<2 as its requirements.txt pins, the pandas and matplotlib of
# its release (pandas 3 rejects the "M" and "Y" frequencies policy code uses), and scipy, which vLLM installs there.
CODE_LIBRARIES = "'matplotlib<3.11' 'pandas<3' 'seaborn==0.13.2' 'numpy<2' scipy pillow"

_SGLANG_CONFIG = """\
sglang:
  - name: policy
    server_groups:
      - {{worker_type: regular, num_gpus: {policy_gpus}}}
  - name: mllm_judge
    model_path: {mllm_judge_path}
    update_weights: false
    role: reward
    num_gpus_per_engine: {mllm_judge_gpus}
    server_groups:
      - {{worker_type: regular, num_gpus: {mllm_judge_gpus}, overrides: {{context_length: {context_length}}}}}
  - name: llm_judge
    model_path: {llm_judge_path}
    update_weights: false
    role: reward
    num_gpus_per_engine: {llm_judge_gpus}
    server_groups:
      - {{worker_type: regular, num_gpus: {llm_judge_gpus}, overrides: {{context_length: {context_length}}}}}
  - name: qwen_image
    model_path: {diffusion_path}
    update_weights: false
    server_groups:
      - worker_type: regular
        engine_kind: diffusion
        num_gpus: {diffusion_gpus}
        overrides: {{model_id: Qwen-Image, {resident}}}
  - name: qwen_image_edit
    model_path: {edit_path}
    update_weights: false
    server_groups:
      - worker_type: regular
        engine_kind: diffusion
        num_gpus: {edit_gpus}
        overrides: {{model_id: Qwen-Image-Edit, {resident}}}
"""
# Miles starts diffusion engines in SGLang's manual performance mode, which keeps its default CPU offload.
_RESIDENT = "dit_cpu_offload: false, text_encoder_cpu_offload: false, image_encoder_cpu_offload: false"


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    num_nodes: int = 3
    train_gpus: int = 2
    policy_gpus: int = 2
    mllm_judge_gpus: int = 4
    llm_judge_gpus: int = 8
    diffusion_gpus: int = 7
    edit_gpus: int = 1
    num_rollout: int | None = None
    save_images: bool = False
    save_interval: int = 10
    training_seed: int | None = None
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    megatron_path: str = "/root/Megatron-LM"
    extra_args: str = ""
    # The cluster is external and may be shared; the non-graceful cleanup pkills every sglang on the head.
    graceful_ray_stop: bool = True

    def __post_init__(self):
        layout = self.gpu_layout
        total = sum(layout.values())
        assert (
            total == self.num_nodes * GPUS_PER_NODE
        ), f"the layout {layout} needs {total} GPUs, not {self.num_nodes}x8"
        offset = 0
        for name, gpus in layout.items():
            if name in ("mllm_judge", "llm_judge"):
                assert offset // GPUS_PER_NODE == (offset + gpus - 1) // GPUS_PER_NODE, (
                    f"the {name}'s engine would span GPUs {offset}-{offset + gpus - 1}, across a node boundary; "
                    "reorder the layout so each judge sits on one node"
                )
            offset += gpus

    @property
    def gpu_layout(self) -> dict[str, int]:
        return {
            "trainer": self.train_gpus,
            "policy": self.policy_gpus,
            "mllm_judge": self.mllm_judge_gpus,
            "llm_judge": self.llm_judge_gpus,
            "qwen_image": self.diffusion_gpus,
            "qwen_image_edit": self.edit_gpus,
        }

    @property
    def models_by_node(self) -> dict[int, list[str]]:
        repos = {
            "trainer": POLICY,
            "policy": POLICY,
            "mllm_judge": MLLM_JUDGE,
            "llm_judge": LLM_JUDGE,
            "qwen_image": DIFFUSION,
            "qwen_image_edit": EDIT,
        }
        nodes: dict[int, list[str]] = {node: [] for node in range(self.num_nodes)}
        offset = 0
        for name, gpus in self.gpu_layout.items():
            for node in range(offset // GPUS_PER_NODE, (offset + gpus - 1) // GPUS_PER_NODE + 1):
                if gpus and repos[name] not in nodes[node]:
                    nodes[node].append(repos[name])
            offset += gpus
        return nodes

    def model_path(self, repo: str) -> str:
        return f"{self.model_dir}/{repo.split('/')[1]}"

    @property
    def recipe_data_dir(self) -> str:
        return f"{self.data_dir}/llmi"

    @property
    def code_python(self) -> str:
        return f"{self.recipe_data_dir}/code-venv/bin/python"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir}/{self.run_id}"


def prepare(args: ScriptArgs):
    _require_joined_cluster()
    U = args.create_backend()
    U.exec_command_multi_node(_download_models_command(args), num_nodes=args.num_nodes)
    U.exec_command_cpu(f"mkdir -p {args.recipe_data_dir}")
    U.exec_command_cpu(
        f"hf download --repo-type dataset {DATASET} --include train/train.parquet --include train/test.parquet "
        f"--local-dir {args.recipe_data_dir}"
    )
    for split in ("train", "test"):
        U.exec_command_cpu(
            f"cd {command_utils.repo_base_dir} && python -m {RECIPE}.make_data "
            f"{args.recipe_data_dir}/train/{split}.parquet {args.recipe_data_dir}/{split}.jsonl "
            f"--tokenizer {args.model_path(POLICY)}"
        )
    U.exec_command_cpu(
        f"([ -x {args.code_python} ] || python3 -m venv {args.recipe_data_dir}/code-venv) && "
        f"{args.code_python} -m pip install -q {CODE_LIBRARIES}"
    )
    U.convert_checkpoint(
        model_name=POLICY.split("/")[1],
        megatron_model_type=MEGATRON_MODEL_TYPE,
        num_gpus_per_node=args.train_gpus,
        dir_dst=args.model_dir,
        hf_checkpoint=args.model_path(POLICY),
        megatron_path=args.megatron_path,
    )


def execute(args: ScriptArgs):
    _require_joined_cluster()
    U = args.create_backend()
    U.execute_train(
        train_args=_train_args(args),
        num_gpus_per_node=GPUS_PER_NODE,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        megatron_path=args.megatron_path,
        extra_env_vars=_search_key_env(),
    )


def _require_joined_cluster() -> None:
    assert command_utils.get_bool_env_var("MILES_SCRIPT_EXTERNAL_RAY"), (
        "the LLM-I layout spans several nodes: join a Ray cluster across them (head on the lowest-IP node), set "
        "MILES_SCRIPT_EXTERNAL_RAY=1 and RAY_ADDRESS, and launch from the head; without it Miles stops that cluster "
        "and starts a one-node one"
    )


def _download_models_command(args: ScriptArgs) -> str:
    # {{node_rank}} counts the head first and then by IP, which is Miles' placement order when the head has the lowest IP.
    cases = " ".join(
        f"{node}) " + " && ".join(f"hf download {repo} --local-dir {args.model_path(repo)}" for repo in repos) + " ;;"
        for node, repos in args.models_by_node.items()
    )
    return f"mkdir -p {args.model_dir} && case {{{{node_rank}}}} in {cases} esac"


def _search_key_env() -> dict[str, str]:
    return {"SERP_API_KEY": key} if (key := os.environ.get("SERP_API_KEY")) else {}


def _train_args(args: ScriptArgs) -> str:
    policy_path = args.model_path(POLICY)
    ckpt_args = (
        f"--hf-checkpoint {policy_path} "
        f"--ref-load {policy_path}_torch_dist "
        f"--load {args.run_dir}/checkpoints --save {args.run_dir}/checkpoints --save-interval {args.save_interval} "
        "--megatron-to-hf-mode raw "
    )

    rollout_args = (
        f"--prompt-data {args.recipe_data_dir}/train.jsonl "
        "--input-key prompt "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--num-epoch 1 "
        f"{'' if args.num_rollout is None else f'--num-rollout {args.num_rollout} '}"
        "--rollout-batch-size 32 "
        "--n-samples-per-prompt 8 "
        # One optimizer step per rollout, as veRL's ppo_mini_batch_size = train_batch_size.
        "--global-batch-size 256 "
        "--rollout-max-response-len 24576 "
        "--rollout-temperature 1.0 "
        "--rollout-top-p 1.0 "
        "--rollout-top-k -1 "
        "--rollout-skip-special-tokens "
    )

    eval_args = (
        f"--eval-prompt-data llmi_test {args.recipe_data_dir}/test.jsonl "
        "--eval-interval 10 "
        "--n-samples-per-eval-prompt 1 "
        "--eval-temperature 0 "
        "--eval-max-response-len 24576 "
    )

    reward_args = (
        f"--custom-rm-path {RECIPE}.reward.llmi_rm "
        f"--custom-rollout-log-function-path {RECIPE}.reward.log_rollout_data "
        f"--custom-eval-rollout-log-function-path {RECIPE}.reward.log_eval_rollout_data "
        f"--llmi-sample-log {args.run_dir}/samples "
        f"--llmi-diffusion-max-concurrency {args.diffusion_gpus} "
        f"--llmi-edit-max-concurrency {args.edit_gpus} "
        f"--llmi-code-python {args.code_python} "
        f"{f'--llmi-image-dir {args.run_dir}/images ' if args.save_images else ''}"
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--eps-clip 0.2 "
        "--eps-clip-c 10 "
        "--entropy-coef 0.0 "
        # veRL's loss_agg_mode token-mean.
        "--calculate-per-token-loss "
    )

    optimizer_args = (
        "--optimizer adam --lr 1e-6 --lr-decay-style cosine --min-lr 1e-8 --lr-warmup-iters 5 "
        # Pinned so a run cut short by --num-rollout keeps the epoch's schedule instead of compressing it.
        f"--lr-decay-iters {EPOCH_STEPS} "
        "--weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 1.0 "
    )

    sglang_config = _SGLANG_CONFIG.format(
        policy_gpus=args.policy_gpus,
        mllm_judge_gpus=args.mllm_judge_gpus,
        llm_judge_gpus=args.llm_judge_gpus,
        diffusion_gpus=args.diffusion_gpus,
        edit_gpus=args.edit_gpus,
        mllm_judge_path=args.model_path(MLLM_JUDGE),
        llm_judge_path=args.model_path(LLM_JUDGE),
        diffusion_path=args.model_path(DIFFUSION),
        edit_path=args.model_path(EDIT),
        context_length=JUDGE_CONTEXT_LENGTH,
        resident=_RESIDENT,
    )
    sglang_args = (
        f"--sglang-config {command_utils.encode_pseudo_file(sglang_config)} "
        # The image routes exist only on Miles' router.
        "--router miles "
        f"--rollout-num-gpus {sum(args.gpu_layout.values()) - args.train_gpus} "
        "--rollout-num-gpus-per-engine 1 "
        "--sglang-mem-fraction-static 0.8 "
        "--pin-rollout-manager-to-head "
    )

    perf_args = (
        "--tensor-model-parallel-size 1 "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 32768 "
        # veRL's enable_gradient_checkpointing.
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
    )

    seed_args = (
        "" if args.training_seed is None else f"--seed {args.training_seed} --rollout-seed {args.training_seed} "
    )

    misc_args = (
        "--actor-num-nodes 1 " f"--actor-num-gpus-per-node {args.train_gpus} " f"--num-gpus-per-node {GPUS_PER_NODE} "
    )

    return (
        f"{ckpt_args} {rollout_args} {eval_args} {reward_args} {grpo_args} {optimizer_args} "
        f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)} "
        f"{sglang_args} {perf_args} {seed_args} {misc_args} {args.extra_args} "
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
