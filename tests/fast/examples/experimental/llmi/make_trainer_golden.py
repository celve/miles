"""Write ``trainer_golden.json``: the weight veRL's GRPO step gives each response token, and the weight decay its
optimizer gives each parameter, under ``llmi_grpo.sh``'s settings; ``test_trainer.py`` checks Miles gives the same.

It runs LLM-I's own veRL code from a checkout at a20e409 (https://github.com/ByteDance-BandAI/LLM-I):
``get_seqlen_balanced_partitions``, ``RayPPOTrainer._balance_batch``, ``agg_loss`` and ``masked_mean``, and the
``optim.AdamW(...)`` call of ``ActorRolloutRefWorker._build_model_optimizer``, the last three lifted from their files
by name. What lies between is veRL's batching as ``dp_actor.update_policy`` does it with ``use_dynamic_bsz=false``:
``DP_COMPUTE_PROTO`` hands rank r the r-th of world-size equal chunks, the Ulysses sharding manager all-gathers each
sequence-parallel pair's chunks, the one mini-batch splits into micro-batches, and each micro-batch's loss is divided
by the gradient accumulation. Ulysses' ``Gather.backward`` multiplies a rank's gradient by the sequence-parallel size
and FSDP averages gradients over the world, so a token's weight is its loss gradient times sp / world size.

  /path/to/python-with-torch tests/fast/examples/experimental/llmi/make_trainer_golden.py /path/to/LLM-I
"""

import ast
import importlib.util
import json
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).parent

# llmi_grpo.sh: 2 nodes x 8 GPUs, Ulysses SP 2, 32 prompts x 8 responses, one mini-batch, 4 sequences a micro-batch.
RECIPE = dict(world_size=16, sp=2, prompts=32, n=8, mini_batch_prompts=32, micro=4)
# The weight decay of llmi_grpo.sh's actor.optim, and Qwen3's parameters as Megatron names them, one layer, tiny.
OPTIM = {"lr": 1e-6, "weight_decay": 0.1}
PARAMS = [
    ["embedding.word_embeddings.weight", [32, 8]],
    ["decoder.layers.0.self_attention.linear_qkv.layer_norm_weight", [8]],
    ["decoder.layers.0.self_attention.linear_qkv.weight", [24, 8]],
    ["decoder.layers.0.self_attention.q_layernorm.weight", [4]],
    ["decoder.layers.0.self_attention.k_layernorm.weight", [4]],
    ["decoder.layers.0.self_attention.linear_proj.weight", [8, 8]],
    ["decoder.layers.0.mlp.linear_fc1.layer_norm_weight", [8]],
    ["decoder.layers.0.mlp.linear_fc1.weight", [32, 8]],
    ["decoder.layers.0.mlp.linear_fc2.weight", [8, 16]],
    ["decoder.final_layernorm.weight", [8]],
]


def _stub(name: str, **attrs) -> None:
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    sys.modules[name] = module


def _function(path: Path, name: str, namespace: dict):
    tree = ast.parse(path.read_text())
    (node,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def _assigned_call(path: Path, target: str) -> ast.Expression:
    tree = ast.parse(path.read_text())
    (node,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and any(isinstance(t, ast.Name) and t.id == target for t in n.targets)
    ]
    return ast.Expression(body=node.value)


def load_verl(root: Path) -> SimpleNamespace:
    for name in ("verl", "verl.utils"):
        _stub(name)
    _stub("verl.protocol", DataProto=object)
    _stub("verl.utils.device", get_device_name=lambda: "cpu")
    spec = importlib.util.spec_from_file_location(
        "verl.utils.seqlen_balancing", root / "verl/utils/seqlen_balancing.py"
    )
    balancing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(balancing)

    torch_functional = {"torch": torch}
    _function(root / "verl/utils/torch_functional.py", "masked_sum", torch_functional)
    _function(root / "verl/utils/torch_functional.py", "masked_mean", torch_functional)
    trainer = {
        "torch": torch,
        "DataProto": object,
        "get_seqlen_balanced_partitions": balancing.get_seqlen_balanced_partitions,
        "log_seqlen_unbalance": balancing.log_seqlen_unbalance,
    }
    return SimpleNamespace(
        balance_batch=_function(root / "verl/trainer/ppo/ray_trainer.py", "_balance_batch", trainer),
        agg_loss=_function(
            root / "verl/trainer/ppo/core_algos.py",
            "agg_loss",
            {"torch": torch, "verl_F": SimpleNamespace(**torch_functional)},
        ),
        adamw=compile(_assigned_call(root / "verl/workers/fsdp_workers.py", "actor_optimizer"), "adamw", "eval"),
    )


class Batch:
    """The part of a DataProto `_balance_batch` and the actor's batching touch: tensors split and reordered on dim 0."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.batch = tensors

    def reorder(self, indices: torch.Tensor) -> None:
        self.batch = {k: v[indices] for k, v in self.batch.items()}

    def split(self, size: int) -> list["Batch"]:
        return [Batch({k: v[i : i + size] for k, v in self.batch.items()}) for i in range(0, len(self), size)]

    def __len__(self) -> int:
        return len(next(iter(self.batch.values())))

    @classmethod
    def cat(cls, parts: list["Batch"]) -> "Batch":
        return cls({k: torch.cat([p.batch[k] for p in parts]) for k in parts[0].batch})


def token_weights(verl, *, prompt_lens, response_lens, world_size, sp, n, mini_batch_prompts, micro, **_) -> list:
    """Each sample's response-token weight in veRL's step gradient, in the samples' rollout order."""
    max_prompt, max_response = max(prompt_lens), max(response_lens)
    rows = range(len(prompt_lens))
    prompt_mask = torch.tensor([[int(j >= max_prompt - p) for j in range(max_prompt)] for p in prompt_lens])
    response_mask = torch.tensor([[int(j < r) for j in range(max_response)] for r in response_lens])
    batch = Batch(
        {
            "attention_mask": torch.cat([prompt_mask, response_mask], dim=1),
            "response_mask": response_mask,
            "rollout_index": torch.tensor(list(rows)),
        }
    )
    verl.balance_batch(SimpleNamespace(actor_rollout_wg=SimpleNamespace(world_size=world_size)), batch, metrics={})

    mini_batch_size = mini_batch_prompts * n // (world_size // sp)
    weights = [None] * len(rows)
    rank_chunks = batch.split(len(batch) // world_size)
    for dp_rank in range(world_size // sp):
        data = Batch.cat(rank_chunks[dp_rank * sp : (dp_rank + 1) * sp])
        (mini_batch,) = data.split(mini_batch_size)
        gradient_accumulation = mini_batch_size // micro
        for micro_batch in mini_batch.split(micro):
            loss_mat = torch.ones(micro_batch.batch["response_mask"].shape, dtype=torch.float64, requires_grad=True)
            loss = verl.agg_loss(loss_mat, micro_batch.batch["response_mask"], "token-mean") / gradient_accumulation
            loss.backward()
            for row, mask, index in zip(
                loss_mat.grad * sp / world_size,
                micro_batch.batch["response_mask"],
                micro_batch.batch["rollout_index"],
                strict=True,
            ):
                (weight,) = set(row[mask.bool()].tolist())
                weights[index] = weight
    return weights


def _case(seed: int, *, lengths, **settings) -> dict:
    rng = random.Random(seed)
    prompts, n = settings["prompts"], settings["n"]
    prompt_lens = [p for p in (rng.choice(lengths["prompt"]) for _ in range(prompts)) for _ in range(n)]
    response_lens = [rng.choice(lengths["response"]) for _ in range(prompts * n)]
    return settings | {"prompt_lens": prompt_lens, "response_lens": response_lens}


def weight_decays(verl) -> list[float]:
    module = torch.nn.Module()
    for i, (_, shape) in enumerate(PARAMS):
        module.register_parameter(f"p{i}", torch.nn.Parameter(torch.zeros(shape)))
    optim_config = SimpleNamespace(**OPTIM, get=OPTIM.get)
    optimizer = eval(verl.adamw, {"optim": torch.optim, "actor_module_fsdp": module, "optim_config": optim_config})
    decay = {id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]}
    return [decay[id(p)] for p in module.parameters()]


def main() -> None:
    verl = load_verl(Path(sys.argv[1]))
    cases = [
        _case(0, lengths={"prompt": range(150, 1500), "response": [*range(30, 3400), 24576]}, **RECIPE),
        _case(
            1,
            lengths={"prompt": [10, 20], "response": [5, 10, 10, 30]},
            world_size=4,
            sp=1,
            prompts=4,
            n=4,
            mini_batch_prompts=4,
            micro=2,
        ),
    ]
    for case in cases:
        case["weights"] = token_weights(verl, **case)
    golden = {"loss": cases, "params": PARAMS, "weight_decay": weight_decays(verl)}
    (HERE / "trainer_golden.json").write_text(json.dumps(golden) + "\n")


if __name__ == "__main__":
    main()
