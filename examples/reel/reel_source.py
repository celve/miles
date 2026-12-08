"""What the REEL reward takes from REEL's own release, read from a pinned checkout and never copied into Miles.

``REEL_DIR`` names a checkout of github.com/xuhang07/REEL at ``REEL_COMMIT`` (``python -m examples.reel.setup_reel <dir>`` makes one). The files
are checked by SHA-256 and read with ``ast``, never imported: REEL puts its own ``tools`` package first on ``sys.path``
at import, which would shadow Miles' ``tools``. REEL's code is under the LTX-2 Community License Agreement, so Miles
holds none of its text: the judge prompt, the user text, the weights, the tool names and the protocol penalties all
come from the checkout at runtime.
"""

import ast
import hashlib
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

REEL_COMMIT = "e9778ec114af"
REEL_URL = "https://github.com/xuhang07/REEL"
_REWARD = "verl_recipe/storymem_memory_policy_rl/gemini_reward.py"
_CONTRACTS = "verl_recipe/storymem_memory_policy_rl/contracts.py"
_TOOLS = "tools/storymem_policy/contract.py"
PINNED_SHA256 = {
    _REWARD: "6e1e5a539e498a1ca12894ee78d04452d5ff936cd1015d256da81d18aefe3875",
    _CONTRACTS: "0bc92861933e380689ecaadf0f3a1da6aa638377b2b498358ff5d9147a72ac29",
    _TOOLS: "d21a3733650b9a76e6fcb304a9fa1fed41f34628c5d244e38585a9ae3cd7434b",
}


@dataclass(frozen=True)
class Penalty:
    per_item: float
    cap: float


@dataclass(frozen=True)
class ReelSpec:
    """REEL's v1 single-shot reward settings, as its pinned files define them."""

    judge_instructions: str
    user_text_prefix: str
    video_layout: str
    single_weights: dict[str, float]
    tool_names: tuple[str, ...]
    trajectory_schema: str
    reward_input_schema: str
    failed_call_penalty: Penalty
    format_rejection_penalty: Penalty
    total_penalty_cap: float
    compaction: dict[str, int]


@cache
def load_spec(reel_dir: str | None = None) -> ReelSpec:
    root = Path(reel_dir or os.environ.get("REEL_DIR") or "")
    if not (root / _REWARD).is_file():
        raise FileNotFoundError(
            f"REEL's checkout is not at {str(root)!r}: set REEL_DIR to a checkout of {REEL_URL} at {REEL_COMMIT} "
            "(`python -m examples.reel.setup_reel <dir>` makes one)"
        )
    reward, contracts, tools = (_parse(root, name) for name in (_REWARD, _CONTRACTS, _TOOLS))
    protocol = _function(reward, "_protocol_score_for_shot")
    return ReelSpec(
        judge_instructions=_flat_answer_shape(_module_value(reward, "_JUDGE_SYSTEM_PROMPT")),
        user_text_prefix=_user_text_prefix(_function(reward, "_run_reviews")),
        video_layout=_dict_value(_function(reward, "_review_payload"), "video_layout"),
        single_weights=_module_value(reward, "SINGLE_WEIGHTS"),
        tool_names=_module_value(tools, "CANONICAL_TOOL_NAMES"),
        trajectory_schema=_module_value(contracts, "TRAJECTORY_SCHEMA_VERSION"),
        reward_input_schema=_module_value(contracts, "REWARD_INPUT_SCHEMA_VERSION"),
        failed_call_penalty=_penalty(protocol, "runtime_rejection_penalty"),
        format_rejection_penalty=_penalty(protocol, "format_rejection_penalty"),
        total_penalty_cap=_min_call(protocol, "total_protocol_penalty").args[0].value,
        compaction=_keyword_defaults(_function(reward, "_compact_value")),
    )


def _parse(root: Path, name: str) -> ast.Module:
    data = (root / name).read_bytes()
    if (digest := hashlib.sha256(data).hexdigest()) != PINNED_SHA256[name]:
        raise ValueError(f"{root / name} has SHA-256 {digest}, not REEL {REEL_COMMIT}'s {PINNED_SHA256[name]}")
    return ast.parse(data)


def _module_value(module: ast.Module, name: str):
    """The literal first bound to ``name`` at module level."""
    for node in module.body:
        targets = (
            node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return ast.literal_eval(node.value)
    raise LookupError(name)


def _function(module: ast.Module, name: str) -> ast.FunctionDef:
    return next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)


def _assigned(function: ast.FunctionDef, name: str) -> ast.expr:
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.value
    raise LookupError(name)


def _min_call(function: ast.FunctionDef, name: str) -> ast.Call:
    call = _assigned(function, name)
    assert isinstance(call, ast.Call) and call.func.id == "min" and isinstance(call.args[0], ast.Constant), name
    return call


def _penalty(function: ast.FunctionDef, name: str) -> Penalty:
    """``name = min(<cap>, <per item> * <count>)``."""
    call = _min_call(function, name)
    product = call.args[1]
    assert isinstance(product, ast.BinOp) and isinstance(product.op, ast.Mult), name
    return Penalty(per_item=product.left.value, cap=call.args[0].value)


def _keyword_defaults(function: ast.FunctionDef) -> dict[str, int]:
    arguments = function.args
    return {
        arg.arg: ast.literal_eval(default)
        for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
    }


def _dict_value(function: ast.FunctionDef, key: str) -> str:
    for node in ast.walk(function):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=True):
                if isinstance(k, ast.Constant) and k.value == key:
                    return ast.literal_eval(v)
    raise LookupError(key)


def _user_text_prefix(function: ast.FunctionDef) -> str:
    """The f-string before the payload JSON, rendered for the single shot at position 0."""
    expression = _assigned(function, "user_text")
    assert isinstance(expression, ast.BinOp) and isinstance(expression.left, ast.JoinedStr)
    parts = []
    for part in expression.left.values:
        if isinstance(part, ast.Constant):
            parts.append(part.value)
        else:
            assert isinstance(part.value, ast.Name) and part.value.id == "episode_position"
            parts.append("0")
    return "".join(parts)


def _flat_answer_shape(prompt: str) -> str:
    """REEL's prompt with the ``"scores": {...}`` object of its answer shape unnested, since the judge client reads
    top-level numbers; every other line is REEL's."""
    lines = prompt.split("\n")
    start = lines.index('  "scores": {')
    end = lines.index("  },", start)
    inner = [line.removeprefix("  ") for line in lines[start + 1 : end]]
    inner[-1] += ","
    return "\n".join(lines[:start] + inner + lines[end + 1 :])
