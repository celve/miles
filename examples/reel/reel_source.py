"""What the REEL reward takes from REEL's own release, read from a pinned checkout and never copied into Miles.

``REEL_DIR`` names a checkout of REEL at ``paths.REEL_COMMIT``, the one the harness imports and the launcher's ``prepare``
clones. The files are checked by SHA-256 and read with ``ast``, never imported: REEL puts its own ``tools`` package first on ``sys.path``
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

from examples.reel.paths import REEL_COMMIT, REEL_REPO, ROOT_ENV_VAR

_REWARD = "verl_recipe/storymem_memory_policy_rl/gemini_reward.py"
_CONTRACTS = "verl_recipe/storymem_memory_policy_rl/contracts.py"
_TOOLS = "tools/storymem_policy/contract.py"
_LOOP = "verl_recipe/storymem_memory_policy_rl/online_agent_loop.py"
PINNED_SHA256 = {
    _REWARD: "6e1e5a539e498a1ca12894ee78d04452d5ff936cd1015d256da81d18aefe3875",
    _CONTRACTS: "0bc92861933e380689ecaadf0f3a1da6aa638377b2b498358ff5d9147a72ac29",
    _TOOLS: "d21a3733650b9a76e6fcb304a9fa1fed41f34628c5d244e38585a9ae3cd7434b",
    _LOOP: "7ad852a697073c5c77a502474fc47a0cf09c6b61a45c45ac5378ce7bc1a234d6",
}


@dataclass(frozen=True)
class Penalty:
    per_item: float
    cap: float


@dataclass(frozen=True)
class ReelSpec:
    """REEL's v1 reward settings, as its pinned files define them."""

    judge_instructions: str
    user_text_prefix: str
    # The prefix's pieces, with None where REEL writes the target shot's position.
    user_text_parts: tuple[str | None, ...]
    video_layout: str
    single_weights: dict[str, float]
    multi_weights: dict[str, float]
    # A multi-shot shot's return: this share of its own score plus the rest of the episode's.
    local_mix: float
    tool_names: tuple[str, ...]
    trajectory_schema: str
    reward_input_schema: str
    failed_call_penalty: Penalty
    format_rejection_penalty: Penalty
    total_penalty_cap: float
    compaction: dict[str, int]

    def user_text_at(self, position: int) -> str:
        """REEL's user text before the payload JSON, for the shot at ``position``."""
        return "".join(str(position) if part is None else part for part in self.user_text_parts)

    def position_line_and_rest(self, position: int) -> tuple[str, str]:
        """``user_text_at(position)`` cut after its first line, the only one that names the position."""
        head, rest = self.user_text_parts[:2], "".join(self.user_text_parts[2:])
        assert head[1] is None and None not in self.user_text_parts[2:] and rest.startswith("\n"), self.user_text_parts
        return head[0] + str(position), rest[1:]


@cache
def load_spec(reel_dir: str | None = None) -> ReelSpec:
    root = Path(reel_dir or os.environ.get(ROOT_ENV_VAR) or "")
    if not (root / _REWARD).is_file():
        raise FileNotFoundError(
            f"REEL's checkout is not at {str(root)!r}: set {ROOT_ENV_VAR} to a checkout of {REEL_REPO} at {REEL_COMMIT}"
        )
    reward, contracts, tools, loop = (_parse(root, name) for name in (_REWARD, _CONTRACTS, _TOOLS, _LOOP))
    protocol = _function(reward, "_protocol_score_for_shot")
    parts = _user_text_parts(_function(reward, "_run_reviews"))
    return ReelSpec(
        judge_instructions=_flat_answer_shape(_module_value(reward, "_JUDGE_SYSTEM_PROMPT")),
        user_text_prefix="".join("0" if part is None else part for part in parts),
        user_text_parts=parts,
        video_layout=_dict_value(_function(reward, "_review_payload"), "video_layout"),
        single_weights=_module_value(reward, "SINGLE_WEIGHTS"),
        multi_weights=_module_value(reward, "MULTI_WEIGHTS"),
        local_mix=_env_default(
            _method(loop, "StoryMemMemoryPolicyOnlineAgentLoop", "_run_episode_once"), "STORYMEM_RL_MULTI_LOCAL_MIX"
        ),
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
        raise ValueError(f"{root / name} has SHA-256 {digest}, not REEL {REEL_COMMIT[:12]}'s {PINNED_SHA256[name]}")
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


def _user_text_parts(function: ast.FunctionDef) -> tuple[str | None, ...]:
    """The f-string before the payload JSON, with None for each place it writes ``episode_position``."""
    expression = _assigned(function, "user_text")
    assert isinstance(expression, ast.BinOp) and isinstance(expression.left, ast.JoinedStr)
    parts: list[str | None] = []
    for part in expression.left.values:
        if isinstance(part, ast.Constant):
            parts.append(part.value)
        else:
            assert isinstance(part.value, ast.Name) and part.value.id == "episode_position"
            parts.append(None)
    return tuple(parts)


def _method(module: ast.Module, class_name: str, name: str) -> ast.AsyncFunctionDef | ast.FunctionDef:
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == name)


def _env_default(function: ast.AST, variable: str) -> float:
    """The default of the one ``_env_float(<variable>, <default>)`` call in ``function``."""
    (default,) = [
        node.args[1].value
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_env_float"
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == variable
    ]
    return float(default)


def _flat_answer_shape(prompt: str) -> str:
    """REEL's prompt with the ``"scores": {...}`` object of its answer shape unnested, since the judge client reads
    top-level numbers; every other line is REEL's."""
    lines = prompt.split("\n")
    start = lines.index('  "scores": {')
    end = lines.index("  },", start)
    inner = [line.removeprefix("  ") for line in lines[start + 1 : end]]
    inner[-1] += ","
    return "\n".join(lines[:start] + inner + lines[end + 1 :])
