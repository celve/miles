"""REEL's released code as this example uses it: its trained prompt, its runtime and the helpers of its RL loop.

REEL's runtime, prompts and media helpers are imported unchanged from the checkout ``checkout.reel_root()`` names. Its
veRL recipe's modules import veRL (or its ``tools`` package, which Miles' own ``tools`` shadows) at module level, so the
definitions this example calls from them are loaded from REEL's source on their own: the strict Qwen3.5 tool-call
parser and repair contract, the infrastructure-rejection rule, the state seed and runtime setup, the shot-to-shot carry,
and the windows its preprocessor cuts a story's shots into.
"""

import __future__

import ast
import asyncio
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from examples.reel.paths import REEL_COMMIT, REEL_REPO, ROOT_ENV_VAR, reel_root
from jsonschema import Draft202012Validator
from transformers.utils.chat_template_utils import render_jinja_template

from miles.utils.chat_template_utils import TEMPLATE_DIR

REEL_ROOT = reel_root()
if REEL_ROOT is None:
    raise ImportError(f"set {ROOT_ENV_VAR} to a checkout of {REEL_REPO} at {REEL_COMMIT[:12]}")
_head = subprocess.run(
    ["git", "-C", str(REEL_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
).stdout.strip()
if _head != REEL_COMMIT:
    raise ImportError(f"{REEL_ROOT} is at {_head or 'no git commit'}, not REEL's pinned {REEL_COMMIT[:12]}")
# Only REEL's ``tools`` directory, last: its modules' names are REEL's own, and REEL's root would shadow Miles' ``tools``.
if str(REEL_ROOT / "tools") not in sys.path:
    sys.path.append(str(REEL_ROOT / "tools"))

import reel_sft_prompt  # noqa: E402
from storymem_policy.contract import (  # noqa: E402
    CANONICAL_TOOL_NAMES,
    TOOL_PROTOCOL_VERSION,
    get_tool_schemas,
    tool_schema_hash,
)
from storymem_policy.runtime import MemoryPolicyRuntime  # noqa: E402
from storymem_policy.state import MemoryPolicyState  # noqa: E402
from storymem_policy_collector import CollectorConfig, StoryCollector, _build_registry, assign_pe_mode  # noqa: E402

# REEL's SFT checkpoint (redflash6/sft) was trained on the joint prompt-authoring profile, `reel_joint_v1`.
PROMPT_AUTHORING = True
SYSTEM_PROMPT: str = reel_sft_prompt.TRAINING_SYSTEM_PROMPT
SYSTEM_PROMPT_SHA256 = "sha256:3f9e85a89b545f5b79342bda1e9614de39d29cd570c6d29f2b37f7c8427d1741"
TOOL_SCHEMA_SHA256 = "sha256:e336f5646468693aac6318684b4c86a0563ee4852d4005955ac317f060da8a34"

if reel_sft_prompt.training_system_prompt_hash() != SYSTEM_PROMPT_SHA256:
    raise ImportError("REEL's SFT system prompt differs from the one its checkpoint was trained on")
if tool_schema_hash(prompt_authoring=PROMPT_AUTHORING) != TOOL_SCHEMA_SHA256:
    raise ImportError("REEL's tool schemas differ from the ones its checkpoint was trained on")

# The nine schemas recursively key-sorted, the order REEL's SFT export and its RL loop render them in.
TOOL_SCHEMAS: list[dict] = [
    json.loads(json.dumps(schema, sort_keys=True)) for schema in get_tool_schemas(prompt_authoring=PROMPT_AUTHORING)
]

_RECIPE = REEL_ROOT / "verl_recipe" / "storymem_memory_policy_rl"
_LOADED = {
    "contracts.py": ("STATE_SEED_SCHEMA_VERSION", "TRAJECTORY_SCHEMA_VERSION"),
    "policy_profile.py": ("pe_mode_for_profile",),
    "preprocess.py": (
        "_MEMORY_ID_RE",
        "_VALID_MODALITIES",
        "PreprocessError",
        "require_mapping",
        "require_nonnegative_int",
        "_memory_counter_floor",
        "_state_input_seed",
        "episode_windows",
        "_episode_id",
    ),
    "tools.py": (
        "canonical_json",
        "RawOpenAIToolSchema",
        "_SCHEMA_BY_NAME",
        "_INFRASTRUCTURE_REJECTION_CODES",
        "_SELECTOR_INFRASTRUCTURE_MARKERS",
        "_is_infrastructure_rejection",
        "_record_infrastructure_failure",
        "MemoryPolicyToolSession",
        "_direct_prompt_rejection",
        "CanonicalMemoryPolicyTool",
    ),
    "online_agent_loop.py": (
        "_FUNCTION_NAME_RE",
        "_PARAMETER_NAME_RE",
        "_TOOL_CALL_RE",
        "_PARAMETER_RE",
        "ToolCallFormatError",
        "_strict_json_loads",
        "_json_scalar_or_python_keyword",
        "_schema_allows_null",
        "_non_null_schema",
        "_parse_parameter_value",
        "_raw_schema",
        "_parse_qwen35_xml_tool_call",
        "parse_qwen35_xml_tool_call",
        "_required_nested_fields",
        "_format_repair_contract",
        "_safe_name",
        "_sha256_text",
        "_decode_state_seed",
        "_state_component_sha256",
        "_previous_evidence_from_final_bundle",
        "StoryMemMemoryPolicyOnlineAgentLoop._create_runtime",
        "StoryMemMemoryPolicyOnlineAgentLoop._inherit_online_state",
        "StoryMemMemoryPolicyOnlineAgentLoop._safe_format_error_message",
        "StoryMemMemoryPolicyOnlineAgentLoop._format_retry_has_turn_budget",
        "StoryMemMemoryPolicyOnlineAgentLoop._reject_malformed_tool_call",
        "_IM_START",
        "_IM_END",
        "_IMAGE_PLACEHOLDER",
        "_VIDEO_PLACEHOLDER",
        "_NO_THINK_GENERATION_PREFIX",
        "_render_qwen35_message_content",
        "render_qwen35_environment_fragment",
    ),
}


@dataclass(frozen=True)
class FunctionCall:
    """veRL's ``FunctionCall``, the parser's return type: ``arguments`` is canonical JSON."""

    name: str
    arguments: str


@dataclass
class ToolResponse:
    """veRL's ``ToolResponse``, the text half of what REEL's tools return."""

    text: str | None = None


# veRL's ``AgentState`` values REEL's format rejection returns.
AgentState = SimpleNamespace(GENERATING="generating", TERMINATED="terminated")


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _load_definitions(path: Path, names: Sequence[str], namespace: dict) -> None:
    """Run the top-level definitions ``names`` of ``path`` in ``namespace``, in file order, and nothing else.

    ``Class.method`` names a method, loaded as a plain function of that name; ``if FLAG:`` blocks follow ``FLAG``."""
    wanted, found, nodes = set(names), set(), []

    def visit(body: list) -> None:
        for node in body:
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id in namespace:
                visit(node.body if namespace[node.test.id] else node.orelse)
            elif isinstance(node, ast.ClassDef) and any(name.startswith(f"{node.name}.") for name in wanted):
                for method in node.body:
                    if isinstance(method, _FUNCTIONS) and f"{node.name}.{method.name}" in wanted:
                        nodes.append(type(method)(**{**vars(method), "decorator_list": []}))
                        found.add(f"{node.name}.{method.name}")
            elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)) and node.name in wanted:
                nodes.append(node)
                found.add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names_set = {t.id for t in targets if isinstance(t, ast.Name)} & wanted
                if names_set:
                    nodes.append(node)
                    found.update(names_set)

    visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body)
    if wanted - found:
        raise ImportError(f"{path} no longer defines {sorted(wanted - found)}")
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True), namespace)


_REEL: dict[str, Any] = {
    "__name__": __name__,
    "Any": Any,
    "Mapping": Mapping,
    "Sequence": Sequence,
    "Draft202012Validator": Draft202012Validator,
    "FunctionCall": FunctionCall,
    "ToolResponse": ToolResponse,
    "AgentState": AgentState,
    "CANONICAL_TOOL_NAMES": CANONICAL_TOOL_NAMES,
    "DIRECT_PROMPT": False,
    "get_tool_schemas": lambda: get_tool_schemas(prompt_authoring=PROMPT_AUTHORING),
    "SimpleNamespace": SimpleNamespace,
    "asyncio": asyncio,
    "dataclass": dataclass,
    "field": field,
    "uuid4": uuid4,
    "MemoryPolicyRuntime": MemoryPolicyRuntime,
    "MemoryPolicyState": MemoryPolicyState,
    "PROMPT_AUTHORING": PROMPT_AUTHORING,
    "Path": Path,
    "assign_pe_mode": assign_pe_mode,
    "copy": copy,
    "hashlib": hashlib,
    "json": json,
    "os": os,
    "re": re,
}
for _name, _definitions in _LOADED.items():
    _load_definitions(_RECIPE / _name, _definitions, _REEL)

STATE_SEED_SCHEMA_VERSION: str = _REEL["STATE_SEED_SCHEMA_VERSION"]
TRAJECTORY_SCHEMA_VERSION: str = _REEL["TRAJECTORY_SCHEMA_VERSION"]

ToolCallFormatError: type[ValueError] = _REEL["ToolCallFormatError"]
canonical_json = _REEL["canonical_json"]
sha256_text = _REEL["_sha256_text"]
state_component_sha256 = _REEL["_state_component_sha256"]
previous_evidence_from_final_bundle = _REEL["_previous_evidence_from_final_bundle"]
inherit_online_state = _REEL["_inherit_online_state"]
is_infrastructure_rejection = _REEL["_is_infrastructure_rejection"]
safe_name = _REEL["_safe_name"]
decode_state_seed = _REEL["_decode_state_seed"]
episode_windows = _REEL["episode_windows"]
episode_id = _REEL["_episode_id"]
MemoryPolicyToolSession = _REEL["MemoryPolicyToolSession"]
CanonicalMemoryPolicyTool = _REEL["CanonicalMemoryPolicyTool"]
record_infrastructure_failure = _REEL["_record_infrastructure_failure"]
strict_json_loads = _REEL["_strict_json_loads"]
render_environment_fragment = _REEL["render_qwen35_environment_fragment"]


def parse_tool_call(text: str) -> tuple[str, dict]:
    """REEL's strict parse of one assistant reply: ``(name, arguments)``, or ``ToolCallFormatError``."""
    call = _REEL["parse_qwen35_xml_tool_call"](text, TOOL_SCHEMAS)
    return call.name, strict_json_loads(call.arguments, label="tool arguments")


def format_repair_contract(error: ValueError) -> dict:
    return _REEL["_format_repair_contract"](error, TOOL_SCHEMAS)


def story_registry(source: Mapping[str, Any]) -> dict:
    """REEL's material registry for a story source (``_build_registry``): one item per ``material_library`` entry."""
    registry, _ = _build_registry(source)
    return registry


def state_seed(registry_items: Mapping[str, Any] | None = None) -> dict:
    """REEL's state seed for a shot with these registry items and no memory, uploads or previous shot: its collector's
    fresh state, with ``CollectorConfig``'s budgets, as its RL preprocessor exports one."""
    inputs = {
        "registry_items": dict(registry_items or {}),
        "memory_bank": {},
        "uploaded_evidence": {},
        "previous_evidence": {},
    }
    with tempfile.TemporaryDirectory() as root:
        collector = SimpleNamespace(
            config=CollectorConfig(output_root=Path(root), prompt_authoring=PROMPT_AUTHORING),
            run_namespace="seed",
            visual_evidence_creator=None,
        )
        runtime = StoryCollector._runtime(
            collector, story_id="seed", shot_index=0, shot_dir=Path(root), raw_prompt="seed", **inputs
        )
        return _REEL["_state_input_seed"](current_state=runtime.state.data, **inputs)


def create_runtime(
    *, episode_dir: Path, story_id: str, episode_id: str, shot_spec: Mapping, state_seed: Mapping, collector: Any
) -> tuple[MemoryPolicyRuntime, dict, Path]:
    """REEL's online loop's ``_create_runtime``: the shot's state file under ``episode_dir``, its runtime with
    ``collector``'s image creator, and ``collector``'s host checkpoint."""
    services = SimpleNamespace(
        run_namespace="miles",
        collector=collector,
        config=SimpleNamespace(rewrite_fraction=CollectorConfig.__dataclass_fields__["rewrite_fraction"].default),
    )
    runtime, host, shot_dir, _ = _REEL["_create_runtime"](
        None,
        services=services,
        episode_dir=episode_dir,
        story_id=story_id,
        episode_id=episode_id,
        shot_spec=shot_spec,
        state_seed=state_seed,
    )
    return runtime, host, shot_dir


async def reject_malformed_tool_call(
    agent_data: Any,
    error: ValueError,
    *,
    generated_wire: str,
    max_format_rejections: int,
    max_assistant_turns: int,
    append_environment_messages,
) -> str:
    """REEL's ``_reject_malformed_tool_call`` on ``agent_data`` (``assistant_turns``, ``user_turns``,
    ``_format_rejections``, ``_protocol_error``, ``tool_calls``); returns ``AgentState.GENERATING`` or ``TERMINATED``.
    """
    loop = SimpleNamespace(
        max_format_rejections=max_format_rejections,
        max_assistant_turns=max_assistant_turns,
        max_user_turns=None,
        tool_schemas=TOOL_SCHEMAS,
        _safe_format_error_message=_REEL["_safe_format_error_message"],
        _append_environment_messages=append_environment_messages,
    )
    loop._format_retry_has_turn_budget = lambda data: _REEL["_format_retry_has_turn_budget"](loop, data)
    return await _REEL["_reject_malformed_tool_call"](loop, agent_data, error, generated_wire=generated_wire)


def _system_content() -> str:
    """REEL's system turn with its tool block, rendered by the Qwen3.5 template from the key-sorted schemas.

    The session server would canonicalize a request's ``tools`` through SGLang's ``Tool`` model, which puts ``type``
    before ``function`` and adds ``defer_loading``; the checkpoint was trained on the key-sorted dumps. So the agent
    sends this text as its system message and no ``tools``, which the template renders to the same bytes."""
    template = (TEMPLATE_DIR / "qwen3.5_fixed.jinja").read_text(encoding="utf-8")
    rendered, _ = render_jinja_template(
        conversations=[[{"role": "system", "content": SYSTEM_PROMPT}]],
        chat_template=template,
        tools=TOOL_SCHEMAS,
        add_generation_prompt=False,
    )
    head, tail = "<|im_start|>system\n", "<|im_end|>\n"
    text = rendered[0]
    if not (text.startswith(head) and text.endswith(tail)):
        raise ValueError("the Qwen3.5 template no longer renders a system turn as REEL's prompt expects")
    return text[len(head) : -len(tail)]


SYSTEM_CONTENT = _system_content()

__all__ = [
    "PROMPT_AUTHORING",
    "REEL_ROOT",
    "STATE_SEED_SCHEMA_VERSION",
    "SYSTEM_CONTENT",
    "SYSTEM_PROMPT",
    "TOOL_PROTOCOL_VERSION",
    "TOOL_SCHEMAS",
    "TOOL_SCHEMA_SHA256",
    "TRAJECTORY_SCHEMA_VERSION",
    "ToolCallFormatError",
    "canonical_json",
    "AgentState",
    "CanonicalMemoryPolicyTool",
    "MemoryPolicyToolSession",
    "create_runtime",
    "decode_state_seed",
    "episode_id",
    "episode_windows",
    "record_infrastructure_failure",
    "reject_malformed_tool_call",
    "state_seed",
    "story_registry",
    "format_repair_contract",
    "inherit_online_state",
    "is_infrastructure_rejection",
    "parse_tool_call",
    "previous_evidence_from_final_bundle",
    "render_environment_fragment",
    "safe_name",
    "sha256_text",
    "state_component_sha256",
]
