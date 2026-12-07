"""Guards for the diffusion layout: the paths resolved only at run time import, and the trainer stays a leaf."""

import ast
import importlib
import re
from pathlib import Path

import pytest
import yaml
from scripts import run_sd35_medium_flow_grpo_ocr as recipe

from miles.ray.specs.reward import REWARD_WORKER_CLASS
from miles.ray.specs.train import _DIFFUSION_TRAINER_ACTOR_CLASSES
from miles.utils.args.configs.diffusion import DiffusionConfig
from miles.utils.diffusion.arguments import _HOOKS

REPO = Path(__file__).resolve().parents[4]
TRAINER_PACKAGE = "miles.backends.fsdp_utils.diffusion"
PREPARE_SNAPSHOT = REPO / "tests/snapshots/launch_scripts/py/scripts/run_sd35_medium_flow_grpo_ocr.py/prepare.txt"


def _recipe_prepare_imports():
    return re.findall(r"from ([\w.]+) import (\w+)", PREPARE_SNAPSHOT.read_text())


RUNTIME_OBJECTS = [
    *_HOOKS.values(),
    *_DIFFUSION_TRAINER_ACTOR_CLASSES.values(),
    DiffusionConfig.model_fields["diffusion_step_strategy_path"].default,
    # Reward workers construct these by path, inside the worker process.
    REWARD_WORKER_CLASS,
    *(pool["scorer_path"] for pool in yaml.safe_load(recipe._REWARD_POOL_CONFIG)),
    *(f"{module}.{name}" for module, name in _recipe_prepare_imports()),
]


@pytest.mark.parametrize("path", RUNTIME_OBJECTS)
def test_each_path_resolved_at_run_time_names_an_object(path):
    module, name = path.rsplit(".", 1)

    assert hasattr(importlib.import_module(module), name), path


def _module_name(path):
    parts = list(path.relative_to(REPO).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imported(node, module_name, is_package):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = node.module
    if node.level:
        package = module_name.split(".")[: None if is_package else -1]
        base = ".".join([*package[: len(package) - node.level + 1], *filter(None, [node.module])])
    return [f"{base}.{alias.name}" for alias in node.names]


def _eager_imports(tree, module_name, is_package=False):
    """Imports that run when the module is imported: everywhere but inside function bodies."""
    pending = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node.lineno, _imported(node, module_name, is_package)
        pending += ast.iter_child_nodes(node)


def _names(module, prefix):
    return module == prefix or module.startswith(prefix + ".")


def _offenders(source, module_name, is_package=False):
    return [
        lineno
        for lineno, modules in _eager_imports(ast.parse(source), module_name, is_package)
        if any(_names(module, TRAINER_PACKAGE) for module in modules)
    ]


@pytest.mark.parametrize(
    "source, module_name",
    [
        ("from miles.backends.fsdp_utils import diffusion", "miles.x"),
        ("from .diffusion import actor", "miles.backends.fsdp_utils.x"),
        ("from ..fsdp_utils.diffusion.actor import A", "miles.backends.sglang_utils.x"),
        ("try:\n    pass\nfinally:\n    import miles.backends.fsdp_utils.diffusion", "miles.x"),
        ("class A:\n    from miles.backends.fsdp_utils.diffusion import actor", "miles.x"),
        ("with x:\n    import miles.backends.fsdp_utils.diffusion.sde", "miles.x"),
    ],
)
def test_the_scan_sees_every_form_of_an_eager_trainer_import(source, module_name):
    assert _offenders(source, module_name)


def test_the_scan_allows_a_trainer_import_inside_a_function():
    assert not _offenders("def f():\n    from miles.backends.fsdp_utils.diffusion import actor", "miles.x")


def test_only_the_trainer_package_imports_itself_at_module_level():
    trainer_dir = REPO / TRAINER_PACKAGE.replace(".", "/")
    offenders = [
        f"{path.relative_to(REPO)}:{lineno}"
        for path in sorted((REPO / "miles").rglob("*.py"))
        if trainer_dir not in path.parents
        for lineno in _offenders(path.read_text(), _module_name(path), path.name == "__init__.py")
    ]

    assert offenders == []


SHARED_LEAVES = [
    REPO / "miles/utils/diffusion/types.py",
    *sorted((REPO / "miles/utils/diffusion/algorithms").glob("*.py")),
]


@pytest.mark.parametrize("path", SHARED_LEAVES, ids=lambda path: str(path.relative_to(REPO)))
def test_the_shared_payload_and_algorithms_import_no_trainer_or_rollout_code(path):
    imported = [
        module
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for module in _imported(node, _module_name(path), path.name == "__init__.py")
    ]

    assert not [module for module in imported if _names(module, TRAINER_PACKAGE) or _names(module, "miles.rollout")]
