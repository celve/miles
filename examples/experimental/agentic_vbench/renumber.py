"""Deterministic 10x clip renumbering for Assembly and Sequencing training tasks."""

from __future__ import annotations

import ast
import json
import random
import re
import shlex
import shutil
from pathlib import Path

from manifest import TaskPin
from prepare import rewrite_offline_test_sh, _render_task_toml

DEFAULT_VARIANTS = 10
DEFAULT_SEED = 4438


def count_clips_from_instruction(instruction_text: str) -> int:
    match = re.search(r"You are given \*\*(\d+) candidate video clips\*\*:", instruction_text)
    if not match:
        raise ValueError("Could not find candidate clip count in instruction.md")
    return int(match.group(1))


def generate_clip_permutations(
    task_id: str,
    num_clips: int,
    *,
    n_variants: int = DEFAULT_VARIANTS,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, str]]:
    """Return ``n_variants`` distinct non-identity bijections mapping old clip number -> new clip number."""
    if num_clips < 2:
        raise ValueError(f"Cannot renumber {task_id} with only {num_clips} clip(s)")
    rng = random.Random(f"{seed}:{task_id}")
    keys = [str(i) for i in range(1, num_clips + 1)]
    seen: set[tuple[str, ...]] = {tuple(keys)}
    perms: list[dict[str, str]] = []
    attempts = 0
    while len(perms) < n_variants:
        attempts += 1
        if attempts > n_variants * 200:
            raise RuntimeError(f"Could not sample {n_variants} unique permutations for {task_id} (k={num_clips})")
        shuffled = list(keys)
        rng.shuffle(shuffled)
        tup = tuple(shuffled)
        if tup in seen:
            continue
        seen.add(tup)
        perms.append(dict(zip(keys, shuffled)))
    return perms


def validate_clip_perm(clip_perm: dict[str, str]) -> dict[str, str]:
    clean = {str(k).strip(): str(v).strip() for k, v in clip_perm.items()}
    if not clean:
        return {}
    keys = set(clean.keys())
    vals = set(clean.values())
    if keys != vals or len(keys) != len(clean):
        raise ValueError(f"clip_perm is not a bijection: {clean}")
    expected = {str(i) for i in range(1, len(clean) + 1)}
    if keys != expected:
        raise ValueError(f"clip_perm keys {sorted(keys)} do not match 1..{len(clean)}")
    return clean


def _map_token(token: str, clip_perm: dict[str, str]) -> str:
    if token.endswith(".mp4"):
        stem = token.removesuffix(".mp4")
        if stem not in clip_perm:
            raise KeyError(f"Clip {stem!r} missing from clip_perm")
        return f"{clip_perm[stem]}.mp4"
    if token not in clip_perm:
        raise KeyError(f"Clip {token!r} missing from clip_perm")
    return clip_perm[token]


def _remap_list_assignment(source_text: str, var_name: str, clip_perm: dict[str, str]) -> str:
    pattern = re.compile(rf"^({re.escape(var_name)}\s*=\s*)(\[.*?\])", re.M | re.S)
    match = pattern.search(source_text)
    if not match:
        raise ValueError(f"Could not find {var_name} assignment")
    values = ast.literal_eval(match.group(2))
    if not isinstance(values, list) or not values:
        raise ValueError(f"{var_name} must be a non-empty list, got {values!r}")
    mapped = [_map_token(str(v), clip_perm) for v in values]
    replacement = f"{match.group(1)}{mapped!r}"
    return source_text[: match.start()] + replacement + source_text[match.end() :]


def remap_judge_py(judge_text: str, family: str, clip_perm: dict[str, str]) -> str:
    perm = validate_clip_perm(clip_perm)
    var_name = "CORRECT_PICKS" if family == "assembly" else "CORRECT_ORDER" if family == "sequencing" else None
    if var_name is None:
        raise ValueError(f"Renumbering only applies to assembly/sequencing, got {family!r}")
    return _remap_list_assignment(judge_text, var_name, perm)


def remap_solve_sh(solve_text: str, clip_perm: dict[str, str]) -> str:
    perm = validate_clip_perm(clip_perm)
    return _remap_list_assignment(solve_text, "CORRECT", perm)


def apply_clip_perm_shell_cmd(clip_perm: dict[str, str], materials_dir: str = "/workspace/materials") -> str:
    """Build a shell command that atomically renames ``<old>.mp4`` -> ``<new>.mp4`` via a staging directory."""
    perm = validate_clip_perm(clip_perm)
    if not perm:
        return "true"
    script = (
        "import json, os, pathlib, sys; "
        "root = pathlib.Path(sys.argv[1]); "
        "perm = json.loads(sys.argv[2]); "
        "tmp = root / '.renumber_tmp'; tmp.mkdir(exist_ok=True); "
        "[os.replace(root / f'{old}.mp4', tmp / f'{new}.mp4') for old, new in perm.items()]; "
        "[os.replace(tmp / f'{new}.mp4', root / f'{new}.mp4') for new in perm.values()]; "
        "tmp.rmdir()"
    )
    return f"python3 -c {shlex.quote(script)} {shlex.quote(materials_dir)} {shlex.quote(json.dumps(perm, sort_keys=True))}"


def variant_task_id(base_task_id: str, variant_idx: int) -> str:
    return f"{base_task_id}__v{variant_idx}"


def stage_renumbered_task(
    pin: TaskPin,
    upstream_repo: Path,
    tasks_dir: Path,
    variant_idx: int,
    clip_perm: dict[str, str],
) -> Path:
    """Stage one renumbered Assembly or Sequencing Harbor task variant with remapped judge.py and solve.sh."""
    perm = validate_clip_perm(clip_perm)
    src_solve = upstream_repo / pin.upstream_rel_dir / "steps" / "solve"
    if not src_solve.is_dir():
        raise FileNotFoundError(f"Missing upstream task dir {src_solve}")

    vid = variant_task_id(pin.task_id, variant_idx)
    dst = tasks_dir / vid
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "environment").mkdir(parents=True, exist_ok=True)
    (dst / "tests").mkdir(parents=True, exist_ok=True)
    (dst / "solution").mkdir(parents=True, exist_ok=True)

    (dst / "task.toml").write_text(_render_task_toml(pin), encoding="utf-8")
    shutil.copy2(src_solve / "instruction.md", dst / "instruction.md")

    judge_src = (src_solve / "tests" / "judge.py").read_text(encoding="utf-8")
    (dst / "tests" / "judge.py").write_text(remap_judge_py(judge_src, pin.family, perm), encoding="utf-8")

    test_sh = rewrite_offline_test_sh((src_solve / "tests" / "test.sh").read_text(encoding="utf-8"))
    test_sh_path = dst / "tests" / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)

    solve_src = (src_solve / "solution" / "solve.sh").read_text(encoding="utf-8")
    solve_path = dst / "solution" / "solve.sh"
    solve_path.write_text(remap_solve_sh(solve_src, perm), encoding="utf-8")
    solve_path.chmod(0o755)

    (dst / "clip_perm.json").write_text(json.dumps(perm, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (dst / "environment" / "Dockerfile").write_text(
        "FROM mirror.gcr.io/library/python:3.12-slim\nWORKDIR /workspace\n",
        encoding="utf-8",
    )
    return dst
