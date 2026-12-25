"""Build the two AgentENV templates of AgenticVBench Pro's Kdenlive task from its own Dockerfiles.

The policy template holds the desktop and the agent-visible files; the grader template holds the answer key.
AgentENV serves no build context, so each COPY becomes a RUN that writes the pinned file.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

from build_template import build_and_wait, install_macos_system_dns

HERE = Path(__file__).resolve().parent
TASK_ID = "kdenlive-history-cold-open"
TASK_REL_DIR = Path("tasks/agentic_vbench_pro") / TASK_ID
CONTEXTS = {"policy": "environment", "grader": "steps/solve/tests"}
RESOURCES = {"policy": (8, 16384), "grader": (4, 8192)}
IMAGE_MIRROR = "mirror.gcr.io/library/"
PROFILE = "/etc/profile.d/avb.sh"
COMPUTER_CALL = "/opt/avb/computer_call.py"


def _instructions(dockerfile: str) -> list[tuple[str, str]]:
    text = re.sub(r"^\s*#.*\n", "", dockerfile, flags=re.M)
    lines = [line.strip() for line in re.sub(r"\\\n", " ", text).splitlines()]
    return [(op.upper(), rest.strip()) for op, _, rest in (line.partition(" ") for line in lines if line)]


def _write_file(dest: str, data: bytes, mode: int) -> str:
    packed = base64.b64encode(gzip.compress(data, 9, mtime=0)).decode()
    return f"mkdir -p $(dirname {dest}) && echo {packed} | base64 -d | gzip -d > {dest} && chmod {mode:o} {dest}"


def _copy_commands(context: Path, spec: str) -> list[str]:
    *sources, dest = spec.split()
    files = [p for s in sources for p in (sorted(context.iterdir()) if s == "." else [context / s])]
    commands = []
    for path in files:
        if path.is_file() and path.name != ".dockerignore":
            commands.append(
                _write_file(
                    dest.rstrip("/") + "/" + path.name,
                    path.read_bytes(),
                    0o755 if path.stat().st_mode & 0o100 else 0o644,
                )
            )
    return commands


def recipe(upstream_repo: Path, kind: str) -> tuple[str, list[str], str]:
    """(base image, root shell commands, workdir) equivalent to the task's Dockerfile for ``kind``."""
    context = upstream_repo / TASK_REL_DIR / CONTEXTS[kind]
    image, workdir, exports, commands = "", "/", [], []
    for op, rest in _instructions((context / "Dockerfile").read_text(encoding="utf-8")):
        prefix = "".join(f"{e}; " for e in exports)
        if op == "FROM":
            image = IMAGE_MIRROR + rest
        elif op in ("ARG", "ENV"):
            exports.append(f"export {rest}")
        elif op == "RUN":
            commands.append(prefix + re.sub(r"^(--mount=\S+\s+)+", "", rest))
        elif op == "COPY":
            commands.extend(_copy_commands(context, rest))
        elif op == "WORKDIR":
            workdir = rest
        else:
            raise ValueError(f"unhandled Dockerfile instruction {op}")
    if kind == "policy":
        commands.append(_write_file(COMPUTER_CALL, (HERE / "computer_call.py").read_bytes(), 0o644))
        commands.append(
            _write_file("/opt/avb/setup.sh", (context.parent / "steps/solve/workdir/setup.sh").read_bytes(), 0o755)
        )
    # Commands run in a login shell, which is how the image's ENV reaches them.
    profile = "\n".join(e for e in exports if "KDENLIVE_" not in e and "DEBIAN_FRONTEND" not in e) + "\n"
    commands.append(_write_file(PROFILE, profile.encode(), 0o644))
    return image, commands, workdir


def template_name(upstream_repo: Path, kind: str, prefix: str = "agenticvbench-pro-kdenlive") -> str:
    digest = hashlib.sha256(json.dumps([*recipe(upstream_repo, kind), RESOURCES[kind]]).encode()).hexdigest()[:10]
    return f"{prefix}-{kind}-{digest}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-repo", type=Path, required=True)
    parser.add_argument("--kind", choices=tuple(CONTEXTS), required=True)
    parser.add_argument("--prefix", default="agenticvbench-pro-kdenlive")
    args = parser.parse_args(argv)

    from prepare import verify_upstream_commit

    verify_upstream_commit(args.upstream_repo)
    install_macos_system_dns()
    from e2b import Template

    image, commands, workdir = recipe(args.upstream_repo, args.kind)
    template = Template().from_image(image)
    for command in commands:
        template = template.run_cmd(command, user="root")
    cpu, memory_mb = RESOURCES[args.kind]
    name = template_name(args.upstream_repo, args.kind, args.prefix)
    return build_and_wait(template.set_workdir(workdir), name, cpu=cpu, memory_mb=memory_mb)


if __name__ == "__main__":
    sys.exit(main())
