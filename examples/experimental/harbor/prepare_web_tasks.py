"""Copy WebHarbor or WildAWM Harbor task dirs into one HARBOR_TASKS_DIR and write their prompt rows.

    python prepare_web_tasks.py --kind webharbor --agent-name openwebrl \\
        --out /data/harbor_tasks --rows /data/webharbor.jsonl <task dir>...

Task dirs come from Hugging Face: ``ChilleD/WebHarbor-Tasks`` (``tasks/<id>``) and
``ChilleD/WildAWM`` (``dataset/<split>/<id>``). Each is copied as ``<out>/<id>``, with:

- its healthcheck first starting the image's entrypoint, once per sandbox. E2B and
  AgentENV sandboxes never run an image's ENTRYPOINT, and these tasks start their
  site, browser and services there, which their healthcheck waits for;
- for WildAWM, the completion contract its ``run.example.yaml`` adds to every
  instruction, appended to ``instruction.md`` (pass ``--contract``).

Each row is ``{"prompt": <instruction>, "metadata": {"instance_id", "agent_name"}}``.
"""

import argparse
import json
import re
import shlex
import shutil
from pathlib import Path

import tomllib

# The ENTRYPOINT of every wildawm/webharbor:<site>-v1 image; the task dir names only the image.
WEBHARBOR_ENTRYPOINT = "/opt/webharbor-harness/site_entrypoint.sh"
_STARTED_MARKER = "/tmp/miles-entrypoint"
_HEALTHCHECK_COMMAND = re.compile(r"^command\s*=.*$", re.MULTILINE)


def dockerfile_entrypoint(dockerfile: Path) -> str:
    """The exec-form ENTRYPOINT of a Dockerfile, as one shell command."""
    lines = [line for line in dockerfile.read_text().splitlines() if line.strip().upper().startswith("ENTRYPOINT")]
    if len(lines) != 1:
        raise ValueError(f"{dockerfile} has {len(lines)} ENTRYPOINT lines; expected one")
    argv = json.loads(lines[0].strip()[len("ENTRYPOINT") :])
    return shlex.join(argv)


def start_once(entrypoint: str, healthcheck: str) -> str:
    """A healthcheck that starts ``entrypoint`` detached on its first run, then checks as before."""
    log = f"{_STARTED_MARKER}/entrypoint.log"
    start = f"setsid {entrypoint} > {log} 2>&1 < /dev/null &"
    return f"if mkdir {_STARTED_MARKER} 2>/dev/null; then {start} fi; {healthcheck}"


def _with_healthcheck(task_toml: str, command: str) -> str:
    start = task_toml.index("[environment.healthcheck]")
    next_table = task_toml.find("\n[", start + 1)
    end = len(task_toml) if next_table == -1 else next_table
    section, count = _HEALTHCHECK_COMMAND.subn(f"command = {json.dumps(command)}", task_toml[start:end])
    if count != 1:
        raise ValueError(f"[environment.healthcheck] has {count} command lines; expected one")
    return task_toml[:start] + section + task_toml[end:]


def prepare_task(src: Path, out: Path, *, entrypoint: str, contract: str | None) -> Path:
    dst = out / src.name
    if dst.exists():
        raise FileExistsError(f"{dst} exists: two task dirs share the id {src.name}")
    shutil.copytree(src, dst)
    toml_path = dst / "task.toml"
    original = tomllib.loads(toml_path.read_text())
    healthcheck = original["environment"]["healthcheck"]["command"]
    toml_path.write_text(_with_healthcheck(toml_path.read_text(), start_once(entrypoint, healthcheck)))
    rewritten = tomllib.loads(toml_path.read_text())
    original["environment"]["healthcheck"]["command"] = rewritten["environment"]["healthcheck"]["command"]
    if rewritten != original:
        raise ValueError(f"rewriting {toml_path} changed more than its healthcheck command")
    if contract:
        instruction = dst / "instruction.md"
        instruction.write_text(instruction.read_text().rstrip("\n") + "\n\n" + contract.strip() + "\n")
    return dst


def _entrypoint(kind: str, task: Path) -> str:
    if kind == "webharbor":
        return WEBHARBOR_ENTRYPOINT
    return dockerfile_entrypoint(task / "environment" / "Dockerfile")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=("webharbor", "wildawm"), required=True)
    parser.add_argument("--agent-name", required=True, help="the binding each row runs, e.g. openwebrl or opencode")
    parser.add_argument("--out", type=Path, required=True, help="the HARBOR_TASKS_DIR to fill")
    parser.add_argument("--rows", type=Path, required=True, help="the prompt-data JSONL to write")
    parser.add_argument("--contract", type=Path, help="a file appended to each instruction, e.g. WildAWM's")
    parser.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()

    contract = args.contract.read_text() if args.contract else None
    args.out.mkdir(parents=True, exist_ok=True)
    with args.rows.open("w") as rows:
        for task in args.tasks:
            dst = prepare_task(task, args.out, entrypoint=_entrypoint(args.kind, task), contract=contract)
            row = {
                "prompt": (dst / "instruction.md").read_text(),
                "metadata": {"instance_id": dst.name, "agent_name": args.agent_name},
            }
            rows.write(json.dumps(row) + "\n")
    print(f"{len(args.tasks)} tasks in {args.out}, rows in {args.rows}")


if __name__ == "__main__":
    main()
