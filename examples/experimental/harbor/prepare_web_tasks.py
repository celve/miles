"""Copy WebHarbor or WildAWM Harbor task dirs into one HARBOR_TASKS_DIR and write their prompt rows.

    python prepare_web_tasks.py --kind webharbor --agent-name openwebrl \\
        --out /data/harbor_tasks --rows /data/webharbor.jsonl <task dir>...

Task dirs come from Hugging Face: ``ChilleD/WebHarbor-Tasks`` (``tasks/<id>``) and
``ChilleD/WildAWM`` (``dataset/<split>/<id>``). Each is copied as ``<out>/<id>``, with:

- for WebHarbor, the task question moved from the sandbox env to the verifier's: the
  sandbox service refuses to create a sandbox whose env holds ``<...>`` ("xss detected"),
  and only the verifier reads it;
- for WebHarbor, the site DB no longer copied into ``/logs/verifier``, which Harbor
  downloads after every trial at about 1 MB/s from the sandbox service;
- for WildAWM, the completion contract its ``run.example.yaml`` adds to every
  instruction, appended to ``instruction.md`` (pass ``--contract``);
- for WildAWM, ``environment/runtime/restore_webharbor.sh`` replaced by
  ``wildawm_restore_webharbor.sh``, which also accepts a site serving exactly the DB its app's
  startup makes by filling derived fields of the seed, pinned per seed (twelve RL-split tasks,
  in nine worlds, never boot otherwise). Prep refuses a task whose restore script is not the one it replaces.

Each row is ``{"prompt": <instruction>, "metadata": {"instance_id", "agent_name"}}``.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import tomllib

WILDAWM_RESTORE = "environment/runtime/restore_webharbor.sh"
# WildAWM's own restore script, as every task of ChilleD/WildAWM 2b2a4a30 and 5a58bf9d ships it.
_WILDAWM_RESTORE_UPSTREAM_SHA256 = "e6c7266fcd0011a2c381ecfab32c32e7e446c7363789486db096196d11b88039"
_WILDAWM_RESTORE_FIXED = Path(__file__).with_name("wildawm_restore_webharbor.sh")
TASK_QUESTION_ENV = "WH_TASK_QUES"
_SITE_DB_TO_LOGS = 'cp "$RUN_DIR/after.db" /logs/verifier/after.db 2>/dev/null || true\n'


def _env_line(name: str) -> re.Pattern:
    return re.compile(rf"^{re.escape(name)}\s*=.*\n", re.MULTILINE)


def _toml_string(value: str) -> str:
    # JSON escapes every control character TOML forbids raw except DEL.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def move_question_to_verifier_env(task_toml: str) -> str:
    """``task_toml`` with WH_TASK_QUES under ``[verifier.env]`` instead of ``[environment.env]``."""
    original = tomllib.loads(task_toml)
    if "env" in original.get("verifier", {}):
        raise ValueError("task.toml already has a [verifier.env] table")
    question = original["environment"]["env"].pop(TASK_QUESTION_ENV)
    moved, count = _env_line(TASK_QUESTION_ENV).subn("", task_toml)
    if count != 1:
        raise ValueError(f"task.toml has {count} {TASK_QUESTION_ENV} lines; expected one")
    moved = moved.rstrip("\n") + f"\n\n[verifier.env]\n{TASK_QUESTION_ENV} = {_toml_string(question)}\n"
    original.setdefault("verifier", {})["env"] = {TASK_QUESTION_ENV: question}
    if tomllib.loads(moved) != original:
        raise ValueError(f"moving {TASK_QUESTION_ENV} changed more of task.toml than that key")
    return moved


def without_site_db_in_logs(test_sh: str) -> str:
    if test_sh.count(_SITE_DB_TO_LOGS) != 1:
        raise ValueError("tests/test.sh does not copy after.db to /logs/verifier exactly once")
    return test_sh.replace(_SITE_DB_TO_LOGS, "")


def prepare_task(src: Path, out: Path, *, kind: str, contract: str | None) -> Path:
    dst = out / src.name
    if dst.exists():
        raise FileExistsError(f"{dst} exists: two task dirs share the id {src.name}")
    rewritten = {}
    if kind == "webharbor":
        rewritten["task.toml"] = move_question_to_verifier_env((src / "task.toml").read_text())
        rewritten["tests/test.sh"] = without_site_db_in_logs((src / "tests" / "test.sh").read_text())
    if kind == "wildawm":
        restore = (src / WILDAWM_RESTORE).read_bytes()
        if hashlib.sha256(restore).hexdigest() != _WILDAWM_RESTORE_UPSTREAM_SHA256:
            raise ValueError(f"{src / WILDAWM_RESTORE} is not the restore script this prep knows how to replace")
        rewritten[WILDAWM_RESTORE] = _WILDAWM_RESTORE_FIXED.read_text()
    if contract:
        instruction = (src / "instruction.md").read_text()
        rewritten["instruction.md"] = instruction.rstrip("\n") + "\n\n" + contract.strip() + "\n"
    shutil.copytree(src, dst)
    for name, text in rewritten.items():
        (dst / name).write_text(text)
    return dst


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
    written = 0
    with args.rows.open("w") as rows:
        for task in args.tasks:
            dst = prepare_task(task, args.out, kind=args.kind, contract=contract)
            row = {
                "prompt": (dst / "instruction.md").read_text(),
                "metadata": {"instance_id": dst.name, "agent_name": args.agent_name},
            }
            rows.write(json.dumps(row) + "\n")
            written += 1
    print(f"{written} tasks in {args.out}, rows in {args.rows}")


if __name__ == "__main__":
    main()
