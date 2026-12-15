"""Census of OSWorld tasks on a provider: each task's setup and evaluator with no agent action.

For every task it creates a fresh desktop, runs upstream ``DesktopEnv.reset`` (the task's setup steps) and
``DesktopEnv.evaluate`` untouched, and, for the tasks in ``SOLUTIONS``, again after a scripted solution run
through the guest server's ``/setup/execute``. One JSON row per (task, mode) goes to ``--out``; rows already
there are skipped, so a rerun resumes.

    cd <OSWorld checkout> && python -m examples.experimental.cua_eval.osworld.census \\
        --meta evaluation_examples/test_nogdrive.json --out census.jsonl --workers 16 [--provider agentenv]

Run it with the OSWorld checkout as the working directory and both it and the miles root on PYTHONPATH.
"""

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

# Scripted solves, run as ``user`` in the guest. trycua's parity oracles (libs/cua-bench/tasks/osworld/oracles.py)
# and LIN-3727's hand solutions (softlash/LIN-3727 scripts/scalecua_pair/solutions.json).
SOLUTIONS = {
    "e0df059f-28a6-4169-924f-b9623e7184cc": "mv ~/Desktop/todo_list_Jan_1 ~/Desktop/todo_list_Jan_2",
    "5ced85fc-fa1a-4217-95fd-0fb530545ce2": "printf '1<br/>\\n2<br/>\\n3<br/>\\n' > /home/user/output.txt",
    "4d117223-a354-47fb-8b45-62ab1390a95f": "find /home/user/testDir -type f -exec chmod 644 {} +",
    "6f56bf42-85b8-4fbb-8e06-6c44960184ba": 'cd /home/user && for d in dir1 dir2 dir3; do cp file1 "$d/"; done',
    "13584542-872b-42d8-b299-866967b5c3ef": "gsettings set org.gnome.desktop.interface clock-format 12h",
    "a462a795-fdc7-4b23-b689-e8b6df786b78": "(whoami; hostname) > ~/sys_info.txt",
    "42d25c08-fb87-4927-8b65-93631280a26f": "ls ~/Documents/Novels/'Pass Through'/*.txt | wc -l > ~/chapter_count.txt",
    "c1fa57f3-c3db-4596-8f09-020701085416": (
        "python3 -c \"import json, urllib.request as u; [u.urlopen('http://localhost:1337/json/activate/' + "
        "json.load(u.urlopen(u.Request('http://localhost:1337/json/new?' + x, method='PUT')))['id']) for x in "
        "['https://www.united.com/en/us/fly/baggage/checked-bags.html', "
        "'https://www.united.com/en/us/checked-bag-fee-calculator/any-flights']]\" && sleep 10"
    ),
    "7b6c7e24-c58a-49fc-a5bb-d57b80e5b4c3": (
        "pkill -x chrome; sleep 3; python3 -c \"import json, os; "
        "p = os.path.expanduser('~/.config/google-chrome/Default/Preferences'); d = json.load(open(p)); "
        "d['enable_do_not_track'] = True; json.dump(d, open(p, 'w'))\""
    ),
}


def _row_key(row: dict) -> tuple:
    return row["task_id"], row["mode"]


def run_one(domain: str, task_id: str, mode: str, provider_name: str, cache_dir: str) -> dict:
    import requests

    from .provider import install

    os.environ.setdefault("OSWORLD_RECORDING_UPDATE", "off")  # as run_qwen.py
    install()
    from desktop_env.desktop_env import DesktopEnv

    task = json.loads(Path(f"evaluation_examples/examples/{domain}/{task_id}.json").read_text())
    row = {"task_id": task_id, "domain": domain, "mode": mode, "provider": provider_name, "stage": "create"}
    t0 = time.time()
    env = None
    try:
        env = DesktopEnv(
            provider_name=provider_name,
            action_space="pyautogui",
            screen_size=(1920, 1080),
            headless=True,
            os_type="Ubuntu",
            require_a11y_tree=False,
            enable_proxy=False,
            cache_dir=cache_dir,
        )
        row["sandbox_id"] = getattr(env.provider, "sandbox_id", None)
        row["create_s"] = round(time.time() - t0, 1)
        row["stage"] = "setup"
        t1 = time.time()
        env.reset(task_config=task)
        row["setup_s"] = round(time.time() - t1, 1)
        row["sandbox_id"] = getattr(env.provider, "sandbox_id", None)
        if mode == "solved":
            row["stage"] = "solve"
            r = requests.post(
                f"http://{env.vm_ip}:{env.server_port}/setup/execute",
                json={"command": SOLUTIONS[task_id], "shell": True},
                timeout=300,
            )
            row["solve_status"] = r.status_code
            row["solve_returncode"] = r.json().get("returncode") if r.ok else None
        row["stage"] = "evaluate"
        t2 = time.time()
        row["score"] = float(env.evaluate())
        row["evaluate_s"] = round(time.time() - t2, 1)
        row["stage"] = "done"
    except Exception as e:
        row["error_type"] = type(e).__name__
        row["error"] = str(e)[:2000]
        row["traceback"] = traceback.format_exc()[-4000:]
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as e:
                row["close_error"] = str(e)[:500]
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--meta", default="evaluation_examples/test_nogdrive.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--provider", default="agentenv")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--only", nargs="*", help="task ids (prefixes) to run")
    parser.add_argument("--modes", nargs="*", default=["untouched", "solved"])
    args = parser.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {_row_key(json.loads(line)) for line in out.read_text().splitlines() if line.strip()}
    jobs = []
    for domain, ids in meta.items():
        for task_id in ids:
            if args.only and not any(task_id.startswith(p) for p in args.only):
                continue
            for mode in args.modes:
                if mode == "solved" and task_id not in SOLUTIONS:
                    continue
                if (task_id, mode) not in done:
                    jobs.append((domain, task_id, mode))
    print(f"{len(jobs)} jobs ({len(done)} rows already in {out})", flush=True)
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(args.workers, mp_context=ctx) as pool, out.open("a") as f:
        futures = {pool.submit(run_one, d, t, m, args.provider, args.cache_dir): (d, t, m) for d, t, m in jobs}
        for n, fut in enumerate(cf.as_completed(futures), 1):
            d, t, m = futures[fut]
            try:
                row = fut.result()
            except Exception as e:  # a worker died
                row = {"task_id": t, "domain": d, "mode": m, "stage": "worker", "error_type": type(e).__name__,
                       "error": str(e)[:2000]}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{n}/{len(jobs)}] {d}/{t} {m}: {row.get('stage')} score={row.get('score')} "
                  f"{row.get('error_type', '')} {row.get('wall_s', '')}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    sys.exit(main())
