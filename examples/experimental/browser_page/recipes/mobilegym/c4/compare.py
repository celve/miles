"""C4: MobileGym's reward through the browser-page backend equals its own runner's for the same state.

For each case, in one mobilegym sandbox on AgentENV: ``reference_episode.py`` runs MobileGym's own
runner on its own Chromium with a scripted agent that writes the case's state and ends the episode
the case's way; then, through the page server, the same task and seed are reset by the adapter, the
same patches written with bench_env's own ``set_state`` expression, and the reward asked for with the
reference's stop reason and step count. Writes ``results.md`` and ``results.json`` beside this file.

    python c4/compare.py [--sandboxes 4]

Takes the endpoint and key variables ``../../template/build_template.py`` documents.
"""

import argparse
import getpass
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import mobilegym_adapter  # noqa: E402
import mobilegym_template as template  # noqa: E402

build_template = template.build_template
SANDBOX_DIR = "/tmp/c4"
RUN = f"cd {SANDBOX_DIR} && PYTHONPATH={build_template.SANDBOX_ADAPTER_DIR} MOBILEGYM_ROOT={template.MOBILEGYM_ROOT} python3"
# bench_env's MobileGymEnv.set_state expression
SET_STATE = """({patch, deep, reload}) => {
    if (window.__SIM__?.setState) {
        window.__SIM__.setState(patch, {deep, reload});
    }
}"""
WEBGL = "() => Boolean(document.createElement('canvas').getContext('webgl'))"


def plan_cases(eligible: dict) -> list[dict]:
    """About 24 goal-reaching cases and 30 that miss it in every way the reward formula scores."""
    answer = sorted(eligible["answer"], key=lambda e: e["record"]["task_id"])
    criteria = sorted(eligible["criteria"], key=lambda e: e["record"]["task_id"])
    multi_answer = [e for e in answer[21:] if e["n"] > 1][:2]
    multi_criteria = [e for e in criteria[16:] if e["n"] > 1][:4]
    l1 = [e for e in answer[:12] + criteria[:12] if e["record"]["difficulty"] == "L1"][:2]
    plan = (
        [(e, "good", "COMPLETE") for e in answer[:12] + criteria[:12]]
        + [(e, "none", "COMPLETE") for e in answer[12:16] + criteria[12:16]]
        + [(e, "wrong_answer", "COMPLETE") for e in answer[16:21]]
        + [(e, "partial", "COMPLETE") for e in multi_answer + multi_criteria]
        + [(e, "good", "ABORT") for e in answer[:2] + criteria[:1]]
        + [(e, "good", "LOOP") for e in answer[2:3] + criteria[1:3]]
        + [(e, "good", "MAX_STEPS") for e in l1]
        + [(e, "side_effect", "COMPLETE") for e in criteria[3:6]]
    )
    return [{"record": e["record"], "scenario": s, "ending": end} for e, s, end in plan]


class Sandbox:
    def __init__(self, alias: str):
        from e2b import Sandbox as E2BSandbox

        self.box = E2BSandbox.create(
            template=alias, timeout=3600, metadata={"mobilegym-c4": getpass.getuser()}, **build_template.api_opts()
        )
        headers = {"e2b-traffic-access-token": self.box.traffic_access_token}
        self.http = httpx.Client(
            base_url=f"http://{self.box.get_host(build_template.PORT)}", headers=headers, timeout=300
        )
        self.box.files.write(f"{SANDBOX_DIR}/reference_episode.py", (HERE / "reference_episode.py").read_text())
        for path in sorted((HERE.parent / "tasks").glob("*.jsonl")):
            self.box.files.write(f"{SANDBOX_DIR}/tasks/{path.name}", path.read_text())
        deadline = time.monotonic() + 120
        while self._health() != 200:
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.box.sandbox_id}: page server never healthy")
            time.sleep(0.5)

    def _health(self):
        try:
            return self.http.get("/health").status_code
        except httpx.HTTPError:
            return None

    def python(self, args: str) -> dict:
        out = self.box.commands.run(f"{RUN} {args}", timeout=600).stdout
        return json.loads([line for line in out.splitlines() if line.startswith("{")][-1])

    def post(self, path: str, body: dict) -> dict:
        response = self.http.post(path, json=body)
        if response.status_code != 200:
            raise RuntimeError(f"{path}: {response.status_code} {response.text}")
        return response.json()

    def kill(self) -> None:
        self.box.kill(**build_template.api_opts())


def run_case(box: Sandbox, case: dict) -> dict:
    box.box.files.write(f"{SANDBOX_DIR}/case.json", json.dumps(case, ensure_ascii=False))
    ref = box.python("reference_episode.py case.json")
    box.post("/reset", {"url": mobilegym_adapter.APP_URL, **mobilegym_adapter.DEVICE})
    reset = box.post("/task/reset", {"task": case["record"]})
    for patch in ref["patches"]:
        box.post("/evaluate", {"expression": SET_STATE, "arg": {"patch": patch, "deep": True, "reload": False}})
    got = box.post("/task/reward", {"task": {**case["record"], "episode": ref["episode"]}})
    return {
        **case,
        "reference": ref,
        "backend": got,
        "same_instance": reset["instruction"] == ref["instruction"] and reset["params"] == ref["params"],
        "same_max_steps": reset["max_steps"] == ref["max_steps"],
        "same_reward": got["reward"] == ref["reward"],
        "same_signals": got["signals"] == ref["signals"],
        "known": "good" if ref["signals"]["success"] == 1.0 else "bad",
    }


def worker(alias: str, cases: list[dict], results: list) -> dict:
    box = Sandbox(alias)
    try:
        facts = {"webgl": None}
        for case in cases:
            try:
                results.append(run_case(box, case))
            except Exception as e:  # a failed case is a row of the table, not the end of the run
                results.append({**case, "failure": f"{type(e).__name__}: {e}"})
            if facts["webgl"] is None:
                facts["webgl"] = box.post("/evaluate", {"expression": WEBGL})["result"]
        return facts
    finally:
        box.kill()


def write_table(results: list[dict], facts: dict) -> None:
    ok = [r for r in results if "failure" not in r]
    good = [r for r in ok if r["known"] == "good"]
    bad = [r for r in ok if r["known"] == "bad"]
    lines = [
        "# C4: MobileGym reward through the browser-page backend vs MobileGym's own runner",
        "",
        f"Template `{facts['alias']}`, MobileGym `{template.MOBILEGYM_COMMIT[:10]}`. {len(results)} cases: "
        f"{len(good)} known-good and {len(bad)} known-bad by the reference's own verdict, {len(results) - len(ok)} failed. "
        f"Equal rewards: {sum(r['same_reward'] for r in ok)}/{len(ok)}; equal signals: {sum(r['same_signals'] for r in ok)}/{len(ok)}; "
        f"same task instance and step limit: {sum(r['same_instance'] and r['same_max_steps'] for r in ok)}/{len(ok)}.",
        "",
        f"MobileGymEnv's context args equal the adapter's DEVICE: {facts['device_matches']}. "
        f"WebGL in the page server's Chromium: {facts['webgl']}.",
        "",
        "| # | task | state | ending | known | reference | backend | equal | instance |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(results, 1):
        task = r["record"]["task_id"]
        if "failure" in r:
            lines.append(f"| {i} | {task} | {r['scenario']} | {r['ending']} | | failed: {r['failure'][:80]} | | | |")
            continue
        lines.append(
            f"| {i} | {task} | {r['scenario']} | {r['reference']['episode']['stop_reason']} | {r['known']} "
            f"| {r['reference']['reward']:.4g} | {r['backend']['reward']:.4g} "
            f"| {'yes' if r['same_reward'] and r['same_signals'] else 'NO'} | {'yes' if r['same_instance'] else 'NO'} |"
        )
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    (HERE / "results.json").write_text(json.dumps({"facts": facts, "results": results}, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sandboxes", type=int, default=4)
    args = parser.parse_args()

    alias = template.ensure()
    first = Sandbox(alias)
    try:
        eligible = first.python(f"reference_episode.py --eligible {SANDBOX_DIR}/tasks")
    finally:
        first.kill()
    expected_device = {k: eligible["context_args"][k] for k in mobilegym_adapter.DEVICE}
    cases = plan_cases(eligible)
    results: list[dict] = []
    with ThreadPoolExecutor(args.sandboxes) as pool:
        shards = [cases[i :: args.sandboxes] for i in range(args.sandboxes)]
        facts = [f.result() for f in [pool.submit(worker, alias, shard, results) for shard in shards]]
    order = {json.dumps(c, sort_keys=True): i for i, c in enumerate(cases)}
    results.sort(key=lambda r: order[json.dumps({k: r[k] for k in ("record", "scenario", "ending")}, sort_keys=True)])
    write_table(
        results,
        {"alias": alias, "device_matches": expected_device == mobilegym_adapter.DEVICE, "webgl": facts[0]["webgl"]},
    )
    ok = [r for r in results if "failure" not in r]
    passed = (
        len(ok) == len(results)
        and all(r["same_reward"] and r["same_signals"] and r["same_instance"] for r in ok)
        and sum(r["known"] == "good" for r in ok) >= 20
        and sum(r["known"] == "bad" for r in ok) >= 20
    )
    print((HERE / "results.md").read_text())
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
