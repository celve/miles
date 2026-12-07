"""Smoke test: ScaleCUA tasks set up and judge on the AgentENV template as they do on OSWorld's KVM VM.

Each task runs on a fresh sandbox through SCALE-CUA's own ``desktop_env`` (setup, a hand solution, then
ScaleCUA's released VeriGen judge), with the guest reached through ``bridge.SandboxBridge``. It passes when
the probe checks hold and every task's setup succeeds and its score equals the one LIN-3727 recorded on the VM.

    python -m examples.experimental.scalecua_desktop.smoke --template <name from build_template.py> \\
        --scalecua <SCALE-CUA checkout at 3929e2f> --dataset <HF extreme1228/ScaleCUA snapshot> --out <dir>

``--dataset`` holds ``osworld/rl_tasks`` and ``osworld/judge_functions/rl_tasks``
(``hf download extreme1228/ScaleCUA --repo-type dataset --include 'osworld/*'``). The host needs SCALE-CUA's
``osworld_eval/requirements.txt`` and the e2b SDK; E2B_API_URL, E2B_SANDBOX_URL and the key as for the build.
"""

import argparse
import hashlib
import importlib
import json
import logging
import re
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import requests

from examples.experimental.scalecua_desktop.bridge import SandboxBridge
from examples.experimental.scalecua_desktop.build_template import CHROME_VERSION, api_opts


@dataclass(frozen=True)
class SmokeTask:
    key: str  # task file stem; ids repeat across a task's variants, so the file is the unit
    checks: str
    solution: str | None
    vm_score: float  # LIN-3727's VM row (https://github.com/softlash/LIN-3727/tree/main/docs/results/census)


_OPEN_TABS = (
    "python3 -c \"import json, urllib.request as u; [u.urlopen('http://localhost:1337/json/activate/' + "
    "json.load(u.urlopen(u.Request('http://localhost:1337/json/new?' + x, method='PUT')))['id']) for x in {urls}]\" && sleep 10"
)
SMOKE_TASKS = (
    SmokeTask(
        "a462a795-fdc7-4b23-b689-e8b6df786b78_traj_verify_3", "hostname", "(whoami; hostname) > ~/sys_info.txt", 1.0
    ),
    SmokeTask(
        "c1fa57f3-c3db-4596-8f09-020701085416_traj_verify_3",
        "two tabs read over Chrome DevTools",
        _OPEN_TABS.format(
            urls="['https://www.united.com/en/us/fly/baggage/checked-bags.html', "
            "'https://www.united.com/en/us/checked-bag-fee-calculator/any-flights']"
        ),
        1.0,
    ),
    SmokeTask(
        "7b6c7e24-c58a-49fc-a5bb-d57b80e5b4c3_traj_verify_4",
        "Chrome's Preferences (Do Not Track)",
        "pkill -x chrome; sleep 3; python3 -c \"import json, os; p = os.path.expanduser('~/.config/google-chrome/Default/Preferences'); "
        "d = json.load(open(p)); d['enable_do_not_track'] = True; json.dump(d, open(p, 'w'))\"",
        1.0,
    ),
    SmokeTask(
        "13584542-872b-42d8-b299-866967b5c3ef_traj_verify_0",
        "gsettings",
        "gsettings set org.gnome.desktop.interface clock-format 12h",
        1.0,
    ),
    SmokeTask(
        "42d25c08-fb87-4927-8b65-93631280a26f_traj_verify_4",
        "files",
        "ls ~/Documents/Novels/'Pass Through'/*.txt | wc -l > ~/chapter_count.txt",
        1.0,
    ),
    SmokeTask("82bc8d6a-36eb-4d2d-8801-ef714fb1e55a_traj_verify_3", "Chrome DevTools setup, untouched", None, 0.0),
    SmokeTask("35253b65-1c19-4304-8aa4-6884b8218fc0_traj_verify_3", "Chrome DevTools setup, untouched", None, 0.0),
)

_SOLVE = (
    "import json, subprocess; r = subprocess.run(['bash', '-c', %r], capture_output=True, text=True); "
    "print('SOLUTION ' + json.dumps({'rc': r.returncode, 'err': r.stderr[-300:]}))"
)
# The probe reads Chrome's own sandbox report and the active-URL judge's view of the address bar.
_SANDBOX_PAGE = """python3 - <<'EOF'
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    page = p.chromium.connect_over_cdp("http://127.0.0.1:1337").contexts[0].new_page()
    page.goto("chrome://sandbox"); page.wait_for_timeout(1500)
    print(page.inner_text("body"))
EOF"""
_CDP_RETRY = re.compile(r"Attempt \d+: Failed to connect, retrying")


class _Guest:
    """ScaleCUA's VM manager and provider in one, as its worker gives DesktopEnv: one fresh sandbox per task."""

    def __init__(self, template: str):
        self.template, self.sandbox, self.bridge = template, None, None

    def start_emulator(self, path_to_vm, headless, os_type):
        from e2b import Sandbox

        self.sandbox = Sandbox.create(
            self.template, timeout=1800, metadata={"purpose": "scalecua-desktop-smoke"}, **api_opts()
        )
        self.bridge = SandboxBridge(self.sandbox)

    def get_ip_address(self, path_to_vm):
        return self.bridge.vm_ip

    def revert_to_snapshot(self, path_to_vm, snapshot_name):
        self.stop_emulator(path_to_vm)
        return path_to_vm

    def stop_emulator(self, path_to_vm=None, *args, **kwargs):
        if self.bridge is not None:
            self.bridge.close()
        if self.sandbox is not None:
            self.sandbox.kill()
        self.sandbox = self.bridge = None

    def get_vm_path(self, *args, **kwargs):
        return self.template

    def add_vm(self, *args, **kwargs): ...

    def delete_vm(self, *args, **kwargs): ...

    def occupy_vm(self, *args, **kwargs): ...

    def save_state(self, *args, **kwargs): ...


class _ThreadState(threading.local):
    """What the running thread's task needs: desktop_env asks for its provider and logs setup errors without saying which task."""

    def __init__(self):
        self.guest: _Guest | None = None
        self.errors: list[str] | None = None
        self.phase = ""


class _SetupLog(logging.Handler):
    """desktop_env logs a failed setup step instead of raising, so the running thread's ERRORs are collected."""

    def __init__(self, local: _ThreadState):
        super().__init__(logging.ERROR)
        self.local = local

    def emit(self, record):
        sink = self.local.errors
        if sink is not None and self.local.phase == "setup" and not _CDP_RETRY.match(record.getMessage()):
            sink.append(record.getMessage()[:300])


def _load_desktop_env(scalecua: Path, judges: Path, local: _ThreadState):
    sys.path[:0] = [str(scalecua / "osworld_eval"), str(judges)]
    desktop_env = importlib.import_module("desktop_env.desktop_env")
    from desktop_env.evaluators import getters, metrics

    desktop_env.MAX_RETRIES = 1  # as ScaleCUA's worker patch sets it
    # ScaleCUA's worker registers the released VeriGen getters and metrics the same way.
    for module_name, target in (("verigen_getters", getters), ("verigen_metrics", metrics)):
        module = importlib.import_module(module_name)
        for name in module.__all__:
            setattr(
                target, name, getattr(module, name)
            )  # config-access-exempt: exports named in __all__, as ScaleCUA's worker reads them
    desktop_env.create_vm_manager_and_provider = lambda *a, **k: (local.guest, local.guest)
    logging.getLogger("desktopenv").addHandler(_SetupLog(local))
    return desktop_env


def run_task(desktop_env, local: _ThreadState, template: str, task: SmokeTask, config: dict, cache_dir: Path) -> dict:
    row = {"key": task.key, "checks": task.checks, "vm_score": task.vm_score}
    local.guest, local.errors, local.phase = _Guest(template), [], "boot"
    env = None
    try:
        env = desktop_env.DesktopEnv(
            provider_name="docker",
            path_to_vm=template,
            action_space="pyautogui",
            require_a11y_tree=False,
            cache_dir=str(cache_dir),
        )
        local.phase = "setup"
        setup = env.setup_controller.setup
        env.setup_controller.setup = lambda *a, **k: row.setdefault("setup_returned", setup(*a, **k))
        env.reset(task_config=config)
        local.phase = "solve"
        time.sleep(10)  # ScaleCUA's session waits 10 s after setup
        if task.solution:
            out = (env.controller.execute_python_command(_SOLVE % task.solution) or {}).get("output", "")
            row["solution"] = json.loads(out.split("SOLUTION ", 1)[1]) if "SOLUTION " in out else {"raw": out[-300:]}
            time.sleep(3)
        local.phase = "eval"
        row["score"] = float(env.evaluate())
    except Exception as e:
        row["error"] = f"{local.phase}: {type(e).__name__}: {e}"[:600]
        row["trace"] = traceback.format_exc()[-1500:]
    finally:
        row["setup_errors"] = local.errors
        local.errors = None
        if env is not None:
            env.close()
        else:
            local.guest.stop_emulator()
    row["setup_ok"] = row.get("setup_returned") is True and not row["setup_errors"]
    solved = task.solution is None or (row.get("solution") or {}).get("rc") == 0
    row["pass"] = row["setup_ok"] and row.get("score") == task.vm_score and solved
    return row


def _poll(check, seconds: float) -> bool:
    deadline = time.time() + seconds
    while not check():
        if time.time() > deadline:
            return False
        time.sleep(2)
    return True


def run_probe(desktop_env, template: str) -> dict:
    """Checks on one fresh sandbox: its starting state, hostname, Chrome's version and sandbox, the a11y address bar."""
    from desktop_env.controllers.python import PythonController
    from desktop_env.evaluators.getters.chrome import get_active_url_from_accessTree
    from e2b import Sandbox

    def sh(command: str, user: str = "user") -> str:
        # a failing command fails its check rather than the probe, so a broken template still gets a full report
        try:
            result = sbx.commands.run(command, user=user, timeout=120)
        except Exception as e:
            return f"command failed: {e}"
        return (result.stdout + result.stderr).strip()

    checks = {}
    sbx = Sandbox.create(template, timeout=600, metadata={"purpose": "scalecua-desktop-smoke"}, **api_opts())
    try:
        with SandboxBridge(sbx) as bridge:
            checks["fresh: no build leftovers, Chrome not running"] = (
                sh("test ! -e /tmp/vm-files && ! pgrep -x chrome && echo clean") == "clean"
            )
            checks["hostname user-virtual-machine"] = sh("hostname") == "user-virtual-machine"
            checks[f"Chrome {CHROME_VERSION}"] = sh("google-chrome --version") == f"Google Chrome {CHROME_VERSION}"
            sh(
                "setsid google-chrome --remote-debugging-port=1337 --no-first-run https://example.com/ >/tmp/probe-chrome.log 2>&1 &"
            )
            sh("for _ in $(seq 1 60); do curl -sf localhost:1337/json/version >/dev/null && break; sleep 0.5; done")
            # before the sandbox page opens a tab of its own: the getter reads the active tab
            ip, port = bridge.vm_ip.split(":")[:2]
            env = type("Env", (), {"controller": PythonController("Ubuntu", ip, int(port))})()
            checks["active-URL judge reads the address bar"] = _poll(
                lambda: "example.com" in (get_active_url_from_accessTree(env, {"goto_prefix": "https://"}) or ""), 30
            )
            checks["Chrome adequately sandboxed, no --no-sandbox"] = "You are adequately sandboxed" in sh(
                _SANDBOX_PAGE
            ) and "--no-sandbox" not in sh("pgrep -a chrome || true")
            checks["40 judge reads of a 20 MB file arrive whole, 8 at once"] = _large_reads_intact(sh, env.controller)
            checks["VLC judge reads its HTTP status through :8080"] = _vlc_status_read(sh, bridge)
    finally:
        sbx.kill()
    return checks


def _vlc_status_read(sh, bridge: SandboxBridge) -> bool:
    """VLC tasks' judge reads /requests/status.xml from VLC's HTTP interface, launched as their setups launch it."""
    from desktop_env.evaluators.getters.vlc import get_vlc_playing_info

    sh("setsid bash -c 'VLC_VERBOSE=-1 vlc --no-audio --no-video-title-show' >/tmp/probe-vlc.log 2>&1 &")
    with tempfile.TemporaryDirectory() as cache:
        env = SimpleNamespace(vm_ip="127.0.0.1", vlc_port=bridge.local_ports[8080], cache_dir=cache)

        def read() -> bool:
            try:
                path = get_vlc_playing_info(env, {"dest": "status.xml"})
            except Exception:
                return False
            return bool(path) and b"<state>" in Path(path).read_bytes()

        return _poll(read, 30)


def _large_reads_intact(sh, controller) -> bool:
    """Judges fetch documents through the guest server; a bridge that drops the tail on close truncates them.

    One request each, not the controller's get_file, whose retries would hide a truncation.
    """
    want = sh("head -c 20000000 /dev/urandom > /tmp/probe-big.bin && sha256sum /tmp/probe-big.bin").split()[0]

    def read(_) -> bool:
        try:
            response = requests.post(
                controller.http_server + "/file", data={"file_path": "/tmp/probe-big.bin"}, timeout=120
            )
        except requests.RequestException:
            return False
        return hashlib.sha256(response.content).hexdigest() == want

    with ThreadPoolExecutor(8) as pool:
        return all(pool.map(read, range(40)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", required=True)
    parser.add_argument("--scalecua", type=Path, required=True, help="SCALE-CUA checkout")
    parser.add_argument("--dataset", type=Path, required=True, help="HF extreme1228/ScaleCUA snapshot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=len(SMOKE_TASKS))
    args = parser.parse_args()

    local = _ThreadState()
    desktop_env = _load_desktop_env(args.scalecua, args.dataset / "osworld/judge_functions/rl_tasks", local)
    configs = {path.stem: json.loads(path.read_text()) for path in (args.dataset / "osworld/rl_tasks").rglob("*.json")}
    missing = [task.key for task in SMOKE_TASKS if task.key not in configs]
    if missing:
        sys.exit(f"tasks missing from {args.dataset}: {missing}")
    args.out.mkdir(parents=True, exist_ok=True)

    probe = run_probe(desktop_env, args.template)
    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(
            pool.map(
                lambda task: run_task(
                    desktop_env, local, args.template, task, configs[task.key], args.out / "cache" / task.key
                ),
                SMOKE_TASKS,
            )
        )
    report = {"template": args.template, "probe": probe, "tasks": rows}
    report["pass"] = all(probe.values()) and all(row["pass"] for row in rows)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    for name, ok in probe.items():
        print(f"{'PASS' if ok else 'FAIL'}  probe: {name}")
    for row in rows:
        got = row.get("score", row.get("error"))
        print(
            f"{'PASS' if row['pass'] else 'FAIL'}  {row['key'][:8]} {row['checks']}: setup_ok={row['setup_ok']} score={got} (VM {row['vm_score']})"
        )
    print("smoke:", "PASS" if report["pass"] else "FAIL")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
