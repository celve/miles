"""The no-KVM desktop substrate: ScaleCUA tasks on the ScaleCUA template, HybridCUA bundles on `cuagym-desktop`.

A world is one app domain on one template, `<source>-<domain>`; its family is the app, shared by both
sources, so a held-out app is held out on both. A task's start state is a fresh sandbox of the template
plus `record.reset` = `{"config": [OSWorld setup steps], "files": {name: base64}}`, replayed in the guest
by `desktop_guest/replay.py`. The gate and the emitted Harbor task (`to_native`) run the same reset
script, so what the gate admits is what Miles's Harbor agent function sees.

Scripts (oracle, probes) are `bash` or `python`, run in the guest as `user` on display :0. Verifiers are
`python-reward` (a Python script run in the guest; its last `REWARD: x` line is the score, HybridCUA's
contract) or, on ScaleCUA worlds, `osworld-evaluator` (an OSWorld evaluator JSON, judged host-side by
SCALE-CUA's desktop_env through `scalecua_desktop.bridge`, as LIN-3736 checked it against the KVM VM).
"""

import base64
import json
import logging
import re
import shlex
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.adapters.desktop_guest.replay import STEP_TYPES
from examples.experimental.cua_synth.adapters.desktop_osworld import GUARD, GUEST_GUARD, VOCABULARY, VOCABULARY_RULES
from examples.experimental.cua_synth.record import Script, TaskRecord, Verdict
from examples.experimental.cua_synth.substrate import CandidateError, InfraError, ScriptResult, World, WorldContext

logger = logging.getLogger(__name__)

GUEST_DIR = "/tmp/cua_synth"
REPLAY = Path(__file__).with_name("desktop_guest") / "replay.py"
SETTINGS = Path(__file__).with_name("desktop_guest") / "settings.py"
# Setup step types `desktop_guest/replay.py` runs; upstream tasks with any other step stay out of the catalog.
SUPPORTED_STEPS = frozenset(
    {
        "download",
        "execute",
        "command",
        "launch",
        "open",
        "activate_window",
        "close_window",
        "chrome_open_tabs",
        "sleep",
    }
)
SCRIPT_LANGS = ("bash", "python")
VERIFIER_LANGS = ("python-reward", "osworld-evaluator")
_REWARD = re.compile(r"REWARD:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_EPS = 1e-6


@dataclass(frozen=True)
class Source:
    template: str
    mode: str  # replay.py's mode: "server" posts to the guest server on :5000, "direct" runs steps itself
    settle_s: float
    domains: tuple[str, ...]


_OFFICE = ("libreoffice_calc", "libreoffice_impress", "libreoffice_writer")
SOURCES = {
    # ScaleCUA's session waits 10 s after setup; LIN-3678's HybridCUA probe settled 5 s.
    "scalecua": Source(
        "scalecua-desktop-home-d6345b87a8",
        "server",
        10.0,
        ("chrome", "gimp", *_OFFICE, "multi_apps", "os", "thunderbird", "vlc", "vs_code"),
    ),
    "hybridcua": Source(
        "cuagym-desktop",
        "direct",
        5.0,
        ("chrome", "gimp", *_OFFICE, "multi_apps", "os", "pdf", "thunderbird", "vlc", "vs_code"),
    ),
}
FAMILY = {
    "chrome": "chrome",
    "gimp": "gimp",
    "libreoffice_calc": "calc",
    "libreoffice_impress": "impress",
    "libreoffice_writer": "writer",
    "multi_apps": "multi_apps",
    "os": "os",
    "pdf": "pdf",
    "thunderbird": "thunderbird",
    "vlc": "vlc",
    "vs_code": "vscode",
}
# Every app on both templates (LIN-2125's cuagym-desktop), each its own entry so two-app tasks can pair them.
# Ids are `<package>:<name>`; LIN-3780's handoff screen matches the name after ":" in an instruction.
APPS = {
    "chrome:Chrome": "Google Chrome 130 (google-chrome; tasks open DevTools with --remote-debugging-port=1337 and socat 9222->1337)",
    "firefox:Firefox": "Firefox (firefox)",
    "libreoffice:Calc": "LibreOffice Calc (libreoffice --calc; .xlsx/.ods/.csv)",
    "libreoffice:Writer": "LibreOffice Writer (libreoffice --writer; .docx/.odt)",
    "libreoffice:Draw": "LibreOffice Draw (libreoffice --draw; .odg)",
    "libreoffice:Impress": "LibreOffice Impress (libreoffice --impress; .pptx/.odp)",
    "vscode:VS Code": "Visual Studio Code (code; settings in ~/.config/Code/User/settings.json)",
    "vlc:VLC": "VLC media player (vlc; config ~/.config/vlc/vlcrc, HTTP interface on :8080 when started with it)",
    "thunderbird:Thunderbird": "Thunderbird (thunderbird; one profile under ~/.thunderbird with a Local Folders account)",
    "gimp:GIMP": "GIMP (gimp; config ~/.config/GIMP/2.10)",
    "evince:PDF Viewer": "Evince PDF viewer (evince)",
    "nautilus:Files": "Files, the Nautilus file manager (nautilus), and the file system under /home/user",
    "gnome-terminal:Terminal": "GNOME Terminal (gnome-terminal): bash, python3 with openpyxl, python-docx, python-pptx, PyMuPDF, Pillow, pandas",
    "xterm:XTerm": "XTerm terminal (xterm)",
    "gedit:gedit": "gedit text editor (gedit)",
    "eog:Image Viewer": "Eye of GNOME image viewer (eog)",
    "gnome:Settings": "GNOME settings through gsettings/dconf (e.g. org.gnome.desktop.interface)",
}
HOME_TREE = (
    "/home/user/Desktop",
    "/home/user/Documents",
    "/home/user/Downloads",
    "/home/user/Music",
    "/home/user/Pictures",
    "/home/user/Public",
    "/home/user/Templates",
    "/home/user/Videos",
)

_APP_LINES = "\n".join(f"  {app}: {about}" for app, about in APPS.items())
SCRIPT_API = (
    "Apps on the desktop:\n"
    + _APP_LINES
    + """
Every task starts from a fresh desktop sandbox (Ubuntu 22.04, XFCE on display :0, user `user`, home /home/user, sudo password `password`, 1920x1080).
reset: {"config": [steps], "files": {"<name>": "<base64>"}}. Steps are OSWorld setup steps run in order before the agent starts:
  {"type": "download", "parameters": {"files": [{"url": "./<name in files> or https://...", "path": "/home/user/..."}]}}
  {"type": "execute", "parameters": {"command": ["python3", "-c", "..."] or "shell text", "shell": false}}   (also "command")
  {"type": "launch", "parameters": {"command": ["libreoffice", "--calc", "/home/user/a.xlsx"]}}
  {"type": "open", "parameters": {"path": "/home/user/a.docx"}}
  {"type": "activate_window" | "close_window", "parameters": {"window_name": "a.docx - LibreOffice Writer"}}
  {"type": "chrome_open_tabs", "parameters": {"urls_to_open": ["https://..."]}}   (Chrome must already run with DevTools on 9222)
  {"type": "sleep", "parameters": {"seconds": 2}}
oracle and probes: lang "bash" or "python", run in the guest as `user` with DISPLAY=:0 from /home/user; exit 0 means the script ran.
  They may edit files directly (close the app first: `pkill -f soffice.bin`), drive the GUI with xdotool, or call gsettings.
verifier, lang "python-reward": a Python 3 script run in the guest after the agent; it prints `REWARD: <0..1>`; 1 means solved.
  It must print REWARD: 0.0 (not crash) on a wrong state. It only reads: it runs as user `nobody` on host `cua-judge` with HOME=/home/user,
  no display, no session bus, no network and no access to running apps; every file is readable, only /tmp is writable and nothing it writes
  outlives it. So it judges what the agent saved, never saves for it, and names the agent's user `user` and paths /home/user/... literally.
A settings task sets a key the app itself reads (VLC: the options `vlc -H --advanced` lists, saved in ~/.config/vlc/vlcrc; GIMP: the keys
  `gimp-console-2.10 --dump-gimprc` prints, its icon-theme one of its icon folders but hicolor); an oracle that writes another key is rejected.
verifier, lang "osworld-evaluator" (ScaleCUA worlds only): an OSWorld evaluator JSON {"func": metric, "result": {"type": getter, ...}, "expected": {"type": "rule", "rules": ...}},
  or lists of each with "conj"; getters read the guest through its server (vm_command_line, vm_file, ...), vm_command_line under the same
  read-only rules as python-reward. Only the vocabulary below is accepted."""
)


def world_id(source: str, domain: str) -> str:
    return f"{source}-{domain}"


def split_world(world: str) -> tuple[str, str]:
    source, _, domain = world.partition("-")
    if source not in SOURCES or domain not in SOURCES[source].domains:
        raise KeyError(f"unknown desktop world {world!r}")
    return source, domain


def guest_files(record: TaskRecord, source: str) -> dict[str, bytes]:
    """The files the reset uploads to GUEST_DIR, keyed by path under it; to_native ships the same set. A reset that
    is not `{"config": [steps], "files": {name: base64}}`, or names a step replay.py does not run, is a
    `CandidateError`."""
    reset = record.reset or {}
    _check_reset(reset)
    files = {
        "replay.py": REPLAY.read_bytes(),
        "reset.json": json.dumps({"config": reset.get("config", [])}).encode(),
        "reset.sh": reset_script(SOURCES[source]).encode(),
    }
    for name, data in (reset.get("files") or {}).items():
        if "/" in name or name in ("", ".", ".."):
            raise CandidateError(f"reset file name {name!r} must be a bare file name")
        try:
            files[f"bundle/{name}"] = base64.b64decode(data, validate=True)
        except (TypeError, ValueError) as e:
            raise CandidateError(f"reset file {name!r} is not base64: {e}") from e
    return files


def _check_reset(reset: dict) -> None:
    if unknown := sorted(set(reset) - {"config", "files"}):
        raise CandidateError(f"a desktop reset holds only config and files, not {unknown}")
    config, files = reset.get("config", []), reset.get("files") or {}
    if not isinstance(config, list) or not all(isinstance(s, dict) for s in config):
        raise CandidateError("reset config is a list of setup step objects")
    for i, step in enumerate(config):
        if step.get("type") not in STEP_TYPES:
            raise CandidateError(f"reset step {i} has type {step.get('type')!r}, not one of {sorted(STEP_TYPES)}")
        if not isinstance(step.get("parameters", {}), dict):
            raise CandidateError(f"reset step {i}'s parameters are not an object")
    if not isinstance(files, dict) or not all(isinstance(v, str) for v in files.values()):
        raise CandidateError("reset files is an object of base64 strings by file name")


def reset_script(source: Source) -> str:
    return f"""#!/bin/sh
# Puts a fresh sandbox in the task's start state once; Harbor runs it as the environment healthcheck.
[ -f /tmp/cua_synth-reset.done ] && exit 0
# computer-1's existing-desktop mode drives display :1; the template's Xvfb is :0 and takes any client (-ac).
ln -sfn X0 /tmp/.X11-unix/X1 || exit 1
if [ "$(id -u)" = 0 ]; then run="runuser -u user --"; else run=""; fi
$run env DISPLAY=:0 python3 {GUEST_DIR}/replay.py {GUEST_DIR}/reset.json {GUEST_DIR}/bundle {source.mode} \\
  > /tmp/cua_synth-reset.log 2>&1 || {{ tail -c 3000 /tmp/cua_synth-reset.log; exit 1; }}
sleep {source.settle_s:g}
touch /tmp/cua_synth-reset.done
"""


def as_user(command: str) -> str:
    """A shell line that runs `command` as `user` on the desktop, from root or from user."""
    inner = shlex.quote(f"cd /home/user && {command}")
    return f'if [ "$(id -u)" = 0 ]; then runuser -u user -- env DISPLAY=:0 bash -c {inner}; else DISPLAY=:0 bash -c {inner}; fi'


def script_command(script: Script, path: str) -> str:
    if script.lang == "bash":
        return f"bash {path}"
    if script.lang == "python":
        return f"python3 {path}"
    raise ValueError(f"script lang must be one of {SCRIPT_LANGS}, got {script.lang!r}")


def reward_command(path: str) -> str:
    """CUA-Gym ran reward.py by exec'ing its text from /home/user: no __file__, __name__ "__main__", 120 s."""
    code = "import sys; exec(compile(open(sys.argv[1]).read(), 'reward.py', 'exec'), {'__name__': '__main__'})"
    return f"timeout 120 python3 -c {shlex.quote(code)} {path}"


def verifier_command(record: TaskRecord, path: str) -> str:
    """Upstream reward scripts run as CUA-Gym ran them; a generated one only under the guard (`GUEST_GUARD`)."""
    if is_upstream(record):
        return as_user(reward_command(path))
    return f"sh {GUEST_GUARD} {reward_command(path)}"


def is_upstream(record: TaskRecord) -> bool:
    """Only verifiers shipped with ScaleCUA's tasks may use getters and metrics outside `VOCABULARY`."""
    return record.provenance.strategy == "upstream"


def parse_reward(stdout: str, stderr: str, exit_code: int) -> Verdict:
    values = _REWARD.findall(stdout)
    if exit_code != 0:
        return Verdict(error=f"reward script exited {exit_code}: {(stderr or stdout)[-500:]}")
    if not values:
        return Verdict(error=f"no REWARD line (exit {exit_code}): {(stderr or stdout)[-500:]}")
    score = float(values[-1])
    return Verdict(score=score, success=abs(score - 1) < _EPS, details={"exit_code": exit_code})


class _Guest:
    """One e2b sandbox, its commands mapped to (exit code, stdout, stderr) and transport faults to InfraError."""

    def __init__(self, sandbox):
        self.sandbox = sandbox

    def run(self, command: str, timeout: float) -> tuple[int, str, str]:
        try:
            r = self.sandbox.commands.run(command, timeout=timeout)
            return r.exit_code, r.stdout or "", r.stderr or ""
        except Exception as e:
            if type(e).__name__ == "CommandExitException":
                return e.exit_code, e.stdout or "", e.stderr or ""
            if "Timeout" in type(e).__name__:
                return 124, "", f"timed out after {timeout:g} s"
            raise InfraError(f"guest command failed: {type(e).__name__}: {e}") from e

    def write(self, files: dict[str, bytes], root: str) -> None:
        try:
            for rel, data in files.items():
                self.sandbox.files.write(f"{root}/{rel}", data)
        except Exception as e:
            raise InfraError(f"guest upload failed: {type(e).__name__}: {e}") from e


def _e2b_sandbox(template: str):
    from e2b import Sandbox

    try:
        return Sandbox.create(template, timeout=1800, metadata={"purpose": "cua-synth-desktop"})
    except Exception as e:
        raise InfraError(f"sandbox create from {template} failed: {type(e).__name__}: {e}") from e


class DesktopSubstrate:
    """The runner builds it from `--substrate-kwargs`: a SCALE-CUA checkout and the two datasets, each optional.

    `scalecua_dir` with `scalecua_data` enables osworld-evaluator verifiers; the datasets fill each world's upstream
    tasks. `judge`, `upstream` and `sandbox_factory` replace those for tests.
    """

    name = "desktop"

    def __init__(
        self,
        *,
        scalecua_dir: str | None = None,
        scalecua_data: str | None = None,
        hybridcua_bundles: str | None = None,
        sources: tuple[str, ...] = tuple(SOURCES),
        judge=None,
        upstream: dict[str, list[dict]] | None = None,
        sandbox_factory=_e2b_sandbox,
        script_timeout_s: float = 300,
        after_script_s: float = 3.0,
    ):
        from examples.experimental.cua_synth.adapters import desktop_upstream

        unknown = set(sources) - set(SOURCES)
        if unknown:
            raise ValueError(f"unknown desktop sources {sorted(unknown)}")
        if judge is None and scalecua_dir and scalecua_data:
            from examples.experimental.cua_synth.adapters.desktop_osworld import OSWorldJudge

            judge = OSWorldJudge(scalecua_dir, Path(scalecua_data) / "osworld/judge_functions/rl_tasks")
        if upstream is None:
            rows = desktop_upstream.catalog(scalecua_data=scalecua_data, hybridcua_bundles=hybridcua_bundles)
            upstream = desktop_upstream.summaries(rows)
        self.sources, self.judge, self.upstream = tuple(sources), judge, upstream
        self.sandbox_factory, self.script_timeout_s, self.after_script_s = (
            sandbox_factory,
            script_timeout_s,
            after_script_s,
        )

    def list_worlds(self) -> list[World]:
        return [World(id=world_id(s, d), family=FAMILY[d]) for s in self.sources for d in SOURCES[s].domains]

    def world_context(self, world: str) -> WorldContext:
        source, domain = split_world(world)
        tasks = self.upstream.get(world, [])
        api = SCRIPT_API
        if source == "scalecua":
            api += (
                f"\nGetters (type = name without get_): {', '.join(VOCABULARY['getters'])}"
                f"\nMetrics: {', '.join(VOCABULARY['metrics'])}\n{VOCABULARY_RULES}"
            )
        else:
            api += "\nThis world has no guest server: use python-reward verifiers only."
        return WorldContext(
            world=World(id=world, family=FAMILY[domain]),
            description=(
                f"{domain} tasks on the {source} desktop template `{SOURCES[source].template}`: OSWorld's Ubuntu 22.04 apps "
                "and settings with no KVM. Every task starts from the same frozen desktop plus its own reset."
            ),
            state_schema={"home": list(HOME_TREE), "upstream_tasks": tasks},
            apps=list(APPS),
            files=sorted({f for t in tasks for f in t.get("files", [])}),
            example_tasks=[t["instruction"] for t in tasks[:5]],
            script_api=api,
        )

    def open(self, world: str) -> dict:
        source, _ = split_world(world)
        return {"world": world, "source": source, "guest": None, "bridge": None}

    def _drop(self, session: dict) -> None:
        if session.get("bridge") is not None:
            session["bridge"].close()
        if session.get("guest") is not None:
            try:
                session["guest"].sandbox.kill()
            except Exception:
                logger.warning("killing sandbox failed", exc_info=True)
        session["guest"] = session["bridge"] = None

    def reset(self, session: dict, record: TaskRecord) -> None:
        self._drop(session)
        source = SOURCES[session["source"]]
        files = guest_files(record, session["source"])
        session["guest"] = guest = _Guest(self.sandbox_factory(source.template))
        guest.write(files, GUEST_DIR)
        code, out, err = guest.run(f"sh {GUEST_DIR}/reset.sh", timeout=1200)
        if code != 0:
            raise InfraError(f"reset failed (exit {code}): {(out + err)[-1500:]}")
        _, log, _ = guest.run("cat /tmp/cua_synth-reset.log", timeout=60)
        session["reset_log"] = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
        session["oracle"] = record.oracle

    def run_script(self, session: dict, script: Script) -> ScriptResult:
        guest = session["guest"]
        try:
            command = script_command(script, f"{GUEST_DIR}/run/script")
        except ValueError as e:
            return ScriptResult(ok=False, details={"error": str(e)})
        oracle = script == session.get("oracle")
        guest.write({"run/script": script.source.encode()}, GUEST_DIR)
        if oracle:
            guest.write({"run/settings.py": SETTINGS.read_bytes()}, GUEST_DIR)
            self._settings(guest, "snapshot")
        code, out, err = guest.run(as_user(command), timeout=self.script_timeout_s)
        time.sleep(self.after_script_s)
        details = {"exit_code": code, "stdout": out[-1000:], "stderr": err[-1000:]}
        if oracle and code == 0:
            details["settings"] = settings = json.loads(self._settings(guest, "check"))
            if settings["problems"]:
                return ScriptResult(
                    ok=False, details={**details, "error": f"ungrounded settings: {settings['problems']}"}
                )
        return ScriptResult(ok=code == 0, details=details)

    def _settings(self, guest: "_Guest", mode: str) -> str:
        code, out, err = guest.run(
            as_user(f"python3 {GUEST_DIR}/run/settings.py {mode} {GUEST_DIR}/run/settings.json"), timeout=300
        )
        if code != 0:
            raise InfraError(f"settings {mode} failed (exit {code}): {(out + err)[-1000:]}")
        return out

    def verify(self, session: dict, record: TaskRecord) -> Verdict:
        verdict = self._verify(session, record)
        # Each setup step's outcome, downloads with their sha256, so a verdict names the start state it judged.
        verdict.details.setdefault("reset", session.get("reset_log", []))
        return verdict

    def _verify(self, session: dict, record: TaskRecord) -> Verdict:
        guest, lang = session["guest"], record.verifier.lang
        if lang == "python-reward":
            guest.write({"verify/reward.py": record.verifier.source.encode()}, GUEST_DIR)
            if not is_upstream(record):
                guest.write({GUEST_GUARD.rsplit("/", 1)[1]: GUARD.read_bytes()}, GUEST_GUARD.rsplit("/", 1)[0])
            code, out, err = guest.run(verifier_command(record, f"{GUEST_DIR}/verify/reward.py"), timeout=180)
            return parse_reward(out, err, code)
        if lang == "osworld-evaluator":
            if session["source"] != "scalecua" or self.judge is None:
                return Verdict(
                    error="osworld-evaluator needs a ScaleCUA world and a judge (scalecua_dir, scalecua_data)"
                )
            try:
                evaluator = json.loads(record.verifier.source)
            except ValueError as e:
                return Verdict(error=f"evaluator is not JSON: {e}")
            if session["bridge"] is None:
                from examples.experimental.scalecua_desktop.bridge import SandboxBridge

                session["bridge"] = SandboxBridge(guest.sandbox)
            with tempfile.TemporaryDirectory() as cache:
                return self.judge.verdict(
                    session["bridge"].vm_ip, evaluator, record.id, cache, trusted=is_upstream(record)
                )
        return Verdict(error=f"verifier lang must be one of {VERIFIER_LANGS}, got {lang!r}")

    def close(self, session: dict) -> None:
        self._drop(session)

    def to_native(self, record: TaskRecord) -> dict[str, Any]:
        from examples.experimental.cua_synth.adapters.desktop_harbor import harbor_task

        source, _ = split_world(record.world_id)
        return harbor_task(record, source)
