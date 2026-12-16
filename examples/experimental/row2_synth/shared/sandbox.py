"""One fresh Row 2 desktop per attempt: allocate from the pinned template, run a package's ``setup(env)``, act, release.

A reset is a new sandbox from the template's boot snapshot, as in ``cua_eval/osworld/provider.py``. The ``Desktop``
is the ``env`` every category script receives. ``act`` goes through the guest server's ``/execute``, the endpoint
OSWorld's learner actions take, so a demonstration has the learner's permissions and nothing more.

Environment: E2B_API_URL, E2B_SANDBOX_URL, E2B_API_KEY or E2B_API_KEY_FILE (as for the template).
"""

import importlib.util
import json
import logging
import time
from pathlib import Path
from types import ModuleType

from examples.experimental.cua_eval.osworld.template import api_opts, template_alias

logger = logging.getLogger(__name__)

GUEST_USER = "user"
GUEST_HOME = "/home/user"
GUI_ENV = {"DISPLAY": ":0", "XAUTHORITY": "/home/user/.Xauthority"}
SANDBOX_TIMEOUT_S = 3600
READY_TIMEOUT_S = 300
CREATE_ATTEMPTS = 4


class SetupError(RuntimeError):
    """The package's setup did not produce a ready desktop; the attempt is invalid, not failed."""


class Desktop:
    def __init__(self, sandbox, template: str):
        self.sandbox = sandbox
        self.template = template

    @classmethod
    def create(cls, template: str | None = None, owner: str = "row2-synth") -> "Desktop":
        from e2b import Sandbox

        template = template or template_alias()
        last = None
        for attempt in range(CREATE_ATTEMPTS):
            try:
                sandbox = Sandbox.create(template, timeout=SANDBOX_TIMEOUT_S, metadata={"owner": owner}, **api_opts())
                break
            except Exception as e:  # the SDK raises several types for 5xx and timeouts
                last = e
                logger.warning("sandbox create %d/%d failed: %s", attempt + 1, CREATE_ATTEMPTS, e)
                time.sleep(5 * 2**attempt)
        else:
            raise RuntimeError(f"sandbox create failed {CREATE_ATTEMPTS} times") from last
        desktop = cls(sandbox, template)
        try:
            desktop._wait_ready()
        except BaseException:
            desktop.close()
            raise
        return desktop

    def _wait_ready(self) -> None:
        deadline = time.time() + READY_TIMEOUT_S
        probe = "curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:5000/screenshot"
        while self.run(probe, user="root", check=False).strip() != "200":
            if time.time() > deadline:
                raise TimeoutError(f"guest server not ready in {READY_TIMEOUT_S} s")
            time.sleep(1)

    def run(
        self, cmd: str, *, user: str = GUEST_USER, timeout: float = 120, check: bool = True, gui: bool = False
    ) -> str:
        """Run a shell command in the guest and return its stdout."""
        from e2b.sandbox.commands.command_handle import CommandExitException

        try:
            r = self.sandbox.commands.run(cmd, user=user, timeout=timeout, envs=GUI_ENV if gui else None)
        except CommandExitException as e:
            if check:
                raise RuntimeError(f"guest command failed ({e.exit_code}): {cmd[:200]}\n{e.stderr[-2000:]}") from e
            return e.stdout
        return r.stdout

    def spawn(self, cmd: str, *, user: str = GUEST_USER, gui: bool = True) -> None:
        """Start a long-lived guest process, such as an app window, and return at once."""
        self.sandbox.commands.run(
            f"nohup {cmd} >/dev/null 2>&1 &", user=user, envs=GUI_ENV if gui else None, timeout=30
        )

    def put(self, path: str, data: bytes | str, *, user: str = GUEST_USER) -> None:
        self.sandbox.files.write(path, data, user=user)

    def get(self, path: str) -> bytes | None:
        """A guest file's bytes, or None when it does not exist."""
        if not self.sandbox.files.exists(path, user="root"):
            return None
        return bytes(self.sandbox.files.read(path, format="bytes", user="root"))

    def act(self, pyautogui_code: str, timeout: float = 120) -> dict:
        """Execute learner-style pyautogui code through the guest server's ``/execute``."""
        prefix = "import pyautogui; import time; pyautogui.FAILSAFE = False; "
        body = json.dumps({"command": ["python3", "-c", prefix + pyautogui_code], "shell": False})
        self.put("/tmp/row2-act.json", body, user="root")
        out = self.run(
            "curl -s -X POST -H 'Content-Type: application/json' --data-binary @/tmp/row2-act.json "
            "http://127.0.0.1:5000/execute",
            user="root",
            timeout=timeout + 10,
        )
        result = json.loads(out)
        if result.get("status") != "success" or result.get("returncode", 0) != 0:
            raise RuntimeError(f"/execute failed: {out[:2000]}")
        return result

    def screenshot(self) -> bytes:
        self.run("curl -s -o /tmp/row2-shot.png http://127.0.0.1:5000/screenshot", user="root")
        return self.get("/tmp/row2-shot.png") or b""

    def wait_for(self, cmd: str, timeout: float = 60, *, user: str = GUEST_USER, gui: bool = False) -> None:
        """Poll until a guest shell command exits 0."""
        deadline = time.time() + timeout
        test = f"if {cmd}; then echo ok; fi"
        while self.run(test, user=user, check=False, gui=gui).strip() != "ok":
            if time.time() > deadline:
                raise TimeoutError(f"not true in {timeout} s: {cmd}")
            time.sleep(1)

    def close(self) -> None:
        try:
            self.sandbox.kill()
        except Exception as e:
            logger.warning("kill %s failed: %s", self.sandbox.sandbox_id, e)

    def __enter__(self) -> "Desktop":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_script(package_dir: Path, name: str) -> ModuleType:
    """Import one of a package's scripts (``initial_setup``, ``golden_patch``, ...) by path."""
    path = Path(package_dir) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"row2_pkg_{Path(package_dir).name}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def start_attempt(package_dir: Path, template: str | None = None, desktop_factory=Desktop.create) -> Desktop:
    """A fresh desktop with the package's ``setup(env)`` run on it; raises ``SetupError`` if setup fails."""
    desktop = desktop_factory(template)
    try:
        load_script(package_dir, "initial_setup").setup(desktop)
    except Exception as e:
        desktop.close()
        raise SetupError(f"setup failed: {e}") from e
    return desktop
