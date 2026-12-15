"""An ``agentenv`` provider for upstream OSWorld's ``DesktopEnv``, registered at runtime.

Each ``start_emulator`` creates one sandbox from the ``template.py`` desktop and opens a ``bridge.py`` tunnel to
it; ``revert_to_snapshot`` kills it, so ``DesktopEnv.reset`` brings a fresh sandbox per task, as the docker,
daytona and fastvm providers do with their own VMs. ``install()`` patches OSWorld in this process only; no
OSWorld file changes.

    from examples.experimental.cua_eval.osworld import provider
    provider.install()
    env = DesktopEnv(provider_name="agentenv", path_to_vm=None, ...)   # path_to_vm defaults to the template alias

Environment: E2B_API_URL, E2B_SANDBOX_URL, E2B_API_KEY or E2B_API_KEY_FILE; OSWORLD_AGENTENV_TEMPLATE overrides
the alias; OSWORLD_AGENTENV_CREATE_GAP (seconds between creates across processes, default 0.5) and
OSWORLD_AGENTENV_LOCK (the pacing lock file).
"""

import atexit
import contextlib
import fcntl
import logging
import os
import threading
import time
from pathlib import Path

import requests

from .bridge import SandboxBridge
from .template import api_opts, template_alias

logger = logging.getLogger("desktopenv.providers.agentenv")

PROVIDER_NAME = "agentenv"
SANDBOX_TIMEOUT_S = 4 * 3600
READY_TIMEOUT_S = 300
CREATE_ATTEMPTS = 6
METADATA = {"owner": "osworld-agentenv"}

# Sandbox id -> pid of the process that created it, so whichever process holds a sandbox at exit kills it.
_live: dict[str, int] = {}


@atexit.register
def _kill_leftovers() -> None:
    from e2b import Sandbox

    for sandbox_id, pid in list(_live.items()):
        if pid == os.getpid():
            with contextlib.suppress(Exception):
                Sandbox.kill(sandbox_id, **api_opts())


def _pace_creates() -> None:
    """Space sandbox creates across every process on this host (the runner forks one per env)."""
    gap = float(os.environ.get("OSWORLD_AGENTENV_CREATE_GAP", "0.5"))
    lock = Path(os.environ.get("OSWORLD_AGENTENV_LOCK", "/tmp/osworld-agentenv-create.lock"))
    with open(lock, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        last = float(f.read() or 0)
        if (wait := last + gap - time.time()) > 0:
            time.sleep(wait)
        f.seek(0)
        f.truncate()
        f.write(str(time.time()))


def _wait_ready(server: str, deadline: float) -> None:
    while True:
        try:
            r = requests.get(f"{server}/screenshot", timeout=(5, 30))
            if r.status_code == 200 and r.content[:4] == b"\x89PNG":
                return
        except requests.RequestException:
            pass
        if time.time() > deadline:
            raise TimeoutError(f"guest server at {server} not ready in {READY_TIMEOUT_S} s")
        time.sleep(1)


class AgentEnvVMManager:
    """No registry: every sandbox is created per task and killed after it."""

    checked_and_cleaned = True

    def initialize_registry(self, **kwargs):
        pass

    def add_vm(self, vm_path, **kwargs):
        pass

    def delete_vm(self, vm_path, **kwargs):
        pass

    def occupy_vm(self, vm_path, pid, **kwargs):
        pass

    def list_free_vms(self, **kwargs):
        return []

    def check_and_clean(self, **kwargs):
        pass

    def get_vm_path(self, **kwargs):
        return os.environ.get("OSWORLD_AGENTENV_TEMPLATE") or template_alias()


class AgentEnvProvider:
    def __init__(self, region: str | None = None):
        self.region = region
        self.sandbox = None
        self.bridge: SandboxBridge | None = None

    def start_emulator(self, path_to_vm: str, headless: bool = True, os_type: str = "Ubuntu", *args, **kwargs):
        from e2b import Sandbox

        if self.sandbox is not None:
            return
        last_error = None
        for attempt in range(CREATE_ATTEMPTS):
            _pace_creates()
            try:
                # A just-built template's snapshot can answer "not ready" for minutes (LIN-2392).
                self.sandbox = Sandbox.create(
                    path_to_vm, timeout=SANDBOX_TIMEOUT_S, metadata=dict(METADATA, pid=str(os.getpid())), **api_opts()
                )
                break
            except Exception as e:  # the SDK raises several types for 5xx and timeouts
                last_error = e
                logger.warning("sandbox create %d/%d failed: %s", attempt + 1, CREATE_ATTEMPTS, e)
                time.sleep(min(60, 5 * 2**attempt))
        else:
            raise RuntimeError(f"AgentENV create failed {CREATE_ATTEMPTS} times") from last_error
        _live[self.sandbox.sandbox_id] = os.getpid()
        logger.info("sandbox %s from %s", self.sandbox.sandbox_id, path_to_vm)
        try:
            self.bridge = SandboxBridge(self.sandbox)
            _wait_ready(f"http://127.0.0.1:{self.bridge.local_ports[5000]}", time.time() + READY_TIMEOUT_S)
        except BaseException:
            self.stop_emulator(path_to_vm)
            raise

    def get_ip_address(self, path_to_vm: str) -> str:
        return self.bridge.vm_ip

    def save_state(self, path_to_vm: str, snapshot_name: str):
        raise NotImplementedError("agentenv starts every task from the template")

    def revert_to_snapshot(self, path_to_vm: str, snapshot_name: str) -> str:
        self.stop_emulator(path_to_vm)
        return path_to_vm

    def stop_emulator(self, path_to_vm: str, *args, **kwargs):
        if self.bridge is not None:
            with contextlib.suppress(Exception):
                self.bridge.close()
            self.bridge = None
        if self.sandbox is not None:
            try:
                self.sandbox.kill()
                _live.pop(self.sandbox.sandbox_id, None)
            except Exception as e:
                logger.warning("kill %s failed; retried at exit: %s", self.sandbox.sandbox_id, e)
            self.sandbox = None

    @property
    def sandbox_id(self) -> str | None:
        return self.sandbox.sandbox_id if self.sandbox is not None else None


_installed = False
_creating = threading.local()


def install() -> None:
    """Make ``DesktopEnv(provider_name="agentenv")`` work in this process."""
    global _installed
    if _installed:
        return
    import desktop_env.desktop_env as de
    import desktop_env.providers as providers

    original_factory = providers.create_vm_manager_and_provider
    original_init = de.DesktopEnv.__init__

    def factory(provider_name, region, use_proxy=False):
        if provider_name == PROVIDER_NAME or getattr(_creating, "agentenv", False):
            return AgentEnvVMManager(), AgentEnvProvider(region)
        return original_factory(provider_name, region, use_proxy=use_proxy)

    def init(self, *args, **kwargs):
        if kwargs.get("provider_name") != PROVIDER_NAME:
            return original_init(self, *args, **kwargs)
        # DesktopEnv validates the name against a fixed set; "docker" has the same fresh-guest reset semantics.
        kwargs["provider_name"] = "docker"
        _creating.agentenv = True
        try:
            original_init(self, *args, **kwargs)
        finally:
            _creating.agentenv = False
        self.provider_name = PROVIDER_NAME

    # Upstream's docker provider gives up after 10 s waiting for its create lock, which 32 concurrent starts exceed.
    import desktop_env.providers.docker.provider as docker_provider

    docker_provider.LOCK_TIMEOUT = max(docker_provider.LOCK_TIMEOUT, 600)
    providers.create_vm_manager_and_provider = factory
    de.create_vm_manager_and_provider = factory
    de.DesktopEnv.__init__ = init
    _installed = True
