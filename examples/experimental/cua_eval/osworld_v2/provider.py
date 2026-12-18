"""An ``agentenv`` provider for OSWorld 2.1's ``DesktopEnv``, registered at runtime.

Each ``start_emulator`` creates one sandbox from the ``template.py`` desktop, starts upstream's own QEMU
entrypoint in it with this task's ``volume_size`` as ``DISK_SIZE``, and opens a ``bridge.py`` tunnel;
``revert_to_snapshot`` kills it, so ``DesktopEnv.reset`` brings a fresh VM per task, as the docker provider does.
``install()`` patches OSWorld in this process only; no OSWorld file changes.

    from examples.experimental.cua_eval.osworld_v2 import provider
    provider.install()
    env = DesktopEnv(provider_name="agentenv", ...)   # path_to_vm is ignored; the template alias is the VM

Ported from ``examples/experimental/cua_eval/osworld/provider.py`` on branch
``LIN-4018/run-base-qwen3-8-27b-on-osworld``, with three changes: the sandbox sweep survives SIGTERM, which
``atexit`` does not; ``path_to_vm`` can no longer displace the template; and QEMU starts per task rather than at
sandbox create, so each task's ``volume_size`` reaches it.

Environment: E2B_API_URL, E2B_SANDBOX_URL, E2B_API_KEY or E2B_API_KEY_FILE; OSWORLD_V2_AGENTENV_TEMPLATE
overrides the alias; OSWORLD_V2_AGENTENV_CREATE_GAP (seconds between creates across processes, default 0.5) and
OSWORLD_V2_AGENTENV_LOCK (the pacing lock file).
"""

import atexit
import contextlib
import fcntl
import json
import logging
import os
import signal
import struct
import threading
import time
from pathlib import Path

import requests

from .bridge import SandboxBridge
from .template import LOG_DIR, ROOT, api_opts, template_alias

logger = logging.getLogger("desktopenv.providers.agentenv")

PROVIDER_NAME = "agentenv"
SANDBOX_TIMEOUT_S = 10 * 3600
SCREENSHOT_READ_TIMEOUT_S = 60
BOOT_TIMEOUT_S = int(os.environ.get("OSWORLD_V2_AGENTENV_BOOT_TIMEOUT", "900"))
DEAD_CHECK_EVERY_S = 20
CREATE_ATTEMPTS = 6
# Upstream's docker provider's own defaults (DockerProvider.__init__); prepare_volume replaces DISK_SIZE.
VM_ENV = {"DISK_SIZE": "32G", "RAM_SIZE": "4G", "CPU_CORES": "4"}

# QEMU's user-mode gateway, which is this sandbox's loopback as the guest sees it (VM_NET_IP is 20.20.20.21).
SLIRP_HOST = "20.20.20.1"
SITE_PROXY = Path(__file__).parent / "site_proxy.py"

# The release manifest pins a "1920x1080" AMI and the runner defaults to it, but nothing in the docker path
# pushes a mode into the guest, and QEMU's virtio display does not land on one reliably. So it is set and checked.
SCREEN = tuple(int(n) for n in os.environ.get("OSWORLD_V2_SCREEN", "1920x1080").split("x"))
SCREEN_TIMEOUT_S = 90

# Sandbox id -> pid of the process that created it, so whichever process holds a sandbox at exit kills it.
_live: dict[str, int] = {}


def _kill_leftovers() -> None:
    from e2b import Sandbox

    for sandbox_id, pid in list(_live.items()):
        if pid == os.getpid():
            with contextlib.suppress(Exception):
                Sandbox.kill(sandbox_id, **api_opts())
            _live.pop(sandbox_id, None)


def _install_sweep() -> None:
    """A killed runner still has to give its sandboxes back; ``atexit`` alone misses every signal."""
    atexit.register(_kill_leftovers)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        previous = signal.getsignal(sig)

        def handler(signum, frame, previous=previous):
            _kill_leftovers()
            if callable(previous):
                return previous(signum, frame)
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        with contextlib.suppress(ValueError):  # a non-main thread cannot install handlers
            signal.signal(sig, handler)


def _pace_creates() -> None:
    """Space sandbox creates across every process on this host (the runner forks one per env)."""
    gap = float(os.environ.get("OSWORLD_V2_AGENTENV_CREATE_GAP", "0.5"))
    lock = Path(os.environ.get("OSWORLD_V2_AGENTENV_LOCK", "/tmp/osworld-v2-agentenv-create.lock"))
    with open(lock, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        last = float(f.read() or 0)
        if (wait := last + gap - time.time()) > 0:
            time.sleep(wait)
        f.seek(0)
        f.truncate()
        f.write(str(time.time()))


def _wait_ready(server: str, deadline: float, sandbox=None) -> None:
    next_dead_check = time.time() + DEAD_CHECK_EVERY_S
    while True:
        try:
            r = requests.get(f"{server}/screenshot", timeout=(5, 30))
            if r.status_code == 200 and r.content[:4] == b"\x89PNG":
                return
        except requests.RequestException:
            pass
        if sandbox is not None and time.time() > next_dead_check:
            next_dead_check = time.time() + DEAD_CHECK_EVERY_S
            dead = False
            with contextlib.suppress(Exception):  # envd stalls under load; a missed check costs one interval
                probe = sandbox.commands.run(
                    f"grep -c ENTRY_EXIT {LOG_DIR}/qemu.log || true", user="root", timeout=30
                )
                dead = (probe.stdout or "0").strip() not in ("", "0")
            if dead:
                raise RuntimeError("QEMU exited before the guest server answered")
        if time.time() > deadline:
            raise TimeoutError(f"guest server at {server} not ready in {BOOT_TIMEOUT_S} s")
        time.sleep(2)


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
        return resolve_template()


def resolve_template() -> str:
    return os.environ.get("OSWORLD_V2_AGENTENV_TEMPLATE") or template_alias()


def fleet_state() -> dict | None:
    """The website fleet's `fleet.json`, or None when this run has no website tasks."""
    path = os.environ.get("OSWORLD_V2_FLEET_STATE")
    return json.loads(Path(path).read_text()) if path else None


class AgentEnvProvider:
    def __init__(self, region: str | None = None):
        self.region = region
        self.sandbox = None
        self.bridge: SandboxBridge | None = None
        self.volume_size: int | None = None
        self.environment = dict(VM_ENV)

    def prepare_volume(self, path_to_vm: str, volume_size, os_type: str):
        from desktop_env.providers.volume import normalize_volume_size

        requested_size = normalize_volume_size(volume_size)
        if requested_size is None:
            return
        self.volume_size = requested_size
        self.environment["DISK_SIZE"] = f"{requested_size}G"

    def finalize_volume(self, path_to_vm, volume_size, os_type, controller, setup_controller, client_password):
        from desktop_env.providers.volume import expand_guest_volume, normalize_volume_size

        if normalize_volume_size(volume_size) is None:
            return
        # No expected_size_gb, exactly as the docker provider calls it: DISK_SIZE is a second disk there too.
        expand_guest_volume(
            os_type=os_type,
            controller=controller,
            setup_controller=setup_controller,
            client_password=client_password,
        )

    def start_emulator(self, path_to_vm: str, headless: bool = True, os_type: str = "Ubuntu", *args, **kwargs):
        from e2b import Sandbox

        if self.sandbox is not None:
            return
        # Never path_to_vm: on the docker path DesktopEnv passes it through untouched, and a stray --path_to_vm
        # would then name a template that does not exist.
        alias = resolve_template()
        last_error = None
        for attempt in range(CREATE_ATTEMPTS):
            _pace_creates()
            try:
                # A just-built template's snapshot can answer "not ready" for minutes (LIN-2392).
                self.sandbox = Sandbox.create(
                    alias, timeout=SANDBOX_TIMEOUT_S, metadata={"owner": alias, "pid": str(os.getpid())}, **api_opts()
                )
                break
            except Exception as e:  # the SDK raises several types for 5xx and timeouts
                last_error = e
                logger.warning("sandbox create %d/%d failed: %s", attempt + 1, CREATE_ATTEMPTS, e)
                time.sleep(min(60, 5 * 2**attempt))
        else:
            raise RuntimeError(f"AgentENV create failed {CREATE_ATTEMPTS} times") from last_error
        _live[self.sandbox.sandbox_id] = os.getpid()
        logger.info("sandbox %s from %s (%s)", self.sandbox.sandbox_id, alias, self.environment)
        try:
            fleet = fleet_state()
            if fleet:
                self._start_site_proxy(fleet)
            self.sandbox.commands.run(
                f"{ROOT}/vm.sh", envs=dict(self.environment), user="root", background=True, timeout=0
            )
            self.bridge = SandboxBridge(self.sandbox)
            server = f"http://127.0.0.1:{self.bridge.local_ports[5000]}"
            _wait_ready(server, time.time() + BOOT_TIMEOUT_S, self.sandbox)
            self._pin_resolution(server)
            if fleet:
                self._point_guest_at_fleet(fleet, server)
        except BaseException:
            self._dump_qemu_log()
            self.stop_emulator(path_to_vm)
            raise

    def _start_site_proxy(self, fleet: dict) -> None:
        """Serve the fleet's sites on this sandbox's port 80, which the guest reaches as SLIRP_HOST."""
        from e2b import Sandbox

        # Read live rather than stored: the gateway answers 401 without it, and it belongs in no file.
        token = Sandbox.connect(fleet["sandbox_id"], **api_opts()).traffic_access_token or ""
        # qemu-docker's web viewer (web.conf) also listens on 80; whichever binds second dies, the VM or the sites.
        self.sandbox.commands.run(
            "sed -i '/^[[:space:]]*listen 80;/d' /etc/nginx/sites-enabled/web.conf", user="root", timeout=30
        )
        self.sandbox.files.write(f"{ROOT}/site_proxy.py", SITE_PROXY.read_text(), user="root")
        self.sandbox.commands.run(
            f"python3 {ROOT}/site_proxy.py --port 80 >>{LOG_DIR}/site_proxy.log 2>&1",
            user="root", background=True, timeout=0,
            envs={
                "LIN4053_FLEET_SANDBOX": fleet["sandbox_id"],
                "LIN4053_GATEWAY_IP": os.environ["OSWORLD_V2_GATEWAY_IP"],
                "LIN4053_TRAFFIC_TOKEN": token,
            },
        )

    def _pin_resolution(self, server: str) -> None:
        """Put the guest at the pinned screen size and confirm it from a screenshot, which is what the agent sees."""
        width, height = SCREEN
        self._guest(server, f"xrandr --output Virtual-1 --mode {width}x{height}")
        deadline = time.time() + SCREEN_TIMEOUT_S
        while True:
            shot = requests.get(f"{server}/screenshot", timeout=60).content
            size = struct.unpack(">II", shot[16:24])
            if size == (width, height):
                return
            if time.time() > deadline:
                raise RuntimeError(f"guest screen is {size[0]}x{size[1]}, not the pinned {width}x{height}")
            time.sleep(2)

    @staticmethod
    def _guest(server: str, command: str, timeout: int = 60) -> dict:
        payload = {"command": f"export DISPLAY=:0; {command}", "shell": True, "timeout": timeout}
        response = requests.post(f"{server}/setup/execute", json=payload, timeout=timeout + 30)
        if response.status_code != 200:
            raise RuntimeError(f"guest command failed: {response.status_code} {response.text[:200]}")
        return response.json()

    def _point_guest_at_fleet(self, fleet: dict, server: str) -> None:
        """Resolve every site inside the guest to the slirp gateway, where the sandbox's proxy answers.

        The names have to resolve here as well as on the runner's own host, because WEBSITE_HOST_SUFFIX is one
        string both sides build URLs from (desktop_env/controllers/website.py:54-56).
        """
        hosts = " ".join(f"{site}.{fleet['suffix']}" for site in fleet["sites"])
        password = os.environ.get("OSWORLD_V2_CLIENT_PASSWORD", "osworld-public-evaluation")
        # sudo -S takes the password on stdin, so the lines themselves go in the inner shell's argument.
        inner = f"printf '{SLIRP_HOST} %s\\n' {hosts} >> /etc/hosts"
        self._guest(server, f'echo {password} | sudo -S sh -c "{inner}"')
        probe = f"http://{fleet['sites'][0]}.{fleet['suffix']}/"
        result = self._guest(server, f"python3 -c \"import urllib.request as u; print(u.urlopen('{probe}', timeout=30).status)\"")
        if result.get("returncode") != 0:
            raise RuntimeError(f"guest cannot reach the fleet at {probe}: {str(result)[:300]}")

    def _dump_qemu_log(self) -> None:
        """The boot log dies with the sandbox, and it is the only account of a VM that never came up."""
        with contextlib.suppress(Exception):
            tail = self.sandbox.commands.run(f"tail -c 4000 {LOG_DIR}/qemu.log", user="root", timeout=30)
            logger.error("qemu.log tail from %s:\n%s", self.sandbox.sandbox_id, tail.stdout)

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


def _patient_screenshots() -> None:
    """Give each screenshot read 60 s instead of upstream's 10 s, keeping its 3 attempts.

    Through the gateway bridge a guest screenshot sometimes stalls for over 30 s and then recovers; upstream's
    controller gives up after 3 x 10 s and the episode ends as an error. Every other request is left as it is.
    """
    import desktop_env.controllers.python as controller

    class _Requests:
        def __getattr__(self, name):
            return getattr(requests, name)

        def get(self, url, *args, **kwargs):
            if str(url).endswith("/screenshot"):
                kwargs["timeout"] = max(kwargs.get("timeout") or 0, SCREENSHOT_READ_TIMEOUT_S)
            return requests.get(url, *args, **kwargs)

    controller.requests = _Requests()


def install() -> None:
    """Make ``DesktopEnv(provider_name="agentenv")`` work in this process."""
    global _installed
    if _installed:
        return
    import desktop_env.desktop_env as de
    import desktop_env.providers as providers

    original_factory = providers.create_vm_manager_and_provider
    original_init = de.DesktopEnv.__init__

    def factory(provider_name, region, use_proxy=False, use_public_ip=False):
        if provider_name == PROVIDER_NAME or getattr(_creating, "agentenv", False):
            return AgentEnvVMManager(), AgentEnvProvider(region)
        return original_factory(provider_name, region, use_proxy=use_proxy, use_public_ip=use_public_ip)

    def init(self, *args, **kwargs):
        if kwargs.get("provider_name") != PROVIDER_NAME:
            return original_init(self, *args, **kwargs)
        # DesktopEnv validates the name against a fixed set; "docker" has the same fresh-guest reset semantics.
        kwargs["provider_name"] = "docker"
        kwargs["path_to_vm"] = None
        _creating.agentenv = True
        try:
            original_init(self, *args, **kwargs)
        finally:
            _creating.agentenv = False
        self.provider_name = PROVIDER_NAME

    providers.create_vm_manager_and_provider = factory
    de.create_vm_manager_and_provider = factory
    de.DesktopEnv.__init__ = init
    _patient_screenshots()
    _install_sweep()
    _installed = True
