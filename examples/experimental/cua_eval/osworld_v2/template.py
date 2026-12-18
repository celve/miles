"""Build OSWorld 2.1's desktop as an AgentENV (E2B-compatible) sandbox template.

The base is upstream's own pinned runtime image and its own pinned VM: the benchmark release manifest's
``runtime_image`` (``happysixd/osworld-docker``, stock ``qemus/qemu-docker``) with the release's
``osworld-v2-ubuntu-x86.qcow2`` at ``/System.qcow2``, where ``/run/install.sh`` finds it and makes the
``/boot.qcow2`` overlay QEMU boots. So the guest, the disk and the emulator are upstream's; only the place the
container runs is ours. The layers add:

- python3 and websockify 0.13.0 on ``10000 + port`` for 5000, 9222 and 8080, which ``bridge.py`` tunnels raw TCP
  through (AgentENV's gateway serves HTTP and WebSocket, not raw TCP);
- ``vm.sh``, which ``provider.py`` runs per task so each task's ``volume_size`` reaches QEMU as ``DISK_SIZE``;
- a start command that runs only the bridges, ready once all three listen.

    python -m examples.experimental.cua_eval.osworld_v2.template   # from the repo root; prints the alias

Endpoint and key: E2B_API_URL and E2B_SANDBOX_URL (read by the SDK), and E2B_API_KEY or E2B_API_KEY_FILE.
"""

import argparse
import base64
import hashlib
import os
import sys
import time
from pathlib import Path

# benchmark_releases/osworld-v2.1.json, provider_images.docker.ubuntu, at tag osworld-v2.1.
IMAGE = "happysixd/osworld-docker@sha256:0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9"
QCOW2_REPO = "xlangai/v2-image"
QCOW2_REVISION = "6e16459a2feb5a8f1ed65babcfe7a2a6205d049d"
QCOW2_ZIP = "osworld-v2-ubuntu-x86.qcow2.zip"
QCOW2_MEMBER = "osworld-v2-ubuntu-x86.qcow2"
QCOW2_ZIP_SHA256 = "14b08aa7ba6c023ecb91d46de8df5de32af4d1d6bd75ea925519caf9677fc8b3"
QCOW2_URL = f"https://huggingface.co/datasets/{QCOW2_REPO}/resolve/{QCOW2_REVISION}/{QCOW2_ZIP}"

WEBSOCKIFY_WHEEL = (
    "https://files.pythonhosted.org/packages/19/e8/6476cd85a71f7cfb04ca1e199809b75bc8580d075d4338ffcde4c761d620/"
    "websockify-0.13.0-py3-none-any.whl",
    "ac497a8dafc7f51d28ca989f01cdf5f8add663a497d425a56b159dcb8d6a314c",
)
GUEST_PORTS = (5000, 9222, 8080)
BRIDGE_PORT_OFFSET = 10000
ROOT = "/opt/osworld-v2"
LOG_DIR = "/var/log/osworld-v2"
DEFAULT_CPU_COUNT = 4
DEFAULT_MEMORY_MB = 8192

START_SH = f"""#!/bin/bash
# Only the bridges: provider.py starts QEMU per task, so each task's volume_size can reach it as DISK_SIZE.
set -u
mkdir -p {LOG_DIR}
for port in {" ".join(map(str, GUEST_PORTS))}; do
  PYTHONPATH={ROOT}/websockify python3 -m websockify "$((port + {BRIDGE_PORT_OFFSET}))" "127.0.0.1:$port" \\
    >"{LOG_DIR}/bridge-$port.log" 2>&1 &
done
wait
"""

# USER_PORTS becomes one QEMU hostfwd per port (network.sh getUserPorts); NETWORK=user skips the bridge path,
# which cannot work here because the sandbox kernel has no TUN driver. ALLOCATE=N keeps createDisk's free-space
# check from refusing a task that asks for a bigger data disk than the sandbox root, as qcow2 is sparse anyway.
VM_SH = f"""#!/bin/bash
set -u
# Docker creates the image's VOLUME [/storage] for it; a sandbox does not, and reset.sh exits on its absence.
mkdir -p {LOG_DIR} /storage
export NETWORK=user
export USER_PORTS="{",".join(map(str, GUEST_PORTS))}"
export ALLOCATE=N
/run/entry.sh >>"{LOG_DIR}/qemu.log" 2>&1
# Not exec: this line is how the provider learns QEMU died instead of waiting out the boot timeout.
echo "ENTRY_EXIT=$?" >>"{LOG_DIR}/qemu.log"
"""

READY_PY = f"""import socket, sys
for port in {[p + BRIDGE_PORT_OFFSET for p in GUEST_PORTS]!r}:
    with socket.socket() as s:
        s.settimeout(5)
        if s.connect_ex(("127.0.0.1", port)):
            sys.exit(1)
sys.exit(0)
"""

INSTALL_WEBSOCKIFY = f"""python3 - <<'PY'
import hashlib, io, urllib.request, zipfile
url, sha = {WEBSOCKIFY_WHEEL!r}
data = urllib.request.urlopen(url, timeout=120).read()
assert hashlib.sha256(data).hexdigest() == sha, "websockify wheel hash mismatch"
zipfile.ZipFile(io.BytesIO(data)).extractall("{ROOT}/websockify")
PY"""

# The manifest's artifact_sha256 covers the zip, so the zip is what is checked, before anything unpacks it.
FETCH_QCOW2 = f"""set -e
curl -fL --retry 5 --retry-delay 10 -o /tmp/{QCOW2_ZIP} {QCOW2_URL!r}
echo '{QCOW2_ZIP_SHA256}  /tmp/{QCOW2_ZIP}' | sha256sum -c -
unzip -p /tmp/{QCOW2_ZIP} {QCOW2_MEMBER} > /System.qcow2
rm -f /tmp/{QCOW2_ZIP}
qemu-img info /System.qcow2"""


def _put(path: str, text: str, mode: str) -> str:
    b64 = base64.b64encode(text.encode()).decode()
    return f"mkdir -p {os.path.dirname(path)} && echo {b64} | base64 -d >{path} && chmod {mode} {path}"


def layer() -> list[str]:
    return [
        # The runtime image carries QEMU and wget but no python3, unzip or curl.
        "apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 unzip curl"
        " && rm -rf /var/lib/apt/lists/*",
        INSTALL_WEBSOCKIFY,
        FETCH_QCOW2,
        _put(f"{ROOT}/start.sh", START_SH, "0755"),
        _put(f"{ROOT}/vm.sh", VM_SH, "0755"),
        _put(f"{ROOT}/ready.py", READY_PY, "0644"),
    ]


def api_opts() -> dict:
    key = os.environ.get("E2B_API_KEY")
    if not key:
        key = Path(os.environ.get("E2B_API_KEY_FILE", "~/.config/e2b/api_key")).expanduser().read_text().strip()
    return {"api_key": key}


def template_alias(cpu_count: int = DEFAULT_CPU_COUNT, memory_mb: int = DEFAULT_MEMORY_MB) -> str:
    h = hashlib.sha256("\n".join([IMAGE, *layer(), f"cpu={cpu_count} memory_mb={memory_mb}"]).encode())
    return f"lin4053-osworld-v21-{h.hexdigest()[:10]}"


def ensure_template(cpu_count: int = DEFAULT_CPU_COUNT, memory_mb: int = DEFAULT_MEMORY_MB) -> str:
    from e2b import Template

    alias = template_alias(cpu_count, memory_mb)
    if Template.alias_exists(alias, **api_opts()):
        return alias
    t = Template().from_image(IMAGE)
    for cmd in layer():
        t = t.run_cmd(cmd, user="root")
    t = t.set_user("root").set_start_cmd(f"{ROOT}/start.sh", f"python3 {ROOT}/ready.py")
    start = time.time()
    Template.build(
        t,
        alias,
        cpu_count=cpu_count,
        memory_mb=memory_mb,
        on_build_logs=lambda e: print(f"[{time.time() - start:6.0f}s] {e}", file=sys.stderr, flush=True),
        **api_opts(),
    )
    return alias


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpu-count", type=int, default=DEFAULT_CPU_COUNT)
    parser.add_argument("--memory-mb", type=int, default=DEFAULT_MEMORY_MB)
    parser.add_argument("--print-alias", action="store_true", help="print the alias without building")
    args = parser.parse_args()
    if args.print_alias:
        print(template_alias(args.cpu_count, args.memory_mb))
        return 0
    print(ensure_template(args.cpu_count, args.memory_mb))
    return 0


if __name__ == "__main__":
    sys.exit(main())
