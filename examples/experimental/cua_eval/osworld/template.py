"""Build OSWorld-Verified's desktop as an AgentENV (E2B-compatible) sandbox template.

The base is trycua's ``bench-osworld:verified`` rootfs: the official OSWorld ``Ubuntu.qcow2``'s own userland
(GNOME, Chrome 130, the benchmark apps, OSWorld's guest server in ``/home/user/server``) with supervisord in
place of systemd. AgentENV runs ``/bin/sh`` as PID 1 and has no KVM, so this layer only adds:

- the VM's hostname, ``user-virtual-machine``, which some judges read;
- gnome-shell's one-time "Screen Lock disabled" marker, so a desktop without GDM shows no banner the VM lacks;
- websockify 0.13.0 on ``10000 + port`` for 5000, 9222 and 8080, which ``bridge.py`` tunnels raw TCP through
  (the gateway rewrites Host, needs a traffic token, and drops responses whose headers take over 30 s);
- a start command that runs trycua's entrypoint and the bridges, ready once the guest server serves a screenshot.

The alias's digest covers the pinned image, the wheel and this file's layer, so an unchanged tree reuses it.

    python -m examples.experimental.cua_eval.osworld.template          # from the repo root; prints the alias

Endpoint and key: E2B_API_URL and E2B_SANDBOX_URL (read by the SDK), and E2B_API_KEY or E2B_API_KEY_FILE.
"""

import argparse
import base64
import hashlib
import os
import sys
import time
from pathlib import Path

IMAGE = "ghcr.io/trycua/bench-osworld@sha256:d72d8995e9f4bf4ab324dc904086e633ccc5569edab1725277561ea17ca343cb"
WEBSOCKIFY_WHEEL = (
    "https://files.pythonhosted.org/packages/19/e8/6476cd85a71f7cfb04ca1e199809b75bc8580d075d4338ffcde4c761d620/"
    "websockify-0.13.0-py3-none-any.whl",
    "ac497a8dafc7f51d28ca989f01cdf5f8add663a497d425a56b159dcb8d6a314c",
)
GUEST_PORTS = (5000, 9222, 8080)
BRIDGE_PORT_OFFSET = 10000
HOSTNAME = "user-virtual-machine"
ROOT = "/opt/osworld-agentenv"
DEFAULT_CPU_COUNT = 4
DEFAULT_MEMORY_MB = 8192

START_SH = f"""#!/bin/bash
# trycua's entrypoint (supervisord: system bus, Xorg dummy, GNOME, OSWorld's server), then a bridge per guest port.
set -u
log=/var/log/osworld-agentenv
mkdir -p "$log"
hostname {HOSTNAME}
grep -q '{HOSTNAME}' /etc/hosts || echo '127.0.1.1 {HOSTNAME}' >>/etc/hosts
/opt/cua/bin/entrypoint.sh >"$log/entrypoint.log" 2>&1 &
for port in {" ".join(map(str, GUEST_PORTS))}; do
  runuser -u user -- env PYTHONPATH={ROOT}/websockify python3 -m websockify "$((port + {BRIDGE_PORT_OFFSET}))" "localhost:$port" \\
    >"$log/bridge-$port.log" 2>&1 &
done
wait
"""

READY_PY = """import subprocess, sys, urllib.request
if subprocess.run(["pgrep", "-x", "gnome-shell"], capture_output=True).returncode:
    sys.exit(1)
try:
    body = urllib.request.urlopen("http://127.0.0.1:5000/screenshot", timeout=10).read()
except Exception:
    sys.exit(1)
sys.exit(0 if body[:8] == b"\\x89PNG\\r\\n\\x1a\\n" else 1)
"""

INSTALL_WEBSOCKIFY = f"""python3 - <<'PY'
import hashlib, io, urllib.request, zipfile
url, sha = {WEBSOCKIFY_WHEEL!r}
data = urllib.request.urlopen(url, timeout=120).read()
assert hashlib.sha256(data).hexdigest() == sha, "websockify wheel hash mismatch"
zipfile.ZipFile(io.BytesIO(data)).extractall("{ROOT}/websockify")
PY"""


def _put(path: str, text: str, mode: str) -> str:
    b64 = base64.b64encode(text.encode()).decode()
    return f"mkdir -p {os.path.dirname(path)} && echo {b64} | base64 -d >{path} && chmod {mode} {path}"


def layer() -> list[str]:
    return [
        INSTALL_WEBSOCKIFY,
        _put(f"{ROOT}/start.sh", START_SH, "0755"),
        _put(f"{ROOT}/ready.py", READY_PY, "0644"),
        f"chmod -R a+rX {ROOT}",
        # gnome-shell's main.js notifies once per home unless this file exists (it deletes it when GDM can lock).
        "install -d -o user -g user /home/user/.local/share/gnome-shell"
        " && install -o user -g user -m 0644 /dev/null /home/user/.local/share/gnome-shell/lock-warning-shown",
    ]


def template_alias(cpu_count: int = DEFAULT_CPU_COUNT, memory_mb: int = DEFAULT_MEMORY_MB) -> str:
    h = hashlib.sha256("\n".join([IMAGE, *layer(), f"cpu={cpu_count} memory_mb={memory_mb}"]).encode())
    return f"osworld-verified-{h.hexdigest()[:10]}"


def api_opts() -> dict:
    key = os.environ.get("E2B_API_KEY")
    if not key:
        key = Path(os.environ.get("E2B_API_KEY_FILE", "~/.config/e2b/api_key")).expanduser().read_text().strip()
    return {"api_key": key}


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
