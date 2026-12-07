"""Build ScaleCUA's no-KVM desktop as an AgentENV (E2B-compatible) sandbox template.

LIN-3727 showed this desktop gives the same setup and judge results as OSWorld's KVM VM on ScaleCUA's
verified RL tasks, given Chrome 130.0.6723.58 copied out of the VM image, a working Chrome sandbox,
hostname ``user-virtual-machine`` and GNOME's ``toolkit-accessibility``. It is built in two steps:

1. ``scalecua-desktop-files-<digest>``: ``template/Dockerfile`` with every ``COPY`` inlined as a base64
   ``RUN`` (AgentENV builds have no context upload, AgentENV#23). No start command, so nothing runs yet.
2. ``scalecua-desktop-<digest>``: a sandbox of step 1 receives the VM's ``/opt/google/chrome`` (Google
   no longer serves 130, and the tar is too large for a ``RUN``), installs it, starts the desktop, and
   is snapshotted under that name. Sandboxes created from it resume the running desktop.

The digests cover every input, so an unchanged tree reuses both templates and any change builds new ones.

    python -m examples.experimental.scalecua_desktop.build_template --chrome-tar chrome130.tar   # from the repo root
    python -m examples.experimental.scalecua_desktop.build_template --chrome-tar chrome130.tar --vm-home home-user.tar

``extract_vm_files.py`` makes the tars from OSWorld's ``Ubuntu.qcow2``. Endpoint and key: E2B_API_URL and
E2B_SANDBOX_URL (read by the SDK), and E2B_API_KEY or E2B_API_KEY_FILE (default ~/.config/e2b/api_key).
"""

import argparse
import base64
import hashlib
import io
import re
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE_DIR = HERE / "template"

# The tar LIN-3727 copied out of OSWorld's Ubuntu.qcow2 and verified on 176/176 tasks.
VM_CHROME_TAR_SHA256 = "ca23dece719e3249e3be739d60d302e7a854c729835e2d1062141a752decbe6d"
CHROME_VERSION = "130.0.6723.58"
DEFAULT_CPU_COUNT = 4
DEFAULT_MEMORY_MB = 8192
STAGE_DIR = "/tmp/vm-files"
START_CMD = "/opt/scalecua-desktop/start.sh"
READY_CMD = "/opt/scalecua-desktop/ready.sh"

INSTALL_SCRIPT = f"""#!/bin/bash
set -euo pipefail
cd {STAGE_DIR}
sha256sum -c sums
rm -rf /opt/google/chrome && tar -xpf chrome130.tar -C /
apt-mark hold google-chrome-stable >/dev/null
google-chrome --version | grep -q '^Google Chrome {re.escape(CHROME_VERSION)} '
test "$(stat -c '%a %U' /opt/google/chrome/chrome-sandbox)" = "4755 root"
if [ -f home-user.tar ]; then tar -xpf home-user.tar -C / && chown -R user:user /home/user; fi
cd / && rm -rf {STAGE_DIR}
setsid {START_CMD} >/dev/null 2>&1 </dev/null &
for _ in $(seq 1 600); do {READY_CMD} >/dev/null 2>&1 && break; sleep 0.2; done
{READY_CMD}
"""


def _tar_b64(src: Path) -> str:
    # fixed owner, mode and mtime keep the image and the alias digest independent of the checkout's umask
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.GNU_FORMAT) as tar:
        for path in sorted(src.rglob("*")):
            info = tar.gettarinfo(path, arcname=str(path.relative_to(src)))
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            info.mtime = 0
            info.mode = 0o755 if path.is_dir() or path.stat().st_mode & 0o100 else 0o644
            if path.is_file():
                with path.open("rb") as fh:
                    tar.addfile(info, fh)
            else:
                tar.addfile(info)
    # gzip stamps the time into its header; zero it so the payload is byte-for-byte stable
    data = bytearray(buf.getvalue())
    data[4:8] = b"\0\0\0\0"
    return base64.b64encode(bytes(data)).decode()


def inlined_dockerfile() -> str:
    """The Dockerfile with each ``COPY <src> <dest>`` turned into a ``RUN`` that writes it from base64."""

    def replace(match: re.Match) -> str:
        src, dest = TEMPLATE_DIR / match.group(1), match.group(2)
        if src.is_file():
            data = base64.b64encode(src.read_bytes()).decode()
            return f"RUN mkdir -p {Path(dest).parent} && echo {data} | base64 -d > {dest}"
        return f"RUN mkdir -p {dest} && echo {_tar_b64(src)} | base64 -d | tar -xz --no-same-owner -C {dest}"

    text = (TEMPLATE_DIR / "Dockerfile").read_text()
    # some e2b releases print a line to stdout for every comment they parse
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    text = re.sub(r"^COPY\s+(\S+)\s+(\S+)\s*$", replace, text, flags=re.M)
    if re.search(r"^(COPY|ADD)\s", text, flags=re.M):
        raise ValueError("a COPY or ADD survived inlining; AgentENV cannot resolve it")
    return text


def _digest(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:10]


def files_alias(cpu_count: int = DEFAULT_CPU_COUNT, memory_mb: int = DEFAULT_MEMORY_MB) -> str:
    return f"scalecua-desktop-files-{_digest(inlined_dockerfile(), f'cpu={cpu_count} memory_mb={memory_mb}')}"


def template_alias(
    chrome_sha256: str = VM_CHROME_TAR_SHA256,
    home_sha256: str | None = None,
    cpu_count: int = DEFAULT_CPU_COUNT,
    memory_mb: int = DEFAULT_MEMORY_MB,
) -> str:
    """``scalecua-desktop[-home]-<digest>``, the digest covering the files template, the install and the tars."""
    parts = [
        files_alias(cpu_count, memory_mb),
        INSTALL_SCRIPT,
        *((TEMPLATE_DIR / "files/opt/scalecua-desktop" / name).read_text() for name in ("start.sh", "ready.sh")),
        chrome_sha256,
        home_sha256 or "",
    ]
    return f"scalecua-desktop{'-home' if home_sha256 else ''}-{_digest(*parts)}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def api_opts() -> dict:
    from miles.rollout.agentic.credentials import resolve_provider_api_key

    return {"api_key": resolve_provider_api_key("E2B_API_KEY", "E2B_API_KEY_FILE", "~/.config/e2b/api_key")}


def ensure_files_template(
    *, cpu_count: int = DEFAULT_CPU_COUNT, memory_mb: int = DEFAULT_MEMORY_MB, on_logs: Callable | None = None
) -> str:
    from e2b import Template

    alias = files_alias(cpu_count, memory_mb)
    if not Template.alias_exists(alias, **api_opts()):
        Template.build(
            Template().from_dockerfile(inlined_dockerfile()),
            alias,
            cpu_count=cpu_count,
            memory_mb=memory_mb,
            on_build_logs=on_logs,
            **api_opts(),
        )
    return alias


def ensure_template(
    chrome_tar: Path,
    vm_home_tar: Path | None = None,
    *,
    cpu_count: int = DEFAULT_CPU_COUNT,
    memory_mb: int = DEFAULT_MEMORY_MB,
    allow_other_chrome: bool = False,
    on_logs: Callable | None = None,
    log: Callable[[str], None] = print,
) -> str:
    """Build the template unless its name already exists; return the name sandboxes are created from."""
    from e2b import Sandbox, Template

    chrome_sha = sha256_file(chrome_tar)
    if chrome_sha != VM_CHROME_TAR_SHA256 and not allow_other_chrome:
        raise ValueError(
            f"{chrome_tar} has SHA-256 {chrome_sha}, not the VM tar LIN-3727 verified ({VM_CHROME_TAR_SHA256})"
        )
    home_sha = sha256_file(vm_home_tar) if vm_home_tar else None
    alias = template_alias(chrome_sha, home_sha, cpu_count, memory_mb)
    if Template.alias_exists(alias, **api_opts()):
        return alias

    base = ensure_files_template(cpu_count=cpu_count, memory_mb=memory_mb, on_logs=on_logs)
    log(f"installing the VM's files into a sandbox of {base}")
    sbx = Sandbox.create(base, timeout=1800, metadata={"purpose": "scalecua-desktop-build"}, **api_opts())
    try:
        uploads = {"chrome130.tar": (chrome_tar, chrome_sha)}
        if vm_home_tar:
            uploads["home-user.tar"] = (vm_home_tar, home_sha)
        sums = "".join(f"{sha}  {name}\n" for name, (_, sha) in uploads.items())
        sbx.files.write(f"{STAGE_DIR}/sums", sums, user="root")
        sbx.files.write(f"{STAGE_DIR}/install.sh", INSTALL_SCRIPT, user="root")
        for name, (path, _) in uploads.items():
            started = time.time()
            with Path(path).open("rb") as fh:
                sbx.files.write(f"{STAGE_DIR}/{name}", fh, user="root", request_timeout=1800)
            log(f"uploaded {name} in {time.time() - started:.0f} s")
        result = sbx.commands.run(f"bash {STAGE_DIR}/install.sh", user="root", timeout=900)
        log(result.stdout.strip())
        sbx.create_snapshot(name=alias, **api_opts())
    finally:
        sbx.kill()
    return alias


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--chrome-tar", type=Path, required=True, help="the VM's /opt/google/chrome, from extract_vm_files.py"
    )
    parser.add_argument("--vm-home", type=Path, help="also lay the VM's /home/user over the template's")
    parser.add_argument("--allow-other-chrome", action="store_true", help="accept a Chrome tar other than LIN-3727's")
    parser.add_argument("--cpu-count", type=int, default=DEFAULT_CPU_COUNT)
    parser.add_argument("--memory-mb", type=int, default=DEFAULT_MEMORY_MB)
    args = parser.parse_args()
    alias = ensure_template(
        args.chrome_tar,
        args.vm_home,
        cpu_count=args.cpu_count,
        memory_mb=args.memory_mb,
        allow_other_chrome=args.allow_other_chrome,
        on_logs=lambda entry: print(f"  | {entry}", flush=True),
        log=lambda line: print(line, flush=True),
    )
    print(alias)
    return 0


if __name__ == "__main__":
    sys.exit(main())
