"""Copy the files the template takes from OSWorld's VM out of ``Ubuntu.qcow2``, read-only.

Writes ``chrome130.tar`` (the VM's ``/opt/google/chrome``, Chrome 130.0.6723.58, which Google no longer
serves) and ``home-user.tar`` (the VM's ``/home/user`` without its baked guest server, whose
``/run_bash_script`` is broken, and without caches and snap state), plus ``vm-facts.txt``. Needs Linux,
root through ``sudo``, ``qemu-nbd`` (``apt-get install qemu-utils``) and the ``nbd`` kernel module.

    curl -fLO https://huggingface.co/datasets/xlangai/ubuntu_osworld/resolve/main/Ubuntu.qcow2.zip && unzip Ubuntu.qcow2.zip
    python extract_vm_files.py Ubuntu.qcow2 <out dir>
"""

import argparse
import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

NBD = "/dev/nbd0"
# The VM's baked guest server fails /run_bash_script; the template runs ScaleCUA's own.
HOME_EXCLUDES = (
    "home/user/server",
    "home/user/.cache",
    "home/user/snap",
    "home/user/.bash_history",
    "home/user/.viminfo",
)


def _sudo(*argv: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["sudo", *argv], check=True, text=True, **kwargs)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _mount_root(mount: Path) -> str:
    """Mount the qcow2's partition that holds Chrome; return its device."""
    for part in sorted(Path("/dev").glob(Path(NBD).name + "p*")):
        if subprocess.run(["sudo", "mount", "-o", "ro", str(part), str(mount)], capture_output=True).returncode:
            continue
        if (mount / "opt/google/chrome/chrome").exists():
            return str(part)
        _sudo("umount", str(mount))
    raise SystemExit("no partition with /opt/google/chrome")


def extract(qcow2: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    _sudo("modprobe", "nbd", "max_part=16")
    _sudo("qemu-nbd", "--read-only", "-c", NBD, str(qcow2))
    mount = Path(tempfile.mkdtemp(prefix="osworld-vm-"))
    try:
        time.sleep(3)  # the kernel scans the partition table asynchronously
        part = _mount_root(mount)
        try:
            # tar's own byte layout is what build_template.py pins, so keep these flags as LIN-3727 ran them
            _sudo("tar", "-C", str(mount), "-cpf", str(out / "chrome130.tar"), "opt/google/chrome")
            excludes = [f"--exclude={path}" for path in HOME_EXCLUDES]
            _sudo("tar", "-C", str(mount), "-cpf", str(out / "home-user.tar"), *excludes, "home/user")
            _sudo("chown", str(Path.home().owner()), str(out / "chrome130.tar"), str(out / "home-user.tar"))
            status = (mount / "var/lib/dpkg/status").read_text(errors="replace").split("\n\n")
            chrome_deb = next((s for s in status if s.startswith("Package: google-chrome-stable\n")), "")
            facts = {
                "partition": part,
                "hostname": (mount / "etc/hostname").read_text().strip(),
                "chrome_deb_version": next(
                    (line.split()[1] for line in chrome_deb.splitlines() if line.startswith("Version:")), ""
                ),
                "chrome130.tar sha256": _sha256(out / "chrome130.tar"),
                "home-user.tar sha256": _sha256(out / "home-user.tar"),
            }
        finally:
            _sudo("umount", str(mount))
    finally:
        _sudo("qemu-nbd", "-d", NBD, stdout=subprocess.DEVNULL)
    (out / "vm-facts.txt").write_text("".join(f"{k}={v}\n" for k, v in facts.items()))
    print((out / "vm-facts.txt").read_text(), end="")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("qcow2", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extract(args.qcow2.resolve(), args.out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
