"""Build one shared AgentENV/E2B template for all 64 programmatic AgenticVBench v1 tasks."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from pathlib import Path

from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider_api_key

HERE = Path(__file__).resolve().parent
BASE_IMAGE = "mirror.gcr.io/library/python:3.12-slim"
APT_PACKAGES = (
    "ffmpeg",
    "unzip",
    "curl",
    "ca-certificates",
    "libgl1",
    "libglib2.0-0",
    "gcc",
    "git",
    "python3-dev",
    "libsndfile1",
)
PIP_PACKAGES = (
    "numpy<3",
    "scipy<2",
    "opencv-python-headless==4.13.*",
    "scikit-image==0.25.*",
    "colour-science==0.4.*",
    "soundfile==0.13.*",
    "pesq",
    "pystoi==0.4.*",
    "librosa==0.11.*",
    "onnxruntime",
    "pillow",
    "matplotlib",
    "pysepm @ git+https://github.com/schmiph2/pysepm.git",
)
PYSEPM_PATCH = (
    "python3 -c \"import pathlib; p = pathlib.Path('/usr/local/lib/python3.12/site-packages/pysepm/qualityMeasures.py'); "
    "p.write_text(p.read_text().replace('np.NaN', 'np.nan'))\""
)
VERIFY_IMPORTS = (
    "python3 -c 'import cv2, numpy, scipy, skimage, colour, soundfile, pesq, pystoi, librosa, onnxruntime, pysepm, srmrpy, PIL, matplotlib'"
    " && ffmpeg -version >/dev/null && ffprobe -version >/dev/null"
)


def install_macos_system_dns() -> None:
    """Configure e2b's pyqwest transport to resolve Tailscale hostnames on macOS."""
    if sys.platform != "darwin":
        return
    import e2b.api.client_async as ca
    import e2b.api.client_sync as cs

    if not getattr(cs, "_miles_dns_patched", False):
        orig_sync = cs.SyncHTTPTransport
        cs.SyncHTTPTransport = lambda *a, **kw: orig_sync(*a, **{**kw, "use_system_dns": True})
        cs._miles_dns_patched = True
    if not getattr(ca, "_miles_dns_patched", False):
        orig_async = ca.HTTPTransport
        ca.HTTPTransport = lambda *a, **kw: orig_async(*a, **{**kw, "use_system_dns": True})
        ca._miles_dns_patched = True


def recipe_digest() -> str:
    h = hashlib.sha256()
    for part in (BASE_IMAGE, " ".join(APT_PACKAGES), " ".join(PIP_PACKAGES), PYSEPM_PATCH):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    h.update((HERE / "inspect_media.py").read_bytes())
    return h.hexdigest()[:10]


def default_template_name(prefix: str = "lin4112-agenticvbench-v1") -> str:
    return f"{prefix}-{recipe_digest()}"


def _put_cmd(dest: str, data: bytes, mode: str) -> str:
    b64 = base64.b64encode(data).decode("ascii")
    return f"mkdir -p $(dirname {dest}) && echo '{b64}' | base64 -d > {dest} && chmod {mode} {dest}"


def build_e2b_template():
    from e2b import Template

    apt_line = " ".join(APT_PACKAGES)
    pip_line = " ".join(f'"{p}"' for p in PIP_PACKAGES)
    inspect_bytes = (HERE / "inspect_media.py").read_bytes()
    return (
        Template()
        .from_image(BASE_IMAGE)
        .run_cmd(
            f"apt-get update && apt-get install -y --no-install-recommends {apt_line} && rm -rf /var/lib/apt/lists/*",
            user="root",
        )
        .run_cmd(f"pip install --no-cache-dir {pip_line}", user="root")
        .run_cmd(PYSEPM_PATCH, user="root")
        .run_cmd(_put_cmd("/opt/vbench/inspect_media.py", inspect_bytes, "0755"), user="root")
        .run_cmd(
            "mkdir -p /workspace/materials /workspace/output /workspace/work && chmod -R a+rX /opt/vbench", user="root"
        )
        .run_cmd(VERIFY_IMPORTS, user="root")
        .set_workdir("/workspace")
    )


def _status_str(status) -> str:
    val = status.status
    return str(getattr(val, "value", val))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=default_template_name())
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--memory-mb", type=int, default=8192)
    args = parser.parse_args(argv)

    install_macos_system_dns()
    from e2b import Template

    spec = PROVIDER_CREDENTIALS["e2b"]
    (key_var,) = spec["key_env_vars"]
    api_key = resolve_provider_api_key(key_var, spec["file_env_var"], spec["default_path"])

    if Template.exists(args.name, api_key=api_key):
        print(json.dumps({"name": args.name, "status": "already_exists"}), flush=True)
        return 0

    print(f"building AgentENV template {args.name} ({args.cpu} vCPU, {args.memory_mb} MiB)...", flush=True)
    started = time.time()
    info = Template.build_in_background(
        build_e2b_template(), args.name, cpu_count=args.cpu, memory_mb=args.memory_mb, api_key=api_key
    )
    print(f"template={info.template_id} build={info.build_id}", flush=True)
    offset, status = 0, None
    while True:
        try:
            status = Template.get_build_status(info, logs_offset=offset, api_key=api_key)
        except Exception as exc:
            print(f"poll error (retrying): {type(exc).__name__}: {exc}", flush=True)
            time.sleep(5)
            continue
        for entry in status.log_entries:
            print(f"[{entry.timestamp:%H:%M:%S}] {entry.message}".rstrip(), flush=True)
        offset += len(status.log_entries)
        if _status_str(status) in ("ready", "error"):
            break
        if not status.log_entries:
            time.sleep(5)

    out = {
        "name": args.name,
        "template_id": info.template_id,
        "status": _status_str(status),
        "reason": getattr(status, "reason", None),
        "seconds": round(time.time() - started, 1),
    }
    print(json.dumps(out), flush=True)
    return 0 if _status_str(status) == "ready" else 1


if __name__ == "__main__":
    sys.exit(main())
