"""Build one shared AgentENV/E2B template for all 64 programmatic AgenticVBench v1 tasks."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gzip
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
CLAUDE_CODE_VERSION = "2.1.352"
# The linux-x64 checksum in the release's manifest.json.
CLAUDE_CODE_SHA256 = "8bc94a846d365351c589c3e249b3c15de0f4fa7b17e32b903ad137d9cfdfa2fa"
CLAUDE_CODE_INSTALL = (
    "apt-get update && apt-get install -y --no-install-recommends procps && rm -rf /var/lib/apt/lists/* && "
    "curl -fsSL -o /usr/local/bin/claude "
    f"https://downloads.claude.ai/claude-code-releases/{CLAUDE_CODE_VERSION}/linux-x64/claude && "
    f"echo '{CLAUDE_CODE_SHA256}  /usr/local/bin/claude' | sha256sum -c - && "
    "chmod 755 /usr/local/bin/claude && claude --version"
)
PIPER_VOICE_ONNX_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
)
PIPER_VOICE_JSON_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"
)
PIPER_VOICE_ONNX_SHA256 = "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f"
PIPER_INSTALL = (
    "pip install --no-cache-dir 'piper-tts==1.9.*' && "
    "mkdir -p /opt/vbench/voices && "
    f"curl -fsSL --retry 5 --retry-delay 3 -o /opt/vbench/voices/en_US-lessac-medium.onnx {PIPER_VOICE_ONNX_URL} && "
    f"echo '{PIPER_VOICE_ONNX_SHA256}  /opt/vbench/voices/en_US-lessac-medium.onnx' | sha256sum -c - && "
    f"curl -fsSL --retry 5 --retry-delay 3 -o /opt/vbench/voices/en_US-lessac-medium.onnx.json {PIPER_VOICE_JSON_URL} && "
    "chmod -R a+rX /opt/vbench/voices && "
    "echo 'voice test' | piper -m /opt/vbench/voices/en_US-lessac-medium.onnx -f /tmp/piper_test.wav && "
    "test -s /tmp/piper_test.wav && rm -f /tmp/piper_test.wav"
)
REPURPOSE_EXTRA_APT = ("tesseract-ocr",)
REPURPOSE_EXTRA_PIP = (
    "pyyaml>=6.0",
    "ImageHash>=4.3.1",
    "pytesseract>=0.3.10",
    "click>=8.0",
    "platformdirs",
    "tqdm",
)
REPURPOSE_SCENEDETECT_INSTALL = (
    "pip install --no-cache-dir --no-deps 'scenedetect==0.7.*' && "
    "python3 -c 'import yaml, imagehash, pytesseract, scenedetect, librosa; assert librosa.__version__.startswith(\"0.11.\")'"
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


_BAKE_MATERIALS_SCRIPT = r"""
import concurrent.futures, gzip, hashlib, json, os, shutil, tarfile, tempfile, urllib.request, zipfile
from pathlib import Path

pins = json.loads(gzip.decompress(Path('/tmp/media_pins.json.gz').read_bytes()).decode('utf-8'))['tasks']
out_dir = Path('/opt/vbench_materials')
out_dir.mkdir(parents=True, exist_ok=True)

def bake_one(pin):
    tid = pin['task_id']
    url = pin['pinned_url']
    expected = pin['zip_sha256']
    has_golden = bool(pin.get('has_golden_subdir'))
    with tempfile.TemporaryDirectory(prefix='bake_') as tmp:
        zpath = Path(tmp) / f'{tid}.zip'
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'miles-agentic-vbench/1.0'})
                with urllib.request.urlopen(req, timeout=180) as resp, zpath.open('wb') as f:
                    shutil.copyfileobj(resp, f, length=1024 * 1024)
                break
            except Exception:
                if attempt == 3:
                    raise
        h = hashlib.sha256()
        with zpath.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        got = h.hexdigest()
        if got != expected:
            raise ValueError(f'SHA256 mismatch for {tid}: expected {expected}, got {got}')
        mat_dir = Path(tmp) / 'materials'
        mat_dir.mkdir()
        with zipfile.ZipFile(zpath, 'r') as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                name = info.filename.lstrip('/')
                if not name or name.endswith('/') or name.startswith('__MACOSX/') or Path(name).name == '.DS_Store':
                    continue
                if has_golden:
                    if not name.startswith('input/'):
                        continue
                    rel = name.removeprefix('input/')
                else:
                    rel = name
                if not rel or rel.startswith('golden/') or '/golden/' in rel:
                    continue
                dst = (mat_dir / rel).resolve()
                if not str(dst).startswith(str(mat_dir.resolve()) + os.sep):
                    raise ValueError(f'Unsafe zip path {info.filename!r}')
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, 'r') as src, dst.open('wb') as out:
                    shutil.copyfileobj(src, out)
        tar_path = out_dir / f'{tid}.tar'
        with tarfile.open(tar_path, 'w') as tf:
            for p in sorted(p for p in mat_dir.rglob('*') if p.is_file()):
                arc = p.relative_to(mat_dir).as_posix()
                assert 'golden' not in arc.split('/'), f'golden leaked in {tid}: {arc}'
                tf.add(p, arcname=arc)
        return tid, tar_path.stat().st_size

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(bake_one, pins))
assert len(results) == len(pins) == 64, f'expected 64 tars, got {len(results)}'
total_mb = sum(sz for _, sz in results) / (1024 * 1024)
print(f'Baked {len(results)} verified materials tars ({total_mb:.1f} MiB total), 0 golden files')
""".strip()


def recipe_digest(bake_materials: bool = False, claude_code: bool = False, v2_tools: bool = False) -> str:
    h = hashlib.sha256()
    for part in (BASE_IMAGE, " ".join(APT_PACKAGES), " ".join(PIP_PACKAGES), PYSEPM_PATCH):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    h.update((HERE / "inspect_media.py").read_bytes())
    if bake_materials:
        h.update(b"bake_materials:v1\0")
        h.update((HERE / "media_pins.json").read_bytes())
    if claude_code:
        h.update(CLAUDE_CODE_INSTALL.encode("utf-8"))
    if v2_tools:
        h.update(b"v2_tools:v1\0")
        h.update(PIPER_INSTALL.encode("utf-8"))
        h.update((HERE / "transcribe_cli.py").read_bytes())
    return h.hexdigest()[:10]


def default_template_name(
    prefix: str = "lin4112-agenticvbench-v1",
    *,
    bake_materials: bool = False,
    claude_code: bool = False,
    v2_tools: bool = False,
) -> str:
    tag = f"{prefix}-mat" if bake_materials else prefix
    tag = f"{tag}-cc" if claude_code else tag
    tag = f"{tag}-v2" if v2_tools else tag
    return f"{tag}-{recipe_digest(bake_materials=bake_materials, claude_code=claude_code, v2_tools=v2_tools)}"


def repurpose_template_name(prefix: str, pin: dict, brief_bytes: bytes) -> str:
    h = hashlib.sha256()
    for part in (
        BASE_IMAGE,
        " ".join(APT_PACKAGES + REPURPOSE_EXTRA_APT),
        " ".join(PIP_PACKAGES + REPURPOSE_EXTRA_PIP),
        REPURPOSE_SCENEDETECT_INSTALL,
        CLAUDE_CODE_INSTALL,
        PIPER_INSTALL,
        pin["pinned_url"],
        pin["sha256"],
    ):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    h.update((HERE / "inspect_media.py").read_bytes())
    h.update((HERE / "transcribe_cli.py").read_bytes())
    h.update(brief_bytes)
    slug = pin["task_id"][:32].rstrip("-")
    return f"{prefix}-{slug}-{h.hexdigest()[:8]}"


def _put_cmd(dest: str, data: bytes, mode: str) -> str:
    b64 = base64.b64encode(data).decode("ascii")
    return f"mkdir -p $(dirname {dest}) && echo '{b64}' | base64 -d > {dest} && chmod {mode} {dest}"


def build_e2b_template(*, bake_materials: bool = False, claude_code: bool = False, v2_tools: bool = False):
    from e2b import Template

    apt_line = " ".join(APT_PACKAGES)
    pip_line = " ".join(f'"{p}"' for p in PIP_PACKAGES)
    inspect_bytes = (HERE / "inspect_media.py").read_bytes()
    tpl = (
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
    )
    if claude_code:
        tpl = tpl.run_cmd(CLAUDE_CODE_INSTALL, user="root")
    if v2_tools:
        transcribe_bytes = (HERE / "transcribe_cli.py").read_bytes()
        tpl = (
            tpl.run_cmd(PIPER_INSTALL, user="root")
            .run_cmd(_put_cmd("/usr/local/bin/transcribe", transcribe_bytes, "0755"), user="root")
        )
    if bake_materials:
        pins_gz = gzip.compress((HERE / "media_pins.json").read_bytes(), compresslevel=9)
        tpl = (
            tpl.run_cmd(_put_cmd("/tmp/media_pins.json.gz", pins_gz, "0644"), user="root")
            .run_cmd(_put_cmd("/tmp/bake_materials.py", _BAKE_MATERIALS_SCRIPT.encode("utf-8"), "0755"), user="root")
            .run_cmd(
                "python3 /tmp/bake_materials.py && rm -f /tmp/bake_materials.py /tmp/media_pins.json.gz", user="root"
            )
        )
    return tpl.set_workdir("/workspace")


def build_repurpose_template(pin: dict, brief_bytes: bytes):
    from e2b import Template

    apt_line = " ".join(APT_PACKAGES + REPURPOSE_EXTRA_APT)
    pip_line = " ".join(f'"{p}"' for p in PIP_PACKAGES + REPURPOSE_EXTRA_PIP)
    inspect_bytes = (HERE / "inspect_media.py").read_bytes()
    transcribe_bytes = (HERE / "transcribe_cli.py").read_bytes()
    fetch_source = (
        "mkdir -p /baked && "
        f"curl -fsSL --retry 5 --retry-delay 5 -o /baked/source.mp4 '{pin['pinned_url']}' && "
        f"echo '{pin['sha256']}  /baked/source.mp4' | sha256sum -c - && "
        "ls -lh /baked/source.mp4"
    )
    return (
        Template()
        .from_image(BASE_IMAGE)
        .run_cmd(
            f"apt-get update && apt-get install -y --no-install-recommends {apt_line} && rm -rf /var/lib/apt/lists/*",
            user="root",
        )
        .run_cmd(f"pip install --no-cache-dir {pip_line}", user="root")
        .run_cmd(PYSEPM_PATCH, user="root")
        .run_cmd(REPURPOSE_SCENEDETECT_INSTALL, user="root")
        .run_cmd(_put_cmd("/opt/vbench/inspect_media.py", inspect_bytes, "0755"), user="root")
        .run_cmd(_put_cmd("/usr/local/bin/transcribe", transcribe_bytes, "0755"), user="root")
        .run_cmd(CLAUDE_CODE_INSTALL, user="root")
        .run_cmd(PIPER_INSTALL, user="root")
        .run_cmd(fetch_source, user="root")
        .run_cmd(_put_cmd("/baked/brief.md", brief_bytes, "0644"), user="root")
        .run_cmd(
            "mkdir -p /workspace/materials /workspace/output /workspace/work && chmod -R a+rX /opt/vbench /baked",
            user="root",
        )
        .set_workdir("/workspace")
    )


def _status_str(status) -> str:
    val = status.status
    return str(getattr(val, "value", val))


def _build_and_wait(tpl, name: str, *, cpu: int, memory_mb: int, api_key: str, quiet: bool = False) -> dict:
    from e2b import Template

    if Template.exists(name, api_key=api_key):
        return {"name": name, "status": "already_exists"}
    if not quiet:
        print(f"building AgentENV template {name} ({cpu} vCPU, {memory_mb} MiB)...", flush=True)
    started = time.time()
    info = Template.build_in_background(tpl, name, cpu_count=cpu, memory_mb=memory_mb, api_key=api_key)
    if not quiet:
        print(f"template={info.template_id} build={info.build_id}", flush=True)
    offset, status = 0, None
    while True:
        try:
            status = Template.get_build_status(info, logs_offset=offset, api_key=api_key)
        except Exception as exc:
            if not quiet:
                print(f"poll error (retrying): {type(exc).__name__}: {exc}", flush=True)
            time.sleep(5)
            continue
        if not quiet:
            for entry in status.log_entries:
                print(f"[{entry.timestamp:%H:%M:%S}] {entry.message}".rstrip(), flush=True)
        offset += len(status.log_entries)
        if _status_str(status) in ("ready", "error"):
            break
        if not status.log_entries:
            time.sleep(5)
    return {
        "name": name,
        "template_id": info.template_id,
        "status": _status_str(status),
        "reason": getattr(status, "reason", None),
        "seconds": round(time.time() - started, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="")
    parser.add_argument(
        "--bake-materials",
        action="store_true",
        help="Pre-cache SHA256-verified policy input tars (never golden/tests) in /opt/vbench_materials.",
    )
    parser.add_argument("--claude-code", action="store_true", help="Bake the pinned Claude Code CLI.")
    parser.add_argument("--v2-tools", action="store_true", help="Bake Piper offline TTS and /usr/local/bin/transcribe.")
    parser.add_argument("--repurpose-prefix", default="", help="Build per-task Repurpose templates with this prefix.")
    parser.add_argument("--upstream-repo", type=Path, default=None, help="Clone of PhiloLabs/agentic-vbench for briefs.")
    parser.add_argument("--repurpose-tasks", default="", help="Comma-separated Repurpose task IDs (empty = all 36).")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent template builds for Repurpose.")
    parser.add_argument("--write-map", type=Path, default=None, help="Write task_id -> template_name JSON map.")
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--memory-mb", type=int, default=8192)
    args = parser.parse_args(argv)

    install_macos_system_dns()
    spec = PROVIDER_CREDENTIALS["e2b"]
    (key_var,) = spec["key_env_vars"]
    api_key = resolve_provider_api_key(key_var, spec["file_env_var"], spec["default_path"])

    if args.repurpose_prefix:
        if args.upstream_repo is None:
            raise SystemExit("--upstream-repo is required with --repurpose-prefix")
        pins = json.loads((HERE / "repurpose_pins.json").read_text(encoding="utf-8"))["tasks"]
        if args.repurpose_tasks.strip():
            want = {t.strip() for t in args.repurpose_tasks.split(",") if t.strip()}
            pins = [p for p in pins if p["task_id"] in want]
        tmap: dict[str, str] = {}
        if args.write_map and args.write_map.is_file():
            tmap = json.loads(args.write_map.read_text(encoding="utf-8"))

        def _one(pin: dict) -> tuple[str, dict]:
            brief = (args.upstream_repo / pin["upstream_rel_dir"] / "environment" / "brief.md").read_bytes()
            name = repurpose_template_name(args.repurpose_prefix, pin, brief)
            out = _build_and_wait(
                build_repurpose_template(pin, brief),
                name,
                cpu=args.cpu,
                memory_mb=args.memory_mb,
                api_key=api_key,
                quiet=True,
            )
            print(f"[repurpose] {pin['task_id']} -> {name}: {out['status']} ({out.get('seconds', 0)}s)", flush=True)
            return pin["task_id"], out

        failed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for tid, res in pool.map(_one, pins):
                if res["status"] in ("ready", "already_exists"):
                    tmap[tid] = res["name"]
                else:
                    failed.append((tid, res))
        if args.write_map:
            args.write_map.parent.mkdir(parents=True, exist_ok=True)
            args.write_map.write_text(json.dumps(tmap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"ready": len(pins) - len(failed), "failed": failed}), flush=True)
        return 1 if failed else 0

    if not args.name:
        args.name = default_template_name(
            bake_materials=args.bake_materials, claude_code=args.claude_code, v2_tools=args.v2_tools
        )
    out = _build_and_wait(
        build_e2b_template(bake_materials=args.bake_materials, claude_code=args.claude_code, v2_tools=args.v2_tools),
        args.name,
        cpu=args.cpu,
        memory_mb=args.memory_mb,
        api_key=api_key,
    )
    print(json.dumps(out), flush=True)
    return 0 if out["status"] in ("ready", "already_exists") else 1


if __name__ == "__main__":
    sys.exit(main())
