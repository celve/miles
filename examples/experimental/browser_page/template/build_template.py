"""Build the browser-page sandbox template on an E2B-compatible service (AgentENV).

The template is ``Dockerfile`` plus one layer that unpacks ``../server`` into the image, and a start
command whose running page server and Chromium the snapshot keeps, so a sandbox created from it
answers ``/health`` without a cold browser launch. Its alias carries a digest of every input, so an
edit to the Dockerfile, the server or a derived template's layers builds a new template instead of
serving a stale one.

    python build_template.py                 # build if missing; print the alias
    python build_template.py --force         # rebuild even when the alias exists

Endpoint and key: E2B_API_URL and E2B_SANDBOX_URL (read by the SDK), and E2B_API_KEY or
E2B_API_KEY_FILE (default ~/.config/e2b/api_key). A recipe derives its own template through
``browser_page_template(extra_commands, envs)`` and ``ensure_template``; see the README.
"""

import argparse
import base64
import gzip
import hashlib
import io
import re
import shlex
import sys
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from miles.rollout.agentic.credentials import resolve_provider_api_key

TEMPLATE_DIR = Path(__file__).resolve().parent
SERVER_DIR = TEMPLATE_DIR.parent / "server"
DOCKERFILE = TEMPLATE_DIR / "Dockerfile"

SANDBOX_SERVER_DIR = "/opt/browser_page/server"
SANDBOX_ADAPTER_DIR = "/opt/browser_page/adapters"
PORT = 8000
START_CMD = f"nginx && exec python3 {SANDBOX_SERVER_DIR}/page_server.py --port {PORT}"
READY_CMD = f"curl -sf http://127.0.0.1:{PORT}/health"
DEFAULT_CPU_COUNT = 2
DEFAULT_MEMORY_MB = 2048


def _tar_b64(files: Sequence[Path]) -> str:
    # byte-for-byte deterministic, since it lands in a build command the alias digest covers
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        for path in files:
            info = tarfile.TarInfo(path.name)
            data = path.read_bytes()
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def server_layer_command() -> str:
    """The shell command that writes ``../server/*.py`` into the image (builds cannot COPY)."""
    payload = _tar_b64(sorted(SERVER_DIR.glob("*.py")))
    return f"echo {payload} | base64 -d | tar -xz -C {SANDBOX_SERVER_DIR}"


def file_layer_command(path: Path, dest_dir: str = SANDBOX_ADAPTER_DIR) -> str:
    """A shell command that writes one local file into *dest_dir*, e.g. a recipe's adapter module."""
    payload = base64.b64encode(Path(path).read_bytes()).decode()
    return f"mkdir -p {dest_dir} && echo {payload} | base64 -d > {shlex.quote(f'{dest_dir}/{Path(path).name}')}"


def _dockerfile_without_comments() -> str:
    # some e2b releases print a line to stdout for every comment they parse
    return "\n".join(line for line in DOCKERFILE.read_text().splitlines() if not line.lstrip().startswith("#"))


def browser_page_template(extra_commands: Sequence[str] = (), envs: Mapping[str, str] | None = None):
    """The template definition: the base image, the server, then a derived recipe's layers and envs.

    A recipe passes the commands that install its app and adapter, and
    ``{"BROWSER_PAGE_ADAPTER": "<module>"}`` to have the server load that adapter.
    """
    from e2b import Template  # optional dependency: importing this module must not need the SDK

    template = Template().from_dockerfile(_dockerfile_without_comments()).run_cmd(server_layer_command())
    for command in extra_commands:
        template = template.run_cmd(command)
    if envs:
        template = template.set_envs(dict(envs))
    return template.set_start_cmd(START_CMD, READY_CMD)


def template_alias(
    name: str = "browser-page",
    extra_commands: Sequence[str] = (),
    envs: Mapping[str, str] | None = None,
    *,
    cpu_count: int = DEFAULT_CPU_COUNT,
    memory_mb: int = DEFAULT_MEMORY_MB,
) -> str:
    """``<name>-<digest>``, the digest covering every input the built template depends on."""
    inputs = [
        DOCKERFILE.read_text(),
        server_layer_command(),
        *extra_commands,
        repr(sorted((envs or {}).items())),
        START_CMD,
        READY_CMD,
        f"cpu={cpu_count} memory_mb={memory_mb}",
    ]
    digest = hashlib.sha256("\n".join(inputs).encode()).hexdigest()[:10]
    return f"{re.sub(r'[^a-z0-9-]', '-', name.lower())}-{digest}"


def api_opts() -> dict:
    return {"api_key": resolve_provider_api_key("E2B_API_KEY", "E2B_API_KEY_FILE", "~/.config/e2b/api_key")}


def ensure_template(
    name: str = "browser-page",
    extra_commands: Sequence[str] = (),
    envs: Mapping[str, str] | None = None,
    *,
    cpu_count: int = DEFAULT_CPU_COUNT,
    memory_mb: int = DEFAULT_MEMORY_MB,
    force: bool = False,
    on_logs: Callable | None = None,
) -> str:
    """Build the template unless its alias already exists; return the alias."""
    from e2b import Template

    alias = template_alias(name, extra_commands, envs, cpu_count=cpu_count, memory_mb=memory_mb)
    if not force and Template.alias_exists(alias, **api_opts()):
        return alias
    Template.build(
        browser_page_template(extra_commands, envs),
        alias,
        cpu_count=cpu_count,
        memory_mb=memory_mb,
        skip_cache=force,
        on_build_logs=on_logs,
        **api_opts(),
    )
    return alias


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rebuild even when the alias exists")
    parser.add_argument("--cpu-count", type=int, default=DEFAULT_CPU_COUNT)
    parser.add_argument("--memory-mb", type=int, default=DEFAULT_MEMORY_MB)
    args = parser.parse_args()
    alias = ensure_template(
        cpu_count=args.cpu_count,
        memory_mb=args.memory_mb,
        force=args.force,
        on_logs=lambda entry: print(f"  | {entry}", flush=True),
    )
    print(alias)


if __name__ == "__main__":
    sys.exit(main())
