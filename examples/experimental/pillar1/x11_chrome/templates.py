"""AgentENV templates that hold a running X11 desktop with Google Chrome on the task's start page.

One template per WebHarbor site: the site's own image plus the X11 Chrome layer, so the site, its DB, Chrome and the
verifier share one machine. One template for MobileGym: its app on a plain Debian image plus the same layer. Each name
ends in a digest of everything that goes into it, so an unchanged tree reuses the templates already built.

    python -m examples.experimental.pillar1.x11_chrome.templates mobilegym
    python -m examples.experimental.pillar1.x11_chrome.templates webharbor <prepared WebHarbor task dir>...

Task dirs of one site share its template. Endpoint and key as ``browser_page/template/build_template.py`` documents.
"""

import argparse
import hashlib
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import tomllib
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_template
from examples.experimental.browser_page.template.build_template import SERVER_DIR, api_opts, file_layer_command

GUEST_DIR = "/opt/x11-chrome"
GUEST = Path(__file__).resolve().parent / "guest"
PORT = 8000
CPU_COUNT = 2
MEMORY_MB = 4096
# Google's pool drops a version some time after its successor; the build then fails here and this pin has to move.
CHROME_VERSION = "159.0.8154.58-1"
CHROME_DEB = (
    "https://dl.google.com/linux/chrome/deb/pool/main/g/google-chrome-stable/"
    f"google-chrome-stable_{CHROME_VERSION}_amd64.deb"
)
# Google's mirror serves Docker Hub's images without its anonymous pull limit.
REGISTRY = "mirror.gcr.io"
PACKAGES = (
    "ca-certificates curl procps openbox xvfb x11-utils x11-xserver-utils xdotool wmctrl xclip scrot imagemagick"
    " fonts-liberation fonts-noto-core fonts-noto-cjk fonts-noto-color-emoji"
)
# The release browser_page/template/Dockerfile builds the same app with.
NODE_URL = "https://nodejs.org/dist/v22.23.4/node-v22.23.4-linux-x64.tar.xz"
READY_CMD = f"/usr/bin/curl -sf http://127.0.0.1:{PORT}/health"


@dataclass(frozen=True)
class Display:
    """The X11 screen, in the pixels the agent sees and clicks. Both sides are multiples of 32, Qwen-VL's image patch."""

    width: int
    height: int


# Chrome's toolbar takes 86 px, which leaves the page about the 1280x1000 of WebHarbor's own screenshot harness.
WEBHARBOR_DISPLAY = Display(1280, 1088)
# MobileGym's 360x800 phone at MOBILEGYM_SCALE device pixels per CSS pixel.
MOBILEGYM_DISPLAY = Display(576, 1280)
MOBILEGYM_SCALE = 1.6


@dataclass(frozen=True)
class X11Template:
    name: str
    dockerfile: str
    start_cmd: str
    display: Display
    start_url: str

    @property
    def alias(self) -> str:
        inputs = [self.dockerfile, self.start_cmd, READY_CMD, f"cpu={CPU_COUNT} memory_mb={MEMORY_MB}"]
        digest = hashlib.sha256("\n".join(inputs).encode()).hexdigest()[:10]
        return f"{self.name}-{digest}"


def _template(
    name: str,
    *,
    family: str,
    image: str,
    commands: list[str],
    files: list[Path],
    display: Display,
    url: str,
    flags: str,
) -> X11Template:
    guest = [*sorted(p for p in GUEST.iterdir() if p.is_file()), SERVER_DIR / "protocol.py", *files]
    layer = [
        f"apt-get update && apt-get install -y --no-install-recommends {PACKAGES}"
        f" && /usr/bin/curl -fsSL -o /tmp/chrome.deb {CHROME_DEB}"
        " && apt-get install -y --no-install-recommends /tmp/chrome.deb && rm -rf /tmp/chrome.deb /var/lib/apt/lists/*",
        "id -u ubuntu >/dev/null 2>&1 || useradd -m -s /bin/bash ubuntu",
        # beside the image's own Python packages, which the site runs on
        f"python3 -m pip install --no-cache-dir --target {GUEST_DIR}/lib aiohttp==3.14.5",
        " && ".join(file_layer_command(path, GUEST_DIR) for path in guest),
        f"mkdir -p /etc/opt/chrome/policies/managed && chmod 755 {GUEST_DIR}/start.sh"
        f" && cp {GUEST_DIR}/chrome_policy.json /etc/opt/chrome/policies/managed/",
    ]
    lines = [f"FROM {image}", "USER root", "ENV DEBIAN_FRONTEND=noninteractive"]
    lines += [f"RUN {command}" for command in [*commands, *layer]]
    env = f'X11_SCREEN={display.width}x{display.height} X11_URL={url} X11_CHROME_FLAGS="{flags}"'
    return X11Template(name, "\n".join(lines) + "\n", f"{env} {GUEST_DIR}/start.sh {family}", display, url)


def webharbor_template(task_dir: Path) -> X11Template:
    """The template of a WebHarbor task's site, from the task's ``task.toml``."""
    environment = tomllib.loads((Path(task_dir) / "task.toml").read_text())["environment"]
    site, url = environment["env"]["WH_SITE"], environment["env"]["WH_START_URL"]
    return _template(
        f"webharbor-x11-{site.replace('_', '-')}",
        family="webharbor",
        image=f"{REGISTRY}/{environment['docker_image']}",
        # the entrypoint would start this headless Chromium on the same DevTools port
        commands=["rm -rf /opt/pw-browsers"],
        files=[],
        display=WEBHARBOR_DISPLAY,
        url=url,
        flags=f"--start-maximized {url}",
    )


def mobilegym_x11_template() -> X11Template:
    recipe, root = mobilegym_template, mobilegym_template.MOBILEGYM_ROOT
    commands = [
        "apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils libatomic1 nginx"
        f" && /usr/bin/curl -fsSL {NODE_URL} | tar -xJ -C /usr/local --strip-components=1",
        *recipe.app_commands(),
        # bench_env runs its reset and judge on guest/cdp.py's page, so its browser driver stays out of the image
        f"grep -v '^playwright' {root}/bench_env/requirements.txt > /tmp/requirements.txt"
        " && pip install --no-cache-dir -r /tmp/requirements.txt requests",
        f"rm -f /etc/nginx/sites-enabled/default && {file_layer_command(recipe.NGINX_SITE, '/etc/nginx/sites-enabled')}",
    ]
    width = round(MOBILEGYM_DISPLAY.width / MOBILEGYM_SCALE)
    assert (width, round(MOBILEGYM_DISPLAY.height / MOBILEGYM_SCALE)) == (360, 800)
    return _template(
        "mobilegym-x11",
        family="mobilegym",
        image=f"{REGISTRY}/library/python:3.12-slim-bookworm",
        commands=commands,
        files=[recipe.ADAPTER, recipe.SYNTH],
        display=MOBILEGYM_DISPLAY,
        url=recipe.APP_URL,
        # an --app window has no toolbar and may be as narrow as a phone; a normal one stops at 500 CSS pixels
        flags=f"--app={recipe.APP_URL} --kiosk --force-device-scale-factor={MOBILEGYM_SCALE}",
    )


def ensure(template: X11Template, *, on_logs: Callable | None = None) -> str:
    """Build the template unless its alias exists; return the alias."""
    from e2b import Template

    if not Template.alias_exists(template.alias, **api_opts()):
        definition = Template().from_dockerfile(template.dockerfile).set_start_cmd(template.start_cmd, READY_CMD)
        Template.build(
            definition,
            template.alias,
            cpu_count=CPU_COUNT,
            memory_mb=MEMORY_MB,
            on_build_logs=on_logs,
            **api_opts(),
        )
    return template.alias


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="family", required=True)
    commands.add_parser("mobilegym")
    webharbor = commands.add_parser("webharbor")
    webharbor.add_argument("task_dirs", type=Path, nargs="+")
    webharbor.add_argument("--concurrency", type=int, default=8, help="builds at once; AgentENV refuses about 15")
    args = parser.parse_args()
    if args.family == "mobilegym":
        templates, concurrency = [mobilegym_x11_template()], 1
    else:
        templates = list({t.alias: t for t in map(webharbor_template, args.task_dirs)}.values())
        concurrency = args.concurrency

    def build(template: X11Template) -> bool:
        started = time.monotonic()
        try:
            ensure(template)
        except Exception as e:
            print(f"FAILED {template.alias}: {type(e).__name__}: {e}", flush=True)
            return False
        print(f"{template.alias} {time.monotonic() - started:.0f} s", flush=True)
        return True

    with ThreadPoolExecutor(concurrency) as pool:
        return 0 if all(list(pool.map(build, templates))) else 1


if __name__ == "__main__":
    sys.exit(main())
