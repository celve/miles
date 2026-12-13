"""Build the MobileGym template: the browser-page template plus MobileGym at a pinned commit, its data and the adapter.

The app is built to ``/opt/mobilegym/dist`` and served by nginx at ``http://localhost/`` inside the
sandbox, with the data archive (CC BY-NC 4.0: research runs only) under ``/cdn/``; bench_env and the RL
cookbook run in the page server's process through ``mobilegym_adapter.py`` and ``mobilegym_synth.py``.

    python mobilegym_template.py            # build if missing; print the alias, mobilegym-<digest>
    python mobilegym_template.py --force    # rebuild even when the alias exists

Takes the endpoint and key variables ``../../template/build_template.py`` documents.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "template"))
import build_template  # noqa: E402

MOBILEGYM_REPO = "Purewhiter/mobilegym"
MOBILEGYM_COMMIT = "5fbd3f34be0e9780ae4b1e9d5089963ddbd05d38"
DATA_URL = f"https://github.com/{MOBILEGYM_REPO}/releases/download/data-v0.1.0/mobilegym-data-v0.1.0.tar.gz"
DATA_SHA256 = "933a8499c71450f135eda70f9107af72b56b42181fc62de76ed1aa4c513a603c"
MOBILEGYM_ROOT = "/opt/mobilegym"
APP_URL = "http://localhost/"
ADAPTER = HERE / "mobilegym_adapter.py"
SYNTH = HERE / "mobilegym_synth.py"
NGINX_SITE = HERE / "nginx.conf"
CPU_COUNT = 2
# the app build and two Chromiums (the page server's and a reference runner's) need more than the base 2 GiB
MEMORY_MB = 4096


def app_commands() -> list[str]:
    """MobileGym's source, its app built to ``dist``, and its data."""
    return [
        f"curl -fsSL https://codeload.github.com/{MOBILEGYM_REPO}/tar.gz/{MOBILEGYM_COMMIT} | tar -xz -C /opt"
        f" && mv /opt/mobilegym-{MOBILEGYM_COMMIT} {MOBILEGYM_ROOT}",
        f"cd {MOBILEGYM_ROOT} && npm ci --no-audit --no-fund && npm run build && rm -rf node_modules",
        f"curl -fsSL -o /tmp/mobilegym-data.tar.gz {DATA_URL}"
        f" && echo '{DATA_SHA256}  /tmp/mobilegym-data.tar.gz' | sha256sum -c -"
        f" && tar -xzf /tmp/mobilegym-data.tar.gz -C {MOBILEGYM_ROOT} && rm /tmp/mobilegym-data.tar.gz",
    ]


def extra_commands() -> list[str]:
    return [
        *app_commands(),
        # bench_env imports requests without listing it
        f"pip install -r {MOBILEGYM_ROOT}/bench_env/requirements.txt requests",
        "rm -f /etc/nginx/sites-enabled/default",
        build_template.file_layer_command(NGINX_SITE, "/etc/nginx/sites-enabled"),
        build_template.file_layer_command(ADAPTER),
        build_template.file_layer_command(SYNTH),
    ]


ENVS = {"BROWSER_PAGE_ADAPTER": ADAPTER.stem, "MOBILEGYM_ROOT": MOBILEGYM_ROOT, "MOBILEGYM_APP_URL": APP_URL}


def alias() -> str:
    """The alias ``ensure`` builds or finds, computed without the service."""
    return build_template.template_alias("mobilegym", extra_commands(), ENVS, cpu_count=CPU_COUNT, memory_mb=MEMORY_MB)


def ensure(force: bool = False, on_logs=None) -> str:
    return build_template.ensure_template(
        "mobilegym",
        extra_commands(),
        ENVS,
        cpu_count=CPU_COUNT,
        memory_mb=MEMORY_MB,
        force=force,
        on_logs=on_logs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rebuild even when the alias exists")
    args = parser.parse_args()
    print(ensure(force=args.force, on_logs=lambda entry: print(f"  | {entry}", flush=True)))


if __name__ == "__main__":
    main()
