"""The OSWorld-Verified desktop plus the Python packages CUA-Gym and HybridCUA rewards import.

Both pools score an episode by running their own ``reward.py`` inside the guest. The guest's Python
is 3.10.12 and ships `lxml`, `numpy`, `PIL` and `gi` but not `openpyxl`, `python-docx`,
`python-pptx`, `odfpy`, `pymupdf`, `pandas`, `opencv`, `scikit-image` or `gimpformats`, so 26 of 64
sampled CUA-Gym tasks produced no ``REWARD:`` line at all on the stock template (LIN-4047's census).
This builds one derived template with those installed, rather than paying a pip install per episode.

Everything else is :mod:`template`'s: the same pinned image and the same layers, so the desktop the
agent sees is the one the OSWorld-Verified baseline was measured on.

    python -m examples.experimental.cua_eval.osworld.rl_template          # prints the alias
    python -m examples.experimental.cua_eval.osworld.rl_template --print-alias

Endpoint and key: E2B_API_URL, E2B_SANDBOX_URL, and E2B_API_KEY or E2B_API_KEY_FILE.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time

from .template import (
    DEFAULT_CPU_COUNT,
    DEFAULT_MEMORY_MB,
    IMAGE,
    ROOT,
    api_opts,
    layer,
)

# Pinned, and each one resolvable for CPython 3.10. Versions are fixed so the alias's digest means
# the same desktop every time a run quotes it.
REQUIREMENTS = (
    "openpyxl==3.1.5",
    "python-docx==1.1.2",
    "python-pptx==1.0.2",
    "odfpy==1.4.1",
    "pymupdf==1.24.14",
    "pandas==2.2.3",
    "opencv-python-headless==4.10.0.84",
    "scikit-image==0.24.0",
    "gimpformats==2023.1",
    "pyautogui==0.9.54",
    "xlrd==2.0.1",
    "beautifulsoup4==4.12.3",
)


def rl_layer() -> list[str]:
    reqs = " ".join(REQUIREMENTS)
    return [
        # --no-cache-dir keeps the layer small; the guest never installs again.
        f"python3 -m pip install --no-cache-dir {reqs}",
        # Fail the build rather than ship a desktop that cannot score: a missing import here is the
        # defect this template exists to remove, and it is invisible until an episode scores -1.
        "python3 -c \"import importlib; "
        "[importlib.import_module(m) for m in "
        "'openpyxl docx pptx odf fitz pandas cv2 skimage gimpformats'.split()]; "
        "print('reward deps ok')\"",
    ]


def rl_template_alias(
    cpu_count: int = DEFAULT_CPU_COUNT, memory_mb: int = DEFAULT_MEMORY_MB
) -> str:
    digest = hashlib.sha256(
        "\0".join([IMAGE, str(cpu_count), str(memory_mb), *layer(), *rl_layer()]).encode()
    ).hexdigest()[:10]
    return f"osworld-rl-{digest}"


def ensure_rl_template(
    cpu_count: int = DEFAULT_CPU_COUNT, memory_mb: int = DEFAULT_MEMORY_MB
) -> str:
    from e2b import Template

    alias = rl_template_alias(cpu_count, memory_mb)
    if Template.alias_exists(alias, **api_opts()):
        return alias
    t = Template().from_image(IMAGE)
    for cmd in [*layer(), *rl_layer()]:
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-count", type=int, default=DEFAULT_CPU_COUNT)
    ap.add_argument("--memory-mb", type=int, default=DEFAULT_MEMORY_MB)
    ap.add_argument("--print-alias", action="store_true")
    args = ap.parse_args(argv)
    if args.print_alias:
        print(rl_template_alias(args.cpu_count, args.memory_mb))
        return 0
    print(ensure_rl_template(args.cpu_count, args.memory_mb))
    return 0


if __name__ == "__main__":
    sys.exit(main())
