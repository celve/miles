"""Make the REEL checkout the reward reads, at the pinned commit, and check its files.

    python -m examples.reel.setup_reel /path/to/REEL
    export REEL_DIR=/path/to/REEL

REEL is under the LTX-2 Community License Agreement, so Miles carries none of it: the reward reads its settings from this
checkout at runtime. An existing checkout is checked, not changed.
"""

import subprocess
import sys
from pathlib import Path

from examples.reel.reel_source import REEL_COMMIT, REEL_URL, load_spec


def main(target: Path) -> None:
    if not target.exists():
        subprocess.run(["git", "clone", "--quiet", REEL_URL, str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "--quiet", REEL_COMMIT], check=True)
    spec = load_spec(str(target))
    print(f"REEL {REEL_COMMIT} at {target}: {len(spec.tool_names)} tools, weights {spec.single_weights}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
