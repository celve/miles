"""Where REEL's released code is, and where a run keeps its episodes' trajectories.

REEL's code is a checkout at ``REEL_COMMIT``, outside this repository, named by ``REEL_DIR``: REEL is under the LTX-2
Community License, so this example imports it at run time and copies none of it. The launcher's ``prepare`` clones it."""

import os
from pathlib import Path

REEL_REPO = "https://github.com/xuhang07/REEL.git"
REEL_COMMIT = "e9778ec114af1f2a0d565bf7d944be3c9b89ffee"
ROOT_ENV_VAR = "REEL_DIR"
RECORD_DIR_ENV_VAR = "REEL_RECORD_DIR"
# "1" puts the window payload before each shot's clip in the judge prompt (``reward._judge_window``).
PAYLOAD_FIRST_ENV_VAR = "REEL_JUDGE_PAYLOAD_FIRST"
# The window rows ``prepare_data`` writes: REEL's preprocessor default, ``--window-size 4``.
WINDOW_SIZE = 4


def reel_root() -> Path | None:
    """The checkout ``REEL_DIR`` names, or ``None`` when it names none."""
    value = os.environ.get(ROOT_ENV_VAR)
    if not value or not (Path(value) / "tools" / "storymem_policy").is_dir():
        return None
    return Path(value).resolve()
