"""Tests for the browser-page example, which lives outside this tree.

``EXAMPLE_DIR`` is the one place that spans the two: conftest puts the server on sys.path, and the
Chromium tests load the example's own fixture pages from here.
"""

from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parents[5] / "examples" / "experimental" / "browser_page"
