import sys

from . import EXAMPLE_DIR, HARBOR_EXAMPLE_DIR

for directory in (str(EXAMPLE_DIR), str(HARBOR_EXAMPLE_DIR)):
    if directory not in sys.path:
        sys.path.insert(0, directory)
