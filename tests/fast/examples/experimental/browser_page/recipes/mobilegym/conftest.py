"""Put the MobileGym recipe on sys.path: the sandbox imports its adapter by bare module name."""

import sys

from .. import EXAMPLE_DIR

RECIPE_DIR = EXAMPLE_DIR / "recipes" / "mobilegym"
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))
