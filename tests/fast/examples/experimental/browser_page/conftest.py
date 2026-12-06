"""Put the page server, the template builder and the example adapter on sys.path: the sandbox runs the server
as a script, so its modules import each other by bare name and the tests must reach them the same way."""

import sys

from . import EXAMPLE_DIR

for path in (EXAMPLE_DIR / "server", EXAMPLE_DIR / "template", EXAMPLE_DIR / "fixtures"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
