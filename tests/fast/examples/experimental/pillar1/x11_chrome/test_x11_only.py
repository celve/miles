import ast
import subprocess
import sys
from pathlib import Path

import pytest
from examples.experimental.pillar1 import x11_chrome

PACKAGE = Path(x11_chrome.__path__[0])
MODULES = sorted(PACKAGE.rglob("*.py"))


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_no_module_imports_playwright(path):
    imported = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert not {name for name in imported if name.partition(".")[0] == "playwright"}


def test_the_host_side_loads_without_playwright():
    code = (
        "import sys; import examples.experimental.pillar1.x11_chrome.session;"
        "sys.exit(any(m.partition('.')[0] == 'playwright' for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], cwd=PACKAGE.parents[3]).returncode == 0
