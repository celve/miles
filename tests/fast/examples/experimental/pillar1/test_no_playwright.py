import ast
import subprocess
import sys
from pathlib import Path

import pytest
from examples.experimental import pillar1

PACKAGE = Path(pillar1.__path__[0])
MODULES = sorted(PACKAGE.rglob("*.py"))


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(PACKAGE)))
def test_no_pillar1_module_imports_playwright(path):
    imported = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert not {name for name in imported if name.partition(".")[0] == "playwright"}


def test_the_agent_path_loads_without_playwright():
    code = (
        "import sys; import examples.experimental.pillar1.agent, examples.experimental.pillar1.run_pillar1_qwen3_8_27b;"
        "sys.exit(any(m.partition('.')[0] == 'playwright' for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], cwd=PACKAGE.parents[2]).returncode == 0
