"""The template build script's alias and source layers, which need no SDK or service."""

import base64
import io
import subprocess
import tarfile

import build_template


def test_alias_is_deterministic_and_tracks_every_input():
    base = build_template.template_alias()
    assert base == build_template.template_alias() and base.startswith("browser-page-")
    variants = [
        build_template.template_alias("My_Recipe"),
        build_template.template_alias(extra_commands=["echo app"]),
        build_template.template_alias(envs={"BROWSER_PAGE_ADAPTER": "adapter"}),
        build_template.template_alias(memory_mb=4096),
    ]
    assert variants[0].startswith("my-recipe-")
    assert len({base, *variants}) == 5


def test_server_layer_carries_the_server_source():
    payload = build_template.server_layer_command().split()[1]
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload)), mode="r:gz") as tar:
        names = sorted(tar.getnames())
        assert tar.extractfile("page_server.py").read() == (build_template.SERVER_DIR / "page_server.py").read_bytes()
    assert names == ["actions.py", "page_server.py", "protocol.py"]


def test_file_layer_writes_the_file(tmp_path):
    source = tmp_path / "adapter.py"
    source.write_text("async def reward(page, task):\n    return {'reward': 1.0}\n")
    subprocess.run(build_template.file_layer_command(source, str(tmp_path / "out")), shell=True, check=True)
    assert (tmp_path / "out" / "adapter.py").read_text() == source.read_text()
