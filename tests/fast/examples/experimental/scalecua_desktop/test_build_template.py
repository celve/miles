"""The template's name follows its inputs, and the inlined Dockerfile carries every COPY's bytes."""

import base64
import gzip
import io
import re
import shutil
import tarfile

import pytest

from examples.experimental.scalecua_desktop import build_template as bt


def test_alias_is_stable_and_follows_every_input(tmp_path, monkeypatch):
    first = bt.template_alias()
    assert first == bt.template_alias() and re.fullmatch(r"scalecua-desktop-[0-9a-f]{10}", first)
    assert bt.template_alias(home_sha256="0" * 64).startswith("scalecua-desktop-home-")
    assert bt.template_alias(chrome_sha256="0" * 64) != first
    assert bt.template_alias(memory_mb=4096) != first

    copy = tmp_path / "template"
    shutil.copytree(bt.TEMPLATE_DIR, copy)
    monkeypatch.setattr(bt, "TEMPLATE_DIR", copy)
    assert bt.template_alias() == first
    (copy / "files/home/user/.config/vlc/vlcrc").write_text("changed\n")
    assert bt.template_alias() != first


def test_inlined_dockerfile_has_no_copy_and_carries_the_files():
    text = bt.inlined_dockerfile()
    assert not re.search(r"^(COPY|ADD)\s", text, flags=re.M)
    payload = re.search(r"^RUN mkdir -p / && echo (\S+) \| base64 -d \| tar -xz", text, flags=re.M).group(1)
    raw = base64.b64decode(payload)
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(raw))) as tar:
        names = set(tar.getnames())
        start = tar.extractfile("opt/scalecua-desktop/start.sh").read()
    assert "home/user/.config/google-chrome/First Run" in names
    assert start == (bt.TEMPLATE_DIR / "files/opt/scalecua-desktop/start.sh").read_bytes()


def test_build_refuses_a_chrome_tar_it_was_not_verified_with(tmp_path):
    other = tmp_path / "chrome.tar"
    other.write_bytes(b"not the VM's chrome")
    with pytest.raises(ValueError, match="not the VM tar"):
        bt.ensure_template(other)
