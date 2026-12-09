"""The template's name follows its inputs, and the inlined Dockerfile carries every COPY's bytes."""

import base64
import io
import re
import shutil
import tarfile

import pytest

from examples.experimental.scalecua_desktop import build_template as bt


def test_alias_is_stable_and_follows_every_input(tmp_path, monkeypatch):
    first = bt.template_alias()
    assert first == bt.template_alias() and re.fullmatch(r"scalecua-desktop-home-[0-9a-f]{10}", first)
    assert re.fullmatch(r"scalecua-desktop-[0-9a-f]{10}", bt.template_alias(home_sha256=None))
    assert bt.template_alias(chrome_sha256="0" * 64) != first
    assert bt.template_alias(home_sha256="0" * 64) != first
    assert bt.template_alias(memory_mb=4096) != first

    copy = tmp_path / "template"
    shutil.copytree(bt.TEMPLATE_DIR, copy)
    monkeypatch.setattr(bt, "TEMPLATE_DIR", copy)
    assert bt.template_alias() == first
    (copy / "files/home/user/.config/vlc/vlcrc").write_text("changed\n")
    assert bt.template_alias() != first


def test_inlined_files_do_not_take_the_checkouts_umask(tmp_path, monkeypatch):
    first = bt.template_alias()
    copy = tmp_path / "template"
    shutil.copytree(bt.TEMPLATE_DIR, copy)
    monkeypatch.setattr(bt, "TEMPLATE_DIR", copy)
    (copy / "files/etc").chmod(0o700)  # a clone under umask 077 made /etc unreadable to `user` in the image
    (copy / "files/etc/asound.conf").chmod(0o600)
    assert bt.template_alias() == first
    with tarfile.open(fileobj=io.BytesIO(_files_layer(bt.inlined_dockerfile()))) as tar:
        modes = {member.name: member.mode for member in tar.getmembers()}
    assert modes["etc"] == 0o755 and modes["etc/asound.conf"] == 0o644
    assert modes["opt/scalecua-desktop/start.sh"] == 0o755


def _files_layer(text: str) -> bytes:
    payload = re.search(r"^RUN mkdir -p / && echo (\S+) \| base64 -d \| tar -x ", text, flags=re.M).group(1)
    return base64.b64decode(payload)


def test_files_template_starts_nothing():
    Template = pytest.importorskip("e2b").Template  # an optional extra, absent in the hosted CPU job
    built = Template.to_json(Template().from_dockerfile(bt.inlined_dockerfile()))
    assert "start.sh" not in built and "startCmd" not in built


def test_inlined_dockerfile_has_no_copy_and_carries_the_files():
    text = bt.inlined_dockerfile()
    assert not re.search(r"^(COPY|ADD|CMD)\s", text, flags=re.M)
    with tarfile.open(fileobj=io.BytesIO(_files_layer(text))) as tar:
        names = set(tar.getnames())
        start = tar.extractfile("opt/scalecua-desktop/start.sh").read()
    assert "home/user/.config/google-chrome/First Run" in names
    assert start == (bt.TEMPLATE_DIR / "files/opt/scalecua-desktop/start.sh").read_bytes()


def test_build_refuses_vm_files_it_was_not_verified_with(tmp_path):
    (tmp_path / "chrome130.tar").write_bytes(b"not the VM's chrome")
    with pytest.raises(ValueError, match="chrome130.tar has SHA-256"):
        bt.ensure_template(tmp_path)
