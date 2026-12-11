import dataclasses

import pytest
from examples.experimental.pillar1.x11_chrome import templates


def _task_dir(root, name, site):
    task_dir = root / name
    task_dir.mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        f'[environment]\ndocker_image = "wildawm/webharbor:{site}-v1"\n\n'
        f'[environment.env]\nWH_SITE = "{site}"\nWH_START_URL = "http://localhost:40056/"\n'
    )
    return task_dir


def test_tasks_of_one_site_share_a_template(tmp_path):
    first, second, other = (
        templates.webharbor_template(_task_dir(tmp_path, *task))
        for task in (("my_shop--0", "my_shop"), ("my_shop--1", "my_shop"), ("news--0", "news"))
    )
    assert first == second and first.alias.startswith("webharbor-x11-my-shop-")
    assert other.alias != first.alias
    assert "FROM mirror.gcr.io/wildawm/webharbor:my_shop-v1\n" in first.dockerfile
    assert first.start_cmd.startswith("X11_SCREEN=1280x1088 X11_URL=http://localhost:40056/ ")


def test_an_alias_names_everything_the_template_is_built_from(tmp_path, monkeypatch):
    template = templates.webharbor_template(_task_dir(tmp_path, "shop--0", "shop"))
    alias = template.alias
    assert dataclasses.replace(template, dockerfile=template.dockerfile + "RUN true\n").alias != alias
    assert dataclasses.replace(template, start_cmd=template.start_cmd + " ").alias != alias
    monkeypatch.setattr(templates, "MEMORY_MB", 8192)
    assert template.alias != alias


def test_mobilegym_installs_its_app_but_no_browser_driver():
    template = templates.mobilegym_x11_template()
    assert "grep -v '^playwright'" in template.dockerfile and "playwright install" not in template.dockerfile
    assert "--app=http://localhost/ --kiosk --force-device-scale-factor=1.6" in template.start_cmd


@pytest.mark.parametrize("display", [templates.WEBHARBOR_DISPLAY, templates.MOBILEGYM_DISPLAY])
def test_displays_fit_the_vision_patch_grid(display):
    assert display.width % 32 == 0 and display.height % 32 == 0
