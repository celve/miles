import gzip
import json
import shutil

import pytest
import tomllib
from examples.experimental.cua_synth import runtime_catalog as rc
from examples.experimental.pillar1 import records as pr

REVISION = "whrev"
SPLITS = {"chrome": "train", "writer": "train", "calc": "held_out", "webharbor.shop": "train", "alipay": "train"}
EVALUATOR = {"func": "check_font_size", "result": {"type": "chrome_font_size"}, "expected": {"type": "rule"}}
CHROME_SETUP = [{"type": "launch", "parameters": {"command": ["google-chrome", "--remote-debugging-port=1337"]}}]
WEBHARBOR_TEST_SH = (
    "#!/bin/bash\nset -uo pipefail\nRUN_DIR=/tmp/run\n"
    'cp "$RUN_DIR/after.db" /logs/verifier/after.db 2>/dev/null || true\n'
)


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _scalecua(root):
    _write_json(
        root / "osworld/rl_tasks/chrome/t1.json",
        {"instruction": "Set Chrome's font size to Very Large.", "config": CHROME_SETUP, "evaluator": EVALUATOR},
    )
    (item,) = rc.scalecua(root, SPLITS)
    return item.record


def _hybridcua(root):
    bundle = root / "b1"
    config = [{"type": "execute", "parameters": {"command": "python3 /home/user/setup.py"}}]
    _write_json(
        bundle / "config.json", {"instruction": "Bold the title", "app_type": "libreoffice_writer", "config": config}
    )
    (bundle / "setup.py").write_text("print('setup')")
    (bundle / "reward.py").write_text("print('REWARD: 1.0')")
    (item,) = rc.hybridcua(root, SPLITS)
    return item.record


def _webharbor_upstream(tasks, name="shop--0", *, solution=True):
    d = tasks / name
    (d / "tests").mkdir(parents=True)
    (d / "task.toml").write_text(
        '[metadata]\nbenchmark = "webharbor"\nwebsite = "shop"\n\n'
        '[environment]\ndocker_image = "wildawm/webharbor:shop-v1"\n\n'
        '[environment.env]\nWH_SITE = "shop"\nWH_VERIFY_MODULE = "verify_0"\nWH_TASK_QUES = "Find the <kettle>"\n'
    )
    (d / "instruction.md").write_text("Find the kettle.\n")
    (d / "tests/verify_0.py").write_text("print(1)\n")
    (d / "tests/test.sh").write_text(WEBHARBOR_TEST_SH)
    if solution:
        (d / "solution").mkdir()
        (d / "solution/solve.sh").write_text("#!/bin/bash\necho answer\n")
    (item,) = rc.webharbor(tasks, SPLITS, revision=REVISION)
    return item.record


def _mobilegym():
    items = [i for i in rc.mobilegym(SPLITS | {f: "train" for f in _suites()}) if isinstance(i, rc.Converted)]
    return next(i.record for i in items if i.record.id == "mobilegym:alipay.CheckBalance")


def _suites():
    return {json.loads(line)["suite"] for line in (rc.MOBILEGYM_TASKS / "train.jsonl").read_text().splitlines()}


def _jsonl(path, records, *, gz=False):
    text = "".join(r.model_dump_json() + "\n" for r in records)
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return path


def _record(**update):
    base = rc.RuntimeTaskRecord(
        id="scalecua:x",
        template="scalecua-desktop-home-d6345b87a8",
        instruction="Do it",
        reset={"config": []},
        verify={"lang": "osworld-evaluator", "source": "{}"},
        split="train",
        family="chrome",
    )
    return base.model_copy(update=update)


def test_scalecua_task_resets_on_display_0_with_the_x1_link_and_1920x1080(tmp_path):
    task = pr.materialize(_scalecua(tmp_path))

    assert isinstance(task, pr.DesktopTask) and task.source == "scalecua" and task.trusted
    assert (task.display, task.screen) == (":0", (1920, 1080))
    reset = task.guest_files["reset.sh"].decode()
    assert "ln -sfn X0 /tmp/.X11-unix/X1" in reset and "DISPLAY=:0" in reset and " server " in reset
    assert json.loads(task.guest_files["reset.json"]) == {"config": CHROME_SETUP}
    assert task.reset_command == "sh /tmp/cua_synth/reset.sh"
    assert task.agent_env == {
        "HARBOR_CUA_DESKTOP": "existing",
        "HARBOR_AGENT_KWARGS": json.dumps({"desktop_width": 1920, "desktop_height": 1080}),
    }
    files = task.harbor_files()
    assert files["environment/cua_synth/reset.sh"] == task.guest_files["reset.sh"]
    assert json.loads(files["tests/evaluator.json"]) == {"trusted": True, "evaluator": EVALUATOR}
    assert files["instruction.md"].decode() == "Set Chrome's font size to Very Large."
    assert not any(rel.startswith("solution/") for rel in files)


def test_hybridcua_task_uploads_its_bundle_and_scores_with_its_reward_script(tmp_path):
    task = pr.materialize(_hybridcua(tmp_path))

    assert task.source == "hybridcua" and task.record.template == "cuagym-desktop"
    assert task.guest_files["bundle/setup.py"] == b"print('setup')"
    assert " direct " in task.guest_files["reset.sh"].decode()
    files = task.harbor_files()
    assert files["tests/reward.py"] == b"print('REWARD: 1.0')"
    assert "guard" not in files["tests/test.sh"].decode()
    assert not any(rel.startswith("solution/") for rel in files)


def test_webharbor_task_is_the_prepared_upstream_dir_without_its_solution(tmp_path):
    record = _webharbor_upstream(tmp_path / "tasks")
    where = pr.WebHarborTasks(tmp_path / "tasks", REVISION, tmp_path / "out")

    task = pr.materialize(record, webharbor=where)

    assert task.task_dir == tmp_path / "out/shop--0" and not (task.task_dir / "solution").exists()
    assert (tmp_path / "tasks/shop--0/solution/solve.sh").exists()
    toml = tomllib.loads((task.task_dir / "task.toml").read_text())
    assert toml["verifier"]["env"] == {"WH_TASK_QUES": "Find the <kettle>"}
    assert "WH_TASK_QUES" not in toml["environment"]["env"]
    assert "after.db" not in (task.task_dir / "tests/test.sh").read_text()
    assert (task.image, task.verify_module) == ("wildawm/webharbor:shop-v1", "verify_0")
    assert task.env_kwargs == rc.HARBOR_ENV_KWARGS["webharbor"]


def test_webharbor_drops_an_upstream_solution_given_as_a_symlink(tmp_path):
    record = _webharbor_upstream(tmp_path / "tasks", solution=False)
    (tmp_path / "answers").mkdir()
    (tmp_path / "answers/solve.sh").write_text("#!/bin/bash\necho answer\n")
    (tmp_path / "tasks/shop--0/solution").symlink_to(tmp_path / "answers")

    task = pr.materialize(record, webharbor=pr.WebHarborTasks(tmp_path / "tasks", REVISION, tmp_path / "out"))

    assert not (task.task_dir / "solution").exists() and not (task.task_dir / "solution").is_symlink()


def test_webharbor_refuses_another_revision_or_a_task_dir_that_differs_from_the_record(tmp_path):
    record = _webharbor_upstream(tmp_path / "tasks", solution=False)
    with pytest.raises(pr.RecordError, match="not @other"):
        pr.materialize(record, webharbor=pr.WebHarborTasks(tmp_path / "tasks", "other", tmp_path / "out"))
    with pytest.raises(pr.RecordError, match="needs its task checkout"):
        pr.materialize(record)

    stale = record.model_copy(update={"verify": {**record.verify, "source": "print(0)\n"}})
    with pytest.raises(pr.RecordError, match="verify module"):
        pr.materialize(stale, webharbor=pr.WebHarborTasks(tmp_path / "tasks", REVISION, tmp_path / "out"))


def test_webharbor_never_reuses_an_existing_task_dir(tmp_path):
    record = _webharbor_upstream(tmp_path / "tasks", solution=False)
    where = pr.WebHarborTasks(tmp_path / "tasks", REVISION, tmp_path / "out")
    shutil.copytree(tmp_path / "tasks/shop--0", tmp_path / "out/shop--0")
    with pytest.raises(pr.RecordError, match="exists; materialize WebHarbor records into a fresh out_dir"):
        pr.materialize(record, webharbor=where)

    shutil.rmtree(tmp_path / "out/shop--0")
    task = pr.materialize(record, webharbor=where)
    (task.task_dir / "solution").symlink_to(tmp_path / "tasks")
    with pytest.raises(pr.RecordError, match="exists"):
        pr.materialize(record, webharbor=where)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["shop--0"]


def test_mobilegym_task_is_the_recipe_row_at_the_record_seed():
    record = _mobilegym()

    task = pr.materialize(record)

    row = json.loads(
        next(
            line
            for line in (rc.MOBILEGYM_TASKS / "train.jsonl").read_text().splitlines()
            if '"alipay.CheckBalance"' in line
        )
    )
    assert record.reset == {"task_id": "alipay.CheckBalance", "task_seed": row["task_seed"]}
    assert task.task == row
    redrawn = record.model_copy(update={"reset": {**record.reset, "task_seed": 7}})
    assert pr.materialize(redrawn).task == {**row, "task_seed": 7}


@pytest.mark.parametrize(
    "reset,match",
    [
        ({"task_id": "alipay.CheckBalance"}, "is {task_id, task_seed}"),
        ({"task_id": "nope.Task", "task_seed": 1}, "judge names another task"),
    ],
)
def test_mobilegym_refuses_a_reset_it_cannot_send(reset, match):
    with pytest.raises(pr.RecordError, match=match):
        pr.materialize(_mobilegym().model_copy(update={"reset": reset}))


def test_load_filters_by_split_source_and_family_and_leaves_out_pilot_and_scienceboard(tmp_path):
    held = _record(id="hybridcua:h", template="cuagym-desktop", family="calc", split="held_out")
    held = held.model_copy(update={"verify": {"lang": "python-reward", "source": "x"}})
    train = _record(id="scalecua:t")
    pilot = _record(id="cua_synth:p")
    science = _record(
        id="scienceboard:s", template=rc.SCIENCEBOARD_TEMPLATE, verify={"lang": "scienceboard-evaluator"}
    )
    paths = [_jsonl(tmp_path / "a.jsonl", [held, train]), _jsonl(tmp_path / "b.jsonl.gz", [pilot, science], gz=True)]

    assert [r.id for r in pr.load_records(paths)] == ["hybridcua:h", "scalecua:t"]
    assert [r.id for r in pr.load_records(paths, splits=["train"])] == ["scalecua:t"]
    assert [r.id for r in pr.load_records(paths, families=["calc"])] == ["hybridcua:h"]
    assert [r.id for r in pr.load_records(paths, sources=["scalecua"])] == ["scalecua:t"]
    for excluded in ("cua_synth", "scienceboard"):
        with pytest.raises(pr.RecordError, match=f"not \\['{excluded}'\\]"):
            pr.load_records(paths, sources=["scalecua", excluded])


def test_a_pilot_or_mismatched_row_does_not_materialize_even_when_parsed_directly():
    pilot = _record(id="cua_synth:desktop-hybridcua-writer-1", template="cuagym-desktop", family="writer")
    pilot = pilot.model_copy(update={"verify": {"lang": "python-reward", "source": "print('REWARD: 1')"}})
    with pytest.raises(pr.RecordError, match="is a v1 pilot row, which Pillar 1 does not run"):
        pr.materialize(pilot)
    with pytest.raises(pr.RecordError, match="a scalecua record does not run on template 'cuagym-desktop'"):
        pr.materialize(_record(template="cuagym-desktop"))
    with pytest.raises(pr.RecordError, match="a mobilegym record does not run"):
        pr.kind_of(_record(id="mobilegym:x"))


def test_load_refuses_a_duplicate_an_invalid_line_and_a_kind_mismatch(tmp_path):
    with pytest.raises(pr.RecordError, match="appears twice"):
        pr.load_records([_jsonl(tmp_path / "d.jsonl", [_record(), _record()])])

    bad = tmp_path / "bad.jsonl"
    bad.write_text(_record().model_dump_json() + "\n" + '{"id": "scalecua:y"}\n')
    with pytest.raises(pr.RecordError, match=r"bad.jsonl:2: not a RuntimeTaskRecord"):
        pr.load_records([bad])

    with pytest.raises(pr.RecordError, match="not 'webharbor-upstream'"):
        pr.kind_of(_record(verify={"lang": "webharbor-upstream"}))
    with pytest.raises(pr.RecordError, match="no Pillar 1 sandbox"):
        pr.kind_of(_record(template="some-other-image"))


def test_prompt_row_carries_the_record_as_metadata():
    record = _mobilegym()

    row = pr.prompt_row(record)

    assert row["prompt"] == record.instruction
    assert row["metadata"]["id"] == "mobilegym:alipay.CheckBalance"
    assert row["metadata"]["reset"] == record.reset
    assert rc.RuntimeTaskRecord.model_validate(row["metadata"]) == record


def test_main_reports_counts_per_source_and_errors(tmp_path, capsys):
    paths = [_jsonl(tmp_path / "s.jsonl", [_scalecua(tmp_path / "s"), _record(id="scalecua:bad", reset={"x": 1})])]

    with pytest.raises(SystemExit) as exit_:
        pr.main([str(p) for p in paths])

    summary = json.loads(capsys.readouterr().out)
    assert exit_.value.code == 1
    assert summary["by_source"] == {"scalecua": {"train": 1}} and summary["errors"] == 1
    assert summary["first_errors"][0][0] == "scalecua:bad"
    assert pr.main([str(_jsonl(tmp_path / "ok.jsonl", [_scalecua(tmp_path / "ok")]))])["errors"] == 0
