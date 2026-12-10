import base64
import json

import pytest

from examples.experimental.cua_synth import runtime_catalog as rc
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord

RUNTIME_FIELDS = {"schema_version", "id", "template", "instruction", "reset", "verify", "split", "family", "tools"}
DESKTOP_SPLITS = {"calc": "held_out", "chrome": "train", "writer": "train", "multi_apps": "train"}
CTX = rc.PilotContext(
    mobilegym_template="mobilegym-test",
    webharbor_revision="whrev",
    wildawm_revision="warev",
    wildawm_paths={"w-d1-h1": "dataset/train-rl-208-set/w-d1-h1"},
)


def _converted(items):
    return [i for i in items if isinstance(i, rc.Converted)]


def _skips(items):
    return {i.task: i.reason for i in items if isinstance(i, rc.Skip)}


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_scalecua_keeps_evaluator_and_setup_and_skips_what_the_template_cannot_reset(tmp_path):
    root = tmp_path / "osworld/rl_tasks"
    evaluator = {"func": "compare_table", "result": {"type": "vm_file", "path": "/home/user/a.xlsx"}}
    config = [{"type": "open", "parameters": {"path": "/a"}}]
    _write_json(
        root / "libreoffice_calc/t1.json", {"instruction": "Sum column B", "config": config, "evaluator": evaluator}
    )
    _write_json(root / "chrome/t2.json", {"instruction": "x", "config": [{"type": "googledrive"}], "evaluator": {}})
    _write_json(root / "science/t3.json", {"instruction": "x", "config": [], "evaluator": {}})

    items = list(rc.scalecua(tmp_path, DESKTOP_SPLITS))

    ((rec, uses),) = [(c.record, c.uses) for c in _converted(items)]
    assert set(json.loads(rec.model_dump_json())) == RUNTIME_FIELDS
    assert rec.id == "scalecua:t1" and rec.template == "scalecua-desktop-home-d6345b87a8"
    assert (rec.family, rec.split) == ("calc", "held_out")
    assert rec.reset == {"config": config}
    assert rec.verify == {"lang": "osworld-evaluator", "source": json.dumps(evaluator)}
    assert set(_skips(items)) == {"t2", "t3"}


def test_scienceboard_keeps_snapshot_setup_and_evaluator(tmp_path):
    task = {
        "type": "ChimeraX",
        "instruction": "Show ladders",
        "snapshot": "sci_bench",
        "config": [{"type": "chimerax_open", "parameters": {"name": "3bna"}}],
        "evaluator": {"func": "scienceboard", "eval_steps": []},
    }
    _write_json(tmp_path / "scienceboard/rl_tasks/ChimeraX/c1.json", task)
    splits = {"chimerax": "train"}

    (item,) = list(rc.scienceboard(tmp_path, splits))

    assert item.record.id == "scienceboard:c1" and item.record.template == rc.SCIENCEBOARD_TEMPLATE
    assert item.record.reset == {"snapshot": "sci_bench", "config": task["config"]}
    assert item.record.verify == {"lang": "scienceboard-evaluator", "source": json.dumps(task["evaluator"])}
    assert item.record.family == "chimerax"


def test_hybridcua_inlines_bundle_files_and_reward_and_honours_upstream_reject(tmp_path):
    good = tmp_path / "b1"
    cfg = {
        "instruction": "Bold the title",
        "app_type": "libreoffice_writer",
        "config": [{"type": "execute", "parameters": {"command": "python3 /home/user/initial_setup.py"}}],
        "reject": False,
    }
    _write_json(good / "config.json", cfg)
    (good / "initial_setup.py").write_text("print('setup')")
    (good / "reward.py").write_text("SKIP = ['.vscode']\nprint('REWARD: 1.0')")
    _write_json(tmp_path / "b2/config.json", {**cfg, "reject": True})

    items = list(rc.hybridcua(tmp_path, DESKTOP_SPLITS))

    (item,) = _converted(items)
    assert item.record.id == "hybridcua:b1" and item.record.template == "cuagym-desktop"
    assert item.record.reset["files"] == {"initial_setup.py": base64.b64encode(b"print('setup')").decode()}
    assert item.record.verify["lang"] == "python-reward"
    assert item.uses == {"writer"}
    assert _skips(items) == {"b2": "marked reject or train_poor_fit upstream"}


@pytest.mark.parametrize(
    "instruction,setup,uses",
    [
        ("Copy the totals into report.docx", "", {"multi_apps", "writer"}),
        ("Fill in the budget", '["libreoffice", "--calc", "/home/user/b.ods"]', {"multi_apps", "calc"}),
        ("Open the project in VS Code", "", {"multi_apps", "vscode"}),
        ("Tidy the notes", "SKIP = {'.vscode', 'libreoffice_calc'}", {"multi_apps"}),
    ],
)
def test_desktop_uses_reads_instruction_and_setup_but_not_boilerplate(instruction, setup, uses):
    assert rc.desktop_uses("multi_apps", instruction, setup) == uses


def _webharbor_task(root, name, module_source):
    task = root / name
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text(
        '[metadata]\nbenchmark = "webharbor"\nwebsite = "4shared"\n'
        '[environment]\ndocker_image = "wildawm/webharbor:4shared-v1"\n'
        '[environment.env]\nWH_VERIFY_MODULE = "verify_0"\nWH_TASK_QUES = "Find the track."\n'
    )
    (task / "instruction.md").write_text("Find the track.\n\nUse the local mirror.\n")
    (task / "tests/verify_0.py").write_text(module_source)


def test_webharbor_names_its_task_dir_and_leaves_out_llm_judged_tasks(tmp_path):
    _webharbor_task(tmp_path, "4shared--0", "def main():\n    return check_state()\n")
    _webharbor_task(tmp_path, "4shared--1", "def main():\n    return llm_text_match('a', 'b')\n")
    splits = {"webharbor.4shared": "train"}

    items = list(rc.webharbor(tmp_path, splits, revision="abc"))

    (item,) = _converted(items)
    rec = item.record
    assert rec.id == "webharbor:4shared--0" and rec.template == "wildawm/webharbor:4shared-v1"
    assert rec.instruction == "Find the track.\n\nUse the local mirror."
    assert rec.reset == {
        "harbor_task": {"dataset": "ChilleD/WebHarbor-Tasks", "revision": "abc", "path": "tasks/4shared--0"},
        "prepare": "webharbor",
        "env_kwargs": rc.HARBOR_ENV_KWARGS["webharbor"],
    }
    assert rec.verify["module"] == "verify_0" and rec.verify["tests_dir"] == "tasks/4shared--0/tests"
    assert _skips(items)["4shared--1"].startswith("verifier calls an LLM")


def test_mobilegym_uses_the_prompt_rendered_at_the_seed_on_the_same_template(tmp_path):
    rows = rc._mobilegym_rows("train")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "".join(
            json.dumps(
                {
                    **{k: r[k] for k in ("task_id", "task_seed")},
                    "template": "mobilegym-test",
                    "instruction": f"do {r['task_id']}",
                }
            )
            + "\n"
            for r in rows[1:]
        )
    )
    splits = {r["suite"]: "train" for r in rows}

    items = list(rc.mobilegym(splits, template="mobilegym-test", prompts=prompts))

    assert len(_converted(items)) == len(rows) - 1
    assert list(_skips(items)) == [rows[0]["task_id"]]
    item = next(c for c in _converted(items) if c.record.id == "mobilegym:alipay.CheckBalance")
    assert item.record.instruction == "do alipay.CheckBalance"
    assert item.record.reset == {"task_id": "alipay.CheckBalance", "task_seed": 3053764482}
    with pytest.raises(ValueError, match="rendered on"):
        list(rc.mobilegym(splits, template="mobilegym-other", prompts=prompts))


def test_committed_prompts_cover_every_train_row_on_the_recipe_template():
    prompts = rc.load_prompts(rc.MOBILEGYM_PROMPTS, rc.mobilegym_template.alias())
    rows = rc._mobilegym_rows("train")
    assert {r["task_id"]: r["task_seed"] for r in rows} == {t: p["task_seed"] for t, p in prompts.items()}
    assert not any("{" in p["instruction"] for p in prompts.values())


def _pilot(id_suffix, *, substrate, world_id, family, native, reset=None, verifier=None, instruction="Do it"):
    record = TaskRecord(
        id=f"{substrate}-{id_suffix}",
        substrate=substrate,
        world_id=world_id,
        world_family=family,
        split="train",
        instruction=instruction,
        reset=reset or {},
        verifier=verifier or Script(lang="python-reward", source="print('REWARD: 1')"),
        oracle=Script(lang="bash", source="true"),
        probes=[Probe(name="p", kind="partial", script=Script(lang="bash", source="true"))],
        requirements=["r1"],
        provenance=Provenance(strategy="zero_shot"),
        native=native,
    )
    return json.loads(record.to_jsonl())


WILDAWM_TOML = (
    '[metadata]\nsites = ["allrecipes"]\n'
    '[environment]\nmcp_servers = [{name = "email", transport = "streamable-http", url = "http://x/mcp"}]\n'
)


def test_cua_synth_keeps_what_the_native_task_runs_and_drops_synthesis_fields(tmp_path):
    rows = [
        _pilot(
            "a",
            substrate="desktop",
            world_id="hybridcua-libreoffice_writer",
            family="writer",
            native={"row": {"prompt": "Do it, in Writer"}},
        ),
        _pilot(
            "b",
            substrate="browser_page",
            world_id="notes",
            family="notes",
            reset={"task_id": "notes.X", "params": {"k": 1}},
            native={"task_seed": 7, "instruction": "Do it", "apps": ["notes"]},
        ),
        _pilot(
            "c",
            substrate="harbor_worlds",
            world_id="wildawm.w-d1",
            family="wildawm.persona",
            instruction="Then go to BBC News (web:bbc_news).",
            native={
                "kind": "wildawm",
                "base_task": "w-d1-h1",
                "files": {
                    "task.toml": WILDAWM_TOML,
                    "instruction.md": "Then go to BBC News (web:bbc_news).\n\nContract.\n",
                    "tests/check.py": "print(1)",
                    "solution/golden.py": "x",
                },
                "drop": ["tests/old.py", "solution/solve.sh"],
            },
        ),
    ]
    round1, round2 = tmp_path / "r1.jsonl", tmp_path / "r2.jsonl"
    round1.write_text("".join(json.dumps(r) + "\n" for r in rows))
    round2.write_text(json.dumps({**rows[0], "pilot_run": "round2"}) + "\n")

    items = list(rc.cua_synth([(round1, "mobilegym-round1"), (round2, "mobilegym-test")], CTX))

    got = {c.record.id: c for c in _converted(items)}
    for c in got.values():
        assert set(json.loads(c.record.model_dump_json())) == RUNTIME_FIELDS
    desktop = got["cua_synth:desktop-a"].record
    assert desktop.template == "cuagym-desktop" and desktop.instruction == "Do it, in Writer" and desktop.reset is None
    page = got["cua_synth:browser_page-b"].record
    assert page.template == "mobilegym-round1"
    assert page.reset == {"task_id": "notes.X", "params": {"k": 1}, "task_seed": 7}
    harbor = got["cua_synth:harbor_worlds-c"]
    path = "dataset/train-rl-208-set/w-d1-h1"
    assert harbor.record.template == f"harbor-env:ChilleD/WildAWM@warev:{path}/environment"
    assert harbor.record.instruction == "Then go to BBC News (web:bbc_news).\n\nContract."
    assert harbor.record.reset["harbor_task"] == {"dataset": "ChilleD/WildAWM", "revision": "warev", "path": path}
    assert harbor.record.reset["files"] == {
        k: v for k, v in rows[2]["native"]["files"].items() if k in ("task.toml", "instruction.md")
    }
    assert harbor.record.verify["files"] == {"tests/check.py": "print(1)"} and harbor.record.verify["drop"] == [
        "tests/old.py"
    ]
    assert harbor.record.reset["drop"] == ["solution/solve.sh"]
    assert [t["name"] for t in harbor.record.tools] == ["email"]
    assert harbor.uses == {"wildawm.persona", "webharbor.allrecipes", "webharbor.bbc_news"}
    assert list(_skips(items)) == ["desktop-a"]

    round2.write_text(json.dumps(rows[1]) + "\n")
    readmitted = list(rc.cua_synth([(round2, "mobilegym-new"), (round1, "mobilegym-old")], CTX))
    assert (
        next(c.record for c in _converted(readmitted) if "browser_page-b" in c.record.id).template == "mobilegym-new"
    )
    assert _skips(readmitted)["browser_page-b"].startswith("duplicate id, kept the first")

    round2.write_text(json.dumps({**rows[0], "native": {"row": {"prompt": "Something else"}}}) + "\n")
    with pytest.raises(ValueError, match="twice with different content"):
        list(rc.cua_synth([(round1, "m"), (round2, "m")], CTX))


def _rec(rid, family, split):
    return rc.RuntimeTaskRecord(
        id=rid, template="t", instruction="i", verify={"lang": "l"}, split=split, family=family
    )


def test_a_train_task_using_a_held_out_family_is_left_out():
    items = [
        rc.Converted(_rec("x:held", "redbook", "held_out"), frozenset({"redbook"})),
        rc.Converted(_rec("x:cross", "crossapp", "train"), frozenset({"crossapp", "redbook", "wechat"})),
        rc.Converted(_rec("x:ok", "crossapp", "train"), frozenset({"crossapp", "wechat"})),
    ]

    kept, skips = rc.hold_out(items, {"redbook": "held_out", "crossapp": "train", "wechat": "train"})

    assert [r.id for r in kept] == ["x:held", "x:ok"]
    assert skips == [rc.Skip("x", "cross", "train task uses held-out redbook")]


def test_holdout_comes_from_the_split_policy_whichever_sources_run_together():
    held = rc.Converted(_rec("a:held", "redbook", "held_out"), frozenset({"redbook"}))
    cross = rc.Converted(_rec("b:cross", "crossapp", "train"), frozenset({"crossapp", "file_manager", "redbook"}))
    splits = {"redbook": "held_out", "file_manager": "held_out", "crossapp": "train"}

    alone, alone_skips = rc.hold_out([cross], splits)
    together, _ = rc.hold_out([held, cross], splits)

    assert alone == [] and [r.id for r in together] == ["a:held"]
    assert alone_skips == [rc.Skip("b", "cross", "train task uses held-out file_manager, redbook")]


def test_hold_out_refuses_a_record_whose_split_disagrees_with_the_policy():
    items = [rc.Converted(_rec("x:1", "calc", "train"), frozenset())]
    with pytest.raises(ValueError, match="family 'calc' is held_out in the split files, not train"):
        rc.hold_out(items, {"calc": "held_out"})
    with pytest.raises(ValueError, match="family 'calc' is None"):
        rc.hold_out(items, {})


def test_load_splits_merges_files_and_refuses_a_conflict(tmp_path):
    def split_file(name, families):
        path = tmp_path / name
        path.write_text(json.dumps({"seed": "s", "held_out_fraction": 0.2, "families": families, "worlds": {}}))
        return path

    a, b = split_file("a.json", {"calc": "held_out"}), split_file("b.json", {"notes": "train"})
    assert rc.load_splits([a, b]) == {"calc": "held_out", "notes": "train"}
    with pytest.raises(ValueError, match="family 'calc' is held_out in one split file and train"):
        rc.load_splits([a, split_file("c.json", {"calc": "train"})])


def test_cli_writes_per_source_files_catalog_skips_and_summary(tmp_path):
    rows = rc._mobilegym_rows("train")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "".join(
            json.dumps({"task_id": r["task_id"], "task_seed": r["task_seed"], "template": "m", "instruction": "p"})
            + "\n"
            for r in rows
        )
    )
    splits = tmp_path / "splits.json"
    splits.write_text(
        json.dumps(
            {
                "seed": "s",
                "held_out_fraction": 0.2,
                "families": {r["suite"]: "train" for r in rows} | {"redbook": "held_out", "file_manager": "held_out"},
                "worlds": {},
            }
        )
    )
    out = tmp_path / "out"

    summary = rc.main(
        [
            "--out",
            str(out),
            "--mobilegym",
            "--mobilegym-template",
            "m",
            "--mobilegym-prompts",
            str(prompts),
            "--splits",
            str(splits),
        ]
    )

    catalog = [json.loads(line) for line in (out / "catalog.jsonl").read_text().splitlines()]
    assert (out / "mobilegym.jsonl").read_text().splitlines() == (out / "catalog.jsonl").read_text().splitlines()
    skipped = [json.loads(line) for line in (out / "skipped.jsonl").read_text().splitlines()]
    assert {s["reason"] for s in skipped} == {
        "train task uses held-out redbook",
        "train task uses held-out file_manager",
    }
    assert summary["records"] == len(catalog) == len(rows) - len(skipped)
    assert summary["sources"]["mobilegym"]["template"] == {"m": len(catalog)}
    assert json.loads((out / "summary.json").read_text()) == summary
