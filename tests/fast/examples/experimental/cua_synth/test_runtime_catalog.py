import base64
import json

import pytest

from examples.experimental.cua_synth import runtime_catalog as rc
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.splits import SplitFile

RUNTIME_FIELDS = {"schema_version", "id", "template", "instruction", "reset", "verify", "split", "family", "tools"}
DESKTOP_SPLITS = SplitFile(
    seed="s",
    held_out_fraction=0.2,
    families={"calc": "held_out", "chrome": "train", "writer": "train"},
    worlds={
        "scalecua-libreoffice_calc": "calc",
        "scalecua-chrome": "chrome",
        "hybridcua-libreoffice_writer": "writer",
    },
)


def _records(items):
    return [i for i in items if isinstance(i, rc.RuntimeTaskRecord)]


def _skips(items):
    return {i.task: i.reason for i in items if isinstance(i, rc.Skip)}


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_scalecua_keeps_evaluator_and_setup_and_skips_what_the_template_cannot_reset(tmp_path):
    root = tmp_path / "osworld/rl_tasks"
    evaluator = {"func": "compare_table", "result": {"type": "vm_file", "path": "/home/user/a.xlsx"}}
    _write_json(
        root / "libreoffice_calc/t1.json",
        {
            "instruction": "Sum column B",
            "config": [{"type": "open", "parameters": {"path": "/a"}}],
            "evaluator": evaluator,
        },
    )
    _write_json(root / "chrome/t2.json", {"instruction": "x", "config": [{"type": "googledrive"}], "evaluator": {}})
    _write_json(root / "science/t3.json", {"instruction": "x", "config": [], "evaluator": {}})

    items = list(rc.scalecua(tmp_path, DESKTOP_SPLITS))

    (rec,) = _records(items)
    assert set(json.loads(rec.model_dump_json())) == RUNTIME_FIELDS
    assert rec.id == "scalecua:t1"
    assert rec.template == "scalecua-desktop-home-d6345b87a8"
    assert (rec.family, rec.split) == ("calc", "held_out")
    assert rec.reset == {"config": [{"type": "open", "parameters": {"path": "/a"}}]}
    assert rec.verify == {"lang": "osworld-evaluator", "source": json.dumps(evaluator)}
    assert set(_skips(items)) == {"t2", "t3"}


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
    (good / "reward.py").write_text("print('REWARD: 1.0')")
    _write_json(tmp_path / "b2/config.json", {**cfg, "reject": True})

    items = list(rc.hybridcua(tmp_path, DESKTOP_SPLITS))

    (rec,) = _records(items)
    assert rec.id == "hybridcua:b1" and rec.template == "cuagym-desktop"
    assert rec.reset["files"] == {"initial_setup.py": base64.b64encode(b"print('setup')").decode()}
    assert rec.verify == {"lang": "python-reward", "source": "print('REWARD: 1.0')"}
    assert (rec.family, rec.split) == ("writer", "train")
    assert _skips(items) == {"b2": "marked reject or train_poor_fit upstream"}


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


def test_webharbor_uses_the_site_image_and_leaves_out_llm_judged_tasks(tmp_path):
    _webharbor_task(tmp_path, "4shared--0", "def main():\n    return check_state()\n")
    _webharbor_task(tmp_path, "4shared--1", "def main():\n    return llm_text_match('a', 'b')\n")
    splits = SplitFile(seed="s", held_out_fraction=0.2, families={"webharbor.4shared": "train"}, worlds={})

    items = list(rc.webharbor(tmp_path, splits, revision="abc"))

    (rec,) = _records(items)
    assert rec.id == "webharbor:4shared--0"
    assert rec.template == "wildawm/webharbor:4shared-v1"
    assert rec.instruction == "Find the track.\n\nUse the local mirror."
    assert rec.reset is None
    assert rec.verify["lang"] == "webharbor-upstream" and rec.verify["module"] == "verify_0"
    assert rec.verify["harness"]["tests_dir"] == "tasks/4shared--0/tests"
    assert rec.verify["env"] == {"WH_TASK_QUES": "Find the track."}
    assert _skips(items)["4shared--1"].startswith("verifier calls an LLM")


def test_mobilegym_converts_the_recipe_train_split_at_its_seeds():
    splits = SplitFile(seed="s", held_out_fraction=0.2, families={s: "train" for s in _suites()}, worlds={})

    items = list(rc.mobilegym(splits, template="mobilegym-test"))

    records = _records(items)
    assert len(records) == len(rc.MOBILEGYM_TASKS.read_text().splitlines()) == 160
    rec = next(r for r in records if r.id == "mobilegym:alipay.CheckBalance")
    assert rec.template == "mobilegym-test" and rec.family == "alipay"
    assert rec.reset == {"task_id": "alipay.CheckBalance", "task_seed": 3053764482}
    assert json.loads(rec.verify["source"]) == {"task_id": "alipay.CheckBalance"}
    assert rec.instruction


def _suites():
    return {json.loads(line)["suite"] for line in rc.MOBILEGYM_TASKS.read_text().splitlines()}


def _pilot(id_suffix, *, substrate, world_id, family, native, verifier=None, instruction="Do it"):
    record = TaskRecord(
        id=f"{substrate}-{id_suffix}",
        substrate=substrate,
        world_id=world_id,
        world_family=family,
        split="train",
        instruction=instruction,
        reset={},
        verifier=verifier or Script(lang="python-reward", source="print('REWARD: 1')"),
        oracle=Script(lang="bash", source="true"),
        probes=[Probe(name="p", kind="partial", script=Script(lang="bash", source="true"))],
        requirements=["r1"],
        provenance=Provenance(strategy="zero_shot"),
        native=native,
    )
    return json.loads(record.to_jsonl())


def test_cua_synth_strips_synthesis_fields_maps_templates_and_dedupes(tmp_path):
    wildawm_toml = (
        '[metadata]\nworld_blob_sha256 = "0123456789abcdef0123"\n'
        '[environment]\nmcp_servers = [{name = "email", transport = "streamable-http", url = "http://x/mcp"}]\n'
    )
    rows = [
        _pilot("a", substrate="desktop", world_id="hybridcua-libreoffice_writer", family="writer", native={}),
        _pilot("b", substrate="browser_page", world_id="notes", family="notes", native={}),
        _pilot(
            "c",
            substrate="harbor_worlds",
            world_id="wildawm.w-d1",
            family="wildawm.persona",
            native={"kind": "wildawm", "files": {"task.toml": wildawm_toml}},
        ),
    ]
    round1 = tmp_path / "r1.jsonl"
    round2 = tmp_path / "r2.jsonl"
    round1.write_text("".join(json.dumps(r) + "\n" for r in rows))
    round2.write_text(json.dumps({**rows[0], "pilot_run": "round2"}) + "\n")

    items = list(rc.cua_synth([round1, round2], template="mobilegym-test"))

    recs = {r.id: r for r in _records(items)}
    assert set(recs) == {"cua_synth:desktop-a", "cua_synth:browser_page-b", "cua_synth:harbor_worlds-c"}
    for rec in recs.values():
        assert set(json.loads(rec.model_dump_json())) == RUNTIME_FIELDS
        assert rec.reset is None
    assert recs["cua_synth:desktop-a"].template == "cuagym-desktop"
    assert recs["cua_synth:browser_page-b"].template == "mobilegym-test"
    harbor = recs["cua_synth:harbor_worlds-c"]
    assert harbor.template == "wildawm-world:0123456789abcdef"
    assert [t["name"] for t in harbor.tools] == ["email"]
    assert list(_skips(items)) == ["desktop-a"]

    changed = json.dumps({**rows[0], "instruction": "Something else"}) + "\n"
    round2.write_text(changed)
    with pytest.raises(ValueError, match="twice with different content"):
        list(rc.cua_synth([round1, round2], template="mobilegym-test"))


def test_catalog_refuses_a_family_split_two_ways(tmp_path):
    a = rc.RuntimeTaskRecord(id="x:1", template="t", instruction="i", verify={}, split="train", family="calc")
    b = a.model_copy(update={"id": "x:2", "split": "held_out"})
    with pytest.raises(ValueError, match="family 'calc' is both"):
        rc.write(tmp_path, {"x": [a, b]})


def test_write_emits_per_source_files_catalog_and_summary(tmp_path):
    a = rc.RuntimeTaskRecord(id="x:1", template="t1", instruction="i", verify={"lang": "l"}, split="train", family="f")
    b = rc.RuntimeTaskRecord(
        id="y:1", template="t2", instruction="i", verify={"lang": "l"}, split="held_out", family="g"
    )

    summary = rc.write(tmp_path, {"x": [a, rc.Skip("x", "2", "why")], "y": [b]})

    assert [json.loads(line)["id"] for line in (tmp_path / "catalog.jsonl").read_text().splitlines()] == ["x:1", "y:1"]
    assert (tmp_path / "x.jsonl").read_text().count("\n") == 1
    assert json.loads((tmp_path / "skipped.jsonl").read_text()) == {"source": "x", "task": "2", "reason": "why"}
    assert summary["split"] == {"train": 1, "held_out": 1}
    assert summary["sources"]["x"]["skipped"] == {"why": 1}
    assert summary["template"] == {"t1": 1, "t2": 1}
