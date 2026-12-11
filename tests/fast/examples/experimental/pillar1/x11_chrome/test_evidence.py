import json

import pytest
from evidence import Evidence, served_at

SITE = "http://localhost:40056"


def _log(*rows):
    return [{"ts": ts, "path": path, "query": query} for ts, path, query in rows]


def _tab(url, text="", title=""):
    return {"url": url, "title": title, "text": text}


def _evidence(tmp_path, log):
    access_log = tmp_path / "site_access.jsonl"
    access_log.write_text("".join(json.dumps(row) + "\n" for row in log))
    return Evidence(tmp_path / "agent", access_log, f"{SITE}/")


def _steps(tmp_path):
    return json.loads((tmp_path / "agent/trajectory.json").read_text())["steps"]


def test_each_step_is_stamped_with_when_the_site_served_its_page():
    log = _log((1.0, "/", ""), (5.0, "/search", "q=a%20b"), (5.1, "/static/app.css", ""), (9.0, "/file", ""))
    assert served_at(log, f"{SITE}/search?q=a%20b", until=8.0) == 5.0
    assert served_at(log, f"{SITE}/", until=8.0) == 1.0
    assert served_at(log, f"{SITE}/file", until=8.0) is None


def test_a_percent_encoded_path_matches_the_logs_decoded_one():
    assert served_at(_log((2.0, "/文件", "")), f"{SITE}/%E6%96%87%E4%BB%B6", until=3.0) == 2.0


def test_a_time_shared_with_a_later_line_of_another_page_is_not_used():
    log = _log((2.0, "/cart", ""), (2.0, "/api/cart", ""))
    assert served_at(log, f"{SITE}/cart", until=3.0) is None


def test_an_action_is_a_step_on_its_page_and_a_snapshot_of_the_page_it_led_to(tmp_path):
    evidence = _evidence(tmp_path, _log((1.0, "/", ""), (5.0, "/search", "q=tea")))
    evidence.record(None, {}, tab=_tab(f"{SITE}/"), png=b"start", now=3.0)
    evidence.record(
        "click", {"x": 1, "y": 2}, tab=_tab(f"{SITE}/search?q=tea", "Green tea", "tea"), png=b"found", now=6.0
    )
    evidence.finish("Green tea")

    steps = _steps(tmp_path)
    calls = [step["tool_calls"][0] for step in steps]
    assert [c["function_name"] for c in calls] == ["browser_navigate", "browser_click", "browser_snapshot"]
    assert calls[0]["arguments"] == {"url": f"{SITE}/"} and calls[1]["arguments"] == {"x": 1, "y": 2}
    _, click, found = steps
    assert (float(click["timestamp"]), float(found["timestamp"])) == (1.0, 5.0)
    assert click["observation"]["results"] == []
    assert found["observation"]["results"][0]["content"] == (
        f"Page URL: {SITE}/search?q=tea\nPage Title: tea\n- document [ref=e1]:\nGreen tea"
    )
    agent = tmp_path / "agent"
    assert (agent / "final_answer.txt").read_text() == "Green tea"
    shots = [json.loads(line) for line in (agent / "screenshot_manifest.jsonl").read_text().splitlines()]
    assert [(agent / "screenshots" / s["file"]).read_bytes() for s in shots] == [b"start", b"found"]


def test_a_page_the_site_never_logged_is_named_by_a_navigation(tmp_path):
    evidence = _evidence(tmp_path, _log((1.0, "/", "")))
    evidence.record("click", {"x": 1, "y": 2}, tab=_tab(f"{SITE}/app/settings"), png=b"", now=6.0)
    evidence.record("key", {"key": "ctrl+t"}, tab=_tab("chrome://new-tab-page/"), png=b"", now=7.0)
    evidence.finish("done")
    calls = [step["tool_calls"][0] for step in _steps(tmp_path)]
    assert [c["function_name"] for c in calls] == ["browser_click", "browser_navigate", "browser_press"]
    assert calls[1]["arguments"] == {"url": f"{SITE}/app/settings"}


def test_an_action_names_the_control_it_used_on_the_page_before_it(tmp_path):
    evidence = _evidence(tmp_path, _log((1.0, "/", "")))
    card = {"selector": 'a[href="/pet"]', "label": "Milo", "box": [0, 0, 200, 200]}
    save = {"selector": 'button[type="submit"]', "label": "Save", "box": [50, 100, 90, 120]}
    page = {**_tab(f"{SITE}/"), "focus": 'input[name="email"]', "controls": [card, save]}
    for now, (name, args) in enumerate(
        [(None, {}), ("type", {"text": "a"}), ("click", {"x": 60, "y": 110}), ("click", {"x": 300, "y": 110})], 2
    ):
        evidence.record(name, args, tab=page, png=b"", now=now)
    evidence.finish("done")
    arguments = [step["tool_calls"][0]["arguments"] for step in _steps(tmp_path)]
    assert arguments[1::2] == [
        {"text": "a", "selector": 'input[name="email"]'},
        {"x": 60, "y": 110, "selector": 'button[type="submit"]', "label": "Save"},
        {"x": 300, "y": 110},
    ]


@pytest.mark.parametrize("answer,reason", [(None, "max_steps"), ("", "agent_done")])
def test_only_a_run_without_an_answer_hit_the_step_limit(tmp_path, answer, reason):
    evidence = _evidence(tmp_path, [])
    evidence.record(None, {}, tab=_tab(f"{SITE}/"), png=b"", now=1.0)
    evidence.finish(answer)
    termination = json.loads((tmp_path / "agent/termination.json").read_text())
    assert termination == {"terminated": True, "termination_reason": reason, "success_self_report": answer is not None}
