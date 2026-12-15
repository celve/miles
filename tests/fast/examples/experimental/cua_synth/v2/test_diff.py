import dataclasses

import pytest
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_synth
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.diff import (
    Masks,
    NoopRun,
    diff,
    drop_reason,
    learn_masks,
    learn_reset_masks,
    material,
    run_signature,
    trim,
)

CHATS = [{"id": "c1", "unread": 0, "messages": []}, {"id": "c2", "unread": 3, "messages": []}]


def state(apps=None, os=None, kind="end", step=0, route=None):
    snapshot = {"state": {"apps": apps or {}, "os": os or {}}, "route": route or {}, "step": step, "frame": step}
    return Bundle.from_snapshot("mobilegym", kind, snapshot)


def test_rows_are_keyed_by_identity_not_position():
    before = state({"wechat": {"chats": CHATS}}, kind="start")
    reordered = [{**CHATS[1], "unread": 0}, CHATS[0], {"id": "c3", "unread": 1, "messages": []}]
    changes = diff(before, state({"wechat": {"chats": reordered}}))
    assert [(c.path, c.kind, c.before, c.after) for c in changes] == [
        ("wechat.chats[id=c2].unread", "changed", 3, 0),
        ("wechat.chats[id=c3]", "added", None, {"id": "c3", "unread": 1, "messages": []}),
    ]


def test_a_change_path_reads_back_through_the_assertion_grammar():
    end = state({"wechat": {"chats": [{**CHATS[0], "unread": 5}, CHATS[1]]}})
    (change,) = diff(state({"wechat": {"chats": CHATS}}, kind="start"), end)
    assert change.resolvable and mobilegym_synth.resolve(end.sources[change.source], change.path) == 5


def test_a_list_without_row_identity_changes_whole_with_its_added_and_removed_rows():
    before = state(os={"providers": {"media": {"favorites": ["/sdcard/a.jpg", "/sdcard/b.jpg"]}}}, kind="start")
    after = state(os={"providers": {"media": {"favorites": ["/sdcard/b.jpg", "/sdcard/c.jpg"]}}})
    (change,) = diff(before, after)
    assert (change.source, change.path, change.added, change.removed) == (
        "os",
        "providers.media.favorites",
        ("/sdcard/c.jpg",),
        ("/sdcard/a.jpg",),
    )
    (reordered,) = diff(before, state(os={"providers": {"media": {"favorites": ["/sdcard/b.jpg", "/sdcard/a.jpg"]}}}))
    assert (reordered.kind, reordered.added, reordered.removed) == ("changed", (), ())


def test_a_key_with_dots_reads_back_as_a_quoted_literal():
    alarms = {"com.android.deskclock:a2": {"enabled": False, "triggerAtMs": 1}}
    end = state(
        os={
            "services": {
                "alarm_manager": {
                    "alarms": {**alarms, "com.android.deskclock:a2": {"enabled": True, "triggerAtMs": 1}}
                }
            }
        }
    )
    (change,) = diff(state(os={"services": {"alarm_manager": {"alarms": alarms}}}, kind="start"), end)
    assert change.path == 'services.alarm_manager.alarms["com.android.deskclock:a2"].enabled' and change.resolvable
    assert mobilegym_synth.resolve(end.sources["os"], change.path) is True


def test_a_row_selector_after_a_literal_key_is_marked_unresolvable():
    before = state({"files": {"a.b": [{"id": "r1", "n": 0}]}}, kind="start")
    (change,) = diff(before, state({"files": {"a.b": [{"id": "r1", "n": 1}]}}))
    assert change.path == 'files["a.b"][id=r1].n' and not change.resolvable


def test_the_route_is_where_the_screen_is_not_what_changed():
    assert diff(state(route={"app": "home"}, kind="start"), state(route={"app": "notes", "path": "/edit"})) == []


def noop(time, opened=False, apps=None):
    end_apps = apps or {"wechat": {"chats": [{**CHATS[0], "lastSeen": time}, CHATS[1]]}}
    return NoopRun(
        state({"wechat": {"chats": CHATS}}, {"time": 0}, kind="start"), state(end_apps, {"time": time}), opened
    )


def test_masks_need_three_noop_runs_one_opening_the_app():
    with pytest.raises(ValueError, match="at least 3"):
        learn_masks([noop(1), noop(2, opened=True)])
    with pytest.raises(ValueError, match="open and close"):
        learn_masks([noop(1), noop(2), noop(3)])


def test_masks_drop_volatile_fields_on_every_row_and_survive_saving():
    masks = learn_masks([noop(1), noop(2), noop(3, opened=True)], app="wechat")
    masks = Masks.from_dict(masks.to_dict())
    after = state({"wechat": {"chats": [{**CHATS[0], "unread": 4}, {**CHATS[1], "lastSeen": 9}]}}, {"time": 50})
    changes = diff(state({"wechat": {"chats": CHATS}}, {"time": 0}, kind="start"), after)
    assert [c.path for c in masks.apply(changes)] == ["wechat.chats[id=c1].unread"]
    assert masks.meta == {"app": "wechat", "runs": 3}


def trace(*steps):
    start = state({"notes": {"notes": []}}, {"time": 0}, kind="start")
    bundles = [state({"notes": {"notes": n}}, {"time": i + 1}, kind="step", step=i + 1) for i, n in enumerate(steps)]
    end = state({"notes": {"notes": steps[-1]}}, {"time": 9}, step=len(steps))
    return Trace("mobilegym", None, {}, start, tuple(bundles), end)


TIME = Masks(frozenset({("os", ("time",))}))
NOTE = [{"id": "n1", "title": "x"}]


def test_reset_masks_cover_what_a_reset_seeds_from_its_own_clock_and_episode_masks_do_not():
    def reset(at):
        rows = [{**CHATS[0], "sentAt": at - 3600}, CHATS[1]]
        return state({"wechat": {"chats": rows}}, {"time": at}, kind="start")

    runs = [NoopRun(reset(at), dataclasses.replace(reset(at), kind="end"), opened_app=at == 3) for at in (1, 2, 3)]
    replayed = diff(reset(1), reset(50))
    assert replayed and learn_reset_masks(runs).apply(replayed) == []
    assert learn_masks(runs).apply(replayed) == replayed


def test_trimming_keeps_the_shortest_prefix_that_reaches_the_change():
    assert trim(trace([], NOTE, [{"id": "n1", "title": "y"}], NOTE, NOTE), TIME) == 2
    assert trim(trace([], []), TIME) == 0
    assert trim(Trace("mobilegym", None, {}, trace(NOTE).start, (), trace(NOTE).end), TIME) is None


def episode(start, *ends):
    """A trace from ``start`` through one captured step per bundle in ``ends``, the last also its end."""
    steps = tuple(dataclasses.replace(b, kind="step", step=i + 1) for i, b in enumerate(ends))
    end = dataclasses.replace(ends[-1], kind="end", step=len(ends)) if ends else None
    return Trace("mobilegym", None, {}, start, steps, end)


NONE = Masks()
FAVORITED = {"providers": {"media": {"favorites": ["/a.jpg"]}}, "activeAppId": "gallery"}


def test_drops_an_empty_change_and_one_in_a_second_app_but_not_the_os_store_an_app_writes():
    apps = {"gallery": {}, "wechat": {"chats": CHATS}}
    start = state(apps, {"providers": {"media": {"favorites": []}}, "activeAppId": "gallery"}, kind="start")
    assert drop_reason(episode(start, state(apps, FAVORITED)), NONE, ["gallery"]) is None
    assert drop_reason(episode(start, start), NONE, ["gallery"]) == "empty"
    wechat = state({"gallery": {}, "wechat": {"chats": CHATS[:1]}}, FAVORITED)
    assert drop_reason(episode(start, wechat), NONE, ["gallery"]) == "second_app"


def test_an_os_edit_only_a_second_app_writes_is_dropped_and_its_own_app_keeps_it():
    alice = {"id": "c_alice", "starred": False}
    providers = {"media": {"favorites": []}, "contacts": {"contacts": [alice]}}
    start = state(os={"providers": providers, "activeAppId": "gallery"}, kind="start")
    starred = {"media": {"favorites": ["/a.jpg"]}, "contacts": {"contacts": [{**alice, "starred": True}]}}
    both = episode(start, state(os={"providers": starred, "activeAppId": "gallery"}))
    assert drop_reason(both, NONE, ["gallery"]) == "second_app"
    assert drop_reason(both, NONE, ["gallery", "contacts"]) is None
    notified = state(os={"providers": providers, "activeAppId": "gallery", "services": {"notifications": [1]}})
    assert drop_reason(episode(start, notified), NONE, ["gallery"]) is None


def test_a_shared_os_write_made_in_a_second_app_is_dropped_and_the_same_write_in_the_target_app_is_kept():
    start = state(
        os={"providers": {"media": {"favorites": []}}, "clipboard": None, "activeAppId": "gallery"}, kind="start"
    )
    favorited = state(os={**FAVORITED, "clipboard": None})
    meeting = {**FAVORITED, "activeAppId": "tencent_meeting", "clipboard": {"text": "123 456 789"}}
    switched = state(os={**FAVORITED, "activeAppId": "tencent_meeting", "clipboard": None})
    copied = episode(start, favorited, switched, state(os=meeting), state(os={**meeting, "activeAppId": "gallery"}))
    assert drop_reason(copied, NONE, ["gallery"]) == "second_app"
    in_gallery = episode(start, favorited, state(os={**FAVORITED, "clipboard": {"text": "123 456 789"}}))
    assert drop_reason(in_gallery, NONE, ["gallery"]) is None
    shared = episode(start, favorited, state(os=meeting))
    assert drop_reason(shared, NONE, ["gallery"]) == "second_app"
    launched = state(
        os={"providers": {"media": {"favorites": []}}, "clipboard": None, "activeAppId": None}, kind="start"
    )
    assert drop_reason(episode(launched, favorited), NONE, ["gallery"]) is None


PHOTO = {"id": "f1", "name": "a.jpg"}


def files(nodes, app, *running):
    """The os store with ``nodes`` in its file system, ``app`` in the foreground and ``running`` open."""
    return {"fileSystem": {"nodes": nodes}, "activeAppId": app, "runningApps": [app, *running]}


def test_a_row_another_app_created_stays_its_write_after_the_target_app_edits_it():
    start = state(os=files([PHOTO], "gallery"), kind="start")
    copy = {"id": "f9", "name": "a (1).jpg"}
    copied = episode(
        start,
        state(os=files([PHOTO], "file_manager", "gallery")),
        state(os=files([PHOTO, copy], "file_manager", "gallery")),
        state(os=files([PHOTO, copy], "gallery")),
        state(os=files([PHOTO, {**copy, "name": "b.jpg"}], "gallery")),
    )
    assert drop_reason(copied, NONE, ["gallery"]) == "second_app"
    renamed = episode(start, state(os=files([{**PHOTO, "name": "b.jpg"}], "gallery")))
    assert drop_reason(renamed, NONE, ["gallery"]) is None


def test_visiting_another_app_without_writing_is_navigation_not_a_second_app():
    start = state(os={**files([PHOTO], "gallery"), "providers": {"media": {"favorites": []}}}, kind="start")
    favorite = {"providers": {"media": {"favorites": ["/a.jpg"]}}}
    visited = episode(
        start,
        state(os={**files([PHOTO], "gallery"), **favorite}),
        state(os={**files([PHOTO], "file_manager", "gallery"), **favorite}),
        state(os={**files([PHOTO], "gallery", "file_manager"), **favorite}),
    )
    assert drop_reason(visited, NONE, ["gallery"]) is None
    only_visited = episode(start, state(os={**start.sources["os"], **files([PHOTO], "gallery", "file_manager")}))
    assert drop_reason(only_visited, NONE, ["gallery"]) == "empty"
    assert trim(visited, NONE) == 1 and trim(only_visited, NONE) == 0


def test_two_runs_of_the_same_actions_match_up_to_generated_ids_and_clock_stamps():
    def run(note_id, now, title="Groceries"):
        start = state({"notes": {"notes": NOTE}}, {"time": {"timestamp": now - 60_000}}, kind="start")
        note = {"id": note_id, "title": title, "updatedAt": now - 5_000}
        return start, state({"notes": {"notes": [*NOTE, note]}}, {"time": {"timestamp": now}})

    masks = Masks(frozenset({("os", ("time",))}))
    first = run_signature(*run("flqe7ax3", 1_797_265_522_000), masks)
    assert first == run_signature(*run("wjumajtw", 1_797_299_000_000), masks)
    assert first != run_signature(*run("wjumajtw", 1_797_299_000_000, title="Grocery"), masks)


def test_a_scheduled_time_is_compared_as_it_is_not_as_a_clock_stamp():
    def run(trigger_at):
        alarms = {"deskclock:a2": {"enabled": False, "triggerAtMs": 0}}
        start = state(os={"time": {"timestamp": 1_797_265_522_000}, "alarms": alarms}, kind="start")
        moved = {"deskclock:a2": {"enabled": True, "triggerAtMs": trigger_at}}
        return start, state(os={"time": {"timestamp": 1_797_265_582_000}, "alarms": moved})

    masks = Masks(frozenset({("os", ("time",))}))
    assert run_signature(*run(1_797_300_000_000), masks) != run_signature(*run(1_797_300_060_000), masks)


BROWSED = {
    "calendar": {"selectedDateTs": 1, "events": []},
    "browser": {"activeTabId": "1", "tabs": [{"id": "1", "url": "", "title": "主页"}], "visitedUrls": []},
    "alipay": {"conversations": [{"id": "p1", "lastReadAt": 1, "lastContent": "hi"}]},
    "spotify": {"_temp": {"likedToast": False}, "likedSongs": []},
    "tencent_meeting": {"currentScheduledMeeting": None, "activeMeeting": None},
    "weather": {"bundlesByCityId": {"located": {"daily": [1]}}},
}


def browsed(**apps):
    return state({**BROWSED, **apps}, {"activeAppId": "alipay", "time": {"timestamp": len(apps)}})


def test_navigation_alone_is_no_change_in_any_app_the_probe_caught_it_in():
    looked = browsed(
        calendar={"selectedDateTs": 2, "events": []},
        browser={
            "activeTabId": "2",
            "tabs": [{"id": "1", "url": "https://a", "title": "A"}],
            "visitedUrls": ["https://a"],
        },
        alipay={"conversations": [{"id": "p1", "lastReadAt": 9, "lastContent": "hi"}]},
        spotify={"_temp": {"likedToast": True, "unlikedTracks": {"x||y": 1}}, "likedSongs": []},
        tencent_meeting={"currentScheduledMeeting": {"id": "m1"}, "activeMeeting": None},
        weather={"bundlesByCityId": {"located": {"daily": [1], "historicalYesterday": {"high": 3}}}},
    )
    assert material(diff(browsed(), looked), NONE) == []
    assert drop_reason(episode(browsed(), looked), NONE, ["alipay"]) == "empty"


def test_what_navigation_never_writes_stays_a_change_beside_it():
    edited = browsed(
        calendar={"selectedDateTs": 2, "events": [{"id": "e1"}]},
        browser={
            "activeTabId": "2",
            "tabs": [{"id": "1", "url": "", "title": "主页"}, {"id": "2", "url": "", "title": "主页"}],
            "visitedUrls": [],
        },
        alipay={"conversations": [{"id": "p1", "lastReadAt": 9, "lastContent": "bye"}]},
        tencent_meeting={"currentScheduledMeeting": None, "activeMeeting": {"id": "m9"}},
    )
    assert sorted(c.path for c in material(diff(browsed(), edited), NONE)) == [
        "alipay.conversations[id=p1].lastContent",
        "browser.tabs[id=2]",
        "calendar.events[id=e1]",
        "tencent_meeting.activeMeeting",
    ]
