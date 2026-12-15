"""Canonical change signature, instance key and the dedup index (design §6).

A task's **signature** names its workflow: (family, app, operation, cell kind, and per required spec entry its source,
the list it changes, the field and the change kind). Paths are parsed as the verifier parses them, so two spellings of
one path are one, and a field reached through a row selector is that row's field, as a row entry names it; row selectors and list indices become ``*``, so generated
ids, row positions and the record a task names never split a workflow; the author's free-text role and the
instruction's wording are left out. Its **instance key** adds what makes one task of that workflow concrete: each
required entry's parsed path, row and value resolved on the start state as the compiler resolves them (a row by its
identity, a discovered value by what it reads), and the reset (``record.reset``). Only what S3 freezes goes in: the author's new-row
label (the compiler allows one new row per list), match modes and options, which S5's repair may change, are left out,
so the final spec keys as the frozen one does.

Against the candidates still pending and those accepted, a new candidate is a ``duplicate`` when its instance key is
already held, and over the ``instance_cap`` when its signature already holds ``MAX_INSTANCES`` instances.

The operation is what the spec alone shows (``operation_of``), never the goal the planner handed out: every required
change under an app's ``settings``, or every one ``OPERATIONS`` maps by its list, change kind (added, set, cleared, a row removed, a
member added or removed) and field, names one operation, or a set ``COMBINED`` names; anything else is
``unclassified``. Each row cites the inventory cell's evidence, so a write the evidence does not name, such as clearing
``trashedAt`` (Restore), classifies nothing; the cells without a row are ``WITHOUT_ROWS``, with why.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import path_steps, resolve
from examples.experimental.cua_synth.v2 import desktop_spec, snapshot_diff
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.inventory import Cell, Operation
from examples.experimental.cua_synth.v2.planner import SATURATED_AT, ChangeSignature
from examples.experimental.cua_synth.v2.spec import Entry, Spec, identity, row_of, value_of

SCHEMA = "cua_synth.v2.dedup/1"
# the planner stops counting a cell as uncovered at this many accepted tasks of one signature; instances stop there too
MAX_INSTANCES = SATURATED_AT
Verdict = Literal["duplicate", "instance_cap"]
UNCLASSIFIED = "unclassified"
# Bumped whenever the same task keys differently; a run opened later re-keys what it holds (``pipeline._held``).
KEY_VERSION = 2
ANY = "*"
# a desktop entry's location is the compiler's keys (``desktop_spec.keys_of``): a bare file path is one key
DESKTOP_SOURCES = ("files", "config", "gsettings")


def workflow_steps(path: str) -> tuple[str, ...]:
    """The steps with each row selector and list index as ``*``: ``notes.todos[id=xt_1].completed`` is
    (notes, todos, *, completed)."""
    return _wildcard(path_steps(path))


def _wildcard(steps: list) -> tuple[str, ...]:
    out: list[str] = []
    for step in steps:
        out += [step[0], ANY] if isinstance(step, tuple) else [ANY if step.isdigit() else step]
    return tuple(out)


def change_kind(entry: Entry, start: Bundle) -> str:
    """``added`` (a new row, or a field outside any row whose key the start lacks, as a new entry of an id-keyed map),
    ``set``, ``cleared`` (to no value), a member ``added`` or ``removed``, or a row ``removed``."""
    if entry.entity == "new_row":
        return "added"
    if entry.entity == "member":
        return entry.change
    if entry.entity == "removed_row":
        return "removed"
    if value_of(entry, start) is None:
        return "cleared"
    rows, step, _ = _place(entry)
    if entry.entity == "field" and step is None and not _present(start.sources.get(entry.source), rows):
        return "added"
    return "set"


def _place(entry: Entry) -> tuple[list, Any, tuple[str, ...]]:
    """The list a change lands in, the path step naming its row, and the field it changes: a field reached through a
    row selector or index (``notes.notes[id=x].pinned``) is the field of a row in that list, as a row entry names it.
    """
    steps = list(desktop_spec.keys_of(entry)) if entry.source in DESKTOP_SOURCES else path_steps(entry.path)
    if entry.entity != "field":
        return steps, None, (entry.field,) if entry.field else ()
    at = next((i for i in reversed(range(len(steps))) if isinstance(steps[i], tuple) or steps[i].isdigit()), None)
    if at is None:
        return steps, None, ()
    step = steps[at]
    return [*steps[:at], step[0]] if isinstance(step, tuple) else steps[:at], step, tuple(steps[at + 1 :])


@dataclass(frozen=True)
class Row:
    """A write the inventory's evidence names: in ``app``, a change of kind ``change`` to ``field`` of ``path`` (the
    list a row lives in, or a field's whole path) shows ``operation``; ``*`` stands for any one step."""

    app: str
    source: str
    path: tuple[str, ...]
    change: str
    field: tuple[str, ...]
    operation: Operation
    evidence: str


APPS, OS, FILES, GSETTINGS = "apps", "os", "files", "gsettings"
# a write an app makes alongside more than one operation (a rename and a move both rewrite a file's path): it never
# decides one, so a spec whose other entries agree keeps their operation
EITHER = "*"
# each row from the inventory cell's own evidence, its store write read at MobileGym 5fbd3f34be
OPERATIONS: tuple[Row, ...] = (
    Row("alipay", APPS, ("alipay", "chatHistory", ANY), "added", (), "communicate", "apps/Alipay/pages/ChatPage.tsx:79 sendChatMessage"),
    Row("alipay", APPS, ("alipay", "bankCards"), "added", (), "create", "apps/Alipay/pages/AddBankCardVerifyPage.tsx:114 addBankCard"),
    Row("alipay", APPS, ("alipay", "billSearchHistory"), "removed", (), "delete", "apps/Alipay/pages/BillSearchPage.tsx:309 clearBillSearchHistory (state.ts:532)"),
    Row("alipay", APPS, ("alipay", "transferRecords"), "set", ("note",), "edit", "apps/Alipay/pages/BillDetailPage.tsx:248 updateTransferRecord (state.ts:303)"),
    Row("alipay", APPS, ("alipay", "transferRecords"), "added", (), "transact", "apps/Alipay/pages/TransferAmountPage.tsx:93 recordTransfer (state.ts:232)"),
    Row("alipay", APPS, ("alipay", "balance", "total"), "set", (), "transact", "apps/Alipay/pages/TransferAmountPage.tsx:93 recordTransfer (state.ts:232)"),
    Row("alipay", APPS, ("alipay", "bankCards"), "set", ("available",), "transact", "apps/Alipay/pages/TransferAmountPage.tsx:93 recordTransfer (state.ts:232)"),
    Row("bilibili", APPS, ("bilibili", "user", "favoritesFolders"), "added", (), "create", "apps/Bilibili/pages/CreateFavFolderPage.tsx:19 createFavFolder"),
    Row("bilibili", APPS, ("bilibili", "user", "school"), "cleared", (), "delete", "apps/Bilibili/pages/SchoolInfoPage.tsx:49 updateUser"),
    Row("bilibili", APPS, ("bilibili", "user", "enrollmentYear"), "cleared", (), "delete", "apps/Bilibili/pages/SchoolInfoPage.tsx:49 updateUser"),
    Row("bilibili", APPS, ("bilibili", "user", "name"), "set", (), "edit", "apps/Bilibili/pages/ProfileEditNamePage.tsx:14 updateUser({name})"),
    Row("bilibili", APPS, ("bilibili", "user", "favoritesFolders", ANY, "videoIds"), "added", (), "organize", "apps/Bilibili/pages/VideoDetailPage.tsx:486 toggleFav (state.ts:211)"),
    Row("bilibili", APPS, ("bilibili", "user", "favoritesFolders", ANY, "videoIds"), "removed", (), "organize", "apps/Bilibili/pages/VideoDetailPage.tsx:486 toggleFav (state.ts:211)"),
    Row("bilibili", APPS, ("bilibili", "user", "followingList"), "added", (), "social", "apps/Bilibili/pages/UserProfilePage.tsx:93 toggleFollow (state.ts:107)"),
    Row("bilibili", APPS, ("bilibili", "user", "following"), "set", (), "social", "apps/Bilibili/pages/UserProfilePage.tsx:93 toggleFollow (state.ts:107)"),
    Row("browser", APPS, ("browser", "tabs"), "added", (), "create", "system/Browser/BrowserApp.tsx:244 addTab"),
    Row("browser", APPS, ("browser", "activeTabId"), "set", (), "create", "system/Browser/BrowserApp.tsx:244 addTab"),
    Row("calendar", APPS, ("calendar", "events"), "added", (), "create", "system/Calendar/pages/CalendarNewEventPage.tsx:210 createEvent"),
    Row("calendar", APPS, ("calendar", "events"), "set", (ANY,), "edit", "system/Calendar/pages/CalendarNewEventPage.tsx:211 updateEvent (state.ts:61)"),
    Row("clock", APPS, ("clock", "alarms"), "added", (), "create", "system/Clock/ClockApp.tsx:156 saveAlarm"),
    Row("clock", APPS, ("clock", "alarms"), "set", ("enabled",), "edit", "system/Clock/state.ts:57 toggleAlarm"),
    *(Row("clock", OS, ("services", "alarm_manager", "alarms", ANY) + (ANY,) * n, c, (), EITHER,
          "system/Clock/state.ts:148 mirrors every alarm change to AlarmManagerService")
      for n in (0, 1) for c in ("added", "set", "cleared")),
    *(Row("clock", APPS, ("clock", "alarms"), "set", (f,), "edit", "system/Clock/ClockApp.tsx:156 saveAlarm (AlarmEditorSheet.tsx:86)")
      for f in ("hour", "minute", "note", "vibrate", "autoDelete", "repeat")),
    *(Row("clock", APPS, ("clock", "alarms", ANY, "repeat"), c, (), "edit", "system/Clock/ClockApp.tsx:325 the repeat picker")
      for c in ("added", "removed")),
    Row("contacts", OS, ("providers", "contacts", "contacts"), "added", (), "create", "system/Contacts/pages/NewContactPage.tsx:38 createContact"),
    Row("contacts", OS, ("providers", "contacts", "contacts"), "set", ("starred",), "organize", "system/Contacts/pages/ContactDetailPage.tsx:102 toggleStarred"),
    Row("file_manager", OS, ("fileSystem", "nodes"), "added", (), "create", "system/FileManager/pages/FolderPage.tsx:263 creates a folder"),
    Row("file_manager", OS, ("fileSystem", "nodes"), "set", ("name",), "edit", "system/FileManager/pages/FolderPage.tsx:242 moveNode renames (FileSystemService.ts:640)"),
    Row("file_manager", OS, ("fileSystem", "nodes"), "set", ("parentId",), "organize", "system/FileManager/utils/fileOperations.ts:17 moveNode moves (FileSystemService.ts:640)"),
    Row("file_manager", OS, ("fileSystem", "nodes"), "set", ("path",), EITHER, "os/FileSystemService.ts:640 moveNode rewrites path on a rename and a move"),
    Row("file_manager", OS, ("fileSystem", "nodes"), "set", ("modifiedAt",), EITHER, "os/FileSystemService.ts:640 moveNode stamps modifiedAt"),
    Row("gallery", OS, ("fileSystem", "nodes"), "set", ("name",), "edit", "system/Gallery/GalleryApp.tsx:1492 renames the photo file"),
    Row("gallery", OS, ("fileSystem", "nodes"), "set", ("path",), EITHER, "os/FileSystemService.ts:640 a rename rewrites path"),
    Row("gallery", OS, ("fileSystem", "nodes"), "set", ("modifiedAt",), EITHER, "os/FileSystemService.ts:640 a rename stamps modifiedAt"),
    *(Row("gallery", OS, ("providers", "media", "favorites"), c, (), "organize", "system/Gallery/GalleryApp.tsx:1552 toggles the favorite (MediaProvider.ts:149)")
      for c in ("added", "removed")),
    Row("notes", APPS, ("notes", "notes"), "added", (), "create", "system/Notes/pages/NoteEditorPage.tsx:182 addNote"),
    Row("notes", APPS, ("notes", "todos"), "added", (), "create", "system/Notes/state.ts:187 addTodo"),
    Row("notes", APPS, ("notes", "todos"), "set", ("completed",), "edit", "system/Notes/pages/TodoListPage.tsx:313 toggleTodo (state.ts:198)"),
    Row("notes", APPS, ("notes", "todos"), "set", ("text",), "edit", "system/Notes/state.ts:209 updateTodoText"),
    Row("notes", APPS, ("notes", "notes"), "set", ("title",), "edit", "system/Notes/pages/NoteEditorPage.tsx:188 updateNote"),
    Row("notes", APPS, ("notes", "notes"), "set", ("content",), "edit", "system/Notes/pages/NoteEditorPage.tsx:188 updateNote"),
    Row("notes", APPS, ("notes", "notes"), "set", ("pinned",), "organize", "system/Notes/pages/NotesListPage.tsx:268 updateNote({pinned})"),
    Row("notes", APPS, ("notes", "notes"), "set", ("trashedAt",), "delete", "system/Notes/pages/NotesListPage.tsx:282 sets trashedAt"),
    Row("railway12306", APPS, ("railway12306", "passengers"), "added", (), "create", "apps/Railway12306/pages/AddPassengerPage.tsx:91"),
    Row("railway12306", APPS, ("railway12306", "orders"), "set", ("status",), "transact", "apps/Railway12306/pages/PaymentPlatformPage.tsx:34 pending to completed"),
    Row("railway12306", APPS, ("railway12306", "orders", ANY, "tickets"), "set", ("seatNo",), "transact", "apps/Railway12306/pages/PaymentPlatformPage.tsx:35 fills empty seatNo"),
    Row("redbook", APPS, ("redbook", "chats", ANY, "messages"), "added", (), "communicate", "apps/RedBook/pages/ChatPage.tsx:124 sendMessage (state.ts:236)"),
    *(Row("redbook", APPS, ("redbook", "chats"), "set", (f,), EITHER, "apps/RedBook/state.ts:236 sendMessage stamps the chat")
      for f in ("lastMessage", "lastTime")),
    Row("redbook", APPS, ("redbook", "notes", ANY), "added", (), "create", "apps/RedBook/pages/publish/PublishTextFinalPage.tsx:17 addNote (state.ts:213)"),
    Row("redbook", APPS, ("redbook", "notes", ANY, ANY), "added", (), "create", "apps/RedBook/pages/publish/PublishTextFinalPage.tsx:17 addNote (state.ts:213)"),
    Row("redbook", APPS, ("redbook", "user", "publishedNoteIds"), "added", (), "create", "apps/RedBook/state.ts:213 addNote"),
    Row("redbook", APPS, ("redbook", "searchHistory"), "removed", (), "delete", "apps/RedBook/pages/SearchPage.tsx:239 (state.ts:304)"),
    Row("redbook", APPS, ("redbook", "user", "gender"), "set", (), "edit", "apps/RedBook/pages/EditProfilePage.tsx:176 updateUser"),
    *(Row("redbook", APPS, ("redbook", "user", "collectedNotes"), c, (), "organize", "apps/RedBook/pages/DetailPage.tsx:722 toggleCollect")
      for c in ("added", "removed")),
    Row("redbook", APPS, ("redbook", "user", "likedNotes"), "added", (), "social", "apps/RedBook/pages/DetailPage.tsx:706 toggleLike"),
    Row("redbook", APPS, ("redbook", "user", "followingIds"), "added", (), "social", "apps/RedBook/pages/DetailPage.tsx:319 followUser (state.ts:197)"),
    Row("reddit", APPS, ("reddit", "chatThreads", ANY), "added", (), "communicate", "apps/Reddit/pages/ChatThreadPage.tsx:102 sendChatMessage (state.ts:380)"),
    Row("reddit", APPS, ("reddit", "posts", ANY), "added", (), "create", "apps/Reddit/pages/CreatePage.tsx:234 createPost (state.ts:279)"),
    Row("reddit", APPS, ("reddit", "posts", ANY, ANY), "added", (), "create", "apps/Reddit/pages/CreatePage.tsx:234 createPost (state.ts:279)"),
    Row("reddit", APPS, ("reddit", "user", "postIds"), "added", (), "create", "apps/Reddit/state.ts:279 createPost"),
    Row("reddit", APPS, ("reddit", "comments", ANY), "cleared", (), "delete", "apps/Reddit/pages/PostCommentsPage.tsx:791 deleteOwnComment (state.ts:223)"),
    Row("reddit", APPS, ("reddit", "user", "commentIds"), "removed", (), "delete", "apps/Reddit/state.ts:223 deleteOwnComment"),
    Row("reddit", APPS, ("reddit", "user", "commentVotes", ANY), "cleared", (), "delete", "apps/Reddit/state.ts:223 deleteOwnComment"),
    Row("reddit", APPS, ("reddit", "comments", ANY, "body"), "set", (), "edit", "apps/Reddit/pages/CommentEditPage.tsx:50 editComment (state.ts:209)"),
    *(Row("reddit", APPS, ("reddit", "user", "postVotes", ANY), c, (), "social", "apps/Reddit/pages/HomePage.tsx:210 votePost (state.ts:132)")
      for c in ("added", "set", "cleared")),
    *(Row("settings", OS, path, c, (), "settings", "system/Settings/components/SwitchPreference.tsx:27 routeSetPreference (os/managers/registry.ts:442)")
      for path in (("preferences", ANY), ("settings", "global", ANY), ("settings", "system", ANY), ("hardware", ANY, ANY))
      for c in ("added", "set")),
    Row("sms", OS, ("providers", "sms", "messagesByConversationId", ANY), "added", (), "communicate", "system/Sms/components/ConversationDetailPage.tsx:97 sendMessage"),
    Row("sms", OS, ("providers", "sms", "conversations"), "added", (), "create", "system/Sms/components/NewMessagePage.tsx:109"),
    Row("sms", OS, ("providers", "sms", "messagesByConversationId", ANY), "cleared", (), "delete", "system/Sms/components/ConversationListPage.tsx:182 deleteConversation"),
    Row("sms", OS, ("providers", "sms", "conversations"), "set", ("isPinned",), "organize", "system/Sms/components/ConversationListPage.tsx:193 pinConversation"),
    Row("spotify", APPS, ("spotify", "customPlaylists"), "added", (), "create", "apps/Spotify/pages/CreatePage.tsx:46 createPlaylist"),
    Row("spotify", APPS, ("spotify", "customPlaylists", ANY, "trackIds"), "removed", (), "delete", "apps/Spotify/pages/PlaylistPage.tsx:497"),
    Row("spotify", APPS, ("spotify", "customPlaylists", ANY, "trackIds"), "added", (), "organize", "apps/Spotify/components/AddToPlaylistSheet.tsx:91"),
    *(Row("spotify", APPS, ("spotify", "followedArtists"), c, (), "social", "apps/Spotify/pages/ArtistPage.tsx:260 toggleFollowArtist")
      for c in ("added", "removed")),
    Row("tencent_meeting", APPS, ("tencent_meeting", "activeMeeting", "chatMessages"), "added", (), "communicate", "apps/TencentMeeting/pages/MeetingPage.tsx:136 sendChatMessage (state.ts:407)"),
    Row("tencent_meeting", APPS, ("tencent_meeting", "scheduledMeetings"), "set", ("status",), "delete", "apps/TencentMeeting/pages/MeetingDetailPage.tsx:34 status cancelled (state.ts:455)"),
    *(Row("tencent_meeting", APPS, ("tencent_meeting", "scheduledMeetings"), "set", f, "edit", "apps/TencentMeeting/pages/EditMeetingPage.tsx:517 updateScheduledMeeting (state.ts:463)")
      for f in (("title",), ("note",), ("startTime",), ("duration",), ("timezone",), ("repeatType",), ("invitees",), ("settings",), ("settings", ANY))),
    Row("weather", APPS, ("weather", "savedCities"), "added", (), "create", "apps/Weather/pages/WeatherCityPreviewPage.tsx:169 upsertSavedCity"),
    Row("weather", APPS, ("weather", "selectedCityId"), "set", (), EITHER, "apps/Weather/pages/WeatherCityPreviewPage.tsx:169 selects the added city"),
    Row("weather", APPS, ("weather", "bundlesByCityId", ANY), "added", (), EITHER, "apps/Weather/pages/WeatherCityPreviewPage.tsx:169 caches the city's weather"),
    Row("weather", APPS, ("weather", "searchHistory"), "removed", (), "delete", "apps/Weather/pages/WeatherCitySearchPage.tsx:88 (weatherStore.ts:229)"),
    Row("wechat", APPS, ("wechat", "chats", ANY, "messages"), "added", (), "communicate", "apps/Wechat/pages/chat/ChatDetail.tsx:259 (state.ts:92)"),
    Row("wechat", APPS, ("wechat", "user", "addresses"), "added", (), "create", "apps/Wechat/pages/me/general/Address.tsx:71 addAddress"),
    Row("wechat", APPS, ("wechat", "user", "name"), "set", (), "edit", "apps/Wechat/pages/me/profile/Name.tsx:27 updateUser"),
    Row("wechat", APPS, ("wechat", "chats"), "set", ("isSticky",), "organize", "apps/Wechat/pages/chat/ChatInfo.tsx:34 (state.ts:513)"),
    Row("wechat_reading", APPS, ("wechat_reading", "shelf"), "added", (), "create", "apps/WechatReading/pages/BookDetailPage.tsx:233 addToBookshelf (state.ts:149)"),
    *(Row("wechat_reading", APPS, ("wechat_reading", "bookProgress") + (ANY,) * n, "added", (), "create", "apps/WechatReading/state.ts:149 addToBookshelf seeds bookProgress")
      for n in (1, 2)),
    Row("wechat_reading", APPS, ("wechat_reading", "user", "name"), "set", (), "edit", "apps/WechatReading/pages/EditProfilePage.tsx:15 updateUserProfile"),
    Row("wechat_reading", APPS, ("wechat_reading", "shelf"), "set", ("isPrivate",), "organize", "apps/WechatReading/pages/BookshelfPage.tsx:310"),
    Row("wechat_reading", APPS, ("wechat_reading", "user", "following"), "added", (), "social", "apps/WechatReading/pages/UserProfilePage.tsx:102 toggleFollow (state.ts:220)"),
    Row("x", APPS, ("x", "conversations", ANY, "messages"), "added", (), "communicate", "apps/X/pages/ChatPage.tsx:62 (state.ts:152)"),
    Row("x", APPS, ("x", "conversations"), "set", ("lastMessageId",), EITHER, "apps/X/state.ts:152 a sent message stamps its conversation"),
    *(Row("x", APPS, ("x", "posts") + (ANY,) * n, "added", (), "create", "apps/X/pages/ComposePage.tsx:37 addPost (state.ts:115)") for n in (1, 2)),
    Row("x", APPS, ("x", "user", "postIds"), "added", (), "create", "apps/X/state.ts:115 addPost"),
    Row("x", APPS, ("x", "user", "likedPostIds"), "added", (), "social", "apps/X/components/XPostActionBar.tsx:107 toggleLike"),
    *(Row("text_editor", FILES, (ANY,), c, (), "edit", "inventory/desktop.json text_editor edit: type, then Ctrl+S; LIN-3989 r4 gedit-append-save, gedit-replace-save")
      for c in ("added", "removed")),
    Row("text_editor", GSETTINGS, ("org.gnome.gedit.preferences.editor", "background-pattern"), "set", (), "settings", "inventory/desktop.json text_editor settings: Preferences > grid pattern; LIN-3989 r4 gedit-grid-pref"),
)  # fmt: skip
# an app's spec whose required entries show these operations together is one task of the named one
COMBINED: dict[tuple[str, frozenset[str]], Operation] = {
    (
        "sms",
        frozenset({"create", "communicate"}),
    ): "create",  # NewMessagePage.tsx:109: a new conversation and its first message
    ("reddit", frozenset({"create", "social"})): "create",  # state.ts:279: createPost upvotes the new post
}
# the inventory's cells no table row classifies, and why: a row removed from a list has no spec entity (``member``
# adds or removes a value of a flat list), and a settings cell is the settings rule's
WITHOUT_ROWS: dict[str, str] = {
    **{
        f"mobilegym/{a}/{a}/delete": "removes a row from a list; its rows come in a change after #300's removed_row"
        for a in ("calendar", "clock", "file_manager", "gallery", "wechat")
    },
}


def shape(entry: Entry, start: Bundle) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """The list an entry's change lands in, its change kind and the field it changes: ``notes.notes[id=x].pinned`` is
    ((notes, notes), set, (pinned,)); a new row's fields are left out, since adding the row is the change."""
    rows, _, field = _place(entry)
    return _wildcard(rows), change_kind(entry, start), () if entry.entity == "new_row" else field


def operation_of(spec: Spec, start: Bundle) -> Operation | None:
    """The operation every required entry's write shows by ``OPERATIONS`` (or a ``COMBINED`` set of them), or None;
    every change under an app's ``settings`` is ``settings``."""

    def shown(e: Entry) -> str | None:
        if e.source == "apps" and workflow_steps(e.path)[1:2] == ("settings",):
            return "settings"
        path, change, field = shape(e, start)
        return next((r.operation for r in OPERATIONS if r.app == spec.app and r.source == e.source
                     and r.change == change and _fits(r.path, path) and _fits(r.field, field)), None)  # fmt: skip

    found = {shown(e) for e in spec.required()} - {EITHER} or {EITHER}
    if found == {EITHER}:
        return None
    return found.pop() if len(found) == 1 else COMBINED.get((spec.app, frozenset(found)))


def _fits(pattern: tuple[str, ...], steps: tuple[str, ...]) -> bool:
    return len(pattern) == len(steps) and all(p in (ANY, s) for p, s in zip(pattern, steps, strict=True))


def _walk(root: Any, steps: list) -> Any:
    for part in steps:
        root = resolve(root, f"{part[0]}[{part[1]}={part[2]}]" if isinstance(part, tuple) else json.dumps([part]))
    return root


def _present(root: Any, steps: list) -> bool:
    """Whether the start holds ``steps``' last key, set to anything: a field it lacks is added."""
    parent, last = _walk(root, steps[:-1]), steps[-1] if steps else None
    if isinstance(last, tuple):
        return _walk(parent, [last]) is not None
    return isinstance(parent, dict) and last in parent or isinstance(parent, list) and str(last).isdigit()


@dataclass(frozen=True)
class Key:
    signature: ChangeSignature
    instance: str
    operation: str
    body: dict

    @property
    def short(self) -> tuple[str, str]:
        """The signature's and the instance's 12-hex prefixes, as an emitted record's id carries them."""
        return self.signature.removeprefix("sha256:")[:12], self.instance.removeprefix("sha256:")[:12]


def key(spec: Spec, cell: Cell, reset: dict | None, start: Bundle, end: Bundle) -> Key:
    """``end`` is the explorer's: a desktop document a required member changes is checked as its end sequence."""
    operation = operation_of(spec, start) or UNCLASSIFIED
    required = spec.required()
    places = [(e, *_place(e)) for e in required]
    workflow = [[e.source, _role(e, rows), field, change_kind(e, start)] for e, rows, _, field in places]
    signature = {"family": cell.family, "app": spec.app, "operation": operation, "kind": cell.kind,
                 "entries": sorted(workflow, key=_canonical)}  # fmt: skip
    documents = snapshot_diff.state(end.sources) if any(e.source == FILES for e in required) else {}
    concrete = [[e.source, rows, _row(e, step, rows, start, spec.actor), field, change_kind(e, start),
                 value_of(e, start), *_sequence(e, rows, documents)] for e, rows, step, field in places]  # fmt: skip
    instance = {"signature": signature, "entries": sorted(concrete, key=_canonical), "reset": reset or {}}
    return Key(ChangeSignature(_digest(signature)), _digest(instance), operation, {"signature": signature,
               "instance": instance})  # fmt: skip


def _role(entry: Entry, rows: list) -> tuple[str, ...]:
    """A file by its kind (``*.txt``), since which document a task edits is part of the task, not of the workflow."""
    if entry.source == FILES:
        return (ANY + PurePosixPath(str(rows[-1])).suffix.lower(),)
    return _wildcard(rows)


def _sequence(entry: Entry, rows: list, documents: dict) -> list:
    """A document's end sequence, which the desktop verifier checks whole (``desktop_spec.compile``)."""
    if entry.source != FILES or entry.entity != "member":
        return []
    return [snapshot_diff.resolve(documents.get(FILES), rows)]


def _row(entry: Entry, step: Any, rows: list, start: Bundle, actor: dict) -> str | None:
    """The identity of the row a change lands on, as the compiler finds it (its id, else its position), however the
    spec names the row: by a row entry's key, or by a selector or index in a field's path."""
    if entry.entity in ("row", "removed_row"):
        found, listed = row_of(entry, start, actor)
    elif step is None:
        return None
    else:
        listed = _walk(start.sources.get(entry.source), rows)
        if not isinstance(listed, list):
            return str(step)
        hits = [r for r in listed if isinstance(r, dict) and str(r.get(step[1])) == step[2]] if isinstance(step, tuple) \
            else listed[int(step) : int(step) + 1]  # fmt: skip
        if len(hits) != 1:
            return str(step)
        found = hits[0]
    return identity(found) or f"[{listed.index(found)}]"


@dataclass
class Held:
    candidate: str
    signature: str
    instance: str
    status: Literal["pending", "accepted"]


class Index:
    """The signatures and instances held by pending and accepted candidates; a candidate not in it holds none."""

    def __init__(self, held: Iterable[Held] = ()):
        self.held = {h.candidate: h for h in held}

    def check(self, candidate: str, k: Key, *, accepted_only: bool = False) -> Verdict | None:
        others = [h for c, h in self.held.items() if c != candidate and (h.status == "accepted" or not accepted_only)]
        if any(h.instance == k.instance for h in others):
            return "duplicate"
        if sum(h.signature == k.signature for h in others) >= MAX_INSTANCES:
            return "instance_cap"
        return None

    def claim(self, candidate: str, k: Key) -> None:
        self.held[candidate] = Held(candidate, k.signature, k.instance, "pending")

    def accept(self, candidate: str) -> None:
        self.held[candidate].status = "accepted"

    def release(self, candidate: str) -> None:
        self.held.pop(candidate, None)


def _digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(_canonical(value).encode()).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
