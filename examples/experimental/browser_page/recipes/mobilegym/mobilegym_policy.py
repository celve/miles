"""MobileGym's GenericAgentV2 policy side, without I/O: its prompt, its reply parser and its action resolution.

Ported from MobileGym at the template's pin (``bench_env/agent/generic_v2.py``, ``bench_env/agent/base.py``,
``bench_env/env/mobile_gym.py`` and ``Controller.run`` in ``bench_env/runner/base.py``); ``parity/make_golden.py``
records MobileGym's own answers on a corpus and the CPU tests check this module reproduces them.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

# bench_env's MobileGymEnv defaults, which the RL cookbook keeps: a 1080x2400 phone at DPR 3, a 0-1000 grid
PHYSICAL_SIZE = (1080, 2400)
DEVICE_SCALE_FACTOR = 3.0
VIEWPORT_SIZE = (360, 800)
LOOP_THRESHOLD = 8

SYSTEM_PROMPT = """你是一个手机 GUI-Agent 操作专家。你需要根据用户下发的任务、手机屏幕截图以及历史操作记录，分析当前界面并输出一个动作来与手机交互，从而完成任务。

坐标系：左上角为原点，x 向右，y 向下，取值范围均为 0-1000（归一化坐标）。

可用动作（JSON 格式）：

1. 点击：{"action": "CLICK", "point": [x, y]}
2. 双击：{"action": "DOUBLE_TAP", "point": [x, y]}
3. 长按：{"action": "LONGPRESS", "point": [x, y]}
4. 输入：{"action": "TYPE", "value": "文本内容"}  // 可选 "point": [x, y] 指定输入位置；可选 "clear": true 先清空输入框再输入（默认追加到已有文本后面）
5. 滑动：{"action": "SWIPE", "point1": [x1, y1], "point2": [x2, y2]}
6. 拖拽：{"action": "DRAG", "point1": [x1, y1], "point2": [x2, y2]}  // 按住起点拖动到终点
7. 返回：{"action": "BACK"}
8. 回到桌面：{"action": "HOME"}
9. 打开最近任务：{"action": "RECENT"}
10. 输入回车：{"action": "ENTER"}
11. 等待：{"action": "WAIT", "value": 秒数}
12. 打开应用：{"action": "AWAKE", "value": "应用名称"}
13. 提交答案：{"action": "ANSWER", "value": "纯答案文本"}
14. 任务完成：{"action": "COMPLETE", "return": "完成说明"} // 所有任务完成后使用，给出简短的说明
15. 中止任务：{"action": "ABORT", "value": "中止原因"}  // 任务无法完成时使用，需要说明原因


你必须按以下格式输出：

<THINK>
在这里描述你对当前屏幕的理解、分析和决策过程。
包括：
1. 当前屏幕显示的内容是什么
2. 为了完成任务，下一步应该做什么
3. 具体要点击/操作哪个元素
</THINK>
<ANSWER>
{
  "action": "动作类型",
  // 根据动作类型填写相应参数
}
</ANSWER>


要求：
- 坐标必须为数字，范围 0-1000
- JSON 必须是有效格式
- 仔细观察屏幕截图，根据视觉信息做出判断
- 需要回答问题时，必须使用 ANSWER 提交答案
- COMPLETE 只用于结束任务，需要在执行完任务后使用
"""

APP_NAME_MAP = {
    "设置": "settings",
    "Settings": "settings",
    "相册": "gallery",
    "Gallery": "gallery",
    "文件": "file_manager",
    "文件管理": "file_manager",
    "File Manager": "file_manager",
    "计算器": "calculator",
    "Calculator": "calculator",
    "计算器2": "calculator2",
    "时钟": "clock",
    "Clock": "clock",
    "通讯录": "contacts",
    "联系人": "contacts",
    "Contacts": "contacts",
    "笔记": "notes",
    "备忘录": "notes",
    "Notes": "notes",
    "指南针": "compass",
    "Compass": "compass",
    "电话": "phone",
    "Phone": "phone",
    "浏览器": "browser",
    "Browser": "browser",
    "相机": "camera",
    "Camera": "camera",
    "微信": "wechat",
    "WeChat": "wechat",
    "天气": "weather",
    "Weather": "weather",
    "微信读书": "wechat_reading",
    "WeChat Reading": "wechat_reading",
    "哔哩哔哩": "bilibili",
    "B站": "bilibili",
    "Bilibili": "bilibili",
    "腾讯会议": "tencent_meeting",
    "Tencent Meeting": "tencent_meeting",
    "QQ音乐": "qqmusic",
    "QQMusic": "qqmusic",
    "QQ Music": "qqmusic",
    "支付宝": "alipay",
    "Alipay": "alipay",
    "地图": "map",
    "Map": "map",
    "谷歌地图": "map",
    "Google Maps": "map",
    "小红书": "redbook",
    "RedNote": "redbook",
    "Spotify": "spotify",
    "X": "x",
    "Twitter": "x",
    "Reddit": "reddit",
    "短信": "sms",
    "SMS": "sms",
    "日历": "calendar",
    "Calendar": "calendar",
    "主题商店": "theme_store",
    "Theme Store": "theme_store",
    "铁路12306": "railway12306",
    "12306": "railway12306",
    "eBay": "ebay",
    "Ebay": "ebay",
    "答题卡": "answer_sheet",
    "Answer Sheet": "answer_sheet",
    "AnswerSheet": "answer_sheet",
}
_KNOWN_APP_IDS = frozenset(APP_NAME_MAP.values())

# GenericAgentV2.ACTION_MAP: the name the model writes -> (bench_env ActionType, its data from the parsed JSON)
_ACTION_MAP = {
    "CLICK": ("CLICK", lambda p: {"point": p.get("point")}),
    "TAP": ("CLICK", lambda p: {"point": p.get("point")}),
    "DOUBLE_TAP": ("DOUBLE_TAP", lambda p: {"point": p.get("point")}),
    "DOUBLETAP": ("DOUBLE_TAP", lambda p: {"point": p.get("point")}),
    "LONGPRESS": ("LONG_PRESS", lambda p: {"point": p.get("point")}),
    "LONG_PRESS": ("LONG_PRESS", lambda p: {"point": p.get("point")}),
    "TYPE": (
        "TYPE",
        lambda p: {
            "value": p.get("value", p.get("text", "")),
            "point": p.get("point"),
            "clear": p.get("clear", False),
        },
    ),
    "SLIDE": ("SWIPE", lambda p: {"point1": p.get("point1", p.get("start")), "point2": p.get("point2", p.get("end"))}),
    "SWIPE": ("SWIPE", lambda p: {"point1": p.get("point1", p.get("start")), "point2": p.get("point2", p.get("end"))}),
    "DRAG": ("DRAG", lambda p: {"point1": p.get("point1", p.get("start")), "point2": p.get("point2", p.get("end"))}),
    "BACK": ("BACK", lambda p: {}),
    "HOME": ("HOME", lambda p: {}),
    "RECENT": ("RECENT", lambda p: {}),
    "ENTER": ("ENTER", lambda p: {}),
    "WAIT": ("WAIT", lambda p: {"value": float(p.get("value", p.get("duration", 1.0)))}),
    "AWAKE": ("AWAKE", lambda p: {"value": p.get("value", p.get("app", ""))}),
    "LAUNCH": ("AWAKE", lambda p: {"value": p.get("value", p.get("app", ""))}),
    "ANSWER": ("ANSWER", lambda p: {"value": p.get("value", p.get("text", ""))}),
    "COMPLETE": ("COMPLETE", lambda p: {"return": p.get("return", p.get("message", ""))}),
    "FINISH": ("COMPLETE", lambda p: {"return": p.get("return", p.get("message", ""))}),
    "ABORT": ("ABORT", lambda p: {"value": p.get("value", p.get("reason", ""))}),
}

POINT_ACTIONS = ("CLICK", "DOUBLE_TAP", "LONG_PRESS")
TWO_POINT_ACTIONS = ("SWIPE", "DRAG")
# the handlers that return no StepResult, which MobileGymEnv.step follows with its jittered delay
PHYSICAL_ACTIONS = (
    *POINT_ACTIONS,
    "TYPE",
    *TWO_POINT_ACTIONS,
    "BACK",
    "HOME",
    "RECENT",
    "ENTER",
    "WAIT",
    "AWAKE",
    "NOOP",
)


@dataclass(frozen=True)
class MobileAction:
    """A bench_env ``Action``: its ``ActionType`` name and data, as ``BaseAgent.parse_action`` builds them."""

    type: str
    data: dict = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        """``_action_fingerprint``: the loop detector's key, which ignores a WAIT's duration."""
        data = {k: v for k, v in self.data.items() if k != "value"} if self.type == "WAIT" else self.data
        return f"{self.type}|{json.dumps(data, sort_keys=True, ensure_ascii=False)}"


class FormatError(ValueError):
    """What bench_env's runner scores as FORMAT_ERROR: an action whose data the environment cannot read."""


def user_text(step: int, task: str) -> str:
    """The text of the user turn at *step* (0-based): the task first, then ``[Step n]``."""
    return f"[任务]\n{task}" if step == 0 else f"[Step {step + 1}]"


def parse_reply(text: str) -> MobileAction:
    """``GenericAgentV2.parse_response``: a reply it cannot read is an ABORT, an unknown action a NOOP.

    Raises ``FormatError`` where MobileGym's parser raises (a WAIT whose value is not a number), which its runner
    counts as an infrastructure error; here it is the policy's format error.
    """
    raw = str(text or "").strip()
    if not raw:
        return MobileAction("ABORT", {"value": "empty_response"})
    answer = _tag(raw, "answer") or raw
    parsed: Any = None
    try:
        parsed = json.loads(answer)
    except Exception:
        extracted = _first_json(answer)
        if extracted:
            try:
                parsed = json.loads(extracted)
            except Exception:
                pass
    if not isinstance(parsed, dict):
        return MobileAction("ABORT", {"value": "invalid_json"})
    name = str(parsed.get("action") or parsed.get("action_type") or "").strip().upper()
    if name not in _ACTION_MAP:
        return MobileAction("NOOP", {"unknown_action": name})
    action_type, data_fn = _ACTION_MAP[name]
    try:
        data = data_fn(parsed)
    except (ValueError, TypeError) as e:
        raise FormatError(f"{name}: {e}") from e
    return MobileAction(action_type, {k: v for k, v in data.items() if v is not None})


def to_physical(point: Any) -> tuple[float, float]:
    """``MobileGymEnv._parse_point`` on the 0-1000 grid, clamped to the screen.

    A missing point is physical (500, 500), unscaled and unclamped, as MobileGym returns it."""
    if point is None:
        return 500.0, 500.0
    if not (isinstance(point, (list, tuple)) and len(point) >= 2):
        raise FormatError(f"Invalid point format: {point}")
    try:
        x, y = float(point[0]), float(point[1])
    except (ValueError, TypeError) as e:
        raise FormatError(f"Invalid point: {point}") from e
    width, height = PHYSICAL_SIZE
    x = x / 1000.0 * width
    y = y / 1000.0 * height
    return max(0.0, min(float(width - 1), x)), max(0.0, min(float(height - 1), y))


def to_css(x: float, y: float) -> tuple[float, float]:
    """``MobileGymEnv._p2c``: physical pixels to the viewport's CSS pixels."""
    width, height = PHYSICAL_SIZE
    view_width, view_height = VIEWPORT_SIZE
    return x / max(1.0, float(width)) * float(view_width), y / max(1.0, float(height)) * float(view_height)


def check_points(action: MobileAction) -> None:
    """Raise ``FormatError`` where ``MobileGymEnv.step`` would raise reading the action's points."""
    if action.type in POINT_ACTIONS or (action.type == "TYPE" and action.data.get("point")):
        to_physical(action.data.get("point"))
    elif action.type in TWO_POINT_ACTIONS:
        to_physical(action.data.get("point1"))
        to_physical(action.data.get("point2"))


def app_id(name: str) -> str | None:
    """``MobileGymEnv._open_app``'s name resolution; None is an app it skips."""
    if name in APP_NAME_MAP:
        return APP_NAME_MAP[name]
    if name.lower() in _KNOWN_APP_IDS:
        return name.lower()
    return None


def _tag(text: str, name: str) -> str:
    match = re.search(rf"<{name}>(.*?)</{name}>", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _first_json(text: str) -> str | None:
    """``GenericAgentV2._extract_first_json``: the first balanced ``{...}``, string-aware."""
    start = text.find("{")
    if start < 0:
        return None
    in_str = esc = False
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None
