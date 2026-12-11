import pytest
from examples.experimental.pillar1.actions import (
    Click,
    Done,
    Drag,
    FormatError,
    Key,
    Scroll,
    Type,
    Wait,
    describe,
    parse,
    xdotool_argv,
)

SCREEN = (1920, 1080)


@pytest.mark.parametrize(
    ("reply", "action"),
    [
        ("I will open the menu.\nAction: click(x=640, y=360)", Click(640, 360)),
        ("Action: click(812, 94, button='right', count=2)", Click(812, 94, "right", 2)),
        ('Action: click(x=10.4, y=1079, button="middle", count=3)', Click(10, 1079, "middle", 3)),
        ("Action: drag(x1=100, y1=200, x2=400, y2=210)", Drag(100, 200, 400, 210)),
        ("Action: scroll(x=640, y=500, dy=5)", Scroll(640, 500, 0, 5)),
        ("Action: scroll(640, 500, -3, -25)", Scroll(640, 500, -3, -25)),
        ('Action: type(text="nature ambience")', Type("nature ambience")),
        ("Action: type('读书笔记')", Type("读书笔记")),
        ('Action: key(keys="Ctrl+L")', Key("ctrl+l")),
        ('Action: key(keys="ctrl + shift + T")', Key("ctrl+shift+T")),
        ("Action: key(keys=' enter ')", Key("Return")),
        ('Action: key("shift+A")', Key("shift+A")),
        ("Action: wait(seconds=2)", Wait(2)),
        ("Action: wait(0.5)", Wait(0.5)),
        ('Action: done(answer="47")', Done("47")),
        ("Action: done()", Done(None)),
        ("**Action:** `click(x=1, y=2)`", Click(1, 2)),
        ("<think>Action: click(x=1, y=1)</think>\nAction: done()", Done(None)),
        ("thinking without its opening tag\nAction: key('Return')\n</think>\nAction: wait(1)", Wait(1)),
    ],
)
def test_every_action_parses(reply, action):
    assert parse(reply, screen=SCREEN) == action


@pytest.mark.parametrize(
    "reply",
    [
        "I am done with the task.",
        "Action: click(x=1, y=2)\nAction: click(x=3, y=4)",
        "Action: navigate(url='http://localhost/')",
        "Action: bash(command='ls')",
        "Action: click(x=1, y=2",
        "Action: click(x=a, y=2)",
        "Action: click(*[1, 2])",
        "Action: click(**{'x': 1, 'y': 2})",
        "Action: click(x=1)",
        "Action: click(x=1, y=2, z=3)",
        "Action: click(x=1920, y=0)",
        "Action: click(x=-1, y=0)",
        "Action: click(x=True, y=0)",
        "Action: click(x=1, y=2, button='left2')",
        "Action: click(x=1, y=2, count=4)",
        "Action: click(x=1, y=2, count=1.0)",
        "Action: drag(x1=1, y1=2, x2=3, y2=1080)",
        "Action: scroll(x=1, y=2)",
        "Action: scroll(x=1, y=2, dy=26)",
        "Action: scroll(x=1, y=2, dy=1.5)",
        "Action: type(text='')",
        "Action: type(text=['ls', '-la'])",
        "Action: key(keys='ctrl++')",
        "Action: key(keys=['ctrl', 'l'])",
        "Action: key(keys='   ')",
        "Action: key(keys='ctrl+a Delete')",
        "Action: click(x=1, y=2, button=['left'])",
        "Action: click(x=1, y=2, x=3)",
        "Action: click(1, 2, x=3)",
        "Action: wait(seconds=" + "9" * 310 + ")",
        "Action: click(x=1e999, y=2)",
        "Action: click(x=1, \x00y=2)",
        "Action: wait(seconds=0)",
        "Action: wait(seconds=11)",
        "Action: done(answer=3)",
        "Action: os.system('ls')",
        "Action: click(x=__import__('os'), y=1)",
    ],
)
def test_malformed_output_is_a_format_failure(reply):
    with pytest.raises(FormatError):
        parse(reply, screen=SCREEN)


def test_grid_points_are_thousandths_of_the_screen():
    assert parse("Action: click(x=500, y=999)", screen=SCREEN, coordinates="grid1000") == Click(960, 1078)
    assert parse("Action: drag(0, 0, 999, 500)", screen=(576, 1280), coordinates="grid1000") == Drag(0, 0, 575, 640)
    with pytest.raises(FormatError):
        parse("Action: click(x=1000, y=0)", screen=SCREEN, coordinates="grid1000")


_ODD_VALUES = [
    None,
    True,
    -1,
    0,
    3,
    10**400,
    -(10**400),
    1e999,
    2.5,
    1j,
    "",
    " ",
    "left",
    "ctrl+l",
    b"x",
    [],
    ["l"],
    {},
    {"a": 1},
    (1, 2),
    {1},
]
_CALLS = {
    "click": ["x", "y", "button", "count"],
    "drag": ["x1", "y1", "x2", "y2"],
    "scroll": ["x", "y", "dx", "dy"],
    "type": ["text"],
    "key": ["keys"],
    "wait": ["seconds"],
    "done": ["answer"],
}
_GOOD = {
    "x": 5,
    "y": 5,
    "button": "left",
    "count": 1,
    "x1": 1,
    "y1": 1,
    "x2": 9,
    "y2": 9,
    "dx": 0,
    "dy": 1,
    "text": "a",
}
_GOOD |= {"keys": "Return", "seconds": 1, "answer": "a"}


@pytest.mark.parametrize("coordinates", ["pixel", "grid1000"])
@pytest.mark.parametrize("name", sorted(_CALLS))
def test_any_literal_in_any_argument_parses_or_is_a_format_failure(name, coordinates):
    for field in _CALLS[name]:
        for value in _ODD_VALUES:
            args = ", ".join(f"{f}={value!r}" if f == field else f"{f}={_GOOD[f]!r}" for f in _CALLS[name])
            try:
                parse(f"Action: {name}({args})", screen=SCREEN, coordinates=coordinates)
            except FormatError:
                pass


def test_pixel_points_are_checked_against_the_screen_the_model_saw():
    assert parse("Action: click(x=1279, y=1087)", screen=(1280, 1088)) == Click(1279, 1087)
    with pytest.raises(FormatError):
        parse("Action: click(x=1279, y=1088)", screen=(1280, 1088))


def test_actions_become_xdotool_input():
    assert xdotool_argv(Click(5, 6, "right", 2)) == [
        *("mousemove", "5", "6", "click", "--repeat", "2", "--delay", "80", "3"),
    ]
    assert xdotool_argv(Scroll(5, 6, dx=-2, dy=3)) == [
        *("mousemove", "5", "6", "click", "--repeat", "3", "--delay", "40", "5"),
        *("click", "--repeat", "2", "--delay", "40", "6"),
    ]
    assert xdotool_argv(Key("ctrl+l")) == ["key", "--delay", "80", "ctrl+l"]
    drag = xdotool_argv(Drag(0, 0, 100, 50))
    assert drag[:5] == ["mousemove", "0", "0", "mousedown", "1"]
    assert drag[-4:] == ["100", "50", "mouseup", "1"] and drag.count("mousemove") == 11
    for action in (Type("x"), Wait(1), Done()):
        with pytest.raises(ValueError):
            xdotool_argv(action)


def test_describe_writes_the_action_back_as_a_call():
    action = Click(5, 6, "left", 1)
    assert parse(f"Action: {describe(action)}", screen=SCREEN) == action
