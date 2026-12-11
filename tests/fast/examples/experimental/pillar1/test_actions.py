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
        "Action: click(x=1e999, y=2)",
        "Action: click(x=1, \x00y=2)",
        "Action: wait(seconds=0)",
        "Action: os.system('ls')",
        "Action: click(x=__import__('os'), y=1)",
    ],
)
def test_malformed_output_is_a_format_failure(reply):
    with pytest.raises(FormatError):
        parse(reply, screen=SCREEN)


def test_grid_points_are_thousandths_of_the_screen():
    assert parse("Action: click(x=500, y=999)", screen=SCREEN, coordinates="grid1000") == Click(960, 1078)
    assert parse("Action: drag(0, 0, 1000, 500)", screen=(576, 1280), coordinates="grid1000") == Drag(0, 0, 575, 640)
    with pytest.raises(FormatError):
        parse("Action: click(x=1001, y=0)", screen=SCREEN, coordinates="grid1000")


# What base Qwen3.8-27B wrote in LIN-3898's coordinates probe (softlash/LIN-3898 plans/coords), as the parser quoted it.
@pytest.mark.parametrize(
    ("call", "action"),
    [
        (" double_click(x=441, y=318)", Click(846, 343, count=2)),
        (" doubleClick(x=278, y=449)", Click(533, 484, count=2)),
        (" double-click(x=492, y=376)", Click(944, 406, count=2)),
        (" triple_click(x=546, y=398)", Click(1048, 429, count=3)),
        (" triple-click(x=852, y=204)", Click(1635, 220, count=3)),
        (" right_click(x=596, y=829)", Click(1144, 895, button="right")),
        (" right-click(x=359, y=472)", Click(689, 509, button="right")),
        (" rightclick(x=422, y=526)", Click(810, 568, button="right")),
        (" right click(x=936, y=560)", Click(1797, 604, button="right")),
        (' press("alt+f4")', Key("alt+F4")),
        (' press(keys="home")', Key("Home")),
        (" swipe(x=789, y=417, x2=213, y2=431)", Drag(1514, 450, 408, 465)),
        (" swipe(x=400, y=700, toX=150, y=700)", Drag(768, 756, 288, 756)),
        (" finish()", Done()),
        (" done", Done()),
        (" click(x=500, y=1000)", Click(960, 1079)),
        (" type(text=Chapter 1)", Type("Chapter 1")),
        (" type(text=Bellevue, WA)", Type("Bellevue, WA")),
        (" type(text=localhost:40058/dog-breeds/)", Type("localhost:40058/dog-breeds/")),
        (
            " done(answer=Aborted: the required terminal (x-terminal-emulator) is not installed)",
            Done("Aborted: the required terminal (x-terminal-emulator) is not installed"),
        ),
        (
            """ done(answer="The Bears' injury report is "Bears stick with Mitchell Trubisky" (NFL.com).")""",
            Done("""The Bears' injury report is "Bears stick with Mitchell Trubisky" (NFL.com)."""),
        ),
    ],
)
def test_what_the_model_wrote_for_one_of_the_seven_parses_as_it(call, action):
    assert parse(f"Action:{call}", screen=SCREEN, coordinates="grid1000") == action


_INVOICE = (
    "I can see the invoice draft is open in LibreOffice Writer. The table under INVOICE has Client Name, Client Email, "
    "Invoice Number, and Amount Due rows that need to be filled. Let me first check Thunderbird to get the client "
    "details from the Invoice Replies folder. Action: click(x=1460, y=41)"
)


# Whole replies from LIN-3898's refused-reply pass (softlash/LIN-3898 plans/coords/rawreply-21b1a34a5a.jsonl).
@pytest.mark.parametrize(
    ("reply", "action"),
    [
        ("Action: type(text=800000000000)", Type("800000000000")),
        ("Action: type(text=517204)", Type("517204")),
        ("Type 0 for X position and commit.\n\nAction: type(text=0)", Type("0")),
        ("click(x=882, y=88)", Click(1693, 95)),
    ],
)
def test_a_whole_reply_the_model_wrote_parses_as_its_one_action(reply, action):
    assert parse(reply, screen=SCREEN, coordinates="grid1000") == action


@pytest.mark.parametrize(
    ("reply", "action"),
    [
        (_INVOICE, Click(1460, 41)),
        ("Action: done(answer=3.50)", Done("3.50")),
        ('Action: type(text="Action: foo")', Type("Action: foo")),
        ('Action: type(text="Issue #5")', Type("Issue #5")),
        ("Action: type(text=Issue #5)", Type("Issue #5")),
    ],
)
def test_a_label_inside_a_line_a_number_as_text_and_a_literal_hash_parse(reply, action):
    assert parse(reply, screen=SCREEN) == action


@pytest.mark.parametrize(
    "reply",
    [
        "<tool_call>\n<function=computer_use>\n<parameter=action>\nclick\n</parameter>\n<parameter=x>\n428\n"
        "</parameter>\n<parameter=y>\n456\n</parameter>\n</function>\n</tool_call>",
        'Action: key(keys="home")\n\nAction: wait(seconds=1)\n\nAction: type(text="答题卡")\n\nAction: done(answer="5")\n',
        "Action: hold(x=500, y=500)",
        "Action: send([224])",
        'Action: switch_app(target="微信读书")',
        "Action: hover(x=185, y=101)",
        'Action: type(text="Sub MakeNotesHandout\\n    Dim oSF As Object\\n    Dim oF As New com.sun.star.beans',
        'Action: done(answer="I could not safely make all three requested changes.\n\nIn short: I stopped rather '
        "than alter the clean config. If you'd like, I can proceed with whichever of these you accept.\"",
        'Action: click(x=490, y=334, button="left", count=5)',
        "Action: drag(x=500, y=300, y2=800)",
        "Action: drag(x=500, y=500, dx=0, dy=-200)",
        "Action: click(x=1539, y=933)",
        "Action: type(text=True)",
        _INVOICE,
        "Action: click(1, 2)\nOr Action: click(3, 4)",
        "Or Action: click(3, 4)\nAction: click(1, 2)",
        "click(1, 2) # or click(3, 4)",
        "I will use the menu. Action: click(1, 2) # or click(3, 4)",
        "Action: click(x=1, y=2) # or click(3, 4)",
        'Action: type(text="a") # or type(text="b")',
        "I will open it. Action: click(x=1, y=2)\nThen Action: type(text=a)",
        "I will open it. Action: click(x=1, y=2). Next Action: click(x=3, y=4)",
        "click(x=1, y=2)\nThat should open the menu.",
        "I think so (maybe)",
    ],
)
def test_a_whole_reply_naming_no_one_action_stays_a_format_failure(reply):
    with pytest.raises(FormatError):
        parse(reply, screen=SCREEN, coordinates="grid1000")


@pytest.mark.parametrize(
    "call",
    [
        " swipe(x=500, y=500, dx=0, dy=1000)",
        " mouse_move(x=637, y=98)",
        " move(x=874, y=393)",
        " start_action(suffix='ift')",
        " await completion",
        ' refresh(app_name="com.tencent.mm")',
        " close()",
        " send",
        " click(x=1, y=2, shift=True)",
        " double_click(x=1, y=2, count=3)",
        " click(x=498, 342)",
        ' type(text="(let* ((orig (car (gimp-file-load RUN-NONINTERACTIVE \\',
        " press keys: ['Return']",
        " type(text=)",
        " click(1, 2)(3, 4)",
        " click(1, 2).unrecognized(3, 4)",
        " type(text=New York, text=Boston)",
        " type(text=New York) + type(text=Boston)",
        " type(text=Chicago) + type(text=Boston)",
        " type(text=Chicago, enter=True)",
        " done(answer=Paris, reason=unconfirmed)",
        ' done(answer="Paris", reason=unconfirmed")',
        " left_click(x=1, y=2, button='right')",
        ' type(text="New York", "Boston")',
        ' type(text=New York, "Boston")',
        ' done(answer="Paris", "Boston")',
        ' type(text="New York" or "Boston")',
        ' type(text="New York") Action: type(text="Boston")',
        ' type(text="New York") type(text="Boston")',
        ' done(answer="Paris") Action: type(text="Boston")',
        " type(text='New York') and then key(keys='Return')",
        """ done(answer="The Bears' injury report is "Bears stick with Mitchell Trubisky" (NFL.com).") Action: type(text="Boston")""",
        ' type(text="He said "hello" today") Action: type(text="Boston")',
        ' type(text="He said "hello" today") type(text="Boston")',
        " type(text=a () type(text=b))",
        " type(text=a () Action: press Return)",
        ' done(answer="Paris") thanks")',
    ],
)
def test_what_names_no_one_action_stays_a_format_failure(call):
    with pytest.raises(FormatError):
        parse(f"Action:{call}", screen=SCREEN, coordinates="grid1000")


@pytest.mark.parametrize(
    ("reply", "action"),
    [
        ("Action: drag(x=100, y=200, x=400, y=210)", Drag(100, 200, 400, 210)),
        ("Action: drag(start_x=100, start_y=200, end_x=400, end_y=210)", Drag(100, 200, 400, 210)),
        ("Action: drag(from_x=100, from_y=200, to_x=400, to_y=210)", Drag(100, 200, 400, 210)),
        ("Action: drag(x=100, y=200, x2=400, y2=210)", Drag(100, 200, 400, 210)),
        ("Action: scroll(x=1, y=2, dy=-300)", Scroll(1, 2, 0, -25)),
        ("Action: scroll(x=1, y=2, delta_y=3)", Scroll(1, 2, 0, 3)),
        ("Action: wait()", Wait(3.0)),
        ("Action: wait(seconds=30)", Wait(10.0)),
        ("Action: key(key='Return')", Key("Return")),
        ("Action: click(x=1, y=2, button='Right')", Click(1, 2, "right")),
        ("Action: right_click(x=1, y=2, button='Right')", Click(1, 2, "right")),
        ("Action: type(text=localhost:40129/x?a=1&b=2)", Type("localhost:40129/x?a=1&b=2")),
        ("Action: key(keys=ctrl+l)", Key("ctrl+l")),
        ("Action: done(answer=42)", Done("42")),
    ],
)
def test_other_spellings_of_the_same_arguments_parse(reply, action):
    assert parse(reply, screen=SCREEN) == action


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
