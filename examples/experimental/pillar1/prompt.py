"""Pillar 1's one prompt: the seven actions on the screen the model sees, for every task family."""

from examples.experimental.browser_page.episode import image_part
from examples.experimental.pillar1.actions import GRID, MAX_SCROLL, MAX_WAIT_S, Coordinates

SYSTEM = """You operate a computer through its screen to complete a task. Each turn you see a screenshot of the whole \
screen and reply with one action. {points}

Actions:
- click(x, y, button="left", count=1): click at (x, y). button is "left", "right" or "middle"; count 2 double-clicks, \
3 triple-clicks.
- drag(x1, y1, x2, y2): press the left button at (x1, y1), move to (x2, y2) and release.
- scroll(x, y, dx=0, dy=0): scroll at (x, y) by dy wheel notches down (negative: up) and dx right (negative: left), \
at most {max_scroll} each.
- type(text): type text into the focused field.
- key(keys): press a key or a combination, such as "Return", "ctrl+l" or "ctrl+shift+t"; several, separated by \
spaces, are pressed in turn.
- wait(seconds): wait up to {max_wait} seconds for the screen to change.
- done(answer=None): finish the task. When the task asks for information, give it as answer.

Write a short thought, then the action alone on the last line, for example:
Action: click(x={example_x}, y={example_y})

These seven actions are all there is: no terminal, shell or code. A reply without exactly one valid action ends the \
task as a failure. You have at most {max_turns} actions."""

_POINTS = {
    "pixel": "x and y are pixels of the screenshot, which is {width}x{height}, counted from its top-left corner.",
    "grid1000": f"x and y are on a 0-{GRID - 1} grid over the screenshot, from its top-left corner (0, 0) to its "
    f"bottom-right corner ({GRID - 1}, {GRID - 1}).",
}


def system_prompt(*, screen: tuple[int, int], coordinates: Coordinates, max_turns: int) -> str:
    width, height = screen
    example = (width // 2, height // 3) if coordinates == "pixel" else (GRID // 2, GRID // 3)
    return SYSTEM.format(
        points=_POINTS[coordinates].format(width=width, height=height),
        max_scroll=MAX_SCROLL,
        max_wait=f"{MAX_WAIT_S:g}",
        example_x=example[0],
        example_y=example[1],
        max_turns=max_turns,
    )


def task_turn(instruction: str, png: bytes) -> dict:
    return {"role": "user", "content": [image_part(png), {"type": "text", "text": f"Task: {instruction}"}]}


def observation_turn(png: bytes, *, turn: int, refused: str | None = None) -> dict:
    """The screen after an action; ``refused`` is why the screen refused the last action's input."""
    text = f"Step {turn}."
    if refused:
        text += f" Your last action was refused: {refused}"
    return {"role": "user", "content": [image_part(png), {"type": "text", "text": text}]}
