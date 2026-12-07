"""A minimal task adapter for counter.html, the shape a recipe's adapter takes.

A task is ``{"start": int, "target": int}``: reset_task sets the counter, reward is 1.0 once it
reaches the target.
"""


async def reset_task(page, task: dict) -> dict:
    await page.evaluate("(n) => window.__ENV__.setCount(n)", task["start"])
    return {"count": task["start"]}


async def reward(page, task: dict) -> dict:
    count = (await page.evaluate("window.__ENV__.getState()"))["count"]
    return {"reward": float(count == task["target"]), "count": count}
