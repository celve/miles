"""C3: scripted, model-free episodes through the Miles agent function on AgentENV, one sandbox at a time.

Builds (once) a template derived from the browser-page one with the counter fixture and ``counter_adapter``, serves a
scripted session on this host, and runs ``fixtures/counter_recipe.run`` through ``call_agent_function`` in its own
agent process, as a rollout does, for three cases:

- ``full``: tap, tap, done; returns the adapter's reward 1.0.
- ``killed``: the session kills the episode's sandbox after the first step; raises ``InfraAbort``.
- ``server_error``: a task the adapter cannot score (500 ``adapter_error``); raises ``InfraAbort``.

    python -m examples.experimental.browser_page.scripted_episode   # from the repository root

Takes the endpoint variables ``template/build_template.py`` documents; prints a JSON report and exits 0 when every
case ends as expected and no sandbox of this run is left.
"""

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

from aiohttp import web

from examples.experimental.browser_page.fixtures import counter_recipe
from examples.experimental.browser_page.template import build_template

from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.agentic.errors import InfraAbort

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SESSION_PATH = "/sessions/c3"
PROMPT = [{"role": "user", "content": "Tap the +1 button until the counter reads 2, then reply done."}]
CASES = {
    "full": (["tap 100 50", "tap 100 50", "done"], {"start": 0, "target": 2}),
    "killed": (["tap 100 50", "kill", "tap 100 50", "done"], {"start": 0, "target": 2}),
    "server_error": (["tap 100 50", "done"], {"start": 0}),
}
EXPECTED = {
    "full": {"reward": 1.0},
    "killed": {"infra_abort": "BrowserPageUnreachable"},
    "server_error": {"infra_abort": "BrowserPageServerError"},
}


def counter_template() -> str:
    commands = [
        build_template.file_layer_command(FIXTURES / "counter.html", "/var/www/html/fixtures"),
        build_template.file_layer_command(FIXTURES / "counter_adapter.py"),
    ]
    return build_template.ensure_template(
        "browser-page-counter", commands, {"BROWSER_PAGE_ADAPTER": "counter_adapter"}
    )


async def _kill_sandboxes(metadata: dict[str, str]) -> list[str]:
    from e2b import AsyncSandbox, SandboxQuery

    paginator = AsyncSandbox.list(query=SandboxQuery(metadata=metadata), **build_template.api_opts())
    killed = []
    for sandbox in await paginator.next_items():
        await AsyncSandbox.kill(sandbox.sandbox_id, **build_template.api_opts())
        killed.append(sandbox.sandbox_id)
    return killed


class ScriptedSession:
    """Answers each chat request with the next scripted reply; ``kill`` kills the case's sandbox first."""

    def __init__(self, replies: list[str], labels: dict[str, str]):
        self.replies, self.labels = list(replies), labels
        self.requests: list[dict] = []
        self.killed: list[str] = []

    async def chat(self, request: web.Request) -> web.Response:
        body = await request.json()
        images = sum(
            part.get("type") == "image_url"
            for message in body["messages"]
            if isinstance(message.get("content"), list)
            for part in message["content"]
        )
        self.requests.append({"messages": len(body["messages"]), "images": images})
        reply = self.replies.pop(0) if self.replies else "done"
        if reply == "kill":
            self.killed = await _kill_sandboxes(self.labels)
            reply = "tap 100 50"
        message = {"role": "assistant", "content": reply}
        return web.json_response({"choices": [{"message": message, "finish_reason": "stop"}]})


async def run_case(name: str, template: str, run_id: str) -> dict:
    replies, task = CASES[name]
    labels = {"browser-page-c3": run_id, "browser-page-c3-case": name}
    session = ScriptedSession(replies, labels)
    app = web.Application()
    app.router.add_post(f"{SESSION_PATH}/v1/chat/completions", session.chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    metadata = {
        "url": "http://127.0.0.1/fixtures/counter.html",
        "task": task,
        "sandbox": {"provider": "e2b", "template": template, "metadata": labels},
    }
    report = {"case": name}
    start = time.monotonic()
    try:
        result = await call_agent_function(
            counter_recipe.run,
            mode="subproc",
            base_url=f"http://127.0.0.1:{port}{SESSION_PATH}",
            prompt=PROMPT,
            request_kwargs={},
            metadata=metadata,
        )
        report.update(reward=result["reward"], exit_status=result["exit_status"], browser_page=result["browser_page"])
    except InfraAbort as e:
        report.update(infra_abort=e.exit_status, message=str(e)[:300])
    finally:
        await runner.cleanup()
    report.update(seconds=round(time.monotonic() - start, 1), chat_requests=session.requests, killed=session.killed)
    report["left_over"] = await _kill_sandboxes(labels)
    report["passed"] = all(report.get(k) == v for k, v in EXPECTED[name].items()) and not report["left_over"]
    return report


async def main_async(cases: list[str]) -> dict:
    start = time.monotonic()
    template = await asyncio.to_thread(counter_template)
    report = {"template": template, "ensure_template_s": round(time.monotonic() - start, 1), "cases": []}
    run_id = uuid.uuid4().hex[:12]
    report["run_id"] = run_id
    for name in cases:
        report["cases"].append(await run_case(name, template, run_id))
    report["passed"] = all(case["passed"] for case in report["cases"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=",".join(CASES), help=f"comma-separated, from {', '.join(CASES)}")
    args = parser.parse_args()
    report = asyncio.run(main_async(args.cases.split(",")))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
