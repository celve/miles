"""How an episode's chat requests survive a lost connection: idle connections dropped before the server's keep-alive,
and, for a caller whose endpoint keeps no state, a lost request sent again.

A connection lost before a reply does not show the server stopped: it may still run the request. So only a caller
whose endpoint keeps no state resends (cua_synth's policy, solver, explorer, author, judge and repair, each a plain
chat endpoint); Pillar 1 training does not, since its session server may still commit the lost request and its reward
would then follow a reply the agent never used.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx

from miles.rollout.agentic.errors import InfraAbort

T = TypeVar("T")

TRANSIENT = (httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError)
STATELESS_RESENDS = 3
BACKOFF_S = 0.5
# below uvicorn's 5 s keep-alive (SGLang's server): at httpx's own 5 s a reused connection races the server's close
KEEPALIVE_S = 2.0

logger = logging.getLogger(__name__)


def limits() -> httpx.Limits:
    """A model client's connection pool: idle connections let go at ``KEEPALIVE_S``."""
    return httpx.Limits(keepalive_expiry=KEEPALIVE_S)


def backoff(resend: int) -> float:
    """Seconds to wait before the ``resend``-th resend, from 1: 0.5, 1, 2."""
    return BACKOFF_S * 2 ** (resend - 1)


def transient(e: BaseException) -> bool:
    """Whether ``e`` is a lost connection: a ``TRANSIENT`` error, or an ``InfraAbort`` raised from one."""
    return isinstance(e, TRANSIENT) or (isinstance(e, InfraAbort) and isinstance(e.__cause__, TRANSIENT))


async def resending(call: Callable[[], Awaitable[T]], resends: int, resent: list[str]) -> T:
    """``call``, sent again up to ``resends`` times with doubling backoff while it fails on a lost connection; each
    resend, once it goes out, is logged and the error it follows appended to ``resent``."""
    lost = ""
    for attempt in range(resends + 1):
        if attempt:
            await asyncio.sleep(backoff(attempt))
            resent.append(lost)
            logger.warning(f"chat request resent ({attempt}/{resends}) after {lost}")
        try:
            return await call()
        except Exception as e:
            if attempt == resends or not transient(e):
                raise
            lost = repr(e.__cause__ if isinstance(e, InfraAbort) else e)
