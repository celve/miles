"""How an episode's chat requests survive a lost connection: idle connections dropped before the server's keep-alive,
and, for a caller whose endpoint keeps no state, a lost request sent again.

A connection lost before a reply does not show the server stopped: it may still run the request. So only a caller
whose endpoint keeps no state resends (cua_synth's policy, solver, explorer, author, judge and repair, each a plain
chat endpoint); Pillar 1 training does not, since its session server may still commit the lost request and its reward
would then follow a reply the agent never used.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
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


@dataclass(frozen=True)
class Lost:
    """An attempt that lost its connection and was resent: its error, when it began (UTC, ISO), its seconds, and
    whether it reached the engine (False when it never connected, else unknown)."""

    error: str
    started_at: str
    wall_s: float
    reached: bool | None

    @classmethod
    def of(cls, e: BaseException, started_at: str, wall_s: float) -> "Lost":
        cause = e.__cause__ if isinstance(e, InfraAbort) else e
        return cls(repr(cause), started_at, round(wall_s, 3), reached(e))

    @property
    def ended_at(self) -> str:
        return (datetime.fromisoformat(self.started_at) + timedelta(seconds=self.wall_s)).isoformat()

    def context(self) -> dict:
        """What a call log row of this attempt adds to its context: ``replay`` counts it as a failed attempt."""
        return {"resent": True, "reached": self.reached}


@dataclass
class Attempts:
    """One request's attempts: each lost one that was resent, and when the current one began (``time.monotonic``)."""

    lost: list[Lost] = field(default_factory=list)
    began: float = field(default_factory=time.monotonic)

    @property
    def resent(self) -> list[str]:
        return [a.error for a in self.lost]

    @property
    def began_at(self) -> str:
        """When the current attempt began, UTC, ISO."""
        return datetime.fromtimestamp(time.time() - (time.monotonic() - self.began), UTC).isoformat()

    def begin(self) -> None:
        self.began = time.monotonic()

    def lose(self, e: BaseException, ended: float) -> None:
        self.lost.append(Lost.of(e, self.began_at, ended - self.began))


def reached(e: BaseException) -> bool | None:
    """Whether a lost connection reached the engine: no when it never connected, else unknown."""
    cause = e.__cause__ if isinstance(e, InfraAbort) else e
    return False if isinstance(cause, httpx.ConnectError) else None


def ended(e: BaseException) -> dict:
    """What a call log row of a request that failed with ``e`` adds to its context: ``reached`` when it lost its
    connection, which ``replay`` reads before the row's status."""
    return {"reached": reached(e)} if transient(e) else {}


def limits() -> httpx.Limits:
    """A model client's connection pool: idle connections let go at ``KEEPALIVE_S``."""
    return httpx.Limits(keepalive_expiry=KEEPALIVE_S)


def backoff(resend: int) -> float:
    """Seconds to wait before the ``resend``-th resend, from 1: 0.5, 1, 2."""
    return BACKOFF_S * 2 ** (resend - 1)


def transient(e: BaseException) -> bool:
    """Whether ``e`` is a lost connection: a ``TRANSIENT`` error, or an ``InfraAbort`` raised from one."""
    return isinstance(e, TRANSIENT) or (isinstance(e, InfraAbort) and isinstance(e.__cause__, TRANSIENT))


async def resending(call: Callable[[], Awaitable[T]], resends: int, attempts: Attempts) -> T:
    """``call``, sent again up to ``resends`` times with doubling backoff while it fails on a lost connection. A lost
    attempt joins ``attempts.lost`` only once its resend goes out, so a deadline inside the backoff leaves it the
    request's own failure; ``attempts.began`` is always the current attempt's start."""
    failed: tuple[BaseException, float] | None = None
    for attempt in range(resends + 1):
        if attempt:
            await asyncio.sleep(backoff(attempt))
            attempts.lose(*failed)
            logger.warning(f"chat request resent ({attempt}/{resends}) after {attempts.lost[-1].error}")
            attempts.begin()
        try:
            return await call()
        except Exception as e:
            if attempt == resends or not transient(e):
                raise
            failed = (e, time.monotonic())
