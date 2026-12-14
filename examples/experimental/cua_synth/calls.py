"""Every model call's full prompt and raw reply, one JSON line per call, for v1's runner and v2's stages alike."""

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def new_call_id() -> str:
    return uuid.uuid4().hex[:16]


class ModelCall(BaseModel):
    """One call. `reply` is the assistant message's content and `response` the whole HTTP body the server sent
    (reasoning fields included), with its `status`; both are None when nothing came back, and `error` says why. A
    reply that came back but failed to parse or check keeps its text and names that failure in `error`."""

    call_id: str = Field(default_factory=new_call_id)
    stage: str | None = None
    model: str
    messages: list[dict[str, Any]]
    reply: str | None = None
    response: str | None = None
    status: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    wall_s: float = 0.0
    error: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)


class CallLog:
    """Appends `ModelCall` rows to one JSONL file, opened on the first write; safe to share across threads."""

    def __init__(self, path: Path | str):
        self.path, self._file, self._lock = Path(path), None, threading.Lock()

    def write(self, call: ModelCall) -> None:
        line = json.dumps(call.model_dump(), ensure_ascii=False) + "\n"
        with self._lock:
            if self._file is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._file = self.path.open("a", encoding="utf-8")
            self._file.write(line)
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None


def read_calls(path: Path | str) -> list[ModelCall]:
    return [ModelCall.model_validate_json(line) for line in Path(path).read_text().splitlines() if line.strip()]
