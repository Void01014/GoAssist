"""Short-term session memory wrapping LangGraph MemorySaver with configurable TTL cleanup."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.memory import MemorySaver


@dataclass
class SessionTurn:
    prompt: str
    intent: str
    script_path: str
    generated_script: str
    review_status: str
    summary: str
    timestamp: float = field(default_factory=time.time)


class SessionMemoryStore:
    """In-memory session history + LangGraph checkpointer with TTL eviction."""

    def __init__(self, ttl_seconds: int | None = None) -> None:
        self.ttl_seconds = (
            ttl_seconds
            if ttl_seconds is not None
            else int(os.getenv("SESSION_TTL_SECONDS", "3600"))
        )
        self.checkpointer = MemorySaver()
        self._sessions: dict[str, list[SessionTurn]] = {}
        self._last_seen: dict[str, float] = {}

    def cleanup_expired(self) -> int:
        now = time.time()
        expired = [
            sid
            for sid, last_ts in self._last_seen.items()
            if (now - last_ts) > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
            self._last_seen.pop(sid, None)
        return len(expired)

    def record_turn(
        self,
        session_id: str,
        prompt: str,
        intent: str,
        script_path: str,
        generated_script: str,
        review_status: str,
        summary: str,
    ) -> None:
        self.cleanup_expired()
        self._last_seen[session_id] = time.time()
        self._sessions.setdefault(session_id, []).append(
            SessionTurn(
                prompt=prompt,
                intent=intent,
                script_path=script_path,
                generated_script=generated_script,
                review_status=review_status,
                summary=summary,
            )
        )

    def get_session(self, session_id: str) -> list[dict[str, Any]]:
        self.cleanup_expired()
        turns = self._sessions.get(session_id, [])
        return [
            {
                "prompt": t.prompt,
                "intent": t.intent,
                "script_path": t.script_path,
                "generated_script": t.generated_script,
                "review_status": t.review_status,
                "summary": t.summary,
                "timestamp": t.timestamp,
            }
            for t in turns
        ]

    def get_context_summary(self, session_id: str, limit: int = 3) -> str:
        turns = self.get_session(session_id)
        if not turns:
            return ""
        recent = turns[-limit:]
        lines = [
            f"- Turn {i + 1}: intent={t['intent']}, script={t['script_path']}, status={t['review_status']}"
            for i, t in enumerate(recent)
        ]
        return "Previous session turns:\n" + "\n".join(lines)
