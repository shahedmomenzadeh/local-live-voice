"""Interactive command approval manager for risky agent actions."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _ApprovalEntry:
    id: str
    tool: str
    command: str
    reason: str
    status: str = "pending"
    created_at: float = field(default_factory=time.time)
    event: asyncio.Event = field(default_factory=asyncio.Event)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tool": self.tool,
            "command": self.command,
            "reason": self.reason,
            "status": self.status,
            "created_at": self.created_at,
        }


class ApprovalManager:
    """Tracks interactive approvals requested by tools and resolved via UI API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, _ApprovalEntry] = {}

    async def request_approval(
        self,
        tool: str,
        command: str,
        reason: str = "",
        *,
        on_notify: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        timeout_secs: float = 120.0,
    ) -> bool:
        """Create a pending approval, notify listeners, and wait for user decision."""
        entry = _ApprovalEntry(
            id=f"apr-{uuid.uuid4().hex[:8]}",
            tool=tool,
            command=command,
            reason=reason,
        )
        with self._lock:
            self._entries[entry.id] = entry

        if on_notify is not None:
            await on_notify(entry.to_dict())

        try:
            await asyncio.wait_for(entry.event.wait(), timeout=timeout_secs)
        except asyncio.TimeoutError:
            with self._lock:
                if entry.status == "pending":
                    entry.status = "expired"
            return False

        with self._lock:
            return entry.status == "approved"

    def resolve(self, approval_id: str, approved: bool) -> dict[str, Any] | None:
        """Approve or deny a pending request and wake its awaiting tool call."""
        with self._lock:
            entry = self._entries.get(approval_id)
            if entry is None:
                return None
            if entry.status == "pending":
                entry.status = "approved" if approved else "denied"
                entry.event.set()
            return entry.to_dict()

    def list_pending(self) -> list[dict[str, Any]]:
        """Return all currently pending approval records."""
        with self._lock:
            return [e.to_dict() for e in self._entries.values() if e.status == "pending"]


_SHARED_APPROVAL_MANAGER: ApprovalManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_approval_manager() -> ApprovalManager:
    """Return the process-wide ApprovalManager singleton."""
    global _SHARED_APPROVAL_MANAGER
    with _MANAGER_LOCK:
        if _SHARED_APPROVAL_MANAGER is None:
            _SHARED_APPROVAL_MANAGER = ApprovalManager()
        return _SHARED_APPROVAL_MANAGER
