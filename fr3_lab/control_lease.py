"""Thread-safe arbitration between model control and Quest teleoperation."""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable


class ControlLease:
    """Arbitrate requests under a single lock, expiring lazily on API calls."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._owner = "teleop"
        self._token: str | None = None
        self._deadline: float | None = None
        self._expired_transition_pending = False

    def claim_model(self, duration_s: float) -> tuple[str, float]:
        duration_s = float(duration_s)
        if not 0.1 <= duration_s <= 2.0:
            raise ValueError("lease duration must be in [0.1, 2.0] seconds")
        with self._lock:
            self._expire_locked()
            if self._owner == "model":
                raise PermissionError("model control lease is already active")
            self._owner = "model"
            self._token = secrets.token_urlsafe(24)
            self._deadline = self._clock() + duration_s
            self._expired_transition_pending = False
            return self._token, self._deadline

    def heartbeat(self, token: str, duration_s: float) -> float:
        duration_s = float(duration_s)
        if not 0.1 <= duration_s <= 2.0:
            raise ValueError("lease duration must be in [0.1, 2.0] seconds")
        with self._lock:
            self._expire_locked()
            if self._owner != "model" or not secrets.compare_digest(
                self._token or "", token or ""
            ):
                raise PermissionError("model control lease is not active")
            self._deadline = self._clock() + duration_s
            return self._deadline

    def authorize(self, source: str, token: str | None) -> tuple[bool, bool]:
        """Return ``(authorized, teleop_preempted_model)``."""
        if source not in {"teleop", "model"}:
            return False, False
        with self._lock:
            self._expire_locked()
            if source == "teleop":
                preempted = self._owner == "model"
                if preempted:
                    self._set_teleop_locked()
                return True, preempted
            authorized = self._owner == "model" and secrets.compare_digest(
                self._token or "", token or ""
            )
            return authorized, False

    def release_model(self, token: str | None = None, *, force: bool = False) -> bool:
        with self._lock:
            self._expire_locked()
            if self._owner != "model":
                return False
            if not force and not secrets.compare_digest(self._token or "", token or ""):
                raise PermissionError("model control lease token mismatch")
            self._set_teleop_locked()
            return True

    def poll_expired(self) -> bool:
        with self._lock:
            self._expire_locked()
            expired = self._expired_transition_pending
            self._expired_transition_pending = False
            return expired

    def snapshot(self) -> dict:
        with self._lock:
            self._expire_locked()
            remaining = (
                None
                if self._deadline is None
                else max(0.0, self._deadline - self._clock())
            )
            return {
                "owner": self._owner,
                "lease_remaining_ms": (
                    None if remaining is None else remaining * 1000.0
                ),
            }

    def _expire_locked(self) -> None:
        if (
            self._owner == "model"
            and self._deadline is not None
            and self._clock() >= self._deadline
        ):
            self._expired_transition_pending = True
            self._set_teleop_locked()

    def _set_teleop_locked(self) -> None:
        self._owner = "teleop"
        self._token = None
        self._deadline = None
