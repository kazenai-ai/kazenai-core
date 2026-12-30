from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any, Mapping, Optional

try:
    import structlog  # type: ignore
except Exception:  # pragma: no cover
    structlog = None
    import logging


def _short_repr(value: Any) -> str:
    try:
        text = repr(value)
    except Exception:  # e.g. an int too long to print
        text = f"<{type(value).__name__}>"
    return text if len(text) <= 40 else text[:37] + "..."


def _as_float(value: Any) -> float:
    """``float(value)``, or NaN when it can't be read as a number."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def _validate_usd(value: Any, *, name: str, unit: str) -> Optional[float]:
    if value is None:
        return None
    # bool is an int subclass: True would otherwise read as 1.
    amount = math.nan if isinstance(value, bool) else _as_float(value)
    if not math.isfinite(amount) or amount < 0:
        of_unit = f" of {unit}" if unit else ""
        raise ValueError(
            f"{name} must be a finite, non-negative number{of_unit}, got {_short_repr(value)}"
        )
    return amount


def validate_limit_usd(value: Optional[float], *, name: str = "max_cost_usd") -> Optional[float]:
    """Return a spending limit (or stream cutoff) as a float, or None for no limit.

    NaN, infinity, negative numbers and values too large for a float are refused:
    every comparison with NaN is false, so a NaN limit would never refuse a call,
    and infinity is not a limit. Pass None for no limit.
    """
    return _validate_usd(value, name=name, unit="US dollars")


def validate_rate_usd(value: Optional[float], *, name: str = "usd_per_1k_tokens") -> Optional[float]:
    """Return a price per 1,000 tokens as a float, or None. Refuses what validate_limit_usd refuses.

    A NaN rate makes every cost NaN, which would switch a limit off.
    """
    return _validate_usd(value, name=name, unit="US dollars per 1,000 tokens")


def validate_soft_pause_pct(value: float) -> float:
    """Return ``soft_pause_pct`` as a float.

    A NaN or negative value opens the early pause on the first call, even at $0.
    Values above 1 are allowed: ``100`` turns the early pause off.
    """
    pct = _validate_usd(value, name="soft_pause_pct", unit="")
    if pct is None:
        raise ValueError("soft_pause_pct must be a finite, non-negative number, got None")
    return pct


class KazenBlock(RuntimeError):
    """Raised when local-first enforcement blocks an LLM call."""


class BudgetExceeded(KazenBlock):
    pass


class BudgetUnavailable(KazenBlock):
    """A limit could not be checked before the call (fail-closed), so it didn't run.

    Agent FinOps was unreachable, timed out, answered with an error status or is not
    configured, or the local limit check itself failed. A refused customer or feature
    ID is the subclass ``InvalidAttribution``.
    """


class InvalidAttribution(BudgetUnavailable):
    """Agent FinOps refused the call's customer or feature ID (``invalid_attribution``).

    The ID was present but not accepted: for example it has a character outside letters,
    digits and ``. _ : @ -``, or is longer than 128 characters. The message carries
    FinOps's reason. The call didn't run, whatever the org's fail-open setting: this is an
    answer, not an outage. It subclasses ``BudgetUnavailable`` so handlers written before
    1.2.6 still catch it.
    """

    error_code = "invalid_attribution"


class RateLimitExceeded(KazenBlock):
    pass


class LoopDetected(KazenBlock):
    pass


class StreamCutoffError(KazenBlock):
    """Raised when mid-stream FinOps budget enforcement severs an SSE response."""

    def __init__(
        self,
        message: str = "stream cutoff: budget exceeded",
        *,
        blocked_usd: float = 0.0,
        total_tokens: int = 0,
    ) -> None:
        super().__init__(message)
        self.blocked_usd = blocked_usd
        self.total_tokens = total_tokens


class UnsupportedModeError(KazenBlock):
    """Raised when a Control-unsupported call mode is requested (e.g. streaming)."""

    def __init__(
        self,
        message: str = "unsupported_mode",
        *,
        error_code: str = "unsupported_mode",
    ) -> None:
        super().__init__(message)
        self.error_code = error_code


class Enforcement:
    """
    Fast local-first enforcement for:
      - cumulative_cost (USD)
      - calls_per_minute (sliding window)

    Fail-closed: with a limit set, an internal error in ``check_local`` is logged and
    raises ``BudgetUnavailable``, so a call that couldn't be checked isn't sent.
    A call whose cost stays unknown counts at the amount held for it (``record_call``).
    """

    def __init__(
        self,
        *,
        max_cost_usd: Optional[float] = None,
        calls_per_minute: Optional[int] = None,
        window_seconds: float = 60.0,
        logger: Optional[Any] = None,
    ) -> None:
        self._max_cost_usd = validate_limit_usd(max_cost_usd, name="max_cost_usd")
        self._calls_per_minute = int(calls_per_minute) if calls_per_minute is not None else None
        self._window_seconds = float(window_seconds)

        self._lock = threading.Lock()
        self._cumulative_cost_usd = 0.0
        self._pending_projected_usd = 0.0
        # The part of the cumulative cost that is an estimate, not a reported cost.
        self._unknown_cost_usd = 0.0
        self._call_timestamps: deque[float] = deque()
        if logger is not None:
            self._log = logger
        elif structlog is not None:
            self._log = structlog.get_logger(__name__)
        else:
            self._log = logging.getLogger(__name__)

    def snapshot(self) -> dict[str, Any]:
        try:
            now = time.monotonic()
            with self._lock:
                self._prune_locked(now)
                return {
                    "cumulative_cost_usd": self._cumulative_cost_usd,
                    "pending_projected_usd": self._pending_projected_usd,
                    "unknown_cost_usd": self._unknown_cost_usd,
                    "calls_in_window": len(self._call_timestamps),
                    "max_cost_usd": self._max_cost_usd,
                    "calls_per_minute": self._calls_per_minute,
                    "window_seconds": self._window_seconds,
                }
        except Exception:
            self._log.exception("kazenai.enforcement.snapshot_failed")
            return {}

    def check_local(self, *, projected_cost_usd: float = 0.0) -> float:
        """
        Synchronous hot-path check. Raises on block, and raises ``BudgetUnavailable``
        when a limit is set but the check itself fails.

        When capped, reserves ``projected_cost_usd`` against pending exposure so concurrent
        callers cannot all slip under the same remaining headroom. Returns the reserved
        projection so ``record_call(..., released_projection=...)`` can release it.
        """

        try:
            now = time.monotonic()
            with self._lock:
                self._prune_locked(now)

                if self._calls_per_minute is not None and len(self._call_timestamps) >= self._calls_per_minute:
                    raise RateLimitExceeded(
                        f"calls_per_minute exceeded: limit={self._calls_per_minute} window={self._window_seconds}s"
                    )

                proj = _as_float(projected_cost_usd or 0.0)
                if not math.isfinite(proj) or proj < 0:
                    # A NaN projection would pass every comparison below, and a
                    # negative one would make room under the limit.
                    if self._max_cost_usd is not None:
                        raise BudgetExceeded(
                            f"projected cost is not a finite, non-negative number "
                            f"({_short_repr(projected_cost_usd)}); limit={self._max_cost_usd:.6f}"
                        )
                    return 0.0
                if self._max_cost_usd is not None:
                    projected_total = (
                        self._cumulative_cost_usd + self._pending_projected_usd + proj
                    )
                    if projected_total > self._max_cost_usd:
                        estimated = (
                            f" (includes {self._unknown_cost_usd:.6f} held for calls whose cost is unknown)"
                            if self._unknown_cost_usd > 0
                            else ""
                        )
                        raise BudgetExceeded(
                            f"cumulative_cost exceeded: total={projected_total:.6f} "
                            f"limit={self._max_cost_usd:.6f}{estimated}"
                        )
                    if proj > 0:
                        self._pending_projected_usd += proj
                return proj
        except (BudgetExceeded, RateLimitExceeded):
            raise
        except Exception as exc:
            self._log.exception("kazenai.enforcement.check_local_failed")
            if self._max_cost_usd is None and self._calls_per_minute is None:
                return 0.0
            raise BudgetUnavailable(
                f"the local limit check failed ({type(exc).__name__}), so the call was not sent"
            ) from exc

    def remaining_budget_usd(self) -> Optional[float]:
        """Headroom (USD) left under the cost cap, or None when uncapped.

        Lets a long-running caller cap a single run to the remaining budget and halt
        mid-run instead of overshooting once on an expensive call.
        """
        if self._max_cost_usd is None:
            return None
        with self._lock:
            used = self._cumulative_cost_usd + self._pending_projected_usd
            return max(0.0, self._max_cost_usd - used)

    def release_projection(self, projected_cost_usd: float) -> None:
        """Release a pre-call hold when dispatch never became a provider attempt.

        Unlike :meth:`record_call`, this does not increment the rate-limit call
        counter.  It is used when shared admission denies/unavailable or request
        preparation fails after the local hold was acquired.
        """
        try:
            released = _as_float(projected_cost_usd or 0.0)
            if not math.isfinite(released) or released <= 0:
                return
            with self._lock:
                self._pending_projected_usd = max(
                    0.0,
                    self._pending_projected_usd - released,
                )
        except Exception:
            self._log.exception("kazenai.enforcement.release_projection_failed")

    def record_call(
        self,
        *,
        cost_usd: Optional[float],
        enforce: bool = False,
        released_projection: float = 0.0,
        unknown_attempts: Optional[int] = None,
    ) -> None:
        """Record a call's cost. With ``enforce=True``, raise once cumulative crosses the cap.

        ``enforce`` is for per-turn / per-chunk streamed metering: a run that calls
        ``record_call(cost_usd=..., enforce=True)`` after each turn halts the instant its
        streamed cost crosses budget (StreamCutoffError), bounding overshoot to a single
        turn rather than letting one expensive run blow past the cap unchecked. Existing
        callers (default ``enforce=False``) keep the original never-raises behavior.

        ``released_projection`` releases a prior ``check_local`` hold so pending exposure
        does not double-count with the recorded actual.

        ``cost_usd=None`` means the cost is unknown: the provider reported no usage, or
        the call failed or was cancelled after it was sent. The provider may still bill
        it, so under a spending limit it is charged at the call's hold
        (``released_projection``). Pass ``0.0`` only for a call known to cost nothing.

        ``unknown_attempts`` is how many provider requests behind this call may be billed
        without a reported cost, for example one that timed out before the provider SDK
        retried it. Each is charged at the hold, on top of ``cost_usd``. By default it is
        1 when ``cost_usd`` is None and 0 otherwise.

        A cost that isn't a finite, non-negative number is charged at the hold too:
        adding NaN would switch the limit off, and a negative cost would make room
        under it.
        """
        try:
            now = time.monotonic()
            with self._lock:
                self._prune_locked(now)
                self._call_timestamps.append(now)
                released = _as_float(released_projection or 0.0)
                hold = released if math.isfinite(released) and released > 0 else 0.0
                if hold > 0:
                    self._pending_projected_usd = max(0.0, self._pending_projected_usd - hold)
                invalid_cost = False
                charged = 0.0
                estimated = 0.0
                if unknown_attempts is None:
                    unknown_attempts = 1 if cost_usd is None else 0
                # Without a spending limit there is nothing to protect, so the running
                # total stays what providers reported.
                if self._max_cost_usd is not None:
                    estimated = hold * max(0, int(unknown_attempts))
                    self._cumulative_cost_usd += estimated
                    self._unknown_cost_usd += estimated
                if cost_usd is not None:
                    charged = _as_float(cost_usd)
                    if not math.isfinite(charged) or charged < 0:
                        invalid_cost = True
                        charged = hold
                    self._cumulative_cost_usd += charged
                over_budget = (
                    enforce
                    and self._max_cost_usd is not None
                    and self._cumulative_cost_usd > self._max_cost_usd
                )
                cumulative = self._cumulative_cost_usd
                limit = self._max_cost_usd
        except Exception:
            self._log.exception("kazenai.enforcement.record_call_failed")
            return
        if invalid_cost:
            self._log.error(
                f"kazenai.enforcement.invalid_cost_charged_at_hold "
                f"cost_usd={_short_repr(cost_usd)} charged_usd={charged:.6f}"
            )
        if estimated > 0:
            self._log.warning(
                f"kazenai.enforcement.unknown_cost_charged_at_hold "
                f"attempts={unknown_attempts} charged_usd={estimated:.6f}"
            )
        if over_budget:
            raise StreamCutoffError(
                f"stream cutoff: budget exceeded mid-run total={cumulative:.6f} limit={limit:.6f}",
                blocked_usd=charged + estimated,
            )

    async def apply_server_decision(self, decision: Mapping[str, Any]) -> None:
        """
        Async hook to update local limits from the backend.

        Expected keys (optional): max_cost_usd, calls_per_minute, window_seconds
        """

        try:
            if "window_seconds" in decision and decision["window_seconds"] is not None:
                self._window_seconds = float(decision["window_seconds"])

            if "max_cost_usd" in decision:
                val = decision["max_cost_usd"]
                try:
                    self._max_cost_usd = validate_limit_usd(val, name="max_cost_usd")
                except ValueError:
                    # Keep the current limit: an unreadable value must not loosen it.
                    self._log.error(
                        f"kazenai.enforcement.server_limit_rejected max_cost_usd={_short_repr(val)}"
                    )

            if "calls_per_minute" in decision:
                val = decision["calls_per_minute"]
                self._calls_per_minute = None if val is None else int(val)
        except Exception:
            self._log.exception("kazenai.enforcement.apply_server_decision_failed")

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self._window_seconds
        dq = self._call_timestamps
        while dq and dq[0] < cutoff:
            dq.popleft()
