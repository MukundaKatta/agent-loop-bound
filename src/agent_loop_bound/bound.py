"""Core LoopBound implementation.

A LoopBound is a single-threaded iteration counter for agent loops.
Each call to `.tick()` advances the count and (if a tool name is given)
the per-tool aggregates. When any active limit is hit, the bound either
raises `LoopExceededError` (strict mode, default) or returns the
sentinel `LoopBound.STOP` (relaxed mode).

This is intentionally cheap and dumb. It does no pattern detection
(see `tool-loop-guard` for that), no timing (see `agent-deadline`),
and no cost tracking (see `llm-cost-cap`). It only counts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

# Closed set of reasons a LoopBound can trip. Mirrors a discriminated
# union: callers can branch on this rather than parsing a freeform string.
ExceedReason = str  # "max_iterations" | "max_consecutive_same_tool" | "max_total_tool_calls"


class LoopExceededError(Exception):
    """Raised by `LoopBound.tick()` when any active limit is hit.

    Attributes:
        reason: which limit tripped. One of:
                "max_iterations",
                "max_consecutive_same_tool",
                "max_total_tool_calls".
        count: the value that breached the limit.
        limit: the configured cap that was breached.
    """

    def __init__(self, reason: ExceedReason, count: int, limit: int):
        self.reason = reason
        self.count = count
        self.limit = limit
        super().__init__(f"loop bound exceeded: {reason} reached {count} (limit {limit})")


@dataclass
class _Limits:
    """Internal bag of configured limits. None means unbounded."""

    max_iterations: int | None = None
    max_consecutive_same_tool: int | None = None
    max_total_tool_calls: int | None = None


@dataclass
class LoopBound:
    """Hard cap on agent loop iterations.

    Three independent limits, all optional. Pass `None` (or omit) to
    leave a limit unbounded. The bound trips on the first limit hit.

    Parameters:
        max_iterations: total `.tick()` calls allowed before tripping.
        max_consecutive_same_tool: if the same tool name is passed to
            `.tick(current_tool=...)` this many times in a row, trip.
            A different tool name resets the consecutive counter.
            A `None` tool name does NOT advance or reset the
            consecutive counter (it just bumps the iteration count).
        max_total_tool_calls: aggregate cap across all tools. Only
            ticks with a non-None `current_tool` count toward this.
        on_exceeded: optional callback `(reason, count, limit) -> None`
            invoked once, just before the bound trips. Use for
            telemetry. Exceptions from the callback are not
            suppressed: they replace the would-be LoopExceededError.
        strict: if True (default), `.tick()` raises LoopExceededError
            on trip. If False, `.tick()` returns `LoopBound.STOP` (a
            sentinel int equal to -1) and is_done() flips to True.

    Sentinel:
        LoopBound.STOP: returned from `.tick()` in relaxed mode when
        a limit is hit. Compare with `==` or `is`. It is the int -1.
    """

    max_iterations: int | None = None
    max_consecutive_same_tool: int | None = None
    max_total_tool_calls: int | None = None
    on_exceeded: Callable[[str, int, int], None] | None = None
    strict: bool = True

    # Public sentinel for relaxed-mode tick(). Declared ClassVar so the
    # dataclass treats it as a class-level constant rather than a field:
    # it must NOT become a constructor parameter or per-instance state.
    # Callers write `if bound.tick() == LoopBound.STOP:`.
    STOP: ClassVar[int] = -1

    # Runtime counters (not constructor args).
    count: int = field(default=0, init=False)
    tool_counts: dict[str, int] = field(default_factory=dict, init=False)
    consecutive_same_tool_count: int = field(default=0, init=False)
    _last_tool: str | None = field(default=None, init=False)
    _tripped: bool = field(default=False, init=False)
    _tripped_reason: str | None = field(default=None, init=False)
    _callback_fired: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        for name, val in (
            ("max_iterations", self.max_iterations),
            ("max_consecutive_same_tool", self.max_consecutive_same_tool),
            ("max_total_tool_calls", self.max_total_tool_calls),
        ):
            if val is not None and val < 1:
                raise ValueError(f"{name} must be >= 1 or None, got {val}")

    # ---- main API ----

    def tick(self, current_tool: str | None = None) -> int:
        """Advance the loop counter by one and check all active limits.

        Returns:
            The new iteration count (>= 1), or `LoopBound.STOP` in
            relaxed mode if a limit just tripped.

        Raises:
            LoopExceededError: in strict mode if any limit is hit.
        """
        # If already tripped (relaxed mode lets the loop keep calling
        # tick), keep returning STOP without further bookkeeping.
        if self._tripped:
            if self.strict:
                # Defensive: a strict bound should not reach this branch
                # because the prior tick() would have raised. But if a
                # caller catches the error and ticks again, raise again.
                self._raise_for(self._tripped_reason or "max_iterations")
            return self.STOP

        # 1) bump iteration count.
        self.count += 1

        # 2) bump per-tool counters (only when a tool name is given).
        if current_tool is not None:
            self.tool_counts[current_tool] = self.tool_counts.get(current_tool, 0) + 1
            if self._last_tool == current_tool:
                self.consecutive_same_tool_count += 1
            else:
                self.consecutive_same_tool_count = 1
            self._last_tool = current_tool

        # 3) check limits in priority order. max_iterations first
        # because it is the safety-net most callers configure.
        if self.max_iterations is not None and self.count > self.max_iterations:
            return self._trip("max_iterations", self.count, self.max_iterations)

        if (
            current_tool is not None
            and self.max_consecutive_same_tool is not None
            and self.consecutive_same_tool_count > self.max_consecutive_same_tool
        ):
            return self._trip(
                "max_consecutive_same_tool",
                self.consecutive_same_tool_count,
                self.max_consecutive_same_tool,
            )

        if self.max_total_tool_calls is not None:
            total_tool_calls = sum(self.tool_counts.values())
            if total_tool_calls > self.max_total_tool_calls:
                return self._trip(
                    "max_total_tool_calls",
                    total_tool_calls,
                    self.max_total_tool_calls,
                )

        return self.count

    def is_done(self) -> bool:
        """Return True if any limit has been hit. Never raises.

        Useful for `while not bound.is_done():` style loops that prefer
        a check up front to a try/except around `.tick()`. Also useful
        as a post-tick check in relaxed mode.
        """
        if self._tripped:
            return True
        # Pre-check the limits without advancing the counter, so a
        # caller can ask "would the next tick trip?" before calling it.
        # Iteration cap: tripped if next tick (count + 1) would exceed.
        if self.max_iterations is not None and self.count >= self.max_iterations:
            return True
        if (
            self.max_consecutive_same_tool is not None
            and self.consecutive_same_tool_count >= self.max_consecutive_same_tool
        ):
            return True
        if self.max_total_tool_calls is not None:
            total = sum(self.tool_counts.values())
            if total >= self.max_total_tool_calls:
                return True
        return False

    def remaining(self) -> dict[str, int | None]:
        """Return how much budget is left per active limit.

        Keys are always present (`max_iterations`,
        `max_consecutive_same_tool`, `max_total_tool_calls`). Value is
        `None` if that limit is not configured, otherwise the count of
        further events that can still happen before that limit trips.
        Values are clamped at 0 (no negative remaining).
        """
        if self.max_iterations is None:
            iters_left: int | None = None
        else:
            iters_left = max(0, self.max_iterations - self.count)

        if self.max_consecutive_same_tool is None:
            cons_left: int | None = None
        else:
            cons_left = max(0, self.max_consecutive_same_tool - self.consecutive_same_tool_count)

        if self.max_total_tool_calls is None:
            total_left: int | None = None
        else:
            used = sum(self.tool_counts.values())
            total_left = max(0, self.max_total_tool_calls - used)

        return {
            "max_iterations": iters_left,
            "max_consecutive_same_tool": cons_left,
            "max_total_tool_calls": total_left,
        }

    def reset(self) -> None:
        """Zero all counters and clear the tripped flag.

        Configured limits and `strict` / `on_exceeded` are unchanged.
        Useful for tests and for restarting a loop after a hard stop.
        """
        self.count = 0
        self.tool_counts = {}
        self.consecutive_same_tool_count = 0
        self._last_tool = None
        self._tripped = False
        self._tripped_reason = None
        self._callback_fired = False

    # ---- context manager support ----

    def __enter__(self) -> LoopBound:
        # Entering re-primes a fresh bound. Calling `__enter__` on an
        # already-used bound resets it so the `with` block starts clean.
        # That matches the documented "enter primes" behavior.
        self.reset()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Nothing to clean up. Exit is a no-op so existing exceptions
        # (including LoopExceededError) propagate normally.
        return None

    # ---- internals ----

    def _trip(self, reason: str, count: int, limit: int) -> int:
        """Mark the bound as tripped, fire callback, raise or return STOP."""
        self._tripped = True
        self._tripped_reason = reason
        if self.on_exceeded is not None and not self._callback_fired:
            self._callback_fired = True
            # If the callback raises, that propagates instead of
            # LoopExceededError. Documented.
            self.on_exceeded(reason, count, limit)
        if self.strict:
            self._raise_for(reason)
        return self.STOP

    def _raise_for(self, reason: str) -> None:
        # Look up the count/limit pair for this reason from current
        # counter state (so re-raising in catch-and-retry scenarios
        # still gives a sensible message).
        count, limit = self._snapshot_for_reason(reason)
        raise LoopExceededError(reason, count, limit)

    def _snapshot_for_reason(self, reason: str) -> tuple[int, int]:
        if reason == "max_iterations":
            return self.count, self.max_iterations or 0
        if reason == "max_consecutive_same_tool":
            return self.consecutive_same_tool_count, self.max_consecutive_same_tool or 0
        if reason == "max_total_tool_calls":
            return sum(self.tool_counts.values()), self.max_total_tool_calls or 0
        return self.count, 0
