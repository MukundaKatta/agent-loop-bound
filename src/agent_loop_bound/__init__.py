"""agent-loop-bound - hard cap on agent loop iterations.

The dumb safety net for agent loops. While `tool-loop-guard` detects
pathological patterns (the same tool with the same args in a sliding
window), this library just counts ticks and stops the loop when any
configured limit is hit. Three limits, all optional:

  * max_iterations - total ticks before stop
  * max_consecutive_same_tool - same tool name in a row
  * max_total_tool_calls - aggregate across all tools

    from agent_loop_bound import LoopBound, LoopExceededError

    bound = LoopBound(max_iterations=20, max_consecutive_same_tool=5)
    while not done:
        bound.tick(current_tool="search")  # raises if past
        # ... do work ...

Relaxed mode (`strict=False`) returns the sentinel `LoopBound.STOP`
from `tick()` instead of raising, for code that prefers branching
to exceptions.

Siblings in the agent-stack:
  * tool-loop-guard - pattern detection (sliding window of repeated
    tool+args). Different layer: catches loops by shape, not by count.
  * agent-deadline - time cap.
  * llm-cost-cap - cost cap.
"""

from agent_loop_bound.bound import (
    LoopBound,
    LoopExceededError,
)

__version__ = "0.1.0"

__all__ = [
    "LoopBound",
    "LoopExceededError",
    "__version__",
]
