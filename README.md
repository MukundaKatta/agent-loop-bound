# agent-loop-bound

[![PyPI](https://img.shields.io/pypi/v/agent-loop-bound.svg)](https://pypi.org/project/agent-loop-bound/)
[![Python](https://img.shields.io/pypi/pyversions/agent-loop-bound.svg)](https://pypi.org/project/agent-loop-bound/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Hard cap on agent loop iterations. Cheap, dumb, useful.**

A runaway agent loop is the bug that eats your budget at 3am. This is
the safety net that stops it regardless of what it's doing: total
iteration count, same tool called too many times in a row, aggregate
tool calls. Three optional limits, zero runtime deps.

It is the count-based companion to
[`tool-loop-guard`](https://github.com/MukundaKatta/tool-loop-guard),
which catches pathological *patterns* in a sliding window. Both layers
are useful, and they trip on different failure modes.

## Install

```bash
pip install agent-loop-bound
```

## Use

```python
from agent_loop_bound import LoopBound, LoopExceededError

bound = LoopBound(max_iterations=20)

while not done:
    bound.tick()
    # ... do agent work ...
```

When `tick()` would push past the cap, it raises `LoopExceededError`
with a `.reason`, `.count`, and `.limit` you can branch on.

## Three limits, combined

```python
bound = LoopBound(
    max_iterations=50,              # safety net: never more than 50 loops
    max_consecutive_same_tool=5,    # stop if same tool 5x in a row
    max_total_tool_calls=30,        # aggregate cap across all tools
    on_exceeded=lambda reason, count, limit: metrics.incr(f"loop.stop.{reason}"),
)

while not done:
    next_tool = pick_tool(state)
    bound.tick(current_tool=next_tool)
    result = call_tool(next_tool, ...)
    state = update(state, result)
```

Each limit is optional. Leave one as `None` (the default) to disable it.
The bound trips on the first limit hit, with `.reason` telling you
which one.

## Context manager

`with LoopBound(...)` primes the bound (resets counters to zero) so
the block always starts clean.

```python
with LoopBound(max_iterations=20) as b:
    while not done:
        b.tick()
        # ... work ...
```

Exit is a no-op. `LoopExceededError` propagates as usual.

## Relaxed mode (no exceptions)

Some codebases prefer branching to exceptions. Pass `strict=False` and
`tick()` returns the sentinel `LoopBound.STOP` (which equals `-1`) when
a limit is hit:

```python
bound = LoopBound(max_iterations=20, strict=False)

while not done:
    if bound.tick() == LoopBound.STOP:
        log.warning("loop bound tripped")
        break
    # ... work ...
```

`is_done()` flips to `True` after the first trip in either mode, so you
can also check it up front:

```python
while not bound.is_done() and not done:
    bound.tick()
```

## Introspection

```python
bound.count                          # current iteration
bound.tool_counts                    # {"search": 4, "read": 2}
bound.consecutive_same_tool_count    # 3
bound.remaining()
# {"max_iterations": 17, "max_consecutive_same_tool": 2, "max_total_tool_calls": None}
bound.reset()                        # zero all counters, clear tripped flag
```

## What it does NOT do

- No pattern detection. Same tool with the same args three times in a
  row is fine here. Use
  [`tool-loop-guard`](https://github.com/MukundaKatta/tool-loop-guard)
  if you want to catch loops by *shape*.
- No time tracking. Use
  [`agent-deadline`](https://github.com/MukundaKatta/agent-deadline)
  for a wall-clock cap.
- No cost tracking. Use
  [`llm-cost-cap`](https://github.com/MukundaKatta/llm-cost-cap) for a
  USD cap, or
  [`token-budget-py`](https://github.com/MukundaKatta/token-budget-py)
  for a shared token+USD pool.
- No threading model. The bound is a plain object. If two coroutines
  share one bound, wrap it in your own lock.

## Siblings

This is one piece of an agent-stack family:

- [`tool-loop-guard`](https://github.com/MukundaKatta/tool-loop-guard)
  - pattern-based loop detection (different layer)
- [`agent-deadline`](https://github.com/MukundaKatta/agent-deadline) -
  time cap
- [`llm-cost-cap`](https://github.com/MukundaKatta/llm-cost-cap) - cost
  cap
- [`token-budget-py`](https://github.com/MukundaKatta/token-budget-py) -
  shared token + USD budget for concurrent LLM tasks

## License

MIT
