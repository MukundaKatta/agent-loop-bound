import dataclasses

import pytest

from agent_loop_bound import LoopBound, LoopExceededError

# ---------- basics ----------


def test_tick_increments_and_returns_count():
    b = LoopBound(max_iterations=10)
    assert b.tick() == 1
    assert b.tick() == 2
    assert b.tick() == 3
    assert b.count == 3


def test_unbounded_never_trips():
    b = LoopBound()  # all None
    for _ in range(1000):
        b.tick(current_tool="search")
    assert b.count == 1000
    assert not b.is_done()


def test_max_iterations_raises_on_overshoot():
    b = LoopBound(max_iterations=3)
    assert b.tick() == 1
    assert b.tick() == 2
    assert b.tick() == 3
    with pytest.raises(LoopExceededError) as exc:
        b.tick()
    assert exc.value.reason == "max_iterations"
    assert exc.value.count == 4
    assert exc.value.limit == 3


def test_invalid_limits_raise():
    with pytest.raises(ValueError):
        LoopBound(max_iterations=0)
    with pytest.raises(ValueError):
        LoopBound(max_consecutive_same_tool=-1)
    with pytest.raises(ValueError):
        LoopBound(max_total_tool_calls=0)


# ---------- consecutive same tool ----------


def test_consecutive_same_tool_trips():
    b = LoopBound(max_consecutive_same_tool=3)
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    assert b.consecutive_same_tool_count == 3
    with pytest.raises(LoopExceededError) as exc:
        b.tick(current_tool="search")
    assert exc.value.reason == "max_consecutive_same_tool"
    assert exc.value.count == 4
    assert exc.value.limit == 3


def test_switching_tool_resets_consecutive():
    b = LoopBound(max_consecutive_same_tool=3)
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    # switch to a different tool: consecutive resets to 1
    b.tick(current_tool="read")
    assert b.consecutive_same_tool_count == 1
    # now we can do "search" again without tripping
    b.tick(current_tool="search")
    assert b.consecutive_same_tool_count == 1


def test_tool_none_does_not_affect_consecutive():
    b = LoopBound(max_consecutive_same_tool=3)
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    # a no-tool tick should not bump or reset the consecutive counter
    b.tick()
    assert b.consecutive_same_tool_count == 2
    b.tick(current_tool="search")
    # now 3 consecutive, tripping on the next one
    assert b.consecutive_same_tool_count == 3
    with pytest.raises(LoopExceededError):
        b.tick(current_tool="search")


# ---------- max_total_tool_calls ----------


def test_max_total_tool_calls_aggregates_across_tools():
    b = LoopBound(max_total_tool_calls=4)
    b.tick(current_tool="search")
    b.tick(current_tool="read")
    b.tick(current_tool="write")
    b.tick(current_tool="search")
    assert b.tool_counts == {"search": 2, "read": 1, "write": 1}
    with pytest.raises(LoopExceededError) as exc:
        b.tick(current_tool="anything")
    assert exc.value.reason == "max_total_tool_calls"
    assert exc.value.count == 5
    assert exc.value.limit == 4


def test_max_total_tool_calls_ignores_none_tool_ticks():
    b = LoopBound(max_total_tool_calls=2)
    # five no-tool ticks should not count against the aggregate
    for _ in range(5):
        b.tick()
    b.tick(current_tool="search")
    b.tick(current_tool="read")
    with pytest.raises(LoopExceededError) as exc:
        b.tick(current_tool="write")
    assert exc.value.reason == "max_total_tool_calls"


# ---------- reset + state ----------


def test_reset_zeros_everything():
    b = LoopBound(max_iterations=10, max_consecutive_same_tool=3, max_total_tool_calls=5)
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    b.tick(current_tool="read")
    b.reset()
    assert b.count == 0
    assert b.tool_counts == {}
    assert b.consecutive_same_tool_count == 0
    assert not b.is_done()
    # config still applies after reset
    for _ in range(10):
        b.tick()
    with pytest.raises(LoopExceededError):
        b.tick()


def test_reset_clears_tripped_flag():
    b = LoopBound(max_iterations=1)
    b.tick()
    with pytest.raises(LoopExceededError):
        b.tick()
    b.reset()
    # now tick works again
    assert b.tick() == 1


# ---------- remaining ----------


def test_remaining_reports_all_three_axes():
    b = LoopBound(max_iterations=10, max_consecutive_same_tool=3, max_total_tool_calls=5)
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    r = b.remaining()
    assert r == {
        "max_iterations": 8,
        "max_consecutive_same_tool": 1,
        "max_total_tool_calls": 3,
    }


def test_remaining_is_none_for_unset_limits():
    b = LoopBound(max_iterations=5)
    b.tick()
    r = b.remaining()
    assert r["max_iterations"] == 4
    assert r["max_consecutive_same_tool"] is None
    assert r["max_total_tool_calls"] is None


def test_remaining_clamps_at_zero():
    b = LoopBound(max_iterations=2)
    b.tick()
    b.tick()
    # exactly at the cap: remaining should be 0, not negative
    assert b.remaining()["max_iterations"] == 0


# ---------- is_done ----------


def test_is_done_does_not_raise():
    b = LoopBound(max_iterations=2)
    b.tick()
    b.tick()
    # at the cap: is_done flips True without raising
    assert b.is_done() is True
    # second call still does not raise
    assert b.is_done() is True


def test_is_done_false_when_under_caps():
    b = LoopBound(max_iterations=5, max_consecutive_same_tool=3)
    b.tick(current_tool="search")
    assert b.is_done() is False


# ---------- on_exceeded callback ----------


def test_on_exceeded_fires_once_with_correct_args():
    calls = []

    def cb(reason, count, limit):
        calls.append((reason, count, limit))

    b = LoopBound(max_iterations=2, on_exceeded=cb)
    b.tick()
    b.tick()
    with pytest.raises(LoopExceededError):
        b.tick()
    assert calls == [("max_iterations", 3, 2)]
    # subsequent tick attempts should not re-fire the callback
    with pytest.raises(LoopExceededError):
        b.tick()
    assert len(calls) == 1


def test_on_exceeded_fires_in_relaxed_mode_too():
    calls = []

    def cb(reason, count, limit):
        calls.append((reason, count, limit))

    b = LoopBound(max_iterations=1, on_exceeded=cb, strict=False)
    b.tick()
    out = b.tick()
    assert out == LoopBound.STOP
    assert calls == [("max_iterations", 2, 1)]


# ---------- context manager ----------


def test_context_manager_works():
    with LoopBound(max_iterations=3) as b:
        b.tick()
        b.tick()
        b.tick()
        with pytest.raises(LoopExceededError):
            b.tick()


def test_context_manager_resets_on_enter():
    b = LoopBound(max_iterations=3)
    b.tick()
    b.tick()
    # re-entering primes the bound (counters back to zero)
    with b as same:
        assert same is b
        assert same.count == 0
        same.tick()
        assert same.count == 1


def test_context_manager_exit_does_not_swallow_errors():
    with pytest.raises(LoopExceededError), LoopBound(max_iterations=1) as b:
        b.tick()
        b.tick()


# ---------- relaxed mode ----------


def test_relaxed_mode_returns_stop_sentinel():
    b = LoopBound(max_iterations=2, strict=False)
    assert b.tick() == 1
    assert b.tick() == 2
    out = b.tick()
    assert out == LoopBound.STOP
    assert out == -1
    assert b.is_done() is True


def test_relaxed_mode_repeated_tick_keeps_returning_stop():
    b = LoopBound(max_iterations=1, strict=False)
    b.tick()
    assert b.tick() == LoopBound.STOP
    assert b.tick() == LoopBound.STOP
    assert b.tick() == LoopBound.STOP


# ---------- partial limit configs ----------


def test_only_iterations_set():
    b = LoopBound(max_iterations=2)
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    # consecutive_same_tool would have tripped if it were set, but it isn't
    with pytest.raises(LoopExceededError) as exc:
        b.tick(current_tool="search")
    assert exc.value.reason == "max_iterations"


def test_only_consecutive_set():
    b = LoopBound(max_consecutive_same_tool=2)
    # iterations unbounded
    for _ in range(50):
        b.tick(current_tool="read")
        b.tick(current_tool="write")
    # never trips because the tools alternate
    assert b.count == 100
    # now force consecutive
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    with pytest.raises(LoopExceededError) as exc:
        b.tick(current_tool="search")
    assert exc.value.reason == "max_consecutive_same_tool"


def test_only_total_tool_calls_set():
    b = LoopBound(max_total_tool_calls=3)
    # ten no-tool ticks should not trip
    for _ in range(10):
        b.tick()
    b.tick(current_tool="a")
    b.tick(current_tool="b")
    b.tick(current_tool="c")
    with pytest.raises(LoopExceededError) as exc:
        b.tick(current_tool="d")
    assert exc.value.reason == "max_total_tool_calls"


def test_first_limit_to_trip_wins_iterations_over_consecutive():
    # configured so iterations trips before consecutive
    b = LoopBound(max_iterations=2, max_consecutive_same_tool=5)
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    with pytest.raises(LoopExceededError) as exc:
        b.tick(current_tool="search")
    assert exc.value.reason == "max_iterations"


def test_consecutive_trips_before_iterations_when_appropriate():
    b = LoopBound(max_iterations=100, max_consecutive_same_tool=2)
    b.tick(current_tool="search")
    b.tick(current_tool="search")
    with pytest.raises(LoopExceededError) as exc:
        b.tick(current_tool="search")
    assert exc.value.reason == "max_consecutive_same_tool"


# ---------- STOP sentinel ----------


def test_stop_is_class_constant_not_a_field():
    # STOP must be a class-level constant (ClassVar), never a dataclass
    # field / constructor parameter. Otherwise a caller could shadow the
    # sentinel per-instance and break `tick() == LoopBound.STOP` checks.
    field_names = {f.name for f in dataclasses.fields(LoopBound)}
    assert "STOP" not in field_names
    assert LoopBound.STOP == -1
    assert LoopBound().STOP == -1


def test_stop_cannot_be_overridden_via_constructor():
    with pytest.raises(TypeError):
        LoopBound(max_iterations=5, STOP=999)  # type: ignore[call-arg]


# ---------- error class ----------


def test_loop_exceeded_error_attributes():
    e = LoopExceededError("max_iterations", 5, 4)
    assert e.reason == "max_iterations"
    assert e.count == 5
    assert e.limit == 4
    assert "max_iterations" in str(e)
    assert "5" in str(e)
    assert "4" in str(e)
