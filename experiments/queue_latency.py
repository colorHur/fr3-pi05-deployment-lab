"""Simulate one queue refill on a fixed control clock, without hardware."""

from fractions import Fraction
from math import ceil


ACTION_HZ = 24
QUEUED_ACTIONS = 5


def simulate_refill(delay_ms):
    """Return missed ticks, first empty tick, and maximum dispatch gap in ms."""
    period_ms = Fraction(1000, ACTION_HZ)
    response_tick = max(1, ceil(delay_ms / period_ms))

    # At an exact tie, the response is available before dispatch.
    # Tick 0 is the last dispatch before the refill request starts.
    last_old_tick = min(QUEUED_ACTIONS, response_tick - 1)
    missed = response_tick - 1 - last_old_tick
    first_empty_ms = (last_old_tick + 1) * period_ms if missed else None
    max_gap_ms = (response_tick - last_old_tick) * period_ms
    return missed, first_empty_ms, max_gap_ms


def main():
    print(f"action_hz={ACTION_HZ} queued_actions={QUEUED_ACTIONS}")
    for delay_ms in (30, 450):
        missed, first_empty_ms, max_gap_ms = simulate_refill(delay_ms)
        first_empty = "-" if first_empty_ms is None else f"{float(first_empty_ms):.1f}"
        print(
            f"delay_ms={delay_ms} missed_ticks={missed} "
            f"first_empty_ms={first_empty} max_gap_ms={float(max_gap_ms):.1f}"
        )


if __name__ == "__main__":
    main()
