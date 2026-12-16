"""Replay a slow sensor on a 24 Hz sampling grid using integer nanoseconds."""

import argparse
import math

from fr3_lab.latest_message_sampler import LatestMessageSampler


def replay(source_hz=18.75, max_age_ms=100):
    if not math.isfinite(source_hz) or not 0 < source_hz <= 1000:
        raise ValueError("source_hz must be in (0, 1000]")
    if not math.isfinite(max_age_ms) or max_age_ms < 0:
        raise ValueError("max_age_ms must be finite and nonnegative")
    sampler = LatestMessageSampler(("tactile", "tcp"))
    period = round(1e9 / source_hz)
    next_ns = 0
    repeated = stale = 0
    ticks = range(0, 10_000_000_000, round(1e9 / 24))
    for now in ticks:
        sampler.add("tcp", now, now)
        while next_ns <= now:
            sampler.add("tactile", next_ns, next_ns)
            next_ns += period
        snapshot, issue = sampler.snapshot(now, round(max_age_ms * 1e6))
        if snapshot is None:
            if not issue or not issue.startswith("stale source data"):
                raise RuntimeError(issue)
            stale += 1
        else:
            repeated += int(snapshot.source_repeated["tactile"])
    return len(ticks), repeated, stale


def pairing_trace():
    """A 1 ns mismatch must not pair an image with the wrong markers."""
    sampler = LatestMessageSampler(("rgb", "marker"), (("rgb", "marker"),))
    sampler.add("rgb", "image-1", 0)
    sampler.add("marker", "points-1", 0)
    sampler.snapshot(0, 60_000_000)
    sampler.add("rgb", "image-2", 50_000_000)
    sampler.add("marker", "wrong", 50_000_001)
    for now in (55_000_000, 65_000_000, 70_000_000):
        if now == 70_000_000:
            sampler.add("marker", "points-2", 50_000_000)
        snap, issue = sampler.snapshot(now, 60_000_000)
        yield now // 1_000_000, snap.messages if snap else issue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-hz", type=float, default=18.75)
    parser.add_argument("--max-age-ms", type=float, default=100)
    args = parser.parse_args()
    try:
        total, repeated, stale = replay(args.source_hz, args.max_age_ms)
    except ValueError as exc:
        parser.error(str(exc))
    accepted = total - stale
    print(f"{args.source_hz:g} Hz -> 24 Hz, 10 s | ticks={total}, "
          f"accepted={accepted}, stale={stale}, unique={accepted - repeated}, "
          f"repeated={repeated} ({repeated / accepted:.2%} of accepted)")
    print("Pairing probe: 1 ns skew, 60 ms age limit")
    for ms, result in pairing_trace():
        print(f"{ms} ms | {result}")


if __name__ == "__main__":
    main()
