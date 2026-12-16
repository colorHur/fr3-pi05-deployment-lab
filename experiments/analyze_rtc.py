"""Summarize trimmed or full RolloutController logs with the standard library."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from statistics import median


def read_run(events):
    """Extract relative dispatch times and queue state from a single JSONL run."""
    ticks = []
    chunks = []
    outcome = None
    error = None
    for item in events:
        event = item["event"]
        if event == "action_tick":
            ticks.append(item["monotonic_ns"])
        elif event == "chunk_ready":
            chunks.append({key: item[key] for key in (
                "previous_available_steps", "estimated_delay_steps",
                "skipped_steps", "command_count",
            )})
        elif event == "inference_error":
            error = item["error"]
        elif event == "rollout_finished":
            outcome = item["outcome"]
    if outcome is None or not ticks:
        raise ValueError("expected a finished rollout with action ticks")
    return {"ticks_ns": [t - ticks[0] for t in ticks], "chunks": chunks,
            "outcome": outcome, "error": error}


def max_gap_ms(ticks):
    if len(ticks) < 2:
        raise ValueError("need at least two dispatches to measure a gap")
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    if min(gaps) <= 0:
        raise ValueError("dispatch timestamps must strictly increase")
    return Fraction(max(gaps), 1_000_000)


def summarize(runs):
    groups = defaultdict(list)
    for run in runs:
        key = (run["horizon"], run["initial_latency_ms"])
        groups[key].append(run)
    for (horizon, initial), group in sorted(groups.items()):
        gaps = [max_gap_ms(run["ticks_ns"]) for run in group]
        # "timeout" is the harness's scheduled end, not a task success signal.
        completed = sum(run["outcome"] == "timeout" for run in group)
        yield horizon, initial, median(gaps), completed, len(group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path,
                        default=Path(__file__).parent / "data" / "rtc.json")
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    print(f'{dataset["action_hz"]} Hz | injected delay {dataset["delay_ms"]} ms'
          f' | time limit {dataset["duration_s"]} s')
    print("horizon  init_ms  median_max_gap_ms  reached_limit")
    for horizon, initial, gap, completed, count in summarize(dataset["runs"]):
        print(f"{horizon:7}  {initial:7}  {float(gap):17.1f}  {completed}/{count}")


if __name__ == "__main__":
    main()
