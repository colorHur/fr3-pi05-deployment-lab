import unittest

from analyze_rtc import max_gap_ms, read_run, summarize


class TimingTest(unittest.TestCase):
    def test_ignore_startup_and_debug_events(self):
        events = [
            {"event": "rollout_started", "monotonic_ns": 0},
            {"event": "action_tick", "monotonic_ns": 500_000_000},
            {"event": "action_queue_underrun", "monotonic_ns": 600_000_000},
            {"event": "action_tick", "monotonic_ns": 750_000_000},
            {"event": "rollout_finished", "outcome": "timeout"},
        ]
        self.assertEqual(max_gap_ms(read_run(events)["ticks_ns"]), 250)

    def test_median_of_per_run_maxima_includes_early_exits(self):
        runs = [
            dict(horizon=16, initial_latency_ms=30, ticks_ns=ticks, outcome=end)
            for ticks, end in [
                ([0, 40000000], "inference_error"),
                ([0, 42000000], "timeout"),
                ([0, 41000000, 291000000], "timeout"),
            ]
        ]
        self.assertEqual(list(summarize(runs)), [(16, 30, 42, 2, 3)])

    def test_incomplete_or_reversed_times_cannot_look_smooth(self):
        for timestamps in ([0], [100, 99]):
            with self.assertRaises(ValueError):
                max_gap_ms(timestamps)
        with self.assertRaises(ValueError):
            read_run([{"event": "action_tick", "monotonic_ns": 10}])
