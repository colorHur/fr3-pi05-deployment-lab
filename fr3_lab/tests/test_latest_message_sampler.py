import unittest

from fr3_lab.latest_message_sampler import LatestMessageSampler


class SamplingTest(unittest.TestCase):
    def test_fixed_rate_snapshot_reuses_latest_complete_sensor_frame(self):
        sampler = LatestMessageSampler(
            topic_names=("rgb", "marker", "robot"),
            synchronized_groups=(("rgb", "marker"),),
            cache_size=8,
        )
        sampler.add("rgb", "rgb-1", 100)
        sampler.add("marker", "marker-1", 100)
        sampler.add("robot", "robot-1", 110)

        first, issue = sampler.snapshot(120, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(first)
        self.assertEqual(first.messages, {
            "rgb": "rgb-1",
            "marker": "marker-1",
            "robot": "robot-1",
        })
        self.assertEqual(first.source_repeated, {"rgb": False, "marker": False, "robot": False})

        sampler.add("robot", "robot-2", 130)
        second, issue = sampler.snapshot(140, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(second)
        self.assertEqual(second.messages["rgb"], "rgb-1")
        self.assertEqual(second.messages["marker"], "marker-1")
        self.assertEqual(second.messages["robot"], "robot-2")
        self.assertEqual(second.source_repeated, {"rgb": True, "marker": True, "robot": False})

    def test_snapshot_does_not_mix_rgb_and_marker_from_different_frames(self):
        sampler = LatestMessageSampler(
            topic_names=("rgb", "marker"),
            synchronized_groups=(("rgb", "marker"),),
        )
        sampler.add("rgb", "rgb-1", 100)
        sampler.add("marker", "marker-1", 100)
        sampler.add("rgb", "rgb-2", 150)

        snapshot, issue = sampler.snapshot(160, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.messages, {"rgb": "rgb-1", "marker": "marker-1"})

        sampler.add("marker", "marker-2", 150)
        snapshot, issue = sampler.snapshot(170, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.messages, {"rgb": "rgb-2", "marker": "marker-2"})

    def test_new_episode_resets_repeated_flags_without_clearing_cache(self):
        sampler = LatestMessageSampler(topic_names=("camera",))
        sampler.add("camera", "frame", 100)

        first, issue = sampler.snapshot(110, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(first)
        self.assertIs(first.source_repeated["camera"], False)

        repeated, issue = sampler.snapshot(120, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(repeated)
        self.assertIs(repeated.source_repeated["camera"], True)

        sampler.reset_emission_history()
        new_episode, issue = sampler.snapshot(130, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(new_episode)
        self.assertIs(new_episode.source_repeated["camera"], False)

    def test_snapshot_rejects_missing_and_stale_sources(self):
        sampler = LatestMessageSampler(topic_names=("camera",))
        snapshot, issue = sampler.snapshot(100_000_000, max_source_age_ns=50_000_000)
        self.assertIsNone(snapshot)
        self.assertEqual(issue, "waiting for topic: camera")

        sampler.add("camera", "frame", 100_000_000)
        snapshot, issue = sampler.snapshot(200_000_000, max_source_age_ns=50_000_000)
        self.assertIsNone(snapshot)
        self.assertEqual(issue, "stale source data: camera=100.0ms")

    def test_synchronized_group_reports_the_exact_missing_required_topic(self):
        sampler = LatestMessageSampler(
            topic_names=("rgb", "marker"),
            synchronized_groups=(("rgb", "marker"),),
        )
        sampler.add("rgb", "rgb-1", 100)

        snapshot, issue = sampler.snapshot(120, max_source_age_ns=100)

        self.assertIsNone(snapshot)
        self.assertEqual(issue, "waiting for required topic(s): marker")

    def test_missing_optional_topic_does_not_block_snapshot(self):
        sampler = LatestMessageSampler(
            topic_names=("tcp", "joint", "control"),
            synchronized_groups=(("tcp", "joint", "control"),),
            optional_topic_names=("joint", "control"),
        )
        sampler.add("tcp", "tcp-1", 100)

        snapshot, issue = sampler.snapshot(120, max_source_age_ns=100)

        self.assertIsNone(issue)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.messages, {"tcp": "tcp-1"})
        self.assertEqual(snapshot.source_sequences, {"tcp": 0, "joint": -1, "control": -1})
        self.assertEqual(snapshot.source_ages_ms, {"tcp": 0.00002, "joint": -1.0, "control": -1.0})

    def test_optional_group_members_must_match_required_timestamp(self):
        sampler = LatestMessageSampler(
            topic_names=("tcp", "joint", "control"),
            synchronized_groups=(("tcp", "joint", "control"),),
            optional_topic_names=("joint", "control"),
        )
        sampler.add("tcp", "tcp-1", 100)
        sampler.add("joint", "joint-wrong-frame", 90)
        sampler.add("control", "control-1", 100)

        snapshot, issue = sampler.snapshot(120, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.messages, {"tcp": "tcp-1", "control": "control-1"})
        self.assertEqual(snapshot.source_sequences["joint"], -1)

        sampler.add("joint", "joint-1", 100)
        snapshot, issue = sampler.snapshot(130, max_source_age_ns=100)
        self.assertIsNone(issue)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.messages, {
            "tcp": "tcp-1",
            "joint": "joint-1",
            "control": "control-1",
        })

    def test_18_75_hz_source_on_24_hz_grid_has_expected_repetitions(self):
        sampler = LatestMessageSampler(topic_names=("tactile",))
        source_period_ns = round(1e9 / 18.75)
        sample_period_ns = round(1e9 / 24.0)
        next_source_ns = 0
        repeated = 0
        samples = 0

        for sample_timestamp_ns in range(0, 10_000_000_000, sample_period_ns):
            while next_source_ns <= sample_timestamp_ns:
                sampler.add("tactile", next_source_ns, next_source_ns)
                next_source_ns += source_period_ns
            snapshot, issue = sampler.snapshot(
                sample_timestamp_ns, max_source_age_ns=100_000_000
            )
            self.assertIsNone(issue)
            self.assertIsNotNone(snapshot)
            repeated += int(snapshot.source_repeated["tactile"])
            samples += 1

        repeat_ratio = repeated / samples
        self.assertTrue(0.2 < repeat_ratio < 0.24)
