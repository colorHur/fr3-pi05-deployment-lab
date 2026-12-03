from fractions import Fraction
import unittest

from queue_latency import simulate_refill


class QueueLatencyTest(unittest.TestCase):
    def test_fast_response_keeps_dispatch_continuous(self):
        self.assertEqual(simulate_refill(30), (0, None, Fraction(125, 3)))

    def test_slow_response_exhausts_the_queue(self):
        self.assertEqual(simulate_refill(450), (5, 250, 250))

    def test_response_on_first_potential_empty_tick_arrives_in_time(self):
        self.assertEqual(simulate_refill(250), (0, None, Fraction(125, 3)))

    def test_response_just_after_boundary_misses_one_tick(self):
        self.assertEqual(simulate_refill(251), (1, 250, Fraction(250, 3)))


if __name__ == "__main__":
    unittest.main()
