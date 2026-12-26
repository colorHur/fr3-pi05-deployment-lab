import json
import tempfile
import unittest
from pathlib import Path
from shutil import copytree

from audit import percentile, summarize

RESULTS = Path(__file__).with_name("results")


class EvidenceTests(unittest.TestCase):
    def test_interpolation(self):
        self.assertAlmostEqual(percentile([4, 1, 2, 3], 0.95), 3.85)
        self.assertEqual(percentile([7], 0.5), 7)
        for bad in ([], [-1], [float("nan")]):
            with self.assertRaises(ValueError):
                percentile(bad, 0.5)

    def test_published_results(self):
        self.assertEqual(len(summarize(RESULTS)), 26)

    def test_reject_missing_pair_or_bad_time(self):
        for name in ("paired-mse.json", "graph.json"):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "results"
                copytree(RESULTS, folder)
                p = folder / name
                data = json.loads(p.read_text())
                if name == "graph.json":
                    data["10"]["p50_p95_ms"]["graph"][0] += 1
                else:
                    data["mixed-576"]["two"].pop()
                p.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    summarize(folder)


if __name__ == "__main__":
    unittest.main()
