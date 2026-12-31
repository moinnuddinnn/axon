"""Run with python -m unittest discover -s benchmarks."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from split_mnist import load, pool_for
from summarize_mnist import metrics, read


class SplitTests(unittest.TestCase):
    def test_balance_and_no_future_labels(self):
        train = [[(y, i) for i in range(100)] for y in range(10)]
        for seen in (2, 4, 6, 8):
            for budget in (20, 80):
                pool = pool_for(train, seen, budget)
                counts = Counter(y for y, _ in pool)
                self.assertEqual(len(set(pool)), budget)
                self.assertEqual(set(counts), set(range(seen)))
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_metrics(self):
        matrix = [[90], [95, 50], [70, 60, 40], [80, 50, 45, 30], [75, 40, 35, 20, 10]]
        self.assertEqual(metrics(matrix), (36, 32.5, 15))

    def test_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            name = "train-labels-idx1-ubyte.gz"
            (root / name).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                load(root, name)

    def test_reference_pairing(self):
        for variant in ("base", "fast"):
            path = Path(__file__).resolve().parents[1] / "verification" / f"mnist_{variant}.csv"
            seeds, groups = read(path)
            self.assertEqual(seeds, [1, 2, 3, 4, 5])
            self.assertEqual(len(groups), 40)

    def test_mismatched_control_grid(self):
        path = Path(__file__).resolve().parents[1] / "verification" / "encoder_base.csv"
        with self.assertRaisesRegex(ValueError, "learning rate"):
            read(path, expected_lr=.03)
        with self.assertRaisesRegex(ValueError, "seed set"):
            read(path, expected_seeds=range(1, 7))
