from collections import Counter
from random import Random
from types import SimpleNamespace
import unittest

from retention import Reservoir, Balanced, balanced_draw


class RetentionTests(unittest.TestCase):
    def test_algorithm_r(self):
        rng = Random(12)
        ref = Random(12)
        buf = Reservoir(5, rng)
        expected = list(range(5))
        for i in range(500):
            buf.add(i)
            if i >= 5:
                slot = ref.randrange(i+1)
                if slot < 5:
                    expected[slot] = i
            self.assertEqual(buf.rows, expected[:i+1])
            self.assertEqual(buf.seen, i+1)

    def test_balanced_capacity(self):
        buf = Balanced(20, Random(8))
        for label in range(8):
            for i in range(100):
                buf.add((i, label))
                self.assertLessEqual(len(buf.rows), 20)
            counts = Counter(y for x, y in buf.rows)
            self.assertEqual(set(counts), set(range(label+1)))
            self.assertLessEqual(max(counts.values())-min(counts.values()), 1)
            self.assertEqual(len(set(buf.rows)), 20)

    def test_sparse_draw(self):
        samples = [SimpleNamespace(label=i) for i in [1, 2, 2, 3, 3, 3, 3, 3, 3]]
        chosen = balanced_draw(samples, 8, Random(8))
        self.assertEqual(len(set(map(id, chosen))), 8)
        self.assertEqual({s.label for s in chosen[:3]}, {1, 2, 3})
        with self.assertRaises(ValueError):
            balanced_draw(samples, 10, Random(8))

    def test_one_per_digit(self):
        samples = [SimpleNamespace(label=i % 8) for i in range(80)]
        self.assertEqual({s.label for s in balanced_draw(samples, 8, Random(3))}, set(range(8)))

    def test_invalid_capacity(self):
        for cls in (Reservoir, Balanced):
            with self.assertRaises(ValueError):
                cls(0, Random(3))
        buf = Balanced(1, Random(7))
        buf.add((0, 0))
        with self.assertRaises(ValueError):
            buf.add((0, 1))
        self.assertEqual(buf.rows, [(0, 0)])
