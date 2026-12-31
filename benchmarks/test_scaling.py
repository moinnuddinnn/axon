from collections import Counter
from pathlib import Path
from random import Random
import unittest

import axon
from ablation import replay_indices, scaled_draw
from scaling import BUDGETS, COUNTS, read


class ScalingTests(unittest.TestCase):
    def test_nested_pools(self):
        pools = [replay_indices(range(1000), 3, 2, b) for b in BUDGETS]
        self.assertEqual(pools[0], Random("pool:3:2").sample(range(1000), 40))
        for small, large in zip(pools, pools[1:]):
            self.assertEqual(small, large[:len(small)])
            self.assertEqual(len(large), len(set(large)))

    def test_balanced_cycles(self):
        for b in BUDGETS:
            pool = [axon.ReplaySample(i, (), i % 8, 0.) for i in range(b)]
            for n in COUNTS:
                hits = scaled_draw(pool, n, Random(1))
                self.assertEqual(len(hits), n)
                self.assertEqual(len({s.id for s in hits[:b]}), min(n, b))
                self.assertEqual(set(Counter(s.label for s in hits).values()), {n//8})
                self.assertLessEqual(max(Counter(s.id for s in hits).values()), 2)

    def test_empty_pool(self):
        with self.assertRaises(ValueError):
            scaled_draw([], 16, Random(2))

    def test_reference_grid(self):
        path = Path(__file__).resolve().parents[1] / "verification" / "scaling.csv"
        self.assertEqual(len(read(path)), 144)
