from importlib.util import find_spec
from pathlib import Path
from random import Random
import unittest

import axon
from _axon_replay import _diversify, _rank_suffix
from ablation import choose, METHODS
from encoder import RefreshIndex
from report_ablation import validate


class AblationTests(unittest.TestCase):
    def test_paired_reference(self):
        path = Path(__file__).resolve().parents[1] / "verification" / "ablation.csv"
        self.assertEqual(len(validate(path)), 120)

    @unittest.skipUnless(find_spec("numpy"), "optional full benchmark dependency")
    def test_match_native(self):
        rng = Random(23)
        for seed in range(1, 4):
            net = axon.ANN([4, 8, 10], activation="tanh", task="multiclass", seed=seed)
            def examples(n):
                return [([rng.random() for _ in range(4)], rng.randrange(10)) for _ in range(n)]
            batch, data = examples(13), examples(80)
            pool = [axon.ReplaySample(i, *pair, 0.) for i, pair in enumerate(data)]
            rows, labels = map(list, zip(*batch))
            net.train_batch(rows, labels)
            before = net.parameters()
            ordered = RefreshIndex(data).search(net, rows)
            for n in (32, 80):
                ranked = _rank_suffix(net, rows, labels, ordered[:n], n, 90)
                expected = _diversify(net, ranked, 16)
                actual = choose(net, batch, pool, "hybrid"+str(n), rng)
                self.assertEqual([s.id for s in actual], [s.id for s in expected])
            for method in METHODS[1:]:
                self.assertEqual(len({s.id for s in choose(net, batch, pool, method, rng)}), 16)
            self.assertEqual(before, net.parameters())

    def test_invalid_inputs(self):
        for name in ("bad", "hybrid32"):
            with self.assertRaises(ValueError):
                choose(None, [], [], name, Random(1))
