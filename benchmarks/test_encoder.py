import unittest
from unittest.mock import Mock

import axon
from encoder import RefreshIndex, unit


class EncoderTests(unittest.TestCase):
    def test_reindex_after_update(self):
        net = axon.ANN([2, 4, 3], activation="tanh", task="multiclass", seed=3)
        index = RefreshIndex([([1., .1], 0), ([.1, 1.], 1)])
        query = [[.6, .8]]
        before = index.search(net, query)
        net.train_batch(query, [2], lr=.03)
        after = index.search(net, query)
        self.assertNotEqual(before, after)
        self.assertEqual(after, RefreshIndex(index.pool).search(net, query))

    def test_reject_stale_index(self):
        net = axon.ANN([2, 4, 3], activation="tanh", task="multiclass")
        collection = Mock()
        collection.insert.return_value = 7
        collection.search.return_value = [Mock(id=7, score=1.)]
        index = RefreshIndex([([1., .1], 0)], collection)
        index.search(net, [[1., .1]])
        with self.assertRaises(RuntimeError):
            index.search(net, [[.1, 1.]])
        collection.insert.assert_called_once()
        collection.update.assert_called_once()

    def test_undefined_direction(self):
        for v in ([0., 0.], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                unit(v)
