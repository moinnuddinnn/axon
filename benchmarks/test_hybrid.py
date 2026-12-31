import unittest
from unittest.mock import Mock, patch

import axon
from _axon_replay import _diversify


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.model = axon.ANN([2, 4, 3], activation="tanh", task="multiclass")
        self.model.freeze(0)
        self.memory = axon.ReplayMemory(self.model, "test", create=True, client=Mock())
        self.pool = [axon.ReplaySample(i, x, label, 1-i/10) for i, (x, label) in
                     enumerate([((1., .1), 0), ((.99, .1), 0), ((.1, 1.), 1)])]

    def test_preview_matches_one_step(self):
        control = axon.ANN([2, 4, 3], activation="tanh", task="multiclass")
        control.freeze(0)
        query = [.7, .7]
        with patch.object(self.memory, "search", return_value=self.pool):
            preview = self.memory.select(query, 2, strategy="hybrid")
            self.assertEqual(control.parameters(), self.model.parameters())
            loss, chosen = self.memory.train_step(query, 2, strategy="hybrid")
            expected = control.train_batch([query]+[s.features for s in preview],
                                           [2]+[s.label for s in preview])
            self.assertEqual(preview, chosen)
            self.assertEqual(expected, loss)
            self.assertEqual(control.parameters(), self.model.parameters())

    def test_diversity_with_one_class(self):
        encoder = Mock()
        encoder.encode.return_value = [[1., 0.], [1., 0.], [0., 1.]]
        pool = [axon.ReplaySample(i, (), 0, .5, -.9+i*.1) for i in range(3)]
        self.assertEqual([s.id for s in _diversify(encoder, pool, 2)], [0, 2])

    def test_coverage_breaks_duplicate_ties(self):
        encoder = Mock()
        encoder.encode.return_value = [[1., 0.]]*3
        self.assertEqual([s.id for s in _diversify(encoder, self.pool, 5)], [0, 2, 1])

    def test_zero_gradient(self):
        model = Mock()
        model.trainable_parameter_count.return_value = 2
        model.gradients.return_value = [0., 0.]
        model.encode.return_value = [[1., 0.]]*3
        with patch.object(self.memory, "model", model), patch.object(
                self.memory, "search", return_value=self.pool):
            hits = self.memory.select([1, 0], 1, strategy="hybrid")
            self.assertEqual([s.id for s in hits], [0, 2])

    def test_empty_and_invalid(self):
        with patch.object(self.memory, "search", return_value=[]):
            self.assertEqual(self.memory.select([1, 0], 1, strategy="hybrid"), [])
            with self.assertRaises(ValueError):
                self.memory.select([1, 0], 1, strategy="hybrid", k=3, candidates=2)
        bad = Mock()
        bad.encode.return_value = [[0., 0.]]
        with self.assertRaises(ValueError):
            _diversify(bad, self.pool[:1], 1)
