import unittest
import axon


class NetworkTests(unittest.TestCase):
    def test_mse(self):
        model = axon.ANN([1, 3], task="regression")
        self.assertAlmostEqual(model.train([[0]], [[1, 1, 1]], epochs=1), 1)

    def test_rate(self):
        model = axon.ANN([1, 1])
        for rate in (float("inf"), float("nan"), -1, 0):
            with self.assertRaises(ValueError):
                model.train([[0]], [1], lr=rate)

    def test_targets(self):
        for task, width, target in [("binary", 1, 2), ("multiclass", 2, [0, 0]),
                                    ("multiclass", 2, [-1, 2])]:
            with self.assertRaises(ValueError):
                axon.ANN([1, width], task=task).train([[0]], [target])

    def test_width(self):
        for task, width in [("binary", 2), ("multiclass", 1)]:
            with self.assertRaises(ValueError):
                axon.ANN([1, width], task=task)

    def test_unresolved_task(self):
        with self.assertRaises(RuntimeError):
            axon.ANN([1, 1]).predict([[0]])
