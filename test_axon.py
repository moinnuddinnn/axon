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

    def test_invalid_checkpoint(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "net.bin"
            axon.ANN([1, 1]).save(path)
            valid = path.read_bytes()
            for damaged in (valid[:-1], valid + b"x"):
                path.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    axon.load(path)

    def test_overflow(self):
        model = axon.ANN([1, 1], task="regression")
        with self.assertRaises(FloatingPointError):
            model.train([[0]], [1e300], epochs=1)
        self.assertEqual(model.predict([[0]]), [0.0])
