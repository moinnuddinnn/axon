import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import axon
from cnn_full_mnist import Images, evaluate, network


class FullMnistTests(unittest.TestCase):
    def test_idx_layout_and_bounds(self):
        images = Images(bytes(16) + bytes(784) + bytes([255, 127]) + bytes(782))
        self.assertEqual(len(images), 2)
        self.assertEqual(images[0][0][-1][-1], 0)
        self.assertEqual(images[1][0][0][:2], [1, 127/255])
        with self.assertRaises(IndexError):
            images[2]
        with self.assertRaises(ValueError):
            Images(bytes(17))

    def test_partial_evaluation_batch(self):
        class Predictor:
            def predict(self, block):
                return [[int(i == label) for i in range(10)] for label in block]

        self.assertEqual(evaluate(Predictor(), [1, 2, 3], [1, 0, 3], 2), 2)

    def test_lazy_training_and_checkpoint(self):
        images = Images(bytes(16) + bytes(range(245))*16)
        labels = list(range(5))
        model = network()
        model.train(images, labels, batch=3, optimizer="adam", lr=0.002)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"mnist.axon"
            model.save(path)
            restored = axon.load(path)
            block = [images[0], images[4]]
            self.assertEqual(model.predict(block), restored.predict(block))
