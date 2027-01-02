import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import axon
from cnn_cifar10 import Images, NAME, RECORD, archive, network


class CifarTests(unittest.TestCase):
    def test_planar_rgb(self):
        raw = bytearray(2*RECORD)
        raw[RECORD] = 7
        raw[RECORD+1+32] = 255
        raw[RECORD+1+1024] = 128
        raw[-1] = 64
        images = Images(raw)
        self.assertEqual(images.labels, [0, 7])
        red, green, blue = images[1]
        self.assertEqual(red[1][0], 1)
        self.assertEqual(red[0][1], -1)
        self.assertAlmostEqual(green[0][0], 128/127.5-1)
        self.assertAlmostEqual(blue[31][31], 64/127.5-1)
        with self.assertRaises(IndexError):
            images[2]

    def test_invalid_records(self):
        for data in (b"", bytes(RECORD-1), bytes([10])+bytes(RECORD-1)):
            with self.assertRaises(ValueError):
                Images(data)

    def test_corrupt_cache_and_incomplete_download(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("cnn_cifar10.urlopen", return_value=io.BytesIO(b"partial")):
                with self.assertRaisesRegex(ValueError, "truncated"):
                    archive(root)
            self.assertFalse((root/NAME).exists())
            (root/NAME).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                archive(root)

    def test_rgb_checkpoint(self):
        images = Images(b"".join(bytes([i])+bytes([i*70])*3072 for i in range(3)))
        model = network()
        model.train(images, images.labels, batch=2, lr=0.002, optimizer="adam")
        with TemporaryDirectory() as folder:
            path = Path(folder)/"rgb.axon"
            model.save(path)
            block = [images[0], images[2]]
            self.assertEqual(model.predict(block), axon.load(path).predict(block))
