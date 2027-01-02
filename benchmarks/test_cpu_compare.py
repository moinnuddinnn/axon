import csv
from pathlib import Path
import unittest

from cpu_compare import verify


class CpuComparisonTests(unittest.TestCase):
    def test_parity_gate(self):
        verify([1.0]*31, [1.0+1e-12]*31)
        for bad in ([], [0.0]*31, [float("nan")]*31, [float("inf")]*31):
            with self.assertRaises(ValueError):
                verify([1.0]*31, bad)

    def test_recorded_grid(self):
        with (Path(__file__).resolve().parents[1]/"verification/cpu.csv").open() as f:
            rows = list(csv.DictReader(f))
        expected = {(engine, str(count), str(i)) for engine in ("axon", "torch")
                    for count in (1, 2, 4) for i in range(1, 10)}
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({(r["engine"], r["threads"], r["trial"]) for r in rows}, expected)
        for row in rows:
            self.assertEqual(row["batch"], "64")
            for key in ("inference_ms", "train_ms", "peak_mib"):
                self.assertTrue(0 < float(row[key]) < float("inf"))
