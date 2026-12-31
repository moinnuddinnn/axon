"""Check a full five-task, 20-record trainable run against live Ket."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from encoder import REF, dataset, server, subset, trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ket", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/axon/mnist")
    args = parser.parse_args()
    args.data.mkdir(exist_ok=True, parents=True)
    train = subset(dataset(args.data, "train"), "train:1")
    test = subset(dataset(args.data, "t10k"), "fixed-test")
    tests = [test[i]+test[i+1] for i in range(0, 10, 2)]
    with server(args.ket) as client, TemporaryDirectory() as tmp:
        results = list(trial(client, 1, train, tests, Path(tmp), 20, .003, False))
    with (REF / "encoder_base.csv").open() as file:
        reference = [r for r in csv.DictReader(file) if r["seed"] == "1" and r["budget"] == "20"]
    for row, expected in zip(results, reference, strict=True):
        if any(str(v) != expected[k] for k, v in row.items()):
            raise ValueError(f"stage mismatch: {row}")
    print("200 live Ket rankings and 20 stage rows matched")


if __name__ == "__main__":
    main()
