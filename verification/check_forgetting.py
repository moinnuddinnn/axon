"""Check a five-seed rerun against the paired reference, ignoring resource noise."""
import csv
from pathlib import Path
import sys


def read(path):
    scores = {}
    baseline = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            key = seed, row["method"]
            a, b, drop, new, total = (float(row[k]) for k in
                                     ("before", "retained", "forgetting", "new", "balanced"))
            if key in scores or baseline.setdefault(seed, a) != a:
                raise ValueError(f"duplicate or unpaired trial {key}")
            if not all(0 <= v <= 100 for v in (a, b, new)):
                raise ValueError(f"invalid accuracy {key}")
            if drop != a-b or total != (b+new)/2:
                raise ValueError(f"inconsistent metrics {key}")
            scores[key] = a, b, new
    if set(scores) != {(i, m) for i in range(1, 6) for m in
                       ("sequential", "random", "similarity", "interference")}:
        raise ValueError("expected all four methods for seeds 1 through 5")
    return scores


if __name__ == "__main__":
    reference = read(Path(__file__).with_name("forgetting.csv"))
    rerun = read(sys.argv[1])
    if reference != rerun:
        raise SystemExit(f"Different accuracies: {[k for k in reference if reference[k] != rerun[k]]}")
    print("20 paired trials match the reference accuracies")
