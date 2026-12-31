"""Validate every trial and compute paired changes within dataset and seed."""
import csv
import math
from statistics import mean, stdev, median
import sys

from ablation import FIELDS, METHODS, ORDERS
from summarize_mnist import metrics


def validate(path):
    trials = {}
    starts = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("unexpected columns")
        for row in reader:
            dataset, seed, method = row["dataset"], int(row["seed"]), row["method"]
            key = dataset, seed, method
            if key in trials or seed not in range(1, 7) or row["order"] != ORDERS[(seed-1) % 3]:
                raise ValueError(f"invalid pairing {key}")
            values = {k: float(row[k]) for k in FIELDS[4:]}
            if any(not math.isfinite(v) for v in values.values()):
                raise ValueError("nonfinite measurement")
            if any(values[k] < 0 for k in ("select_ms", "update_ms", "peak_mib")):
                raise ValueError("invalid resource measurement")
            matrix = [[values[f"s{s}t{t}"] for t in range(1, s+1)] for s in range(1, 6)]
            if any(not 0 <= x <= 100 for stage in matrix for x in stage):
                raise ValueError("invalid accuracy")
            if starts.setdefault((dataset, seed), matrix[0]) != matrix[0]:
                raise ValueError("initial scores differ")
            for field, result in zip(("final", "incoming", "forgetting"), metrics(matrix)):
                if not math.isclose(values[field], result, abs_tol=1e-10):
                    raise ValueError(f"inconsistent {field} for {key}")
            trials[key] = values
    expected = {(d, s, m) for d in ("mnist", "fashion") for s in range(1, 7) for m in METHODS}
    if set(trials) != expected:
        raise ValueError("expected all 120 trials")
    return trials


def report(path):
    trials = validate(path)
    for dataset in ("mnist", "fashion"):
        print(dataset, " | paired delta = method minus hybrid32 (pp)")
        print("method           final ± SD    new    drop    delta ± SD    select ms   train ms    MiB")
        for method in METHODS:
            rows = [trials[dataset, s, method] for s in range(1, 7)]
            scores = [r["final"] for r in rows]
            diff = [x-trials[dataset, i, "hybrid32"]["final"] for i, x in enumerate(scores, 1)]
            new, drop = (mean(r[k] for r in rows) for k in ("incoming", "forgetting"))
            select, update, peak = (median(r[k] for r in rows)
                                    for k in ("select_ms", "update_ms", "peak_mib"))
            print(f"{method:14} {mean(scores):6.2f} ± {stdev(scores):4.2f} {new:6.2f} {drop:6.2f}"
                  f"  {mean(diff):+6.2f} ± {stdev(diff):4.2f} {select:10.3f} {update:10.3f} {peak:7.1f}")


if __name__ == "__main__":
    report(sys.argv[1])
